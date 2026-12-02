import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from archolith_flex.cache import CacheBusy, CacheCoolingDown, ResponseCache, UnresolvedCall
from archolith_flex.exceptions import Deferred, ErrorInfo, Kind, Stopped, UncertainOutcome

SRC = str(Path(__file__).resolve().parents[1] / "src")
REQUEST = {"model": "test", "input": "full source", "reasoning": {"effort": "high"}}


def no_send():
    raise AssertionError("send must not be called")


@pytest.fixture
def cache(tmp_path):
    return ResponseCache(tmp_path)


def entry(cache, request=REQUEST):
    return json.loads((cache.directory / (cache.key(request) + ".json")).read_text("utf-8"))


def test_two_processes_contend_for_one_key(cache, tmp_path):
    ready, release = tmp_path / "ready", tmp_path / "release"
    child = """
import json,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from archolith_flex.cache import ResponseCache
root=Path(sys.argv[2])
def send():
    (root/'ready').write_text('ready')
    deadline=time.monotonic()+10
    while not (root/'release').exists():
        if time.monotonic()>deadline: raise TimeoutError('test deadline')
        time.sleep(.02)
    return {'status':'completed','from':'child'}
ResponseCache(root).execute(json.loads(sys.argv[3]),send)
"""
    process = subprocess.Popen([sys.executable, "-c", child, SRC, str(tmp_path), json.dumps(REQUEST)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists()
        with pytest.raises(CacheBusy):
            cache.execute(REQUEST, no_send)
    finally:
        release.write_text("release", encoding="utf-8")
        stdout, stderr = process.communicate(timeout=20)
    assert process.returncode == 0, (stdout, stderr)
    replay = cache.execute(REQUEST, no_send)
    assert replay.cache_hit and replay.response["from"] == "child"


def test_timeout_leaves_indeterminate_and_blocks_resend(cache):
    def uncertain():
        raise TimeoutError("sk-SECRET-token must never be logged")
    with pytest.raises(TimeoutError):
        cache.execute(REQUEST, uncertain)
    assert entry(cache)["state"] == "indeterminate"
    with pytest.raises(UnresolvedCall):
        cache.execute(REQUEST, no_send)


def test_uncertain_outcome_is_indeterminate(cache):
    info = ErrorInfo(Kind.TIMEOUT, maybe_billed=True)
    def send():
        raise UncertainOutcome("boom", info)
    with pytest.raises(UncertainOutcome):
        cache.execute(REQUEST, send)
    assert entry(cache)["state"] == "indeterminate"
    with pytest.raises(UnresolvedCall):
        cache.execute(REQUEST, no_send)


def test_stopped_maybe_billed_is_indeterminate(cache):
    def send():
        raise Stopped("x", ErrorInfo(Kind.SERVER, status=500, maybe_billed=True))
    with pytest.raises(Stopped):
        cache.execute(REQUEST, send)
    assert entry(cache)["state"] == "indeterminate"


def test_deferred_cooldown_then_resend_after_retry_at(cache):
    retry_at = time.time() + 0.5
    info = ErrorInfo(Kind.CAPACITY, status=429, code="flex_unavailable")
    def deferred():
        raise Deferred("wait", retry_at, info)
    with pytest.raises(Deferred):
        cache.execute(REQUEST, deferred)
    stored = entry(cache)
    assert stored["state"] == "capacity_wait" and stored["retry_not_before"] == retry_at
    with pytest.raises(CacheCoolingDown) as caught:
        cache.execute(REQUEST, no_send)
    assert caught.value.retry_at == retry_at

    time.sleep(max(0.0, retry_at - time.time()) + 0.05)
    assert cache.execute(REQUEST, lambda: {"status": "completed"}).cache_hit is False


def test_not_submitted_is_resendable(cache):
    for info in (None, ErrorInfo(Kind.AUTH, status=401)):
        def send():
            raise Stopped("no", info)
        with pytest.raises(Stopped):
            cache.execute(REQUEST, send)
        assert entry(cache)["state"] == "not_submitted"
    assert cache.execute(REQUEST, lambda: {"status": "completed"}).cache_hit is False


def test_returned_is_served_without_send(cache):
    first = cache.execute(REQUEST, lambda: {"status": "completed", "output": "saved"})
    replay = ResponseCache(cache.directory).execute(dict(reversed(list(REQUEST.items()))), no_send)
    assert not first.cache_hit and replay.cache_hit and replay.response == first.response


def test_pending_and_corrupt_entries_do_not_resend(cache):
    path = cache.directory / (cache.key(REQUEST) + ".json")
    for contents in ("invalid JSON", json.dumps({"cache_format": 1, "request_key": cache.key(REQUEST),
                                                  "state": "pending"})):
        path.write_text(contents, encoding="utf-8")
        with pytest.raises(UnresolvedCall):
            cache.execute(REQUEST, no_send)


def test_forget_refuses_returned_and_frees_others(cache):
    key = cache.key(REQUEST)
    cache.execute(REQUEST, lambda: {"ok": 1})
    with pytest.raises(ValueError):
        cache.forget(key)
    assert dict(cache.entries()) == {key: "returned"}

    other = {"input": "other"}
    def timeout():
        raise TimeoutError("x")
    with pytest.raises(TimeoutError):
        cache.execute(other, timeout)
    other_key = cache.key(other)
    assert dict(cache.entries())[other_key] == "indeterminate"
    assert cache.forget(other_key) is True
    assert cache.forget(other_key) is False
    assert cache.execute(other, lambda: {"ok": 2}).cache_hit is False


def test_no_exception_message_is_persisted(cache):
    secret = "sk-proj-SECRET-abc123"
    info = ErrorInfo(Kind.CAPACITY, status=429, code="flex_unavailable", request_id="req_1")
    for exc in (TimeoutError(secret), Stopped(secret, None), Stopped(secret, ErrorInfo(Kind.SERVER, maybe_billed=True)),
                Deferred(secret, time.time() + 5, info)):
        def send():
            raise exc
        with pytest.raises(type(exc)):
            cache.execute(REQUEST, send)
        text = (cache.directory / (cache.key(REQUEST) + ".json")).read_text("utf-8")
        assert secret not in text
        assert type(exc).__name__ in text
        cache.forget(cache.key(REQUEST))
    assert "flex_unavailable" in json.dumps(entry_after_deferred(cache, info))


def entry_after_deferred(cache, info):
    def send():
        raise Deferred("secret", time.time() + 5, info)
    with pytest.raises(Deferred):
        cache.execute(REQUEST, send)
    return entry(cache)
