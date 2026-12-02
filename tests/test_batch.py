import json
import threading

import pytest

from archolith_flex.batch import run_batch
from archolith_flex.cost import Rates
from archolith_flex.exceptions import (
    Deferred,
    ErrorInfo,
    Kind,
    Stopped,
    TierMismatch,
    UncertainOutcome,
)

OK = {"status": "completed", "usage": {"input_tokens": 1, "output_tokens": 2}}


class FakeClient:
    """Scripted outcomes per id (request["cid"]); each outcome is a response dict or an exception."""

    def __init__(self, script=None):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls = []
        self.lock = threading.Lock()

    def call(self, request):
        cid = request["cid"]
        with self.lock:
            self.calls.append(cid)
            queue = self.script.get(cid)
            outcome = queue.pop(0) if queue else OK
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def items(*ids, **extra):
    return [(i, {"cid": i, **extra}) for i in ids]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def bad_request():
    return Stopped("secret", ErrorInfo(Kind.BAD_REQUEST, status=400))


def test_error_rows_retried_on_resume(tmp_path):
    cp = tmp_path / "cp.jsonl"
    first = FakeClient({"a": [bad_request()]})
    s1 = run_batch(items("a", "b"), first, cp, workers=1)
    assert s1.errors == 1 and s1.ok == 1
    second = FakeClient()
    s2 = run_batch(items("a", "b"), second, cp, workers=1)
    assert second.calls == ["a"]
    assert s2.done == 2 and s2.ok == 1 and set(s2.results) == {"a", "b"}


def test_changed_request_reruns(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a", v=1), FakeClient(), cp, workers=1)
    again = FakeClient()
    run_batch(items("a", v=2), again, cp, workers=1)
    assert again.calls == ["a"]
    same = FakeClient()
    run_batch(items("a", v=2), same, cp, workers=1)
    assert same.calls == []


def test_changed_pin_reruns(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a"), FakeClient(), cp, workers=1, pin="p1")
    again = FakeClient()
    run_batch(items("a"), again, cp, workers=1, pin="p2")
    assert again.calls == ["a"]


def test_truncated_last_line_ignored(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a"), FakeClient(), cp, workers=1)
    with open(cp, "a") as fh:
        fh.write('{"custom_id": "b", "status": "o')
    client = FakeClient()
    s = run_batch(items("a", "b"), client, cp, workers=1)
    assert client.calls == ["b"] and s.done == 2
    lines = cp.read_text().splitlines()
    assert json.loads(lines[-1])["custom_id"] == "b"
    assert json.loads(lines[-1])["status"] == "ok"


def test_duplicate_ids_rejected(tmp_path):
    client = FakeClient()
    with pytest.raises(ValueError):
        run_batch([("a", {"cid": "a"}), ("a", {"cid": "a"})], client, tmp_path / "cp.jsonl")
    assert client.calls == []


def test_max_usd_requires_rates(tmp_path):
    with pytest.raises(ValueError):
        run_batch(items("a"), FakeClient(), tmp_path / "cp.jsonl", max_usd=1.0)


def test_cap_never_exceeded_with_workers(tmp_path):
    # $1 per output token, no input cost: reservation = 2 tokens = $2.0 = real cost.
    rates = Rates(input=0, cached_input=0, output=1e6)
    barrier = threading.Barrier(3, timeout=10)
    started = []
    lock = threading.Lock()

    class Gate(FakeClient):
        def call(self, request):
            with lock:
                started.append(request["cid"])
            barrier.wait()
            return OK

    reqs = [(f"i{n}", {"cid": f"i{n}", "max_output_tokens": 2}) for n in range(10)]
    s = run_batch(reqs, Gate(), tmp_path / "cp.jsonl", workers=4, rates=rates, max_usd=7.0)
    assert len(started) == 3
    assert s.ok == 3 and s.skipped_budget == 7
    assert s.spent_usd == 6.0 <= 7.0


def test_quota_stops_new_work(tmp_path):
    cp = tmp_path / "cp.jsonl"
    quota = Stopped("x", ErrorInfo(Kind.QUOTA, status=429, code="insufficient_quota"))
    client = FakeClient({"a": [quota]})
    s = run_batch(items("a", "b", "c"), client, cp, workers=1)
    assert client.calls == ["a"]
    assert "quota" in s.stopped_reason
    assert [r["status"] for r in rows(cp)] == ["error"]


def test_uncertain_stops(tmp_path):
    client = FakeClient({"a": [UncertainOutcome("x", ErrorInfo(Kind.TIMEOUT, maybe_billed=True))]})
    s = run_batch(items("a", "b"), client, tmp_path / "cp.jsonl", workers=1)
    assert client.calls == ["a"]
    assert s.stopped_reason and "timeout" in s.stopped_reason


def test_other_stopped_continues(tmp_path):
    client = FakeClient({"a": [bad_request()]})
    s = run_batch(items("a", "b"), client, tmp_path / "cp.jsonl", workers=1)
    assert client.calls == ["a", "b"] and s.stopped_reason is None and s.errors == 1


def test_tier_mismatch_row_has_cost(tmp_path):
    cp = tmp_path / "cp.jsonl"
    resp = {"service_tier": "default", "usage": {"input_tokens": 1000, "output_tokens": 1000}}
    client = FakeClient({"a": [TierMismatch("x", resp)]})
    rates = Rates(input=1.0, cached_input=0.5, output=2.0)
    s = run_batch(items("a", max_output_tokens=10), client, cp, workers=1, rates=rates)
    row = rows(cp)[0]
    assert row["status"] == "refused" and row["cost_usd"] == pytest.approx(0.003)  # billed: held, not rerun
    assert s.spent_usd == pytest.approx(0.003)


def test_deferred_requeued_and_succeeds(tmp_path):
    cp = tmp_path / "cp.jsonl"
    clock = Clock()
    client = FakeClient({"a": [Deferred("x", clock.now + 30, ErrorInfo(Kind.CAPACITY))]})
    s = run_batch(items("a"), client, cp, workers=1, clock=clock, sleep=clock.sleep)
    assert client.calls == ["a", "a"]
    assert s.ok == 1 and s.deferred == []
    assert [r["status"] for r in rows(cp)] == ["deferred", "ok"]
    assert rows(cp)[0]["retry_at"] == 1030.0


def test_long_defer_left_for_next_run(tmp_path):
    clock = Clock()
    client = FakeClient({"a": [Deferred("x", clock.now + 9999)]})
    s = run_batch(items("a"), client, tmp_path / "cp.jsonl", workers=1, clock=clock, sleep=clock.sleep)
    assert client.calls == ["a"] and s.deferred == ["a"] and s.ok == 0
    assert clock.now == 1000.0


def test_defer_requeued_when_other_work_remains(tmp_path):
    clock = Clock()
    client = FakeClient({"a": [Deferred("x", clock.now + 9999)]})
    s = run_batch(items("a", "b"), client, tmp_path / "cp.jsonl", workers=1, clock=clock, sleep=clock.sleep)
    assert client.calls == ["a", "b"] and s.deferred == ["a"] and s.ok == 1


def test_no_exception_text_in_checkpoint(tmp_path):
    cp = tmp_path / "cp.jsonl"
    secret = "sk-SECRET-123"
    client = FakeClient({
        "a": [Stopped(secret, ErrorInfo(Kind.BAD_REQUEST, status=400))],
        "c": [TierMismatch(secret, {"usage": {"input_tokens": 1}})],
        "d": [Deferred(secret, 1001.0, ErrorInfo(Kind.CAPACITY))],
        "e": [UncertainOutcome(secret)],
    })
    clock = Clock()
    run_batch(items("a", "c", "d", "e"), client, cp, workers=1, clock=clock, sleep=clock.sleep)
    run_batch(items("b"), FakeClient({"b": [RuntimeError(secret)]}), cp, workers=1)
    assert {r["custom_id"] for r in rows(cp)} == {"a", "b", "c", "d", "e"}
    assert secret not in cp.read_text()


def test_unclassified_error_keeps_reservation_and_stops(tmp_path):
    # e.g. a SpendLedger's unknown-billing RuntimeError: possibly billed and likely to repeat.
    rates = Rates(input=1e6, cached_input=0, output=0)
    client = FakeClient({"a": [RuntimeError("Unknown billing outcome; reservation retained")]})
    s = run_batch(items("a", "b", "c", max_output_tokens=0), client, tmp_path / "cp.jsonl", workers=1,
                  rates=rates, max_usd=100)
    assert client.calls == ["a"] and s.stopped_reason == "RuntimeError"
    assert s.spent_usd > 0  # reservation kept as the upper bound


def test_second_runner_on_same_checkpoint_refused(tmp_path):
    from archolith_flex.batch import CheckpointBusy
    cp = tmp_path / "cp.jsonl"
    started, release = threading.Event(), threading.Event()

    class Slow(FakeClient):
        def call(self, request):
            started.set()
            release.wait(5)
            return super().call(request)

    first = threading.Thread(target=run_batch, args=(items("a"), Slow(), cp), kwargs={"workers": 1})
    first.start()
    try:
        assert started.wait(5)
        other = FakeClient()
        with pytest.raises(CheckpointBusy):
            run_batch(items("a"), other, cp, workers=1)
        assert other.calls == []
    finally:
        release.set()
        first.join(5)


def test_progress_called_and_exceptions_swallowed(tmp_path):
    seen = []

    def progress(snap):
        seen.append(snap.done)
        raise RuntimeError("boom")

    s = run_batch(items("a", "b"), FakeClient(), tmp_path / "cp.jsonl", workers=1, on_progress=progress)
    assert seen == [1, 2] and s.ok == 2
