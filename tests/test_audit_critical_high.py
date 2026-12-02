"""Counterexample tests for audit findings C1-C3 and H1-H6.

Target spec: .agent/plans/archolith-flex-audit-critical-high-fix-plan-2026-11-10.md. New API names (outcome_of, NotSent,
LedgerBusy, rerun=, extra_input_tokens=, ...) are imported inside the tests so a missing name fails only that test.
"""
import _thread
import builtins
import json
import threading
import time
import types

import pytest

from archolith_flex.batch import run_batch
from archolith_flex.cost import Rates, cost_usd, reservation_usd, usage_from_response
from archolith_flex.errors import FlexHTTPError, classify, classify_response
from archolith_flex.exceptions import (
    Deferred,
    ErrorInfo,
    FlexError,
    IncompleteResponse,
    Kind,
    Stopped,
    TierMismatch,
    UncertainOutcome,
)

RATES = Rates(input=.05, cached_input=.005, output=.25, cache_write_30m=.0625, cache_write_12h=.125)
RATES_B = Rates(input=1.0, cached_input=0.1, output=2.0)
OK = {"status": "completed", "usage": {"input_tokens": 1, "output_tokens": 2}}
RESPONSE = {"usage": {"input_tokens": 1000, "output_tokens": 100}}
EXPECTED_COST = (1000 * .05 + 100 * .25) / 1e6


# ----------------------------------------------------------------------------------------------- fakes

class Cap429(Exception):
    """A raw provider capacity 429 (what an SDK raises)."""
    status_code = 429
    code = "flex_unavailable"


class Auth401(Exception):
    status_code = 401


class ReadTimeout(Exception):
    """Named like httpx.ReadTimeout; classified as a maybe-billed TIMEOUT."""


class FakeClient:
    """Scripted outcomes per request["cid"]: a response dict, an exception, or a callable returning either."""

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
        if callable(outcome) and not isinstance(outcome, BaseException):
            outcome = outcome()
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


def cp_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def row_status(path, cid):
    return [r["status"] for r in cp_rows(path) if r["custom_id"] == cid][-1]


def timeout_error():
    return UncertainOutcome("timeout", ErrorInfo(Kind.TIMEOUT, maybe_billed=True))


def req(n=0, **extra):
    return {"model": "m", "input": f"text {n}", "max_output_tokens": 100, **extra}


def ok(request):
    return RESPONSE


def never(request):
    raise AssertionError("sender must not be called")


def ledger_rows(path):
    data = json.loads(path.read_text("utf-8"))
    return {key: row for day in data.values() for key, row in day.items()}


def in_thread(fn):
    box = {}

    def run():
        try:
            box["result"] = fn()
        except BaseException as error:  # noqa: BLE001 - reported to the test
            box["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    return thread, box


class BadJson200:
    """Fake http client: HTTP 200 whose body is not JSON."""

    def __init__(self):
        self.posts = 0

    def post(self, url, json=None, headers=None, timeout=None):
        self.posts += 1

        def bad():
            raise __import__("json").JSONDecodeError("Expecting value", "<html>", 0)

        return types.SimpleNamespace(status_code=200, headers={}, json=bad)


def bad_json_client():
    from archolith_flex.adapters import httpx_sender
    from archolith_flex.client import FlexClient

    http = BadJson200()
    client = FlexClient(httpx_sender(client=http, api_key="k"), require_tier=None, sleep=lambda s: None)
    return http, client


# ------------------------------------------------------------------------------------------------- C1

def test_c1_timeout_item_is_not_resent_next_run(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a"), FakeClient({"a": [timeout_error()]}), cp, workers=1)
    second = FakeClient()
    summary = run_batch(items("a"), second, cp, workers=1)
    assert second.calls == []
    assert summary.uncertain == ["a"]


def test_c1_other_items_still_run_but_timeout_item_is_held(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a", "b"), FakeClient({"a": [timeout_error()]}), cp, workers=1)
    second = FakeClient()
    summary = run_batch(items("a", "b"), second, cp, workers=1)
    assert second.calls == ["b"]
    assert summary.uncertain == ["a"] and summary.ok == 1


def test_c1_crash_after_send_is_not_resent_on_resume(tmp_path):
    cp = tmp_path / "cp.jsonl"
    first = FakeClient({"a": [KeyboardInterrupt()]})
    try:
        run_batch(items("a"), first, cp, workers=1)
    except KeyboardInterrupt:
        pass
    assert first.calls == ["a"]  # the provider was reached, the process died before a result row
    second = FakeClient()
    summary = run_batch(items("a"), second, cp, workers=1)
    assert second.calls == []
    assert summary.uncertain == ["a"]


def test_c1_unclassified_runtime_error_is_not_resent(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a"), FakeClient({"a": [RuntimeError("boom")]}), cp, workers=1)
    second = FakeClient()
    summary = run_batch(items("a"), second, cp, workers=1)
    assert second.calls == []
    assert summary.uncertain == ["a"]


def test_c1_rerun_authorises_the_resend(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a"), FakeClient({"a": [timeout_error()]}), cp, workers=1)
    second = FakeClient()
    summary = run_batch(items("a"), second, cp, workers=1, rerun=["a"])
    assert second.calls == ["a"]
    assert summary.ok == 1 and summary.uncertain == []
    third = FakeClient()
    run_batch(items("a"), third, cp, workers=1)
    assert third.calls == []  # now ok, done


def test_c1_changed_request_hash_runs(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a", v=1), FakeClient({"a": [timeout_error()]}), cp, workers=1)
    again = FakeClient()
    summary = run_batch(items("a", v=2), again, cp, workers=1)
    assert again.calls == ["a"]
    assert summary.ok == 1 and summary.uncertain == []


def test_c1_changed_pin_runs(tmp_path):
    cp = tmp_path / "cp.jsonl"
    run_batch(items("a"), FakeClient({"a": [timeout_error()]}), cp, workers=1, pin="p1")
    again = FakeClient()
    run_batch(items("a"), again, cp, workers=1, pin="p2")
    assert again.calls == ["a"]


def test_c1_attempt_marker_written_before_call_and_rows_carry_attempt_id(tmp_path):
    cp = tmp_path / "cp.jsonl"
    sidecar = tmp_path / "cp.jsonl.attempts"
    seen = []

    class Probe(FakeClient):
        def call(self, request):
            seen.append(sidecar.exists() and [json.loads(l) for l in sidecar.read_text().splitlines() if l.strip()])
            return super().call(request)

    run_batch(items("a"), Probe(), cp, workers=1, pin="p")
    assert seen and seen[0], "attempt marker must exist before client.call"
    marker = seen[0][0]
    assert marker["custom_id"] == "a" and marker["pin"] == "p"
    assert marker["attempt_id"] and marker["request_hash"]
    assert cp_rows(cp)[-1]["attempt_id"] == marker["attempt_id"]


# ------------------------------------------------------------------------------------------------- C2

def test_c2_second_instance_sees_first_instances_billed_row(tmp_path):
    from archolith_flex.ledger import AlreadyBilled, SpendLedger

    path = tmp_path / "ledger.json"
    first, second = SpendLedger(path), SpendLedger(path)  # second's in-memory copy is now stale
    first.send(req(1), ok, RATES)
    with pytest.raises(AlreadyBilled):
        second.send(req(1), never, RATES)


def test_c2_second_instance_sees_first_instances_pending_row(tmp_path):
    from archolith_flex.ledger import OutcomeUnresolved, SpendLedger

    path = tmp_path / "ledger.json"
    first, second = SpendLedger(path), SpendLedger(path)

    def inside(request):
        with pytest.raises(OutcomeUnresolved):
            second.send(req(2), never, RATES)
        return RESPONSE

    first.send(req(1), inside, RATES)


def test_c2_daily_limit_counts_other_instances_spend(tmp_path):
    from archolith_flex.ledger import BudgetExceeded, SpendLedger

    path = tmp_path / "ledger.json"
    limit = EXPECTED_COST + reservation_usd(req(2), RATES) / 2
    first = SpendLedger(path, daily_limit_usd=limit)
    second = SpendLedger(path, daily_limit_usd=limit)
    first.send(req(1), ok, RATES)
    with pytest.raises(BudgetExceeded):
        second.send(req(2), never, RATES)


def test_c2_two_threads_same_request_provider_called_once(tmp_path):
    from archolith_flex.ledger import AlreadyBilled, SpendLedger

    led = SpendLedger(tmp_path / "ledger.json")
    entered, release, calls = threading.Event(), threading.Event(), []

    def slow(request):
        calls.append(1)
        entered.set()
        assert release.wait(20)
        return RESPONSE

    thread, box = in_thread(lambda: led.send(req(1), slow, RATES))
    try:
        assert entered.wait(20)
        with pytest.raises(AlreadyBilled):
            led.send(req(1), slow, RATES)
    finally:
        release.set()
        thread.join(20)
    assert len(calls) == 1 and "error" not in box


def test_c2_one_instance_concurrent_calls_on_different_keys_both_succeed(tmp_path):
    from archolith_flex.ledger import SpendLedger

    path = tmp_path / "ledger.json"
    led = SpendLedger(path)
    entered, release = threading.Event(), threading.Event()

    def slow(request):
        entered.set()
        assert release.wait(20)
        return RESPONSE

    thread, box = in_thread(lambda: led.send(req(1), slow, RATES))
    try:
        assert entered.wait(20)
        other = led.send(req(2), ok, RATES)  # must not be blocked by our own in-flight call
        assert other == RESPONSE
    finally:
        release.set()
        thread.join(20)
    assert "error" not in box
    assert sorted(r["state"] for r in ledger_rows(path).values()) == ["returned", "returned"]


@pytest.mark.parametrize("limit_arg", ["daily_limit_usd", "run_limit_usd"])
def test_c2_limits_count_in_flight_reservations(tmp_path, limit_arg):
    from archolith_flex.ledger import BudgetExceeded, SpendLedger

    limit = reservation_usd(req(1), RATES) * 1.5
    led = SpendLedger(tmp_path / "ledger.json", **{limit_arg: limit})
    entered, release = threading.Event(), threading.Event()

    def slow(request):
        entered.set()
        assert release.wait(20)
        return RESPONSE

    thread, box = in_thread(lambda: led.send(req(1), slow, RATES))
    try:
        assert entered.wait(20)
        with pytest.raises(BudgetExceeded):  # in-flight reservation + this one exceed the limit
            led.send(req(2), never, RATES)
    finally:
        release.set()
        thread.join(20)


def test_c2_crash_leftover_blocks_same_and_new_instance(tmp_path):
    from archolith_flex.ledger import OutcomeUnresolved, SpendLedger

    path = tmp_path / "ledger.json"
    first = SpendLedger(path)

    def crash(request):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        first.send(req(1), crash, RATES)
    with pytest.raises(OutcomeUnresolved):
        first.send(req(2), never, RATES)
    with pytest.raises(OutcomeUnresolved):
        SpendLedger(path).send(req(2), never, RATES)


def test_c2_lock_timeout_raises_ledger_busy(tmp_path):
    from archolith_flex.cache import exclusive_lock
    from archolith_flex.ledger import LedgerBusy, SpendLedger

    path = tmp_path / "ledger.json"
    led = SpendLedger(path, lock_timeout_s=0.1)
    with exclusive_lock(path.with_name(path.name + ".lock"), RuntimeError, "held by the test"):
        with pytest.raises(LedgerBusy):
            led.send(req(1), never, RATES)
    assert not path.exists() or ledger_rows(path) == {}
    assert led.send(req(1), ok, RATES) == RESPONSE  # lock free again


# ------------------------------------------------------------------------------------------------- C3

def test_c3_unknown_exception_may_be_billed():
    info = classify(ValueError())
    assert info.kind is Kind.OTHER and info.maybe_billed is True


def test_c3_status_200_on_exception_is_maybe_billed():
    class Weird(Exception):
        status_code = 200

    info = classify(Weird())
    assert info.kind is Kind.OTHER and info.maybe_billed is True


def test_c3_invalid_json_after_200_is_uncertain_through_client():
    http, client = bad_json_client()
    with pytest.raises(UncertainOutcome):
        client.call({"input": "x"})
    assert http.posts == 1


def test_c3_invalid_json_after_200_leaves_ledger_row_pending(tmp_path):
    from archolith_flex.ledger import SpendLedger

    path = tmp_path / "ledger.json"
    _http, client = bad_json_client()
    with pytest.raises(UncertainOutcome):
        SpendLedger(path).send(req(1), client.call, RATES)
    assert [r["state"] for r in ledger_rows(path).values()] == ["pending"]


def test_c3_invalid_json_after_200_is_indeterminate_in_cache(tmp_path):
    from archolith_flex.cache import ResponseCache

    cache = ResponseCache(tmp_path / "cache")
    _http, client = bad_json_client()
    with pytest.raises(UncertainOutcome):
        cache.execute(req(1), lambda: client.call(req(1)))
    state = json.loads((cache.directory / (cache.key(req(1)) + ".json")).read_text("utf-8"))["state"]
    assert state == "indeterminate"


def test_c3_invalid_json_after_200_is_held_by_batch(tmp_path):
    cp = tmp_path / "cp.jsonl"
    http, client = bad_json_client()
    first = run_batch([("a", {"cid": "a", "input": "x"})], client, cp, workers=1)
    assert row_status(cp, "a") == "uncertain"
    assert http.posts == 1
    second = run_batch([("a", {"cid": "a", "input": "x"})], client, cp, workers=1)
    assert http.posts == 1  # not resent
    assert second.uncertain == ["a"] and first.stopped_reason is not None


# ------------------------------------------------------------------------------------------------- H1

def _client(send, **kw):
    from archolith_flex.client import FlexClient
    from archolith_flex.policy import RetryPolicy

    sleeps = []
    client = FlexClient(send, sleep=sleeps.append, require_tier=None,
                        policy=kw.pop("policy", RetryPolicy(jitter=False, base_s=0.001)), **kw)
    return client, sleeps


def test_h1_timeout_raised_while_handling_429_is_uncertain_after_one_send():
    sends = []

    def send(request):
        sends.append(1)
        try:
            raise Cap429()
        except Cap429:
            raise ReadTimeout("read timed out")  # implicit __context__ is the handled 429

    client, sleeps = _client(send)
    with pytest.raises(UncertainOutcome):
        client.call({"input": "x"})
    assert len(sends) == 1 and sleeps == []


def test_h1_handled_401_in_context_does_not_outrank_capacity_429():
    try:
        try:
            raise Auth401()
        except Auth401:
            raise Cap429()
    except Cap429 as exc:
        assert classify(exc).kind is Kind.CAPACITY


def test_h1_capacity_wrapped_two_levels_still_capacity():
    inner = Cap429()
    mid = RuntimeError("mid")
    mid.__context__ = inner
    outer = RuntimeError("outer")
    outer.__cause__ = mid
    assert classify(outer).kind is Kind.CAPACITY


# ------------------------------------------------------------------------------------------------- H2

@pytest.mark.parametrize("status", [504, 520, 522, 524, 527])
def test_h2_gateway_statuses_are_maybe_billed_server(status):
    info = classify_response(status)
    assert info.kind is Kind.SERVER and info.maybe_billed is True


def test_h2_plain_503_is_not_maybe_billed():
    assert classify_response(503).maybe_billed is False


def test_h2_524_is_sent_once_even_with_retry_server_errors():
    from archolith_flex.policy import RetryPolicy

    sends = []

    def send(request):
        sends.append(1)
        raise FlexHTTPError(524)

    client, sleeps = _client(send, policy=RetryPolicy(retry_server_errors=True, jitter=False, base_s=0.001))
    with pytest.raises(UncertainOutcome):
        client.call({"input": "x"})
    assert len(sends) == 1 and sleeps == []


def test_h2_503_is_still_retried_with_retry_server_errors():
    from archolith_flex.policy import RetryPolicy

    sends = []

    def send(request):
        sends.append(1)
        if len(sends) == 1:
            raise FlexHTTPError(503)
        return {"status": "completed"}

    client, _ = _client(send, policy=RetryPolicy(retry_server_errors=True, jitter=False, base_s=0.001))
    assert client.call({"input": "x"}) == {"status": "completed"}
    assert len(sends) == 2


# ------------------------------------------------------------------------------------------------- H3

def _make(name):
    """Build an exception instance by class name for the outcome table."""
    from archolith_flex import cache, ledger
    from archolith_flex import exceptions as ex

    resp = {"usage": {"input_tokens": 1, "output_tokens": 1}}
    table = {
        "tier": lambda: TierMismatch("x", resp),
        "incomplete": lambda: IncompleteResponse("x", resp),
        "notsent": lambda: ex.NotSent("x"),
        "deferred": lambda: Deferred("x", 5.0),
        "uncertain": lambda: UncertainOutcome("x"),
        "stopped_none": lambda: Stopped("x"),
        "stopped_billed": lambda: Stopped("x", ErrorInfo(Kind.TIMEOUT, maybe_billed=True)),
        "stopped_clean": lambda: Stopped("x", ErrorInfo(Kind.BAD_REQUEST, status=400)),
        "flex_plain": lambda: FlexError("x"),
        "flex_clean_info": lambda: FlexError("x", ErrorInfo(Kind.BAD_REQUEST, status=400)),
        "valueerror": lambda: ValueError("x"),
        "raw_capacity": lambda: Cap429(),
        "raw_timeout": lambda: ReadTimeout("x"),
        "cache_busy": lambda: cache.CacheBusy("x"),
        "unresolved_call": lambda: cache.UnresolvedCall("x"),
        "cooling": lambda: cache.CacheCoolingDown(5.0),
        "already_billed": lambda: ledger.AlreadyBilled("x"),
        "long_context": lambda: ledger.LongContext("x"),
        "outcome_unresolved": lambda: ledger.OutcomeUnresolved("x"),
        "budget": lambda: ledger.BudgetExceeded("x"),
        "ledger_busy": lambda: ledger.LedgerBusy("x"),
    }
    return table[name]()


@pytest.mark.parametrize("name,expected", [
    ("tier", "billed"), ("incomplete", "billed"), ("notsent", "not_sent"), ("deferred", "not_sent"),
    ("uncertain", "maybe_sent"), ("stopped_none", "not_sent"), ("stopped_billed", "maybe_sent"),
    ("stopped_clean", "not_sent"), ("flex_plain", "maybe_sent"), ("flex_clean_info", "not_sent"),
    ("valueerror", "maybe_sent"), ("raw_capacity", "not_sent"), ("raw_timeout", "maybe_sent"),
    ("cache_busy", "not_sent"), ("unresolved_call", "not_sent"), ("cooling", "not_sent"),
    ("already_billed", "not_sent"), ("long_context", "not_sent"), ("outcome_unresolved", "not_sent"),
    ("budget", "not_sent"), ("ledger_busy", "not_sent"),
])
def test_h3_outcome_of_table(name, expected):
    from archolith_flex.errors import outcome_of

    assert outcome_of(_make(name)) == expected


@pytest.mark.parametrize("name,halts", [
    ("cache_busy", False), ("unresolved_call", False), ("already_billed", False), ("long_context", False),
    ("outcome_unresolved", True), ("budget", True), ("ledger_busy", True),
])
def test_h3_halts_run_flags(name, halts):
    from archolith_flex.exceptions import NotSent

    exc = _make(name)
    assert isinstance(exc, NotSent) and exc.halts_run is halts


def test_h3_cache_cooling_down_is_a_deferred_with_retry_at():
    from archolith_flex.cache import CacheCoolingDown

    exc = CacheCoolingDown(123.0)
    assert isinstance(exc, Deferred) and exc.retry_at == 123.0


def test_h3_cache_cooling_down_defers_in_batch(tmp_path):
    from archolith_flex.cache import CacheCoolingDown

    cp = tmp_path / "cp.jsonl"
    clk = Clock()
    client = FakeClient({"a": [lambda: CacheCoolingDown(1500.0)]})
    summary = run_batch(items("a", "b", max_output_tokens=10), client, cp, workers=1, rates=RATES_B, max_usd=1.0,
                        clock=clk, sleep=clk.sleep, max_defer_wait_s=0)
    assert row_status(cp, "a") == "deferred"
    assert summary.deferred == ["a"]
    assert client.calls == ["a", "b"] and summary.ok == 1 and summary.errors == 0
    assert summary.stopped_reason is None
    assert summary.spent_usd == pytest.approx(cost_usd(usage_from_response(OK), RATES_B))  # only b was charged


def _entry(cache, request):
    return json.loads((cache.directory / (cache.key(request) + ".json")).read_text("utf-8"))


@pytest.mark.parametrize("module,name", [
    ("ledger", "BudgetExceeded"), ("ledger", "OutcomeUnresolved"), ("ledger", "AlreadyBilled"),
    ("ledger", "LongContext"),
])
def test_h3_ledger_refusal_in_cache_is_not_submitted_and_retryable(tmp_path, module, name):
    import importlib

    from archolith_flex.cache import ResponseCache

    cls = getattr(importlib.import_module("archolith_flex." + module), name)
    cache = ResponseCache(tmp_path)

    def refuse():
        raise cls("refused before any send")

    with pytest.raises(cls):
        cache.execute(REQ, refuse)
    assert _entry(cache, REQ)["state"] == "not_submitted"
    result = cache.execute(REQ, lambda: {"ok": 1})
    assert result.response == {"ok": 1} and result.cache_hit is False


REQ = {"model": "m", "input": "cached"}


@pytest.mark.parametrize("module,name", [("cache", "CacheBusy"), ("cache", "UnresolvedCall")])
def test_h3_cache_refusal_in_ledger_releases_reservation(tmp_path, module, name):
    import importlib

    from archolith_flex.ledger import SpendLedger

    cls = getattr(importlib.import_module("archolith_flex." + module), name)
    path = tmp_path / "ledger.json"
    led = SpendLedger(path)

    def refuse(request):
        raise cls("refused before any send")

    with pytest.raises(cls):
        led.send(req(1), refuse, RATES)
    assert led.pending() == []
    assert not any(r.get("state") == "pending" for r in ledger_rows(path).values())
    assert led.send(req(2), ok, RATES) == RESPONSE  # not blocked


def test_h3_cache_as_client_send_survives_raw_capacity_429(tmp_path):
    from archolith_flex.cache import ResponseCache

    cache = ResponseCache(tmp_path)
    provider_calls = []

    def provider(request):
        provider_calls.append(1)
        if len(provider_calls) == 1:
            raise Cap429()
        return {"status": "completed"}

    client, sleeps = _client(lambda request: cache.execute(request, lambda: provider(request)).response)
    assert client.call(REQ) == {"status": "completed"}
    assert len(provider_calls) == 2 and len(sleeps) == 1


def test_h3_billed_tier_mismatch_through_cache_is_refused_and_never_resent(tmp_path):
    from archolith_flex.cache import ResponseCache, UnresolvedCall

    cache = ResponseCache(tmp_path)
    billed = {"service_tier": "default", "usage": {"input_tokens": 10, "output_tokens": 5}}

    def mismatch():
        raise TierMismatch("tier", billed)

    with pytest.raises(TierMismatch):
        cache.execute(REQ, mismatch)
    entry = _entry(cache, REQ)
    assert entry["state"] == "refused" and entry["response"] == billed
    with pytest.raises(UnresolvedCall):
        cache.execute(REQ, lambda: pytest.fail("must not resend a billed request"))


@pytest.mark.parametrize("name", ["already_billed", "long_context"])
def test_h3_batch_continues_after_non_halting_refusal(tmp_path, name):
    cp = tmp_path / "cp.jsonl"
    client = FakeClient({"a": [lambda: _make(name)]})
    summary = run_batch(items("a", "b", "c", max_output_tokens=10), client, cp, workers=1, rates=RATES_B,
                        max_usd=1.0)
    assert client.calls == ["a", "b", "c"]
    assert summary.errors == 1 and summary.ok == 2
    assert summary.stopped_reason is None
    # a not-sent refusal charges nothing: only b and c are paid for
    assert summary.spent_usd == pytest.approx(2 * cost_usd(usage_from_response(OK), RATES_B))
    assert row_status(cp, "a") == "error"


@pytest.mark.parametrize("name", ["outcome_unresolved", "budget", "ledger_busy"])
def test_h3_batch_halts_on_halting_refusal_without_charge(tmp_path, name):
    cp = tmp_path / "cp.jsonl"
    client = FakeClient({"a": [lambda: _make(name)]})
    summary = run_batch(items("a", "b", max_output_tokens=10), client, cp, workers=1, rates=RATES_B, max_usd=1.0)
    assert client.calls == ["a"]
    assert summary.stopped_reason is not None
    assert summary.spent_usd == 0.0
    assert row_status(cp, "a") == "error"
    resumed = FakeClient()
    run_batch(items("a", "b", max_output_tokens=10), resumed, cp, workers=1, rates=RATES_B, max_usd=1.0)
    assert resumed.calls == ["a", "b"]  # a not-sent error row is rerun


def test_h3_tier_mismatch_row_is_refused_charged_and_not_rerun(tmp_path):
    cp = tmp_path / "cp.jsonl"
    billed = {"service_tier": "default", "usage": {"input_tokens": 1000, "output_tokens": 100}}
    first = run_batch(items("a"), FakeClient({"a": [TierMismatch("tier", billed)]}), cp, workers=1, rates=RATES)
    assert row_status(cp, "a") == "refused"
    assert first.refused == ["a"]
    assert first.spent_usd == pytest.approx(cost_usd(usage_from_response(billed), RATES))
    second = FakeClient()
    summary = run_batch(items("a"), second, cp, workers=1, rates=RATES)
    assert second.calls == [] and summary.refused == ["a"]


def test_h3_maybe_sent_row_is_uncertain_charged_reservation_and_halts(tmp_path):
    cp = tmp_path / "cp.jsonl"
    client = FakeClient({"a": [timeout_error()]})
    summary = run_batch(items("a", "b", max_output_tokens=10), client, cp, workers=1, rates=RATES_B, max_usd=1.0)
    assert row_status(cp, "a") == "uncertain"
    assert client.calls == ["a"] and summary.stopped_reason is not None
    assert summary.spent_usd == pytest.approx(reservation_usd({"cid": "a", "max_output_tokens": 10}, RATES_B))


# ------------------------------------------------------------------------------------------------- H4

def test_h4_unserializable_response_is_uncertain_and_run_continues(tmp_path):
    cp = tmp_path / "cp.jsonl"
    weird = {"x": object()}
    client = FakeClient({"a": [weird]})
    summary = run_batch(items("a", "b", "c"), client, cp, workers=1)
    assert client.calls == ["a", "b", "c"]
    assert summary.results["a"] is weird  # in-memory response kept
    assert summary.ok >= 2
    a_row = [r for r in cp_rows(cp) if r["custom_id"] == "a"][-1]
    assert a_row["status"] == "uncertain" and a_row["label"] == "unserializable_response"
    assert a_row["response"] is None
    second = FakeClient()
    resumed = run_batch(items("a", "b", "c"), second, cp, workers=1)
    assert "a" not in second.calls and "a" in resumed.uncertain


def test_h4_checkpoint_write_failure_stops_cleanly_and_resume_holds_item(tmp_path, monkeypatch):
    cp = tmp_path / "cp.jsonl"
    real_open = builtins.open
    state = {"fail": False}

    def fake_open(file, mode="r", *args, **kwargs):
        if state["fail"] and str(file) == str(cp) and str(mode).startswith("a"):
            raise OSError("disk full")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    client = FakeClient({"a": [lambda: (state.__setitem__("fail", True), OK)[1]]})
    summary = run_batch(items("a", "b", "c"), client, cp, workers=1)  # must return, not raise
    state["fail"] = False
    assert summary.stopped_reason == "checkpoint_write_failed"
    assert client.calls == ["a"]
    second = FakeClient()
    resumed = run_batch(items("a", "b", "c"), second, cp, workers=1)
    assert "a" not in second.calls and "a" in resumed.uncertain
    assert set(second.calls) == {"b", "c"}


# ------------------------------------------------------------------------------------------------- H5

class SlowClient:
    """Each call sleeps `duration`; tracks started, finished and currently in-flight calls."""

    def __init__(self, duration, first_interrupt_on_start=1, extra=None):
        self.duration = duration
        self.interrupt_on = first_interrupt_on_start
        self.extra = extra
        self.lock = threading.Lock()
        self.started, self.finished, self.inflight = [], [], 0
        self.timer = None

    def call(self, request):
        with self.lock:
            self.started.append(request["cid"])
            n = len(self.started)
            self.inflight += 1
        if n == self.interrupt_on:
            if self.extra is not None:
                self.timer = threading.Timer(self.extra, _thread.interrupt_main)
                self.timer.start()
            _thread.interrupt_main()
        time.sleep(self.duration)
        with self.lock:
            self.finished.append(request["cid"])
            self.inflight -= 1
        return OK


def run_interrupted(cp, client, workers=2, n=10):
    raised, snapshot = None, None
    try:
        run_batch(items(*[f"i{k}" for k in range(n)]), client, cp, workers=workers)
        time.sleep(0.4)  # flush an interrupt that was still pending
    except KeyboardInterrupt as error:
        raised = error
    finally:
        with client.lock:
            snapshot = (len(client.started), len(client.finished), client.inflight)
        if client.timer is not None:
            client.timer.cancel()
            client.timer.join()
    return raised, snapshot


def test_h5_interrupt_drains_in_flight_calls_and_starts_no_new_work(tmp_path):
    client = SlowClient(0.15)
    raised, (started, finished, inflight) = run_interrupted(tmp_path / "cp.jsonl", client)
    time.sleep(1.5)  # let any (buggy) straggler workers finish before asserting on the totals
    assert raised is not None
    assert inflight == 0 and started == finished  # nothing was still running when run_batch raised
    assert len(client.started) < 10


def test_h5_second_interrupt_during_drain_still_waits_for_in_flight_calls(tmp_path):
    client = SlowClient(0.6, extra=0.3)  # second interrupt lands while the drain is in progress
    raised, (started, finished, inflight) = run_interrupted(tmp_path / "cp.jsonl", client)
    time.sleep(1.5)
    assert raised is not None
    assert inflight == 0 and started == finished
    assert len(client.started) < 10


def test_h5_checkpoint_lock_is_free_after_interrupt(tmp_path):
    cp = tmp_path / "cp.jsonl"
    client = SlowClient(0.15)
    raised, _ = run_interrupted(cp, client)
    time.sleep(1.5)
    assert raised is not None
    after = FakeClient()
    summary = run_batch(items("i0", "i1"), after, cp, workers=1)  # would raise CheckpointBusy if still locked
    assert summary.total == 2


# ------------------------------------------------------------------------------------------------- H6

def _expected_reservation(request, cap, *, mult=1, extra=0, rates=RATES):
    size = len(json.dumps(request, ensure_ascii=False).encode("utf-8"))
    rate = max(rates.input, rates.cached_input, rates.cache_write_30m or 0, rates.cache_write_12h or 0)
    return (size * rate + extra * rate + cap * mult * rates.output) / 1e6


def test_h6_larger_max_tokens_beats_smaller_default():
    request = {"input": "x", "max_tokens": 5000}
    assert reservation_usd(request, RATES, 10) == pytest.approx(_expected_reservation(request, 5000))


def test_h6_output_cap_precedence():
    request = {"input": "x", "max_completion_tokens": 200, "max_tokens": 5000}
    assert reservation_usd(request, RATES, 10) == pytest.approx(_expected_reservation(request, 200))
    request = {"input": "x", "max_output_tokens": 300, "max_completion_tokens": 200, "max_tokens": 5000}
    assert reservation_usd(request, RATES, 10) == pytest.approx(_expected_reservation(request, 300))


def test_h6_n_multiplies_output_term():
    request = {"input": "x", "max_output_tokens": 1000, "n": 4}
    assert reservation_usd(request, RATES) == pytest.approx(_expected_reservation(request, 1000, mult=4))


SERVER_SIDE = {
    "previous_response_id": {"input": "x", "max_output_tokens": 10, "previous_response_id": "resp_1"},
    "conversation": {"input": "x", "max_output_tokens": 10, "conversation": "conv_1"},
    "hosted_tool": {"input": "x", "max_output_tokens": 10, "tools": [{"type": "web_search"}]},
    "input_image": {"max_output_tokens": 10,
                    "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "http://x/y"}]}]},
}


@pytest.mark.parametrize("case", sorted(SERVER_SIDE))
def test_h6_server_side_input_requires_extra_input_tokens(case):
    request = SERVER_SIDE[case]
    with pytest.raises(ValueError, match="extra_input_tokens"):
        reservation_usd(request, RATES)
    got = reservation_usd(request, RATES, extra_input_tokens=50_000)
    assert got == pytest.approx(_expected_reservation(request, 10, extra=50_000))


def test_h6_function_tool_needs_no_extra_input_tokens():
    request = {"input": "x", "max_output_tokens": 10, "tools": [{"type": "function", "name": "f"}]}
    assert reservation_usd(request, RATES) == pytest.approx(_expected_reservation(request, 10))


def test_h6_ledger_rejects_server_side_input_without_extra_and_accepts_with_it(tmp_path):
    from archolith_flex.ledger import SpendLedger

    path = tmp_path / "ledger.json"
    request = {"input": "x", "max_output_tokens": 10, "previous_response_id": "resp_1"}
    with pytest.raises(ValueError, match="extra_input_tokens"):
        SpendLedger(path).send(request, never, RATES)
    assert not path.exists() or ledger_rows(path) == {}
    assert SpendLedger(path, extra_input_tokens=1000).send(request, ok, RATES) == RESPONSE


def test_h6_batch_with_max_usd_rejects_server_side_item_before_any_send(tmp_path):
    cp = tmp_path / "cp.jsonl"
    client = FakeClient()
    with pytest.raises(ValueError, match="extra_input_tokens"):
        run_batch([("a", {"cid": "a", "max_output_tokens": 10}),
                   ("b", {"cid": "b", "max_output_tokens": 10, "previous_response_id": "resp_1"})],
                  client, cp, workers=1, rates=RATES_B, max_usd=1.0)
    assert client.calls == []


def test_h6_batch_accepts_server_side_item_with_extra_input_tokens(tmp_path):
    cp = tmp_path / "cp.jsonl"
    client = FakeClient()
    summary = run_batch([("a", {"cid": "a", "max_output_tokens": 10, "previous_response_id": "resp_1"})],
                        client, cp, workers=1, rates=RATES_B, max_usd=1.0, extra_input_tokens=1000)
    assert client.calls == ["a"] and summary.ok == 1


def test_h6_batch_stops_new_work_when_settled_cost_passes_max_usd(tmp_path):
    cp = tmp_path / "cp.jsonl"
    big = {"status": "completed", "usage": {"input_tokens": 1_000_000, "output_tokens": 0}}  # $1.00 at RATES_B
    client = FakeClient({"a": [big]})
    summary = run_batch(items("a", "b", "c", max_output_tokens=10), client, cp, workers=1, rates=RATES_B,
                        max_usd=0.5)
    assert client.calls == ["a"]
    assert summary.stopped_reason == "max_usd exceeded"
    assert summary.spent_usd == pytest.approx(1.0)


# ------------------------------------------------- orchestrator adversarial review (same bug classes)

def test_h1_retried_uncertain_call_that_then_stops_on_capacity_stays_uncertain():
    # retry_uncertain resent a timed-out (maybe billed) call; the resend then exhausts capacity. The call as a whole
    # may still have been billed, so it must end UncertainOutcome, never a resendable Stopped.
    from archolith_flex.client import FlexClient
    from archolith_flex.policy import RetryPolicy
    outcomes = [ReadTimeout("t"), Cap429("c")]

    def send(request):
        raise outcomes.pop(0)

    policy = RetryPolicy(jitter=False, retry_uncertain=True, capacity_attempts=1)
    with pytest.raises(UncertainOutcome):
        FlexClient(send, policy=policy, sleep=lambda s: None).call({})


def test_h1_retried_uncertain_call_that_then_defers_stays_uncertain():
    from archolith_flex.client import FlexClient
    from archolith_flex.policy import RetryPolicy

    class LongCap429(Cap429):
        def __init__(self):
            super().__init__("c")
            self.headers = {"retry-after": "300"}

    outcomes = [ReadTimeout("t"), LongCap429()]

    def send(request):
        raise outcomes.pop(0)

    policy = RetryPolicy(jitter=False, retry_uncertain=True, defer_over_s=60)
    with pytest.raises(UncertainOutcome) as raised:
        FlexClient(send, policy=policy, sleep=lambda s: None).call({})
    assert not isinstance(raised.value, Deferred)


def test_h3_cache_failure_after_send_returned_is_never_classified_not_sent(tmp_path, monkeypatch):
    # The reply arrived (billed); writing it fails with an exception that classify would call a 400. The entry must
    # not become resendable.
    from archolith_flex import cache as cache_module
    from archolith_flex.cache import ResponseCache, UnresolvedCall

    class Looks400(Exception):
        status_code = 400

    real = cache_module.atomic_json

    def flaky(path, value):
        if isinstance(value, dict) and value.get("state") == "returned":
            raise Looks400("disk")
        return real(path, value)

    monkeypatch.setattr(cache_module, "atomic_json", flaky)
    cache = ResponseCache(tmp_path / "c")
    sends = []
    from archolith_flex.exceptions import UnrecordedResponse
    from archolith_flex.errors import outcome_of

    with pytest.raises(UnrecordedResponse) as err:  # redesign (N16): billed, carries the reply
        cache.execute({"q": 1}, lambda: sends.append(1) or {"ok": True})
    assert outcome_of(err.value) == "billed" and err.value.response == {"ok": True}
    assert isinstance(err.value.__cause__, Looks400)
    monkeypatch.setattr(cache_module, "atomic_json", real)
    with pytest.raises(UnresolvedCall):
        cache.execute({"q": 1}, lambda: sends.append(1) or {"ok": True})
    assert sends == [1]


def test_h5_interrupt_while_starting_workers_waits_for_the_started_one(tmp_path, monkeypatch):
    from archolith_flex import batch as batch_module
    from concurrent.futures import ThreadPoolExecutor
    started, finished = [], []

    class Slow:
        def call(self, request):
            started.append(request["cid"])
            time.sleep(0.3)
            finished.append(request["cid"])
            return OK

    class InterruptingPool(ThreadPoolExecutor):
        submits = 0

        def submit(self, fn, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            InterruptingPool.submits += 1
            if InterruptingPool.submits == 1:
                deadline = time.monotonic() + 5
                while not started and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert started, "worker never started its call"
                raise KeyboardInterrupt  # the first worker is mid-call and not yet tracked
            return future

    monkeypatch.setattr(batch_module, "ThreadPoolExecutor", InterruptingPool)
    with pytest.raises(KeyboardInterrupt):
        run_batch(items("a", "b", "c"), Slow(), tmp_path / "cp.jsonl", workers=3)
    assert started == finished  # nothing still sending once run_batch has left the checkpoint lock
