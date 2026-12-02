"""Counterexamples for the open re-audit findings (remediation plan 2026-11-10, base 3821cc5).

Plan: .agent/plans/archolith-flex-open-findings-remediation-plan-2026-11-10.md (with its advisor amendment).
New API names are imported inside each test so one missing name fails only that test. Tests marked GUARD pass at
the baseline on purpose: they pin behaviour a fix could break. Every thread wait and sleep here is bounded.
"""
import asyncio
import json
import os
import threading
import time

import httpx
import pytest

from archolith_flex.batch import run_batch
from archolith_flex.cache import ResponseCache, request_key
from archolith_flex.client import AsyncFlexClient, FlexClient
from archolith_flex.cost import Rates, cost_usd, reservation_usd, usage_from_response
from archolith_flex.errors import FlexHTTPError
from archolith_flex.exceptions import Deferred, ErrorInfo, Kind, NotSent, Stopped, TierMismatch, UncertainOutcome
from archolith_flex.ledger import LedgerBusy, OutcomeUnresolved, SpendLedger
from archolith_flex.policy import RetryPolicy

RATES = Rates(input=1.0, cached_input=0.1, output=2.0)
HTTP_REQ = httpx.Request("POST", "https://api.openai.com/v1/responses")
RESP = {"id": "r1", "status": "completed", "usage": {"input_tokens": 1, "output_tokens": 2}}
BILLED = {"status": "completed", "service_tier": "flex", "usage": {"input_tokens": 100, "output_tokens": 10}}
LEDGER_REQ = {"input": "hi", "max_output_tokens": 100}


class Counting:
    """Batch client double: records every call and returns `response` (or raises it when it is an exception)."""

    def __init__(self, response=RESP, delay=0.0):
        self.calls = []
        self.response = response
        self.delay = delay
        self.lock = threading.Lock()

    def call(self, request):
        with self.lock:
            self.calls.append(request.get("cid"))
        if self.delay:
            time.sleep(self.delay)
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def result_row(request, *, status="ok", response=RESP, attempt_id="a1", label=None, pin=None, cid="a"):
    row = {"custom_id": cid, "request_hash": request_key(request), "pin": pin, "attempt_id": attempt_id,
           "status": status, "response": response if status == "ok" else None, "cost_usd": None, "label": label,
           "retry_at": None}
    if attempt_id is None:
        del row["attempt_id"]  # a 0.1.0 row
    return row


def marker(request, attempt_id="m1", pin=None, cid="a"):
    return {"custom_id": cid, "attempt_id": attempt_id, "request_hash": request_key(request), "pin": pin}


def attempts_of(cp):
    return cp.with_name(cp.name + ".attempts")


def timeout_then_ok_send(failures):
    calls = []

    def send(request):
        calls.append(1)
        if len(calls) <= failures:
            raise httpx.ReadTimeout("read timed out", request=HTTP_REQ)
        return dict(BILLED)

    return send, calls


def uncertain_client(send):
    return FlexClient(send, sleep=lambda s: None,
                      policy=RetryPolicy(retry_uncertain=True, jitter=False))


def ledger_row(ledger, request):
    return json.loads(ledger.path.read_text("utf-8"))[ledger.day()][request_key(request)]


# ------------------------------------------------------------------------------- 1. resume truth table

REQ_A = {"cid": "a"}
REQ_V1 = {"cid": "a", "v": 1}
REQ_V2 = {"cid": "a", "v": 2}
R1 = {"id": "v1", "status": "completed", "usage": {"input_tokens": 1, "output_tokens": 1}}
R2 = {"id": "v2", "status": "completed", "usage": {"input_tokens": 2, "output_tokens": 2}}

# id: (checkpoint rows, attempt markers, request run now, pin, rerun, sends expected, loaded as done, done result)
TRUTH = {
    "ok-dict-is-done": ([result_row(REQ_A)], [], REQ_A, None, (), 0, True, RESP),
    "ok-non-dict-held": ([result_row(REQ_A, response="plain text")], [], REQ_A, None, (), 0, False, None),
    "uncertain-held": ([result_row(REQ_A, status="uncertain", label="timeout")], [], REQ_A, None, (), 0, False, None),
    "refused-held": ([result_row(REQ_A, status="refused", label="TierMismatch")], [], REQ_A, None, (), 0, False,
                     None),
    "010-error-timeout-held": ([result_row(REQ_A, status="error", attempt_id=None, label="timeout")], [], REQ_A,
                               None, (), 0, False, None),
    "010-error-server-held": ([result_row(REQ_A, status="error", attempt_id=None, label="server, status=500")],
                              [], REQ_A, None, (), 0, False, None),
    "010-error-capacity-rerun": ([result_row(REQ_A, status="error", attempt_id=None,
                                             label="capacity, status=429")], [], REQ_A, None, (), 1, False, None),
    "010-error-bad-request-rerun": ([result_row(REQ_A, status="error", attempt_id=None,
                                                label="bad_request, status=400")], [], REQ_A, None, (), 1, False,
                                    None),
    "open-marker-held": ([], [marker(REQ_A)], REQ_A, None, (), 0, False, None),
    "bn7-uncertain-pinA-then-ok-pinB-held": (
        [result_row(REQ_A, status="uncertain", label="timeout", pin="A", attempt_id="a1"),
         result_row(REQ_A, pin="B", attempt_id="a2")], [], REQ_A, "A", (), 0, False, None),
    "bn7-ok-v1-then-ok-v2-run-v1-done": (
        [result_row(REQ_V1, response=R1, attempt_id="a1"), result_row(REQ_V2, response=R2, attempt_id="a2")], [],
        REQ_V1, None, (), 0, True, R1),
    "rerun-open-attempt-sent-once": ([], [marker(REQ_A)], REQ_A, None, ("a",), 1, False, None),
}


@pytest.mark.parametrize("case", list(TRUTH), ids=list(TRUTH))
def test_resume_truth_table(tmp_path, case):
    rows, markers, run_request, pin, rerun, sends, loaded_done, expected_result = TRUTH[case]
    cp = tmp_path / "cp.jsonl"
    write_jsonl(cp, rows)
    if markers:
        write_jsonl(attempts_of(cp), markers)
    client = Counting()
    summary = run_batch([("a", run_request)], client, cp, workers=1, pin=pin, rerun=rerun)
    assert len(client.calls) == sends
    assert summary.done == (1 if loaded_done or sends == 1 else 0)
    if loaded_done:
        assert summary.results["a"] == expected_result
    elif sends == 0:
        assert "a" in summary.uncertain + summary.refused


def test_bn19_rerun_that_halts_before_sending_keeps_item_held(tmp_path):
    cp = tmp_path / "cp.jsonl"
    write_jsonl(attempts_of(cp), [marker(REQ_A_CAPPED)])
    first = Counting()
    run_batch([("a", REQ_A_CAPPED)], first, cp, workers=1, rates=RATES, max_usd=1e-9, rerun=["a"])
    assert first.calls == []  # the item never fit the cap, so the rerun never started
    second = Counting()
    summary = run_batch([("a", REQ_A_CAPPED)], second, cp, workers=1)
    assert second.calls == []
    assert summary.uncertain == ["a"]


REQ_A_CAPPED = {"cid": "a", "max_output_tokens": 1000}


def test_bn19_and_bn26b_rerun_then_successful_send_is_done_next_run(tmp_path):
    """GUARD for the resolves marker: after the rerun attempt has a result row, the next run treats it as done."""
    cp = tmp_path / "cp.jsonl"
    write_jsonl(attempts_of(cp), [marker(REQ_A)])
    first = Counting()
    run_batch([("a", REQ_A)], first, cp, workers=1, rerun=["a"])
    assert first.calls == ["a"]
    second = Counting()
    summary = run_batch([("a", REQ_A)], second, cp, workers=1)
    assert second.calls == []
    assert summary.done == 1 and summary.uncertain == []


def test_bn26a_open_marker_for_different_request_hash_does_not_hold(tmp_path):
    """GUARD (mutant): a marker for another request hash must not hold this item."""
    cp = tmp_path / "cp.jsonl"
    write_jsonl(attempts_of(cp), [marker(REQ_V1)])
    client = Counting()
    summary = run_batch([("a", REQ_V2)], client, cp, workers=1)
    assert client.calls == ["a"]
    assert summary.uncertain == []


# --------------------------------------------------------------------------------------------- 2. A-N11

def test_an11_ledger_charges_extra_reservation_for_resent_maybe_billed_attempt(tmp_path):
    send, calls = timeout_then_ok_send(1)
    ledger = SpendLedger(tmp_path / "l.json")
    ledger.send(LEDGER_REQ, uncertain_client(send).call, RATES)
    assert len(calls) == 2
    row = ledger_row(ledger, LEDGER_REQ)
    ceiling = reservation_usd(LEDGER_REQ, RATES)
    actual = cost_usd(usage_from_response(BILLED), RATES)
    assert row.get("unconfirmed_attempts") == 1
    assert row["cost"] == pytest.approx(actual + ceiling)


def test_an11_batch_spent_includes_extra_reservation(tmp_path):
    send, calls = timeout_then_ok_send(1)
    request = {"cid": "a", "max_output_tokens": 100}
    reserved = reservation_usd(request, RATES)
    actual = cost_usd(usage_from_response(BILLED), RATES)
    cp = tmp_path / "cp.jsonl"
    summary = run_batch([("a", request)], uncertain_client(send), cp, workers=1, rates=RATES, max_usd=100 * reserved)
    assert len(calls) == 2 and summary.ok == 1
    assert summary.spent_usd == pytest.approx(actual + reserved)
    assert read_jsonl(cp)[-1].get("unconfirmed_attempts") == 1


def test_an11_failure_after_two_resent_timeouts_keeps_two_ceilings_pending(tmp_path):
    send, calls = timeout_then_ok_send(99)  # timeout, timeout, timeout -> UncertainOutcome at server_attempts=3
    ledger = SpendLedger(tmp_path / "l.json")
    with pytest.raises(UncertainOutcome):
        ledger.send(LEDGER_REQ, uncertain_client(send).call, RATES)
    assert len(calls) == 3
    row = ledger_row(ledger, LEDGER_REQ)
    assert row["state"] == "pending"
    # Three sends, each may have been billed: n counts maybe-billed sends (3), not resends (2). Plan amended.
    assert row["reserved"] == pytest.approx(3 * reservation_usd(LEDGER_REQ, RATES))


def test_an11_nested_context_value_is_preserved_not_double_counted(tmp_path):
    from archolith_flex.client import uncertain_attempts

    send, _ = timeout_then_ok_send(1)
    ledger = SpendLedger(tmp_path / "l.json")
    token = uncertain_attempts.set(7)
    try:
        ledger.send(LEDGER_REQ, uncertain_client(send).call, RATES)
        after = uncertain_attempts.get()
    finally:
        uncertain_attempts.reset(token)
    assert after == 7 + 1
    assert ledger_row(ledger, LEDGER_REQ)["unconfirmed_attempts"] == 1  # the prior 7 is not this send's


# --------------------------------------------------------------------------------------------- 3. B-N3

def test_bn3_tier_mismatch_reply_is_kept_in_checkpoint_and_results(tmp_path):
    reply = {"id": "x", "status": "completed", "service_tier": "default",
             "usage": {"input_tokens": 5, "output_tokens": 5}}
    cp = tmp_path / "cp.jsonl"
    summary = run_batch([("a", REQ_A)], Counting(TierMismatch("wrong tier", reply)), cp, workers=1)
    assert summary.refused == ["a"]
    assert summary.results.get("a") == reply
    assert read_jsonl(cp)[-1]["status"] == "refused"
    assert read_jsonl(cp)[-1]["response"] == reply


# --------------------------------------------------------------------------------------------- 4. B-N6

def test_bn6_inflight_reservations_do_not_block_run_when_real_cost_is_lower(tmp_path):
    items = [(f"i{k}", {"cid": f"i{k}", "max_output_tokens": 1000}) for k in range(6)]
    reserved = reservation_usd(items[0][1], RATES)
    free = {"status": "completed", "usage": {"input_tokens": 0, "output_tokens": 0}}
    client = Counting(free, delay=0.1)
    summary = run_batch(items, client, tmp_path / "cp.jsonl", workers=3, rates=RATES, max_usd=2.5 * reserved)
    assert summary.ok == 6
    assert summary.skipped_budget == 0
    assert len(client.calls) == 6


# --------------------------------------------------------------------------------------------- 5. B-N8

def test_bn8_corrupt_ledger_is_reported_by_first_send_not_constructor(tmp_path):
    path = tmp_path / "l.json"
    path.write_text("{not json", encoding="utf-8")
    ledger = SpendLedger(path)  # must not raise
    sent = []
    with pytest.raises(NotSent) as info:
        ledger.send(LEDGER_REQ, lambda r: sent.append(1) or dict(BILLED), RATES)
    assert info.value.halts_run is True
    assert sent == []


def test_bn8_atomic_json_retries_replace_on_permission_error(tmp_path, monkeypatch):
    from archolith_flex import cache

    real, attempts = os.replace, []

    def flaky(src, dst):
        attempts.append(1)
        if len(attempts) <= 2:
            raise PermissionError(13, "file in use")
        return real(src, dst)

    monkeypatch.setattr(cache.os, "replace", flaky)
    target = tmp_path / "out.json"
    cache.atomic_json(target, {"a": 1})
    assert json.loads(target.read_text("utf-8")) == {"a": 1}
    assert len(attempts) == 3


# -------------------------------------------------------------------------------------------- 6. B-N16

def capacity_429():
    return FlexHTTPError(429, body={"error": {"code": "flex_unavailable"}})


def test_bn16_set_cancel_ends_client_call_with_cancelled_not_sent_halting():
    from archolith_flex import Cancelled

    cancel, calls = threading.Event(), []

    def send(request):
        calls.append(1)
        cancel.set()
        raise capacity_429()

    client = FlexClient(send, cancel=cancel, policy=RetryPolicy(jitter=False))  # default sleep: 15 s backoff
    started = time.monotonic()
    with pytest.raises(Cancelled) as info:
        client.call({})
    assert time.monotonic() - started < 1.5
    assert len(calls) == 1
    assert isinstance(info.value, NotSent) and info.value.halts_run is True


def test_bn16_cancel_after_maybe_billed_attempt_is_uncertain_not_cancelled():
    cancel, calls = threading.Event(), []

    def send(request):
        calls.append(1)
        cancel.set()
        raise httpx.ReadTimeout("read timed out", request=HTTP_REQ)

    client = FlexClient(send, cancel=cancel, policy=RetryPolicy(retry_uncertain=True, jitter=False))
    with pytest.raises(UncertainOutcome):
        client.call({})
    assert len(calls) == 1


def test_bn16_batch_cancel_stops_client_backoff_promptly(tmp_path):
    from archolith_flex import Cancelled  # noqa: F401 - exported name is part of the contract

    cancel, calls = threading.Event(), []

    def send(request):
        calls.append(1)
        raise capacity_429()

    client = FlexClient(send, cancel=cancel, policy=RetryPolicy(jitter=False))
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    started = time.monotonic()
    try:
        summary = run_batch([("a", REQ_A)], client, tmp_path / "cp.jsonl", workers=1, cancel=cancel)
    finally:
        timer.cancel()
    assert time.monotonic() - started < 1.5
    assert len(calls) <= 2  # at most one send after the event was set (in fact the one before it)
    assert summary.stopped_reason is not None and summary.ok == 0


def test_bn16_async_client_cancel_stops_between_attempts():
    cancel, calls = threading.Event(), []

    async def send(request):
        calls.append(1)
        cancel.set()
        raise capacity_429()

    async def no_wait(seconds):
        return None

    from archolith_flex import Cancelled

    client = AsyncFlexClient(send, cancel=cancel, sleep=no_wait, policy=RetryPolicy(jitter=False))
    with pytest.raises(Cancelled):
        asyncio.run(asyncio.wait_for(client.call({}), 2))
    assert len(calls) == 1


class FarDeferral:
    """Defers once, 3 s out; a second call (the wait was not cut short) succeeds, so a test can never loop."""

    def __init__(self):
        self.calls = 0

    def call(self, request):
        self.calls += 1
        if self.calls > 1:
            return RESP
        raise Deferred("wait", retry_at=time.time() + 3)


def test_bn16_interrupt_wakes_default_deferral_wait(tmp_path):
    import _thread

    timer = threading.Timer(0.3, _thread.interrupt_main)
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            run_batch([("a", REQ_A)], FarDeferral(), tmp_path / "cp.jsonl", workers=1)
    finally:
        timer.cancel()
    assert time.monotonic() - started < 1.5  # baseline sleeps the full 3 s


def test_bn16_cancel_event_wakes_default_deferral_wait(tmp_path):
    """Spec is ambiguous whether a caller's cancel event also wakes the batch's own wait (see report)."""
    cancel = threading.Event()
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    started = time.monotonic()
    try:
        run_batch([("a", REQ_A)], FarDeferral(), tmp_path / "cp.jsonl", workers=1, cancel=cancel)
    finally:
        timer.cancel()
    assert time.monotonic() - started < 1.5


# -------------------------------------------------------------------------------------------- 7. B-N25

def test_bn25_forget_refuses_refused_entry_unless_forced_and_reply_is_readable(tmp_path):
    cache = ResponseCache(tmp_path / "c")
    reply = {"id": "billed", "service_tier": "default", "usage": {"input_tokens": 1, "output_tokens": 1}}
    request = {"input": "x"}

    def send():
        raise TierMismatch("wrong tier", reply)

    with pytest.raises(TierMismatch):
        cache.execute(request, send)
    key = cache.key(request)
    with pytest.raises(ValueError):
        cache.forget(key)
    assert dict(cache.entries())[key] == "refused"
    assert cache.stored_response(key) == reply
    assert cache.forget(key, force=True) is True
    assert key not in dict(cache.entries())


# -------------------------------------------------------------------------------------------- 8. B-N11

@pytest.mark.parametrize("bad", ["ab", b"ab"], ids=["str", "bytes"])
def test_bn11_rerun_as_str_or_bytes_is_a_type_error(tmp_path, bad):
    client = Counting()
    with pytest.raises(TypeError):
        run_batch([("a", REQ_A), ("b", {"cid": "b"})], client, tmp_path / "cp.jsonl", workers=1, rerun=bad)
    assert client.calls == []


# -------------------------------------------------------------------------------------------- 9. B-N12

def test_bn12_system_exit_in_a_worker_halts_other_workers_and_propagates(tmp_path):
    items = [(f"i{k}", {"cid": f"i{k}"}) for k in range(24)]
    calls, lock = [], threading.Lock()

    class Exiting:
        def call(self, request):
            with lock:
                calls.append(request["cid"])
                first = len(calls) == 1
            if first:
                raise SystemExit(3)
            time.sleep(0.05)
            return RESP

    with pytest.raises(SystemExit):
        run_batch(items, Exiting(), tmp_path / "cp.jsonl", workers=3)
    assert len(calls) <= 6  # three in flight at most; nothing new started after the exit


# ------------------------------------------------------------------------------------------- 10. B-N13

SURROGATE_REPLY = {"status": "completed", "text": "\ud800", "usage": {"input_tokens": 1, "output_tokens": 1}}


def test_bn13_lone_surrogate_reply_is_recorded_ok_and_reloads_done(tmp_path):
    cp = tmp_path / "cp.jsonl"
    summary = run_batch([("a", REQ_A)], Counting(SURROGATE_REPLY), cp, workers=1)
    assert summary.stopped_reason is None
    assert summary.ok == 1
    assert read_jsonl(cp)[-1]["status"] == "ok"
    again = Counting()
    resumed = run_batch([("a", REQ_A)], again, cp, workers=1)
    assert again.calls == []
    assert resumed.done == 1 and resumed.results["a"]["text"] == "\ud800"


def test_bn13_cache_stores_lone_surrogate_reply_as_returned(tmp_path):
    cache = ResponseCache(tmp_path / "c")
    request = {"input": "x"}
    first = cache.execute(request, lambda: SURROGATE_REPLY)
    assert first.cache_hit is False and first.response["text"] == "\ud800"
    second = cache.execute(request, lambda: pytest.fail("must be served from the cache"))
    assert second.cache_hit is True and second.response["text"] == "\ud800"
    assert dict(cache.entries())[cache.key(request)] == "returned"


def test_bn13_request_key_of_non_ascii_request_is_unchanged_from_baseline():
    """GUARD: ensure_ascii=True must stay at the write sites only, or every cached/ledgered key changes."""
    assert request_key({"input": "héllo ✓"}) == "d6dc3d5327e34ee6b9f091364b1bb3cf17767f2c33498831e06ba4dc8f205bdc"


# ------------------------------------------------------------------------------------------- 11. B-N21

def test_bn21_mutex_wait_is_bounded_by_lock_timeout(tmp_path):
    ledger = SpendLedger(tmp_path / "l.json", lock_timeout_s=0.2)
    held, release, result = threading.Event(), threading.Event(), {}

    def holder():
        with ledger._locked():
            held.set()
            release.wait(1.0)

    def sender():
        started = time.monotonic()
        try:
            ledger.send(LEDGER_REQ, lambda r: dict(BILLED), RATES)
            result["exc"] = None
        except BaseException as error:  # noqa: BLE001
            result["exc"] = error
        result["dt"] = time.monotonic() - started

    hold = threading.Thread(target=holder)
    hold.start()
    assert held.wait(2)
    send = threading.Thread(target=sender)
    send.start()
    send.join(3)
    release.set()
    hold.join(3)
    assert isinstance(result.get("exc"), LedgerBusy)
    assert result["dt"] < 0.5


# ------------------------------------------------------------------------------------------- 12. B-N22

def test_bn22_pending_row_carries_started_at_pid_and_host(tmp_path):
    ledger = SpendLedger(tmp_path / "l.json")
    seen = {}

    def sender(request):
        seen["row"] = ledger_row(ledger, request)
        return dict(BILLED)

    ledger.send(LEDGER_REQ, sender, RATES)
    row = seen["row"]
    assert row["state"] == "pending"
    assert row.get("started_at") is not None
    assert row.get("pid") == os.getpid()
    assert isinstance(row.get("host"), str) and row["host"]


# ------------------------------------------------------------------------------------------- 13. B-N23

def test_bn23_failure_after_pending_row_saved_leaves_no_inflight_entry(tmp_path, monkeypatch):
    from archolith_flex import ledger as ledger_module

    real_factory, used = ledger_module.exclusive_lock, []

    class FlakyExit:
        def __init__(self, real, first):
            self.real, self.first = real, first

        def __enter__(self):
            return self.real.__enter__()

        def __exit__(self, *exc):
            self.real.__exit__(*exc)  # really release the file lock, then fail
            if self.first:
                raise OSError("lock release failed")
            return False

    def factory(*args, **kwargs):
        used.append(1)
        return FlakyExit(real_factory(*args, **kwargs), first=len(used) == 1)

    monkeypatch.setattr(ledger_module, "exclusive_lock", factory)
    ledger = SpendLedger(tmp_path / "l.json")
    sent = []
    with pytest.raises(NotSent):
        ledger.send(LEDGER_REQ, lambda r: sent.append(1) or dict(BILLED), RATES)
    assert sent == []
    assert ledger._inflight == {}


# ------------------------------------------------------------------------------------------- 14. B-N26

def test_bn26c_resolve_does_not_overwrite_row_written_by_another_instance(tmp_path):
    """GUARD (mutant): resolve must work on the file as it is now, not on this instance's construction-time copy."""
    path = tmp_path / "l.json"
    first, second = SpendLedger(path), SpendLedger(path)
    other = {"input": "other", "max_output_tokens": 10}
    second.send(other, lambda r: dict(BILLED), RATES)

    def uncertain(request):
        raise UncertainOutcome("unknown", ErrorInfo(Kind.TIMEOUT, maybe_billed=True))

    with pytest.raises(UncertainOutcome):
        first.send(LEDGER_REQ, uncertain, RATES)
    first.resolve(request_key(LEDGER_REQ), 0.5)
    day = json.loads(path.read_text("utf-8"))[first.day()]
    assert day[request_key(other)]["state"] == "returned"
    assert day[request_key(LEDGER_REQ)] == {"state": "returned", "cost": 0.5, "reserved": 0}


def test_bn26d_two_instances_four_threads_each_lose_no_update(tmp_path):
    """GUARD: 40 distinct sends across two instances on one file all end as returned rows."""
    path = tmp_path / "l.json"
    ledgers = [SpendLedger(path), SpendLedger(path)]
    requests = [{"input": f"r{i}", "max_output_tokens": 10} for i in range(40)]
    errors = []

    def work(ledger, mine):
        for request in mine:
            for _ in range(500):
                try:
                    ledger.send(request, lambda r: dict(BILLED), RATES)
                    break
                except OutcomeUnresolved:  # the other instance's call is in flight: wait for it
                    time.sleep(0.002)
                except BaseException as error:  # noqa: BLE001
                    errors.append(error)
                    return
            else:
                errors.append(RuntimeError("starved"))
                return

    threads = [threading.Thread(target=work, args=(ledgers[n % 2], requests[n::8])) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []
    day = json.loads(path.read_text("utf-8"))[ledgers[0].day()]
    assert {k for k, row in day.items() if row["state"] == "returned"} == {request_key(r) for r in requests}
    assert all(row["state"] == "returned" for row in day.values())


# --- Added by the implementer: mutants that survived the tests above. ---


def test_bn19_rerun_records_release_so_a_not_sent_result_is_not_held_again(tmp_path):
    # Open attempt (crash) -> operator reruns -> that attempt is refused as not sent -> the next run may retry it.
    # Without the release record in the new attempt marker, the old open marker would hold the item forever.
    req = {"cid": "a"}
    cp = tmp_path / "cp.jsonl"
    write_jsonl(attempts_of(cp), [marker(req)])

    class Refuses:
        def __init__(self, outcome):
            self.outcome, self.calls = outcome, 0

        def call(self, request):
            self.calls += 1
            if isinstance(self.outcome, BaseException):
                raise self.outcome
            return self.outcome

    first = Refuses(Stopped("bad", ErrorInfo(Kind.BAD_REQUEST, status=400)))
    run_batch([("a", req)], first, cp, workers=1, rerun=["a"])
    assert first.calls == 1
    second = Refuses({"ok": True})
    summary = run_batch([("a", req)], second, cp, workers=1)
    assert second.calls == 1 and summary.ok == 1


def test_an11_batch_uncertain_end_charges_each_maybe_billed_send(tmp_path):
    rates = Rates(input=0.0, cached_input=0.0, output=1e6)  # reservation = output cap in USD
    calls = []

    def send(request):
        calls.append(1)
        raise httpx.ReadTimeout("t", request=HTTP_REQ)

    client = FlexClient(send, sleep=lambda s: None,
                        policy=RetryPolicy(jitter=False, retry_uncertain=True, server_attempts=3))
    summary = run_batch([("a", {"cid": "a", "max_output_tokens": 2})], client, tmp_path / "cp.jsonl", workers=1,
                        rates=rates, max_usd=100.0)
    reserved = reservation_usd({"cid": "a", "max_output_tokens": 2}, rates)
    assert len(calls) == 3 and summary.uncertain == ["a"]
    assert summary.spent_usd == pytest.approx(3 * reserved)


# --- Caller-chosen reservation size (A-N11 residual): the caller decides how much a cap reserves. ---


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3"])
def test_reserve_attempts_must_be_a_positive_int(tmp_path, bad):
    with pytest.raises(ValueError):
        SpendLedger(tmp_path / "l.json", reserve_attempts=bad)
    with pytest.raises(ValueError):
        run_batch([("a", {"cid": "a"})], object(), tmp_path / "cp.jsonl", reserve_attempts=bad)


def test_ledger_reserve_attempts_holds_the_cap_before_any_resend(tmp_path):
    ceiling = reservation_usd(LEDGER_REQ, RATES)
    # Room for two single-send reservations, but not for one call reserved at three sends.
    ledger = SpendLedger(tmp_path / "l.json", run_limit_usd=2.5 * ceiling, reserve_attempts=3)
    with pytest.raises(NotSent):
        ledger.send(LEDGER_REQ, lambda r: pytest.fail("sent"), RATES)
    roomy = SpendLedger(tmp_path / "l2.json", run_limit_usd=3.5 * ceiling, reserve_attempts=3)

    def check(request):
        row = json.loads((tmp_path / "l2.json").read_text("utf-8"))
        (pending,) = [r for day in row.values() for r in day.values() if r.get("state") == "pending"]
        assert pending["reserved"] == pytest.approx(3 * ceiling)
        return BILLED

    assert roomy.send(LEDGER_REQ, check, RATES) == BILLED
    assert roomy.run_spent == pytest.approx(cost_usd(usage_from_response(BILLED), RATES))  # charged per send


def test_batch_reserve_attempts_admits_by_the_caller_reservation(tmp_path):
    rates = Rates(input=0.0, cached_input=0.0, output=1e6)
    items = [(f"i{n}", {"cid": f"i{n}", "max_output_tokens": 1}) for n in range(4)]  # 1 USD per send

    class Client:
        def __init__(self):
            self.calls = 0

        def call(self, request):
            self.calls += 1
            return {"status": "completed", "usage": {"input_tokens": 0, "output_tokens": 0}}

    default = Client()
    s1 = run_batch(items, default, tmp_path / "a.jsonl", workers=1, rates=rates, max_usd=2.5)
    assert default.calls == 4 and s1.skipped_budget == 0  # one send reserved at a time; real cost 0
    capped = Client()
    s3 = run_batch(items, capped, tmp_path / "b.jsonl", workers=1, rates=rates, max_usd=2.5, reserve_attempts=3)
    assert capped.calls == 0 and s3.skipped_budget == 4  # 3 USD per item never fits 2.5
