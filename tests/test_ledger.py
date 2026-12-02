import datetime as dt
import json

import pytest

from archolith_flex import ledger as ledger_module
from archolith_flex.cache import request_key
from archolith_flex.cost import Rates
from archolith_flex.exceptions import Deferred, ErrorInfo, Kind, Stopped, UncertainOutcome
from archolith_flex.ledger import (AlreadyBilled, BudgetExceeded, LongContext, OutcomeUnresolved, SpendLedger)

RATES = Rates(input=.05, cached_input=.005, output=.25, cache_write_30m=.0625, cache_write_12h=.125)
RESPONSE = {"usage": {"input_tokens": 1000, "output_tokens": 100}}
EXPECTED_COST = (1000 * .05 + 100 * .25) / 1e6


def req(n=0, **extra):
    return {"model": "m", "input": f"text {n}", "max_output_tokens": 100, **extra}


def ok(request):
    return RESPONSE


def never(request):
    raise AssertionError("sender must not be called")


def rows(path):
    data = json.loads(path.read_text("utf-8"))
    return {key: row for day in data.values() for key, row in day.items()}


def test_crashed_pending_row_blocks_the_next_call(tmp_path):
    path = tmp_path / "ledger.json"
    first = SpendLedger(path)
    def crash(request):
        raise KeyboardInterrupt  # simulates a process dying mid-call: the row stays pending
    with pytest.raises(KeyboardInterrupt):
        first.send(req(1), crash, RATES)
    assert [r["state"] for r in rows(path).values()] == ["pending"]
    with pytest.raises(OutcomeUnresolved):
        SpendLedger(path).send(req(2), never, RATES)


def test_resolve_unblocks(tmp_path):
    path = tmp_path / "ledger.json"
    first = SpendLedger(path)
    with pytest.raises(KeyboardInterrupt):
        first.send(req(1), lambda r: (_ for _ in ()).throw(KeyboardInterrupt()), RATES)
    second = SpendLedger(path)
    second.resolve(request_key(req(1)), 0.001)
    second.send(req(2), ok, RATES)
    assert rows(path)[request_key(req(1))]["cost"] == 0.001


def test_already_billed(tmp_path):
    path = tmp_path / "ledger.json"
    SpendLedger(path).send(req(), ok, RATES)
    with pytest.raises(AlreadyBilled):
        SpendLedger(path).send(req(), never, RATES)


def test_records_exact_cost_and_clears_reservation(tmp_path):
    path = tmp_path / "ledger.json"
    SpendLedger(path).send(req(), ok, RATES)
    row = rows(path)[request_key(req())]
    assert row["state"] == "returned" and row["reserved"] == 0
    assert row["cost"] == pytest.approx(EXPECTED_COST)


def test_refused_but_billed_reply_is_settled_and_does_not_block(tmp_path):
    from archolith_flex.exceptions import IncompleteResponse, TierMismatch
    path = tmp_path / "ledger.json"
    ledger = SpendLedger(path)
    for n, error in enumerate((TierMismatch("tier default", RESPONSE), IncompleteResponse("incomplete", RESPONSE))):
        def refused(request, error=error):
            raise error
        with pytest.raises(type(error)):
            ledger.send(req(n), refused, RATES)
        assert rows(path)[request_key(req(n))] == {"state": "returned", "cost": pytest.approx(EXPECTED_COST),
                                                    "reserved": 0}
    ledger.send(req(9), ok, RATES)  # Not blocked by an unresolved row.


def test_reservation_released_on_deferred_and_non_billed_stopped(tmp_path):
    path = tmp_path / "ledger.json"
    led = SpendLedger(path)
    for exc in (Deferred("w", 1.0, ErrorInfo(Kind.CAPACITY)), Stopped("s", None),
                Stopped("s", ErrorInfo(Kind.AUTH, status=401))):
        def send(request, exc=exc):
            raise exc
        with pytest.raises(type(exc)):
            led.send(req(), send, RATES)
        assert rows(path) == {}
    led.send(req(), ok, RATES)  # no pending row left, key not billed


def test_reservation_kept_on_uncertain_and_billed_stopped(tmp_path):
    for exc in (UncertainOutcome("u", ErrorInfo(Kind.TIMEOUT, maybe_billed=True)),
                Stopped("s", ErrorInfo(Kind.SERVER, maybe_billed=True)), ValueError("x")):
        path = tmp_path / f"{type(exc).__name__}.json"
        def send(request, exc=exc):
            raise exc
        with pytest.raises(type(exc)):
            SpendLedger(path).send(req(), send, RATES)
        row = rows(path)[request_key(req())]
        assert row["state"] == "pending" and row["reserved"] > 0
        with pytest.raises(OutcomeUnresolved):
            SpendLedger(path).send(req(9), never, RATES)


def test_unknown_cost_keeps_reservation(tmp_path):
    path = tmp_path / "ledger.json"
    with pytest.raises(RuntimeError, match="Unknown billing outcome; reservation retained"):
        SpendLedger(path).send(req(), lambda r: {"no": "usage"}, RATES)
    assert rows(path)[request_key(req())]["state"] == "pending"


def test_run_spanning_midnight_books_to_each_day(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    times = iter([dt.datetime(2026, 11, 10, 5, 59, tzinfo=dt.timezone.utc),   # 23:59 on the 9th in Chicago
                  dt.datetime(2026, 11, 10, 6, 1, tzinfo=dt.timezone.utc)])   # 00:01 on the 10th
    class FakeDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return next(times).astimezone(tz)
    monkeypatch.setattr(ledger_module.dt, "datetime", FakeDatetime)
    led = SpendLedger(path, tz="America/Chicago")
    led.send(req(1), ok, RATES)
    led.send(req(2), ok, RATES)
    data = json.loads(path.read_text("utf-8"))
    assert set(data) == {"2026-11-09", "2026-11-10"}
    assert list(data["2026-11-09"]) == [request_key(req(1))]
    assert list(data["2026-11-10"]) == [request_key(req(2))]


def test_limits_none_still_reserves_and_checks_double_billing(tmp_path):
    path = tmp_path / "ledger.json"
    seen = {}
    def peek(request):
        seen.update(rows(path))
        return RESPONSE
    led = SpendLedger(path)
    led.send(req(), peek, RATES)
    assert seen[request_key(req())]["state"] == "pending" and seen[request_key(req())]["reserved"] > 0
    with pytest.raises(AlreadyBilled):
        led.send(req(), never, RATES)


def test_limits_and_long_context(tmp_path):
    path = tmp_path / "ledger.json"
    with pytest.raises(BudgetExceeded):
        SpendLedger(path, run_limit_usd=1e-9).send(req(), never, RATES)
    with pytest.raises(BudgetExceeded):
        SpendLedger(path, daily_limit_usd=1e-9).send(req(), never, RATES)
    assert rows(path) == {} if path.exists() else True
    with pytest.raises(LongContext):
        SpendLedger(path, max_request_bytes=10).send(req(), never, RATES)
    SpendLedger(path, daily_limit_usd=1, run_limit_usd=1).send(req(), ok, RATES)


def test_invalid_limits_rejected(tmp_path):
    with pytest.raises(ValueError):
        SpendLedger(tmp_path / "l.json", daily_limit_usd=0)


def test_charge_pending_settles_crash_leftovers_at_their_reservation(tmp_path):
    path = tmp_path / "ledger.json"
    with pytest.raises(KeyboardInterrupt):
        SpendLedger(path).send(req(1), lambda r: (_ for _ in ()).throw(KeyboardInterrupt()), RATES)
    [reserved] = [r["reserved"] for r in rows(path).values()]
    assert SpendLedger(path).charge_pending() == pytest.approx(reserved)
    [row] = rows(path).values()
    assert row == {"state": "returned", "cost": reserved, "reserved": 0, "charged_at_reservation": True}
    SpendLedger(path).send(req(2), ok, RATES)  # no longer blocked


def test_charge_pending_skips_this_instances_call_in_flight(tmp_path):
    import threading

    ledger = SpendLedger(tmp_path / "ledger.json")
    entered, release = threading.Event(), threading.Event()

    def slow(request):
        entered.set()
        release.wait(5)
        return RESPONSE

    worker = threading.Thread(target=ledger.send, args=(req(1), slow, RATES))
    worker.start()
    assert entered.wait(5)
    assert ledger.charge_pending() == 0.0
    assert [r["state"] for r in rows(tmp_path / "ledger.json").values()] == ["pending"]
    release.set()
    worker.join(5)
    [row] = rows(tmp_path / "ledger.json").values()
    assert row["state"] == "returned" and "charged_at_reservation" not in row


def test_utc_ledger_needs_no_tz_database(tmp_path, monkeypatch):
    # Counterexample: Windows without tzdata has no "UTC" key, and the default ledger failed to open.
    def missing(key):
        raise ledger_module.ZoneInfoNotFoundError(key)
    monkeypatch.setattr(ledger_module, "ZoneInfo", missing)
    led = SpendLedger(tmp_path / "ledger.json")
    assert str(led.zone) == "UTC"
    with pytest.raises(ValueError, match="tzdata"):
        SpendLedger(tmp_path / "other.json", tz="America/Chicago")
