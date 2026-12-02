import asyncio
import json

import pytest

from archolith_flex.batch import run_batch
from archolith_flex.client import AsyncFlexClient, FlexClient, flex_request, served_tier
from archolith_flex.cost import Rates, reservation_usd
from archolith_flex.exceptions import ErrorInfo, Kind, Stopped, TierMismatch
from archolith_flex.ledger import BudgetExceeded, SpendLedger
from archolith_flex.policy import RetryPolicy, decide

from test_client import StatusError

NOW = 1000.0
FB = RetryPolicy(jitter=False, fallback_tier="default", fallback_after_s=60.0)
CAP = ErrorInfo(Kind.CAPACITY)


def cap_error():
    return StatusError(429, code="flex_unavailable")


def resp(tier, **extra):
    return {"status": "completed", "service_tier": tier,
            "usage": {"input_tokens": 1000, "output_tokens": 100}, **extra}


# --- decide ---

def test_fallback_on_elapsed():
    d = decide(FB, CAP, 1, now=NOW + 61, start=NOW)
    assert d.action == "fallback" and d.wait_s == 0.0
    assert decide(FB, CAP, 1, now=NOW + 10, start=NOW).action == "retry"


def test_fallback_on_deadline_miss_and_stop_without_fallback():
    policy = RetryPolicy(jitter=False, fallback_tier="default")
    assert decide(policy, CAP, 1, now=NOW, start=NOW, deadline=NOW + 5).action == "fallback"
    assert decide(RetryPolicy(jitter=False), CAP, 1, now=NOW, deadline=NOW + 5).action == "stop"


def test_fallback_on_exhausted_attempts():
    policy = RetryPolicy(capacity_attempts=2, fallback_tier="default")
    assert decide(policy, CAP, 2, now=NOW, start=NOW).action == "fallback"
    assert decide(RetryPolicy(capacity_attempts=2), CAP, 2, now=NOW).action == "stop"


def test_no_fallback_for_other_kinds_or_maybe_billed():
    late = dict(now=NOW + 999, start=NOW)
    for info in (ErrorInfo(Kind.TIMEOUT), ErrorInfo(Kind.CONNECTION), ErrorInfo(Kind.SERVER, status=500),
                 ErrorInfo(Kind.RATE_LIMIT), ErrorInfo(Kind.CAPACITY, maybe_billed=True)):
        assert decide(FB, info, 1, **late).action != "fallback"
    assert decide(FB, ErrorInfo(Kind.CAPACITY, maybe_billed=True), 1, **late).action == "stop"


def test_no_second_fallback():
    assert decide(FB, CAP, 1, now=NOW + 999, start=NOW, fallen_back=True).action != "fallback"
    assert decide(RetryPolicy(capacity_attempts=1, fallback_tier="default"), CAP, 1, now=NOW,
                  fallen_back=True).action == "stop"


# --- client ---

class Script:
    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, request):
        self.requests.append(request)
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


class Ticker:
    def __init__(self):
        self.t = NOW

    def __call__(self):
        return self.t


def make(cls, send, policy=FB, **kw):
    events, sleeps, clock = [], [], Ticker()

    def sleep(s):
        sleeps.append(s)
        clock.t += s
        if cls is AsyncFlexClient:
            async def _noop():
                return None
            return _noop()

    return cls(send, policy=policy, sleep=sleep, clock=clock, on_event=events.append, **kw), events, sleeps, clock


def test_client_resends_swapped_tier_without_sleep():
    send = Script(cap_error(), resp("default"))
    policy = RetryPolicy(jitter=False, fallback_tier="default", fallback_after_s=0.0)
    client, events, sleeps, clock = make(FlexClient, send, policy)
    request = flex_request({"model": "m"})
    result = client.call(request)
    assert [r["service_tier"] for r in send.requests] == ["flex", "default"]
    assert request["service_tier"] == "flex"  # the caller's dict is untouched
    assert sleeps == []
    assert [e.kind for e in events] == ["fallback", "success"]
    assert events[-1].served_tier == "default" and events[-1].label == "ok"
    assert served_tier(result) == "default"


def test_no_second_fallback_in_client():
    send = Script(cap_error(), cap_error(), cap_error())
    policy = RetryPolicy(jitter=False, capacity_attempts=2, fallback_tier="default")
    client, events, sleeps, _ = make(FlexClient, send, policy)
    with pytest.raises(Stopped):
        client.call({"service_tier": "flex"})
    assert [e.kind for e in events].count("fallback") == 1
    assert [r["service_tier"] for r in send.requests] == ["flex", "flex", "default"]


def test_on_response_tier_rules():
    # No fallback happened: a default-tier answer is a mismatch.
    client, *_ = make(FlexClient, Script(resp("default")))
    with pytest.raises(TierMismatch):
        client.call({"service_tier": "flex"})
    # After fallback: fallback tier and original tier accepted, missing or other tier rejected.
    policy = RetryPolicy(jitter=False, fallback_tier="default", fallback_after_s=0.0)
    client, *_ = make(FlexClient, Script(cap_error(), resp("flex")), policy)
    assert client.call({"service_tier": "flex"})["service_tier"] == "flex"
    client, *_ = make(FlexClient, Script(cap_error(), {"status": "completed"}), policy)
    with pytest.raises(TierMismatch):
        client.call({"service_tier": "flex"})
    client, *_ = make(FlexClient, Script(cap_error(), resp("priority")), policy)
    with pytest.raises(TierMismatch):
        client.call({"service_tier": "flex"})


def test_default_policy_unchanged_in_client():
    send = Script(cap_error(), resp("flex"))
    client, events, sleeps, _ = make(FlexClient, send, RetryPolicy(jitter=False))
    client.call({"service_tier": "flex"})
    assert len(sleeps) == 1 and [e.kind for e in events] == ["retry", "success"]
    assert all(r["service_tier"] == "flex" for r in send.requests)


def test_async_parity():
    policy = RetryPolicy(jitter=False, fallback_tier="default", fallback_after_s=0.0)
    send = Script(cap_error(), resp("default"))
    client, events, sleeps, _ = make(AsyncFlexClient, send, policy)
    result = asyncio.run(client.call({"service_tier": "flex"}))
    assert served_tier(result) == "default" and sleeps == []
    assert [r["service_tier"] for r in send.requests] == ["flex", "default"]
    assert [e.kind for e in events] == ["fallback", "success"]
    client, *_ = make(AsyncFlexClient, Script(cap_error(), {"status": "completed"}), policy)
    with pytest.raises(TierMismatch):
        asyncio.run(client.call({"service_tier": "flex"}))


# --- ledger ---

FLEX = Rates(input=.5, cached_input=.05, output=2.0)
STD = Rates(input=1.0, cached_input=.1, output=4.0)
TIERS = {"flex": FLEX, "default": STD}


def request():
    return {"model": "m", "input": "hi", "max_output_tokens": 100}


def only_row(path):
    data = json.loads(path.read_text())
    (day,) = data.values()
    (row,) = day.values()
    return row


def test_ledger_settles_at_served_tier_rates(tmp_path):
    for tier, rates in TIERS.items():
        path = tmp_path / f"{tier}.json"
        SpendLedger(path).send(request(), lambda r, t=tier: resp(t), TIERS)
        assert only_row(path)["cost"] == pytest.approx((1000 * rates.input + 100 * rates.output) / 1e6)


def test_ledger_reserves_at_max_tier(tmp_path):
    flex_res, std_res = reservation_usd(request(), FLEX), reservation_usd(request(), STD)
    assert reservation_usd(request(), TIERS) == std_res > flex_res
    limit = (flex_res + std_res) / 2
    SpendLedger(tmp_path / "a.json", run_limit_usd=limit).send(request(), lambda r: resp("flex"), FLEX)
    with pytest.raises(BudgetExceeded):
        SpendLedger(tmp_path / "b.json", run_limit_usd=limit).send(request(), lambda r: resp("flex"), TIERS)


def test_ledger_plain_rates_unchanged(tmp_path):
    path = tmp_path / "l.json"
    SpendLedger(path).send(request(), lambda r: resp("flex"), FLEX)
    assert only_row(path)["cost"] == pytest.approx((1000 * .5 + 100 * 2.0) / 1e6)


# --- batch ---

class TierClient:
    def __init__(self, tier):
        self.tier = tier

    def call(self, req):
        return resp(self.tier)


def test_batch_row_records_served_tier_and_cost(tmp_path):
    cp = tmp_path / "cp.jsonl"
    summary = run_batch([("a", {"cid": "a"})], TierClient("default"), cp, workers=1, rates=TIERS)
    (row,) = [json.loads(line) for line in cp.read_text().splitlines()]
    assert row["served_tier"] == "default"
    assert row["cost_usd"] == pytest.approx((1000 * 1.0 + 100 * 4.0) / 1e6)
    assert summary.ok == 1
