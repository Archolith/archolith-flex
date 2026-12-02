import asyncio
import random

import pytest

from archolith_flex.client import AsyncFlexClient, Event, FlexClient, flex_request
from archolith_flex.exceptions import (
    Deferred,
    IncompleteResponse,
    Kind,
    Stopped,
    TierMismatch,
    UncertainOutcome,
)
from archolith_flex.policy import RetryPolicy

SECRET = "sk-SECRET-987 the user's prompt text"
OK = {"id": "r1", "status": "completed", "service_tier": "flex"}
NO_JITTER = RetryPolicy(jitter=False)


class Resp:
    def __init__(self, headers=None):
        self.headers = headers or {}


class StatusError(Exception):
    def __init__(self, status, code=None, headers=None, message=SECRET):
        super().__init__(message)
        self.status_code = status
        self.code = code
        self.message = message
        self.body = None
        self.response = Resp(headers)


class APITimeoutError(Exception):
    pass


class TransportError(Exception):
    pass


class ConnectError(TransportError):
    pass


class ReadError(TransportError):
    pass


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    async def asleep(self, seconds):
        self.sleep(seconds)


class Script:
    """A send that raises or returns items in order."""

    def __init__(self, *items):
        self.items = list(items)
        self.calls = 0

    def __call__(self, request):
        self.calls += 1
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def make(send, clock=None, policy=NO_JITTER, **kw):
    clock = clock or Clock()
    events = []
    client = FlexClient(send, policy=policy, sleep=clock.sleep, clock=clock, on_event=events.append, **kw)
    return client, clock, events


def capacity(headers=None):
    return StatusError(429, "resource_unavailable", headers)


def test_capacity_with_long_hint_is_honoured():
    send = Script(capacity({"retry-after": "300"}), dict(OK))
    client, clock, _ = make(send)
    assert client.call({"a": 1}) == OK
    assert clock.sleeps == [300.0] and send.calls == 2


def test_capacity_wrapped_two_levels_deep_is_not_resent():
    # Redesign: a wrapper is not evidence of "not sent", so a wrapped capacity 429 is maybe billed and never resent.
    inner = capacity()
    mid = RuntimeError("mid")
    mid.__cause__ = inner
    outer = ValueError("outer")
    outer.__context__ = mid
    send = Script(outer, dict(OK))
    client, clock, _ = make(send)
    with pytest.raises(UncertainOutcome):
        client.call({})
    assert send.calls == 1 and clock.sleeps == []


def test_insufficient_quota_never_retried():
    send = Script(StatusError(429, "insufficient_quota"), dict(OK))
    client, clock, _ = make(send)
    with pytest.raises(Stopped) as err:
        client.call({})
    assert err.value.info.kind is Kind.QUOTA and not isinstance(err.value, UncertainOutcome)
    assert send.calls == 1 and clock.sleeps == []


def test_credit_balance_code_stops():
    send = Script(StatusError(400, "credit_balance_too_low"))
    client, _, _ = make(send)
    with pytest.raises(Stopped) as err:
        client.call({})
    assert err.value.info.kind is Kind.QUOTA


def test_auth_stops():
    send = Script(StatusError(401))
    client, _, _ = make(send)
    with pytest.raises(Stopped):
        client.call({})
    assert send.calls == 1


def test_402_with_hint_retried_plain_402_stops():
    send = Script(StatusError(402, headers={"retry-after": "20"}), dict(OK))
    client, clock, _ = make(send)
    client.call({})
    assert clock.sleeps == [20.0]
    send = Script(StatusError(402), dict(OK))
    client, _, _ = make(send)
    with pytest.raises(Stopped):
        client.call({})
    assert send.calls == 1


def test_timeout_is_uncertain_and_sent_once_by_default():
    send = Script(APITimeoutError("Request timed out."), dict(OK))
    client, clock, _ = make(send)
    with pytest.raises(UncertainOutcome) as err:
        client.call({})
    assert err.value.info.kind is Kind.TIMEOUT and err.value.info.maybe_billed
    assert send.calls == 1 and clock.sleeps == []


def test_timeout_resent_only_when_opted_in():
    send = Script(APITimeoutError("t"), dict(OK))
    client, _, _ = make(send, policy=RetryPolicy(jitter=False, retry_uncertain=True))
    assert client.call({}) == OK
    assert send.calls == 2


def test_connect_error_retried_with_server_attempts():
    send = Script(ConnectError("c"), ConnectError("c"), dict(OK))
    client, clock, _ = make(send)
    assert client.call({}) == OK
    assert send.calls == 3 and len(clock.sleeps) == 2


def test_connect_error_attempts_exhausted_is_stopped_not_uncertain():
    send = Script(ConnectError("c"), ConnectError("c"), ConnectError("c"), dict(OK))
    client, _, _ = make(send)
    with pytest.raises(Stopped) as err:
        client.call({})
    assert not isinstance(err.value, UncertainOutcome) and send.calls == 3


def test_read_error_is_not_retried():
    send = Script(ReadError("r"), dict(OK))
    client, _, _ = make(send)
    with pytest.raises(UncertainOutcome):
        client.call({})
    assert send.calls == 1


def test_deadline_reserve_stops_before_sleeping():
    send = Script(capacity(), dict(OK))
    client, clock, events = make(send)
    start = clock.now
    with pytest.raises(Stopped):
        client.call({}, deadline=start + 20, call_budget_s=30.0)
    assert clock.sleeps == [] and send.calls == 1
    assert events[-1].kind == "stop"


def test_deadline_with_room_sleeps_then_succeeds():
    send = Script(capacity(), dict(OK))
    client, clock, _ = make(send)
    assert client.call({}, deadline=clock.now + 100, call_budget_s=30.0) == OK
    assert clock.sleeps == [15.0]


def test_defer_over_threshold_raises_with_retry_at_and_no_sleep():
    send = Script(capacity({"retry-after": "300"}), dict(OK))
    client, clock, events = make(send, policy=RetryPolicy(jitter=False, defer_over_s=60))
    now = clock.now
    with pytest.raises(Deferred) as err:
        client.call({})
    assert err.value.retry_at >= now + 300
    assert clock.sleeps == [] and send.calls == 1
    assert [e.kind for e in events] == ["defer"]


def test_tier_mismatch_carries_response():
    resp = {"id": "r", "status": "completed", "service_tier": "default"}
    client, _, _ = make(Script(resp))
    with pytest.raises(TierMismatch) as err:
        client.call({})
    assert err.value.response is resp


def test_incomplete_status_raises_with_response():
    resp = {"id": "r", "status": "incomplete", "service_tier": "flex"}
    client, _, _ = make(Script(resp))
    with pytest.raises(IncompleteResponse) as err:
        client.call({})
    assert err.value.response is resp


def test_checks_can_be_disabled_and_a_missing_tier_is_refused():
    client, _, _ = make(Script({"service_tier": "default", "status": "incomplete"}),
                        require_tier=None, require_completed=False)
    assert client.call({})["status"] == "incomplete"
    # No tier reported: Flex billing cannot be confirmed, so it is refused unless the check is off.
    client, _, _ = make(Script({"id": "x"}))
    with pytest.raises(TierMismatch) as raised:
        client.call({})
    assert raised.value.response == {"id": "x"}
    client, _, _ = make(Script({"id": "x"}), require_tier=None)
    assert client.call({}) == {"id": "x"}  # A missing status passes: Chat replies have none.


def test_separate_attempt_counters_per_kind():
    send = Script(capacity(), StatusError(429, "rate_limit_exceeded"), capacity(), dict(OK))
    client, clock, _ = make(send)
    client.call({})
    # capacity attempt 1, rate-limit attempt 1, capacity attempt 2
    assert clock.sleeps == [15.0, 15.0, 30.0]


def test_capacity_attempts_spent_stops():
    policy = RetryPolicy(jitter=False, capacity_attempts=2)
    send = Script(capacity(), capacity(), dict(OK))
    client, _, _ = make(send, policy=policy)
    with pytest.raises(Stopped):
        client.call({})
    assert send.calls == 2


def test_events_retry_success_and_secrets_never_leak():
    policy = RetryPolicy(jitter=False, rate_limit_attempts=2)
    send = Script(StatusError(429, "rate_limit_exceeded"), dict(OK))
    client, clock, events = make(send, policy=policy)
    client.call({})
    assert [e.kind for e in events] == ["retry", "success"]
    assert isinstance(events[0], Event)
    assert events[0].attempt == 1 and events[0].wait_s == 15.0 and events[0].elapsed_s == 0.0
    assert "rate_limit" in events[0].label and "code=rate_limit_exceeded" in events[0].label
    assert events[1].elapsed_s == 15.0

    send = Script(StatusError(429, "rate_limit_exceeded"), StatusError(429, "rate_limit_exceeded"))
    client, _, events = make(send, policy=policy)
    with pytest.raises(Stopped) as err:
        client.call({})
    blob = " ".join([repr(e) for e in events] + [str(err.value), repr(err.value.info)])
    assert "SECRET" not in blob and "prompt" not in blob
    assert [e.kind for e in events] == ["retry", "stop"]


def test_secret_not_in_uncertain_or_deferred_messages():
    client, _, events = make(Script(APITimeoutError(SECRET)))
    with pytest.raises(UncertainOutcome) as err:
        client.call({})
    assert "SECRET" not in str(err.value) and "SECRET" not in repr(events)
    client, _, events = make(Script(capacity({"retry-after": "300"})), policy=RetryPolicy(defer_over_s=60))
    with pytest.raises(Deferred) as err:
        client.call({})
    assert "SECRET" not in str(err.value) and "SECRET" not in repr(events)


def test_seeded_rng_jitter_within_range():
    clock = Clock()
    client = FlexClient(Script(capacity(), capacity(), dict(OK)), sleep=clock.sleep, clock=clock,
                        rng=random.Random(7))
    client.call({})
    assert 7.5 <= clock.sleeps[0] <= 15.0 and 15.0 <= clock.sleeps[1] <= 30.0


def test_broken_observer_does_not_change_outcome():
    def boom(event):
        raise RuntimeError("observer")

    clock = Clock()
    client = FlexClient(Script(capacity(), dict(OK)), policy=NO_JITTER, sleep=clock.sleep, clock=clock,
                        on_event=boom)
    assert client.call({}) == OK


def test_flex_request_copies_and_sets_tier():
    body = {"model": "m"}
    out = flex_request(body)
    assert out == {"model": "m", "service_tier": "flex"} and body == {"model": "m"}


# ---- async ----

def test_async_awaits_coroutine_send_and_retries():
    clock = Clock()
    items = [capacity({"retry-after": "300"}), dict(OK)]
    calls = []

    async def send(request):
        calls.append(request)
        item = items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    client = AsyncFlexClient(send, policy=NO_JITTER, sleep=clock.asleep, clock=clock)
    assert asyncio.run(client.call({"x": 1})) == OK
    assert len(calls) == 2 and clock.sleeps == [300.0]


def test_async_sync_returning_send_and_default_sleep_not_needed_on_success():
    client = AsyncFlexClient(Script(dict(OK)), policy=NO_JITTER)
    assert asyncio.run(client.call({})) == OK


def test_async_timeout_uncertain_and_defer():
    async def send(request):
        raise APITimeoutError("t")

    client = AsyncFlexClient(send, clock=Clock(), sleep=Clock().asleep)
    with pytest.raises(UncertainOutcome):
        asyncio.run(client.call({}))

    clock = Clock()

    async def send2(request):
        raise capacity({"retry-after": "300"})

    client = AsyncFlexClient(send2, policy=RetryPolicy(jitter=False, defer_over_s=60), clock=clock,
                             sleep=clock.asleep)
    now = clock.now
    with pytest.raises(Deferred) as err:
        asyncio.run(client.call({}))
    assert err.value.retry_at >= now + 300 and clock.sleeps == []


def test_async_tier_mismatch():
    async def send(request):
        return {"service_tier": "default"}

    with pytest.raises(TierMismatch):
        asyncio.run(AsyncFlexClient(send).call({}))
