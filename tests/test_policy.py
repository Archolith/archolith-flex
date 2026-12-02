import random

import pytest

from archolith_flex.exceptions import ErrorInfo, Kind
from archolith_flex.policy import Decision, RetryPolicy, decide

NOW = 1_000.0
NO_JITTER = RetryPolicy(jitter=False)


def cap(**kw):
    return ErrorInfo(Kind.CAPACITY, **kw)


def test_long_capacity_hint_is_honoured_not_capped_at_60():
    d = decide(NO_JITTER, cap(retry_after_s=300.0), 1, now=NOW)
    assert d.action == "retry" and d.wait_s == 300.0


def test_hint_capped_at_max_hint():
    d = decide(NO_JITTER, cap(retry_after_s=5000.0), 1, now=NOW)
    assert d.wait_s == 900.0


def test_backoff_doubles_and_caps():
    waits = [decide(NO_JITTER, cap(), n, now=NOW).wait_s for n in range(1, 8)]
    assert waits == [15.0, 30.0, 60.0, 120.0, 240.0, 300.0, 300.0]


def test_backoff_wins_over_short_hint():
    assert decide(NO_JITTER, cap(retry_after_s=1.0), 3, now=NOW).wait_s == 60.0


def test_equal_jitter_never_below_half():
    rng = random.Random(1234)
    policy = RetryPolicy()
    for _ in range(300):
        w = decide(policy, cap(), 1, now=NOW, rng=rng).wait_s
        assert 7.5 <= w <= 15.0
    for _ in range(300):
        w = decide(RetryPolicy(capacity_attempts=20), cap(), 10, now=NOW, rng=rng).wait_s
        assert 150.0 <= w <= 300.0


def test_jitter_deterministic_given_rng():
    a = decide(RetryPolicy(), cap(), 2, now=NOW, rng=random.Random(5))
    b = decide(RetryPolicy(), cap(), 2, now=NOW, rng=random.Random(5))
    assert a == b


def test_quota_auth_bad_request_other_stop():
    for kind in (Kind.QUOTA, Kind.AUTH, Kind.BAD_REQUEST, Kind.OTHER):
        assert decide(NO_JITTER, ErrorInfo(kind), 1, now=NOW).action == "stop"


def test_capacity_attempts_spent():
    assert decide(NO_JITTER, cap(), 7, now=NOW).action == "retry"
    assert decide(NO_JITTER, cap(), 8, now=NOW).action == "stop"


def test_rate_limit_attempts_spent():
    info = ErrorInfo(Kind.RATE_LIMIT)
    assert decide(NO_JITTER, info, 5, now=NOW).action == "retry"
    assert decide(NO_JITTER, info, 6, now=NOW).action == "stop"


def test_server_errors_only_when_enabled():
    info = ErrorInfo(Kind.SERVER, status=503)
    assert decide(NO_JITTER, info, 1, now=NOW).action == "stop"
    on = RetryPolicy(jitter=False, retry_server_errors=True)
    assert decide(on, info, 2, now=NOW).action == "retry"
    assert decide(on, info, 3, now=NOW).action == "stop"


def test_uncertain_only_when_enabled():
    timeout = ErrorInfo(Kind.TIMEOUT, maybe_billed=True)
    conn = ErrorInfo(Kind.CONNECTION, maybe_billed=True)
    for info in (timeout, conn):
        assert decide(NO_JITTER, info, 1, now=NOW).action == "stop"
        assert decide(RetryPolicy(jitter=False, retry_uncertain=True), info, 1, now=NOW).action == "retry"


def test_unsent_connection_error_uses_server_attempts():
    info = ErrorInfo(Kind.CONNECTION, maybe_billed=False)
    assert decide(NO_JITTER, info, 2, now=NOW).action == "retry"
    assert decide(NO_JITTER, info, 3, now=NOW).action == "stop"


def test_deadline_reserve_stops_before_sleeping():
    # wait 15, reserve = 30/3 = 10, now+25 > deadline now+20
    d = decide(NO_JITTER, cap(), 1, now=NOW, deadline=NOW + 20, call_budget_s=30.0)
    assert d.action == "stop" and "deadline" in d.reason


def test_deadline_with_room_retries():
    d = decide(NO_JITTER, cap(), 1, now=NOW, deadline=NOW + 26, call_budget_s=30.0)
    assert d.action == "retry"


def test_deadline_without_budget_has_no_reserve():
    assert decide(NO_JITTER, cap(), 1, now=NOW, deadline=NOW + 15).action == "retry"
    assert decide(NO_JITTER, cap(), 1, now=NOW, deadline=NOW + 14.9).action == "stop"


def test_defer_when_wait_over_threshold():
    policy = RetryPolicy(jitter=False, defer_over_s=60.0)
    d = decide(policy, cap(retry_after_s=300.0), 1, now=NOW)
    assert d.action == "defer" and d.wait_s == 300.0


def test_no_defer_when_wait_under_threshold():
    policy = RetryPolicy(jitter=False, defer_over_s=60.0)
    assert decide(policy, cap(), 1, now=NOW).action == "retry"


def test_policy_frozen_and_decision_shape():
    with pytest.raises(Exception):
        RetryPolicy().base_s = 1.0  # type: ignore[misc]
    assert isinstance(decide(NO_JITTER, cap(), 1, now=NOW), Decision)
