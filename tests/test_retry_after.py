from email.utils import formatdate

from archolith_flex.retry_after import parse_retry_after

NOW = 1_700_000_000.0


def test_milliseconds_header():
    assert parse_retry_after({"retry-after-ms": "1500"}) == 1.5


def test_ms_wins_over_seconds():
    assert parse_retry_after({"retry-after-ms": "2000", "retry-after": "99"}) == 2.0


def test_seconds_header():
    assert parse_retry_after({"retry-after": "12"}) == 12.0


def test_http_date_relative_to_now():
    header = formatdate(NOW + 30, usegmt=True)
    assert parse_retry_after({"retry-after": header}, now=NOW) == 30.0


def test_http_date_in_the_past_is_none():
    header = formatdate(NOW - 30, usegmt=True)
    assert parse_retry_after({"Retry-After": header}, now=NOW) is None


def test_openrouter_body():
    body = {"error": {"message": "x", "metadata": {"headers": {"Retry-After": "45"}}}}
    assert parse_retry_after({}, body) == 45.0


def test_openrouter_metadata_at_top_level():
    body = {"metadata": {"headers": {"retry-after": "7"}}}
    assert parse_retry_after(None, body) == 7.0


def test_header_beats_body():
    body = {"error": {"metadata": {"headers": {"retry-after": "45"}}}}
    assert parse_retry_after({"retry-after": "3"}, body) == 3.0


def test_garbage_is_none():
    assert parse_retry_after({"retry-after": "soon-ish"}, now=NOW) is None
    assert parse_retry_after({"retry-after": "nan"}) is None
    assert parse_retry_after({"retry-after": "inf"}) is None


def test_negative_is_none():
    assert parse_retry_after({"retry-after": "-5"}) is None
    assert parse_retry_after({"retry-after-ms": "-5"}) is None


def test_garbage_ms_falls_back_to_seconds():
    assert parse_retry_after({"retry-after-ms": "abc", "retry-after": "4"}) == 4.0


def test_header_name_case_insensitive():
    assert parse_retry_after({"RETRY-AFTER-MS": "500"}) == 0.5
    assert parse_retry_after({"Retry-After": "9"}) == 9.0


def test_none_and_empty():
    assert parse_retry_after(None) is None
    assert parse_retry_after({}) is None
    assert parse_retry_after(object()) is None
