from archolith_flex.errors import FlexHTTPError, classify, classify_response
from archolith_flex.exceptions import Kind

SECRET = "sk-SECRET-123 echoed prompt text"


class _Resp:
    def __init__(self, headers=None, status_code=None):
        self.headers = headers or {}
        self.status_code = status_code


class APIStatusError(Exception):
    def __init__(self, status, *, code=None, type=None, headers=None, body=None, message=SECRET, request_id=None):
        super().__init__(message)
        self.status_code = status
        self.code = code
        self.type = type
        self.body = body
        self.message = message
        self.request_id = request_id
        self.response = _Resp(headers, status)


class RateLimitError(APIStatusError):
    pass


class APIConnectionError(Exception):
    pass


class APITimeoutError(APIConnectionError):
    pass


class TransportError(Exception):
    pass


class ConnectError(TransportError):
    pass


class ConnectTimeout(ConnectError):
    pass


class ReadError(TransportError):
    pass


class ReadTimeout(Exception):
    pass


def test_capacity_429_by_code():
    info = classify(RateLimitError(429, code="resource_unavailable"))
    assert info.kind is Kind.CAPACITY and not info.maybe_billed


def test_capacity_429_by_type_and_flex_unavailable():
    assert classify(RateLimitError(429, type="flex_unavailable")).kind is Kind.CAPACITY
    assert classify(RateLimitError(429, code="flex_unavailable")).kind is Kind.CAPACITY


def test_capacity_429_by_message_only():
    exc = RateLimitError(429, message="Flex does not have sufficient resources right now")
    assert classify(exc).kind is Kind.CAPACITY


def test_capacity_429_wrapped_two_levels_deep():
    inner = RateLimitError(429, code="resource_unavailable")
    middle = RuntimeError("graphiti wrapper")
    middle.__cause__ = inner
    outer = ValueError("outer wrapper")
    outer.__context__ = middle
    assert classify(outer).kind is Kind.CAPACITY


def test_insufficient_quota_429_is_quota_not_rate_limit():
    info = classify(RateLimitError(429, code="insufficient_quota"))
    assert info.kind is Kind.QUOTA


def test_quota_in_type_and_message():
    assert classify(RateLimitError(429, type="insufficient_quota")).kind is Kind.QUOTA
    exc = RateLimitError(429, message="You exceeded your current quota, check billing")
    assert classify(exc).kind is Kind.QUOTA


def test_credit_balance_codes_are_quota():
    assert classify(APIStatusError(400, code="credit_balance_too_low")).kind is Kind.QUOTA
    assert classify(RateLimitError(429, code="credit_balance_exhausted")).kind is Kind.QUOTA


def test_billing_hard_limit_403_is_quota_not_auth():
    assert classify(APIStatusError(403, code="billing_hard_limit_reached")).kind is Kind.QUOTA


def test_quota_wrapped_beats_rate_limit_wrapper():
    inner = RateLimitError(429, code="insufficient_quota")
    outer = RateLimitError(429, code="rate_limit_exceeded")
    outer.__cause__ = inner
    assert classify(outer).kind is Kind.QUOTA


def test_plain_429_is_rate_limit_with_hint():
    info = classify(RateLimitError(429, code="rate_limit_exceeded", headers={"retry-after-ms": "2500"}))
    assert info.kind is Kind.RATE_LIMIT and info.retry_after_s == 2.5


def test_402_with_retry_hint_is_rate_limit():
    info = classify(APIStatusError(402, headers={"retry-after": "20"}))
    assert info.kind is Kind.RATE_LIMIT and info.retry_after_s == 20.0


def test_402_with_body_metadata_hint_is_rate_limit():
    body = {"message": "m", "code": 402, "metadata": {"headers": {"retry-after": "11"}}}
    assert classify(APIStatusError(402, body=body)).kind is Kind.RATE_LIMIT


def test_402_transient_reason_is_rate_limit():
    body = {"metadata": {"reason": "in_flight_budget_exhausted"}}
    assert classify(APIStatusError(402, body=body)).kind is Kind.RATE_LIMIT


def test_plain_402_is_quota():
    assert classify(APIStatusError(402)).kind is Kind.QUOTA


def test_402_with_billing_code_and_hint_is_quota():
    exc = APIStatusError(402, code="insufficient_quota", headers={"retry-after": "5"})
    assert classify(exc).kind is Kind.QUOTA


def test_auth():
    assert classify(APIStatusError(401)).kind is Kind.AUTH
    assert classify(APIStatusError(403)).kind is Kind.AUTH


def test_status_mapping():
    assert classify(APIStatusError(500)).kind is Kind.SERVER
    assert classify(APIStatusError(503)).kind is Kind.SERVER
    for status in (400, 404, 409, 422):
        assert classify(APIStatusError(status)).kind is Kind.BAD_REQUEST
    assert classify(APIStatusError(418)).kind is Kind.OTHER
    info = classify(APIStatusError(408))
    assert info.kind is Kind.TIMEOUT and info.maybe_billed


def test_timeouts_are_maybe_billed():
    for exc in (APITimeoutError("t"), ReadTimeout("t"), TimeoutError("t")):
        info = classify(exc)
        assert info.kind is Kind.TIMEOUT and info.maybe_billed


def test_connect_error_never_sent():
    for exc in (ConnectError("c"), ConnectTimeout("c"), ConnectionRefusedError()):
        info = classify(exc)
        assert info.kind is Kind.CONNECTION and not info.maybe_billed


def test_read_error_maybe_sent():
    info = classify(ReadError("r"))
    assert info.kind is Kind.CONNECTION and info.maybe_billed
    assert classify(ConnectionResetError()).maybe_billed


def test_raw_sdk_connection_error_wrapping_connect_error_is_maybe_billed():
    # Redesign: outside the adapters, hidden SDK retries cannot be ruled out; the adapters translate this case.
    sdk = APIConnectionError("Connection error.")
    sdk.__cause__ = ConnectError("refused")
    info = classify(sdk)
    assert info.kind is Kind.CONNECTION and info.maybe_billed


def test_sdk_connection_error_alone_is_maybe_billed():
    info = classify(APIConnectionError("Connection error."))
    assert info.kind is Kind.CONNECTION and info.maybe_billed


def test_unknown_exception_is_other():
    info = classify(ValueError("nope"))
    assert info.kind is Kind.OTHER and info.maybe_billed  # unrecognised may have been billed (audit C3)


def test_cause_cycle_and_depth_do_not_hang():
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a
    assert classify(a).kind is Kind.OTHER
    chain = RateLimitError(429, code="resource_unavailable")
    for _ in range(12):
        wrapper = RuntimeError("w")
        wrapper.__cause__ = chain
        chain = wrapper
    assert classify(chain).kind is Kind.OTHER  # beyond depth 8


def test_never_raises_on_hostile_exception():
    class Hostile(Exception):
        def __getattr__(self, name):
            raise RuntimeError("boom")

    assert classify(Hostile()).kind is Kind.OTHER


def test_codes_lowercased_and_safe():
    info = classify(RateLimitError(429, code="Rate_Limit_Exceeded", type="Requests"))
    assert info.code == "rate_limit_exceeded" and info.type == "requests"


def test_unsafe_code_dropped_and_long_code_truncated():
    info = classify(RateLimitError(429, code="has spaces & secrets", type=SECRET))
    assert info.code is None and info.type is None
    info = classify(RateLimitError(429, code="a" * 200))
    assert info.code == "a" * 80


def test_provider_message_never_in_label_or_info():
    info = classify(RateLimitError(429, code="rate_limit_exceeded", request_id="req_abc123"))
    assert "SECRET" not in info.label() and "SECRET" not in repr(info)
    assert "request_id=req_abc123" in info.label()


def test_unsafe_request_id_dropped():
    assert classify(RateLimitError(429, request_id="req id\nwith junk")).request_id is None


def test_body_error_dict_codes():
    body = {"error": {"code": "resource_unavailable", "message": SECRET}}
    exc = APIStatusError(429, body=body)
    exc.code = None
    assert classify(exc).kind is Kind.CAPACITY


def test_classify_response():
    info = classify_response(429, {"Retry-After": "300"}, {"error": {"code": "flex_unavailable"}})
    assert info.kind is Kind.CAPACITY and info.retry_after_s == 300.0 and info.code == "flex_unavailable"
    assert classify_response(402, {}, None).kind is Kind.QUOTA
    assert classify_response(500, None, None).kind is Kind.SERVER
    assert classify_response(429, None, {"error": {"code": "insufficient_quota"}}).kind is Kind.QUOTA


def test_flex_http_error():
    exc = FlexHTTPError(429, {"retry-after": "30"}, {"error": {"code": "resource_unavailable"}})
    info = classify(exc)
    assert info.kind is Kind.CAPACITY and info.retry_after_s == 30.0
    assert "SECRET" not in str(exc)


def test_httpx_status_error_shape_reads_response_json():
    class Response:
        status_code = 429
        headers = {"retry-after": "5"}

        def json(self):
            return {"error": {"code": "resource_unavailable"}}

    class HTTPStatusError(Exception):
        def __init__(self):
            super().__init__("Client error '429' for url")
            self.response = Response()

    info = classify(HTTPStatusError())
    assert info.kind is Kind.CAPACITY and info.retry_after_s == 5.0
