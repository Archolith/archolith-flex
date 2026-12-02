"""The OpenAI error envelope and the mapping from archolith-flex outcomes to HTTP statuses.

Envelope shape ported from archolith-context `openai/errors.py`. Messages never carry upstream text or exception
strings (architecture rule 5); `param` and `code` name fields only.
"""
from __future__ import annotations

from ..exceptions import Kind, Stopped


class ProxyError(Exception):
    def __init__(self, status: int, code: str, message: str, *, param: str | None = None,
                 retry_after_s: float | None = None, error_type: str | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.param = status, code, message, param
        self.retry_after_s = retry_after_s
        self.error_type = error_type or ("invalid_request_error" if 400 <= status < 500 and status != 429
                                         else "server_error")

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.error_type, "param": self.param, "code": self.code}}

    def headers(self) -> dict:
        return {"Retry-After": str(max(1, int(self.retry_after_s)))} if self.retry_after_s else {}


def upstream_param(error: BaseException) -> tuple[str | None, str | None]:
    """`param` and `code` from the upstream error body behind a archolith-flex exception (field names, not text)."""
    body = getattr(error.__cause__, "body", None)
    detail = body.get("error") if isinstance(body, dict) else None
    if not isinstance(detail, dict):
        return None, None
    param, code = detail.get("param"), detail.get("code")
    return (param if isinstance(param, str) else None), (code if isinstance(code, str) else None)


def from_stopped(error: Stopped) -> ProxyError:
    info = error.info
    if info.kind is Kind.QUOTA:
        return ProxyError(429, "insufficient_quota", "upstream OpenAI quota or billing limit reached",
                          error_type="insufficient_quota")
    if info.kind in (Kind.CAPACITY, Kind.RATE_LIMIT):
        # Attempts spent or the call budget would be missed; nothing was billed.
        return ProxyError(429, "flex_capacity" if info.kind is Kind.CAPACITY else "rate_limit_exceeded",
                          "Flex capacity unavailable; retry later", retry_after_s=info.retry_after_s or 60,
                          error_type="rate_limit_error")
    if info.kind is Kind.AUTH:
        return ProxyError(502, "upstream_auth", "upstream OpenAI key was rejected")
    if info.kind is Kind.BAD_REQUEST:
        param, code = upstream_param(error)
        return ProxyError(400, code or "upstream_bad_request", f"upstream rejected the request ({info.label()})",
                          param=param)
    return ProxyError(502, "upstream_error", f"upstream call failed ({info.label()})")
