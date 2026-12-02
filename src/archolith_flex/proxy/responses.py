"""Responses API request normalization: the client's body, pinned to one model on Flex with nothing stored upstream.

The body is forwarded as the client built it (agents replay encrypted reasoning items, so reasoning carries
across turns) except for the fields the proxy owns. Requests that would bill outside the ledger's view are refused.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..client import flex_request
from ..cost import Rates
from .errors import ProxyError

#: gpt-6-luna, USD per 1M tokens (archolith-bench core/pricing.py, 2026-10-15). Flex is half of standard.
LUNA_RATES = {"flex": Rates(0.05, 0.005, 0.25, 0.0625), "default": Rates(0.10, 0.01, 0.50, 0.125)}

# Owned by the proxy: replaced, never forwarded from the client.
_OWNED = frozenset({"model", "service_tier", "store", "stream", "stream_options", "background"})
# Sampling knobs reasoning models reject.
_DROPPED = frozenset({"temperature", "top_p"})
# Server-side state: with store=false there is nothing upstream to continue, and the ledger cannot bound it.
_REFUSED = ("previous_response_id", "conversation", "prompt")
# Hosted tools (web search, file search, code interpreter...) bill per call outside token usage.
_LOCAL_TOOLS = frozenset({"function", "custom"})


@dataclass
class ProxyConfig:
    model: str = "gpt-6-luna"
    rates: dict = field(default_factory=lambda: dict(LUNA_RATES))
    default_output_tokens: int = 32_000
    max_output_tokens: int = 64_000
    # Images and other media are billed beyond the request bytes; this bounds them in every reservation.
    extra_input_tokens: int = 30_000
    # A typical agent's wall-clock stale timeout for a reasoning model is 600 s, counted from the
    # start of the call whatever events arrive. Budget + one upstream timeout must stay under it: FlexClient starts no
    # wait that would leave less than a third of the budget, so the worst case is about 540 * 2/3 + 200 = 560 s.
    call_budget_s: float = 540.0
    upstream_timeout_s: float = 200.0
    # Flex asks for ~300 s on capacity refusals; sleep through that rather than fail the turn.
    defer_over_s: float = 330.0
    # Streams send an in_progress event this often while waiting. Agent event-idle timers can be as short as 12 s.
    keepalive_s: float = 5.0
    queue_timeout_s: float = 20.0
    max_body_bytes: int = 20_000_000
    notify_wait_s: float = 30.0  # capacity waits at least this long are reported


def normalize(body: object, cfg: ProxyConfig) -> dict:
    """The upstream request for a client's Responses body. Raises ProxyError(400) before anything is sent."""
    if not isinstance(body, dict):
        raise ProxyError(400, "invalid_request", "body must be a JSON object")
    if body.get("input") is None:
        raise ProxyError(400, "invalid_request", "input is required", param="input")
    for key in _REFUSED:
        if body.get(key) is not None:
            raise ProxyError(400, "unsupported_parameter",
                             f"{key} is not supported: this proxy stores nothing upstream", param=key)
    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise ProxyError(400, "invalid_request", "tools must be a list", param="tools")
        for i, tool in enumerate(tools):
            if not isinstance(tool, dict) or tool.get("type") not in _LOCAL_TOOLS:
                raise ProxyError(400, "unsupported_tool",
                                 "only function and custom tools: hosted tools bill outside token usage",
                                 param=f"tools[{i}]")
    out = {k: v for k, v in body.items() if k not in _OWNED and k not in _DROPPED and v is not None}
    cap = body.get("max_output_tokens")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        cap = cfg.default_output_tokens
    out["max_output_tokens"] = min(cap, cfg.max_output_tokens)
    out["model"] = cfg.model
    out["store"] = False
    return flex_request(out)
