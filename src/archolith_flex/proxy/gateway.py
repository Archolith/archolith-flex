"""One call at a time through `SpendLedger.send` and `FlexClient`, with outcomes mapped to proxy errors.

Assumes one proxy process per ledger file. A maybe-billed outcome is charged at its reservation at once
(`SpendLedger.charge_pending`), so an unattended caller is never blocked by a pending row; this is safe only
because the proxy never resends an uncertain request.
"""
from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from typing import Any, Callable

from ..client import Event, FlexClient
from ..exceptions import Deferred, IncompleteResponse, Kind, NotSent, Stopped, TierMismatch, UncertainOutcome, \
    UnrecordedResponse
from ..ledger import BudgetExceeded, SpendLedger
from ..policy import RetryPolicy
from .errors import ProxyError, from_stopped, upstream_param
from .notify import clock_text
from .responses import ProxyConfig, normalize

log = logging.getLogger("archolith_flex.proxy")

_NONCE = "_archolith_flex_proxy_nonce"


def _shape(request: dict) -> dict:
    """Structure only, for diagnosing a rejected request: keys and item types, never text."""
    items = request.get("input") if isinstance(request.get("input"), list) else []
    return {
        "keys": sorted(k for k in request if k != _NONCE),
        "input_types": sorted({str(i.get("type", "message")) for i in items if isinstance(i, dict)}),
        "tools": len(request.get("tools") or []),
        "reasoning": request.get("reasoning"),
        "include": request.get("include"),
    }


def _enum(value: object) -> str | None:
    """An upstream enum value (incomplete reason, tier) safe to put in a notice; anything else is dropped."""
    return value if isinstance(value, str) and re.fullmatch(r"[a-z0-9_]{1,40}", value) else None


class Gateway:
    def __init__(self, cfg: ProxyConfig, ledger: SpendLedger, send: Callable[[dict], dict], *,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time,
                 notify: Callable[[str, str], Any] | None = None):
        self.cfg, self.ledger, self.clock = cfg, ledger, clock
        self._lock = threading.Lock()
        self._notify = notify
        self._waited_s = 0.0  # capacity waits of the call in flight (calls are serialized)
        self._live: Any = None  # the countdown message of the call in flight

        def strip_nonce(request: dict) -> dict:
            return send({k: v for k, v in request.items() if k != _NONCE})

        self.client = FlexClient(strip_nonce, policy=RetryPolicy(defer_over_s=cfg.defer_over_s),
                                 require_tier="flex", require_completed=True, sleep=sleep, clock=clock,
                                 on_event=self._on_event)
        charged = ledger.charge_pending()
        if charged:
            log.warning("charged leftover pending calls at their reservation: $%.4f", charged)
            self.notice("pending_charged", f"After a restart, ${charged:.2f} was counted for requests that were cut "
                                           "off. Their replies were lost; resend anything still unanswered.")

    def notice(self, key: str, text: str) -> None:
        """Report Flex trouble to the operator (best effort, never raises)."""
        if self._notify is None:
            return
        try:
            self._notify(key, text)
        except Exception as error:  # noqa: BLE001 - a notice must never affect a call
            log.warning("notice failed (%s)", type(error).__name__)

    def _on_event(self, event: Event) -> None:
        if event.kind == "retry" and event.wait_s >= self.cfg.notify_wait_s:
            self._waited_s += event.wait_s
            self._count_down(event)
        elif event.kind == "fallback":
            self.notice("tier_fallback", f"Flex was unavailable, so this request moved to another tier "
                                         f"({event.label}), which costs more.")

    def _count_down(self, event: Event) -> None:
        """A live countdown message when the notifier supports one, else a single throttled notice."""
        attempt = event.attempt + 1

        def render(left_s: float) -> str:
            when = f"retrying in {clock_text(left_s)}" if left_s >= 1 else "retried, waiting for the reply"
            return f"OpenAI's Flex servers are busy; {when} (attempt {attempt}). Your reply is delayed, not lost."

        live = getattr(self._notify, "live", None)
        try:
            if self._live is not None:
                self._live.retarget(render, event.wait_s)
                return
            if callable(live):
                self._live = live(render, event.wait_s)
                if self._live is not None:
                    return
        except Exception as error:  # noqa: BLE001 - a notice must never affect a call
            log.warning("countdown failed (%s)", type(error).__name__)
            return
        self.notice("capacity_wait", f"OpenAI's Flex servers are busy; retrying in {clock_text(event.wait_s)} "
                                     f"(attempt {attempt}). Your reply is delayed, not lost.")

    def _finish_countdown(self, text: str) -> bool:
        """End the live countdown with `text`; False when there was none."""
        live, self._live = self._live, None
        if live is None:
            return False
        try:
            live.finish(text)
        except Exception as error:  # noqa: BLE001
            log.warning("countdown finish failed (%s)", type(error).__name__)
        return True

    def respond(self, body: object) -> dict:
        """The finished Responses API response for a client body, or ProxyError."""
        return self.send(self.prepare(body))

    def prepare(self, body: object) -> dict:
        """The upstream request, or ProxyError(400) before anything is sent or any stream is opened."""
        request = normalize(body, self.cfg)
        # The ledger refuses a request hash it has seen (AlreadyBilled), but an agent repeats identical requests
        # legitimately. The nonce lives only in the ledger's copy; the sender strips it.
        request[_NONCE] = uuid.uuid4().hex
        return request

    def send(self, request: dict) -> dict:
        """Send a prepared request through the ledger. Raises ProxyError."""
        if not self._lock.acquire(timeout=self.cfg.queue_timeout_s):
            self.notice("proxy_busy", "Another request was still running, so a new one was turned away. The client "
                                      "should retry it in a few seconds.")
            raise ProxyError(503, "proxy_busy", "another call is in progress", retry_after_s=5)
        started = self.clock()
        self._waited_s, self._live = 0.0, None
        finished = False
        try:
            response = self._send(request)
            finished = True
        except ProxyError as error:
            self._notice_error(error, self.clock() - started)
            raise
        finally:
            elapsed = clock_text(self.clock() - started)
            final = (f"Done: Flex finished the delayed reply after {elapsed}." if finished
                     else f"Stopped after {elapsed} without a reply. The next message says why.")
            if not self._finish_countdown(final) and self._waited_s and finished:
                self.notice("capacity_recovered", f"Done: Flex finished the delayed reply after {elapsed}.")
            self._lock.release()
        return response

    def _notice_error(self, error: ProxyError, elapsed: float) -> None:
        code, took = error.code, clock_text(elapsed)
        if code == "daily_budget_exceeded":
            limit = self.ledger.daily_limit_usd
            cap = f" of ${limit:.2f}" if limit is not None else ""
            self.notice(code, f"Daily spending limit{cap} reached, so the backup is off until midnight "
                              f"{self.ledger.zone}. No reply for this message.")
        elif code in ("flex_capacity", "rate_limit_exceeded"):
            self.notice("capacity_gave_up", f"Flex capacity unavailable for {took}, so this request got no reply. "
                                            "Nothing was charged. If no reply arrives, send it again in a few "
                                            "minutes.")
        elif code == "insufficient_quota":
            self.notice(code, "The OpenAI account is out of credit or at its billing limit. The backup is off until "
                              "credit is added.")
        elif code == "upstream_auth":
            self.notice(code, "OpenAI rejected the backup's API key. The backup is off until the key is replaced.")
        elif code == "uncertain_outcome":
            self.notice(code, f"Lost the connection to OpenAI after {took}, so the reply never arrived. OpenAI may "
                              "still charge for it, so it was not resent. Send your message again.")
        elif error.status == 400:
            param = f", {error.param}" if error.param else ""
            self.notice("upstream_400", f"OpenAI refused the request as invalid ({code}{param}). Resending won't "
                                        "help; the setup needs a fix.")
        else:
            self.notice("call_failed", f"The request failed after {took} (OpenAI error {error.status}). Send it "
                                       "again; if this keeps happening, the backup needs a look.")

    def _send(self, request: dict) -> dict:
        deadline = self.clock() + self.cfg.call_budget_s

        def call(req: dict) -> dict:
            return self.client.call(req, deadline=deadline, call_budget_s=self.cfg.call_budget_s)

        try:
            response = self.ledger.send(request, call, self.cfg.rates)
        except (TierMismatch, IncompleteResponse) as error:
            # Billed, and settled by the ledger at the served tier's rates. The client handles an incomplete
            # response (status and incomplete_details), so the paid reply goes back.
            log.warning("billed reply returned as is (%s)", type(error).__name__)
            reply = error.response if isinstance(error.response, dict) else {}
            if isinstance(error, TierMismatch):
                tier = _enum(reply.get("service_tier")) or "another"
                self.notice("tier_mismatch", f"OpenAI ran this request on the {tier} tier instead of Flex, so it "
                                             "cost more than usual.")
            else:
                reason = _enum((reply.get("incomplete_details") or {}).get("reason")) or "unknown"
                self.notice("incomplete", f"The reply was cut off before it finished ({reason}); the client got the "
                                          "partial reply.")
            return error.response
        except UnrecordedResponse as error:
            charged = self.ledger.charge_pending()
            log.error("billed reply not recorded; charged $%.4f at reservation", charged)
            if isinstance(error.response, dict):
                return error.response
            raise ProxyError(502, "unrecorded_response", "upstream reply could not be accounted") from error
        except BudgetExceeded as error:
            raise ProxyError(429, "daily_budget_exceeded", "Flex daily spend cap reached",
                             error_type="insufficient_quota") from error
        except Deferred as error:
            wait = max(1.0, error.retry_at - self.clock()) if error.retry_at else 60.0
            log.warning("deferred (%s); retry in %.0fs", error.info.label() if error.info else "capacity", wait)
            raise ProxyError(429, "flex_capacity", "Flex capacity unavailable; retry later",
                             retry_after_s=wait, error_type="rate_limit_error") from error
        except UncertainOutcome as error:
            charged = self.ledger.charge_pending()
            log.error("uncertain outcome (%s); charged $%.4f at reservation", error.info.label(), charged)
            raise ProxyError(502, "uncertain_outcome", "upstream call may have been billed; not resent") from error
        except Stopped as error:
            if error.info.kind is Kind.BAD_REQUEST:
                param, code = upstream_param(error)
                log.warning("upstream 400 param=%s code=%s shape=%s", param, code, _shape(request))
            raise from_stopped(error) from error
        except NotSent as error:
            raise ProxyError(503, "not_sent", f"not sent: {type(error).__name__}") from error
        usage = response.get("usage") or {}
        effort = request.get("reasoning", {}).get("effort") if isinstance(request.get("reasoning"), dict) else None
        log.info("ok tier=%s status=%s effort=%s input=%s output=%s reasoning=%s", response.get("service_tier"),
                 response.get("status"), effort, usage.get("input_tokens"), usage.get("output_tokens"),
                 (usage.get("output_tokens_details") or {}).get("reasoning_tokens"))
        return response
