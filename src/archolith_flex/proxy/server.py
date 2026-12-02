"""stdlib HTTP front end: bearer auth on every route, body limit, path allowlist, JSON or SSE replies.

Ported from archolith-bench `budget_proxy` (stdlib server, read the body before any refusal, path allowlist) and
archolith-context (`hmac.compare_digest` bearer check from `admin.require_admin_token`, which archolith applied to
its admin routes only; SSE response headers from `openai/streaming.py`).
"""
from __future__ import annotations

import hmac
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import sse
from .errors import ProxyError
from .gateway import Gateway
from .notify import clock_text

log = logging.getLogger("archolith_flex.proxy")

RESPONSES_PATHS = frozenset({"/v1/responses", "/responses"})
MODELS_PATHS = frozenset({"/v1/models", "/models"})


def make_handler(gateway: Gateway, token: str):
    expected = f"Bearer {token}".encode()
    limit = gateway.cfg.max_body_bytes

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "archolith-flex-proxy"

        def log_message(self, format, *args):  # noqa: A002 - stdlib signature; bodies are never logged
            log.debug("%s %s", self.command, self.path.split("?", 1)[0])

        def _send_json(self, status: int, payload: dict, headers: dict | None = None) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _fail(self, error: ProxyError) -> None:
            self._send_json(error.status, error.body(), error.headers())

        def _read_body(self) -> bytes | None:
            """The request body, read before any refusal: answering with it unread lets the OS reset the
            connection while the client is still sending (seen on Windows, WinError 10053)."""
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                self.close_connection = True
                self._fail(ProxyError(400, "invalid_request", "bad Content-Length"))
                return None
            if length > limit:
                self.close_connection = True
                self._fail(ProxyError(413, "request_too_large", f"body over {limit} bytes"))
                return None
            return self.rfile.read(length) if length else b""

        def _authorized(self) -> bool:
            got = (self.headers.get("Authorization") or "").encode()
            if hmac.compare_digest(got, expected):
                return True
            self.close_connection = True
            self._fail(ProxyError(401, "invalid_api_key", "unauthorized", error_type="authentication_error"))
            return False

        def _route(self) -> str:
            return self.path.split("?", 1)[0].rstrip("/")

        def do_GET(self):  # noqa: N802
            if not self._authorized():
                return
            if self._route() in MODELS_PATHS:
                self._send_json(200, {"object": "list", "data": [
                    {"id": gateway.cfg.model, "object": "model", "created": 0, "owned_by": "openai"}]})
            else:
                self._fail(ProxyError(404, "not_found", "not found"))

        def do_POST(self):  # noqa: N802
            raw = self._read_body()
            if raw is None or not self._authorized():
                return
            if self._route() not in RESPONSES_PATHS:
                self._fail(ProxyError(404, "not_found", "only POST /v1/responses is served"))
                return
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                self._fail(ProxyError(400, "invalid_json", "body is not JSON"))
                return
            try:
                request = gateway.prepare(body)  # request errors keep their 400 status, before any stream opens
            except ProxyError as error:
                self._fail(error)
                return
            if isinstance(body, dict) and body.get("stream"):
                self._stream(request)
                return
            try:
                response = gateway.send(request)
            except ProxyError as error:
                self._fail(error)
                return
            except Exception as error:  # noqa: BLE001 - never echo internals
                log.exception("proxy failure: %s", type(error).__name__)
                gateway.notice("proxy_failure", f"The backup hit an internal error ({type(error).__name__}), so this "
                                                "request got no reply. It needs a look.")
                self._fail(ProxyError(500, "proxy_failure", type(error).__name__))
                return
            self._send_json(200, response)

        def _write(self, events: list[dict]) -> bool:
            """Write numbered events; False once the client has gone (the call still completes and is booked)."""
            try:
                for event in sse.number(events, self._seq):
                    self.wfile.write(sse.encode(event))
                self._seq += len(events)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def _stream(self, request: dict) -> None:
            """Open the stream at once, keep it alive while the Flex call runs, then close it with the reply or an
            error event. A client's first-event and event-idle timers see events from the first second; its wall-clock
            stale timer is bounded by the call budget."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self._seq = 0
            opened = time.monotonic()
            pending = sse.shell(gateway.cfg.model, int(time.time()))
            outcome: dict = {}
            done = threading.Event()

            def work() -> None:
                try:
                    outcome["response"] = gateway.send(request)
                except ProxyError as error:
                    outcome["error"] = error
                except Exception as error:  # noqa: BLE001 - never echo internals
                    log.exception("proxy failure: %s", type(error).__name__)
                    gateway.notice("proxy_failure", f"The backup hit an internal error ({type(error).__name__}), so this "
                                                "request got no reply. It needs a look.")
                    outcome["error"] = ProxyError(500, "proxy_failure", type(error).__name__)
                finally:
                    done.set()

            threading.Thread(target=work, name="archolith-flex-call", daemon=True).start()
            alive = self._write(sse.opening(pending))
            while not done.wait(gateway.cfg.keepalive_s):
                if alive:
                    alive = self._write([sse.keepalive(pending)])
            if not alive:
                log.warning("client left before the reply; the call was still completed and booked")
                ended = "finished and was billed" if "response" in outcome else "failed"
                took = clock_text(time.monotonic() - opened)
                gateway.notice("client_left", f"The client stopped waiting (a timeout or a cancel) before the reply came. "
                                              f"The request {ended} after {took}, but the reply was lost. Send your "
                                              "message again.")
                return
            if "response" in outcome:
                self._write(sse.closing(outcome["response"]))
            else:
                error = outcome["error"]
                self._write([sse.error_event(error.code, error.message, error.param, error.error_type)])

    return Handler


def serve(gateway: Gateway, token: str, host: str, port: int) -> ThreadingHTTPServer:
    """A bound server; the caller runs `serve_forever()` (or a thread in tests)."""
    return ThreadingHTTPServer((host, port), make_handler(gateway, token))
