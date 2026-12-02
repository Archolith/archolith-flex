"""Operator notices for Flex trouble (capacity waits, deferrals, the daily cap, failures, a client that gave up).

An agent client may buffer retry chatter, drop it when a turn recovers, or rewrite provider errors into a generic
reply, so the proxy reports what it saw itself. Notices are best effort: sent off the request thread,
throttled per kind, and a failure to send is logged by type only (the Telegram URL holds the bot token).

A capacity wait is one live message instead: posted once, edited with the time left, and finished with the outcome.
Telegram does not notify on edits, so a wait costs one alert.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request
from typing import Callable

log = logging.getLogger("archolith_flex.proxy")

PREFIX = "[backup model]"


def _log_failure(what: str, error: BaseException) -> None:
    log.warning("%s not delivered (%s, status=%s)", what, type(error).__name__, getattr(error, "code", None))


class Notifier:
    def __init__(self, send_text: Callable[[str], int | None] | None, *,
                 edit_text: Callable[[int, str], None] | None = None, throttle_s: float = 600.0,
                 throttle_overrides: dict[str, float] | None = None, countdown_s: float = 15.0,
                 clock: Callable[[], float] = time.monotonic,
                 spawn: Callable[[Callable[[], None]], None] | None = None, prefix: str = PREFIX):
        self._send_text, self._edit_text = send_text, edit_text
        self.prefix = prefix
        self._throttle_s = throttle_s
        self._overrides = dict(throttle_overrides or {})
        self.countdown_s = countdown_s
        self._clock = clock
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._spawn = spawn or (lambda fn: threading.Thread(target=fn, name="archolith-flex-notice", daemon=True).start())

    def __call__(self, key: str, text: str) -> bool:
        """Queue a notice unless the same kind was sent within its throttle window. True when queued."""
        if self._send_text is None:
            return False
        now = self._clock()
        window = self._overrides.get(key, self._throttle_s)
        with self._lock:
            last = self._last.get(key)
            if last is not None and now - last < window:
                return False
            self._last[key] = now
        message = f"{self.prefix} {text}"
        self._spawn(lambda: self.send(message))
        return True

    def send(self, text: str) -> int | None:
        """Send now; the message id when the sender returns one. Never raises."""
        try:
            return self._send_text(text) if self._send_text else None
        except Exception as error:  # noqa: BLE001 - a notice must never affect a call
            _log_failure("notice", error)
            return None

    def edit(self, message_id: int, text: str) -> bool:
        try:
            self._edit_text(message_id, text)  # type: ignore[misc]
            return True
        except Exception as error:  # noqa: BLE001
            _log_failure("notice edit", error)
            return False

    def live(self, render: Callable[[float], str], seconds: float) -> "LiveNotice | None":
        """A message counting down `seconds`; `render(left_s)` gives its text. None when notices are off."""
        if self._send_text is None:
            return None
        return LiveNotice(self, render, seconds)


class LiveNotice:
    """One message edited every `countdown_s` with the time left, then finished with the outcome.

    Without an edit function (or when the first send gave no id) it degrades to a start and an end message."""

    def __init__(self, notifier: Notifier, render: Callable[[float], str], seconds: float):
        self._n = notifier
        self._lock = threading.Lock()
        self._render, self._end = render, notifier._clock() + seconds
        self._stop = threading.Event()
        self._final: str | None = None
        self.done = threading.Event()  # set when the final line is out (tests, shutdown)
        notifier._spawn(self._run)

    def retarget(self, render: Callable[[float], str], seconds: float) -> None:
        """A later wait in the same call: keep the message, count down the new wait."""
        with self._lock:
            self._render, self._end = render, self._n._clock() + seconds

    def finish(self, text: str) -> None:
        self._final = f"{self._n.prefix} {text}"
        self._stop.set()

    def _text(self) -> str:
        with self._lock:
            return f"{self._n.prefix} {self._render(max(0.0, self._end - self._n._clock()))}"

    def _run(self) -> None:
        try:
            last = self._text()
            message_id = self._n.send(last)
            editable = message_id is not None and self._n._edit_text is not None
            while not self._stop.wait(self._n.countdown_s):
                text = self._text()
                if editable and text != last:  # Telegram refuses an edit that changes nothing
                    editable = self._n.edit(message_id, text)  # type: ignore[arg-type]
                    last = text
            if self._final is not None:
                if not (editable and self._n.edit(message_id, self._final)):  # type: ignore[arg-type]
                    self._n.send(self._final)
        finally:
            self.done.set()


def clock_text(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


class TelegramChat:
    """Send and edit plain text in one Telegram chat (and forum thread) through the Bot API."""

    def __init__(self, token: str, chat_id: str, thread_id: str | None = None, *, timeout_s: float = 10.0):
        self._base = f"https://api.telegram.org/bot{token}/"
        self.chat_id, self.thread_id, self.timeout_s = chat_id, thread_id, timeout_s

    def _post(self, method: str, payload: dict) -> dict:
        request = urllib.request.Request(self._base + method, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout_s) as reply:  # noqa: S310 - fixed https host
            body = reply.read()
        try:
            return json.loads(body or b"{}")
        except ValueError:
            return {}

    def send(self, text: str) -> int | None:
        payload: dict = {"chat_id": self.chat_id, "text": text, "disable_web_page_preview": True}
        if self.thread_id:
            payload["message_thread_id"] = int(self.thread_id)
        result = self._post("sendMessage", payload).get("result")
        message_id = result.get("message_id") if isinstance(result, dict) else None
        return message_id if isinstance(message_id, int) else None

    def edit(self, message_id: int, text: str) -> None:
        self._post("editMessageText", {"chat_id": self.chat_id, "message_id": message_id, "text": text,
                                       "disable_web_page_preview": True})


def telegram_sender(token: str, chat_id: str, thread_id: str | None = None, *,
                    timeout_s: float = 10.0) -> Callable[[str], int | None]:
    """Send plain text to a Telegram chat; returns the message id."""
    return TelegramChat(token, chat_id, thread_id, timeout_s=timeout_s).send
