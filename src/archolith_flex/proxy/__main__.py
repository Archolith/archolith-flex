"""CLI: python -m archolith_flex.proxy --ledger PATH --token-file F --api-key-file F [--host --port --daily-limit-usd]."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..ledger import SpendLedger
from ..policy import RetryPolicy
from .gateway import Gateway
from .notify import PREFIX, Notifier, TelegramChat
from .responses import ProxyConfig
from .server import serve

log = logging.getLogger("archolith_flex.proxy")


def _read_secret(path: str) -> str:
    value = Path(path).read_text("utf-8").strip()
    if not value:
        raise SystemExit(f"empty secret file: {path}")
    return value


def worst_case_s(cfg: ProxyConfig) -> float:
    """Longest a streamed request can stay open: the queue wait, then a retry may still start while the policy's
    deadline reserve (a fraction of the budget) is left, and that attempt can run a full upstream timeout."""
    last_start = (1 - RetryPolicy().deadline_reserve_fraction) * cfg.call_budget_s
    return cfg.queue_timeout_s + max(cfg.upstream_timeout_s, last_start + cfg.upstream_timeout_s)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m archolith_flex.proxy",
                                     description="Responses API proxy on the Flex tier with a daily spend cap")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--ledger", required=True, help="spend ledger JSON path")
    parser.add_argument("--daily-limit-usd", type=float, default=1.0)
    parser.add_argument("--tz", default="UTC")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--token-file", required=True, help="file holding the bearer token clients must send")
    parser.add_argument("--api-key-file", required=True, help="file holding the OpenAI API key")
    # Proxy-only timeouts; defaults come from ProxyConfig. Core archolith-flex defaults (RetryPolicy etc.) are untouched.
    base = ProxyConfig()
    parser.add_argument("--call-budget-s", type=float, default=base.call_budget_s,
                        help="total time one call may take, capacity retries included")
    parser.add_argument("--upstream-timeout-s", type=float, default=base.upstream_timeout_s,
                        help="HTTP timeout for one upstream attempt")
    parser.add_argument("--defer-over-s", type=float, default=base.defer_over_s,
                        help="answer 429 instead of waiting when Flex asks for a longer wait than this")
    parser.add_argument("--keepalive-s", type=float, default=base.keepalive_s,
                        help="seconds between stream keepalive events")
    parser.add_argument("--queue-timeout-s", type=float, default=base.queue_timeout_s,
                        help="how long a request waits for the in-flight call before a 503")
    parser.add_argument("--client-timeout-s", type=float, default=None,
                        help="the client's wall-clock limit (for example an agent's stale-call timeout); warns if the "
                             "call budget plus one upstream timeout does not fit under it")
    parser.add_argument("--telegram-token-file", help="file holding a Telegram bot token; enables Flex notices")
    parser.add_argument("--telegram-chat-file",
                        help="file holding the Telegram chat id, and an optional forum thread id on line 2")
    parser.add_argument("--notify-wait-s", type=float, default=base.notify_wait_s,
                        help="report Flex capacity waits at least this long")
    parser.add_argument("--notify-throttle-s", type=float, default=600.0,
                        help="send each kind of notice at most once per this many seconds (daily cap: hourly)")
    parser.add_argument("--countdown-s", type=float, default=15.0,
                        help="seconds between edits of the live Flex wait countdown message")
    parser.add_argument("--notice-prefix", default=PREFIX,
                        help=f"text that starts every notice (default {PREFIX!r})")
    args = parser.parse_args(argv)
    if bool(args.telegram_token_file) != bool(args.telegram_chat_file):
        parser.error("--telegram-token-file and --telegram-chat-file go together")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    for name in ("call_budget_s", "upstream_timeout_s", "defer_over_s", "keepalive_s", "queue_timeout_s",
                 "countdown_s"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    from ..adapters import httpx_sender

    cfg = ProxyConfig(model=args.model, call_budget_s=args.call_budget_s, upstream_timeout_s=args.upstream_timeout_s,
                      defer_over_s=args.defer_over_s, keepalive_s=args.keepalive_s,
                      queue_timeout_s=args.queue_timeout_s, notify_wait_s=args.notify_wait_s)
    notifier = None
    if args.telegram_token_file:
        chat = Path(args.telegram_chat_file).read_text("utf-8").split()
        if not chat:
            raise SystemExit(f"empty chat file: {args.telegram_chat_file}")
        telegram = TelegramChat(_read_secret(args.telegram_token_file), chat[0], chat[1] if len(chat) > 1 else None)
        notifier = Notifier(telegram.send, edit_text=telegram.edit, throttle_s=args.notify_throttle_s,
                            throttle_overrides={"daily_budget_exceeded": max(3600.0, args.notify_throttle_s)},
                            countdown_s=args.countdown_s, prefix=args.notice_prefix)
    worst = worst_case_s(cfg)
    if args.client_timeout_s is not None and worst >= args.client_timeout_s:
        log.warning("worst-case call time %.0fs (queue %.0fs + last retry start + upstream timeout %.0fs) is not "
                    "under the client limit %.0fs; the client may give up on a call the proxy still pays for",
                    worst, cfg.queue_timeout_s, cfg.upstream_timeout_s, args.client_timeout_s)
    ledger = SpendLedger(args.ledger, daily_limit_usd=args.daily_limit_usd, tz=args.tz,
                         default_output_tokens=cfg.default_output_tokens, extra_input_tokens=cfg.extra_input_tokens)
    send = httpx_sender(endpoint="/v1/responses", api_key=_read_secret(args.api_key_file),
                        timeout_s=cfg.upstream_timeout_s)
    server = serve(Gateway(cfg, ledger, send, notify=notifier), _read_secret(args.token_file), args.host, args.port)
    log.info("flex notices %s", "to telegram" if notifier else "off")
    log.info("listening on %s:%s model=%s daily_limit_usd=%.2f call_budget_s=%.0f upstream_timeout_s=%.0f "
             "defer_over_s=%.0f", args.host, args.port, args.model, args.daily_limit_usd, cfg.call_budget_s,
             cfg.upstream_timeout_s, cfg.defer_over_s)
    server.serve_forever()


if __name__ == "__main__":
    main()
