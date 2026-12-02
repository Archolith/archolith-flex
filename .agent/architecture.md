# archolith-flex architecture

Shared OpenAI Flex-tier client for the workspace's Python projects. Built 2026-11-10 from the best parts of seven
production clients (see "Sources"). Python >= 3.11, standard library only at runtime; `openai` and `httpx` are optional
extras used only by `adapters.py`. Import name `archolith_flex`, source under `src/archolith_flex/`, tests under `tests/`.

## Rules that every module keeps

1. A Flex capacity 429 (`flex_unavailable` / `resource_unavailable`) is a wait, never a stop. An o500 build was lost
   when a guard stopped on one.
2. Quota/billing (`insufficient_quota`, `billing_hard_limit_reached`, `credit_balance_*`, `provider_quota_exhausted`,
   "exceeded your current quota") and auth (401/403) always stop.
3. Never resend a request that may have been billed (timeout, connection drop after send) unless the caller opts in.
4. Honour the server's retry hint even when it is long (Flex sends ~300 s). Menhir capped hints at 60 s.
5. Never store or log provider messages: they can echo prompts or credentials. Log `ErrorInfo.label()` only.
6. A response on another service tier or not `completed` was still billed: raise with the response attached so the
   caller can account for it.

## Modules and interfaces

`exceptions.py` (done): `Kind`, `ErrorInfo(kind, status, code, type, request_id, retry_after_s, maybe_billed)`,
`FlexError(message, info)`, `Stopped`, `Deferred(message, retry_at, info)` (retry_at = epoch seconds),
`UncertainOutcome`, `TierMismatch(message, response)`, `IncompleteResponse(message, response)`.

`retry_after.py`: `parse_retry_after(headers, body=None, now=None) -> float | None`. Reads `retry-after-ms`, then
`retry-after` as seconds or an HTTP date (relative to `now`, epoch seconds, default `time.time()`), then OpenRouter's
body `error.metadata.headers["retry-after"]`. Header lookup is case-insensitive. Negative or unparseable -> None.

`errors.py`: `classify(exc: BaseException) -> ErrorInfo` and `classify_response(status, headers, body) -> ErrorInfo`.
`classify` handles openai SDK exceptions (duck-typed: `status_code`, `code`, `type`, `body`, `response.headers`,
class names `APITimeoutError`, `APIConnectionError`), httpx exceptions (duck-typed: `TimeoutException`,
`ConnectError` / `ConnectTimeout` = never sent, other `TransportError` = maybe sent), `FlexHTTPError` (defined here:
`status`, `headers`, `body`), and walks the chain (depth <= 8) to describe the failure only: `__cause__` always, `__context__` only from an
exception that does not classify itself; QUOTA/AUTH anywhere in it wins. `maybe_billed` is always
`outcome_of(exc) != "not_sent"`, never taken from the chain.
Mapping: 2xx on an exception OTHER (maybe_billed: it was received); 401/403 AUTH; 402 QUOTA unless it carries a retry
hint (then RATE_LIMIT); 429 billing code/type/message -> QUOTA, code or type in {flex_unavailable,
resource_unavailable} -> CAPACITY, else RATE_LIMIT; 408 and read timeouts TIMEOUT (maybe_billed); connection errors
CONNECTION (maybe_billed unless provably not sent); 504 and 520-527 SERVER (maybe_billed); other 5xx SERVER;
400/404/409/422 BAD_REQUEST; anything unrecognised OTHER with maybe_billed. Never raises.

**Outcome invariant.** `errors.outcome_of(exc)` -> `not_sent | maybe_sent | billed` is the one predicate every module
branches on. It reads only the raised exception, never its chain: `TierMismatch`/`IncompleteResponse`/
`UnrecordedResponse` billed; `AttemptFailed` its recorded `sent`; `UncertainOutcome` maybe_sent; `NotSent` (base of
`Deferred`, `CacheCoolingDown`, the cache and ledger refusals) not_sent unless its info is maybe_billed; `Stopped`
maybe_sent only when `info.maybe_billed`; other `FlexError` not_sent only with clean info; foreign exceptions by
their own HTTP status (not_sent for 400-499 except 408/499, and 500-503, 505-519) or a never-connected transport
class (ConnectError, ConnectTimeout, PoolTimeout, ConnectionRefusedError); an exception whose own request has
`x-stainless-retry-count` > 0 is maybe_sent first. Unknown is always maybe_sent. After a
reply arrives no layer raises not_sent: the cache and ledger raise `UnrecordedResponse(response)`. `NotSent.halts_run` marks refusals
that block all further work (ledger unresolved/budget/busy).

`policy.py`: `RetryPolicy` (frozen dataclass) with `capacity_attempts=8`, `rate_limit_attempts=6`, `base_s=15.0`,
`cap_s=300.0`, `jitter=True`, `max_hint_s=900.0`, `defer_over_s: float | None = None`, `retry_server_errors=False`,
`server_attempts=3`, `retry_uncertain=False`, `deadline_reserve_fraction=1/3`, `fallback_tier: str | None = None`,
`fallback_after_s: float | None = None`.
`Decision(action: "retry" | "defer" | "fallback" | "stop", wait_s: float, reason: str)`.
`decide(policy, info, attempt, *, now, deadline=None, call_budget_s=None, rng=None, start=None, fallen_back=False)
-> Decision`, pure. Fallback (opt-in, off by default) applies only to a not-billed CAPACITY error before any fallback
has happened: it replaces "stop" when the attempts are spent or the deadline would be missed, and fires early once
`now - start >= fallback_after_s`. The client then resends once per fallback on `fallback_tier` with no wait.
`attempt` = attempts already made for this error kind (1 after the first failure). Backoff for attempt n:
`b = min(cap_s, base_s * 2**(n-1))`; with jitter the wait is `uniform(b/2, b)` (equal jitter: never near zero, which
matters for Flex); then `wait = max(b_jittered, min(hint, max_hint_s))`. Stop when the kind is not retryable, the
kind's attempts are spent, or a deadline would be missed: `now + wait + reserve > deadline`, reserve =
`deadline_reserve_fraction * call_budget_s` (leave room for the next call). When `defer_over_s` is set and
`wait > defer_over_s`, return "defer" instead of sleeping (hand long waits to a persisted cooldown).
Retryable: CAPACITY, RATE_LIMIT; not-billed SERVER only with `retry_server_errors`; anything maybe_billed only with
`retry_uncertain` and only for TIMEOUT, CONNECTION and SERVER; not-billed CONNECTION/TIMEOUT (never sent) use
`server_attempts`.

`client.py`: `FlexClient(send, *, policy=RetryPolicy(), require_tier="flex", require_completed=True, sleep=time.sleep,
clock=time.time, on_event=None, rng=None)` and `AsyncFlexClient` (same, async `send`, `asyncio.sleep`).
`call(request: dict, *, deadline: float | None = None, call_budget_s: float | None = None) -> dict`.
Loop: `send(request)`; an inner terminal library error (`NotSent`, `Stopped`, `UncertainOutcome`, `TierMismatch`,
`IncompleteResponse`, `UnrecordedResponse`) passes through unchanged, except a not_sent one after a maybe-billed
attempt becomes `UncertainOutcome`; any other exception `classify` -> `decide`; retry sleeps, defer raises `Deferred`, stop raises
`UncertainOutcome` when `info.maybe_billed` else `Stopped`. On success: if `require_tier` and the response has a
`service_tier` different from it (or from `fallback_tier` after a fallback) -> `TierMismatch`; if
`require_completed` and the response has a `status` other than `completed` -> `IncompleteResponse`. `on_event(Event)`
gets `Event(kind: "retry" | "defer" | "fallback" | "stop" | "success", attempt, wait_s, label, elapsed_s,
served_tier)` for every transition. Attempt counters per Kind for not-sent
failures; all maybe-billed failures share one counter, so `retry_uncertain` resends at most `server_attempts` times.
On every exit, a call adds its maybe-billed failure count to the context variable `client.uncertain_attempts`. The
ledger and batch save the prior value, set 0, call, read n, and restore prior + n. They charge `n` extra
reservations on success and `max(1, n)` on an uncertain end. Admission reserves `reserve_attempts` (caller-set,
default 1) times the per-send ceiling. Optional `cancel: threading.Event`: checked before and
after each backoff wait. A sync wait uses `cancel.wait` with the default sleep; an async wait only checks `is_set()`.
Once set, the call raises `Cancelled(NotSent, halts_run)`, or `UncertainOutcome` if tainted.
`flex_request(body: dict) -> dict` returns a copy with `service_tier="flex"`.

`adapters.py`: `openai_responses_sender(client)` and `openai_chat_sender(client)` (call `responses.create` /
`chat.completions.create`; pop `extra_body` keys the SDK does not accept, e.g. `prompt_cache_options`, into
`extra_body=`; return `model_dump(mode="json")`, which the Responses sender returns without null-valued keys unless
`drop_none=False`, so output items can be sent back as input). `httpx_sender(*, base_url="https://api.openai.com",
endpoint="/v1/responses", api_key=None (default env OPENAI_API_KEY), timeout_s=900, client=None)` posting JSON and
raising `errors.FlexHTTPError` on non-2xx; the API key is resolved at construction (`ValueError` if missing).
Sender contract: one `send()` makes at most one HTTP attempt. SDK adapters use `client.with_options(max_retries=0)`,
or raise `ValueError` for a client without it whose `max_retries` is not 0. When `with_options` was used, an SDK
`APIConnectionError`/`APITimeoutError` whose direct cause never connected becomes `AttemptFailed(sent="not_sent")`; a decode failure after
success (or a 2xx with a non-JSON body) becomes `AttemptFailed(sent="maybe_sent")`. Imports of openai/httpx are lazy.

`cost.py`: `Usage(input_tokens, cached_tokens, cache_write_30m, cache_write_12h, output_tokens, reasoning_tokens)`;
`usage_from_response(resp) -> Usage` for Responses (`usage.input_tokens`, `input_tokens_details.cached_tokens`,
cache-write fields, as in the extraction pipeline it came from) and Chat (`prompt_tokens`,
`prompt_tokens_details.cached_tokens`, `completion_tokens`); raises ValueError on inconsistent usage (negative,
cached > input, unknown cache-write field). `Rates(input, cached_input, output, cache_write_30m=None,
cache_write_12h=None)` in USD per 1M tokens. `cost_usd(usage, rates) -> float` (cached tokens are a subset of input
and billed at the cached rate). `reservation_usd(request, rates, default_output_tokens=None, *,
extra_input_tokens=None) -> float`: upper bound before send = (UTF-8 bytes of the JSON request + `extra_input_tokens`)
x the highest input-side rate + the output cap (`max_output_tokens`, `max_completion_tokens`, `max_tokens`, else
`default_output_tokens`) x `n` x output rate. Input the bytes cannot bound (`previous_response_id`, `conversation`, a
stored `prompt` object, hosted tools, files and images) requires `extra_input_tokens`, else ValueError. The bound is
only as good as that estimate.

`cache.py`: generalised `ResponseCache` from an internal extraction pipeline (keep its behaviour
and its comments' lessons): request-hash key, per-key OS file lock (msvcrt / fcntl, never unlink lock files),
atomic fsync writes, states pending -> returned | not_submitted | capacity_wait | refused | indeterminate.
`execute(request, send: Callable[[], dict]) -> CachedResponse(response, cache_hit)`. Mapping by `outcome_of`:
`Deferred` -> capacity_wait with `retry_not_before`, later calls before it raise `CacheCoolingDown` (a `Deferred`);
not_sent -> not_submitted (resendable); billed -> refused with the response kept; maybe_sent -> indeterminate.
Refused and indeterminate raise `UnresolvedCall` until `resolve(key, ...)`/`forget(key)` by an operator.

`ledger.py`: generalised from an internal review pipeline's `Budget` as `SpendLedger(path, *,
daily_limit_usd=None, run_limit_usd=None, tz="UTC", max_request_bytes=None, default_output_tokens=None,
extra_input_tokens=None, lock_timeout_s=30)`. Every read-modify-write re-reads the file under a thread lock and the
cross-process `<path>.lock` (`LedgerBusy` after `lock_timeout_s`). `send(request, sender, rates) -> dict` reserves
`reservation_usd` before sending. A pending row blocks new calls (`OutcomeUnresolved`) unless it is this instance's
own call still in flight (rows carry `owner`), so one instance can run concurrent threads while crash leftovers and
other live instances block. `AlreadyBilled` for a key already present. `charge_pending()` settles pending rows
not in flight in this instance at their reserved hold (for an unattended caller that never resends). not_sent releases the reservation, billed
settles the cost, maybe_sent keeps the row pending. The daily limit counts pending reservations.

`batch.py`: `run_batch(items, client, checkpoint, *, workers=4, rates=None, max_usd=None, pin=None, on_progress=None,
default_output_tokens=None, extra_input_tokens=None, rerun=(), ...) -> BatchSummary`. Items are `(custom_id,
request)`. Before each send an attempt marker `{custom_id, attempt_id, request_hash, pin}` is fsynced to
`<checkpoint>.attempts`; checkpoint rows `{custom_id, request_hash, pin, attempt_id, status: ok | error | deferred |
uncertain | refused, response?, cost_usd?, label?, retry_at?}`. On resume (same request_hash and pin): `ok` is done;
`error` (not sent) and `deferred` run again; `uncertain` (maybe billed), `refused` (billed) and an attempt with no
result row (sent, then crashed) are held in `summary.uncertain` / `summary.refused` and only rerun when listed in
`rerun`. `max_usd` reserves before each start and halts once settled cost passes it; it holds only as far as the
reservation estimate does. Hard stops (QUOTA, AUTH, `halts_run` refusals, maybe-sent outcomes, checkpoint write
failures) start no new work. An interrupt stops new work and waits for in-flight calls before releasing the
checkpoint lock and re-raising. Duplicate custom_ids raise ValueError.

`proxy/` (package): an OpenAI Responses API proxy, `python -m archolith_flex.proxy --ledger PATH --token-file F
--api-key-file F [--host --port 8766 --daily-limit-usd 1.0 --tz --model gpt-6-luna]`. Built as the fallback provider
for any OpenAI Responses API client whose own provider can run out.
- Timeout flags (proxy only; defaults are the `ProxyConfig` fields, core archolith-flex defaults are not changed):
  `--call-budget-s 540 --upstream-timeout-s 200 --defer-over-s 330 --keepalive-s 5 --queue-timeout-s 20`.
  `--client-timeout-s N` (the client's stale-call timeout, commonly 600 s for reasoning models) logs a warning at
  startup when `worst_case_s` is not under it: queue wait + (1 - `RetryPolicy.deadline_reserve_fraction`) x budget +
  one upstream timeout, since a retry may still start while a third of the budget is left. Defaults: 580 s.
- `responses.normalize(body, ProxyConfig)`: forwards the client's Responses body (replayed encrypted reasoning
  included) with `model` pinned, `service_tier="flex"`, `store=false`, `max_output_tokens` defaulted (32k) and capped
  (64k), `stream`/`stream_options`/`background`/`temperature`/`top_p` removed. Refuses with 400 before sending:
  `previous_response_id`, `conversation`, stored `prompt` (nothing is stored upstream), and hosted tools (they bill
  per call outside token usage, so the ledger would undercount).
- `gateway.Gateway.respond(body)`: serialized calls; a ledger-only nonce so identical agent requests are not refused
  as `AlreadyBilled`; `FlexClient` (require flex, require completed) inside `SpendLedger.send`. Billed
  `TierMismatch`/`IncompleteResponse` return the paid reply; `BudgetExceeded` 429 `daily_budget_exceeded`; `Deferred`
  429 with `Retry-After`; quota 429 `insufficient_quota`; upstream 400 keeps `param`/`code`; `UncertainOutcome`
  charges the reservation (`SpendLedger.charge_pending`) and returns 502, never resending. Startup charges leftover
  pending rows. Assumes one proxy process per ledger file.
- Streams (`sse.py`, `server._stream`): the upstream call is never streamed. A `stream: true` client gets
  `response.created` and `response.in_progress` at once, an `in_progress` keepalive every 5 s while the Flex call
  runs (capacity waits included), then the reply as per-item added / deltas / done and the terminal event
  (`response.completed`, `.incomplete` or `.failed`), or an `error` event whose data carries `error` (the OpenAI SDK
  raises `APIError(body=...)` from it). Request errors (400) are returned before the stream opens. Why: agent clients count
  the whole call against a first-event timer (120 s, 300 s at high effort) and an event-idle timer (as low as 12 s),
  both reset by any parsed event, and a 600 s wall-clock stale timer that nothing resets. So
  the call budget is 540 s with a 200 s upstream timeout, and Flex capacity waits up to 330 s are slept, not
  returned. A client that leaves mid-wait does not stop the call; it is still booked. Verified 2026-12-01 with a
  real agent turn against a 320 s stub upstream.
- Notices (`notify.py`, `--telegram-token-file F --telegram-chat-file F`): the proxy posts Flex trouble to a
  Telegram chat because an agent client may not: it can buffer retry lines and drop them when a turn recovers, or
  rewrite provider errors into a generic reply. Every notice starts with `--notice-prefix` (`[backup model]`). Reported: capacity
  waits of `notify_wait_s` (30 s) or more and their recovery, capacity give-ups and deferrals, the daily cap, quota,
  key rejection, maybe-billed outcomes, upstream 400 (code and param only), a non-Flex tier, an incomplete reply, a
  busy 503, internal errors, and a client that disconnected mid-call (usually a client timeout). Each kind at most
  once per `--notify-throttle-s` (600 s; the daily cap hourly). Sent off the request thread; a send failure is logged
  by type and status only, since the URL holds the bot token. Notice text never carries upstream text.
  A capacity wait is one live message instead (`LiveNotice`): posted when the wait starts, edited every
  `--countdown-s` (15 s) with the time left (`retrying in 4:30`), then "retrying now" until the call ends, and
  finished with the outcome and elapsed time. Telegram does not notify on edits, so a wait is one alert; a second
  wait in the same call retargets the same message. Without an edit function it degrades to a start and an end line.
- `server`: stdlib `ThreadingHTTPServer`; `hmac.compare_digest` bearer check on every route; the body is read before
  any refusal; 413 over `max_body_bytes` (20 MB); only `POST /v1/responses` and `GET /v1/models` (served locally).
- Ported from archolith-context `archolith_proxy` (error envelope, bearer check, SSE headers) and archolith-bench
  `budget_proxy` (stdlib server, read-before-refuse, path allowlist, usage from SSE). Not ported: archolith's retry
  loop (resends maybe-billed calls, ignores `Retry-After`), its live SSE relay, its session circuit breaker.

## Sources (what came from where)

- Classification, billing codes, cause-chain walk, transient 402, safe labels: Menhir
  `src/menhir/infrastructure/openai_rate_limit.py`.
- Retry-After `-ms` and OpenRouter body: Menhir; HTTP-date form: an internal document-extraction pipeline.
- Deferring long waits to a persisted cooldown, never resending uncertain calls, response cache, spend ledger, cost with
  cached reads and cache writes, tier and completion checks: the same extraction pipeline.
- Deadline with a reserve for the next call, "never resend after a possible charge": an internal deadline-bound client.
- Capacity vs rate-limit separation and long capacity waits (15 x 2^n up to 300 s): archolith-bench `core/api.py`.
- Concurrent batch with input-pinned checkpoint and clean stop on quota: an internal batch runner.
