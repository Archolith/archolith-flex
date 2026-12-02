# archolith-flex

OpenAI Flex-tier client shared by the workspace's Python projects.

- Waits out Flex capacity (`429 flex_unavailable`, often with a ~300 s retry hint) instead of stopping.
- Stops at once on quota, billing and auth errors.
- Never resends a call that may already have been billed.
- Accounts cost, including cached reads and cache writes.
- Adds a durable response cache, a spend ledger and a resumable batch runner on top.

Built from the retry, accounting and batch logic of several production clients; `.agent/architecture.md` lists
what came from where.

Python 3.11+, standard library only. `openai` or `httpx` are needed only for the matching sender.

```sh
pip install archolith-flex            # core
pip install "archolith-flex[openai]"  # + OpenAI SDK sender
pip install "archolith-flex[httpx]"   # + raw HTTP sender
```

## Quick start

```python
from openai import OpenAI
from archolith_flex import FlexClient, RetryPolicy, flex_request
from archolith_flex.adapters import openai_responses_sender

sdk = OpenAI(timeout=900)  # the adapter turns SDK retries off itself
client = FlexClient(openai_responses_sender(sdk), policy=RetryPolicy(), on_event=print)
response = client.call(flex_request({"model": "gpt-6-luna", "input": "...", "max_output_tokens": 2000}))
```

`flex_request` returns a copy of the body with `service_tier="flex"`. By default the client also refuses replies
served on another tier or not `completed` (`require_tier="flex"`, `require_completed=True`). `AsyncFlexClient` is
the same API with an async `call`.

## Senders

A sender is any `send(request: dict) -> dict` that makes **at most one HTTP attempt per call**. The client owns
retries; a sender that retries internally can turn a maybe-billed attempt into one that looks unsent.

| Sender | Notes |
|---|---|
| `adapters.openai_responses_sender(client)` | `client.responses.create`. Rebuilds the client with `with_options(max_retries=0)`. Null fields are left out of the reply (`drop_none=False` keeps them), so output items can be sent back as input. |
| `adapters.openai_chat_sender(client)` | `client.chat.completions.create`, same rules. |
| `adapters.httpx_sender(base_url=..., endpoint="/v1/responses", api_key=None, timeout_s=900, client=None)` | Raw POST. Takes the key from `OPENAI_API_KEY` if not passed, and raises `ValueError` here if it is missing. Non-2xx raises `FlexHTTPError`. |

The SDK adapters refuse a client that has retries enabled and no `with_options`. They also record what they know:

- **Never connected:** an SDK connection error that provably never connected becomes `AttemptFailed(sent="not_sent")`
  and is retried. This happens only when the adapter turned retries off itself.
- **Reply not decoded:** a reply that arrived but could not be decoded becomes `AttemptFailed(sent="maybe_sent")`.

Keys the SDK signature does not accept (default `prompt_cache_options`) are moved into `extra_body`.

## What a call raises

All in `archolith_flex.exceptions` (and the package root).

| Exception | Meaning | Billed? |
|---|---|---|
| `Stopped` | Quota, billing, auth, bad request, or attempts/deadline spent | No, unless `info.maybe_billed` |
| `Deferred` | The wait (`retry_at`, epoch s) is longer than `RetryPolicy.defer_over_s`; come back later | No |
| `Cancelled` | Your `cancel` event stopped a resend (see Stopping) | No |
| `UncertainOutcome` | Timeout, dropped connection, or any failure without proof it was not sent. Also any end of a call after an earlier attempt may have been billed, even quota or auth. Never resent. | Maybe |
| `TierMismatch` / `IncompleteResponse` | The reply was on another tier, had no tier, or was not `completed`. `.response` attached. | Yes |
| `UnrecordedResponse` | A reply arrived but the cache or ledger could not record it. `.response` attached. | Yes |

`NotSent` is the base of every "nothing was sent" refusal (`Deferred`, `Cancelled`, cache and ledger refusals). Its
`halts_run` says whether the refusal blocks all further work or only this item.

## Retry policy

`RetryPolicy` defaults:

- **Capacity and rate limits:** Flex capacity gets 8 attempts and rate limits get 6.
- **Backoff:** `15 x 2^(n-1)` s, capped at 300 s, with equal jitter. A server hint (`Retry-After`, `-ms`, an HTTP
  date or a body hint) is honoured up to 900 s.
- **Deferring:** `defer_over_s` hands any longer wait back as `Deferred` instead of sleeping.
- **Server errors:** not retried unless `retry_server_errors=True` (`server_attempts=3`).
- **Maybe-billed failures:** never retried unless `retry_uncertain=True`, and then only timeouts, connection drops and
  server errors. All maybe-billed resends of one call share a single `server_attempts` budget.
- **Deadline:** `call(..., deadline=epoch_s, call_budget_s=...)` stops before a wait would miss the deadline and keeps
  `deadline_reserve_fraction` (1/3) of the budget in reserve.

`on_event` receives an `Event(kind, attempt, wait_s, label, elapsed_s)` for every retry, defer, stop and success.
Labels carry identifiers only, never provider message text.

### Optional fallback to the standard tier

Off by default: with no `fallback_tier`, nothing changes (Flex only, `TierMismatch` on any other or missing tier).
It is meant for deadline-bound production paths, not Flex-only experiments.

```python
policy = RetryPolicy(fallback_tier="default", fallback_after_s=120)
```

After a Flex capacity 429 (refused before billing, so a resend cannot double-charge), the call is resent at once on
`fallback_tier` when `fallback_after_s` has passed since it started, when the next backoff would miss the `deadline`,
or when capacity attempts run out. It falls back at most once per call; timeouts, server errors and maybe-billed
failures never fall back. `Event(kind="fallback")` is emitted, the success `Event` carries `served_tier`, and
`served_tier(response)` reads it from a response. After a fallback the response may report either tier.
Pass `rates={"flex": Rates(...), "default": Rates(...)}` to `SpendLedger.send`, `run_batch` and `reservation_usd`:
cost is settled at the reported tier's rates and reservations use the highest tier. `run_batch` rows carry
`served_tier`.

## Was it sent? The outcome model

Every failure has exactly one outcome, from `archolith_flex.outcome_of(exc)`:

- `not_sent`: safe to send again.
- `maybe_sent`: may have been billed, so it is never resent automatically.
- `billed`: a reply was charged.

The client, cache, ledger and batch all decide from this one function.

`outcome_of` reads only the raised exception itself, never its `__cause__`/`__context__` chain. A chain records how
errors were handled, not whether bytes reached the provider. `not_sent` needs direct evidence:

- **A refusal status on the exception:** 400–499 except 408 and 499, or 500–503 and 505–519.
- **A never-connected transport error:** `ConnectError`, `ConnectTimeout`, `PoolTimeout` or `ConnectionRefusedError`.
- **A library type that records the fact:** `NotSent`, or `AttemptFailed(sent="not_sent")`.

Anything else is `maybe_sent`. That includes every wrapper exception, and any OpenAI SDK error whose request shows an
earlier SDK retry (`x-stainless-retry-count` > 0).

Consequence: a capacity 429 that your code wraps in another exception is **not** retried. Put archolith-flex at the send
boundary (the adapters), not around code that wraps provider errors.

## Durable layers and how to stack them

```python
from archolith_flex import FlexClient, Rates, ResponseCache, SpendLedger

rates = Rates(input=1.25, cached_input=0.125, output=10.0)  # USD per 1M tokens
cache = ResponseCache("cache/")
ledger = SpendLedger("ledger.json", daily_limit_usd=5.0)
client = FlexClient(send)

response = cache.execute(request, lambda: ledger.send(request, client.call, rates)).response
```

Supported order, outermost first:

1. **Batch:** optional.
2. **Cache.**
3. **Ledger.**
4. **`FlexClient.call`.**
5. **Sender.**

Errors an inner layer has already decided (refusals, `Deferred`, billed replies) pass through the outer layers with
their `retry_at`, `halts_run` and `.response` intact. A ledger *around* the cache would count cache hits as spend,
so keep the ledger inside.

### `ResponseCache(dir)`

`execute(request, send)` returns `CachedResponse(response, cache_hit, key)` and keeps one response per request hash.

- **Capacity deferral:** remembered until its `retry_at` (`CacheCoolingDown`, a `Deferred`).
- **Maybe-sent or billed-but-refused outcome:** blocks the same request (`UnresolvedCall`) until an operator acts.
- **Operator tools:**
  - `resolve(key, response)` records a reply recovered elsewhere.
  - `forget(key)` drops a non-returned entry. A refused entry holds a billed reply, so it needs `force=True`; read the
    reply first with `stored_response(key)`.
  - `entries()` lists states.

### `SpendLedger(path, daily_limit_usd=None, run_limit_usd=None, tz="UTC", ...)`

`tz` sets where a day starts. UTC works everywhere; a named zone such as `"America/Chicago"` needs the
system time zone database, which Windows lacks without `pip install tzdata`.

`send(request, sender, rates)` does five things:

1. Reserves a worst-case cost before the call, under a cross-process file lock and a thread lock.
2. Blocks every call while an earlier outcome is unknown (`OutcomeUnresolved`).
3. Refuses a request already billed or in flight (`AlreadyBilled`).
4. Refuses anything over a limit (`BudgetExceeded`).
5. Records the actual cost after the reply.

Threads and processes may share one ledger file.

- **Refusals:** every refusal is a `NotSent`. A request that cannot be priced raises `ReservationRefused`, which is
  also a `ValueError`.
- **Pending rows:** they record `started_at`, `pid` and `host`. The refusal message says when a row may still be a live
  call; never resolve one of those.
- **Operator tools:** `pending()` lists unresolved keys. `resolve(key, cost_usd)` settles one; `resolve(key)` drops it
  when the call is known not billed.
- **Other options:**
  - `max_request_bytes` refuses long-context requests (`LongContext`).
  - `default_output_tokens` is used when a request has no output cap.
  - `extra_input_tokens` is described under Spending caps.
  - `lock_timeout_s` (30) bounds both lock waits (`LedgerBusy`).
  - `reserve_attempts` is described under Spending caps.

### `cost`

- `usage_from_response`, `cost_usd(usage, rates)` and `reservation_usd(request, rates, default_output_tokens,
  extra_input_tokens=...)` cover Responses and Chat Completions usage.
- `Rates` has optional `cache_write_30m` and `cache_write_12h` rates. Cache writes with an unreported lifetime are
  billed at the 12-hour rate, so the estimate is an upper bound.

## Spending caps

A reservation assumes one token per UTF-8 byte of the request at the highest input-side rate, plus the output cap
times `n`. Some input is not in the request bytes:

- `previous_response_id`, `conversation` or stored prompts;
- `item_reference` or reasoning items given by id;
- hosted tools or web search;
- images, files and audio.

Requests like these need `extra_input_tokens`, or the reservation is refused. A cap holds only as far as that
estimate does.

With `retry_uncertain=True`, a call may resend past failures that were themselves billed:

- **Charging:** the client publishes how many there were (`archolith_flex.client.uncertain_attempts`). The ledger and batch
  charge one reservation for each, on success and on an uncertain end. The count is lost if the send runs in another
  thread or task.
- **Reserving up front is your decision.** Set `reserve_attempts` on `SpendLedger` and `run_batch`.
  - **Default 1:** reserves one send. A cap can then be overshot by up to `server_attempts - 1` sends before the extra
    charge is recorded.
  - **`reserve_attempts=policy.server_attempts`:** admits a call only if its worst case fits. Charges are still per
    send.

## Batch runs

```python
from archolith_flex import run_batch

summary = run_batch(items, client, "runs/job.jsonl", workers=4, rates=rates, max_usd=2.0, pin="model-v1")
```

`items` are `(custom_id, request)` pairs, and `client` is anything with `.call(request) -> dict`. Progress goes to a
JSONL checkpoint, plus a `.attempts` sidecar written before each send.

**On the next run:**
- Finished items are skipped.
- Not-sent errors and deferred items run again.
- These are held in `summary.uncertain` / `summary.refused` and run again only when you pass `rerun=[ids]`:
  - maybe-billed items;
  - billed-but-refused items, which keep their reply in `summary.results`;
  - items sent with no recorded result, for example after a crash.
- Holds and finished rows are matched per request hash and `pin`, so switching versions and back never releases a
  hold.

**Stopping:**
- Quota, auth, a maybe-billed outcome or a blocking refusal stops new work. So does `max_usd`, which reserves before
  each start and is checked per run.
- A `BaseException` in a worker halts the run and propagates.
- Ctrl-C stops new work and waits for calls in flight.
- A second process on the same checkpoint gets `CheckpointBusy`.

`summary` (`BatchSummary`) reports `done`, `ok`, `errors`, `deferred`, `uncertain`, `refused`, `skipped_budget`,
`spent_usd`, `stopped_reason` and `results`.

## Stopping promptly

```python
import threading

cancel = threading.Event()  # one per run: it stays set
client = FlexClient(send, cancel=cancel)
run_batch(items, client, "runs/job.jsonl", cancel=cancel)
```

On Ctrl-C the batch sets the event. The client then stops resending: it raises `Cancelled`, or `UncertainOutcome` if
an earlier attempt may have been billed. Backoff and deferral waits end early. Setting the event yourself also
stops the batch from starting new work.

## Flex proxy

`python -m archolith_flex.proxy` is an OpenAI Responses API endpoint that sends every call on Flex, as one pinned
model, under a persistent daily spending cap. It is meant as the fallback provider for **one trusted agent client**,
protected by a bearer token. It is not a shared or public gateway.

```sh
python -m archolith_flex.proxy --ledger ledger.json --token-file proxy-token --api-key-file openai-key \
    --daily-limit-usd 1.0
```

- Streams stay open through Flex capacity waits by sending keepalive events.
- It refuses server-side state and hosted tools, which bill outside token usage.
- Optional notices go to a Telegram chat (`--telegram-token-file`, `--telegram-chat-file`, `--notice-prefix`).

Flags and design: `.agent/architecture.md`.

## Files on disk

- **What is written:** checkpoints, cache entries and the ledger are JSON written atomically. JSON is ASCII-escaped,
  and replacing a file is retried briefly on Windows `PermissionError`.
- **What is not stored:** provider error messages, which can echo prompts. Only labels and identifiers are kept.
- **Request hashes:** they are stable across versions, so existing checkpoints and caches keep matching.

## Develop

```sh
python -m pytest -q
```

Design notes: `.agent/architecture.md`. Data formats: `.agent/data_models.md`. History: `.agent/CHANGELOG.md`.
