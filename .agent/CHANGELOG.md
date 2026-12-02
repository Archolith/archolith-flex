# Changelog — archolith-flex

## Unreleased: 0.2.0, published as archolith-flex

- Renamed from the private `cth-flex` / `cth_flex` to `archolith-flex` / `archolith_flex`, version 0.2.0. Apache-2.0
  `LICENSE` and `NOTICE`; the README installs from PyPI.
- The proxy is client-neutral: notices start with `--notice-prefix` (default `[backup model]`, was a fixed agent
  name), and notice text says "the client" instead of naming one agent. The ledger nonce field is now
  `_archolith_flex_proxy_nonce`.
- `.agent/adoption.md` removed (internal migration notes).

## Unreleased: Flex Responses API proxy (2026-12-01)

- `archolith_flex.proxy` package (`python -m archolith_flex.proxy`): an OpenAI Responses API endpoint that sends every call as one
  pinned model on Flex through `FlexClient` inside `SpendLedger.send`, with a persistent daily cap. Built as an agent's
  fallback provider for when its own provider runs out.
- Replaces the `chat_proxy.py` module from `ec9be96` (never released). Chat Completions was the wrong wire: gpt-6-luna
  there refuses function tools with any `reasoning_effort` but `"none"` (HTTP 400, probed 2026-12-01). Responses
  takes tools with reasoning, and agents replay encrypted reasoning items, so the body passes through.
- Refuses server-side state (`previous_response_id`, `conversation`, stored `prompt`) and hosted tools, which bill
  outside token usage. Streams open at once with `response.created`, send an `in_progress` keepalive every 5 s
  through the Flex call, and end with the replayed reply or an `error` event; the call budget is 540 s (under
  a typical 600 s agent stale timeout), so the usual 300 s Flex capacity wait is slept instead of failing the turn.
- `SpendLedger.charge_pending()`: settles pending rows not in flight here at their reserved hold. The proxy calls it at
  startup and after a maybe-billed outcome, so an unattended bot is never blocked and the cap still holds.
- Live countdown for Flex capacity waits: one Telegram message edited with the time left, then the outcome
  (`--countdown-s`, default 15 s).
- Proxy Flex notices to Telegram (`--telegram-token-file`, `--telegram-chat-file`, `--notify-wait-s`,
  `--notify-throttle-s`): capacity waits, give-ups, the daily cap, quota and key errors, maybe-billed calls, tier
  and incomplete replies, busy refusals, and client disconnects, since an agent may hide these from its chat.
- Proxy CLI timeout flags (`--call-budget-s`, `--upstream-timeout-s`, `--defer-over-s`, `--keepalive-s`,
  `--queue-timeout-s`) and `--client-timeout-s`, which warns at startup when the worst-case call time does not fit
  under the client's wall-clock limit. Defaults unchanged; no core archolith-flex default changed.

## Unreleased: Responses replies without null fields

- `adapters.openai_responses_sender(drop_none=True)`: the dumped reply leaves out null-valued keys at every depth
  (list items are kept). The SDK dumped unset fields as null, some under Python aliases (`async_`), and the API
  rejected them with HTTP 400 when an output item was sent back as input (archolith-harness smoke, 2026-11-28).
  `drop_none=False` keeps the raw dump. `openai_chat_sender` is unchanged: Chat tool-call messages keep
  `content: null`.

## Unreleased: opt-in fallback to the standard tier

- `RetryPolicy(fallback_tier=None, fallback_after_s=None)` and `Decision` action `"fallback"`; `decide()` takes
  `start` and `fallen_back`. Off by default; meant for deadline-bound production paths, not Flex-only experiments.
- Only a non-maybe-billed capacity error falls back, once per call, after `fallback_after_s`, on a deadline miss, or
  when capacity attempts are spent. The resend is immediate with `service_tier` swapped (`Event` kind `"fallback"`).
- `on_response` accepts the fallback tier after a fallback; a missing tier is still a `TierMismatch`. New
  `Event.served_tier`, `served_tier(response)`, success label `ok, tier=...`.
- Rates may be `Rates` or `{tier: Rates}` (`SpendLedger.send`, `run_batch`, `reservation_usd`, new
  `settle_cost_usd`): settle at the reported tier, reserve at the highest. `run_batch` rows gain `served_tier`.

## 2026-11-10 — 0.1.5: caller-set reservation size

- `SpendLedger(reserve_attempts=...)` and `run_batch(reserve_attempts=...)`: the caller decides how many sends a
  spending cap reserves per call (default 1, unchanged). Set it to `server_attempts` under `retry_uncertain`.

## 2026-11-10 — 0.1.4: open re-audit findings (Medium and Low)

- Batch resume matches holds and finished rows per request hash and pin (B-N7). A rerun's `resolves` is written
  inside the attempt marker that starts the resend (B-N19). 0.1.0 error rows are held unless provably not sent
  (B-N20).
- Maybe-billed attempts behind a call are counted (`client.uncertain_attempts`) and charged by the ledger and batch
  on success and on an uncertain end (A-N11).
- The batch keeps a refused item's billed reply (B-N3), blocks the budget only with nothing in flight (B-N6), halts
  all workers on a `BaseException` (B-N12), and rejects a string `rerun` (B-N11).
- New `cancel` event for `run_batch` and `FlexClient`/`AsyncFlexClient`, and `Cancelled` (B-N16). Deferral waits
  end on an interrupt.
- Ledger:
  - no unlocked read in the constructor (B-N8);
  - bounded mutex wait (B-N21);
  - pending rows carry `started_at`/`pid`/`host` (B-N22);
  - in-flight cleanup when a reservation fails after its row is written (B-N23).
- Files are written ASCII-escaped (B-N13), and `os.replace` is retried on Windows `PermissionError` (B-N8). Request
  hashes are unchanged.
- `ResponseCache.forget` needs `force=True` for a refused entry; new `stored_response(key)` (B-N25).

## 2026-11-10 — 0.1.3: batch non-dict replies, SDK retry evidence

- SDK adapters read a wrapped connection error as not sent only when they turned SDK retries off themselves
  (`with_options`); a client without `with_options` is still accepted but its errors are never translated.
- `outcome_of` treats an exception whose own request carries `x-stainless-retry-count` > 0 as maybe sent, so a raw
  SDK sender with retries cannot turn a maybe-billed timeout into a "not sent" 429.
- A reply that is not a JSON dict is recorded `uncertain` (`non_dict_response`) instead of `ok`, and an old `ok` row
  without a dict reply is held on resume; neither is ever resent (re-audit lane B N1).

## 2026-11-10 — 0.1.2: send outcome is recorded, not inferred

- `outcome_of` reads only the raised exception (status, never-connected transport class, library type); the
  exception chain no longer decides billing. `classify` is descriptive; its `maybe_billed` comes from `outcome_of`.
- New `AttemptFailed(sent=...)` (adapters record the fact) and `UnrecordedResponse(response)` (a reply arrived but
  was not recorded; billed). Ledger pre-send failures are `ReservationRefused` / `LedgerUnavailable` (`NotSent`).
- Adapters turn SDK retries off via `with_options(max_retries=0)` or refuse the client; `httpx_sender` checks the
  key at construction.
- Client passes inner terminal errors through (keeps `retry_at`, `halts_run`, `.response`); maybe-billed resends
  share one budget.
- Reservations: whitelist hidden-input detection at input positions only, `extra_input_tokens` always added,
  integer validation.
- Behaviour change: a wrapped capacity 429 or a raw SDK connection error from a custom sender is now maybe billed
  and not retried. See `.agent/plans/archolith-flex-send-outcome-redesign-plan-2026-11-10.md` in the workspace.

## 2026-11-10 — 0.1.1: audit fixes (Critical and High)

- One outcome per failure (`outcome_of`: not_sent, maybe_sent, billed) used by cache, ledger and batch; unrecognised
  errors, 2xx-then-failure, 504 and 520-527 are maybe billed; a handled error in `__context__` no longer outranks the
  real failure.
- New `NotSent` base for pre-send refusals; `CacheCoolingDown` is a `Deferred`.
- Ledger: file and thread locks, re-read on every write, owner-tagged pending rows, daily limit counts pending.
- Batch: attempt markers, held `uncertain`/`refused` items with `rerun`, safe write failures, interrupt drain.
- Reservations: `max_tokens`, `n`, and required `extra_input_tokens` for server-side or media input.
- See `.agent/reviews/archolith-flex-correctness-audit-results.md`; Medium and Low findings remain open.

## 2026-11-10 — 0.1.0: initial library

- Flex client (sync and async) with per-kind retry policy, Retry-After parsing (seconds, `-ms`, HTTP date, body
  hints), deadline reserve, and deferral of long waits.
- Error classification: capacity is distinct from quota, billing and auth; timeouts are marked as maybe billed and
  are not resent.
- Strict tier and status checks on replies; billed refusals keep their response attached.
- Cost accounting including cached input and cache writes; worst-case reservation.
- Durable response cache, spend ledger with daily and run limits, and a resumable concurrent batch runner.
- Adapters for the OpenAI SDK (Responses and Chat) and raw httpx.
