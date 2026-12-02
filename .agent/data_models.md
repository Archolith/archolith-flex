# archolith-flex — Data Models

## Entities

- `ErrorInfo(kind, status, code, type, request_id, retry_after_s, maybe_billed)`: what `errors.classify` extracts
  from any exception. Holds no provider message text. `label()` gives a safe one-line description.
- `Event(kind, attempt, wait_s, label, elapsed_s, served_tier=None)`: what `FlexClient` reports to `on_event`
  (retry, defer, fallback, stop, success). `served_tier` is set on success events to the tier the response reports.
- `Usage` / `Rates`: token counts from a response, and prices in USD per million tokens (input, cached input, output,
  30-minute and 12-hour cache writes). Where rates are taken, a `{tier: Rates}` mapping is also accepted: settlement
  uses the served tier's rates, reservation the most expensive tier's.

## Enums

- `Kind`: capacity, rate_limit, quota, auth, timeout, connection, server, bad_request, other.
- `Decision.action`: retry, defer, fallback, stop.

## Durable stores

| Store | Format | Key | States |
|---|---|---|---|
| `ResponseCache(dir)` | one JSON file per request, written atomically, with a per-key lock file | `request_key(request)` = sha256 of canonical JSON | pending, returned, not_submitted, capacity_wait (`retry_not_before`), refused (response kept), indeterminate |
| `SpendLedger(path)` | one JSON file `{day: {key: {state, cost, reserved, owner?}}}`, re-read under a thread lock and `<path>.lock` on every write | request key per local day (`tz`) | pending (reserved, owner), returned (cost) |
| `run_batch` checkpoint | JSONL, append-only; the last row per `custom_id` wins; `<checkpoint>.lock` held for the run | `custom_id` + `request_hash` + `pin` | ok, error, deferred, uncertain, refused; rows with a response carry `served_tier` |
| `run_batch` attempts | `<checkpoint>.attempts` JSONL: `{custom_id, attempt_id, request_hash, pin}` before each send, `{custom_id, resolves: [...]}` when the operator reruns | `attempt_id` matched by a checkpoint row | open (sent, no result) or finished |

A pending ledger row, an unresolved cache entry, an `uncertain` or `refused` checkpoint row and an open attempt all
mean a call may have been billed. Each blocks a resend until an operator acts (`resolve`, `forget`, `rerun`), which
is deliberate.
