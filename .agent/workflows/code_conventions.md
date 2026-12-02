# Code Conventions — archolith-flex

## Style

- Python >= 3.11, standard library only at runtime. `openai` and `httpx` are imported lazily, only in `adapters.py`.
- Never store, log or put into exception messages any provider error message or request text: they can echo
  prompts or credentials. Use `ErrorInfo.label()` or the exception class name.
- Time comes from injected `clock` / `sleep` callables (epoch seconds) so tests run instantly.

## Naming

- Modules are nouns for what they hold (`cache`, `ledger`, `policy`); public functions are verbs (`classify`,
  `decide`, `run_batch`).

## File Organization

- `src/archolith_flex/<module>.py`, one test file per module in `tests/test_<module>.py`.
- `exceptions.py` is the only module every other module imports; keep it dependency-free.

## Testing

- `python -m pytest -q`. Tests use fakes for the SDK and httpx; they never make network calls.
- Write the counterexample first: the failure each rule exists to prevent (a capacity 429 treated as a stop, a
  timeout resent, a cost cap overshot by in-flight work).
- File locks differ by platform (msvcrt on Windows, fcntl elsewhere); run the suite on Linux too before release.
