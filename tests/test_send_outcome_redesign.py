"""Counterexamples for the send-outcome redesign (re-audit findings N1-N18 at a62c844).

Plan: .agent/plans/archolith-flex-send-outcome-redesign-plan-2026-11-10.md. Safety property: nothing is `not_sent` unless
the raised exception itself carries direct evidence; a layer that already got a reply never raises `not_sent`.
New API names are imported inside each test so one missing name fails only that test.
"""
import json
import math

import httpx
import openai
import pytest

from archolith_flex.cache import ResponseCache
from archolith_flex.client import FlexClient
from archolith_flex.cost import Rates, reservation_usd
from archolith_flex.errors import FlexHTTPError, classify, classify_response, outcome_of
from archolith_flex.exceptions import (
    Deferred,
    ErrorInfo,
    IncompleteResponse,
    Kind,
    NotSent,
    Stopped,
    TierMismatch,
    UncertainOutcome,
)
from archolith_flex.policy import RetryPolicy

REQ = httpx.Request("POST", "https://api.openai.com/v1/responses")
OK = {"id": "r1", "status": "completed", "service_tier": "flex"}
RATES = Rates(input=1.0, cached_input=0.1, output=2.0)
NO_JITTER = RetryPolicy(jitter=False)
BILLED = {"status": "completed", "service_tier": "flex",
          "usage": {"input_tokens": 100, "output_tokens": 10}}


def real_429(code="flex_unavailable"):
    response = httpx.Response(429, request=REQ, json={"error": {"code": code, "message": "secret prompt",
                                                                "type": "invalid_request_error"}})
    return openai.RateLimitError("Error code: 429", response=response,
                                 body={"code": code, "message": "secret prompt"})


def connect_error():
    return httpx.ConnectError("refused", request=REQ)


class Sleeps:
    def __init__(self):
        self.calls = []

    def __call__(self, seconds):
        self.calls.append(seconds)


def client_for(send, sleeps=None, **policy):
    return FlexClient(send, sleep=sleeps if sleeps is not None else Sleeps(),
                      policy=RetryPolicy(jitter=False, **policy))


class StatusError(Exception):
    def __init__(self, status):
        super().__init__("status error")
        self.status_code = status
        self.response = None


# --------------------------------------------------------------------------------------------------------- N1

def _decode_failure():
    httpx.Response(200, request=REQ, content=b'{"a": "' + bytes([255]) + b'"}').json()


def _requests_conn_error():
    requests = pytest.importorskip("requests")
    raise requests.exceptions.ConnectionError("Connection aborted.")


def _aiohttp_disconnect():
    aiohttp = pytest.importorskip("aiohttp")
    raise aiohttp.ServerDisconnectedError()


@pytest.mark.parametrize("second_attempt", [_decode_failure, _requests_conn_error, _aiohttp_disconnect],
                         ids=["unicode-decode", "requests-connection", "aiohttp-disconnect"])
def test_n1_billed_second_attempt_inside_except_after_capacity_429_is_uncertain(second_attempt):
    pytest.importorskip("openai")
    calls, raised, sleeps = [], [], Sleeps()

    def sender(request):
        calls.append(1)
        try:
            raise real_429()
        except openai.RateLimitError:
            try:
                second_attempt()  # a second, billed POST made inline by the sender
            except pytest.skip.Exception:
                raise
            except Exception as exc:
                raised.append(exc)
                raise

    with pytest.raises(UncertainOutcome):
        client_for(sender, sleeps).call({})
    assert len(calls) == 1
    assert sleeps.calls == []
    assert outcome_of(raised[0]) == "maybe_sent"
    assert classify(raised[0]).maybe_billed is True


# --------------------------------------------------------------------------------------------------------- N2

def _tainted_uncertain():
    try:
        raise connect_error()
    except httpx.ConnectError as cause:
        try:
            raise UncertainOutcome("unknown", ErrorInfo(Kind.CONNECTION, maybe_billed=True)) from cause
        except UncertainOutcome as exc:
            return exc


def test_n2_uncertain_outcome_raised_from_connect_error_keeps_its_own_verdict():
    uo = _tainted_uncertain()
    assert classify(uo).maybe_billed is True
    try:
        raise RuntimeError("wrapper") from uo
    except RuntimeError as wrapper:
        assert outcome_of(wrapper) == "maybe_sent"


def test_n2_outer_client_does_not_resend_an_inner_uncertain_outcome():
    calls = []

    def inner_send(request):
        calls.append(1)
        raise _tainted_uncertain()

    with pytest.raises(UncertainOutcome):
        client_for(inner_send).call({})
    assert len(calls) == 1


# --------------------------------------------------------------------------------------------------------- N3

def _openai_client(handler, max_retries):
    return openai.OpenAI(api_key="sk-test", max_retries=max_retries,
                         http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_n3_adapter_never_lets_the_sdk_retry_a_possibly_billed_call():
    from archolith_flex.adapters import openai_responses_sender
    hits = []

    def handler(request):
        hits.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    send = openai_responses_sender(_openai_client(handler, max_retries=2))
    with pytest.raises(Exception) as caught:
        send({"model": "m", "input": "x"})
    assert len(hits) == 1
    assert outcome_of(caught.value) == "maybe_sent"


def test_n3_sdk_client_without_with_options_and_retries_is_refused_at_construction():
    from archolith_flex.adapters import openai_chat_sender, openai_responses_sender

    class Bare:
        max_retries = 2

        class responses:
            create = staticmethod(lambda **kw: None)

        class chat:
            class completions:
                create = staticmethod(lambda **kw: None)

    with pytest.raises(ValueError):
        openai_responses_sender(Bare())
    with pytest.raises(ValueError):
        openai_chat_sender(Bare())


def test_n3_sdk_connection_error_through_the_adapter_is_not_sent_and_retried():
    from archolith_flex.adapters import openai_responses_sender
    from archolith_flex.exceptions import AttemptFailed
    hits = []

    def handler(request):
        hits.append(1)
        if len(hits) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"id": "r1", "object": "response", "status": "completed",
                                         "service_tier": "flex", "output": [], "model": "m", "created_at": 0,
                                         "parallel_tool_calls": False, "tool_choice": "auto", "tools": []})

    send = openai_responses_sender(_openai_client(handler, max_retries=0))
    with pytest.raises(AttemptFailed) as caught:
        send({"model": "m", "input": "x"})
    assert caught.value.sent == "not_sent"
    assert outcome_of(caught.value) == "not_sent"
    assert len(hits) == 1

    hits.clear()
    sleeps = Sleeps()
    result = client_for(openai_responses_sender(_openai_client(handler, max_retries=0)), sleeps).call(
        {"model": "m", "input": "x"})
    assert result["status"] == "completed"
    assert len(hits) == 2
    assert len(sleeps.calls) == 1


def _sdk_connection_error():
    try:
        raise connect_error()
    except httpx.ConnectError as cause:
        try:
            raise openai.APIConnectionError(request=REQ) from cause
        except openai.APIConnectionError as exc:
            return exc


def test_n3_raw_sdk_connection_error_from_a_caller_sender_is_maybe_sent():
    exc = _sdk_connection_error()
    assert outcome_of(exc) == "maybe_sent"
    assert classify(exc).maybe_billed is True
    calls = []

    def sender(request):
        calls.append(1)
        raise _sdk_connection_error()

    with pytest.raises(UncertainOutcome):
        client_for(sender).call({})
    assert len(calls) == 1


# --------------------------------------------------------------------------------------------------------- N4-N8

def test_n4_nullable_schema_type_list_does_not_raise_or_need_extra_tokens():
    request = {
        "model": "m", "input": "hi", "max_output_tokens": 100,
        "text": {"format": {"type": "json_schema", "name": "x", "schema": {
            "type": "object", "properties": {"a": {"type": ["string", "null"]}}}}},
        "tools": [{"type": "function", "name": "f", "parameters": {
            "type": "object", "properties": {"b": {"type": ["integer", "null"]}}}}],
    }
    size = len(json.dumps(request, ensure_ascii=False).encode("utf-8"))
    assert reservation_usd(request, RATES) == pytest.approx((size * 1.0 + 100 * 2.0) / 1e6)


def test_n5_extra_input_tokens_is_added_even_without_detected_hidden_input():
    request = {"model": "m", "input": "hi", "max_output_tokens": 10}
    base = reservation_usd(request, RATES)
    bumped = reservation_usd(request, RATES, extra_input_tokens=50_000)
    assert bumped - base == pytest.approx(50_000 * 1.0 / 1e6)


HIDDEN_REQUESTS = {
    "item_reference": {"model": "m", "max_output_tokens": 10,
                       "input": [{"type": "item_reference", "id": "msg_abc"}]},
    "reasoning-by-id": {"model": "m", "max_output_tokens": 10,
                        "input": [{"type": "reasoning", "id": "rs_1", "summary": []}]},
    "chat-web-search": {"model": "m", "max_tokens": 10, "web_search_options": {},
                        "messages": [{"role": "user", "content": "hi"}]},
}


@pytest.mark.parametrize("name", sorted(HIDDEN_REQUESTS))
def test_n6_hidden_input_the_bytes_do_not_bound_needs_extra_input_tokens(name):
    request = HIDDEN_REQUESTS[name]
    with pytest.raises(ValueError):
        reservation_usd(request, RATES)
    assert reservation_usd(request, RATES, extra_input_tokens=1000) > 0


PLAIN = {"model": "m", "input": "hi", "max_output_tokens": 10}


@pytest.mark.parametrize("bad", [math.nan, -1, 1.5, True, "5"], ids=repr)
def test_n7_bad_extra_input_tokens_is_rejected(bad):
    with pytest.raises(ValueError):
        reservation_usd(PLAIN, RATES, extra_input_tokens=bad)


@pytest.mark.parametrize("bad", [math.nan, -1, 1.5, True], ids=repr)
@pytest.mark.parametrize("field", ["max_output_tokens", "max_completion_tokens", "max_tokens"])
def test_n7_bad_output_cap_is_rejected(field, bad):
    with pytest.raises(ValueError):
        reservation_usd({"model": "m", "input": "hi", field: bad}, RATES)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, math.nan], ids=repr)
def test_n7_bad_n_is_rejected(bad):
    with pytest.raises(ValueError):
        reservation_usd({**PLAIN, "n": bad}, RATES)


def test_n7_valid_boundaries_are_accepted():  # regression guard: validation must not reject legal values
    assert reservation_usd({**PLAIN, "max_output_tokens": 0, "n": 1}, RATES, extra_input_tokens=0) > 0


LOCAL_REQUESTS = {
    "image_url-param-name": {"model": "m", "input": "hi", "max_output_tokens": 10, "tools": [
        {"type": "function", "name": "f", "parameters": {"type": "object", "properties": {
            "image_url": {"type": "string"}, "file_id": {"type": "string"}}}}]},
    "chat-function-tool": {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}],
                           "tools": [{"type": "function", "function": {"name": "f", "parameters": {
                               "type": "object", "properties": {"image_url": {"type": "string"}}}}}]},
    "metadata-file_id": {"model": "m", "input": "hi", "max_output_tokens": 10, "metadata": {"file_id": "local-1"}},
    "plain-function-tool": {"model": "m", "input": "hi", "max_output_tokens": 10,
                            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}]},
}


@pytest.mark.parametrize("name", sorted(LOCAL_REQUESTS))
def test_n8_local_requests_are_not_mistaken_for_hidden_input(name):
    assert reservation_usd(LOCAL_REQUESTS[name], RATES) > 0


# --------------------------------------------------------------------------------------------------------- N9

def test_n9_missing_api_key_fails_at_construction_not_at_send(monkeypatch):
    from archolith_flex.adapters import httpx_sender
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        httpx_sender()
    httpx_sender(api_key="sk-x")  # an explicit key still constructs


# --------------------------------------------------------------------------------------------------------- N10

MAYBE_SENT_STATUSES = [0, 100, 302, 408, 499, 504, 520, 599, 600, 999]
NOT_SENT_STATUSES = [400, 401, 404, 429, 500, 503]


@pytest.mark.parametrize("status", MAYBE_SENT_STATUSES)
def test_n10_unproven_statuses_are_maybe_sent(status):
    exc = StatusError(status)
    assert outcome_of(exc) == "maybe_sent"
    assert classify(exc).maybe_billed is True


@pytest.mark.parametrize("status", NOT_SENT_STATUSES)
def test_n10_refusal_statuses_are_not_sent(status):  # regression guard
    exc = StatusError(status)
    assert outcome_of(exc) == "not_sent"
    assert classify(exc).maybe_billed is False


# --------------------------------------------------------------------------------------------------------- N12

def test_n12_one_shared_resend_budget_for_maybe_billed_failures():
    calls = []

    def send(request):
        calls.append(1)
        if len(calls) % 2:
            raise httpx.ReadTimeout("slow", request=REQ)
        raise FlexHTTPError(504)

    with pytest.raises(UncertainOutcome):
        client_for(send, retry_uncertain=True, server_attempts=3).call({})
    assert len(calls) <= 3


# --------------------------------------------------------------------------------------------------------- N13

class _UncertainNotSent(UncertainOutcome, NotSent):
    pass


class _StoppedNotSent(Stopped, NotSent):
    pass


@pytest.mark.parametrize("build", [
    lambda info: Deferred("wait", 1.0, info=info),
    lambda info: _UncertainNotSent("x", info),
    lambda info: _StoppedNotSent("x", info),
], ids=["deferred", "uncertain-notsent", "stopped-notsent"])
def test_n13_maybe_billed_info_beats_the_notsent_type(build):
    exc = build(ErrorInfo(Kind.TIMEOUT, maybe_billed=True))
    assert outcome_of(exc) == "maybe_sent"


# --------------------------------------------------------------------------------------------------------- N14

def test_n14_cache_cooling_down_inside_a_client_stays_a_deferral_with_its_retry_at():
    from archolith_flex.cache import CacheCoolingDown
    retry_at = 1_234_567.0

    def send(request):
        raise CacheCoolingDown(retry_at)

    with pytest.raises(NotSent) as caught:
        client_for(send).call({})
    assert isinstance(caught.value, Deferred)
    assert not isinstance(caught.value, Stopped)
    assert caught.value.retry_at == retry_at


class _HaltsRun(NotSent):
    halts_run = True


def test_n14_notsent_with_halts_run_passes_through_unchanged():
    original = _HaltsRun("budget")

    def send(request):
        raise original

    with pytest.raises(NotSent) as caught:
        client_for(send).call({})
    assert caught.value is original
    assert caught.value.halts_run is True


def test_n14_passthrough_notsent_after_a_tainting_timeout_becomes_uncertain():
    calls = []

    def send(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=REQ)  # maybe billed, resent under retry_uncertain
        raise _HaltsRun("budget")

    with pytest.raises(UncertainOutcome) as caught:
        client_for(send, retry_uncertain=True).call({})
    assert not isinstance(caught.value, NotSent)
    assert outcome_of(caught.value) == "maybe_sent"
    assert len(calls) == 2


# --------------------------------------------------------------------------------------------------------- N15

def test_n15_quota_after_a_maybe_billed_attempt_is_uncertain_and_not_retried():
    calls = []

    def send(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=REQ)
        raise FlexHTTPError(402, body={"error": {"code": "insufficient_quota"}})

    with pytest.raises(UncertainOutcome) as caught:
        client_for(send, retry_uncertain=True).call({})
    assert len(calls) == 2
    assert caught.value.info is not None and caught.value.info.maybe_billed is True


# --------------------------------------------------------------------------------------------------------- N16

def test_n16_ledger_settle_failure_after_a_billed_reply_is_unrecorded_response(tmp_path):
    from archolith_flex.cache import exclusive_lock
    from archolith_flex.exceptions import UnrecordedResponse
    from archolith_flex.ledger import LedgerBusy, SpendLedger

    path = tmp_path / "ledger.json"
    ledger = SpendLedger(path, lock_timeout_s=0.1)
    held = []

    def sender(request):
        holder = exclusive_lock(path.with_name(path.name + ".lock"), LedgerBusy, "held")
        holder.__enter__()  # another writer owns the ledger when the billed reply comes back
        held.append(holder)
        return BILLED

    request = {"input": "x", "max_output_tokens": 10}
    try:
        with pytest.raises(UnrecordedResponse) as caught:
            ledger.send(request, sender, RATES)
    finally:
        for holder in held:
            holder.__exit__(None, None, None)
    assert caught.value.response == BILLED
    assert outcome_of(caught.value) == "billed"
    assert not isinstance(caught.value, NotSent)
    assert len(ledger.pending()) == 1  # the reservation is retained until an operator resolves it


def test_n16_cache_failure_storing_a_returned_reply_is_unrecorded_response_and_not_resendable(tmp_path, monkeypatch):
    import archolith_flex.cache as cache_module
    from archolith_flex.cache import UnresolvedCall
    from archolith_flex.exceptions import UnrecordedResponse

    real = cache_module.atomic_json

    def failing_write(path, value):
        if isinstance(value, dict) and value.get("state") == "returned":
            raise OSError("disk full")
        real(path, value)

    cache = ResponseCache(tmp_path / "cache")
    request = {"input": "x"}
    sends = []

    def send():
        sends.append(1)
        return dict(OK)

    monkeypatch.setattr(cache_module, "atomic_json", failing_write)
    with pytest.raises(UnrecordedResponse) as caught:
        cache.execute(request, send)
    assert caught.value.response == OK
    assert outcome_of(caught.value) == "billed"
    assert dict(cache.entries()) == {cache.key(request): "pending"}
    monkeypatch.setattr(cache_module, "atomic_json", real)
    with pytest.raises(UnresolvedCall):
        cache.execute(request, send)
    assert len(sends) == 1


# --------------------------------------------------------------------------------------------------------- N18

@pytest.mark.parametrize("cls,message", [(TierMismatch, "tier"), (IncompleteResponse, "incomplete")])
def test_n18_billed_refusal_inside_a_client_reaches_the_caller_with_its_response(cls, message):
    reply = {"id": "r9", "status": "completed", "service_tier": "default"}
    original = cls(message, reply)

    def send(request):
        raise original

    with pytest.raises(cls) as caught:
        client_for(send).call({})
    assert caught.value.response == reply
    assert outcome_of(caught.value) == "billed"


# ------------------------------------------------------------------------------- adapter decode failures (design 3)

def test_adapter_decode_failure_after_success_is_attempt_failed_maybe_sent():
    from archolith_flex.adapters import httpx_sender, openai_responses_sender
    from archolith_flex.exceptions import AttemptFailed

    class Broken:
        def model_dump(self, **kw):
            raise KeyError("boom")

    class FakeSDK:
        max_retries = 0

        def with_options(self, **kw):
            return self

        class responses:
            create = staticmethod(lambda **kw: Broken())

    with pytest.raises(AttemptFailed) as caught:
        openai_responses_sender(FakeSDK())({"model": "m"})
    assert caught.value.sent == "maybe_sent"
    assert outcome_of(caught.value) == "maybe_sent"

    class BadJson:
        def post(self, *a, **kw):
            return httpx.Response(200, request=REQ, content=b"not json")

    with pytest.raises(AttemptFailed) as caught:
        httpx_sender(api_key="k", client=BadJson())({})
    assert caught.value.sent == "maybe_sent"


# ------------------------------------------------------------------------------------------- regression guards

def test_guard_direct_capacity_429_is_still_retried():
    calls, sleeps = [], Sleeps()

    def send(request):
        calls.append(1)
        if len(calls) == 1:
            raise real_429()
        return dict(OK)

    assert client_for(send, sleeps).call({}) == OK
    assert len(calls) == 2
    assert len(sleeps.calls) == 1


@pytest.mark.parametrize("exc", [
    httpx.ConnectError("x", request=REQ),
    httpx.ConnectTimeout("x", request=REQ),
    httpx.PoolTimeout("x", request=REQ),
], ids=["connect-error", "connect-timeout", "pool-timeout"])
def test_guard_never_connected_transport_errors_are_not_sent(exc):
    assert outcome_of(exc) == "not_sent"
    assert classify(exc).maybe_billed is False


def test_guard_read_timeout_is_maybe_sent():
    exc = httpx.ReadTimeout("x", request=REQ)
    assert outcome_of(exc) == "maybe_sent"
    assert classify(exc).maybe_billed is True


def test_guard_flex_http_error_capacity_429_is_capacity_and_not_billed():
    info = classify_response(429, body={"error": {"code": "flex_unavailable", "message": "no"}})
    assert info.kind is Kind.CAPACITY
    assert info.maybe_billed is False


# --- Added by the implementer: edges the plan names that the counterexamples above do not reach. ---


def test_uncertain_outcome_wins_over_notsent_without_info():
    class Both(UncertainOutcome, NotSent):
        pass

    assert outcome_of(Both("x")) == "maybe_sent"


def test_b_n5_ledger_reservation_refusal_is_not_sent_and_leaves_no_row(tmp_path):
    from archolith_flex.ledger import SpendLedger

    path = tmp_path / "ledger.json"
    with pytest.raises(NotSent) as err:  # no output cap: nothing could be sent
        SpendLedger(path).send({"input": "x"}, lambda r: pytest.fail("sent"), RATES)
    assert isinstance(err.value, ValueError) and outcome_of(err.value) == "not_sent"
    assert not err.value.halts_run
    assert SpendLedger(path).send({"input": "x", "max_output_tokens": 5}, lambda r: BILLED, RATES) == BILLED


def test_b_n5_corrupt_ledger_is_not_sent_and_halts(tmp_path):
    from archolith_flex.ledger import SpendLedger

    path = tmp_path / "ledger.json"
    ledger = SpendLedger(path)
    path.write_text("{not json", "utf-8")  # corrupted after construction, e.g. by another process
    with pytest.raises(NotSent) as err:
        ledger.send({"input": "x", "max_output_tokens": 5}, lambda r: pytest.fail("sent"), RATES)
    assert outcome_of(err.value) == "not_sent" and err.value.halts_run


def test_n13_batch_holds_a_maybe_billed_deferred_instead_of_requeueing(tmp_path):
    from archolith_flex.batch import run_batch

    class Client:
        def __init__(self):
            self.calls = 0

        def call(self, request):
            self.calls += 1
            raise Deferred("x", 1e12, ErrorInfo(Kind.CAPACITY, maybe_billed=True))

    client = Client()
    cp = tmp_path / "cp.jsonl"
    summary = run_batch([("a", {"cid": "a"})], client, cp, workers=1)
    assert summary.deferred == [] and summary.uncertain == ["a"]
    run_batch([("a", {"cid": "a"})], client, cp, workers=1)
    assert client.calls == 1


@pytest.mark.parametrize("reply", [None, ["a", "list"], "text"], ids=["none", "list", "str"])
def test_b_n1_batch_non_dict_reply_is_held_not_resent_on_resume(tmp_path, reply):
    from archolith_flex.batch import run_batch

    class Client:
        def __init__(self):
            self.calls = 0

        def call(self, request):
            self.calls += 1
            return reply

    client = Client()
    cp = tmp_path / "cp.jsonl"
    first = run_batch([("a", {"cid": "a"})], client, cp, workers=1)
    assert first.ok == 0 and first.uncertain == ["a"]
    for _ in range(2):
        again = run_batch([("a", {"cid": "a"})], client, cp, workers=1)
        assert again.uncertain == ["a"]
    assert client.calls == 1


def test_b_n1_old_ok_row_without_dict_reply_is_held_on_resume(tmp_path):
    # A checkpoint written by 0.1.2 or earlier: status ok with a non-dict reply. It was billed; never resend it.
    from archolith_flex.batch import run_batch

    class Client:
        def __init__(self, reply):
            self.reply, self.calls = reply, 0

        def call(self, request):
            self.calls += 1
            return self.reply

    cp = tmp_path / "cp.jsonl"
    run_batch([("a", {"cid": "a"})], Client({"ok": True}), cp, workers=1)
    rows = [json.loads(line) for line in cp.read_text("utf-8").splitlines() if line.strip()]
    rows[-1]["response"] = "text"
    cp.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    client = Client({"ok": True})
    summary = run_batch([("a", {"cid": "a"})], client, cp, workers=1)
    assert client.calls == 0 and summary.uncertain == ["a"]


# --- Advisor review of the redesign plan. ---


def _wrapped_connect_error():
    try:
        raise httpx.ConnectError("refused", request=REQ)
    except httpx.ConnectError as inner:
        try:
            raise openai.APIConnectionError(request=REQ) from inner
        except openai.APIConnectionError as outer:
            return outer


def test_adv1_client_without_with_options_never_gets_a_not_sent_translation():
    # A wrapper with only .responses.create may sit over a retrying SDK client: no proof of a single attempt.
    from archolith_flex.adapters import openai_responses_sender

    calls = []

    class Create:
        def create(self, **kw):
            calls.append(1)
            raise _wrapped_connect_error()

    class Wrapper:
        responses = Create()

    with pytest.raises(UncertainOutcome):
        client_for(openai_responses_sender(Wrapper())).call({"model": "m"})
    assert len(calls) == 1


def test_adv2_sdk_retry_after_a_timeout_then_429_is_maybe_sent():
    # A caller's own SDK sender with retries: attempt 1 times out (maybe billed), attempt 2 gets a 429.
    hits = []

    def handler(request):
        hits.append(request.headers.get("x-stainless-retry-count"))
        if len(hits) == 1:
            raise httpx.ReadTimeout("t", request=request)
        return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded", "message": "x"}},
                              headers={"retry-after-ms": "1"})

    sdk = openai.OpenAI(api_key="k", max_retries=1, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(openai.RateLimitError) as caught:
        sdk.responses.create(model="m", input="x")
    assert hits == ["0", "1"]
    assert outcome_of(caught.value) == "maybe_sent" and classify(caught.value).maybe_billed
    sends = []

    def send(request):
        sends.append(1)
        raise caught.value

    with pytest.raises(UncertainOutcome):
        client_for(send).call({"model": "m"})
    assert len(sends) == 1


def test_adv2_first_attempt_429_is_still_not_sent():
    # Guard: retry count 0 on the exception's own request keeps the status rule (capacity is still retried).
    first = real_429()
    first.response.request.headers["x-stainless-retry-count"] = "0"
    assert outcome_of(first) == "not_sent"


def test_adv4_async_sdk_connect_error_is_translated_and_retried():
    import asyncio

    from archolith_flex.adapters import openai_responses_sender
    from archolith_flex.client import AsyncFlexClient

    hits = []

    async def handler(request):
        hits.append(1)
        if len(hits) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"id": "r1", "object": "response", "status": "completed",
                                         "service_tier": "flex", "output": [], "model": "m", "created_at": 0,
                                         "parallel_tool_calls": False, "tool_choice": "auto", "tools": []})

    sdk = openai.AsyncOpenAI(api_key="k", max_retries=2,
                             http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    client = AsyncFlexClient(openai_responses_sender(sdk), sleep=sleep, policy=RetryPolicy(jitter=False))
    result = asyncio.run(client.call({"model": "m", "input": "x"}))
    assert result["status"] == "completed" and len(hits) == 2 and len(sleeps) == 1


def test_adv4_async_decode_failure_is_attempt_failed_maybe_sent():
    import asyncio

    from archolith_flex.adapters import openai_responses_sender
    from archolith_flex.exceptions import AttemptFailed

    class Broken:
        def model_dump(self, **kw):
            raise KeyError("boom")

    class FakeAsyncSDK:
        def with_options(self, **kw):
            return self

        class responses:
            @staticmethod
            async def create(**kw):
                return Broken()

    with pytest.raises(AttemptFailed) as caught:
        asyncio.run(openai_responses_sender(FakeAsyncSDK())({"model": "m"}))
    assert caught.value.sent == "maybe_sent" and outcome_of(caught.value) == "maybe_sent"


def test_b_n9_info_that_is_a_method_does_not_crash_labelling(tmp_path):
    # urllib.error.HTTPError has an .info() method, not an ErrorInfo.
    import urllib.error

    from archolith_flex.batch import run_batch

    err = urllib.error.HTTPError("https://x", 500, "boom", {}, None)
    assert callable(err.info)
    cache = ResponseCache(tmp_path / "c")

    def send():
        raise err

    with pytest.raises(urllib.error.HTTPError):
        cache.execute({"q": 1}, send)

    class Client:
        def call(self, request):
            raise urllib.error.HTTPError("https://x", 500, "boom", {}, None)

    summary = run_batch([("a", {"cid": "a"})], Client(), tmp_path / "cp.jsonl", workers=1)
    assert summary.errors + len(summary.uncertain) == 1
