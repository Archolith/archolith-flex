import copy
import json
import threading
import urllib.error
import urllib.request

import pytest

from archolith_flex.cost import Rates
from archolith_flex.errors import FlexHTTPError
from archolith_flex.exceptions import AttemptFailed, ErrorInfo, Kind
from archolith_flex.ledger import SpendLedger
from archolith_flex.proxy import Gateway, ProxyConfig, ProxyError, normalize, serve
from archolith_flex.proxy.sse import response_events, usage_from_sse

TOOL = {"type": "function", "name": "f", "description": "d",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}
# The shape an agent's Responses transport sends: replayed encrypted reasoning, function tools, a stream.
BODY = {"model": "gpt-6-luna", "instructions": "system prompt",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]},
                  {"type": "reasoning", "id": "rs_0", "summary": [], "encrypted_content": "opaque"},
                  {"type": "function_call", "call_id": "call_0", "name": "f", "arguments": "{}"},
                  {"type": "function_call_output", "call_id": "call_0", "output": "ok"}],
        "tools": [TOOL] * 19, "tool_choice": "auto", "parallel_tool_calls": True,
        "reasoning": {"effort": "high", "summary": "auto"}, "include": ["reasoning.encrypted_content"],
        "store": False, "stream": True, "temperature": 0.2, "prompt_cache_key": "k"}
REPLY = {"id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-6-luna", "status": "completed",
         "service_tier": "flex", "incomplete_details": None, "error": None,
         "output": [{"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}],
                     "encrypted_content": "enc"},
                    {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": "hi", "annotations": []}]},
                    {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "f",
                     "arguments": "{\"a\":1}", "status": "completed"}],
         "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 100,
                   "output_tokens_details": {"reasoning_tokens": 60}, "total_tokens": 1100}}
FLEX_COST = (1000 * .05 + 100 * .25) / 1e6


def rows(path):
    data = json.loads(path.read_text("utf-8"))
    return {key: row for day in data.values() for key, row in day.items()}


class Upstream:
    def __init__(self, *results):
        self.results = list(results)
        self.requests = []

    def __call__(self, request):
        self.requests.append(copy.deepcopy(request))
        result = self.results.pop(0) if self.results else REPLY
        if isinstance(result, BaseException):
            raise result
        return result


def gateway(tmp_path, upstream, *, limit=1.0):
    cfg = ProxyConfig()
    ledger = SpendLedger(tmp_path / "ledger.json", daily_limit_usd=limit,
                         default_output_tokens=cfg.default_output_tokens, extra_input_tokens=cfg.extra_input_tokens)
    return Gateway(cfg, ledger, upstream, sleep=lambda s: None)


def maybe_billed_timeout():
    return AttemptFailed("read timeout", ErrorInfo(Kind.TIMEOUT, maybe_billed=True), sent="maybe_sent")


# --- request normalization ---------------------------------------------------------------------------------------

def test_agent_body_goes_upstream_unchanged_except_owned_fields():
    out = normalize(BODY, ProxyConfig())
    for key in ("instructions", "input", "tools", "tool_choice", "parallel_tool_calls", "reasoning", "include",
                "prompt_cache_key"):
        assert out[key] == BODY[key]
    assert out["model"] == "gpt-6-luna" and out["service_tier"] == "flex" and out["store"] is False
    assert out["max_output_tokens"] == 32_000
    assert "stream" not in out and "temperature" not in out


def test_client_cannot_override_owned_fields():
    out = normalize({**BODY, "model": "gpt-6", "store": True, "service_tier": "priority", "background": True,
                     "max_output_tokens": 10**7}, ProxyConfig())
    assert (out["model"], out["store"], out["service_tier"]) == ("gpt-6-luna", False, "flex")
    assert "background" not in out and out["max_output_tokens"] == 64_000


@pytest.mark.parametrize("key", ["previous_response_id", "conversation", "prompt"])
def test_server_side_state_is_refused(key):
    with pytest.raises(ProxyError) as caught:
        normalize({**BODY, key: "x"}, ProxyConfig())
    assert caught.value.status == 400 and caught.value.param == key


def test_hosted_tools_are_refused():
    # Counterexample: web search bills per call outside token usage, so the ledger would undercount it.
    with pytest.raises(ProxyError) as caught:
        normalize({**BODY, "tools": [TOOL, {"type": "web_search"}]}, ProxyConfig())
    assert caught.value.status == 400 and caught.value.param == "tools[1]"


def test_missing_input_is_refused():
    with pytest.raises(ProxyError) as caught:
        normalize({"model": "m"}, ProxyConfig())
    assert caught.value.status == 400


# --- gateway outcomes --------------------------------------------------------------------------------------------

def test_success_settles_flex_cost_and_never_sends_the_nonce(tmp_path):
    upstream = Upstream()
    assert gateway(tmp_path, upstream).respond(BODY) == REPLY
    sent = upstream.requests[0]
    assert not any(k.startswith("_archolith_flex") for k in sent) and "stream" not in sent
    [row] = rows(tmp_path / "ledger.json").values()
    assert row["state"] == "returned" and row["cost"] == pytest.approx(FLEX_COST)


def test_identical_requests_are_both_served(tmp_path):
    # Counterexample: the ledger refuses a repeated request hash; an agent repeats requests legitimately.
    upstream = Upstream()
    gw = gateway(tmp_path, upstream)
    gw.respond(BODY)
    gw.respond(BODY)
    assert len(upstream.requests) == 2 and len(rows(tmp_path / "ledger.json")) == 2


def test_uncertain_outcome_is_charged_at_reservation_and_does_not_block_the_bot(tmp_path):
    # Counterexample: a maybe-billed timeout leaves a pending row that blocks every later call.
    upstream = Upstream(maybe_billed_timeout())
    gw = gateway(tmp_path, upstream)
    with pytest.raises(ProxyError) as caught:
        gw.respond(BODY)
    assert caught.value.status == 502 and len(upstream.requests) == 1  # never resent
    [row] = rows(tmp_path / "ledger.json").values()
    assert row["state"] == "returned" and row["charged_at_reservation"] and row["cost"] > FLEX_COST
    assert gw.respond(BODY) == REPLY


def test_uncertain_charges_count_toward_the_cap(tmp_path):
    with pytest.raises(ProxyError):
        gateway(tmp_path, Upstream(maybe_billed_timeout())).respond(BODY)
    [row] = rows(tmp_path / "ledger.json").values()
    cfg = ProxyConfig()
    tight = SpendLedger(tmp_path / "ledger.json", daily_limit_usd=row["cost"] + 1e-9,
                        default_output_tokens=cfg.default_output_tokens, extra_input_tokens=cfg.extra_input_tokens)
    upstream = Upstream()
    with pytest.raises(ProxyError) as caught:
        Gateway(cfg, tight, upstream, sleep=lambda s: None).respond(BODY)
    assert caught.value.code == "daily_budget_exceeded" and upstream.requests == []


def test_budget_cap_refuses_before_sending(tmp_path):
    upstream = Upstream()
    with pytest.raises(ProxyError) as caught:
        gateway(tmp_path, upstream, limit=0.0001).respond(BODY)
    assert caught.value.status == 429 and caught.value.code == "daily_budget_exceeded"
    assert upstream.requests == []


def test_usual_flex_capacity_wait_is_waited_out(tmp_path):
    # Counterexample: Flex asks for ~300 s on capacity refusals; failing the turn on each one makes the fallback
    # useless whenever Flex is busy.
    capacity = FlexHTTPError(429, {"retry-after": "300"},
                             {"error": {"code": "flex_unavailable", "type": "resource_unavailable"}})
    upstream = Upstream(capacity)
    assert gateway(tmp_path, upstream).respond(BODY) == REPLY
    assert len(upstream.requests) == 2


def test_capacity_wait_past_the_budget_defers_without_pending_row(tmp_path):
    capacity = FlexHTTPError(429, {"retry-after": "600"},
                             {"error": {"code": "flex_unavailable", "type": "resource_unavailable"}})
    upstream = Upstream(capacity)
    with pytest.raises(ProxyError) as caught:
        gateway(tmp_path, upstream).respond(BODY)
    assert caught.value.status == 429 and caught.value.headers()["Retry-After"]
    assert len(upstream.requests) == 1 and rows(tmp_path / "ledger.json") == {}


def test_quota_stop_maps_to_insufficient_quota(tmp_path):
    quota = FlexHTTPError(429, {}, {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}})
    with pytest.raises(ProxyError) as caught:
        gateway(tmp_path, Upstream(quota)).respond(BODY)
    assert caught.value.code == "insufficient_quota" and rows(tmp_path / "ledger.json") == {}


def test_upstream_400_names_the_param_but_not_the_message(tmp_path):
    bad = FlexHTTPError(400, {}, {"error": {"message": "secret prompt echoed", "param": "reasoning.effort",
                                            "code": "unsupported_value", "type": "invalid_request_error"}})
    with pytest.raises(ProxyError) as caught:
        gateway(tmp_path, Upstream(bad)).respond(BODY)
    assert caught.value.status == 400 and caught.value.param == "reasoning.effort"
    assert "secret" not in json.dumps(caught.value.body())


def test_incomplete_response_is_billed_and_returned(tmp_path):
    incomplete = {**REPLY, "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
    assert gateway(tmp_path, Upstream(incomplete)).respond(BODY) == incomplete
    [row] = rows(tmp_path / "ledger.json").values()
    assert row["cost"] == pytest.approx(FLEX_COST)


def test_tier_mismatch_returns_the_paid_reply_at_standard_rates(tmp_path):
    standard = {**REPLY, "service_tier": "default"}
    assert gateway(tmp_path, Upstream(standard)).respond(BODY) == standard
    [row] = rows(tmp_path / "ledger.json").values()
    assert row["cost"] == pytest.approx(FLEX_COST * 2)


def test_leftover_pending_row_is_charged_at_startup(tmp_path):
    path = tmp_path / "ledger.json"
    crashed = SpendLedger(path, default_output_tokens=100)
    with pytest.raises(KeyboardInterrupt):
        crashed.send({"model": "m", "input": "x"}, lambda r: (_ for _ in ()).throw(KeyboardInterrupt()),
                     Rates(1, 1, 1))
    gw = gateway(tmp_path, Upstream())
    assert all(r["state"] == "returned" for r in rows(path).values())
    assert gw.respond(BODY) == REPLY


# --- stream synthesis --------------------------------------------------------------------------------------------

def consume_like_an_agent(events):
    """What an agent keeps: items from output_item.done, plus the terminal event's response."""
    items = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    terminal = [e for e in events if e["type"] in ("response.completed", "response.incomplete", "response.failed")]
    return items, terminal


def test_stream_rebuilds_the_response_for_a_consumer():
    events = response_events(REPLY)
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert events[0]["type"] == "response.created" and events[0]["response"]["output"] == []
    items, [terminal] = consume_like_an_agent(events)
    assert items == REPLY["output"] and terminal["type"] == "response.completed" and terminal["response"] == REPLY
    deltas = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert deltas == "hi"
    [added_call] = [e["item"] for e in events
                    if e["type"] == "response.output_item.added" and e["item"]["type"] == "function_call"]
    assert added_call["arguments"] == "" and added_call["call_id"] == "call_1"
    [args] = [e for e in events if e["type"] == "response.function_call_arguments.done"]
    assert args["arguments"] == "{\"a\":1}" and args["item_id"] == "fc_1" and args["output_index"] == 2


def test_stream_ends_with_incomplete_for_an_incomplete_response():
    incomplete = {**REPLY, "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
    assert response_events(incomplete)[-1]["type"] == "response.incomplete"


def test_stream_does_not_mutate_the_response():
    before = copy.deepcopy(REPLY)
    response_events(REPLY)
    assert REPLY == before


# --- HTTP --------------------------------------------------------------------------------------------------------

@pytest.fixture
def server(tmp_path):
    gw = gateway(tmp_path, Upstream())
    gw.cfg.max_body_bytes = 200_000
    httpd = serve(gw, "secret", "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def post(url, body, token="secret", path="/v1/responses"):
    request = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {token}",
                                              "Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=10)


def test_http_rejects_a_wrong_token(server):
    with pytest.raises(urllib.error.HTTPError) as caught:
        post(server, BODY, token="wrong")
    assert caught.value.code == 401


def test_http_json_and_stream(server):
    assert json.loads(post(server, {**BODY, "stream": False}).read()) == REPLY
    response = post(server, BODY)
    assert response.headers["Content-Type"] == "text/event-stream"
    raw = response.read()
    events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")]
    items, [terminal] = consume_like_an_agent(events)
    assert items == REPLY["output"] and terminal["response"] == REPLY
    assert usage_from_sse(raw) == REPLY["usage"]


def test_http_serves_only_responses_and_models(server):
    with pytest.raises(urllib.error.HTTPError) as caught:
        post(server, {"messages": []}, path="/v1/chat/completions")
    assert caught.value.code == 404
    request = urllib.request.Request(server + "/v1/models", headers={"Authorization": "Bearer secret"})
    assert json.loads(urllib.request.urlopen(request, timeout=10).read())["data"][0]["id"] == "gpt-6-luna"


def test_http_refuses_an_oversized_body(server):
    with pytest.raises((urllib.error.HTTPError, ConnectionError, urllib.error.URLError)) as caught:
        post(server, {**BODY, "instructions": "x" * 300_000})
    if isinstance(caught.value, urllib.error.HTTPError):
        assert caught.value.code == 413


def test_http_upstream_error_keeps_its_status(tmp_path):
    quota = FlexHTTPError(429, {}, {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}})
    httpd = serve(gateway(tmp_path, Upstream(quota)), "secret", "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as caught:
            post(f"http://127.0.0.1:{httpd.server_address[1]}", {**BODY, "stream": False})
        assert caught.value.code == 429
        assert json.loads(caught.value.read())["error"]["code"] == "insufficient_quota"
    finally:
        httpd.shutdown()


# --- live stream: opened at once, kept alive, closed with the reply or an error event -----------------------------

import http.client
import time as _time


class SlowUpstream(Upstream):
    def __init__(self, *results, release=None, delay_s=0.0):
        super().__init__(*results)
        self.release, self.delay_s = release, delay_s

    def __call__(self, request):
        if self.release is not None:
            assert self.release.wait(10)
        _time.sleep(self.delay_s)
        return super().__call__(request)


def start(gw):
    httpd = serve(gw, "secret", "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def open_stream(port, body=BODY):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/v1/responses", body=json.dumps(body),
                 headers={"Authorization": "Bearer secret", "Content-Type": "application/json"})
    return conn, conn.getresponse()


def read_events(response, count=None):
    events = []
    while count is None or len(events) < count:
        line = response.fp.readline()
        if not line:
            break
        if line.startswith(b"data: "):
            events.append(json.loads(line[6:]))
    return events


def test_stream_opens_before_the_upstream_call_returns(tmp_path):
    # Counterexample: a silent stream until the Flex call ends trips an agent's 120 s first-event timer.
    release = threading.Event()
    httpd, port = start(gateway(tmp_path, SlowUpstream(release=release)))
    try:
        conn, response = open_stream(port)
        assert response.status == 200
        first = read_events(response, 2)
        assert [e["type"] for e in first] == ["response.created", "response.in_progress"]
        assert not release.is_set()  # the upstream call has not returned yet
        release.set()
        rest = read_events(response)
        assert rest[-1]["type"] == "response.completed" and rest[-1]["response"] == REPLY
        numbers = [e["sequence_number"] for e in first + rest]
        assert numbers == list(range(len(numbers)))
    finally:
        httpd.shutdown()


def test_stream_sends_keepalives_while_waiting(tmp_path):
    # Counterexample: an agent's event-idle timer (12 s on small requests) kills a long Flex wait between events.
    gw = gateway(tmp_path, SlowUpstream(delay_s=0.5))
    gw.cfg.keepalive_s = 0.05
    httpd, port = start(gw)
    try:
        conn, response = open_stream(port)
        events = read_events(response)
        progress = [e for e in events if e["type"] == "response.in_progress"]
        assert len(progress) >= 5
        assert all(e["response"]["id"] == events[0]["response"]["id"] for e in progress)
        assert events[-1]["type"] == "response.completed"
    finally:
        httpd.shutdown()


def test_failure_after_open_is_an_error_event(tmp_path):
    quota = FlexHTTPError(429, {}, {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}})
    httpd, port = start(gateway(tmp_path, Upstream(quota)))
    try:
        conn, response = open_stream(port)
        events = read_events(response)
        assert events[-1]["type"] == "error" and events[-1]["error"]["code"] == "insufficient_quota"
        assert events[-1]["code"] == "insufficient_quota"
    finally:
        httpd.shutdown()


def test_request_errors_keep_their_status_before_the_stream_opens(tmp_path):
    httpd, port = start(gateway(tmp_path, Upstream()))
    try:
        conn, response = open_stream(port, {**BODY, "previous_response_id": "resp_x"})
        assert response.status == 400
        assert json.loads(response.read())["error"]["param"] == "previous_response_id"
    finally:
        httpd.shutdown()


def test_client_leaving_mid_wait_still_books_the_call(tmp_path):
    release = threading.Event()
    upstream = SlowUpstream(release=release)
    gw = gateway(tmp_path, upstream)
    gw.cfg.keepalive_s = 0.05
    httpd, port = start(gw)
    try:
        conn, response = open_stream(port)
        read_events(response, 2)
        conn.close()
        _time.sleep(0.3)
        release.set()
        for _ in range(100):
            data = rows(tmp_path / "ledger.json") if (tmp_path / "ledger.json").exists() else {}
            if data and all(r["state"] == "returned" for r in data.values()):
                break
            _time.sleep(0.05)
        [row] = rows(tmp_path / "ledger.json").values()
        assert row["state"] == "returned" and row["cost"] == pytest.approx(FLEX_COST)
    finally:
        httpd.shutdown()


def test_capacity_stop_maps_to_429(tmp_path):
    from archolith_flex.exceptions import Stopped
    from archolith_flex.proxy.errors import from_stopped

    error = from_stopped(Stopped("stopped", ErrorInfo(Kind.CAPACITY, status=429, retry_after_s=300)))
    assert error.status == 429 and error.code == "flex_capacity" and error.headers()["Retry-After"] == "300"


# --- the OpenAI SDK reads the stream the way an agent does ------------------------------------------------------

def sdk_client(port):
    openai = pytest.importorskip("openai")
    return openai, openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="secret", max_retries=0)


def test_sdk_reads_items_and_terminal_event(tmp_path):
    gw = gateway(tmp_path, SlowUpstream(delay_s=0.2))
    gw.cfg.keepalive_s = 0.05
    httpd, port = start(gw)
    try:
        openai, client = sdk_client(port)
        stream = client.responses.create(**{k: v for k, v in BODY.items() if k != "temperature"})
        events = list(stream)
        done = [e.item.model_dump(exclude_none=True) for e in events if e.type == "response.output_item.done"]
        assert [d["id"] for d in done] == ["rs_1", "msg_1", "fc_1"]
        assert events[-1].type == "response.completed" and events[-1].response.usage.output_tokens == 100
    finally:
        httpd.shutdown()


def test_sdk_raises_on_the_error_event(tmp_path):
    quota = FlexHTTPError(429, {}, {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}})
    httpd, port = start(gateway(tmp_path, Upstream(quota)))
    try:
        openai, client = sdk_client(port)
        with pytest.raises(openai.APIError) as caught:
            list(client.responses.create(**{k: v for k, v in BODY.items() if k != "temperature"}))
        assert caught.value.body["code"] == "insufficient_quota"
    finally:
        httpd.shutdown()


# --- CLI timeout flags ---------------------------------------------------------------------------------------------

def _run_cli(monkeypatch, tmp_path, *extra):
    import archolith_flex.adapters as adapters
    import archolith_flex.proxy.__main__ as cli

    seen = {}

    class _Server:
        def serve_forever(self):
            pass

    def fake_serve(gateway, token, host, port):
        seen["cfg"] = gateway.cfg
        return _Server()

    def fake_sender(**kwargs):
        seen["sender"] = kwargs
        return lambda request: {}

    monkeypatch.setattr(cli, "serve", fake_serve)
    monkeypatch.setattr(adapters, "httpx_sender", fake_sender)
    (tmp_path / "token").write_text("t", "utf-8")
    (tmp_path / "key").write_text("k", "utf-8")
    cli.main(["--ledger", str(tmp_path / "ledger.json"), "--token-file", str(tmp_path / "token"),
              "--api-key-file", str(tmp_path / "key"), *extra])
    return seen


def test_cli_defaults_match_proxy_config(monkeypatch, tmp_path):
    seen = _run_cli(monkeypatch, tmp_path)
    base = ProxyConfig()
    for name in ("call_budget_s", "upstream_timeout_s", "defer_over_s", "keepalive_s", "queue_timeout_s"):
        assert getattr(seen["cfg"], name) == getattr(base, name)
    assert seen["sender"]["timeout_s"] == base.upstream_timeout_s


def test_cli_timeout_flags_reach_config_and_sender(monkeypatch, tmp_path):
    seen = _run_cli(monkeypatch, tmp_path, "--call-budget-s", "900", "--upstream-timeout-s", "250",
                    "--defer-over-s", "400", "--keepalive-s", "3", "--queue-timeout-s", "30")
    cfg = seen["cfg"]
    assert (cfg.call_budget_s, cfg.upstream_timeout_s, cfg.defer_over_s, cfg.keepalive_s, cfg.queue_timeout_s) == \
        (900, 250, 400, 3, 30)
    assert seen["sender"]["timeout_s"] == 250


def test_cli_warns_when_budget_does_not_fit_client_limit(monkeypatch, tmp_path, caplog):
    with caplog.at_level("WARNING", logger="archolith_flex.proxy"):
        _run_cli(monkeypatch, tmp_path, "--client-timeout-s", "600", "--call-budget-s", "700")
    assert any("not under the client limit" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level("WARNING", logger="archolith_flex.proxy"):
        _run_cli(monkeypatch, tmp_path, "--client-timeout-s", "600")
    assert not any("not under the client limit" in r.getMessage() for r in caplog.records)


def test_cli_rejects_non_positive_timeouts(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, tmp_path, "--keepalive-s", "0")


def test_worst_case_counts_queue_last_retry_start_and_one_upstream_timeout():
    from archolith_flex.proxy.__main__ import worst_case_s
    assert worst_case_s(ProxyConfig()) == pytest.approx(20 + 360 + 200)  # deployed defaults: 580s under a 600s agent timeout


# --- Flex notices to the operator --------------------------------------------------------------------------------

from archolith_flex.proxy.notify import PREFIX, Notifier, telegram_sender


class Notices:
    def __init__(self):
        self.items = []

    def __call__(self, key, text):
        self.items.append((key, text))

    def keys(self):
        return [k for k, _ in self.items]


def noticing_gateway(tmp_path, upstream, *, limit=1.0):
    cfg = ProxyConfig()
    ledger = SpendLedger(tmp_path / "ledger.json", daily_limit_usd=limit,
                         default_output_tokens=cfg.default_output_tokens, extra_input_tokens=cfg.extra_input_tokens)
    notices = Notices()
    return Gateway(cfg, ledger, upstream, sleep=lambda s: None, notify=notices), notices


def test_notifier_throttles_per_kind_and_prefixes():
    sent, now = [], [0.0]
    notify = Notifier(sent.append, throttle_s=600, throttle_overrides={"cap": 3600}, clock=lambda: now[0],
                      spawn=lambda fn: fn())
    assert notify("wait", "a") and not notify("wait", "b") and notify("other", "c")
    now[0] = 601
    assert notify("wait", "d") and notify("cap", "e")
    now[0] = 1300
    assert not notify("cap", "f")
    assert sent == [f"{PREFIX} a", f"{PREFIX} c", f"{PREFIX} d", f"{PREFIX} e"]


def test_notifier_prefix_is_configurable():
    sent = []
    notify = Notifier(sent.append, prefix="[my agent's backup]", spawn=lambda fn: fn())
    assert notify("wait", "a") and sent == ["[my agent's backup] a"]


def test_notifier_swallows_send_failures_without_logging_the_url(caplog):
    import urllib.error

    def failing(text):
        raise urllib.error.HTTPError("https://api.telegram.org/botSECRET/sendMessage", 401, "Unauthorized", {},
                                     None)

    with caplog.at_level("WARNING", logger="archolith_flex.proxy"):
        assert Notifier(failing, spawn=lambda fn: fn())("k", "t")
    assert "SECRET" not in caplog.text and "status=401" in caplog.text


def test_telegram_sender_posts_chat_and_thread(monkeypatch):
    seen = {}

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(request, timeout):
        seen["url"], seen["body"], seen["timeout"] = request.full_url, json.loads(request.data), timeout
        return Reply()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    telegram_sender("TOKEN", "-100", "7")("hello")
    assert seen["url"] == "https://api.telegram.org/botTOKEN/sendMessage"
    assert seen["body"] == {"chat_id": "-100", "text": "hello", "disable_web_page_preview": True,
                            "message_thread_id": 7}


def test_plain_success_sends_no_notice(tmp_path):
    gw, notices = noticing_gateway(tmp_path, Upstream())
    gw.respond(BODY)
    assert notices.items == []


def test_capacity_wait_is_reported_then_its_recovery(tmp_path):
    # Counterexample: an agent says nothing during a 300 s Flex wait and drops its retry lines when the turn recovers.
    capacity = FlexHTTPError(429, {"retry-after": "300"},
                             {"error": {"code": "flex_unavailable", "type": "resource_unavailable"}})
    gw, notices = noticing_gateway(tmp_path, Upstream(capacity))
    assert gw.respond(BODY) == REPLY
    assert notices.keys() == ["capacity_wait", "capacity_recovered"]
    assert "5:00" in notices.items[0][1]


def test_short_retry_waits_are_not_reported(tmp_path):
    capacity = FlexHTTPError(429, {"retry-after": "5"},
                             {"error": {"code": "flex_unavailable", "type": "resource_unavailable"}})
    gw, notices = noticing_gateway(tmp_path, Upstream(capacity))
    gw.respond(BODY)
    assert notices.items == []


@pytest.mark.parametrize("upstream_error, limit, key", [
    (None, 0.0001, "daily_budget_exceeded"),
    (FlexHTTPError(429, {"retry-after": "600"}, {"error": {"code": "flex_unavailable",
                                                           "type": "resource_unavailable"}}), 1.0,
     "capacity_gave_up"),
    (FlexHTTPError(429, {}, {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}}), 1.0,
     "insufficient_quota"),
    (FlexHTTPError(401, {}, {"error": {"code": "invalid_api_key", "type": "invalid_request_error"}}), 1.0,
     "upstream_auth"),
    ("uncertain", 1.0, "uncertain_outcome"),
])
def test_failures_are_reported(tmp_path, upstream_error, limit, key):
    error = maybe_billed_timeout() if upstream_error == "uncertain" else upstream_error
    gw, notices = noticing_gateway(tmp_path, Upstream(*([error] if error else [])), limit=limit)
    with pytest.raises(ProxyError):
        gw.respond(BODY)
    assert notices.keys() == [key]


def test_upstream_400_notice_names_param_not_message(tmp_path):
    bad = FlexHTTPError(400, {}, {"error": {"message": "secret prompt echoed", "param": "reasoning.effort",
                                            "code": "unsupported_value", "type": "invalid_request_error"}})
    gw, notices = noticing_gateway(tmp_path, Upstream(bad))
    with pytest.raises(ProxyError):
        gw.respond(BODY)
    [(key, text)] = notices.items
    assert key == "upstream_400" and "reasoning.effort" in text and "secret" not in text


def test_tier_mismatch_and_incomplete_are_reported(tmp_path):
    gw, notices = noticing_gateway(tmp_path, Upstream(
        {**REPLY, "service_tier": "default"},
        {**REPLY, "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
        {**REPLY, "status": "incomplete", "incomplete_details": {"reason": "Some Upstream Text!"}}))
    gw.respond(BODY)
    gw.respond(BODY)
    gw.respond(BODY)
    texts = dict(notices.items[:2])
    assert notices.keys() == ["tier_mismatch", "incomplete", "incomplete"]
    assert "default tier" in texts["tier_mismatch"] and "max_output_tokens" in texts["incomplete"]
    assert "Upstream Text" not in notices.items[2][1] and "(unknown)" in notices.items[2][1]


def test_a_broken_notifier_never_breaks_a_call(tmp_path):
    cfg = ProxyConfig()
    ledger = SpendLedger(tmp_path / "ledger.json", daily_limit_usd=1.0,
                         default_output_tokens=cfg.default_output_tokens, extra_input_tokens=cfg.extra_input_tokens)

    def broken(key, text):
        raise RuntimeError("boom")

    capacity = FlexHTTPError(429, {"retry-after": "300"},
                             {"error": {"code": "flex_unavailable", "type": "resource_unavailable"}})
    assert Gateway(cfg, ledger, Upstream(capacity), sleep=lambda s: None, notify=broken).respond(BODY) == REPLY


def test_busy_proxy_is_reported(tmp_path):
    gw, notices = noticing_gateway(tmp_path, Upstream())
    gw.cfg.queue_timeout_s = 0.01
    gw._lock.acquire()
    try:
        with pytest.raises(ProxyError) as caught:
            gw.send(gw.prepare(BODY))
    finally:
        gw._lock.release()
    assert caught.value.code == "proxy_busy" and notices.keys() == ["proxy_busy"]


def test_client_leaving_is_reported_as_a_likely_client_timeout(tmp_path):
    release = threading.Event()
    gw, notices = noticing_gateway(tmp_path, SlowUpstream(release=release))
    gw.cfg.keepalive_s = 0.05
    httpd, port = start(gw)
    try:
        conn, response = open_stream(port)
        read_events(response, 2)
        response.close()  # the response holds the socket; closing only conn leaves it open
        conn.close()
        _time.sleep(0.3)
        release.set()
        for _ in range(100):
            if "client_left" in notices.keys():
                break
            _time.sleep(0.05)
        [text] = [t for k, t in notices.items if k == "client_left"]
        assert "finished and was billed" in text
    finally:
        httpd.shutdown()


def test_cli_telegram_flags_build_a_notifier(monkeypatch, tmp_path):
    import archolith_flex.proxy.__main__ as cli

    seen = {}
    class Chat:
        def __init__(self, token, chat, thread):
            seen.update(token=token, chat=chat, thread=thread)

        def send(self, text):
            return None

        def edit(self, message_id, text):
            pass

    monkeypatch.setattr(cli, "TelegramChat", Chat)
    (tmp_path / "tg").write_text("BOT\n", "utf-8")
    (tmp_path / "chat").write_text("-100\n42\n", "utf-8")
    _run_cli(monkeypatch, tmp_path, "--telegram-token-file", str(tmp_path / "tg"),
             "--telegram-chat-file", str(tmp_path / "chat"))
    assert seen == {"token": "BOT", "chat": "-100", "thread": "42"}


def test_cli_telegram_flags_go_together(monkeypatch, tmp_path):
    (tmp_path / "tg").write_text("BOT", "utf-8")
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, tmp_path, "--telegram-token-file", str(tmp_path / "tg"))


# --- live countdown for Flex capacity waits ----------------------------------------------------------------------

from archolith_flex.proxy.notify import TelegramChat, clock_text


class FakeChat:
    def __init__(self, editable=True):
        self.sent, self.edits = [], []
        self.editable = editable
        self.lock = threading.Lock()

    def send(self, text):
        with self.lock:
            self.sent.append(text)
            return len(self.sent)

    def edit(self, message_id, text):
        with self.lock:
            self.edits.append((message_id, text))

    def wait_for(self, predicate, timeout=5.0):
        end = _time.monotonic() + timeout
        while _time.monotonic() < end:
            with self.lock:
                if predicate(self):
                    return True
            _time.sleep(0.01)
        return False


def countdown_notifier(chat, now, *, edit=True):
    return Notifier(chat.send, edit_text=chat.edit if edit else None, countdown_s=0.02, clock=lambda: now[0])


def test_clock_text():
    assert [clock_text(s) for s in (0, 9.6, 61, 300)] == ["0:00", "0:10", "1:01", "5:00"]


def test_live_notice_counts_down_in_one_message_then_finishes():
    chat, now = FakeChat(), [0.0]
    live = countdown_notifier(chat, now).live(lambda left: f"retrying in {clock_text(left)}", 300)
    assert chat.wait_for(lambda c: c.sent)
    now[0] = 30
    assert chat.wait_for(lambda c: any("4:30" in t for _, t in c.edits))
    live.finish("done after 0:31")
    assert live.done.wait(5)
    assert chat.sent == [f"{PREFIX} retrying in 5:00"]  # one alert; the rest are edits of message 1
    assert all(mid == 1 for mid, _ in chat.edits) and chat.edits[-1][1] == f"{PREFIX} done after 0:31"
    texts = [t for _, t in chat.edits]
    assert all(a != b for a, b in zip(texts, texts[1:]))  # never an edit that changes nothing


def test_live_notice_without_edits_sends_start_and_end():
    chat, now = FakeChat(), [0.0]
    live = countdown_notifier(chat, now, edit=False).live(lambda left: f"in {clock_text(left)}", 300)
    now[0] = 30
    live.finish("done")
    assert live.done.wait(5)
    assert chat.sent == [f"{PREFIX} in 5:00", f"{PREFIX} done"] and chat.edits == []


def test_live_notice_retarget_counts_down_the_new_wait():
    chat, now = FakeChat(), [0.0]
    live = countdown_notifier(chat, now).live(lambda left: f"a {clock_text(left)}", 300)
    assert chat.wait_for(lambda c: c.sent)
    now[0] = 300
    live.retarget(lambda left: f"b {clock_text(left)}", 120)
    assert chat.wait_for(lambda c: any(t.endswith("b 2:00") for _, t in c.edits))
    live.finish("end")
    assert live.done.wait(5) and len(chat.sent) == 1


def live_gateway(tmp_path, upstream, chat):
    cfg = ProxyConfig()
    ledger = SpendLedger(tmp_path / "ledger.json", daily_limit_usd=1.0,
                         default_output_tokens=cfg.default_output_tokens, extra_input_tokens=cfg.extra_input_tokens)
    return Gateway(cfg, ledger, upstream, sleep=lambda s: None,
                   notify=Notifier(chat.send, edit_text=chat.edit, countdown_s=0.02, spawn=None))


def capacity(retry_after):
    return FlexHTTPError(429, {"retry-after": str(retry_after)},
                         {"error": {"code": "flex_unavailable", "type": "resource_unavailable"}})


def test_gateway_capacity_wait_is_one_live_message_that_ends_with_the_outcome(tmp_path):
    chat = FakeChat()
    assert live_gateway(tmp_path, Upstream(capacity(300)), chat).respond(BODY) == REPLY
    assert chat.wait_for(lambda c: c.edits and "finished" in c.edits[-1][1])
    assert len(chat.sent) == 1 and "retrying in" in chat.sent[0] and "attempt 2" in chat.sent[0]
    assert not any("delayed Flex call finished" in t for t in chat.sent)  # no separate recovery notice


def test_gateway_countdown_reports_a_wait_that_ends_in_failure(tmp_path):
    # Second refusal asks for 600 s, over defer_over_s: the call ends without a reply after the first wait.
    chat = FakeChat()
    with pytest.raises(ProxyError):
        live_gateway(tmp_path, Upstream(capacity(300), capacity(600)), chat).respond(BODY)
    assert chat.wait_for(lambda c: c.edits and "without a reply" in c.edits[-1][1])
    assert chat.wait_for(lambda c: any("capacity unavailable" in t for t in c.sent))  # the failure notice too


def test_telegram_chat_send_returns_the_id_and_edit_posts(monkeypatch):
    calls = []

    class Reply:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.body

    def fake_urlopen(request, timeout):
        calls.append((request.full_url.rsplit("/", 1)[1], json.loads(request.data)))
        return Reply(b'{"ok": true, "result": {"message_id": 99}}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    chat = TelegramChat("T", "-100")
    assert chat.send("a") == 99
    chat.edit(99, "b")
    assert calls == [("sendMessage", {"chat_id": "-100", "text": "a", "disable_web_page_preview": True}),
                     ("editMessageText", {"chat_id": "-100", "message_id": 99, "text": "b",
                                          "disable_web_page_preview": True})]
