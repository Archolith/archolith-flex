import asyncio
import warnings

import pytest

from archolith_flex.adapters import httpx_sender, openai_chat_sender, openai_responses_sender
from archolith_flex.client import AsyncFlexClient, FlexClient
from archolith_flex.errors import FlexHTTPError, classify
from archolith_flex.exceptions import Kind
from archolith_flex.policy import RetryPolicy


class Dumpable:
    def __init__(self, data):
        self.data = data
        self.mode = None

    def model_dump(self, mode="python"):
        self.mode = mode
        return dict(self.data)


class Endpoint:
    def __init__(self, result, is_async=False):
        self.result = result
        self.is_async = is_async
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.is_async:
            async def go():
                return self.result
            return go()
        return self.result


class FakeSDK:
    def __init__(self, result, max_retries=0, is_async=False):
        self.max_retries = max_retries
        self.responses = Endpoint(result, is_async)
        self.chat = type("Chat", (), {})()
        self.chat.completions = Endpoint(result, is_async)


def test_responses_sender_moves_cache_options_to_extra_body():
    resp = Dumpable({"id": "r"})
    sdk = FakeSDK(resp)
    out = openai_responses_sender(sdk)({"model": "m", "prompt_cache_options": {"ttl": "12h"}, "input": "hi"})
    assert out == {"id": "r"} and resp.mode == "json"
    assert sdk.responses.kwargs == {"model": "m", "input": "hi",
                                    "extra_body": {"prompt_cache_options": {"ttl": "12h"}}}


def test_responses_sender_merges_existing_extra_body_and_does_not_mutate_request():
    sdk = FakeSDK(Dumpable({}))
    request = {"model": "m", "extra_body": {"a": 1}, "prompt_cache_options": {"x": 1}}
    openai_responses_sender(sdk)(request)
    assert sdk.responses.kwargs["extra_body"] == {"a": 1, "prompt_cache_options": {"x": 1}}
    assert "prompt_cache_options" in request and request["extra_body"] == {"a": 1}


def test_no_extra_body_when_nothing_to_move():
    sdk = FakeSDK(Dumpable({}))
    openai_responses_sender(sdk)({"model": "m"})
    assert sdk.responses.kwargs == {"model": "m"}


def test_chat_sender_uses_chat_completions():
    sdk = FakeSDK(Dumpable({"id": "c"}))
    assert openai_chat_sender(sdk)({"model": "m", "messages": []}) == {"id": "c"}
    assert sdk.chat.completions.kwargs == {"model": "m", "messages": []}
    assert sdk.responses.kwargs is None


def test_refuses_sdk_client_that_would_retry():
    # Redesign: SDK retries could resend a possibly billed call, so they are refused rather than warned about.
    with pytest.raises(ValueError, match="max_retries"):
        openai_responses_sender(FakeSDK(Dumpable({}), max_retries=2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        openai_chat_sender(FakeSDK(Dumpable({}), max_retries=0))
        openai_responses_sender(object.__new__(type("NoAttr", (), {"responses": Endpoint(None)})))


def test_async_sdk_client_with_async_flex_client():
    sdk = FakeSDK(Dumpable({"status": "completed", "service_tier": "flex"}), is_async=True)
    client = AsyncFlexClient(openai_responses_sender(sdk))
    assert asyncio.run(client.call({"model": "m"}))["status"] == "completed"


def test_sdk_sender_inside_flex_client():
    sdk = FakeSDK(Dumpable({"status": "completed", "service_tier": "flex"}))
    assert FlexClient(openai_responses_sender(sdk)).call({"model": "m"})["service_tier"] == "flex"


class FakeHttpResponse:
    def __init__(self, status, payload=None, headers=None, bad_json=False):
        self.status_code = status
        self.payload = payload
        self.headers = headers or {}
        self.bad_json = bad_json

    def json(self):
        if self.bad_json:
            raise ValueError("not json")
        return self.payload


class FakeHttp:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_httpx_sender_posts_json_with_bearer():
    http = FakeHttp(FakeHttpResponse(200, {"id": "r"}))
    send = httpx_sender(api_key="k-test", client=http, timeout_s=5)
    assert send({"model": "m"}) == {"id": "r"}
    url, kwargs = http.calls[0]
    assert url == "https://api.openai.com/v1/responses"
    assert kwargs["json"] == {"model": "m"} and kwargs["headers"]["Authorization"] == "Bearer k-test"
    assert kwargs["timeout"] == 5


def test_httpx_sender_custom_endpoint_and_env_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    http = FakeHttp(FakeHttpResponse(200, {}))
    httpx_sender(base_url="https://x.test/", endpoint="v1/chat/completions", client=http)({})
    assert http.calls[0][0] == "https://x.test/v1/chat/completions"
    assert http.calls[0][1]["headers"]["Authorization"] == "Bearer env-key"


def test_httpx_sender_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # Redesign (N9): the key is checked at construction, so nothing pre-send fails inside send().
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        httpx_sender(client=FakeHttp(FakeHttpResponse(200, {})))


def test_httpx_sender_non_2xx_raises_flex_http_error_classified_as_capacity():
    body = {"error": {"code": "resource_unavailable", "message": "SECRET prompt echo"}}
    http = FakeHttp(FakeHttpResponse(429, body, {"Retry-After": "300"}))
    with pytest.raises(FlexHTTPError) as err:
        httpx_sender(api_key="k", client=http)({})
    info = classify(err.value)
    assert info.kind is Kind.CAPACITY and info.retry_after_s == 300.0
    assert "SECRET" not in str(err.value)


def test_httpx_sender_non_json_error_body():
    http = FakeHttp(FakeHttpResponse(502, headers={}, bad_json=True))
    with pytest.raises(FlexHTTPError) as err:
        httpx_sender(api_key="k", client=http)({})
    assert err.value.status == 502 and err.value.body is None
    assert classify(err.value).kind is Kind.SERVER


def test_httpx_sender_with_flex_client_retries_capacity():
    responses = [
        FakeHttpResponse(429, {"error": {"code": "flex_unavailable"}}, {"retry-after": "2"}),
        FakeHttpResponse(200, {"status": "completed", "service_tier": "flex"}),
    ]

    class Seq:
        def post(self, url, **kwargs):
            return responses.pop(0)

    sleeps = []
    client = FlexClient(httpx_sender(api_key="k", client=Seq()), policy=RetryPolicy(jitter=False),
                        sleep=sleeps.append)
    assert client.call({})["status"] == "completed"
    assert sleeps == [15.0]


_ECHOED = {
    "id": "r", "error": None, "service_tier": "flex",
    "output": [
        {"type": "function_call", "name": "read_file", "arguments": "{}", "call_id": "c1", "status": None,
         "async_": None},
        {"type": "reasoning", "summary": [], "encrypted_content": "e", "content": None},
    ],
    "usage": {"input_tokens": 0, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 0},
              "output_tokens_details": None},
    "flags": [None, False, ""],
}


def test_responses_sender_drops_null_fields_so_output_items_can_be_sent_back():
    # Counterexample: the API rejects echoed items carrying SDK-null fields (`async_`) with HTTP 400.
    out = openai_responses_sender(FakeSDK(Dumpable(_ECHOED)))({"model": "m"})
    assert out == {
        "id": "r", "service_tier": "flex",
        "output": [
            {"type": "function_call", "name": "read_file", "arguments": "{}", "call_id": "c1"},
            {"type": "reasoning", "summary": [], "encrypted_content": "e"},
        ],
        "usage": {"input_tokens": 0, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 0}},
        "flags": [None, False, ""],  # list items, zeros and empties are kept
    }


def test_responses_sender_async_path_drops_null_fields_too():
    out = asyncio.run(openai_responses_sender(FakeSDK(Dumpable(_ECHOED), is_async=True))({"model": "m"}))
    assert "error" not in out and "async_" not in out["output"][0]


def test_responses_sender_can_keep_the_raw_dump():
    out = openai_responses_sender(FakeSDK(Dumpable(_ECHOED)), drop_none=False)({"model": "m"})
    assert out == _ECHOED


def test_chat_sender_keeps_null_fields():
    # Chat tool-call messages carry content: null, which OpenAI-compatible relays pass on as is.
    reply = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": []}}]}
    out = openai_chat_sender(FakeSDK(Dumpable(reply)))({"model": "m"})
    assert out["choices"][0]["message"]["content"] is None
