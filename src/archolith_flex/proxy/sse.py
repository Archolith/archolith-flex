"""Responses API stream events rebuilt from a finished response.

The upstream call is not streamed (FlexClient retries whole calls, and the ledger settles one usage block). A
client that asked for `stream: true` gets `opening` at once, a `keepalive` every few seconds while the Flex call
(and any capacity wait) runs, then `closing`: per output item added / deltas / done and the terminal event carrying
the full response, or an `error_event`. An agent client builds its result from `response.output_item.done` items and
the terminal event, and shows deltas live.
"""
from __future__ import annotations

import copy
import json
import uuid
from typing import Iterator

_TERMINAL = {"completed": "response.completed", "incomplete": "response.incomplete", "failed": "response.failed"}


def _added_form(item: dict) -> dict:
    """The item as `output_item.added` announces it: same identity, no content yet."""
    added = {**item, "status": "in_progress"}
    kind = item.get("type")
    if kind == "message":
        added["content"] = []
    elif kind in ("function_call", "custom_tool_call"):
        added["arguments" if kind == "function_call" else "input"] = ""
    elif kind == "reasoning":
        added["summary"] = []
    return added


def _part_events(item: dict, output_index: int) -> Iterator[dict]:
    item_id = item.get("id")
    for content_index, part in enumerate(item.get("content") or []):
        if not isinstance(part, dict):
            continue
        where = {"item_id": item_id, "output_index": output_index, "content_index": content_index}
        kind = part.get("type")
        empty = {**part, "text": ""} if kind == "output_text" else {**part, "refusal": ""} if kind == "refusal" else part
        yield {"type": "response.content_part.added", **where, "part": empty}
        if kind == "output_text":
            text = part.get("text") or ""
            if text:
                yield {"type": "response.output_text.delta", **where, "delta": text, "logprobs": []}
            yield {"type": "response.output_text.done", **where, "text": text, "logprobs": []}
        elif kind == "refusal":
            refusal = part.get("refusal") or ""
            if refusal:
                yield {"type": "response.refusal.delta", **where, "delta": refusal}
            yield {"type": "response.refusal.done", **where, "refusal": refusal}
        yield {"type": "response.content_part.done", **where, "part": part}


def _item_events(item: dict, output_index: int) -> Iterator[dict]:
    yield {"type": "response.output_item.added", "output_index": output_index, "item": _added_form(item)}
    kind = item.get("type")
    where = {"item_id": item.get("id"), "output_index": output_index}
    if kind == "message":
        yield from _part_events(item, output_index)
    elif kind == "function_call":
        arguments = item.get("arguments") or ""
        if arguments:
            yield {"type": "response.function_call_arguments.delta", **where, "delta": arguments}
        yield {"type": "response.function_call_arguments.done", **where, "arguments": arguments,
               "name": item.get("name")}
    elif kind == "reasoning":
        for summary_index, part in enumerate(item.get("summary") or []):
            text = part.get("text") if isinstance(part, dict) else None
            if text:
                yield {"type": "response.reasoning_summary_text.delta", **where, "summary_index": summary_index,
                       "delta": text}
                yield {"type": "response.reasoning_summary_text.done", **where, "summary_index": summary_index,
                       "text": text}
    yield {"type": "response.output_item.done", "output_index": output_index, "item": item}


def shell(model: str, created_at: int, response_id: str | None = None) -> dict:
    """An in-progress response to announce before the upstream reply exists."""
    return {"id": response_id or f"resp_proxy_{uuid.uuid4().hex}", "object": "response", "created_at": created_at,
            "model": model, "status": "in_progress", "output": [], "usage": None, "incomplete_details": None,
            "error": None}


def opening(pending: dict) -> list[dict]:
    """`response.created` and `response.in_progress`: sent at once so the client's first-event timer is met."""
    return [{"type": "response.created", "response": pending}, {"type": "response.in_progress", "response": pending}]


def keepalive(pending: dict) -> dict:
    """A repeat `response.in_progress` while the upstream call runs. Clients reset their event-idle timer on any
    parsed event (codex_runtime `_on_event`); the event carries no content, so nothing is rendered."""
    return {"type": "response.in_progress", "response": pending}


def closing(response: dict) -> list[dict]:
    """Per output item added / deltas / done, then the terminal event carrying the full response."""
    events: list[dict] = []
    for output_index, item in enumerate(response.get("output") or []):
        if isinstance(item, dict):
            events.extend(_item_events(item, output_index))
    events.append({"type": _TERMINAL.get(response.get("status"), "response.completed"), "response": response})
    return events


def error_event(code: str, message: str, param: str | None = None, error_type: str = "server_error") -> dict:
    """A failure after the stream has started. The OpenAI SDK raises `APIError(body=data["error"])` for any event
    whose data has an `error` key; clients classify it by `code`. Top-level fields follow the Responses spec."""
    detail = {"message": message, "type": error_type, "param": param, "code": code}
    return {"type": "error", "code": code, "message": message, "param": param, "error": detail}


def number(events: list[dict], start: int = 0) -> list[dict]:
    return [{**event, "sequence_number": start + n} for n, event in enumerate(events)]


def response_events(response: dict) -> list[dict]:
    """The full stream for a finished Responses API response, numbered by `sequence_number`."""
    pending = {**copy.deepcopy(response), "status": "in_progress", "output": [], "usage": None,
               "incomplete_details": None, "error": None}
    return number(opening(pending) + closing(response))


def encode(event: dict) -> bytes:
    """One server-sent event in OpenAI's framing: an `event:` line naming the type, then the JSON."""
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def usage_from_sse(payload: bytes) -> dict | None:
    """The usage of the terminal event in a Responses SSE body (for tests and audits). Ported in spirit from
    archolith-bench `budget_proxy._usage_document`, which reads the last chunk that carries usage."""
    found = None
    for line in payload.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:].strip())
        except ValueError:
            continue
        response = event.get("response") if isinstance(event, dict) else None
        if isinstance(response, dict) and response.get("usage"):
            found = response["usage"]
    return found
