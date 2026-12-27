from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.common import (
    DEFAULT_TOOL_CALL,
    THINKING_SUMMARY,
    TOOL_RESULT_REPLY,
    anthropic_sse,
    chunk_text,
    estimate_tokens,
    extract_prompt_text,
    generate_id,
    mock_signature,
    stream_with_delay,
    truncate_text,
)
from app.scenarios import (
    THINKING_SCENARIOS,
    TOOL_DONE_SCENARIO,
    TOOL_SCENARIOS,
    Scenario,
)

# Scenario -> stop_reason for scenarios that end a text answer differently.
_TEXT_STOP_REASONS = {
    "mock-max-tokens": "max_tokens",
    "mock-context-window": "model_context_window_exceeded",
}


def wants_thinking(scenario: Scenario, thinking: Any) -> bool:
    if scenario.name in THINKING_SCENARIOS:
        return True
    return isinstance(thinking, dict) and thinking.get("type") in {
        "enabled",
        "adaptive",
    }


def build_message(
    scenario: Scenario,
    messages: list[dict[str, Any]],
    tool_call: tuple[str, dict[str, Any]] = DEFAULT_TOOL_CALL,
    *,
    thinking: Any = None,
    prefix: str = "Mock Anthropic response for: ",
) -> dict[str, Any]:
    prompt_text = extract_prompt_text(messages)
    content: list[dict[str, Any]] = []
    stop_details = None
    output_tokens = 0

    if wants_thinking(scenario, thinking):
        omitted = isinstance(thinking, dict) and thinking.get("display") == "omitted"
        content.append(
            {
                "type": "thinking",
                "thinking": "" if omitted else THINKING_SUMMARY,
                "signature": mock_signature(),
            }
        )
        output_tokens += estimate_tokens(THINKING_SUMMARY)

    if scenario.name == "mock-refusal":
        # A refusal before any output has empty content (thinking dropped too).
        content = []
        stop_reason = "refusal"
        stop_details = {
            "type": "refusal",
            "category": "general_harms",
            "explanation": "Mock refusal triggered by the mock-refusal scenario.",
        }
    elif scenario.name == "mock-pause-turn":
        content.append(
            {
                "type": "server_tool_use",
                "id": generate_id("srvtoolu_"),
                "name": "web_search",
                "input": {"query": prompt_text or "mock search"},
            }
        )
        stop_reason = "pause_turn"
        output_tokens += 14
    elif scenario.name in TOOL_SCENARIOS:
        name, tool_input = tool_call
        content.append(
            {
                "type": "tool_use",
                "id": generate_id("toolu_"),
                "name": name,
                "input": tool_input,
            }
        )
        stop_reason = "tool_use"
        output_tokens += 14
    else:
        text = _assistant_text(scenario, prompt_text, prefix=prefix)
        stop_reason = _TEXT_STOP_REASONS.get(scenario.name, "end_turn")
        if stop_reason == "max_tokens":
            text = truncate_text(text)
        content.append({"type": "text", "text": text})
        output_tokens += estimate_tokens(text)

    return {
        "id": generate_id("msg_"),
        "type": "message",
        "role": "assistant",
        "model": scenario.base_model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "stop_details": stop_details,
        "usage": {
            "input_tokens": estimate_tokens(prompt_text),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": max(1, output_tokens),
            "service_tier": "standard",
        },
    }


def count_tokens(messages: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_text = extract_prompt_text(messages)
    return {"input_tokens": estimate_tokens(prompt_text)}


async def stream_message(
    scenario: Scenario,
    messages: list[dict[str, Any]],
    tool_call: tuple[str, dict[str, Any]] = DEFAULT_TOOL_CALL,
    *,
    thinking: Any = None,
) -> AsyncIterator[str]:
    if scenario.name == "mock-stream-error":
        yield anthropic_sse(
            "error",
            {
                "type": "error",
                "error": {"type": "api_error", "message": "Mock streaming failure"},
            },
        )
        return

    message = build_message(
        scenario,
        messages,
        tool_call,
        thinking=thinking,
        prefix="Mock Anthropic stream for: ",
    )
    async for event in stream_with_delay(
        message_events(message), scenario_name=scenario.name
    ):
        yield event


def message_events(message: dict[str, Any]) -> list[str]:
    """Turn a finished message into the SSE events the real API streams for it."""
    usage = message["usage"]
    events = [
        anthropic_sse("ping", {"type": "ping"}),
        anthropic_sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    **message,
                    "content": [],
                    "stop_reason": None,
                    "stop_details": None,
                    "usage": {**usage, "output_tokens": 0},
                },
            },
        ),
    ]
    for index, block in enumerate(message["content"]):
        events.extend(_block_events(index, block))
    events.append(
        anthropic_sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": message["stop_reason"],
                    "stop_sequence": None,
                    "stop_details": message["stop_details"],
                },
                "usage": {"output_tokens": usage["output_tokens"]},
            },
        )
    )
    events.append(anthropic_sse("message_stop", {"type": "message_stop"}))
    return events


def _block_events(index: int, block: dict[str, Any]) -> list[str]:
    def delta(payload: dict[str, Any]) -> str:
        return anthropic_sse(
            "content_block_delta",
            {"type": "content_block_delta", "index": index, "delta": payload},
        )

    kind = block["type"]
    if kind == "thinking":
        start = {"type": "thinking", "thinking": "", "signature": ""}
        deltas = [
            delta({"type": "thinking_delta", "thinking": part})
            for part in chunk_text(block["thinking"]) or [""]
        ]
        deltas.append(
            delta({"type": "signature_delta", "signature": block["signature"]})
        )
    elif kind == "text":
        start = {"type": "text", "text": ""}
        deltas = [
            delta({"type": "text_delta", "text": part})
            for part in chunk_text(block["text"])
        ]
    else:  # tool_use, server_tool_use: input streams as JSON fragments
        start = {**block, "input": {}}
        deltas = [
            delta({"type": "input_json_delta", "partial_json": fragment})
            for fragment in _json_fragments(json.dumps(block["input"]))
        ]
    return [
        anthropic_sse(
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": start},
        ),
        *deltas,
        anthropic_sse(
            "content_block_stop", {"type": "content_block_stop", "index": index}
        ),
    ]


def _assistant_text(
    scenario: Scenario,
    prompt_text: str,
    *,
    prefix: str = "Mock Anthropic response for: ",
) -> str:
    if scenario.name in {"mock-text", "mock-anthropic-stream", *THINKING_SCENARIOS}:
        return "Hello. It's nice to meet you."
    if scenario.name == TOOL_DONE_SCENARIO:
        return TOOL_RESULT_REPLY
    return f"{prefix}{prompt_text or 'empty prompt'}"


def _json_fragments(serialized: str) -> list[str]:
    return [serialized[index : index + 8] for index in range(0, len(serialized), 8)]
