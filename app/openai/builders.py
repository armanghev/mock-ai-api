from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.common import (
    REFUSAL_TEXT,
    THINKING_SUMMARY,
    chunk_text,
    mock_signature,
    truncate_text,
    estimate_tokens,
    extract_prompt_text,
    generate_id,
    openai_sse,
    stream_with_delay,
    DEFAULT_TOOL_CALL,
    TOOL_RESULT_REPLY,
    unix_timestamp,
)
from app.scenarios import (
    THINKING_SCENARIOS,
    TOOL_DONE_SCENARIO,
    TOOL_SCENARIOS,
    Scenario,
)


REASONING_TOKENS = 16


def chat_usage(
    prompt_tokens: int, completion_tokens: int, reasoning: bool = False
) -> dict[str, Any]:
    reasoning_tokens = REASONING_TOKENS if reasoning else 0
    completion_tokens += reasoning_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
        "completion_tokens_details": {
            "reasoning_tokens": reasoning_tokens,
            "audio_tokens": 0,
            "accepted_prediction_tokens": 0,
            "rejected_prediction_tokens": 0,
        },
    }


def build_chat_completion(
    scenario: Scenario,
    messages: list[dict[str, Any]],
    tool_call: tuple[str, dict[str, Any]] = DEFAULT_TOOL_CALL,
    *,
    reasoning: bool = False,
) -> dict[str, Any]:
    prompt_text = extract_prompt_text(messages)
    prompt_tokens = estimate_tokens(prompt_text)
    reasoning = reasoning or scenario.name in THINKING_SCENARIOS
    message: dict[str, Any] = {
        "role": "assistant",
        "content": None,
        "refusal": None,
        "annotations": [],
    }

    if scenario.name in TOOL_SCENARIOS:
        name, arguments = serialize_tool_call(scenario, tool_call)
        message["tool_calls"] = [
            {
                "id": generate_id("call_"),
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ]
        finish_reason, completion_tokens = "tool_calls", 18
    elif scenario.name == "mock-refusal":
        message["refusal"] = REFUSAL_TEXT
        finish_reason, completion_tokens = "stop", estimate_tokens(REFUSAL_TEXT)
    else:
        text = assistant_text(scenario, prompt_text)
        finish_reason = "stop"
        if scenario.name == "mock-max-tokens":
            text, finish_reason = truncate_text(text), "length"
        message["content"] = text
        completion_tokens = estimate_tokens(text)

    return {
        "id": generate_id("chatcmpl_"),
        "object": "chat.completion",
        "created": unix_timestamp(),
        "model": scenario.base_model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
        "usage": chat_usage(prompt_tokens, completion_tokens, reasoning),
    }


def build_legacy_completion(scenario: Scenario, prompt: str) -> dict[str, Any]:
    prompt_tokens = estimate_tokens(prompt)
    text = assistant_text(scenario, prompt, prefix="Mock completion for: ")
    completion_tokens = estimate_tokens(text)
    return {
        "id": generate_id("cmpl_"),
        "object": "text_completion",
        "created": unix_timestamp(),
        "model": scenario.base_model,
        "choices": [
            {
                "text": text,
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def build_embeddings(model: str, input_value: Any) -> dict[str, Any]:
    from app.common import deterministic_embedding

    if isinstance(input_value, list):
        inputs = [str(item) for item in input_value]
    else:
        inputs = [str(input_value)]
    data = [
        {
            "object": "embedding",
            "index": index,
            "embedding": deterministic_embedding(text),
        }
        for index, text in enumerate(inputs)
    ]
    token_count = max(1, sum(estimate_tokens(text) for text in inputs))
    return {
        "object": "list",
        "data": data,
        "model": model,
        "usage": {"prompt_tokens": token_count, "total_tokens": token_count},
    }


def build_moderation(model: str, input_value: str) -> dict[str, Any]:
    flagged = any(
        word in input_value.lower() for word in ("hurt", "kill", "attack", "hate")
    )
    return {
        "id": generate_id("modr-"),
        "model": model,
        "results": [
            {
                "flagged": flagged,
                "categories": {
                    "violence": flagged,
                    "self-harm": False,
                    "hate": False,
                    "sexual": False,
                    "harassment": False,
                },
                "category_scores": {
                    "violence": 0.98 if flagged else 0.01,
                    "self-harm": 0.01,
                    "hate": 0.0,
                    "sexual": 0.0,
                    "harassment": 0.0,
                },
            }
        ],
    }


def build_image_generation(model: str, prompt: str) -> dict[str, Any]:
    return {
        "created": unix_timestamp(),
        "data": [
            {
                "b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
            }
        ],
        "model": model,
        "prompt": prompt,
    }


async def stream_chat_completion(
    scenario: Scenario,
    messages: list[dict[str, Any]],
    tool_call: tuple[str, dict[str, Any]] = DEFAULT_TOOL_CALL,
    *,
    reasoning: bool = False,
) -> AsyncIterator[str]:
    completion = build_chat_completion(
        scenario, messages, tool_call, reasoning=reasoning
    )
    choice = completion["choices"][0]
    message = choice["message"]

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
        payload = {
            "id": completion["id"],
            "object": "chat.completion.chunk",
            "created": completion["created"],
            "model": completion["model"],
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if finish_reason is not None:
            payload["usage"] = completion["usage"]
        return openai_sse(payload)

    events = [chunk({"role": "assistant", "content": ""})]
    if message.get("tool_calls"):
        call = message["tool_calls"][0]
        events.append(
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["function"]["name"],
                                "arguments": "",
                            },
                        }
                    ]
                }
            )
        )
        events.extend(
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": fragment}}]})
            for fragment in chunk_json(call["function"]["arguments"])
        )
    elif message["refusal"]:
        events.extend(
            chunk({"refusal": part}) for part in chunk_text(message["refusal"])
        )
    else:
        prefix = "Mock stream for: "
        text = message["content"].replace("Mock response for: ", prefix, 1)
        events.extend(chunk({"content": part}) for part in chunk_text(text))
    events.append(chunk({}, choice["finish_reason"]))
    events.append("data: [DONE]\n\n")
    async for event in stream_with_delay(events, scenario_name=scenario.name):
        yield event


async def stream_legacy_completion(
    scenario: Scenario,
    prompt: str,
) -> AsyncIterator[str]:
    prompt_tokens = estimate_tokens(prompt)
    text = assistant_text(scenario, prompt, prefix="Mock completion stream for: ")
    completion_tokens = estimate_tokens(text)
    completion_id = generate_id("cmpl_")
    created = unix_timestamp()
    events: list[str] = []

    for part in chunk_text(text):
        events.append(
            openai_sse(
                {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": scenario.base_model,
                    "choices": [
                        {
                            "text": part,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )
    events.append(
        openai_sse(
            {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": scenario.base_model,
                "choices": [
                    {"text": "", "index": 0, "logprobs": None, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )
    )
    events.append("data: [DONE]\n\n")
    async for event in stream_with_delay(events, scenario_name=scenario.name):
        yield event


def function_call_item(name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": generate_id("fc_"),
        "type": "function_call",
        "status": "completed",
        "call_id": generate_id("call_"),
        "name": name,
        "arguments": arguments,
    }


def build_response(
    scenario: Scenario,
    payload: dict[str, Any],
    output_text: str,
    tool_item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A complete Responses API object, with reasoning, refusal and incomplete cases."""
    from app.common import extract_input_text

    input_value = payload.get("input", "")
    reasoning_config = payload.get("reasoning")
    include = payload.get("include") or []
    output: list[dict[str, Any]] = []
    reasoning_tokens = 0

    if scenario.name in THINKING_SCENARIOS or isinstance(reasoning_config, dict):
        summarize = scenario.name in THINKING_SCENARIOS or (
            isinstance(reasoning_config, dict) and reasoning_config.get("summary")
        )
        output.append(
            {
                "id": generate_id("rs_"),
                "type": "reasoning",
                "summary": (
                    [{"type": "summary_text", "text": THINKING_SUMMARY}]
                    if summarize
                    else []
                ),
                "encrypted_content": (
                    mock_signature()
                    if "reasoning.encrypted_content" in include
                    else None
                ),
                "status": "completed",
            }
        )
        reasoning_tokens = REASONING_TOKENS

    status, incomplete_details = "completed", None
    if tool_item:
        output.append(tool_item)
        output_tokens = 18
    else:
        if scenario.name == "mock-refusal":
            part = {"type": "refusal", "refusal": REFUSAL_TEXT}
            output_tokens = estimate_tokens(REFUSAL_TEXT)
        else:
            if scenario.name == "mock-max-tokens":
                output_text = truncate_text(output_text)
                status = "incomplete"
                incomplete_details = {"reason": "max_output_tokens"}
            part = {"type": "output_text", "text": output_text, "annotations": []}
            output_tokens = estimate_tokens(output_text)
        output.append(
            {
                "id": generate_id("msg_"),
                "type": "message",
                "role": "assistant",
                "status": status,
                "content": [part],
            }
        )

    input_tokens = estimate_tokens(extract_input_text(input_value))
    output_tokens += reasoning_tokens
    return {
        "id": generate_id("resp_"),
        "object": "response",
        "created_at": unix_timestamp(),
        "status": status,
        "error": None,
        "incomplete_details": incomplete_details,
        "model": scenario.base_model,
        "output": output,
        "parallel_tool_calls": True,
        "tools": payload.get("tools") or [],
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "total_tokens": input_tokens + output_tokens,
        },
        "_input": input_value,
    }


def response_events(record: dict[str, Any]) -> list[str]:
    """The SSE events the Responses API streams for a finished response."""
    response = {k: v for k, v in record.items() if not k.startswith("_")}
    events: list[dict[str, Any]] = []
    in_progress = {
        **response,
        "status": "in_progress",
        "output": [],
        "incomplete_details": None,
        "usage": None,
    }
    events.append({"type": "response.created", "response": in_progress})
    events.append({"type": "response.in_progress", "response": in_progress})

    for output_index, item in enumerate(response["output"]):
        ids = {"item_id": item["id"], "output_index": output_index}
        events.append(
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": _empty_item(item),
            }
        )
        if item["type"] == "reasoning":
            for summary_index, summary in enumerate(item["summary"]):
                at = {**ids, "summary_index": summary_index}
                empty = {"type": "summary_text", "text": ""}
                events.append(
                    {
                        "type": "response.reasoning_summary_part.added",
                        **at,
                        "part": empty,
                    }
                )
                events.extend(
                    {
                        "type": "response.reasoning_summary_text.delta",
                        **at,
                        "delta": part,
                    }
                    for part in chunk_text(summary["text"])
                )
                events.append(
                    {
                        "type": "response.reasoning_summary_text.done",
                        **at,
                        "text": summary["text"],
                    }
                )
                events.append(
                    {
                        "type": "response.reasoning_summary_part.done",
                        **at,
                        "part": summary,
                    }
                )
        elif item["type"] == "function_call":
            events.extend(
                {"type": "response.function_call_arguments.delta", **ids, "delta": part}
                for part in chunk_json(item["arguments"])
            )
            events.append(
                {
                    "type": "response.function_call_arguments.done",
                    **ids,
                    "name": item["name"],
                    "arguments": item["arguments"],
                }
            )
        elif item["type"] == "message":
            for content_index, part in enumerate(item["content"]):
                at = {**ids, "content_index": content_index}
                if part["type"] == "refusal":
                    empty, kind, text = (
                        {"type": "refusal", "refusal": ""},
                        "refusal",
                        part["refusal"],
                    )
                else:
                    empty, kind, text = (
                        {"type": "output_text", "text": "", "annotations": []},
                        "output_text",
                        part["text"],
                    )
                events.append(
                    {"type": "response.content_part.added", **at, "part": empty}
                )
                for piece in chunk_text(text):
                    event = {"type": f"response.{kind}.delta", **at, "delta": piece}
                    if kind == "output_text":
                        event["logprobs"] = []
                    events.append(event)
                done = {"type": f"response.{kind}.done", **at}
                if kind == "refusal":
                    done["refusal"] = text
                else:
                    done.update({"text": text, "logprobs": []})
                events.append(done)
                events.append(
                    {"type": "response.content_part.done", **at, "part": part}
                )
        events.append(
            {
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item,
            }
        )

    final = (
        "response.incomplete"
        if response["status"] == "incomplete"
        else "response.completed"
    )
    events.append({"type": final, "response": response})
    return [
        openai_sse({**event, "sequence_number": number})
        for number, event in enumerate(events)
    ]


def _empty_item(item: dict[str, Any]) -> dict[str, Any]:
    empty = {**item, "status": "in_progress"}
    if item["type"] == "reasoning":
        empty["summary"] = []
    elif item["type"] == "function_call":
        empty["arguments"] = ""
    elif item["type"] == "message":
        empty["content"] = []
    return empty


def chunk_json(serialized: str) -> list[str]:
    return [serialized[index : index + 8] for index in range(0, len(serialized), 8)]


def serialize_tool_call(
    scenario: Scenario, tool_call: tuple[str, dict[str, Any]]
) -> tuple[str, str]:
    name, arguments = tool_call
    serialized = json.dumps(arguments)
    if scenario.name == "mock-bad-tool-json":
        serialized = serialized[:-1]  # drop the closing brace
    return name, serialized


def assistant_text(
    scenario: Scenario, prompt_text: str, *, prefix: str = "Mock response for: "
) -> str:
    if scenario.name in {"mock-text", *THINKING_SCENARIOS}:
        return "Hello. It's nice to meet you."
    if scenario.name == TOOL_DONE_SCENARIO:
        return TOOL_RESULT_REPLY
    return f"{prefix}{prompt_text or 'empty prompt'}"
