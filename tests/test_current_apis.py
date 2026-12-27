"""Thinking/reasoning output, extra stop reasons, retry headers and current models."""

from __future__ import annotations

import json


def sse_events(text: str) -> list[dict]:
    return [
        json.loads(line[6:])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def post_message(client, model: str, **extra):
    return client.post(
        "/v1/messages",
        json={
            "model": model,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            **extra,
        },
    )


def test_anthropic_thinking_block_comes_first(anthropic_client) -> None:
    body = post_message(anthropic_client, "claude-sonnet-5-6:mock-thinking").json()
    thinking, text = body["content"]
    assert thinking["type"] == "thinking" and thinking["thinking"]
    assert thinking["signature"]
    assert text["type"] == "text"
    assert body["stop_reason"] == "end_turn"
    assert body["stop_details"] is None
    assert body["usage"]["cache_read_input_tokens"] == 0


def test_anthropic_thinking_param_and_omitted_display(anthropic_client) -> None:
    body = post_message(
        anthropic_client,
        "claude-opus-5-6",
        thinking={"type": "adaptive", "display": "omitted"},
    ).json()
    assert body["content"][0] == {**body["content"][0], "thinking": ""}
    assert body["content"][0]["type"] == "thinking"


def test_anthropic_thinking_stream_order(anthropic_client) -> None:
    response = post_message(
        anthropic_client, "claude-sonnet-5-6:mock-thinking", stream=True
    )
    events = sse_events(response.text)
    deltas = [e["delta"]["type"] for e in events if e["type"] == "content_block_delta"]
    assert deltas[0] == "thinking_delta"
    assert deltas.index("signature_delta") < deltas.index("text_delta")
    starts = [e for e in events if e["type"] == "content_block_start"]
    assert [s["index"] for s in starts] == [0, 1]


def test_anthropic_stop_reasons(anthropic_client) -> None:
    cases = {
        "mock-max-tokens": "max_tokens",
        "mock-context-window": "model_context_window_exceeded",
        "mock-pause-turn": "pause_turn",
    }
    for scenario, stop_reason in cases.items():
        body = post_message(anthropic_client, f"claude-sonnet-5-6:{scenario}").json()
        assert body["stop_reason"] == stop_reason, scenario
    pause = post_message(anthropic_client, "claude-sonnet-5-6:mock-pause-turn").json()
    assert pause["content"][0]["type"] == "server_tool_use"

    refusal = post_message(anthropic_client, "claude-sonnet-5-6:mock-refusal").json()
    assert refusal["content"] == []
    assert refusal["stop_reason"] == "refusal"
    assert refusal["stop_details"]["type"] == "refusal"


def test_anthropic_529_and_retry_headers(anthropic_client) -> None:
    response = post_message(anthropic_client, "claude-sonnet-5-6:mock-529")
    assert response.status_code == 529
    assert response.json()["error"]["type"] == "overloaded_error"
    assert response.json()["request_id"] == response.headers["request-id"]
    assert response.headers["retry-after"] == "1"

    limited = post_message(anthropic_client, "claude-sonnet-5-6:mock-429")
    assert limited.headers["anthropic-ratelimit-requests-remaining"] == "0"


def test_request_id_on_every_response(openai_client, anthropic_client) -> None:
    assert openai_client.get("/v1/models").headers["x-request-id"].startswith("req_")
    assert anthropic_client.get("/v1/models").headers["request-id"].startswith("req_")


def test_openai_429_headers(openai_client) -> None:
    response = openai_client.post(
        "/v1/chat/completions",
        json={"model": "gpt-6.1-terra:mock-429", "messages": []},
    )
    assert response.status_code == 429
    assert response.headers["retry-after-ms"] == "1000"
    assert response.headers["x-ratelimit-remaining-requests"] == "0"


def test_openai_responses_reasoning_item(openai_client) -> None:
    body = openai_client.post(
        "/v1/responses",
        json={
            "model": "gpt-6.3-astra:mock-reasoning",
            "input": "hi",
            "include": ["reasoning.encrypted_content"],
        },
    ).json()
    reasoning, message = body["output"]
    assert reasoning["type"] == "reasoning" and reasoning["id"].startswith("rs_")
    assert reasoning["summary"][0]["type"] == "summary_text"
    assert reasoning["encrypted_content"]
    assert message["type"] == "message"
    assert body["usage"]["output_tokens_details"]["reasoning_tokens"] > 0


def test_openai_responses_reasoning_stream(openai_client) -> None:
    response = openai_client.post(
        "/v1/responses",
        json={"model": "gpt-6.3-astra:mock-reasoning", "input": "hi", "stream": True},
    )
    events = sse_events(response.text)
    types = [e["type"] for e in events]
    assert "response.reasoning_summary_text.delta" in types
    assert types.index("response.reasoning_summary_part.done") < types.index(
        "response.output_text.delta"
    )
    assert [e["sequence_number"] for e in events] == list(range(len(events)))


def test_openai_responses_incomplete_and_refusal(openai_client) -> None:
    incomplete = openai_client.post(
        "/v1/responses", json={"model": "gpt-6.3-astra:mock-max-tokens", "input": "hi"}
    ).json()
    assert incomplete["status"] == "incomplete"
    assert incomplete["incomplete_details"] == {"reason": "max_output_tokens"}

    refusal = openai_client.post(
        "/v1/responses",
        json={"model": "gpt-6.3-astra:mock-refusal", "input": "hi", "stream": True},
    )
    types = [e["type"] for e in sse_events(refusal.text)]
    assert "response.refusal.delta" in types and "response.refusal.done" in types


def test_openai_chat_length_and_refusal(openai_client) -> None:
    def chat(scenario: str, **extra):
        return openai_client.post(
            "/v1/chat/completions",
            json={
                "model": f"gpt-6.1-terra:{scenario}",
                "messages": [{"role": "user", "content": "hi"}],
                **extra,
            },
        )

    assert chat("mock-max-tokens").json()["choices"][0]["finish_reason"] == "length"
    message = chat("mock-refusal").json()["choices"][0]["message"]
    assert message["content"] is None and message["refusal"]
    streamed = sse_events(chat("mock-refusal", stream=True).text)
    assert any("refusal" in e["choices"][0]["delta"] for e in streamed)


def test_current_models_listed(openai_client, anthropic_client) -> None:
    openai_ids = {m["id"] for m in openai_client.get("/v1/models").json()["data"]}
    assert {"gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"} <= openai_ids
    claude = anthropic_client.get("/v1/models/claude-haiku-5-5").json()
    assert claude["max_input_tokens"] == 1_000_000
    assert (
        anthropic_client.get("/v1/models/claude-sonnet-4-20250514").status_code == 404
    )
