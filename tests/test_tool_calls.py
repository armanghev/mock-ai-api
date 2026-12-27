from __future__ import annotations

import json

from app.common import pick_tool_call

CODEX_TOOLS = [
    {
        "type": "function",
        "name": "exec_command",
        "parameters": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string"},
                "sandbox_permissions": {
                    "type": "string",
                    "enum": ["use_default", "require_escalated"],
                },
            },
            "required": ["cmd"],
        },
    },
    {"type": "custom", "name": "apply_patch", "format": {"type": "grammar"}},
    {"type": "web_search"},
]


def _sse_payloads(response) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.iter_lines()
        if line.startswith("data: {")
    ]


def test_pick_tool_call_prefers_shell_tools_and_skips_schemaless_tools() -> None:
    assert pick_tool_call(CODEX_TOOLS) == ("exec_command", {"cmd": "date"})
    assert pick_tool_call(
        [{"type": "function", "name": "shell", "parameters": {"type": "object"}}]
    ) == ("shell", {"command": ["bash", "-lc", "date"]})
    assert pick_tool_call([{"type": "custom", "name": "apply_patch"}])[0] == "Write"
    assert pick_tool_call(None)[0] == "Write"


def test_pick_tool_call_builds_arguments_from_schema() -> None:
    name, arguments = pick_tool_call(
        [
            {
                "name": "lookup",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": ["integer", "null"]},
                        "units": {"enum": ["c", "f"]},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["city", "days", "units", "tags"],
                },
            }
        ]
    )
    assert name == "lookup"
    assert arguments == {"city": "mock", "days": 1, "units": "c", "tags": ["mock"]}


def test_responses_streams_function_call_for_declared_tool(openai_client) -> None:
    with openai_client.stream(
        "POST",
        "/v1/responses",
        json={
            "model": "gpt-6.3-astra:mock-tool-call",
            "stream": True,
            "input": [{"role": "user", "content": "list files"}],
            "tools": CODEX_TOOLS,
        },
    ) as response:
        payloads = _sse_payloads(response)

    assert response.status_code == 200
    types = [payload["type"] for payload in payloads]
    assert types[0] == "response.created"
    assert types[-1] == "response.completed"
    assert "response.function_call_arguments.delta" in types
    done = next(p for p in payloads if p["type"] == "response.output_item.done")
    item = done["item"]
    assert item["type"] == "function_call"
    assert item["name"] == "exec_command"
    assert item["call_id"].startswith("call_")
    assert json.loads(item["arguments"]) == {"cmd": "date"}
    deltas = "".join(
        p["delta"]
        for p in payloads
        if p["type"] == "response.function_call_arguments.delta"
    )
    assert deltas == item["arguments"]
    assert payloads[-1]["response"]["output"] == [item]


def test_responses_replies_with_text_after_tool_output(openai_client) -> None:
    with openai_client.stream(
        "POST",
        "/v1/responses",
        json={
            "model": "gpt-6.3-astra:mock-tool-call",
            "stream": True,
            "tools": CODEX_TOOLS,
            "input": [
                {"role": "user", "content": "list files"},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "exec_command",
                    "arguments": '{"cmd": "date"}',
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
            ],
        },
    ) as response:
        payloads = _sse_payloads(response)

    output = payloads[-1]["response"]["output"]
    assert output[0]["type"] == "message"
    assert output[0]["content"][0]["text"] == "Done. The mock tool call finished."


def test_responses_non_streaming_tool_call(openai_client) -> None:
    response = openai_client.post(
        "/v1/responses",
        json={
            "model": "gpt-6.3-astra:mock-tool-call",
            "input": "hi",
            "tools": CODEX_TOOLS,
        },
    )
    assert response.status_code == 200
    item = response.json()["output"][0]
    assert item["type"] == "function_call"
    assert item["name"] == "exec_command"


def test_chat_and_messages_use_declared_tools(openai_client, anthropic_client) -> None:
    chat = openai_client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-6.1-terra:mock-tool-call",
            "messages": [{"role": "user", "content": "run"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "shell", "parameters": {"type": "object"}},
                }
            ],
        },
    ).json()
    call = chat["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call["name"] == "shell"
    assert json.loads(call["arguments"]) == {"command": ["bash", "-lc", "date"]}

    message = anthropic_client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-5-6:mock-tool-use",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "run"}],
            "tools": [
                {
                    "name": "Bash",
                    "input_schema": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                }
            ],
        },
    ).json()
    assert message["content"][0]["name"] == "Bash"
    assert message["content"][0]["input"] == {"command": "date"}


def test_approval_scenario_requests_escalation(openai_client) -> None:
    response = openai_client.post(
        "/v1/responses",
        json={
            "model": "gpt-6.3-astra:mock-tool-approval",
            "input": "hi",
            "tools": CODEX_TOOLS,
        },
    )
    arguments = json.loads(response.json()["output"][0]["arguments"])
    assert arguments["cmd"] == "date"
    assert arguments["sandbox_permissions"] == "require_escalated"
    assert arguments["justification"]


def test_edit_scenario_picks_each_agents_write_tool() -> None:
    claude_write = {
        "name": "Write",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["file_path", "content"],
        },
    }
    assert pick_tool_call(
        [claude_write], "mock-edit", "Working directory: /repo\nPlatform: darwin"
    ) == ("Write", {"file_path": "/repo/mock-ai-api.txt", "content": "mock output\n"})

    name, arguments = pick_tool_call(CODEX_TOOLS, "mock-edit", "<cwd>/repo</cwd>")
    assert name == "exec_command"
    assert arguments["cmd"].startswith("apply_patch <<'EOF'\n*** Begin Patch")
    assert "*** Add File: mock-ai-api.txt" in arguments["cmd"]


def test_shell_argv_becomes_a_string_when_the_schema_wants_one() -> None:
    opencode_shell = {
        "type": "function",
        "function": {
            "name": "shell",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
    assert pick_tool_call([opencode_shell]) == ("shell", {"command": "bash -lc date"})


def test_chat_completion_answers_in_text_after_tool_message(openai_client) -> None:
    body = openai_client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-6.1-terra:mock-tool-call",
            "messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "tool_calls": []},
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ],
        },
    ).json()
    assert body["choices"][0]["message"]["content"] == (
        "Done. The mock tool call finished."
    )
    assert body["choices"][0]["finish_reason"] == "stop"


def test_chat_completion_streams_tool_call_for_mock_tool_call(openai_client) -> None:
    with openai_client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "gpt-6.1-terra:mock-tool-call",
            "stream": True,
            "messages": [{"role": "user", "content": "run"}],
        },
    ) as response:
        payloads = _sse_payloads(response)
    assert payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_messages_answer_in_text_after_tool_result(anthropic_client) -> None:
    body = anthropic_client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-5-6:mock-tool-use",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
                    ],
                },
            ],
        },
    ).json()
    assert body["stop_reason"] == "end_turn"
    assert body["content"][0]["text"] == "Done. The mock tool call finished."
