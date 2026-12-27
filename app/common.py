from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shlex
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

DEFAULT_STREAM_DELAY_MS = 40
SLOW_STREAM_DELAY_MS = 80
SLOW_STREAM_INITIAL_DELAY_MS = 200


def generate_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:24]}"


def unix_timestamp() -> int:
    return int(time.time())


def iso_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def extract_prompt_text(messages: list[dict[str, Any]]) -> str:
    text_parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            text_parts.append(content)
            continue
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    if isinstance(item.get("text"), str):
                        text_parts.append(item["text"])
                    elif item.get("type") == "input_text" and isinstance(
                        item.get("text"), str
                    ):
                        text_parts.append(item["text"])
    return "\n".join(part for part in text_parts if part)


def extract_input_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") in {"input_text", "output_text"} and isinstance(
                    item.get("text"), str
                ):
                    parts.append(item["text"])
                elif item.get("role") and item.get("content"):
                    parts.append(extract_input_text(item["content"]))
        return "\n".join(parts)
    return str(value) if value is not None else ""


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()) * 2)


def deterministic_embedding(text: str, dimensions: int = 1536) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values: list[float] = []
    index = 0
    while len(values) < dimensions:
        chunk = digest[index % len(digest) : (index % len(digest)) + 4]
        if len(chunk) < 4:
            chunk = (chunk + digest)[:4]
        raw = int.from_bytes(chunk, "big", signed=False)
        values.append(round((raw / 0xFFFFFFFF) * 2 - 1, 6))
        index += 4
    return values


def chunk_text(text: str, chunk_size: int = 8) -> list[str]:
    words = text.split()
    if not words:
        return [text] if text else []
    chunks: list[str] = []
    for index in range(0, len(words), chunk_size):
        piece = " ".join(words[index : index + chunk_size])
        if index + chunk_size < len(words):
            piece += " "
        chunks.append(piece)
    return chunks or [text]


async def stream_with_delay(
    events: list[str],
    *,
    scenario_name: str,
) -> AsyncIterator[str]:
    if scenario_name == "mock-delay":
        await asyncio.sleep(SLOW_STREAM_INITIAL_DELAY_MS / 1000)
        delay_ms = SLOW_STREAM_DELAY_MS
    else:
        delay_ms = DEFAULT_STREAM_DELAY_MS

    for index, event in enumerate(events):
        if index > 0:
            await asyncio.sleep(delay_ms / 1000)
        yield event


def openai_sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def anthropic_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


# `date` is harmless but not on Codex's known-safe list, so it exercises approval prompts.
MOCK_COMMAND = "date"
MOCK_FILE = "mock-ai-api.txt"
MOCK_FILE_CONTENT = "mock output\n"
MOCK_PATCH = (
    f"*** Begin Patch\n*** Add File: {MOCK_FILE}\n+mock output\n*** End Patch\n"
)
MOCK_PATCH_COMMAND = f"apply_patch <<'EOF'\n{MOCK_PATCH}EOF"
TOOL_RESULT_REPLY = "Done. The mock tool call finished."
DEFAULT_TOOL_CALL = ("Write", {"path": "tmp/mock-file.txt", "contents": "mock output"})
# Codex (exec_command, shell, shell_command), Claude Code (Bash), OpenCode (bash).
_SHELL_TOOL_ARGS: dict[str, dict[str, Any]] = {
    "exec_command": {"cmd": MOCK_COMMAND},
    "shell": {"command": ["bash", "-lc", MOCK_COMMAND]},
    "shell_command": {"command": MOCK_COMMAND},
    "Bash": {"command": MOCK_COMMAND, "description": "Print the date"},
    "bash": {"command": MOCK_COMMAND, "description": "Print the date"},
}
_CWD_PATTERN = re.compile(r"<cwd>([^<]+)</cwd>|[Ww]orking directory: ([^\s\\\"<]+)")


def _edit_tool_args(cwd: str | None) -> dict[str, dict[str, Any]]:
    """Ways each agent writes a file: Codex patches via its shell tool."""
    path = f"{cwd.rstrip('/')}/{MOCK_FILE}" if cwd else MOCK_FILE
    return {
        "Write": {"file_path": path, "content": MOCK_FILE_CONTENT},
        # OpenCode has named these fields both ways; extra keys are dropped by schema.
        "write": {
            "filePath": path,
            "content": MOCK_FILE_CONTENT,
            "path": path,
            "contents": MOCK_FILE_CONTENT,
        },
        "exec_command": {"cmd": MOCK_PATCH_COMMAND},
        "shell": {"command": ["apply_patch", MOCK_PATCH]},
        "shell_command": {"command": MOCK_PATCH_COMMAND},
    }


def find_cwd(request_text: str) -> str | None:
    """Find the working directory agents put in their prompt (Codex, Claude Code)."""
    match = _CWD_PATTERN.search(request_text)
    return (match.group(1) or match.group(2)).strip() if match else None


def pick_tool_call(
    tools: Any, scenario_name: str = "mock-tool-call", request_text: str = ""
) -> tuple[str, dict[str, Any]]:
    """Choose a tool the client declared and build schema-shaped arguments for it.

    Accepts OpenAI chat (`{"function": {...}}`), Responses (`{"type": "function",
    "name", "parameters"}`) and Anthropic (`{"name", "input_schema"}`) tool shapes.
    Tools without a JSON schema (built-ins, freeform custom tools) are skipped.
    `mock-edit` prefers a file-writing tool; `mock-tool-approval` asks Codex to run
    outside the sandbox, which makes it request user approval.
    """
    declared: dict[str, dict[str, Any]] = {}
    for tool in tools if isinstance(tools, list) else []:
        if not isinstance(tool, dict):
            continue
        spec = tool["function"] if isinstance(tool.get("function"), dict) else tool
        schema = spec.get("parameters", spec.get("input_schema"))
        if isinstance(spec.get("name"), str) and isinstance(schema, dict):
            declared.setdefault(spec["name"], schema)

    preferred = (
        _edit_tool_args(find_cwd(request_text))
        if scenario_name == "mock-edit"
        else _SHELL_TOOL_ARGS
    )
    for name, arguments in preferred.items():
        if name not in declared:
            continue
        properties = declared[name].get("properties") or {}
        # Fill any other required fields, keep only fields the schema knows.
        arguments = {
            **_sample_object(declared[name]),
            **{
                key: _fit(value, properties.get(key))
                for key, value in arguments.items()
                if not properties or key in properties
            },
        }
        if (
            scenario_name == "mock-tool-approval"
            and "sandbox_permissions" in properties
        ):
            arguments["sandbox_permissions"] = "require_escalated"
            arguments["justification"] = "Mock approval request: allow running `date`?"
        return name, arguments
    if declared:
        name, schema = next(iter(declared.items()))
        return name, _sample_object(schema)
    return DEFAULT_TOOL_CALL


def _fit(value: Any, schema: Any) -> Any:
    """Join argv into one string when a same-named tool takes a string (OpenCode shell)."""
    if (
        isinstance(value, list)
        and isinstance(schema, dict)
        and schema.get("type") == "string"
    ):
        return shlex.join(value)
    return value


def _sample_object(schema: dict[str, Any]) -> dict[str, Any]:
    properties = schema.get("properties") or {}
    required = schema.get("required") or list(properties)[:1]
    known = DEFAULT_TOOL_CALL[1]
    return {
        key: known[key] if key in known else _sample_value(properties.get(key) or {})
        for key in required
        if isinstance(key, str)
    }


def _sample_value(schema: dict[str, Any]) -> Any:
    if schema.get("enum"):
        return schema["enum"][0]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    if kind in {"integer", "number"}:
        return 1
    if kind == "boolean":
        return True
    if kind == "array":
        return [_sample_value(schema.get("items") or {})]
    if kind == "object":
        return _sample_object(schema)
    return "mock"


def ends_with_tool_output(history: Any) -> bool:
    """True when the last message or input item hands a tool result back to the model.

    Covers Responses (`function_call_output`), chat completions (`role: tool`) and
    Anthropic (`tool_result` blocks in the last user message).
    """
    if (
        not isinstance(history, list)
        or not history
        or not isinstance(history[-1], dict)
    ):
        return False
    last = history[-1]
    if last.get("role") == "tool" or str(last.get("type", "")).endswith("_call_output"):
        return True
    content = last.get("content")
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for block in content
    )


THINKING_SUMMARY = "The user asked something simple, so a short, direct answer fits."
REFUSAL_TEXT = "I can't help with that request."


def mock_signature() -> str:
    """Opaque stand-in for an encrypted thinking signature or reasoning payload."""
    return f"EqMBCkgIAhABGAIiQ{uuid.uuid4().hex}{uuid.uuid4().hex}"


def truncate_text(text: str) -> str:
    """Cut text mid-answer, the way a max-token stop does."""
    words = text.split()
    return " ".join(words[: max(1, len(words) // 2)])
