from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from app.common import ends_with_tool_output


DEFAULT_SCENARIO = "mock-text"
TOOL_SCENARIOS = frozenset(
    {
        "mock-tool-call",
        "mock-tool-approval",
        "mock-tool-stream",
        "mock-bad-tool-json",
        "mock-tool-use",
        "mock-edit",
    }
)
# Prepend a thinking block (Anthropic) or reasoning item (OpenAI Responses).
THINKING_SCENARIOS = frozenset({"mock-thinking", "mock-reasoning"})
# Internal: a tool scenario whose tool result came back; the model answers in text.
TOOL_DONE_SCENARIO = "mock-tool-done"
PROVIDERS = ("openai", "anthropic")
Provider = Literal["openai", "anthropic"]
ResponseMode = Literal[
    "text", "tool call", "stream", "delay", "error", "reasoning", "stop reason"
]


@dataclass(frozen=True)
class ScenarioDefinition:
    name: str
    description: str
    provider: Provider
    endpoint: str
    response_mode: ResponseMode
    example_model: str
    status_code: int | None = None


SCENARIOS: tuple[ScenarioDefinition, ...] = (
    ScenarioDefinition(
        "mock-text",
        "Returns a fixed greeting.",
        "openai",
        "/v1/chat/completions",
        "text",
        "gpt-6.1-terra:mock-text",
    ),
    ScenarioDefinition(
        "mock-tool-call",
        "Returns one function tool call.",
        "openai",
        "/v1/chat/completions",
        "tool call",
        "gpt-6.1-terra:mock-tool-call",
    ),
    ScenarioDefinition(
        "mock-tool-stream",
        "Streams function tool-call deltas.",
        "openai",
        "/v1/chat/completions",
        "stream",
        "gpt-6.1-terra:mock-tool-stream",
    ),
    ScenarioDefinition(
        "mock-tool-call",
        "Streams a function_call for a declared tool, then text after its output.",
        "openai",
        "/v1/responses",
        "tool call",
        "gpt-6.3-astra:mock-tool-call",
    ),
    ScenarioDefinition(
        "mock-tool-approval",
        "Like mock-tool-call, but asks Codex to run the command unsandboxed.",
        "openai",
        "/v1/responses",
        "tool call",
        "gpt-6.3-astra:mock-tool-approval",
    ),
    ScenarioDefinition(
        "mock-edit",
        "Calls a file-writing tool (Write, write, or apply_patch), then text.",
        "openai",
        "/v1/chat/completions",
        "tool call",
        "gpt-6.1-terra:mock-edit",
    ),
    ScenarioDefinition(
        "mock-edit",
        "Calls a file-writing tool (Write, write, or apply_patch), then text.",
        "openai",
        "/v1/responses",
        "tool call",
        "gpt-6.3-astra:mock-edit",
    ),
    ScenarioDefinition(
        "mock-bad-tool-json",
        "Returns a tool call with intentionally malformed JSON arguments.",
        "openai",
        "/v1/chat/completions",
        "tool call",
        "gpt-6.1-terra:mock-bad-tool-json",
    ),
    ScenarioDefinition(
        "mock-delay",
        "Adds deterministic delay between streaming events.",
        "openai",
        "/v1/chat/completions",
        "delay",
        "gpt-6.1-terra:mock-delay",
    ),
    ScenarioDefinition(
        "mock-reasoning",
        "Returns a reasoning item with a summary before the answer.",
        "openai",
        "/v1/responses",
        "reasoning",
        "gpt-6.3-astra:mock-reasoning",
    ),
    ScenarioDefinition(
        "mock-max-tokens",
        "Cuts the answer off with finish_reason length.",
        "openai",
        "/v1/chat/completions",
        "stop reason",
        "gpt-6.1-terra:mock-max-tokens",
    ),
    ScenarioDefinition(
        "mock-max-tokens",
        "Returns an incomplete response (reason max_output_tokens).",
        "openai",
        "/v1/responses",
        "stop reason",
        "gpt-6.3-astra:mock-max-tokens",
    ),
    ScenarioDefinition(
        "mock-refusal",
        "Returns a refusal instead of content.",
        "openai",
        "/v1/chat/completions",
        "stop reason",
        "gpt-6.1-terra:mock-refusal",
    ),
    ScenarioDefinition(
        "mock-refusal",
        "Returns a refusal content part instead of output text.",
        "openai",
        "/v1/responses",
        "stop reason",
        "gpt-6.3-astra:mock-refusal",
    ),
    ScenarioDefinition(
        "mock-400",
        "Returns an invalid-request error.",
        "openai",
        "/v1/chat/completions",
        "error",
        "gpt-6.1-terra:mock-400",
        400,
    ),
    ScenarioDefinition(
        "mock-401",
        "Returns an authentication error.",
        "openai",
        "/v1/chat/completions",
        "error",
        "gpt-6.1-terra:mock-401",
        401,
    ),
    ScenarioDefinition(
        "mock-429",
        "Returns a rate-limit error.",
        "openai",
        "/v1/chat/completions",
        "error",
        "gpt-6.1-terra:mock-429",
        429,
    ),
    ScenarioDefinition(
        "mock-500",
        "Returns an API error.",
        "openai",
        "/v1/chat/completions",
        "error",
        "gpt-6.1-terra:mock-500",
        500,
    ),
    ScenarioDefinition(
        "mock-503",
        "Returns a service-unavailable error.",
        "openai",
        "/v1/chat/completions",
        "error",
        "gpt-6.1-terra:mock-503",
        503,
    ),
    ScenarioDefinition(
        "mock-text",
        "Returns a fixed greeting.",
        "anthropic",
        "/v1/messages",
        "text",
        "claude-sonnet-5-6:mock-text",
    ),
    ScenarioDefinition(
        "mock-anthropic-stream",
        "Streams text in Anthropic event order.",
        "anthropic",
        "/v1/messages",
        "stream",
        "claude-sonnet-5-6:mock-anthropic-stream",
    ),
    ScenarioDefinition(
        "mock-tool-use",
        "Returns one tool-use content block.",
        "anthropic",
        "/v1/messages",
        "tool call",
        "claude-sonnet-5-6:mock-tool-use",
    ),
    ScenarioDefinition(
        "mock-edit",
        "Calls a file-writing tool (Write, write, or apply_patch), then text.",
        "anthropic",
        "/v1/messages",
        "tool call",
        "claude-sonnet-5-6:mock-edit",
    ),
    ScenarioDefinition(
        "mock-tool-stream",
        "Streams tool-use JSON deltas.",
        "anthropic",
        "/v1/messages",
        "stream",
        "claude-sonnet-5-6:mock-tool-stream",
    ),
    ScenarioDefinition(
        "mock-delay",
        "Adds deterministic delay between streaming events.",
        "anthropic",
        "/v1/messages",
        "delay",
        "claude-sonnet-5-6:mock-delay",
    ),
    ScenarioDefinition(
        "mock-stream-error",
        "Emits an API error event after a streaming request starts.",
        "anthropic",
        "/v1/messages",
        "error",
        "claude-sonnet-5-6:mock-stream-error",
    ),
    ScenarioDefinition(
        "mock-thinking",
        "Returns a signed thinking block before the answer.",
        "anthropic",
        "/v1/messages",
        "reasoning",
        "claude-sonnet-5-6:mock-thinking",
    ),
    ScenarioDefinition(
        "mock-max-tokens",
        "Cuts the answer off with stop_reason max_tokens.",
        "anthropic",
        "/v1/messages",
        "stop reason",
        "claude-sonnet-5-6:mock-max-tokens",
    ),
    ScenarioDefinition(
        "mock-refusal",
        "Returns stop_reason refusal with stop_details and no content.",
        "anthropic",
        "/v1/messages",
        "stop reason",
        "claude-sonnet-5-6:mock-refusal",
    ),
    ScenarioDefinition(
        "mock-context-window",
        "Ends with stop_reason model_context_window_exceeded.",
        "anthropic",
        "/v1/messages",
        "stop reason",
        "claude-sonnet-5-6:mock-context-window",
    ),
    ScenarioDefinition(
        "mock-pause-turn",
        "Ends with stop_reason pause_turn after a server tool call.",
        "anthropic",
        "/v1/messages",
        "stop reason",
        "claude-sonnet-5-6:mock-pause-turn",
    ),
    ScenarioDefinition(
        "mock-400",
        "Returns an invalid-request error.",
        "anthropic",
        "/v1/messages",
        "error",
        "claude-sonnet-5-6:mock-400",
        400,
    ),
    ScenarioDefinition(
        "mock-401",
        "Returns an authentication error.",
        "anthropic",
        "/v1/messages",
        "error",
        "claude-sonnet-5-6:mock-401",
        401,
    ),
    ScenarioDefinition(
        "mock-429",
        "Returns a rate-limit error.",
        "anthropic",
        "/v1/messages",
        "error",
        "claude-sonnet-5-6:mock-429",
        429,
    ),
    ScenarioDefinition(
        "mock-500",
        "Returns an API error.",
        "anthropic",
        "/v1/messages",
        "error",
        "claude-sonnet-5-6:mock-500",
        500,
    ),
    ScenarioDefinition(
        "mock-503",
        "Returns a service-unavailable error.",
        "anthropic",
        "/v1/messages",
        "error",
        "claude-sonnet-5-6:mock-503",
        503,
    ),
    ScenarioDefinition(
        "mock-529",
        "Returns an overloaded error.",
        "anthropic",
        "/v1/messages",
        "error",
        "claude-sonnet-5-6:mock-529",
        529,
    ),
)


def validate_scenario_registry() -> None:
    seen_models: set[str] = set()
    for scenario in SCENARIOS:
        if not scenario.name.startswith("mock-"):
            raise ValueError(f"Scenario names must start with mock-: {scenario.name}")
        if scenario.provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider: {scenario.provider}")
        if not scenario.endpoint.startswith("/v1/"):
            raise ValueError(
                f"Scenario endpoint must be versioned: {scenario.endpoint}"
            )
        if not scenario.example_model.endswith(scenario.name):
            raise ValueError(f"Example model must select {scenario.name}")
        if scenario.example_model in seen_models:
            raise ValueError(f"Duplicate example model: {scenario.example_model}")
        seen_models.add(scenario.example_model)
        if scenario.status_code is not None and scenario.response_mode != "error":
            raise ValueError("Only error scenarios may define a status code")


def scenarios_for_provider(provider: Provider) -> tuple[ScenarioDefinition, ...]:
    return tuple(scenario for scenario in SCENARIOS if scenario.provider == provider)


def find_scenario(name: str, provider: Provider) -> ScenarioDefinition | None:
    return next(
        (
            scenario
            for scenario in SCENARIOS
            if scenario.name == name and scenario.provider == provider
        ),
        None,
    )


@dataclass(frozen=True)
class Scenario:
    raw_model: str
    base_model: str
    name: str


def parse_scenario(model: str) -> Scenario:
    if ":mock-" not in model:
        return Scenario(raw_model=model, base_model=model, name=DEFAULT_SCENARIO)

    base_model, scenario_name = model.split(":", 1)
    return Scenario(
        raw_model=model, base_model=base_model, name=scenario_name or DEFAULT_SCENARIO
    )


def finish_tool_turn(scenario: Scenario, history: Any) -> Scenario:
    """Answer with text once the agent sends a tool result back, so loops end."""
    if scenario.name in TOOL_SCENARIOS and ends_with_tool_output(history):
        return replace(scenario, name=TOOL_DONE_SCENARIO)
    return scenario


def error_type_for_status(
    status_code: int,
) -> Literal[
    "invalid_request_error",
    "authentication_error",
    "rate_limit_error",
    "api_error",
    "overloaded_error",
]:
    if status_code == 400:
        return "invalid_request_error"
    if status_code == 401:
        return "authentication_error"
    if status_code == 429:
        return "rate_limit_error"
    if status_code == 529:
        return "overloaded_error"
    return "api_error"


validate_scenario_registry()
