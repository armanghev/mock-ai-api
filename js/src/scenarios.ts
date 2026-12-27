// Port of app/scenarios.py: the registry is the source of truth for scenario behavior.
import { endsWithToolOutput } from "./common.js";

export type Provider = "openai" | "anthropic";
export type ResponseMode =
  | "text"
  | "tool call"
  | "stream"
  | "delay"
  | "error"
  | "reasoning"
  | "stop reason";

export interface ScenarioDefinition {
  name: string;
  description: string;
  provider: Provider;
  endpoint: string;
  responseMode: ResponseMode;
  exampleModel: string;
  statusCode?: number;
}

export const DEFAULT_SCENARIO = "mock-text";
export const TOOL_SCENARIOS = new Set([
  "mock-tool-call",
  "mock-tool-approval",
  "mock-tool-stream",
  "mock-bad-tool-json",
  "mock-tool-use",
  "mock-edit",
]);
// Prepend a thinking block (Anthropic) or reasoning item (OpenAI Responses).
export const THINKING_SCENARIOS = new Set(["mock-thinking", "mock-reasoning"]);
// Internal: a tool scenario whose tool result came back; the model answers in text.
export const TOOL_DONE_SCENARIO = "mock-tool-done";

const CHAT = "/v1/chat/completions";
const RESPONSES = "/v1/responses";
const MESSAGES = "/v1/messages";
const GPT_CHAT = "gpt-6.1-terra";
const GPT_RESPONSES = "gpt-6.3-astra";
const CLAUDE = "claude-sonnet-5-6";

function s(
  name: string,
  description: string,
  provider: Provider,
  endpoint: string,
  responseMode: ResponseMode,
  model: string,
  statusCode?: number,
): ScenarioDefinition {
  return { name, description, provider, endpoint, responseMode, exampleModel: `${model}:${name}`, statusCode };
}

const EDIT = "Calls a file-writing tool (Write, write, or apply_patch), then text.";
const DELAY = "Adds deterministic delay between streaming events.";

export const SCENARIOS: readonly ScenarioDefinition[] = [
  s("mock-text", "Returns a fixed greeting.", "openai", CHAT, "text", GPT_CHAT),
  s("mock-tool-call", "Returns one function tool call.", "openai", CHAT, "tool call", GPT_CHAT),
  s("mock-tool-stream", "Streams function tool-call deltas.", "openai", CHAT, "stream", GPT_CHAT),
  s("mock-tool-call", "Streams a function_call for a declared tool, then text after its output.", "openai", RESPONSES, "tool call", GPT_RESPONSES),
  s("mock-tool-approval", "Like mock-tool-call, but asks Codex to run the command unsandboxed.", "openai", RESPONSES, "tool call", GPT_RESPONSES),
  s("mock-edit", EDIT, "openai", CHAT, "tool call", GPT_CHAT),
  s("mock-edit", EDIT, "openai", RESPONSES, "tool call", GPT_RESPONSES),
  s("mock-bad-tool-json", "Returns a tool call with intentionally malformed JSON arguments.", "openai", CHAT, "tool call", GPT_CHAT),
  s("mock-delay", DELAY, "openai", CHAT, "delay", GPT_CHAT),
  s("mock-reasoning", "Returns a reasoning item with a summary before the answer.", "openai", RESPONSES, "reasoning", GPT_RESPONSES),
  s("mock-max-tokens", "Cuts the answer off with finish_reason length.", "openai", CHAT, "stop reason", GPT_CHAT),
  s("mock-max-tokens", "Returns an incomplete response (reason max_output_tokens).", "openai", RESPONSES, "stop reason", GPT_RESPONSES),
  s("mock-refusal", "Returns a refusal instead of content.", "openai", CHAT, "stop reason", GPT_CHAT),
  s("mock-refusal", "Returns a refusal content part instead of output text.", "openai", RESPONSES, "stop reason", GPT_RESPONSES),
  s("mock-400", "Returns an invalid-request error.", "openai", CHAT, "error", GPT_CHAT, 400),
  s("mock-401", "Returns an authentication error.", "openai", CHAT, "error", GPT_CHAT, 401),
  s("mock-429", "Returns a rate-limit error.", "openai", CHAT, "error", GPT_CHAT, 429),
  s("mock-500", "Returns an API error.", "openai", CHAT, "error", GPT_CHAT, 500),
  s("mock-503", "Returns a service-unavailable error.", "openai", CHAT, "error", GPT_CHAT, 503),
  s("mock-text", "Returns a fixed greeting.", "anthropic", MESSAGES, "text", CLAUDE),
  s("mock-anthropic-stream", "Streams text in Anthropic event order.", "anthropic", MESSAGES, "stream", CLAUDE),
  s("mock-tool-use", "Returns one tool-use content block.", "anthropic", MESSAGES, "tool call", CLAUDE),
  s("mock-edit", EDIT, "anthropic", MESSAGES, "tool call", CLAUDE),
  s("mock-tool-stream", "Streams tool-use JSON deltas.", "anthropic", MESSAGES, "stream", CLAUDE),
  s("mock-delay", DELAY, "anthropic", MESSAGES, "delay", CLAUDE),
  s("mock-stream-error", "Emits an API error event after a streaming request starts.", "anthropic", MESSAGES, "error", CLAUDE),
  s("mock-thinking", "Returns a signed thinking block before the answer.", "anthropic", MESSAGES, "reasoning", CLAUDE),
  s("mock-max-tokens", "Cuts the answer off with stop_reason max_tokens.", "anthropic", MESSAGES, "stop reason", CLAUDE),
  s("mock-refusal", "Returns stop_reason refusal with stop_details and no content.", "anthropic", MESSAGES, "stop reason", CLAUDE),
  s("mock-context-window", "Ends with stop_reason model_context_window_exceeded.", "anthropic", MESSAGES, "stop reason", CLAUDE),
  s("mock-pause-turn", "Ends with stop_reason pause_turn after a server tool call.", "anthropic", MESSAGES, "stop reason", CLAUDE),
  s("mock-400", "Returns an invalid-request error.", "anthropic", MESSAGES, "error", CLAUDE, 400),
  s("mock-401", "Returns an authentication error.", "anthropic", MESSAGES, "error", CLAUDE, 401),
  s("mock-429", "Returns a rate-limit error.", "anthropic", MESSAGES, "error", CLAUDE, 429),
  s("mock-500", "Returns an API error.", "anthropic", MESSAGES, "error", CLAUDE, 500),
  s("mock-503", "Returns a service-unavailable error.", "anthropic", MESSAGES, "error", CLAUDE, 503),
  s("mock-529", "Returns an overloaded error.", "anthropic", MESSAGES, "error", CLAUDE, 529),
];

export function scenariosForProvider(provider: Provider): ScenarioDefinition[] {
  return SCENARIOS.filter((scenario) => scenario.provider === provider);
}

export function findScenario(name: string, provider: Provider): ScenarioDefinition | undefined {
  return SCENARIOS.find((scenario) => scenario.name === name && scenario.provider === provider);
}

export interface Scenario {
  rawModel: string;
  baseModel: string;
  name: string;
}

export function parseScenario(model: string): Scenario {
  if (!model.includes(":mock-")) return { rawModel: model, baseModel: model, name: DEFAULT_SCENARIO };
  const index = model.indexOf(":");
  return { rawModel: model, baseModel: model.slice(0, index), name: model.slice(index + 1) || DEFAULT_SCENARIO };
}

/** Answer with text once the agent sends a tool result back, so loops end. */
export function finishToolTurn(scenario: Scenario, history: unknown): Scenario {
  if (TOOL_SCENARIOS.has(scenario.name) && endsWithToolOutput(history)) {
    return { ...scenario, name: TOOL_DONE_SCENARIO };
  }
  return scenario;
}

export function errorTypeForStatus(status: number): string {
  if (status === 400) return "invalid_request_error";
  if (status === 401) return "authentication_error";
  if (status === 429) return "rate_limit_error";
  if (status === 529) return "overloaded_error";
  return "api_error";
}
