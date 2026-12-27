// Port of app/openai_app.py, app/openai/builders.py and app/openai/catalog.py.
import type { Server } from "node:http";
import {
  GREETING,
  REFUSAL_TEXT,
  THINKING_SUMMARY,
  TOOL_RESULT_REPLY,
  chunkJson,
  chunkText,
  deterministicEmbedding,
  estimateTokens,
  extractInputText,
  extractPromptText,
  generateId,
  isObject,
  mockSignature,
  openaiSse,
  pickToolCall,
  pyDumps,
  streamWithDelay,
  truncateText,
  unixTimestamp,
  type Json,
  type ToolCall,
} from "./common.js";
import { SSE_HEADERS, createApp, errorHeaders, newRequestId, requireJsonObject, type Reply, type Route } from "./http.js";
import {
  THINKING_SCENARIOS,
  TOOL_DONE_SCENARIO,
  TOOL_SCENARIOS,
  errorTypeForStatus,
  findScenario,
  finishToolTurn,
  parseScenario,
  scenariosForProvider,
  type Scenario,
} from "./scenarios.js";
import { bool, either, int, listOf, num, obj, str, validateBody } from "./validate.js";

export const OPENAI_DEFAULT_PORT = 8011;
const REASONING_TOKENS = 16;

const OPENAI_MODELS: Json[] = [
  ...(
    [
      ["gpt-6.3-astra", 1793491200],
      ["gpt-6.2-sol", 1788220800],
      ["gpt-6.1-terra", 1782864000],
      ["gpt-6-luna", 1777593600],
      ["gpt-4.1", 1686935002],
      ["gpt-4o-mini", 1686935002],
      ["gpt-3.5-turbo-instruct", 1686935002],
      ["text-embedding-3-small", 1686935002],
      ["omni-moderation-latest", 1686935002],
      ["gpt-image-2.6-sunburst", 1790899200],
      ["gpt-image-1", 1686935002],
      ["gpt-4o-mini-tts", 1686935002],
      ["gpt-transcribe", 1785542400],
      ["gpt-4o-transcribe", 1686935002],
      ["whisper-1", 1686935002],
    ] as const
  ).map(([id, created]) => ({ id, object: "model", created, owned_by: "openai" })),
  ...scenariosForProvider("openai").map((scenario) => ({
    id: scenario.exampleModel,
    object: "model",
    created: 1686935002,
    owned_by: "openai",
  })),
];

const error = (status: number, message: string, type = "invalid_request_error"): Reply => ({
  status,
  json: { error: { message, type } },
});
const notFound = (message: string) => error(404, message);

function scenarioError(scenario: Scenario): Reply | undefined {
  const status = findScenario(scenario.name, "openai")?.statusCode;
  if (status === undefined) return undefined;
  return {
    status,
    headers: errorHeaders("openai", status, newRequestId()),
    json: {
      error: {
        message: `Mock scenario ${scenario.name} triggered`,
        type: errorTypeForStatus(status),
        param: null,
        code: `mock_${status}`,
      },
    },
  };
}

function assistantText(scenario: Scenario, promptText: string, prefix = "Mock response for: "): string {
  if (scenario.name === "mock-text" || THINKING_SCENARIOS.has(scenario.name)) return GREETING;
  if (scenario.name === TOOL_DONE_SCENARIO) return TOOL_RESULT_REPLY;
  return `${prefix}${promptText || "empty prompt"}`;
}

function serializeToolCall(scenario: Scenario, [name, args]: ToolCall): [string, string] {
  let serialized = pyDumps(args);
  if (scenario.name === "mock-bad-tool-json") serialized = serialized.slice(0, -1); // drop the closing brace
  return [name, serialized];
}

function chatUsage(promptTokens: number, completionTokens: number, reasoning: boolean) {
  const reasoningTokens = reasoning ? REASONING_TOKENS : 0;
  completionTokens += reasoningTokens;
  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
    prompt_tokens_details: { cached_tokens: 0, audio_tokens: 0 },
    completion_tokens_details: {
      reasoning_tokens: reasoningTokens,
      audio_tokens: 0,
      accepted_prediction_tokens: 0,
      rejected_prediction_tokens: 0,
    },
  };
}

function buildChatCompletion(scenario: Scenario, messages: Json[], toolCall: ToolCall, reasoning: boolean): Json {
  const promptText = extractPromptText(messages);
  reasoning ||= THINKING_SCENARIOS.has(scenario.name);
  const message: Json = { role: "assistant", content: null, refusal: null, annotations: [] };
  let finishReason = "stop";
  let completionTokens: number;
  if (TOOL_SCENARIOS.has(scenario.name)) {
    const [name, args] = serializeToolCall(scenario, toolCall);
    message.tool_calls = [{ id: generateId("call_"), type: "function", function: { name, arguments: args } }];
    finishReason = "tool_calls";
    completionTokens = 18;
  } else if (scenario.name === "mock-refusal") {
    message.refusal = REFUSAL_TEXT;
    completionTokens = estimateTokens(REFUSAL_TEXT);
  } else {
    let text = assistantText(scenario, promptText);
    if (scenario.name === "mock-max-tokens") {
      text = truncateText(text);
      finishReason = "length";
    }
    message.content = text;
    completionTokens = estimateTokens(text);
  }
  return {
    id: generateId("chatcmpl_"),
    object: "chat.completion",
    created: unixTimestamp(),
    model: scenario.baseModel,
    choices: [{ index: 0, message, finish_reason: finishReason, logprobs: null }],
    usage: chatUsage(estimateTokens(promptText), completionTokens, reasoning),
  };
}

function chatCompletionEvents(completion: Json): string[] {
  const choice = completion.choices[0];
  const message = choice.message;
  const chunk = (delta: Json, finishReason: string | null = null) => {
    const payload: Json = {
      id: completion.id,
      object: "chat.completion.chunk",
      created: completion.created,
      model: completion.model,
      choices: [{ index: 0, delta, finish_reason: finishReason }],
    };
    if (finishReason !== null) payload.usage = completion.usage;
    return openaiSse(payload);
  };
  const events = [chunk({ role: "assistant", content: "" })];
  if (message.tool_calls) {
    const call = message.tool_calls[0];
    events.push(
      chunk({
        tool_calls: [{ index: 0, id: call.id, type: "function", function: { name: call.function.name, arguments: "" } }],
      }),
    );
    for (const fragment of chunkJson(call.function.arguments)) {
      events.push(chunk({ tool_calls: [{ index: 0, function: { arguments: fragment } }] }));
    }
  } else if (message.refusal) {
    for (const part of chunkText(message.refusal)) events.push(chunk({ refusal: part }));
  } else {
    const text = message.content.replace("Mock response for: ", "Mock stream for: ");
    for (const part of chunkText(text)) events.push(chunk({ content: part }));
  }
  events.push(chunk({}, choice.finish_reason));
  events.push("data: [DONE]\n\n");
  return events;
}

function legacyCompletion(scenario: Scenario, prompt: string, stream: boolean): Reply {
  const promptTokens = estimateTokens(prompt);
  const text = assistantText(scenario, prompt, stream ? "Mock completion stream for: " : "Mock completion for: ");
  const completionTokens = estimateTokens(text);
  const usage = { prompt_tokens: promptTokens, completion_tokens: completionTokens, total_tokens: promptTokens + completionTokens };
  const base = { id: generateId("cmpl_"), object: "text_completion", created: unixTimestamp(), model: scenario.baseModel };
  if (!stream) {
    return { json: { ...base, choices: [{ text, index: 0, logprobs: null, finish_reason: "stop" }], usage } };
  }
  const events = chunkText(text).map((part) =>
    openaiSse({ ...base, choices: [{ text: part, index: 0, logprobs: null, finish_reason: null }] }),
  );
  events.push(openaiSse({ ...base, choices: [{ text: "", index: 0, logprobs: null, finish_reason: "stop" }], usage }));
  events.push("data: [DONE]\n\n");
  return { headers: SSE_HEADERS, stream: streamWithDelay(events, scenario.name) };
}

function functionCallItem(name: string, args: string): Json {
  return { id: generateId("fc_"), type: "function_call", status: "completed", call_id: generateId("call_"), name, arguments: args };
}

/** A complete Responses API object, with reasoning, refusal and incomplete cases. */
function buildResponse(scenario: Scenario, payload: Json, outputText: string, toolItem?: Json): Json {
  const inputValue = payload.input ?? "";
  const reasoningConfig = payload.reasoning;
  const include: Json[] = Array.isArray(payload.include) ? payload.include : [];
  const output: Json[] = [];
  let reasoningTokens = 0;

  if (THINKING_SCENARIOS.has(scenario.name) || isObject(reasoningConfig)) {
    const summarize = THINKING_SCENARIOS.has(scenario.name) || (isObject(reasoningConfig) && reasoningConfig.summary);
    output.push({
      id: generateId("rs_"),
      type: "reasoning",
      summary: summarize ? [{ type: "summary_text", text: THINKING_SUMMARY }] : [],
      encrypted_content: include.includes("reasoning.encrypted_content") ? mockSignature() : null,
      status: "completed",
    });
    reasoningTokens = REASONING_TOKENS;
  }

  let status = "completed";
  let incompleteDetails: Json = null;
  let outputTokens: number;
  if (toolItem) {
    output.push(toolItem);
    outputTokens = 18;
  } else {
    let part: Json;
    if (scenario.name === "mock-refusal") {
      part = { type: "refusal", refusal: REFUSAL_TEXT };
      outputTokens = estimateTokens(REFUSAL_TEXT);
    } else {
      if (scenario.name === "mock-max-tokens") {
        outputText = truncateText(outputText);
        status = "incomplete";
        incompleteDetails = { reason: "max_output_tokens" };
      }
      part = { type: "output_text", text: outputText, annotations: [] };
      outputTokens = estimateTokens(outputText);
    }
    output.push({ id: generateId("msg_"), type: "message", role: "assistant", status, content: [part] });
  }

  const inputTokens = estimateTokens(extractInputText(inputValue));
  outputTokens += reasoningTokens;
  return {
    id: generateId("resp_"),
    object: "response",
    created_at: unixTimestamp(),
    status,
    error: null,
    incomplete_details: incompleteDetails,
    model: scenario.baseModel,
    output,
    parallel_tool_calls: true,
    tools: payload.tools || [],
    usage: {
      input_tokens: inputTokens,
      input_tokens_details: { cached_tokens: 0 },
      output_tokens: outputTokens,
      output_tokens_details: { reasoning_tokens: reasoningTokens },
      total_tokens: inputTokens + outputTokens,
    },
  };
}

function emptyItem(item: Json): Json {
  const empty = { ...item, status: "in_progress" };
  if (item.type === "reasoning") empty.summary = [];
  else if (item.type === "function_call") empty.arguments = "";
  else if (item.type === "message") empty.content = [];
  return empty;
}

/** The SSE events the Responses API streams for a finished response. */
function responseEvents(response: Json): string[] {
  const events: Json[] = [];
  const inProgress = { ...response, status: "in_progress", output: [], incomplete_details: null, usage: null };
  events.push({ type: "response.created", response: inProgress });
  events.push({ type: "response.in_progress", response: inProgress });

  for (const [outputIndex, item] of (response.output as Json[]).entries()) {
    const ids = { item_id: item.id, output_index: outputIndex };
    events.push({ type: "response.output_item.added", output_index: outputIndex, item: emptyItem(item) });
    if (item.type === "reasoning") {
      for (const [summaryIndex, summary] of (item.summary as Json[]).entries()) {
        const at = { ...ids, summary_index: summaryIndex };
        events.push({ type: "response.reasoning_summary_part.added", ...at, part: { type: "summary_text", text: "" } });
        for (const delta of chunkText(summary.text)) {
          events.push({ type: "response.reasoning_summary_text.delta", ...at, delta });
        }
        events.push({ type: "response.reasoning_summary_text.done", ...at, text: summary.text });
        events.push({ type: "response.reasoning_summary_part.done", ...at, part: summary });
      }
    } else if (item.type === "function_call") {
      for (const delta of chunkJson(item.arguments)) {
        events.push({ type: "response.function_call_arguments.delta", ...ids, delta });
      }
      events.push({ type: "response.function_call_arguments.done", ...ids, name: item.name, arguments: item.arguments });
    } else if (item.type === "message") {
      for (const [contentIndex, part] of (item.content as Json[]).entries()) {
        const at = { ...ids, content_index: contentIndex };
        const refusal = part.type === "refusal";
        const kind = refusal ? "refusal" : "output_text";
        const text: string = refusal ? part.refusal : part.text;
        const empty = refusal ? { type: "refusal", refusal: "" } : { type: "output_text", text: "", annotations: [] };
        events.push({ type: "response.content_part.added", ...at, part: empty });
        for (const delta of chunkText(text)) {
          events.push({ type: `response.${kind}.delta`, ...at, delta, ...(refusal ? {} : { logprobs: [] }) });
        }
        events.push({ type: `response.${kind}.done`, ...at, ...(refusal ? { refusal: text } : { text, logprobs: [] }) });
        events.push({ type: "response.content_part.done", ...at, part });
      }
    }
    events.push({ type: "response.output_item.done", output_index: outputIndex, item });
  }

  events.push({ type: response.status === "incomplete" ? "response.incomplete" : "response.completed", response });
  return events.map((event, number) => openaiSse({ ...event, sequence_number: number }));
}

function inputItems(input: Json): Json {
  const items: Json[] = [];
  if (Array.isArray(input)) {
    for (const item of input) {
      if (!isObject(item) || !item.role) continue;
      const content = item.content ?? [];
      const normalized =
        typeof content === "string"
          ? [{ type: "input_text", text: content }]
          : Array.isArray(content)
            ? content
            : [{ type: "input_text", text: String(content) }];
      items.push({ type: "message", role: item.role, content: normalized });
    }
  } else if (typeof input === "string" && input) {
    items.push({ type: "message", role: "user", content: [{ type: "input_text", text: input }] });
  }
  return { object: "list", data: items };
}

interface StoredResponse {
  response: Json;
  input: Json;
}

export function createOpenAIServer(): Server {
  const responses = new Map<string, StoredResponse>();
  const stored = (id: string) => responses.get(id) ?? notFound("Response not found");
  const isStored = (value: StoredResponse | Reply): value is StoredResponse => "response" in value;

  const routes: Route[] = [
    ["GET", "/health", () => ({ json: { status: "ok", provider: "openai" } })],
    ["GET", "/v1/models", () => ({ json: { object: "list", data: OPENAI_MODELS } })],
    [
      "GET",
      "/v1/models/:model",
      ({ params }) => {
        const model = OPENAI_MODELS.find((m) => m.id === params.model);
        return model ? { json: model } : notFound(`Model '${params.model}' not found`);
      },
    ],
    [
      "POST",
      "/v1/chat/completions",
      (request) => {
        const payload = validateBody(
          request,
          { model: str, messages: listOf(obj) },
          {
            stream: bool,
            max_tokens: int,
            tools: listOf(obj),
            tool_choice: either(str, obj),
            temperature: num,
            top_p: num,
            n: int,
            stop: either(str, listOf(str)),
            reasoning_effort: str,
          },
        );
        const scenario = finishToolTurn(parseScenario(payload.model), payload.messages);
        const toolCall = pickToolCall(payload.tools, scenario.name, request.text);
        const failure = scenarioError(scenario);
        if (failure) return failure;
        const reasoning = payload.reasoning_effort !== undefined && payload.reasoning_effort !== null;
        const completion = buildChatCompletion(scenario, payload.messages, toolCall, reasoning);
        if (!payload.stream) return { json: completion };
        return { headers: SSE_HEADERS, stream: streamWithDelay(chatCompletionEvents(completion), scenario.name) };
      },
    ],
    [
      "POST",
      "/v1/completions",
      (request) => {
        const payload = validateBody(
          request,
          { model: str, prompt: either(str, listOf(str)) },
          { stream: bool, max_tokens: int, temperature: num },
        );
        const scenario = parseScenario(payload.model);
        const prompt = typeof payload.prompt === "string" ? payload.prompt : payload.prompt.join("\n");
        return scenarioError(scenario) ?? legacyCompletion(scenario, prompt, Boolean(payload.stream));
      },
    ],
    [
      "POST",
      "/v1/embeddings",
      (request) => {
        const payload = requireJsonObject(request);
        const input = payload.input ?? "";
        const inputs: string[] = (Array.isArray(input) ? input : [input]).map(String);
        const tokens = Math.max(1, inputs.reduce((sum, text) => sum + estimateTokens(text), 0));
        return {
          json: {
            object: "list",
            data: inputs.map((text, index) => ({ object: "embedding", index, embedding: deterministicEmbedding(text) })),
            model: payload.model ?? "text-embedding-3-small",
            usage: { prompt_tokens: tokens, total_tokens: tokens },
          },
        };
      },
    ],
    [
      "POST",
      "/v1/moderations",
      (request) => {
        const payload = requireJsonObject(request);
        const input = String(payload.input ?? "").toLowerCase();
        const flagged = ["hurt", "kill", "attack", "hate"].some((word) => input.includes(word));
        return {
          json: {
            id: generateId("modr-"),
            model: payload.model ?? "omni-moderation-latest",
            results: [
              {
                flagged,
                categories: { violence: flagged, "self-harm": false, hate: false, sexual: false, harassment: false },
                category_scores: { violence: flagged ? 0.98 : 0.01, "self-harm": 0.01, hate: 0.0, sexual: 0.0, harassment: 0.0 },
              },
            ],
          },
        };
      },
    ],
    [
      "POST",
      "/v1/images/generations",
      (request) => {
        const payload = requireJsonObject(request);
        return {
          json: {
            created: unixTimestamp(),
            data: [
              {
                b64_json:
                  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
              },
            ],
            model: payload.model ?? "gpt-image-1",
            prompt: String(payload.prompt ?? ""),
          },
        };
      },
    ],
    ["POST", "/v1/audio/speech", () => ({ body: "ID3mock-mp3-audio-bytes", contentType: "audio/mpeg" })],
    [
      "POST",
      "/v1/audio/transcriptions",
      () => ({
        json: {
          text: "Hello, thanks for calling support.",
          usage: { type: "tokens", input_tokens: 124, output_tokens: 12, total_tokens: 136 },
        },
      }),
    ],
    ["POST", "/v1/audio/translations", () => ({ json: { text: "Hello, my name is Wolfgang and I come from Germany." } })],
    [
      "POST",
      "/v1/responses",
      (request) => {
        const payload = requireJsonObject(request);
        let scenario = parseScenario(String(payload.model ?? "gpt-6.3-astra"));
        const failure = scenarioError(scenario);
        if (failure) return failure;
        const input = payload.input ?? "";
        scenario = finishToolTurn(scenario, input);
        let toolItem: Json;
        let outputText = "";
        if (TOOL_SCENARIOS.has(scenario.name)) {
          const toolCall = pickToolCall(payload.tools, scenario.name, request.text);
          toolItem = functionCallItem(...serializeToolCall(scenario, toolCall));
        } else {
          outputText = assistantText(scenario, extractInputText(input));
        }
        const response = buildResponse(scenario, payload, outputText, toolItem);
        responses.set(response.id, { response, input });
        if (!payload.stream) return { json: response };
        return { headers: SSE_HEADERS, stream: streamWithDelay(responseEvents(response), scenario.name) };
      },
    ],
    [
      "GET",
      "/v1/responses/:id",
      ({ params }) => {
        const found = stored(params.id);
        return isStored(found) ? { json: found.response } : found;
      },
    ],
    [
      "GET",
      "/v1/responses/:id/input_items",
      ({ params }) => {
        const found = stored(params.id);
        return isStored(found) ? { json: inputItems(found.input) } : found;
      },
    ],
    [
      "POST",
      "/v1/responses/:id/cancel",
      ({ params }) => {
        const found = stored(params.id);
        if (!isStored(found)) return found;
        const response = { ...found.response, status: "cancelled" };
        responses.set(params.id, { ...found, response });
        return { json: response };
      },
    ],
  ];

  return createApp("openai", routes, {
    invalid: () => error(400, "Invalid request body"),
    http: (status) => error(status, status === 404 ? "Resource not found" : "Request failed"),
  });
}

