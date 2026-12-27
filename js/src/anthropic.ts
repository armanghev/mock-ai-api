// Port of app/anthropic_app.py, app/anthropic/builders.py and app/anthropic/catalog.py.
import type { Server } from "node:http";
import {
  GREETING,
  THINKING_SUMMARY,
  TOOL_RESULT_REPLY,
  anthropicSse,
  chunkJson,
  chunkText,
  estimateTokens,
  extractPromptText,
  generateId,
  isObject,
  isoTimestamp,
  mockSignature,
  pickToolCall,
  pyDumps,
  sleep,
  streamWithDelay,
  truncateText,
  type Json,
  type ToolCall,
} from "./common.js";
import { SSE_HEADERS, createApp, errorHeaders, newRequestId, requireJsonObject, type Reply, type Request, type Route } from "./http.js";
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

export const ANTHROPIC_DEFAULT_PORT = 8012;

const model = (id: string, display_name: string, line: string, created_at: string) => ({
  id,
  display_name,
  created_at,
  type: "model",
  line,
  max_input_tokens: 1_000_000,
  max_tokens: 128_000,
});

const ANTHROPIC_MODELS = [
  model("claude-fable-5-2", "Claude Fable 5.2", "fable", "2026-11-18T00:00:00Z"),
  model("claude-opus-5-6", "Claude Opus 5.6", "opus", "2026-10-21T00:00:00Z"),
  model("claude-sonnet-5-6", "Claude Sonnet 5.6", "sonnet", "2026-10-21T00:00:00Z"),
  model("claude-haiku-5-5", "Claude Haiku 5.5", "haiku", "2026-09-09T00:00:00Z"),
  ...scenariosForProvider("anthropic").map((scenario) =>
    model(scenario.exampleModel, `Claude Sonnet 5.6 (${scenario.name})`, "sonnet", "2026-10-21T00:00:00Z"),
  ),
];

// Scenario -> stop_reason for scenarios that end a text answer differently.
const TEXT_STOP_REASONS: Record<string, string> = {
  "mock-max-tokens": "max_tokens",
  "mock-context-window": "model_context_window_exceeded",
};

function error(status: number, message: string, type = "invalid_request_error"): Reply {
  const requestId = newRequestId();
  return {
    status,
    headers: errorHeaders("anthropic", status, requestId),
    json: { type: "error", error: { type, message }, request_id: requestId },
  };
}

const notFound = (message: string): Reply => ({
  status: 404,
  json: { type: "error", error: { type: "not_found_error", message } },
});

function scenarioError(scenario: Scenario): Reply | undefined {
  const status = findScenario(scenario.name, "anthropic")?.statusCode;
  if (status === undefined) return undefined;
  return error(status, `Mock scenario ${scenario.name} triggered`, errorTypeForStatus(status));
}

function wantsThinking(scenario: Scenario, thinking: Json): boolean {
  return THINKING_SCENARIOS.has(scenario.name) || (isObject(thinking) && ["enabled", "adaptive"].includes(thinking.type));
}

function assistantText(scenario: Scenario, promptText: string, prefix: string): string {
  if (["mock-text", "mock-anthropic-stream"].includes(scenario.name) || THINKING_SCENARIOS.has(scenario.name)) return GREETING;
  if (scenario.name === TOOL_DONE_SCENARIO) return TOOL_RESULT_REPLY;
  return `${prefix}${promptText || "empty prompt"}`;
}

function buildMessage(
  scenario: Scenario,
  messages: Json[],
  toolCall: ToolCall,
  thinking: Json,
  prefix = "Mock Anthropic response for: ",
): Json {
  const promptText = extractPromptText(messages);
  let content: Json[] = [];
  let stopDetails: Json = null;
  let outputTokens = 0;
  let stopReason: string;

  if (wantsThinking(scenario, thinking)) {
    const omitted = isObject(thinking) && thinking.display === "omitted";
    content.push({ type: "thinking", thinking: omitted ? "" : THINKING_SUMMARY, signature: mockSignature() });
    outputTokens += estimateTokens(THINKING_SUMMARY);
  }

  if (scenario.name === "mock-refusal") {
    // A refusal before any output has empty content (thinking dropped too).
    content = [];
    stopReason = "refusal";
    stopDetails = {
      type: "refusal",
      category: "general_harms",
      explanation: "Mock refusal triggered by the mock-refusal scenario.",
    };
  } else if (scenario.name === "mock-pause-turn") {
    content.push({
      type: "server_tool_use",
      id: generateId("srvtoolu_"),
      name: "web_search",
      input: { query: promptText || "mock search" },
    });
    stopReason = "pause_turn";
    outputTokens += 14;
  } else if (TOOL_SCENARIOS.has(scenario.name)) {
    const [name, input] = toolCall;
    content.push({ type: "tool_use", id: generateId("toolu_"), name, input });
    stopReason = "tool_use";
    outputTokens += 14;
  } else {
    let text = assistantText(scenario, promptText, prefix);
    stopReason = TEXT_STOP_REASONS[scenario.name] ?? "end_turn";
    if (stopReason === "max_tokens") text = truncateText(text);
    content.push({ type: "text", text });
    outputTokens += estimateTokens(text);
  }

  return {
    id: generateId("msg_"),
    type: "message",
    role: "assistant",
    model: scenario.baseModel,
    content,
    stop_reason: stopReason,
    stop_sequence: null,
    stop_details: stopDetails,
    usage: {
      input_tokens: estimateTokens(promptText),
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
      output_tokens: Math.max(1, outputTokens),
      service_tier: "standard",
    },
  };
}

function blockEvents(index: number, block: Json): string[] {
  const delta = (payload: Json) => anthropicSse("content_block_delta", { type: "content_block_delta", index, delta: payload });
  let start: Json;
  let deltas: string[];
  if (block.type === "thinking") {
    start = { type: "thinking", thinking: "", signature: "" };
    const parts = chunkText(block.thinking);
    deltas = (parts.length ? parts : [""]).map((thinking) => delta({ type: "thinking_delta", thinking }));
    deltas.push(delta({ type: "signature_delta", signature: block.signature }));
  } else if (block.type === "text") {
    start = { type: "text", text: "" };
    deltas = chunkText(block.text).map((text) => delta({ type: "text_delta", text }));
  } else {
    // tool_use, server_tool_use: input streams as JSON fragments
    start = { ...block, input: {} };
    deltas = chunkJson(pyDumps(block.input)).map((partial_json) => delta({ type: "input_json_delta", partial_json }));
  }
  return [
    anthropicSse("content_block_start", { type: "content_block_start", index, content_block: start }),
    ...deltas,
    anthropicSse("content_block_stop", { type: "content_block_stop", index }),
  ];
}

/** Turn a finished message into the SSE events the real API streams for it. */
function messageEvents(message: Json): string[] {
  const usage = message.usage;
  return [
    anthropicSse("ping", { type: "ping" }),
    anthropicSse("message_start", {
      type: "message_start",
      message: { ...message, content: [], stop_reason: null, stop_details: null, usage: { ...usage, output_tokens: 0 } },
    }),
    ...(message.content as Json[]).flatMap((block, index) => blockEvents(index, block)),
    anthropicSse("message_delta", {
      type: "message_delta",
      delta: { stop_reason: message.stop_reason, stop_sequence: null, stop_details: message.stop_details },
      usage: { output_tokens: usage.output_tokens },
    }),
    anthropicSse("message_stop", { type: "message_stop" }),
  ];
}

function batchResults(requests: Json[]): Json[] {
  return requests.map((item) => {
    const params = isObject(item) && isObject(item.params) ? item.params : {};
    const modelName = String(params.model ?? "claude-sonnet-5-6");
    const promptText = extractPromptText(Array.isArray(params.messages) ? params.messages : []);
    const responseText = "A unified model API gateway.";
    return {
      custom_id: isObject(item) ? (item.custom_id ?? "job-1") : "job-1",
      result: {
        type: "succeeded",
        message: {
          id: generateId("msg_"),
          type: "message",
          role: "assistant",
          model: modelName.split(":")[0],
          content: [{ type: "text", text: responseText }],
          stop_reason: "end_turn",
          usage: { input_tokens: estimateTokens(promptText), output_tokens: estimateTokens(responseText) },
        },
      },
    };
  });
}

interface UploadedFile {
  filename: string;
  contentType: string;
  content: Buffer;
}

/** Pull the `file` field out of a multipart/form-data body. */
function parseUpload(request: Request): UploadedFile | undefined {
  const boundary = /boundary=(?:"([^"]+)"|([^;]+))/i.exec(request.headers["content-type"] ?? "");
  if (!boundary) return undefined;
  const delimiter = Buffer.from(`--${boundary[1] ?? boundary[2]}`);
  const body = request.body;
  let start = body.indexOf(delimiter);
  while (start !== -1) {
    const next = body.indexOf(delimiter, start + delimiter.length);
    if (next === -1) break;
    const part = body.subarray(start + delimiter.length + 2, next - 2); // skip CRLFs around the part
    const split = part.indexOf("\r\n\r\n");
    if (split !== -1) {
      const head = part.subarray(0, split).toString("utf8");
      if (/name="file"/i.test(head)) {
        return {
          filename: /filename="([^"]*)"/i.exec(head)?.[1] ?? "document.pdf",
          contentType: /content-type:\s*([^\r\n]+)/i.exec(head)?.[1].trim() ?? "application/pdf",
          content: Buffer.from(part.subarray(split + 4)),
        };
      }
    }
    start = next;
  }
  return undefined;
}

const page = (data: Json[]) => ({
  data,
  first_id: data[0]?.id ?? null,
  has_more: false,
  last_id: data.at(-1)?.id ?? null,
});

interface StoredFile {
  record: Json;
  content: Buffer;
}

export function createAnthropicServer(): Server {
  const batches = new Map<string, { batch: Json; requests: Json[] }>();
  const files = new Map<string, StoredFile>();
  const batchNotFound = () => notFound("Batch not found");
  const fileNotFound = () => notFound("File not found");

  const routes: Route[] = [
    ["GET", "/health", () => ({ json: { status: "ok", provider: "anthropic" } })],
    ["GET", "/v1/models", () => ({ json: page(ANTHROPIC_MODELS) })],
    [
      "GET",
      "/v1/models/:id",
      ({ params }) => {
        const found = ANTHROPIC_MODELS.find((m) => m.id === params.id);
        return found ? { json: found } : notFound(`Model '${params.id}' not found`);
      },
    ],
    [
      "POST",
      "/v1/messages",
      (request) => {
        const payload = validateBody(
          request,
          { model: str, messages: listOf(obj) },
          {
            stream: bool,
            max_tokens: int,
            system: either(str, listOf(obj)),
            tools: listOf(obj),
            tool_choice: obj,
            temperature: num,
            top_p: num,
            top_k: int,
            stop_sequences: listOf(str),
            metadata: obj,
            thinking: obj,
          },
        );
        const scenario = finishToolTurn(parseScenario(payload.model), payload.messages);
        const toolCall = pickToolCall(payload.tools, scenario.name, request.text);
        const failure = scenarioError(scenario);
        if (failure) return failure;
        if (!payload.stream) return { json: buildMessage(scenario, payload.messages, toolCall, payload.thinking) };
        if (scenario.name === "mock-stream-error") {
          const events = [anthropicSse("error", { type: "error", error: { type: "api_error", message: "Mock streaming failure" } })];
          return { headers: SSE_HEADERS, stream: streamWithDelay(events, scenario.name) };
        }
        const message = buildMessage(scenario, payload.messages, toolCall, payload.thinking, "Mock Anthropic stream for: ");
        return { headers: SSE_HEADERS, stream: streamWithDelay(messageEvents(message), scenario.name) };
      },
    ],
    [
      "POST",
      "/v1/messages/count_tokens",
      (request) => {
        const messages = requireJsonObject(request).messages;
        return { json: { input_tokens: estimateTokens(extractPromptText(Array.isArray(messages) ? messages : [])) } };
      },
    ],
    [
      "POST",
      "/v1/messages/batches",
      (request) => {
        const raw = requireJsonObject(request).requests;
        const requests = Array.isArray(raw) ? raw : [];
        const id = generateId("msgbatch_");
        const batch = {
          id,
          type: "message_batch",
          processing_status: "in_progress",
          request_counts: { processing: requests.length, succeeded: 0, errored: 0, canceled: 0, expired: 0 },
          created_at: isoTimestamp(),
          expires_at: isoTimestamp(),
          results_url: `/v1/messages/batches/${id}/results`,
        };
        batches.set(id, { batch, requests });
        return { json: batch };
      },
    ],
    ["GET", "/v1/messages/batches", () => ({ json: page([...batches.values()].map(({ batch }) => batch)) })],
    [
      "GET",
      "/v1/messages/batches/:id",
      ({ params }) => {
        const found = batches.get(params.id);
        return found ? { json: found.batch } : batchNotFound();
      },
    ],
    [
      "POST",
      "/v1/messages/batches/:id/cancel",
      ({ params }) => {
        const found = batches.get(params.id);
        if (!found) return batchNotFound();
        const batch = { ...found.batch, processing_status: "canceling" };
        batches.set(params.id, { ...found, batch });
        return { json: batch };
      },
    ],
    ["DELETE", "/v1/messages/batches/:id", ({ params }) => (batches.delete(params.id) ? { status: 204 } : batchNotFound())],
    [
      "GET",
      "/v1/messages/batches/:id/results",
      ({ params }) => {
        const found = batches.get(params.id);
        if (!found) return batchNotFound();
        const lines = batchResults(found.requests);
        const batch = {
          ...found.batch,
          processing_status: "ended",
          ended_at: isoTimestamp(),
          request_counts: { processing: 0, succeeded: lines.length, errored: 0, canceled: 0, expired: 0 },
        };
        batches.set(params.id, { ...found, batch });
        async function* jsonl() {
          for (const [index, line] of lines.entries()) {
            if (index > 0) await sleep(40);
            yield `${JSON.stringify(line)}\n`;
          }
        }
        return { stream: jsonl(), contentType: "application/x-ndjson" };
      },
    ],
    [
      "POST",
      "/v1/files",
      (request) => {
        const upload = parseUpload(request) ?? {
          filename: "document.pdf",
          contentType: "application/pdf",
          content: Buffer.from("%PDF-1.4 mock"),
        };
        const record = {
          id: generateId("file_"),
          type: "file",
          filename: upload.filename,
          mime_type: upload.contentType,
          size_bytes: upload.content.length,
          created_at: isoTimestamp(),
          downloadable: true,
        };
        files.set(record.id, { record, content: upload.content });
        return { json: record };
      },
    ],
    ["GET", "/v1/files", () => ({ json: page([...files.values()].map(({ record }) => record)) })],
    [
      "GET",
      "/v1/files/:id",
      ({ params }) => {
        const found = files.get(params.id);
        return found ? { json: found.record } : fileNotFound();
      },
    ],
    [
      "GET",
      "/v1/files/:id/content",
      ({ params }) => {
        const found = files.get(params.id);
        return found ? { body: found.content, contentType: found.record.mime_type } : fileNotFound();
      },
    ],
    [
      "DELETE",
      "/v1/files/:id",
      ({ params }) => (files.delete(params.id) ? { json: { id: params.id, type: "file_deleted" } } : fileNotFound()),
    ],
  ];

  return createApp("anthropic", routes, {
    invalid: () => error(400, "Invalid request body"),
    http: (status) =>
      status === 404 ? error(404, "Resource not found", "not_found_error") : error(status, "Request failed"),
  });
}
