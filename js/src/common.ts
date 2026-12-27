// Port of app/common.py.
import { createHash, randomUUID } from "node:crypto";

export type Json = any; // eslint-disable-line @typescript-eslint/no-explicit-any
export type ToolCall = [name: string, args: Record<string, Json>];

export const DEFAULT_STREAM_DELAY_MS = 40;
export const SLOW_STREAM_DELAY_MS = 80;
export const SLOW_STREAM_INITIAL_DELAY_MS = 200;

const hex = () => randomUUID().replace(/-/g, "");
export const generateId = (prefix: string) => `${prefix}${hex().slice(0, 24)}`;
export const unixTimestamp = () => Math.floor(Date.now() / 1000);
export const isoTimestamp = (ms = Date.now()) => new Date(ms).toISOString().replace(/\.\d{3}Z$/, "Z");

export const isObject = (value: unknown): value is Record<string, Json> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** Python's json.dumps defaults (", " and ": " separators, ASCII-only), for strings clients see verbatim. */
export function pyDumps(value: Json): string {
  if (Array.isArray(value)) return `[${value.map(pyDumps).join(", ")}]`;
  if (isObject(value)) {
    return `{${Object.entries(value)
      .map(([key, item]) => `${pyDumps(key)}: ${pyDumps(item)}`)
      .join(", ")}}`;
  }
  const json = JSON.stringify(value) ?? "null";
  return json.replace(/[\u0080-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

export function extractPromptText(messages: Json[]): string {
  const parts: string[] = [];
  for (const message of messages) {
    const content = isObject(message) ? message.content : undefined;
    if (typeof content === "string") parts.push(content);
    else if (Array.isArray(content)) {
      for (const item of content) {
        if (isObject(item) && typeof item.text === "string") parts.push(item.text);
      }
    }
  }
  return parts.filter(Boolean).join("\n");
}

export function extractInputText(value: Json): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    const parts: string[] = [];
    for (const item of value) {
      if (typeof item === "string") parts.push(item);
      else if (isObject(item)) {
        if (typeof item.text === "string") parts.push(item.text);
        else if (item.role && item.content) parts.push(extractInputText(item.content));
      }
    }
    return parts.join("\n");
  }
  return value === null || value === undefined ? "" : String(value);
}

const words = (text: string) => text.split(/\s+/).filter(Boolean);

export const estimateTokens = (text: string) => Math.max(1, words(text).length * 2);

export function deterministicEmbedding(text: string, dimensions = 1536): number[] {
  const digest = createHash("sha256").update(text, "utf8").digest();
  const values: number[] = [];
  for (let index = 0; values.length < dimensions; index += 4) {
    const raw = digest.readUInt32BE(index % digest.length);
    values.push(Number(((raw / 0xffffffff) * 2 - 1).toFixed(6)));
  }
  return values;
}

export function chunkText(text: string, chunkSize = 8): string[] {
  const all = words(text);
  if (!all.length) return text ? [text] : [];
  const chunks: string[] = [];
  for (let index = 0; index < all.length; index += chunkSize) {
    let piece = all.slice(index, index + chunkSize).join(" ");
    if (index + chunkSize < all.length) piece += " ";
    chunks.push(piece);
  }
  return chunks;
}

export const chunkJson = (serialized: string) => {
  const chunks: string[] = [];
  for (let index = 0; index < serialized.length; index += 8) chunks.push(serialized.slice(index, index + 8));
  return chunks;
};

export const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export async function* streamWithDelay(events: string[], scenarioName: string): AsyncGenerator<string> {
  let delay = DEFAULT_STREAM_DELAY_MS;
  if (scenarioName === "mock-delay") {
    await sleep(SLOW_STREAM_INITIAL_DELAY_MS);
    delay = SLOW_STREAM_DELAY_MS;
  }
  for (const [index, event] of events.entries()) {
    if (index > 0) await sleep(delay);
    yield event;
  }
}

export const openaiSse = (payload: Json) => `data: ${JSON.stringify(payload)}\n\n`;
export const anthropicSse = (event: string, payload: Json) => `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`;

// `date` is harmless but not on Codex's known-safe list, so it exercises approval prompts.
export const MOCK_COMMAND = "date";
export const MOCK_FILE = "mock-ai-api.txt";
export const MOCK_FILE_CONTENT = "mock output\n";
export const MOCK_PATCH = `*** Begin Patch\n*** Add File: ${MOCK_FILE}\n+mock output\n*** End Patch\n`;
export const MOCK_PATCH_COMMAND = `apply_patch <<'EOF'\n${MOCK_PATCH}EOF`;
export const TOOL_RESULT_REPLY = "Done. The mock tool call finished.";
export const DEFAULT_TOOL_CALL: ToolCall = ["Write", { path: "tmp/mock-file.txt", contents: "mock output" }];

// Codex (exec_command, shell, shell_command), Claude Code (Bash), OpenCode (bash).
const SHELL_TOOL_ARGS: Record<string, Record<string, Json>> = {
  exec_command: { cmd: MOCK_COMMAND },
  shell: { command: ["bash", "-lc", MOCK_COMMAND] },
  shell_command: { command: MOCK_COMMAND },
  Bash: { command: MOCK_COMMAND, description: "Print the date" },
  bash: { command: MOCK_COMMAND, description: "Print the date" },
};
const CWD_PATTERN = /<cwd>([^<]+)<\/cwd>|[Ww]orking directory: ([^\s\\"<]+)/;

/** Ways each agent writes a file: Codex patches via its shell tool. */
function editToolArgs(cwd: string | undefined): Record<string, Record<string, Json>> {
  const path = cwd ? `${cwd.replace(/\/+$/, "")}/${MOCK_FILE}` : MOCK_FILE;
  return {
    Write: { file_path: path, content: MOCK_FILE_CONTENT },
    // OpenCode has named these fields both ways; extra keys are dropped by schema.
    write: { filePath: path, content: MOCK_FILE_CONTENT, path, contents: MOCK_FILE_CONTENT },
    exec_command: { cmd: MOCK_PATCH_COMMAND },
    shell: { command: ["apply_patch", MOCK_PATCH] },
    shell_command: { command: MOCK_PATCH_COMMAND },
  };
}

/** Find the working directory agents put in their prompt (Codex, Claude Code). */
export function findCwd(requestText: string): string | undefined {
  const match = CWD_PATTERN.exec(requestText);
  return match ? (match[1] ?? match[2]).trim() : undefined;
}

/**
 * Choose a tool the client declared and build schema-shaped arguments for it.
 * Accepts OpenAI chat, Responses and Anthropic tool shapes; tools without a JSON schema are skipped.
 */
export function pickToolCall(tools: Json, scenarioName = "mock-tool-call", requestText = ""): ToolCall {
  const declared = new Map<string, Record<string, Json>>();
  for (const tool of Array.isArray(tools) ? tools : []) {
    if (!isObject(tool)) continue;
    const spec = isObject(tool.function) ? tool.function : tool;
    const schema = "parameters" in spec ? spec.parameters : spec.input_schema;
    if (typeof spec.name === "string" && isObject(schema) && !declared.has(spec.name)) declared.set(spec.name, schema);
  }

  const preferred = scenarioName === "mock-edit" ? editToolArgs(findCwd(requestText)) : SHELL_TOOL_ARGS;
  for (const [name, preset] of Object.entries(preferred)) {
    const schema = declared.get(name);
    if (!schema) continue;
    const properties: Record<string, Json> = (isObject(schema.properties) && schema.properties) || {};
    const known = Object.keys(properties).length > 0;
    // Fill any other required fields, keep only fields the schema knows.
    const args: Record<string, Json> = { ...sampleObject(schema) };
    for (const [key, value] of Object.entries(preset)) {
      if (!known || key in properties) args[key] = fit(value, properties[key]);
    }
    if (scenarioName === "mock-tool-approval" && "sandbox_permissions" in properties) {
      args.sandbox_permissions = "require_escalated";
      args.justification = "Mock approval request: allow running `date`?";
    }
    return [name, args];
  }
  const first = declared.entries().next();
  if (!first.done) return [first.value[0], sampleObject(first.value[1])];
  return [DEFAULT_TOOL_CALL[0], { ...DEFAULT_TOOL_CALL[1] }];
}

const SHELL_SAFE = /^[\w@%+=:,./-]+$/;
const shellQuote = (part: string) =>
  !part ? "''" : SHELL_SAFE.test(part) ? part : `'${part.replace(/'/g, `'"'"'`)}'`;

/** Join argv into one string when a same-named tool takes a string (OpenCode shell). */
function fit(value: Json, schema: Json): Json {
  if (Array.isArray(value) && isObject(schema) && schema.type === "string") return value.map(String).map(shellQuote).join(" ");
  return value;
}

function sampleObject(schema: Record<string, Json>): Record<string, Json> {
  const properties: Record<string, Json> = (isObject(schema.properties) && schema.properties) || {};
  const required: Json[] = Array.isArray(schema.required) && schema.required.length ? schema.required : Object.keys(properties).slice(0, 1);
  const known = DEFAULT_TOOL_CALL[1];
  const result: Record<string, Json> = {};
  for (const key of required) {
    if (typeof key !== "string") continue;
    result[key] = key in known ? known[key] : sampleValue(isObject(properties[key]) ? properties[key] : {});
  }
  return result;
}

function sampleValue(schema: Record<string, Json>): Json {
  if (Array.isArray(schema.enum) && schema.enum.length) return schema.enum[0];
  let kind = schema.type;
  if (Array.isArray(kind)) kind = kind.find((k) => k !== "null") ?? "string";
  if (kind === "integer" || kind === "number") return 1;
  if (kind === "boolean") return true;
  if (kind === "array") return [sampleValue(isObject(schema.items) ? schema.items : {})];
  if (kind === "object") return sampleObject(schema);
  return "mock";
}

/** True when the last message or input item hands a tool result back to the model. */
export function endsWithToolOutput(history: Json): boolean {
  if (!Array.isArray(history) || !history.length || !isObject(history.at(-1))) return false;
  const last = history.at(-1);
  if (last.role === "tool" || String(last.type ?? "").endsWith("_call_output")) return true;
  return Array.isArray(last.content) && last.content.some((block: Json) => isObject(block) && block.type === "tool_result");
}

export const THINKING_SUMMARY = "The user asked something simple, so a short, direct answer fits.";
export const REFUSAL_TEXT = "I can't help with that request.";
export const GREETING = "Hello. It's nice to meet you.";

/** Opaque stand-in for an encrypted thinking signature or reasoning payload. */
export const mockSignature = () => `EqMBCkgIAhABGAIiQ${hex()}${hex()}`;

/** Cut text mid-answer, the way a max-token stop does. */
export function truncateText(text: string): string {
  const all = words(text);
  return all.slice(0, Math.max(1, Math.floor(all.length / 2))).join(" ");
}
