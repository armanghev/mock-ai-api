// Port of tests/integration/test_sdk_compat.py, run through startMockServer.
import Anthropic, { RateLimitError as AnthropicRateLimitError, toFile } from "@anthropic-ai/sdk";
import OpenAI, { RateLimitError as OpenAIRateLimitError } from "openai";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { SCENARIOS, startMockServer, type MockServer } from "../src/index.js";

let mock: MockServer;
let openai: OpenAI;
let anthropic: Anthropic;

beforeAll(async () => {
  mock = await startMockServer();
  openai = new OpenAI({ apiKey: "mock-key", baseURL: mock.openaiBaseURL, maxRetries: 0 });
  anthropic = new Anthropic({ apiKey: "mock-key", baseURL: mock.anthropicBaseURL, maxRetries: 0 });
});
afterAll(() => mock.close());

const writeSchema = {
  type: "object" as const,
  properties: { path: { type: "string" }, contents: { type: "string" } },
  required: ["path", "contents"],
};
const hi = [{ role: "user" as const, content: "Hello mock" }];

describe("OpenAI SDK", () => {
  it("creates a chat completion", async () => {
    const completion = await openai.chat.completions.create({ model: "gpt-6.1-terra:mock-text", messages: hi });
    expect(completion.choices[0].message.content).toBe("Hello. It's nice to meet you.");
  });

  it("streams a complete chat sequence", async () => {
    const stream = await openai.chat.completions.create({ model: "gpt-6.1-terra:mock-text", messages: hi, stream: true });
    const chunks = [];
    for await (const chunk of stream) chunks.push(chunk);
    expect(chunks[0].choices[0].delta.role).toBe("assistant");
    expect(chunks.map((c) => c.choices[0]?.delta.content ?? "").join("")).toBe("Hello. It's nice to meet you.");
    expect(chunks.at(-1)?.choices[0].finish_reason).toBe("stop");
  });

  it("returns a tool call for a declared tool", async () => {
    const completion = await openai.chat.completions.create({
      model: "gpt-6.1-terra:mock-tool-call",
      messages: [{ role: "user", content: "Write a file" }],
      tools: [{ type: "function", function: { name: "Write", description: "Write a file", parameters: writeSchema } }],
    });
    const call = completion.choices[0].message.tool_calls![0];
    expect(completion.choices[0].finish_reason).toBe("tool_calls");
    expect(call.id).toMatch(/^call_/);
    expect(call.type === "function" && call.function.name).toBe("Write");
    expect(call.type === "function" && JSON.parse(call.function.arguments)).toEqual({
      path: "tmp/mock-file.txt",
      contents: "mock output",
    });
  });

  it("surfaces a rate limit with retry headers", async () => {
    const error = await openai.chat.completions
      .create({ model: "gpt-6.1-terra:mock-429", messages: hi })
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(OpenAIRateLimitError);
    expect((error as OpenAIRateLimitError).headers.get("retry-after-ms")).toBe("1000");
  });

  it("creates and retrieves a response", async () => {
    const created = await openai.responses.create({ model: "gpt-6.1-terra:mock-text", input: "Hello" });
    const retrieved = await openai.responses.retrieve(created.id);
    expect(retrieved.id).toBe(created.id);
    expect(retrieved.output_text).toBe("Hello. It's nice to meet you.");
  });

  it("streams a Responses tool call, then answers once the output comes back", async () => {
    const tools = [{ type: "function" as const, name: "exec_command", strict: false, parameters: { type: "object", properties: { cmd: { type: "string" } }, required: ["cmd"] } }];
    const stream = await openai.responses.create({ model: "gpt-6.3-astra:mock-tool-call", input: "run it", tools, stream: true });
    let call: { call_id: string; arguments: string } | undefined;
    for await (const event of stream) {
      if (event.type === "response.output_item.done" && event.item.type === "function_call") call = event.item;
    }
    expect(JSON.parse(call!.arguments)).toEqual({ cmd: "date" });
    const done = await openai.responses.create({
      model: "gpt-6.3-astra:mock-tool-call",
      tools,
      input: [{ type: "function_call_output", call_id: call!.call_id, output: "Fri" }],
    });
    expect(done.output_text).toBe("Done. The mock tool call finished.");
  });

  it("creates deterministic embeddings", async () => {
    const one = await openai.embeddings.create({ model: "text-embedding-3-small", input: "Hello mock" });
    const two = await openai.embeddings.create({ model: "text-embedding-3-small", input: "Hello mock" });
    expect(one.data).toHaveLength(1);
    expect(one.data[0].embedding).toHaveLength(1536);
    expect(one.data[0].embedding).toEqual(two.data[0].embedding);
  });
});

describe("Anthropic SDK", () => {
  it("creates a message", async () => {
    const message = await anthropic.messages.create({ model: "claude-sonnet-5-6:mock-text", max_tokens: 128, messages: hi });
    expect(message.content[0].type === "text" && message.content[0].text).toBe("Hello. It's nice to meet you.");
  });

  it("streams events in order", async () => {
    const stream = anthropic.messages.stream({ model: "claude-sonnet-5-6:mock-anthropic-stream", max_tokens: 128, messages: hi });
    const types: string[] = [];
    for await (const event of stream) types.push(event.type);
    expect(types).toEqual(["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]);
    expect(await stream.finalText()).toBe("Hello. It's nice to meet you.");
  });

  it("returns tool use", async () => {
    const message = await anthropic.messages.create({
      model: "claude-sonnet-5-6:mock-tool-use",
      max_tokens: 128,
      messages: [{ role: "user", content: "Write a file" }],
      tools: [{ name: "Write", description: "Write a file", input_schema: writeSchema }],
    });
    expect(message.stop_reason).toBe("tool_use");
    expect(message.content[0].type === "tool_use" && message.content[0].name).toBe("Write");
  });

  it("puts a signed thinking block first", async () => {
    const message = await anthropic.messages.create({ model: "claude-sonnet-5-6:mock-thinking", max_tokens: 128, messages: hi });
    expect(message.content.map((block) => block.type)).toEqual(["thinking", "text"]);
  });

  it("surfaces 429 and 529 errors", async () => {
    const rateLimited = await anthropic.messages
      .create({ model: "claude-sonnet-5-6:mock-429", max_tokens: 128, messages: hi })
      .catch((e: unknown) => e);
    expect(rateLimited).toBeInstanceOf(AnthropicRateLimitError);
    const overloaded = await anthropic.messages
      .create({ model: "claude-sonnet-5-6:mock-529", max_tokens: 128, messages: hi })
      .catch((e: unknown) => e);
    expect(overloaded).toMatchObject({ status: 529 });
  });

  it("counts tokens", async () => {
    const count = await anthropic.messages.countTokens({ model: "claude-sonnet-5-6", messages: hi });
    expect(count.input_tokens).toBeGreaterThan(0);
  });

  it("uploads and downloads a file", async () => {
    const contents = Buffer.from("%PDF-1.4 mock");
    const uploaded = await anthropic.beta.files.upload({ file: await toFile(contents, "document.pdf", { type: "application/pdf" }) });
    const downloaded = Buffer.from(await (await anthropic.beta.files.download(uploaded.id)).arrayBuffer());
    expect(uploaded).toMatchObject({ filename: "document.pdf", mime_type: "application/pdf", size_bytes: contents.length, downloadable: true });
    expect(uploaded.id).toMatch(/^file_/);
    expect(downloaded.equals(contents)).toBe(true);
  });
});

describe("server", () => {
  it("answers bad bodies and unknown paths in each provider's shape", async () => {
    const bad = await fetch(`${mock.openaiBaseURL}/chat/completions`, { method: "POST", body: "{" });
    expect(bad.status).toBe(400);
    expect(await bad.json()).toEqual({ error: { message: "Invalid request body", type: "invalid_request_error" } });
    const missing = await fetch(`${mock.anthropicURL}/v1/nope`);
    expect(missing.status).toBe(404);
    expect(missing.headers.get("request-id")).toMatch(/^req_/);
    expect((await missing.json()).error.type).toBe("not_found_error");
  });

  it("lists every scenario model in each catalog", async () => {
    const openaiIds = (await openai.models.list()).data.map((m) => m.id);
    const anthropicIds = (await anthropic.models.list()).data.map((m) => m.id);
    for (const scenario of SCENARIOS) {
      expect(scenario.provider === "openai" ? openaiIds : anthropicIds).toContain(scenario.exampleModel);
    }
    expect(new Set(SCENARIOS.map((s) => s.exampleModel)).size).toBe(SCENARIOS.length);
  });

  it("frees its ports on close", async () => {
    const other = await startMockServer();
    await other.close();
    await expect(fetch(`${other.openaiURL}/health`)).rejects.toThrow();
  });
});
