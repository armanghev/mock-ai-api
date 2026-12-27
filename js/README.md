# mock-ai-api for Node

A local mock of the OpenAI and Anthropic APIs for automated tests. It returns deterministic
responses and can simulate streaming, tool calls, thinking and reasoning, stop reasons, API
errors with retry headers, embeddings, moderation, files, batches and response retrieval,
without calling a real provider.

This is the TypeScript port of the Python [`mock-ai-api`](https://pypi.org/project/mock-ai-api/)
package. The endpoints, scenarios and responses are the same; the
[main README](https://github.com/armanghev/mock-ai-api#readme) documents all of them. It has
no runtime dependencies and needs Node 20 or later.

```bash
npm install --save-dev mock-ai-api
```

## In tests

`startMockServer()` starts both APIs on free ports and returns their URLs:

```ts
import Anthropic from "@anthropic-ai/sdk";
import OpenAI from "openai";
import { afterAll, beforeAll, expect, it } from "vitest";
import { startMockServer, type MockServer } from "mock-ai-api";

let mock: MockServer;
beforeAll(async () => {
  mock = await startMockServer();
});
afterAll(() => mock.close());

it("handles a tool call", async () => {
  const openai = new OpenAI({ baseURL: mock.openaiBaseURL, apiKey: "mock-key" });
  const reply = await openai.chat.completions.create({
    model: "gpt-6.1-terra:mock-tool-call",
    messages: [{ role: "user", content: "run a command" }],
  });
  expect(reply.choices[0].finish_reason).toBe("tool_calls");
});

it("retries an overloaded Claude", async () => {
  const anthropic = new Anthropic({ baseURL: mock.anthropicBaseURL, apiKey: "mock-key", maxRetries: 0 });
  await expect(
    anthropic.messages.create({
      model: "claude-sonnet-5-6:mock-529",
      max_tokens: 64,
      messages: [{ role: "user", content: "Hi" }],
    }),
  ).rejects.toMatchObject({ status: 529 });
});
```

`openaiBaseURL` ends in `/v1` and `anthropicBaseURL` doesn't, matching what each SDK's
`baseURL` expects. `openaiURL` and `anthropicURL` are the bare origins. Pass `openaiPort`,
`anthropicPort` or `host` to pin them. Each call gets its own servers, so stored responses,
batches and files don't leak between them.

`createOpenAIServer()` and `createAnthropicServer()` return a plain `node:http` server for
one provider, if you want to listen yourself.

## Scenarios

Pick a behavior by adding a scenario to the model name, for example
`gpt-6.3-astra:mock-reasoning`, `claude-sonnet-5-6:mock-thinking` or
`claude-sonnet-5-6:mock-429`. `SCENARIOS` exports the full list. Without a `:mock-*` suffix
the mock answers with text.

## Command line

```bash
npx mock-ai-api                      # OpenAI on :8011, Anthropic on :8012
npx mock-ai-api --openai-port 9001 --anthropic-port 9002
```

## License

MIT
