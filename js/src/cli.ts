#!/usr/bin/env node
import { parseArgs } from "node:util";
import { ANTHROPIC_DEFAULT_PORT, OPENAI_DEFAULT_PORT, startMockServer } from "./index.js";

const { values } = parseArgs({
  options: {
    "openai-port": { type: "string", default: String(OPENAI_DEFAULT_PORT) },
    "anthropic-port": { type: "string", default: String(ANTHROPIC_DEFAULT_PORT) },
    host: { type: "string", default: "127.0.0.1" },
  },
});

const mock = await startMockServer({
  host: values.host,
  openaiPort: Number(values["openai-port"]),
  anthropicPort: Number(values["anthropic-port"]),
});
console.log(`OpenAI mock API:    ${mock.openaiURL}`);
console.log(`Anthropic mock API: ${mock.anthropicURL}`);

for (const signal of ["SIGINT", "SIGTERM"] as const) {
  process.on(signal, () => {
    console.log("\nStopping mock API servers...");
    void mock.close().then(() => process.exit(0));
  });
}
