import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import { ANTHROPIC_DEFAULT_PORT, createAnthropicServer } from "./anthropic.js";
import { OPENAI_DEFAULT_PORT, createOpenAIServer } from "./openai.js";

export { ANTHROPIC_DEFAULT_PORT, OPENAI_DEFAULT_PORT, createAnthropicServer, createOpenAIServer };
export { SCENARIOS, parseScenario, type Provider, type ScenarioDefinition } from "./scenarios.js";

export interface MockServerOptions {
  host?: string;
  /** 0 (the default) picks a free port. */
  openaiPort?: number;
  /** 0 (the default) picks a free port. */
  anthropicPort?: number;
}

export interface MockServer {
  openaiURL: string;
  anthropicURL: string;
  /** What the OpenAI SDK's baseURL expects (includes /v1). */
  openaiBaseURL: string;
  /** What the Anthropic SDK's baseURL expects (no /v1). */
  anthropicBaseURL: string;
  close(): Promise<void>;
}

function listen(server: Server, port: number, host: string): Promise<number> {
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => {
      server.off("error", reject);
      resolve((server.address() as AddressInfo).port);
    });
  });
}

function close(server: Server): Promise<void> {
  return new Promise((resolve) => {
    if (!server.listening) return resolve();
    server.close(() => resolve());
    server.closeAllConnections();
  });
}

/**
 * Start both mock APIs, on free ports by default.
 *
 *   const mock = await startMockServer();
 *   new OpenAI({ baseURL: mock.openaiBaseURL, apiKey: "mock-key" });
 *   new Anthropic({ baseURL: mock.anthropicBaseURL, apiKey: "mock-key" });
 *   await mock.close();
 */
export async function startMockServer(options: MockServerOptions = {}): Promise<MockServer> {
  const host = options.host ?? "127.0.0.1";
  const openai = createOpenAIServer();
  const anthropic = createAnthropicServer();
  const stop = () => Promise.all([close(openai), close(anthropic)]).then(() => undefined);
  try {
    const openaiPort = await listen(openai, options.openaiPort ?? 0, host);
    const anthropicPort = await listen(anthropic, options.anthropicPort ?? 0, host);
    const openaiURL = `http://${host}:${openaiPort}`;
    const anthropicURL = `http://${host}:${anthropicPort}`;
    return { openaiURL, anthropicURL, openaiBaseURL: `${openaiURL}/v1`, anthropicBaseURL: anthropicURL, close: stop };
  } catch (error) {
    await stop();
    throw error;
  }
}
