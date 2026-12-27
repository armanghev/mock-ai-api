// A small router over node:http, standing in for Starlette and app/errors.py.
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { randomUUID } from "node:crypto";
import { isoTimestamp, type Json } from "./common.js";
import type { Provider } from "./scenarios.js";


export interface Request {
  params: Record<string, string>;
  headers: IncomingMessage["headers"];
  body: Buffer;
  text: string;
}

export interface Reply {
  status?: number;
  headers?: Record<string, string>;
  json?: Json;
  body?: Buffer | string;
  contentType?: string;
  stream?: AsyncIterable<string>;
}

export type Handler = (request: Request) => Reply | Promise<Reply>;
export type Route = [method: string, path: string, handler: Handler];

/** Thrown for a body that isn't JSON or doesn't match the endpoint's schema. */
export class InvalidRequestBody extends Error {}

const RETRYABLE_STATUSES = new Set([429, 503, 529]);
export const REQUEST_ID_HEADERS: Record<Provider, string> = { openai: "x-request-id", anthropic: "request-id" };
export const newRequestId = () => `req_${randomUUID().replace(/-/g, "").slice(0, 24)}`;

/** Headers the real APIs send with an error, so SDK retry logic can be tested. */
export function errorHeaders(provider: Provider, status: number, requestId: string): Record<string, string> {
  const headers: Record<string, string> = { [REQUEST_ID_HEADERS[provider]]: requestId };
  if (RETRYABLE_STATUSES.has(status)) {
    headers["retry-after"] = "1";
    headers["x-should-retry"] = "true";
    if (provider === "openai") headers["retry-after-ms"] = "1000";
  }
  if (status !== 429) return headers;
  if (provider === "openai") {
    Object.assign(headers, {
      "x-ratelimit-limit-requests": "60",
      "x-ratelimit-remaining-requests": "0",
      "x-ratelimit-reset-requests": "1s",
      "x-ratelimit-limit-tokens": "150000",
      "x-ratelimit-remaining-tokens": "0",
      "x-ratelimit-reset-tokens": "1s",
    });
  } else {
    const reset = isoTimestamp(Date.now() + 1000);
    for (const [kind, limit] of [["requests", "50"], ["tokens", "2000000"]]) {
      headers[`anthropic-ratelimit-${kind}-limit`] = limit;
      headers[`anthropic-ratelimit-${kind}-remaining`] = "0";
      headers[`anthropic-ratelimit-${kind}-reset`] = reset;
    }
  }
  return headers;
}

export function parseJson(request: Request): Json {
  try {
    return JSON.parse(request.text);
  } catch {
    throw new InvalidRequestBody();
  }
}

export function requireJsonObject(request: Request): Record<string, Json> {
  const payload = parseJson(request);
  if (typeof payload !== "object" || payload === null || Array.isArray(payload)) throw new InvalidRequestBody();
  return payload;
}

export const SSE_HEADERS = { "cache-control": "no-cache", "x-accel-buffering": "no" };

export interface ErrorReplies {
  /** Invalid JSON or schema mismatch. */
  invalid: () => Reply;
  /** Unknown path (404), wrong method (405) or a crash (500). */
  http: (status: number) => Reply;
}

function match(pattern: string, path: string): Record<string, string> | undefined {
  const want = pattern.split("/");
  const got = path.split("/");
  if (want.length !== got.length) return undefined;
  const params: Record<string, string> = {};
  for (const [index, part] of want.entries()) {
    if (part.startsWith(":")) {
      if (!got[index]) return undefined;
      params[part.slice(1)] = decodeURIComponent(got[index]);
    } else if (part !== got[index]) return undefined;
  }
  return params;
}

async function readBody(request: IncomingMessage): Promise<Buffer> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks);
}

async function send(response: ServerResponse, reply: Reply, requestIdHeader: string): Promise<void> {
  const headers: Record<string, string> = { ...reply.headers };
  if (!Object.keys(headers).some((name) => name.toLowerCase() === requestIdHeader)) headers[requestIdHeader] = newRequestId();
  let body: Buffer | string | undefined = reply.body;
  if (reply.json !== undefined) {
    body = JSON.stringify(reply.json);
    headers["content-type"] = "application/json";
  } else if (reply.stream) {
    headers["content-type"] = reply.contentType ?? "text/event-stream; charset=utf-8";
  } else if (reply.contentType) {
    headers["content-type"] = reply.contentType;
  }
  response.writeHead(reply.status ?? 200, headers);
  if (!reply.stream) {
    response.end(body);
    return;
  }
  response.flushHeaders();
  for await (const chunk of reply.stream) {
    if (response.destroyed) return;
    response.write(chunk);
  }
  response.end();
}

export function createApp(provider: Provider, routes: Route[], errors: ErrorReplies): Server {
  const requestIdHeader = REQUEST_ID_HEADERS[provider];
  const server = createServer(async (incoming, response) => {
    const path = new URL(incoming.url ?? "/", "http://localhost").pathname;
    const method = incoming.method === "HEAD" ? "GET" : incoming.method;
    let reply: Reply;
    try {
      let params: Record<string, string> | undefined;
      let handler: Handler | undefined;
      let pathMatched = false;
      for (const [routeMethod, pattern, routeHandler] of routes) {
        const found = match(pattern, path);
        if (!found) continue;
        pathMatched = true;
        if (routeMethod === method) {
          params = found;
          handler = routeHandler;
          break;
        }
      }
      if (!handler || !params) {
        reply = errors.http(pathMatched ? 405 : 404);
      } else {
        const body = await readBody(incoming);
        reply = await handler({ params, headers: incoming.headers, body, text: body.toString("utf8") });
      }
    } catch (error) {
      reply = error instanceof InvalidRequestBody ? errors.invalid() : errors.http(500);
    }
    try {
      await send(response, reply, requestIdHeader);
    } catch {
      response.destroy();
    }
  });
  return server;
}
