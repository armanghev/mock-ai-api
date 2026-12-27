# Mock AI API

A local mock API for testing applications that integrate with OpenAI and Anthropic-compatible endpoints. It returns deterministic responses and can simulate streaming, tool calls, API errors, embeddings, moderation, files, batches, and response retrieval without making requests to a real provider.

## Features

- OpenAI-compatible endpoints on port `8011`
- Anthropic-compatible endpoints on port `8012`
- Non-streaming and Server-Sent Events (SSE) streaming responses
- Scenario-based responses selected with a `:mock-*` model suffix
- Tool calls and tool-use streams
- Simulated rate limits and other API errors
- OpenAI models, completions, responses, embeddings, moderation, image, and audio endpoints
- Anthropic messages, token counting, batches, and file endpoints
- In-memory state with no API keys, accounts, or external services required

## Requirements

- Python 3.11+

## Quick start

Install the command-line server from [PyPI](https://pypi.org/project/mock-ai-api/) with
[pipx](https://pipx.pypa.io/):

```bash
pipx install mock-ai-api
mock-ai-api
```

If you prefer a virtual environment, install it with pip instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install mock-ai-api
mock-ai-api
```

### From source

For local development or contributing, clone the repository and install the editable
development dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
mock-ai-api
```

The `requirements.txt` file remains available for environments that prefer it:
`python -m pip install -r requirements.txt` followed by `python server.py`.

The servers start at:

- OpenAI: <http://127.0.0.1:8011>
- Anthropic: <http://127.0.0.1:8012>

Use `--openai-port` or `--anthropic-port` to customize the launch:

```bash
mock-ai-api --openai-port 9001 --anthropic-port 9002
# or: python3 server.py --openai-port 9001 --anthropic-port 9002
```

## Use it in automated tests

The package also starts the mock inside your test process, on free ports, so tests don't
need a separate server. Installing it registers a pytest fixture, `mock_ai`:

```python
from anthropic import Anthropic
from openai import OpenAI


def test_my_agent(mock_ai):
    openai = OpenAI(base_url=mock_ai.openai_base_url, api_key="mock-key")
    anthropic = Anthropic(base_url=mock_ai.anthropic_base_url, api_key="mock-key")
    reply = openai.chat.completions.create(
        model="gpt-6.1-terra:mock-tool-call",
        messages=[{"role": "user", "content": "run a command"}],
    )
    assert reply.choices[0].finish_reason == "tool_calls"
```

The fixture is session-scoped. Outside pytest, or for a server of your own per test, use
the context manager:

```python
from mock_ai_api import MockAIServer

with MockAIServer() as mock:  # openai_port= and anthropic_port= pin the ports
    print(mock.openai_base_url, mock.anthropic_base_url)
```

`openai_base_url` ends in `/v1` and `anthropic_base_url` doesn't, matching what each SDK's
`base_url` expects. Stored responses, batches and files are shared by every server in the
process.

### JavaScript and TypeScript

The same mock is on npm as [`mock-ai-api`](js/README.md), a Node port with no runtime
dependencies, for Vitest, Jest or `node:test`:

```ts
import { startMockServer } from "mock-ai-api";

const mock = await startMockServer();
const openai = new OpenAI({ baseURL: mock.openaiBaseURL, apiKey: "mock-key" });
// ...
await mock.close();
```

It also installs the same `mock-ai-api` command (`npx mock-ai-api`). See [js/README.md](js/README.md).

## Examples

Check both health endpoints:

```bash
curl http://127.0.0.1:8011/health
curl http://127.0.0.1:8012/health
```

Create an OpenAI-compatible chat completion:

```bash
curl http://127.0.0.1:8011/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "gpt-6.1-terra:mock-text",
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

Request a simulated tool call:

```bash
curl http://127.0.0.1:8011/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "gpt-6.1-terra:mock-tool-call",
    "messages": [{"role": "user", "content": "Write a file"}]
  }'
```

Tool scenarios pick a tool from the request's `tools` and fill in arguments that
match its JSON schema, so the call is one the client can actually run. Without
tools, the mock calls a `Write` tool. Once the client sends a tool result back
(`function_call_output`, a `tool` message, or a `tool_result` block), the same
model replies with text, so an agent loop ends after one tool call.

- `mock-tool-call` / `mock-tool-use` run `date` through the agent's shell tool
  (`exec_command`, `shell`, `shell_command`, `Bash`, `bash`).
- `mock-edit` creates `mock-ai-api.txt` in the agent's working directory through
  its file tool (`Write`, `write`, or a Codex `apply_patch`).
- `mock-tool-approval` (Responses) asks Codex to run `date` outside the sandbox.

## Testing coding agents

Point the agent's base URL at the mock and pick a scenario through the model name.

| Agent | API | What needs approval |
| --- | --- | --- |
| Codex | `/v1/responses` | `gpt-6.3-astra:mock-tool-approval` (with `-c approval_policy=on-request`). `gpt-6.3-astra:mock-edit` is blocked in a read-only sandbox. |
| Claude Code | `/v1/messages` | `claude-sonnet-5-6:mock-edit` (`date` counts as read-only) |
| OpenCode | `/v1/chat/completions` | `gpt-6.1-terra:mock-edit` when edits ask for permission |

Codex:

```bash
codex exec \
  -c model_provider=mock \
  -c model_providers.mock.name=mock \
  -c model_providers.mock.base_url=http://127.0.0.1:8011/v1 \
  -c model_providers.mock.wire_api=responses \
  -m gpt-6.3-astra:mock-tool-call "run a command"
```

Claude Code:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8012 ANTHROPIC_API_KEY=mock-key \
  claude -p "edit a file" --model claude-sonnet-5-6:mock-edit
```

OpenCode, with this in the project's `opencode.json`:

```json
{
  "provider": {
    "mock": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8011/v1", "apiKey": "mock-key" },
      "models": { "gpt-6.1-terra:mock-tool-call": {}, "gpt-6.1-terra:mock-edit": {} }
    }
  }
}
```

```bash
opencode run -m mock/gpt-6.1-terra:mock-edit "edit a file"
```

Create an Anthropic-compatible message:

```bash
curl http://127.0.0.1:8012/v1/messages \
  -H 'content-type: application/json' \
  -d '{
    "model": "claude-sonnet-5-6:mock-text",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

Set `"stream": true` in supported requests to receive streaming events.

## Scenarios

Append a scenario name to a model with `:mock-*`. The registry in
`app/scenarios.py` is the source of truth for scenario behavior, documented
examples, and advertised scenario models.

| Scenario | Provider | Endpoint | Response mode | Status | Example model | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `mock-text` | openai | `/v1/chat/completions` | text | — | `gpt-6.1-terra:mock-text` | Returns a fixed greeting. |
| `mock-tool-call` | openai | `/v1/chat/completions` | tool call | — | `gpt-6.1-terra:mock-tool-call` | Returns one function tool call. |
| `mock-tool-stream` | openai | `/v1/chat/completions` | stream | — | `gpt-6.1-terra:mock-tool-stream` | Streams function tool-call deltas. |
| `mock-tool-call` | openai | `/v1/responses` | tool call | — | `gpt-6.3-astra:mock-tool-call` | Streams a function_call for a declared tool, then text after its output. |
| `mock-tool-approval` | openai | `/v1/responses` | tool call | — | `gpt-6.3-astra:mock-tool-approval` | Like mock-tool-call, but asks Codex to run the command unsandboxed. |
| `mock-edit` | openai | `/v1/chat/completions` | tool call | — | `gpt-6.1-terra:mock-edit` | Calls a file-writing tool (Write, write, or apply_patch), then text. |
| `mock-edit` | openai | `/v1/responses` | tool call | — | `gpt-6.3-astra:mock-edit` | Calls a file-writing tool (Write, write, or apply_patch), then text. |
| `mock-bad-tool-json` | openai | `/v1/chat/completions` | tool call | — | `gpt-6.1-terra:mock-bad-tool-json` | Returns a tool call with intentionally malformed JSON arguments. |
| `mock-delay` | openai | `/v1/chat/completions` | delay | — | `gpt-6.1-terra:mock-delay` | Adds deterministic delay between streaming events. |
| `mock-reasoning` | openai | `/v1/responses` | reasoning | — | `gpt-6.3-astra:mock-reasoning` | Returns a reasoning item with a summary before the answer. |
| `mock-max-tokens` | openai | `/v1/chat/completions` | stop reason | — | `gpt-6.1-terra:mock-max-tokens` | Cuts the answer off with finish_reason length. |
| `mock-max-tokens` | openai | `/v1/responses` | stop reason | — | `gpt-6.3-astra:mock-max-tokens` | Returns an incomplete response (reason max_output_tokens). |
| `mock-refusal` | openai | `/v1/chat/completions` | stop reason | — | `gpt-6.1-terra:mock-refusal` | Returns a refusal instead of content. |
| `mock-refusal` | openai | `/v1/responses` | stop reason | — | `gpt-6.3-astra:mock-refusal` | Returns a refusal content part instead of output text. |
| `mock-400` | openai | `/v1/chat/completions` | error | 400 | `gpt-6.1-terra:mock-400` | Returns an invalid-request error. |
| `mock-401` | openai | `/v1/chat/completions` | error | 401 | `gpt-6.1-terra:mock-401` | Returns an authentication error. |
| `mock-429` | openai | `/v1/chat/completions` | error | 429 | `gpt-6.1-terra:mock-429` | Returns a rate-limit error. |
| `mock-500` | openai | `/v1/chat/completions` | error | 500 | `gpt-6.1-terra:mock-500` | Returns an API error. |
| `mock-503` | openai | `/v1/chat/completions` | error | 503 | `gpt-6.1-terra:mock-503` | Returns a service-unavailable error. |
| `mock-text` | anthropic | `/v1/messages` | text | — | `claude-sonnet-5-6:mock-text` | Returns a fixed greeting. |
| `mock-anthropic-stream` | anthropic | `/v1/messages` | stream | — | `claude-sonnet-5-6:mock-anthropic-stream` | Streams text in Anthropic event order. |
| `mock-tool-use` | anthropic | `/v1/messages` | tool call | — | `claude-sonnet-5-6:mock-tool-use` | Returns one tool-use content block. |
| `mock-edit` | anthropic | `/v1/messages` | tool call | — | `claude-sonnet-5-6:mock-edit` | Calls a file-writing tool (Write, write, or apply_patch), then text. |
| `mock-tool-stream` | anthropic | `/v1/messages` | stream | — | `claude-sonnet-5-6:mock-tool-stream` | Streams tool-use JSON deltas. |
| `mock-delay` | anthropic | `/v1/messages` | delay | — | `claude-sonnet-5-6:mock-delay` | Adds deterministic delay between streaming events. |
| `mock-stream-error` | anthropic | `/v1/messages` | error | — | `claude-sonnet-5-6:mock-stream-error` | Emits an API error event after a streaming request starts. |
| `mock-thinking` | anthropic | `/v1/messages` | reasoning | — | `claude-sonnet-5-6:mock-thinking` | Returns a signed thinking block before the answer. |
| `mock-max-tokens` | anthropic | `/v1/messages` | stop reason | — | `claude-sonnet-5-6:mock-max-tokens` | Cuts the answer off with stop_reason max_tokens. |
| `mock-refusal` | anthropic | `/v1/messages` | stop reason | — | `claude-sonnet-5-6:mock-refusal` | Returns stop_reason refusal with stop_details and no content. |
| `mock-context-window` | anthropic | `/v1/messages` | stop reason | — | `claude-sonnet-5-6:mock-context-window` | Ends with stop_reason model_context_window_exceeded. |
| `mock-pause-turn` | anthropic | `/v1/messages` | stop reason | — | `claude-sonnet-5-6:mock-pause-turn` | Ends with stop_reason pause_turn after a server tool call. |
| `mock-400` | anthropic | `/v1/messages` | error | 400 | `claude-sonnet-5-6:mock-400` | Returns an invalid-request error. |
| `mock-401` | anthropic | `/v1/messages` | error | 401 | `claude-sonnet-5-6:mock-401` | Returns an authentication error. |
| `mock-429` | anthropic | `/v1/messages` | error | 429 | `claude-sonnet-5-6:mock-429` | Returns a rate-limit error. |
| `mock-500` | anthropic | `/v1/messages` | error | 500 | `claude-sonnet-5-6:mock-500` | Returns an API error. |
| `mock-503` | anthropic | `/v1/messages` | error | 503 | `claude-sonnet-5-6:mock-503` | Returns a service-unavailable error. |
| `mock-529` | anthropic | `/v1/messages` | error | 529 | `claude-sonnet-5-6:mock-529` | Returns an overloaded error. |

### Thinking, reasoning and stop reasons

- Anthropic: `mock-thinking`, or any request with `thinking: {"type": "enabled" | "adaptive"}`,
  puts a `thinking` block with a signature before the answer. `display: "omitted"` empties its text.
  Streams send `thinking_delta` then `signature_delta`.
- OpenAI Responses: `mock-reasoning`, or any request with `reasoning`, puts a `reasoning` item
  (`rs_…`) first. `include: ["reasoning.encrypted_content"]` fills `encrypted_content`. Streams send
  the `response.reasoning_summary_*` events. Chat Completions counts `reasoning_tokens` when
  `reasoning_effort` is set.
- `mock-max-tokens`, `mock-refusal`, `mock-context-window` and `mock-pause-turn` end a reply the
  other ways the real APIs do: `max_tokens` / `length` / `incomplete`, `refusal` with
  `stop_details`, `model_context_window_exceeded`, and `pause_turn` with an unfinished
  `server_tool_use` block.

### Headers

Every response carries `x-request-id` (OpenAI) or `request-id` (Anthropic). 429, 503 and 529
errors add `retry-after` and `x-should-retry` (OpenAI also adds `retry-after-ms`), and 429s add
the provider's rate-limit headers, so SDK retry handling can be tested.

### Extending scenarios

1. Add the scenario metadata to `SCENARIOS` in `app/scenarios.py`, including its provider, endpoint, response mode, optional error status, and example model.
2. Implement the provider-specific behavior in the relevant builder or streaming path. Make the same change in the TypeScript port under `js/src/` (`scenarios.ts`, `openai.ts` or `anthropic.ts`).
3. The provider model catalog is generated from the registry; do not add a duplicate catalog entry by hand.
4. Add direct API tests, SDK coverage where the endpoint is SDK-supported, and update this table to describe the behavior.

## Development

Run the test suite with:

```bash
python3 -m pytest -q
```

For the TypeScript port:

```bash
cd js && npm ci && npm test
```

The test clients instantiate each application directly, so the servers do not need to be running when tests execute.
The SDK compatibility suite starts isolated local Uvicorn processes and is tested with
`openai==3.76.1` and `anthropic==2.25.0`.
Its process-level fixture relies on POSIX file-descriptor inheritance, so those integration
tests are skipped on non-POSIX platforms.

## Project layout

```text
app/
  openai_app.py       OpenAI-compatible routes
  anthropic_app.py    Anthropic-compatible routes
  openai/             OpenAI response builders and catalog
  anthropic/          Anthropic response builders and catalog
  scenarios.py        Scenario registry and model-suffix parsing
  schemas.py          Request models
mock_ai_api/          In-process test server and pytest fixture
server.py             Starts both mock servers
tests/                API behavior tests
js/                   TypeScript port, published to npm
```

## Limitations

This project is intended for local development and automated tests. It is not a production inference server: responses are mocked, state is process-local and in-memory, authentication is not implemented, and the supported API surface is intentionally incomplete.

## License

This project is licensed under the [MIT License](LICENSE).
