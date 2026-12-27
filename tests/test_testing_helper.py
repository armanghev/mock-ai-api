from __future__ import annotations

import httpx

from mock_ai_api import MockAIServer


def test_mock_ai_fixture_serves_both_apis(mock_ai: MockAIServer) -> None:
    chat = httpx.post(
        f"{mock_ai.openai_base_url}/chat/completions",
        json={
            "model": "gpt-6.1-terra:mock-text",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    message = httpx.post(
        f"{mock_ai.anthropic_base_url}/v1/messages",
        json={
            "model": "claude-sonnet-5-6:mock-text",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert chat.json()["choices"][0]["message"]["content"].startswith("Hello")
    assert message.json()["content"][0]["text"].startswith("Hello")


def test_context_manager_frees_its_ports() -> None:
    with MockAIServer() as server:
        url = f"{server.openai_url}/health"
        assert httpx.get(url).json() == {"status": "ok", "provider": "openai"}
    try:
        httpx.get(url, timeout=0.5)
    except httpx.ConnectError:
        pass
    else:
        raise AssertionError("server still answering after stop()")
