"""pytest fixture, loaded automatically once mock-ai-api is installed."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from mock_ai_api import MockAIServer


@pytest.fixture(scope="session")
def mock_ai() -> Iterator[MockAIServer]:
    """Both mock APIs, started once per test session on free ports."""
    with MockAIServer() as server:
        yield server
