"""Run the mock OpenAI and Anthropic APIs inside a test process."""

from __future__ import annotations

import socket
import threading
import time
from types import TracebackType

import uvicorn

from app.anthropic_app import app as anthropic_app
from app.openai_app import app as openai_app

__all__ = ["MockAIServer"]


class _ThreadedServer:
    def __init__(self, app: object, host: str, port: int) -> None:
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((host, port))
        self.port = int(self.socket.getsockname()[1])
        config = uvicorn.Config(app, log_level="warning", lifespan="off")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.socket]}, daemon=True
        )

    def start(self) -> None:
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("mock-ai-api server failed to start")
            time.sleep(0.01)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)
        self.socket.close()


class MockAIServer:
    """Both mock APIs on background threads, on free ports by default.

    with MockAIServer() as mock:
        OpenAI(base_url=mock.openai_base_url, api_key="mock-key")
        Anthropic(base_url=mock.anthropic_base_url, api_key="mock-key")
    """

    def __init__(
        self, *, host: str = "127.0.0.1", openai_port: int = 0, anthropic_port: int = 0
    ) -> None:
        self.host = host
        self._openai = _ThreadedServer(openai_app, host, openai_port)
        self._anthropic = _ThreadedServer(anthropic_app, host, anthropic_port)

    @property
    def openai_url(self) -> str:
        return f"http://{self.host}:{self._openai.port}"

    @property
    def anthropic_url(self) -> str:
        return f"http://{self.host}:{self._anthropic.port}"

    @property
    def openai_base_url(self) -> str:
        """What the OpenAI SDK's base_url expects (includes /v1)."""
        return f"{self.openai_url}/v1"

    @property
    def anthropic_base_url(self) -> str:
        """What the Anthropic SDK's base_url expects (no /v1)."""
        return self.anthropic_url

    def start(self) -> MockAIServer:
        self._openai.start()
        try:
            self._anthropic.start()
        except Exception:
            self._openai.stop()
            raise
        return self

    def stop(self) -> None:
        self._openai.stop()
        self._anthropic.stop()

    def __enter__(self) -> MockAIServer:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()
