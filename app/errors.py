from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


RETRYABLE_STATUSES = frozenset({429, 503, 529})
REQUEST_ID_HEADERS = {"openai": "x-request-id", "anthropic": "request-id"}


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:24]}"


def error_headers(
    provider: Literal["openai", "anthropic"], status_code: int, request_id: str
) -> dict[str, str]:
    """Headers the real APIs send with an error, so SDK retry logic can be tested."""
    headers = {REQUEST_ID_HEADERS[provider]: request_id}
    if status_code in RETRYABLE_STATUSES:
        headers["retry-after"] = "1"
        headers["x-should-retry"] = "true"
        if provider == "openai":
            headers["retry-after-ms"] = "1000"
    if status_code != 429:
        return headers
    if provider == "openai":
        headers.update(
            {
                "x-ratelimit-limit-requests": "60",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": "1s",
                "x-ratelimit-limit-tokens": "150000",
                "x-ratelimit-remaining-tokens": "0",
                "x-ratelimit-reset-tokens": "1s",
            }
        )
    else:
        reset = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 1))
        for kind, limit in (("requests", "50"), ("tokens", "2000000")):
            headers[f"anthropic-ratelimit-{kind}-limit"] = limit
            headers[f"anthropic-ratelimit-{kind}-remaining"] = "0"
            headers[f"anthropic-ratelimit-{kind}-reset"] = reset
    return headers


class RequestIdMiddleware:
    """Adds the provider's request-id header to every response that lacks one."""

    def __init__(self, app: Any, provider: Literal["openai", "anthropic"]) -> None:
        self.app = app
        self.header = REQUEST_ID_HEADERS[provider].encode()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_id(message: Any) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                if not any(name.lower() == self.header for name, _ in headers):
                    headers.append((self.header, new_request_id().encode()))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_id)


class InvalidRequestBody(Exception):
    """Raised when an endpoint requiring a JSON object receives another type."""


async def require_json_object(request: Request) -> dict[str, Any]:
    payload = await request.json()
    if not isinstance(payload, dict):
        raise InvalidRequestBody
    return payload


def openai_error(
    status_code: int, message: str, error_type: str = "invalid_request_error"
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type}},
    )


def anthropic_error(
    status_code: int, message: str, error_type: str = "invalid_request_error"
) -> JSONResponse:
    request_id = new_request_id()
    return JSONResponse(
        status_code=status_code,
        content={
            "type": "error",
            "error": {"type": error_type, "message": message},
            "request_id": request_id,
        },
        headers=error_headers("anthropic", status_code, request_id),
    )


async def openai_validation_error(_: Request, __: Exception) -> Response:
    return openai_error(400, "Invalid request body")


async def anthropic_validation_error(_: Request, __: Exception) -> Response:
    return anthropic_error(400, "Invalid request body")


async def openai_http_error(_: Request, exception: Exception) -> Response:
    status_code = exception.status_code if isinstance(exception, HTTPException) else 500
    message = "Resource not found" if status_code == 404 else "Request failed"
    return openai_error(status_code, message)


async def anthropic_http_error(_: Request, exception: Exception) -> Response:
    status_code = exception.status_code if isinstance(exception, HTTPException) else 500
    message = "Resource not found" if status_code == 404 else "Request failed"
    error_type = "not_found_error" if status_code == 404 else "invalid_request_error"
    return anthropic_error(status_code, message, error_type)
