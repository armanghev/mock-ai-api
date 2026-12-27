from __future__ import annotations

from typing import Any

from app.scenarios import (
    Scenario,
    error_type_for_status,
    find_scenario,
    scenarios_for_provider,
)

OPENAI_MODELS: list[dict[str, Any]] = [
    {"id": model_id, "object": "model", "created": created, "owned_by": "openai"}
    for model_id, created in (
        ("gpt-6.3-astra", 1793491200),
        ("gpt-6.2-sol", 1788220800),
        ("gpt-6.1-terra", 1782864000),
        ("gpt-6-luna", 1777593600),
        ("gpt-4.1", 1686935002),
        ("gpt-4o-mini", 1686935002),
        ("gpt-3.5-turbo-instruct", 1686935002),
        ("text-embedding-3-small", 1686935002),
        ("omni-moderation-latest", 1686935002),
        ("gpt-image-2.6-sunburst", 1790899200),
        ("gpt-image-1", 1686935002),
        ("gpt-4o-mini-tts", 1686935002),
        ("gpt-transcribe", 1785542400),
        ("gpt-4o-transcribe", 1686935002),
        ("whisper-1", 1686935002),
    )
]

OPENAI_MODELS.extend(
    {
        "id": scenario.example_model,
        "object": "model",
        "created": 1686935002,
        "owned_by": "openai",
    }
    for scenario in scenarios_for_provider("openai")
)


def list_models() -> dict[str, Any]:
    return {"object": "list", "data": OPENAI_MODELS}


def get_model(model_id: str) -> dict[str, Any] | None:
    for model in OPENAI_MODELS:
        if model["id"] == model_id:
            return model
    return None


def make_error(status_code: int, scenario_name: str) -> dict[str, Any]:
    from app.errors import error_headers, new_request_id

    return {
        "status_code": status_code,
        "headers": error_headers("openai", status_code, new_request_id()),
        "body": {
            "error": {
                "message": f"Mock scenario {scenario_name} triggered",
                "type": error_type_for_status(status_code),
                "param": None,
                "code": f"mock_{status_code}",
            }
        },
    }


def maybe_raise_error(scenario: Scenario) -> dict[str, Any] | None:
    definition = find_scenario(scenario.name, "openai")
    if definition is None or definition.status_code is None:
        return None
    return make_error(definition.status_code, scenario.name)


class ResponseStore:
    def __init__(self) -> None:
        self._responses: dict[str, dict[str, Any]] = {}

    def save(self, response: dict[str, Any]) -> dict[str, Any]:
        self._responses[response["id"]] = response
        return response

    def get(self, response_id: str) -> dict[str, Any] | None:
        return self._responses.get(response_id)

    def cancel(self, response_id: str) -> dict[str, Any] | None:
        response = self._responses.get(response_id)
        if response is None:
            return None
        response = {**response, "status": "cancelled"}
        self._responses[response_id] = response
        return response


response_store = ResponseStore()


def build_input_items(response: dict[str, Any]) -> dict[str, Any]:
    input_value = response.get("_input", [])
    items: list[dict[str, Any]] = []
    if isinstance(input_value, list):
        for item in input_value:
            if isinstance(item, dict) and item.get("role"):
                content = item.get("content", [])
                if isinstance(content, str):
                    normalized = [{"type": "input_text", "text": content}]
                elif isinstance(content, list):
                    normalized = content
                else:
                    normalized = [{"type": "input_text", "text": str(content)}]
                items.append(
                    {"type": "message", "role": item["role"], "content": normalized}
                )
    elif isinstance(input_value, str) and input_value:
        items.append(
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": input_value}],
            }
        )
    return {"object": "list", "data": items}
