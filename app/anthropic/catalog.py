from __future__ import annotations

from typing import Any

from app.common import generate_id, iso_timestamp
from app.scenarios import (
    Scenario,
    error_type_for_status,
    find_scenario,
    scenarios_for_provider,
)

_CURRENT = (
    ("claude-fable-5-2", "Claude Fable 5.2", "fable", "2026-11-18T00:00:00Z"),
    ("claude-opus-5-6", "Claude Opus 5.6", "opus", "2026-10-21T00:00:00Z"),
    ("claude-sonnet-5-6", "Claude Sonnet 5.6", "sonnet", "2026-10-21T00:00:00Z"),
    ("claude-haiku-5-5", "Claude Haiku 5.5", "haiku", "2026-09-09T00:00:00Z"),
)


def _model(model_id: str, display_name: str, line: str, created_at: str) -> dict:
    return {
        "id": model_id,
        "display_name": display_name,
        "created_at": created_at,
        "type": "model",
        "line": line,
        "max_input_tokens": 1_000_000,
        "max_tokens": 128_000,
    }


ANTHROPIC_MODELS: list[dict[str, Any]] = [_model(*model) for model in _CURRENT]
ANTHROPIC_MODELS.extend(
    _model(
        scenario.example_model,
        f"Claude Sonnet 5.6 ({scenario.name})",
        "sonnet",
        "2026-10-21T00:00:00Z",
    )
    for scenario in scenarios_for_provider("anthropic")
)


def list_models() -> dict[str, Any]:
    data = ANTHROPIC_MODELS
    return {
        "data": data,
        "first_id": data[0]["id"] if data else None,
        "has_more": False,
        "last_id": data[-1]["id"] if data else None,
    }


def get_model(model_id: str) -> dict[str, Any] | None:
    for model in ANTHROPIC_MODELS:
        if model["id"] == model_id:
            return model
    return None


def maybe_raise_error(scenario: Scenario) -> dict[str, Any] | None:
    definition = find_scenario(scenario.name, "anthropic")
    if definition is None or definition.status_code is None:
        return None
    from app.errors import error_headers, new_request_id

    request_id = new_request_id()
    return {
        "status_code": definition.status_code,
        "headers": error_headers("anthropic", definition.status_code, request_id),
        "body": {
            "type": "error",
            "error": {
                "type": error_type_for_status(definition.status_code),
                "message": f"Mock scenario {scenario.name} triggered",
            },
            "request_id": request_id,
        },
    }


class BatchStore:
    def __init__(self) -> None:
        self._batches: dict[str, dict[str, Any]] = {}

    def create(self, requests: list[dict[str, Any]]) -> dict[str, Any]:
        batch_id = generate_id("msgbatch_")
        batch = {
            "id": batch_id,
            "type": "message_batch",
            "processing_status": "in_progress",
            "request_counts": {
                "processing": len(requests),
                "succeeded": 0,
                "errored": 0,
                "canceled": 0,
                "expired": 0,
            },
            "created_at": iso_timestamp(),
            "expires_at": iso_timestamp(),
            "results_url": f"/v1/messages/batches/{batch_id}/results",
            "_requests": requests,
        }
        self._batches[batch_id] = batch
        return batch

    def list_all(self) -> list[dict[str, Any]]:
        return list(self._batches.values())

    def get(self, batch_id: str) -> dict[str, Any] | None:
        return self._batches.get(batch_id)

    def cancel(self, batch_id: str) -> dict[str, Any] | None:
        batch = self._batches.get(batch_id)
        if batch is None:
            return None
        batch = {**batch, "processing_status": "canceling"}
        self._batches[batch_id] = batch
        return batch

    def delete(self, batch_id: str) -> bool:
        return self._batches.pop(batch_id, None) is not None

    def results(self, batch_id: str) -> list[dict[str, Any]] | None:
        batch = self._batches.get(batch_id)
        if batch is None:
            return None
        lines: list[dict[str, Any]] = []
        for request_item in batch.get("_requests", []):
            custom_id = request_item.get("custom_id", "job-1")
            params = request_item.get("params", {})
            model = params.get("model", "claude-sonnet-5-6")
            messages = params.get("messages", [])
            from app.common import estimate_tokens, extract_prompt_text

            prompt_text = extract_prompt_text(messages)
            response_text = "A unified model API gateway."
            lines.append(
                {
                    "custom_id": custom_id,
                    "result": {
                        "type": "succeeded",
                        "message": {
                            "id": generate_id("msg_"),
                            "type": "message",
                            "role": "assistant",
                            "model": model.split(":")[0] if ":" in model else model,
                            "content": [{"type": "text", "text": response_text}],
                            "stop_reason": "end_turn",
                            "usage": {
                                "input_tokens": estimate_tokens(prompt_text),
                                "output_tokens": estimate_tokens(response_text),
                            },
                        },
                    },
                }
            )
        ended_batch = {
            **batch,
            "processing_status": "ended",
            "ended_at": iso_timestamp(),
            "request_counts": {
                "processing": 0,
                "succeeded": len(lines),
                "errored": 0,
                "canceled": 0,
                "expired": 0,
            },
        }
        self._batches[batch_id] = ended_batch
        return lines


class FileStore:
    def __init__(self) -> None:
        self._files: dict[str, dict[str, Any]] = {}

    def create(
        self, filename: str, mime_type: str, size_bytes: int, content: bytes
    ) -> dict[str, Any]:
        file_id = generate_id("file_")
        record = {
            "id": file_id,
            "type": "file",
            "filename": filename,
            "mime_type": mime_type,
            "size_bytes": size_bytes,
            "created_at": iso_timestamp(),
            "downloadable": True,
            "_content": content,
        }
        self._files[file_id] = record
        return record

    def list_all(self) -> list[dict[str, Any]]:
        return list(self._files.values())

    def get(self, file_id: str) -> dict[str, Any] | None:
        return self._files.get(file_id)

    def delete(self, file_id: str) -> dict[str, Any] | None:
        record = self._files.pop(file_id, None)
        if record is None:
            return None
        return {"id": file_id, "type": "file_deleted"}


batch_store = BatchStore()
file_store = FileStore()


def public_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if not key.startswith("_")}
