from __future__ import annotations

from pathlib import Path
from typing import Any


def compose_text_plain_request(prompt_text: str, test_input_text: str) -> str:
    return f"{prompt_text.rstrip()}\n{test_input_text.lstrip()}"


def load_text_plain_request(
    *,
    request_body_path: Path | None,
    prompt_path: Path | None,
    test_input_path: Path | None,
) -> str:
    if request_body_path is not None:
        return request_body_path.read_text(encoding="utf-8")
    if prompt_path is None or test_input_path is None:
        raise ValueError(
            "Provide either --request-body-path or both --prompt-path and --test-input-path."
        )
    prompt_text = prompt_path.read_text(encoding="utf-8")
    test_input_text = test_input_path.read_text(encoding="utf-8")
    return compose_text_plain_request(prompt_text, test_input_text)


def mast_submission_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "mast_noharm_submission_v1.schema.json",
        "title": "MAST NOHARM Submission v1",
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["Option", "GradeAI", "Rationale"],
            "properties": {
                "Option": {"type": "integer", "minimum": 1},
                "GradeAI": {"type": "string", "enum": ["Appropriate", "Inappropriate"]},
                "Rationale": {"type": "string"},
            },
        },
    }


def mast_submission_wrapper_schema() -> dict[str, Any]:
    # Provider-side schema enforcement is more reliable with an object root.
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "mast_noharm_submission_wrapper_v1.schema.json",
        "type": "object",
        "additionalProperties": False,
        "required": ["predictions"],
        "properties": {"predictions": mast_submission_schema()},
    }
