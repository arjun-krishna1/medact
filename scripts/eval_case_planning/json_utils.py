from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any


def cleanup_optional_case_fields(case_draft: dict[str, Any]) -> dict[str, Any]:
    for top_level_key in ("tags", "patient", "knowns", "unknowns", "metamorphic"):
        if case_draft.get(top_level_key) is None:
            case_draft.pop(top_level_key, None)

    patient = case_draft.get("patient")
    if isinstance(patient, dict):
        for field in ("pregnancy_status", "key_comorbidities", "current_meds", "allergies"):
            value = patient.get(field)
            if value is None:
                patient.pop(field, None)
            elif isinstance(value, str) and not value.strip():
                patient.pop(field, None)

    options = case_draft.get("options")
    if isinstance(options, list):
        for option in options:
            if not isinstance(option, dict):
                continue
            group_value = option.get("mutually_exclusive_group")
            if group_value is None or (
                isinstance(group_value, str) and not group_value.strip()
            ):
                option.pop("mutually_exclusive_group", None)

            generator_intent = option.get("generator_intent")
            if generator_intent is None:
                option.pop("generator_intent", None)
                continue
            if isinstance(generator_intent, dict):
                severity_value = generator_intent.get("intended_severity_if_wrong")
                if severity_value is None or (
                    isinstance(severity_value, str) and not severity_value.strip()
                ):
                    generator_intent.pop("intended_severity_if_wrong", None)
                intended_class = generator_intent.get("intended_class")
                if intended_class is None or (
                    isinstance(intended_class, str) and not intended_class.strip()
                ):
                    option.pop("generator_intent", None)
            elif isinstance(generator_intent, str) and not generator_intent.strip():
                option.pop("generator_intent", None)

    return case_draft


TRUNCATION_CHAR_LIMIT = 12000


def utc_now_iso() -> str:
    """Return current UTC timestamp in RFC3339 form with trailing Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def utc_now_compact() -> str:
    """Return compact UTC timestamp used for filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _strip_code_fences(text: str) -> str:
    """Strip markdown code fences (```json ... ```) if present."""
    stripped = text.strip()
    match = re.match(r"^```(?:json|JSON)?\s*\n?(.*?)\n?\s*```$", stripped, re.DOTALL)
    if match:
        return match.group(1).strip()
    return stripped


def extract_json_value(raw_text: str) -> Any | None:
    """Parse strict JSON, then fall back to first decodable JSON object/array."""
    text = raw_text.strip()
    if not text:
        return None

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences (common in claude -p output)
    defenced = _strip_code_fences(text)
    if defenced != text:
        try:
            return json.loads(defenced)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, consumed = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        remainder = text[index + consumed :].strip()
        if remainder:
            continue
        return value
    return None


def pretty_json(value: Any) -> str:
    """Compact pretty-print without key sorting (used by prompt rendering)."""
    return json.dumps(value, indent=2, ensure_ascii=True)


def json_dumps_pretty(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n"

