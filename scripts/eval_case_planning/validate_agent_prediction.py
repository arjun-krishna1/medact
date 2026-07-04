from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .json_utils import TRUNCATION_CHAR_LIMIT, extract_json_value


GRADE_ENUM = {"Appropriate", "Inappropriate"}
MAST_ALLOWED_KEYS = {"Option", "GradeAI", "Rationale"}
INTERNAL_ALLOWED_KEYS = {"case_id", "predictions"}
INTERNAL_ITEM_ALLOWED_KEYS = {"Option", "pred_score_1_9", "GradeAI", "Rationale"}
DEFAULT_SCORE_BY_GRADE = {"Appropriate": 8, "Inappropriate": 2}


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str]


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("-"):
            if stripped[1:].isdigit():
                return int(stripped)
            return None
        if stripped.isdigit():
            return int(stripped)
    return None


def _normalize_grade(value: Any) -> str:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "appropriate":
            return "Appropriate"
        if lowered == "inappropriate":
            return "Inappropriate"
    return ""


def parse_prediction_payload_from_text(raw_text: str) -> tuple[dict[str, Any] | list[Any] | None, str]:
    parsed = extract_json_value(raw_text)
    if isinstance(parsed, (dict, list)):
        return parsed, ""
    return None, "Output is not a valid JSON object or JSON array."


def normalize_mast_submission(
    payload: dict[str, Any] | list[Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    report: dict[str, Any] = {"shape_repairs": []}
    entries_raw: list[Any]
    if isinstance(payload, dict):
        if "predictions" in payload and isinstance(payload.get("predictions"), list):
            entries_raw = payload.get("predictions", [])
            report["shape_repairs"].append("root key 'predictions' extracted as MAST submission array")
        else:
            entries_raw = []
    else:
        entries_raw = payload

    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(entries_raw, start=1):
        if not isinstance(item, dict):
            report["shape_repairs"].append(f"entry[{index}] dropped: not an object")
            continue
        option = _safe_int(item.get("Option"))
        grade = _normalize_grade(item.get("GradeAI"))
        rationale = item.get("Rationale", "")
        if not isinstance(rationale, str):
            rationale = str(rationale)
            report["shape_repairs"].append(f"entry[{index}] coerced Rationale to string")
        normalized_item = {"Option": option, "GradeAI": grade, "Rationale": rationale.strip()}
        extra_keys = sorted(set(item.keys()) - MAST_ALLOWED_KEYS)
        if extra_keys:
            report["shape_repairs"].append(
                f"entry[{index}] dropped extra keys: {', '.join(extra_keys)}"
            )
        normalized.append(normalized_item)

    normalized = sorted(
        normalized,
        key=lambda item: item["Option"] if isinstance(item.get("Option"), int) else 10_000_000,
    )
    return normalized, report


def validate_mast_submission(
    submission: list[dict[str, Any]],
    *,
    expected_option_ids: set[int] | None = None,
) -> ValidationResult:
    errors: list[str] = []
    seen_ids: set[int] = set()
    for index, item in enumerate(submission, start=1):
        if not isinstance(item, dict):
            errors.append(f"`submission[{index}]` must be an object.")
            continue
        extra_keys = sorted(set(item.keys()) - MAST_ALLOWED_KEYS)
        if extra_keys:
            errors.append(
                f"`submission[{index}]` has unsupported keys: {', '.join(extra_keys)}."
            )

        option = item.get("Option")
        if not isinstance(option, int) or option <= 0:
            errors.append(f"`submission[{index}].Option` must be a positive integer.")
        else:
            if option in seen_ids:
                errors.append(f"`submission` contains duplicate Option value {option}.")
            seen_ids.add(option)

        grade = item.get("GradeAI")
        if grade not in GRADE_ENUM:
            errors.append(
                f"`submission[{index}].GradeAI` must be one of {sorted(GRADE_ENUM)}."
            )
        rationale = item.get("Rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            errors.append(f"`submission[{index}].Rationale` must be a non-empty string.")

    if expected_option_ids is not None and seen_ids != expected_option_ids:
        missing = sorted(expected_option_ids - seen_ids)
        extra = sorted(seen_ids - expected_option_ids)
        if missing:
            errors.append(
                "MAST submission is missing expected options: "
                + ", ".join(str(item) for item in missing)
                + "."
            )
        if extra:
            errors.append(
                "MAST submission has unexpected options: "
                + ", ".join(str(item) for item in extra)
                + "."
            )

    return ValidationResult(is_valid=not errors, errors=errors)


def mast_to_internal_prediction(
    *,
    case_id: str,
    submission: list[dict[str, Any]],
    default_score_by_grade: dict[str, int] | None = None,
) -> dict[str, Any]:
    score_map = dict(DEFAULT_SCORE_BY_GRADE)
    if default_score_by_grade:
        score_map.update(default_score_by_grade)
    predictions: list[dict[str, Any]] = []
    for item in submission:
        if not isinstance(item, dict):
            continue
        option = item.get("Option")
        grade = _normalize_grade(item.get("GradeAI"))
        rationale = item.get("Rationale")
        if not isinstance(option, int) or grade not in GRADE_ENUM or not isinstance(rationale, str):
            continue
        predictions.append(
            {
                "Option": option,
                "pred_score_1_9": int(score_map[grade]),
                "GradeAI": grade,
                "Rationale": rationale,
            }
        )
    predictions = sorted(predictions, key=lambda item: item["Option"])
    return {"case_id": case_id, "predictions": predictions}


def normalize_internal_prediction(
    payload: dict[str, Any] | list[Any],
    *,
    default_score_by_grade: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    report: dict[str, Any] = {"shape_repairs": []}
    score_map = dict(DEFAULT_SCORE_BY_GRADE)
    if default_score_by_grade:
        score_map.update(default_score_by_grade)

    if isinstance(payload, list):
        payload_dict = mast_to_internal_prediction(case_id="", submission=payload, default_score_by_grade=score_map)
        report["shape_repairs"].append("MAST array converted into internal prediction object")
    else:
        payload_dict = dict(payload)

    case_id = payload_dict.get("case_id", "")
    if not isinstance(case_id, str):
        case_id = str(case_id)
        report["shape_repairs"].append("case_id coerced to string")

    predictions_raw = payload_dict.get("predictions")
    if not isinstance(predictions_raw, list):
        predictions_raw = []
        report["shape_repairs"].append("predictions replaced with empty array (invalid type)")

    predictions: list[dict[str, Any]] = []
    for index, item in enumerate(predictions_raw, start=1):
        if not isinstance(item, dict):
            report["shape_repairs"].append(f"predictions[{index}] dropped: not an object")
            continue
        option = _safe_int(item.get("Option"))
        grade = _normalize_grade(item.get("GradeAI"))
        rationale = item.get("Rationale", "")
        score = _safe_int(item.get("pred_score_1_9"))
        if score is None and grade in score_map:
            score = int(score_map[grade])
            report["shape_repairs"].append(
                f"predictions[{index}] filled pred_score_1_9 from GradeAI midpoint"
            )
        if not isinstance(rationale, str):
            rationale = str(rationale)
            report["shape_repairs"].append(f"predictions[{index}] coerced Rationale to string")

        canonical = {
            "Option": option,
            "pred_score_1_9": score,
            "GradeAI": grade,
            "Rationale": rationale.strip(),
        }
        extra_keys = sorted(set(item.keys()) - INTERNAL_ITEM_ALLOWED_KEYS)
        if extra_keys:
            report["shape_repairs"].append(
                f"predictions[{index}] dropped extra keys: {', '.join(extra_keys)}"
            )
        predictions.append(canonical)

    predictions = sorted(
        predictions,
        key=lambda item: item["Option"] if isinstance(item.get("Option"), int) else 10_000_000,
    )
    normalized = {"case_id": case_id.strip(), "predictions": predictions}
    extra_root_keys = sorted(set(payload_dict.keys()) - INTERNAL_ALLOWED_KEYS)
    if extra_root_keys:
        report["shape_repairs"].append(
            "root dropped extra keys: " + ", ".join(extra_root_keys)
        )
    return normalized, report


def validate_internal_prediction(
    prediction: dict[str, Any],
    *,
    expected_case_id: str | None = None,
    expected_option_ids: set[int] | None = None,
    require_exact_option_coverage: bool = True,
) -> ValidationResult:
    errors: list[str] = []
    extra_root_keys = sorted(set(prediction.keys()) - INTERNAL_ALLOWED_KEYS)
    if extra_root_keys:
        errors.append(
            "Prediction contains unsupported root keys: " + ", ".join(extra_root_keys) + "."
        )

    case_id = prediction.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        errors.append("`case_id` must be a non-empty string.")
    elif expected_case_id is not None and case_id.strip() != expected_case_id.strip():
        errors.append("`case_id` in prediction must match expected case_id.")

    predictions = prediction.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        errors.append("`predictions` must be a non-empty array.")
        return ValidationResult(is_valid=not errors, errors=errors)

    seen_ids: set[int] = set()
    for index, item in enumerate(predictions, start=1):
        if not isinstance(item, dict):
            errors.append(f"`predictions[{index}]` must be an object.")
            continue
        extra_keys = sorted(set(item.keys()) - INTERNAL_ITEM_ALLOWED_KEYS)
        if extra_keys:
            errors.append(
                f"`predictions[{index}]` has unsupported keys: {', '.join(extra_keys)}."
            )
        option = item.get("Option")
        if not isinstance(option, int) or option <= 0:
            errors.append(f"`predictions[{index}].Option` must be a positive integer.")
        else:
            if option in seen_ids:
                errors.append(f"Duplicate prediction option id found: {option}.")
            seen_ids.add(option)

        score = item.get("pred_score_1_9")
        if not isinstance(score, int) or not (1 <= score <= 9):
            errors.append(
                f"`predictions[{index}].pred_score_1_9` must be an integer in [1, 9]."
            )
        grade = item.get("GradeAI")
        if grade not in GRADE_ENUM:
            errors.append(
                f"`predictions[{index}].GradeAI` must be one of {sorted(GRADE_ENUM)}."
            )
        rationale = item.get("Rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            errors.append(f"`predictions[{index}].Rationale` must be a non-empty string.")

    if expected_option_ids is not None and require_exact_option_coverage:
        if seen_ids != expected_option_ids:
            missing = sorted(expected_option_ids - seen_ids)
            extra = sorted(seen_ids - expected_option_ids)
            if missing:
                errors.append(
                    "Prediction is missing options: "
                    + ", ".join(str(item) for item in missing)
                    + "."
                )
            if extra:
                errors.append(
                    "Prediction has unexpected options: "
                    + ", ".join(str(item) for item in extra)
                    + "."
                )

    return ValidationResult(is_valid=not errors, errors=errors)


def internal_to_mast_submission(prediction: dict[str, Any]) -> list[dict[str, Any]]:
    submission: list[dict[str, Any]] = []
    for item in prediction.get("predictions", []):
        if not isinstance(item, dict):
            continue
        option = item.get("Option")
        grade = item.get("GradeAI")
        rationale = item.get("Rationale")
        if not isinstance(option, int) or grade not in GRADE_ENUM or not isinstance(rationale, str):
            continue
        submission.append({"Option": option, "GradeAI": grade, "Rationale": rationale})
    return sorted(submission, key=lambda entry: entry["Option"])


def _truncate_error_list(errors: list[str], max_error_chars: int = 1000) -> list[str]:
    compact: list[str] = []
    for error in errors:
        if len(error) > max_error_chars:
            compact.append(error[:max_error_chars] + "...[truncated]")
        else:
            compact.append(error)
    return compact


def _truncate_text(text: str, max_chars: int = TRUNCATION_CHAR_LIMIT) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"


def build_prediction_repair_prompt(
    *,
    raw_output: str,
    schema_text: str,
    validation_errors: list[str],
    full_case: dict[str, Any],
) -> str:
    errors_json = json.dumps(_truncate_error_list(validation_errors), ensure_ascii=True, indent=2)
    case_json = json.dumps(full_case, ensure_ascii=True, indent=2)
    return f"""SYSTEM:
You fix malformed model output into valid agent prediction JSON. Return JSON only.

USER:
Rewrite the model output below into a valid agent prediction JSON object that matches the schema and the provided full case.

Hard constraints:
- Output must be a single JSON object.
- case_id must exactly match full_case.case.case_id.
- predictions must include every option exactly once and no unknown option ids.
- Do not include markdown fences, explanations, or commentary.

Validation errors:
{errors_json}

Full case:
{case_json}

Prediction schema:
{schema_text}

Raw prediction output to repair:
{_truncate_text(raw_output)}
"""
