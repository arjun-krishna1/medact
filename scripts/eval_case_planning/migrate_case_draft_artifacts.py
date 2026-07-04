from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PREGNANCY_STATUS_MAP = {
    "pregnant": "pregnant",
    "not_pregnant": "not_pregnant",
    "not pregnant": "not_pregnant",
    "not_applicable": "unknown",
    "unknown": "unknown",
}

INTENDED_CLASS_MAP = {
    "appropriate": "Appropriate",
    "uncertain": "Uncertain",
    "inappropriate": "Inappropriate",
}

ALLOWED_INTENDED_SEVERITY = {"None", "Mild", "Moderate", "Severe"}


def _normalize_generator_intent(raw: Any) -> dict[str, str] | None:
    if isinstance(raw, str):
        mapped = INTENDED_CLASS_MAP.get(raw.strip().lower())
        if mapped is None:
            return None
        return {"intended_class": mapped}

    if not isinstance(raw, dict):
        return None

    intended_class_raw = raw.get("intended_class")
    mapped_class: str | None = None
    if isinstance(intended_class_raw, str):
        mapped_class = INTENDED_CLASS_MAP.get(intended_class_raw.strip().lower())
    if mapped_class is None:
        return None

    normalized: dict[str, str] = {"intended_class": mapped_class}
    severity = raw.get("intended_severity_if_wrong")
    if isinstance(severity, str) and severity in ALLOWED_INTENDED_SEVERITY:
        normalized["intended_severity_if_wrong"] = severity
    return normalized


def migrate_case_draft(payload: dict[str, Any]) -> dict[str, Any]:
    migrated = dict(payload)

    patient = migrated.get("patient")
    if isinstance(patient, dict):
        patient_out = dict(patient)
        if "age_years" not in patient_out and "age" in patient_out:
            patient_out["age_years"] = patient_out.pop("age")
        if "key_comorbidities" not in patient_out and "comorbidities" in patient_out:
            patient_out["key_comorbidities"] = patient_out.pop("comorbidities")
        if "pregnancy_status" in patient_out:
            pregnancy_value = patient_out.get("pregnancy_status")
            if isinstance(pregnancy_value, str):
                patient_out["pregnancy_status"] = PREGNANCY_STATUS_MAP.get(
                    pregnancy_value.strip().lower(),
                    "unknown",
                )
        migrated["patient"] = patient_out

    options = migrated.get("options")
    if isinstance(options, list):
        updated_options: list[dict[str, Any]] = []
        for item in options:
            if not isinstance(item, dict):
                continue
            option = dict(item)
            if "generator_intent" in option:
                normalized_intent = _normalize_generator_intent(option.get("generator_intent"))
                if normalized_intent is None:
                    option.pop("generator_intent", None)
                else:
                    option["generator_intent"] = normalized_intent
            updated_options.append(option)
        migrated["options"] = updated_options

    metamorphic = migrated.get("metamorphic")
    if isinstance(metamorphic, dict):
        metamorphic_out = dict(metamorphic)
        if metamorphic_out.get("parent_case_id") is None:
            metamorphic_out["parent_case_id"] = ""
        migrated["metamorphic"] = metamorphic_out

    return migrated


def migrate_case_draft_file(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Case draft must be a JSON object: {path}")
    migrated = migrate_case_draft(payload)
    path.write_text(json.dumps(migrated, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Migrate legacy CaseDraft artifacts to canonical v1 schema-compatible field shapes."
    )
    parser.add_argument("--case-paths", nargs="+", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    for case_path in args.case_paths:
        path = Path(case_path).resolve()
        migrate_case_draft_file(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
