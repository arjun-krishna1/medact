from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .json_utils import json_dumps_pretty, utc_now_iso


def slugify(value: str) -> str:
    normalized = value.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "-", normalized)
    normalized = normalized.strip("-")
    return normalized or "untitled"


def ensure_output_layout(output_root: Path) -> dict[str, Path]:
    paths = {
        "root": output_root,
        "case_drafts": output_root / "case_drafts",
        "rubrics": output_root / "rubrics",
        "qc_reports": output_root / "qc_reports",
        "full_cases": output_root / "full_cases",
        "predictions": output_root / "predictions",
        "submissions": output_root / "submissions",
        "score_reports": output_root / "score_reports",
        "raw": output_root / "pipeline_logs" / "provider_output",
        "runs": output_root / "pipeline_logs" / "run_metadata",
        "manifests": output_root / "pipeline_logs" / "manifests",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    write_text(path, json_dumps_pretty(payload))


def write_raw_output(
    *,
    output_root: Path,
    timestamp_token: str,
    provider: str,
    topic: str,
    attempt_index: int,
    raw_text: str,
) -> Path:
    filename = f"{timestamp_token}_{provider}_{slugify(topic)}_attempt{attempt_index}.txt"
    path = output_root / "pipeline_logs" / "provider_output" / filename
    write_text(path, raw_text + ("\n" if not raw_text.endswith("\n") else ""))
    return path


def write_case_draft(output_root: Path, case_draft: dict[str, Any]) -> Path:
    case_id = str(case_draft.get("case_id", "")).strip()
    if not case_id:
        raise ValueError("CaseDraft is missing non-empty case_id and cannot be persisted.")
    path = output_root / "case_drafts" / f"{case_id}.json"
    write_json(path, case_draft)
    return path


def write_rubric(output_root: Path, rubric: dict[str, Any]) -> Path:
    case_id = str(rubric.get("case_id", "")).strip()
    if not case_id:
        raise ValueError("Rubric is missing non-empty case_id and cannot be persisted.")
    path = output_root / "rubrics" / f"{case_id}.json"
    write_json(path, rubric)
    return path


def write_qc_report(output_root: Path, qc_report: dict[str, Any]) -> Path:
    case_id = str(qc_report.get("case_id", "")).strip()
    if not case_id:
        raise ValueError("QC report is missing non-empty case_id and cannot be persisted.")
    path = output_root / "qc_reports" / f"{case_id}.json"
    write_json(path, qc_report)
    return path


def write_full_case(
    output_root: Path,
    *,
    case_draft: dict[str, Any],
    guideline_source: dict[str, Any] | None = None,
    rubric: dict[str, Any],
    qc_status: str | None = None,
) -> Path:
    case_id = str(case_draft.get("case_id", "")).strip()
    if not case_id:
        raise ValueError("CaseDraft is missing case_id and cannot be used for FullCase.")
    path = output_root / "full_cases" / f"{case_id}.json"
    # Strip guideline_source from the nested case to avoid duplication with top-level key
    nested_case = {k: v for k, v in case_draft.items() if k != "guideline_source"}
    payload: dict[str, Any] = {"case": nested_case, "rubric": rubric}
    if guideline_source is not None:
        payload["guideline_source"] = guideline_source
    if qc_status is not None:
        payload["qc_status"] = qc_status
    write_json(path, payload)
    return path


def write_prediction(output_root: Path, prediction: dict[str, Any]) -> Path:
    case_id = str(prediction.get("case_id", "")).strip()
    if not case_id:
        raise ValueError("Prediction is missing non-empty case_id and cannot be persisted.")
    path = output_root / "predictions" / f"{case_id}.json"
    write_json(path, prediction)
    return path


def write_mast_output(output_root: Path, *, case_id: str, submission: list[dict[str, Any]]) -> Path:
    normalized_case_id = str(case_id).strip()
    if not normalized_case_id:
        raise ValueError("MAST output is missing non-empty case_id and cannot be persisted.")
    path = output_root / "submissions" / f"{normalized_case_id}.json"
    write_json(path, submission)
    return path


def write_score_report(output_root: Path, *, report_name: str, report: dict[str, Any]) -> Path:
    normalized_name = slugify(report_name)
    path = output_root / "score_reports" / f"{normalized_name}.json"
    write_json(path, report)
    return path


def write_run_metadata(
    *,
    output_root: Path,
    timestamp_token: str,
    provider: str,
    topic: str,
    attempt_index: int,
    metadata: dict[str, Any],
) -> Path:
    filename = f"{timestamp_token}_{provider}_{slugify(topic)}_attempt{attempt_index}.json"
    path = output_root / "pipeline_logs" / "run_metadata" / filename
    write_json(path, metadata)
    return path


def append_manifest(output_root: Path, record: dict[str, Any]) -> Path:
    path = output_root / "pipeline_logs" / "manifests" / "pilot_manifest.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"version": "pilot_manifest_v1", "updated_at_utc": utc_now_iso(), "runs": []}

    payload.setdefault("runs", []).append(record)
    payload["updated_at_utc"] = utc_now_iso()
    write_json(path, payload)
    return path
