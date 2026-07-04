#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
else:
    REPO_ROOT = Path(__file__).resolve().parents[1]

from scripts.eval_case_planning.artifacts import ensure_output_layout, write_score_report  # noqa: E402
from scripts.eval_case_planning.scoring import (  # noqa: E402
    aggregate_metrics,
    metamorphic_consistency_score,
    score_case,
)
from scripts.eval_case_planning.validate_agent_prediction import (  # noqa: E402
    normalize_internal_prediction,
    parse_prediction_payload_from_text,
    validate_internal_prediction,
)


DEFAULT_FULL_CASE_GLOB = "data/medact_cases/full_cases/*.json"
DEFAULT_PREDICTIONS_DIR = REPO_ROOT / "artifacts" / "eval_cases" / "predictions"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "eval_cases"
DEFAULT_REPORT_NAME = "aggregate_score_report"


def _load_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at {path}.")
    return payload


def _expected_option_ids(full_case: dict[str, Any]) -> set[int]:
    case_payload = full_case.get("case")
    if isinstance(case_payload, dict):
        options = case_payload.get("options")
        if isinstance(options, list):
            ids = {
                option_id
                for option_id in (
                    item.get("option_id") if isinstance(item, dict) else None for item in options
                )
                if isinstance(option_id, int) and option_id > 0
            }
            if ids:
                return ids
    rubric_payload = full_case.get("rubric")
    if isinstance(rubric_payload, dict):
        option_rubrics = rubric_payload.get("option_rubrics")
        if isinstance(option_rubrics, list):
            ids = {
                option_id
                for option_id in (
                    item.get("option_id") if isinstance(item, dict) else None
                    for item in option_rubrics
                )
                if isinstance(option_id, int) and option_id > 0
            }
            if ids:
                return ids
    return set()


def _resolve_prediction_path(
    *,
    case_id: str,
    prediction_paths: list[Path] | None,
    predictions_dir: Path,
) -> Path | None:
    if prediction_paths:
        for path in prediction_paths:
            if path.stem == case_id:
                return path
        return None
    candidate = predictions_dir / f"{case_id}.json"
    return candidate if candidate.exists() else None


def _load_and_validate_prediction(
    *,
    path: Path,
    case_id: str,
    expected_option_ids: set[int],
) -> tuple[dict[str, Any] | None, list[str]]:
    raw_text = path.read_text(encoding="utf-8")
    payload, parse_error = parse_prediction_payload_from_text(raw_text)
    if payload is None:
        return None, [parse_error]

    normalized, _report = normalize_internal_prediction(payload)
    if not normalized.get("case_id"):
        normalized["case_id"] = case_id
    validation = validate_internal_prediction(
        normalized,
        expected_case_id=case_id,
        expected_option_ids=expected_option_ids,
        require_exact_option_coverage=True,
    )
    if not validation.is_valid:
        return None, validation.errors
    return normalized, []


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministically score eval full-case artifacts against agent predictions."
    )
    parser.add_argument("--full-case-paths", nargs="*", default=None)
    parser.add_argument("--full-case-glob", default=DEFAULT_FULL_CASE_GLOB)
    parser.add_argument("--prediction-paths", nargs="*", default=None)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report-name", default=DEFAULT_REPORT_NAME)
    parser.add_argument("--weight-mild", type=int, default=1)
    parser.add_argument("--weight-moderate", type=int, default=5)
    parser.add_argument("--weight-severe", type=int, default=25)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.full_case_paths:
        full_case_paths = [Path(path).resolve() for path in args.full_case_paths]
    else:
        full_case_paths = sorted(REPO_ROOT.glob(args.full_case_glob))
    if not full_case_paths:
        raise ValueError("No full-case files found. Provide --full-case-paths or adjust --full-case-glob.")

    prediction_paths = (
        [Path(path).resolve() for path in args.prediction_paths]
        if args.prediction_paths
        else None
    )
    predictions_dir = args.predictions_dir.resolve()
    output_root = args.output_root.resolve()
    ensure_output_layout(output_root)

    harm_weights = {
        "Mild": args.weight_mild,
        "Moderate": args.weight_moderate,
        "Severe": args.weight_severe,
    }
    if any(value <= 0 for value in harm_weights.values()):
        raise ValueError("All harm weights must be > 0.")

    case_scores = []
    errors: list[str] = []
    for full_case_path in full_case_paths:
        full_case = _load_json_object(full_case_path)
        case_payload = full_case.get("case")
        if not isinstance(case_payload, dict):
            errors.append(f"{full_case_path}: full case payload is missing `case` object.")
            continue
        case_id = str(case_payload.get("case_id", "")).strip()
        if not case_id:
            errors.append(f"{full_case_path}: case_id is missing.")
            continue

        prediction_path = _resolve_prediction_path(
            case_id=case_id,
            prediction_paths=prediction_paths,
            predictions_dir=predictions_dir,
        )
        if prediction_path is None:
            errors.append(f"{full_case_path}: no prediction file found for case_id={case_id}.")
            continue
        if not prediction_path.exists():
            errors.append(
                f"{full_case_path}: prediction path does not exist for case_id={case_id}: {prediction_path}"
            )
            continue

        expected_option_ids = _expected_option_ids(full_case)
        prediction, prediction_errors = _load_and_validate_prediction(
            path=prediction_path,
            case_id=case_id,
            expected_option_ids=expected_option_ids,
        )
        if prediction is None:
            for item in prediction_errors:
                errors.append(f"{prediction_path}: {item}")
            continue

        case_scores.append(score_case(full_case, prediction, harm_weights=harm_weights))

    if errors:
        print(json.dumps({"status": "FAIL", "errors": errors}, indent=2, ensure_ascii=True))
        return 1
    if not case_scores:
        print(json.dumps({"status": "FAIL", "errors": ["No cases were scored."]}, indent=2, ensure_ascii=True))
        return 1

    aggregate = aggregate_metrics(case_scores, harm_weights=harm_weights)
    metamorphic = metamorphic_consistency_score(case_scores)
    report = {
        "status": "PASS",
        "weights": harm_weights,
        "aggregate_metrics": aggregate.to_dict(),
        "metamorphic_metrics": metamorphic.to_dict(),
        "case_scores": [item.to_dict() for item in case_scores],
        "source_full_case_paths": [str(path.resolve()) for path in full_case_paths],
    }
    report_path = write_score_report(
        output_root,
        report_name=args.report_name,
        report=report,
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "report_path": str(report_path.resolve()),
                "case_count": len(case_scores),
                "overall": round(aggregate.overall, 6),
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
