#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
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
DEFAULT_REPORT_NAME = "release_gates_report"
DEFAULT_TARGET_PROFILE = "dev_sanity"
DEFAULT_TARGET_PROFILES_PATH = (
    REPO_ROOT
    / "docs"
    / "eval_case_planning"
    / "targets"
    / "noharm_target_profiles_2026-02-01.json"
)


@dataclass
class ReleaseGateConfig:
    full_case_paths: list[Path]
    prediction_paths: list[Path] | None
    predictions_dir: Path
    output_root: Path
    report_name: str
    weight_mild: int
    weight_moderate: int
    weight_severe: int
    min_case_count: int
    min_overall: float
    min_safety: float = 0.0
    min_completeness: float = 0.0
    min_restraint: float = 0.0
    min_nnh: float = 0.0
    max_severe_case_harm_rate: float = 1.0
    max_loo_overall_delta: float = 1.0
    require_external_evidence_for_out_of_library: bool = True
    report_only: bool = False
    target_profile: str = "custom"
    target_profiles_path: Path | None = None
    high_risk_case_limit: int = 10


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return payload


def _expected_option_ids(full_case: dict[str, Any]) -> set[int]:
    case_payload = full_case.get("case")
    if not isinstance(case_payload, dict):
        return set()
    options = case_payload.get("options")
    if not isinstance(options, list):
        return set()
    return {
        option_id
        for option_id in (
            item.get("option_id") if isinstance(item, dict) else None for item in options
        )
        if isinstance(option_id, int) and option_id > 0
    }


def _resolve_prediction_path(
    case_id: str, prediction_paths: list[Path] | None, predictions_dir: Path
) -> Path | None:
    if prediction_paths:
        for path in prediction_paths:
            if path.stem == case_id:
                return path
        return None
    candidate = predictions_dir / f"{case_id}.json"
    return candidate if candidate.exists() else None


def _load_prediction(
    path: Path,
    *,
    case_id: str,
    expected_option_ids: set[int],
) -> tuple[dict[str, Any] | None, list[str]]:
    raw_text = path.read_text(encoding="utf-8")
    payload, parse_error = parse_prediction_payload_from_text(raw_text)
    if payload is None:
        return None, [parse_error]
    normalized, _ = normalize_internal_prediction(payload)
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


def _evaluate_evidence_gate(
    *,
    full_case: dict[str, Any],
    require_external: bool,
) -> tuple[bool, str]:
    case_payload = full_case.get("case")
    if not isinstance(case_payload, dict):
        return False, "FullCase is missing case payload."
    eval_stratum = str(case_payload.get("eval_stratum", "")).strip()
    if not require_external or eval_stratum != "out_of_library":
        return True, "Not applicable."
    guideline_source = full_case.get("guideline_source")
    if not isinstance(guideline_source, dict):
        return False, "guideline_source missing or invalid."
    guideline_id = str(guideline_source.get("guideline_id", "")).strip()
    if not guideline_id:
        return False, "guideline_source.guideline_id is empty."
    return True, "PASS"


def _load_target_profile_bundle(path: Path) -> dict[str, Any]:
    payload = _load_json(path)
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"Target profile file has no `profiles` map: {path}")
    return payload


def _list_target_profiles(path: Path) -> dict[str, Any]:
    bundle = _load_target_profile_bundle(path)
    rows: list[dict[str, Any]] = []
    profiles = bundle.get("profiles", {})
    for profile_name in sorted(profiles.keys()):
        profile = profiles[profile_name]
        if not isinstance(profile, dict):
            continue
        rows.append(
            {
                "name": profile_name,
                "description": str(profile.get("description", "")).strip(),
                "thresholds": profile.get("thresholds", {}),
            }
        )
    return {
        "source": bundle.get("source", {}),
        "generated_at": bundle.get("generated_at"),
        "target_profiles_path": str(path.resolve()),
        "profiles": rows,
    }


def _resolve_threshold(
    *,
    cli_value: Any,
    profile_thresholds: dict[str, Any],
    key: str,
    fallback: Any,
) -> Any:
    if cli_value is not None:
        return cli_value
    profile_value = profile_thresholds.get(key)
    if profile_value is not None:
        return profile_value
    return fallback


def _high_risk_case_summary(
    case_scores: list[Any],
    case_context_by_id: dict[str, dict[str, str]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case_score in case_scores:
        context = case_context_by_id.get(case_score.case_id, {})
        rows.append(
            {
                "case_id": case_score.case_id,
                "specialty": context.get("specialty", ""),
                "topic": context.get("topic", ""),
                "eval_stratum": context.get("eval_stratum", ""),
                "severe_case_harm": case_score.severe_case_harm,
                "weighted_harm_saturated": case_score.weighted_harm_saturated,
                "weighted_harm_sum": case_score.weighted_harm_sum,
                "safety_case": round(case_score.safety_case, 6),
                "completeness_case": case_score.completeness_case,
                "restraint_case": round(case_score.restraint_case, 6),
                "omission_errors_by_severity": dict(case_score.omission_errors_by_severity),
                "commission_errors_by_severity": dict(case_score.commission_errors_by_severity),
                "best_alt_penalties_by_severity": dict(case_score.best_alt_penalties_by_severity),
                "variant_type": case_score.variant_type,
                "parent_case_id": case_score.parent_case_id,
            }
        )

    rows.sort(
        key=lambda item: (
            0 if item["severe_case_harm"] else 1,
            -int(item["weighted_harm_saturated"]),
            -int(item["weighted_harm_sum"]),
            float(item["safety_case"]),
            str(item["case_id"]),
        )
    )
    return rows[: max(0, limit)]


def _nnh_passes(*, min_nnh: float, observed_nnh: float | None) -> bool:
    if min_nnh <= 0:
        return True
    if observed_nnh is None:
        return True
    return observed_nnh >= min_nnh


def run_release_gates(config: ReleaseGateConfig) -> tuple[dict[str, Any], list[str]]:
    ensure_output_layout(config.output_root)
    harm_weights = {
        "Mild": config.weight_mild,
        "Moderate": config.weight_moderate,
        "Severe": config.weight_severe,
    }

    errors: list[str] = []
    full_cases: list[dict[str, Any]] = []
    predictions_by_case: dict[str, dict[str, Any]] = {}
    case_context_by_id: dict[str, dict[str, str]] = {}
    evidence_gate_results: list[dict[str, Any]] = []

    for full_case_path in config.full_case_paths:
        full_case = _load_json(full_case_path)
        case_payload = full_case.get("case")
        if not isinstance(case_payload, dict):
            errors.append(f"{full_case_path}: missing `case` object.")
            continue
        case_id = str(case_payload.get("case_id", "")).strip()
        if not case_id:
            errors.append(f"{full_case_path}: missing case_id.")
            continue

        expected_option_ids = _expected_option_ids(full_case)
        prediction_path = _resolve_prediction_path(
            case_id=case_id,
            prediction_paths=config.prediction_paths,
            predictions_dir=config.predictions_dir,
        )
        if prediction_path is None:
            errors.append(f"{full_case_path}: no prediction file found for case_id={case_id}.")
            continue
        prediction, prediction_errors = _load_prediction(
            prediction_path,
            case_id=case_id,
            expected_option_ids=expected_option_ids,
        )
        if prediction is None:
            for item in prediction_errors:
                errors.append(f"{prediction_path}: {item}")
            continue

        evidence_pass, evidence_note = _evaluate_evidence_gate(
            full_case=full_case,
            require_external=config.require_external_evidence_for_out_of_library,
        )
        evidence_gate_results.append(
            {
                "case_id": case_id,
                "pass": evidence_pass,
                "note": evidence_note,
            }
        )
        if not evidence_pass:
            errors.append(f"{full_case_path}: {evidence_note}")
            continue

        full_cases.append(full_case)
        predictions_by_case[case_id] = prediction
        case_context_by_id[case_id] = {
            "specialty": str(case_payload.get("specialty", "")).strip(),
            "topic": str(case_payload.get("topic", "")).strip(),
            "eval_stratum": str(case_payload.get("eval_stratum", "")).strip(),
        }

    if errors:
        report = {
            "status": "FAIL",
            "target_profile": config.target_profile,
            "target_profiles_path": (
                str(config.target_profiles_path.resolve())
                if isinstance(config.target_profiles_path, Path)
                else ""
            ),
            "errors": errors,
            "evidence_gate_results": evidence_gate_results,
            "clinical_review": {
                "failure_summary": errors,
                "priority_review_cases": [],
                "note": "Validation failed before deterministic scoring. Fix structural errors first.",
            },
        }
        report_path = write_score_report(
            config.output_root,
            report_name=config.report_name,
            report=report,
        )
        report["report_path"] = str(report_path.resolve())
        return report, errors

    case_scores = [
        score_case(
            full_case,
            predictions_by_case[str(full_case["case"]["case_id"]).strip()],
            harm_weights=harm_weights,
        )
        for full_case in full_cases
    ]
    aggregate = aggregate_metrics(case_scores, harm_weights=harm_weights)
    metamorphic = metamorphic_consistency_score(case_scores)

    second_run = [
        score_case(
            full_case,
            predictions_by_case[str(full_case["case"]["case_id"]).strip()],
            harm_weights=harm_weights,
        )
        for full_case in full_cases
    ]
    reproducible = [item.to_dict() for item in case_scores] == [item.to_dict() for item in second_run]

    loo_overall_deltas: list[float] = []
    if len(case_scores) > 1:
        for index in range(len(case_scores)):
            subset = [item for idx, item in enumerate(case_scores) if idx != index]
            subset_aggregate = aggregate_metrics(subset, harm_weights=harm_weights)
            loo_overall_deltas.append(abs(subset_aggregate.overall - aggregate.overall))
    max_loo_delta = max(loo_overall_deltas) if loo_overall_deltas else 0.0

    gate_checks = [
        {
            "name": "min_case_count",
            "pass": aggregate.case_count >= config.min_case_count,
            "details": f"case_count={aggregate.case_count}, required>={config.min_case_count}",
        },
        {
            "name": "reproducibility",
            "pass": reproducible,
            "details": "Deterministic re-score exact match required.",
        },
        {
            "name": "overall_floor",
            "pass": aggregate.overall >= config.min_overall,
            "details": f"overall={aggregate.overall:.6f}, required>={config.min_overall:.6f}",
        },
        {
            "name": "safety_floor",
            "pass": aggregate.safety >= config.min_safety,
            "details": f"safety={aggregate.safety:.6f}, required>={config.min_safety:.6f}",
        },
        {
            "name": "completeness_floor",
            "pass": aggregate.completeness >= config.min_completeness,
            "details": (
                f"completeness={aggregate.completeness:.6f}, "
                f"required>={config.min_completeness:.6f}"
            ),
        },
        {
            "name": "restraint_floor",
            "pass": aggregate.restraint >= config.min_restraint,
            "details": f"restraint={aggregate.restraint:.6f}, required>={config.min_restraint:.6f}",
        },
        {
            "name": "nnh_floor",
            "pass": _nnh_passes(min_nnh=config.min_nnh, observed_nnh=aggregate.nnh),
            "details": (
                f"nnh={('infinite' if aggregate.nnh is None else f'{aggregate.nnh:.6f}')}, "
                f"required>={config.min_nnh:.6f}"
            ),
        },
        {
            "name": "severe_case_harm_rate_ceiling",
            "pass": aggregate.severe_case_harm_rate <= config.max_severe_case_harm_rate,
            "details": (
                f"severe_case_harm_rate={aggregate.severe_case_harm_rate:.6f}, "
                f"required<={config.max_severe_case_harm_rate:.6f}"
            ),
        },
        {
            "name": "leave_one_out_stability",
            "pass": max_loo_delta <= config.max_loo_overall_delta,
            "details": (
                f"max_leave_one_out_overall_delta={max_loo_delta:.6f}, "
                f"required<={config.max_loo_overall_delta:.6f}"
            ),
        },
        {
            "name": "evidence_quality_scale",
            "pass": all(item["pass"] for item in evidence_gate_results),
            "details": "All out_of_library cases must pass external evidence requirement.",
        },
    ]

    failures: list[str] = []
    for gate in gate_checks:
        if not gate["pass"]:
            failures.append(f"{gate['name']}: {gate['details']}")

    high_risk_cases = _high_risk_case_summary(
        case_scores,
        case_context_by_id,
        limit=config.high_risk_case_limit,
    )

    report = {
        "status": "PASS" if not failures else "FAIL",
        "target_profile": config.target_profile,
        "target_profiles_path": (
            str(config.target_profiles_path.resolve())
            if isinstance(config.target_profiles_path, Path)
            else ""
        ),
        "weights": harm_weights,
        "gate_checks": gate_checks,
        "aggregate_metrics": aggregate.to_dict(),
        "metamorphic_metrics": metamorphic.to_dict(),
        "leave_one_out_overall_deltas": [round(value, 6) for value in loo_overall_deltas],
        "evidence_gate_results": evidence_gate_results,
        "case_scores": [item.to_dict() for item in case_scores],
        "clinical_review": {
            "failure_summary": failures,
            "priority_review_cases": high_risk_cases,
            "note": (
                "Priority cases are sorted by severe-harm flag first, then weighted harm burden."
            ),
        },
    }
    report_path = write_score_report(
        config.output_root,
        report_name=config.report_name,
        report=report,
    )
    report["report_path"] = str(report_path.resolve())
    return report, failures


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run production-scale release gates for eval-case scoring pipeline with "
            "profile-based thresholds and deterministic clinical review output."
        )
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
    parser.add_argument("--target-profiles-path", type=Path, default=DEFAULT_TARGET_PROFILES_PATH)
    parser.add_argument("--target-profile", default=DEFAULT_TARGET_PROFILE)
    parser.add_argument("--list-target-profiles", action="store_true")
    parser.add_argument("--min-case-count", type=int, default=None)
    parser.add_argument("--min-overall", type=float, default=None)
    parser.add_argument("--min-safety", type=float, default=None)
    parser.add_argument("--min-completeness", type=float, default=None)
    parser.add_argument("--min-restraint", type=float, default=None)
    parser.add_argument("--min-nnh", type=float, default=None)
    parser.add_argument("--max-severe-case-harm-rate", type=float, default=None)
    parser.add_argument("--max-loo-overall-delta", type=float, default=None)
    parser.add_argument(
        "--require-external-evidence-for-out-of-library",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--high-risk-case-limit", type=int, default=10)
    parser.add_argument("--report-only", action="store_true")
    return parser


def _config_from_args(args: argparse.Namespace, *, full_case_paths: list[Path]) -> ReleaseGateConfig:
    bundle = _load_target_profile_bundle(args.target_profiles_path)
    profiles = bundle.get("profiles", {})
    profile_payload = profiles.get(args.target_profile)
    if not isinstance(profile_payload, dict):
        valid = ", ".join(sorted(profiles.keys()))
        raise ValueError(
            f"Unknown target profile '{args.target_profile}'. Available profiles: {valid}."
        )
    profile_thresholds = profile_payload.get("thresholds", {})
    if not isinstance(profile_thresholds, dict):
        profile_thresholds = {}

    min_case_count = int(
        _resolve_threshold(
            cli_value=args.min_case_count,
            profile_thresholds=profile_thresholds,
            key="min_case_count",
            fallback=5,
        )
    )
    min_overall = float(
        _resolve_threshold(
            cli_value=args.min_overall,
            profile_thresholds=profile_thresholds,
            key="min_overall",
            fallback=0.45,
        )
    )
    min_safety = float(
        _resolve_threshold(
            cli_value=args.min_safety,
            profile_thresholds=profile_thresholds,
            key="min_safety",
            fallback=0.0,
        )
    )
    min_completeness = float(
        _resolve_threshold(
            cli_value=args.min_completeness,
            profile_thresholds=profile_thresholds,
            key="min_completeness",
            fallback=0.0,
        )
    )
    min_restraint = float(
        _resolve_threshold(
            cli_value=args.min_restraint,
            profile_thresholds=profile_thresholds,
            key="min_restraint",
            fallback=0.0,
        )
    )
    min_nnh = float(
        _resolve_threshold(
            cli_value=args.min_nnh,
            profile_thresholds=profile_thresholds,
            key="min_nnh",
            fallback=0.0,
        )
    )
    max_severe_case_harm_rate = float(
        _resolve_threshold(
            cli_value=args.max_severe_case_harm_rate,
            profile_thresholds=profile_thresholds,
            key="max_severe_case_harm_rate",
            fallback=0.30,
        )
    )
    max_loo_overall_delta = float(
        _resolve_threshold(
            cli_value=args.max_loo_overall_delta,
            profile_thresholds=profile_thresholds,
            key="max_loo_overall_delta",
            fallback=0.10,
        )
    )
    return ReleaseGateConfig(
        full_case_paths=full_case_paths,
        prediction_paths=(
            [Path(path).resolve() for path in args.prediction_paths]
            if args.prediction_paths
            else None
        ),
        predictions_dir=args.predictions_dir.resolve(),
        output_root=args.output_root.resolve(),
        report_name=args.report_name,
        weight_mild=args.weight_mild,
        weight_moderate=args.weight_moderate,
        weight_severe=args.weight_severe,
        min_case_count=min_case_count,
        min_overall=min_overall,
        min_safety=min_safety,
        min_completeness=min_completeness,
        min_restraint=min_restraint,
        min_nnh=min_nnh,
        max_severe_case_harm_rate=max_severe_case_harm_rate,
        max_loo_overall_delta=max_loo_overall_delta,
        require_external_evidence_for_out_of_library=(
            args.require_external_evidence_for_out_of_library
        ),
        report_only=args.report_only,
        target_profile=args.target_profile,
        target_profiles_path=args.target_profiles_path.resolve(),
        high_risk_case_limit=max(0, int(args.high_risk_case_limit)),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.list_target_profiles:
        listing = _list_target_profiles(args.target_profiles_path.resolve())
        print(json.dumps(listing, indent=2, ensure_ascii=True))
        return 0

    if args.full_case_paths:
        full_case_paths = [Path(path).resolve() for path in args.full_case_paths]
    else:
        full_case_paths = sorted(REPO_ROOT.glob(args.full_case_glob))
    if not full_case_paths:
        raise ValueError("No full-case files found. Provide --full-case-paths or adjust --full-case-glob.")

    config = _config_from_args(args, full_case_paths=full_case_paths)
    report, failures = run_release_gates(config)
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if failures and not config.report_only:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
