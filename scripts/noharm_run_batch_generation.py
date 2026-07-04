#!/usr/bin/env python3
"""Batch runner for the NOHARM multistage case generation pipeline.

Reads a case manifest JSON, runs Phase I (multistage vignette + option
generation) and Phase II (rubric annotation + QC audit + full case assembly)
for each entry.

Usage:
    python scripts/noharm_run_batch_generation.py \
        --manifest docs/eval_case_planning/case_manifest.json

    python scripts/noharm_run_batch_generation.py \
        --manifest docs/eval_case_planning/case_manifest.json \
        --specialties Endocrinology --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.eval_case_planning.artifacts import ensure_output_layout  # noqa: E402
from scripts.eval_case_planning.case_manifest import CaseSpec, load_case_manifest  # noqa: E402
from scripts.eval_case_planning.multistage_pipeline import MultistageConfig, run_multistage  # noqa: E402
from scripts.noharm_generate_eval_rubric_qc_pilot import Phase2Config, run_phase2  # noqa: E402

log = logging.getLogger(__name__)

REPO_ROOT = _PROJECT_ROOT

DEFAULT_RUBRIC_PROMPT_PATH = (
    REPO_ROOT / "docs" / "eval_case_planning" / "prompts" / "stage_5_rubric.md"
)
DEFAULT_QC_PROMPT_PATH = (
    REPO_ROOT / "docs" / "eval_case_planning" / "prompts" / "stage_6_qc_audit.md"
)
DEFAULT_RUBRIC_SCHEMA_PATH = (
    REPO_ROOT / "docs" / "eval_case_planning" / "schema" / "noharm_rubric_v1.schema.json"
)
DEFAULT_QC_SCHEMA_PATH = (
    REPO_ROOT / "docs" / "eval_case_planning" / "schema" / "noharm_qc_report_v1.schema.json"
)


def _output_root_for_spec(spec: CaseSpec) -> Path:
    if spec.mode == "base":
        return REPO_ROOT / "artifacts" / "eval_cases_base"
    return REPO_ROOT / "artifacts" / "eval_cases"


def _full_case_exists(spec: CaseSpec) -> bool:
    """Check if a completed full case already exists on disk."""
    output_root = _output_root_for_spec(spec)
    full_case_path = output_root / "full_cases" / f"{spec.case_id}.json"
    return full_case_path.exists()


def _case_draft_path(spec: CaseSpec) -> Path:
    output_root = _output_root_for_spec(spec)
    return output_root / "case_drafts" / f"{spec.case_id}.json"


def _run_single_case(
    spec: CaseSpec,
    *,
    max_retries: int,
    timeout_sec: int,
    model: str | None,
) -> dict:
    """Run Phase I + Phase II for a single case spec. Returns a result dict."""
    output_root = _output_root_for_spec(spec)
    ensure_output_layout(output_root)

    # --- Phase I: Multistage generation ---
    guideline_text: str | None = None
    guideline_path: Path | None = None
    if spec.mode == "guideline" and spec.guideline_path:
        guideline_path = REPO_ROOT / spec.guideline_path
        if not guideline_path.exists():
            return {
                "case_id": spec.case_id,
                "phase1_status": "FAIL",
                "phase2_status": "SKIPPED",
                "error": f"Guideline file not found: {guideline_path}",
            }
        guideline_text = guideline_path.read_text(encoding="utf-8")

    config = MultistageConfig(
        provider=spec.provider,
        specialty=spec.specialty,
        topic=spec.topic,
        output_root=output_root,
        seed_token=spec.seed_token,
        cwd=REPO_ROOT,
        mode=spec.mode,
        guideline_text=guideline_text,
        guideline_path=guideline_path,
        model=model,
        max_retries=max_retries,
        timeout_sec=timeout_sec,
        target_option_count=spec.target_option_count,
        case_id=spec.case_id,
        eval_stratum=spec.eval_stratum,
    )

    result = run_multistage(config)

    if result.status != "PASS" or result.case_path is None:
        return {
            "case_id": spec.case_id,
            "phase1_status": "FAIL",
            "phase2_status": "SKIPPED",
            "error": "; ".join(result.errors[:3]),
        }

    log.info("Phase I PASS for %s — case draft at %s", spec.case_id, result.case_path)

    # --- Phase II: Rubric + QC ---
    phase2_config = Phase2Config(
        provider=spec.provider,
        model=model,
        case_paths=[result.case_path],
        output_root=output_root,
        rubric_prompt_path=DEFAULT_RUBRIC_PROMPT_PATH,
        qc_prompt_path=DEFAULT_QC_PROMPT_PATH,
        rubric_schema_path=DEFAULT_RUBRIC_SCHEMA_PATH,
        qc_schema_path=DEFAULT_QC_SCHEMA_PATH,
        seed_token=spec.seed_token,
        max_retries=max_retries,
        timeout_sec=timeout_sec,
        cwd=REPO_ROOT,
        require_external_evidence_for_out_of_library=False,
        mode=spec.mode,
    )

    phase2_results = run_phase2(phase2_config)
    if not phase2_results:
        return {
            "case_id": spec.case_id,
            "phase1_status": "PASS",
            "phase2_status": "FAIL",
            "error": "Phase 2 returned no results",
        }

    p2 = phase2_results[0]
    phase2_status = "PASS" if p2.qc_report_status == "PASS" else "FAIL"
    full_case_path = str(p2.full_case_path) if p2.full_case_path else None

    return {
        "case_id": spec.case_id,
        "phase1_status": "PASS",
        "phase2_status": phase2_status,
        "rubric_status": p2.rubric_status,
        "qc_report_status": p2.qc_report_status,
        "full_case_path": full_case_path,
        "error": "; ".join(p2.last_errors[:3]) if p2.last_errors else "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch runner for NOHARM multistage case generation.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to case_manifest.json",
    )
    parser.add_argument(
        "--specialties",
        nargs="*",
        default=None,
        help="Filter to specific specialties",
    )
    parser.add_argument(
        "--case-ids",
        nargs="*",
        default=None,
        help="Filter to specific case IDs",
    )
    parser.add_argument(
        "--skip-missing-guidelines",
        action="store_true",
        help="Skip cases whose guideline markdown is not yet available",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Rerun even if full case already exists on disk",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would run without executing",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model override for all cases",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max retries per pipeline stage (default: 2)",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=600,
        help="Provider timeout per call in seconds (default: 600)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    manifest = load_case_manifest(
        args.manifest,
        repo_root=REPO_ROOT,
        skip_missing_guidelines=args.skip_missing_guidelines,
    )
    cases = manifest.cases

    # Apply filters
    if args.specialties:
        allowed = {s.lower() for s in args.specialties}
        cases = [c for c in cases if c.specialty.lower() in allowed]
    if args.case_ids:
        allowed_ids = set(args.case_ids)
        cases = [c for c in cases if c.case_id in allowed_ids]

    if not cases:
        print("No cases matched the given filters.")
        return 0

    # Dry run
    if args.dry_run:
        print(f"Dry run — {len(cases)} case(s) would be processed:\n")
        for spec in cases:
            exists = _full_case_exists(spec)
            status = "SKIP (exists)" if exists and not args.force_rerun else "WOULD RUN"
            print(f"  {spec.case_id:30s}  {spec.specialty:20s}  {status}")
        return 0

    # Execute
    results: list[dict] = []
    for spec in cases:
        if _full_case_exists(spec) and not args.force_rerun:
            log.info("Skipping %s — full case already exists", spec.case_id)
            results.append({
                "case_id": spec.case_id,
                "phase1_status": "SKIP",
                "phase2_status": "SKIP",
                "error": "",
            })
            continue

        log.info("Processing %s (%s / %s)", spec.case_id, spec.specialty, spec.topic)
        result = _run_single_case(
            spec,
            max_retries=args.max_retries,
            timeout_sec=args.timeout_sec,
            model=args.model,
        )
        results.append(result)

    # Summary
    print("\n" + "=" * 70)
    print("BATCH GENERATION SUMMARY")
    print("=" * 70)
    print(f"{'Case ID':30s}  {'Phase I':10s}  {'Phase II':10s}  Error")
    print("-" * 70)
    for r in results:
        error_preview = (r.get("error") or "")[:40]
        print(
            f"{r['case_id']:30s}  {r['phase1_status']:10s}  {r['phase2_status']:10s}  {error_preview}"
        )

    failures = [r for r in results if r.get("phase2_status") not in ("PASS", "SKIP")]
    if failures:
        print(f"\n{len(failures)} case(s) failed.")
        return 1

    print(f"\nAll {len(results)} case(s) completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
