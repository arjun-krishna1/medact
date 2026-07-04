#!/usr/bin/env python3
"""CLI for the multi-stage vignette + option generation pipeline.

Usage examples
--------------
Guideline mode (with guideline markdown):
    python scripts/noharm_generate_eval_case_multistage.py \\
        --mode guideline \\
        --guideline-path guidelines/cardiology/arrhythmia.md \\
        --specialty Cardiology \\
        --topic "Atrial Fibrillation Management" \\
        --case-id NOHARM-CARD-AFIB-001

Base mode (no guideline, for ablation comparison):
    python scripts/noharm_generate_eval_case_multistage.py \\
        --mode base \\
        --specialty Cardiology \\
        --topic "Atrial Fibrillation Management" \\
        --case-id CAT-CARD-0100
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is importable
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.eval_case_planning.multistage_pipeline import (
    MultistageConfig,
    run_multistage,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-stage vignette + option generation for NOHARM-INT.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--specialty",
        required=True,
        help="Clinical specialty (e.g., Cardiology, Nephrology)",
    )
    parser.add_argument(
        "--topic",
        required=True,
        help="Clinical topic (e.g., 'Atrial Fibrillation Management')",
    )

    # Mode
    parser.add_argument(
        "--mode",
        choices=["guideline", "base"],
        default="guideline",
        help="Pipeline mode: 'guideline' uses clinical reference for hardening, "
             "'base' generates options blindly (default: guideline)",
    )
    parser.add_argument(
        "--guideline-path",
        type=Path,
        default=None,
        help="Path to guideline markdown file (required for guideline mode)",
    )

    # Provider / model
    parser.add_argument(
        "--provider",
        default="codex",
        help="Provider name: codex, claude, or mock (default: codex)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model override (e.g., o3, gpt-4.1)",
    )

    # Output
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output directory root (default: mode-dependent — "
             "artifacts/eval_cases/ for guideline, artifacts/eval_cases_base/ for base)",
    )

    # Case options
    parser.add_argument(
        "--case-id",
        default=None,
        help="Fixed case ID (if not set, model generates one)",
    )
    parser.add_argument(
        "--eval-stratum",
        default="in_library",
        choices=["in_library", "out_of_library"],
        help="Evaluation stratum (default: in_library)",
    )
    parser.add_argument(
        "--target-option-count",
        type=int,
        default=35,
        help="Target option count for final case (default: 35)",
    )
    parser.add_argument(
        "--seed-token",
        default="NOHARM-SEED-v1",
        help="Deterministic seed token",
    )

    # Retry / timeout
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max retries per stage (default: 2)",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=600,
        help="Provider timeout per call in seconds (default: 600)",
    )

    # Logging
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Default output root based on mode if not explicitly provided
    if args.output_root is None:
        if args.mode == "base":
            args.output_root = _PROJECT_ROOT / "artifacts" / "eval_cases_base"
        else:
            args.output_root = _PROJECT_ROOT / "artifacts" / "eval_cases"

    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Validate guideline path
    guideline_text: str | None = None
    if args.mode == "guideline":
        if args.guideline_path is None:
            parser.error("--guideline-path is required when --mode=guideline")
        if not args.guideline_path.exists():
            parser.error(f"Guideline file not found: {args.guideline_path}")
        guideline_text = args.guideline_path.read_text(encoding="utf-8")
        logging.info(
            "Loaded guideline: %s (%d chars)",
            args.guideline_path,
            len(guideline_text),
        )

    cwd = Path.cwd()

    config = MultistageConfig(
        provider=args.provider,
        specialty=args.specialty,
        topic=args.topic,
        output_root=args.output_root,
        seed_token=args.seed_token,
        cwd=cwd,
        mode=args.mode,
        guideline_text=guideline_text,
        guideline_path=args.guideline_path,
        model=args.model,
        max_retries=args.max_retries,
        timeout_sec=args.timeout_sec,
        target_option_count=args.target_option_count,
        case_id=args.case_id,
        eval_stratum=args.eval_stratum,
    )

    result = run_multistage(config)

    # Report results
    print(f"\nPipeline result: {result.status}")
    for stage_name, sr in result.stage_results.items():
        print(f"  {stage_name}: {sr.status} ({sr.attempts} attempt(s))")
        if sr.errors:
            for err in sr.errors[:3]:
                print(f"    ERROR: {err}")

    if result.status == "PASS":
        print(f"\nCase written to: {result.case_path}")
        if result.case_draft:
            n_options = len(result.case_draft.get("options", []))
            print(f"Options: {n_options}")
    else:
        print(f"\nPipeline FAILED:")
        for err in result.errors:
            print(f"  {err}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
