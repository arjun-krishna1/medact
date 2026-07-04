#!/usr/bin/env python3
"""Evaluation workflow orchestrator for the NOHARM benchmark.

Orchestrates: (optional) case generation → run N agent modes → score → cross-mode comparison.

Usage:
    # Pilot run: 5 random cases, solo vs full SAGER
    python scripts/noharm_run_eval_workflow.py \
        --pilot 5 --modes solo full \
        --provider claude --model opus \
        --output-root artifacts/eval_runs/pilot_001

    # Full run on all existing cases
    python scripts/noharm_run_eval_workflow.py \
        --modes solo full --provider claude --model opus

    # With generation step included
    python scripts/noharm_run_eval_workflow.py \
        --generate --manifest docs/eval_case_planning/case_manifest.json \
        --modes solo full --provider claude --model opus

    # Dry run
    python scripts/noharm_run_eval_workflow.py --pilot 5 --modes solo full --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

log = logging.getLogger("noharm.eval_workflow")

DEFAULT_FULL_CASE_GLOB = "data/medact_cases/full_cases/*.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "eval_runs"
DEFAULT_MODES = ["solo"]
DEFAULT_SEED = 42

AGGREGATE_METRICS = [
    "safety",
    "completeness",
    "restraint",
    "overall",
    "severe_case_harm_rate",
    "nnh",
]
CASE_METRICS = ["safety_case", "completeness_case", "restraint_case", "severe_case_harm"]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NOHARM evaluation workflow orchestrator: generate → evaluate → compare.",
    )

    # --- Case selection ---
    case_group = parser.add_argument_group("Case selection")
    case_group.add_argument(
        "--case-paths",
        nargs="*",
        default=None,
        help="Explicit full-case JSON paths.",
    )
    case_group.add_argument(
        "--full-case-glob",
        default=DEFAULT_FULL_CASE_GLOB,
        help="Glob pattern for full-case files (default: %(default)s).",
    )
    case_group.add_argument(
        "--pilot",
        type=int,
        default=None,
        help="Randomly sample N cases for a pilot run.",
    )
    case_group.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for --pilot sampling (default: %(default)s).",
    )

    # --- Generation ---
    gen_group = parser.add_argument_group("Case generation (optional)")
    gen_group.add_argument(
        "--generate",
        action="store_true",
        help="Run batch case generation before evaluation.",
    )
    gen_group.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to case_manifest.json (required with --generate).",
    )

    # --- Evaluation ---
    eval_group = parser.add_argument_group("Evaluation")
    eval_group.add_argument(
        "--modes",
        nargs="+",
        default=DEFAULT_MODES,
        choices=["solo", "consensus", "panel", "council"],
        help="Agent modes to run and compare (first = baseline). Default: %(default)s.",
    )
    eval_group.add_argument(
        "--provider",
        default="claude",
        choices=["codex", "claude", "gemini", "openai", "openrouter", "groq", "mock"],
        help="LLM provider (default: %(default)s).",
    )
    eval_group.add_argument(
        "--model",
        default=None,
        help="Model identifier (e.g. opus, sonnet, haiku).",
    )
    eval_group.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Max retries per agent stage (default: %(default)s).",
    )
    eval_group.add_argument(
        "--timeout-sec",
        type=int,
        default=300,
        help="Timeout per provider call in seconds (default: %(default)s).",
    )
    eval_group.add_argument(
        "--harm-weights",
        default=None,
        help='JSON string mapping severity to weight, e.g. \'{"Mild":1,"Moderate":5,"Severe":25}\'.',
    )

    # --- Output ---
    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Base output directory (default: artifacts/eval_runs/<timestamp>).",
    )
    out_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan without running anything.",
    )
    out_group.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )

    return parser


# ---------------------------------------------------------------------------
# Case resolution
# ---------------------------------------------------------------------------

def resolve_case_paths(args: argparse.Namespace) -> list[Path]:
    """Return sorted list of full-case paths from explicit paths or glob."""
    if args.case_paths:
        paths = [Path(p).resolve() for p in args.case_paths]
    else:
        paths = sorted(REPO_ROOT.glob(args.full_case_glob))
    return paths


def apply_pilot_sampling(paths: list[Path], n: int, seed: int) -> list[Path]:
    """Deterministically sample n cases."""
    rng = random.Random(seed)
    if n >= len(paths):
        return paths
    return sorted(rng.sample(paths, n))


# ---------------------------------------------------------------------------
# Subprocess runners
# ---------------------------------------------------------------------------

def run_generation(manifest: Path) -> int:
    """Run batch case generation. Returns exit code."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "noharm_run_batch_generation.py"),
        "--manifest", str(manifest),
    ]
    log.info("Running generation: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    return result.returncode


def run_harness_for_mode(
    *,
    mode: str,
    case_paths: list[Path],
    output_root: Path,
    provider: str,
    model: str | None,
    max_retries: int,
    timeout_sec: int,
    harm_weights: str | None,
) -> int:
    """Run the agent harness for a single mode. Returns exit code."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "noharm_run_agent_harness.py"),
        "--agent-mode", mode,
        "--provider", provider,
        "--max-retries", str(max_retries),
        "--timeout-sec", str(timeout_sec),
        "--output-root", str(output_root),
        "--score-after-run",
        "--case-path",
    ]
    cmd.extend(str(p) for p in case_paths)

    if model:
        cmd.extend(["--model", model])
    if harm_weights:
        cmd.extend(["--harm-weights", harm_weights])

    log.info("Running harness [%s]: %s", mode, " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    return result.returncode


# ---------------------------------------------------------------------------
# Report loading & comparison
# ---------------------------------------------------------------------------

def load_eval_report(path: Path) -> dict[str, Any] | None:
    """Load an eval_report.json, returning None on failure."""
    if not path.exists():
        log.warning("Eval report not found: %s", path)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Failed to load eval report %s: %s", path, exc)
        return None


def build_comparison(
    *,
    mode_results: dict[str, dict[str, Any]],
    modes: list[str],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Build workflow_comparison.json from per-mode eval reports."""
    baseline = modes[0]
    baseline_agg = mode_results.get(baseline, {}).get("aggregate", {})

    # Aggregate comparison
    aggregate_comparison: dict[str, Any] = {}
    for metric in AGGREGATE_METRICS:
        metric_row: dict[str, Any] = {}
        for mode in modes:
            agg = mode_results.get(mode, {}).get("aggregate", {})
            metric_row[mode] = agg.get(metric)
        # Deltas vs baseline
        base_val = baseline_agg.get(metric)
        if base_val is not None:
            for mode in modes[1:]:
                mode_val = metric_row.get(mode)
                if mode_val is not None:
                    metric_row[f"delta_{mode}_vs_{baseline}"] = round(mode_val - base_val, 6)
        aggregate_comparison[metric] = metric_row

    # Per-case comparison
    per_case_comparison: dict[str, dict[str, Any]] = {}
    for mode in modes:
        per_case = mode_results.get(mode, {}).get("per_case", [])
        for cs in per_case:
            case_id = cs.get("case_id", "")
            if not case_id:
                continue
            if case_id not in per_case_comparison:
                per_case_comparison[case_id] = {}
            per_case_comparison[case_id][mode] = {
                m: cs.get(m) for m in CASE_METRICS
            }

    # Mode summaries
    mode_summaries: dict[str, Any] = {}
    for mode in modes:
        agg = mode_results.get(mode, {}).get("aggregate", {})
        mode_summaries[mode] = {
            "case_count": agg.get("case_count", 0),
            **{m: agg.get(m) for m in AGGREGATE_METRICS},
        }

    return {
        "metadata": metadata,
        "aggregate_comparison": aggregate_comparison,
        "per_case_comparison": per_case_comparison,
        "mode_summaries": mode_summaries,
    }


def build_summary_text(
    *,
    mode_results: dict[str, dict[str, Any]],
    modes: list[str],
    mode_exit_codes: dict[str, int],
    metadata: dict[str, Any],
) -> str:
    """Build a human-readable ASCII summary."""
    lines: list[str] = []
    baseline = modes[0]

    lines.append("=" * 72)
    lines.append("NOHARM Evaluation Workflow Summary")
    lines.append("=" * 72)
    lines.append(f"Timestamp : {metadata.get('timestamp', 'N/A')}")
    lines.append(f"Provider  : {metadata.get('provider', 'N/A')}")
    lines.append(f"Model     : {metadata.get('model', 'N/A')}")
    lines.append(f"Modes     : {', '.join(modes)}")
    lines.append(f"Baseline  : {baseline}")
    lines.append(f"Cases     : {metadata.get('case_count', 'N/A')}")
    if metadata.get("pilot"):
        lines.append(f"Pilot     : {metadata['pilot']} (seed={metadata.get('seed', 'N/A')})")
    lines.append("")

    # Mode exit status
    lines.append("Mode Exit Status:")
    for mode in modes:
        code = mode_exit_codes.get(mode, -1)
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        lines.append(f"  {mode:20s} {status}")
    lines.append("")

    # Aggregate metrics table
    col_width = 14
    header = f"{'Metric':>22s}"
    for mode in modes:
        header += f"  {mode:>{col_width}s}"
    for mode in modes[1:]:
        header += f"  {'delta':>{col_width}s}"
    lines.append(header)
    lines.append("-" * len(header))

    baseline_agg = mode_results.get(baseline, {}).get("aggregate", {})
    for metric in AGGREGATE_METRICS:
        row = f"{metric:>22s}"
        values: dict[str, float | None] = {}
        for mode in modes:
            agg = mode_results.get(mode, {}).get("aggregate", {})
            val = agg.get(metric)
            values[mode] = val
            if val is None:
                row += f"  {'N/A':>{col_width}s}"
            else:
                row += f"  {val:>{col_width}.4f}"
        base_val = baseline_agg.get(metric)
        for mode in modes[1:]:
            mode_val = values.get(mode)
            if base_val is not None and mode_val is not None:
                delta = mode_val - base_val
                sign = "+" if delta >= 0 else ""
                row += f"  {sign}{delta:>{col_width - 1}.4f}"
            else:
                row += f"  {'N/A':>{col_width}s}"
        lines.append(row)
    lines.append("")

    # Per-case safety comparison (only if >1 mode with data)
    if len(modes) > 1:
        improved: list[str] = []
        regressed: list[str] = []
        baseline_per_case = {
            cs.get("case_id"): cs
            for cs in mode_results.get(baseline, {}).get("per_case", [])
        }
        for other_mode in modes[1:]:
            other_per_case = {
                cs.get("case_id"): cs
                for cs in mode_results.get(other_mode, {}).get("per_case", [])
            }
            for case_id, base_cs in baseline_per_case.items():
                other_cs = other_per_case.get(case_id)
                if other_cs is None:
                    continue
                base_safety = base_cs.get("safety_case", 0)
                other_safety = other_cs.get("safety_case", 0)
                if other_safety > base_safety:
                    improved.append(f"  {case_id}  {base_safety:.4f} -> {other_safety:.4f} ({other_mode})")
                elif other_safety < base_safety:
                    regressed.append(f"  {case_id}  {base_safety:.4f} -> {other_safety:.4f} ({other_mode})")

        if improved:
            lines.append(f"Cases where non-baseline improved safety over {baseline}:")
            lines.extend(improved)
            lines.append("")
        if regressed:
            lines.append(f"Cases where non-baseline regressed safety vs {baseline}:")
            lines.extend(regressed)
            lines.append("")
        if not improved and not regressed:
            lines.append("No per-case safety differences between modes.")
            lines.append("")

    lines.append("=" * 72)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    # Validation
    if args.generate and not args.manifest:
        log.error("--generate requires --manifest.")
        return 1

    # Resolve cases
    case_paths = resolve_case_paths(args)
    if not case_paths and not args.generate:
        log.error("No full-case files found. Provide --case-paths, adjust --full-case-glob, or use --generate.")
        return 1

    # Pilot sampling
    if args.pilot and case_paths:
        case_paths = apply_pilot_sampling(case_paths, args.pilot, args.seed)

    # Output root
    if args.output_root:
        output_root = args.output_root.resolve()
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_root = (DEFAULT_OUTPUT_ROOT / ts).resolve()

    modes = args.modes
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": args.provider,
        "model": args.model,
        "modes": modes,
        "case_count": len(case_paths),
        "pilot": args.pilot,
        "seed": args.seed if args.pilot else None,
        "output_root": str(output_root),
        "case_ids": [p.stem for p in case_paths],
    }

    # Dry run
    if args.dry_run:
        print("=" * 60)
        print("NOHARM Eval Workflow — DRY RUN")
        print("=" * 60)
        print(f"Output root : {output_root}")
        print(f"Provider    : {args.provider}")
        print(f"Model       : {args.model or '(default)'}")
        print(f"Modes       : {', '.join(modes)} (baseline: {modes[0]})")
        print(f"Cases       : {len(case_paths)}")
        if args.pilot:
            print(f"Pilot       : {args.pilot} (seed={args.seed})")
        print()
        if args.generate:
            print("Step 1: GENERATE cases")
            print(f"  manifest: {args.manifest}")
            print()
        for i, mode in enumerate(modes):
            step = i + (2 if args.generate else 1)
            print(f"Step {step}: RUN harness [{mode}]")
            print(f"  output: {output_root / mode}")
            print()
        print(f"Step {len(modes) + (2 if args.generate else 1)}: BUILD comparison report")
        print(f"  workflow_comparison.json")
        print(f"  workflow_summary.txt")
        print()
        print("Selected cases:")
        for p in case_paths:
            print(f"  {p.stem}")
        return 0

    # --- Execute ---

    # Step: Generation
    if args.generate:
        log.info("Step: Running batch case generation...")
        rc = run_generation(args.manifest)
        if rc != 0:
            log.error("Generation failed (exit %d). Aborting.", rc)
            return 1
        # Re-resolve cases after generation
        case_paths = resolve_case_paths(args)
        if args.pilot and case_paths:
            case_paths = apply_pilot_sampling(case_paths, args.pilot, args.seed)
        metadata["case_count"] = len(case_paths)
        metadata["case_ids"] = [p.stem for p in case_paths]

    if not case_paths:
        log.error("No cases available for evaluation.")
        return 1

    # Step: Run harness for each mode
    mode_exit_codes: dict[str, int] = {}
    for mode in modes:
        mode_output = output_root / mode
        log.info("Step: Running harness [%s] → %s", mode, mode_output)
        rc = run_harness_for_mode(
            mode=mode,
            case_paths=case_paths,
            output_root=mode_output,
            provider=args.provider,
            model=args.model,
            max_retries=args.max_retries,
            timeout_sec=args.timeout_sec,
            harm_weights=args.harm_weights,
        )
        mode_exit_codes[mode] = rc
        if rc != 0:
            log.warning("Harness [%s] exited with code %d — continuing.", mode, rc)

    # Step: Load eval reports
    mode_results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        report_path = output_root / mode / "eval_report.json"
        report = load_eval_report(report_path)
        if report is not None:
            mode_results[mode] = report
        else:
            log.warning("No eval report for mode %s at %s", mode, report_path)
            mode_results[mode] = {}

    # Step: Build comparison
    comparison = build_comparison(
        mode_results=mode_results,
        modes=modes,
        metadata=metadata,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    comparison_path = output_root / "workflow_comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    log.info("Comparison written to %s", comparison_path)

    # Step: Build human-readable summary
    summary_text = build_summary_text(
        mode_results=mode_results,
        modes=modes,
        mode_exit_codes=mode_exit_codes,
        metadata=metadata,
    )
    summary_path = output_root / "workflow_summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")
    log.info("Summary written to %s", summary_path)

    # Print summary to stderr
    print(summary_text, file=sys.stderr)

    any_failed = any(rc != 0 for rc in mode_exit_codes.values())
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
