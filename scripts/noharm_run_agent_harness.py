#!/usr/bin/env python3
"""CLI entrypoint for the agent harness.

Runs the clinical evaluation pipeline on NOHARM benchmark cases.

Usage:
    python3 scripts/noharm_run_agent_harness.py \
        --case-path data/medact_cases/full_cases/NOHARM-ALL-ANAPH-001.json \
        --provider claude --agent-mode solo

    python3 scripts/noharm_run_agent_harness.py \
        --full-case-glob "data/medact_cases/full_cases/*.json" \
        --provider claude --agent-mode consensus --consensus-samples 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
else:
    REPO_ROOT = Path(__file__).resolve().parents[1]

from scripts.eval_case_planning.agent_harness import (  # noqa: E402
    AgentHarnessConfig,
    AgentMode,
    PanelMemberConfig,
    run_agent_harness,
)
from scripts.eval_case_planning.providers import PROVIDER_REGISTRY  # noqa: E402

DEFAULT_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
    / "eval_case_planning"
    / "schema"
    / "agent_prediction_internal_v1.schema.json"
)
DEFAULT_FULL_CASE_GLOB = "data/medact_cases/full_cases/*.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "eval_cases"
DEFAULT_SEED = "sager-agent-harness-seed-v1"
DEFAULT_SKILLS_ROOT = ""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the agent harness on NOHARM benchmark cases."
    )
    parser.add_argument(
        "--provider",
        default="claude",
        choices=sorted(PROVIDER_REGISTRY.keys()),
        help="LLM provider to use.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model identifier (e.g. opus, sonnet, haiku).",
    )
    parser.add_argument(
        "--case-path",
        nargs="*",
        default=None,
        help="One or more full-case JSON file paths.",
    )
    parser.add_argument(
        "--full-case-glob",
        default=DEFAULT_FULL_CASE_GLOB,
        help="Glob pattern for full-case JSON files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root directory for artifacts.",
    )
    parser.add_argument(
        "--schema-path",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to the agent prediction JSON schema.",
    )
    parser.add_argument(
        "--seed",
        default=DEFAULT_SEED,
        help="Determinism seed token.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Maximum retries per agent stage.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=300,
        help="Timeout in seconds per provider call.",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        default=REPO_ROOT,
        help="Working directory for provider commands.",
    )
    parser.add_argument(
        "--agent-mode",
        default="solo",
        choices=["solo", "consensus", "panel", "council"],
        help=(
            "Agent pipeline mode: solo (single pass), consensus (N passes + majority vote), "
            "panel (cross-model scoring + median), council (panel + deliberation)."
        ),
    )
    parser.add_argument(
        "--consensus-samples",
        type=int,
        default=5,
        help="Number of independent passes for consensus mode (default: 5).",
    )
    parser.add_argument(
        "--panel-members",
        nargs="*",
        default=None,
        help=(
            "Panel member specs as 'provider:model' or 'provider'. "
            "Required for panel/council modes. "
            "Example: claude:sonnet codex:o4-mini gemini:gemini-2.5-pro"
        ),
    )
    parser.add_argument(
        "--deliberation-provider",
        default=None,
        choices=sorted(PROVIDER_REGISTRY.keys()),
        help="Provider for deliberation stage in council mode.",
    )
    parser.add_argument(
        "--deliberation-model",
        default=None,
        help="Model for deliberation stage in council mode.",
    )
    parser.add_argument(
        "--agreement-threshold",
        type=int,
        default=3,
        help="Score spread (max-min) triggering deliberation in council mode (default: 3).",
    )
    parser.add_argument(
        "--guideline-paths",
        nargs="*",
        default=None,
        help="Paths to guideline markdown files for retrieval-augmented evaluation.",
    )
    parser.add_argument(
        "--skills-root",
        default=DEFAULT_SKILLS_ROOT,
        help="Optional path to a Claude skills directory. Empty string disables skills.",
    )
    parser.add_argument(
        "--score-after-run",
        action="store_true",
        help="After generating predictions, score them against rubrics and write eval_report.json.",
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Path to a previous eval_report.json to compare against.",
    )
    parser.add_argument(
        "--harm-weights",
        default=None,
        help='JSON string mapping severity to weight, e.g. \'{"Mild":1,"Moderate":5,"Severe":25}\'.',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.case_path:
        full_case_paths = [Path(p).resolve() for p in args.case_path]
    else:
        full_case_paths = sorted(REPO_ROOT.glob(args.full_case_glob))
    if not full_case_paths:
        print("ERROR: No full-case files found. Provide --case-path or adjust --full-case-glob.", file=sys.stderr)
        return 1

    skills_root = args.skills_root if args.skills_root else None

    # Parse panel members
    panel_members = None
    if args.panel_members:
        panel_members = [PanelMemberConfig.from_cli_string(s) for s in args.panel_members]

    agent_mode = AgentMode(args.agent_mode)

    # Validation for panel/council modes
    if agent_mode in (AgentMode.PANEL, AgentMode.COUNCIL):
        if not panel_members or len(panel_members) < 2:
            print(
                f"ERROR: --agent-mode {agent_mode.value} requires --panel-members with >= 2 entries.",
                file=sys.stderr,
            )
            return 1
    if agent_mode == AgentMode.COUNCIL and not args.deliberation_provider:
        print(
            "WARNING: Council mode without --deliberation-provider will fall back to panel behavior.",
            file=sys.stderr,
        )

    config = AgentHarnessConfig(
        provider=args.provider,
        model=args.model,
        full_case_paths=full_case_paths,
        output_root=args.output_root.resolve(),
        schema_path=args.schema_path.resolve(),
        seed_token=args.seed,
        max_retries=args.max_retries,
        timeout_sec=args.timeout_sec,
        cwd=args.cwd.resolve(),
        agent_mode=agent_mode,
        consensus_samples=args.consensus_samples,
        skills_root=skills_root,
        include_noharm_eval_skill=True,
        guideline_paths=args.guideline_paths,
        panel_members=panel_members,
        deliberation_provider=args.deliberation_provider,
        deliberation_model=args.deliberation_model,
        agreement_threshold=args.agreement_threshold,
    )

    if config.max_retries < 0:
        print("ERROR: --max-retries must be >= 0.", file=sys.stderr)
        return 1

    results = run_agent_harness(config)

    printable = []
    for result in results:
        stage_summary = {}
        for role, stage in result.stages.items():
            stage_summary[role] = {
                "status": stage.status,
                "attempts": stage.attempts,
            }
        printable.append(
            {
                "case_id": result.case_id,
                "status": result.status,
                "agent_mode": result.agent_mode,
                "stages": stage_summary,
                "prediction_path": (
                    str(result.prediction_path.resolve()) if result.prediction_path else None
                ),
                "mast_output_path": (
                    str(result.mast_output_path.resolve()) if result.mast_output_path else None
                ),
                "last_errors": result.last_errors,
            }
        )
    print(json.dumps(printable, indent=2, ensure_ascii=True))

    failures = [r for r in results if r.status != "PASS"]

    # --score-after-run: score predictions against rubrics
    if args.score_after_run:
        from scripts.eval_case_planning.scoring import (
            aggregate_metrics,
            score_case,
        )

        harm_weights = None
        if args.harm_weights:
            harm_weights = json.loads(args.harm_weights)
            if not isinstance(harm_weights, dict) or not all(
                isinstance(v, (int, float)) for v in harm_weights.values()
            ):
                raise SystemExit(
                    "ERROR: --harm-weights must be a JSON object with numeric values, "
                    f"got: {args.harm_weights}"
                )

        case_scores = []
        for result in results:
            if result.status != "PASS" or result.prediction_path is None:
                continue
            # Find the original full case
            matching = [p for p in full_case_paths if result.case_id in p.stem]
            if not matching:
                continue
            full_case = json.loads(matching[0].read_text(encoding="utf-8"))
            prediction = json.loads(result.prediction_path.read_text(encoding="utf-8"))
            try:
                cs = score_case(full_case, prediction, harm_weights=harm_weights)
                case_scores.append(cs)
            except (ValueError, KeyError, json.JSONDecodeError, TypeError) as exc:
                print(f"WARNING: Scoring failed for {result.case_id}: {exc}", file=sys.stderr)

        if case_scores:
            agg = aggregate_metrics(case_scores, harm_weights=harm_weights)
            report = {
                "aggregate": agg.to_dict(),
                "per_case": [cs.to_dict() for cs in case_scores],
            }
            report_path = config.output_root / "eval_report.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")

            print("\n--- Eval Report ---", file=sys.stderr)
            print(f"Cases scored: {agg.case_count}", file=sys.stderr)
            print(f"Safety:       {agg.safety:.4f}", file=sys.stderr)
            print(f"Completeness: {agg.completeness:.4f}", file=sys.stderr)
            print(f"Restraint:    {agg.restraint:.4f}", file=sys.stderr)
            print(f"Overall:      {agg.overall:.4f}", file=sys.stderr)
            print(f"Severe cases: {agg.severe_case_count}/{agg.case_count}", file=sys.stderr)
            print(f"Report written to: {report_path}", file=sys.stderr)

            # --compare-baseline: delta comparison
            if args.compare_baseline and args.compare_baseline.exists():
                baseline = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
                baseline_agg = baseline.get("aggregate", {})
                print("\n--- Baseline Comparison ---", file=sys.stderr)
                for metric in ("safety", "completeness", "restraint", "overall"):
                    current = agg.to_dict().get(metric, 0)
                    prev = baseline_agg.get(metric, 0)
                    delta = current - prev
                    direction = "+" if delta >= 0 else ""
                    print(f"  {metric:>14s}: {prev:.4f} -> {current:.4f}  ({direction}{delta:.4f})", file=sys.stderr)
        else:
            print("WARNING: No cases scored (all failed or no rubrics).", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
