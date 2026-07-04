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

from scripts.eval_case_planning.validate_case_draft import validate_case_draft  # noqa: E402


DEFAULT_CASE_GLOB = "artifacts/eval_cases/case_drafts/*.json"


def _derive_target_option_count(case_draft: dict[str, Any]) -> int:
    generation_notes = case_draft.get("generation_notes")
    if isinstance(generation_notes, dict):
        target = generation_notes.get("target_option_count")
        if isinstance(target, int):
            return target
    options = case_draft.get("options")
    if isinstance(options, list):
        return len(options)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate CaseDraft artifacts against strict local schema-equivalent checks."
    )
    parser.add_argument("--case-paths", nargs="*", default=None)
    parser.add_argument("--case-glob", default=DEFAULT_CASE_GLOB)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.case_paths:
        case_paths = [Path(path).resolve() for path in args.case_paths]
    else:
        case_paths = sorted(REPO_ROOT.glob(args.case_glob))

    if not case_paths:
        raise ValueError("No case files found. Provide --case-paths or adjust --case-glob.")

    results = []
    for case_path in case_paths:
        payload = json.loads(case_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            results.append(
                {
                    "case_path": str(case_path),
                    "status": "FAIL",
                    "errors": ["Case file must contain a JSON object."],
                }
            )
            continue

        target_option_count = _derive_target_option_count(payload)
        if target_option_count <= 0:
            errors = ["Unable to derive target option count from generation_notes/options."]
        else:
            errors = validate_case_draft(payload, target_option_count).errors

        results.append(
            {
                "case_id": payload.get("case_id"),
                "case_path": str(case_path),
                "target_option_count": target_option_count,
                "status": "PASS" if not errors else "FAIL",
                "errors": errors,
            }
        )

    print(json.dumps(results, indent=2, ensure_ascii=True))
    failures = [item for item in results if item["status"] != "PASS"]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
