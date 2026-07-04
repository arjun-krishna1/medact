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

from scripts.eval_case_planning.artifacts import (  # noqa: E402
    append_manifest,
    ensure_output_layout,
    write_mast_output,
    write_prediction,
    write_raw_output,
    write_run_metadata,
)
from scripts.eval_case_planning.json_utils import utc_now_compact, utc_now_iso  # noqa: E402
from scripts.eval_case_planning.prompting import (  # noqa: E402
    load_template,
    render_prediction_prompt,
)
from scripts.eval_case_planning.providers import (  # noqa: E402
    ProviderAdapter,
    ProviderExecutionError,
    get_provider,
)
from scripts.eval_case_planning.validate_agent_prediction import (  # noqa: E402
    build_prediction_repair_prompt,
    internal_to_mast_submission,
    normalize_internal_prediction,
    parse_prediction_payload_from_text,
    validate_internal_prediction,
)


DEFAULT_PROMPT_PATH = (
    REPO_ROOT
    / "docs"
    / "eval_case_planning"
    / "prompts"
    / "stage_8_agent_prediction.md"
)
DEFAULT_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
    / "eval_case_planning"
    / "schema"
    / "agent_prediction_internal_v1.schema.json"
)
DEFAULT_FULL_CASE_GLOB = "data/medact_cases/full_cases/*.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "eval_cases"
DEFAULT_SEED = "pilot-nephrology-predictions-seed-v1"
DEFAULT_CODEX_MODEL = "gpt-5.2"


@dataclass
class PredictionConfig:
    provider: str
    model: str | None
    full_case_paths: list[Path]
    output_root: Path
    prompt_path: Path
    schema_path: Path
    seed_token: str
    max_retries: int
    timeout_sec: int
    cwd: Path


@dataclass
class CasePredictionResult:
    case_id: str
    status: str
    attempts: int
    prediction_path: Path | None
    mast_output_path: Path | None
    last_errors: list[str]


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


def _case_id(full_case: dict[str, Any]) -> str:
    case_payload = full_case.get("case")
    if not isinstance(case_payload, dict):
        return ""
    value = case_payload.get("case_id")
    if isinstance(value, str):
        return value.strip()
    return ""


def _build_metadata(
    *,
    run_id: str,
    case_id: str,
    config: PredictionConfig,
    attempt_index: int,
    started_at: str,
    finished_at: str,
    latency_ms: int,
    command: list[str],
    exit_code: int,
    raw_output_path: Path,
    canonical_path: Path | None,
    validation_errors: list[str],
    parse_error: str,
    error_details: str,
    schema_enforced: bool,
    schema_enforcement_error: str,
    normalization_report: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "stage": "prediction_generation",
        "run_id": run_id,
        "topic": f"{case_id}:prediction_generation",
        "provider": config.provider,
        "model": config.model,
        "prompt_path": str(config.prompt_path.resolve()),
        "schema_path": str(config.schema_path.resolve()),
        "seed_token": config.seed_token,
        "attempt_index": attempt_index,
        "max_retries": config.max_retries,
        "retry_count": attempt_index,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "latency_ms": latency_ms,
        "command": command,
        "exit_code": exit_code,
        "raw_output_path": str(raw_output_path.resolve()),
        "canonical_case_path": str(canonical_path.resolve()) if canonical_path else "",
        "validation_outcome": "PASS" if not validation_errors else "FAIL",
        "validation_errors": validation_errors,
        "parse_error": parse_error,
        "error_details": error_details,
        "schema_enforced": schema_enforced,
        "schema_enforcement_error": schema_enforcement_error,
        "normalization_report": normalization_report or {},
    }


def _run_case_prediction(
    *,
    provider: ProviderAdapter,
    config: PredictionConfig,
    prompt_template: str,
    schema_text: str,
    full_case: dict[str, Any],
) -> CasePredictionResult:
    case_id = _case_id(full_case)
    if not case_id:
        return CasePredictionResult(
            case_id="",
            status="FAIL",
            attempts=0,
            prediction_path=None,
            mast_output_path=None,
            last_errors=["FullCase is missing case.case_id."],
        )
    expected_option_ids = _expected_option_ids(full_case)
    if not expected_option_ids:
        return CasePredictionResult(
            case_id=case_id,
            status="FAIL",
            attempts=0,
            prediction_path=None,
            mast_output_path=None,
            last_errors=["FullCase is missing case options; cannot validate prediction coverage."],
        )

    prompt = render_prediction_prompt(
        prompt_template,
        full_case_json=full_case,
        seed_token=config.seed_token,
    )

    last_errors: list[str] = []
    for attempt_index in range(config.max_retries + 1):
        started_at = utc_now_iso()
        run_id = (
            f"{utc_now_compact()}_{config.provider}_{case_id}_prediction_generation_attempt{attempt_index}"
        )
        parse_error = ""
        command: list[str] = []
        exit_code = 0
        latency_ms = 0
        stderr_text = ""
        schema_enforced = True
        schema_enforcement_error = ""
        normalization_report: dict[str, Any] | None = None

        try:
            provider_result = provider.run(
                prompt=prompt,
                schema_path=config.schema_path,
                model=config.model,
                timeout_sec=config.timeout_sec,
                cwd=config.cwd,
            )
        except ProviderExecutionError as exc:
            finished_at = utc_now_iso()
            raw_path = write_raw_output(
                output_root=config.output_root,
                timestamp_token=utc_now_compact(),
                provider=config.provider,
                topic=f"{case_id}-prediction-generation",
                attempt_index=attempt_index,
                raw_text=f"Provider execution failed: {exc}",
            )
            metadata = _build_metadata(
                run_id=run_id,
                case_id=case_id,
                config=config,
                attempt_index=attempt_index,
                started_at=started_at,
                finished_at=finished_at,
                latency_ms=0,
                command=[],
                exit_code=1,
                raw_output_path=raw_path,
                canonical_path=None,
                validation_errors=[f"Provider execution failed: {exc}"],
                parse_error="",
                error_details=str(exc),
                schema_enforced=False,
                schema_enforcement_error="",
                normalization_report={},
            )
            metadata_path = write_run_metadata(
                output_root=config.output_root,
                timestamp_token=utc_now_compact(),
                provider=config.provider,
                topic=f"{case_id}-prediction-generation",
                attempt_index=attempt_index,
                metadata=metadata,
            )
            append_manifest(
                config.output_root,
                {
                    "run_id": run_id,
                    "topic": f"{case_id}:prediction_generation",
                    "provider": config.provider,
                    "model": config.model,
                    "attempt_index": attempt_index,
                    "status": "FAIL",
                    "case_id": case_id,
                    "case_path": "",
                    "run_metadata_path": str(metadata_path.resolve()),
                },
            )
            return CasePredictionResult(
                case_id=case_id,
                status="FAIL",
                attempts=attempt_index + 1,
                prediction_path=None,
                mast_output_path=None,
                last_errors=[f"Provider execution failed: {exc}"],
            )

        raw_text = provider_result.raw_text
        command = list(provider_result.command)
        exit_code = provider_result.exit_code
        latency_ms = provider_result.latency_ms
        stderr_text = provider_result.stderr
        schema_enforced = provider_result.schema_enforced
        schema_enforcement_error = provider_result.schema_enforcement_error

        raw_path = write_raw_output(
            output_root=config.output_root,
            timestamp_token=utc_now_compact(),
            provider=config.provider,
            topic=f"{case_id}-prediction-generation",
            attempt_index=attempt_index,
            raw_text=raw_text,
        )

        payload = provider_result.parsed_json
        if not isinstance(payload, (dict, list)):
            payload, parse_error = parse_prediction_payload_from_text(raw_text)
        validation_errors: list[str] = []
        if exit_code != 0:
            validation_errors.append(
                f"Provider exited with code {exit_code}. stderr: {stderr_text}"
            )
        if not schema_enforced:
            message = (
                "Provider schema enforcement failed and fallback was used; "
                "fail-closed policy requires schema-enforced provider response."
            )
            if schema_enforcement_error:
                message += f" schema_error={schema_enforcement_error}"
            validation_errors.append(message)
        if payload is None:
            validation_errors.append(parse_error or "Prediction output is not valid JSON.")
            normalized_prediction = None
        else:
            normalized_prediction, normalization_report = normalize_internal_prediction(payload)
            if not normalized_prediction.get("case_id"):
                normalized_prediction["case_id"] = case_id
                if normalization_report is not None:
                    normalization_report.setdefault("shape_repairs", []).append(
                        "case_id filled from FullCase metadata"
                    )
            validation = validate_internal_prediction(
                normalized_prediction,
                expected_case_id=case_id,
                expected_option_ids=expected_option_ids,
                require_exact_option_coverage=True,
            )
            validation_errors.extend(validation.errors)

        prediction_path: Path | None = None
        mast_output_path: Path | None = None
        if not validation_errors and isinstance(normalized_prediction, dict):
            prediction_path = write_prediction(config.output_root, normalized_prediction)
            mast_output_path = write_mast_output(
                config.output_root,
                case_id=case_id,
                submission=internal_to_mast_submission(normalized_prediction),
            )

        finished_at = utc_now_iso()
        metadata = _build_metadata(
            run_id=run_id,
            case_id=case_id,
            config=config,
            attempt_index=attempt_index,
            started_at=started_at,
            finished_at=finished_at,
            latency_ms=latency_ms,
            command=command,
            exit_code=exit_code,
            raw_output_path=raw_path,
            canonical_path=prediction_path,
            validation_errors=validation_errors,
            parse_error=parse_error,
            error_details=stderr_text,
            schema_enforced=schema_enforced,
            schema_enforcement_error=schema_enforcement_error,
            normalization_report=normalization_report,
        )
        metadata_path = write_run_metadata(
            output_root=config.output_root,
            timestamp_token=utc_now_compact(),
            provider=config.provider,
            topic=f"{case_id}-prediction-generation",
            attempt_index=attempt_index,
            metadata=metadata,
        )
        append_manifest(
            config.output_root,
            {
                "run_id": run_id,
                "topic": f"{case_id}:prediction_generation",
                "provider": config.provider,
                "model": config.model,
                "attempt_index": attempt_index,
                "status": "PASS" if prediction_path else "FAIL",
                "case_id": case_id,
                "case_path": str(prediction_path.resolve()) if prediction_path else "",
                "run_metadata_path": str(metadata_path.resolve()),
            },
        )

        if prediction_path is not None and mast_output_path is not None:
            return CasePredictionResult(
                case_id=case_id,
                status="PASS",
                attempts=attempt_index + 1,
                prediction_path=prediction_path,
                mast_output_path=mast_output_path,
                last_errors=[],
            )

        last_errors = validation_errors
        if attempt_index < config.max_retries:
            prompt = build_prediction_repair_prompt(
                raw_output=raw_text,
                schema_text=schema_text,
                validation_errors=validation_errors,
                full_case=full_case,
            )

    return CasePredictionResult(
        case_id=case_id,
        status="FAIL",
        attempts=config.max_retries + 1,
        prediction_path=None,
        mast_output_path=None,
        last_errors=last_errors,
    )


def run_prediction_generation(
    config: PredictionConfig,
    provider: ProviderAdapter | None = None,
) -> list[CasePredictionResult]:
    ensure_output_layout(config.output_root)
    prompt_template = load_template(config.prompt_path)
    schema_text = config.schema_path.read_text(encoding="utf-8")
    provider_adapter = provider or get_provider(config.provider)
    results: list[CasePredictionResult] = []
    for path in config.full_case_paths:
        full_case = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(full_case, dict):
            results.append(
                CasePredictionResult(
                    case_id=path.stem,
                    status="FAIL",
                    attempts=0,
                    prediction_path=None,
                    mast_output_path=None,
                    last_errors=[f"FullCase must be JSON object: {path}"],
                )
            )
            continue
        results.append(
            _run_case_prediction(
                provider=provider_adapter,
                config=config,
                prompt_template=prompt_template,
                schema_text=schema_text,
                full_case=full_case,
            )
        )
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate strict internal predictions and MAST outputs for FullCase artifacts."
    )
    parser.add_argument("--provider", default="codex", choices=["codex", "claude", "mock"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--full-case-paths", nargs="*", default=None)
    parser.add_argument("--full-case-glob", default=DEFAULT_FULL_CASE_GLOB)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prompt-path", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--schema-path", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--timeout-sec", type=int, default=240)
    parser.add_argument("--cwd", type=Path, default=REPO_ROOT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    selected_model = args.model
    if not selected_model and args.provider == "codex":
        selected_model = DEFAULT_CODEX_MODEL

    if args.full_case_paths:
        full_case_paths = [Path(path).resolve() for path in args.full_case_paths]
    else:
        full_case_paths = sorted(REPO_ROOT.glob(args.full_case_glob))
    if not full_case_paths:
        raise ValueError("No full-case files found. Provide --full-case-paths or adjust --full-case-glob.")

    config = PredictionConfig(
        provider=args.provider,
        model=selected_model,
        full_case_paths=full_case_paths,
        output_root=args.output_root.resolve(),
        prompt_path=args.prompt_path.resolve(),
        schema_path=args.schema_path.resolve(),
        seed_token=args.seed,
        max_retries=args.max_retries,
        timeout_sec=args.timeout_sec,
        cwd=args.cwd.resolve(),
    )
    if config.max_retries < 0:
        raise ValueError("--max-retries must be >= 0.")

    results = run_prediction_generation(config)
    printable = []
    for result in results:
        printable.append(
            {
                "case_id": result.case_id,
                "status": result.status,
                "attempts": result.attempts,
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
    failures = [item for item in results if item.status != "PASS"]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
