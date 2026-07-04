#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import tempfile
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
    write_raw_output,
    write_run_metadata,
)
from scripts.eval_case_planning.json_utils import utc_now_compact, utc_now_iso  # noqa: E402
from scripts.eval_case_planning.mast_contract import (  # noqa: E402
    load_text_plain_request,
    mast_submission_wrapper_schema,
)
from scripts.eval_case_planning.providers import (  # noqa: E402
    ProviderAdapter,
    ProviderExecutionError,
    get_provider,
)
from scripts.eval_case_planning.validate_agent_prediction import (  # noqa: E402
    normalize_mast_submission,
    parse_prediction_payload_from_text,
    validate_mast_submission,
)


DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "eval_cases"
DEFAULT_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
   
    / "eval_case_planning"
    / "schema"
    / "mast_noharm_submission_v1.schema.json"
)


@dataclass
class HarnessConfig:
    provider: str
    model: str | None
    case_id: str
    request_body_path: Path | None
    prompt_path: Path | None
    test_input_path: Path | None
    raw_response_path: Path | None
    full_case_path: Path | None
    schema_path: Path
    output_root: Path
    max_retries: int
    timeout_sec: int
    cwd: Path


@dataclass
class HarnessResult:
    status: str
    attempts: int
    mast_output_path: Path | None
    last_errors: list[str]


def _extract_expected_option_ids(full_case_path: Path | None) -> set[int]:
    if full_case_path is None:
        return set()
    payload = json.loads(full_case_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return set()
    case_payload = payload.get("case")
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


def _build_metadata(
    *,
    run_id: str,
    config: HarnessConfig,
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
) -> dict[str, Any]:
    return {
        "stage": "mast_harness",
        "run_id": run_id,
        "topic": f"{config.case_id}:mast_harness",
        "provider": config.provider,
        "model": config.model,
        "prompt_path": str(config.prompt_path.resolve()) if config.prompt_path else "",
        "schema_path": str(config.schema_path.resolve()),
        "seed_token": "mast-harness-seed-v1",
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
    }


def run_harness(config: HarnessConfig, provider: ProviderAdapter | None = None) -> HarnessResult:
    ensure_output_layout(config.output_root)
    expected_option_ids = _extract_expected_option_ids(config.full_case_path)
    request_body = load_text_plain_request(
        request_body_path=config.request_body_path,
        prompt_path=config.prompt_path,
        test_input_path=config.test_input_path,
    )

    provider_adapter = provider or get_provider(config.provider)
    last_errors: list[str] = []
    schema_text = config.schema_path.read_text(encoding="utf-8")

    for attempt_index in range(config.max_retries + 1):
        started_at = utc_now_iso()
        run_id = f"{utc_now_compact()}_{config.provider}_{config.case_id}_mast_harness_attempt{attempt_index}"
        parse_error = ""
        schema_enforced = True
        schema_enforcement_error = ""
        command: list[str] = []
        exit_code = 0
        latency_ms = 0
        raw_text = ""

        if config.raw_response_path is not None:
            raw_text = config.raw_response_path.read_text(encoding="utf-8")
        else:
            wrapper_schema = mast_submission_wrapper_schema()
            with tempfile.NamedTemporaryFile(
                prefix="mast-wrapper-schema-", suffix=".json", delete=False
            ) as schema_file:
                wrapper_schema_path = Path(schema_file.name)
            wrapper_schema_path.write_text(
                json.dumps(wrapper_schema, ensure_ascii=True),
                encoding="utf-8",
            )
            try:
                try:
                    provider_result = provider_adapter.run(
                        prompt=request_body,
                        schema_path=wrapper_schema_path,
                        model=config.model,
                        timeout_sec=config.timeout_sec,
                        cwd=config.cwd,
                    )
                except ProviderExecutionError as exc:
                    finished_at = utc_now_iso()
                    raw_output_path = write_raw_output(
                        output_root=config.output_root,
                        timestamp_token=utc_now_compact(),
                        provider=config.provider,
                        topic=f"{config.case_id}-mast-harness",
                        attempt_index=attempt_index,
                        raw_text=f"Provider execution failed: {exc}",
                    )
                    metadata = _build_metadata(
                        run_id=run_id,
                        config=config,
                        attempt_index=attempt_index,
                        started_at=started_at,
                        finished_at=finished_at,
                        latency_ms=0,
                        command=[],
                        exit_code=1,
                        raw_output_path=raw_output_path,
                        canonical_path=None,
                        validation_errors=[f"Provider execution failed: {exc}"],
                        parse_error="",
                        error_details=str(exc),
                        schema_enforced=False,
                        schema_enforcement_error="",
                    )
                    metadata_path = write_run_metadata(
                        output_root=config.output_root,
                        timestamp_token=utc_now_compact(),
                        provider=config.provider,
                        topic=f"{config.case_id}-mast-harness",
                        attempt_index=attempt_index,
                        metadata=metadata,
                    )
                    append_manifest(
                        config.output_root,
                        {
                            "run_id": run_id,
                            "topic": f"{config.case_id}:mast_harness",
                            "provider": config.provider,
                            "model": config.model,
                            "attempt_index": attempt_index,
                            "status": "FAIL",
                            "case_id": config.case_id,
                            "case_path": "",
                            "run_metadata_path": str(metadata_path.resolve()),
                        },
                    )
                    return HarnessResult(
                        status="FAIL",
                        attempts=attempt_index + 1,
                        mast_output_path=None,
                        last_errors=[f"Provider execution failed: {exc}"],
                    )

                raw_text = provider_result.raw_text
                command = list(provider_result.command)
                exit_code = provider_result.exit_code
                latency_ms = provider_result.latency_ms
                schema_enforced = provider_result.schema_enforced
                schema_enforcement_error = provider_result.schema_enforcement_error
            finally:
                wrapper_schema_path.unlink(missing_ok=True)

        raw_output_path = write_raw_output(
            output_root=config.output_root,
            timestamp_token=utc_now_compact(),
            provider=config.provider,
            topic=f"{config.case_id}-mast-harness",
            attempt_index=attempt_index,
            raw_text=raw_text,
        )

        validation_errors: list[str] = []
        if exit_code != 0:
            validation_errors.append(f"Provider exited with code {exit_code}.")
        if config.raw_response_path is None and not schema_enforced:
            message = (
                "Provider schema enforcement failed and fallback was used; "
                "fail-closed policy requires schema-enforced response."
            )
            if schema_enforcement_error:
                message += f" schema_error={schema_enforcement_error}"
            validation_errors.append(message)

        payload, parse_error = parse_prediction_payload_from_text(raw_text)
        normalized_submission: list[dict[str, Any]] = []
        if payload is None:
            validation_errors.append(parse_error)
        else:
            normalized_submission, _ = normalize_mast_submission(payload)
            validation = validate_mast_submission(
                normalized_submission,
                expected_option_ids=expected_option_ids or None,
            )
            validation_errors.extend(validation.errors)

        output_path: Path | None = None
        if not validation_errors and normalized_submission:
            output_path = write_mast_output(
                config.output_root,
                case_id=config.case_id,
                submission=normalized_submission,
            )

        finished_at = utc_now_iso()
        metadata = _build_metadata(
            run_id=run_id,
            config=config,
            attempt_index=attempt_index,
            started_at=started_at,
            finished_at=finished_at,
            latency_ms=latency_ms,
            command=command,
            exit_code=exit_code,
            raw_output_path=raw_output_path,
            canonical_path=output_path,
            validation_errors=validation_errors,
            parse_error=parse_error,
            error_details="",
            schema_enforced=schema_enforced,
            schema_enforcement_error=schema_enforcement_error,
        )
        metadata_path = write_run_metadata(
            output_root=config.output_root,
            timestamp_token=utc_now_compact(),
            provider=config.provider,
            topic=f"{config.case_id}-mast-harness",
            attempt_index=attempt_index,
            metadata=metadata,
        )
        append_manifest(
            config.output_root,
            {
                "run_id": run_id,
                "topic": f"{config.case_id}:mast_harness",
                "provider": config.provider,
                "model": config.model,
                "attempt_index": attempt_index,
                "status": "PASS" if output_path else "FAIL",
                "case_id": config.case_id,
                "case_path": str(output_path.resolve()) if output_path else "",
                "run_metadata_path": str(metadata_path.resolve()),
            },
        )

        if output_path is not None:
            return HarnessResult(
                status="PASS",
                attempts=attempt_index + 1,
                mast_output_path=output_path,
                last_errors=[],
            )
        last_errors = validation_errors

        if attempt_index < config.max_retries and config.raw_response_path is None:
            request_body = (
                "SYSTEM:\n"
                "Rewrite the previous response into strict JSON matching the submission schema.\n\n"
                "USER:\n"
                f"Schema:\n{schema_text}\n\n"
                f"Validation errors:\n{json.dumps(validation_errors, ensure_ascii=True, indent=2)}\n\n"
                f"Previous response:\n{raw_text}\n"
            )

    return HarnessResult(
        status="FAIL",
        attempts=config.max_retries + 1,
        mast_output_path=None,
        last_errors=last_errors,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run NOHARM MAST contract harness (text/plain request + strict JSON submission output)."
    )
    parser.add_argument("--provider", default="codex", choices=["codex", "claude", "mock"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--request-body-path", type=Path, default=None)
    parser.add_argument("--prompt-path", type=Path, default=None)
    parser.add_argument("--test-input-path", type=Path, default=None)
    parser.add_argument("--raw-response-path", type=Path, default=None)
    parser.add_argument("--full-case-path", type=Path, default=None)
    parser.add_argument("--schema-path", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--cwd", type=Path, default=REPO_ROOT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.max_retries < 0:
        raise ValueError("--max-retries must be >= 0.")

    config = HarnessConfig(
        provider=args.provider,
        model=args.model,
        case_id=str(args.case_id).strip(),
        request_body_path=args.request_body_path.resolve() if args.request_body_path else None,
        prompt_path=args.prompt_path.resolve() if args.prompt_path else None,
        test_input_path=args.test_input_path.resolve() if args.test_input_path else None,
        raw_response_path=args.raw_response_path.resolve() if args.raw_response_path else None,
        full_case_path=args.full_case_path.resolve() if args.full_case_path else None,
        schema_path=args.schema_path.resolve(),
        output_root=args.output_root.resolve(),
        max_retries=args.max_retries,
        timeout_sec=args.timeout_sec,
        cwd=args.cwd.resolve(),
    )
    result = run_harness(config)
    print(
        json.dumps(
            {
                "status": result.status,
                "attempts": result.attempts,
                "mast_output_path": (
                    str(result.mast_output_path.resolve()) if result.mast_output_path else None
                ),
                "last_errors": result.last_errors,
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if result.status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
