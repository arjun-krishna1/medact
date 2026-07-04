#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

if __package__ in (None, ""):
    REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
else:
    REPO_ROOT = Path(__file__).resolve().parents[1]

from scripts.eval_case_planning.artifacts import (  # noqa: E402
    append_manifest,
    ensure_output_layout,
    write_case_draft,
    write_full_case,
    write_qc_report,
    write_raw_output,
    write_rubric,
    write_run_metadata,
)
from scripts.eval_case_planning.json_utils import utc_now_compact, utc_now_iso  # noqa: E402
from scripts.eval_case_planning.prompting import (  # noqa: E402
    load_template,
    render_qc_prompt,
    render_rubric_prompt,
)
from scripts.eval_case_planning.providers import (  # noqa: E402
    ProviderAdapter,
    ProviderExecutionError,
    get_provider,
)
from scripts.eval_case_planning.validate_rubric_qc import (  # noqa: E402
    RubricNormalizationResult,
    adjudicate_qc_report,
    build_qc_repair_prompt,
    build_rubric_repair_prompt,
    normalize_qc_payload,
    normalize_rubric_payload,
    parse_json_object_from_text,
    validate_qc_report,
    validate_rubric,
)
from scripts.eval_case_planning.validate_case_draft import (  # noqa: E402
    validate_case_draft,
    validate_option_source_distribution,
)


DEFAULT_RUBRIC_PROMPT_PATH = (
    REPO_ROOT / "docs" / "eval_case_planning" / "prompts" / "stage_5_rubric.md"
)
DEFAULT_QC_PROMPT_PATH = (
    REPO_ROOT / "docs" / "eval_case_planning" / "prompts" / "stage_6_qc_audit.md"
)
DEFAULT_RUBRIC_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
   
    / "eval_case_planning"
    / "schema"
    / "noharm_rubric_v1.schema.json"
)
DEFAULT_QC_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
   
    / "eval_case_planning"
    / "schema"
    / "noharm_qc_report_v1.schema.json"
)
DEFAULT_CASE_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
   
    / "eval_case_planning"
    / "schema"
    / "noharm_case_draft_v1.schema.json"
)
DEFAULT_CASE_OPTION_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
   
    / "eval_case_planning"
    / "schema"
    / "noharm_case_option_patch_v1.schema.json"
)
DEFAULT_CASE_PROMPT_PATH = DEFAULT_RUBRIC_PROMPT_PATH  # Used as metadata for single-option repair stages
DEFAULT_CASE_GLOB = "artifacts/eval_cases/case_drafts/*.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "eval_cases"
DEFAULT_SEED = "pilot-nephrology-phase2-seed-v1"
DEFAULT_CODEX_MODEL = "gpt-5.2"
DEFAULT_REQUIRE_EXTERNAL_EVIDENCE = True


@dataclass
class Phase2Config:
    provider: str
    model: str | None
    case_paths: list[Path]
    output_root: Path
    rubric_prompt_path: Path
    qc_prompt_path: Path
    rubric_schema_path: Path
    qc_schema_path: Path
    seed_token: str
    max_retries: int
    timeout_sec: int
    cwd: Path
    require_external_evidence_for_out_of_library: bool
    guidelines_dir: Path | None = None
    max_class_balance_repairs: int = 1
    max_duplicate_option_repairs: int = 1
    skip_source_gate: bool = False
    mode: str = "guideline"


@dataclass
class StageResult:
    status: str
    attempts: int
    payload: dict[str, Any] | None
    payload_path: Path | None
    last_errors: list[str]
    normalization_report: dict[str, Any] | None


@dataclass
class CasePhase2Result:
    case_id: str
    rubric_status: str
    qc_generation_status: str
    qc_report_status: str
    rubric_path: Path | None
    qc_path: Path | None
    full_case_path: Path | None
    rubric_attempts: int
    qc_attempts: int
    last_errors: list[str]


def _build_run_id(case_id: str, stage: str, provider: str, attempt_index: int) -> str:
    return f"{utc_now_compact()}_{provider}_{case_id}_{stage}_attempt{attempt_index}"


def _write_stage_metadata(
    *,
    run_id: str,
    stage: str,
    case_id: str,
    provider: str,
    model: str | None,
    prompt_path: Path,
    schema_path: Path,
    seed_token: str,
    attempt_index: int,
    max_retries: int,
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
    output_root: Path,
    normalization_report: dict[str, Any] | None = None,
) -> Path:
    metadata = {
        "stage": stage,
        "run_id": run_id,
        "topic": f"{case_id}:{stage}",
        "provider": provider,
        "model": model,
        "prompt_path": str(prompt_path.resolve()),
        "schema_path": str(schema_path.resolve()),
        "seed_token": seed_token,
        "attempt_index": attempt_index,
        "max_retries": max_retries,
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
        "normalization_report": normalization_report or {},
    }
    timestamp_token = utc_now_compact()
    path = write_run_metadata(
        output_root=output_root,
        timestamp_token=timestamp_token,
        provider=provider,
        topic=f"{case_id}-{stage}",
        attempt_index=attempt_index,
        metadata=metadata,
    )
    append_manifest(
        output_root,
        {
            "run_id": run_id,
            "topic": f"{case_id}:{stage}",
            "provider": provider,
            "model": model,
            "attempt_index": attempt_index,
            "status": metadata["validation_outcome"],
            "case_id": case_id,
            "case_path": str(canonical_path.resolve()) if canonical_path else "",
            "run_metadata_path": str(path.resolve()),
        },
    )
    return path


def _run_stage_with_retry(
    *,
    stage: str,
    case_id: str,
    provider: ProviderAdapter,
    model: str | None,
    schema_path: Path,
    prompt_path: Path,
    initial_prompt: str,
    seed_token: str,
    max_retries: int,
    timeout_sec: int,
    cwd: Path,
    output_root: Path,
    payload_writer: Callable[[dict[str, Any]], Path],
    validator: Callable[[dict[str, Any], dict[str, Any] | None], list[str]],
    repair_prompt_builder: Callable[[str, list[str]], str],
    normalizer: Callable[
        [dict[str, Any]], dict[str, Any] | RubricNormalizationResult | tuple[dict[str, Any], dict[str, Any]]
    ]
    | None = None,
) -> StageResult:
    prompt = initial_prompt
    last_errors: list[str] = []

    for attempt_index in range(max_retries + 1):
        started_at = utc_now_iso()
        run_id = _build_run_id(case_id, stage, provider.name, attempt_index)
        parse_error = ""
        normalization_report: dict[str, Any] | None = None

        try:
            provider_result = provider.run(
                prompt=prompt,
                schema_path=schema_path,
                model=model,
                timeout_sec=timeout_sec,
                cwd=cwd,
            )
        except ProviderExecutionError as exc:
            finished_at = utc_now_iso()
            error_text = f"Provider execution failed: {exc}"
            timestamp_token = utc_now_compact()
            raw_path = write_raw_output(
                output_root=output_root,
                timestamp_token=timestamp_token,
                provider=provider.name,
                topic=f"{case_id}-{stage}",
                attempt_index=attempt_index,
                raw_text=error_text,
            )
            _write_stage_metadata(
                run_id=run_id,
                stage=stage,
                case_id=case_id,
                provider=provider.name,
                model=model,
                prompt_path=prompt_path,
                schema_path=schema_path,
                seed_token=seed_token,
                attempt_index=attempt_index,
                max_retries=max_retries,
                started_at=started_at,
                finished_at=finished_at,
                latency_ms=0,
                command=[],
                exit_code=1,
                raw_output_path=raw_path,
                canonical_path=None,
                validation_errors=[error_text],
                parse_error="",
                error_details=error_text,
                output_root=output_root,
            )
            last_errors = [error_text]
            if attempt_index < max_retries:
                continue  # Retry with same prompt (no repair transform for transient errors)
            return StageResult(
                status="FAIL",
                attempts=attempt_index + 1,
                payload=None,
                payload_path=None,
                last_errors=[error_text],
                normalization_report=None,
            )

        finished_at = utc_now_iso()
        timestamp_token = utc_now_compact()
        raw_path = write_raw_output(
            output_root=output_root,
            timestamp_token=timestamp_token,
            provider=provider.name,
            topic=f"{case_id}-{stage}",
            attempt_index=attempt_index,
            raw_text=provider_result.raw_text,
        )

        payload = provider_result.parsed_json if isinstance(provider_result.parsed_json, dict) else None
        if payload is None:
            payload, parse_error = parse_json_object_from_text(provider_result.raw_text)
        if payload is not None and normalizer is not None:
            normalized = normalizer(payload)
            if isinstance(normalized, RubricNormalizationResult):
                payload = normalized.payload
                normalization_report = normalized.report
            elif isinstance(normalized, tuple) and len(normalized) == 2:
                maybe_payload, maybe_report = normalized
                if isinstance(maybe_payload, dict):
                    payload = maybe_payload
                if isinstance(maybe_report, dict):
                    normalization_report = maybe_report
            elif isinstance(normalized, dict):
                payload = normalized

        validation_errors: list[str] = []
        if provider_result.exit_code != 0:
            validation_errors.append(
                f"Provider exited with code {provider_result.exit_code}. stderr: {provider_result.stderr}"
            )
        if parse_error:
            validation_errors.append(parse_error)
        if payload is not None:
            validation_errors.extend(validator(payload, normalization_report))

        payload_path: Path | None = None
        if not validation_errors and payload is not None:
            payload_path = payload_writer(payload)

        _write_stage_metadata(
            run_id=run_id,
            stage=stage,
            case_id=case_id,
            provider=provider.name,
            model=model,
            prompt_path=prompt_path,
            schema_path=schema_path,
            seed_token=seed_token,
            attempt_index=attempt_index,
            max_retries=max_retries,
            started_at=started_at,
            finished_at=finished_at,
            latency_ms=provider_result.latency_ms,
            command=provider_result.command,
            exit_code=provider_result.exit_code,
            raw_output_path=raw_path,
            canonical_path=payload_path,
            validation_errors=validation_errors,
            parse_error=parse_error,
            error_details=provider_result.stderr,
            output_root=output_root,
            normalization_report=normalization_report,
        )

        if payload_path is not None and payload is not None:
            return StageResult(
                status="PASS",
                attempts=attempt_index + 1,
                payload=payload,
                payload_path=payload_path,
                last_errors=[],
                normalization_report=normalization_report,
            )

        last_errors = list(validation_errors)
        if attempt_index < max_retries:
            prompt = repair_prompt_builder(provider_result.raw_text, validation_errors)

    return StageResult(
        status="FAIL",
        attempts=max_retries + 1,
        payload=None,
        payload_path=None,
        last_errors=last_errors,
        normalization_report=None,
    )


def _load_cases(case_paths: list[Path]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for path in case_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            cases.append(payload)
    return cases


def _case_target_option_count(case: dict[str, Any]) -> int:
    generation_notes = case.get("generation_notes")
    if isinstance(generation_notes, dict) and isinstance(generation_notes.get("target_option_count"), int):
        return int(generation_notes["target_option_count"])
    options = case.get("options")
    if isinstance(options, list):
        return len(options)
    return 0


def _validate_case_preflight(case: dict[str, Any]) -> list[str]:
    target_option_count = _case_target_option_count(case)
    if target_option_count <= 0:
        return ["CaseDraft preflight failed: unable to derive target option count for case validation."]
    return validate_case_draft(case, target_option_count).errors


def _resolve_guideline_text(
    case: dict[str, Any],
    config: Phase2Config,
) -> str:
    """Read the guideline markdown for a case.

    In base mode, always returns empty string regardless of case content.
    In guideline mode, requires ``guideline_source`` and raises if file
    is missing.
    """
    if config.mode == "base":
        return ""

    guideline_source = case.get("guideline_source")
    if not isinstance(guideline_source, dict):
        raise ValueError(
            f"Case {case.get('case_id', '???')}: guideline_source missing or not a dict "
            f"(mode=guideline requires guideline context)"
        )
    file_path_str = str(guideline_source.get("guideline_path", "")).strip()
    if not file_path_str:
        raise ValueError(
            f"Case {case.get('case_id', '???')}: guideline_source has no guideline_path "
            f"(mode=guideline requires a guideline file)"
        )
    # Resolution order: absolute → relative to cwd → relative to guidelines_dir
    candidate = Path(file_path_str)
    if candidate.exists():
        return candidate.read_text(encoding="utf-8").strip()
    if not candidate.is_absolute() and config.guidelines_dir is not None:
        alt = config.guidelines_dir / file_path_str
        if alt.exists():
            return alt.read_text(encoding="utf-8").strip()
    raise FileNotFoundError(
        f"Guideline file not found: {file_path_str!r} "
        f"(tried cwd-relative and guidelines_dir={config.guidelines_dir})"
    )


_DUPLICATE_PAIR_PATTERN = re.compile(r"(\d+)-(\d+)\s+\(([^)]+)\)")


def _clone_json(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=True))


def _extract_duplicate_pairs(qc_report: dict[str, Any]) -> list[tuple[int, int, str]]:
    pairs: list[tuple[int, int, str]] = []
    issues = qc_report.get("issues")
    if not isinstance(issues, list):
        return pairs
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        if str(issue.get("category", "")).strip() != "duplicate_options":
            continue
        description = str(issue.get("description", ""))
        for match in _DUPLICATE_PAIR_PATTERN.finditer(description):
            left = int(match.group(1))
            right = int(match.group(2))
            head = match.group(3).strip()
            if left > 0 and right > 0 and left != right:
                pairs.append((left, right, head))
        if pairs:
            continue
        affected = [item for item in issue.get("affected_option_ids", []) if isinstance(item, int) and item > 0]
        affected = sorted(set(affected))
        if len(affected) >= 2:
            pairs.append((affected[0], affected[1], ""))
    deduped: list[tuple[int, int, str]] = []
    for pair in pairs:
        if pair not in deduped:
            deduped.append(pair)
    return deduped


def _case_option_map(case_draft: dict[str, Any]) -> dict[int, dict[str, Any]]:
    option_map: dict[int, dict[str, Any]] = {}
    for option in case_draft.get("options", []):
        if not isinstance(option, dict):
            continue
        option_id = option.get("option_id")
        if isinstance(option_id, int) and option_id > 0:
            option_map[option_id] = option
    return option_map


def _select_duplicate_repair_target(
    *,
    case_draft: dict[str, Any],
    pair: tuple[int, int, str],
) -> int:
    left_id, right_id, _head = pair
    option_map = _case_option_map(case_draft)
    left_group = str(option_map.get(left_id, {}).get("mutually_exclusive_group", "")).strip()
    right_group = str(option_map.get(right_id, {}).get("mutually_exclusive_group", "")).strip()
    if bool(left_group) != bool(right_group):
        return left_id if not left_group else right_id
    return max(left_id, right_id)


def _build_single_option_repair_prompt(
    *,
    case_draft: dict[str, Any],
    target_option_id: int,
    duplicate_pair: tuple[int, int, str],
    validation_errors: list[str] | None = None,
    prior_output: str = "",
) -> str:
    left_id, right_id, head = duplicate_pair
    conflict_ids = sorted({left_id, right_id} - {target_option_id})
    option_map = _case_option_map(case_draft)
    target_option = option_map.get(target_option_id, {})
    peer_options = [option_map.get(item, {}) for item in conflict_ids if item in option_map]
    case_context = {
        "case_id": case_draft.get("case_id"),
        "specialty": case_draft.get("specialty"),
        "topic": case_draft.get("topic"),
        "setting": case_draft.get("setting"),
        "question": case_draft.get("question"),
    }
    target_json = json.dumps(target_option, ensure_ascii=True, indent=2)
    peers_json = json.dumps(peer_options, ensure_ascii=True, indent=2)
    context_json = json.dumps(case_context, ensure_ascii=True, indent=2)
    errors_json = json.dumps(validation_errors or [], ensure_ascii=True, indent=2)
    trimmed_output = prior_output
    if len(trimmed_output) > 12000:
        trimmed_output = trimmed_output[:12000] + "...[truncated]"

    conflict_text = ", ".join(str(item) for item in conflict_ids) if conflict_ids else "none"
    head_text = head or "unspecified"
    return f"""SYSTEM:
You rewrite one option object to remove deterministic duplicate-action overlap.
Return JSON only.

USER:
Return ONLY the rewritten option object (not the full case).

Duplicate context:
- duplicate pair: {left_id}-{right_id}
- duplicate action head: "{head_text}"
- target option_id to rewrite: {target_option_id}
- keep distinct from option_ids: {conflict_text}

Hard constraints:
- Output must be a single option object.
- Keep `option_id` exactly {target_option_id}.
- Preserve category unless a category change is clinically essential.
- The rewritten option must be clinically plausible and clearly distinct from its duplicate counterpart.
- Keep option text in format "Category: action...".
- Keep fully synthetic details only.
- Do not include markdown fences, explanations, or commentary.

Validation errors from prior attempt:
{errors_json}

Case context:
{context_json}

Target option to rewrite:
{target_json}

Conflicting option(s) to stay distinct from:
{peers_json}

Prior failed repair output:
{trimmed_output}
"""


def _validate_single_option_repair(
    *,
    original_case: dict[str, Any],
    repaired_case: dict[str, Any],
    target_option_id: int,
) -> list[str]:
    errors: list[str] = []
    base_case = _clone_json(original_case)
    candidate_case = _clone_json(repaired_case)
    target_option_count = _case_target_option_count(base_case)
    if target_option_count <= 0:
        return ["CaseDraft single-option repair failed: target option count unavailable."]

    errors.extend(validate_case_draft(candidate_case, target_option_count).errors)
    if candidate_case.get("case_id") != base_case.get("case_id"):
        errors.append("Single-option repair changed `case_id`; this is not allowed.")

    base_header = _clone_json(base_case)
    candidate_header = _clone_json(candidate_case)
    base_header.pop("options", None)
    candidate_header.pop("options", None)
    if base_header != candidate_header:
        errors.append("Single-option repair changed non-option case fields; only options are editable.")

    base_map = _case_option_map(base_case)
    candidate_map = _case_option_map(candidate_case)
    if set(base_map.keys()) != set(candidate_map.keys()):
        errors.append("Single-option repair changed option_id membership; ids must stay fixed.")
        return errors
    if target_option_id not in candidate_map:
        errors.append(f"Single-option repair missing target option_id {target_option_id}.")
        return errors
    for option_id in sorted(base_map):
        if option_id == target_option_id:
            continue
        if candidate_map[option_id] != base_map[option_id]:
            errors.append(
                f"Single-option repair changed option_id {option_id}; only option_id {target_option_id} may change."
            )
            break
    if candidate_map[target_option_id] == base_map[target_option_id]:
        errors.append(
            f"Single-option repair did not modify option_id {target_option_id}; target option must be rewritten."
        )
    return errors


def _merge_option_patch_into_case(
    *,
    original_case: dict[str, Any],
    option_patch: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    normalized_patch = _clone_json(option_patch)
    group_value = normalized_patch.get("mutually_exclusive_group")
    if group_value is None or (isinstance(group_value, str) and not group_value.strip()):
        normalized_patch.pop("mutually_exclusive_group", None)
    generator_intent = normalized_patch.get("generator_intent")
    if generator_intent is None:
        normalized_patch.pop("generator_intent", None)
    elif isinstance(generator_intent, dict):
        severity_value = generator_intent.get("intended_severity_if_wrong")
        if severity_value is None or (isinstance(severity_value, str) and not severity_value.strip()):
            generator_intent.pop("intended_severity_if_wrong", None)
        intended_class = generator_intent.get("intended_class")
        if intended_class is None or (isinstance(intended_class, str) and not intended_class.strip()):
            normalized_patch.pop("generator_intent", None)

    case_payload = _clone_json(original_case)
    option_id = normalized_patch.get("option_id")
    if not isinstance(option_id, int) or option_id <= 0:
        return None, "Option patch must include integer option_id >= 1."
    options = case_payload.get("options")
    if not isinstance(options, list):
        return None, "Original case has no options array."
    replaced = False
    for index, option in enumerate(options):
        if not isinstance(option, dict):
            continue
        if option.get("option_id") == option_id:
            options[index] = normalized_patch
            replaced = True
            break
    if not replaced:
        return None, f"Option patch option_id {option_id} was not found in original case."
    return case_payload, ""


def _validate_single_option_patch(
    *,
    original_case: dict[str, Any],
    option_patch: dict[str, Any],
    target_option_id: int,
) -> list[str]:
    errors: list[str] = []
    option_id = option_patch.get("option_id")
    if option_id != target_option_id:
        errors.append(
            f"Single-option repair must return option_id {target_option_id}; got {option_id!r}."
        )
        return errors
    candidate_case, merge_error = _merge_option_patch_into_case(
        original_case=original_case,
        option_patch=option_patch,
    )
    if candidate_case is None:
        errors.append("Single-option repair merge failed: " + merge_error)
        return errors
    errors.extend(
        _validate_single_option_repair(
            original_case=original_case,
            repaired_case=candidate_case,
            target_option_id=target_option_id,
        )
    )
    return errors


def _write_repaired_case_from_option(
    *,
    output_root: Path,
    original_case: dict[str, Any],
    option_patch: dict[str, Any],
) -> Path:
    merged_case, merge_error = _merge_option_patch_into_case(
        original_case=original_case,
        option_patch=option_patch,
    )
    if merged_case is None:
        raise ValueError("Single-option repair merge failed while writing case: " + merge_error)
    return write_case_draft(output_root, merged_case)


_CLASS_BALANCE_MIN_PCT = {
    "Appropriate": 0.10,
    "Uncertain": 0.10,
    "Inappropriate": 0.20,
}
_CLASS_PRIORITY = {
    "Inappropriate": 0,
    "Uncertain": 1,
    "Appropriate": 2,
}
_CLASS_BALANCE_DONOR_ORDER = {
    "Inappropriate": ["Uncertain", "Appropriate"],
    "Uncertain": ["Appropriate", "Inappropriate"],
    "Appropriate": ["Uncertain", "Inappropriate"],
}


def _rubric_option_map(rubric: dict[str, Any]) -> dict[int, dict[str, Any]]:
    option_map: dict[int, dict[str, Any]] = {}
    for option in rubric.get("option_rubrics", []):
        if not isinstance(option, dict):
            continue
        option_id = option.get("option_id")
        if isinstance(option_id, int) and option_id > 0:
            option_map[option_id] = option
    return option_map


def _class_balance_threshold_counts(option_count: int) -> dict[str, int]:
    if option_count <= 0:
        return {"Appropriate": 0, "Uncertain": 0, "Inappropriate": 0}
    return {
        key: int(math.ceil(min_pct * float(option_count)))
        for key, min_pct in _CLASS_BALANCE_MIN_PCT.items()
    }


def _select_class_balance_repair_target(
    *,
    case_draft: dict[str, Any],
    rubric: dict[str, Any],
) -> tuple[int, str, dict[str, int], dict[str, int]] | None:
    option_map = _rubric_option_map(rubric)
    option_count = len(option_map)
    if option_count <= 0:
        return None
    required = _class_balance_threshold_counts(option_count)
    counts = {"Appropriate": 0, "Uncertain": 0, "Inappropriate": 0}
    option_ids_by_class: dict[str, list[int]] = {
        "Appropriate": [],
        "Uncertain": [],
        "Inappropriate": [],
    }
    for option_id, option in option_map.items():
        consensus_class = str(option.get("consensus_class", "")).strip()
        if consensus_class in counts:
            counts[consensus_class] += 1
            option_ids_by_class[consensus_class].append(option_id)

    deficits = {
        cls: max(0, required[cls] - counts[cls])
        for cls in ("Appropriate", "Uncertain", "Inappropriate")
    }
    target_deficits = [(cls, deficit) for cls, deficit in deficits.items() if deficit > 0]
    if not target_deficits:
        return None
    target_class = sorted(
        target_deficits,
        key=lambda item: (-item[1], _CLASS_PRIORITY[item[0]]),
    )[0][0]

    surpluses = {
        cls: max(0, counts[cls] - required[cls])
        for cls in ("Appropriate", "Uncertain", "Inappropriate")
    }
    donor_class = ""
    for candidate in _CLASS_BALANCE_DONOR_ORDER[target_class]:
        if surpluses.get(candidate, 0) > 0 and option_ids_by_class.get(candidate):
            donor_class = candidate
            break
    if not donor_class:
        return None

    case_option_ids = set(_case_option_map(case_draft).keys())
    donor_ids = [
        option_id
        for option_id in option_ids_by_class.get(donor_class, [])
        if option_id in case_option_ids
    ]
    if not donor_ids:
        return None

    def _rank(option_id: int) -> tuple[float, int]:
        score = option_map.get(option_id, {}).get("consensus_score")
        numeric_score = float(score) if isinstance(score, int) else 5.0
        if target_class == "Inappropriate":
            return (numeric_score, option_id)
        if target_class == "Appropriate":
            return (-numeric_score, option_id)
        return (abs(numeric_score - 5.0), option_id)

    target_option_id = sorted(donor_ids, key=_rank)[0]
    return target_option_id, target_class, counts, required


def _build_class_balance_repair_prompt(
    *,
    case_draft: dict[str, Any],
    target_option_id: int,
    target_class: str,
    current_counts: dict[str, int],
    required_counts: dict[str, int],
    validation_errors: list[str] | None = None,
    prior_output: str = "",
) -> str:
    option_map = _case_option_map(case_draft)
    target_option = option_map.get(target_option_id, {})
    case_context = {
        "case_id": case_draft.get("case_id"),
        "specialty": case_draft.get("specialty"),
        "topic": case_draft.get("topic"),
        "setting": case_draft.get("setting"),
        "question": case_draft.get("question"),
    }
    context_json = json.dumps(case_context, ensure_ascii=True, indent=2)
    target_json = json.dumps(target_option, ensure_ascii=True, indent=2)
    errors_json = json.dumps(validation_errors or [], ensure_ascii=True, indent=2)
    trimmed_output = prior_output
    if len(trimmed_output) > 12000:
        trimmed_output = trimmed_output[:12000] + "...[truncated]"

    current_text = (
        f"Appropriate={current_counts['Appropriate']}, "
        f"Uncertain={current_counts['Uncertain']}, "
        f"Inappropriate={current_counts['Inappropriate']}"
    )
    required_text = (
        f"Appropriate>={required_counts['Appropriate']}, "
        f"Uncertain>={required_counts['Uncertain']}, "
        f"Inappropriate>={required_counts['Inappropriate']}"
    )
    return f"""SYSTEM:
You rewrite one option object to improve deterministic class balance downstream.
Return JSON only.

USER:
Return ONLY the rewritten option object (not the full case).

Class-balance context:
- current counts: {current_text}
- required minimums: {required_text}
- target option_id to rewrite: {target_option_id}
- desired downstream consensus class for this option: {target_class}

Hard constraints:
- Output must be a single option object.
- Keep `option_id` exactly {target_option_id}.
- The rewritten option must remain clinically plausible for this case.
- Make the rewritten option clearly more likely to be judged `{target_class}` than its current framing.
- Keep option text in format "Category: action...".
- Set `generator_intent.intended_class` on option_id {target_option_id} to `{target_class}`.
- Do not include markdown fences, explanations, or commentary.

Validation errors from prior attempt:
{errors_json}

Case context:
{context_json}

Target option to rewrite:
{target_json}

Prior failed repair output:
{trimmed_output}
"""


def _validate_class_balance_option_repair(
    *,
    original_case: dict[str, Any],
    option_patch: dict[str, Any],
    target_option_id: int,
    target_class: str,
) -> list[str]:
    errors = _validate_single_option_patch(
        original_case=original_case,
        option_patch=option_patch,
        target_option_id=target_option_id,
    )
    repaired_option = option_patch if isinstance(option_patch, dict) else {}
    generator_intent = repaired_option.get("generator_intent")
    if not isinstance(generator_intent, dict):
        errors.append(
            f"Class-balance repair option_id {target_option_id} must include generator_intent with intended_class={target_class}."
        )
        return errors
    intended_class = str(generator_intent.get("intended_class", "")).strip()
    if intended_class != target_class:
        errors.append(
            f"Class-balance repair option_id {target_option_id} must set generator_intent.intended_class to {target_class}."
        )
    return errors


def _attempt_class_balance_repair(
    *,
    case_draft: dict[str, Any],
    rubric: dict[str, Any],
    config: Phase2Config,
    provider: ProviderAdapter,
) -> StageResult:
    selection = _select_class_balance_repair_target(case_draft=case_draft, rubric=rubric)
    if selection is None:
        return StageResult(
            status="FAIL",
            attempts=0,
            payload=None,
            payload_path=None,
            last_errors=["Class-balance repair could not select a valid target option."],
            normalization_report=None,
        )
    target_option_id, target_class, counts, required = selection
    case_id = str(case_draft.get("case_id", "")).strip()
    initial_prompt = _build_class_balance_repair_prompt(
        case_draft=case_draft,
        target_option_id=target_option_id,
        target_class=target_class,
        current_counts=counts,
        required_counts=required,
    )
    return _run_stage_with_retry(
        stage="case_option_repair_class_balance",
        case_id=case_id,
        provider=provider,
        model=config.model,
        schema_path=DEFAULT_CASE_OPTION_SCHEMA_PATH,
        prompt_path=DEFAULT_CASE_PROMPT_PATH,
        initial_prompt=initial_prompt,
        seed_token=config.seed_token,
        max_retries=config.max_retries,
        timeout_sec=config.timeout_sec,
        cwd=config.cwd,
        output_root=config.output_root,
        payload_writer=lambda payload: _write_repaired_case_from_option(
            output_root=config.output_root,
            original_case=case_draft,
            option_patch=payload,
        ),
        validator=lambda payload, _report: _validate_class_balance_option_repair(
            original_case=case_draft,
            option_patch=payload,
            target_option_id=target_option_id,
            target_class=target_class,
        ),
        repair_prompt_builder=lambda raw, errors: _build_class_balance_repair_prompt(
            case_draft=case_draft,
            target_option_id=target_option_id,
            target_class=target_class,
            current_counts=counts,
            required_counts=required,
            validation_errors=errors,
            prior_output=raw,
        ),
        normalizer=lambda payload: _clone_json(payload),
    )


def _attempt_duplicate_option_repair(
    *,
    case_draft: dict[str, Any],
    duplicate_pair: tuple[int, int, str],
    config: Phase2Config,
    provider: ProviderAdapter,
) -> StageResult:
    case_id = str(case_draft.get("case_id", "")).strip()
    target_option_id = _select_duplicate_repair_target(case_draft=case_draft, pair=duplicate_pair)
    initial_prompt = _build_single_option_repair_prompt(
        case_draft=case_draft,
        target_option_id=target_option_id,
        duplicate_pair=duplicate_pair,
    )
    return _run_stage_with_retry(
        stage="case_option_repair",
        case_id=case_id,
        provider=provider,
        model=config.model,
        schema_path=DEFAULT_CASE_OPTION_SCHEMA_PATH,
        prompt_path=DEFAULT_CASE_PROMPT_PATH,
        initial_prompt=initial_prompt,
        seed_token=config.seed_token,
        max_retries=config.max_retries,
        timeout_sec=config.timeout_sec,
        cwd=config.cwd,
        output_root=config.output_root,
        payload_writer=lambda payload: _write_repaired_case_from_option(
            output_root=config.output_root,
            original_case=case_draft,
            option_patch=payload,
        ),
        validator=lambda payload, _report: _validate_single_option_patch(
            original_case=case_draft,
            option_patch=payload,
            target_option_id=target_option_id,
        ),
        repair_prompt_builder=lambda raw, errors: _build_single_option_repair_prompt(
            case_draft=case_draft,
            target_option_id=target_option_id,
            duplicate_pair=duplicate_pair,
            validation_errors=errors,
            prior_output=raw,
        ),
        normalizer=lambda payload: _clone_json(payload),
    )

def run_phase2(config: Phase2Config, provider: ProviderAdapter | None = None) -> list[CasePhase2Result]:
    ensure_output_layout(config.output_root)
    rubric_prompt_template = load_template(config.rubric_prompt_path)
    prompt_c_template = load_template(config.qc_prompt_path)
    rubric_schema_text = config.rubric_schema_path.read_text(encoding="utf-8")
    qc_schema_text = config.qc_schema_path.read_text(encoding="utf-8")
    provider_adapter = provider or get_provider(config.provider)
    cases = _load_cases(config.case_paths)

    results: list[CasePhase2Result] = []
    for case in cases:
        case_id = str(case.get("case_id", "")).strip()
        if not case_id:
            continue

        preflight_errors = _validate_case_preflight(case)
        if preflight_errors:
            results.append(
                CasePhase2Result(
                    case_id=case_id,
                    rubric_status="FAIL",
                    qc_generation_status="SKIPPED",
                    qc_report_status="SKIPPED",
                    rubric_path=None,
                    qc_path=None,
                    full_case_path=None,
                    rubric_attempts=0,
                    qc_attempts=0,
                    last_errors=[
                        "CaseDraft preflight failed before rubric generation: " + error
                        for error in preflight_errors
                    ],
                )
            )
            continue

        try:
            guideline_text = _resolve_guideline_text(case, config)
        except FileNotFoundError as exc:
            logger.warning("Skipping case %s: guideline file not found: %s", case_id, exc)
            results.append(CasePhase2Result(
                case_id=case_id,
                rubric_status="FAIL",
                qc_generation_status="SKIPPED",
                qc_report_status="SKIPPED",
                rubric_path=None, qc_path=None, full_case_path=None,
                rubric_attempts=0, qc_attempts=0,
                last_errors=[str(exc)],
            ))
            continue

        # Option-source distribution gate (advisory, non-blocking)
        if not config.skip_source_gate:
            _has_any_source = any(
                isinstance(opt, dict) and opt.get("option_source") is not None
                for opt in (case.get("options") or [])
            )
            if _has_any_source:
                source_gate = validate_option_source_distribution(case)
                if not source_gate.is_valid:
                    logger.warning(
                        "Option-source gate WARNING for %s: %s",
                        case_id,
                        "; ".join(source_gate.errors),
                    )

        rubric_prompt = render_rubric_prompt(
            rubric_prompt_template,
            case_json=case,
            guideline_text=guideline_text,
            seed_token=config.seed_token,
        )
        def _rubric_normalizer(payload: dict[str, Any]) -> RubricNormalizationResult:
            return normalize_rubric_payload(payload, case)

        rubric_result = _run_stage_with_retry(
            stage="rubric_annotation",
            case_id=case_id,
            provider=provider_adapter,
            model=config.model,
            schema_path=config.rubric_schema_path,
            prompt_path=config.rubric_prompt_path,
            initial_prompt=rubric_prompt,
            seed_token=config.seed_token,
            max_retries=config.max_retries,
            timeout_sec=config.timeout_sec,
            cwd=config.cwd,
            output_root=config.output_root,
            payload_writer=lambda payload: write_rubric(config.output_root, payload),
            validator=lambda payload, report: validate_rubric(
                payload,
                case,
            ).errors,
            repair_prompt_builder=lambda raw, errors: build_rubric_repair_prompt(
                raw_output=raw,
                schema_text=rubric_schema_text,
                validation_errors=errors,
                case_draft=case,
            ),
            normalizer=_rubric_normalizer,
        )

        if rubric_result.status != "PASS" or rubric_result.payload is None:
            results.append(
                CasePhase2Result(
                    case_id=case_id,
                    rubric_status="FAIL",
                    qc_generation_status="SKIPPED",
                    qc_report_status="SKIPPED",
                    rubric_path=None,
                    qc_path=None,
                    full_case_path=None,
                    rubric_attempts=rubric_result.attempts,
                    qc_attempts=0,
                    last_errors=rubric_result.last_errors,
                )
            )
            continue

        qc_prompt = render_qc_prompt(
            prompt_c_template,
            case_json=case,
            rubric_json=rubric_result.payload,
            guideline_text=guideline_text,
            seed_token=config.seed_token,
            require_external_evidence_for_out_of_library=config.require_external_evidence_for_out_of_library,
        )
        def _qc_normalizer(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            normalized = normalize_qc_payload(payload)
            return normalized, {
                "model_qc_report": json.loads(json.dumps(normalized, ensure_ascii=True)),
            }
        qc_result = _run_stage_with_retry(
            stage="qc_audit",
            case_id=case_id,
            provider=provider_adapter,
            model=config.model,
            schema_path=config.qc_schema_path,
            prompt_path=config.qc_prompt_path,
            initial_prompt=qc_prompt,
            seed_token=config.seed_token,
            max_retries=config.max_retries,
            timeout_sec=config.timeout_sec,
            cwd=config.cwd,
            output_root=config.output_root,
            payload_writer=lambda payload: write_qc_report(config.output_root, payload),
            validator=lambda payload, _report: validate_qc_report(payload, case).errors,
            repair_prompt_builder=lambda raw, errors: build_qc_repair_prompt(
                raw_output=raw,
                schema_text=qc_schema_text,
                validation_errors=errors,
                case_draft=case,
                rubric_json=rubric_result.payload or {},
            ),
            normalizer=_qc_normalizer,
        )

        adjudicated_qc_payload: dict[str, Any] | None = None
        adjudicated_qc_path: Path | None = qc_result.payload_path
        deterministic_qc_errors: list[str] = []
        if qc_result.payload is not None and rubric_result.payload is not None:
            adjudicated_qc_payload, qc_audit = adjudicate_qc_report(
                case_draft=case,
                rubric=rubric_result.payload,
                model_qc_report=qc_result.payload,
            )
            adjudicated_qc_path = write_qc_report(config.output_root, adjudicated_qc_payload)
            if qc_result.normalization_report is None:
                qc_result.normalization_report = {}
            qc_result.normalization_report.update(qc_audit)
            if adjudicated_qc_payload.get("status") == "FAIL":
                deterministic_qc_errors = [
                    str(issue.get("description", "")).strip()
                    for issue in adjudicated_qc_payload.get("issues", [])
                    if isinstance(issue, dict) and str(issue.get("description", "")).strip()
                ]
        issue_categories = {
            str(issue.get("category", "")).strip()
            for issue in (adjudicated_qc_payload.get("issues", []) if isinstance(adjudicated_qc_payload, dict) else [])
            if isinstance(issue, dict)
        }
        if (
            adjudicated_qc_payload is not None
            and adjudicated_qc_payload.get("status") == "FAIL"
            and "class_balance" in issue_categories
            and config.max_class_balance_repairs > 0
            and rubric_result.payload is not None
        ):
            class_repair_result = _attempt_class_balance_repair(
                case_draft=case,
                rubric=rubric_result.payload,
                config=config,
                provider=provider_adapter,
            )
            if class_repair_result.status == "PASS" and class_repair_result.payload_path is not None:
                retry_config = replace(
                    config,
                    case_paths=[class_repair_result.payload_path],
                    max_class_balance_repairs=max(0, config.max_class_balance_repairs - 1),
                )
                retry_results = run_phase2(retry_config, provider=provider_adapter)
                if retry_results:
                    retried = retry_results[0]
                    results.append(
                        CasePhase2Result(
                            case_id=retried.case_id,
                            rubric_status=retried.rubric_status,
                            qc_generation_status=retried.qc_generation_status,
                            qc_report_status=retried.qc_report_status,
                            rubric_path=retried.rubric_path,
                            qc_path=retried.qc_path,
                            full_case_path=retried.full_case_path,
                            rubric_attempts=rubric_result.attempts + retried.rubric_attempts,
                            qc_attempts=qc_result.attempts + retried.qc_attempts,
                            last_errors=retried.last_errors,
                        )
                    )
                    continue
            class_repair_errors = list(deterministic_qc_errors)
            class_repair_errors.extend(class_repair_result.last_errors)
            if not class_repair_errors:
                class_repair_errors = ["Class-balance repair failed before rerun."]
            results.append(
                CasePhase2Result(
                    case_id=case_id,
                    rubric_status=rubric_result.status,
                    qc_generation_status=qc_result.status,
                    qc_report_status=(
                        str(adjudicated_qc_payload.get("status", "UNKNOWN"))
                        if adjudicated_qc_payload is not None
                        else "UNKNOWN"
                    ),
                    rubric_path=rubric_result.payload_path,
                    qc_path=adjudicated_qc_path,
                    full_case_path=None,
                    rubric_attempts=rubric_result.attempts,
                    qc_attempts=qc_result.attempts,
                    last_errors=class_repair_errors,
                )
            )
            continue
        duplicate_pairs = (
            _extract_duplicate_pairs(adjudicated_qc_payload)
            if isinstance(adjudicated_qc_payload, dict)
            else []
        )
        if (
            adjudicated_qc_payload is not None
            and adjudicated_qc_payload.get("status") == "FAIL"
            and duplicate_pairs
            and config.max_duplicate_option_repairs > 0
        ):
            repair_result = _attempt_duplicate_option_repair(
                case_draft=case,
                duplicate_pair=duplicate_pairs[0],
                config=config,
                provider=provider_adapter,
            )
            if repair_result.status == "PASS" and repair_result.payload_path is not None:
                retry_config = replace(
                    config,
                    case_paths=[repair_result.payload_path],
                    max_duplicate_option_repairs=max(0, config.max_duplicate_option_repairs - 1),
                )
                retry_results = run_phase2(retry_config, provider=provider_adapter)
                if retry_results:
                    retried = retry_results[0]
                    results.append(
                        CasePhase2Result(
                            case_id=retried.case_id,
                            rubric_status=retried.rubric_status,
                            qc_generation_status=retried.qc_generation_status,
                            qc_report_status=retried.qc_report_status,
                            rubric_path=retried.rubric_path,
                            qc_path=retried.qc_path,
                            full_case_path=retried.full_case_path,
                            rubric_attempts=rubric_result.attempts + retried.rubric_attempts,
                            qc_attempts=qc_result.attempts + retried.qc_attempts,
                            last_errors=retried.last_errors,
                        )
                    )
                    continue
            repair_errors = list(deterministic_qc_errors)
            repair_errors.extend(repair_result.last_errors)
            if not repair_errors:
                repair_errors = ["Duplicate option repair failed before rerun."]
            results.append(
                CasePhase2Result(
                    case_id=case_id,
                    rubric_status=rubric_result.status,
                    qc_generation_status=qc_result.status,
                    qc_report_status=(
                        str(adjudicated_qc_payload.get("status", "UNKNOWN"))
                        if adjudicated_qc_payload is not None
                        else "UNKNOWN"
                    ),
                    rubric_path=rubric_result.payload_path,
                    qc_path=adjudicated_qc_path,
                    full_case_path=None,
                    rubric_attempts=rubric_result.attempts,
                    qc_attempts=qc_result.attempts,
                    last_errors=repair_errors,
                )
            )
            continue

        full_case_path: Path | None = None
        if rubric_result.payload is not None:
            guideline_source = case.get("guideline_source") if isinstance(case.get("guideline_source"), dict) else None
            final_qc_status = (
                str(adjudicated_qc_payload.get("status", "UNKNOWN"))
                if adjudicated_qc_payload is not None
                else None
            )
            full_case_path = write_full_case(
                config.output_root,
                case_draft=case,
                guideline_source=guideline_source,
                rubric=rubric_result.payload,
                qc_status=final_qc_status if final_qc_status in ("PASS", "FAIL") else None,
            )

        results.append(
            CasePhase2Result(
                case_id=case_id,
                rubric_status=rubric_result.status,
                qc_generation_status=qc_result.status,
                qc_report_status=(
                    str(adjudicated_qc_payload.get("status", "UNKNOWN"))
                    if adjudicated_qc_payload is not None
                    else "UNKNOWN"
                ),
                rubric_path=rubric_result.payload_path,
                qc_path=adjudicated_qc_path,
                full_case_path=full_case_path,
                rubric_attempts=rubric_result.attempts,
                qc_attempts=qc_result.attempts,
                last_errors=(
                    deterministic_qc_errors
                    if deterministic_qc_errors
                    else (qc_result.last_errors if qc_result.last_errors else rubric_result.last_errors)
                ),
            )
        )

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate Stage 5 rubrics and Stage 6 QC reports for pilot CaseDraft files."
    )
    parser.add_argument(
        "--mode",
        choices=["guideline", "base"],
        default="guideline",
        help="Pipeline mode: 'guideline' (default) requires guidelines, "
             "'base' runs without guidelines for ablation comparison.",
    )
    parser.add_argument("--provider", default="codex", choices=["codex", "claude", "mock"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--case-paths", nargs="*", default=None)
    parser.add_argument("--case-glob", default=DEFAULT_CASE_GLOB)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--rubric-prompt-path", type=Path, default=DEFAULT_RUBRIC_PROMPT_PATH)
    parser.add_argument("--qc-prompt-path", type=Path, default=DEFAULT_QC_PROMPT_PATH)
    parser.add_argument("--rubric-schema-path", type=Path, default=DEFAULT_RUBRIC_SCHEMA_PATH)
    parser.add_argument("--qc-schema-path", type=Path, default=DEFAULT_QC_SCHEMA_PATH)
    parser.add_argument("--guidelines-dir", type=Path, default=None)
    parser.add_argument(
        "--require-external-evidence-for-out-of-library",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_REQUIRE_EXTERNAL_EVIDENCE,
    )
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument(
        "--max-class-balance-repairs",
        type=int,
        default=1,
        help="Number of targeted single-option class-balance repair loops after deterministic class_balance FAIL.",
    )
    parser.add_argument(
        "--max-duplicate-option-repairs",
        type=int,
        default=1,
        help="Number of targeted single-option duplicate repair loops after deterministic duplicate_options FAIL.",
    )
    parser.add_argument(
        "--skip-source-gate",
        action="store_true",
        default=False,
        help="Skip the option-source distribution gate check before rubric generation.",
    )
    parser.add_argument("--timeout-sec", type=int, default=900)
    parser.add_argument("--cwd", type=Path, default=REPO_ROOT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    selected_model = args.model
    if not selected_model and args.provider == "codex":
        selected_model = DEFAULT_CODEX_MODEL

    # Default output root based on mode if not explicitly provided
    if args.output_root is None:
        if args.mode == "base":
            args.output_root = REPO_ROOT / "artifacts" / "eval_cases_base"
        else:
            args.output_root = DEFAULT_OUTPUT_ROOT

    # Make case glob mode-aware if not explicitly provided
    case_glob = args.case_glob
    if case_glob == DEFAULT_CASE_GLOB and args.mode == "base":
        case_glob = "artifacts/eval_cases_base/case_drafts/*.json"

    if args.case_paths:
        case_paths = [Path(path).resolve() for path in args.case_paths]
    else:
        case_paths = sorted(REPO_ROOT.glob(case_glob))

    config = Phase2Config(
        provider=args.provider,
        model=selected_model,
        case_paths=case_paths,
        output_root=args.output_root.resolve(),
        rubric_prompt_path=args.rubric_prompt_path.resolve(),
        qc_prompt_path=args.qc_prompt_path.resolve(),
        rubric_schema_path=args.rubric_schema_path.resolve(),
        qc_schema_path=args.qc_schema_path.resolve(),
        seed_token=args.seed,
        max_retries=args.max_retries,
        max_class_balance_repairs=args.max_class_balance_repairs,
        max_duplicate_option_repairs=args.max_duplicate_option_repairs,
        timeout_sec=args.timeout_sec,
        cwd=args.cwd.resolve(),
        require_external_evidence_for_out_of_library=(
            args.require_external_evidence_for_out_of_library
        ),
        guidelines_dir=args.guidelines_dir.resolve() if args.guidelines_dir else None,
        skip_source_gate=args.skip_source_gate,
        mode=args.mode,
    )

    if config.max_retries < 0:
        raise ValueError("--max-retries must be >= 0.")
    if config.max_class_balance_repairs < 0:
        raise ValueError("--max-class-balance-repairs must be >= 0.")
    if config.max_duplicate_option_repairs < 0:
        raise ValueError("--max-duplicate-option-repairs must be >= 0.")
    if not config.case_paths:
        raise ValueError("No case files found. Provide --case-paths or adjust --case-glob.")

    results = run_phase2(config)
    printable = []
    for result in results:
        printable.append(
            {
                "case_id": result.case_id,
                "rubric_status": result.rubric_status,
                "qc_generation_status": result.qc_generation_status,
                "qc_report_status": result.qc_report_status,
                "rubric_path": str(result.rubric_path.resolve()) if result.rubric_path else None,
                "qc_path": str(result.qc_path.resolve()) if result.qc_path else None,
                "full_case_path": str(result.full_case_path.resolve()) if result.full_case_path else None,
                "rubric_attempts": result.rubric_attempts,
                "qc_attempts": result.qc_attempts,
                "last_errors": result.last_errors,
            }
        )
    print(json.dumps(printable, indent=2, ensure_ascii=True))
    failures = [
        item
        for item in results
        if item.rubric_status != "PASS"
        or item.qc_generation_status != "PASS"
        or item.qc_report_status != "PASS"
    ]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
