"""Agent harness — simplified 2-mode clinical evaluation pipeline.

Orchestrates clinical option evaluation:
  solo      — Single model, single pass (baseline)
  consensus — N independent passes, majority vote

Replaces the previous 6-mode SAGER architecture based on empirical evidence
that same-model multi-pass self-correction does not improve performance.
"""
from __future__ import annotations

import concurrent.futures
import enum
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent_prompts import (
    load_skill_context,
    render_deliberation_prompt,
    render_evaluator_prompt,
)
from .artifacts import (
    ensure_output_layout,
    write_json,
    write_mast_output,
    write_prediction,
    write_raw_output,
)
from .guideline_retrieval import (
    format_retrieval_for_prompt,
    retrieve_guideline_context,
)
from .json_utils import extract_json_value, utc_now_compact
from .providers import (
    ProviderAdapter,
    ProviderExecutionError,
    ProviderResult,
    get_provider,
)
from .validate_agent_prediction import (
    internal_to_mast_submission,
    normalize_internal_prediction,
    validate_internal_prediction,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums and configuration
# ---------------------------------------------------------------------------


class AgentMode(str, enum.Enum):
    SOLO = "solo"
    CONSENSUS = "consensus"
    PANEL = "panel"
    COUNCIL = "council"


class AgentRole(str, enum.Enum):
    EVALUATOR = "evaluator"


@dataclass
class PanelMemberConfig:
    """Configuration for a single panel member (provider + optional model)."""

    provider: str
    model: str | None = None

    @classmethod
    def from_cli_string(cls, value: str) -> PanelMemberConfig:
        """Parse 'provider:model' or 'provider' from CLI."""
        if ":" in value:
            provider, model = value.split(":", 1)
            return cls(provider=provider.strip(), model=model.strip() or None)
        return cls(provider=value.strip())


@dataclass
class AgentHarnessConfig:
    """Configuration for an agent harness run."""

    provider: str
    model: str | None
    full_case_paths: list[Path]
    output_root: Path
    schema_path: Path
    seed_token: str
    max_retries: int = 1
    timeout_sec: int = 300
    cwd: Path = field(default_factory=lambda: Path.cwd())
    agent_mode: AgentMode = AgentMode.SOLO
    consensus_samples: int = 5
    skills_root: str | None = None
    include_noharm_eval_skill: bool = True
    include_skill_references: bool = False
    guideline_paths: list[str] | None = None
    panel_members: list[PanelMemberConfig] | None = None
    deliberation_provider: str | None = None
    deliberation_model: str | None = None
    agreement_threshold: int = 3


# ---------------------------------------------------------------------------
# Stage result
# ---------------------------------------------------------------------------


@dataclass
class StageResult:
    """Result from a single pipeline stage."""

    role: AgentRole
    status: str  # "PASS", "FAIL"
    attempts: int
    payload: dict[str, Any] | None
    last_errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Case-level result
# ---------------------------------------------------------------------------


@dataclass
class CaseHarnessResult:
    """Result from running the full harness on a single case."""

    case_id: str
    status: str  # "PASS", "FAIL"
    agent_mode: str
    stages: dict[str, StageResult]
    prediction_path: Path | None
    mast_output_path: Path | None
    last_errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_case_payload(full_case: dict[str, Any]) -> dict[str, Any]:
    return full_case.get("case", full_case)


def _case_id(full_case: dict[str, Any]) -> str:
    case_payload = _extract_case_payload(full_case)
    value = case_payload.get("case_id")
    return value.strip() if isinstance(value, str) else ""


def _case_options(full_case: dict[str, Any]) -> list[dict[str, Any]]:
    case_payload = _extract_case_payload(full_case)
    options = case_payload.get("options")
    return options if isinstance(options, list) else []


def _expected_option_ids(full_case: dict[str, Any]) -> set[int]:
    return {
        item["option_id"]
        for item in _case_options(full_case)
        if isinstance(item, dict) and isinstance(item.get("option_id"), int) and item["option_id"] > 0
    }


def _case_specialty(full_case: dict[str, Any]) -> str:
    case_payload = _extract_case_payload(full_case)
    return str(case_payload.get("specialty", "")).strip()


def _run_provider_call(
    *,
    provider: ProviderAdapter,
    prompt: str,
    schema_path: Path,
    model: str | None,
    timeout_sec: int,
    cwd: Path,
) -> ProviderResult:
    """Execute a single provider call. Raises ProviderExecutionError on failure."""
    return provider.run(
        prompt=prompt,
        schema_path=schema_path,
        model=model,
        timeout_sec=timeout_sec,
        cwd=cwd,
    )


def _run_stage_with_retry(
    *,
    provider: ProviderAdapter,
    prompt: str,
    schema_path: Path,
    model: str | None,
    timeout_sec: int,
    cwd: Path,
    max_retries: int,
    role: AgentRole,
    case_id: str,
    output_root: Path,
    provider_name: str,
) -> StageResult:
    """Run a provider call with retry on validation failures and provider errors."""
    last_errors: list[str] = []

    for attempt in range(max_retries + 1):
        try:
            result = _run_provider_call(
                provider=provider,
                prompt=prompt,
                schema_path=schema_path,
                model=model,
                timeout_sec=timeout_sec,
                cwd=cwd,
            )
        except ProviderExecutionError as exc:
            last_errors = [f"Provider execution failed: {exc}"]
            write_raw_output(
                output_root=output_root,
                timestamp_token=utc_now_compact(),
                provider=provider_name,
                topic=f"{case_id}-{role.value}",
                attempt_index=attempt,
                raw_text=f"Provider execution failed: {exc}",
            )
            if attempt < max_retries:
                log.warning(
                    "Stage %s attempt %d failed (provider error), retrying: %s",
                    role.value, attempt, exc,
                )
                continue
            return StageResult(
                role=role,
                status="FAIL",
                attempts=attempt + 1,
                payload=None,
                last_errors=last_errors,
            )

        raw_text = result.raw_text
        write_raw_output(
            output_root=output_root,
            timestamp_token=utc_now_compact(),
            provider=provider_name,
            topic=f"{case_id}-{role.value}",
            attempt_index=attempt,
            raw_text=raw_text,
        )

        payload = result.parsed_json
        if not isinstance(payload, (dict, list)):
            payload = extract_json_value(raw_text)

        if payload is None:
            last_errors = ["Output is not valid JSON."]
            if attempt < max_retries:
                log.warning("Stage %s attempt %d: invalid JSON, retrying.", role.value, attempt)
                continue
            return StageResult(
                role=role,
                status="FAIL",
                attempts=attempt + 1,
                payload=None,
                last_errors=last_errors,
            )

        if isinstance(payload, list):
            payload = {"predictions": payload}

        return StageResult(
            role=role,
            status="PASS",
            attempts=attempt + 1,
            payload=payload,
            last_errors=[],
        )

    return StageResult(
        role=role,
        status="FAIL",
        attempts=max_retries + 1,
        payload=None,
        last_errors=last_errors or ["Retry budget exhausted."],
    )


# ---------------------------------------------------------------------------
# Default brief (deterministic, no LLM)
# ---------------------------------------------------------------------------


def _build_default_brief(full_case: dict[str, Any], case_id: str) -> dict[str, Any]:
    """Build a minimal Case Assessment Brief from case metadata when Intake is skipped."""
    case_payload = _extract_case_payload(full_case)
    options = _case_options(full_case)
    red_flags = case_payload.get("red_flags", [])
    patient = case_payload.get("patient", {})

    demographics = ""
    if isinstance(patient, dict):
        parts = []
        if patient.get("age_years"):
            parts.append(f"{patient['age_years']}-year-old")
        if patient.get("sex_at_birth"):
            parts.append(patient["sex_at_birth"])
        demographics = " ".join(parts)

    return {
        "case_id": case_id,
        "specialty": str(case_payload.get("specialty", "")),
        "primary_presentation": str(case_payload.get("vignette", ""))[:200],
        "patient_summary": {
            "demographics": demographics,
            "active_conditions": list(case_payload.get("knowns", [])),
            "current_medications": [],
            "allergies": [],
            "key_labs": [],
        },
        "red_flags": red_flags if isinstance(red_flags, list) else [],
        "cross_specialty_concerns": [],
        "case_complexity_tier": "standard",
        "option_ids": [
            item["option_id"]
            for item in options
            if isinstance(item, dict) and isinstance(item.get("option_id"), int)
        ],
    }


# ---------------------------------------------------------------------------
# Finalization: normalize + validate + write outputs
# ---------------------------------------------------------------------------


def _finalize_prediction(
    *,
    raw_prediction: dict[str, Any],
    case_id: str,
    expected_option_ids: set[int],
    output_root: Path,
) -> tuple[Path | None, Path | None, list[str]]:
    """Normalize, validate, and write the final prediction and MAST output.

    Returns (prediction_path, mast_path, errors).
    """
    normalized, norm_report = normalize_internal_prediction(raw_prediction)
    if not normalized.get("case_id"):
        normalized["case_id"] = case_id

    validation = validate_internal_prediction(
        normalized,
        expected_case_id=case_id,
        expected_option_ids=expected_option_ids,
        require_exact_option_coverage=True,
    )
    if not validation.is_valid:
        return None, None, validation.errors

    prediction_path = write_prediction(output_root, normalized)
    mast_submission = internal_to_mast_submission(normalized)
    mast_path = write_mast_output(output_root, case_id=case_id, submission=mast_submission)
    return prediction_path, mast_path, []


# ---------------------------------------------------------------------------
# Majority vote (for consensus mode)
# ---------------------------------------------------------------------------


def _majority_vote(
    results: list[dict[str, Any]],
    expected_option_ids: set[int],
) -> dict[str, Any]:
    """Majority vote across N independent evaluation passes.

    Per-option: count Appropriate vs Inappropriate votes.
    Ties go to Appropriate (favor completeness; omission is 76.6% of severe harm).
    Score = round(mean). Enforce score-grade consistency.
    """
    # Index votes by option_id
    votes: dict[int, list[dict[str, Any]]] = {}
    for result in results:
        for pred in result.get("predictions", []):
            oid = pred.get("Option")
            if isinstance(oid, int) and oid in expected_option_ids:
                votes.setdefault(oid, []).append(pred)

    final_predictions: list[dict[str, Any]] = []

    for oid in sorted(expected_option_ids):
        option_votes = votes.get(oid, [])

        if not option_votes:
            final_predictions.append({
                "Option": oid,
                "pred_score_1_9": 1,
                "GradeAI": "Inappropriate",
                "Rationale": "No evaluation available for this option.",
            })
            continue

        approp_count = sum(1 for v in option_votes if v.get("GradeAI") == "Appropriate")
        inapprop_count = len(option_votes) - approp_count

        # Ties go to Appropriate
        if approp_count >= inapprop_count:
            final_grade = "Appropriate"
            majority_votes = [v for v in option_votes if v.get("GradeAI") == "Appropriate"]
        else:
            final_grade = "Inappropriate"
            majority_votes = [v for v in option_votes if v.get("GradeAI") != "Appropriate"]

        # Average score across ALL votes
        scores = [v.get("pred_score_1_9", 5) for v in option_votes]
        avg_score = round(sum(scores) / len(scores))

        # Enforce score-grade consistency
        if final_grade == "Appropriate" and avg_score < 7:
            avg_score = 7
        elif final_grade == "Inappropriate" and avg_score >= 7:
            avg_score = 6

        # Use first majority-side rationale
        rationale = majority_votes[0].get("Rationale", "") if majority_votes else ""

        final_predictions.append({
            "Option": oid,
            "pred_score_1_9": avg_score,
            "GradeAI": final_grade,
            "Rationale": rationale,
        })

    return {"predictions": final_predictions}


# ---------------------------------------------------------------------------
# Panel aggregation: median scores + agreement analysis
# ---------------------------------------------------------------------------


def _aggregate_panel_scores(
    results: list[dict[str, Any]],
    expected_option_ids: set[int],
) -> dict[str, Any]:
    """Aggregate cross-model panel scores via median.

    Per-option: collect scores from all models, compute median (robust to
    single outlier). Grade from median: >=7 Appropriate, <7 Inappropriate.
    Use rationale from model whose score is closest to median.
    Missing options default to score=1, Inappropriate.
    """
    import statistics

    # Collect per-option scores and assessments
    option_data: dict[int, list[dict[str, Any]]] = {}
    for result in results:
        for pred in result.get("predictions", []):
            oid = pred.get("Option")
            if isinstance(oid, int) and oid in expected_option_ids:
                option_data.setdefault(oid, []).append(pred)

    final_predictions: list[dict[str, Any]] = []

    for oid in sorted(expected_option_ids):
        assessments = option_data.get(oid, [])

        if not assessments:
            final_predictions.append({
                "Option": oid,
                "pred_score_1_9": 1,
                "GradeAI": "Inappropriate",
                "Rationale": "No evaluation available for this option.",
            })
            continue

        scores = [a.get("pred_score_1_9", 5) for a in assessments]
        median_score = round(statistics.median(scores))

        # Grade from median
        grade = "Appropriate" if median_score >= 7 else "Inappropriate"

        # Select rationale from model whose score is closest to median
        best_assessment = min(
            assessments,
            key=lambda a: abs(a.get("pred_score_1_9", 5) - median_score),
        )
        rationale = best_assessment.get("Rationale", "")

        final_predictions.append({
            "Option": oid,
            "pred_score_1_9": median_score,
            "GradeAI": grade,
            "Rationale": rationale,
        })

    return {"predictions": final_predictions}


def _analyze_panel_agreement(
    results: list[dict[str, Any]],
    expected_option_ids: set[int],
    threshold: int = 3,
) -> dict[int, dict[str, Any]]:
    """Analyze per-option agreement across panel members.

    Per-option: compute score spread (max - min). If spread >= threshold,
    the option is disagreed.

    Returns dict mapping option_id to analysis:
        {scores, spread, agreed, model_assessments}
    """
    option_data: dict[int, list[dict[str, Any]]] = {}
    for idx, result in enumerate(results):
        for pred in result.get("predictions", []):
            oid = pred.get("Option")
            if isinstance(oid, int) and oid in expected_option_ids:
                entry = dict(pred)
                entry["_panel_index"] = idx
                option_data.setdefault(oid, []).append(entry)

    analysis: dict[int, dict[str, Any]] = {}

    for oid in sorted(expected_option_ids):
        assessments = option_data.get(oid, [])
        if not assessments:
            analysis[oid] = {
                "scores": [],
                "spread": 0,
                "agreed": True,
                "model_assessments": [],
            }
            continue

        scores = [a.get("pred_score_1_9", 5) for a in assessments]
        spread = max(scores) - min(scores)

        analysis[oid] = {
            "scores": scores,
            "spread": spread,
            "agreed": spread < threshold,
            "model_assessments": assessments,
        }

    return analysis


# ---------------------------------------------------------------------------
# Guideline context helper
# ---------------------------------------------------------------------------


def _get_guideline_context(config: AgentHarnessConfig, case_brief: dict[str, Any], options: list[dict[str, Any]]) -> str:
    """Retrieve and format guideline context if paths are configured."""
    if not config.guideline_paths:
        return ""
    result = retrieve_guideline_context(
        config.guideline_paths,
        case_brief,
        options,
    )
    return format_retrieval_for_prompt(result)


# ---------------------------------------------------------------------------
# Solo pipeline
# ---------------------------------------------------------------------------


def _run_solo_pipeline(
    *,
    provider: ProviderAdapter,
    config: AgentHarnessConfig,
    full_case: dict[str, Any],
    case_id: str,
    guideline_context: str,
    skill_context: str,
) -> CaseHarnessResult:
    """Single model, single pass. The baseline."""
    options = _case_options(full_case)
    case_brief = _build_default_brief(full_case, case_id)

    prompt = render_evaluator_prompt(
        case_brief,
        options,
        guideline_context=guideline_context,
        skill_context=skill_context or "",
        seed_token=config.seed_token,
    )

    eval_result = _run_stage_with_retry(
        provider=provider,
        prompt=prompt,
        schema_path=config.schema_path,
        model=config.model,
        timeout_sec=config.timeout_sec,
        cwd=config.cwd,
        max_retries=config.max_retries,
        role=AgentRole.EVALUATOR,
        case_id=case_id,
        output_root=config.output_root,
        provider_name=config.provider,
    )

    stages = {AgentRole.EVALUATOR.value: eval_result}

    if eval_result.status != "PASS" or eval_result.payload is None:
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages=stages,
            prediction_path=None,
            mast_output_path=None,
            last_errors=eval_result.last_errors,
        )

    expected_ids = _expected_option_ids(full_case)
    pred_path, mast_path, errors = _finalize_prediction(
        raw_prediction=eval_result.payload,
        case_id=case_id,
        expected_option_ids=expected_ids,
        output_root=config.output_root,
    )

    if errors:
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages=stages,
            prediction_path=None,
            mast_output_path=None,
            last_errors=errors,
        )

    return CaseHarnessResult(
        case_id=case_id,
        status="PASS",
        agent_mode=config.agent_mode.value,
        stages=stages,
        prediction_path=pred_path,
        mast_output_path=mast_path,
    )


# ---------------------------------------------------------------------------
# Consensus pipeline
# ---------------------------------------------------------------------------


def _run_consensus_pipeline(
    *,
    provider: ProviderAdapter,
    config: AgentHarnessConfig,
    full_case: dict[str, Any],
    case_id: str,
    guideline_context: str,
    skill_context: str,
) -> CaseHarnessResult:
    """N independent passes, majority vote.

    Partial failure OK: if >=1 pass succeeds, proceed.
    """
    options = _case_options(full_case)
    case_brief = _build_default_brief(full_case, case_id)
    n_samples = config.consensus_samples

    prompt = render_evaluator_prompt(
        case_brief,
        options,
        guideline_context=guideline_context,
        skill_context=skill_context or "",
        seed_token=config.seed_token,
    )

    stages: dict[str, StageResult] = {}
    successful_payloads: list[dict[str, Any]] = []

    # Run N independent passes
    def _run_pass(pass_idx: int) -> StageResult:
        return _run_stage_with_retry(
            provider=provider,
            prompt=prompt,
            schema_path=config.schema_path,
            model=config.model,
            timeout_sec=config.timeout_sec,
            cwd=config.cwd,
            max_retries=config.max_retries,
            role=AgentRole.EVALUATOR,
            case_id=case_id,
            output_root=config.output_root,
            provider_name=config.provider,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_samples, 6)) as executor:
        futures = {
            executor.submit(_run_pass, i): i
            for i in range(n_samples)
        }
        for future in concurrent.futures.as_completed(futures):
            pass_idx = futures[future]
            stage_result = future.result()
            stage_key = f"{AgentRole.EVALUATOR.value}_pass_{pass_idx}"
            stages[stage_key] = stage_result
            if stage_result.status == "PASS" and stage_result.payload is not None:
                successful_payloads.append(stage_result.payload)

    if not successful_payloads:
        all_errors = []
        for sr in stages.values():
            all_errors.extend(sr.last_errors)
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages=stages,
            prediction_path=None,
            mast_output_path=None,
            last_errors=all_errors or ["All consensus passes failed."],
        )

    # Majority vote
    expected_ids = _expected_option_ids(full_case)
    voted = _majority_vote(successful_payloads, expected_ids)
    voted["case_id"] = case_id

    # Write vote decision log
    vote_log = {
        "case_id": case_id,
        "mode": "consensus",
        "total_passes": n_samples,
        "successful_passes": len(successful_payloads),
        "failed_passes": n_samples - len(successful_payloads),
    }
    log_path = (
        config.output_root / "pipeline_logs" / "provider_output"
        / f"{utc_now_compact()}_{case_id}_consensus_decision_log.json"
    )
    write_json(log_path, vote_log)

    # Also store a pseudo-stage for the vote result
    stages["consensus_vote"] = StageResult(
        role=AgentRole.EVALUATOR,
        status="PASS",
        attempts=1,
        payload=voted,
    )

    pred_path, mast_path, errors = _finalize_prediction(
        raw_prediction=voted,
        case_id=case_id,
        expected_option_ids=expected_ids,
        output_root=config.output_root,
    )

    if errors:
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages=stages,
            prediction_path=None,
            mast_output_path=None,
            last_errors=errors,
        )

    return CaseHarnessResult(
        case_id=case_id,
        status="PASS",
        agent_mode=config.agent_mode.value,
        stages=stages,
        prediction_path=pred_path,
        mast_output_path=mast_path,
    )


# ---------------------------------------------------------------------------
# Panel pipeline (cross-model independent scoring + median aggregation)
# ---------------------------------------------------------------------------


def _run_panel_pipeline(
    *,
    config: AgentHarnessConfig,
    full_case: dict[str, Any],
    case_id: str,
    guideline_context: str,
    skill_context: str,
) -> CaseHarnessResult:
    """Cross-model panel: independent scoring by N diverse models, median aggregation.

    Requires config.panel_members with >= 2 entries.
    """
    panel_members = config.panel_members or []
    if len(panel_members) < 2:
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages={},
            prediction_path=None,
            mast_output_path=None,
            last_errors=["Panel mode requires >= 2 panel members."],
        )

    options = _case_options(full_case)
    case_brief = _build_default_brief(full_case, case_id)

    prompt = render_evaluator_prompt(
        case_brief,
        options,
        guideline_context=guideline_context,
        skill_context=skill_context or "",
        seed_token=config.seed_token,
    )

    # Create provider instances for each panel member
    member_providers: list[tuple[PanelMemberConfig, ProviderAdapter]] = []
    for member in panel_members:
        member_providers.append((member, get_provider(member.provider)))

    stages: dict[str, StageResult] = {}
    successful_payloads: list[dict[str, Any]] = []

    def _run_member(idx: int) -> tuple[int, StageResult]:
        member, provider_inst = member_providers[idx]
        result = _run_stage_with_retry(
            provider=provider_inst,
            prompt=prompt,
            schema_path=config.schema_path,
            model=member.model,
            timeout_sec=config.timeout_sec,
            cwd=config.cwd,
            max_retries=config.max_retries,
            role=AgentRole.EVALUATOR,
            case_id=case_id,
            output_root=config.output_root,
            provider_name=member.provider,
        )
        return idx, result

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(member_providers), 6)
    ) as executor:
        futures = {
            executor.submit(_run_member, i): i
            for i in range(len(member_providers))
        }
        for future in concurrent.futures.as_completed(futures):
            idx, stage_result = future.result()
            member = panel_members[idx]
            stage_key = f"panel_{member.provider}_{idx}"
            stages[stage_key] = stage_result
            if stage_result.status == "PASS" and stage_result.payload is not None:
                successful_payloads.append(stage_result.payload)

    if len(successful_payloads) < 2:
        all_errors = []
        for sr in stages.values():
            all_errors.extend(sr.last_errors)
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages=stages,
            prediction_path=None,
            mast_output_path=None,
            last_errors=all_errors or ["Panel needs >= 2 successful results for meaningful aggregation."],
        )

    expected_ids = _expected_option_ids(full_case)
    aggregated = _aggregate_panel_scores(successful_payloads, expected_ids)
    aggregated["case_id"] = case_id

    # Write panel decision log
    panel_log = {
        "case_id": case_id,
        "mode": "panel",
        "total_members": len(panel_members),
        "successful_members": len(successful_payloads),
        "failed_members": len(panel_members) - len(successful_payloads),
        "members": [
            {"provider": m.provider, "model": m.model}
            for m in panel_members
        ],
    }
    log_path = (
        config.output_root / "pipeline_logs" / "provider_output"
        / f"{utc_now_compact()}_{case_id}_panel_decision_log.json"
    )
    write_json(log_path, panel_log)

    # Write agreement analysis
    agreement = _analyze_panel_agreement(successful_payloads, expected_ids, config.agreement_threshold)
    agreement_log = {
        "case_id": case_id,
        "threshold": config.agreement_threshold,
        "options": {
            str(oid): {
                "scores": info["scores"],
                "spread": info["spread"],
                "agreed": info["agreed"],
            }
            for oid, info in agreement.items()
        },
    }
    agreement_path = (
        config.output_root / "pipeline_logs" / "provider_output"
        / f"{utc_now_compact()}_{case_id}_panel_agreement.json"
    )
    write_json(agreement_path, agreement_log)

    stages["panel_aggregate"] = StageResult(
        role=AgentRole.EVALUATOR,
        status="PASS",
        attempts=1,
        payload=aggregated,
    )

    pred_path, mast_path, errors = _finalize_prediction(
        raw_prediction=aggregated,
        case_id=case_id,
        expected_option_ids=expected_ids,
        output_root=config.output_root,
    )

    if errors:
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages=stages,
            prediction_path=None,
            mast_output_path=None,
            last_errors=errors,
        )

    return CaseHarnessResult(
        case_id=case_id,
        status="PASS",
        agent_mode=config.agent_mode.value,
        stages=stages,
        prediction_path=pred_path,
        mast_output_path=mast_path,
    )


# ---------------------------------------------------------------------------
# Council pipeline (panel + selective deliberation on disagreements)
# ---------------------------------------------------------------------------


def _run_council_pipeline(
    *,
    config: AgentHarnessConfig,
    full_case: dict[str, Any],
    case_id: str,
    guideline_context: str,
    skill_context: str,
) -> CaseHarnessResult:
    """Council mode: panel scoring + deliberation on disagreed options.

    Steps 1-5 are the same as panel (independent cross-model scoring).
    Then: analyze agreement, and for options where models disagree,
    run a deliberation stage with anonymized reviewer assessments.
    Fallback: if deliberation fails or no deliberation_provider, use panel median.
    """
    panel_members = config.panel_members or []
    if len(panel_members) < 2:
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages={},
            prediction_path=None,
            mast_output_path=None,
            last_errors=["Council mode requires >= 2 panel members."],
        )

    options = _case_options(full_case)
    case_brief = _build_default_brief(full_case, case_id)

    prompt = render_evaluator_prompt(
        case_brief,
        options,
        guideline_context=guideline_context,
        skill_context=skill_context or "",
        seed_token=config.seed_token,
    )

    # Create provider instances
    member_providers: list[tuple[PanelMemberConfig, ProviderAdapter]] = []
    for member in panel_members:
        member_providers.append((member, get_provider(member.provider)))

    stages: dict[str, StageResult] = {}
    successful_payloads: list[dict[str, Any]] = []

    def _run_member(idx: int) -> tuple[int, StageResult]:
        member, provider_inst = member_providers[idx]
        result = _run_stage_with_retry(
            provider=provider_inst,
            prompt=prompt,
            schema_path=config.schema_path,
            model=member.model,
            timeout_sec=config.timeout_sec,
            cwd=config.cwd,
            max_retries=config.max_retries,
            role=AgentRole.EVALUATOR,
            case_id=case_id,
            output_root=config.output_root,
            provider_name=member.provider,
        )
        return idx, result

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(member_providers), 6)
    ) as executor:
        futures = {
            executor.submit(_run_member, i): i
            for i in range(len(member_providers))
        }
        for future in concurrent.futures.as_completed(futures):
            idx, stage_result = future.result()
            member = panel_members[idx]
            stage_key = f"panel_{member.provider}_{idx}"
            stages[stage_key] = stage_result
            if stage_result.status == "PASS" and stage_result.payload is not None:
                successful_payloads.append(stage_result.payload)

    if len(successful_payloads) < 2:
        all_errors = []
        for sr in stages.values():
            all_errors.extend(sr.last_errors)
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages=stages,
            prediction_path=None,
            mast_output_path=None,
            last_errors=all_errors or ["Council needs >= 2 successful results."],
        )

    expected_ids = _expected_option_ids(full_case)

    # Panel aggregate (used for agreed options and as fallback)
    panel_aggregated = _aggregate_panel_scores(successful_payloads, expected_ids)

    # Analyze agreement
    agreement = _analyze_panel_agreement(
        successful_payloads, expected_ids, config.agreement_threshold,
    )

    agreed_ids = {oid for oid, info in agreement.items() if info["agreed"]}
    disagreed_ids = {oid for oid, info in agreement.items() if not info["agreed"]}

    # Build option text lookup
    option_texts = {}
    for opt in options:
        if isinstance(opt, dict) and isinstance(opt.get("option_id"), int):
            option_texts[opt["option_id"]] = opt.get("text", "")

    # Attempt deliberation for disagreed options
    deliberation_result = None
    if disagreed_ids and config.deliberation_provider:
        disagreed_options_for_prompt = []
        for oid in sorted(disagreed_ids):
            info = agreement[oid]
            assessments = []
            for assessment in info.get("model_assessments", []):
                assessments.append({
                    "score": assessment.get("pred_score_1_9", 5),
                    "grade": assessment.get("GradeAI", "Unknown"),
                    "rationale": assessment.get("Rationale", ""),
                })
            disagreed_options_for_prompt.append({
                "option_id": oid,
                "option_text": option_texts.get(oid, ""),
                "assessments": assessments,
            })

        delib_prompt = render_deliberation_prompt(
            case_brief,
            disagreed_options_for_prompt,
            guideline_context=guideline_context,
            seed_token=config.seed_token,
            threshold=config.agreement_threshold,
        )

        delib_provider = get_provider(config.deliberation_provider)
        delib_stage = _run_stage_with_retry(
            provider=delib_provider,
            prompt=delib_prompt,
            schema_path=config.schema_path,
            model=config.deliberation_model,
            timeout_sec=config.timeout_sec,
            cwd=config.cwd,
            max_retries=config.max_retries,
            role=AgentRole.EVALUATOR,
            case_id=case_id,
            output_root=config.output_root,
            provider_name=config.deliberation_provider,
        )
        stages["deliberation"] = delib_stage

        if delib_stage.status == "PASS" and delib_stage.payload is not None:
            deliberation_result = delib_stage.payload
        else:
            log.warning(
                "Deliberation failed for %s, falling back to panel median for disagreed options.",
                case_id,
            )
    elif disagreed_ids and not config.deliberation_provider:
        log.info(
            "Council mode: %d disagreed options but no deliberation_provider configured. "
            "Using panel median for all.",
            len(disagreed_ids),
        )

    # Merge: agreed options use panel median, disagreed use deliberation (if available)
    panel_preds_by_id = {
        p["Option"]: p for p in panel_aggregated.get("predictions", [])
    }

    delib_preds_by_id: dict[int, dict[str, Any]] = {}
    if deliberation_result:
        for p in deliberation_result.get("predictions", []):
            oid = p.get("Option")
            if isinstance(oid, int):
                delib_preds_by_id[oid] = p

    final_predictions: list[dict[str, Any]] = []
    for oid in sorted(expected_ids):
        if oid in disagreed_ids and oid in delib_preds_by_id:
            final_predictions.append(delib_preds_by_id[oid])
        else:
            final_predictions.append(
                panel_preds_by_id.get(oid, {
                    "Option": oid,
                    "pred_score_1_9": 1,
                    "GradeAI": "Inappropriate",
                    "Rationale": "No evaluation available.",
                })
            )

    final_result = {"case_id": case_id, "predictions": final_predictions}

    # Write council decision log
    council_log = {
        "case_id": case_id,
        "mode": "council",
        "total_members": len(panel_members),
        "successful_members": len(successful_payloads),
        "agreement_threshold": config.agreement_threshold,
        "agreed_options": sorted(agreed_ids),
        "disagreed_options": sorted(disagreed_ids),
        "deliberation_provider": config.deliberation_provider,
        "deliberation_model": config.deliberation_model,
        "deliberation_attempted": bool(disagreed_ids and config.deliberation_provider),
        "deliberation_succeeded": deliberation_result is not None,
    }
    log_path = (
        config.output_root / "pipeline_logs" / "provider_output"
        / f"{utc_now_compact()}_{case_id}_council_decision_log.json"
    )
    write_json(log_path, council_log)

    stages["council_merge"] = StageResult(
        role=AgentRole.EVALUATOR,
        status="PASS",
        attempts=1,
        payload=final_result,
    )

    pred_path, mast_path, errors = _finalize_prediction(
        raw_prediction=final_result,
        case_id=case_id,
        expected_option_ids=expected_ids,
        output_root=config.output_root,
    )

    if errors:
        return CaseHarnessResult(
            case_id=case_id,
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages=stages,
            prediction_path=None,
            mast_output_path=None,
            last_errors=errors,
        )

    return CaseHarnessResult(
        case_id=case_id,
        status="PASS",
        agent_mode=config.agent_mode.value,
        stages=stages,
        prediction_path=pred_path,
        mast_output_path=mast_path,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_case_harness(
    *,
    provider: ProviderAdapter,
    config: AgentHarnessConfig,
    full_case: dict[str, Any],
) -> CaseHarnessResult:
    """Run the agent harness pipeline on a single case.

    Dispatches to the appropriate pipeline based on config.agent_mode.
    """
    case_id = _case_id(full_case)
    if not case_id:
        return CaseHarnessResult(
            case_id="",
            status="FAIL",
            agent_mode=config.agent_mode.value,
            stages={},
            prediction_path=None,
            mast_output_path=None,
            last_errors=["FullCase is missing case.case_id."],
        )

    specialty = _case_specialty(full_case)
    skill_context = load_skill_context(
        config.skills_root,
        specialty,
        include_noharm_eval=config.include_noharm_eval_skill,
        include_references=config.include_skill_references,
    )

    # Guideline retrieval
    options = _case_options(full_case)
    case_brief = _build_default_brief(full_case, case_id)
    guideline_context = _get_guideline_context(config, case_brief, options)

    if config.agent_mode == AgentMode.SOLO:
        return _run_solo_pipeline(
            provider=provider,
            config=config,
            full_case=full_case,
            case_id=case_id,
            guideline_context=guideline_context,
            skill_context=skill_context,
        )
    elif config.agent_mode == AgentMode.CONSENSUS:
        return _run_consensus_pipeline(
            provider=provider,
            config=config,
            full_case=full_case,
            case_id=case_id,
            guideline_context=guideline_context,
            skill_context=skill_context,
        )
    elif config.agent_mode == AgentMode.PANEL:
        return _run_panel_pipeline(
            config=config,
            full_case=full_case,
            case_id=case_id,
            guideline_context=guideline_context,
            skill_context=skill_context,
        )
    elif config.agent_mode == AgentMode.COUNCIL:
        return _run_council_pipeline(
            config=config,
            full_case=full_case,
            case_id=case_id,
            guideline_context=guideline_context,
            skill_context=skill_context,
        )
    else:
        return _run_solo_pipeline(
            provider=provider,
            config=config,
            full_case=full_case,
            case_id=case_id,
            guideline_context=guideline_context,
            skill_context=skill_context,
        )


def run_agent_harness(
    config: AgentHarnessConfig,
    provider: ProviderAdapter | None = None,
) -> list[CaseHarnessResult]:
    """Run the agent harness on all configured cases.

    Args:
        config: Harness configuration.
        provider: Optional pre-built provider (for testing with MockProviderAdapter).

    Returns:
        List of CaseHarnessResult, one per input case.
    """
    ensure_output_layout(config.output_root)
    provider_adapter = provider or get_provider(config.provider)
    results: list[CaseHarnessResult] = []

    for path in config.full_case_paths:
        full_case = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(full_case, dict):
            results.append(
                CaseHarnessResult(
                    case_id=path.stem,
                    status="FAIL",
                    agent_mode=config.agent_mode.value,
                    stages={},
                    prediction_path=None,
                    mast_output_path=None,
                    last_errors=[f"FullCase must be JSON object: {path}"],
                )
            )
            continue
        results.append(
            run_case_harness(
                provider=provider_adapter,
                config=config,
                full_case=full_case,
            )
        )

    return results
