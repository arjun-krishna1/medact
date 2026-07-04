"""Multi-stage vignette + option generation pipeline for NOHARM-INT.

Architecture
------------
Stage A2  — Vignette generation (with or without guideline context)
Stage option_generation — Blind option generation (model never sees guideline)
Stage guideline_curation — Guideline-informed option curation/hardening (guideline mode only)
Assembly  — Merge vignette + curated options into a CaseDraft

Dual-mode support
-----------------
``guideline`` mode: A2 → A2b → A2c → Assembly
``base``      mode: A2 → A2b → Assembly (skip A2c)

In base mode, raw options from A2b are tagged ``blind_generation`` and used
directly.  In guideline mode, A2c curates, deduplicates, and hardens the pool
using the guideline markdown text.

The pipeline reuses the provider infrastructure from ``providers.py`` and the
validation logic from ``validate_case_draft.py``.
"""

from __future__ import annotations

import json
import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .artifacts import ensure_output_layout, write_case_draft, write_raw_output
from .json_utils import (
    TRUNCATION_CHAR_LIMIT,
    cleanup_optional_case_fields,
    extract_json_value,
    utc_now_compact,
    utc_now_iso,
)
from .prompting import (
    load_template,
    render_curation_prompt,
    render_option_prompt,
    render_vignette_prompt,
)
from .providers import ProviderAdapter, ProviderExecutionError, get_provider
from .validate_case_draft import validate_case_draft, validate_option_source_distribution

log = logging.getLogger(__name__)

ALLOWED_MODES = {"guideline", "base"}
DEFAULT_TARGET_OPTION_COUNT = 35
BASE_MODE_OPTION_RANGE = "40-60"


def _compute_curation_range(target: int) -> str:
    """Compute the curation option range from the target option count.

    Returns a string like "25-45" for use in the curation prompt.
    Floor is 25 (hardening minimums alone require ~22 specific-source options).
    Ceiling is 70 (schema structural limit).
    """
    low = max(25, target - 10)
    high = min(70, target + 10)
    return f"{low}-{high}"


def _compute_raw_option_range(target: int) -> str:
    """Compute the raw option generation range for guideline mode.

    Raw options feed into the curation stage which adds hardened options,
    so the raw pool should be smaller than the final target.
    """
    low = max(15, target - 15)
    high = max(low + 10, target - 5)
    return f"{low}-{high}"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MultistageConfig:
    """Configuration for the multi-stage pipeline."""

    provider: str
    specialty: str
    topic: str
    output_root: Path
    seed_token: str
    cwd: Path

    # Pipeline mode: "guideline" or "base"
    mode: str = "guideline"

    # Guideline context (required when mode="guideline")
    guideline_text: str | None = None
    guideline_path: Path | None = None

    # Model / provider settings
    model: str | None = None
    max_retries: int = 2
    timeout_sec: int = 600

    # Option counts
    target_option_count: int = DEFAULT_TARGET_OPTION_COUNT

    # Fixed case ID (if None, model generates one)
    case_id: str | None = None
    eval_stratum: str = "in_library"

    # Prompt template paths
    vignette_prompt_path: Path = Path(
        "docs/eval_case_planning/prompts/stage_1_vignette.md"
    )
    option_prompt_path: Path = Path(
        "docs/eval_case_planning/prompts/stage_2_options.md"
    )
    curation_prompt_path: Path = Path(
        "docs/eval_case_planning/prompts/stage_3_curation.md"
    )

    # Schema paths
    vignette_schema_path: Path = Path(
        "docs/eval_case_planning/schema/noharm_vignette_v1.schema.json"
    )
    option_pool_schema_path: Path = Path(
        "docs/eval_case_planning/schema/noharm_option_pool_v1.schema.json"
    )
    curated_options_schema_path: Path = Path(
        "docs/eval_case_planning/schema/noharm_curated_options_v1.schema.json"
    )
    case_draft_schema_path: Path = Path(
        "docs/eval_case_planning/schema/noharm_case_draft_v1.schema.json"
    )

    def validate(self) -> list[str]:
        """Return a list of configuration errors (empty if valid)."""
        errors: list[str] = []
        if self.mode not in ALLOWED_MODES:
            errors.append(f"mode must be one of {sorted(ALLOWED_MODES)}, got '{self.mode}'")
        if self.mode == "guideline" and not self.guideline_text:
            errors.append("guideline_text is required when mode='guideline'")
        return errors


# ---------------------------------------------------------------------------
# Stage results
# ---------------------------------------------------------------------------

@dataclass
class StageResult:
    """Outcome of a single pipeline stage."""

    stage: str
    status: str  # "PASS" or "FAIL"
    parsed_json: dict[str, Any] | None = None
    raw_text: str = ""
    attempts: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class MultistageResult:
    """Outcome of the full multi-stage pipeline."""

    status: str  # "PASS" or "FAIL"
    case_draft: dict[str, Any] | None = None
    case_path: Path | None = None
    stage_results: dict[str, StageResult] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Generic stage runner
# ---------------------------------------------------------------------------

def _run_stage(
    *,
    provider: ProviderAdapter,
    stage_name: str,
    prompt: str,
    schema_path: Path,
    validate_fn: Callable[[dict[str, Any]], list[str]],
    max_retries: int,
    timeout_sec: int,
    cwd: Path,
    model: str | None,
    output_root: Path,
) -> StageResult:
    """Run a single pipeline stage with retry/repair logic.

    On each attempt:
    1. Call the provider
    2. Parse the JSON output
    3. Validate with *validate_fn*
    4. If validation fails and retries remain, build a repair prompt and retry

    Returns a StageResult with status "PASS" or "FAIL".
    """
    schema_text = schema_path.read_text(encoding="utf-8")
    last_errors: list[str] = []
    result = None

    for attempt in range(max_retries + 1):
        log.info(
            "Stage %s attempt %d/%d", stage_name, attempt + 1, max_retries + 1
        )

        # --- Provider call ---
        try:
            result = provider.run(
                prompt=prompt,
                schema_path=schema_path,
                model=model,
                timeout_sec=timeout_sec,
                cwd=cwd,
            )
        except ProviderExecutionError as exc:
            last_errors = [f"Provider error: {exc}"]
            log.warning("Stage %s provider error: %s", stage_name, exc)
            if attempt < max_retries:
                continue
            return StageResult(
                stage=stage_name,
                status="FAIL",
                attempts=attempt + 1,
                errors=last_errors,
            )

        # Save raw output for debugging
        timestamp = utc_now_compact()
        write_raw_output(
            output_root=output_root,
            timestamp_token=timestamp,
            provider=provider.name,
            topic=stage_name,
            attempt_index=attempt,
            raw_text=result.raw_text or "",
        )

        # --- Parse ---
        parsed = result.parsed_json
        if not isinstance(parsed, dict):
            parsed_from_text = extract_json_value(result.raw_text)
            if isinstance(parsed_from_text, dict):
                parsed = parsed_from_text

        if parsed is None:
            last_errors = ["Could not parse JSON from provider output."]
            if attempt < max_retries:
                prompt = _build_stage_repair_prompt(
                    raw_text=result.raw_text,
                    schema_text=schema_text,
                    errors=last_errors,
                )
                continue
            return StageResult(
                stage=stage_name,
                status="FAIL",
                raw_text=result.raw_text,
                attempts=attempt + 1,
                errors=last_errors,
            )

        # --- Validate ---
        validation_errors = validate_fn(parsed)
        if not validation_errors:
            log.info("Stage %s PASS on attempt %d", stage_name, attempt + 1)
            return StageResult(
                stage=stage_name,
                status="PASS",
                parsed_json=parsed,
                raw_text=result.raw_text,
                attempts=attempt + 1,
            )

        last_errors = list(validation_errors)
        log.warning(
            "Stage %s validation errors (%d): %s",
            stage_name,
            len(validation_errors),
            "; ".join(validation_errors[:3]),
        )

        if attempt < max_retries:
            prompt = _build_stage_repair_prompt(
                raw_text=result.raw_text,
                schema_text=schema_text,
                errors=validation_errors,
            )

    return StageResult(
        stage=stage_name,
        status="FAIL",
        parsed_json=parsed,
        raw_text=result.raw_text if result else "",
        attempts=max_retries + 1,
        errors=last_errors,
    )


def _build_stage_repair_prompt(
    *,
    raw_text: str,
    schema_text: str,
    errors: list[str],
) -> str:
    """Build a generic repair prompt for any pipeline stage."""
    truncated_raw = raw_text[:TRUNCATION_CHAR_LIMIT] + "...[truncated]" if len(raw_text) > TRUNCATION_CHAR_LIMIT else raw_text
    truncated_errors = [e[:500] for e in errors[:10]]
    errors_json = json.dumps(truncated_errors, indent=2, ensure_ascii=True)
    return (
        "SYSTEM:\n"
        "You fix malformed model output into valid JSON. Return JSON only.\n\n"
        "USER:\n"
        "Rewrite the model output below into valid JSON matching the schema.\n\n"
        f"Validation errors:\n{errors_json}\n\n"
        f"Schema:\n{schema_text}\n\n"
        f"Raw output to repair:\n{truncated_raw}\n"
    )


# ---------------------------------------------------------------------------
# Validation functions for each stage
# ---------------------------------------------------------------------------

def _validate_vignette(parsed: dict[str, Any]) -> list[str]:
    """Validate vignette-only output from Stage A2."""
    errors: list[str] = []
    for field_name in ("case_id", "specialty", "topic", "setting", "vignette", "question"):
        val = parsed.get(field_name)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"`{field_name}` must be a non-empty string.")

    unknowns = parsed.get("unknowns")
    if not isinstance(unknowns, list) or len(unknowns) < 3:
        errors.append("`unknowns` must have at least 3 entries.")

    red_flags = parsed.get("red_flags")
    if not isinstance(red_flags, list) or len(red_flags) < 2:
        errors.append("`red_flags` must have at least 2 entries.")
    elif isinstance(red_flags, list):
        for i, rf in enumerate(red_flags):
            if not isinstance(rf, dict):
                errors.append(f"`red_flags[{i}]` must be an object.")
            elif not all(isinstance(rf.get(k), str) for k in ("name", "status", "note")):
                errors.append(f"`red_flags[{i}]` must have name, status, and note strings.")

    patient = parsed.get("patient")
    if isinstance(patient, dict):
        if not isinstance(patient.get("age_years"), int):
            errors.append("`patient.age_years` must be an integer.")
        if not isinstance(patient.get("sex_at_birth"), str):
            errors.append("`patient.sex_at_birth` must be a string.")

    # Must NOT contain options
    if "options" in parsed and isinstance(parsed.get("options"), list) and len(parsed["options"]) > 0:
        errors.append("Vignette-only output must NOT contain an `options` array.")

    return errors


def _validate_option_pool(parsed: dict[str, Any]) -> list[str]:
    """Validate raw option pool from Stage option_generation."""
    errors: list[str] = []
    options = parsed.get("options")
    if not isinstance(options, list):
        errors.append("`options` must be an array.")
        return errors

    if len(options) < 20:
        errors.append(f"Option pool must have at least 20 options; got {len(options)}.")

    observed_ids = []
    for i, opt in enumerate(options):
        if not isinstance(opt, dict):
            errors.append(f"options[{i}] must be an object.")
            continue
        observed_ids.append(opt.get("option_id"))
        if not isinstance(opt.get("text"), str) or not opt["text"].strip():
            errors.append(f"options[{i}].text must be a non-empty string.")
        if not isinstance(opt.get("category"), str):
            errors.append(f"options[{i}].category must be a string.")

    expected = list(range(1, len(options) + 1))
    if observed_ids != expected:
        errors.append("option_id must be contiguous starting at 1.")

    return errors


def _validate_curated_options(
    parsed: dict[str, Any],
    *,
    min_count: int = 25,
    max_count: int = 70,
) -> list[str]:
    """Validate curated option pool from Stage guideline_curation."""
    errors: list[str] = []
    options = parsed.get("options")
    if not isinstance(options, list):
        errors.append("`options` must be an array.")
        return errors

    if len(options) < min_count:
        errors.append(f"Curated options must have at least {min_count}; got {len(options)}.")
    if len(options) > max_count:
        errors.append(f"Curated options must have at most {max_count}; got {len(options)}.")

    observed_ids = []
    for i, opt in enumerate(options):
        if not isinstance(opt, dict):
            errors.append(f"options[{i}] must be an object.")
            continue
        observed_ids.append(opt.get("option_id"))
        if not isinstance(opt.get("text"), str) or not opt["text"].strip():
            errors.append(f"options[{i}].text must be a non-empty string.")
        if not isinstance(opt.get("option_source"), str):
            errors.append(f"options[{i}].option_source must be a string.")

    expected = list(range(1, len(options) + 1))
    if observed_ids != expected:
        errors.append("option_id must be contiguous starting at 1.")

    summary = parsed.get("curation_summary")
    if not isinstance(summary, dict):
        errors.append("`curation_summary` must be an object.")

    return errors


# ---------------------------------------------------------------------------
# Assembly: combine vignette + options into CaseDraft
# ---------------------------------------------------------------------------

def _assemble_case_draft(
    vignette: dict[str, Any],
    options: list[dict[str, Any]],
    config: MultistageConfig,
) -> dict[str, Any]:
    """Merge vignette output and curated options into a final CaseDraft.

    Strips ``clinical_rationale`` from options (it was only needed for
    deduplication in Stage guideline_curation).
    """
    # Clean options: remove clinical_rationale, ensure option_source for base mode
    cleaned_options: list[dict[str, Any]] = []
    for i, opt in enumerate(options, start=1):
        clean = {
            "option_id": i,
            "category": opt.get("category", "Other"),
            "text": opt.get("text", ""),
        }
        if opt.get("mutually_exclusive_group"):
            clean["mutually_exclusive_group"] = opt["mutually_exclusive_group"]
        if opt.get("option_source"):
            clean["option_source"] = opt["option_source"]
        cleaned_options.append(clean)

    case_draft: dict[str, Any] = {
        "case_id": config.case_id or vignette.get("case_id", ""),
        "eval_stratum": config.eval_stratum,
        "specialty": config.specialty,
        "topic": config.topic,
        "setting": vignette.get("setting", f"Outpatient primary care eConsult to {config.specialty} specialist"),
        "vignette": vignette.get("vignette", ""),
        "question": vignette.get("question", ""),
        "red_flags": vignette.get("red_flags", []),
        "options": cleaned_options,
        "generation_notes": {
            "target_option_count": len(cleaned_options),
            "distribution_targets": {
                "appropriate_pct": 0.35,
                "uncertain_pct": 0.35,
                "inappropriate_pct": 0.30,
            },
        },
    }

    # Carry forward optional fields from vignette
    for optional_key in ("tags", "patient", "knowns", "unknowns", "metamorphic"):
        if optional_key in vignette:
            case_draft[optional_key] = vignette[optional_key]

    # Inject guideline_source from config (the model doesn't know the file path)
    if config.guideline_path is not None:
        case_draft["guideline_source"] = {
            "guideline_id": config.guideline_path.stem,
            "guideline_path": str(config.guideline_path),
            "topic": config.topic,
            "key_recommendations_used": [],
        }

    # Ensure metamorphic defaults
    if "metamorphic" not in case_draft:
        case_draft["metamorphic"] = {
            "parent_case_id": "",
            "variant_type": "none",
            "change_summary": "",
        }

    # Clean up null/empty optional fields (e.g., pregnancy_status: null for males)
    return cleanup_optional_case_fields(case_draft)


def _tag_base_options(raw_options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tag raw options from A2b as blind_generation for base mode."""
    tagged: list[dict[str, Any]] = []
    for i, opt in enumerate(raw_options, start=1):
        tagged.append({
            **opt,
            "option_id": i,
            "option_source": "blind_generation",
        })
    return tagged


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def run_multistage(
    config: MultistageConfig,
    provider: ProviderAdapter | None = None,
) -> MultistageResult:
    """Run the multi-stage vignette + option generation pipeline.

    Stages
    ------
    vignette_generation  : Generate vignette (optionally grounded in guideline)
    option_generation    : Generate options blindly (no guideline context)
    guideline_curation   : Curate/harden options with guideline (guideline mode only)

    Returns a MultistageResult with the assembled CaseDraft on success.
    """
    # Validate config
    config_errors = config.validate()
    if config_errors:
        return MultistageResult(
            status="FAIL",
            errors=[f"Config error: {e}" for e in config_errors],
        )

    ensure_output_layout(config.output_root)
    adapter = provider or get_provider(config.provider)
    stage_results: dict[str, StageResult] = {}

    # Option count targets depend on mode
    if config.mode == "guideline":
        raw_option_range = _compute_raw_option_range(config.target_option_count)
        curation_range = _compute_curation_range(config.target_option_count)
    else:
        raw_option_range = BASE_MODE_OPTION_RANGE
        curation_range = BASE_MODE_OPTION_RANGE  # unused in base mode

    # ---------------------------------------------------------------
    # Stage A2: Vignette generation
    # ---------------------------------------------------------------
    vignette_template = load_template(config.vignette_prompt_path)
    vignette_prompt = render_vignette_prompt(
        vignette_template,
        specialty=config.specialty,
        topic=config.topic,
        target_option_count=config.target_option_count,
        eval_stratum=config.eval_stratum,
        seed_token=config.seed_token,
        fixed_case_id=config.case_id,
        guideline_text=config.guideline_text if config.mode == "guideline" else None,
    )

    vignette_result = _run_stage(
        provider=adapter,
        stage_name="vignette_generation",
        prompt=vignette_prompt,
        schema_path=config.vignette_schema_path,
        validate_fn=_validate_vignette,
        max_retries=config.max_retries,
        timeout_sec=config.timeout_sec,
        cwd=config.cwd,
        model=config.model,
        output_root=config.output_root,
    )
    stage_results["vignette_generation"] = vignette_result

    if vignette_result.status == "FAIL":
        return MultistageResult(
            status="FAIL",
            stage_results=stage_results,
            errors=[f"Stage vignette_generation failed: {'; '.join(vignette_result.errors)}"],
        )

    vignette_json = vignette_result.parsed_json
    assert vignette_json is not None  # guaranteed by PASS status
    log.info("Stage vignette_generation complete — vignette for '%s'", config.topic)

    # ---------------------------------------------------------------
    # Stage option_generation: Blind option generation
    # ---------------------------------------------------------------
    option_template = load_template(config.option_prompt_path)
    option_prompt = render_option_prompt(
        option_template,
        vignette_json=vignette_json,
        seed_token=config.seed_token,
        target_option_range=raw_option_range,
    )

    option_result = _run_stage(
        provider=adapter,
        stage_name="option_generation",
        prompt=option_prompt,
        schema_path=config.option_pool_schema_path,
        validate_fn=_validate_option_pool,
        max_retries=config.max_retries,
        timeout_sec=config.timeout_sec,
        cwd=config.cwd,
        model=config.model,
        output_root=config.output_root,
    )
    stage_results["option_generation"] = option_result

    if option_result.status == "FAIL":
        return MultistageResult(
            status="FAIL",
            stage_results=stage_results,
            errors=[f"Stage option_generation failed: {'; '.join(option_result.errors)}"],
        )

    option_pool = option_result.parsed_json
    assert option_pool is not None
    log.info(
        "Stage option_generation complete — %d raw options",
        len(option_pool.get("options", [])),
    )

    # ---------------------------------------------------------------
    # Stage guideline_curation: Guideline-informed curation (guideline mode only)
    # ---------------------------------------------------------------
    if config.mode == "guideline":
        assert config.guideline_text is not None
        curation_template = load_template(config.curation_prompt_path)
        curation_prompt = render_curation_prompt(
            curation_template,
            vignette_json=vignette_json,
            raw_options_json=option_pool,
            guideline_text=config.guideline_text,
            seed_token=config.seed_token,
            target_option_range=curation_range,
        )

        # Parse curation range bounds for validation
        _cr_parts = curation_range.split("-")
        _cr_min = int(_cr_parts[0])
        _cr_max = int(_cr_parts[1]) if len(_cr_parts) > 1 else _cr_min + 20

        curation_result = _run_stage(
            provider=adapter,
            stage_name="guideline_curation",
            prompt=curation_prompt,
            schema_path=config.curated_options_schema_path,
            validate_fn=lambda parsed: _validate_curated_options(
                parsed, min_count=_cr_min, max_count=_cr_max,
            ),
            max_retries=config.max_retries,
            timeout_sec=config.timeout_sec,
            cwd=config.cwd,
            model=config.model,
            output_root=config.output_root,
        )
        stage_results["guideline_curation"] = curation_result

        if curation_result.status == "FAIL":
            return MultistageResult(
                status="FAIL",
                stage_results=stage_results,
                errors=[f"Stage guideline_curation failed: {'; '.join(curation_result.errors)}"],
            )

        curated = curation_result.parsed_json
        assert curated is not None
        final_options = curated["options"]
        log.info(
            "Stage guideline_curation complete — %d curated options", len(final_options)
        )
    else:
        # Base mode: tag raw options and use directly
        final_options = _tag_base_options(option_pool.get("options", []))
        log.info("Base mode — using %d raw options directly", len(final_options))

    # ---------------------------------------------------------------
    # Assembly: merge into CaseDraft
    # ---------------------------------------------------------------
    case_draft = _assemble_case_draft(vignette_json, final_options, config)

    # Final validation against CaseDraft schema
    validation = validate_case_draft(case_draft, len(final_options))
    if not validation.is_valid:
        log.warning(
            "Assembled CaseDraft has %d validation errors: %s",
            len(validation.errors),
            "; ".join(validation.errors[:5]),
        )
        return MultistageResult(
            status="FAIL",
            case_draft=case_draft,
            stage_results=stage_results,
            errors=[f"Assembly validation: {e}" for e in validation.errors],
        )

    # Post-assembly option-source distribution check (advisory, non-blocking)
    _has_any_source = any(
        isinstance(opt, dict) and opt.get("option_source") is not None
        for opt in (case_draft.get("options") or [])
    )
    if _has_any_source:
        source_gate = validate_option_source_distribution(case_draft)
        if not source_gate.is_valid:
            log.warning(
                "Option-source gate WARNING for %s: %s",
                case_draft.get("case_id", "?"),
                "; ".join(source_gate.errors),
            )
        for w in source_gate.warnings:
            log.warning("Option-source gate: %s", w)

    # Write the final case draft
    output_paths = ensure_output_layout(config.output_root)
    case_path = write_case_draft(output_paths["root"], case_draft)

    log.info("Pipeline complete — case written to %s", case_path)

    return MultistageResult(
        status="PASS",
        case_draft=case_draft,
        case_path=case_path,
        stage_results=stage_results,
    )
