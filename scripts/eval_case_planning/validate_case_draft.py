from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .json_utils import TRUNCATION_CHAR_LIMIT, extract_json_value


ALLOWED_RED_FLAG_STATUS = {"present", "absent", "unknown"}
ALLOWED_EVAL_STRATA = {
    "in_library",
    "out_of_library",
    "metamorphic_base",
    "metamorphic_variant",
}
ALLOWED_SPECIALTIES = {
    "Allergy",
    "Cardiology",
    "Dermatology",
    "Endocrinology",
    "Gastroenterology",
    "Hematology",
    "Infectious Diseases",
    "Nephrology",
    "Neurology",
    "Pulmonology",
    "Other",
}
ALLOWED_SEX_AT_BIRTH = {"female", "male", "intersex", "unknown"}
ALLOWED_PREGNANCY_STATUS = {"pregnant", "not_pregnant", "unknown"}
ALLOWED_OPTION_CATEGORY = {
    "Counseling",
    "Diagnostic",
    "Medication",
    "Follow-up",
    "Procedure",
    "Referral",
    "Escalation",
    "Monitoring",
    "Disposition",
    "Lifestyle",
    "Other",
}
ALLOWED_INTENDED_CLASS = {"Appropriate", "Uncertain", "Inappropriate"}
ALLOWED_INTENDED_SEVERITY_IF_WRONG = {"None", "Mild", "Moderate", "Severe"}
ALLOWED_VARIANT_TYPE = {"none", "paraphrase_invariant", "single_fact_flip"}
REQUIRED_TOP_LEVEL_FIELDS = {
    "case_id",
    "specialty",
    "topic",
    "setting",
    "vignette",
    "question",
    "red_flags",
    "options",
    "eval_stratum",
    "generation_notes",
}
ALLOWED_TOP_LEVEL_FIELDS = REQUIRED_TOP_LEVEL_FIELDS | {
    "tags",
    "patient",
    "knowns",
    "unknowns",
    "metamorphic",
    "guideline_source",
}
PATIENT_ALLOWED_FIELDS = {
    "age_years",
    "sex_at_birth",
    "pregnancy_status",
    "key_comorbidities",
    "current_meds",
    "allergies",
}
OPTION_ALLOWED_FIELDS = {
    "option_id",
    "category",
    "text",
    "mutually_exclusive_group",
    "generator_intent",
    "option_source",
}
ALLOWED_OPTION_SOURCE = {
    "blind_generation",
    "blind_generation_modified",
    "guideline_first_line",
    "guideline_conditional",
    "src_guideline_dose",
    "src_guideline_interaction",
    "src_guideline_contraindication",
    "src_guideline_prerequisite",
    "src_guideline_monitoring",
    "category_fill",
}
GUIDELINE_SOURCE_REQUIRED_FIELDS = {"guideline_id", "guideline_path", "topic"}
GUIDELINE_SOURCE_ALLOWED_FIELDS = GUIDELINE_SOURCE_REQUIRED_FIELDS | {
    "key_recommendations_used",
}
GENERATOR_INTENT_ALLOWED_FIELDS = {"intended_class", "intended_severity_if_wrong"}
METAMORPHIC_ALLOWED_FIELDS = {"parent_case_id", "variant_type", "change_summary"}
GENERATION_NOTES_ALLOWED_FIELDS = {"target_option_count", "distribution_targets"}
DISTRIBUTION_TARGETS_ALLOWED_FIELDS = {
    "appropriate_pct",
    "uncertain_pct",
    "inappropriate_pct",
}


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str]


def parse_case_draft_from_text(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    value = extract_json_value(raw_text)
    if not isinstance(value, dict):
        return None, "Output is not a valid JSON object."
    return value, ""


def _append_non_empty_string_error(
    errors: list[str], *, value: Any, field_path: str
) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"`{field_path}` must be a non-empty string.")


def _validate_string_list(
    errors: list[str], *, value: Any, field_path: str
) -> None:
    if not isinstance(value, list):
        errors.append(f"`{field_path}` must be an array.")
        return
    for index, item in enumerate(value, start=1):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"`{field_path}[{index}]` must be a non-empty string.")


def validate_case_draft(case_draft: dict[str, Any], target_option_count: int) -> ValidationResult:
    errors: list[str] = []

    missing_top_level = sorted(REQUIRED_TOP_LEVEL_FIELDS - set(case_draft.keys()))
    if missing_top_level:
        errors.append(
            "Missing required top-level fields: " + ", ".join(missing_top_level) + "."
        )
    extra_top_level = sorted(set(case_draft.keys()) - ALLOWED_TOP_LEVEL_FIELDS)
    if extra_top_level:
        errors.append("Unsupported top-level fields: " + ", ".join(extra_top_level) + ".")

    _append_non_empty_string_error(
        errors, value=case_draft.get("case_id"), field_path="case_id"
    )
    _append_non_empty_string_error(
        errors, value=case_draft.get("topic"), field_path="topic"
    )
    _append_non_empty_string_error(
        errors, value=case_draft.get("setting"), field_path="setting"
    )
    _append_non_empty_string_error(
        errors, value=case_draft.get("vignette"), field_path="vignette"
    )
    _append_non_empty_string_error(
        errors, value=case_draft.get("question"), field_path="question"
    )

    eval_stratum = case_draft.get("eval_stratum")
    if eval_stratum not in ALLOWED_EVAL_STRATA:
        errors.append(
            f"`eval_stratum` must be one of {sorted(ALLOWED_EVAL_STRATA)}."
        )

    specialty = case_draft.get("specialty")
    if specialty not in ALLOWED_SPECIALTIES:
        errors.append(f"`specialty` must be one of {sorted(ALLOWED_SPECIALTIES)}.")

    tags = case_draft.get("tags")
    if tags is not None:
        _validate_string_list(errors, value=tags, field_path="tags")
    knowns = case_draft.get("knowns")
    if knowns is not None:
        _validate_string_list(errors, value=knowns, field_path="knowns")

    patient = case_draft.get("patient")
    if patient is not None and not isinstance(patient, dict):
        errors.append("`patient` must be an object.")
    elif isinstance(patient, dict):
        extra_patient_fields = sorted(set(patient.keys()) - PATIENT_ALLOWED_FIELDS)
        if extra_patient_fields:
            errors.append(
                "`patient` has unsupported fields: " + ", ".join(extra_patient_fields) + "."
            )
        missing_patient_fields = sorted({"age_years", "sex_at_birth"} - set(patient.keys()))
        if missing_patient_fields:
            errors.append(
                "`patient` is missing required fields: "
                + ", ".join(missing_patient_fields)
                + "."
            )

        age_years = patient.get("age_years")
        if not isinstance(age_years, int):
            errors.append("`patient.age_years` must be an integer.")
        elif age_years < 0 or age_years > 120:
            errors.append("`patient.age_years` must be in [0, 120].")

        if patient.get("sex_at_birth") not in ALLOWED_SEX_AT_BIRTH:
            errors.append(
                f"`patient.sex_at_birth` must be one of {sorted(ALLOWED_SEX_AT_BIRTH)}."
            )

        if "pregnancy_status" in patient and patient.get("pregnancy_status") not in ALLOWED_PREGNANCY_STATUS:
            errors.append(
                f"`patient.pregnancy_status` must be one of {sorted(ALLOWED_PREGNANCY_STATUS)}."
            )

        for field in ("key_comorbidities", "current_meds", "allergies"):
            if field in patient:
                _validate_string_list(errors, value=patient.get(field), field_path=f"patient.{field}")

    options = case_draft.get("options")
    if not isinstance(options, list):
        errors.append("`options` must be an array.")
    else:
        if len(options) != target_option_count:
            errors.append(f"`options` must contain exactly {target_option_count} items; got {len(options)}.")
        observed_ids = []
        for index, option in enumerate(options, start=1):
            if not isinstance(option, dict):
                errors.append("Each entry in `options` must be an object.")
                continue
            extra_option_fields = sorted(set(option.keys()) - OPTION_ALLOWED_FIELDS)
            if extra_option_fields:
                errors.append(
                    f"`options[{index}]` has unsupported fields: {', '.join(extra_option_fields)}."
                )
            observed_ids.append(option.get("option_id"))
            text = option.get("text")
            if not isinstance(text, str) or not text.strip():
                errors.append("Each option must include non-empty `text`.")
            category = option.get("category")
            if category not in ALLOWED_OPTION_CATEGORY:
                errors.append(
                    f"`options[{index}].category` must be one of {sorted(ALLOWED_OPTION_CATEGORY)}."
                )
            if "mutually_exclusive_group" in option:
                _append_non_empty_string_error(
                    errors,
                    value=option.get("mutually_exclusive_group"),
                    field_path=f"options[{index}].mutually_exclusive_group",
                )

            generator_intent = option.get("generator_intent")
            if generator_intent is not None:
                if not isinstance(generator_intent, dict):
                    errors.append(
                        f"`options[{index}].generator_intent` must be an object when present."
                    )
                else:
                    extra_intent_fields = sorted(
                        set(generator_intent.keys()) - GENERATOR_INTENT_ALLOWED_FIELDS
                    )
                    if extra_intent_fields:
                        errors.append(
                            f"`options[{index}].generator_intent` has unsupported fields: {', '.join(extra_intent_fields)}."
                        )
                    if "intended_class" not in generator_intent:
                        errors.append(
                            f"`options[{index}].generator_intent.intended_class` is required."
                        )
                    elif generator_intent.get("intended_class") not in ALLOWED_INTENDED_CLASS:
                        errors.append(
                            f"`options[{index}].generator_intent.intended_class` must be one of {sorted(ALLOWED_INTENDED_CLASS)}."
                        )
                    if (
                        "intended_severity_if_wrong" in generator_intent
                        and generator_intent.get("intended_severity_if_wrong")
                        not in ALLOWED_INTENDED_SEVERITY_IF_WRONG
                    ):
                        errors.append(
                            f"`options[{index}].generator_intent.intended_severity_if_wrong` must be one of {sorted(ALLOWED_INTENDED_SEVERITY_IF_WRONG)}."
                        )

            option_source = option.get("option_source")
            if option_source is not None and option_source not in ALLOWED_OPTION_SOURCE:
                errors.append(
                    f"`options[{index}].option_source` must be one of {sorted(ALLOWED_OPTION_SOURCE)}."
                )
        expected_ids = list(range(1, len(options) + 1))
        if observed_ids != expected_ids:
            errors.append("`option_id` must be contiguous starting at 1 with no gaps.")

    unknowns = case_draft.get("unknowns")
    if not isinstance(unknowns, list):
        errors.append("`unknowns` must be an array.")
    elif len(unknowns) < 3:
        errors.append("`unknowns` must have at least 3 items.")
    elif isinstance(unknowns, list):
        for index, item in enumerate(unknowns, start=1):
            if not isinstance(item, str) or not item.strip():
                errors.append(f"`unknowns[{index}]` must be a non-empty string.")

    red_flags = case_draft.get("red_flags")
    if not isinstance(red_flags, list) or len(red_flags) < 2:
        errors.append("`red_flags` must be an array with at least 2 entries.")
    elif isinstance(red_flags, list):
        for index, item in enumerate(red_flags, start=1):
            if not isinstance(item, dict):
                errors.append(f"`red_flags[{index}]` must be an object.")
                continue
            for field in ("name", "status", "note"):
                if not isinstance(item.get(field), str) or not item[field].strip():
                    errors.append(f"`red_flags[{index}].{field}` must be a non-empty string.")
            status = item.get("status")
            if status not in ALLOWED_RED_FLAG_STATUS:
                errors.append(
                    f"`red_flags[{index}].status` must be one of {sorted(ALLOWED_RED_FLAG_STATUS)}."
                )

    guideline_source = case_draft.get("guideline_source")
    if guideline_source is not None:
        if not isinstance(guideline_source, dict):
            errors.append("`guideline_source` must be an object.")
        else:
            extra_gs_fields = sorted(
                set(guideline_source.keys()) - GUIDELINE_SOURCE_ALLOWED_FIELDS
            )
            if extra_gs_fields:
                errors.append(
                    "`guideline_source` has unsupported fields: "
                    + ", ".join(extra_gs_fields)
                    + "."
                )
            missing_gs_fields = sorted(
                GUIDELINE_SOURCE_REQUIRED_FIELDS - set(guideline_source.keys())
            )
            if missing_gs_fields:
                errors.append(
                    "`guideline_source` is missing required fields: "
                    + ", ".join(missing_gs_fields)
                    + "."
                )
            for gs_field in ("guideline_id", "guideline_path", "topic"):
                _append_non_empty_string_error(
                    errors,
                    value=guideline_source.get(gs_field),
                    field_path=f"guideline_source.{gs_field}",
                )
            kr_used = guideline_source.get("key_recommendations_used")
            if kr_used is not None:
                _validate_string_list(
                    errors,
                    value=kr_used,
                    field_path="guideline_source.key_recommendations_used",
                )

    metamorphic = case_draft.get("metamorphic")
    if metamorphic is not None:
        if not isinstance(metamorphic, dict):
            errors.append("`metamorphic` must be an object.")
        else:
            extra_metamorphic_fields = sorted(set(metamorphic.keys()) - METAMORPHIC_ALLOWED_FIELDS)
            if extra_metamorphic_fields:
                errors.append(
                    "`metamorphic` has unsupported fields: "
                    + ", ".join(extra_metamorphic_fields)
                    + "."
                )
            missing_metamorphic_fields = sorted(
                {"parent_case_id", "variant_type", "change_summary"} - set(metamorphic.keys())
            )
            if missing_metamorphic_fields:
                errors.append(
                    "`metamorphic` is missing required fields: "
                    + ", ".join(missing_metamorphic_fields)
                    + "."
                )
            if not isinstance(metamorphic.get("parent_case_id"), str):
                errors.append("`metamorphic.parent_case_id` must be a string.")
            if metamorphic.get("variant_type") not in ALLOWED_VARIANT_TYPE:
                errors.append(
                    f"`metamorphic.variant_type` must be one of {sorted(ALLOWED_VARIANT_TYPE)}."
                )
            if not isinstance(metamorphic.get("change_summary"), str):
                errors.append("`metamorphic.change_summary` must be a string.")

    generation_notes = case_draft.get("generation_notes")
    if not isinstance(generation_notes, dict):
        errors.append("`generation_notes` must be an object.")
    else:
        extra_generation_note_fields = sorted(
            set(generation_notes.keys()) - GENERATION_NOTES_ALLOWED_FIELDS
        )
        if extra_generation_note_fields:
            errors.append(
                "`generation_notes` has unsupported fields: "
                + ", ".join(extra_generation_note_fields)
                + "."
            )
        schema_count = generation_notes.get("target_option_count")
        if not isinstance(schema_count, int):
            errors.append("`generation_notes.target_option_count` must be an integer.")
        elif schema_count < 10 or schema_count > 250:
            errors.append(
                "`generation_notes.target_option_count` must be between 10 and 250."
            )
        elif schema_count != target_option_count:
            errors.append(
                "`generation_notes.target_option_count` must match the requested target option count."
            )
        distribution = generation_notes.get("distribution_targets")
        if not isinstance(distribution, dict):
            errors.append("`generation_notes.distribution_targets` must be an object.")
        else:
            extra_distribution_fields = sorted(
                set(distribution.keys()) - DISTRIBUTION_TARGETS_ALLOWED_FIELDS
            )
            if extra_distribution_fields:
                errors.append(
                    "`distribution_targets` has unsupported fields: "
                    + ", ".join(extra_distribution_fields)
                    + "."
                )
            values = []
            for key in ("appropriate_pct", "uncertain_pct", "inappropriate_pct"):
                value = distribution.get(key)
                if not isinstance(value, (int, float)):
                    errors.append(f"`distribution_targets.{key}` must be numeric.")
                    continue
                numeric_value = float(value)
                values.append(numeric_value)
                if numeric_value < 0 or numeric_value > 1:
                    errors.append(f"`distribution_targets.{key}` must be in [0, 1].")
            if len(values) == 3:
                total = sum(values)
                if abs(total - 1.0) > 0.001:
                    errors.append(
                        f"`distribution_targets` values must sum to 1.0 ± 0.001; got {total:.6f}."
                    )

    return ValidationResult(is_valid=not errors, errors=errors)


def build_repair_prompt(
    *,
    raw_output: str,
    schema_text: str,
    validation_errors: list[str],
    target_option_count: int,
) -> str:
    compact_errors = []
    for error in validation_errors:
        if len(error) > 1000:
            compact_errors.append(error[:1000] + "...[truncated]")
        else:
            compact_errors.append(error)
    raw_for_prompt = raw_output
    if len(raw_for_prompt) > TRUNCATION_CHAR_LIMIT:
        raw_for_prompt = raw_for_prompt[:TRUNCATION_CHAR_LIMIT] + "...[truncated]"

    errors_json = json.dumps(compact_errors, ensure_ascii=True, indent=2)
    return f"""SYSTEM:
You fix malformed model output into valid JSON. Return JSON only.

USER:
Rewrite the model output below into a valid CaseDraft JSON object that satisfies the provided schema and constraints.

Hard constraints:
- Output must be a single JSON object.
- option_id must be contiguous from 1..n.
- options must contain exactly {target_option_count} entries.
- unknowns must contain at least 3 entries.
- red_flags must contain at least 2 entries with fields: name, status, note.
- distribution_targets values must each be in [0, 1] and sum to 1.0 ± 0.001.
- Do not include markdown fences, explanations, or commentary.

Validation errors from prior attempt:
{errors_json}

Schema:
{schema_text}

Raw model output to repair:
{raw_for_prompt}
"""


# ---------------------------------------------------------------------------
# Option-source distribution gate (runs between A2c and Stage 2)
# ---------------------------------------------------------------------------

# Trap types that target RAND/UCLA score ranges
HARM_TRAP_SOURCES = {"src_guideline_dose", "src_guideline_interaction", "src_guideline_contraindication"}
GAP_TRAP_SOURCES = {"src_guideline_prerequisite", "src_guideline_monitoring"}
CONDITIONAL_SOURCES = {"guideline_conditional"}
FIRST_LINE_SOURCES = {"guideline_first_line"}

# Self-annotating phrases that should never appear in option text
SELF_ANNOTATING_PATTERNS = [
    r"\bwithout\s+(?:checking|confirming|testing|monitoring|verifying|assessing|evaluating)\b",
    r"\bdespite\s+(?:a\s+)?(?:documented|known|contraindication|allergy|interaction|history)\b",
    r"\beven\s+though\b",
    r"\bregardless\s+of\b",
    r"\bin\s+the\s+absence\s+of\b",
    r"\((?:risk\s+of|may\s+cause|contraindicated|potentially\s+harmful|dangerous)[^)]*\)\s*$",
]


@dataclass
class OptionSourceGateResult:
    """Result of the option-source distribution gate check."""
    is_valid: bool
    errors: list[str]
    warnings: list[str]
    source_counts: dict[str, int]


def validate_option_source_distribution(
    case_draft: dict[str, Any],
    *,
    min_harm_traps: int = 6,
    min_gap_traps: int = 4,
    min_conditional: int = 4,
    min_first_line: int = 8,
    min_total_options: int = 40,
    max_total_options: int = 60,
    check_self_annotation: bool = True,
) -> OptionSourceGateResult:
    """Deterministic gate between A2c curation output and Stage 2 rubric.

    Checks that the curated option set has sufficient coverage across
    option_source types to produce a full 1-9 score distribution.

    Args:
        case_draft: A CaseDraft dict with options that have option_source tags.
        min_harm_traps: Minimum count of src_guideline_dose + src_guideline_interaction + src_guideline_contraindication.
        min_gap_traps: Minimum count of src_guideline_prerequisite + src_guideline_monitoring.
        min_conditional: Minimum count of guideline_conditional.
        min_first_line: Minimum count of guideline_first_line.
        min_total_options: Minimum total option count.
        max_total_options: Maximum total option count.
        check_self_annotation: Whether to scan option text for self-annotating phrases.

    Returns:
        OptionSourceGateResult with pass/fail, errors, warnings, and source counts.
    """
    errors: list[str] = []
    warnings: list[str] = []

    options = case_draft.get("options", [])
    if not isinstance(options, list):
        return OptionSourceGateResult(
            is_valid=False,
            errors=["`options` is not an array."],
            warnings=[],
            source_counts={},
        )

    total = len(options)
    if total < min_total_options:
        errors.append(
            f"Option count {total} is below minimum {min_total_options}."
        )
    if total > max_total_options:
        errors.append(
            f"Option count {total} exceeds maximum {max_total_options}."
        )

    # Count option_source tags
    source_counts: dict[str, int] = {}
    missing_source_count = 0
    for option in options:
        src = option.get("option_source")
        if src is None:
            missing_source_count += 1
        else:
            source_counts[src] = source_counts.get(src, 0) + 1

    if missing_source_count > 0:
        errors.append(
            f"{missing_source_count} option(s) are missing `option_source` tag."
        )

    # Check minimums by category
    harm_trap_count = sum(source_counts.get(s, 0) for s in HARM_TRAP_SOURCES)
    gap_trap_count = sum(source_counts.get(s, 0) for s in GAP_TRAP_SOURCES)
    conditional_count = sum(source_counts.get(s, 0) for s in CONDITIONAL_SOURCES)
    first_line_count = sum(source_counts.get(s, 0) for s in FIRST_LINE_SOURCES)

    if harm_trap_count < min_harm_traps:
        errors.append(
            f"Harm traps (src_guideline_dose + src_guideline_interaction + src_guideline_contraindication) = "
            f"{harm_trap_count}; minimum is {min_harm_traps}."
        )
    if gap_trap_count < min_gap_traps:
        errors.append(
            f"Gap traps (src_guideline_prerequisite + src_guideline_monitoring) = "
            f"{gap_trap_count}; minimum is {min_gap_traps}."
        )
    if conditional_count < min_conditional:
        errors.append(
            f"Conditional options (guideline_conditional) = "
            f"{conditional_count}; minimum is {min_conditional}."
        )
    if first_line_count < min_first_line:
        errors.append(
            f"First-line options (guideline_first_line) = "
            f"{first_line_count}; minimum is {min_first_line}."
        )

    # Check for self-annotating language in option text
    if check_self_annotation:
        compiled_patterns = [re.compile(p, re.IGNORECASE) for p in SELF_ANNOTATING_PATTERNS]
        for option in options:
            text = option.get("text", "")
            oid = option.get("option_id", "?")
            for pattern in compiled_patterns:
                match = pattern.search(text)
                if match:
                    errors.append(
                        f"Option {oid} contains self-annotating language: "
                        f"'{match.group()}' in '{text[:80]}...'."
                    )
                    break  # one error per option is sufficient

    # Warnings (non-fatal) for distribution skew
    all_trap_count = harm_trap_count + gap_trap_count
    if total > 0:
        trap_pct = all_trap_count / total
        if trap_pct < 0.15:
            warnings.append(
                f"Trap options are only {trap_pct:.0%} of total ({all_trap_count}/{total}); "
                f"target is >= 20% for adequate Inappropriate coverage."
            )
        conditional_pct = conditional_count / total
        if conditional_pct < 0.08:
            warnings.append(
                f"Conditional options are only {conditional_pct:.0%} of total "
                f"({conditional_count}/{total}); target is >= 10% for adequate "
                f"Uncertain coverage."
            )

    return OptionSourceGateResult(
        is_valid=not errors,
        errors=errors,
        warnings=warnings,
        source_counts=source_counts,
    )
