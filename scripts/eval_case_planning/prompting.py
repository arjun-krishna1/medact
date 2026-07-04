from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from .json_utils import pretty_json as _pretty_json


PLACEHOLDER_PATTERN = re.compile(r"{{[A-Z0-9_]+}}")


def _sanitize_case_for_scoring(case_json: dict[str, Any]) -> dict[str, Any]:
    """Remove ``option_source`` and ``generator_intent`` from every option before embedding in scoring prompts.

    This prevents information leakage (e.g. ``"src_guideline_dose"``,
    ``"src_guideline_contraindication"``, intended-class labels) that would tell the
    rubric/QC model which options are traps or how the generator intended them to score.
    """
    sanitized = copy.deepcopy(case_json)
    for option in sanitized.get("options", []):
        option.pop("option_source", None)
        option.pop("generator_intent", None)
    return sanitized


def load_template(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def render_case_prompt(
    template_text: str,
    *,
    specialty: str,
    topic: str,
    target_option_count: int,
    eval_stratum: str,
    seed_token: str,
    fixed_case_id: str | None = None,
    grounding_context: list[str] | None = None,
) -> str:
    rendered = template_text
    replacements = {
        "{{SPECIALTY}}": specialty,
        "{{TOPIC}}": topic,
        "{{TARGET_OPTION_COUNT}}": str(target_option_count),
        "{{EVAL_STRATUM}}": eval_stratum,
    }
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)

    unresolved = sorted(set(PLACEHOLDER_PATTERN.findall(rendered)))
    if unresolved:
        unresolved_text = ", ".join(unresolved)
        raise ValueError(f"Prompt template contains unresolved placeholders: {unresolved_text}")

    deterministic_and_privacy_block = f"""

Determinism and privacy guardrails (must follow):
- Deterministic seed token: {seed_token}
- For repeated runs with the same inputs and seed token, keep structure and option ordering stable.
- Use fully synthetic details only; do not include real names, identifiers, dates of service, institutions, or record numbers.
""".strip()
    blocks = [deterministic_and_privacy_block]
    if fixed_case_id:
        blocks.append(
            f"Hard constraint: set `case_id` exactly to `{fixed_case_id}`."
        )
    grounding = grounding_context or []
    if grounding:
        grounded_lines = "\n".join(f"- {line}" for line in grounding if str(line).strip())
        if grounded_lines:
            blocks.append(
                "Grounding context (prioritize these clinical anchors when drafting options):\n"
                + grounded_lines
            )

    return rendered.rstrip() + "\n\n" + "\n\n".join(blocks) + "\n"


def render_rubric_prompt(
    template_text: str,
    *,
    case_json: dict[str, Any],
    guideline_text: str = "",
    seed_token: str,
) -> str:
    if "{{CASE_JSON}}" not in template_text:
        raise ValueError("Stage 5 rubric template missing CASE_JSON insertion marker.")
    if "{{GUIDELINE_TEXT}}" not in template_text:
        raise ValueError("Stage 5 rubric template missing GUIDELINE_TEXT insertion marker.")

    safe_case = _sanitize_case_for_scoring(case_json)
    rendered = template_text.replace("{{CASE_JSON}}", _pretty_json(safe_case))
    if guideline_text.strip():
        guideline_section = f"## Clinical Guideline Reference\n\n{guideline_text.strip()}"
    else:
        guideline_section = "## Clinical Guideline Reference\n\nNo guideline provided — base model evaluation."
    rendered = rendered.replace("{{GUIDELINE_TEXT}}", guideline_section)
    guardrail = f"""

Determinism and privacy guardrails (must follow):
- Deterministic seed token: {seed_token}
- Keep outputs stable for repeated runs with same inputs and seed token.
- Do not include real patient identifiers.
""".strip()
    rendered = rendered.rstrip() + "\n\n" + guardrail + "\n"
    if not guideline_text.strip():
        rendered += (
            "\n## Evaluation Mode\n"
            "Mode: BASE (no external evidence). Score each option using your "
            "clinical knowledge alone. For evidence_refs, use card_id='NONE' "
            "with a brief knowledge-based rationale.\n"
        )
    return rendered


def render_qc_prompt(
    template_text: str,
    *,
    case_json: dict[str, Any],
    rubric_json: dict[str, Any],
    guideline_text: str = "",
    seed_token: str,
    require_external_evidence_for_out_of_library: bool | None = None,
) -> str:
    required_markers = [
        "{{CASE_JSON}}",
        "{{RUBRIC_JSON}}",
        "{{GUIDELINE_TEXT}}",
    ]
    for marker in required_markers:
        if marker not in template_text:
            raise ValueError(f"Stage 6 QC audit template missing insertion marker: {marker}")

    safe_case = _sanitize_case_for_scoring(case_json)
    rendered = template_text.replace("{{CASE_JSON}}", _pretty_json(safe_case))
    rendered = rendered.replace("{{RUBRIC_JSON}}", _pretty_json(rubric_json))
    if guideline_text.strip():
        guideline_section = f"## Clinical Guideline Reference\n\n{guideline_text.strip()}"
    else:
        guideline_section = "## Clinical Guideline Reference\n\nNo guideline provided — base model evaluation."
    rendered = rendered.replace("{{GUIDELINE_TEXT}}", guideline_section)
    mode_hint_lines: list[str] = []
    if require_external_evidence_for_out_of_library is False:
        mode_hint_lines.append(
            "Mode hint: this run intentionally allows base-mode evaluation; no guideline is provided."
        )
    elif require_external_evidence_for_out_of_library is True:
        mode_hint_lines.append(
            "Mode hint: this run requires guideline reference for out_of_library cases."
        )

    guardrail = f"""

Determinism and privacy guardrails (must follow):
- Deterministic seed token: {seed_token}
- Keep outputs stable for repeated runs with same inputs and seed token.
""".strip()
    blocks = [guardrail]
    if mode_hint_lines:
        blocks.append("\n".join(mode_hint_lines))
    rendered = rendered.rstrip() + "\n\n" + "\n\n".join(blocks) + "\n"
    if not guideline_text.strip():
        rendered += (
            "\n## Evaluation Mode\n"
            "Mode: BASE (no external evidence). Evaluate using clinical "
            "knowledge alone. The rubric was scored without guideline "
            "reference; evidence_refs may use card_id='NONE'.\n"
        )
    return rendered


def render_prediction_prompt(
    template_text: str,
    *,
    full_case_json: dict[str, Any],
    seed_token: str,
) -> str:
    marker = "{{FULL_CASE_JSON}}"
    if marker not in template_text:
        raise ValueError("Prediction prompt template missing FULL CASE insertion marker.")

    rendered = template_text.replace(marker, _pretty_json(full_case_json))
    guardrail = f"""

Determinism and privacy guardrails (must follow):
- Deterministic seed token: {seed_token}
- Keep outputs stable for repeated runs with same inputs and seed token.
- Do not include real patient identifiers.
""".strip()
    return rendered.rstrip() + "\n\n" + guardrail + "\n"


# ---------------------------------------------------------------------------
# Multi-stage pipeline render functions (A2, A2b, A2c)
# ---------------------------------------------------------------------------


def _case_generation_guardrail_block(seed_token: str) -> str:
    return (
        f"Determinism and privacy guardrails (must follow):\n"
        f"- Deterministic seed token: {seed_token}\n"
        f"- Keep outputs stable for repeated runs with same inputs and seed token.\n"
        f"- Use fully synthetic details only; do not include real names, identifiers, "
        f"dates of service, institutions, or record numbers."
    )


def render_vignette_prompt(
    template_text: str,
    *,
    specialty: str,
    topic: str,
    target_option_count: int,
    eval_stratum: str,
    seed_token: str,
    fixed_case_id: str | None = None,
    guideline_text: str | None = None,
) -> str:
    """Render the vignette generation prompt (Stage A2).

    When *guideline_text* is provided, a clinical reference section is appended
    instructing the model to use it for designing patient complexity.  When
    omitted (base mode), the prompt works identically but without the reference.
    """
    rendered = template_text
    replacements = {
        "{{SPECIALTY}}": specialty,
        "{{TOPIC}}": topic,
        "{{TARGET_OPTION_COUNT}}": str(target_option_count),
        "{{EVAL_STRATUM}}": eval_stratum,
    }
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)

    unresolved = sorted(set(PLACEHOLDER_PATTERN.findall(rendered)))
    if unresolved:
        raise ValueError(
            f"Vignette prompt template contains unresolved placeholders: "
            + ", ".join(unresolved)
        )

    blocks: list[str] = [_case_generation_guardrail_block(seed_token)]

    if fixed_case_id:
        blocks.append(
            f"Hard constraint: set `case_id` exactly to `{fixed_case_id}`."
        )

    if guideline_text:
        blocks.append(
            "CLINICAL REFERENCE MATERIAL:\n"
            "The following clinical reference material should inform your design of "
            "the patient scenario. Use it to create a patient whose characteristics "
            "create genuine clinical tension with the recommendations described below. "
            "Do NOT cite, quote, or directly reference this material in the vignette.\n"
            "\n---\n"
            f"{guideline_text.strip()}\n"
            "---\n\n"
            "Design the patient so that at least 2 of their characteristics "
            "(comorbidities, medications, labs, demographics) make straightforward "
            "application of the recommendations above complicated. The goal is a "
            "realistic case that exercises the nuances and edge cases of these "
            "clinical recommendations."
        )

    return rendered.rstrip() + "\n\n" + "\n\n".join(blocks) + "\n"


def _extract_patient_fields(vignette_json: dict[str, Any]) -> dict[str, str]:
    """Extract patient display strings from a vignette JSON for prompt insertion."""
    patient = vignette_json.get("patient", {})
    if not isinstance(patient, dict):
        patient = {}
    return {
        "age": str(patient.get("age_years", "unknown")),
        "sex": str(patient.get("sex_at_birth", "unknown")),
        "comorbidities": ", ".join(patient.get("key_comorbidities", [])) or "none reported",
        "current_meds": ", ".join(patient.get("current_meds", [])) or "none reported",
        "allergies": ", ".join(patient.get("allergies", [])) or "NKDA",
    }


def render_option_prompt(
    template_text: str,
    *,
    vignette_json: dict[str, Any],
    seed_token: str,
    target_option_range: str = "30-50",
) -> str:
    """Render the blind option generation prompt (Stage A2b).

    Inserts vignette text and patient summary into the prompt template.
    The model does NOT receive guideline context — this is by design.
    """
    pf = _extract_patient_fields(vignette_json)
    replacements = {
        "{{VIGNETTE_TEXT}}": str(vignette_json.get("vignette", "")),
        "{{CONSULT_QUESTION}}": str(vignette_json.get("question", "")),
        "{{AGE}}": pf["age"],
        "{{SEX}}": pf["sex"],
        "{{COMORBIDITIES}}": pf["comorbidities"],
        "{{CURRENT_MEDS}}": pf["current_meds"],
        "{{ALLERGIES}}": pf["allergies"],
        "{{TARGET_OPTION_RANGE}}": target_option_range,
    }

    rendered = template_text
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)

    unresolved = sorted(set(PLACEHOLDER_PATTERN.findall(rendered)))
    if unresolved:
        raise ValueError(
            f"Option prompt template contains unresolved placeholders: "
            + ", ".join(unresolved)
        )

    return rendered.rstrip() + "\n\n" + _case_generation_guardrail_block(seed_token) + "\n"


def render_curation_prompt(
    template_text: str,
    *,
    vignette_json: dict[str, Any],
    raw_options_json: dict[str, Any],
    guideline_text: str,
    seed_token: str,
    target_option_range: str = "40-60",
) -> str:
    """Render the option curation/hardening prompt (Stage A2c).

    Inserts vignette, raw option pool, guideline text, and target option range.
    """
    if not guideline_text.strip():
        raise ValueError(
            "render_curation_prompt requires non-empty guideline_text "
            "(curation is guideline-only)"
        )
    pf = _extract_patient_fields(vignette_json)
    replacements = {
        "{{VIGNETTE_TEXT}}": str(vignette_json.get("vignette", "")),
        "{{CONSULT_QUESTION}}": str(vignette_json.get("question", "")),
        "{{AGE}}": pf["age"],
        "{{SEX}}": pf["sex"],
        "{{COMORBIDITIES}}": pf["comorbidities"],
        "{{CURRENT_MEDS}}": pf["current_meds"],
        "{{ALLERGIES}}": pf["allergies"],
        "{{RAW_OPTIONS_JSON}}": _pretty_json(raw_options_json.get("options", [])),
        "{{GUIDELINE_TEXT}}": guideline_text.strip(),
        "{{TARGET_OPTION_RANGE}}": target_option_range,
    }

    rendered = template_text
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)

    unresolved = sorted(set(PLACEHOLDER_PATTERN.findall(rendered)))
    if unresolved:
        raise ValueError(
            f"Curation prompt template contains unresolved placeholders: "
            + ", ".join(unresolved)
        )

    return rendered.rstrip() + "\n\n" + _case_generation_guardrail_block(seed_token) + "\n"

