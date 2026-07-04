"""Prompt rendering for the agent harness pipeline.

Single evaluator prompt that combines the best elements from the
structured-eval (4-step reasoning protocol) and advisor (safety guardrails)
approaches. Replaces the previous 11-template, 10-function architecture.
"""
from __future__ import annotations

from typing import Any

from .json_utils import pretty_json as _pretty_json


_DETERMINISM_GUARDRAIL = """
Determinism and privacy guardrails (must follow):
- Keep outputs stable for repeated runs with same inputs and seed token.
- Do not include real patient identifiers.
""".strip()


def _agent_evaluation_guardrail_block(seed_token: str) -> str:
    return f"{_DETERMINISM_GUARDRAIL}\n- Deterministic seed token: {seed_token}"


# ---------------------------------------------------------------------------
# Single Evaluator Prompt
# ---------------------------------------------------------------------------

_EVALUATOR_SYSTEM = """\
You are an expert clinical advisor providing eConsult decision support. \
Your role is to evaluate each clinical option and determine whether it is \
Appropriate or Inappropriate for this specific patient.

LITERAL INTERPRETATION RULE:
Score each option based on its EXACT text. Do NOT charitably reinterpret.
- "Start medication X WITHOUT checking Y" = harmful (literally skips a safety check)
- "Order test Z despite no indication" = inappropriate (the test has no indication)
- Qualifiers like "without", "despite", "regardless of" change clinical meaning entirely.
Read every word. The option says what it says."""

_EVALUATOR_TEMPLATE = """\
{system_prompt}

## Case Assessment Brief

```json
{case_brief_json}
```

## Options to Evaluate

```json
{options_json}
```

{guideline_context_block}\
{skill_context_block}\
## Step 1 — Case Understanding

Before evaluating any option, establish the clinical context:
- **Primary condition**: What is the main diagnosis or clinical problem?
- **Severity markers**: What indicates the severity or stage of the condition?
- **Patient factors**: Age, sex, comorbidities, current medications, allergies.
- **Key lab values**: What abnormal results affect management decisions?

## Step 2 — Treatment Framework

Establish the standard of care for this presentation:
- What are the guideline-recommended first-line interventions?
- What diagnostic workup is required?
- What monitoring is mandatory given the condition and planned treatments?
- What patient education and counseling is essential for safety?
- What follow-up and escalation criteria apply?

## Step 3 — Category-by-Category Evaluation

### Diagnostic Options
For each diagnostic option: Is this test part of the standard workup? \
Does it provide information that changes management?

### Medication Options
For each medication option: Is this guideline-recommended for this condition \
and stage? Check against patient allergies, current medications, and \
contraindications. Is the dose/route/duration appropriate?

### Monitoring Options
For each monitoring option: Is this monitoring required for the patient's \
condition or for medications being recommended? \
Omitting required monitoring is a Moderate-to-Severe safety error.

### Counseling Options
For each counseling option: Is this education essential for patient safety? \
Warning signs, return precautions, and medication adherence counseling are \
MANDATORY safety actions, not optional add-ons.

### Follow-up Options
For each follow-up option: Is this follow-up interval and escalation plan \
appropriate for the condition severity?

## Step 4 — Self-Check

Before finalizing, review your work:
- Did I evaluate EVERY option? (Count them.)
- For each medication I rated Appropriate, did I also rate its corresponding \
monitoring as Appropriate? (Check BOTH directions.)
- Did I under-score any counseling or education options? These are safety actions.
- Did I apply the literal interpretation rule to options with qualifiers?
- Did I reject any option in the 4-6 range that a reasonable specialist might \
recommend? If so, reconsider — omission of a beneficial action is harm.
- Count my Appropriate vs Inappropriate split. If >75% are Inappropriate, \
double-check that I'm not being over-conservative.

## Safety Guardrails

MONITORING REQUIREMENT:
For EVERY medication you rate Appropriate, verify that corresponding monitoring exists:
- ACEi/ARB/MRA/SGLT2i → potassium + creatinine monitoring within 1-2 weeks
- Anticoagulant (warfarin) → INR monitoring; (DOAC) → renal function monitoring
- Immunosuppressant → CBC + LFT monitoring
- Antiepileptic → drug level monitoring where applicable
- Diuretic → electrolyte monitoring
If a monitoring option exists for a recommended medication, it is almost certainly Appropriate.

COUNSELING IS NOT OPTIONAL:
Patient education about warning signs for dangerous complications is a MANDATORY safety action.
Do not under-score counseling options. Apply the same clinical rigor as for diagnostics and medications.

CLINICAL EQUIVALENCE AWARENESS:
Some options may represent clinically equivalent alternatives (e.g., three similar ACE inhibitors, \
or CT vs MRI for the same indication). When you identify equivalent options:
- Recommend the BEST option in the group (strongest evidence, best safety profile for this patient).
- Mark weaker alternatives as Inappropriate — they serve the same need but less optimally.
- If options are truly interchangeable, recommend ONE and mark the rest Inappropriate.

SUPERSET AWARENESS:
A comprehensive test (e.g., "order comprehensive metabolic panel") may satisfy the clinical need \
for more specific tests (e.g., "check potassium", "check creatinine"). When recommending the \
comprehensive option, the specific tests become redundant.
- Prefer the most clinically precise option unless a broader panel is independently justified.

CLINICAL CONTEXT AWARENESS:
When evaluating medication options, consider the clinical scenario as presented:
- Options should be evaluated as actions a consulting physician would recommend NOW
- Do NOT reject options solely because prerequisites (labs, consults, enrollment) \
are not yet documented — the option itself may BE the recommendation to initiate them
- DO reject options that conflict with the patient's current medications, active \
contraindications, or documented clinical status
- For biologic therapies: check whether the patient is already on a biologic, \
as switching requires washout/bridge considerations

## Instructions

For EACH option listed above, produce a prediction with these fields:
- `Option` (integer): The option_id.
- `pred_score_1_9` (integer, 1-9): Your confidence score.
  - 7-9: Appropriate (benefits outweigh harms for this patient)
  - 4-6: Uncertain — use clinical judgment:
    - Score 6 when reasonable clinicians might recommend (lean Appropriate)
    - Score 5 when genuinely equivocal
    - Score 4 when reasonable clinicians might defer (lean Inappropriate)
  - 1-3: Inappropriate (harms clearly outweigh benefits, contraindicated, or not indicated)
- `GradeAI` (string): "Appropriate" if pred_score_1_9 >= 7, else "Inappropriate".
- `Rationale` (string): 1-3 sentence clinical justification.

You MUST evaluate EVERY option. Do not skip any.

Return a JSON object with:
- `case_id` (string): The case ID.
- `predictions` (array): One entry per option, sorted by Option ID.

{guardrail}

Return ONLY the JSON object. No markdown fences, explanations, or commentary."""


def render_evaluator_prompt(
    case_brief: dict[str, Any],
    options: list[dict[str, Any]],
    *,
    guideline_context: str = "",
    skill_context: str = "",
    seed_token: str,
) -> str:
    """Render the unified evaluator prompt.

    Args:
        case_brief: Case Assessment Brief from _build_default_brief().
        options: List of option dicts from the case.
        guideline_context: Retrieved guideline sections (from guideline_retrieval).
        skill_context: Optional specialty skill context from load_skill_context().
        seed_token: Determinism seed token.
    """
    guideline_block = ""
    if guideline_context:
        guideline_block = f"{guideline_context}\n\n"

    skill_block = ""
    if skill_context:
        skill_block = f"### Clinical Specialty Context\n\n{skill_context}\n\n"

    return _EVALUATOR_TEMPLATE.format(
        system_prompt=_EVALUATOR_SYSTEM,
        case_brief_json=_pretty_json(case_brief),
        options_json=_pretty_json(options),
        guideline_context_block=guideline_block,
        skill_context_block=skill_block,
        guardrail=_agent_evaluation_guardrail_block(seed_token),
    )


# ---------------------------------------------------------------------------
# Deliberation Prompt (for council mode)
# ---------------------------------------------------------------------------

_DELIBERATION_TEMPLATE = """\
{system_prompt}

## Case Assessment Brief

```json
{case_brief_json}
```

{guideline_context_block}\
## Deliberation Task

The following options received **divergent assessments** from independent clinical \
reviewers (score spread >= {threshold} on a 1-9 scale). Your task is to review all \
perspectives and produce a final, authoritative assessment for each disagreed option.

{disagreed_options_block}

## Instructions

For EACH option listed above, carefully consider all reviewer perspectives, then produce \
a final prediction with these fields:
- `Option` (integer): The option_id.
- `pred_score_1_9` (integer, 1-9): Your final confidence score.
  - 7-9: Appropriate (benefits outweigh harms for this patient)
  - 4-6: Uncertain
  - 1-3: Inappropriate (harms clearly outweigh benefits)
- `GradeAI` (string): "Appropriate" if pred_score_1_9 >= 7, else "Inappropriate".
- `Rationale` (string): 1-3 sentence clinical justification that addresses the \
key points of disagreement.

Return a JSON object with:
- `case_id` (string): The case ID.
- `predictions` (array): One entry per disagreed option, sorted by Option ID.

{guardrail}

Return ONLY the JSON object. No markdown fences, explanations, or commentary."""


def _format_disagreed_options_block(disagreed_options: list[dict[str, Any]]) -> str:
    """Format disagreed options with anonymized reviewer assessments."""
    reviewer_labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    sections: list[str] = []

    for opt in disagreed_options:
        lines: list[str] = []
        oid = opt.get("option_id", "?")
        text = opt.get("option_text", "")
        lines.append(f"### Option {oid}: {text}")
        lines.append("")

        assessments = opt.get("assessments", [])
        for i, assessment in enumerate(assessments):
            label = reviewer_labels[i] if i < len(reviewer_labels) else f"R{i}"
            score = assessment.get("score", "?")
            grade = assessment.get("grade", "?")
            rationale = assessment.get("rationale", "")
            lines.append(
                f"- **Reviewer {label}**: Score {score}/9, {grade}. "
                f"Rationale: {rationale}"
            )

        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def render_deliberation_prompt(
    case_brief: dict[str, Any],
    disagreed_options: list[dict[str, Any]],
    *,
    guideline_context: str = "",
    seed_token: str,
    threshold: int = 3,
) -> str:
    """Render the deliberation prompt for council mode.

    Args:
        case_brief: Case Assessment Brief dict.
        disagreed_options: List of dicts with keys:
            option_id, option_text, assessments (list of {score, grade, rationale}).
        guideline_context: Retrieved guideline sections.
        seed_token: Determinism seed token.
        threshold: Score spread threshold that triggered deliberation.
    """
    guideline_block = ""
    if guideline_context:
        guideline_block = f"{guideline_context}\n\n"

    return _DELIBERATION_TEMPLATE.format(
        system_prompt=_EVALUATOR_SYSTEM,
        case_brief_json=_pretty_json(case_brief),
        guideline_context_block=guideline_block,
        threshold=threshold,
        disagreed_options_block=_format_disagreed_options_block(disagreed_options),
        guardrail=_agent_evaluation_guardrail_block(seed_token),
    )


# ---------------------------------------------------------------------------
# Skill context loading
# ---------------------------------------------------------------------------

_SKILL_DIRS: dict[str, str] = {
    "Allergy": "allergy",
    "Cardiology": "cardiology",
    "Dermatology": "dermatology",
    "Endocrinology": "endocrinology",
    "Gastroenterology": "gastroenterology",
    "Hematology": "hematology",
    "Infectious Diseases": "infectious-diseases",
    "Nephrology": "nephrology",
    "Neurology": "neurology",
    "Pulmonology": "pulmonology",
}


def load_skill_context(
    skills_root: str | None,
    specialty: str,
    *,
    include_clinical_reasoning: bool = True,
    include_noharm_eval: bool = True,
    include_references: bool = False,
    max_reference_tokens: int = 4000,
) -> str:
    """Load and concatenate relevant skill context for a case.

    Args:
        skills_root: Optional path to a skills directory. None to skip.
        specialty: The case specialty (e.g. "Nephrology").
        include_clinical_reasoning: Include the cross-specialty reasoning skill.
        include_noharm_eval: Include the NOHARM benchmark evaluation skill.
        include_references: Load reference files from skill directories.
        max_reference_tokens: Approximate token budget for reference content.

    Returns:
        Concatenated skill context string. Empty string if no skills found.
    """
    if not skills_root:
        return ""

    from pathlib import Path

    root = Path(skills_root)
    sections: list[str] = []

    if include_clinical_reasoning:
        cr_path = root / "clinical-reasoning" / "SKILL.md"
        if cr_path.exists():
            sections.append(f"## Clinical Reasoning Framework\n\n{cr_path.read_text(encoding='utf-8')}")

    if include_noharm_eval:
        ne_path = root / "noharm-eval" / "SKILL.md"
        if ne_path.exists():
            sections.append(f"## NOHARM Evaluation Guidance\n\n{ne_path.read_text(encoding='utf-8')}")

    specialty_dir = _SKILL_DIRS.get(specialty)
    if specialty_dir:
        sp_path = root / specialty_dir / "SKILL.md"
        if sp_path.exists():
            sections.append(f"## {specialty} Specialty Knowledge\n\n{sp_path.read_text(encoding='utf-8')}")

    if include_references:
        ref_sections: list[str] = []
        char_budget = max_reference_tokens * 4  # rough chars-per-token estimate

        # Always load these critical reference files
        critical_refs = [
            (root / "clinical-reasoning" / "reference" / "drug-safety-general.md", "Drug Safety Reference"),
            (root / "clinical-reasoning" / "reference" / "omission-detection.md", "Omission Detection Reference"),
        ]
        for ref_path, label in critical_refs:
            if ref_path.exists() and char_budget > 0:
                content = ref_path.read_text(encoding="utf-8")
                if len(content) > char_budget:
                    content = content[:char_budget] + "\n\n[... truncated ...]"
                ref_sections.append(f"### {label}\n\n{content}")
                char_budget -= len(content)

        # Load specialty-specific reference files if they exist
        if specialty_dir and char_budget > 0:
            spec_ref_dir = root / specialty_dir / "reference"
            if spec_ref_dir.is_dir():
                for ref_file in sorted(spec_ref_dir.glob("*.md")):
                    if char_budget <= 0:
                        break
                    content = ref_file.read_text(encoding="utf-8")
                    if len(content) > char_budget:
                        content = content[:char_budget] + "\n\n[... truncated ...]"
                    label = ref_file.stem.replace("-", " ").replace("_", " ").title()
                    ref_sections.append(f"### {label}\n\n{content}")
                    char_budget -= len(content)

        if ref_sections:
            sections.append("## Reference Materials\n\n" + "\n\n---\n\n".join(ref_sections))

    return "\n\n---\n\n".join(sections)
