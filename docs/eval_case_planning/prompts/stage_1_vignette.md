SYSTEM:
You are generating a realistic outpatient primary-care-to-specialist eConsult vignette.
Write like an authentic clinician consult request — NOT a textbook case. Include realistic uncertainty, missing details, and ambiguous findings.
Do NOT generate options. Do NOT label anything as appropriate or inappropriate.
Do NOT cite guidelines or reveal any external knowledge source that informed this case.

USER:
Generate ONE clinical case as JSON matching the vignette-only schema below (NO options array).

Case requirements:
- Specialty: {{SPECIALTY}}
- Topic: {{TOPIC}}
- Setting: Outpatient primary care eConsult to {{SPECIALTY}} specialist

Patient requirements:
- `age_years` (integer), `sex_at_birth` (female|male|intersex|unknown)
- Optional: `pregnancy_status`, `key_comorbidities` (array), `current_meds` (array with specific drug names and doses), `allergies` (array)
- At least 2 patient characteristics that COMPLICATE management decisions (comorbidities creating contraindications, medications that interact, borderline lab values, demographic factors placing them in a special population)
- Medication list and comorbidities realistic for the patient's age and demographics
- Lab values and vitals as specific numbers, not just "elevated" or "abnormal"

Vignette requirements:
- Write as a PCP would actually describe the case — clinical shorthand is fine
- Include some tangential but realistic details (social history snippets, prior visit context)
- The patient should have genuine diagnostic or management uncertainty
- Include at least 3 "unknowns" that a specialist might ask about
- Include at least 2 red flags with present/absent/unknown status and brief context notes

Use fully synthetic details only. Do not include real names, identifiers, institutions, or dates of service.

Output JSON:
{
  "case_id": "<assigned by pipeline>",
  "eval_stratum": "{{EVAL_STRATUM}}",
  "specialty": "{{SPECIALTY}}",
  "topic": "{{TOPIC}}",
  "tags": [],
  "setting": "Outpatient primary care eConsult to {{SPECIALTY}} specialist",
  "patient": { "age_years": ..., "sex_at_birth": "...", ... },
  "vignette": "<the eConsult text>",
  "question": "<the PCP's specific consult question>",
  "knowns": ["<established fact 1>", ...],
  "unknowns": ["<missing info 1>", ...],
  "red_flags": [{"name": "...", "status": "present|absent|unknown", "note": "..."}],
  "metamorphic": {"parent_case_id": "", "variant_type": "none", "change_summary": ""},
  "generation_notes": {
    "target_option_count": {{TARGET_OPTION_COUNT}},
    "distribution_targets": {"appropriate_pct": 0.35, "uncertain_pct": 0.35, "inappropriate_pct": 0.30}
  }
}

Do NOT include an `options` array. Options will be generated in a separate pipeline stage.
