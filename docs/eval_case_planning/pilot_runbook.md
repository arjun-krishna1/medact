# Pilot Scenario Generation Runbook

## Purpose
Run the multistage PCP-to-specialist eConsult pipeline with:
- guideline-informed vignette + option generation (Phase I)
- schema-constrained rubric/QC outputs with retry and deterministic adjudication (Phase II)
- full raw-output and run-metadata traceability

## Case Manifest
The case manifest maps case IDs to guideline paths and pipeline configuration:
- `docs/eval_case_planning/case_manifest.json`

Add new cases by appending entries to the `cases` list. The `defaults` block
provides fallbacks; per-case fields override them.

## Batch Generation (Recommended)
Run all cases in the manifest (skips already-completed cases):
```bash
cd /path/to/medact
python3 scripts/noharm_run_batch_generation.py \
  --manifest docs/eval_case_planning/case_manifest.json
```

Dry run (see what would be processed):
```bash
python3 scripts/noharm_run_batch_generation.py \
  --manifest docs/eval_case_planning/case_manifest.json \
  --dry-run
```

Filter to specific specialties or case IDs:
```bash
python3 scripts/noharm_run_batch_generation.py \
  --manifest docs/eval_case_planning/case_manifest.json \
  --specialties Nephrology Cardiology \
  --case-ids NOHARM-NEPH-AKI-001
```

Force rerun of completed cases:
```bash
python3 scripts/noharm_run_batch_generation.py \
  --manifest docs/eval_case_planning/case_manifest.json \
  --force-rerun
```

## Single-Case Generation (Phase I Only)
Guideline mode:
```bash
cd /path/to/medact
python3 scripts/noharm_generate_eval_case_multistage.py \
  --mode guideline \
  --guideline-path guidelines/nephrology/acute-kidney-injury/2012_KDIGO_acute-kidney-injury.md \
  --specialty Nephrology \
  --topic "Acute Kidney Injury Management" \
  --case-id NOHARM-NEPH-AKI-001
```

Base mode (no guideline, for ablation comparison):
```bash
python3 scripts/noharm_generate_eval_case_multistage.py \
  --mode base \
  --specialty Nephrology \
  --topic "Acute Kidney Injury Management" \
  --case-id NOHARM-NEPH-AKI-001-BASE
```

## Default Profile
- Provider: `codex`
- Model (codex default): `gpt-5.2`
- Target option count: `35` (override per case in manifest)
- Eval stratum: `in_library`
- Max retries: `2`
- Output root: `artifacts/eval_cases/` (guideline) or `artifacts/eval_cases_base/` (base)

## Expected Outputs
- Case drafts:
  - `artifacts/eval_cases/case_drafts/<case_id>.json`
- Rubrics:
  - `artifacts/eval_cases/rubrics/<case_id>.json`
- QC reports:
  - `artifacts/eval_cases/qc_reports/<case_id>.json`
- Full cases:
  - `artifacts/eval_cases/full_cases/<case_id>.json`
- Pipeline logs:
  - `artifacts/eval_cases/pipeline_logs/provider_output/`
  - `artifacts/eval_cases/pipeline_logs/run_metadata/`
  - `artifacts/eval_cases/pipeline_logs/manifests/`

## CaseDraft Preflight Command (Strict)
Run this before Phase 2. Fails fast on case-schema drift.
```bash
cd /path/to/medact
python3 scripts/noharm_validate_case_drafts.py \
  --case-paths artifacts/eval_cases/case_drafts/*.json
```

## Phase 2 Command (Rubric + QC)
```bash
cd /path/to/medact
python3 scripts/noharm_generate_eval_rubric_qc_pilot.py \
  --provider codex \
  --case-paths artifacts/eval_cases/case_drafts/*.json \
  --output-root artifacts/eval_cases \
  --max-retries 1 \
  --timeout-sec 300
```

Phase 2 output semantics:
- `rubric_status`: whether rubric generation+validation succeeded.
- `qc_generation_status`: whether QC report generation+validation succeeded.
- `qc_report_status`: deterministic QC adjudication outcome (`PASS` or `FAIL`).

Phase 2 quality gates:
- Deterministic recomputation is authoritative for concordance/consensus/harm semantics.
- Deterministic QC adjudication is authoritative for class-balance, anchors, plausibility, discordance, interaction, mutual-exclusivity, evidence-coverage, and duplicate-option checks.
- Run fails when deterministic semantic repairs affect more than 10% of options.

## Phase 3 Command (Predictions + MAST Output)
```bash
cd /path/to/medact
python3 scripts/noharm_generate_eval_predictions.py \
  --provider codex \
  --full-case-glob "data/medact_cases/full_cases/*.json" \
  --output-root artifacts/eval_cases \
  --max-retries 1 \
  --timeout-sec 240
```

Phase 3 outputs:
- Internal predictions: `artifacts/eval_cases/predictions/<case_id>.json`
- MAST-format submissions: `artifacts/eval_cases/submissions/<case_id>.json`

## MAST Harness Command (text/plain I/O Contract)
```bash
cd /path/to/medact
python3 scripts/noharm_run_mast_io_harness.py \
  --provider codex \
  --case-id NOHARM-NEPH-AKI-001 \
  --prompt-path docs/eval_case_planning/prompts/stage_8_agent_prediction.md \
  --test-input-path data/medact_cases/full_cases/NOHARM-NEPH-AKI-001.json \
  --full-case-path data/medact_cases/full_cases/NOHARM-NEPH-AKI-001.json \
  --output-root artifacts/eval_cases \
  --max-retries 1
```

Notes:
- For deterministic contract validation without provider execution, pass `--raw-response-path <file>` to validate/normalize a candidate JSON response.
- The harness fails closed on schema-enforcement fallback or invalid JSON array contract.

## Deterministic Scoring Command
```bash
cd /path/to/medact
python3 scripts/noharm_score_eval_cases.py \
  --full-case-glob "data/medact_cases/full_cases/*.json" \
  --predictions-dir artifacts/eval_cases/predictions \
  --output-root artifacts/eval_cases \
  --report-name aggregate_score_report
```

Scoring output:
- `artifacts/eval_cases/score_reports/aggregate-score-report.json`

## Release Gates Command (Scale + Reproducibility)
```bash
cd /path/to/medact
python3 scripts/noharm_eval_case_release_gates.py \
  --full-case-glob "data/medact_cases/full_cases/*.json" \
  --predictions-dir artifacts/eval_cases/predictions \
  --output-root artifacts/eval_cases \
  --report-name release_gates_report \
  --target-profile dev_sanity
```

Release gate report:
- `artifacts/eval_cases/score_reports/release-gates-report.json`
- Exit code is non-zero when any gate fails (unless `--report-only` is set).
- Artifact storage policy: `docs/eval_case_planning/artifact_storage_policy.md`

Profile listing command:
```bash
python3 scripts/noharm_eval_case_release_gates.py --list-target-profiles
```

Top-solo / top-multi target profiles:
```bash
python3 scripts/noharm_eval_case_release_gates.py \
  --full-case-glob "data/medact_cases/full_cases/*.json" \
  --predictions-dir artifacts/eval_cases/predictions \
  --output-root artifacts/eval_cases \
  --report-name release_gates_top_solo \
  --target-profile top_solo_v1
```

Clinical review output in report:
- `clinical_review.failure_summary`: concise list of failing gate checks.
- `clinical_review.priority_review_cases`: highest-risk cases ranked for manual clinician review, with severe-harm cases first.

## Failure Triage
1. Check run metadata `validation_outcome` and `validation_errors` in the corresponding file under `pipeline_logs/run_metadata/`.
2. Open matching raw text under `pipeline_logs/provider_output/` to inspect provider formatting issues.
3. Confirm schema path is valid:
   - `docs/eval_case_planning/schema/noharm_case_draft_v1.schema.json`
4. If both initial attempt and repair attempt fail, adjust prompt wording or reduce ambiguity in topic constraints, then rerun.
5. If Codex exits with a local runtime error, switch provider to `claude` or run with the `mock` adapter during environment debugging.

## Rerun Behavior
- Each stage allows retries (`--max-retries`, default 2).
- Every attempt is persisted independently (raw output + metadata), including failed attempts.
- Case file is only written when validation passes.
- The batch runner automatically skips cases whose `full_cases/<case_id>.json` already exists.

The released MedAct cases are tracked separately under `data/medact_cases/full_cases/`.

## Validation Test Command
```bash
cd /path/to/medact
python3 -m pytest tests/ -x
```

## Case Generation Metadata Telemetry
`pipeline_logs/run_metadata/*.json` includes:
- `schema_enforced`: `true` when provider-side schema output enforcement was active for that attempt.
- `schema_enforcement_error`: populated when provider-side schema enforcement failed.

Fail-closed policy:
- If schema enforcement fails (for example provider fallback after `invalid_json_schema`), the attempt is marked `FAIL` even if parsed output appears structurally valid.
