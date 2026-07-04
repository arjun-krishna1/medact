# MedAct

MedAct is an open, synthetic replication of the NOHARM action-level clinical
LLM safety benchmark. It contains 100 guideline-grounded eConsult-style cases
across ten specialties, with 4,854 plausible next-step clinical actions labeled
for appropriateness and harm-aware scoring.

Most medical LLM benchmarks ask models to choose from a small multiple-choice
set. MedAct instead asks a model to label each action in a large menu as
Appropriate or Inappropriate, which makes omission, commission, and interaction
errors measurable.

## Authors

- Arjun Krishna
- Brian Pridgen
- Max Silverstein

## Repository layout

- `data/medact_cases/full_cases/`: released MedAct full-case JSON files.
- `scripts/`: generation, prediction, MAST I/O, scoring, release-gate, and agent-harness CLIs.
- `scripts/eval_case_planning/`: shared validation, prompting, provider, scoring, and artifact modules.
- `docs/eval_case_planning/`: schemas, prompts, target profiles, source packets, and the runbook.
- `guidelines/`: lightweight source metadata only. The generated guideline text corpus is intentionally not included.
- `tests/`: deterministic unit tests for validation, scoring, harness contracts, and release gates.

## Quick start

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest tests/ -q
```

Score model predictions against the released cases:

```bash
python3 scripts/noharm_score_eval_cases.py \
  --full-case-glob "data/medact_cases/full_cases/*.json" \
  --predictions-dir artifacts/eval_cases/predictions \
  --output-root artifacts/eval_cases
```

Run release gates:

```bash
python3 scripts/noharm_eval_case_release_gates.py \
  --full-case-glob "data/medact_cases/full_cases/*.json" \
  --predictions-dir artifacts/eval_cases/predictions \
  --output-root artifacts/eval_cases \
  --target-profile dev_sanity
```

Generate predictions with a configured provider:

```bash
python3 scripts/noharm_generate_eval_predictions.py \
  --provider mock \
  --full-case-glob "data/medact_cases/full_cases/*.json" \
  --output-root artifacts/eval_cases
```

Use `--provider codex`, `--provider claude`, or another provider from
`scripts/eval_case_planning/providers.py` when the corresponding local CLI/API
configuration is available.

## Data notes

Each full case contains:

- `case`: vignette, clinical question, knowns/unknowns, red flags, and action options.
- `rubric`: option-level appropriateness and harm-severity scoring data.
- `guideline_source`: source trace metadata used during synthetic construction.
- `qc_status`: automated structural quality-control status.

Runtime outputs are written under `artifacts/` and are ignored by git. The
released benchmark cases live under `data/medact_cases/` so they remain tracked
separately from generated runs.

## Regenerating cases

The generation pipeline and prompts are included, but the large generated
guideline markdown corpus from the work-in-progress source repo is not. To
regenerate guideline-mode cases, recreate or supply local guideline markdown
files matching the paths in `docs/eval_case_planning/case_manifest.json`, then
run:

```bash
python3 scripts/noharm_run_batch_generation.py \
  --manifest docs/eval_case_planning/case_manifest.json
```

For command variants, see `docs/eval_case_planning/pilot_runbook.md`.

## Status

This repository is a cleaned public release of the MedAct benchmark artifacts
and evaluation tooling. MedAct is intended to complement, not replace, the
human-curated NOHARM benchmark.
