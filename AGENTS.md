# AGENTS.md

## Purpose

This repository releases the MedAct benchmark cases and deterministic tooling
for action-level clinical LLM safety evaluation.

## Guardrails

- Keep scoring, validation, and release-gate behavior deterministic.
- Do not weaken fail-closed validation paths without documenting the reason.
- Keep generated runtime outputs under `artifacts/`; released cases belong in `data/medact_cases/`.
- Avoid adding heavyweight guideline corpora, PDFs, or local provider logs to git.

## Useful Commands

```bash
python3 -m pytest tests/ -q
python3 scripts/noharm_eval_case_release_gates.py --list-target-profiles
python3 scripts/noharm_score_eval_cases.py --full-case-glob "data/medact_cases/full_cases/*.json"
```
