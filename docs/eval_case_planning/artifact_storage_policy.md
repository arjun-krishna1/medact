# Eval Case Artifact Storage Policy

`artifacts/eval_case_planning/` is runtime output and is intentionally gitignored.

## Generated at runtime (do not commit)
- `case_drafts/`
- `rubrics/`
- `qc_reports/`
- `full_cases/`
- `predictions/`
- `mast_outputs/`
- `score_reports/`
- `raw/`
- `runs/`
- `manifests/`

## Retention guidance
- Keep `full_cases/`, `predictions/`, `mast_outputs/`, and `score_reports/` while an evaluation cycle is active.
- Treat `raw/` and `runs/` as temporary trace/debug logs; clean regularly.

## Reproducibility guidance
- For frozen benchmark sets, version the immutable manifest and case IDs in a tracked folder (for example `benchmarks/frozen/...`), not under `artifacts/`.
- Keep generated prediction and report outputs in `artifacts/` to avoid noisy git history.

