# Guideline Metadata

This directory intentionally contains metadata only:

- `guidelines.json`: source-collection status by specialty and organization.
- `article_manifest.csv`: source-document manifest with checksums and storage IDs from the original build workspace.

The generated guideline markdown corpus used during case construction was left
out of this public repo to keep the release small and reviewable. To regenerate
cases in guideline mode, supply local guideline markdown files matching
`docs/eval_case_planning/case_manifest.json`.
