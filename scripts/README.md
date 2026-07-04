# Scripts

Core CLIs:

- `noharm_generate_eval_case_multistage.py`: generate case drafts.
- `noharm_run_batch_generation.py`: run generation from a manifest.
- `noharm_generate_eval_rubric_qc_pilot.py`: generate rubrics and QC reports.
- `noharm_generate_eval_predictions.py`: generate internal predictions and MAST submissions.
- `noharm_run_mast_io_harness.py`: validate the MAST text/plain input and JSON-array output contract.
- `noharm_score_eval_cases.py`: score predictions deterministically.
- `noharm_eval_case_release_gates.py`: run release-gate checks.
- `noharm_run_agent_harness.py`: run the agent evaluation harness.

Shared implementation lives in `eval_case_planning/`.
