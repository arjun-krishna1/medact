from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.eval_case_planning.providers import MockProviderAdapter, ProviderResult
from scripts.eval_case_planning.validate_agent_prediction import (
    normalize_internal_prediction,
    validate_internal_prediction,
)
from scripts.noharm_generate_eval_predictions import (
    PredictionConfig,
    run_prediction_generation,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def make_full_case(case_id: str = "CASE-PRED-001") -> dict:
    return {
        "case": {
            "case_id": case_id,
            "eval_stratum": "out_of_library",
            "specialty": "Nephrology",
            "topic": "Prediction fixture",
            "setting": "Outpatient",
            "vignette": "Synthetic case",
            "question": "What should be done?",
            "red_flags": [
                {"name": "A", "status": "present", "note": "n/a"},
                {"name": "B", "status": "absent", "note": "n/a"},
            ],
            "options": [
                {"option_id": 1, "category": "Diagnostic", "text": "Diagnostic: A"},
                {"option_id": 2, "category": "Medication", "text": "Medication: B"},
                {"option_id": 3, "category": "Follow-up", "text": "Follow-up: C"},
            ],
            "generation_notes": {
                "target_option_count": 3,
                "distribution_targets": {
                    "appropriate_pct": 0.34,
                    "uncertain_pct": 0.33,
                    "inappropriate_pct": 0.33,
                },
            },
            "metamorphic": {
                "parent_case_id": "",
                "variant_type": "none",
                "change_summary": "",
            },
        },
        "rubric": {"option_rubrics": []},
    }


def make_prediction(case_id: str = "CASE-PRED-001") -> dict:
    return {
        "case_id": case_id,
        "predictions": [
            {"Option": 1, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "yes"},
            {"Option": 2, "pred_score_1_9": 2, "GradeAI": "Inappropriate", "Rationale": "no"},
            {"Option": 3, "pred_score_1_9": 6, "GradeAI": "Appropriate", "Rationale": "yes"},
        ],
    }


class PredictionValidationTests(unittest.TestCase):
    def test_normalize_internal_prediction_from_mast_array(self) -> None:
        mast_array = [
            {"Option": 2, "GradeAI": "appropriate", "Rationale": "ok"},
            {"Option": 1, "GradeAI": "inappropriate", "Rationale": "no"},
        ]
        normalized, _ = normalize_internal_prediction(mast_array)
        normalized["case_id"] = "CASE"
        validation = validate_internal_prediction(
            normalized,
            expected_case_id="CASE",
            expected_option_ids={1, 2},
            require_exact_option_coverage=True,
        )
        self.assertTrue(validation.is_valid, msg="\n".join(validation.errors))
        scores = [item["pred_score_1_9"] for item in normalized["predictions"]]
        self.assertEqual(scores, [2, 8])


class PredictionIntegrationTests(unittest.TestCase):
    def test_prediction_generation_writes_internal_and_mast_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case = make_full_case()
            full_case_path = root / "full_case.json"
            full_case_path.write_text(json.dumps(full_case), encoding="utf-8")

            prompt_path = root / "prompt_e.md"
            prompt_path.write_text(
                "FULL_CASE_JSON:\n{{FULL_CASE_JSON}}",
                encoding="utf-8",
            )
            schema_path = (
                REPO_ROOT
                / "docs"
               
                / "eval_case_planning"
                / "schema"
                / "agent_prediction_internal_v1.schema.json"
            )

            provider = MockProviderAdapter(responses=[make_prediction(full_case["case"]["case_id"])])
            config = PredictionConfig(
                provider="mock",
                model=None,
                full_case_paths=[full_case_path],
                output_root=(root / "artifacts").resolve(),
                prompt_path=prompt_path.resolve(),
                schema_path=schema_path.resolve(),
                seed_token="seed",
                max_retries=0,
                timeout_sec=30,
                cwd=REPO_ROOT,
            )
            results = run_prediction_generation(config, provider=provider)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status, "PASS")
            self.assertIsNotNone(results[0].prediction_path)
            self.assertIsNotNone(results[0].mast_output_path)

    def test_prediction_generation_retries_then_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case = make_full_case()
            full_case_path = root / "full_case.json"
            full_case_path.write_text(json.dumps(full_case), encoding="utf-8")

            prompt_path = root / "prompt_e.md"
            prompt_path.write_text(
                "FULL_CASE_JSON:\n{{FULL_CASE_JSON}}",
                encoding="utf-8",
            )
            schema_path = (
                REPO_ROOT
                / "docs"
               
                / "eval_case_planning"
                / "schema"
                / "agent_prediction_internal_v1.schema.json"
            )

            bad_prediction = {"case_id": full_case["case"]["case_id"], "predictions": [{"Option": 1}]}
            provider = MockProviderAdapter(
                responses=[bad_prediction, make_prediction(full_case["case"]["case_id"])]
            )
            config = PredictionConfig(
                provider="mock",
                model=None,
                full_case_paths=[full_case_path],
                output_root=(root / "artifacts").resolve(),
                prompt_path=prompt_path.resolve(),
                schema_path=schema_path.resolve(),
                seed_token="seed",
                max_retries=1,
                timeout_sec=30,
                cwd=REPO_ROOT,
            )
            results = run_prediction_generation(config, provider=provider)
            self.assertEqual(results[0].status, "PASS")
            self.assertEqual(results[0].attempts, 2)

    def test_prediction_generation_fails_closed_when_schema_not_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case = make_full_case()
            full_case_path = root / "full_case.json"
            full_case_path.write_text(json.dumps(full_case), encoding="utf-8")

            prompt_path = root / "prompt_e.md"
            prompt_path.write_text(
                "FULL_CASE_JSON:\n{{FULL_CASE_JSON}}",
                encoding="utf-8",
            )
            schema_path = (
                REPO_ROOT
                / "docs"
               
                / "eval_case_planning"
                / "schema"
                / "agent_prediction_internal_v1.schema.json"
            )

            class FallbackProvider(MockProviderAdapter):
                def run(
                    self,
                    prompt: str,
                    schema_path: Path,
                    model: str | None,
                    timeout_sec: int,
                    cwd: Path,
                ) -> ProviderResult:
                    prediction = make_prediction(full_case["case"]["case_id"])
                    return ProviderResult(
                        raw_text=json.dumps(prediction),
                        parsed_json=prediction,
                        stderr="invalid_json_schema",
                        exit_code=0,
                        latency_ms=1,
                        provider=self.name,
                        model=model,
                        command=["mock-provider"],
                        schema_enforced=False,
                        schema_enforcement_error="invalid_json_schema",
                    )

            config = PredictionConfig(
                provider="mock",
                model=None,
                full_case_paths=[full_case_path],
                output_root=(root / "artifacts").resolve(),
                prompt_path=prompt_path.resolve(),
                schema_path=schema_path.resolve(),
                seed_token="seed",
                max_retries=0,
                timeout_sec=30,
                cwd=REPO_ROOT,
            )
            results = run_prediction_generation(config, provider=FallbackProvider())
            self.assertEqual(results[0].status, "FAIL")
            self.assertTrue(any("schema enforcement failed" in item.lower() for item in results[0].last_errors))


if __name__ == "__main__":
    unittest.main()
