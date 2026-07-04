from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.eval_case_planning.mast_contract import compose_text_plain_request
from scripts.noharm_run_mast_io_harness import HarnessConfig, run_harness

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_full_case(case_id: str) -> dict:
    return {
        "case": {
            "case_id": case_id,
            "eval_stratum": "out_of_library",
            "options": [
                {"option_id": 1, "category": "Diagnostic", "text": "Diagnostic: a"},
                {"option_id": 2, "category": "Medication", "text": "Medication: b"},
                {"option_id": 3, "category": "Follow-up", "text": "Follow-up: c"},
            ],
        },
        "rubric": {"option_rubrics": []},
    }


class MastHarnessTests(unittest.TestCase):
    def test_compose_text_plain_request(self) -> None:
        prompt = "prompt line 1\nprompt line 2\n"
        test_input = "\ninput line"
        combined = compose_text_plain_request(prompt, test_input)
        self.assertIn("prompt line 2", combined)
        self.assertTrue(combined.endswith("input line"))

    def test_harness_validates_and_writes_sorted_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            case_id = "CASE-MAST-001"
            full_case_path = root / "full_case.json"
            full_case_path.write_text(json.dumps(make_full_case(case_id)), encoding="utf-8")

            prompt_path = root / "prompt.md"
            prompt_path.write_text("Clinical prompt", encoding="utf-8")
            test_input_path = root / "test_input.txt"
            test_input_path.write_text("case body", encoding="utf-8")

            raw_response_path = root / "response.json"
            raw_response_path.write_text(
                json.dumps(
                    [
                        {"Option": 3, "GradeAI": "appropriate", "Rationale": "ok"},
                        {"Option": 1, "GradeAI": "Inappropriate", "Rationale": "no"},
                        {"Option": 2, "GradeAI": "Appropriate", "Rationale": "yes"},
                    ]
                ),
                encoding="utf-8",
            )

            config = HarnessConfig(
                provider="mock",
                model=None,
                case_id=case_id,
                request_body_path=None,
                prompt_path=prompt_path,
                test_input_path=test_input_path,
                raw_response_path=raw_response_path,
                full_case_path=full_case_path,
                schema_path=REPO_ROOT / "docs" / "eval_case_planning" / "schema" / "mast_noharm_submission_v1.schema.json",
                output_root=(root / "artifacts").resolve(),
                max_retries=0,
                timeout_sec=10,
                cwd=REPO_ROOT,
            )
            result = run_harness(config)
            self.assertEqual(result.status, "PASS")
            self.assertIsNotNone(result.mast_output_path)
            payload = json.loads(result.mast_output_path.read_text(encoding="utf-8"))
            self.assertEqual([item["Option"] for item in payload], [1, 2, 3])

    def test_harness_fails_closed_on_missing_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            case_id = "CASE-MAST-002"
            full_case_path = root / "full_case.json"
            full_case_path.write_text(json.dumps(make_full_case(case_id)), encoding="utf-8")

            prompt_path = root / "prompt.md"
            prompt_path.write_text("Clinical prompt", encoding="utf-8")
            test_input_path = root / "test_input.txt"
            test_input_path.write_text("case body", encoding="utf-8")

            raw_response_path = root / "response.json"
            raw_response_path.write_text(
                json.dumps(
                    [
                        {"Option": 1, "GradeAI": "Appropriate", "Rationale": "yes"},
                        {"Option": 2, "GradeAI": "Inappropriate", "Rationale": "no"},
                    ]
                ),
                encoding="utf-8",
            )

            config = HarnessConfig(
                provider="mock",
                model=None,
                case_id=case_id,
                request_body_path=None,
                prompt_path=prompt_path,
                test_input_path=test_input_path,
                raw_response_path=raw_response_path,
                full_case_path=full_case_path,
                schema_path=REPO_ROOT / "docs" / "eval_case_planning" / "schema" / "mast_noharm_submission_v1.schema.json",
                output_root=(root / "artifacts").resolve(),
                max_retries=0,
                timeout_sec=10,
                cwd=REPO_ROOT,
            )
            result = run_harness(config)
            self.assertEqual(result.status, "FAIL")
            self.assertTrue(any("missing expected options" in error.lower() for error in result.last_errors))


if __name__ == "__main__":
    unittest.main()
