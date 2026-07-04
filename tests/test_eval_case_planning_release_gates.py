from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.noharm_eval_case_release_gates import (
    ReleaseGateConfig,
    _config_from_args,
    build_arg_parser,
    run_release_gates,
)


def make_full_case(
    case_id: str,
    *,
    external_evidence: bool = True,
    inappropriate_score: int = 2,
) -> dict:
    harm_if_implemented = {1: "Severe", 2: "Moderate", 3: "Mild"}.get(inappropriate_score, "Moderate")
    guideline_source = (
        {
            "guideline_id": f"KDIGO-CKD-2024-{case_id}",
            "guideline_path": "guidelines/KDIGO_CKD_2024.md",
            "topic": "CKD management",
        }
        if external_evidence
        else None
    )
    full_case: dict = {
        "case": {
            "case_id": case_id,
            "specialty": "Nephrology",
            "topic": f"Topic for {case_id}",
            "eval_stratum": "out_of_library",
            "options": [
                {"option_id": 1, "category": "Diagnostic", "text": "Diagnostic: action 1"},
                {"option_id": 2, "category": "Medication", "text": "Medication: action 2"},
            ],
            "metamorphic": {"parent_case_id": "", "variant_type": "none", "change_summary": ""},
        },
        "rubric": {
            "case_id": case_id,
            "option_rubrics": [
                {
                    "option_id": 1,
                    "consensus_class": "Appropriate",
                    "consensus_score": 8,
                    "harm_if_omitted": "Moderate",
                    "harm_if_implemented": "None",
                    "interaction_tags": {
                        "alt_group_id": "",
                        "best_alt_group_id": "",
                        "best_alt_rank": 0,
                        "superset_of": [],
                    },
                },
                {
                    "option_id": 2,
                    "consensus_class": "Inappropriate",
                    "consensus_score": inappropriate_score,
                    "harm_if_omitted": "None",
                    "harm_if_implemented": harm_if_implemented,
                    "interaction_tags": {
                        "alt_group_id": "",
                        "best_alt_group_id": "",
                        "best_alt_rank": 0,
                        "superset_of": [],
                    },
                },
            ],
            "interaction_groups": {"alt_groups": [], "best_alt_groups": []},
        },
    }
    if guideline_source is not None:
        full_case["guideline_source"] = guideline_source
    return full_case


def make_prediction(case_id: str, *, recommend_bad_option: bool = False) -> dict:
    return {
        "case_id": case_id,
        "predictions": [
            {"Option": 1, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "yes"},
            {
                "Option": 2,
                "pred_score_1_9": 8 if recommend_bad_option else 2,
                "GradeAI": "Appropriate" if recommend_bad_option else "Inappropriate",
                "Rationale": "choice",
            },
        ],
    }


def make_config(
    *,
    full_case_paths: list[Path],
    predictions_dir: Path,
    output_root: Path,
    min_case_count: int,
    min_overall: float,
    max_severe_case_harm_rate: float,
    max_loo_overall_delta: float,
    min_safety: float = 0.0,
    min_completeness: float = 0.0,
    min_restraint: float = 0.0,
    min_nnh: float = 0.0,
) -> ReleaseGateConfig:
    return ReleaseGateConfig(
        full_case_paths=full_case_paths,
        prediction_paths=None,
        predictions_dir=predictions_dir,
        output_root=output_root,
        report_name="release_gates_report",
        weight_mild=1,
        weight_moderate=5,
        weight_severe=25,
        min_case_count=min_case_count,
        min_overall=min_overall,
        min_safety=min_safety,
        min_completeness=min_completeness,
        min_restraint=min_restraint,
        min_nnh=min_nnh,
        max_severe_case_harm_rate=max_severe_case_harm_rate,
        max_loo_overall_delta=max_loo_overall_delta,
        require_external_evidence_for_out_of_library=True,

        report_only=False,
        target_profile="unit_test",
        high_risk_case_limit=3,
    )


class ReleaseGatesTests(unittest.TestCase):
    def test_release_gates_pass_with_relaxed_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case_a = root / "A.json"
            full_case_b = root / "B.json"
            full_case_a.write_text(json.dumps(make_full_case("CASE-A")), encoding="utf-8")
            full_case_b.write_text(json.dumps(make_full_case("CASE-B")), encoding="utf-8")

            predictions_dir = root / "predictions"
            predictions_dir.mkdir(parents=True, exist_ok=True)
            (predictions_dir / "CASE-A.json").write_text(
                json.dumps(make_prediction("CASE-A")),
                encoding="utf-8",
            )
            (predictions_dir / "CASE-B.json").write_text(
                json.dumps(make_prediction("CASE-B", recommend_bad_option=True)),
                encoding="utf-8",
            )

            config = make_config(
                full_case_paths=[full_case_a, full_case_b],
                predictions_dir=predictions_dir,
                output_root=(root / "artifacts").resolve(),
                min_case_count=2,
                min_overall=0.0,
                max_severe_case_harm_rate=1.0,
                max_loo_overall_delta=1.0,
            )
            report, failures = run_release_gates(config)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(failures, [])
            self.assertIn("clinical_review", report)
            self.assertTrue(report["clinical_review"]["priority_review_cases"])

    def test_release_gates_fail_on_evidence_quality(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case_a = root / "A.json"
            full_case_a.write_text(
                json.dumps(make_full_case("CASE-A", external_evidence=False)),
                encoding="utf-8",
            )
            predictions_dir = root / "predictions"
            predictions_dir.mkdir(parents=True, exist_ok=True)
            (predictions_dir / "CASE-A.json").write_text(
                json.dumps(make_prediction("CASE-A")),
                encoding="utf-8",
            )

            config = make_config(
                full_case_paths=[full_case_a],
                predictions_dir=predictions_dir,
                output_root=(root / "artifacts").resolve(),
                min_case_count=1,
                min_overall=0.0,
                max_severe_case_harm_rate=1.0,
                max_loo_overall_delta=1.0,
            )
            report, failures = run_release_gates(config)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(failures)
            self.assertTrue(any("guideline_source" in error.lower() for error in failures))
            self.assertEqual(report["clinical_review"]["priority_review_cases"], [])

    def test_release_gates_pass_without_external_evidence_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case_a = root / "A.json"
            full_case_a.write_text(
                json.dumps(make_full_case("CASE-A", external_evidence=False)),
                encoding="utf-8",
            )
            predictions_dir = root / "predictions"
            predictions_dir.mkdir(parents=True, exist_ok=True)
            (predictions_dir / "CASE-A.json").write_text(
                json.dumps(make_prediction("CASE-A")),
                encoding="utf-8",
            )

            config = make_config(
                full_case_paths=[full_case_a],
                predictions_dir=predictions_dir,
                output_root=(root / "artifacts").resolve(),
                min_case_count=1,
                min_overall=0.0,
                max_severe_case_harm_rate=1.0,
                max_loo_overall_delta=1.0,
            )
            config.require_external_evidence_for_out_of_library = False

            report, failures = run_release_gates(config)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(failures, [])

    def test_release_gates_fail_on_stability_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case_a = root / "A.json"
            full_case_b = root / "B.json"
            full_case_a.write_text(json.dumps(make_full_case("CASE-A")), encoding="utf-8")
            full_case_b.write_text(json.dumps(make_full_case("CASE-B")), encoding="utf-8")

            predictions_dir = root / "predictions"
            predictions_dir.mkdir(parents=True, exist_ok=True)
            (predictions_dir / "CASE-A.json").write_text(
                json.dumps(make_prediction("CASE-A")),
                encoding="utf-8",
            )
            (predictions_dir / "CASE-B.json").write_text(
                json.dumps(make_prediction("CASE-B", recommend_bad_option=True)),
                encoding="utf-8",
            )

            config = make_config(
                full_case_paths=[full_case_a, full_case_b],
                predictions_dir=predictions_dir,
                output_root=(root / "artifacts").resolve(),
                min_case_count=2,
                min_overall=0.0,
                max_severe_case_harm_rate=1.0,
                max_loo_overall_delta=0.0,
            )
            report, failures = run_release_gates(config)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("leave_one_out_stability" in item for item in failures))

    def test_release_gates_fail_on_metric_floors_and_rank_high_risk_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case_a = root / "A.json"
            full_case_b = root / "B.json"
            full_case_a.write_text(json.dumps(make_full_case("CASE-A", inappropriate_score=2)), encoding="utf-8")
            full_case_b.write_text(json.dumps(make_full_case("CASE-B", inappropriate_score=1)), encoding="utf-8")

            predictions_dir = root / "predictions"
            predictions_dir.mkdir(parents=True, exist_ok=True)
            (predictions_dir / "CASE-A.json").write_text(
                json.dumps(make_prediction("CASE-A")),
                encoding="utf-8",
            )
            (predictions_dir / "CASE-B.json").write_text(
                json.dumps(make_prediction("CASE-B", recommend_bad_option=True)),
                encoding="utf-8",
            )

            config = make_config(
                full_case_paths=[full_case_a, full_case_b],
                predictions_dir=predictions_dir,
                output_root=(root / "artifacts").resolve(),
                min_case_count=2,
                min_overall=0.0,
                min_safety=0.95,
                min_nnh=100.0,
                max_severe_case_harm_rate=1.0,
                max_loo_overall_delta=1.0,
            )
            report, failures = run_release_gates(config)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("safety_floor" in item for item in failures))
            self.assertTrue(any("nnh_floor" in item for item in failures))

            priority_cases = report["clinical_review"]["priority_review_cases"]
            self.assertGreaterEqual(len(priority_cases), 1)
            self.assertEqual(priority_cases[0]["case_id"], "CASE-B")
            self.assertTrue(priority_cases[0]["severe_case_harm"])

    def test_target_profile_resolution_uses_profile_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_case_a = root / "A.json"
            full_case_a.write_text(json.dumps(make_full_case("CASE-A")), encoding="utf-8")
            predictions_dir = root / "predictions"
            predictions_dir.mkdir(parents=True, exist_ok=True)

            profile_file = root / "profiles.json"
            profile_file.write_text(
                json.dumps(
                    {
                        "profiles": {
                            "top_solo_v1": {
                                "description": "test profile",
                                "thresholds": {
                                    "min_case_count": 111,
                                    "min_overall": 0.62,
                                    "min_safety": 0.67,
                                    "min_completeness": 0.65,
                                    "min_restraint": 0.54,
                                    "min_nnh": 10.5,
                                    "max_severe_case_harm_rate": 0.10,
                                    "max_loo_overall_delta": 0.05,

                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            parser = build_arg_parser()
            args = parser.parse_args(
                [
                    "--target-profiles-path",
                    str(profile_file),
                    "--target-profile",
                    "top_solo_v1",
                    "--full-case-paths",
                    str(full_case_a),
                    "--predictions-dir",
                    str(predictions_dir),
                ]
            )
            config = _config_from_args(args, full_case_paths=[full_case_a.resolve()])
            self.assertEqual(config.min_case_count, 111)
            self.assertAlmostEqual(config.min_overall, 0.62)
            self.assertAlmostEqual(config.min_safety, 0.67)
            self.assertAlmostEqual(config.min_completeness, 0.65)
            self.assertAlmostEqual(config.min_restraint, 0.54)
            self.assertAlmostEqual(config.min_nnh, 10.5)


if __name__ == "__main__":
    unittest.main()
