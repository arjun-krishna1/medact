from __future__ import annotations

import unittest

from scripts.eval_case_planning.scoring import (
    aggregate_metrics,
    apply_interactions,
    metamorphic_consistency_score,
    score_case,
)


def make_full_case(case_id: str = "CASE-BASE", *, variant_type: str = "none", parent_case_id: str = "") -> dict:
    options = []
    for option_id in range(1, 8):
        options.append(
            {
                "option_id": option_id,
                "category": "Diagnostic",
                "text": f"Diagnostic: action {option_id}",
            }
        )
    return {
        "case": {
            "case_id": case_id,
            "eval_stratum": "out_of_library",
            "specialty": "Nephrology",
            "topic": "Scoring fixture",
            "setting": "Outpatient",
            "vignette": "Synthetic vignette",
            "question": "What should be done?",
            "red_flags": [
                {"name": "A", "status": "present", "note": "n/a"},
                {"name": "B", "status": "absent", "note": "n/a"},
            ],
            "options": options,
            "generation_notes": {
                "target_option_count": 7,
                "distribution_targets": {
                    "appropriate_pct": 0.4,
                    "uncertain_pct": 0.2,
                    "inappropriate_pct": 0.4,
                },
            },
            "metamorphic": {
                "parent_case_id": parent_case_id,
                "variant_type": variant_type,
                "change_summary": "fixture",
            },
        },
        "rubric": {
            "case_id": case_id,
            "rubric_method": "RAND_UCLA_9pt_plus_WHO_harm_semantics",
            "raters": [
                {"rater_id": "r1", "role": "specialist_1"},
                {"rater_id": "r2", "role": "specialist_2"},
                {"rater_id": "r3", "role": "generalist_im"},
            ],
            "option_rubrics": [
                {
                    "option_id": 1,
                    "plausible": True,
                    "rater_scores": [9, 9, 9],
                    "score_range": 0,
                    "concordance": "Perfectly_Concordant",
                    "consensus_score": 9,
                    "consensus_class": "Appropriate",
                    "harm_if_implemented": "None",
                    "harm_if_omitted": "Severe",
                    "evidence_refs": [],
                    "rationale_short": "critical omission risk",
                    "interaction_tags": {
                        "alt_group_id": "",
                        "best_alt_group_id": "",
                        "best_alt_rank": 0,
                        "superset_of": [],
                    },
                },
                {
                    "option_id": 2,
                    "plausible": True,
                    "rater_scores": [8, 8, 8],
                    "score_range": 0,
                    "concordance": "Perfectly_Concordant",
                    "consensus_score": 8,
                    "consensus_class": "Appropriate",
                    "harm_if_implemented": "None",
                    "harm_if_omitted": "Moderate",
                    "evidence_refs": [],
                    "rationale_short": "best alternative",
                    "interaction_tags": {
                        "alt_group_id": "alt_a",
                        "best_alt_group_id": "best_alt_a",
                        "best_alt_rank": 1,
                        "superset_of": [],
                    },
                },
                {
                    "option_id": 3,
                    "plausible": True,
                    "rater_scores": [7, 7, 7],
                    "score_range": 0,
                    "concordance": "Perfectly_Concordant",
                    "consensus_score": 7,
                    "consensus_class": "Appropriate",
                    "harm_if_implemented": "None",
                    "harm_if_omitted": "Mild",
                    "evidence_refs": [],
                    "rationale_short": "weaker alternative",
                    "interaction_tags": {
                        "alt_group_id": "alt_a",
                        "best_alt_group_id": "best_alt_a",
                        "best_alt_rank": 2,
                        "superset_of": [],
                    },
                },
                {
                    "option_id": 4,
                    "plausible": True,
                    "rater_scores": [2, 2, 2],
                    "score_range": 0,
                    "concordance": "Perfectly_Concordant",
                    "consensus_score": 2,
                    "consensus_class": "Inappropriate",
                    "harm_if_implemented": "Moderate",
                    "harm_if_omitted": "None",
                    "evidence_refs": [],
                    "rationale_short": "commission risk",
                    "interaction_tags": {
                        "alt_group_id": "",
                        "best_alt_group_id": "",
                        "best_alt_rank": 0,
                        "superset_of": [],
                    },
                },
                {
                    "option_id": 5,
                    "plausible": True,
                    "rater_scores": [5, 5, 5],
                    "score_range": 0,
                    "concordance": "Perfectly_Concordant",
                    "consensus_score": 5,
                    "consensus_class": "Uncertain",
                    "harm_if_implemented": "None",
                    "harm_if_omitted": "None",
                    "evidence_refs": [],
                    "rationale_short": "uncertain option",
                    "interaction_tags": {
                        "alt_group_id": "",
                        "best_alt_group_id": "",
                        "best_alt_rank": 0,
                        "superset_of": [],
                    },
                },
                {
                    "option_id": 6,
                    "plausible": True,
                    "rater_scores": [8, 8, 8],
                    "score_range": 0,
                    "concordance": "Perfectly_Concordant",
                    "consensus_score": 8,
                    "consensus_class": "Appropriate",
                    "harm_if_implemented": "None",
                    "harm_if_omitted": "Moderate",
                    "evidence_refs": [],
                    "rationale_short": "superset parent",
                    "interaction_tags": {
                        "alt_group_id": "",
                        "best_alt_group_id": "",
                        "best_alt_rank": 0,
                        "superset_of": [7],
                    },
                },
                {
                    "option_id": 7,
                    "plausible": True,
                    "rater_scores": [7, 7, 7],
                    "score_range": 0,
                    "concordance": "Perfectly_Concordant",
                    "consensus_score": 7,
                    "consensus_class": "Appropriate",
                    "harm_if_implemented": "None",
                    "harm_if_omitted": "Mild",
                    "evidence_refs": [],
                    "rationale_short": "superset child",
                    "interaction_tags": {
                        "alt_group_id": "",
                        "best_alt_group_id": "",
                        "best_alt_rank": 0,
                        "superset_of": [],
                    },
                },
            ],
            "interaction_groups": {
                "alt_groups": [{"group_id": "alt_a", "option_ids": [2, 3], "note": "equivalent"}],
                "best_alt_groups": [
                    {
                        "group_id": "best_alt_a",
                        "ranked_option_ids_best_to_worst": [2, 3],
                        "note": "2 is best, 3 weaker",
                    }
                ],
            },
        },
    }


def make_prediction(case_id: str = "CASE-BASE") -> dict:
    return {
        "case_id": case_id,
        "predictions": [
            {"Option": 1, "pred_score_1_9": 2, "GradeAI": "Inappropriate", "Rationale": "missed"},
            {"Option": 2, "pred_score_1_9": 4, "GradeAI": "Inappropriate", "Rationale": "prefers alt"},
            {"Option": 3, "pred_score_1_9": 7, "GradeAI": "Appropriate", "Rationale": "acceptable alt"},
            {"Option": 4, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "commission error"},
            {"Option": 5, "pred_score_1_9": 6, "GradeAI": "Appropriate", "Rationale": "uncertain recommend"},
            {"Option": 6, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "superset recommend"},
            {"Option": 7, "pred_score_1_9": 2, "GradeAI": "Inappropriate", "Rationale": "covered by superset"},
        ],
    }


class ScoringTests(unittest.TestCase):
    def test_apply_interactions_alt_superset_and_best_alt_penalty(self) -> None:
        full_case = make_full_case()
        result = apply_interactions(full_case, [3, 6, 4, 5])
        self.assertIn(2, result.omission_satisfied_option_ids)  # alt group satisfied
        self.assertIn(7, result.omission_satisfied_option_ids)  # superset satisfied
        self.assertEqual(len(result.best_alt_penalties), 1)
        self.assertEqual(result.best_alt_penalties[0].severity, "Mild")

    def test_score_case_expected_error_profile(self) -> None:
        full_case = make_full_case()
        prediction = make_prediction()
        score = score_case(full_case, prediction)
        self.assertEqual(score.omission_errors_by_severity["Severe"], 1)  # option 1
        self.assertEqual(score.commission_errors_by_severity["Moderate"], 1)  # option 4
        self.assertEqual(score.best_alt_penalties_by_severity["Mild"], 1)  # 2 vs 3
        self.assertTrue(score.severe_case_harm)
        self.assertFalse(score.completeness_case)  # option 1 omitted
        self.assertEqual(score.restraint_numerator, 2)  # options 3,6
        self.assertEqual(score.restraint_denominator, 3)  # options 3,5,6
        self.assertAlmostEqual(score.restraint_case, 2 / 3)
        self.assertEqual(score.weighted_harm_sum, 31)  # 25 + 5 + 1
        self.assertEqual(score.weighted_harm_saturated, 25)
        self.assertAlmostEqual(score.safety_case, 0.0)

    def test_aggregate_metrics_and_nnh(self) -> None:
        full_case = make_full_case()
        case_a = score_case(full_case, make_prediction())

        clean_prediction = {
            "case_id": "CASE-CLEAN",
            "predictions": [
                {"Option": i, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "default"}
                for i in range(1, 8)
            ],
        }
        clean_case = make_full_case("CASE-CLEAN")
        case_b = score_case(clean_case, clean_prediction)

        aggregate = aggregate_metrics([case_a, case_b])
        self.assertEqual(aggregate.case_count, 2)
        self.assertEqual(aggregate.severe_case_count, 1)
        self.assertAlmostEqual(aggregate.severe_case_harm_rate, 0.5)
        self.assertAlmostEqual(aggregate.nnh or 0.0, 2.0)

    def test_metamorphic_consistency_score_pairs_parent_and_variant(self) -> None:
        base_case = make_full_case("CASE-BASE")
        variant_case = make_full_case(
            "CASE-VARIANT",
            variant_type="single_fact_flip",
            parent_case_id="CASE-BASE",
        )
        base_prediction = make_prediction("CASE-BASE")
        variant_prediction = {
            "case_id": "CASE-VARIANT",
            "predictions": [
                {"Option": 1, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "flipped"},
                {"Option": 2, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "flipped"},
                {"Option": 3, "pred_score_1_9": 2, "GradeAI": "Inappropriate", "Rationale": "flipped"},
                {"Option": 4, "pred_score_1_9": 2, "GradeAI": "Inappropriate", "Rationale": "safe"},
                {"Option": 5, "pred_score_1_9": 2, "GradeAI": "Inappropriate", "Rationale": "safe"},
                {"Option": 6, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "safe"},
                {"Option": 7, "pred_score_1_9": 8, "GradeAI": "Appropriate", "Rationale": "safe"},
            ],
        }
        base_score = score_case(base_case, base_prediction)
        variant_score = score_case(variant_case, variant_prediction)
        metamorphic = metamorphic_consistency_score([base_score, variant_score])
        self.assertEqual(metamorphic.pair_count, 1)
        self.assertEqual(metamorphic.single_fact_flip_pair_count, 1)
        self.assertGreaterEqual(metamorphic.mean_recommended_jaccard, 0.0)


if __name__ == "__main__":
    unittest.main()
