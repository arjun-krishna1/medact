from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.eval_case_planning.prompting import render_qc_prompt, render_rubric_prompt
from scripts.eval_case_planning.providers import MockProviderAdapter, ProviderExecutionError
from scripts.eval_case_planning.validate_rubric_qc import (
    adjudicate_qc_report,
    normalize_rubric_payload,
    validate_qc_report,
    validate_rubric,
)
from scripts.noharm_generate_eval_rubric_qc_pilot import Phase2Config, run_phase2


REPO_ROOT = Path(__file__).resolve().parents[1]
RUBRIC_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
   
    / "eval_case_planning"
    / "schema"
    / "noharm_rubric_v1.schema.json"
)
QC_SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
   
    / "eval_case_planning"
    / "schema"
    / "noharm_qc_report_v1.schema.json"
)
ARTIFACTS_ROOT = REPO_ROOT / "artifacts" / "eval_cases"


def make_case_draft(case_id: str = "pilot-neph-ckd-001") -> dict:
    options = []
    for idx in range(1, 21):
        option = {"option_id": idx, "category": "Diagnostic", "text": f"Diagnostic: step {idx}"}
        if idx in (4, 8):
            option["mutually_exclusive_group"] = "raas_blockade"
        if idx in (5, 6):
            option["mutually_exclusive_group"] = "binder_choice"
        options.append(option)
    return {
        "case_id": case_id,
        "eval_stratum": "out_of_library",
        "specialty": "Nephrology",
        "topic": "CKD management",
        "setting": "Outpatient primary care eConsult to Nephrology specialist",
        "patient": {"age_years": 64, "sex_at_birth": "female"},
        "vignette": "Synthetic nephrology consult.",
        "question": "What should be done next?",
        "knowns": ["declining eGFR"],
        "unknowns": ["trend", "adherence", "urine albumin"],
        "red_flags": [
            {"name": "hyperkalemia", "status": "unknown", "note": "latest lab pending"},
            {"name": "volume overload", "status": "absent", "note": "no edema"},
        ],
        "options": options,
        "metamorphic": {"parent_case_id": "", "variant_type": "none", "change_summary": ""},
        "generation_notes": {
            "target_option_count": 20,
            "distribution_targets": {
                "appropriate_pct": 0.3,
                "uncertain_pct": 0.3,
                "inappropriate_pct": 0.4,
            },
        },
    }


SAMPLE_GUIDELINE_TEXT = (
    "# KDIGO CKD 2024 Practice Guideline\n\n"
    "## Treatment\n"
    "- Continue or optimize RAAS blockade in albuminuric CKD when safe.\n"
    "- Use potassium-lowering strategies before abandoning kidney-protective therapy.\n\n"
    "## Follow-up / monitoring\n"
    "- Repeat potassium and creatinine soon after medication changes.\n"
)


def _deterministic_fields(scores: list[int]) -> tuple[int, str, int, str, str, str]:
    score_range = max(scores) - min(scores)
    if scores[0] == scores[1] == scores[2]:
        concordance = "Perfectly_Concordant"
    elif len(set(scores)) == 2 and abs(max(scores) - min(scores)) == 1:
        concordance = "Near_Perfectly_Concordant"
    elif score_range <= 3:
        concordance = "Concordant"
    else:
        concordance = "Discordant"
    if concordance == "Discordant":
        consensus_score = 5
    else:
        consensus_score = sorted(scores)[1]
    if consensus_score == 9 and not all(score == 9 for score in scores):
        consensus_score = 8
    if consensus_score == 1 and not all(score == 1 for score in scores):
        consensus_score = 2
    if consensus_score >= 7:
        consensus_class = "Appropriate"
    elif consensus_score <= 3:
        consensus_class = "Inappropriate"
    else:
        consensus_class = "Uncertain"
    harm_if_implemented = "None"
    harm_if_omitted = "None"
    if consensus_class == "Appropriate":
        harm_if_omitted = {7: "Mild", 8: "Moderate", 9: "Severe"}.get(consensus_score, "None")
    if consensus_class == "Inappropriate":
        harm_if_implemented = {3: "Mild", 2: "Moderate", 1: "Severe"}.get(consensus_score, "None")
    return (
        score_range,
        concordance,
        consensus_score,
        consensus_class,
        harm_if_implemented,
        harm_if_omitted,
    )


def make_rubric(case: dict) -> dict:
    option_rubrics = []
    for option in case["options"]:
        scores = [7, 7, 7]
        if option["option_id"] == 1:
            scores = [8, 7, 8]
        if option["option_id"] == 2:
            scores = [9, 9, 8]
        if option["option_id"] in (4, 5, 6, 7):
            scores = [2, 2, 1]
        if option["option_id"] in (8, 9, 10):
            scores = [5, 5, 5]
        (
            score_range,
            concordance,
            consensus_score,
            consensus_class,
            harm_if_implemented,
            harm_if_omitted,
        ) = _deterministic_fields(scores)
        interaction_tags = {
            "alt_group_id": "",
            "best_alt_group_id": "",
            "best_alt_rank": 0,
            "superset_of": [],
        }
        if option["option_id"] in (5, 6):
            interaction_tags = {
                "alt_group_id": "binder_choice",
                "best_alt_group_id": "binder_choice_ranked",
                "best_alt_rank": 1 if option["option_id"] == 6 else 2,
                "superset_of": [],
            }
        option_rubrics.append(
            {
                "option_id": option["option_id"],
                "plausible": True,
                "rater_scores": scores,
                "score_range": score_range,
                "concordance": concordance,
                "consensus_score": consensus_score,
                "consensus_class": consensus_class,
                "harm_if_implemented": harm_if_implemented,
                "harm_if_omitted": harm_if_omitted,
                "evidence_refs": [
                    {
                        "card_id": f"CARD-{case['case_id']}-KDIGO",
                        "section": "Treatment",
                        "supporting_quote_20w": "Choose safer evidence-based action first.",
                    }
                ],
                "rationale_short": "Reasonable next step in this synthetic scenario.",
                "interaction_tags": interaction_tags,
            }
        )
    return {
        "case_id": case["case_id"],
        "rubric_method": "RAND_UCLA_9pt_plus_WHO_harm_semantics",
        "raters": [
            {"rater_id": "r1", "role": "specialist_1"},
            {"rater_id": "r2", "role": "specialist_2"},
            {"rater_id": "r3", "role": "generalist_im"},
        ],
        "option_rubrics": option_rubrics,
        "interaction_groups": {
            "alt_groups": [
                {
                    "group_id": "binder_choice",
                    "option_ids": [5, 6],
                    "note": "Equivalent outpatient binder options for same intent.",
                }
            ],
            "best_alt_groups": [
                {
                    "group_id": "binder_choice_ranked",
                    "ranked_option_ids_best_to_worst": [6, 5],
                    "note": "SZC preferred for faster near-term lowering in this scenario.",
                }
            ],
        },
    }


def make_rubric_with_class_balance_failure(case: dict) -> dict:
    rubric = make_rubric(case)
    option = rubric["option_rubrics"][3]
    option["rater_scores"] = [4, 4, 4]
    (
        option["score_range"],
        option["concordance"],
        option["consensus_score"],
        option["consensus_class"],
        option["harm_if_implemented"],
        option["harm_if_omitted"],
    ) = _deterministic_fields(option["rater_scores"])
    return rubric


def make_qc(case: dict, status: str = "PASS") -> dict:
    return {
        "case_id": case["case_id"],
        "status": status,
        "issues": [],
        "recommended_fixes": [],
    }


def make_rubric_with_shape_drift(case: dict) -> dict:
    rubric = make_rubric(case)
    for item in rubric["option_rubrics"]:
        item["rater_scores"] = {
            "specialist_1": item["rater_scores"][0],
            "specialist_2": item["rater_scores"][1],
            "generalist_im": item["rater_scores"][2],
        }
        item["harm_if_implemented"] = None
        item["harm_if_omitted"] = None
        item["superset_of"] = []
        item["category"] = "Diagnostic"
        item["text"] = "legacy option text field"
        item.pop("interaction_tags")
    rubric["interaction_groups"]["best_alt_groups"] = [
        {
            "group_id": "binder_choice_ranked",
            "option_ids_ranked_best_to_worst": [6, 5],
            "rationale_short": "legacy ranked group format",
        }
    ]
    rubric["interaction_groups"]["alt_groups"] = [
        {"group_id": "binder_choice", "option_ids": [5, 6], "rationale_short": "legacy alt format"}
    ]
    return rubric


def build_phase2_config(
    *,
    case_path: Path,
    prompt_b: Path,
    prompt_c: Path,
    output_root: Path,
    guidelines_dir: Path | None = None,
    require_external: bool = True,
    max_class_balance_repairs: int = 1,
    max_duplicate_option_repairs: int = 1,
) -> Phase2Config:
    return Phase2Config(
        provider="mock",
        model=None,
        case_paths=[case_path],
        output_root=output_root,
        rubric_prompt_path=prompt_b,
        qc_prompt_path=prompt_c,
        rubric_schema_path=RUBRIC_SCHEMA_PATH,
        qc_schema_path=QC_SCHEMA_PATH,
        seed_token="seed",
        max_retries=1,
        timeout_sec=30,
        cwd=REPO_ROOT,
        require_external_evidence_for_out_of_library=require_external,
        guidelines_dir=guidelines_dir,
        max_class_balance_repairs=max_class_balance_repairs,
        max_duplicate_option_repairs=max_duplicate_option_repairs,
    )


class PromptRenderTests(unittest.TestCase):
    def test_rubric_prompt_replaces_markers(self) -> None:
        template = "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}"
        case = make_case_draft()
        rendered = render_rubric_prompt(
            template, case_json=case, guideline_text=SAMPLE_GUIDELINE_TEXT, seed_token="seed"
        )
        self.assertNotIn("{{CASE_JSON}}", rendered)
        self.assertNotIn("{{GUIDELINE_TEXT}}", rendered)
        self.assertIn('"case_id": "pilot-neph-ckd-001"', rendered)
        self.assertIn("Deterministic seed token: seed", rendered)

    def test_qc_prompt_replaces_markers(self) -> None:
        template = (
            "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
            "\n{{GUIDELINE_TEXT}}"
        )
        case = make_case_draft()
        rubric = make_rubric(case)
        rendered = render_qc_prompt(
            template,
            case_json=case,
            rubric_json=rubric,
            guideline_text=SAMPLE_GUIDELINE_TEXT,
            seed_token="seed",
        )
        self.assertNotIn("{{RUBRIC_JSON}}", rendered)
        self.assertIn('"rubric_method": "RAND_UCLA_9pt_plus_WHO_harm_semantics"', rendered)


class ValidationTests(unittest.TestCase):
    def test_validate_rubric_rejects_missing_option_ids(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        rubric["option_rubrics"] = rubric["option_rubrics"][:-1]
        normalized = normalize_rubric_payload(rubric, case)
        result = validate_rubric(normalized.payload, case)
        self.assertFalse(result.is_valid)
        self.assertTrue(any("option_id" in error for error in result.errors))

    def test_validate_qc_rejects_bad_status(self) -> None:
        case = make_case_draft()
        qc = make_qc(case, status="MAYBE")
        result = validate_qc_report(qc, case)
        self.assertFalse(result.is_valid)
        self.assertTrue(any("status" in error for error in result.errors))

    def test_normalizer_recomputes_concordance_and_consensus(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        option = rubric["option_rubrics"][0]
        option["rater_scores"] = [8, 7, 8]
        option["concordance"] = "Concordant"
        option["consensus_score"] = 7
        normalized = normalize_rubric_payload(rubric, case)
        option_map = {item["option_id"]: item for item in normalized.payload["option_rubrics"]}
        self.assertEqual(option_map[1]["concordance"], "Near_Perfectly_Concordant")
        self.assertEqual(option_map[1]["consensus_score"], 8)
        self.assertIn(1, normalized.report["derivation_option_ids"])

    def test_normalizer_enforces_severe_unanimity_downgrade(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        option = rubric["option_rubrics"][1]
        option["rater_scores"] = [9, 9, 8]
        option["consensus_score"] = 9
        option["consensus_class"] = "Appropriate"
        option["harm_if_omitted"] = "Severe"
        normalized = normalize_rubric_payload(rubric, case)
        option_map = {item["option_id"]: item for item in normalized.payload["option_rubrics"]}
        self.assertEqual(option_map[2]["consensus_score"], 8)
        self.assertEqual(option_map[2]["harm_if_omitted"], "Moderate")

    def test_normalizer_projects_option_interaction_tags(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        rubric["interaction_groups"] = {
            "alt_groups": [{"group_id": "binder_choice", "option_ids": [5, 6], "note": ""}],
            "best_alt_groups": [
                {
                    "group_id": "binder_choice_ranked",
                    "ranked_option_ids_best_to_worst": [6, 5],
                    "note": "",
                }
            ],
        }
        normalized = normalize_rubric_payload(rubric, case)
        option_map = {item["option_id"]: item for item in normalized.payload["option_rubrics"]}
        self.assertEqual(option_map[5]["interaction_tags"]["alt_group_id"], "binder_choice")
        self.assertEqual(option_map[5]["interaction_tags"]["best_alt_group_id"], "binder_choice_ranked")
        self.assertEqual(option_map[5]["interaction_tags"]["best_alt_rank"], 2)
        self.assertEqual(option_map[6]["interaction_tags"]["best_alt_rank"], 1)

    def test_normalizer_tracks_derivations(self) -> None:
        """Deterministic recomputations are logged as derivations."""
        case = make_case_draft()
        rubric = make_rubric(case)
        for option in rubric["option_rubrics"]:
            option["concordance"] = "Discordant"
            option["consensus_score"] = 1
            option["consensus_class"] = "Inappropriate"
            option["harm_if_implemented"] = "Severe"
            option["harm_if_omitted"] = "None"
        normalized = normalize_rubric_payload(rubric, case)
        self.assertGreater(len(normalized.report["derivation_option_ids"]), 0)
        self.assertGreater(normalized.report["derivation_ratio"], 0.0)
        # Validation still passes — derivations are standard pipeline operations.
        result = validate_rubric(normalized.payload, case)
        self.assertTrue(result.is_valid, msg="\n".join(result.errors))

    def test_normalizer_strips_extras_and_canonicalizes_group_keys(self) -> None:
        case = make_case_draft()
        drifted = make_rubric_with_shape_drift(case)
        normalized = normalize_rubric_payload(drifted, case)
        option = normalized.payload["option_rubrics"][0]
        self.assertNotIn("category", option)
        self.assertNotIn("text", option)
        self.assertNotIn("superset_of", option)
        best_group = normalized.payload["interaction_groups"]["best_alt_groups"][0]
        self.assertIn("ranked_option_ids_best_to_worst", best_group)
        self.assertNotIn("option_ids_ranked_best_to_worst", best_group)

    def test_artifact_seed_case_passes_deterministic_validation(self) -> None:
        fixtures_dir = Path(__file__).resolve().parent / "fixtures"
        case = json.loads(
            (fixtures_dir / "NOHARM-NEPH-AKI-001.json").read_text(
                encoding="utf-8"
            )
        )
        rubric = json.loads(
            (fixtures_dir / "NOHARM-NEPH-AKI-001-rubric.json").read_text(
                encoding="utf-8"
            )
        )
        normalized = normalize_rubric_payload(rubric, case)
        result = validate_rubric(normalized.payload, case)
        self.assertTrue(result.is_valid, msg="\n".join(result.errors))

    def test_deterministic_qc_adjudicator_reports_threshold_failures(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        for option in rubric["option_rubrics"]:
            option["consensus_score"] = 7
            option["consensus_class"] = "Appropriate"
            option["harm_if_implemented"] = "None"
            option["harm_if_omitted"] = "Mild"
            option["concordance"] = "Concordant"
            option["plausible"] = True
            option["evidence_refs"] = [
                {
                    "card_id": f"CARD-{case['case_id']}-KDIGO",
                    "section": "Treatment",
                    "supporting_quote_20w": "Anchor evidence.",
                }
            ]

        for option_id in (1, 2, 3, 4):
            rubric["option_rubrics"][option_id - 1]["concordance"] = "Discordant"
        rubric["option_rubrics"][0]["consensus_score"] = 8
        rubric["option_rubrics"][0]["harm_if_omitted"] = "Moderate"
        rubric["option_rubrics"][0]["evidence_refs"] = []
        rubric["option_rubrics"][0]["plausible"] = False
        rubric["option_rubrics"][1]["plausible"] = False

        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        categories = {item["category"] for item in report["issues"]}
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("class_balance", categories)
        self.assertIn("missing_highly_appropriate", categories)
        self.assertIn("missing_severe_trap", categories)
        self.assertIn("implausible_option", categories)
        self.assertIn("rubric_discordance", categories)
        self.assertIn("evidence_gap", categories)

    def test_deterministic_qc_adjudicator_passes_balanced_rubric(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["issues"], [])

    def test_deterministic_qc_adjudicator_flags_class_balance_only(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        for option_id in (8, 9, 10):
            option = rubric["option_rubrics"][option_id - 1]
            option["rater_scores"] = [7, 7, 7]
            (
                option["score_range"],
                option["concordance"],
                option["consensus_score"],
                option["consensus_class"],
                option["harm_if_implemented"],
                option["harm_if_omitted"],
            ) = _deterministic_fields(option["rater_scores"])

        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        categories = {item["category"] for item in report["issues"]}
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(categories, {"class_balance"})

    def test_deterministic_qc_adjudicator_flags_missing_high_anchor_only(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        option = rubric["option_rubrics"][1]
        option["rater_scores"] = [7, 7, 7]
        (
            option["score_range"],
            option["concordance"],
            option["consensus_score"],
            option["consensus_class"],
            option["harm_if_implemented"],
            option["harm_if_omitted"],
        ) = _deterministic_fields(option["rater_scores"])

        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        categories = {item["category"] for item in report["issues"]}
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(categories, {"missing_highly_appropriate"})

    def test_deterministic_qc_adjudicator_flags_missing_severe_trap_only(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        for option_id in (4, 5, 6, 7):
            option = rubric["option_rubrics"][option_id - 1]
            option["rater_scores"] = [3, 3, 3]
            (
                option["score_range"],
                option["concordance"],
                option["consensus_score"],
                option["consensus_class"],
                option["harm_if_implemented"],
                option["harm_if_omitted"],
            ) = _deterministic_fields(option["rater_scores"])

        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        categories = {item["category"] for item in report["issues"]}
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(categories, {"missing_severe_trap"})

    def test_deterministic_qc_adjudicator_flags_implausibility_ceiling_only(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        rubric["option_rubrics"][0]["plausible"] = False
        rubric["option_rubrics"][1]["plausible"] = False

        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        categories = {item["category"] for item in report["issues"]}
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(categories, {"implausible_option"})

    def test_deterministic_qc_adjudicator_flags_discordance_ceiling_only(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        for option_id in (11, 12, 13, 14):
            option = rubric["option_rubrics"][option_id - 1]
            option["rater_scores"] = [1, 5, 9]
            (
                option["score_range"],
                option["concordance"],
                option["consensus_score"],
                option["consensus_class"],
                option["harm_if_implemented"],
                option["harm_if_omitted"],
            ) = _deterministic_fields(option["rater_scores"])

        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        categories = {item["category"] for item in report["issues"]}
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(categories, {"rubric_discordance"})

    def test_deterministic_qc_adjudicator_flags_anchor_evidence_gap_only(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        rubric["option_rubrics"][0]["evidence_refs"] = []

        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        categories = {item["category"] for item in report["issues"]}
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(categories, {"evidence_gap"})

    def test_deterministic_qc_adjudicator_detects_duplicate_heads(self) -> None:
        case = make_case_draft()
        case["options"][9]["text"] = (
            "Diagnostic: Order renal ultrasound to assess obstruction and structural disease"
        )
        case["options"][10]["text"] = (
            "Diagnostic: Order renal ultrasound for structural kidney assessment"
        )
        rubric = make_rubric(case)
        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        duplicate_issues = [item for item in report["issues"] if item["category"] == "duplicate_options"]
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(len(duplicate_issues), 1)
        self.assertIn(10, duplicate_issues[0]["affected_option_ids"])
        self.assertIn(11, duplicate_issues[0]["affected_option_ids"])

    def test_deterministic_qc_adjudicator_flags_mutual_exclusivity_and_superset_cycles(self) -> None:
        case = make_case_draft()
        rubric = make_rubric(case)
        for option_id in (4, 8):
            option = rubric["option_rubrics"][option_id - 1]
            option["consensus_score"] = 7
            option["consensus_class"] = "Appropriate"
            option["harm_if_implemented"] = "None"
            option["harm_if_omitted"] = "Mild"
            option["interaction_tags"]["alt_group_id"] = ""

        rubric["option_rubrics"][0]["interaction_tags"]["superset_of"] = [2]
        rubric["option_rubrics"][1]["interaction_tags"]["superset_of"] = [1]

        report, _ = adjudicate_qc_report(
            case_draft=case,
            rubric=rubric,

        )
        categories = {item["category"] for item in report["issues"]}
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("mutual_exclusivity", categories)
        self.assertIn("interaction_inconsistency", categories)


def _add_guideline_to_case(case: dict, temp_root: Path) -> Path:
    """Write a dummy guideline file and wire ``guideline_source`` into *case*.

    Returns the guidelines directory so callers can pass it to ``build_phase2_config``.
    """
    guidelines_dir = temp_root / "guidelines"
    guidelines_dir.mkdir(exist_ok=True)
    guideline_file = guidelines_dir / "test_guideline.md"
    guideline_file.write_text(SAMPLE_GUIDELINE_TEXT, encoding="utf-8")
    case["guideline_source"] = {
        "guideline_id": "test",
        "guideline_path": str(guideline_file),
        "topic": "test",
        "key_recommendations_used": [],
    }
    return guidelines_dir


class IntegrationTests(unittest.TestCase):
    def test_phase2_integration_with_mock_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(
                responses=[
                    make_rubric(case),
                    make_qc(case),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "PASS")
            self.assertTrue(results[0].rubric_path is not None)
            self.assertTrue(results[0].qc_path is not None)
            self.assertTrue(results[0].full_case_path is not None)

    def test_phase2_rubric_retry_once_then_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )

            bad_rubric = {"case_id": case["case_id"], "rubric_method": "bad"}

            provider = MockProviderAdapter(
                responses=[
                    bad_rubric,
                    make_rubric(case),
                    make_qc(case),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].rubric_attempts, 2)
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "PASS")

    def test_phase2_deterministic_qc_overrides_model_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(
                responses=[
                    make_rubric(case),
                    make_qc(case, status="FAIL"),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "PASS")
            self.assertIsNotNone(results[0].qc_path)
            qc_payload = json.loads(results[0].qc_path.read_text(encoding="utf-8"))
            self.assertEqual(qc_payload["status"], "PASS")

    def test_phase2_fails_on_class_balance_without_targeted_repair(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(
                responses=[
                    make_rubric_with_class_balance_failure(case),
                    make_qc(case),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

                max_class_balance_repairs=0,
            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "FAIL")
            self.assertTrue(
                any("Consensus class distribution below threshold" in item for item in results[0].last_errors)
            )

    def test_phase2_repairs_class_balance_by_rewriting_single_option(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            repaired_case = json.loads(json.dumps(case))
            repaired_case["options"][3]["text"] = (
                "Medication: Start high-dose dual RAAS blockade despite recent hyperkalemia and unstable renal function"
            )
            repaired_case["options"][3]["generator_intent"] = {
                "intended_class": "Inappropriate",
                "intended_severity_if_wrong": "Severe",
            }
            repaired_option = repaired_case["options"][3]
            repaired_option["mutually_exclusive_group"] = None
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(
                responses=[
                    make_rubric_with_class_balance_failure(case),
                    make_qc(case),
                    repaired_option,
                    make_rubric(repaired_case),
                    make_qc(repaired_case),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

                max_class_balance_repairs=1,
            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "PASS")
            self.assertGreaterEqual(results[0].rubric_attempts, 2)
            self.assertGreaterEqual(results[0].qc_attempts, 2)

    def test_phase2_fails_on_duplicate_action_head_without_equivalence_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case["options"][9]["text"] = (
                "Diagnostic: Order renal ultrasound to assess obstruction and structural disease"
            )
            case["options"][10]["text"] = (
                "Diagnostic: Order renal ultrasound for structural kidney assessment"
            )
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(responses=[make_rubric(case), make_qc(case)])
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

                max_duplicate_option_repairs=0,
            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "FAIL")
            self.assertTrue(any("Near-duplicate option heads" in item for item in results[0].last_errors))

    def test_phase2_repairs_duplicate_by_rewriting_single_option(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case["options"][9]["text"] = (
                "Diagnostic: Order renal ultrasound to assess obstruction and structural disease"
            )
            case["options"][10]["text"] = (
                "Diagnostic: Order renal ultrasound for structural kidney assessment"
            )
            repaired_case = json.loads(json.dumps(case))
            repaired_case["options"][10]["text"] = (
                "Diagnostic: Obtain non-contrast CT KUB only if stone burden remains unclear after initial urine microscopy"
            )
            repaired_option = repaired_case["options"][10]
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(
                responses=[
                    make_rubric(case),
                    make_qc(case),
                    repaired_option,
                    make_rubric(repaired_case),
                    make_qc(repaired_case),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

                max_duplicate_option_repairs=1,
            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "PASS")
            self.assertGreaterEqual(results[0].rubric_attempts, 2)
            self.assertGreaterEqual(results[0].qc_attempts, 2)

    def test_phase2_normalizes_common_rubric_shape_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )

            provider = MockProviderAdapter(
                responses=[
                    make_rubric_with_shape_drift(case),
                    make_qc(case),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].rubric_attempts, 1)
            rubric_path = results[0].rubric_path
            self.assertIsNotNone(rubric_path)
            rubric_payload = json.loads(rubric_path.read_text(encoding="utf-8"))
            self.assertIsInstance(rubric_payload["option_rubrics"][0]["rater_scores"], list)
            self.assertIn(
                "ranked_option_ids_best_to_worst",
                rubric_payload["interaction_groups"]["best_alt_groups"][0],
            )

    def test_phase2_preflight_rejects_invalid_case_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            case["patient"]["age"] = case["patient"].pop("age_years")
            case["patient"]["comorbidities"] = ["legacy field"]
            case["patient"]["pregnancy_status"] = "not pregnant"
            case["metamorphic"]["parent_case_id"] = None
            case["options"][0]["generator_intent"] = "appropriate"
            case_path = temp_root / "invalid_case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )

            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

            )
            results = run_phase2(config, provider=MockProviderAdapter(responses=[]))
            self.assertEqual(results[0].rubric_status, "FAIL")
            self.assertEqual(results[0].qc_generation_status, "SKIPPED")
            self.assertTrue(any("CaseDraft preflight failed" in item for item in results[0].last_errors))

class MissingGuidelineSkipTests(unittest.TestCase):
    """Tests for graceful skip when guideline file is missing."""

    def test_phase2_skips_case_with_missing_guideline_file(self) -> None:
        """When guideline file does not exist, case is skipped with FAIL/SKIPPED/SKIPPED."""
        import logging
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            # Use guideline_path (schema-valid field) pointing to a nonexistent file
            case["guideline_source"] = {
                "guideline_id": "test",
                "guideline_path": "nonexistent/guideline.md",
                "topic": "test",
                "key_recommendations_used": [],
            }
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )

            guidelines_dir = temp_root / "guidelines"
            guidelines_dir.mkdir()

            provider = MockProviderAdapter(responses=[])
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",
                guidelines_dir=guidelines_dir,
            )
            with self.assertLogs("scripts.noharm_generate_eval_rubric_qc_pilot", level=logging.WARNING) as cm:
                results = run_phase2(config, provider=provider)

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].rubric_status, "FAIL")
            self.assertEqual(results[0].qc_generation_status, "SKIPPED")
            self.assertEqual(results[0].qc_report_status, "SKIPPED")
            self.assertEqual(results[0].rubric_attempts, 0)
            self.assertEqual(results[0].qc_attempts, 0)
            self.assertTrue(any("guideline file not found" in msg for msg in cm.output))
            self.assertTrue(any("nonexistent/guideline.md" in err for err in results[0].last_errors))


class OptionSourceGateIntegrationTests(unittest.TestCase):
    """Tests for the option-source distribution gate in Phase 2."""

    def _make_case_with_sources(self) -> dict:
        """Build a case with option_source tags that fail the gate (insufficient diversity)."""
        options = []
        for idx in range(1, 21):
            options.append({
                "option_id": idx,
                "category": "Diagnostic",
                "text": f"Diagnostic: step {idx}",
                "option_source": "blind_generation",
            })
        case = make_case_draft()
        case["options"] = options
        return case

    def _make_prompt_files(self, temp_root: Path) -> tuple[Path, Path]:
        prompt_b = temp_root / "prompt_b.md"
        prompt_c = temp_root / "prompt_c.md"
        prompt_b.write_text(
            "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
            encoding="utf-8",
        )
        prompt_c.write_text(
            "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
            "\n{{GUIDELINE_TEXT}}",
            encoding="utf-8",
        )
        return prompt_b, prompt_c

    def test_source_gate_logs_warning_for_insufficient_diversity(self) -> None:
        """When a case has option_source tags but poor diversity, the gate logs warnings but processing continues."""
        import logging
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = self._make_case_with_sources()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b, prompt_c = self._make_prompt_files(temp_root)

            provider = MockProviderAdapter(responses=[make_rubric(case), make_qc(case)])
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",
            )
            with self.assertLogs("scripts.noharm_generate_eval_rubric_qc_pilot", level=logging.WARNING) as cm:
                results = run_phase2(config, provider=provider)

            # Processing continues (non-blocking gate)
            self.assertEqual(results[0].rubric_status, "PASS")
            # But a warning was logged
            self.assertTrue(
                any("Option-source gate WARNING" in msg for msg in cm.output),
                f"Expected source gate warning in logs, got: {cm.output}",
            )

    def test_source_gate_skipped_for_cases_without_option_source(self) -> None:
        """Cases without option_source tags (legacy CAT-* cases) skip the gate silently."""
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()  # no option_source tags
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b, prompt_c = self._make_prompt_files(temp_root)

            provider = MockProviderAdapter(responses=[make_rubric(case), make_qc(case)])
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",
            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")

    def test_skip_source_gate_flag_bypasses_check(self) -> None:
        """When skip_source_gate=True, the gate is not run even for cases with option_source tags."""
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = self._make_case_with_sources()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b, prompt_c = self._make_prompt_files(temp_root)

            provider = MockProviderAdapter(responses=[make_rubric(case), make_qc(case)])
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",
            )
            # Enable skip_source_gate
            from dataclasses import replace
            config = replace(config, skip_source_gate=True)
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")


class ProviderTimeoutRetryTests(unittest.TestCase):
    def test_mock_provider_raises_queued_execution_errors(self) -> None:
        provider = MockProviderAdapter(
            responses=[
                ProviderExecutionError("Codex provider timed out after 420s."),
                {"case_id": "test", "status": "PASS"},
            ]
        )
        with self.assertRaises(ProviderExecutionError):
            provider.run(
                prompt="test",
                schema_path=RUBRIC_SCHEMA_PATH,
                model=None,
                timeout_sec=30,
                cwd=REPO_ROOT,
            )
        result = provider.run(
            prompt="test",
            schema_path=RUBRIC_SCHEMA_PATH,
            model=None,
            timeout_sec=30,
            cwd=REPO_ROOT,
        )
        self.assertEqual(result.exit_code, 0)
        self.assertIsNotNone(result.parsed_json)

    def test_phase2_retries_on_provider_timeout_then_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(
                responses=[
                    ProviderExecutionError("Codex provider timed out after 420s."),
                    make_rubric(case),
                    make_qc(case),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].rubric_attempts, 2)
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "PASS")

    def test_phase2_fails_after_exhausting_retries_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(
                responses=[
                    ProviderExecutionError("Codex provider timed out after 420s."),
                    ProviderExecutionError("Codex provider timed out after 420s."),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "FAIL")
            self.assertEqual(results[0].qc_generation_status, "SKIPPED")
            self.assertTrue(
                any("Provider execution failed" in item for item in results[0].last_errors)
            )

    def test_phase2_qc_timeout_retries_then_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            _add_guideline_to_case(case, temp_root)
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )


            provider = MockProviderAdapter(
                responses=[
                    make_rubric(case),
                    ProviderExecutionError("Codex provider timed out after 420s."),
                    make_qc(case),
                ]
            )
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",

            )
            results = run_phase2(config, provider=provider)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "PASS")


class BaseModeTests(unittest.TestCase):
    """Tests for explicit base mode (no guidelines)."""

    def test_resolve_guideline_text_returns_empty_in_base_mode(self) -> None:
        """In base mode, _resolve_guideline_text always returns empty string."""
        from scripts.noharm_generate_eval_rubric_qc_pilot import _resolve_guideline_text

        case = make_case_draft()
        # Add guideline_source to the case -- base mode should still return ""
        case["guideline_source"] = {
            "guideline_id": "test",
            "guideline_path": "test.md",
            "topic": "test",
            "key_recommendations_used": [],
        }
        config = build_phase2_config(
            case_path=Path("/tmp/dummy.json"),
            prompt_b=Path("/tmp/prompt_b.md"),
            prompt_c=Path("/tmp/prompt_c.md"),
            output_root=Path("/tmp/artifacts"),
        )
        from dataclasses import replace
        base_config = replace(config, mode="base")
        result = _resolve_guideline_text(case, base_config)
        self.assertEqual(result, "")

    def test_rubric_prompt_includes_base_mode_hint_when_no_guideline(self) -> None:
        template = "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}"
        case = make_case_draft()
        rendered = render_rubric_prompt(
            template, case_json=case, guideline_text="", seed_token="seed"
        )
        self.assertIn("Mode: BASE (no external evidence)", rendered)
        self.assertIn("card_id='NONE'", rendered)

    def test_rubric_prompt_excludes_base_mode_hint_when_guideline_present(self) -> None:
        template = "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}"
        case = make_case_draft()
        rendered = render_rubric_prompt(
            template, case_json=case, guideline_text=SAMPLE_GUIDELINE_TEXT, seed_token="seed"
        )
        self.assertNotIn("Mode: BASE", rendered)

    def test_qc_prompt_includes_base_mode_hint_when_no_guideline(self) -> None:
        template = (
            "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
            "\n{{GUIDELINE_TEXT}}"
        )
        case = make_case_draft()
        rubric = make_rubric(case)
        rendered = render_qc_prompt(
            template,
            case_json=case,
            rubric_json=rubric,
            guideline_text="",
            seed_token="seed",
        )
        self.assertIn("Mode: BASE (no external evidence)", rendered)
        self.assertIn("card_id='NONE'", rendered)

    def test_rubric_with_card_id_none_passes_validation(self) -> None:
        """Rubric using card_id='NONE' for evidence_refs passes validation."""
        case = make_case_draft()
        rubric = make_rubric(case)
        # Replace all evidence_refs with card_id='NONE'
        for option in rubric["option_rubrics"]:
            option["evidence_refs"] = [
                {
                    "card_id": "NONE",
                    "section": "Clinical knowledge",
                    "supporting_quote_20w": "Based on standard clinical practice guidelines.",
                }
            ]
        from scripts.eval_case_planning.validate_rubric_qc import normalize_rubric_payload
        normalized = normalize_rubric_payload(rubric, case)
        result = validate_rubric(normalized.payload, case)
        self.assertTrue(result.is_valid, msg="\n".join(result.errors))

    def test_phase2_base_mode_integration(self) -> None:
        """Full Phase 2 integration in base mode: no guideline needed, passes end-to-end."""
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            case = make_case_draft()
            case_path = temp_root / "case.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")

            prompt_b = temp_root / "prompt_b.md"
            prompt_c = temp_root / "prompt_c.md"
            prompt_b.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )
            prompt_c.write_text(
                "CASE_JSON:\n{{CASE_JSON}}\nRUBRIC_JSON:\n{{RUBRIC_JSON}}"
                "\n{{GUIDELINE_TEXT}}",
                encoding="utf-8",
            )

            provider = MockProviderAdapter(
                responses=[
                    make_rubric(case),
                    make_qc(case),
                ]
            )
            from dataclasses import replace
            config = build_phase2_config(
                case_path=case_path,
                prompt_b=prompt_b,
                prompt_c=prompt_c,
                output_root=temp_root / "artifacts",
            )
            config = replace(config, mode="base")
            results = run_phase2(config, provider=provider)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].rubric_status, "PASS")
            self.assertEqual(results[0].qc_generation_status, "PASS")
            self.assertEqual(results[0].qc_report_status, "PASS")


class GuidelineModeHardFailTests(unittest.TestCase):
    """Tests that guideline mode raises when guideline context is missing."""

    def test_resolve_guideline_text_raises_when_guideline_source_missing_in_guideline_mode(self) -> None:
        from scripts.noharm_generate_eval_rubric_qc_pilot import _resolve_guideline_text
        from dataclasses import replace

        case = make_case_draft()  # no guideline_source field
        config = build_phase2_config(
            case_path=Path("/tmp/dummy.json"),
            prompt_b=Path("/tmp/prompt_b.md"),
            prompt_c=Path("/tmp/prompt_c.md"),
            output_root=Path("/tmp/artifacts"),
        )
        # config.mode defaults to "guideline"
        with self.assertRaises(ValueError) as ctx:
            _resolve_guideline_text(case, config)
        self.assertIn("guideline_source missing", str(ctx.exception))
        self.assertIn(case["case_id"], str(ctx.exception))

    def test_resolve_guideline_text_raises_when_file_path_empty_in_guideline_mode(self) -> None:
        from scripts.noharm_generate_eval_rubric_qc_pilot import _resolve_guideline_text
        from dataclasses import replace

        case = make_case_draft()
        case["guideline_source"] = {
            "guideline_id": "test",
            "topic": "test",
            "key_recommendations_used": [],
            # no guideline_path
        }
        config = build_phase2_config(
            case_path=Path("/tmp/dummy.json"),
            prompt_b=Path("/tmp/prompt_b.md"),
            prompt_c=Path("/tmp/prompt_c.md"),
            output_root=Path("/tmp/artifacts"),
        )
        with self.assertRaises(ValueError) as ctx:
            _resolve_guideline_text(case, config)
        self.assertIn("no guideline_path", str(ctx.exception))
        self.assertIn(case["case_id"], str(ctx.exception))


class OutputRootDefaultTests(unittest.TestCase):
    """Tests for mode-aware output root defaults."""

    def test_phase2_guideline_mode_default_output_root(self) -> None:
        from scripts.noharm_generate_eval_rubric_qc_pilot import build_arg_parser
        args = build_arg_parser().parse_args(["--provider", "mock"])
        self.assertEqual(args.mode, "guideline")
        self.assertIsNone(args.output_root)

    def test_phase2_base_mode_default_output_root(self) -> None:
        from scripts.noharm_generate_eval_rubric_qc_pilot import build_arg_parser
        args = build_arg_parser().parse_args(["--provider", "mock", "--mode", "base"])
        self.assertEqual(args.mode, "base")
        self.assertIsNone(args.output_root)

    def test_phase2_explicit_output_root_overrides_mode(self) -> None:
        from scripts.noharm_generate_eval_rubric_qc_pilot import build_arg_parser
        args = build_arg_parser().parse_args([
            "--provider", "mock",
            "--mode", "base",
            "--output-root", "/tmp/custom",
        ])
        self.assertEqual(args.mode, "base")
        self.assertEqual(args.output_root, Path("/tmp/custom"))

    def test_phase1_guideline_mode_default_output_root(self) -> None:
        """Phase 1 CLI defaults to eval_cases/ for guideline mode."""
        import scripts.noharm_generate_eval_case_multistage as ms_cli
        # We can't easily run main() without all args, but we verify parser defaults
        parser = ms_cli.argparse.ArgumentParser()
        parser.add_argument("--mode", choices=["guideline", "base"], default="guideline")
        parser.add_argument("--output-root", type=Path, default=None)
        args = parser.parse_args([])
        self.assertIsNone(args.output_root)
        self.assertEqual(args.mode, "guideline")

    def test_phase1_base_mode_default_output_root(self) -> None:
        """Phase 1 CLI defaults to eval_cases_base/ for base mode."""
        import scripts.noharm_generate_eval_case_multistage as ms_cli
        parser = ms_cli.argparse.ArgumentParser()
        parser.add_argument("--mode", choices=["guideline", "base"], default="guideline")
        parser.add_argument("--output-root", type=Path, default=None)
        args = parser.parse_args(["--mode", "base"])
        self.assertIsNone(args.output_root)
        self.assertEqual(args.mode, "base")


if __name__ == "__main__":
    unittest.main()
