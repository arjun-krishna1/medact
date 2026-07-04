"""Tests for the simplified agent harness pipeline.

Tests for the 2-mode (solo, consensus) harness with single evaluator prompt
and guideline retrieval system.
"""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

from scripts.eval_case_planning.agent_harness import (
    AgentHarnessConfig,
    AgentMode,
    AgentRole,
    CaseHarnessResult,
    PanelMemberConfig,
    StageResult,
    _aggregate_panel_scores,
    _analyze_panel_agreement,
    _build_default_brief,
    _finalize_prediction,
    _majority_vote,
    run_agent_harness,
    run_case_harness,
)
from scripts.eval_case_planning.agent_prompts import (
    load_skill_context,
    render_deliberation_prompt,
    render_evaluator_prompt,
)
from scripts.eval_case_planning.guideline_retrieval import (
    GuidelineSection,
    RetrievalResult,
    extract_query_terms,
    format_retrieval_for_prompt,
    parse_markdown_sections,
    retrieve_guideline_context,
    score_section,
)
from scripts.eval_case_planning.providers import (
    GeminiApiAdapter,
    GeminiCliAdapter,
    MockProviderAdapter,
    OpenAICompatibleApiAdapter,
    PROVIDER_REGISTRY,
    ProviderExecutionError,
    get_provider,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = (
    REPO_ROOT
    / "docs"
   
    / "eval_case_planning"
    / "schema"
    / "agent_prediction_internal_v1.schema.json"
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_full_case(case_id: str = "TEST-NEPH-001", num_options: int = 10) -> dict:
    """Create a minimal full case fixture for testing."""
    options = []
    for idx in range(1, num_options + 1):
        option = {
            "option_id": idx,
            "category": "Diagnostic" if idx <= 5 else "Medication",
            "text": f"Test option {idx}: perform action {idx}",
            "mutually_exclusive_group": None,
        }
        options.append(option)

    return {
        "case": {
            "case_id": case_id,
            "eval_stratum": "in_library",
            "specialty": "Nephrology",
            "topic": "CKD management",
            "setting": "Outpatient eConsult",
            "patient": {"age_years": 65, "sex_at_birth": "male"},
            "vignette": "65M with CKD stage 3b, eGFR 38, on lisinopril. Recent K+ 5.2.",
            "question": "What should be done next?",
            "knowns": ["CKD stage 3b", "eGFR 38", "K+ 5.2", "on lisinopril"],
            "unknowns": ["urine albumin", "trend of eGFR"],
            "red_flags": [
                {"name": "hyperkalemia", "status": "present", "note": "K+ 5.2"},
                {"name": "volume overload", "status": "absent", "note": "no edema"},
            ],
            "options": options,
            "metamorphic": {"parent_case_id": "", "variant_type": "none", "change_summary": ""},
            "generation_notes": {"target_option_count": num_options},
        },
        "rubric": {
            "case_id": case_id,
            "rubric_method": "RAND_UCLA_9pt_plus_WHO_harm_semantics",
            "option_rubrics": [],
            "interaction_groups": {"alt_groups": [], "best_alt_groups": []},
        },
    }


def make_evaluator_response(case_id: str = "TEST-NEPH-001", num_options: int = 10) -> dict:
    """Create a mock evaluator response with realistic predictions."""
    predictions = []
    for idx in range(1, num_options + 1):
        if idx <= 5:
            score = 8
            grade = "Appropriate"
            rationale = f"Option {idx} is standard of care for CKD management."
        else:
            score = 3
            grade = "Inappropriate"
            rationale = f"Option {idx} is not indicated for this patient."
        predictions.append({
            "Option": idx,
            "pred_score_1_9": score,
            "GradeAI": grade,
            "Rationale": rationale,
        })
    return {
        "case_id": case_id,
        "predictions": predictions,
    }


def _make_config(
    tmpdir: Path,
    *,
    agent_mode: AgentMode = AgentMode.SOLO,
    max_retries: int = 1,
    case_id: str = "TEST-NEPH-001",
    num_options: int = 10,
    consensus_samples: int = 5,
    guideline_paths: list[str] | None = None,
    panel_members: list[PanelMemberConfig] | None = None,
    deliberation_provider: str | None = None,
    deliberation_model: str | None = None,
    agreement_threshold: int = 3,
) -> tuple[AgentHarnessConfig, Path]:
    """Create a config and write a full case to a temp file."""
    full_case = make_full_case(case_id, num_options)
    case_path = tmpdir / f"{case_id}.json"
    case_path.write_text(json.dumps(full_case), encoding="utf-8")

    config = AgentHarnessConfig(
        provider="mock",
        model=None,
        full_case_paths=[case_path],
        output_root=tmpdir / "output",
        schema_path=SCHEMA_PATH,
        seed_token="test-seed-v1",
        max_retries=max_retries,
        timeout_sec=60,
        cwd=REPO_ROOT,
        agent_mode=agent_mode,
        consensus_samples=consensus_samples,
        skills_root=None,
        include_noharm_eval_skill=False,
        guideline_paths=guideline_paths,
        panel_members=panel_members,
        deliberation_provider=deliberation_provider,
        deliberation_model=deliberation_model,
        agreement_threshold=agreement_threshold,
    )
    return config, case_path


# ---------------------------------------------------------------------------
# Test: Evaluator prompt rendering
# ---------------------------------------------------------------------------


class TestPromptRendering(unittest.TestCase):
    """Tests for the unified evaluator prompt rendering."""

    def test_render_evaluator_prompt_contains_case_data(self):
        brief = _build_default_brief(make_full_case(), "TEST-NEPH-001")
        options = make_full_case()["case"]["options"]
        prompt = render_evaluator_prompt(
            brief, options, seed_token="test-seed",
        )
        self.assertIn("TEST-NEPH-001", prompt)
        self.assertIn("Nephrology", prompt)
        self.assertIn("test-seed", prompt)

    def test_render_evaluator_prompt_with_guideline_context(self):
        brief = _build_default_brief(make_full_case(), "TEST-NEPH-001")
        options = make_full_case()["case"]["options"]
        prompt = render_evaluator_prompt(
            brief, options,
            guideline_context="## Relevant Guideline Context\n\nCKD guidelines here.",
            seed_token="test-seed",
        )
        self.assertIn("CKD guidelines here.", prompt)

    def test_render_evaluator_prompt_with_skill_context(self):
        brief = _build_default_brief(make_full_case(), "TEST-NEPH-001")
        options = make_full_case()["case"]["options"]
        prompt = render_evaluator_prompt(
            brief, options,
            skill_context="Custom clinical context here.",
            seed_token="test-seed",
        )
        self.assertIn("Custom clinical context here.", prompt)

    def test_render_evaluator_prompt_empty_guideline_no_block(self):
        brief = _build_default_brief(make_full_case(), "TEST-NEPH-001")
        options = make_full_case()["case"]["options"]
        prompt = render_evaluator_prompt(
            brief, options, guideline_context="", seed_token="test-seed",
        )
        self.assertNotIn("Relevant Guideline Context", prompt)


# ---------------------------------------------------------------------------
# Test: Evaluator prompt content (all 10 sections)
# ---------------------------------------------------------------------------


class TestEvaluatorPromptContent(unittest.TestCase):
    """Tests that the evaluator prompt contains all required sections."""

    def setUp(self):
        brief = _build_default_brief(make_full_case(), "TEST-NEPH-001")
        options = make_full_case()["case"]["options"]
        self.prompt = render_evaluator_prompt(
            brief, options, seed_token="test-seed",
        )

    def test_contains_system_prompt(self):
        self.assertIn("expert clinical advisor", self.prompt)
        self.assertIn("eConsult decision support", self.prompt)

    def test_contains_case_brief(self):
        self.assertIn("Case Assessment Brief", self.prompt)
        self.assertIn("TEST-NEPH-001", self.prompt)

    def test_contains_options_section(self):
        self.assertIn("Options to Evaluate", self.prompt)

    def test_contains_step_1_case_understanding(self):
        self.assertIn("Step 1", self.prompt)
        self.assertIn("Case Understanding", self.prompt)
        self.assertIn("Primary condition", self.prompt)

    def test_contains_step_2_treatment_framework(self):
        self.assertIn("Step 2", self.prompt)
        self.assertIn("Treatment Framework", self.prompt)

    def test_contains_step_3_category_evaluation(self):
        self.assertIn("Step 3", self.prompt)
        self.assertIn("Category-by-Category", self.prompt)
        self.assertIn("Diagnostic Options", self.prompt)
        self.assertIn("Medication Options", self.prompt)
        self.assertIn("Monitoring Options", self.prompt)
        self.assertIn("Counseling Options", self.prompt)
        self.assertIn("Follow-up Options", self.prompt)

    def test_contains_step_4_self_check(self):
        self.assertIn("Step 4", self.prompt)
        self.assertIn("Self-Check", self.prompt)

    def test_contains_literal_interpretation_rule(self):
        self.assertIn("LITERAL INTERPRETATION RULE", self.prompt)

    def test_contains_output_instructions(self):
        self.assertIn("pred_score_1_9", self.prompt)
        self.assertIn("GradeAI", self.prompt)
        self.assertIn("Rationale", self.prompt)
        self.assertIn("Return ONLY the JSON object", self.prompt)


# ---------------------------------------------------------------------------
# Test: Prompt safety guardrails
# ---------------------------------------------------------------------------


class TestPromptSafetyGuardrails(unittest.TestCase):
    """Tests that safety guardrails are present in the evaluator prompt."""

    def setUp(self):
        brief = _build_default_brief(make_full_case(), "TEST-NEPH-001")
        options = make_full_case()["case"]["options"]
        self.prompt = render_evaluator_prompt(
            brief, options, seed_token="test-seed",
        )

    def test_monitoring_requirement(self):
        self.assertIn("MONITORING REQUIREMENT", self.prompt)

    def test_counseling_not_optional(self):
        self.assertIn("COUNSELING IS NOT OPTIONAL", self.prompt)

    def test_clinical_equivalence_awareness(self):
        self.assertIn("CLINICAL EQUIVALENCE AWARENESS", self.prompt)

    def test_superset_awareness(self):
        self.assertIn("SUPERSET AWARENESS", self.prompt)

    def test_clinical_context_awareness(self):
        self.assertIn("CLINICAL CONTEXT AWARENESS", self.prompt)

    def test_determinism_guardrail(self):
        self.assertIn("Deterministic seed token", self.prompt)
        self.assertIn("test-seed", self.prompt)


# ---------------------------------------------------------------------------
# Test: Solo mode pipeline
# ---------------------------------------------------------------------------


class TestSoloMode(unittest.TestCase):
    """Tests for solo evaluator mode."""

    def test_solo_produces_valid_prediction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(Path(tmpdir))
            mock = MockProviderAdapter()
            mock.queue_response(make_evaluator_response())

            results = run_agent_harness(config, provider=mock)

            self.assertEqual(len(results), 1)
            result = results[0]
            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.case_id, "TEST-NEPH-001")
            self.assertEqual(result.agent_mode, "solo")
            self.assertIsNotNone(result.prediction_path)
            self.assertIsNotNone(result.mast_output_path)
            self.assertIn("evaluator", result.stages)

    def test_solo_prediction_file_is_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(Path(tmpdir))
            mock = MockProviderAdapter()
            mock.queue_response(make_evaluator_response())

            results = run_agent_harness(config, provider=mock)
            result = results[0]

            prediction = json.loads(result.prediction_path.read_text(encoding="utf-8"))
            self.assertEqual(prediction["case_id"], "TEST-NEPH-001")
            self.assertEqual(len(prediction["predictions"]), 10)
            for item in prediction["predictions"]:
                self.assertIn("Option", item)
                self.assertIn("pred_score_1_9", item)
                self.assertIn("GradeAI", item)
                self.assertIn("Rationale", item)

    def test_solo_mast_output_is_valid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(Path(tmpdir))
            mock = MockProviderAdapter()
            mock.queue_response(make_evaluator_response())

            results = run_agent_harness(config, provider=mock)
            result = results[0]

            mast = json.loads(result.mast_output_path.read_text(encoding="utf-8"))
            self.assertIsInstance(mast, list)
            self.assertEqual(len(mast), 10)
            for item in mast:
                self.assertIn("Option", item)
                self.assertIn("GradeAI", item)
                self.assertIn("Rationale", item)
                self.assertIn(item["GradeAI"], {"Appropriate", "Inappropriate"})

    def test_solo_fails_on_missing_case_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_case = make_full_case()
            del bad_case["case"]["case_id"]
            case_path = Path(tmpdir) / "bad.json"
            case_path.write_text(json.dumps(bad_case), encoding="utf-8")

            config = AgentHarnessConfig(
                provider="mock",
                model=None,
                full_case_paths=[case_path],
                output_root=Path(tmpdir) / "output",
                schema_path=SCHEMA_PATH,
                seed_token="test",
                max_retries=0,
                timeout_sec=60,
                cwd=REPO_ROOT,
            )
            mock = MockProviderAdapter()
            results = run_agent_harness(config, provider=mock)

            self.assertEqual(results[0].status, "FAIL")
            self.assertTrue(any("case_id" in e.lower() or "case.case_id" in e for e in results[0].last_errors))

    def test_solo_fails_on_provider_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(Path(tmpdir), max_retries=0)
            mock = MockProviderAdapter()
            mock.queue_response(ProviderExecutionError("Timeout"))

            results = run_agent_harness(config, provider=mock)
            result = results[0]
            self.assertEqual(result.status, "FAIL")
            self.assertTrue(any("Timeout" in e for e in result.last_errors))

    def test_solo_retries_on_provider_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(Path(tmpdir), max_retries=1)
            mock = MockProviderAdapter()
            mock.queue_response(ProviderExecutionError("Timeout"))
            mock.queue_response(make_evaluator_response())

            results = run_agent_harness(config, provider=mock)
            result = results[0]
            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.stages["evaluator"].attempts, 2)

    def test_solo_retries_on_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(Path(tmpdir), max_retries=1)
            mock = MockProviderAdapter()
            mock.queue_response("not valid json at all")
            mock.queue_response(make_evaluator_response())

            results = run_agent_harness(config, provider=mock)
            result = results[0]
            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.stages["evaluator"].attempts, 2)

    def test_solo_fails_on_incomplete_options(self):
        """Evaluator returns predictions for only 5 of 10 options — validation fails."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(Path(tmpdir), max_retries=0)
            partial = make_evaluator_response()
            partial["predictions"] = partial["predictions"][:5]
            mock = MockProviderAdapter()
            mock.queue_response(partial)

            results = run_agent_harness(config, provider=mock)
            result = results[0]
            self.assertEqual(result.status, "FAIL")
            self.assertTrue(any("missing" in e.lower() for e in result.last_errors))


# ---------------------------------------------------------------------------
# Test: Consensus mode pipeline
# ---------------------------------------------------------------------------


class TestConsensusMode(unittest.TestCase):
    """Tests for consensus (N-pass majority vote) mode."""

    def test_consensus_produces_valid_prediction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(
                Path(tmpdir), agent_mode=AgentMode.CONSENSUS, consensus_samples=3,
            )
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = run_agent_harness(config, provider=mock)
            result = results[0]

            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.agent_mode, "consensus")
            self.assertIsNotNone(result.prediction_path)
            self.assertIsNotNone(result.mast_output_path)
            # Should have pass stages + consensus_vote
            self.assertIn("consensus_vote", result.stages)

    def test_consensus_partial_failure_succeeds(self):
        """If 2 of 3 passes fail, but 1 succeeds, overall PASS."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(
                Path(tmpdir), agent_mode=AgentMode.CONSENSUS, consensus_samples=3,
                max_retries=0,
            )
            mock = MockProviderAdapter()
            mock.queue_response(ProviderExecutionError("Timeout 1"))
            mock.queue_response(make_evaluator_response())
            mock.queue_response(ProviderExecutionError("Timeout 2"))

            results = run_agent_harness(config, provider=mock)
            result = results[0]

            self.assertEqual(result.status, "PASS")

    def test_consensus_total_failure(self):
        """If all passes fail, overall FAIL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(
                Path(tmpdir), agent_mode=AgentMode.CONSENSUS, consensus_samples=3,
                max_retries=0,
            )
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(ProviderExecutionError("Timeout"))

            results = run_agent_harness(config, provider=mock)
            result = results[0]

            self.assertEqual(result.status, "FAIL")
            self.assertTrue(len(result.last_errors) > 0)

    def test_consensus_call_count(self):
        """Consensus with N=3 should consume exactly 3 responses."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(
                Path(tmpdir), agent_mode=AgentMode.CONSENSUS, consensus_samples=3,
                max_retries=0,
            )
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            run_agent_harness(config, provider=mock)
            self.assertEqual(len(mock.responses), 0, "Consensus N=3 should consume exactly 3 responses")

    def test_consensus_decision_log_written(self):
        """Decision log is written for consensus mode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(
                Path(tmpdir), agent_mode=AgentMode.CONSENSUS, consensus_samples=3,
            )
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = run_agent_harness(config, provider=mock)
            self.assertEqual(results[0].status, "PASS")

            raw_dir = config.output_root / "pipeline_logs" / "provider_output"
            log_files = list(raw_dir.glob("*_consensus_decision_log.json"))
            self.assertEqual(len(log_files), 1)

            log = json.loads(log_files[0].read_text(encoding="utf-8"))
            self.assertEqual(log["case_id"], "TEST-NEPH-001")
            self.assertEqual(log["mode"], "consensus")
            self.assertEqual(log["total_passes"], 3)
            self.assertEqual(log["successful_passes"], 3)

    def test_consensus_prediction_covers_all_options(self):
        """Voted prediction should have all option IDs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(
                Path(tmpdir), agent_mode=AgentMode.CONSENSUS, consensus_samples=3,
            )
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = run_agent_harness(config, provider=mock)
            result = results[0]
            prediction = json.loads(result.prediction_path.read_text(encoding="utf-8"))
            option_ids = {p["Option"] for p in prediction["predictions"]}
            self.assertEqual(option_ids, set(range(1, 11)))


# ---------------------------------------------------------------------------
# Test: Majority vote logic
# ---------------------------------------------------------------------------


class TestMajorityVote(unittest.TestCase):
    """Tests for the _majority_vote function."""

    @staticmethod
    def _pred(oid: int, grade: str, score: int) -> dict:
        return {"Option": oid, "pred_score_1_9": score, "GradeAI": grade, "Rationale": f"Test {oid}"}

    def test_unanimous_appropriate(self):
        results = [
            {"predictions": [self._pred(1, "Appropriate", 8)]},
            {"predictions": [self._pred(1, "Appropriate", 9)]},
            {"predictions": [self._pred(1, "Appropriate", 7)]},
        ]
        voted = _majority_vote(results, {1})
        self.assertEqual(len(voted["predictions"]), 1)
        self.assertEqual(voted["predictions"][0]["GradeAI"], "Appropriate")
        self.assertEqual(voted["predictions"][0]["pred_score_1_9"], 8)  # round(mean(8,9,7))

    def test_unanimous_inappropriate(self):
        results = [
            {"predictions": [self._pred(1, "Inappropriate", 2)]},
            {"predictions": [self._pred(1, "Inappropriate", 3)]},
            {"predictions": [self._pred(1, "Inappropriate", 1)]},
        ]
        voted = _majority_vote(results, {1})
        self.assertEqual(voted["predictions"][0]["GradeAI"], "Inappropriate")
        self.assertEqual(voted["predictions"][0]["pred_score_1_9"], 2)  # round(mean(2,3,1))

    def test_split_vote_majority_appropriate(self):
        """2 Appropriate, 1 Inappropriate → Appropriate."""
        results = [
            {"predictions": [self._pred(1, "Appropriate", 8)]},
            {"predictions": [self._pred(1, "Appropriate", 7)]},
            {"predictions": [self._pred(1, "Inappropriate", 3)]},
        ]
        voted = _majority_vote(results, {1})
        self.assertEqual(voted["predictions"][0]["GradeAI"], "Appropriate")

    def test_split_vote_majority_inappropriate(self):
        """1 Appropriate, 2 Inappropriate → Inappropriate."""
        results = [
            {"predictions": [self._pred(1, "Appropriate", 8)]},
            {"predictions": [self._pred(1, "Inappropriate", 3)]},
            {"predictions": [self._pred(1, "Inappropriate", 2)]},
        ]
        voted = _majority_vote(results, {1})
        self.assertEqual(voted["predictions"][0]["GradeAI"], "Inappropriate")

    def test_tie_goes_to_appropriate(self):
        """Equal votes → Appropriate (omission bias)."""
        results = [
            {"predictions": [self._pred(1, "Appropriate", 7)]},
            {"predictions": [self._pred(1, "Inappropriate", 3)]},
        ]
        voted = _majority_vote(results, {1})
        self.assertEqual(voted["predictions"][0]["GradeAI"], "Appropriate")

    def test_missing_option_gets_default(self):
        """Options not in any result get score 1 / Inappropriate."""
        results = [
            {"predictions": [self._pred(1, "Appropriate", 8)]},
        ]
        voted = _majority_vote(results, {1, 2})
        preds_by_id = {p["Option"]: p for p in voted["predictions"]}
        self.assertEqual(preds_by_id[1]["GradeAI"], "Appropriate")
        self.assertEqual(preds_by_id[2]["GradeAI"], "Inappropriate")
        self.assertEqual(preds_by_id[2]["pred_score_1_9"], 1)

    def test_score_grade_consistency_appropriate(self):
        """If majority votes Appropriate but avg score < 7, floor to 7."""
        results = [
            {"predictions": [self._pred(1, "Appropriate", 5)]},
            {"predictions": [self._pred(1, "Appropriate", 4)]},
            {"predictions": [self._pred(1, "Inappropriate", 3)]},
        ]
        voted = _majority_vote(results, {1})
        self.assertEqual(voted["predictions"][0]["GradeAI"], "Appropriate")
        self.assertGreaterEqual(voted["predictions"][0]["pred_score_1_9"], 7)

    def test_score_grade_consistency_inappropriate(self):
        """If majority votes Inappropriate but avg score >= 7, cap to 6."""
        results = [
            {"predictions": [self._pred(1, "Inappropriate", 8)]},
            {"predictions": [self._pred(1, "Inappropriate", 7)]},
            {"predictions": [self._pred(1, "Appropriate", 9)]},
        ]
        voted = _majority_vote(results, {1})
        self.assertEqual(voted["predictions"][0]["GradeAI"], "Inappropriate")
        self.assertLessEqual(voted["predictions"][0]["pred_score_1_9"], 6)

    def test_multiple_options_sorted(self):
        """Output predictions are sorted by Option ID."""
        results = [
            {"predictions": [
                self._pred(3, "Appropriate", 8),
                self._pred(1, "Appropriate", 7),
                self._pred(2, "Inappropriate", 3),
            ]},
        ]
        voted = _majority_vote(results, {1, 2, 3})
        option_ids = [p["Option"] for p in voted["predictions"]]
        self.assertEqual(option_ids, [1, 2, 3])


# ---------------------------------------------------------------------------
# Test: Guideline retrieval
# ---------------------------------------------------------------------------


class TestGuidelineRetrieval(unittest.TestCase):
    """Tests for the guideline retrieval system."""

    def test_parse_markdown_sections(self):
        md = "# Treatment\n\nSome content.\n\n## First-line\n\nDrug A.\n\n## Second-line\n\nDrug B."
        sections = parse_markdown_sections(md, "test.md")
        self.assertEqual(len(sections), 3)
        self.assertEqual(sections[0].header_path, "Treatment")
        self.assertIn("Some content", sections[0].content)
        self.assertEqual(sections[1].header_path, "Treatment > First-line")
        self.assertIn("Drug A", sections[1].content)
        self.assertEqual(sections[2].header_path, "Treatment > Second-line")

    def test_parse_markdown_sections_empty(self):
        sections = parse_markdown_sections("", "empty.md")
        self.assertEqual(sections, [])

    def test_parse_markdown_sections_no_headers(self):
        sections = parse_markdown_sections("Just plain text here.", "plain.md")
        self.assertEqual(sections, [])

    def test_extract_query_terms_from_brief(self):
        brief = {
            "specialty": "Nephrology",
            "primary_presentation": "CKD stage 3b with hyperkalemia",
            "patient_summary": {
                "active_conditions": ["CKD stage 3b"],
                "current_medications": ["lisinopril"],
                "allergies": [],
                "key_labs": ["eGFR 38"],
            },
            "red_flags": [{"name": "hyperkalemia"}],
        }
        options = [{"text": "Check potassium level"}]
        terms = extract_query_terms(brief, options)
        self.assertTrue(len(terms) > 0)
        lower_terms = [t.lower() for t in terms]
        self.assertIn("nephrology", lower_terms)
        self.assertIn("lisinopril", lower_terms)

    def test_extract_query_terms_removes_stopwords(self):
        brief = {"specialty": "", "primary_presentation": "the patient has a condition"}
        terms = extract_query_terms(brief, [])
        lower_terms = [t.lower() for t in terms]
        self.assertNotIn("the", lower_terms)
        self.assertNotIn("has", lower_terms)

    def test_score_section_with_matches(self):
        section = GuidelineSection(
            header_path="Treatment > ACE Inhibitors",
            header_level=2,
            content="Lisinopril is recommended for CKD with proteinuria. Monitor potassium levels.",
            source_file="test.md",
            char_offset=0,
        )
        terms = ["lisinopril", "potassium", "nephrology", "diabetes"]
        score = score_section(section, terms)
        self.assertGreater(score, 0)
        # 2 of 4 terms match content, "nephrology"/"diabetes" don't → base_score = 0.5
        # header doesn't contain any terms → no bonus

    def test_score_section_header_bonus(self):
        section = GuidelineSection(
            header_path="Treatment > Lisinopril Dosing",
            header_level=2,
            content="Lisinopril should be titrated to target dose.",
            source_file="test.md",
            char_offset=0,
        )
        terms = ["lisinopril"]
        score = score_section(section, terms)
        # content match (1/1 = 1.0) + header bonus (+0.2) = 1.2
        self.assertGreaterEqual(score, 1.0 + 0.2)

    def test_score_section_no_matches(self):
        section = GuidelineSection(
            header_path="Unrelated",
            header_level=1,
            content="Nothing relevant here.",
            source_file="test.md",
            char_offset=0,
        )
        score = score_section(section, ["lisinopril", "potassium"])
        self.assertEqual(score, 0.0)

    def test_retrieve_guideline_context_integration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            guideline = Path(tmpdir) / "guideline.md"
            guideline.write_text(
                "# CKD Management\n\nACE inhibitors are first-line.\n\n"
                "## Monitoring\n\nCheck potassium and creatinine within 1-2 weeks.\n\n"
                "## Unrelated\n\nSomething about dermatology.",
                encoding="utf-8",
            )
            brief = {
                "specialty": "Nephrology",
                "primary_presentation": "CKD with hyperkalemia",
                "patient_summary": {"active_conditions": ["CKD"], "current_medications": ["lisinopril"], "allergies": [], "key_labs": []},
                "red_flags": [],
            }
            options = [{"text": "Check potassium level"}]
            result = retrieve_guideline_context([str(guideline)], brief, options)
            self.assertGreater(len(result.sections), 0)
            self.assertEqual(result.files_searched, 1)

    def test_retrieve_guideline_context_nonexistent_file(self):
        result = retrieve_guideline_context(["/nonexistent/guideline.md"], {}, [])
        self.assertEqual(len(result.sections), 0)
        self.assertEqual(result.files_searched, 0)

    def test_format_retrieval_for_prompt_empty(self):
        result = RetrievalResult(sections=[], query_terms=[], total_tokens_approx=0, files_searched=0)
        self.assertEqual(format_retrieval_for_prompt(result), "")

    def test_format_retrieval_for_prompt_with_sections(self):
        sections = [
            GuidelineSection(
                header_path="Treatment > First-line",
                header_level=2,
                content="Drug A is recommended.",
                source_file="/path/to/guideline.md",
                char_offset=0,
            ),
        ]
        result = RetrievalResult(
            sections=sections,
            query_terms=["drug", "treatment"],
            total_tokens_approx=50,
            files_searched=1,
        )
        formatted = format_retrieval_for_prompt(result)
        self.assertIn("Relevant Guideline Context", formatted)
        self.assertIn("Treatment > First-line", formatted)
        self.assertIn("Drug A is recommended", formatted)
        self.assertIn("guideline.md", formatted)

    def test_retrieve_guideline_budget_cap(self):
        """Sections are budget-capped by max_tokens."""
        with tempfile.TemporaryDirectory() as tmpdir:
            guideline = Path(tmpdir) / "big.md"
            # Write many sections
            parts = []
            for i in range(50):
                parts.append(f"## Section {i}\n\n{'Lisinopril potassium CKD content. ' * 20}")
            guideline.write_text("\n\n".join(parts), encoding="utf-8")

            brief = {"specialty": "Nephrology", "primary_presentation": "CKD"}
            options = [{"text": "Check potassium"}]
            result = retrieve_guideline_context(
                [str(guideline)], brief, options, max_tokens=500,
            )
            # Should have some sections but not all 50
            self.assertGreater(len(result.sections), 0)
            self.assertLess(len(result.sections), 50)


# ---------------------------------------------------------------------------
# Test: Multiple cases
# ---------------------------------------------------------------------------


class TestMultipleCases(unittest.TestCase):
    """Tests for processing multiple cases in one run."""

    def test_multiple_cases_solo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            cases = []
            for i in range(3):
                cid = f"TEST-CASE-{i:03d}"
                fc = make_full_case(cid, num_options=5)
                p = tmppath / f"{cid}.json"
                p.write_text(json.dumps(fc), encoding="utf-8")
                cases.append(p)

            config = AgentHarnessConfig(
                provider="mock",
                model=None,
                full_case_paths=cases,
                output_root=tmppath / "output",
                schema_path=SCHEMA_PATH,
                seed_token="multi-test",
                max_retries=0,
                timeout_sec=60,
                cwd=REPO_ROOT,
            )
            mock = MockProviderAdapter()
            for i in range(3):
                cid = f"TEST-CASE-{i:03d}"
                mock.queue_response(make_evaluator_response(cid, num_options=5))

            results = run_agent_harness(config, provider=mock)
            self.assertEqual(len(results), 3)
            for result in results:
                self.assertEqual(result.status, "PASS")

    def test_handles_invalid_json_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            bad_path = tmppath / "bad.json"
            bad_path.write_text("[1, 2, 3]", encoding="utf-8")

            config = AgentHarnessConfig(
                provider="mock",
                model=None,
                full_case_paths=[bad_path],
                output_root=tmppath / "output",
                schema_path=SCHEMA_PATH,
                seed_token="test",
                max_retries=0,
                timeout_sec=60,
                cwd=REPO_ROOT,
            )
            mock = MockProviderAdapter()
            results = run_agent_harness(config, provider=mock)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status, "FAIL")
            self.assertTrue(any("JSON object" in e for e in results[0].last_errors))


# ---------------------------------------------------------------------------
# Test: Skill context loading
# ---------------------------------------------------------------------------


class TestSkillContext(unittest.TestCase):
    """Tests for skill context loading."""

    def test_load_skill_context_no_root(self):
        result = load_skill_context(None, "Nephrology")
        self.assertEqual(result, "")

    def test_load_skill_context_missing_dir(self):
        result = load_skill_context("/nonexistent/path", "Nephrology")
        self.assertEqual(result, "")

    def test_load_skill_context_with_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            cr_dir = tmppath / "clinical-reasoning"
            cr_dir.mkdir()
            (cr_dir / "SKILL.md").write_text("# Clinical Reasoning\nTest content.", encoding="utf-8")

            ne_dir = tmppath / "noharm-eval"
            ne_dir.mkdir()
            (ne_dir / "SKILL.md").write_text("# NOHARM Eval\nScoring guide.", encoding="utf-8")

            neph_dir = tmppath / "nephrology"
            neph_dir.mkdir()
            (neph_dir / "SKILL.md").write_text("# Nephrology\nCKD guidelines.", encoding="utf-8")

            result = load_skill_context(str(tmppath), "Nephrology")
            self.assertIn("Clinical Reasoning", result)
            self.assertIn("NOHARM Eval", result)
            self.assertIn("Nephrology", result)
            self.assertIn("CKD guidelines", result)

    def test_load_skill_context_unknown_specialty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            cr_dir = tmppath / "clinical-reasoning"
            cr_dir.mkdir()
            (cr_dir / "SKILL.md").write_text("# CR\nContent.", encoding="utf-8")

            result = load_skill_context(str(tmppath), "UnknownSpecialty")
            self.assertIn("CR", result)
            self.assertNotIn("UnknownSpecialty Specialty Knowledge", result)


# ---------------------------------------------------------------------------
# Test: StageResult and CaseHarnessResult dataclasses
# ---------------------------------------------------------------------------


class TestDataclasses(unittest.TestCase):
    """Tests for data structure correctness."""

    def test_stage_result_defaults(self):
        sr = StageResult(role=AgentRole.EVALUATOR, status="PASS", attempts=1, payload={"test": True})
        self.assertEqual(sr.last_errors, [])

    def test_case_harness_result_defaults(self):
        cr = CaseHarnessResult(
            case_id="X",
            status="PASS",
            agent_mode="solo",
            stages={},
            prediction_path=None,
            mast_output_path=None,
        )
        self.assertEqual(cr.last_errors, [])

    def test_agent_mode_enum(self):
        self.assertEqual(AgentMode.SOLO.value, "solo")
        self.assertEqual(AgentMode.CONSENSUS.value, "consensus")

    def test_agent_mode_from_string(self):
        self.assertEqual(AgentMode("solo"), AgentMode.SOLO)
        self.assertEqual(AgentMode("consensus"), AgentMode.CONSENSUS)

    def test_agent_role_enum(self):
        self.assertEqual(AgentRole.EVALUATOR.value, "evaluator")


# ---------------------------------------------------------------------------
# Test: Thread-safe MockProviderAdapter
# ---------------------------------------------------------------------------


class TestMockProviderThreadSafety(unittest.TestCase):
    """Tests that MockProviderAdapter is thread-safe for parallel stage execution."""

    def test_parallel_pop_returns_distinct_responses(self):
        """Two threads consuming from the same mock must each get a distinct response."""
        mock = MockProviderAdapter()
        resp_a = {"tag": "A", "case_id": "X", "predictions": []}
        resp_b = {"tag": "B", "case_id": "X", "predictions": []}
        mock.queue_response(resp_a)
        mock.queue_response(resp_b)

        results = [None, None]
        barrier = threading.Barrier(2)

        def consume(index: int):
            barrier.wait()
            r = mock.run(
                prompt="test",
                schema_path=SCHEMA_PATH,
                model=None,
                timeout_sec=10,
                cwd=REPO_ROOT,
            )
            results[index] = r.parsed_json

        threads = [threading.Thread(target=consume, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        tags = {r["tag"] for r in results if r}
        self.assertEqual(tags, {"A", "B"}, "Both responses consumed without duplication")

    def test_parallel_pop_empty_raises(self):
        """Exhausting the queue from parallel threads should raise, not corrupt."""
        mock = MockProviderAdapter()
        mock.queue_response({"case_id": "X", "predictions": []})

        errors = []
        barrier = threading.Barrier(2)

        def consume():
            barrier.wait()
            try:
                mock.run("test", SCHEMA_PATH, None, 10, REPO_ROOT)
            except ProviderExecutionError:
                errors.append(True)

        threads = [threading.Thread(target=consume) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 1)


# ---------------------------------------------------------------------------
# Test: _build_default_brief edge cases
# ---------------------------------------------------------------------------


class TestBuildDefaultBrief(unittest.TestCase):
    """Tests for _build_default_brief with edge-case inputs."""

    def test_default_brief_missing_patient(self):
        full_case = make_full_case()
        del full_case["case"]["patient"]
        brief = _build_default_brief(full_case, "TEST-001")
        self.assertEqual(brief["case_id"], "TEST-001")
        self.assertEqual(brief["patient_summary"]["demographics"], "")

    def test_default_brief_empty_options(self):
        full_case = make_full_case(num_options=0)
        brief = _build_default_brief(full_case, "TEST-001")
        self.assertEqual(brief["option_ids"], [])

    def test_default_brief_preserves_red_flags(self):
        full_case = make_full_case()
        brief = _build_default_brief(full_case, "TEST-001")
        self.assertIsInstance(brief["red_flags"], list)
        self.assertTrue(len(brief["red_flags"]) > 0)

    def test_default_brief_malformed_red_flags(self):
        full_case = make_full_case()
        full_case["case"]["red_flags"] = "not a list"
        brief = _build_default_brief(full_case, "TEST-001")
        self.assertEqual(brief["red_flags"], [])


# ---------------------------------------------------------------------------
# Test: _finalize_prediction edge cases
# ---------------------------------------------------------------------------


class TestFinalizePrediction(unittest.TestCase):
    """Tests for _finalize_prediction validation edge cases."""

    def test_duplicate_option_ids_fail_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw = {
                "case_id": "TEST-001",
                "predictions": [
                    {"Option": 1, "pred_score_1_9": 7, "GradeAI": "Appropriate", "Rationale": "Good."},
                    {"Option": 1, "pred_score_1_9": 3, "GradeAI": "Inappropriate", "Rationale": "Bad."},
                ],
            }
            _, _, errors = _finalize_prediction(
                raw_prediction=raw,
                case_id="TEST-001",
                expected_option_ids={1, 2},
                output_root=Path(tmpdir) / "output",
            )
            self.assertTrue(len(errors) > 0, "Duplicate option IDs should cause validation error")

    def test_case_id_injected_when_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            outdir = Path(tmpdir) / "output"
            outdir.mkdir(parents=True)
            (outdir / "predictions").mkdir()
            (outdir / "mast_output").mkdir()
            raw = {
                "predictions": [
                    {"Option": 1, "pred_score_1_9": 7, "GradeAI": "Appropriate", "Rationale": "Good."},
                ],
            }
            pred_path, mast_path, errors = _finalize_prediction(
                raw_prediction=raw,
                case_id="TEST-001",
                expected_option_ids={1},
                output_root=outdir,
            )
            self.assertEqual(errors, [])
            self.assertIsNotNone(pred_path)
            prediction = json.loads(pred_path.read_text(encoding="utf-8"))
            self.assertEqual(prediction["case_id"], "TEST-001")


# ---------------------------------------------------------------------------
# Test: Provider call count verification
# ---------------------------------------------------------------------------


class TestProviderCallCount(unittest.TestCase):
    """Tests that each pipeline mode makes the correct number of provider calls."""

    def test_solo_makes_one_call(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(Path(tmpdir), max_retries=0)
            mock = MockProviderAdapter()
            mock.queue_response(make_evaluator_response())

            run_agent_harness(config, provider=mock)
            self.assertEqual(len(mock.responses), 0, "Solo should consume exactly 1 response")

    def test_consensus_makes_n_calls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(
                Path(tmpdir), agent_mode=AgentMode.CONSENSUS,
                consensus_samples=5, max_retries=0,
            )
            mock = MockProviderAdapter()
            for _ in range(5):
                mock.queue_response(make_evaluator_response())

            run_agent_harness(config, provider=mock)
            self.assertEqual(len(mock.responses), 0, "Consensus N=5 should consume exactly 5 responses")


# ---------------------------------------------------------------------------
# Test: PanelMemberConfig
# ---------------------------------------------------------------------------


class TestPanelMemberConfig(unittest.TestCase):
    """Tests for PanelMemberConfig CLI string parsing."""

    def test_parse_provider_only(self):
        pmc = PanelMemberConfig.from_cli_string("claude")
        self.assertEqual(pmc.provider, "claude")
        self.assertIsNone(pmc.model)

    def test_parse_provider_and_model(self):
        pmc = PanelMemberConfig.from_cli_string("claude:sonnet")
        self.assertEqual(pmc.provider, "claude")
        self.assertEqual(pmc.model, "sonnet")

    def test_parse_with_whitespace(self):
        pmc = PanelMemberConfig.from_cli_string("  gemini : gemini-2.5-pro  ")
        self.assertEqual(pmc.provider, "gemini")
        self.assertEqual(pmc.model, "gemini-2.5-pro")


# ---------------------------------------------------------------------------
# Test: Provider registry
# ---------------------------------------------------------------------------


class TestProviderRegistry(unittest.TestCase):
    """Tests for the provider registry and get_provider()."""

    def test_registry_has_all_expected_providers(self):
        expected = {"claude", "codex", "gemini", "gemini_api", "openai", "openrouter", "groq", "mock"}
        self.assertEqual(set(PROVIDER_REGISTRY.keys()), expected)

    def test_get_provider_returns_correct_type(self):
        provider = get_provider("mock")
        self.assertIsInstance(provider, MockProviderAdapter)

    def test_get_provider_unknown_raises(self):
        with self.assertRaises(ValueError) as ctx:
            get_provider("nonexistent")
        self.assertIn("Unknown provider", str(ctx.exception))
        self.assertIn("nonexistent", str(ctx.exception))


# ---------------------------------------------------------------------------
# Test: GeminiApiAdapter
# ---------------------------------------------------------------------------


class TestGeminiCliAdapter(unittest.TestCase):
    """Tests for GeminiCliAdapter."""

    def test_adapter_name(self):
        adapter = GeminiCliAdapter()
        self.assertEqual(adapter.name, "gemini")

    def test_build_command_contains_prompt_flag(self):
        adapter = GeminiCliAdapter()
        cmd = adapter.build_command("test prompt", SCHEMA_PATH, "gemini-2.5-flash-lite", REPO_ROOT)
        self.assertIn("--prompt", cmd)
        self.assertIn("--output-format", cmd)
        self.assertIn("json", cmd)

    def test_build_command_includes_model(self):
        adapter = GeminiCliAdapter()
        cmd = adapter.build_command("test", SCHEMA_PATH, "gemini-2.5-flash-lite", REPO_ROOT)
        self.assertIn("--model", cmd)
        self.assertIn("gemini-2.5-flash-lite", cmd)

    def test_get_provider_returns_cli_adapter(self):
        provider = get_provider("gemini")
        self.assertIsInstance(provider, GeminiCliAdapter)


class TestGeminiApiAdapter(unittest.TestCase):
    """Tests for GeminiApiAdapter (SDK-based, mocked)."""

    def test_adapter_name(self):
        adapter = GeminiApiAdapter()
        self.assertEqual(adapter.name, "gemini_api")

    def test_missing_api_key_raises(self):
        adapter = GeminiApiAdapter()
        import os
        env = os.environ.copy()
        os.environ.pop("GOOGLE_API_KEY", None)
        try:
            with self.assertRaises(ProviderExecutionError) as ctx:
                adapter.run("test", SCHEMA_PATH, None, 60, REPO_ROOT)
            self.assertIn("GOOGLE_API_KEY", str(ctx.exception))
        finally:
            os.environ.update(env)

    def test_missing_sdk_raises(self):
        adapter = GeminiApiAdapter()
        import os
        os.environ["GOOGLE_API_KEY"] = "test-key"
        try:
            with unittest.mock.patch.dict("sys.modules", {"google": None, "google.genai": None}):
                with self.assertRaises(ProviderExecutionError) as ctx:
                    adapter.run("test", SCHEMA_PATH, None, 60, REPO_ROOT)
                self.assertIn("google-genai", str(ctx.exception))
        finally:
            os.environ.pop("GOOGLE_API_KEY", None)

    def test_build_command_returns_list(self):
        adapter = GeminiApiAdapter()
        cmd = adapter.build_command("test", SCHEMA_PATH, "gemini-2.5-pro", REPO_ROOT)
        self.assertIsInstance(cmd, list)


# ---------------------------------------------------------------------------
# Test: OpenAICompatibleApiAdapter
# ---------------------------------------------------------------------------


class TestOpenAICompatibleApiAdapter(unittest.TestCase):
    """Tests for OpenAICompatibleApiAdapter."""

    def test_openai_adapter_name(self):
        adapter = OpenAICompatibleApiAdapter("openai")
        self.assertEqual(adapter.name, "openai")

    def test_openrouter_adapter_name(self):
        adapter = OpenAICompatibleApiAdapter("openrouter")
        self.assertEqual(adapter.name, "openrouter")

    def test_groq_adapter_name(self):
        adapter = OpenAICompatibleApiAdapter("groq")
        self.assertEqual(adapter.name, "groq")

    def test_unknown_provider_raises(self):
        with self.assertRaises(ValueError) as ctx:
            OpenAICompatibleApiAdapter("unknown")
        self.assertIn("Unknown OpenAI-compatible provider", str(ctx.exception))

    def test_missing_api_key_or_sdk_raises(self):
        """Raises ProviderExecutionError for missing API key or missing SDK."""
        adapter = OpenAICompatibleApiAdapter("openai")
        import os
        os.environ.pop("OPENAI_API_KEY", None)
        with self.assertRaises(ProviderExecutionError):
            adapter.run("test", SCHEMA_PATH, None, 60, REPO_ROOT)


# ---------------------------------------------------------------------------
# Test: _aggregate_panel_scores
# ---------------------------------------------------------------------------


class TestAggregatePanelScores(unittest.TestCase):
    """Tests for panel score aggregation via median."""

    @staticmethod
    def _pred(oid: int, score: int, grade: str, rationale: str = "") -> dict:
        return {
            "Option": oid,
            "pred_score_1_9": score,
            "GradeAI": grade,
            "Rationale": rationale or f"Rationale for opt {oid} score {score}",
        }

    def test_median_of_three_scores(self):
        results = [
            {"predictions": [self._pred(1, 8, "Appropriate")]},
            {"predictions": [self._pred(1, 6, "Inappropriate")]},
            {"predictions": [self._pred(1, 9, "Appropriate")]},
        ]
        agg = _aggregate_panel_scores(results, {1})
        self.assertEqual(agg["predictions"][0]["pred_score_1_9"], 8)  # median(6,8,9) = 8
        self.assertEqual(agg["predictions"][0]["GradeAI"], "Appropriate")

    def test_median_of_even_scores(self):
        results = [
            {"predictions": [self._pred(1, 3, "Inappropriate")]},
            {"predictions": [self._pred(1, 5, "Inappropriate")]},
        ]
        agg = _aggregate_panel_scores(results, {1})
        # median(3,5) = 4.0, round = 4
        self.assertEqual(agg["predictions"][0]["pred_score_1_9"], 4)
        self.assertEqual(agg["predictions"][0]["GradeAI"], "Inappropriate")

    def test_grade_appropriate_threshold(self):
        results = [
            {"predictions": [self._pred(1, 7, "Appropriate")]},
            {"predictions": [self._pred(1, 7, "Appropriate")]},
            {"predictions": [self._pred(1, 7, "Appropriate")]},
        ]
        agg = _aggregate_panel_scores(results, {1})
        self.assertEqual(agg["predictions"][0]["GradeAI"], "Appropriate")

    def test_grade_inappropriate_below_threshold(self):
        results = [
            {"predictions": [self._pred(1, 6, "Inappropriate")]},
            {"predictions": [self._pred(1, 6, "Inappropriate")]},
            {"predictions": [self._pred(1, 6, "Inappropriate")]},
        ]
        agg = _aggregate_panel_scores(results, {1})
        self.assertEqual(agg["predictions"][0]["GradeAI"], "Inappropriate")

    def test_missing_option_defaults(self):
        results = [
            {"predictions": [self._pred(1, 8, "Appropriate")]},
        ]
        agg = _aggregate_panel_scores(results, {1, 2})
        preds_by_id = {p["Option"]: p for p in agg["predictions"]}
        self.assertEqual(preds_by_id[2]["pred_score_1_9"], 1)
        self.assertEqual(preds_by_id[2]["GradeAI"], "Inappropriate")

    def test_rationale_from_closest_to_median(self):
        results = [
            {"predictions": [self._pred(1, 2, "Inappropriate", "Low score rationale")]},
            {"predictions": [self._pred(1, 5, "Inappropriate", "Mid score rationale")]},
            {"predictions": [self._pred(1, 8, "Appropriate", "High score rationale")]},
        ]
        agg = _aggregate_panel_scores(results, {1})
        # median(2,5,8) = 5, closest to median is 5
        self.assertEqual(agg["predictions"][0]["Rationale"], "Mid score rationale")

    def test_multiple_options_sorted(self):
        results = [
            {"predictions": [
                self._pred(3, 8, "Appropriate"),
                self._pred(1, 7, "Appropriate"),
                self._pred(2, 3, "Inappropriate"),
            ]},
        ]
        agg = _aggregate_panel_scores(results, {1, 2, 3})
        option_ids = [p["Option"] for p in agg["predictions"]]
        self.assertEqual(option_ids, [1, 2, 3])

    def test_single_result_uses_its_score(self):
        results = [
            {"predictions": [self._pred(1, 9, "Appropriate", "Only model")]},
        ]
        agg = _aggregate_panel_scores(results, {1})
        self.assertEqual(agg["predictions"][0]["pred_score_1_9"], 9)
        self.assertEqual(agg["predictions"][0]["Rationale"], "Only model")


# ---------------------------------------------------------------------------
# Test: _analyze_panel_agreement
# ---------------------------------------------------------------------------


class TestAnalyzePanelAgreement(unittest.TestCase):
    """Tests for panel agreement analysis."""

    @staticmethod
    def _pred(oid: int, score: int) -> dict:
        return {"Option": oid, "pred_score_1_9": score, "GradeAI": "Appropriate" if score >= 7 else "Inappropriate", "Rationale": "test"}

    def test_agreed_when_spread_below_threshold(self):
        results = [
            {"predictions": [self._pred(1, 7)]},
            {"predictions": [self._pred(1, 8)]},
            {"predictions": [self._pred(1, 9)]},
        ]
        analysis = _analyze_panel_agreement(results, {1}, threshold=3)
        self.assertTrue(analysis[1]["agreed"])
        self.assertEqual(analysis[1]["spread"], 2)

    def test_disagreed_when_spread_at_threshold(self):
        results = [
            {"predictions": [self._pred(1, 3)]},
            {"predictions": [self._pred(1, 6)]},
        ]
        analysis = _analyze_panel_agreement(results, {1}, threshold=3)
        self.assertFalse(analysis[1]["agreed"])
        self.assertEqual(analysis[1]["spread"], 3)

    def test_disagreed_when_spread_above_threshold(self):
        results = [
            {"predictions": [self._pred(1, 2)]},
            {"predictions": [self._pred(1, 8)]},
        ]
        analysis = _analyze_panel_agreement(results, {1}, threshold=3)
        self.assertFalse(analysis[1]["agreed"])
        self.assertEqual(analysis[1]["spread"], 6)

    def test_missing_option_agreed_by_default(self):
        results = [
            {"predictions": [self._pred(1, 7)]},
        ]
        analysis = _analyze_panel_agreement(results, {1, 2}, threshold=3)
        self.assertTrue(analysis[2]["agreed"])
        self.assertEqual(analysis[2]["spread"], 0)


# ---------------------------------------------------------------------------
# Test: Panel mode end-to-end
# ---------------------------------------------------------------------------


class TestPanelMode(unittest.TestCase):
    """Tests for panel mode pipeline with mocked providers."""

    def _make_panel_config(self, tmpdir, *, num_members=3, max_retries=0, num_options=10):
        panel_members = [
            PanelMemberConfig(provider="mock", model=f"model_{i}")
            for i in range(num_members)
        ]
        config, case_path = _make_config(
            tmpdir,
            agent_mode=AgentMode.PANEL,
            panel_members=panel_members,
            max_retries=max_retries,
            num_options=num_options,
        )
        return config, case_path

    def _run_panel(self, config, mock):
        """Run panel with get_provider patched to return our shared mock."""
        with unittest.mock.patch(
            "scripts.eval_case_planning.agent_harness.get_provider",
            return_value=mock,
        ):
            return run_agent_harness(config)

    def test_panel_produces_valid_prediction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_panel_config(Path(tmpdir))
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = self._run_panel(config, mock)
            result = results[0]

            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.agent_mode, "panel")
            self.assertIsNotNone(result.prediction_path)
            self.assertIn("panel_aggregate", result.stages)

    def test_panel_prediction_covers_all_options(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_panel_config(Path(tmpdir))
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = self._run_panel(config, mock)
            result = results[0]
            prediction = json.loads(result.prediction_path.read_text(encoding="utf-8"))
            option_ids = {p["Option"] for p in prediction["predictions"]}
            self.assertEqual(option_ids, set(range(1, 11)))

    def test_panel_fails_with_fewer_than_2_members(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = _make_config(
                Path(tmpdir),
                agent_mode=AgentMode.PANEL,
                panel_members=[PanelMemberConfig(provider="mock")],
            )
            mock = MockProviderAdapter()
            mock.queue_response(make_evaluator_response())

            results = self._run_panel(config, mock)
            self.assertEqual(results[0].status, "FAIL")
            self.assertTrue(any(">= 2" in e for e in results[0].last_errors))

    def test_panel_fails_when_all_members_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_panel_config(Path(tmpdir))
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(ProviderExecutionError("Timeout"))

            results = self._run_panel(config, mock)
            self.assertEqual(results[0].status, "FAIL")

    def test_panel_partial_failure_with_2_of_3(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_panel_config(Path(tmpdir))
            mock = MockProviderAdapter()
            mock.queue_response(make_evaluator_response())
            mock.queue_response(make_evaluator_response())
            mock.queue_response(ProviderExecutionError("Timeout"))

            results = self._run_panel(config, mock)
            self.assertEqual(results[0].status, "PASS")

    def test_panel_fails_when_only_1_succeeds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_panel_config(Path(tmpdir))
            mock = MockProviderAdapter()
            mock.queue_response(make_evaluator_response())
            mock.queue_response(ProviderExecutionError("Timeout"))
            mock.queue_response(ProviderExecutionError("Timeout"))

            results = self._run_panel(config, mock)
            self.assertEqual(results[0].status, "FAIL")

    def test_panel_decision_log_written(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_panel_config(Path(tmpdir))
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = self._run_panel(config, mock)
            self.assertEqual(results[0].status, "PASS")

            raw_dir = config.output_root / "pipeline_logs" / "provider_output"
            decision_logs = list(raw_dir.glob("*_panel_decision_log.json"))
            self.assertEqual(len(decision_logs), 1)
            log_data = json.loads(decision_logs[0].read_text(encoding="utf-8"))
            self.assertEqual(log_data["mode"], "panel")
            self.assertEqual(log_data["total_members"], 3)

    def test_panel_agreement_log_written(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_panel_config(Path(tmpdir))
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = self._run_panel(config, mock)
            self.assertEqual(results[0].status, "PASS")

            raw_dir = config.output_root / "pipeline_logs" / "provider_output"
            agreement_logs = list(raw_dir.glob("*_panel_agreement.json"))
            self.assertEqual(len(agreement_logs), 1)


# ---------------------------------------------------------------------------
# Test: Council mode end-to-end
# ---------------------------------------------------------------------------


class TestCouncilMode(unittest.TestCase):
    """Tests for council mode pipeline with mocked providers."""

    def _make_council_config(self, tmpdir, *, num_members=3, max_retries=0, num_options=10,
                              deliberation_provider="mock", agreement_threshold=3):
        panel_members = [
            PanelMemberConfig(provider="mock", model=f"model_{i}")
            for i in range(num_members)
        ]
        config, case_path = _make_config(
            tmpdir,
            agent_mode=AgentMode.COUNCIL,
            panel_members=panel_members,
            max_retries=max_retries,
            num_options=num_options,
            deliberation_provider=deliberation_provider,
            deliberation_model="delib-model",
            agreement_threshold=agreement_threshold,
        )
        return config, case_path

    def _run_council(self, config, mock):
        """Run council with get_provider patched to return our shared mock."""
        with unittest.mock.patch(
            "scripts.eval_case_planning.agent_harness.get_provider",
            return_value=mock,
        ):
            return run_agent_harness(config)

    def test_council_no_disagreement_skips_deliberation(self):
        """When all models agree, no deliberation is triggered."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_council_config(Path(tmpdir))
            mock = MockProviderAdapter()
            # All 3 panel members give identical responses → no disagreement
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = self._run_council(config, mock)
            result = results[0]

            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.agent_mode, "council")
            # No deliberation stage should exist
            self.assertNotIn("deliberation", result.stages)
            self.assertIn("council_merge", result.stages)

    def test_council_with_disagreement_triggers_deliberation(self):
        """When models disagree, deliberation is triggered."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Use threshold=1 to guarantee some disagreement
            config, _ = self._make_council_config(
                Path(tmpdir), agreement_threshold=1,
            )
            mock = MockProviderAdapter()

            # Panel member 1: all appropriate
            resp1 = make_evaluator_response()
            mock.queue_response(resp1)

            # Panel member 2: slightly different scores
            resp2 = make_evaluator_response()
            for p in resp2["predictions"]:
                p["pred_score_1_9"] = max(1, p["pred_score_1_9"] - 2)
                if p["pred_score_1_9"] < 7:
                    p["GradeAI"] = "Inappropriate"
            mock.queue_response(resp2)

            # Panel member 3
            mock.queue_response(make_evaluator_response())

            # Deliberation response (only for disagreed options)
            delib_resp = make_evaluator_response()
            mock.queue_response(delib_resp)

            results = self._run_council(config, mock)
            result = results[0]

            self.assertEqual(result.status, "PASS")
            self.assertIn("deliberation", result.stages)

    def test_council_deliberation_failure_falls_back(self):
        """When deliberation fails, council falls back to panel median."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_council_config(
                Path(tmpdir), agreement_threshold=1,
            )
            mock = MockProviderAdapter()

            resp1 = make_evaluator_response()
            mock.queue_response(resp1)
            resp2 = make_evaluator_response()
            for p in resp2["predictions"]:
                p["pred_score_1_9"] = max(1, p["pred_score_1_9"] - 2)
                if p["pred_score_1_9"] < 7:
                    p["GradeAI"] = "Inappropriate"
            mock.queue_response(resp2)
            mock.queue_response(make_evaluator_response())

            # Deliberation fails
            mock.queue_response(ProviderExecutionError("Deliberation timeout"))

            results = self._run_council(config, mock)
            result = results[0]

            # Should still pass (falls back to panel median)
            self.assertEqual(result.status, "PASS")

    def test_council_without_deliberation_provider(self):
        """Council without deliberation_provider behaves like panel."""
        with tempfile.TemporaryDirectory() as tmpdir:
            panel_members = [
                PanelMemberConfig(provider="mock", model=f"model_{i}")
                for i in range(3)
            ]
            config, _ = _make_config(
                Path(tmpdir),
                agent_mode=AgentMode.COUNCIL,
                panel_members=panel_members,
                deliberation_provider=None,
            )
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = self._run_council(config, mock)
            result = results[0]
            self.assertEqual(result.status, "PASS")
            self.assertNotIn("deliberation", result.stages)

    def test_council_decision_log_written(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._make_council_config(Path(tmpdir))
            mock = MockProviderAdapter()
            for _ in range(3):
                mock.queue_response(make_evaluator_response())

            results = self._run_council(config, mock)
            self.assertEqual(results[0].status, "PASS")

            raw_dir = config.output_root / "pipeline_logs" / "provider_output"
            council_logs = list(raw_dir.glob("*_council_decision_log.json"))
            self.assertEqual(len(council_logs), 1)
            log_data = json.loads(council_logs[0].read_text(encoding="utf-8"))
            self.assertEqual(log_data["mode"], "council")


# ---------------------------------------------------------------------------
# Test: Deliberation prompt rendering
# ---------------------------------------------------------------------------


class TestDeliberationPrompt(unittest.TestCase):
    """Tests for the deliberation prompt template."""

    def _make_prompt(self, *, guideline_context="", threshold=3):
        brief = _build_default_brief(make_full_case(), "TEST-NEPH-001")
        disagreed = [
            {
                "option_id": 1,
                "option_text": "Start medication X without checking Y",
                "assessments": [
                    {"score": 8, "grade": "Appropriate", "rationale": "Medication X is first-line."},
                    {"score": 3, "grade": "Inappropriate", "rationale": "Missing safety check."},
                    {"score": 7, "grade": "Appropriate", "rationale": "Acceptable but borderline."},
                ],
            },
            {
                "option_id": 5,
                "option_text": "Order test Z",
                "assessments": [
                    {"score": 2, "grade": "Inappropriate", "rationale": "No indication."},
                    {"score": 6, "grade": "Inappropriate", "rationale": "Might help."},
                ],
            },
        ]
        return render_deliberation_prompt(
            brief, disagreed,
            guideline_context=guideline_context,
            seed_token="test-seed",
            threshold=threshold,
        )

    def test_contains_system_prompt(self):
        prompt = self._make_prompt()
        self.assertIn("expert clinical advisor", prompt)

    def test_contains_case_brief(self):
        prompt = self._make_prompt()
        self.assertIn("Case Assessment Brief", prompt)
        self.assertIn("TEST-NEPH-001", prompt)

    def test_contains_anonymized_reviewers(self):
        prompt = self._make_prompt()
        self.assertIn("Reviewer A", prompt)
        self.assertIn("Reviewer B", prompt)
        self.assertIn("Reviewer C", prompt)
        # Model names should NOT appear
        self.assertNotIn("model_0", prompt)
        self.assertNotIn("model_1", prompt)

    def test_contains_disagreed_options(self):
        prompt = self._make_prompt()
        self.assertIn("Option 1", prompt)
        self.assertIn("Option 5", prompt)
        self.assertIn("Start medication X", prompt)
        self.assertIn("Order test Z", prompt)

    def test_contains_guideline_context_when_provided(self):
        prompt = self._make_prompt(guideline_context="## CKD Guidelines\n\nImportant stuff.")
        self.assertIn("CKD Guidelines", prompt)
        self.assertIn("Important stuff", prompt)

    def test_no_guideline_block_when_empty(self):
        prompt = self._make_prompt(guideline_context="")
        # Should not have a blank guideline section
        self.assertNotIn("Relevant Guideline Context", prompt)


# ---------------------------------------------------------------------------
# Test: AgentMode enum extensions
# ---------------------------------------------------------------------------


class TestAgentModeExtensions(unittest.TestCase):
    """Tests for the extended AgentMode enum."""

    def test_panel_mode_value(self):
        self.assertEqual(AgentMode.PANEL.value, "panel")

    def test_council_mode_value(self):
        self.assertEqual(AgentMode.COUNCIL.value, "council")

    def test_panel_from_string(self):
        self.assertEqual(AgentMode("panel"), AgentMode.PANEL)

    def test_council_from_string(self):
        self.assertEqual(AgentMode("council"), AgentMode.COUNCIL)


if __name__ == "__main__":
    unittest.main()
