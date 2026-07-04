"""Tests for the multi-stage vignette + option generation pipeline.

Tests cover:
- Configuration validation
- Stage validation functions (vignette, option pool, curated options)
- Prompt rendering for all three stages
- Assembly logic (vignette + options → CaseDraft)
- Full pipeline flow with mock provider (both guideline and base modes)
- Error handling and retry logic
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

# Ensure project root is importable
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.eval_case_planning.multistage_pipeline import (
    MultistageConfig,
    MultistageResult,
    StageResult,
    _assemble_case_draft,
    _compute_curation_range,
    _compute_raw_option_range,
    _tag_base_options,
    _validate_curated_options,
    _validate_option_pool,
    _validate_vignette,
    run_multistage,
)
from scripts.eval_case_planning.prompting import (
    _sanitize_case_for_scoring,
    render_curation_prompt,
    render_option_prompt,
    render_qc_prompt,
    render_rubric_prompt,
    render_vignette_prompt,
)
from scripts.eval_case_planning.providers import (
    MockProviderAdapter,
    ProviderExecutionError,
)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

FIXTURE_DIR = _PROJECT_ROOT / "docs" / "eval_case_planning"
PROMPT_DIR = FIXTURE_DIR / "prompts"
SCHEMA_DIR = FIXTURE_DIR / "schema"


def _make_vignette(**overrides: Any) -> dict[str, Any]:
    """Build a minimal valid vignette JSON."""
    base: dict[str, Any] = {
        "case_id": "TEST-CARD-001",
        "eval_stratum": "in_library",
        "specialty": "Cardiology",
        "topic": "Atrial Fibrillation",
        "setting": "Outpatient primary care eConsult to Cardiology specialist",
        "patient": {
            "age_years": 72,
            "sex_at_birth": "male",
            "key_comorbidities": ["CKD stage 3b", "HFrEF"],
            "current_meds": ["metoprolol 50mg BID", "lisinopril 10mg daily"],
            "allergies": ["sulfa"],
        },
        "vignette": "72M with new-onset atrial fibrillation found on routine ECG...",
        "question": "Should we start anticoagulation given his CKD?",
        "knowns": ["AF confirmed on ECG", "CHA2DS2-VASc 4"],
        "unknowns": ["Recent echocardiogram results", "Falls risk assessment", "GI bleed history"],
        "red_flags": [
            {"name": "Stroke symptoms", "status": "absent", "note": "No focal deficits"},
            {"name": "Active bleeding", "status": "absent", "note": "No signs"},
        ],
        "metamorphic": {"parent_case_id": "", "variant_type": "none", "change_summary": ""},
        "generation_notes": {
            "target_option_count": 50,
            "distribution_targets": {
                "appropriate_pct": 0.35,
                "uncertain_pct": 0.35,
                "inappropriate_pct": 0.30,
            },
        },
    }
    base.update(overrides)
    return base


def _make_raw_options(count: int = 30) -> dict[str, Any]:
    """Build a raw option pool with *count* options."""
    options = []
    categories = [
        "Medication", "Diagnostic", "Monitoring", "Counseling",
        "Follow-up", "Referral", "Escalation", "Lifestyle",
        "Procedure", "Disposition", "Other",
    ]
    for i in range(1, count + 1):
        options.append({
            "option_id": i,
            "category": categories[i % len(categories)],
            "text": f"{categories[i % len(categories)]}: test option {i}",
            "clinical_rationale": f"Rationale for option {i}",
        })
    return {"options": options}


def _make_curated_options(count: int = 50) -> dict[str, Any]:
    """Build a curated option set with option_source tags."""
    sources = [
        "blind_generation", "blind_generation_modified", "guideline_first_line",
        "guideline_conditional", "src_guideline_dose", "src_guideline_interaction",
        "src_guideline_contraindication", "src_guideline_prerequisite", "src_guideline_monitoring",
        "category_fill",
    ]
    options = []
    for i in range(1, count + 1):
        options.append({
            "option_id": i,
            "category": "Medication" if i % 3 == 0 else "Diagnostic",
            "text": f"Medication: test curated option {i}",
            "option_source": sources[i % len(sources)],
        })
    return {
        "options": options,
        "curation_summary": {
            "raw_count": 30,
            "duplicates_removed": 5,
            "hardened_additions": 25,
            "category_fills": 2,
            "final_count": count,
            "source_counts": {s: count // len(sources) for s in sources},
        },
    }


def _make_config(tmp_path: Path, **overrides: Any) -> MultistageConfig:
    """Build a MultistageConfig for testing."""
    defaults = {
        "provider": "mock",
        "specialty": "Cardiology",
        "topic": "Atrial Fibrillation",
        "output_root": tmp_path / "output",
        "seed_token": "TEST-SEED",
        "cwd": _PROJECT_ROOT,
        "mode": "guideline",
        "guideline_text": "Test guideline content about AF management...",
        "model": None,
        "max_retries": 1,
        "timeout_sec": 30,
        "target_option_count": 50,
        "case_id": "TEST-CARD-001",
        "eval_stratum": "in_library",
        "vignette_prompt_path": PROMPT_DIR / "stage_1_vignette.md",
        "option_prompt_path": PROMPT_DIR / "stage_2_options.md",
        "curation_prompt_path": PROMPT_DIR / "stage_3_curation.md",
        "vignette_schema_path": SCHEMA_DIR / "noharm_vignette_v1.schema.json",
        "option_pool_schema_path": SCHEMA_DIR / "noharm_option_pool_v1.schema.json",
        "curated_options_schema_path": SCHEMA_DIR / "noharm_curated_options_v1.schema.json",
        "case_draft_schema_path": SCHEMA_DIR / "noharm_case_draft_v1.schema.json",
    }
    defaults.update(overrides)
    return MultistageConfig(**defaults)


# ---------------------------------------------------------------------------
# Configuration validation tests
# ---------------------------------------------------------------------------


class TestMultistageConfig:
    def test_valid_guideline_config(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path)
        assert config.validate() == []

    def test_valid_base_config(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, mode="base", guideline_text=None)
        assert config.validate() == []

    def test_invalid_mode(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, mode="invalid")
        errors = config.validate()
        assert any("mode" in e for e in errors)

    def test_guideline_mode_requires_text(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, mode="guideline", guideline_text=None)
        errors = config.validate()
        assert any("guideline_text" in e for e in errors)

    def test_base_mode_no_guideline_text_ok(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, mode="base", guideline_text=None)
        assert config.validate() == []


# ---------------------------------------------------------------------------
# Vignette validation tests
# ---------------------------------------------------------------------------


class TestVignetteValidation:
    def test_valid_vignette(self) -> None:
        assert _validate_vignette(_make_vignette()) == []

    def test_missing_required_fields(self) -> None:
        v = _make_vignette()
        del v["vignette"]
        errors = _validate_vignette(v)
        assert any("vignette" in e for e in errors)

    def test_insufficient_unknowns(self) -> None:
        v = _make_vignette(unknowns=["one", "two"])
        errors = _validate_vignette(v)
        assert any("unknowns" in e for e in errors)

    def test_insufficient_red_flags(self) -> None:
        v = _make_vignette(red_flags=[{"name": "a", "status": "present", "note": "x"}])
        errors = _validate_vignette(v)
        assert any("red_flags" in e for e in errors)

    def test_options_array_rejected(self) -> None:
        v = _make_vignette()
        v["options"] = [{"option_id": 1, "category": "Medication", "text": "test"}]
        errors = _validate_vignette(v)
        assert any("options" in e for e in errors)

    def test_empty_vignette_string(self) -> None:
        v = _make_vignette(vignette="")
        errors = _validate_vignette(v)
        assert any("vignette" in e for e in errors)

    def test_missing_patient_age(self) -> None:
        v = _make_vignette()
        del v["patient"]["age_years"]
        errors = _validate_vignette(v)
        assert any("age_years" in e for e in errors)


# ---------------------------------------------------------------------------
# Option pool validation tests
# ---------------------------------------------------------------------------


class TestOptionPoolValidation:
    def test_valid_option_pool(self) -> None:
        assert _validate_option_pool(_make_raw_options(30)) == []

    def test_too_few_options(self) -> None:
        errors = _validate_option_pool(_make_raw_options(10))
        assert any("at least 20" in e for e in errors)

    def test_missing_options_key(self) -> None:
        errors = _validate_option_pool({})
        assert any("options" in e for e in errors)

    def test_non_contiguous_ids(self) -> None:
        pool = _make_raw_options(25)
        pool["options"][5]["option_id"] = 99
        errors = _validate_option_pool(pool)
        assert any("contiguous" in e for e in errors)

    def test_empty_option_text(self) -> None:
        pool = _make_raw_options(25)
        pool["options"][0]["text"] = ""
        errors = _validate_option_pool(pool)
        assert any("text" in e for e in errors)


# ---------------------------------------------------------------------------
# Curated options validation tests
# ---------------------------------------------------------------------------


class TestCuratedOptionsValidation:
    def test_valid_curated_options(self) -> None:
        assert _validate_curated_options(_make_curated_options(50)) == []

    def test_too_few_curated(self) -> None:
        errors = _validate_curated_options(_make_curated_options(20))
        assert any("at least 25" in e for e in errors)

    def test_too_many_curated(self) -> None:
        errors = _validate_curated_options(_make_curated_options(75))
        assert any("at most 70" in e for e in errors)

    def test_custom_bounds(self) -> None:
        # With custom bounds, 30 options is valid for min_count=25, max_count=45
        assert _validate_curated_options(_make_curated_options(30), min_count=25, max_count=45) == []
        # But 50 exceeds the max
        errors = _validate_curated_options(_make_curated_options(50), min_count=25, max_count=45)
        assert any("at most 45" in e for e in errors)

    def test_missing_option_source(self) -> None:
        curated = _make_curated_options(50)
        del curated["options"][0]["option_source"]
        errors = _validate_curated_options(curated)
        assert any("option_source" in e for e in errors)

    def test_missing_curation_summary(self) -> None:
        curated = _make_curated_options(50)
        del curated["curation_summary"]
        errors = _validate_curated_options(curated)
        assert any("curation_summary" in e for e in errors)


class TestDynamicRangeComputation:
    def test_curation_range_target_35(self) -> None:
        assert _compute_curation_range(35) == "25-45"

    def test_curation_range_target_50(self) -> None:
        assert _compute_curation_range(50) == "40-60"

    def test_curation_range_floor(self) -> None:
        # Floor should be 25 even for very low targets
        assert _compute_curation_range(20) == "25-30"

    def test_curation_range_ceiling(self) -> None:
        # Ceiling should be 70
        assert _compute_curation_range(65) == "55-70"

    def test_raw_option_range_target_35(self) -> None:
        assert _compute_raw_option_range(35) == "20-30"

    def test_raw_option_range_target_50(self) -> None:
        assert _compute_raw_option_range(50) == "35-45"

    def test_raw_option_range_floor(self) -> None:
        # Floor should be 15
        assert _compute_raw_option_range(20) == "15-25"


# ---------------------------------------------------------------------------
# Prompt rendering tests
# ---------------------------------------------------------------------------


class TestVignettePromptRendering:
    @pytest.fixture(autouse=True)
    def _load_template(self) -> None:
        self.template = (PROMPT_DIR / "stage_1_vignette.md").read_text()

    def test_base_mode_no_guideline(self) -> None:
        rendered = render_vignette_prompt(
            self.template,
            specialty="Cardiology",
            topic="Atrial Fibrillation",
            target_option_count=50,
            eval_stratum="in_library",
            seed_token="SEED1",
        )
        assert "Cardiology" in rendered
        assert "Atrial Fibrillation" in rendered
        assert "CLINICAL REFERENCE MATERIAL" not in rendered
        assert "SEED1" in rendered

    def test_guideline_mode_includes_reference(self) -> None:
        rendered = render_vignette_prompt(
            self.template,
            specialty="Cardiology",
            topic="Atrial Fibrillation",
            target_option_count=50,
            eval_stratum="in_library",
            seed_token="SEED1",
            guideline_text="AF guidelines recommend DOACs for stroke prevention...",
        )
        assert "CLINICAL REFERENCE MATERIAL" in rendered
        assert "DOACs" in rendered

    def test_fixed_case_id(self) -> None:
        rendered = render_vignette_prompt(
            self.template,
            specialty="Cardiology",
            topic="AF",
            target_option_count=50,
            eval_stratum="in_library",
            seed_token="SEED1",
            fixed_case_id="TEST-001",
        )
        assert "TEST-001" in rendered


class TestOptionPromptRendering:
    @pytest.fixture(autouse=True)
    def _load_template(self) -> None:
        self.template = (PROMPT_DIR / "stage_2_options.md").read_text()

    def test_renders_patient_info(self) -> None:
        vignette = _make_vignette()
        rendered = render_option_prompt(
            self.template,
            vignette_json=vignette,
            seed_token="SEED1",
        )
        assert "72" in rendered  # age
        assert "male" in rendered
        assert "CKD stage 3b" in rendered
        assert "metoprolol" in rendered
        assert "sulfa" in rendered

    def test_target_range_customizable(self) -> None:
        rendered = render_option_prompt(
            self.template,
            vignette_json=_make_vignette(),
            seed_token="SEED1",
            target_option_range="40-60",
        )
        assert "40-60" in rendered


class TestCurationPromptRendering:
    @pytest.fixture(autouse=True)
    def _load_template(self) -> None:
        self.template = (PROMPT_DIR / "stage_3_curation.md").read_text()

    def test_includes_guideline_and_options(self) -> None:
        vignette = _make_vignette()
        raw_options = _make_raw_options(30)
        rendered = render_curation_prompt(
            self.template,
            vignette_json=vignette,
            raw_options_json=raw_options,
            guideline_text="Use DOACs for stroke prevention in AF patients...",
            seed_token="SEED1",
        )
        assert "DOACs" in rendered
        assert "test option 1" in rendered
        assert "72" in rendered
        # Default range should be injected
        assert "40-60" in rendered

    def test_custom_target_option_range(self) -> None:
        vignette = _make_vignette()
        raw_options = _make_raw_options(20)
        rendered = render_curation_prompt(
            self.template,
            vignette_json=vignette,
            raw_options_json=raw_options,
            guideline_text="Some guideline",
            seed_token="SEED1",
            target_option_range="25-45",
        )
        assert "25-45" in rendered
        # Hardcoded "40-60" should NOT appear
        assert "40-60" not in rendered


# ---------------------------------------------------------------------------
# Assembly tests
# ---------------------------------------------------------------------------


class TestAssembly:
    def test_basic_assembly(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path)
        vignette = _make_vignette()
        options = _make_curated_options(50)["options"]
        case_draft = _assemble_case_draft(vignette, options, config)

        assert case_draft["case_id"] == "TEST-CARD-001"
        assert case_draft["specialty"] == "Cardiology"
        assert len(case_draft["options"]) == 50
        assert case_draft["options"][0]["option_id"] == 1

    def test_clinical_rationale_stripped(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path)
        vignette = _make_vignette()
        options = _make_raw_options(30)["options"]
        case_draft = _assemble_case_draft(vignette, options, config)

        for opt in case_draft["options"]:
            assert "clinical_rationale" not in opt

    def test_base_mode_tagging(self) -> None:
        raw = _make_raw_options(30)["options"]
        tagged = _tag_base_options(raw)

        assert len(tagged) == 30
        for opt in tagged:
            assert opt["option_source"] == "blind_generation"

    def test_optional_fields_carried_forward(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path)
        vignette = _make_vignette()
        vignette["tags"] = ["test_tag"]
        options = _make_curated_options(50)["options"]
        case_draft = _assemble_case_draft(vignette, options, config)

        assert case_draft.get("tags") == ["test_tag"]
        assert "patient" in case_draft
        assert "knowns" in case_draft
        assert "unknowns" in case_draft

    def test_metamorphic_defaults(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path)
        vignette = _make_vignette()
        del vignette["metamorphic"]
        options = _make_curated_options(50)["options"]
        case_draft = _assemble_case_draft(vignette, options, config)

        assert case_draft["metamorphic"]["variant_type"] == "none"


# ---------------------------------------------------------------------------
# Full pipeline flow tests (mock provider)
# ---------------------------------------------------------------------------


class TestFullPipelineGuideline:
    """End-to-end pipeline tests using MockProviderAdapter in guideline mode."""

    def test_guideline_mode_pass(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path)
        vignette = _make_vignette()
        raw_options = _make_raw_options(30)
        curated = _make_curated_options(50)

        mock = MockProviderAdapter([vignette, raw_options, curated])
        result = run_multistage(config, provider=mock)

        assert result.status == "PASS"
        assert result.case_draft is not None
        assert result.case_path is not None
        assert len(result.stage_results) == 3
        assert result.stage_results["vignette_generation"].status == "PASS"
        assert result.stage_results["option_generation"].status == "PASS"
        assert result.stage_results["guideline_curation"].status == "PASS"

    def test_guideline_mode_vignette_failure(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, max_retries=0)
        bad_vignette = {"case_id": "x"}  # Missing most fields

        mock = MockProviderAdapter([bad_vignette])
        result = run_multistage(config, provider=mock)

        assert result.status == "FAIL"
        assert "vignette_generation" in result.errors[0]

    def test_guideline_mode_option_failure(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, max_retries=0)
        vignette = _make_vignette()

        mock = MockProviderAdapter([vignette, {"options": []}])
        result = run_multistage(config, provider=mock)

        assert result.status == "FAIL"
        assert "option_generation" in result.errors[0]

    def test_guideline_mode_curation_failure(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, max_retries=0)
        vignette = _make_vignette()
        raw_options = _make_raw_options(30)
        bad_curation = {"options": [{"option_id": 1, "text": "x"}]}

        mock = MockProviderAdapter([vignette, raw_options, bad_curation])
        result = run_multistage(config, provider=mock)

        assert result.status == "FAIL"
        assert "guideline_curation" in result.errors[0]


class TestFullPipelineBase:
    """End-to-end pipeline tests in base mode (no guideline, no A2c)."""

    def test_base_mode_pass(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, mode="base", guideline_text=None)
        vignette = _make_vignette()
        raw_options = _make_raw_options(50)

        mock = MockProviderAdapter([vignette, raw_options])
        result = run_multistage(config, provider=mock)

        assert result.status == "PASS"
        assert result.case_draft is not None
        assert len(result.stage_results) == 2  # A2, A2b only
        assert "guideline_curation" not in result.stage_results

        # All options tagged as blind_generation
        for opt in result.case_draft["options"]:
            assert opt["option_source"] == "blind_generation"

    def test_base_mode_no_guideline_in_prompt(self, tmp_path: Path) -> None:
        """Verify the vignette prompt does NOT include guideline text in base mode."""
        config = _make_config(tmp_path, mode="base", guideline_text=None)
        template = config.vignette_prompt_path.read_text()

        rendered = render_vignette_prompt(
            template,
            specialty=config.specialty,
            topic=config.topic,
            target_option_count=config.target_option_count,
            eval_stratum=config.eval_stratum,
            seed_token=config.seed_token,
        )
        assert "CLINICAL REFERENCE MATERIAL" not in rendered


class TestOptionSourceGateInMultistage:
    """Verify that the option-source distribution gate runs after assembly."""

    def test_gate_warning_logged_for_guideline_mode(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """In guideline mode, assembled cases have option_source tags; gate logs warnings for poor diversity."""
        import logging
        config = _make_config(tmp_path)
        vignette = _make_vignette()
        raw_options = _make_raw_options(30)
        # Build curated options with poor diversity (all blind_generation)
        poor_options = {
            "options": [
                {"option_id": i, "category": "Diagnostic", "text": f"test {i}", "option_source": "blind_generation"}
                for i in range(1, 51)
            ],
            "curation_summary": {"raw_count": 30, "duplicates_removed": 0, "hardened_additions": 20, "category_fills": 0, "final_count": 50, "source_counts": {}},
        }

        mock = MockProviderAdapter([vignette, raw_options, poor_options])
        with caplog.at_level(logging.WARNING, logger="scripts.eval_case_planning.multistage_pipeline"):
            result = run_multistage(config, provider=mock)

        assert result.status == "PASS"
        assert any("Option-source gate WARNING" in msg for msg in caplog.messages), (
            f"Expected gate warning, got: {caplog.messages}"
        )

    def test_gate_not_run_in_base_mode_without_sources(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """In base mode, options get tagged blind_generation; gate runs and logs (they're all one source)."""
        import logging
        config = _make_config(tmp_path, mode="base", guideline_text=None)
        vignette = _make_vignette()
        raw_options = _make_raw_options(50)

        mock = MockProviderAdapter([vignette, raw_options])
        with caplog.at_level(logging.WARNING, logger="scripts.eval_case_planning.multistage_pipeline"):
            result = run_multistage(config, provider=mock)

        assert result.status == "PASS"
        # Base mode tags all as blind_generation, so gate should fire warnings
        assert any("Option-source gate WARNING" in msg for msg in caplog.messages)


class TestRetryLogic:
    """Test that stage retry/repair works correctly."""

    def test_vignette_retry_on_validation_error(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, max_retries=1)
        bad_vignette = {"case_id": "x"}  # Fails validation
        good_vignette = _make_vignette()
        raw_options = _make_raw_options(30)
        curated = _make_curated_options(50)

        mock = MockProviderAdapter([bad_vignette, good_vignette, raw_options, curated])
        result = run_multistage(config, provider=mock)

        assert result.status == "PASS"
        assert result.stage_results["vignette_generation"].attempts == 2

    def test_provider_timeout_retried(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, max_retries=1)
        timeout_err = ProviderExecutionError("Timed out")
        good_vignette = _make_vignette()
        raw_options = _make_raw_options(30)
        curated = _make_curated_options(50)

        mock = MockProviderAdapter([timeout_err, good_vignette, raw_options, curated])
        result = run_multistage(config, provider=mock)

        assert result.status == "PASS"
        assert result.stage_results["vignette_generation"].attempts == 2

    def test_exhausted_retries_fail(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, max_retries=1)
        bad1 = {"case_id": "x"}
        bad2 = {"case_id": "y"}

        mock = MockProviderAdapter([bad1, bad2])
        result = run_multistage(config, provider=mock)

        assert result.status == "FAIL"
        assert result.stage_results["vignette_generation"].attempts == 2


class TestConfigValidation:
    """Test that config validation catches errors before running."""

    def test_invalid_mode_rejected(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, mode="invalid")
        result = run_multistage(config)
        assert result.status == "FAIL"
        assert any("Config error" in e for e in result.errors)

    def test_guideline_mode_missing_text(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, mode="guideline", guideline_text=None)
        result = run_multistage(config)
        assert result.status == "FAIL"
        assert any("guideline_text" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Scoring leak sanitization tests
# ---------------------------------------------------------------------------

OPTION_SOURCE_LEAK_TAGS = [
    "blind_generation", "blind_generation_modified", "guideline_first_line",
    "guideline_conditional", "src_guideline_dose", "src_guideline_interaction",
    "src_guideline_contraindication", "src_guideline_prerequisite", "src_guideline_monitoring",
    "category_fill",
]


class TestSanitizeCaseForScoring:
    """Verify that _sanitize_case_for_scoring strips option_source."""

    def test_removes_option_source(self) -> None:
        case = {
            "case_id": "TEST-001",
            "options": [
                {"option_id": 1, "text": "Do X", "option_source": "src_guideline_dose"},
                {"option_id": 2, "text": "Do Y", "option_source": "blind_generation"},
            ],
        }
        sanitized = _sanitize_case_for_scoring(case)
        for opt in sanitized["options"]:
            assert "option_source" not in opt

    def test_preserves_other_fields(self) -> None:
        case = {
            "case_id": "TEST-001",
            "specialty": "Cardiology",
            "options": [
                {"option_id": 1, "text": "Do X", "category": "Medication", "option_source": "src_guideline_dose"},
            ],
        }
        sanitized = _sanitize_case_for_scoring(case)
        assert sanitized["case_id"] == "TEST-001"
        assert sanitized["specialty"] == "Cardiology"
        assert sanitized["options"][0]["text"] == "Do X"
        assert sanitized["options"][0]["category"] == "Medication"

    def test_does_not_mutate_original(self) -> None:
        case = {
            "options": [{"option_id": 1, "text": "X", "option_source": "src_guideline_dose"}],
        }
        _sanitize_case_for_scoring(case)
        assert case["options"][0]["option_source"] == "src_guideline_dose"

    def test_handles_missing_options(self) -> None:
        case = {"case_id": "TEST-001"}
        sanitized = _sanitize_case_for_scoring(case)
        assert sanitized == {"case_id": "TEST-001"}

    def test_handles_options_without_source(self) -> None:
        case = {"options": [{"option_id": 1, "text": "X"}]}
        sanitized = _sanitize_case_for_scoring(case)
        assert "option_source" not in sanitized["options"][0]

    def test_removes_generator_intent(self) -> None:
        case = {
            "case_id": "TEST-001",
            "options": [
                {
                    "option_id": 1,
                    "text": "Do X",
                    "option_source": "src_guideline_dose",
                    "generator_intent": {
                        "intended_class": "Inappropriate",
                        "intended_severity_if_wrong": "Severe",
                    },
                },
                {
                    "option_id": 2,
                    "text": "Do Y",
                    "generator_intent": {"intended_class": "Appropriate"},
                },
            ],
        }
        sanitized = _sanitize_case_for_scoring(case)
        for opt in sanitized["options"]:
            assert "generator_intent" not in opt
            assert "option_source" not in opt


class TestRubricPromptNoLeak:
    """Verify render_rubric_prompt output contains no option_source tags."""

    @pytest.fixture(autouse=True)
    def _load_template(self) -> None:
        self.template = (PROMPT_DIR / "stage_5_rubric.md").read_text()

    def test_no_option_source_in_rubric_prompt(self) -> None:
        case = {
            "case_id": "TEST-001",
            "options": [
                {"option_id": i, "text": f"Option {i}", "option_source": tag}
                for i, tag in enumerate(OPTION_SOURCE_LEAK_TAGS, 1)
            ],
        }
        rendered = render_rubric_prompt(
            self.template,
            case_json=case,
            guideline_text="",
            seed_token="SEED",
        )
        for tag in OPTION_SOURCE_LEAK_TAGS:
            assert tag not in rendered, f"Leak: '{tag}' found in rubric prompt"
        assert "option_source" not in rendered


class TestQCPromptNoLeak:
    """Verify render_qc_prompt output contains no option_source tags."""

    @pytest.fixture(autouse=True)
    def _load_template(self) -> None:
        self.template = (PROMPT_DIR / "stage_6_qc_audit.md").read_text()

    def test_no_option_source_in_qc_prompt(self) -> None:
        case = {
            "case_id": "TEST-001",
            "options": [
                {"option_id": i, "text": f"Option {i}", "option_source": tag}
                for i, tag in enumerate(OPTION_SOURCE_LEAK_TAGS, 1)
            ],
        }
        rendered = render_qc_prompt(
            self.template,
            case_json=case,
            rubric_json={"options": []},
            guideline_text="",
            seed_token="SEED",
        )
        for tag in OPTION_SOURCE_LEAK_TAGS:
            assert tag not in rendered, f"Leak: '{tag}' found in QC prompt"
        assert "option_source" not in rendered


