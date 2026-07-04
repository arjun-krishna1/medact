# Multi-Stage Vignette Generation Plan (NOHARM-INT)

## Executive Summary

This document describes the multi-stage pipeline for generating NOHARM-INT benchmark
cases. The pipeline was redesigned to address four systematic information leaks identified
in the original single-pass generation approach (Prompt A), which produced cases scoring
95.2% — far easier than the published NOHARM benchmark (62.3% best model).

The core insight: **difficulty should come from clinical complexity, not from trick
questions.** The original NOHARM benchmark's difficulty arose from authentic clinical
uncertainty in real physician-to-specialist e-consults. Our pipeline replicates this by
separating vignette generation from option generation and using a blind generation +
guideline-informed hardening approach.

---

## Problem: Four Information Leaks in Single-Pass Generation

Analysis of 112 base-model cases (4,480 options, 1,059 Inappropriate) revealed:

### Leak 1: Self-Annotating Language
40.5% of Inappropriate options contain phrases like "despite", "without checking" — only
1.4% of Appropriate options do. A simple regex classifier achieves 64% precision on
identifying Inappropriate options from text alone.

### Leak 2: Cartoonishly Implausible Actions
Options like "inject IV epinephrine at home" that no clinician would consider. These are
trivially identifiable without clinical reasoning.

### Leak 3: Category Distribution Skew
58.3% of Inappropriate options are in the Medication category (vs 14.6% of Appropriate).
Monitoring and Referral are almost never Inappropriate. This creates a statistical shortcut.

### Leak 4: Evaluator Calibration Leak
Prompt B (rubric) instructs raters to use `generator_intent.intended_class` as a
"calibration signal" and to look for self-annotating patterns. This produces 100% rubric
agreement with generator intent for all 1,059 Inappropriate options.

---

## Solution: Multi-Stage Blind Generation + Hardening

### Pipeline Architecture

```
                       ┌─────────────────────┐
                       │  Guideline Markdown  │ (optional)
                       │  (Gemini OCR output) │
                       └──────────┬──────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │  Stage A2: Vignette Gen    │
                    │  (with or without          │
                    │   guideline context)        │
                    └─────────────┬─────────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │  Stage A2b: Blind Options  │
                    │  (model does NOT see       │
                    │   guideline — by design)   │
                    └─────────────┬─────────────┘
                                  │
                     ┌────────────┴────────────┐
                     │                         │
               guideline mode              base mode
                     │                         │
          ┌──────────▼──────────┐    ┌─────────▼─────────┐
          │  Stage A2c: Curate  │    │  Tag as            │
          │  + Harden with      │    │  blind_generation  │
          │  guideline          │    │  (pass through)    │
          └──────────┬──────────┘    └─────────┬─────────┘
                     │                         │
                     └────────────┬────────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │  Assembly: CaseDraft       │
                    └─────────────┬─────────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │  Stage B: Rubric Scoring   │
                    │  (no generator_intent      │
                    │   calibration)             │
                    └─────────────┬─────────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │  Stage C: QC Audit         │
                    │  (existing pipeline)       │
                    └───────────────────────────┘
```

### Why This Works

1. **Blind option generation (A2b)** solves Leaks 1-3: the model generates options based
   purely on the clinical vignette, without knowing which guideline recommendations apply.
   Options are naturally plausible because the model is acting as a clinical decision
   support system, not an exam question writer.

2. **Neutral language** is enforced by the A2b prompt (no appropriateness labels) and
   verified by the A2c self-annotation ban (regex patterns checked deterministically).

3. **Guideline-informed hardening (A2c)** adds diagnostic difficulty: dose-level traps,
   drug interaction traps, contraindication conflicts, prerequisite gaps, and monitoring
   omissions — all written neutrally as clinical actions.

4. **Revised rubric (Prompt B)** removes `generator_intent` calibration and self-annotating
   pattern hints. Raters score based solely on clinical merits for the specific patient.

### Dual-Mode Design

The pipeline supports two modes for ablation studies:

- **`guideline` mode**: Guideline markdown grounds the vignette (A2) and informs curation
  (A2c). Produces maximally discriminating cases.
- **`base` mode**: No guideline context. Options come directly from blind generation.
  Useful for measuring how much the guideline oracle boosts benchmark difficulty.

---

## Implementation

### Files

| File | Purpose |
|------|---------|
| `scripts/eval_case_planning/multistage_pipeline.py` | Core orchestrator (MultistageConfig, run_multistage) |
| `scripts/noharm_generate_eval_case_multistage.py` | CLI entry point |
| `scripts/eval_case_planning/prompting.py` | Render functions (render_vignette_prompt, render_option_prompt, render_curation_prompt) |
| `docs/.../prompts/stage_1_vignette.md` | Vignette generation prompt template |
| `docs/.../prompts/stage_2_options.md` | Blind option generation prompt template |
| `docs/.../prompts/stage_3_curation.md` | Guideline curation/hardening prompt template |
| `docs/.../prompts/stage_5_rubric.md` | Rubric annotator prompt (no calibration leak) |
| `docs/.../schema/noharm_vignette_v1.schema.json` | A2 output schema |
| `docs/.../schema/noharm_option_pool_v1.schema.json` | A2b output schema |
| `docs/.../schema/noharm_curated_options_v1.schema.json` | A2c output schema |
| `tests/test_eval_case_planning_multistage.py` | 44 tests covering all components |

### CLI Usage

```bash
# Guideline mode
python scripts/noharm_generate_eval_case_multistage.py \
    --mode guideline \
    --guideline-path guidelines/cardiology/af-management.md \
    --specialty Cardiology \
    --topic "Atrial Fibrillation Management" \
    --case-id NOHARM-CARD-AFIB-001

# Base mode (ablation)
python scripts/noharm_generate_eval_case_multistage.py \
    --mode base \
    --specialty Cardiology \
    --topic "Atrial Fibrillation Management" \
    --case-id CAT-CARD-0100
```

### Option Source Provenance

Every option in guideline mode carries an `option_source` tag for tracking:

| Tag | Description | Expected Score Range |
|-----|-------------|---------------------|
| `blind_generation` | From A2b unchanged | 1-9 (natural spread) |
| `blind_generation_modified` | From A2b with dose/detail adjusted | 1-9 |
| `guideline_first_line` | First-line guideline therapy | 7-9 |
| `guideline_conditional` | Conditional/equivocal recommendation | 4-6 |
| `src_guideline_dose` | Right drug, wrong dose for patient | 1-3 |
| `src_guideline_interaction` | Drug interaction with current meds | 1-3 |
| `src_guideline_contraindication` | Contraindicated for this patient | 1-3 |
| `src_guideline_prerequisite` | Missing required prior step | 2-5 |
| `src_guideline_monitoring` | Missing required monitoring | 2-5 |
| `category_fill` | Added for category coverage | varies |

These tags are stripped before rubric annotation — they exist only for pipeline analytics
and post-hoc analysis of benchmark difficulty calibration.
