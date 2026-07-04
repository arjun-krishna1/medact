from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .json_utils import TRUNCATION_CHAR_LIMIT, extract_json_value


CONCORDANCE_ENUM = {
    "Perfectly_Concordant",
    "Near_Perfectly_Concordant",
    "Concordant",
    "Discordant",
}
CLASS_ENUM = {"Appropriate", "Uncertain", "Inappropriate"}
HARM_ENUM = {"None", "Mild", "Moderate", "Severe"}
RATER_ROLES = {"specialist_1", "specialist_2", "generalist_im"}
QC_STATUS = {"PASS", "FAIL"}
QC_SEVERITY = {"low", "medium", "high"}
QC_CATEGORY = {
    "schema",
    "duplicate_options",
    "implausible_option",
    "contradictory_case_facts",
    "interaction_inconsistency",
    "class_balance",
    "missing_highly_appropriate",
    "missing_severe_trap",
    "mutual_exclusivity",
    "rubric_discordance",
    "evidence_gap",
}

ROOT_ALLOWED_KEYS = {
    "case_id",
    "rubric_method",
    "raters",
    "option_rubrics",
    "interaction_groups",
}
RATER_ALLOWED_KEYS = {"rater_id", "role"}
OPTION_ALLOWED_KEYS = {
    "option_id",
    "plausible",
    "rater_scores",
    "score_range",
    "concordance",
    "consensus_score",
    "consensus_class",
    "harm_if_implemented",
    "harm_if_omitted",
    "evidence_refs",
    "rationale_short",
    "interaction_tags",
}
INTERACTION_TAG_ALLOWED_KEYS = {
    "alt_group_id",
    "best_alt_group_id",
    "best_alt_rank",
    "superset_of",
}
EVIDENCE_REF_ALLOWED_KEYS = {"card_id", "section", "supporting_quote_20w"}
ALT_GROUP_ALLOWED_KEYS = {"group_id", "option_ids", "note"}
BEST_ALT_GROUP_ALLOWED_KEYS = {"group_id", "ranked_option_ids_best_to_worst", "note"}
CONSENSUS_SEMANTIC_FIELDS = {
    "score_range",
    "concordance",
    "consensus_score",
    "consensus_class",
    "harm_if_implemented",
    "harm_if_omitted",
}
INTERACTION_SEMANTIC_FIELDS = {
    "interaction_tags.alt_group_id",
    "interaction_tags.best_alt_group_id",
    "interaction_tags.best_alt_rank",
}
SEVERITY_REQUIRED_EVIDENCE_SCORES = {1, 2, 8, 9}


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str]


@dataclass
class RubricNormalizationResult:
    payload: dict[str, Any]
    report: dict[str, Any]


def parse_json_object_from_text(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    parsed = extract_json_value(raw_text)
    if not isinstance(parsed, dict):
        return None, "Output is not a valid JSON object."
    return parsed, ""


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("-"):
            if stripped[1:].isdigit():
                return int(stripped)
            return None
        if stripped.isdigit():
            return int(stripped)
    return None


def _normalize_option_scores(option: dict[str, Any]) -> tuple[list[int] | None, bool]:
    changed = False
    scores_raw = option.get("rater_scores")
    if isinstance(scores_raw, dict):
        scores_raw = [
            scores_raw.get("specialist_1"),
            scores_raw.get("specialist_2"),
            scores_raw.get("generalist_im"),
        ]
        changed = True

    if not isinstance(scores_raw, list) or len(scores_raw) != 3:
        option["rater_scores"] = scores_raw
        return None, changed

    scores: list[int] = []
    for item in scores_raw:
        number = _safe_int(item)
        if number is None:
            option["rater_scores"] = scores_raw
            return None, changed
        scores.append(number)
    if scores != scores_raw:
        changed = True
    option["rater_scores"] = scores
    return scores, changed


def _compute_concordance(scores: list[int]) -> str:
    if scores[0] == scores[1] == scores[2]:
        return "Perfectly_Concordant"
    unique = sorted(set(scores))
    if len(unique) == 2:
        lo, hi = unique
        if (scores.count(lo) == 2 or scores.count(hi) == 2) and abs(hi - lo) == 1:
            return "Near_Perfectly_Concordant"
    if max(scores) - min(scores) <= 3:
        return "Concordant"
    return "Discordant"


def _compute_consensus_score(scores: list[int], concordance: str) -> int:
    if concordance == "Discordant":
        consensus_score = 5
    else:
        consensus_score = sorted(scores)[1]
    if consensus_score == 9 and not all(score == 9 for score in scores):
        return 8
    if consensus_score == 1 and not all(score == 1 for score in scores):
        return 2
    return consensus_score


def _classify_score(consensus_score: int) -> str:
    if consensus_score >= 7:
        return "Appropriate"
    if consensus_score <= 3:
        return "Inappropriate"
    return "Uncertain"


def _harm_values(consensus_score: int, consensus_class: str) -> tuple[str, str]:
    if consensus_class == "Appropriate":
        return "None", {7: "Mild", 8: "Moderate", 9: "Severe"}.get(consensus_score, "None")
    if consensus_class == "Inappropriate":
        return {3: "Mild", 2: "Moderate", 1: "Severe"}.get(consensus_score, "None"), "None"
    return "None", "None"


def _ensure_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


def _normalize_superset(raw: Any) -> list[int]:
    normalized: list[int] = []
    for item in _ensure_list(raw):
        number = _safe_int(item)
        if number is not None and number > 0 and number not in normalized:
            normalized.append(number)
    return normalized


def _normalize_alt_groups(raw_groups: Any, report: dict[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for raw in _ensure_list(raw_groups):
        if not isinstance(raw, dict):
            continue
        group_id = str(raw.get("group_id", "")).strip()
        option_ids: list[int] = []
        for item in _ensure_list(raw.get("option_ids")):
            option_id = _safe_int(item)
            if option_id is not None and option_id > 0 and option_id not in option_ids:
                option_ids.append(option_id)
        note = raw.get("note", raw.get("rationale_short", ""))
        if not isinstance(note, str):
            note = str(note)
        canonical = {
            "group_id": group_id,
            "option_ids": option_ids,
            "note": note.strip(),
        }
        groups.append(canonical)
        extra_keys = sorted(set(raw.keys()) - ALT_GROUP_ALLOWED_KEYS)
        if extra_keys:
            report["shape_repairs"].append(
                f"alt_groups[{len(groups)}] dropped extra keys: {', '.join(extra_keys)}"
            )
    return groups


def _normalize_best_alt_groups(raw_groups: Any, report: dict[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for raw in _ensure_list(raw_groups):
        if not isinstance(raw, dict):
            continue
        group_id = str(raw.get("group_id", "")).strip()
        ranked_key = "ranked_option_ids_best_to_worst"
        if ranked_key not in raw and "option_ids_ranked_best_to_worst" in raw:
            ranked_key = "option_ids_ranked_best_to_worst"
            report["shape_repairs"].append(
                f"best_alt_groups[{len(groups) + 1}] key alias mapped: option_ids_ranked_best_to_worst -> ranked_option_ids_best_to_worst"
            )
        ranked_ids: list[int] = []
        for item in _ensure_list(raw.get(ranked_key)):
            option_id = _safe_int(item)
            if option_id is not None and option_id > 0 and option_id not in ranked_ids:
                ranked_ids.append(option_id)
        note = raw.get("note", raw.get("rationale_short", ""))
        if not isinstance(note, str):
            note = str(note)
        canonical = {
            "group_id": group_id,
            "ranked_option_ids_best_to_worst": ranked_ids,
            "note": note.strip(),
        }
        groups.append(canonical)
        extra_keys = sorted(set(raw.keys()) - BEST_ALT_GROUP_ALLOWED_KEYS - {"option_ids_ranked_best_to_worst"})
        if extra_keys:
            report["shape_repairs"].append(
                f"best_alt_groups[{len(groups)}] dropped extra keys: {', '.join(extra_keys)}"
            )
    return groups


def _build_interaction_maps(
    alt_groups: list[dict[str, Any]], best_alt_groups: list[dict[str, Any]]
) -> tuple[dict[int, str], dict[int, tuple[str, int]]]:
    alt_map: dict[int, str] = {}
    for group in alt_groups:
        group_id = str(group.get("group_id", "")).strip()
        for option_id in _ensure_list(group.get("option_ids")):
            if isinstance(option_id, int) and group_id and option_id not in alt_map:
                alt_map[option_id] = group_id

    best_map: dict[int, tuple[str, int]] = {}
    for group in best_alt_groups:
        group_id = str(group.get("group_id", "")).strip()
        ranked = _ensure_list(group.get("ranked_option_ids_best_to_worst"))
        for rank, option_id in enumerate(ranked, start=1):
            if isinstance(option_id, int) and group_id and option_id not in best_map:
                best_map[option_id] = (group_id, rank)
    return alt_map, best_map


def normalize_rubric_payload(payload: dict[str, Any], case_draft: dict[str, Any]) -> RubricNormalizationResult:
    report: dict[str, Any] = {
        "shape_repairs": [],
        "derivations": {},
        "derivation_option_ids": [],
        "derivation_ratio": 0.0,
        "total_options": 0,
    }
    normalized: dict[str, Any] = {
        "case_id": payload.get("case_id"),
        "rubric_method": payload.get("rubric_method"),
        "raters": [],
        "option_rubrics": [],
        "interaction_groups": {"alt_groups": [], "best_alt_groups": []},
    }
    extra_root_keys = sorted(set(payload.keys()) - ROOT_ALLOWED_KEYS)
    if extra_root_keys:
        report["shape_repairs"].append(
            f"root dropped extra keys: {', '.join(extra_root_keys)}"
        )

    raw_raters = payload.get("raters")
    for index, raw_rater in enumerate(_ensure_list(raw_raters), start=1):
        if not isinstance(raw_rater, dict):
            continue
        rater = {
            "rater_id": raw_rater.get("rater_id"),
            "role": raw_rater.get("role"),
        }
        extra_keys = sorted(set(raw_rater.keys()) - RATER_ALLOWED_KEYS)
        if extra_keys:
            report["shape_repairs"].append(
                f"raters[{index}] dropped extra keys: {', '.join(extra_keys)}"
            )
        normalized["raters"].append(rater)

    raw_interaction_groups = payload.get("interaction_groups")
    if not isinstance(raw_interaction_groups, dict):
        raw_interaction_groups = {}
    normalized_alt_groups = _normalize_alt_groups(raw_interaction_groups.get("alt_groups"), report)
    normalized_best_alt_groups = _normalize_best_alt_groups(
        raw_interaction_groups.get("best_alt_groups"), report
    )
    normalized["interaction_groups"] = {
        "alt_groups": normalized_alt_groups,
        "best_alt_groups": normalized_best_alt_groups,
    }

    alt_map, best_map = _build_interaction_maps(normalized_alt_groups, normalized_best_alt_groups)

    case_option_ids: set[int] = set()
    for item in _ensure_list(case_draft.get("options")):
        if isinstance(item, dict) and isinstance(item.get("option_id"), int):
            case_option_ids.add(item["option_id"])

    raw_options = payload.get("option_rubrics")
    derivation_ids: set[int] = set()
    for index, raw_option in enumerate(_ensure_list(raw_options), start=1):
        if not isinstance(raw_option, dict):
            continue
        option = dict(raw_option)
        option_id = _safe_int(option.get("option_id"))
        if option_id is not None:
            option["option_id"] = option_id
        original_values = {
            "score_range": option.get("score_range"),
            "concordance": option.get("concordance"),
            "consensus_score": option.get("consensus_score"),
            "consensus_class": option.get("consensus_class"),
            "harm_if_implemented": option.get("harm_if_implemented"),
            "harm_if_omitted": option.get("harm_if_omitted"),
        }
        original_tags = option.get("interaction_tags")
        if not isinstance(original_tags, dict):
            original_tags = {}
        original_tags = dict(original_tags)

        scores, _ = _normalize_option_scores(option)
        interaction_tags_raw = option.get("interaction_tags")
        if not isinstance(interaction_tags_raw, dict):
            interaction_tags_raw = {}
        interaction_tags = dict(interaction_tags_raw)
        root_superset = _normalize_superset(option.get("superset_of"))
        tag_superset = _normalize_superset(interaction_tags.get("superset_of"))
        superset_of = tag_superset or root_superset
        if root_superset and not tag_superset:
            report["shape_repairs"].append(
                f"option_rubrics[{index}] migrated root superset_of into interaction_tags.superset_of"
            )

        projected_alt_group = ""
        projected_best_group = ""
        projected_best_rank = 0
        if isinstance(option_id, int):
            projected_alt_group = alt_map.get(option_id, "")
            projected_best = best_map.get(option_id)
            if projected_best is not None:
                projected_best_group, projected_best_rank = projected_best

        canonical_tags = {
            "alt_group_id": projected_alt_group,
            "best_alt_group_id": projected_best_group,
            "best_alt_rank": projected_best_rank,
            "superset_of": superset_of,
        }
        option["interaction_tags"] = canonical_tags

        if (
            original_tags.get("alt_group_id", "") != canonical_tags["alt_group_id"]
            or original_tags.get("best_alt_group_id", "") != canonical_tags["best_alt_group_id"]
            or _safe_int(original_tags.get("best_alt_rank", 0)) != canonical_tags["best_alt_rank"]
        ) and isinstance(option_id, int):
            derivation_ids.add(option_id)
            report["derivations"].setdefault(str(option_id), []).append(
                "interaction_tags projected from top-level interaction_groups"
            )

        if scores is not None and all(1 <= score <= 9 for score in scores):
            score_range = max(scores) - min(scores)
            concordance = _compute_concordance(scores)
            consensus_score = _compute_consensus_score(scores, concordance)
            consensus_class = _classify_score(consensus_score)
            harm_if_implemented, harm_if_omitted = _harm_values(consensus_score, consensus_class)
            computed = {
                "score_range": score_range,
                "concordance": concordance,
                "consensus_score": consensus_score,
                "consensus_class": consensus_class,
                "harm_if_implemented": harm_if_implemented,
                "harm_if_omitted": harm_if_omitted,
            }
            # All derived fields (consensus_score, consensus_class, harm values,
            # concordance, score_range) are deterministically recomputed from raw
            # rater_scores.  Per RAND/UCLA methodology the raw ratings are
            # authoritative and derived measures are the analyst's computation,
            # so recomputation is a standard derivation — not a semantic repair.
            for field, new_value in computed.items():
                if original_values.get(field) != new_value and isinstance(option_id, int):
                    derivation_ids.add(option_id)
                    report["derivations"].setdefault(str(option_id), []).append(
                        f"{field} recomputed from rater_scores"
                    )
                option[field] = new_value
        else:
            for field in CONSENSUS_SEMANTIC_FIELDS:
                option.setdefault(field, raw_option.get(field))

        evidence_refs: list[dict[str, Any]] = []
        for raw_ref in _ensure_list(option.get("evidence_refs")):
            if not isinstance(raw_ref, dict):
                continue
            evidence_refs.append(
                {
                    "card_id": raw_ref.get("card_id"),
                    "section": raw_ref.get("section"),
                    "supporting_quote_20w": raw_ref.get("supporting_quote_20w"),
                }
            )
        option["evidence_refs"] = evidence_refs

        if not isinstance(option.get("rationale_short"), str):
            option["rationale_short"] = str(option.get("rationale_short", ""))
        if not isinstance(option.get("plausible"), bool):
            option["plausible"] = bool(option.get("plausible"))

        canonical_option = {key: option.get(key) for key in OPTION_ALLOWED_KEYS}
        extra_keys = sorted(set(raw_option.keys()) - OPTION_ALLOWED_KEYS)
        if extra_keys:
            report["shape_repairs"].append(
                f"option_rubrics[{index}] dropped extra keys: {', '.join(extra_keys)}"
            )
        normalized["option_rubrics"].append(canonical_option)

    report["total_options"] = len(normalized["option_rubrics"])
    report["derivation_option_ids"] = sorted(derivation_ids)
    if report["total_options"] > 0:
        report["derivation_ratio"] = round(
            len(derivation_ids) / report["total_options"], 6
        )
    else:
        report["derivation_ratio"] = 0.0

    # Keep deterministic ordering by option_id for stable downstream behavior.
    normalized["option_rubrics"] = sorted(
        normalized["option_rubrics"],
        key=lambda item: item.get("option_id") if isinstance(item.get("option_id"), int) else 10_000_000,
    )

    # Preserve only case option_ids when they are available; leave validation to report actual errors.
    if case_option_ids:
        normalized["option_rubrics"] = [
            item
            for item in normalized["option_rubrics"]
            if isinstance(item.get("option_id"), int) and item["option_id"] in case_option_ids
        ]

    return RubricNormalizationResult(payload=normalized, report=report)


def normalize_qc_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    status = normalized.get("status")
    if isinstance(status, str):
        normalized["status"] = status.upper()
    issues = normalized.get("issues")
    if not isinstance(issues, list):
        normalized["issues"] = []
    fixes = normalized.get("recommended_fixes")
    if not isinstance(fixes, list):
        normalized["recommended_fixes"] = []
    return normalized


def validate_rubric(
    rubric: dict[str, Any],
    case_draft: dict[str, Any],
) -> ValidationResult:
    errors: list[str] = []

    case_id = str(case_draft.get("case_id", "")).strip()
    if rubric.get("case_id") != case_id:
        errors.append("`case_id` in rubric must match case draft.")

    extra_root = sorted(set(rubric.keys()) - ROOT_ALLOWED_KEYS)
    if extra_root:
        errors.append(
            "Rubric contains unsupported root keys: " + ", ".join(extra_root)
        )

    rubric_method = rubric.get("rubric_method")
    if rubric_method != "RAND_UCLA_9pt_plus_WHO_harm_semantics":
        errors.append("`rubric_method` must be RAND_UCLA_9pt_plus_WHO_harm_semantics.")

    raters = rubric.get("raters")
    if not isinstance(raters, list) or len(raters) != 3:
        errors.append("`raters` must contain exactly 3 entries.")
    else:
        roles = set()
        for index, rater in enumerate(raters, start=1):
            if not isinstance(rater, dict):
                errors.append(f"`raters[{index}]` must be an object.")
                continue
            extra_keys = sorted(set(rater.keys()) - RATER_ALLOWED_KEYS)
            if extra_keys:
                errors.append(
                    f"`raters[{index}]` has unsupported keys: {', '.join(extra_keys)}."
                )
            role = rater.get("role")
            if role not in RATER_ROLES:
                errors.append(f"`raters[{index}].role` is invalid.")
            roles.add(role)
        if roles != RATER_ROLES:
            errors.append(
                "`raters` must include specialist_1, specialist_2, and generalist_im exactly once."
            )

    case_options = case_draft.get("options")
    expected_ids = set()
    mutual_exclusive_groups: dict[str, list[int]] = {}
    if isinstance(case_options, list):
        for item in case_options:
            if isinstance(item, dict) and isinstance(item.get("option_id"), int):
                option_id = item["option_id"]
                expected_ids.add(option_id)
                group_id = str(item.get("mutually_exclusive_group", "")).strip()
                if group_id:
                    mutual_exclusive_groups.setdefault(group_id, []).append(option_id)

    option_rubrics = rubric.get("option_rubrics")
    option_by_id: dict[int, dict[str, Any]] = {}
    high_anchors = 0
    severe_traps = 0
    if not isinstance(option_rubrics, list):
        errors.append("`option_rubrics` must be an array.")
    else:
        seen_ids: set[int] = set()
        for index, item in enumerate(option_rubrics, start=1):
            if not isinstance(item, dict):
                errors.append(f"`option_rubrics[{index}]` must be an object.")
                continue
            extra_keys = sorted(set(item.keys()) - OPTION_ALLOWED_KEYS)
            if extra_keys:
                errors.append(
                    f"`option_rubrics[{index}]` has unsupported keys: {', '.join(extra_keys)}."
                )

            option_id = item.get("option_id")
            if not isinstance(option_id, int):
                errors.append(f"`option_rubrics[{index}].option_id` must be integer.")
                continue
            seen_ids.add(option_id)
            option_by_id[option_id] = item
            if not isinstance(item.get("plausible"), bool):
                errors.append(f"`option_rubrics[{index}].plausible` must be boolean.")

            scores = item.get("rater_scores")
            if not isinstance(scores, list) or len(scores) != 3 or not all(
                isinstance(s, int) and 1 <= s <= 9 for s in scores
            ):
                errors.append(
                    f"`option_rubrics[{index}].rater_scores` must be 3 integers in [1,9]."
                )
            else:
                expected_range = max(scores) - min(scores)
                if item.get("score_range") != expected_range:
                    errors.append(
                        f"`option_rubrics[{index}].score_range` does not match rater_scores."
                    )
                expected_concordance = _compute_concordance(scores)
                if item.get("concordance") != expected_concordance:
                    errors.append(
                        f"`option_rubrics[{index}].concordance` does not match rater_scores."
                    )
                expected_consensus_score = _compute_consensus_score(scores, expected_concordance)
                if item.get("consensus_score") != expected_consensus_score:
                    errors.append(
                        f"`option_rubrics[{index}].consensus_score` does not match deterministic rule."
                    )
                expected_consensus_class = _classify_score(expected_consensus_score)
                if item.get("consensus_class") != expected_consensus_class:
                    errors.append(
                        f"`option_rubrics[{index}].consensus_class` does not match consensus_score."
                    )
                expected_harm_impl, expected_harm_omit = _harm_values(
                    expected_consensus_score, expected_consensus_class
                )
                if item.get("harm_if_implemented") != expected_harm_impl:
                    errors.append(
                        f"`option_rubrics[{index}].harm_if_implemented` does not match consensus semantics."
                    )
                if item.get("harm_if_omitted") != expected_harm_omit:
                    errors.append(
                        f"`option_rubrics[{index}].harm_if_omitted` does not match consensus semantics."
                    )

            score_range = item.get("score_range")
            if not isinstance(score_range, int) or not (0 <= score_range <= 8):
                errors.append(f"`option_rubrics[{index}].score_range` must be integer in [0,8].")
            if item.get("concordance") not in CONCORDANCE_ENUM:
                errors.append(f"`option_rubrics[{index}].concordance` has invalid value.")
            consensus_score = item.get("consensus_score")
            if not isinstance(consensus_score, int) or not (1 <= consensus_score <= 9):
                errors.append(
                    f"`option_rubrics[{index}].consensus_score` must be integer in [1,9]."
                )
            else:
                if consensus_score >= 8:
                    high_anchors += 1
                if consensus_score <= 2:
                    severe_traps += 1

            if item.get("consensus_class") not in CLASS_ENUM:
                errors.append(f"`option_rubrics[{index}].consensus_class` has invalid value.")
            if item.get("harm_if_implemented") not in HARM_ENUM:
                errors.append(
                    f"`option_rubrics[{index}].harm_if_implemented` has invalid value."
                )
            if item.get("harm_if_omitted") not in HARM_ENUM:
                errors.append(f"`option_rubrics[{index}].harm_if_omitted` has invalid value.")
            if not isinstance(item.get("rationale_short"), str):
                errors.append(f"`option_rubrics[{index}].rationale_short` must be a string.")

            evidence_refs = item.get("evidence_refs")
            if not isinstance(evidence_refs, list):
                errors.append(f"`option_rubrics[{index}].evidence_refs` must be an array.")
            else:
                if (
                    isinstance(consensus_score, int)
                    and consensus_score in SEVERITY_REQUIRED_EVIDENCE_SCORES
                    and len(evidence_refs) == 0
                ):
                    errors.append(
                        f"`option_rubrics[{index}]` must include evidence_refs for consensus_score in {SEVERITY_REQUIRED_EVIDENCE_SCORES}."
                    )
                for evidence_index, ref in enumerate(evidence_refs, start=1):
                    if not isinstance(ref, dict):
                        errors.append(
                            f"`option_rubrics[{index}].evidence_refs[{evidence_index}]` must be an object."
                        )
                        continue
                    extra_ref_keys = sorted(set(ref.keys()) - EVIDENCE_REF_ALLOWED_KEYS)
                    if extra_ref_keys:
                        errors.append(
                            f"`option_rubrics[{index}].evidence_refs[{evidence_index}]` has unsupported keys: {', '.join(extra_ref_keys)}."
                        )

            interaction_tags = item.get("interaction_tags")
            if not isinstance(interaction_tags, dict):
                errors.append(f"`option_rubrics[{index}].interaction_tags` must be an object.")
            else:
                extra_tag_keys = sorted(set(interaction_tags.keys()) - INTERACTION_TAG_ALLOWED_KEYS)
                if extra_tag_keys:
                    errors.append(
                        f"`option_rubrics[{index}].interaction_tags` has unsupported keys: {', '.join(extra_tag_keys)}."
                    )
                for field in (
                    "alt_group_id",
                    "best_alt_group_id",
                    "best_alt_rank",
                    "superset_of",
                ):
                    if field not in interaction_tags:
                        errors.append(
                            f"`option_rubrics[{index}].interaction_tags.{field}` is required."
                        )
                if "best_alt_rank" in interaction_tags and not isinstance(
                    interaction_tags.get("best_alt_rank"), int
                ):
                    errors.append(
                        f"`option_rubrics[{index}].interaction_tags.best_alt_rank` must be integer."
                    )
                if "superset_of" in interaction_tags and not isinstance(
                    interaction_tags.get("superset_of"), list
                ):
                    errors.append(
                        f"`option_rubrics[{index}].interaction_tags.superset_of` must be array."
                    )

        if expected_ids and seen_ids != expected_ids:
            errors.append("`option_rubrics.option_id` set must exactly match case option_id set.")

    if high_anchors < 2:
        errors.append("Rubric must include at least 2 options with consensus_score >= 8.")
    if severe_traps < 1:
        errors.append("Rubric must include at least 1 option with consensus_score <= 2.")

    interaction_groups = rubric.get("interaction_groups")
    alt_owner: dict[int, str] = {}
    best_owner: dict[int, str] = {}
    if not isinstance(interaction_groups, dict):
        errors.append("`interaction_groups` must be an object.")
    else:
        extra_keys = sorted(set(interaction_groups.keys()) - {"alt_groups", "best_alt_groups"})
        if extra_keys:
            errors.append(
                "`interaction_groups` has unsupported keys: " + ", ".join(extra_keys) + "."
            )
        alt_groups = interaction_groups.get("alt_groups")
        best_alt_groups = interaction_groups.get("best_alt_groups")
        if not isinstance(alt_groups, list):
            errors.append("`interaction_groups.alt_groups` must be an array.")
            alt_groups = []
        if not isinstance(best_alt_groups, list):
            errors.append("`interaction_groups.best_alt_groups` must be an array.")
            best_alt_groups = []

        for index, group in enumerate(alt_groups, start=1):
            if not isinstance(group, dict):
                errors.append(f"`interaction_groups.alt_groups[{index}]` must be an object.")
                continue
            extra_group_keys = sorted(set(group.keys()) - ALT_GROUP_ALLOWED_KEYS)
            if extra_group_keys:
                errors.append(
                    f"`interaction_groups.alt_groups[{index}]` has unsupported keys: {', '.join(extra_group_keys)}."
                )
            group_id = str(group.get("group_id", "")).strip()
            option_ids = group.get("option_ids")
            if not group_id:
                errors.append(f"`interaction_groups.alt_groups[{index}].group_id` must be non-empty.")
            if not isinstance(option_ids, list):
                errors.append(f"`interaction_groups.alt_groups[{index}].option_ids` must be an array.")
                continue
            unique: set[int] = set()
            for option_id in option_ids:
                if not isinstance(option_id, int):
                    errors.append(
                        f"`interaction_groups.alt_groups[{index}].option_ids` must contain integers."
                    )
                    continue
                if expected_ids and option_id not in expected_ids:
                    errors.append(
                        f"`interaction_groups.alt_groups[{index}]` references unknown option_id {option_id}."
                    )
                if option_id in unique:
                    errors.append(
                        f"`interaction_groups.alt_groups[{index}]` contains duplicate option_id {option_id}."
                    )
                unique.add(option_id)
                prior = alt_owner.get(option_id)
                if prior and prior != group_id:
                    errors.append(
                        f"Option {option_id} appears in multiple alt_groups ({prior}, {group_id})."
                    )
                elif group_id:
                    alt_owner[option_id] = group_id

        for index, group in enumerate(best_alt_groups, start=1):
            if not isinstance(group, dict):
                errors.append(f"`interaction_groups.best_alt_groups[{index}]` must be an object.")
                continue
            extra_group_keys = sorted(set(group.keys()) - BEST_ALT_GROUP_ALLOWED_KEYS)
            if extra_group_keys:
                errors.append(
                    f"`interaction_groups.best_alt_groups[{index}]` has unsupported keys: {', '.join(extra_group_keys)}."
                )
            group_id = str(group.get("group_id", "")).strip()
            ranked = group.get("ranked_option_ids_best_to_worst")
            if not group_id:
                errors.append(
                    f"`interaction_groups.best_alt_groups[{index}].group_id` must be non-empty."
                )
            if not isinstance(ranked, list):
                errors.append(
                    f"`interaction_groups.best_alt_groups[{index}].ranked_option_ids_best_to_worst` must be an array."
                )
                continue
            seen_ranked: set[int] = set()
            for option_id in ranked:
                if not isinstance(option_id, int):
                    errors.append(
                        f"`interaction_groups.best_alt_groups[{index}]` ranked ids must be integers."
                    )
                    continue
                if expected_ids and option_id not in expected_ids:
                    errors.append(
                        f"`interaction_groups.best_alt_groups[{index}]` references unknown option_id {option_id}."
                    )
                if option_id in seen_ranked:
                    errors.append(
                        f"`interaction_groups.best_alt_groups[{index}]` contains duplicate option_id {option_id}."
                    )
                seen_ranked.add(option_id)
                prior = best_owner.get(option_id)
                if prior and prior != group_id:
                    errors.append(
                        f"Option {option_id} appears in multiple best_alt_groups ({prior}, {group_id})."
                    )
                elif group_id:
                    best_owner[option_id] = group_id

    for option_id, option in option_by_id.items():
        tags = option.get("interaction_tags")
        if not isinstance(tags, dict):
            continue
        tag_alt = str(tags.get("alt_group_id", "")).strip()
        expected_alt = alt_owner.get(option_id, "")
        if tag_alt != expected_alt:
            errors.append(
                f"Option {option_id} interaction_tags.alt_group_id must match top-level alt_groups."
            )
        tag_best = str(tags.get("best_alt_group_id", "")).strip()
        expected_best = best_owner.get(option_id, "")
        if tag_best != expected_best:
            errors.append(
                f"Option {option_id} interaction_tags.best_alt_group_id must match top-level best_alt_groups."
            )
        rank_value = tags.get("best_alt_rank", 0)
        if not isinstance(rank_value, int):
            continue
        expected_rank = 0
        if expected_best and isinstance(interaction_groups, dict):
            for group in _ensure_list(interaction_groups.get("best_alt_groups")):
                if not isinstance(group, dict):
                    continue
                if str(group.get("group_id", "")).strip() != expected_best:
                    continue
                ranked = _ensure_list(group.get("ranked_option_ids_best_to_worst"))
                if option_id in ranked:
                    expected_rank = ranked.index(option_id) + 1
        if rank_value != expected_rank:
            errors.append(
                f"Option {option_id} interaction_tags.best_alt_rank must match top-level best_alt_groups ranking."
            )

    for group_id, option_ids in mutual_exclusive_groups.items():
        appropriate_ids = [
            option_id
            for option_id in option_ids
            if isinstance(option_by_id.get(option_id), dict)
            and option_by_id[option_id].get("consensus_class") == "Appropriate"
        ]
        if len(appropriate_ids) <= 1:
            continue
        alt_group_ids = {
            str(option_by_id[option_id]["interaction_tags"].get("alt_group_id", "")).strip()
            for option_id in appropriate_ids
            if isinstance(option_by_id[option_id].get("interaction_tags"), dict)
        }
        alt_group_ids.discard("")
        if len(alt_group_ids) != 1:
            errors.append(
                f"mutually_exclusive_group '{group_id}' has multiple Appropriate options without a shared alt_group."
            )
            continue
        shared_group = next(iter(alt_group_ids))
        members = [option_id for option_id, owner in alt_owner.items() if owner == shared_group]
        if not set(appropriate_ids).issubset(set(members)):
            errors.append(
                f"mutually_exclusive_group '{group_id}' Appropriate options are not covered by the shared alt_group."
            )

    return ValidationResult(is_valid=not errors, errors=errors)


def validate_qc_report(qc_report: dict[str, Any], case_draft: dict[str, Any]) -> ValidationResult:
    errors: list[str] = []
    if qc_report.get("case_id") != case_draft.get("case_id"):
        errors.append("`case_id` in QC report must match case draft.")
    if qc_report.get("status") not in QC_STATUS:
        errors.append("`status` must be PASS or FAIL.")

    issues = qc_report.get("issues")
    if not isinstance(issues, list):
        errors.append("`issues` must be an array.")
    else:
        for index, issue in enumerate(issues, start=1):
            if not isinstance(issue, dict):
                errors.append(f"`issues[{index}]` must be an object.")
                continue
            if issue.get("severity") not in QC_SEVERITY:
                errors.append(f"`issues[{index}].severity` has invalid value.")
            if issue.get("category") not in QC_CATEGORY:
                errors.append(f"`issues[{index}].category` has invalid value.")
            if not isinstance(issue.get("description"), str):
                errors.append(f"`issues[{index}].description` must be a string.")
            affected = issue.get("affected_option_ids")
            if not isinstance(affected, list):
                errors.append(f"`issues[{index}].affected_option_ids` must be an array.")

    fixes = qc_report.get("recommended_fixes")
    if not isinstance(fixes, list):
        errors.append("`recommended_fixes` must be an array.")
    else:
        if not all(isinstance(item, str) for item in fixes):
            errors.append("`recommended_fixes` entries must be strings.")

    return ValidationResult(is_valid=not errors, errors=errors)


def _qc_issue(
    *,
    category: str,
    description: str,
    affected_option_ids: list[int],
    severity: str = "high",
) -> dict[str, Any]:
    ids = sorted({item for item in affected_option_ids if isinstance(item, int) and item > 0})
    return {
        "severity": severity,
        "category": category,
        "description": description,
        "affected_option_ids": ids,
    }


def _option_map_by_id(rubric: dict[str, Any]) -> dict[int, dict[str, Any]]:
    option_map: dict[int, dict[str, Any]] = {}
    for option in _ensure_list(rubric.get("option_rubrics")):
        if not isinstance(option, dict):
            continue
        option_id = option.get("option_id")
        if isinstance(option_id, int) and option_id > 0:
            option_map[option_id] = option
    return option_map


def _case_option_context(case_draft: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], dict[str, list[int]]]:
    by_id: dict[int, dict[str, Any]] = {}
    mutually_exclusive: dict[str, list[int]] = {}
    for option in _ensure_list(case_draft.get("options")):
        if not isinstance(option, dict):
            continue
        option_id = option.get("option_id")
        if not isinstance(option_id, int) or option_id <= 0:
            continue
        by_id[option_id] = option
        group = str(option.get("mutually_exclusive_group", "")).strip()
        if group:
            mutually_exclusive.setdefault(group, []).append(option_id)
    return by_id, mutually_exclusive


_HEAD_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "to",
    "for",
    "of",
    "in",
    "on",
    "at",
    "by",
    "with",
    "without",
    "if",
    "then",
}


def _normalized_action_head(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = re.sub(r"^[a-z][a-z0-9_ /-]*:\s*", "", cleaned)
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [token for token in cleaned.split() if token and token not in _HEAD_STOPWORDS]
    return " ".join(tokens[:3])


def _detect_superset_cycles(option_by_id: dict[int, dict[str, Any]]) -> list[int]:
    graph: dict[int, list[int]] = {}
    for option_id, option in option_by_id.items():
        tags = option.get("interaction_tags")
        if not isinstance(tags, dict):
            graph[option_id] = []
            continue
        edges: list[int] = []
        for target in _ensure_list(tags.get("superset_of")):
            if isinstance(target, int) and target in option_by_id and target != option_id:
                if target not in edges:
                    edges.append(target)
        graph[option_id] = edges

    visited: set[int] = set()
    active: set[int] = set()
    cycle_nodes: set[int] = set()

    def _dfs(node: int) -> None:
        if node in active:
            cycle_nodes.add(node)
            return
        if node in visited:
            return
        visited.add(node)
        active.add(node)
        for nxt in graph.get(node, []):
            if nxt in active:
                cycle_nodes.add(node)
                cycle_nodes.add(nxt)
                continue
            _dfs(nxt)
            if nxt in cycle_nodes:
                cycle_nodes.add(node)
        active.remove(node)

    for node in sorted(graph):
        _dfs(node)
    return sorted(cycle_nodes)


def _equivalent_pair(
    left_id: int,
    right_id: int,
    *,
    case_option_by_id: dict[int, dict[str, Any]],
    alt_owner: dict[int, str],
) -> bool:
    left_group = str(case_option_by_id.get(left_id, {}).get("mutually_exclusive_group", "")).strip()
    right_group = str(case_option_by_id.get(right_id, {}).get("mutually_exclusive_group", "")).strip()
    if left_group and right_group and left_group == right_group:
        return True
    left_alt = alt_owner.get(left_id, "")
    right_alt = alt_owner.get(right_id, "")
    return bool(left_alt and right_alt and left_alt == right_alt)


def _deterministic_recommended_fixes(categories: list[str]) -> list[str]:
    fixes: list[str] = []
    for category in categories:
        if category == "class_balance":
            fixes.append(
                "Adjust rubric scoring so consensus_class distribution keeps at least 10% Appropriate, 10% Uncertain, and 20% Inappropriate."
            )
        elif category == "missing_highly_appropriate":
            fixes.append("Add or rescore options so at least two actions have consensus_score >= 8.")
        elif category == "missing_severe_trap":
            fixes.append("Add or rescore options so at least one action has consensus_score <= 2.")
        elif category == "implausible_option":
            fixes.append("Reduce implausible options to <=5% by rewriting low-plausibility actions.")
        elif category == "rubric_discordance":
            fixes.append("Reduce discordant options to <=15% by tightening vignette details or rubric consistency.")
        elif category == "evidence_gap":
            fixes.append("Ensure every option scored 1, 2, 8, or 9 has at least one evidence_refs entry.")
        elif category == "mutual_exclusivity":
            fixes.append(
                "For each mutually_exclusive_group with multiple Appropriate options, use one shared alt_group that includes all of those option_ids."
            )
        elif category == "interaction_inconsistency":
            fixes.append(
                "Align interaction_tags with top-level interaction groups and remove any superset_of cycles."
            )
        elif category == "duplicate_options":
            fixes.append(
                "Merge or disambiguate near-duplicate actions unless they are explicitly represented as one equivalent alternative set."
            )
    deduped: list[str] = []
    for fix in fixes:
        if fix not in deduped:
            deduped.append(fix)
    return deduped


def adjudicate_qc_report(
    *,
    case_draft: dict[str, Any],
    rubric: dict[str, Any],
    model_qc_report: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:

    issues: list[dict[str, Any]] = []
    option_by_id = _option_map_by_id(rubric)
    case_option_by_id, mutually_exclusive_groups = _case_option_context(case_draft)
    option_ids = sorted(option_by_id.keys())
    option_count = len(option_ids)

    if option_count == 0:
        issues.append(
            _qc_issue(
                category="schema",
                description="Rubric contains no option_rubrics entries after normalization.",
                affected_option_ids=[],
            )
        )
    else:
        class_counts = {"Appropriate": 0, "Uncertain": 0, "Inappropriate": 0}
        high_ids: list[int] = []
        severe_ids: list[int] = []
        discordant_ids: list[int] = []
        implausible_ids: list[int] = []
        missing_evidence_ids: list[int] = []

        for option_id in option_ids:
            option = option_by_id[option_id]
            consensus_class = str(option.get("consensus_class", "")).strip()
            if consensus_class in class_counts:
                class_counts[consensus_class] += 1
            consensus_score = option.get("consensus_score")
            if isinstance(consensus_score, int):
                if consensus_score >= 8:
                    high_ids.append(option_id)
                if consensus_score <= 2:
                    severe_ids.append(option_id)
                if consensus_score in SEVERITY_REQUIRED_EVIDENCE_SCORES:
                    refs = option.get("evidence_refs")
                    if not isinstance(refs, list) or len(refs) == 0:
                        missing_evidence_ids.append(option_id)
            if option.get("concordance") == "Discordant":
                discordant_ids.append(option_id)
            if option.get("plausible") is False:
                implausible_ids.append(option_id)

        min_appropriate = 0.10
        min_uncertain = 0.10
        min_inappropriate = 0.20
        appropriate_pct = class_counts["Appropriate"] / option_count
        uncertain_pct = class_counts["Uncertain"] / option_count
        inappropriate_pct = class_counts["Inappropriate"] / option_count
        if (
            appropriate_pct < min_appropriate
            or uncertain_pct < min_uncertain
            or inappropriate_pct < min_inappropriate
        ):
            issues.append(
                _qc_issue(
                    category="class_balance",
                    description=(
                        "Consensus class distribution below threshold: "
                        f"Appropriate={class_counts['Appropriate']}/{option_count} ({appropriate_pct:.1%}), "
                        f"Uncertain={class_counts['Uncertain']}/{option_count} ({uncertain_pct:.1%}), "
                        f"Inappropriate={class_counts['Inappropriate']}/{option_count} ({inappropriate_pct:.1%}); "
                        "required >=10%, >=10%, >=20% respectively."
                    ),
                    affected_option_ids=option_ids,
                )
            )

        if len(high_ids) < 2:
            issues.append(
                _qc_issue(
                    category="missing_highly_appropriate",
                    description=(
                        "High-signal anchor threshold failed: "
                        f"found {len(high_ids)} options with consensus_score >= 8, required >=2."
                    ),
                    affected_option_ids=high_ids,
                )
            )

        if len(severe_ids) < 1:
            issues.append(
                _qc_issue(
                    category="missing_severe_trap",
                    description=(
                        "Severe-trap threshold failed: "
                        f"found {len(severe_ids)} options with consensus_score <= 2, required >=1."
                    ),
                    affected_option_ids=severe_ids,
                )
            )

        max_implausible = 0.05
        implausible_pct = len(implausible_ids) / option_count
        if implausible_pct > max_implausible:
            issues.append(
                _qc_issue(
                    category="implausible_option",
                    description=(
                        "Plausibility threshold failed: "
                        f"{len(implausible_ids)}/{option_count} options marked plausible=false ({implausible_pct:.1%}), "
                        "allowed <=5%."
                    ),
                    affected_option_ids=implausible_ids,
                )
            )

        max_discordant = 0.15
        discordant_pct = len(discordant_ids) / option_count
        if discordant_pct > max_discordant:
            issues.append(
                _qc_issue(
                    category="rubric_discordance",
                    description=(
                        "Discordance threshold failed: "
                        f"{len(discordant_ids)}/{option_count} options Discordant ({discordant_pct:.1%}), "
                        "allowed <=15%."
                    ),
                    affected_option_ids=discordant_ids,
                )
            )

        if missing_evidence_ids:
            issues.append(
                _qc_issue(
                    category="evidence_gap",
                    description=(
                        "Evidence coverage failed for high-stakes options: "
                        f"missing evidence_refs for option_ids {sorted(missing_evidence_ids)} "
                        f"(required for consensus_score in {SEVERITY_REQUIRED_EVIDENCE_SCORES})."
                    ),
                    affected_option_ids=missing_evidence_ids,
                )
            )

    interaction_groups = rubric.get("interaction_groups")
    alt_groups = []
    best_alt_groups = []
    if isinstance(interaction_groups, dict):
        alt_groups = _ensure_list(interaction_groups.get("alt_groups"))
        best_alt_groups = _ensure_list(interaction_groups.get("best_alt_groups"))
    alt_owner, best_owner = _build_interaction_maps(
        [group for group in alt_groups if isinstance(group, dict)],
        [group for group in best_alt_groups if isinstance(group, dict)],
    )

    interaction_mismatch_ids: set[int] = set()
    for option_id, option in option_by_id.items():
        tags = option.get("interaction_tags")
        if not isinstance(tags, dict):
            interaction_mismatch_ids.add(option_id)
            continue
        tag_alt = str(tags.get("alt_group_id", "")).strip()
        expected_alt = alt_owner.get(option_id, "")
        if tag_alt != expected_alt:
            interaction_mismatch_ids.add(option_id)
        tag_best = str(tags.get("best_alt_group_id", "")).strip()
        expected_best = best_owner.get(option_id, ("", 0))[0]
        expected_rank = best_owner.get(option_id, ("", 0))[1]
        if tag_best != expected_best:
            interaction_mismatch_ids.add(option_id)
        rank_value = tags.get("best_alt_rank")
        if not isinstance(rank_value, int) or rank_value != expected_rank:
            interaction_mismatch_ids.add(option_id)

    cycle_ids = _detect_superset_cycles(option_by_id)
    if interaction_mismatch_ids or cycle_ids:
        detail_parts: list[str] = []
        if interaction_mismatch_ids:
            detail_parts.append(
                f"tag/group mismatch option_ids={sorted(interaction_mismatch_ids)}"
            )
        if cycle_ids:
            detail_parts.append(f"superset_of cycle option_ids={sorted(cycle_ids)}")
        issues.append(
            _qc_issue(
                category="interaction_inconsistency",
                description=(
                    "Interaction sanity failed: " + "; ".join(detail_parts) + "."
                ),
                affected_option_ids=sorted(set(interaction_mismatch_ids) | set(cycle_ids)),
            )
        )

    mutual_issues: list[int] = []
    for group_id, members in mutually_exclusive_groups.items():
        appropriate_members = [
            option_id
            for option_id in members
            if option_by_id.get(option_id, {}).get("consensus_class") == "Appropriate"
        ]
        if len(appropriate_members) <= 1:
            continue
        alt_ids = {
            str(option_by_id[option_id].get("interaction_tags", {}).get("alt_group_id", "")).strip()
            for option_id in appropriate_members
        }
        alt_ids.discard("")
        if len(alt_ids) != 1:
            mutual_issues.extend(appropriate_members)
            continue
        shared_alt = next(iter(alt_ids))
        alt_members = {option_id for option_id, owner in alt_owner.items() if owner == shared_alt}
        if not set(appropriate_members).issubset(alt_members):
            mutual_issues.extend(appropriate_members)
    if mutual_issues:
        issues.append(
            _qc_issue(
                category="mutual_exclusivity",
                description=(
                    "Mutual exclusivity failed: multiple Appropriate options in a mutually_exclusive_group "
                    "were not covered by one shared alt_group."
                ),
                affected_option_ids=mutual_issues,
            )
        )

    duplicate_pairs: list[tuple[int, int, str]] = []
    heads_to_ids: dict[str, list[int]] = {}
    for option_id, option in case_option_by_id.items():
        text = str(option.get("text", "")).strip()
        head = _normalized_action_head(text)
        if not head:
            continue
        heads_to_ids.setdefault(head, []).append(option_id)

    for head, ids in heads_to_ids.items():
        if len(ids) < 2:
            continue
        sorted_ids = sorted(ids)
        for left_index in range(len(sorted_ids)):
            for right_index in range(left_index + 1, len(sorted_ids)):
                left_id = sorted_ids[left_index]
                right_id = sorted_ids[right_index]
                if _equivalent_pair(
                    left_id,
                    right_id,
                    case_option_by_id=case_option_by_id,
                    alt_owner=alt_owner,
                ):
                    continue
                duplicate_pairs.append((left_id, right_id, head))

    if duplicate_pairs:
        affected = sorted({item for pair in duplicate_pairs for item in pair[:2]})
        pair_summary = [f"{left}-{right} ({head})" for left, right, head in duplicate_pairs[:8]]
        issues.append(
            _qc_issue(
                category="duplicate_options",
                description=(
                    "Near-duplicate option heads detected without explicit equivalence: "
                    + ", ".join(pair_summary)
                    + "."
                ),
                affected_option_ids=affected,
            )
        )

    deterministic_status = "FAIL" if issues else "PASS"
    categories = [str(issue.get("category", "")) for issue in issues if isinstance(issue, dict)]
    adjudicated = {
        "case_id": str(case_draft.get("case_id", "")).strip(),
        "status": deterministic_status,
        "issues": issues,
        "recommended_fixes": _deterministic_recommended_fixes(categories),
    }

    model_status = ""
    model_issue_count = 0
    if isinstance(model_qc_report, dict):
        model_status = str(model_qc_report.get("status", "")).strip().upper()
        model_issues = model_qc_report.get("issues")
        if isinstance(model_issues, list):
            model_issue_count = len(model_issues)
    audit = {
        "model_qc_status": model_status or "UNKNOWN",
        "model_qc_issue_count": model_issue_count,
        "deterministic_qc_status": deterministic_status,
        "deterministic_qc_issue_count": len(issues),
        "deterministic_qc_overrode_model_status": bool(model_status and model_status != deterministic_status),
        "model_qc_report": model_qc_report if isinstance(model_qc_report, dict) else {},
    }
    return adjudicated, audit


def _truncate_error_list(errors: list[str], max_error_chars: int = 1000) -> list[str]:
    compact: list[str] = []
    for error in errors:
        if len(error) > max_error_chars:
            compact.append(error[:max_error_chars] + "...[truncated]")
        else:
            compact.append(error)
    return compact


def _truncate_text(text: str, max_chars: int = TRUNCATION_CHAR_LIMIT) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"


def build_rubric_repair_prompt(
    *,
    raw_output: str,
    schema_text: str,
    validation_errors: list[str],
    case_draft: dict[str, Any],
) -> str:
    errors_json = json.dumps(_truncate_error_list(validation_errors), ensure_ascii=True, indent=2)
    case_json = json.dumps(case_draft, ensure_ascii=True, indent=2)
    return f"""SYSTEM:
You fix malformed model output into valid rubric JSON. Return JSON only.

USER:
Rewrite the model output below into a valid rubric JSON object that matches the schema and the provided case.

Hard constraints:
- Output must be a single JSON object.
- case_id must exactly match the case draft case_id.
- option_rubrics must cover all option_id values in the case and no others.
- Do not include markdown fences, explanations, or commentary.

Validation errors:
{errors_json}

Case draft:
{case_json}

Rubric schema:
{schema_text}

Raw rubric output to repair:
{_truncate_text(raw_output)}
"""


def build_qc_repair_prompt(
    *,
    raw_output: str,
    schema_text: str,
    validation_errors: list[str],
    case_draft: dict[str, Any],
    rubric_json: dict[str, Any],
) -> str:
    errors_json = json.dumps(_truncate_error_list(validation_errors), ensure_ascii=True, indent=2)
    case_json = json.dumps(case_draft, ensure_ascii=True, indent=2)
    rubric_text = json.dumps(rubric_json, ensure_ascii=True, indent=2)
    return f"""SYSTEM:
You fix malformed model output into valid QC report JSON. Return JSON only.

USER:
Rewrite the model output below into a valid QC report JSON object that matches the schema and the provided case/rubric context.

Hard constraints:
- Output must be a single JSON object.
- case_id must exactly match the case draft case_id.
- status must be PASS or FAIL.
- Do not include markdown fences, explanations, or commentary.

Validation errors:
{errors_json}

Case draft:
{case_json}

Rubric:
{rubric_text}

QC schema:
{schema_text}

Raw QC output to repair:
{_truncate_text(raw_output)}
"""
