"""Loader for the NOHARM case manifest.

The manifest maps case IDs to guideline paths and pipeline configuration,
allowing the batch runner to iterate over all cases without manual CLI flags.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ManifestDefaults:
    mode: str = "guideline"
    eval_stratum: str = "in_library"
    target_option_count: int = 35
    provider: str = "codex"
    seed_token: str = "NOHARM-SEED-v1"


@dataclass
class CaseSpec:
    case_id: str
    specialty: str
    topic: str
    guideline_path: str | None = None
    mode: str = "guideline"
    eval_stratum: str = "in_library"
    target_option_count: int = 35
    provider: str = "codex"
    seed_token: str = "NOHARM-SEED-v1"


@dataclass
class CaseManifest:
    version: str
    defaults: ManifestDefaults
    cases: list[CaseSpec] = field(default_factory=list)


def load_case_manifest(
    path: Path,
    *,
    repo_root: Path | None = None,
    skip_missing_guidelines: bool = False,
) -> CaseManifest:
    """Parse and validate a case manifest JSON file.

    Parameters
    ----------
    path:
        Path to the JSON manifest file.
    repo_root:
        Repository root used to resolve relative guideline_path entries.
        If *None*, uses ``path.parent.parent.parent.parent`` (assumes the
        manifest lives at ``docs/eval_case_planning/``).
    skip_missing_guidelines:
        If *True*, cases whose guideline markdown has not yet been converted
        are silently excluded instead of raising a ``ValueError``.

    Returns
    -------
    CaseManifest
        Validated manifest with per-case defaults merged.

    Raises
    ------
    FileNotFoundError
        If the manifest file does not exist.
    ValueError
        On validation errors (missing required fields, duplicate case IDs,
        guideline files that do not exist on disk — unless
        *skip_missing_guidelines* is set).
    """
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest must be a JSON object, got {type(raw).__name__}")

    version = str(raw.get("version", "1.0"))

    # Parse defaults
    raw_defaults = raw.get("defaults", {})
    if not isinstance(raw_defaults, dict):
        raw_defaults = {}
    defaults = ManifestDefaults(
        mode=str(raw_defaults.get("mode", "guideline")),
        eval_stratum=str(raw_defaults.get("eval_stratum", "in_library")),
        target_option_count=int(raw_defaults.get("target_option_count", 35)),
        provider=str(raw_defaults.get("provider", "codex")),
        seed_token=str(raw_defaults.get("seed_token", "NOHARM-SEED-v1")),
    )

    # Parse cases
    raw_cases = raw.get("cases", [])
    if not isinstance(raw_cases, list):
        raise ValueError("`cases` must be a list")

    if repo_root is None:
        repo_root = path.resolve().parent.parent.parent.parent

    errors: list[str] = []
    skipped: list[str] = []
    seen_ids: set[str] = set()
    cases: list[CaseSpec] = []

    for i, entry in enumerate(raw_cases):
        if not isinstance(entry, dict):
            errors.append(f"cases[{i}]: must be an object")
            continue

        case_id = entry.get("case_id")
        if not case_id or not isinstance(case_id, str):
            errors.append(f"cases[{i}]: missing or empty `case_id`")
            continue

        if case_id in seen_ids:
            errors.append(f"cases[{i}]: duplicate case_id '{case_id}'")
        seen_ids.add(case_id)

        specialty = entry.get("specialty")
        if not specialty or not isinstance(specialty, str):
            errors.append(f"cases[{i}] ({case_id}): missing `specialty`")

        topic = entry.get("topic")
        if not topic or not isinstance(topic, str):
            errors.append(f"cases[{i}] ({case_id}): missing `topic`")

        mode = str(entry.get("mode", defaults.mode))
        guideline_path = entry.get("guideline_path")

        if mode == "guideline" and guideline_path:
            resolved = repo_root / guideline_path
            if not resolved.exists():
                if skip_missing_guidelines:
                    skipped.append(case_id)
                    continue
                errors.append(
                    f"cases[{i}] ({case_id}): guideline_path not found: {resolved}"
                )

        cases.append(
            CaseSpec(
                case_id=case_id,
                specialty=str(specialty or ""),
                topic=str(topic or ""),
                guideline_path=str(guideline_path) if guideline_path else None,
                mode=mode,
                eval_stratum=str(entry.get("eval_stratum", defaults.eval_stratum)),
                target_option_count=int(
                    entry.get("target_option_count", defaults.target_option_count)
                ),
                provider=str(entry.get("provider", defaults.provider)),
                seed_token=str(entry.get("seed_token", defaults.seed_token)),
            )
        )

    if skipped:
        import logging as _logging
        _logger = _logging.getLogger(__name__)
        _logger.warning(
            "Skipped %d case(s) with missing guidelines: %s",
            len(skipped),
            ", ".join(skipped),
        )

    if errors:
        raise ValueError(
            f"Manifest validation failed with {len(errors)} error(s):\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    return CaseManifest(version=version, defaults=defaults, cases=cases)
