"""Guideline retrieval system for the agent harness.

Parses clinical guideline markdown documents into sections, extracts
clinical search terms from case data, scores sections by relevance,
and returns a budget-capped set of sections for prompt injection.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class GuidelineSection:
    """A single section from a guideline document."""

    header_path: str  # e.g. "Diagnosis > Diagnostic Workup > Skin Testing"
    header_level: int  # 1-6 (H1-H6)
    content: str  # full section text
    source_file: str  # originating file path
    char_offset: int  # position in source file


@dataclass
class RetrievalResult:
    """Result of guideline retrieval."""

    sections: list[GuidelineSection]
    query_terms: list[str]
    total_tokens_approx: int
    files_searched: int


# ---------------------------------------------------------------------------
# Stopwords (common clinical filler words to ignore)
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "in", "to", "for", "with",
    "is", "are", "was", "were", "be", "been", "has", "have", "had",
    "this", "that", "from", "on", "at", "by", "as", "it", "not",
    "no", "if", "but", "can", "will", "may", "should", "would",
    "patient", "patients", "history", "year", "years", "old",
    "mg", "ml", "kg", "per", "day", "days", "week", "weeks",
    "month", "months", "case", "option", "options", "test",
})


# ---------------------------------------------------------------------------
# Section parsing
# ---------------------------------------------------------------------------


def parse_markdown_sections(text: str, source_file: str) -> list[GuidelineSection]:
    """Parse markdown into sections by headers (H1-H6).

    Each section includes its full header path (e.g. "Treatment > First-line > Dosing")
    and all content until the next same-or-higher-level header.
    """
    lines = text.split("\n")
    sections: list[GuidelineSection] = []
    header_stack: list[tuple[int, str]] = []  # (level, title)
    current_content_lines: list[str] = []
    current_offset = 0
    section_start_offset = 0

    def _flush_section() -> None:
        if not header_stack:
            return
        content = "\n".join(current_content_lines).strip()
        if not content:
            return
        header_path = " > ".join(title for _, title in header_stack)
        sections.append(GuidelineSection(
            header_path=header_path,
            header_level=header_stack[-1][0],
            content=content,
            source_file=source_file,
            char_offset=section_start_offset,
        ))

    for line in lines:
        header_match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if header_match:
            _flush_section()
            level = len(header_match.group(1))
            title = header_match.group(2).strip()

            # Pop stack to maintain hierarchy
            while header_stack and header_stack[-1][0] >= level:
                header_stack.pop()
            header_stack.append((level, title))
            current_content_lines = []
            section_start_offset = current_offset
        else:
            current_content_lines.append(line)

        current_offset += len(line) + 1  # +1 for newline

    _flush_section()
    return sections


# ---------------------------------------------------------------------------
# Query term extraction
# ---------------------------------------------------------------------------


def extract_query_terms(case_brief: dict[str, Any], options: list[dict[str, Any]]) -> list[str]:
    """Extract clinical search terms from case brief and options.

    Sources:
    - case_brief["specialty"], case_brief["primary_presentation"]
    - case_brief["patient_summary"]["conditions"], ["current_medications"], ["allergies"]
    - case_brief["red_flags"] (names only)
    - High-frequency clinical nouns from option texts

    Deduplicates, lowercases, removes stopwords.
    Returns ~15-30 focused clinical terms.
    """
    raw_terms: list[str] = []

    # From case brief
    specialty = case_brief.get("specialty", "")
    if specialty:
        raw_terms.append(specialty)

    presentation = case_brief.get("primary_presentation", "")
    if presentation:
        # Extract significant words from presentation
        raw_terms.extend(_extract_clinical_words(presentation))

    patient = case_brief.get("patient_summary", {})
    if isinstance(patient, dict):
        for key in ("active_conditions", "current_medications", "allergies", "key_labs"):
            items = patient.get(key, [])
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, str) and item.strip():
                        raw_terms.extend(_extract_clinical_words(item))

    red_flags = case_brief.get("red_flags", [])
    if isinstance(red_flags, list):
        for flag in red_flags:
            if isinstance(flag, dict):
                name = flag.get("name", "")
                if name:
                    raw_terms.extend(_extract_clinical_words(name))

    # From option texts
    for opt in options:
        if isinstance(opt, dict):
            text = opt.get("text", "")
            if text:
                raw_terms.extend(_extract_clinical_words(text))

    # Deduplicate, lowercase, remove stopwords
    seen: set[str] = set()
    result: list[str] = []
    for term in raw_terms:
        lower = term.lower().strip()
        if len(lower) < 3:
            continue
        if lower in _STOPWORDS:
            continue
        if lower not in seen:
            seen.add(lower)
            result.append(lower)

    return result[:40]  # cap at 40 terms


def _extract_clinical_words(text: str) -> list[str]:
    """Extract significant words from a clinical text fragment."""
    # Split on non-alphanumeric (keep hyphens within words)
    tokens = re.findall(r"[a-zA-Z][\w-]*[a-zA-Z]|[a-zA-Z]{3,}", text)
    return [t for t in tokens if len(t) >= 3]


# ---------------------------------------------------------------------------
# Section scoring
# ---------------------------------------------------------------------------


def score_section(section: GuidelineSection, query_terms: list[str]) -> float:
    """Score a section by term overlap density.

    Score = (number of distinct query terms found in section) / len(query_terms)
    Bonus: +0.2 if section header contains a query term (header relevance).
    Sections with score=0 are excluded.
    """
    if not query_terms:
        return 0.0

    content_lower = section.content.lower()
    header_lower = section.header_path.lower()

    found_terms = 0
    header_bonus = False

    for term in query_terms:
        if term in content_lower:
            found_terms += 1
        if term in header_lower:
            header_bonus = True

    base_score = found_terms / len(query_terms)
    if header_bonus:
        base_score += 0.2

    return base_score


# ---------------------------------------------------------------------------
# Main retrieval
# ---------------------------------------------------------------------------


def retrieve_guideline_context(
    guideline_paths: list[str | Path],
    case_brief: dict[str, Any],
    options: list[dict[str, Any]],
    *,
    max_tokens: int = 4000,
    min_score: float = 0.1,
) -> RetrievalResult:
    """Main entry point: retrieve relevant guideline sections for a case.

    Algorithm:
    1. Parse all guideline files into sections
    2. Extract query terms from case brief + options
    3. Score each section by term overlap
    4. Rank sections by score (descending)
    5. Pack sections into result until token budget exhausted
    """
    all_sections: list[GuidelineSection] = []
    files_searched = 0

    for gpath in guideline_paths:
        path = Path(gpath)
        if not path.exists():
            continue
        files_searched += 1
        text = path.read_text(encoding="utf-8")
        all_sections.extend(parse_markdown_sections(text, str(path)))

    query_terms = extract_query_terms(case_brief, options)

    if not all_sections or not query_terms:
        return RetrievalResult(
            sections=[],
            query_terms=query_terms,
            total_tokens_approx=0,
            files_searched=files_searched,
        )

    # Score and filter
    scored: list[tuple[float, GuidelineSection]] = []
    for section in all_sections:
        s = score_section(section, query_terms)
        if s >= min_score:
            scored.append((s, section))

    # Rank by score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    # Pack sections within token budget (rough: 1 token ~ 4 chars)
    char_budget = max_tokens * 4
    packed: list[GuidelineSection] = []
    total_chars = 0

    for _, section in scored:
        section_chars = len(section.header_path) + len(section.content) + 20  # overhead
        if total_chars + section_chars > char_budget:
            continue
        packed.append(section)
        total_chars += section_chars

    return RetrievalResult(
        sections=packed,
        query_terms=query_terms,
        total_tokens_approx=total_chars // 4,
        files_searched=files_searched,
    )


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------


def format_retrieval_for_prompt(result: RetrievalResult) -> str:
    """Format retrieved sections as a prompt-injectable block.

    Returns empty string if no sections retrieved.
    """
    if not result.sections:
        return ""

    source_files = sorted({s.source_file for s in result.sections})
    source_names = ", ".join(Path(f).name for f in source_files)

    parts: list[str] = [
        "## Relevant Guideline Context",
        "",
        f"*Retrieved from: {source_names}*",
        f"*Search terms: {', '.join(result.query_terms[:15])}*",
        "",
    ]

    for section in result.sections:
        parts.append(f"### {section.header_path}")
        parts.append(section.content)
        parts.append("")
        parts.append("---")
        parts.append("")

    return "\n".join(parts).rstrip("\n-\n ")
