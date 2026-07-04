from __future__ import annotations

import re
import subprocess
from html import unescape
from dataclasses import dataclass
from pathlib import Path


TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".text"}
HTML_SUFFIXES = {".html", ".htm"}


@dataclass(frozen=True)
class SourceTextResult:
    source_path: Path
    extractor: str
    text: str
    char_count: int
    truncated: bool


def _truncate_text(value: str, *, max_chars: int) -> tuple[str, bool]:
    normalized = value.strip()
    if len(normalized) <= max_chars:
        return normalized, False
    return normalized[:max_chars], True


def _read_plain_text(path: Path, *, max_chars: int) -> SourceTextResult:
    text = path.read_text(encoding="utf-8", errors="ignore")
    truncated_text, truncated = _truncate_text(text, max_chars=max_chars)
    return SourceTextResult(
        source_path=path,
        extractor="plain_text",
        text=truncated_text,
        char_count=len(truncated_text),
        truncated=truncated,
    )


def _read_html_text(path: Path, *, max_chars: int) -> SourceTextResult:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    # Remove scripts/styles to reduce prompt noise before stripping tags.
    without_scripts = re.sub(
        r"(?is)<(script|style)\b[^>]*>.*?</\1>",
        " ",
        raw,
    )
    without_tags = re.sub(r"(?is)<[^>]+>", " ", without_scripts)
    normalized = re.sub(r"\s+", " ", unescape(without_tags)).strip()
    truncated_text, truncated = _truncate_text(normalized, max_chars=max_chars)
    return SourceTextResult(
        source_path=path,
        extractor="html_text",
        text=truncated_text,
        char_count=len(truncated_text),
        truncated=truncated,
    )


def _read_pdf_text(
    path: Path,
    *,
    max_chars: int,
    pdf_max_pages: int | None,
) -> SourceTextResult:
    command = ["pdftotext"]
    if pdf_max_pages is not None and pdf_max_pages > 0:
        command.extend(["-f", "1", "-l", str(pdf_max_pages)])
    command.extend([str(path), "-"])
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        raise ValueError(f"pdftotext failed for {path}: {stderr}")
    truncated_text, truncated = _truncate_text(completed.stdout, max_chars=max_chars)
    return SourceTextResult(
        source_path=path,
        extractor="pdftotext",
        text=truncated_text,
        char_count=len(truncated_text),
        truncated=truncated,
    )


def read_source_text(
    source_path: Path,
    *,
    max_chars: int = 12000,
    pdf_max_pages: int | None = None,
) -> SourceTextResult:
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0.")
    path = source_path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Source file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf_text(path, max_chars=max_chars, pdf_max_pages=pdf_max_pages)
    if suffix in HTML_SUFFIXES:
        return _read_html_text(path, max_chars=max_chars)
    if suffix in TEXT_SUFFIXES:
        return _read_plain_text(path, max_chars=max_chars)

    raise ValueError(
        "Unsupported source file type. "
        f"Allowed: pdf, html, htm, md, markdown, txt, text. Got: {path.suffix or '<no extension>'}."
    )
