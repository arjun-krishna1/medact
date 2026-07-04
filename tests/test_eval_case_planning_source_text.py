from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.eval_case_planning.source_text import read_source_text


class SourceTextTests(unittest.TestCase):
    def test_reads_and_truncates_plain_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "input.txt"
            path.write_text("abcdefghijklmnopqrstuvwxyz", encoding="utf-8")
            result = read_source_text(path, max_chars=10)
            self.assertEqual(result.extractor, "plain_text")
            self.assertEqual(result.text, "abcdefghij")
            self.assertEqual(result.char_count, 10)
            self.assertTrue(result.truncated)

    def test_reads_html_and_strips_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "input.html"
            path.write_text(
                "<html><head><style>h1{color:red;}</style></head>"
                "<body><h1>Title</h1><script>ignore()</script><p>Body text</p></body></html>",
                encoding="utf-8",
            )
            result = read_source_text(path, max_chars=200)
            self.assertEqual(result.extractor, "html_text")
            self.assertIn("Title", result.text)
            self.assertIn("Body text", result.text)
            self.assertNotIn("ignore()", result.text)

    def test_rejects_unsupported_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "input.csv"
            path.write_text("a,b,c", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_source_text(path)

    @patch("scripts.eval_case_planning.source_text.subprocess.run")
    def test_pdf_uses_pdftotext(self, run_mock) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "input.pdf"
            path.write_bytes(b"%PDF-1.4 fake")
            run_mock.return_value.returncode = 0
            run_mock.return_value.stdout = "line one\nline two\n"
            run_mock.return_value.stderr = ""
            result = read_source_text(path, max_chars=100, pdf_max_pages=3)
            self.assertEqual(result.extractor, "pdftotext")
            self.assertIn("line one", result.text)
            called_command = run_mock.call_args[0][0]
            self.assertEqual(called_command[:3], ["pdftotext", "-f", "1"])
            self.assertIn("-l", called_command)


if __name__ == "__main__":
    unittest.main()
