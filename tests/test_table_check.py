from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hb_agent import table_check  # noqa: E402


def make_table(rows: int, cols: int = 3, dup: bool = False) -> str:
    header = "| " + " | ".join(f"col{i}" for i in range(1, cols + 1)) + " |"
    sep = "| " + " | ".join("---" for _ in range(cols)) + " |"
    body = []
    for i in range(rows):
        first = "dup" if dup and i else f"row{i + 1}"
        cells = [first] + [f"v{i + 1}_{j}" for j in range(2, cols + 1)]
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + body)


class TableCheckTests(unittest.TestCase):
    def test_pass_for_complete_table(self) -> None:
        text = "答案：\n\n" + make_table(50, 7)
        out = table_check.handle_tool(
            {"text": text, "expected_rows": 50, "expected_columns": 7}
        )
        self.assertIn("PASS", out)
        self.assertIn("rows=50", out)
        self.assertIn("columns=7", out)

    def test_fail_for_missing_rows(self) -> None:
        out = table_check.handle_tool(
            {"text": make_table(34, 7), "expected_rows": 50, "expected_columns": 7}
        )
        self.assertIn("FAIL", out)
        self.assertIn("rows=34", out)
        self.assertIn("expected=50", out)
        self.assertIn("缺 16 行", out)
        self.assertIn("table_check", out)

    def test_fail_for_duplicate_first_column(self) -> None:
        out = table_check.handle_tool(
            {"text": make_table(3, 3, dup=True), "expected_rows": 3, "expected_columns": 3}
        )
        self.assertIn("FAIL", out)
        self.assertIn("duplicate_first_col", out)

    def test_fail_for_bad_columns(self) -> None:
        text = "| a | b | c |\n|---|---|---|\n| 1 | 2 |\n"
        out = table_check.handle_tool({"text": text, "expected_rows": 1, "expected_columns": 3})
        self.assertIn("FAIL", out)
        self.assertIn("row_column_mismatch", out)

    def test_expected_terms_and_na_policy(self) -> None:
        text = "| name | value |\n|---|---|\n| alpha | NA |\n"
        ok = table_check.handle_tool(
            {"text": text, "expected_rows": 1, "expected_columns": 2,
             "expected_terms": ["alpha"], "allow_na": True}
        )
        self.assertIn("PASS", ok)
        bad = table_check.handle_tool(
            {"text": text, "expected_rows": 1, "expected_columns": 2,
             "expected_terms": ["beta"], "allow_na": False}
        )
        self.assertIn("FAIL", bad)
        self.assertIn("placeholders_not_allowed", bad)
        self.assertIn("missing_terms", bad)

    def test_no_table_fails(self) -> None:
        out = table_check.handle_tool({"text": "只有一段普通文字，没有表格。"})
        self.assertIn("FAIL", out)
        self.assertIn("no_markdown_table", out)

    def test_code_fence_and_multiple_tables(self) -> None:
        text = "```markdown\n" + make_table(2, 2) + "\n```\n\n" + make_table(5, 3)
        out = table_check.handle_tool({"text": text, "expected_rows": 5, "expected_columns": 3})
        self.assertIn("PASS", out)
        self.assertIn("tables=2", out)

    def test_placeholder_rows_cannot_pass_as_complete(self) -> None:
        # 50 rows where the bottom 30 rows are all NA placeholders: row count looks
        # complete but the list is actually missing 30 entities.
        header = "| School | State | Rank |\n|---|---|---|"
        body = [f"| School {i} | State {i} | {i} |" for i in range(1, 21)]
        body += [f"| NA | NA | {i} |" for i in range(21, 51)]
        text = header + "\n" + "\n".join(body)
        out = table_check.handle_tool(
            {"text": text, "expected_rows": 50, "expected_columns": 3}
        )
        self.assertIn("FAIL", out)
        self.assertIn("placeholder_first_col", out)
        self.assertIn("placeholder_rows_too_many", out)
        self.assertIn("unique_first_col", out)


if __name__ == "__main__":
    unittest.main()