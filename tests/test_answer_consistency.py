from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hb_agent.agent_core import (  # noqa: E402
    _detect_final_numeric_mismatch,
    _detect_final_table_issue,
)


class FinalNumericConsistencyTests(unittest.TestCase):
    def test_detects_answer_line_vs_difference_clause_mismatch(self) -> None:
        text = (
            "答案：**1**\n\n推理：\n"
            "- 教师 9 人，岗位 12 个。\n"
            "因此差值为 **3**（学科数比教师数多 3 个）。"
        )
        hit = _detect_final_numeric_mismatch(text)
        self.assertIsNotNone(hit)

    def test_consistent_answer_is_not_flagged(self) -> None:
        text = "答案：**1**\n\n推理：教师 9 人、学科 8 个，差值为 **1**。"
        self.assertIsNone(_detect_final_numeric_mismatch(text))

    def test_no_explicit_answer_line_is_not_flagged(self) -> None:
        text = "根据档案，9 名教授、8 个学科，差值为 1。"
        self.assertIsNone(_detect_final_numeric_mismatch(text))


class FinalTableIssueTests(unittest.TestCase):
    def test_high_placeholder_ratio_is_flagged(self) -> None:
        rows = ["| State | Month | A | B |", "|---|---|---|---|"]
        for i in range(8):
            rows.append(f"| S{i % 2} | 2024-0{i % 6 + 1} | N/A | N/A |")
        issue = _detect_final_table_issue("\n".join(rows))
        self.assertIsNotNone(issue)
        self.assertIn("N/A", issue)

    def test_small_legitimate_dash_ratio_is_not_flagged(self) -> None:
        rows = ["| Date | A | B |", "|---|---|---|"]
        for i in range(10):
            rows.append(f"| 0{i} | x | {'-' if i == 0 else 'y'} |")
        self.assertIsNone(_detect_final_table_issue("\n".join(rows)))

    def test_broken_columns_are_flagged(self) -> None:
        text = "| A | B | C |\n|---|---|---|\n| 1 | 2 |\n| 3 | 4 | 5 |"
        issue = _detect_final_table_issue(text)
        self.assertIsNotNone(issue)
        self.assertIn("inconsistent_columns", issue)


if __name__ == "__main__":
    unittest.main()