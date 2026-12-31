from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bench_debug_second_replica as second  # noqa: E402


class SecondReplicaGraderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.q3 = {
            "order": 3,
            "grader": "regex_any",
            "patterns": [
                r"(?:答案|answer|最终答案|结论)[^\n]{0,15}[*_`\s]*(?<!\d)1(?!\d)",
                r"^\s*[*_`#]*\s*1\s*[*_`]*\s*$",
                r"9\s*[-−–]\s*8\s*=\s*1",
                r"(?:差值|相差|difference)[^\n]{0,20}(?<!\d)1(?!\d)",
            ],
        }

    def test_wrong_answer_zero_does_not_match_numbered_list_one(self) -> None:
        answer = "**答案：0**\n\n推断过程：\n\n1. 图中两个公式是柯西公式。\n\n差值为 9 − 9 = 0。"
        result = second.grade_second(self.q3, {"answer": answer, "contract_ok": True})
        self.assertEqual(result["score"], 0, result)

    def test_correct_answer_one_still_passes(self) -> None:
        for answer in ("**答案：1**", "最终结论：差值为 1。", "9 - 8 = 1"):
            result = second.grade_second(self.q3, {"answer": answer, "contract_ok": True})
            self.assertEqual(result["score"], 1, (answer, result))

    def test_contradictory_answer_line_one_with_wrong_math_is_rejected(self) -> None:
        spec = dict(self.q3)
        spec["forbid_patterns"] = [r"9\s*[-−–]\s*12"]
        answer = "答案：**1**\n\n推理：\n- 教师 9 人，岗位 12 个。\n因此差值为 9 − 12 = -3，差值为 3。"
        result = second.grade_second(spec, {"answer": answer, "contract_ok": True})
        self.assertEqual(result["score"], 0, result)
        self.assertIn("forbid_regex_matched", result["reason"])


if __name__ == "__main__":
    unittest.main()