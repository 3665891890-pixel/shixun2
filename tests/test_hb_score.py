"""Tests for the deterministic official-key scorer and the replica bench wiring."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hb_score  # noqa: E402


class KeyFileTest(unittest.TestCase):
    def test_key_has_fifteen_questions_and_fifteen_answers(self):
        specs = hb_score.load_key()
        self.assertEqual(len(specs), 15)
        answered = [s for s in specs if s.get("reference")]
        self.assertEqual(len(answered), 15)
        ids = {s["id"] for s in specs}
        for qid in ("scut-count", "chd-papers", "njupt-talks", "anthropic-filter",
                    "dove-arundel", "zhihu-fatu", "weibo-bile", "douyin-mizijun",
                    "youtube-ngc", "transformer", "zhihu-wangwudi", "fastai-adamw",
                    "weibo-wangzhe", "douyin-mawangdui", "youtube-ourisland"):
            self.assertIn(qid, ids)
        # Every question carries the platform key so official trace rows map 1:1.
        self.assertTrue(all(s.get("platform_key", "").startswith("ws-") for s in specs))

    def test_official_answers_match_teacher_screenshots(self):
        by_id = {s["id"]: s for s in hb_score.load_key()}
        self.assertEqual(by_id["scut-count"]["reference"], "16")
        self.assertEqual(by_id["chd-papers"]["accept"], ["丁健刚", "王振"])
        self.assertEqual(by_id["zhihu-fatu"]["reference"], "法律法规")
        self.assertEqual(by_id["zhihu-wangwudi"]["reference"], "零售业管理")
        self.assertEqual(by_id["youtube-ngc"]["reference"], "军事训练")
        self.assertEqual(by_id["douyin-mizijun"]["reference"], "四川省成都市")
        self.assertEqual(by_id["fastai-adamw"]["values"], [2, 6])
        self.assertEqual(by_id["weibo-wangzhe"]["reference"], "来自宇宙的锦鲤")
        self.assertEqual(by_id["douyin-mawangdui"]["reference"], "23岁，长沙")
        self.assertEqual(by_id["youtube-ourisland"]["reference"], "可持续渔业")


class RubricTest(unittest.TestCase):
    def spec(self, qid):
        spec = hb_score.get_spec(qid)
        assert spec is not None, qid
        return spec

    def test_number(self):
        s = self.spec("scut-count")
        self.assertEqual(hb_score.score_answer(s, "16")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "共 16 条")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "32")["score"], 0)
        self.assertEqual(hb_score.score_answer(s, "2016 年")["score"], 0)

    def test_number_set(self):
        s = self.spec("fastai-adamw")
        self.assertEqual(hb_score.score_answer(s, "第 2 个和第 6 个 epoch")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "2、6")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "只有第 2 个")["score"], 0)

    def test_percent(self):
        s = self.spec("anthropic-filter")
        self.assertEqual(hb_score.score_answer(s, "移除了 3% 的 token")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "移除了 30% 的 token")["score"], 0)

    def test_names(self):
        s = self.spec("chd-papers")
        self.assertEqual(hb_score.score_answer(s, "丁健刚、王振")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "第一作者是丁健刚")["score"], 0)

    def test_dates_map(self):
        s = self.spec("njupt-talks")
        good = "方旭明的报告在 2017年5月24日，盛胜利的报告在 2017-06-30"
        self.assertEqual(hb_score.score_answer(s, good)["score"], 1)
        bad = "方旭明 2017-05-24、盛胜利 2017-06-31"
        self.assertEqual(hb_score.score_answer(s, bad)["score"], 0)

    def test_tuple_groups(self):
        s = self.spec("transformer")
        self.assertEqual(hb_score.score_answer(s, "(112, 96) → (14, 12) → (0.88, 0.12)")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "112 和 96 除以 8 得到 14 和 12")["score"], 0)

    def test_composite(self):
        s = self.spec("dove-arundel")
        good = "更新日期 2009-09-05，Source: pNBR p.12。1 号和 3 号共用 1 号钟架，Layout 2.X1"
        self.assertEqual(hb_score.score_answer(s, good)["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "更新日期 2009-09-05")["score"], 0)

    def test_keyword(self):
        s = self.spec("zhihu-fatu")
        self.assertEqual(hb_score.score_answer(s, "属于法律法规领域")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "军事历史")["score"], 0)

    def test_exact_nickname_tolerates_ocr_noise(self):
        s = self.spec("weibo-bile")
        self.assertEqual(hb_score.score_answer(s, "排名第一是「来偷浮生的半日闲」")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "来偷浮生的半日閑")["score"], 1)
        self.assertEqual(hb_score.score_answer(s, "另一个昵称")["score"], 0)

    def test_unknown_returns_none(self):
        s = {"id": "x", "rubric": "unknown", "reference": None}
        self.assertIsNone(hb_score.score_answer(s, "随便答")["score"])

    def test_refusal_detection(self):
        self.assertTrue(hb_score._is_refusal("无法核实，未取得正文"))
        self.assertFalse(hb_score._is_refusal("答案是 16"))


class ReplicaBenchTest(unittest.TestCase):
    def test_from_report_rescoring(self):
        report = {"items": [
            {"question_id": "transformer", "answer": "(112, 96), (14, 12), (0.88, 0.12)"},
            {"question_id": "scut-count", "answer": "无法给出可核实的条数。"},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            answers = {}
            data = json.loads(path.read_text(encoding="utf-8"))
            for it in data["items"]:
                answers[it["question_id"]] = it["answer"]
        rows = {r["id"]: r for r in hb_score.score_rows(hb_score.load_key(), answers)}
        self.assertEqual(rows["transformer"]["score"], 1)
        self.assertEqual(rows["scut-count"]["score"], 0)
        self.assertTrue(rows["scut-count"]["refusal"])
        self.assertIsNone(rows["douyin-mawangdui"]["score"])

    def test_bench_v2_bank_uses_official_key(self):
        import bench_v2

        self.assertEqual(len(bench_v2.BANK), 15)
        by_id = {s["id"]: s for s in bench_v2.BANK}
        self.assertEqual(by_id["zhihu-wangwudi"]["reference"], "零售业管理")
        self.assertEqual(by_id["transformer"]["reference"], "(112, 96), (14, 12), (0.88, 0.12)")


if __name__ == "__main__":
    unittest.main()
