"""System prompt stays short, principle-based, and configurable.

Hard-coded question families (specific sites, specific series) age badly: the next bench
batch asks something else.  These tests pin the two properties that keep it flexible —
the base prompt carries principles only, and every knob (env / file / appendix) works
without editing code.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hb_agent.agent_core as ac  # noqa: E402


class DefaultPromptTest(unittest.TestCase):
    def test_prompt_is_compact(self) -> None:
        # A long prompt crowds out tool output and is the first thing to rot.
        self.assertLess(len(ac.DEFAULT_SYSTEM_PROMPT), 600)

    def test_prompt_is_principle_based_not_site_enumerated(self) -> None:
        for site in ("知乎", "微博", "抖音", "小红书", "YouTube", "scut", "tyut"):
            self.assertNotIn(site, ac.DEFAULT_SYSTEM_PROMPT, f"{site} should live in a skill, not the prompt")

    def test_prompt_keeps_the_non_negotiables(self) -> None:
        text = ac.DEFAULT_SYSTEM_PROMPT
        self.assertIn("不得声称已读过该页", text)   # no fabricated reading
        self.assertIn("同一地址失败后不再重抓", text)  # no infinite loop
        self.assertIn("分别/各自", text)             # multi-slot completeness
        self.assertIn("技能与本提示冲突时听技能的", text)  # skills outrank the prompt
        self.assertIn("收尾", text)
        self.assertIn("逐项列全", text)             # multi-value answers must not omit second HQ/place
        self.assertIn("榜单口径", text)             # verify scope/year of ranking questions
        self.assertIn("不要预先把猜测的候选", text)   # no premature entity anchoring in first query
        self.assertIn("load_skill", text)            # progressive disclosure entry

    def test_prompt_does_not_hardcode_task_families(self) -> None:
        text = ac.DEFAULT_SYSTEM_PROMPT
        for term in ("cipher_solve", "Hill", "Crossref", "OCR", "图表", "密文题"):
            self.assertNotIn(term, text, f"{term} belongs in a skill/tool schema, not the system prompt")


class PromptOverrideTest(unittest.TestCase):
    def test_extra_appendix_is_appended(self) -> None:
        with mock.patch.dict(os.environ, {"HB_SYSTEM_PROMPT_EXTRA": "本题只输出日期。"}, clear=False):
            prompt = ac.system_prompt()
        self.assertTrue(prompt.startswith(ac.DEFAULT_SYSTEM_PROMPT))
        self.assertTrue(prompt.endswith("本题只输出日期。"))

    def test_full_override_replaces_base(self) -> None:
        with mock.patch.dict(os.environ, {"HB_SYSTEM_PROMPT": "自定义角色。"}, clear=False):
            self.assertEqual(ac.system_prompt(), "自定义角色。")

    def test_file_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "prompt.md"
            path.write_text("从文件加载的角色。", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {"HB_SYSTEM_PROMPT_FILE": str(path)},
                clear=False,
            ):
                os.environ.pop("HB_SYSTEM_PROMPT", None)
                self.assertEqual(ac.system_prompt(), "从文件加载的角色。")

    def test_missing_file_falls_back_to_default(self) -> None:
        with mock.patch.dict(os.environ, {"HB_SYSTEM_PROMPT_FILE": "D:/no/such/file.md"}, clear=False):
            os.environ.pop("HB_SYSTEM_PROMPT", None)
            self.assertEqual(ac.system_prompt(), ac.DEFAULT_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
