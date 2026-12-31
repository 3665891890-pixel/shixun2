"""Generalisation regression tests: mixed-question behaviour, no benchmark-noun branches."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hb_agent import agent_core, browser_plugin, plugin_registry, skill_plugins, tools  # noqa: E402
from hb_agent.config import AgentConfig  # noqa: E402
from hb_agent.tools import ToolContext  # noqa: E402


class GeneralityTests(unittest.TestCase):
    def test_budget_does_not_depend_on_specific_preflight_nouns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            a = AgentConfig(base_url="http://x", api_key="k", cwd=Path(td),
                            prompt="先数出图片中的骰子总数，用这个数作为 RFC 编号，再查正文第 6 项日期。")
            b = AgentConfig(base_url="http://x", api_key="k", cwd=Path(td),
                            prompt="先数出图片中的苹果总数，用这个数作为 ISO 编号，再查正文第 6 项日期。")
            ba = agent_core._answer_budget(a)
            bb = agent_core._answer_budget(b)
        self.assertEqual(ba, bb)
        self.assertGreaterEqual(ba[0], 100.0, "image/counting task should keep the full budget")

    def test_python_exec_runs_with_short_remaining_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctx = ToolContext(cwd=Path(td), task_prompt="test")
            # 57s left: the old fixed 55s reserve left only 2s and skipped the tool.
            ctx.deadline_monotonic = time.monotonic() + 57.0
            out = tools._handle_python_exec({"code": "print('46')", "timeout_s": 5}, ctx)
        self.assertNotIn("SKIPPED", out)
        self.assertIn("46", out)

    def test_browser_fetch_skips_direct_image_url_without_playwright(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctx = ToolContext(cwd=Path(td), task_prompt="test")
            ctx.deadline_monotonic = time.monotonic() + 100.0
            t0 = time.monotonic()
            out = browser_plugin._handle_browser_fetch(
                {"url": "https://example.com/photo.png", "ocr": False}, ctx
            )
            elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.0, "direct image URL must not spin up Chromium")
        self.assertIn("直接图片", out)
        self.assertIn("python_exec", out)

    def test_image_inspection_skill_is_disclosed(self) -> None:
        names = {s["name"] for s in skill_plugins.list_skills()}
        self.assertIn("image-inspection", names)
        desc = skill_plugins.skill_names_description()
        self.assertIn("image-inspection", desc)
        self.assertIn("classical-cipher", desc)
        self.assertIn("company-rankings", {s["name"] for s in skill_plugins.list_skills()})

    def test_site_plugins_are_lazily_loaded_by_trigger(self) -> None:
        plugin_registry.reset_loaded()
        plugin_registry.reset_global()
        self.assertEqual(plugin_registry.loaded_names(), ())

        suffixes = plugin_registry.ranking_suffixes("查微博互动榜第一昵称")
        self.assertTrue(suffixes)
        self.assertIn("互动榜", suffixes[0])
        self.assertEqual(plugin_registry.loaded_names(), ("weibo",))

        # An unrelated URL must not import any site plugin.
        self.assertIsNone(
            plugin_registry.fetch_payload("https://example.com/a", max_chars=500, timeout_s=1)
        )
        self.assertEqual(plugin_registry.loaded_names(), ("weibo",))

    def test_skill_frontmatter_activates_plugin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctx = ToolContext(cwd=Path(td), task_prompt="test")
            out = tools._handle_load_skill({"name": "zhihu-research"}, ctx)
            self.assertIn("zhihu", ctx.active_plugins)
            self.assertIn("按需插件", out)
            # Unknown skill falls back to the normal error/index path.
            missing = tools._handle_load_skill({"name": "no-such-skill-xyz"}, ctx)
            self.assertIn("No skill matched", missing)

    def test_self_contained_local_stats_not_treated_as_web(self) -> None:
        from hb_agent.governor import analyze_messages, is_self_contained_local_task

        local_q = (
            '请对字符串 "The cat sat on the mat. The cat ran." 进行词频统计：'
            "先转小写、用正则 [A-Za-z]+ 提取单词，返回每个词出现次数。"
        )
        web_q = (
            "进入华南理工大学计算机科学与工程学院官方网站，统计该学院在 "
            "2024 年 8 月 1 日至 2024 年 9 月 30 日共发布多少条通知"
        )
        self.assertTrue(is_self_contained_local_task(local_q))
        self.assertFalse(analyze_messages([{"role": "user", "content": local_q}]).has_web_intent)
        self.assertFalse(is_self_contained_local_task(web_q))
        self.assertTrue(analyze_messages([{"role": "user", "content": web_q}]).has_web_intent)

    def test_core_web_and_governor_have_no_site_domains(self) -> None:
        for rel in ("hb_agent/web_plugins.py", "hb_agent/governor.py", "hb_agent/tools.py"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            for domain in ("zhihu.com", "weibo.com", "m.weibo.cn", "dove.cccbr.org.uk",
                           "youtube.com", "bilibili.com", "douyin.com", "xiaohongshu.com"):
                self.assertNotIn(domain, text, f"{domain} belongs in hb_agent/plugins/, not {rel}")


if __name__ == "__main__":
    unittest.main()