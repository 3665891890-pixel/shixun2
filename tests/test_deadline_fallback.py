"""Regression tests: a slow/aborted model call must never turn into `exit 1`.

Official Runner counts a non-zero exit as 执行失败 and voids the question。v2 首轮
debug 里就出现过 `LLM request exceeded the agent hard deadline before retry`
直接退出、15,549 token 白烧的情况，所以这里锁死两条行为：

1. 模型调用抛异常时，builtin 循环收尾并交出已有证据；
2. run_agent 顶层异常兜底也仍然返回合法 AgentRunResult（有 trace、有 answer）。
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
from hb_agent.config import AgentConfig  # noqa: E402


def _config(prompt: str = "请回答：1+1 等于几？") -> AgentConfig:
    return AgentConfig(
        base_url="http://127.0.0.1:9/v1",
        api_key="sk-test-not-real",
        prompt=prompt,
        model="test-model",
        backend="builtin",
        cwd=Path(tempfile.gettempdir()),
    )


class DeadlineFallbackTest(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.pop(k, None) for k in
                     ("HB_TIME_BUDGET_S", "HB_HARD_DEADLINE_S", "HB_MAX_TOOL_ROUNDS")}
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["HB_TRACE_DIR"] = self._tmp.name

    def tearDown(self):
        for key, value in self._env.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
        os.environ.pop("HB_TRACE_DIR", None)
        self._tmp.cleanup()

    def test_model_timeout_returns_answer_and_trace(self):
        def boom(**kwargs):
            raise TimeoutError("LLM request exceeded the agent hard deadline before retry")

        with mock.patch.object(ac, "call_chat_completions", boom):
            result = ac.run_agent(_config())

        self.assertTrue(result.answer.strip())
        self.assertIn("未能", result.answer)
        self.assertTrue(Path(result.trace_path).exists())
        payload = result.to_payload(secret="sk-test-not-real")
        self.assertEqual(set(payload), {"answer", "outputs", "trace"})

    def test_deadline_fallback_prefers_partial_text(self):
        text = "根据已抓取的页面，该学院 2024 年 8 月共发布 5 条通知"
        self.assertEqual(ac._deadline_fallback_answer(text, 3, {"web_search"}), text)

    def test_deadline_fallback_without_text_is_honest(self):
        answer = ac._deadline_fallback_answer("", 4, {"web_search", "web_fetch"})
        self.assertIn("web_fetch", answer)
        self.assertIn("不作猜测", answer)

    def test_top_level_exception_still_produces_result(self):
        def crash(*args, **kwargs):
            raise RuntimeError("backend exploded")

        with mock.patch.object(ac, "_run_builtin_agent", crash):
            result = ac.run_agent(_config())
        self.assertIn("执行异常", result.answer)
        self.assertTrue(Path(result.trace_path).exists())


if __name__ == "__main__":
    unittest.main()
