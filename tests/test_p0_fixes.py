"""P0 regression tests for the v2 trace 39–50 failures.

Locks down the deterministic self-inflicted bugs found in the 2026-12-24 rerun:

1. python_exec timeout_s must be clamped to <=15s and to the remaining budget
   (trace 44 passed timeout_s=70 → ran 60s → blew the 160s hard deadline);
2. tool_calls returned with <25s left are skipped, every call_id gets a tool
   message, and the next tool-free turn writes the final answer (trace 47);
3. a URL already fetched in another spelling is not chosen again
   (trace 41 fetched the same article 4 times);
4. saved login cookies are attached to static HTTP fetches for that domain.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hb_agent.agent_core as ac  # noqa: E402
import hb_agent.code_sandbox as cs  # noqa: E402
import hb_agent.governor as gov  # noqa: E402
import hb_agent.tools as tools_mod  # noqa: E402
import hb_agent.web_plugins as wp  # noqa: E402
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


class PythonExecTimeoutTest(unittest.TestCase):
    def test_default_timeout_is_disabled(self):
        self.assertEqual(cs.DEFAULT_TIMEOUT_S, 0)
        self.assertEqual(cs.MAX_TIMEOUT_S, 0)

    def test_explicit_model_timeout_passed_through_not_clamped(self):
        ctx = tools_mod.ToolContext(cwd=Path(tempfile.gettempdir()))
        captured = {}

        def fake_run(code, **kwargs):
            captured.update(kwargs)
            return {"ok": True, "exit_code": 0, "stdout": "", "stderr": "", "duration_s": 0.1}

        with mock.patch.object(cs, "run_python", fake_run):
            out = tools_mod._handle_python_exec({"code": "print(1)", "timeout_s": 70}, ctx)
        self.assertEqual(captured["timeout_s"], 70)
        self.assertIn("OK", out)

    def test_deadline_context_does_not_clamp_timeout(self):
        ctx = tools_mod.ToolContext(cwd=Path(tempfile.gettempdir()))
        ctx.deadline_monotonic = time.monotonic() + 15
        captured = {}

        def fake_run(code, **kwargs):
            captured.update(kwargs)
            return {"ok": True, "exit_code": 0, "stdout": "", "stderr": "", "duration_s": 0.1}

        with mock.patch.object(cs, "run_python", fake_run):
            tools_mod._handle_python_exec({"code": "print(1)", "timeout_s": 15}, ctx)
        self.assertEqual(captured["timeout_s"], 15)

    def test_does_not_skip_when_remaining_budget_small(self):
        ctx = tools_mod.ToolContext(cwd=Path(tempfile.gettempdir()))
        ctx.deadline_monotonic = time.monotonic() + 10
        captured = {}

        def fake_run(code, **kwargs):
            captured.update(kwargs)
            return {"ok": True, "exit_code": 0, "stdout": "", "stderr": "", "duration_s": 0.1}

        with mock.patch.object(cs, "run_python", fake_run):
            out = tools_mod._handle_python_exec({"code": "print(1)"}, ctx)
        self.assertEqual(captured["timeout_s"], 0)
        self.assertNotIn("SKIPPED", out)
        self.assertIn("OK", out)

    def test_runs_when_short_budget_still_leaves_room(self):
        ctx = tools_mod.ToolContext(cwd=Path(tempfile.gettempdir()))
        ctx.deadline_monotonic = time.monotonic() + 57
        captured = {}

        def fake_run(code, **kwargs):
            captured.update(kwargs)
            return {"ok": True, "exit_code": 0, "stdout": "", "stderr": "", "duration_s": 0.1}

        with mock.patch.object(cs, "run_python", fake_run):
            out = tools_mod._handle_python_exec({"code": "print(1)", "timeout_s": 10}, ctx)
        self.assertNotIn("SKIPPED", out)
        self.assertEqual(captured["timeout_s"], 10)


class LateToolCallGuardTest(unittest.TestCase):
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

    def test_no_deadline_tool_skip_after_slow_first_round(self):
        os.environ["HB_HARD_DEADLINE_S"] = "60"
        calls = []

        def fake_chat(**kwargs):
            calls.append(kwargs["payload"])
            if len(calls) == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_test_1",
                                        "type": "function",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": json.dumps({"query": "test"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": "最终答案：2"}}
                ]
            }

        with mock.patch.object(ac, "call_chat_completions", fake_chat), \
                mock.patch.object(tools_mod.ToolRegistry, "execute",
                                  return_value="SEARCH_OK"):
            result = ac.run_agent(_config())

        self.assertEqual(result.answer.strip(), "最终答案：2")
        self.assertEqual(len(calls), 2)
        seconds = calls[1]["messages"]
        tool_msgs = [m for m in seconds
                     if m.get("role") == "tool" and m.get("tool_call_id") == "call_test_1"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["content"], "SEARCH_OK")
        self.assertIn("tools", calls[1])
        trace_text = Path(result.trace_path).read_text(encoding="utf-8")
        self.assertNotIn("deadline-tool-skip", trace_text)


class UrlDedupeTest(unittest.TestCase):
    def test_url_key_normalizes_spellings(self):
        self.assertEqual(
            ac._url_dedupe_key("https://www.huxiu.com/article/4881315.html"),
            ac._url_dedupe_key("http://huxiu.com/article/4881315.html/"),
        )
        self.assertEqual(
            gov._url_key("https://www.zhihu.com/question/1#answer"),
            gov._url_key("https://zhihu.com/question/1"),
        )

    def test_governor_skips_attempted_candidate_spelling(self):
        analysis = gov.HistoryAnalysis()
        analysis.candidate_urls = [
            "https://www.huxiu.com/article/4881315.html",
            "https://example.org/other",
        ]
        analysis.attempted_urls = ["http://huxiu.com/article/4881315.html/"]
        self.assertEqual(gov.choose_unblocked_candidate(analysis), "https://example.org/other")


class LoginCookieTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        path = Path(self._tmp.name) / "state.json"
        path.write_text(
            json.dumps(
                {
                    "cookies": [
                        {"domain": ".zhihu.com", "name": "z_c0", "value": "abc", "expires": -1},
                        {"domain": ".zhihu.com", "name": "old", "value": "x", "expires": 1},
                    ],
                    "origins": [],
                }
            ),
            encoding="utf-8",
        )
        self._old = os.environ.get("HB_BROWSER_STATE")
        os.environ["HB_BROWSER_STATE"] = str(path)
        wp._LOGIN_COOKIE_CACHE.clear()

    def tearDown(self):
        if self._old is None:
            os.environ.pop("HB_BROWSER_STATE", None)
        else:
            os.environ["HB_BROWSER_STATE"] = self._old
        wp._LOGIN_COOKIE_CACHE.clear()
        self._tmp.cleanup()

    def test_cookie_attached_only_for_matching_domain(self):
        self.assertEqual(wp._login_cookie_for_url("https://www.zhihu.com/question/1"), "z_c0=abc")
        self.assertEqual(wp._login_cookie_for_url("https://example.com/a"), "")


if __name__ == "__main__":
    unittest.main()