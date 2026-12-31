"""Tool-call / tool-result pairing regression.

Platform symptom (v35): a model response with two tool calls, but the next request only
carried one result — the Trace tab then shows 未收到工具结果, which reads like the agent
fabricated tool usage.  Root cause: the governor replaced the whole ``tool_calls`` list
(new id, others dropped).

Rule enforced here: **every tool_call id that appears in an assistant message must be
answered by exactly one tool message in the request that follows.**
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hb_agent.agent_core as ac  # noqa: E402
from hb_agent.governor import SearchFetchGovernor  # noqa: E402
from hb_agent.config import AgentConfig  # noqa: E402


class _StubTools:
    """Registry stub: two search calls per round, no network."""

    def schemas(self):
        return [
            {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "web_fetch", "parameters": {"type": "object"}}},
        ]

    def execute(self, name, args, ctx):  # noqa: ANN001
        if name == "web_search":
            return (
                "Query: 测试\nBackends: bing | Results: 1\n\n1. [bing] 华南理工大学计算机学院\n"
                "   URL: https://www2.scut.edu.cn/cs/22291/list.htm\n"
            )
        return "URL: https://www2.scut.edu.cn/cs/22291/list.htm\nMode: http\nHTTP: 200\n2024-08-15 通知A"


def _tool_call(call_id: str, name: str, args: dict) -> dict:
    import json

    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def _resp(message: dict) -> dict:
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}


def _pairing_errors(payload: dict) -> list[str]:
    """Return ids that appear in an assistant message without a matching tool message."""
    messages = payload.get("messages") or []
    pending: set[str] = set()
    problems: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            ids = {str(tc.get("id", "")) for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict)}
            problems.extend(sorted(i for i in pending if i))
            pending = ids
        elif msg.get("role") == "tool":
            pending.discard(str(msg.get("tool_call_id", "")))
    problems.extend(sorted(i for i in pending if i))
    return problems


class ToolPairingTest(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.pop(k, None) for k in
                     ("HB_TIME_BUDGET_S", "HB_HARD_DEADLINE_S", "HB_MAX_TOOL_ROUNDS", "HB_BACKEND")}
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["HB_TRACE_DIR"] = self._tmp.name

    def tearDown(self):
        for key, value in self._env.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
        os.environ.pop("HB_TRACE_DIR", None)
        self._tmp.cleanup()

    def test_llm_tool_calls_stay_paired_without_governor_rewrite(self):
        requests: list[dict] = []

        def fake_call(**kwargs):  # noqa: ANN001
            requests.append(copy.deepcopy(kwargs["payload"]))
            round_no = len(requests)
            if round_no <= 2:
                return _resp({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tool_call(f"call_s1_{round_no}", "web_search", {"query": "华南理工大学 计算机学院 通知"}),
                        _tool_call(f"call_s2_{round_no}", "web_search", {"query": "华南理工大学 本科生通知 2024"}),
                    ],
                })
            return _resp({"role": "assistant", "content": "16"})

        config = AgentConfig(
            base_url="http://127.0.0.1:9/v1",
            api_key="sk-test-not-real",
            prompt=("进入华南理工大学计算机科学与工程学院官方网站，统计 2024 年 8 月 1 日至 2024 年 9 月 30 日"
                    "共发布多少条本科生通知？"),
            model="test-model",
            backend="builtin",
            cwd=Path(tempfile.gettempdir()),
            max_turns=8,
        )
        with mock.patch.object(ac, "call_chat_completions", fake_call), \
             mock.patch.object(ac, "build_default_registry", lambda **kw: _StubTools()):
            result = ac.run_agent(config)

        self.assertTrue(result.answer.strip())
        self.assertGreaterEqual(len(requests), 3)
        for idx, payload in enumerate(requests):
            self.assertEqual(_pairing_errors(payload), [], f"request #{idx} 存在未配对的 tool_call")

        # no governor rewrite: the LLM's two tool calls per round are all executed/paired
        trace_text = Path(result.trace_path).read_text(encoding="utf-8")
        self.assertNotIn("SKIPPED by governor", trace_text)
        self.assertNotIn("search-fetch-governor", trace_text)


class GovernorFinalKeepsIdsTest(unittest.TestCase):
    """When the governor closes a tool-calling response, its ids must stay answerable."""

    def test_final_after_blocked_refetch_keeps_call_id(self) -> None:
        blocked = "URL: https://zhuanlan.zhihu.com/p/688654692\nMode: http\nHTTP: 403\nWARNING: little text"
        messages = [
            {"role": "user", "content": "田景仁获得什么奖项，指导老师是谁"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "s1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": json.dumps({"query": "太原理工大学 田景仁"})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "s1",
                "content": "1. 相关\nURL: https://zhuanlan.zhihu.com/p/688654692\n摘要",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "f1",
                        "type": "function",
                        "function": {"name": "web_fetch", "arguments": json.dumps({"url": "https://zhuanlan.zhihu.com/p/688654692"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "f1", "content": blocked},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "b1",
                        "type": "function",
                        "function": {"name": "browser_fetch", "arguments": json.dumps({"url": "https://zhuanlan.zhihu.com/p/688654692"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "b1", "content": blocked},
        ]
        response = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "f2",
                                "type": "function",
                                "function": {
                                    "name": "web_fetch",
                                    "arguments": json.dumps({"url": "https://zhuanlan.zhihu.com/p/688654692"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        governor = SearchFetchGovernor()
        # No search tool available and no untouched candidate left: the governor can only
        # close the loop, and it must keep the model's id answerable while doing so.
        notes = governor.process_response(
            messages, response, available_tool_names={"web_fetch", "browser_fetch"}
        )
        self.assertTrue(notes)
        message = response["choices"][0]["message"]
        self.assertFalse(message.get("tool_calls"))
        self.assertTrue(message.get("content"))
        suppressed = [str(tc.get("id")) for tc in governor.suppressed_calls]
        self.assertIn("f2", suppressed)


if __name__ == "__main__":
    unittest.main()
