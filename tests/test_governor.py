import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hb_agent import web_plugins
from hb_agent.governor import (
    SearchFetchGovernor,
    alternative_search_query,
    required_slots,
)
from hb_agent.trace import export_trace_json


TOOLS = {"mcp__web__search", "mcp__web__fetch", "mcp__web__browser_fetch"}


def assistant_tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        ],
    }


def response_with(content: str = "", tool_name: str = "", arguments: dict | None = None) -> dict:
    message: dict = {"role": "assistant", "content": content}
    finish = "stop"
    if tool_name:
        message["tool_calls"] = [
            {
                "id": "current",
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(arguments or {}, ensure_ascii=False),
                },
            }
        ]
        finish = "tool_calls"
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}


class SearchFetchGovernorTest(unittest.TestCase):
    def test_early_refusal_after_search_forces_fetch(self):
        messages = [
            {"role": "user", "content": "请查知乎某问题下最高赞回答是谁"},
            assistant_tool_call("s1", "mcp__web__search", {"query": "知乎 最高赞"}),
            {
                "role": "tool",
                "tool_call_id": "s1",
                "content": "1. 示例结果\nURL: https://www.zhihu.com/question/1/answer/2\n摘要",
            },
        ]
        resp = response_with("无法核实最高赞用户。")
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(len(notes), 1)
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "mcp__web__fetch")
        self.assertIn("zhihu.com", json.loads(tc["function"]["arguments"])["url"])

    def test_repeated_search_response_is_replaced_by_fetch(self):
        messages = [
            {"role": "user", "content": "请检索并打开官网通知"},
            assistant_tool_call("s1", "mcp__web__search", {"query": "第一次搜索"}),
            {"role": "tool", "tool_call_id": "s1", "content": "URL: https://example.edu/list"},
        ]
        resp = response_with(tool_name="mcp__web__search", arguments={"query": "第二次搜索"})
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(len(notes), 1)
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "mcp__web__fetch")

    def test_successful_fetch_allows_final_answer(self):
        body = "通知正文" * 80
        messages = [
            {"role": "user", "content": "请统计通知数量"},
            assistant_tool_call("f1", "mcp__web__fetch", {"url": "https://example.edu/a"}),
            {"role": "tool", "tool_call_id": "f1", "content": f"URL: https://example.edu/a\n{body}"},
        ]
        resp = response_with("答案是 3 条。")
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(notes, [])
        self.assertNotIn("tool_calls", resp["choices"][0]["message"])

    def test_forced_final_is_not_overridden(self):
        messages = [{"role": "user", "content": "请查网页"}]
        resp = response_with("无法核实")
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS, forced_final=True
        )
        self.assertEqual(notes, [])

    def test_blocked_repeated_fetch_switches_to_browser(self):
        blocked = "WARNING: HTTP 403 blocked by visitor verification"
        messages = [
            {"role": "user", "content": "打开微博主页"},
            assistant_tool_call("f1", "mcp__web__fetch", {"url": "https://weibo.com/u/1"}),
            {"role": "tool", "tool_call_id": "f1", "content": blocked},
        ]
        resp = response_with(
            tool_name="mcp__web__fetch", arguments={"url": "https://weibo.com/u/1"}
        )
        governor = SearchFetchGovernor()
        notes = governor.process_response(messages, resp, available_tool_names=TOOLS)
        self.assertEqual(len(notes), 1)
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "mcp__web__browser_fetch")

    def test_unsupported_answer_after_blocked_fetch_uses_browser(self):
        blocked = "WARNING: login required"
        messages = [
            {"role": "user", "content": "请打开这个抖音主页并报告所在地 https://example.com/u"},
            assistant_tool_call("f1", "mcp__web__fetch", {"url": "https://example.com/u"}),
            {"role": "tool", "tool_call_id": "f1", "content": blocked},
        ]
        resp = response_with("她的所在地是广东。")
        governor = SearchFetchGovernor()
        notes = governor.process_response(messages, resp, available_tool_names=TOOLS)
        self.assertEqual(len(notes), 1)
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "mcp__web__browser_fetch")
        args = json.loads(tc["function"]["arguments"])
        self.assertEqual(args["url"], "https://example.com/u")

    def test_blocked_first_candidate_fetches_second_search_result(self):
        blocked = "WARNING: HTTP 403 forbidden"
        messages = [
            {"role": "user", "content": "请查明某榜单第一名"},
            assistant_tool_call(
                "s1",
                "mcp__web__search",
                {"query": "某榜单"},
            ),
            {
                "role": "tool",
                "tool_call_id": "s1",
                "content": (
                    "1. 原站\nURL: https://blocked.example/post\n摘要\n"
                    "2. 转载\nURL: https://mirror.example/post\n转载全文"
                ),
            },
            assistant_tool_call(
                "f1",
                "mcp__web__fetch",
                {"url": "https://blocked.example/post"},
            ),
            {"role": "tool", "tool_call_id": "f1", "content": blocked},
        ]
        resp = response_with("无法核实第一名。")
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(len(notes), 1)
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "mcp__web__fetch")
        self.assertEqual(
            json.loads(tc["function"]["arguments"])["url"],
            "https://mirror.example/post",
        )

    def test_after_static_and_browser_blocked_uses_alternative_search(self):
        blocked = "WARNING: visitor verification HTTP 403"
        url = "https://weibo.com/u/123"
        messages = [
            {"role": "user", "content": "查微博互动榜第一昵称"},
            assistant_tool_call("f1", "mcp__web__fetch", {"url": url}),
            {"role": "tool", "tool_call_id": "f1", "content": blocked},
            assistant_tool_call("b1", "mcp__web__browser_fetch", {"url": url}),
            {"role": "tool", "tool_call_id": "b1", "content": blocked},
        ]
        resp = response_with("无法核实昵称。")
        governor = SearchFetchGovernor()
        notes = governor.process_response(messages, resp, available_tool_names=TOOLS)
        self.assertEqual(len(notes), 1)
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "mcp__web__search")
        query = json.loads(tc["function"]["arguments"])["query"]
        self.assertIn("微博", query)
        # 排名题走站内化改写（微博用「互动榜/榜单」而非知乎的「赞同数」）。
        self.assertTrue("互动榜" in query or "榜单" in query)
        self.assertNotIn("赞同数", query)
        self.assertIn("微博", alternative_search_query("原题", [url]))


class Trace37RepeatFetchTest(unittest.TestCase):
    """v37/q1: the agent re-fetched the same 403 Zhihu URL four times.

    The trace shows search(0 results) -> search(1 unrelated Zhihu hit) -> fetch that same
    URL four times, each answering ``HTTP: 403``.  The governor must stop issuing a fetch
    for a URL that already failed, and must never let the loop burn all rounds on it.
    """

    URL = "https://zhuanlan.zhihu.com/p/688654692"
    BLOCKED = f"URL: {URL}\nMode: http\nHTTP: 403\nWARNING: Page returned very little text"

    def _messages(self, repeats: int) -> list[dict]:
        messages = [{"role": "user", "content": "田景仁和 Ap0log1ze 团队各自获得什么奖项，指导老师是谁"}]
        messages.append(
            assistant_tool_call(
                "s1",
                "mcp__web__search",
                {"query": "太原理工大学 田景仁 信息安全竞赛"},
            )
        )
        messages.append({"role": "tool", "tool_call_id": "s1", "content": f"1. 相关\nURL: {self.URL}\n摘要"})
        for index in range(repeats):
            messages.append(assistant_tool_call(f"f{index}", "mcp__web__fetch", {"url": self.URL}))
            messages.append({"role": "tool", "tool_call_id": f"f{index}", "content": self.BLOCKED})
        return messages

    def test_blocked_url_is_not_fetched_again(self) -> None:
        governor = SearchFetchGovernor()
        # First re-request after two blocked fetches: allowed to switch to browser render.
        messages = self._messages(2)
        resp = response_with(tool_name="mcp__web__fetch", arguments={"url": self.URL})
        governor.process_response(messages, resp, available_tool_names=TOOLS)
        first = resp["choices"][0]["message"].get("tool_calls") or []
        if first:
            self.assertNotEqual(
                (first[0]["function"]["name"], json.loads(first[0]["function"]["arguments"]).get("url")),
                ("mcp__web__fetch", self.URL),
            )

        # After the browser render is also blocked, no further fetch of that URL is issued.
        messages = self._messages(3)
        messages.append(assistant_tool_call("b1", "mcp__web__browser_fetch", {"url": self.URL}))
        messages.append({"role": "tool", "tool_call_id": "b1", "content": self.BLOCKED})
        for _ in range(4):
            resp = response_with(tool_name="mcp__web__fetch", arguments={"url": self.URL})
            governor.process_response(messages, resp, available_tool_names=TOOLS)
            calls = resp["choices"][0]["message"].get("tool_calls") or []
            if calls:
                name = calls[0]["function"]["name"]
                url = json.loads(calls[0]["function"]["arguments"]).get("url", "")
                self.assertFalse(
                    name == "mcp__web__fetch" and url == self.URL,
                    "governor re-issued a fetch for an already-blocked URL",
                )


class TimeoutAndTruncationRecoveryTest(unittest.TestCase):
    def test_timeout_is_recorded_as_blocked_and_does_not_force_stale_fetch(self):
        messages = [
            {"role": "user", "content": "查伦敦野马队 heritage number 341 球员身高"},
            assistant_tool_call("s1", "mcp__web__search", {"query": "London Broncos heritage number 341"}),
            {
                "role": "tool",
                "tool_call_id": "s1",
                "content": (
                    "1. 列表页\nURL: https://blocked.example/list\n摘要\n"
                    "2. 镜像页\nURL: https://mirror.example/list\n摘要"
                ),
            },
            assistant_tool_call(
                "f1",
                "mcp__web__fetch",
                {"url": "https://blocked.example/list", "max_chars": 100000},
            ),
            {
                "role": "tool",
                "tool_call_id": "f1",
                "content": "[web_fetch] TIMED OUT after 45s: 工具在限定时间内没有返回，已放弃本次调用并继续（不是没有返回结果）。",
            },
        ]
        resp = response_with(
            tool_name="mcp__web__search",
            arguments={"query": '"heritage number 341" London Broncos height'},
        )
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(notes, [])
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "mcp__web__search")

    def test_truncated_fetch_retry_raises_max_chars_on_same_url(self):
        url = "https://www.zhihu.com/question/999"
        body = "URL: " + url + "\nMode: zhihu-api HTTP: 200\n" + ("回答内容 " * 80) + "\n... [truncated 2044 chars]"
        messages = [
            {"role": "user", "content": "知乎问题下多跳赞同关系"},
            assistant_tool_call("s1", "mcp__web__search", {"query": "知乎 问题"}),
            {
                "role": "tool",
                "tool_call_id": "s1",
                "content": (
                    "1. 问题页\nURL: " + url + "\n摘要\n"
                    "2. 无关候选\nURL: https://unrelated.example/ad\n摘要"
                ),
            },
            assistant_tool_call(
                "f1", "mcp__web__fetch", {"url": url, "max_chars": 12000}
            ),
            {"role": "tool", "tool_call_id": "f1", "content": body},
        ]
        resp = response_with(
            tool_name="mcp__web__fetch", arguments={"url": url, "max_chars": 12000}
        )
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(len(notes), 1)
        self.assertIn("提高 max_chars", notes[0])
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        args = json.loads(tc["function"]["arguments"])
        self.assertEqual(tc["function"]["name"], "mcp__web__fetch")
        self.assertEqual(args["url"], url)
        self.assertEqual(args["max_chars"], 24000)


class ArchiveSuffixTest(unittest.TestCase):
    def test_shared_archive_walk_uses_date_range(self):
        page = "Pagination/archive links: list2.htm"
        prompt = "统计 2026年5月1日 至 2026年5月31日 共发布多少条通知"
        fake_walk = {
            "pages": 2,
            "in_range": 3,
            "entries": [("2026-05-02", "通知 A")],
        }
        with mock.patch.object(web_plugins, "walk_archive", return_value=fake_walk) as walk:
            suffix = web_plugins.archive_walk_suffix(
                "https://example.edu/list.htm", page, prompt
            )
        walk.assert_called_once()
        self.assertIn("entries_in_range=3", suffix)
        self.assertIn("2026-05-02 通知 A", suffix)


class TraceJsonExportTest(unittest.TestCase):
    def test_export_json_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            jsonl = Path(td) / "trace.jsonl"
            jsonl.write_text(
                "\n".join(
                    [
                        json.dumps({"seq": 0, "turn": 1, "time": 1, "role": "user", "content": "q"}),
                        json.dumps(
                            {
                                "seq": 1,
                                "turn": 1,
                                "time": 2,
                                "role": "tool",
                                "name": "fetch",
                                "arguments": {"url": "https://x"},
                                "result": "ok",
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )
            out = export_trace_json(jsonl, question="q", answer="a", elapsed_s=1.2)
            self.assertIsNotNone(out)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["format"], "hb_agent_trace_json_export_v1")
            self.assertEqual(payload["summary"]["tool_count"], 1)
            self.assertEqual(payload["answer"], "a")


class SlotCoverageTest(unittest.TestCase):
    QUESTION = (
        "2017 年，方旭明博士和盛胜利教授分别在南京邮电大学仙林校区计算机学科楼 327 会议室"
        "进行过学术报告。请查明两场报告各自实际举行的日期。"
    )

    def test_required_slots_extracts_both_named_subjects(self):
        self.assertEqual(required_slots(self.QUESTION), ["方旭明", "盛胜利"])

    def test_partial_answer_triggers_followup_search(self):
        body = "学术报告正文" * 80
        messages = [
            {"role": "user", "content": self.QUESTION},
            assistant_tool_call("s1", "mcp__web__search", {"query": "方旭明 盛胜利 报告"}),
            {"role": "tool", "tool_call_id": "s1", "content": "URL: https://cs.njupt.edu.cn/a.htm"},
            assistant_tool_call("f1", "mcp__web__fetch", {"url": "https://cs.njupt.edu.cn/a.htm"}),
            {
                "role": "tool",
                "tool_call_id": "f1",
                "content": f"URL: https://cs.njupt.edu.cn/a.htm\n{body}",
            },
        ]
        resp = response_with("方旭明博士的报告实际举行日期为2017年5月24日。")
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(len(notes), 1)
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "mcp__web__search")
        self.assertIn("盛胜利", json.loads(tc["function"]["arguments"])["query"])

    def test_full_answer_passes_through(self):
        body = "学术报告正文" * 80
        messages = [
            {"role": "user", "content": self.QUESTION},
            assistant_tool_call("s1", "mcp__web__search", {"query": "方旭明 盛胜利 报告"}),
            {"role": "tool", "tool_call_id": "s1", "content": "URL: https://cs.njupt.edu.cn/a.htm"},
            assistant_tool_call("f1", "mcp__web__fetch", {"url": "https://cs.njupt.edu.cn/a.htm"}),
            {
                "role": "tool",
                "tool_call_id": "f1",
                "content": f"URL: https://cs.njupt.edu.cn/a.htm\n{body}",
            },
        ]
        resp = response_with("方旭明：2017-05-24；盛胜利：2017-06-08。")
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(notes, [])
        self.assertNotIn("tool_calls", resp["choices"][0]["message"])

    def test_alternative_search_rotates_wording(self):
        first = alternative_search_query("知乎大V领域", ["https://www.zhihu.com/q/1"])
        second = alternative_search_query("知乎大V领域", ["https://www.zhihu.com/q/1"], 1)
        self.assertNotEqual(first, second)
        self.assertIn("知乎", first)


if __name__ == "__main__":
    unittest.main()
