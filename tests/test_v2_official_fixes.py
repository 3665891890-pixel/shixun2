"""Regression tests for the v23-v34 official-run fixes.

Three failures drove these tests:
* governance never ran on the scored path (builtin loop bypassed the bridge),
* sequential pagination with a page cap could never reach a deep date window,
* a blocked deep URL was treated as "site is gone" instead of "wrong path guess".

Also covers the new scholarly metadata tool that replaces pinyin guessing.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hb_agent import agent_core, scholar_plugin, web_plugins
from hb_agent.config import AgentConfig
from hb_agent.tools import ToolContext, ToolRegistry, ToolSpec
from hb_agent.trace import TraceWriter


def _page_html(page: int, dates: list[str], total_pages: int = 136) -> str:
    rows = "".join(
        f"<li><a href='/cs/2024/0902/c22291a{page:03d}{idx}/page.htm'>{date} 通知 {idx}</a>"
        f"<span>{date}</span></li>"
        for idx, date in enumerate(dates)
    )
    return (
        "<html><body><ul>" + rows + "</ul>"
        f"<a href='/cs/22291/list2.htm'>下一页</a>"
        f"<a href='/cs/22291/list{total_pages}.htm'>末页</a>"
        "</body></html>"
    )


class ArchiveDateJumpTest(unittest.TestCase):
    """A 136-page column must be jumped by date, not crawled page by page."""

    def test_walk_archive_jumps_over_newer_pages(self) -> None:
        total_pages = 136
        page_dates: dict[int, list[str]] = {}
        for page in range(1, total_pages + 1):
            if page <= 2:
                page_dates[page] = ["2026-01-07", "2026-01-02", "2025-12-30"]
            elif page < 28:
                page_dates[page] = ["2025-06-20", "2025-06-10", "2025-06-01"]
            elif page == 28:
                page_dates[page] = ["2024-10-05", "2024-10-01", "2024-10-01"]
            elif page == 29:
                page_dates[page] = ["2024-09-30", "2024-09-10", "2024-09-02"]
            elif page == 30:
                page_dates[page] = ["2024-07-20", "2024-07-08", "2024-07-01"]
            else:
                page_dates[page] = ["2024-01-05", "2024-01-04", "2024-01-03"]

        fetched: list[str] = []

        def fake_read(url, **_kwargs):
            fetched.append(url)
            page = web_plugins._page_index(url) or 1
            html_text = _page_html(page, page_dates.get(page, []), total_pages)
            return html_text.encode("utf-8"), "text/html; charset=utf-8", url, 200

        with mock.patch.object(web_plugins, "_read_http_bytes", side_effect=fake_read):
            walk = web_plugins.walk_archive(
                "https://www2.scut.edu.cn/cs/22291/list.htm",
                "2024-08-01",
                "2024-09-30",
                deadline_s=25.0,
            )

        self.assertEqual(walk["in_range"], 3)
        self.assertGreaterEqual(walk["jumps"], 1)
        self.assertEqual(walk["total_pages"], total_pages)
        self.assertLess(walk["pages"], 20, "date jump should keep the walk short")
        self.assertTrue(
            any(web_plugins._page_index(u) and web_plugins._page_index(u) >= 28 for u in fetched),
            f"expected a jump to the 2024 window, fetched={fetched}",
        )

    def test_zero_in_range_below_deeper_archive_is_flagged(self) -> None:
        def fake_read(url, **_kwargs):
            page = web_plugins._page_index(url) or 1
            html_text = _page_html(page, ["2026-01-07"], total_pages=136)
            return html_text.encode("utf-8"), "text/html; charset=utf-8", url, 200

        with mock.patch.object(web_plugins, "_read_http_bytes", side_effect=fake_read):
            with mock.patch.object(web_plugins, "walk_archive") as walk:
                walk.return_value = {
                    "pages": 2,
                    "in_range": 0,
                    "entries": [],
                    "date_min": "2026-01-07",
                    "date_max": "2026-01-07",
                    "stopped_reason": "no_next_page",
                    "possible_js_shell": False,
                    "total_pages": 136,
                    "jumps": 0,
                }
                suffix = web_plugins.archive_walk_suffix(
                    "https://www2.scut.edu.cn/cs/22291/list.htm",
                    "Pagination/archive links: none",
                    "统计2024年8月1日至2024年9月30日共发布多少条通知",
                )
        self.assertIn("不等于确实没有", suffix)


class ScholarLookupTest(unittest.TestCase):
    def test_formats_crossref_authors_and_doi(self) -> None:
        payload = {
            "message": {
                "items": [
                    {
                        "title": ["Sw-YoloX: An anchor-free detector based transformer"],
                        "author": [
                            {
                                "given": "Jiangang",
                                "family": "Ding",
                                "affiliation": [{"name": "South China University of Technology"}],
                            }
                        ],
                        "issued": {"date-parts": [[2023]]},
                        "container-title": ["Expert Systems with Applications"],
                        "DOI": "10.1016/j.eswa.2023.119560",
                        "is-referenced-by-count": 12,
                    }
                ]
            }
        }

        calls: list[str] = []

        def fake_json(url, timeout_s=0):
            calls.append(url)
            if "crossref" in url:
                return payload
            return {"results": []}

        with mock.patch.object(scholar_plugin, "_http_json", side_effect=fake_json):
            text = scholar_plugin.lookup(query="Sw-YoloX sea surface object detection")

        self.assertIn("Jiangang Ding", text)
        self.assertIn("South China University of Technology", text)
        self.assertIn("10.1016/j.eswa.2023.119560", text)
        self.assertIn("不要凭拼音猜测", text)
        self.assertTrue(any("crossref" in url for url in calls))

    def test_requires_query_or_doi(self) -> None:
        self.assertIn("ERROR", scholar_plugin.lookup())


class BuiltinGovernorWiringTest(unittest.TestCase):
    """The scored builtin path must emit governor interventions, like the bridge path."""

    def test_refusal_without_tools_is_respected_no_forced_search(self) -> None:
        registry = ToolRegistry()
        executed: list[str] = []

        def fake_search(args, ctx):
            executed.append("web_search")
            return (
                "Query: test\nBackends: fake | Results: 1\n\n"
                "1. [fake] 通知列表\n   URL: https://example.edu.cn/list.htm\n   Snippet: 列表"
            )

        def fake_fetch(args, ctx):
            executed.append("web_fetch")
            return "URL: https://example.edu.cn/list.htm\nTitle: 通知"

        registry.register(
            ToolSpec(
                name="web_search",
                description="search",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                handler=fake_search,
            )
        )
        registry.register(
            ToolSpec(
                name="web_fetch",
                description="fetch",
                parameters={"type": "object", "properties": {"url": {"type": "string"}}},
                handler=fake_fetch,
            )
        )

        responses = [
            # LLM decides to answer without calling tools; the loop must pass it through.
            {"choices": [{"message": {"content": "无法核实该信息。"}}]},
        ]

        def fake_chat(**_kwargs):
            # Serve fresh copies so governor in-place mutations do not change later turns.
            return copy.deepcopy(queue.pop(0)) if len(queue) > 1 else copy.deepcopy(queue[0])

        queue = list(responses)

        tmp = Path(tempfile.mkdtemp())
        config = AgentConfig(
            base_url="http://127.0.0.1:1",
            api_key="k",
            prompt="统计2024年8月1日至2024年9月30日某栏目共发布多少条通知",
            cwd=tmp,
            max_turns=4,
        )

        with mock.patch.object(agent_core, "call_chat_completions", side_effect=fake_chat):
            with TraceWriter(tmp / "trace.jsonl", secret="k") as trace:
                result = agent_core._run_builtin_agent(config, trace, registry=registry)

        records = [
            json.loads(line)
            for line in (tmp / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        sources = {rec.get("source") for rec in records}
        self.assertNotIn("search-fetch-governor", sources)
        self.assertEqual(executed, [])
        self.assertIn("无法核实", result.answer)


class ImageUrlOcrTest(unittest.TestCase):
    def test_fetch_on_image_url_routes_to_ocr(self) -> None:
        png = b"\x89PNG\r\n\x1a\n" + b"0" * 64

        def fake_read(url, **_kwargs):
            return png, "image/png", url, 200

        with mock.patch.object(web_plugins, "_read_http_bytes", side_effect=fake_read):
            with mock.patch("hb_agent.ocr_plugin.is_enabled", return_value=True):
                with mock.patch(
                    "hb_agent.ocr_plugin.ocr_image",
                    return_value={"ok": True, "text": "十一月互动榜 第一名 某某", "lines": [1]},
                ):
                    payload = web_plugins.fetch_page("https://wx1.sinaimg.cn/large/demo.jpg")

        self.assertEqual(payload["fetch_mode"], "ocr")
        self.assertIn("互动榜", payload["content"])


class SiteEntryHintsTest(unittest.TestCase):
    def test_blocked_deep_url_reports_root_form_action(self) -> None:
        home = (
            "<html><body><form action='/towers'><input name='searchString' /></form>"
            "<a href='/towers.php?searchString='>Search towers</a>"
            "<p>" + "x" * 400 + "</p></body></html>"
        )

        def fake_read(url, **_kwargs):
            return home.encode("utf-8"), "text/html; charset=utf-8", url, 200

        with mock.patch.object(web_plugins, "_read_http_bytes", side_effect=fake_read):
            hints = web_plugins.site_entry_hints("https://dove.cccbr.org.uk/detail.php?id=1")

        self.assertIn("Site entry hints", hints)
        self.assertIn("/towers", hints)
        self.assertIn("searchString", hints)


class QueryFallbackTest(unittest.TestCase):
    def test_long_chinese_question_reduces_to_keywords(self) -> None:
        query = "请问南京邮电大学计算机学院2017年学术报告有哪些，分别是谁做的报告？"
        simplified = web_plugins.simplify_search_query(query)
        self.assertIn("南京邮电大学", simplified)
        self.assertNotIn("请问", simplified)
        self.assertNotIn("？", simplified)
        self.assertLess(len(simplified), len(query))

    def test_operators_and_quotes_survive_simplification(self) -> None:
        simplified = web_plugins.simplify_search_query(
            'site:anthropic.com "broad filter" 移除的 token 比例是多少'
        )
        self.assertIn("site:anthropic.com", simplified)
        self.assertIn("broad filter", simplified)

    def test_transient_empty_is_retried_with_same_query(self) -> None:
        """Wave 1b: a single empty answer is retried before spending a query rewrite."""
        calls: list[str] = []

        def fake_backend(query, limit, timeout_s):
            calls.append(query)
            if len(calls) == 1:  # first answer is empty, second one is a normal SERP
                return []
            return [
                web_plugins.SearchResult(
                    title="学术报告",
                    url="https://cs.njupt.edu.cn/xshd/list.htm",
                    snippet="2017 学术报告 安排",
                    source="fake",
                )
            ]

        with mock.patch.dict(web_plugins._BACKEND_REGISTRY, {"fake": fake_backend}):
            payload = web_plugins.multi_backend_search(
                "请问南京邮电大学计算机学院2017年学术报告有哪些，分别是谁做的报告？",
                backends=["fake"],
            )

        self.assertEqual(payload["result_count"], 1)
        self.assertEqual(payload["fallback_query"], "")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])

    def test_zero_recall_retries_with_keyword_query(self) -> None:
        calls: list[str] = []

        def fake_backend(query, limit, timeout_s):
            calls.append(query)
            if len(calls) <= 2:  # both attempts of the original query recall nothing
                return []
            return [
                web_plugins.SearchResult(
                    title="学术报告",
                    url="https://cs.njupt.edu.cn/xshd/list.htm",
                    snippet="2017 学术报告 安排",
                    source="fake",
                )
            ]

        with mock.patch.dict(web_plugins._BACKEND_REGISTRY, {"fake": fake_backend}):
            payload = web_plugins.multi_backend_search(
                "请问南京邮电大学计算机学院2017年学术报告有哪些，分别是谁做的报告？",
                backends=["fake"],
            )

        self.assertEqual(payload["result_count"], 1)
        self.assertTrue(payload["fallback_query"])
        self.assertNotEqual(payload["fallback_query"], payload["query"])
        self.assertEqual(len(calls), 3)


class CsvExportTest(unittest.TestCase):
    def test_csv_links_and_preview(self) -> None:
        page = (
            "<html><body><table><tr><td>Arundel</td></tr></table>"
            "<a href='/towers.csv?searchString=Arundel'>Download as CSV</a>"
            "</body></html>"
        )
        links = web_plugins._csv_links(page, "https://dove.cccbr.org.uk/towers.php?x=1")
        self.assertEqual(links, ["https://dove.cccbr.org.uk/towers.csv?searchString=Arundel"])

        csv_body = "Tower,Bells,Tenor\nArundel,8,15-2-3\nB,6,10-0-0\n"

        def fake_read(url, **_kwargs):
            return csv_body.encode("utf-8"), "text/csv", url, 200

        with mock.patch.object(web_plugins, "_read_http_bytes", side_effect=fake_read):
            preview = web_plugins.csv_preview_suffix(links[0])

        self.assertIn("rows_total=2", preview)
        self.assertIn("Arundel,8,15-2-3", preview)


if __name__ == "__main__":
    unittest.main()
