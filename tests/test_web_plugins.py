"""Unit and live-dsh integration tests for Phase 2 web search/fetch plugins."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hb_agent import browser_plugin, web_plugins
from hb_agent.agent_core import _ensure_headless_profile_patch
from hb_agent.mcp_web_server import handle_request
from hb_agent.tools import ToolContext, build_default_registry
from hb_agent.web_plugins import (
    SearchResult,
    extract_readable_page,
    fetch_page,
    merge_search_results,
    parse_bing_html,
    parse_duckduckgo_html,
)
from tests.trace_assert import parse_hb_result, validate_trace


@contextmanager
def _env_vars(**updates: str | None) -> Iterator[None]:
    """Patch only the named env vars (Windows cannot restore a huge host env blob)."""
    previous = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


class _MockWebSite:
    """Serves a clean HTML article and a custom JSON search API for offline verification."""

    def __init__(self) -> None:
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def origin(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "_MockWebSite":
        site = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/article"):
                    html_doc = (
                        "<html><head><title>实训测试页</title><script>var secret='ignore';</script></head>"
                        "<body><h1>Harness Bench 指南</h1>"
                        "<p>核心原则是先搜索后查看，并用正文证据校验答案。关键词：ALPHA-9921。</p>"
                        "</body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_doc)))
                    self.end_headers()
                    self.wfile.write(html_doc)
                    return
                if self.path.startswith("/dynamic"):
                    shell_doc = (
                        "<html><head><title>动态页</title></head>"
                        "<body><div id='app'>Please enable javascript to view this page.</div>"
                        "<script>document.getElementById('app').textContent='DYNAMIC-TOKEN-7788';</script>"
                        "</body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(shell_doc)))
                    self.end_headers()
                    self.wfile.write(shell_doc)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/search":
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    payload = {
                        "results": [
                            {
                                "title": "Harness Bench 指南",
                                "url": f"{site.origin}/article",
                                "snippet": f"Match for {req.get('query', '')}",
                            }
                        ]
                    }
                    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(404)
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


class WebPluginUnitTests(unittest.TestCase):
    def test_parse_duckduckgo_and_bing(self) -> None:
        ddg_html = (
            '<div class="result"><a class="result__a" '
            'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa">Example A</a>'
            '<a class="result__snippet">Snippet <b>A</b></a></div>'
        )
        ddg = parse_duckduckgo_html(ddg_html)
        self.assertEqual(len(ddg), 1)
        self.assertEqual(ddg[0].url, "https://example.com/a")
        self.assertEqual(ddg[0].snippet, "Snippet A")

        bing_html = (
            '<li class="b_algo"><h2><a href="https://example.org/b">Example B</a></h2>'
            '<p>Snippet <strong>B</strong></p></li>'
        )
        bing = parse_bing_html(bing_html)
        self.assertEqual(len(bing), 1)
        self.assertEqual(bing[0].url, "https://example.org/b")
        self.assertEqual(bing[0].snippet, "Snippet B")

        import base64

        target = "https://www.rfc-editor.org/rfc/rfc1945"
        token = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
        redirect_html = (
            '<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;&amp;u=a1'
            f'{token}&amp;ntb=1">RFC 1945</a></h2><p>HTTP/1.0</p></li>'
        )
        decoded = parse_bing_html(redirect_html)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].url, target)

    def test_merge_dedup_and_boost(self) -> None:
        merged = merge_search_results(
            [
                (
                    "bing",
                    [
                        SearchResult("Top Bing", "https://www.example.com/shared/", "short", "bing"),
                        SearchResult("Only Bing", "https://onlybing.com", "b", "bing"),
                    ],
                ),
                (
                    "bocha",
                    [
                        SearchResult("Shared", "https://example.com/shared", "much longer snippet", "bocha"),
                    ],
                ),
            ]
        )
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["url"], "https://www.example.com/shared/")
        self.assertEqual(merged[0]["sources"], ["bing", "bocha"])
        self.assertEqual(merged[0]["snippet"], "much longer snippet")

    def test_extract_readable_and_blocked_detection(self) -> None:
        title, text, blocked = extract_readable_page(
            "<html><head><title>Verify</title></head><body>Please enable javascript</body></html>"
        )
        self.assertTrue(blocked)
        self.assertEqual(title, "Verify")

        long_body = "This is a real article with plenty of useful factual content. " * 5
        title2, text2, blocked2 = extract_readable_page(
            f"<html><head><title>Real</title><script>bad()</script></head><body><p>{long_body}</p></body></html>"
        )
        self.assertFalse(blocked2)
        self.assertEqual(title2, "Real")
        self.assertNotIn("bad()", text2)

    def test_mcp_protocol_handlers(self) -> None:
        init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        self.assertIsNotNone(init)
        assert init is not None
        self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")
        self.assertIn("browser_fetch", init["result"]["instructions"])

        with mock.patch.object(browser_plugin, "is_enabled", return_value=False):
            listed = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert listed is not None
        names = [t["name"] for t in listed["result"]["tools"]]
        self.assertEqual(
            names,
            ["search", "fetch", "list_skills", "load_skill", "python_exec", "ocr_image", "scholar_lookup", "table_check"],
        )
        fetch_schema = listed["result"]["tools"][1]["inputSchema"]["properties"]
        self.assertIn("render", fetch_schema)
        self.assertIsNone(handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_browser_plugin_is_optional_and_env_controlled(self) -> None:
        long_text = "动态渲染正文 " * 60
        with _env_vars(HB_BROWSER_FETCH=None, HB_ENABLE_BROWSER_FETCH=None):
            with mock.patch.object(browser_plugin, "playwright_installed", return_value=False):
                self.assertFalse(browser_plugin.is_enabled())
                self.assertIn("Playwright is not installed", browser_plugin.unavailable_reason() or "")

            with mock.patch.object(browser_plugin, "playwright_installed", return_value=True):
                # auto mode: active whenever playwright is installed
                self.assertTrue(browser_plugin.is_enabled())
                self.assertIsNone(browser_plugin.unavailable_reason())

            with _env_vars(HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"):
                with mock.patch.object(browser_plugin, "playwright_installed", return_value=True):
                    self.assertFalse(browser_plugin.is_enabled())
                    self.assertIn("disabled", browser_plugin.unavailable_reason() or "")

            with _env_vars(HB_BROWSER_FETCH=None, HB_ENABLE_BROWSER_FETCH="1"):
                with mock.patch.object(browser_plugin, "playwright_installed", return_value=True):
                    self.assertTrue(browser_plugin.is_enabled())

            # MCP advertises the optional tool only when enabled.
            with mock.patch.object(browser_plugin, "is_enabled", return_value=True):
                listed = handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
            assert listed is not None
            names = [t["name"] for t in listed["result"]["tools"]]
            self.assertEqual(
                names,
                [
                    "search",
                    "fetch",
                    "browser_fetch",
                    "list_skills",
                    "load_skill",
                    "python_exec",
                    "ocr_image",
                    "scholar_lookup",
                    "table_check",
                ],
            )

            # tools/call browser_fetch renders via the plugin and returns formatted payload.
            with _env_vars(HB_BROWSER_FETCH="on", HB_ENABLE_BROWSER_FETCH=None), mock.patch.object(
                browser_plugin, "playwright_installed", return_value=True
            ), mock.patch.object(browser_plugin, "_render_page_text", return_value=("动态标题", long_text)):
                called = handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "browser_fetch",
                            "arguments": {"url": "https://example.com/dynamic", "max_chars": 4000},
                        },
                    }
                )
            assert called is not None
            result = called["result"]
            self.assertFalse(result.get("isError", False), msg=str(result))
            text = result["content"][0]["text"]
            self.assertIn("Mode: playwright", text)
            self.assertIn("动态渲染正文", text)

    def test_dynamic_page_auto_fallback_and_force_render(self) -> None:
        site = _MockWebSite().start()
        long_text = "Playwright 渲染后的正文证据 ALPHA-9921 " * 10
        try:
            url = f"{site.origin}/dynamic"
            # Plugin disabled: static HTTP fetch keeps the warning and does not touch Playwright.
            with _env_vars(HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"):
                with mock.patch.object(browser_plugin, "_render_page_text") as render_mock:
                    static = fetch_page(url)
                render_mock.assert_not_called()
            self.assertEqual(static["fetch_mode"], "http")
            self.assertTrue(static["likely_js_or_blocked"])
            self.assertIn("warning", static)

            # Plugin enabled (auto): blocked HTML page is re-rendered automatically.
            with _env_vars(HB_BROWSER_FETCH=None, HB_ENABLE_BROWSER_FETCH=None), mock.patch.object(
                browser_plugin, "playwright_installed", return_value=True
            ), mock.patch.object(browser_plugin, "_render_page_text", return_value=("动态页", long_text)) as render_mock:
                auto = fetch_page(url)
            render_mock.assert_called_once()
            self.assertEqual(auto["fetch_mode"], "playwright")
            self.assertFalse(auto["likely_js_or_blocked"])
            self.assertIn("ALPHA-9921", auto["content"])
            self.assertNotIn("warning", auto)

            # render=True forces the browser path even for a normal static article.
            with _env_vars(HB_BROWSER_FETCH=None, HB_ENABLE_BROWSER_FETCH=None), mock.patch.object(
                browser_plugin, "playwright_installed", return_value=True
            ), mock.patch.object(browser_plugin, "_render_page_text", return_value=("动态页", long_text)):
                forced = fetch_page(f"{site.origin}/article", render=True)
            self.assertEqual(forced["fetch_mode"], "playwright")

            # render=True with plugin disabled degrades to HTTP + fallbacks instead of raising.
            with _env_vars(HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"):
                degraded = fetch_page(url, render=True)
            self.assertEqual(degraded["fetch_mode"], "http")
            self.assertIn("warning", degraded)
            self.assertIn("Playwright", degraded["warning"])
        finally:
            site.stop()

    def test_fetch_tolerates_http_errors_and_falls_back_to_reader(self) -> None:
        long_text = "Reader 提供的完整正文证据 READER-7788 " * 20

        def fake_read(url: str, **kwargs: Any) -> tuple[bytes, str, str, int]:
            if url.startswith("https://r.jina.ai/"):
                return long_text.encode("utf-8"), "text/plain; charset=utf-8", url, 200
            if url.endswith("/forbidden"):
                return b"<html><body>403 Forbidden</body></html>", "text/html", url, 403
            if url.endswith("/paper.pdf"):
                return b"%PDF-1.4 fake", "application/pdf", url, 200
            return b"<html><body>ok</body></html>", "text/html", url, 200

        with mock.patch.object(web_plugins, "_read_http_bytes", side_effect=fake_read):
            with _env_vars(HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"):
                blocked = web_plugins.fetch_page("https://example.org/forbidden")
            self.assertEqual(blocked["http_status"], 403)
            self.assertTrue(blocked["likely_js_or_blocked"])
            self.assertIn("HTTP 403", blocked["warning"])

            with _env_vars(HB_BROWSER_FETCH="off", HB_USE_JINA_READER="on"):
                rescued = web_plugins.fetch_page("https://example.org/forbidden")
            self.assertEqual(rescued["fetch_mode"], "jina")
            self.assertIn("READER-7788", rescued["content"])
            self.assertFalse(rescued["likely_js_or_blocked"])

            with mock.patch.object(
                web_plugins, "_read_http_bytes", return_value=(b"%PDF-1.4 fake", "application/pdf", "https://example.org/paper.pdf", 200)
            ), mock.patch.object(web_plugins, "_extract_pdf_text", return_value=""), _env_vars(
                HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"
            ):
                pdf = web_plugins.fetch_page("https://example.org/paper.pdf")
            self.assertTrue(pdf["likely_js_or_blocked"])
            self.assertIn("PDF", pdf["warning"])

    def test_firecrawl_provider_plugin_optional_and_used_when_keyed(self) -> None:
        from hb_agent import firecrawl_plugin

        with _env_vars(FIRECRAWL_API_KEY=None):
            self.assertFalse(firecrawl_plugin.is_enabled())
        with _env_vars(FIRECRAWL_API_KEY="fc-test"):
            self.assertTrue(firecrawl_plugin.is_enabled())

        class _Resp:
            def __enter__(self) -> "_Resp":
                return self

            def __exit__(self, *exc: Any) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {"data": {"markdown": "正文证据 FIRECRAWL-OK " * 20, "metadata": {"title": "T", "statusCode": 200}}}
                ).encode("utf-8")

        with _env_vars(FIRECRAWL_API_KEY="fc-test"), mock.patch.object(
            firecrawl_plugin.urllib.request, "urlopen", return_value=_Resp()
        ):
            payload = firecrawl_plugin.scrape_markdown("https://example.org/x")
        self.assertEqual(payload["fetch_mode"], "firecrawl")
        self.assertIn("FIRECRAWL-OK", payload["content"])

        with mock.patch.object(
            web_plugins, "_read_http_bytes", return_value=(b"<html><body>403</body></html>", "text/html", "https://example.org/x", 403)
        ), mock.patch.object(
            firecrawl_plugin, "scrape_markdown",
            return_value={
                "url": "https://example.org/x", "title": "T", "content": "正文证据 FIRECRAWL-OK " * 20,
                "fetch_mode": "firecrawl", "likely_js_or_blocked": False, "truncated": False, "http_status": 200,
            },
        ), _env_vars(FIRECRAWL_API_KEY="fc-test", HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"):
            fetched = web_plugins.fetch_page("https://example.org/x")
        self.assertEqual(fetched["fetch_mode"], "firecrawl")
        self.assertFalse(fetched["likely_js_or_blocked"])

    def test_ddgs_backend_and_trafilatura_and_office_integrations(self) -> None:
        import sys
        import types

        fake_ddgs = types.ModuleType("ddgs")

        class _FakeDDGS:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            def __enter__(self) -> "_FakeDDGS":
                return self

            def __exit__(self, *exc: Any) -> None:
                return None

            def text(self, query: str, **kwargs: Any) -> list[dict[str, str]]:
                return [{"title": "赵泠的回答 - 知乎", "href": "https://www.zhihu.com/question/1/answer/2", "body": "生物学高赞"}]

        fake_ddgs.DDGS = _FakeDDGS
        with mock.patch.dict(sys.modules, {"ddgs": fake_ddgs}):
            rows = web_plugins._search_ddgs("赵泠 知乎", 4, 8)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].source, "ddgs")
        self.assertEqual(rows[0].url, "https://www.zhihu.com/question/1/answer/2")

        html_doc = (
            "<html><head><title>T</title></head><body><nav>菜单 导航 分享</nav>"
            "<article><p>" + "正文证据句子。" * 60 + "</p></article>"
            "<footer>版权 备案</footer></body></html>"
        )
        title, text, blocked = web_plugins.extract_readable_page(html_doc)
        self.assertFalse(blocked)
        self.assertIn("正文证据句子", text)
        self.assertNotIn("菜单 导航 分享", text)

        with mock.patch.object(
            web_plugins, "_read_http_bytes",
            return_value=(b"PK\x03\x04fake", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "https://x/a.docx", 200),
        ), mock.patch.object(web_plugins, "_markitdown_text", return_value="文档正文：上市开支 999 美元。" * 10), _env_vars(
            HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"
        ):
            doc = web_plugins.fetch_page("https://x/a.docx")
        self.assertEqual(doc["fetch_mode"], "office")
        self.assertIn("999", doc["content"])

    def test_merge_filters_junk_and_irrelevant_and_prefers_zh_engines(self) -> None:
        from hb_agent.web_plugins import SearchResult, merge_search_results

        batches = [
            ("bing", [
                SearchResult(title="喝 hē - 汉典", url="https://www.zdic.net/hans/%E5%96%9D", snippet="字典释义", source="bing"),
                SearchResult(title="邮箱大师哪个好使 - 知乎", url="https://www.zhihu.com/question/38699401", snippet="邮箱推荐", source="bing"),
                SearchResult(title="喝大水练薄肌睡大觉刷屏_网易", url="https://www.163.com/dy/article/A.html", snippet="养生三件套", source="bing"),
            ]),
            ("sogou", [
                SearchResult(title="喝大水、睡大觉、练薄肌 中医如何看待", url="https://www.163.com/dy/article/A.html", snippet="中医观点", source="sogou"),
            ]),
        ]
        merged = merge_search_results(batches, max_results=4, query="喝大水 练薄肌 睡大觉")
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["url"], "https://www.163.com/dy/article/A.html")
        self.assertEqual(merged[0]["sources"], ["bing", "sogou"])

    def test_pdf_body_extracted_locally_when_pypdf_available(self) -> None:
        pdf_bytes = b"%PDF-1.4 fake"
        long_text = "上市开支为 12345 千美元。" * 30
        with mock.patch.object(
            web_plugins, "_read_http_bytes", return_value=(pdf_bytes, "application/pdf", "https://x/a.pdf", 200)
        ), mock.patch.object(web_plugins, "_extract_pdf_text", return_value=long_text), _env_vars(
            HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"
        ):
            payload = web_plugins.fetch_page("https://x/a.pdf")
        self.assertEqual(payload["fetch_mode"], "pdf")
        self.assertFalse(payload["likely_js_or_blocked"])
        self.assertIn("12345", payload["content"])

        with mock.patch.object(
            web_plugins, "_read_http_bytes", return_value=(pdf_bytes, "application/pdf", "https://x/a.pdf", 200)
        ), mock.patch.object(web_plugins, "_extract_pdf_text", return_value=""), _env_vars(
            HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"
        ):
            blocked = web_plugins.fetch_page("https://x/a.pdf")
        self.assertTrue(blocked["likely_js_or_blocked"])
        self.assertIn("PDF", blocked["warning"])

    def test_chinese_engine_parsers_and_redirect_resolution(self) -> None:
        sogou_html = (
            '<div class="vrwrap"><h3 class="vr-title"><a href="/link?url=abc">赵泠的回答 - 知乎</a></h3>'
            '<div class="text-layout">生物学话题的高赞回答</div></div>'
            '<div class="vrwrap"><h3 class="vr-title"><a href="https://example.org/x">其他结果</a></h3></div>'
        )
        sogou = web_plugins.parse_sogou_html(sogou_html)
        self.assertEqual(len(sogou), 2)
        self.assertEqual(sogou[0].url, "https://www.sogou.com/link?url=abc")
        self.assertEqual(sogou[0].snippet, "生物学话题的高赞回答")

        so_html = (
            '<li class="res-list"><h3><a href="https://www.so.com/link?m=zz">喝大水理论出处_腾讯新闻</a></h3>'
            '<p class="res-desc">大一学生提出大水理论</p></li>'
        )
        so = web_plugins.parse_so360_html(so_html)
        self.assertEqual(len(so), 1)
        self.assertEqual(so[0].source, "so360")
        self.assertEqual(so[0].snippet, "大一学生提出大水理论")

        js_body = (
            '<script>window.location.replace("https://news.qq.com/rain/a/20261023A0E5VS00")</script>'
        ).encode("utf-8")
        with mock.patch.object(
            web_plugins,
            "_read_http_bytes",
            return_value=(js_body, "text/html", "https://www.so.com/link?m=zz", 200),
        ):
            resolved = web_plugins._resolve_one_redirect("https://www.so.com/link?m=zz")
        self.assertEqual(resolved, "https://news.qq.com/rain/a/20261023A0E5VS00")

        # Verification pages returned by readers must stay flagged as blocked.
        self.assertTrue(web_plugins.text_looks_blocked("Title: 安全验证 - 知乎 " + "x" * 300, "安全验证"))
        self.assertTrue(web_plugins.text_looks_blocked("Warning: Target URL returned error 403: Forbidden " + "y" * 200))

    def test_builtin_registry_registers_browser_tool_only_when_available(self) -> None:
        site = _MockWebSite().start()
        long_text = "内置工具浏览器渲染正文 TOKEN-5566 " * 10
        try:
            with mock.patch.object(browser_plugin, "is_enabled", return_value=False):
                base_names = [s["function"]["name"] for s in build_default_registry().schemas()]
            self.assertNotIn("browser_fetch", base_names)

            with mock.patch.object(browser_plugin, "is_enabled", return_value=True):
                registry = build_default_registry()
            names = [s["function"]["name"] for s in registry.schemas()]
            self.assertIn("browser_fetch", names)

            with tempfile.TemporaryDirectory() as tmp, _env_vars(
                HB_BROWSER_FETCH=None, HB_ENABLE_BROWSER_FETCH=None
            ), mock.patch.object(browser_plugin, "playwright_installed", return_value=True), mock.patch.object(
                browser_plugin, "_render_page_text", return_value=("动态页", long_text)
            ):
                ctx = ToolContext(cwd=Path(tmp))
                out = registry.execute("browser_fetch", {"url": f"{site.origin}/dynamic"}, ctx)
            self.assertIn("Mode: playwright", out)
            self.assertIn("TOKEN-5566", out)
        finally:
            site.stop()

    def test_headless_profile_disables_session_title_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / ".hb_dsh_home"
            _ensure_headless_profile_patch(home)
            patch_text = (home / "profiles" / "headless" / "cordis.patch.yml").read_text(encoding="utf-8")
        self.assertIn("- id: session-title-llm\n  disabled: true\n", patch_text)

    def test_live_dsh_mounts_mcp_web_tools_and_executes_fetch(self) -> None:
        site = _MockWebSite().start()
        captured_requests: list[dict[str, Any]] = []
        secret = "hb-mcp-test-secret"

        class _GwHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_requests.append(body)

                has_tool = any(m.get("role") == "tool" for m in body.get("messages", []))
                if not has_tool:
                    resp = {
                        "id": "chatcmpl-mcp-1",
                        "object": "chat.completion",
                        "created": 1788048000,
                        "model": "platform-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_fetch_1",
                                            "type": "function",
                                            "function": {
                                                "name": "mcp__web__fetch",
                                                "arguments": json.dumps({"url": f"{site.origin}/article"}),
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    }
                else:
                    tool_text = " ".join(
                        str(m.get("content", "")) for m in body.get("messages", []) if m.get("role") == "tool"
                    )
                    answer = "ALPHA-9921" if "ALPHA-9921" in tool_text else "MISSING_TOKEN"
                    resp = {
                        "id": "chatcmpl-mcp-2",
                        "object": "chat.completion",
                        "created": 1788048001,
                        "model": "platform-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": answer},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
                    }
                data = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        gw = ThreadingHTTPServer(("127.0.0.1", 0), _GwHandler)
        gw_thread = threading.Thread(target=gw.serve_forever, daemon=True)
        gw_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "dsh"
                env["HB_SEARCH_API_URL"] = f"{site.origin}/search"
                env["HB_SEARCH_BACKENDS"] = "custom"
                # Run the MCP fetch directly first to validate readable text extraction too.
                fetched = fetch_page(f"{site.origin}/article")
                self.assertIn("ALPHA-9921", fetched["content"])
                self.assertNotIn("secret='ignore'", fetched["content"])

                gw_host, gw_port = gw.server_address[:2]
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "hb_agent.cli",
                        "--baseurl",
                        f"http://{gw_host}:{gw_port}/v1",
                        "--key",
                        secret,
                        "prompt",
                        "请查询并提取关键词",
                    ],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=90,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                result = parse_hb_result(self, proc.stdout)
                self.assertEqual(result["answer"], "ALPHA-9921")
                trace_rows = validate_trace(self, Path(result["trace"]))
                self.assertEqual(trace_rows[0]["role"], "user")
                self.assertEqual(trace_rows[-1]["role"], "assistant")
                self.assertEqual(trace_rows[-1]["content"], "ALPHA-9921")
                tool_trace = [row for row in trace_rows if row["role"] == "tool"]
                self.assertGreaterEqual(len(tool_trace), 1)
                self.assertEqual(tool_trace[0]["name"], "mcp__web__fetch")
                self.assertIn("article", str(tool_trace[0]["arguments"].get("url", "")))
                self.assertIn("ALPHA-9921", tool_trace[0]["result"])

                self.assertGreaterEqual(len(captured_requests), 2)
                tool_reqs = [r for r in captured_requests if r.get("tools")]
                self.assertGreaterEqual(
                    len(tool_reqs),
                    1,
                    msg=f"No request carried tools. Request count={len(captured_requests)}",
                )
                # session-title-llm must stay off: no extra title-generation completion requests.
                self.assertEqual(len(tool_reqs), len(captured_requests), msg="Unexpected auxiliary LLM request")
                for req in captured_requests:
                    for msg in req.get("messages", []):
                        if msg.get("role") == "system":
                            sys_text = str(msg.get("content", ""))
                            self.assertNotIn("Create a concise title", sys_text)
                            self.assertNotIn("AI coding-assistant session", sys_text)

                patch_text = (
                    Path(tmp) / ".hb_dsh_home" / "profiles" / "headless" / "cordis.patch.yml"
                ).read_text(encoding="utf-8")
                self.assertIn("- id: session-title-llm\n  disabled: true\n", patch_text)

                tool_names = [t["function"]["name"] for t in tool_reqs[0].get("tools", [])]
                self.assertIn("mcp__web__search", tool_names)
                self.assertIn("mcp__web__fetch", tool_names)
                self.assertIn("write", tool_names)
                # Minimal tool surface: no duplicate builtin fetch, no shell/fs/skill exploration.
                for absent in ("web_fetch", "web_search", "glob", "grep", "pwsh", "bash", "read", "edit", "skill", "todo_write"):
                    self.assertNotIn(absent, tool_names)
                fetch_tool = next(t for t in tool_reqs[0]["tools"] if t["function"]["name"] == "mcp__web__fetch")
                self.assertIn("render", fetch_tool["function"]["parameters"]["properties"])

                sys_msgs = [m["content"] for m in tool_reqs[0]["messages"] if m.get("role") == "system"]
                self.assertTrue(any("mcp__web__search" in str(s) for s in sys_msgs))
        finally:
            gw.shutdown()
            gw.server_close()
            gw_thread.join(timeout=3.0)
            site.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
