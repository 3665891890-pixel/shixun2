"""Firecrawl v2 Search API backend tests (no real network calls)."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from hb_agent import firecrawl_plugin, web_plugins as wp


class FirecrawlSearchBackendTest(unittest.TestCase):
    def setUp(self) -> None:
        self._old = {k: os.environ.get(k) for k in (
            "FIRECRAWL_API_KEY", "FIRECRAWL_SEARCH_URL", "DEEPSEEK_API_KEY",
            "TAVILY_API_KEY", "BOCHA_API_KEY", "SERPER_API_KEY", "BRAVE_API_KEY",
            "HB_SEARCH_API_URL", "HB_SEARCH_BACKENDS",
        )}
        for k in self._old:
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_registered_and_prioritized_when_key_set(self) -> None:
        self.assertIn("firecrawl", wp._BACKEND_REGISTRY)
        os.environ["FIRECRAWL_API_KEY"] = "fc-test"
        backends = wp.configured_search_backends()
        self.assertEqual(backends[0], "firecrawl")
        self.assertIn("baidu", backends, "free engines remain as rescue")

    def test_parses_v2_web_results_and_sends_bearer(self) -> None:
        os.environ["FIRECRAWL_API_KEY"] = "fc-test"
        captured = {}

        def fake_http(url, **kwargs):
            captured["url"] = url
            captured["headers"] = kwargs.get("headers") or {}
            captured["data"] = json.loads((kwargs.get("data") or b"{}").decode("utf-8"))
            body = {
                "success": True,
                "data": {
                    "web": [
                        {
                            "url": "https://example.org/a",
                            "title": "Example A",
                            "description": "## Heading\n\n" + "有价值的内容 " * 300,
                            "position": 1,
                        },
                        {"url": "not-a-url", "title": "skip"},
                    ]
                },
            }
            return json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_http):
            results = wp._search_firecrawl("测试 查询", 5, 8.0)

        self.assertEqual(captured["url"], "https://api.firecrawl.dev/v2/search")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer fc-test")
        self.assertEqual(captured["data"]["limit"], 5)
        self.assertEqual(captured["data"]["sources"], ["web"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, "firecrawl")
        self.assertLessEqual(len(results[0].snippet), 1200)
        self.assertIn("有价值的内容", results[0].snippet)

    def test_429_raises_blocked(self) -> None:
        os.environ["FIRECRAWL_API_KEY"] = "fc-test"
        with mock.patch.object(
            wp, "_read_http_bytes",
            return_value=(b'{"error": "rate limited"}', "application/json", "", 429),
        ):
            with self.assertRaises(wp.SearchBackendBlocked):
                wp._search_firecrawl("q", 5, 8.0)

    def test_scrape_uses_v2_and_bounded_default_timeout(self) -> None:
        os.environ["FIRECRAWL_API_KEY"] = "fc-test"
        captured = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return None

            def read(self):
                return json.dumps({
                    "success": True,
                    "data": {
                        "markdown": "正文 " * 100,
                        "metadata": {"title": "T", "statusCode": 200},
                    },
                }).encode("utf-8")

        def fake_urlopen(req, timeout=None, context=None):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            return _Resp()

        with mock.patch.object(firecrawl_plugin.urllib.request, "urlopen", fake_urlopen):
            payload = firecrawl_plugin.scrape_markdown("https://example.org/x")

        self.assertEqual(captured["url"], "https://api.firecrawl.dev/v2/scrape")
        self.assertEqual(captured["timeout"], firecrawl_plugin.DEFAULT_SCRAPE_TIMEOUT_S)
        self.assertEqual(payload["fetch_mode"], "firecrawl")


if __name__ == "__main__":
    unittest.main()