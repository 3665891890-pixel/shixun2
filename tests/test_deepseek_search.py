"""DeepSeek Search / Fetch API backend tests (no real network calls)."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hb_agent.web_plugins as wp  # noqa: E402


class DeepSeekSearchBackendTest(unittest.TestCase):
    def setUp(self):
        self._old = {k: os.environ.get(k) for k in
                     ("DEEPSEEK_API_KEY", "DEEPSEEK_SEARCH_BASE", "DEEPSEEK_BASE_URL")}
        for k in ("DEEPSEEK_SEARCH_BASE", "DEEPSEEK_BASE_URL"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_registered_and_prioritized_when_key_set(self):
        self.assertIn("deepseek", wp._BACKEND_REGISTRY)
        os.environ["DEEPSEEK_API_KEY"] = "sk-test"
        with mock.patch.dict(os.environ, {"HB_SEARCH_BACKENDS": ""}):
            backends = wp.configured_search_backends()
        self.assertEqual(backends[0], "deepseek")
        self.assertIn("so_mobile", backends, "free engines remain as rescue")

    def test_parses_results_and_sends_bearer(self):
        os.environ["DEEPSEEK_API_KEY"] = "sk-test"
        captured = {}

        def fake_http(url, **kwargs):
            captured["url"] = url
            captured["headers"] = kwargs.get("headers") or {}
            captured["data"] = json.loads((kwargs.get("data") or b"{}").decode("utf-8"))
            body = {
                "results": [
                    {
                        "title": "Anthropic 预训练数据过滤",
                        "url": "https://www.anthropic.com/news/x",
                        "snippet": "短摘要",
                        "summary": "长摘要：宽过滤移除了 3% 的 token",
                    }
                ]
            }
            return json.dumps(body).encode("utf-8"), "application/json", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_http):
            results = wp._search_deepseek("Anthropic broad filter", 5, 8.0)

        self.assertEqual(captured["url"], "https://api.deepseek.com/v1/tools/search")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-test")
        self.assertEqual(captured["data"]["count"], 5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, "deepseek")
        self.assertIn("3%", results[0].snippet)

    def test_402_raises_blocked(self):
        os.environ["DEEPSEEK_API_KEY"] = "sk-test"
        with mock.patch.object(
            wp, "_read_http_bytes",
            return_value=(b'{"error": {"message": "no balance"}}', "application/json", "", 402),
        ):
            with self.assertRaises(wp.SearchBackendBlocked):
                wp._search_deepseek("q", 5, 8.0)

    def test_fetch_page_returns_markdown(self):
        os.environ["DEEPSEEK_API_KEY"] = "sk-test"
        with mock.patch.object(
            wp, "_read_http_bytes",
            return_value=(json.dumps({"title": "T", "content": "# T\n正文"}).encode(), "application/json", "", 200),
        ):
            out = wp._deepseek_fetch_page("https://www.zhihu.com/question/1", max_chars=500, timeout_s=8.0)
        self.assertEqual(out[0], "T")
        self.assertIn("正文", out[1])


class CliAutoEnableTest(unittest.TestCase):
    def test_deepseek_baseurl_key_enables_search_backend(self):
        from hb_agent import cli

        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        old_base = os.environ.pop("DEEPSEEK_SEARCH_BASE", None)
        try:
            with mock.patch.object(cli, "hydrate_saved_api_env", lambda: []), \
                    mock.patch.object(cli, "run_agent", side_effect=RuntimeError("stop-after-config")):
                rc = cli.main(["--baseurl", "https://api.deepseek.com/v1", "--key", "sk-cli-test", "prompt", "hi"])
            self.assertEqual(rc, 1)
            self.assertEqual(os.environ.get("DEEPSEEK_API_KEY"), "sk-cli-test")
        finally:
            os.environ.pop("DEEPSEEK_API_KEY", None)
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key
            os.environ.pop("DEEPSEEK_SEARCH_BASE", None)
            if old_base is not None:
                os.environ["DEEPSEEK_SEARCH_BASE"] = old_base

    def test_relay_baseurl_does_not_enable(self):
        from hb_agent import cli

        old_key = os.environ.pop("DEEPSEEK_API_KEY", None)
        try:
            with mock.patch.object(cli, "hydrate_saved_api_env", lambda: []), \
                    mock.patch.object(cli, "run_agent", side_effect=RuntimeError("stop-after-config")):
                cli.main(["--baseurl", "https://relay.example.com/v1", "--key", "sk-relay", "prompt", "hi"])
            self.assertIsNone(os.environ.get("DEEPSEEK_API_KEY"))
        finally:
            if old_key is not None:
                os.environ["DEEPSEEK_API_KEY"] = old_key


if __name__ == "__main__":
    unittest.main()