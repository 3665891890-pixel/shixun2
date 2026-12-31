"""v2 P0 fixes: origin timeout -> DeepSeek Fetch fallback, and DeepSeek fetch retry."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from hb_agent import web_plugins


class _Env:
    def __init__(self, **values: str | None) -> None:
        self.values = values
        self.old: dict[str, str | None] = {}

    def __enter__(self) -> None:
        for key, value in self.values.items():
            self.old[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def __exit__(self, *exc: object) -> None:
        for key, value in self.old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class DeepSeekFallbackTests(unittest.TestCase):
    def test_origin_read_timeout_tries_deepseek_fetch_once(self) -> None:
        def fake_read(url: str, **kwargs: object) -> tuple[bytes, str, str, int]:
            raise TimeoutError("The read operation timed out")

        long_text = "Loaded from server-side fetch fallback " * 10
        with _Env(DEEPSEEK_API_KEY="sk-test", HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"):
            with mock.patch.object(web_plugins, "_read_http_bytes", side_effect=fake_read), \
                    mock.patch("hb_agent.firecrawl_plugin.is_enabled", return_value=False), \
                    mock.patch.object(
                        web_plugins, "_deepseek_fetch_page", return_value=("Recovered", long_text)
                    ) as ds_mock:
                result = web_plugins.fetch_page("https://socialblade.example/channel", total_timeout_s=30)
        ds_mock.assert_called_once()
        self.assertEqual(result["fetch_mode"], "deepseek-fetch")
        self.assertFalse(result["likely_js_or_blocked"])
        self.assertIn("server-side fetch fallback", result["content"])

    def test_nested_reader_url_skips_server_fetch_fallback(self) -> None:
        def fake_read(url: str, **kwargs: object) -> tuple[bytes, str, str, int]:
            raise TimeoutError("The read operation timed out")

        with _Env(DEEPSEEK_API_KEY="sk-test", HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"):
            with mock.patch.object(web_plugins, "_read_http_bytes", side_effect=fake_read), mock.patch.object(
                web_plugins, "_deepseek_fetch_page", return_value=("x", "secret")
            ) as ds_mock:
                result = web_plugins.fetch_page(
                    "https://reader.example/https://target.example/page", total_timeout_s=30
                )
        ds_mock.assert_not_called()
        self.assertEqual(result["http_status"], 0)
        self.assertTrue(result["likely_js_or_blocked"])
        self.assertIn("python_exec", result.get("warning", ""))

    def test_deepseek_fetch_retries_once_after_timeout(self) -> None:
        long_text = "Dove frames table layout 2.X1 " * 20
        calls: list[float] = []

        def flaky_fetch(url: str, *, max_chars: int, timeout_s: float) -> tuple[str, str]:
            calls.append(timeout_s)
            if len(calls) == 1:
                raise TimeoutError("The read operation timed out")
            return "Dove tower", long_text

        with _Env(DEEPSEEK_API_KEY="sk-test", HB_BROWSER_FETCH="off", HB_USE_JINA_READER="off"):
            with mock.patch.object(
                web_plugins,
                "_read_http_bytes",
                return_value=(b"<html><body>403 Forbidden</body></html>", "text/html", "https://dove.example/tower/10180", 403),
            ), mock.patch.object(web_plugins, "_deepseek_fetch_page", side_effect=flaky_fetch):
                result = web_plugins.fetch_page("https://dove.example/tower/10180", total_timeout_s=35)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["fetch_mode"], "deepseek-fetch")
        self.assertIn("2.X1", result["content"])


if __name__ == "__main__":
    unittest.main()