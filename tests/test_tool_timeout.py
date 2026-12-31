"""Regression tests for tool-call stability without agent-imposed timers.

Design contract:
1. No tool watchdog / deadline skip: every tool call runs to completion and returns
   a normal tool result;
2. Exceptions raised by handlers become ordinary tool-result context for the LLM;
3. Every tool_call gets exactly one matching tool message;
4. fetch_page does not drop fallback readers because of an internal fetch budget;
5. Empty model replies are fed back as context and retried a few times without a timer.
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
import hb_agent.browser_plugin as bp  # noqa: E402
import hb_agent.firecrawl_plugin as fp  # noqa: E402
import hb_agent.tools as tools_mod  # noqa: E402
import hb_agent.web_plugins as wp  # noqa: E402
from hb_agent.config import AgentConfig  # noqa: E402


class ToolStabilityTest(unittest.TestCase):
    def test_slow_tool_waits_to_completion_not_timed_out(self):
        registry = tools_mod.ToolRegistry()

        def slow_handler(args, ctx):  # noqa: ANN001
            time.sleep(0.5)
            return "late-but-complete"

        registry.register(
            tools_mod.ToolSpec(name="slow_tool", description="", parameters={}, handler=slow_handler)
        )
        ctx = tools_mod.ToolContext(cwd=Path(tempfile.gettempdir()))
        out = registry.execute("slow_tool", {}, ctx)
        self.assertEqual(out, "late-but-complete")
        self.assertNotIn("TIMED OUT", out)

    def test_handler_result_and_error_format_preserved(self):
        registry = tools_mod.ToolRegistry()
        registry.register(
            tools_mod.ToolSpec(name="ok_tool", description="", parameters={},
                               handler=lambda a, c: "fine")
        )

        def boom(args, ctx):  # noqa: ANN001
            raise ValueError("kaput")

        registry.register(
            tools_mod.ToolSpec(name="bad_tool", description="", parameters={}, handler=boom)
        )
        ctx = tools_mod.ToolContext(cwd=Path(tempfile.gettempdir()))
        self.assertEqual(registry.execute("ok_tool", {}, ctx), "fine")
        out = registry.execute("bad_tool", {}, ctx)
        self.assertIn("ERROR: Tool 'bad_tool' failed", out)
        self.assertIn("kaput", out)

    def test_same_domain_second_call_is_not_skipped(self):
        registry = tools_mod.ToolRegistry()
        calls = []

        def slow(args, ctx):  # noqa: ANN001
            calls.append(args.get("url"))
            time.sleep(0.1)
            return "late"

        registry.register(
            tools_mod.ToolSpec(name="web_fetch", description="", parameters={}, handler=slow)
        )
        ctx = tools_mod.ToolContext(cwd=Path(tempfile.gettempdir()))
        first = registry.execute("web_fetch", {"url": "https://example.org/a"}, ctx)
        second = registry.execute("web_fetch", {"url": "https://example.org/b"}, ctx)
        self.assertEqual(first, "late")
        self.assertEqual(second, "late")
        self.assertEqual(len(calls), 2)

    def test_deadline_context_ignored_no_skip(self):
        registry = tools_mod.ToolRegistry()
        called = []
        registry.register(
            tools_mod.ToolSpec(name="web_fetch", description="", parameters={},
                               handler=lambda a, c: called.append(1) or "x")
        )
        ctx = tools_mod.ToolContext(cwd=Path(tempfile.gettempdir()))
        ctx.deadline_monotonic = time.monotonic() + 12.0
        out = registry.execute("web_fetch", {"url": "https://example.com"}, ctx)
        self.assertEqual(out, "x")
        self.assertEqual(called, [1])


class FetchNoBudgetSkipTest(unittest.TestCase):
    def test_502_page_still_runs_fallbacks(self):
        rendered = []

        def fake_read(url, **kwargs):  # noqa: ANN001
            html = b"<html><head><title>502 Bad Gateway</title></head><body>502 Bad Gateway</body></html>"
            return html, "text/html", url, 502

        def fake_render(*a, **k):
            rendered.append(1)
            return {
                "url": "https://example.com/x",
                "title": "rendered",
                "content": "rendered readable content with enough text to pass the block check " * 5,
                "likely_js_or_blocked": False,
                "truncated": False,
            }

        with mock.patch.object(wp, "_read_http_bytes", fake_read), \
                mock.patch.object(wp, "_deepseek_api_key", return_value=""), \
                mock.patch("hb_agent.plugin_registry.rewrite_url", return_value=None), \
                mock.patch("hb_agent.plugin_registry.fetch_payload", return_value=None), \
                mock.patch.object(bp, "is_enabled", return_value=True), \
                mock.patch.object(bp, "render_dynamic_page", side_effect=fake_render), \
                mock.patch.object(fp, "is_enabled", return_value=False), \
                mock.patch.dict(os.environ, {"HB_USE_JINA_READER": "off"}):
            result = wp.fetch_page("https://example.com/x", total_timeout_s=20.0)

        self.assertEqual(len(rendered), 1)
        self.assertNotIn("fetch budget exhausted", result.get("warning", ""))
        self.assertEqual(result["fetch_mode"], "playwright")

    def test_archive_walk_does_not_skip_for_old_tiny_budget(self):
        fake = {
            "pages": 1,
            "in_range": 1,
            "entries": [("2024-08-15", "notice A")],
            "date_min": "2024-08-15",
            "date_max": "2024-08-15",
            "total_pages": 1,
            "jumps": 0,
            "stopped_reason": "no_next_page",
        }
        with mock.patch.object(wp, "walk_archive", return_value=fake):
            out = wp.archive_walk_suffix(
                "https://example.com/news",
                "Pagination/archive links:",
                "统计2024年8月1日至2024年9月30日共发布多少条",
                max_total_s=1.0,
            )
        self.assertIn("Archive walk (auto)", out)
        self.assertIn("2024-08-15 notice A", out)


def _config(prompt: str = "查询示例问题") -> AgentConfig:
    return AgentConfig(
        base_url="http://127.0.0.1:9/v1",
        api_key="sk-test-not-real",
        prompt=prompt,
        model="test-model",
        backend="builtin",
        cwd=Path(tempfile.gettempdir()),
    )


class MidRoundNoSkipTest(unittest.TestCase):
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

    def test_both_tools_run_even_after_first_consumes_old_budget(self):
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
                                        "id": "call_first",
                                        "type": "function",
                                        "function": {"name": "web_search",
                                                     "arguments": json.dumps({"query": "a"})},
                                    },
                                    {
                                        "id": "call_second",
                                        "type": "function",
                                        "function": {"name": "web_search",
                                                     "arguments": json.dumps({"query": "b"})},
                                    },
                                ],
                            }
                        }
                    ]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "最终答案：OK"}}]}

        executed = []

        def fake_execute(self, name, args, ctx):  # noqa: ANN001
            raw = args if isinstance(args, dict) else json.loads(args)
            executed.append(raw.get("query"))
            return "Search results: none"

        with mock.patch.object(ac, "call_chat_completions", fake_chat), \
                mock.patch.object(tools_mod.ToolRegistry, "execute", fake_execute):
            result = ac.run_agent(_config())

        self.assertEqual(result.answer.strip(), "最终答案：OK")
        self.assertEqual(sorted(executed), ["a", "b"])
        self.assertEqual(len(calls), 2)
        second_messages = calls[1]["messages"]
        by_id = {m.get("tool_call_id"): m["content"] for m in second_messages
                 if m.get("role") == "tool"}
        self.assertIn("call_first", by_id)
        self.assertIn("call_second", by_id)
        self.assertNotIn("SKIPPED", by_id["call_second"])
        self.assertIn("tools", calls[1])
        trace_text = Path(result.trace_path).read_text(encoding="utf-8")
        self.assertNotIn("deadline-tool-skip", trace_text)


class EmptyReplyRetryTest(unittest.TestCase):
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

    def test_empty_reply_retries_then_calls_tools(self):
        calls = []

        def fake_chat(**kwargs):
            calls.append(kwargs["payload"])
            if len(calls) == 1:
                return {"choices": [{"message": {"role": "assistant", "content": "",
                                                 "tool_calls": []}}]}
            if len(calls) == 2:
                return {"choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "web_search",
                                                 "arguments": json.dumps({"query": "q"})}}],
                }}]}
            return {"choices": [{"message": {"role": "assistant", "content": "答案是 X"}}]}

        executed = []

        def fake_execute(self, name, args, ctx):  # noqa: ANN001
            executed.append(name)
            return "Search results: X"

        with mock.patch.object(ac, "call_chat_completions", fake_chat), \
                mock.patch.object(tools_mod.ToolRegistry, "execute", fake_execute):
            result = ac.run_agent(_config("请回答：1+1 等于几？"))

        self.assertEqual(result.answer.strip(), "答案是 X")
        self.assertEqual(len(calls), 3)
        self.assertEqual(executed, ["web_search"])
        trace_text = Path(result.trace_path).read_text(encoding="utf-8")
        self.assertIn("empty-reply-retry", trace_text)

    def test_finish_length_empty_escalates_max_tokens(self):
        calls = []

        def fake_chat(**kwargs):
            calls.append(kwargs["payload"])
            if len(calls) == 1:
                return {"choices": [{
                    "message": {"role": "assistant", "content": "", "tool_calls": []},
                    "finish_reason": "length",
                }]}
            return {"choices": [{
                "message": {"role": "assistant", "content": "最终答案"},
                "finish_reason": "stop",
            }]}

        with mock.patch.object(ac, "call_chat_completions", fake_chat):
            result = ac.run_agent(_config("请回答：1+1 等于几？"))

        self.assertEqual(result.answer.strip(), "最终答案")
        self.assertEqual(len(calls), 2)
        first_cap = calls[0]["max_tokens"]
        self.assertGreaterEqual(first_cap, 4096)
        self.assertEqual(calls[1]["max_tokens"], min(16384, first_cap * 2))
        trace_text = Path(result.trace_path).read_text(encoding="utf-8")
        self.assertIn("finish-length-retry", trace_text)

    def test_persistent_empty_replies_give_honest_fallback(self):
        calls = []

        def fake_chat(**kwargs):
            calls.append(kwargs["payload"])
            return {"choices": [{"message": {"role": "assistant", "content": "",
                                             "tool_calls": []}}]}

        with mock.patch.object(ac, "call_chat_completions", fake_chat):
            result = ac.run_agent(_config("请回答：1+1 等于几？"))

        self.assertEqual(len(calls), 3)
        self.assertIn("空回复", result.answer)
        self.assertIn("不作猜测", result.answer)


class SoftTimeReminderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["HB_TRACE_DIR"] = self._tmp.name
        os.environ["HB_SOFT_REMIND_S"] = "0.01"

    def tearDown(self):
        os.environ.pop("HB_TRACE_DIR", None)
        os.environ.pop("HB_SOFT_REMIND_S", None)
        self._tmp.cleanup()

    def test_soft_reminder_is_one_time_context_not_forced_stop(self):
        calls = []
        executed = []

        def fake_chat(**kwargs):
            calls.append(kwargs["payload"])
            if len(calls) == 1:
                time.sleep(0.03)
                return {"choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "ping",
                                                 "arguments": json.dumps({"n": 1})}}],
                }}]}
            if len(calls) == 2:
                # Deliberately ignore the reminder and keep working: the agent must
                # still execute this call and let the model decide when to finish.
                return {"choices": [{"message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "call_2", "type": "function",
                                    "function": {"name": "ping",
                                                 "arguments": json.dumps({"n": 2})}}],
                }}]}
            return {"choices": [{"message": {"role": "assistant",
                                             "content": "模型自主给出的最终答案"}}]}

        registry = tools_mod.ToolRegistry()
        registry.register(tools_mod.ToolSpec(
            name="ping", description="", parameters={},
            handler=lambda args, ctx: executed.append(args.get("n")) or "pong",
        ))

        with mock.patch.object(ac, "call_chat_completions", fake_chat):
            result = ac.run_agent(_config("测试软提醒"), registry=registry)

        self.assertEqual(result.answer, "模型自主给出的最终答案")
        self.assertEqual(executed, [1, 2])
        self.assertEqual(len(calls), 3)
        reminder_msgs = [
            m for m in calls[1]["messages"]
            if m.get("role") == "user" and "【时间提醒】" in str(m.get("content"))
        ]
        self.assertEqual(len(reminder_msgs), 1)
        self.assertIn("不是强制停止", reminder_msgs[0]["content"])
        # Reminder is one-time, and later calls remain fully model-controlled.
        later_reminders = [
            m for m in calls[2]["messages"]
            if m.get("role") == "user" and "【时间提醒】" in str(m.get("content"))
        ]
        self.assertEqual(len(later_reminders), 1)
        trace_text = Path(result.trace_path).read_text(encoding="utf-8")
        self.assertIn("soft-time-reminder", trace_text)


class ConnectOnlyTimeoutTest(unittest.TestCase):
    def test_connect_timeout_is_cleared_before_response_read(self):
        fake_raw = mock.MagicMock()
        wrapped = mock.MagicMock()
        fake_ctx = mock.MagicMock()
        fake_ctx.wrap_socket.return_value = wrapped
        conn = wp._ConnectBoundedHTTPSConnection(
            "example.com", timeout=7.5, context=fake_ctx
        )
        with mock.patch.object(wp.socket, "getaddrinfo", return_value=[
                (wp.socket.AF_INET, wp.socket.SOCK_STREAM, 6, "", ("1.2.3.4", 443)),
            ]), mock.patch.object(wp.socket, "socket", return_value=fake_raw) as sock_cls:
            conn.connect()
        sock_cls.assert_called_once_with(wp.socket.AF_INET, wp.socket.SOCK_STREAM, 6)
        fake_raw.connect.assert_called_once_with(("1.2.3.4", 443))
        set_timeouts = [c.args[0] for c in fake_raw.settimeout.call_args_list]
        self.assertTrue(any(0 < t <= 7.5 for t in set_timeouts))
        fake_ctx.wrap_socket.assert_called_once()
        wrapped.settimeout.assert_called_once_with(None)

    def test_connect_timeout_budget_is_shared_across_addresses(self):
        s1, s2 = mock.MagicMock(), mock.MagicMock()
        s1.connect.side_effect = TimeoutError("v6 timeout")
        s2.connect.side_effect = TimeoutError("v4 timeout")
        infos = [
            (wp.socket.AF_INET6, wp.socket.SOCK_STREAM, 6, "", ("::1", 443, 0, 0)),
            (wp.socket.AF_INET, wp.socket.SOCK_STREAM, 6, "", ("1.2.3.4", 443)),
        ]
        with mock.patch.object(wp.socket, "getaddrinfo", return_value=infos), \
                mock.patch.object(wp.socket, "socket", side_effect=[s1, s2]), \
                mock.patch.object(wp.time, "monotonic", side_effect=[0.0, 0.0, 4.0, 4.0]):
            with self.assertRaises(TimeoutError):
                wp._connect_with_deadline("example.com", 443, 6.0)
        self.assertEqual(s1.settimeout.call_args.args[0], 6.0)
        self.assertEqual(s2.settimeout.call_args.args[0], 2.0)

    def test_browser_render_rejects_unreachable_origin_before_launch(self):
        with mock.patch.object(bp, "unavailable_reason", return_value=None), \
                mock.patch.object(bp, "_origin_unreachable_reason",
                                  return_value="Origin host unreachable"):
            with self.assertRaises(bp.BrowserUnavailableError):
                bp.render_dynamic_page("https://unreachable.invalid/")

    def test_connect_bounded_opener_passes_context_not_debuglevel(self):
        ctx = object()
        opener = wp._connect_bounded_opener(ctx)
        handler = next(h for h in opener.handlers
                       if isinstance(h, wp._ConnectBoundedHTTPSHandler))
        self.assertIs(handler._context, ctx)
        self.assertEqual(handler._debuglevel, 0)

    def test_loopback_only_proxy_is_bypassed_for_web_tools(self):
        fake_ctx = object()
        with mock.patch.object(wp.urllib.request, "getproxies", return_value={
            "http": "http://127.0.0.1:18080",
            "https": "http://127.0.0.1:18080",
        }):
            opener = wp._connect_bounded_opener(fake_ctx)
        proxy_handlers = [h for h in opener.handlers
                          if isinstance(h, wp.urllib.request.ProxyHandler)]
        self.assertFalse(any(getattr(h, "proxies", {}) for h in proxy_handlers))

    def test_external_proxy_is_still_honored(self):
        fake_ctx = object()
        with mock.patch.object(wp.urllib.request, "getproxies", return_value={
            "https": "http://proxy.example:8080",
        }):
            opener = wp._connect_bounded_opener(fake_ctx)
        proxy = next(h for h in opener.handlers
                     if isinstance(h, wp.urllib.request.ProxyHandler))
        self.assertEqual(proxy.proxies.get("https"), "http://proxy.example:8080")

    def test_web_ssl_context_keeps_public_roots_when_runner_ca_env_set(self):
        import certifi
        import tempfile
        pem = Path(certifi.where()).read_text(encoding="ascii")
        start = pem.index("-----BEGIN CERTIFICATE-----")
        end = pem.index("-----END CERTIFICATE-----") + len("-----END CERTIFICATE-----")
        with tempfile.NamedTemporaryFile("w", suffix=".pem", delete=False) as fh:
            fh.write(pem[start:end] + "\n")
            ca_path = fh.name
        try:
            with mock.patch.dict(os.environ, {"SSL_CERT_FILE": ca_path}):
                ctx = wp._web_ssl_context()
            self.assertGreater(len(ctx.get_ca_certs()), 10)
        finally:
            os.unlink(ca_path)

    def test_fetch_page_never_calls_jina_by_default_or_for_404(self):
        calls = []

        def fake_read(url, **kwargs):
            calls.append(url)
            return b"<html><body>404 Not Found</body></html>", "text/html", url, 404

        for jina_flag in ("", "on"):
            calls.clear()
            with mock.patch.object(wp, "_read_http_bytes", side_effect=fake_read), \
                    mock.patch.object(wp, "_deepseek_api_key", return_value=""), \
                    mock.patch("hb_agent.plugin_registry.rewrite_url", return_value=None), \
                    mock.patch("hb_agent.plugin_registry.fetch_payload", return_value=None), \
                    mock.patch("hb_agent.firecrawl_plugin.is_enabled", return_value=False), \
                    mock.patch.object(bp, "is_enabled", return_value=False), \
                    mock.patch.dict(os.environ, {
                        "HB_BROWSER_FETCH": "off",
                        "HB_USE_JINA_READER": jina_flag,
                    }):
                out = wp.fetch_page("https://example.com/missing", max_chars=500)
            self.assertEqual(len(calls), 1)
            self.assertNotIn("jina.ai", calls[0])
            self.assertIn("HTTP 404", out["warning"])

    def test_fetch_page_skips_jina_after_connection_failure(self):
        calls = []

        def fake_read(url, **kwargs):
            calls.append(url)
            raise TimeoutError("connect timed out")

        with mock.patch.object(wp, "_read_http_bytes", side_effect=fake_read), \
                mock.patch.object(wp, "_deepseek_api_key", return_value=""), \
                mock.patch("hb_agent.plugin_registry.rewrite_url", return_value=None), \
                mock.patch("hb_agent.plugin_registry.fetch_payload", return_value=None), \
                mock.patch("hb_agent.firecrawl_plugin.is_enabled", return_value=False), \
                mock.patch.object(bp, "is_enabled", return_value=True), \
                mock.patch.object(bp, "render_dynamic_page") as browser, \
                mock.patch.dict(os.environ, {"HB_USE_JINA_READER": "on"}):
            out = wp.fetch_page(
                "https://web.archive.org/web/20231201222232id_/https://example.com/",
                total_timeout_s=20.0,
            )
        self.assertEqual(len(calls), 1)
        self.assertNotIn("jina.ai", calls[0])
        self.assertIn("Initial request failed", out["warning"])
        browser.assert_not_called()

    def test_fetch_page_skips_local_browser_after_connect_failure(self):
        browser = mock.MagicMock()
        with mock.patch.object(wp, "_read_http_bytes", side_effect=TimeoutError("connect timed out")), \
                mock.patch.object(wp, "_deepseek_api_key", return_value=""), \
                mock.patch("hb_agent.plugin_registry.rewrite_url", return_value=None), \
                mock.patch("hb_agent.plugin_registry.fetch_payload", return_value=None), \
                mock.patch("hb_agent.firecrawl_plugin.is_enabled", return_value=False), \
                mock.patch.object(bp, "is_enabled", return_value=True), \
                mock.patch.object(bp, "render_dynamic_page", browser), \
                mock.patch.dict(os.environ, {"HB_USE_JINA_READER": "off"}):
            out = wp.fetch_page("https://web.archive.org/web/20231201222232id_/https://example.com/")
        browser.assert_not_called()
        self.assertIn("Initial request failed", out.get("warning", ""))


if __name__ == "__main__":
    unittest.main()
