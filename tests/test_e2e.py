"""Offline end-to-end verification against a mock non-streaming Harness Bench gateway."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hb_agent.bridge import LocalNonStreamingBridge
from hb_agent.cli import parse_fixed_args
from hb_agent.trace import TraceWriter
from tests.trace_assert import parse_hb_result, validate_trace


SECRET = "hb-temp-secret-987654"
PROMPT_WITH_ATTACHMENTS = (
    "求 19 与 23 的和，并写入 answer.txt。\n"
    "![附件 1](https://example.org/invoice.png?sig=secret123)\n"
    "[附件 2](https://example.org/items.csv?sig=secret456)"
)


class MockGateway:
    """Simulates Harness Bench non-streaming POST /v1/chat/completions."""

    def __init__(self) -> None:
        self.requests: list[tuple[dict[str, str], dict[str, Any]]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> "MockGateway":
        gw = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                gw.requests.append((dict(self.headers), body))

                if self.headers.get("Authorization") != f"Bearer {SECRET}":
                    err = json.dumps({"error": {"message": "Unauthorized"}}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                has_tool_result = any(m.get("role") == "tool" for m in body.get("messages", []))
                tool_names = {
                    str(tool.get("function", {}).get("name", ""))
                    for tool in body.get("tools", [])
                    if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
                }
                if not has_tool_result and tool_names:
                    if "write_file" in tool_names:
                        # Builtin HB ToolRegistry tool.
                        call_name = "write_file"
                        call_args = {
                            "path": "answer.txt",
                            "content": "42",
                            "description": "19 与 23 的求和结果",
                        }
                    else:
                        # Official dsh builtin `write` tool uses file_path/content.
                        call_name = "write"
                        call_args = {"file_path": "answer.txt", "content": "42"}
                    resp = {
                        "id": "chatcmpl-1",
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
                                            "id": "call_write_1",
                                            "type": "function",
                                            "function": {
                                                "name": call_name,
                                                "arguments": json.dumps(call_args, ensure_ascii=False),
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                    }
                else:
                    resp = {
                        "id": "chatcmpl-2",
                        "object": "chat.completion",
                        "created": 1788048001,
                        "model": "platform-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "42",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 80, "completion_tokens": 5, "total_tokens": 85},
                    }

                data = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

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


class EndToEndTests(unittest.TestCase):
    def test_parse_fixed_args(self) -> None:
        base, key, prompt = parse_fixed_args(
            ["--baseurl", "https://example.com/v1", "--key", "k", "prompt", "hello world"]
        )
        self.assertEqual((base, key, prompt), ("https://example.com/v1", "k", "hello world"))
        with self.assertRaises(ValueError):
            parse_fixed_args(["--key", "k", "--baseurl", "https://example.com/v1", "prompt", "hi"])
        with self.assertRaises(ValueError):
            parse_fixed_args(["--baseurl", "https://example.com/v1", "--key", "k"])

    def test_cli_full_tool_roundtrip_and_trace(self) -> None:
        gw = MockGateway().start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cwd = Path(tmp)
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "builtin"
                env["HB_INLINE_IMAGES"] = "off"
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "hb_agent.cli",
                        "--baseurl",
                        gw.base_url,
                        "--key",
                        SECRET,
                        "prompt",
                        PROMPT_WITH_ATTACHMENTS,
                    ],
                    cwd=str(cwd),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                self.assertNotIn(SECRET, proc.stdout)
                self.assertNotIn(SECRET, proc.stderr)

                result = parse_hb_result(self, proc.stdout)

                self.assertEqual(result["answer"], "42")
                self.assertEqual(result["outputs"], [{"path": "answer.txt", "content": "19 与 23 的求和结果"}])
                self.assertTrue((cwd / "answer.txt").is_file())
                self.assertEqual((cwd / "answer.txt").read_text(encoding="utf-8"), "42")

                trace_path = Path(result["trace"])
                trace_text = trace_path.read_text(encoding="utf-8")
                self.assertNotIn(SECRET, trace_text)
                self.assertNotIn("sig=secret123", trace_text)
                self.assertNotIn("sig=secret456", trace_text)
                self.assertIn("![附件 1]", trace_text)
                self.assertIn("[附件 2]", trace_text)

                lines = validate_trace(self, trace_path)
                self.assertEqual([row["role"] for row in lines], ["user", "assistant", "context", "tool", "assistant"])
                self.assertEqual([row["turn"] for row in lines], [1, 1, 1, 1, 1])
                self.assertEqual(lines[2].get("source"), "tool-call-start")
                tool_row = lines[3]
                self.assertEqual(tool_row["name"], "write_file")
                self.assertEqual(
                    tool_row["arguments"],
                    {"path": "answer.txt", "content": "42", "description": "19 与 23 的求和结果"},
                )
                self.assertIn("answer.txt", tool_row["result"])
                self.assertEqual(lines[-1]["content"], "42")

                # Verify upstream requests preserved raw prompt URLs and forced stream=False.
                self.assertEqual(len(gw.requests), 2)
                for _, req_body in gw.requests:
                    self.assertFalse(req_body.get("stream"))
                sent_user_prompt = gw.requests[0][1]["messages"][1]["content"]
                self.assertEqual(sent_user_prompt, PROMPT_WITH_ATTACHMENTS)
        finally:
            gw.stop()

    def test_no_forced_tool_free_final_round(self) -> None:
        gw = MockGateway().start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "builtin"
                env["HB_INLINE_IMAGES"] = "off"
                env["HB_MAX_TOOL_ROUNDS"] = "1"
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "hb_agent.cli",
                        "--baseurl",
                        gw.base_url,
                        "--key",
                        SECRET,
                        "prompt",
                        "Compute 19 + 23",
                    ],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                result = parse_hb_result(self, proc.stdout)
                self.assertEqual(result["answer"], "42")
                self.assertEqual(len(gw.requests), 2)
                second = gw.requests[1][1]
                self.assertIn("tools", second)
                self.assertEqual(second["messages"][-1]["role"], "tool")
                self.assertFalse(any(
                    isinstance(m.get("content"), str) and "立即给出最终答案" in m["content"]
                    for m in second["messages"]
                ))
                rows = validate_trace(self, Path(result["trace"]))
                self.assertEqual([r["turn"] for r in rows], [1, 1, 1, 1, 1])
                self.assertEqual(rows[-1]["content"], "42")
        finally:
            gw.stop()

    def test_builtin_inlines_prompt_images_and_keeps_compact_tools(self) -> None:
        from hb_agent.tools import build_default_registry

        names = [s["function"]["name"] for s in build_default_registry().schemas()]
        self.assertIn("web_search", names)
        self.assertIn("web_fetch", names)
        self.assertIn("write_file", names)
        self.assertNotIn("read_file", names)

        class _ImageHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                data = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        img = ThreadingHTTPServer(("127.0.0.1", 0), _ImageHandler)
        thread = threading.Thread(target=img.serve_forever, daemon=True)
        thread.start()
        gw = MockGateway().start()
        try:
            host, port = img.server_address[:2]
            prompt = f"数图片里的骰子。\n![骰子](http://{host}:{port}/dice.png)"
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "builtin"
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "hb_agent.cli",
                        "--baseurl",
                        gw.base_url,
                        "--key",
                        SECRET,
                        "prompt",
                        prompt,
                    ],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                first = gw.requests[0][1]
                user_msg = next(m for m in first["messages"] if m.get("role") == "user")
                self.assertIsInstance(user_msg["content"], list)
                images = [p for p in user_msg["content"] if p.get("type") == "image_url"]
                self.assertEqual(len(images), 1)
                self.assertTrue(images[0]["image_url"]["url"].startswith("data:image/png;base64,"))
                self.assertLess(len(first["messages"][0]["content"]), 700)
        finally:
            gw.stop()
            img.shutdown()
            img.server_close()
            thread.join(timeout=3.0)

    def test_bridge_anthropic_and_openai_sse(self) -> None:
        import urllib.request

        gw = MockGateway().start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                trace_file = Path(tmp) / "bridge.jsonl"
                with TraceWriter(trace_file, secret=SECRET) as tw:
                    with LocalNonStreamingBridge(
                        upstream_base_url=gw.base_url,
                        api_key=SECRET,
                        trace=tw,
                    ) as bridge:
                        # 1. Anthropic Messages API (stream: true) -> upstream non-streaming OpenAI JSON
                        anth_req = urllib.request.Request(
                            f"{bridge.base_url}/messages",
                            data=json.dumps(
                                {
                                    "model": "deepseek-chat",
                                    "max_tokens": 100,
                                    "stream": True,
                                    "messages": [{"role": "user", "content": "hi"}],
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(anth_req, timeout=10) as resp:
                            anth_sse = resp.read().decode("utf-8")
                        self.assertIn("event: message_start", anth_sse)
                        self.assertIn('"text": "42"', anth_sse)
                        self.assertIn("event: message_stop", anth_sse)

                        # 2. OpenAI Chat Completions (stream: true) -> upstream non-streaming OpenAI JSON
                        oai_req = urllib.request.Request(
                            f"{bridge.base_url}/chat/completions",
                            data=json.dumps(
                                {
                                    "model": "deepseek-chat",
                                    "stream": True,
                                    "messages": [{"role": "user", "content": "hi"}],
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(oai_req, timeout=10) as resp:
                            oai_sse = resp.read().decode("utf-8")
                        self.assertIn('"content": "42"', oai_sse)
                        self.assertIn("data: [DONE]", oai_sse)

                self.assertEqual(len(gw.requests), 2)
                for _, req_body in gw.requests:
                    self.assertFalse(req_body.get("stream"))
                self.assertNotIn(SECRET, trace_file.read_text(encoding="utf-8"))
        finally:
            gw.stop()

    def test_dsh_cmd_wrapper(self) -> None:
        gw = MockGateway().start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cmd_path = ROOT / "dsh.cmd"
                proc = subprocess.run(
                    [
                        "cmd.exe",
                        "/c",
                        str(cmd_path),
                        "--baseurl",
                        gw.base_url,
                        "--key",
                        SECRET,
                        "prompt",
                        "Compute 19 + 23",
                    ],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                matches = re.findall(r"<hb_result>\s*(\{.*?\})\s*</hb_result>", proc.stdout, flags=re.DOTALL)
                self.assertEqual(len(matches), 1)
                result = json.loads(matches[0])
                self.assertEqual(result["answer"], "42")
                self.assertTrue(Path(result["trace"]).is_file())
        finally:
            gw.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
