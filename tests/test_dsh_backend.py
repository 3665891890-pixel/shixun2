"""End-to-end verification of HB_BACKEND=dsh using the real @deepseek-ai/dsh CLI."""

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.test_e2e import MockGateway, PROMPT_WITH_ATTACHMENTS, SECRET
from tests.trace_assert import parse_hb_result, validate_trace


class DshBackendTests(unittest.TestCase):
    def test_real_dsh_headless_through_non_streaming_bridge(self) -> None:
        gw = MockGateway().start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cwd = Path(tmp)
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "dsh"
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
                    timeout=90,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                self.assertNotIn(SECRET, proc.stdout)
                self.assertNotIn(SECRET, proc.stderr)

                result = parse_hb_result(self, proc.stdout)
                self.assertEqual(result["answer"], "42")
                self.assertGreaterEqual(len(result["outputs"]), 1)
                output_paths = {item["path"] for item in result["outputs"]}
                self.assertIn("answer.txt", output_paths)
                self.assertTrue((cwd / "answer.txt").is_file())

                trace_path = Path(result["trace"])
                trace_text = trace_path.read_text(encoding="utf-8")
                self.assertNotIn(SECRET, trace_text)
                self.assertNotIn("sig=secret123", trace_text)
                self.assertNotIn("sig=secret456", trace_text)
                rows = validate_trace(self, trace_path)
                self.assertGreaterEqual(len(rows), 4)
                self.assertEqual(rows[0]["role"], "user")
                self.assertEqual(rows[0]["turn"], 1)
                self.assertIn("![附件 1]", rows[0]["content"])
                self.assertEqual(rows[-1]["role"], "assistant")
                self.assertEqual(rows[-1]["content"], "42")
                tool_rows = [row for row in rows if row["role"] == "tool"]
                self.assertGreaterEqual(len(tool_rows), 1)
                self.assertEqual(tool_rows[0]["name"], "write")
                self.assertEqual(tool_rows[0]["arguments"].get("file_path"), "answer.txt")

                # Confirm upstream MockGateway received real non-streaming Chat Completions request from dsh.
                self.assertGreaterEqual(len(gw.requests), 1)
                for _, body in gw.requests:
                    self.assertFalse(body.get("stream"))
        finally:
            gw.stop()

    def test_custom_model_name_overrides_upstream_request_model(self) -> None:
        gw = MockGateway().start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "dsh"
                env["DSH_MODEL"] = "qwen-max-custom"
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
                    timeout=90,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                result = parse_hb_result(self, proc.stdout)
                self.assertEqual(result["answer"], "42")
                self.assertGreaterEqual(len(gw.requests), 2)
                for _, req_body in gw.requests:
                    self.assertEqual(req_body.get("model"), "qwen-max-custom")
        finally:
            gw.stop()

    def test_dsh_has_no_forced_tool_free_final_round(self) -> None:
        gw = MockGateway().start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "dsh"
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
                    timeout=90,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                result = parse_hb_result(self, proc.stdout)
                self.assertEqual(result["answer"], "42")
                self.assertGreaterEqual(len(gw.requests), 2)
                second = gw.requests[1][1]
                self.assertTrue(second.get("tools"))
                self.assertFalse(any(
                    isinstance(m.get("content"), str) and "立即给出最终答案" in m["content"]
                    for m in second["messages"]
                ))
                rows = validate_trace(self, Path(result["trace"]))
                self.assertEqual(rows[-1]["content"], "42")
        finally:
            gw.stop()

    def test_native_launcher_preserves_multiline_prompt_and_inlines_image(self) -> None:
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

        img_server = ThreadingHTTPServer(("127.0.0.1", 0), _ImageHandler)
        img_thread = threading.Thread(target=img_server.serve_forever, daemon=True)
        img_thread.start()
        gw = MockGateway().start()
        try:
            host, port = img_server.server_address[:2]
            prompt = (
                "先看图片再回答。\n"
                f"![骰子](http://{host}:{port}/image-001.png?sig=secret-img-signature)"
            )
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "dsh"
                env["HB_INLINE_IMAGES"] = "on"
                proc = subprocess.run(
                    [
                        str(ROOT / "dsh.exe"),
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
                    timeout=90,
                )
                self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
                result = parse_hb_result(self, proc.stdout)
                self.assertEqual(result["answer"], "42")
                rows = validate_trace(self, Path(result["trace"]))
                self.assertIn("![骰子]", rows[0]["content"])
                self.assertNotIn("secret-img-signature", Path(result["trace"]).read_text(encoding="utf-8"))

                first_body = gw.requests[0][1]
                user_msg = next(m for m in first_body["messages"] if m.get("role") == "user")
                self.assertIsInstance(user_msg["content"], list)
                text_parts = [p["text"] for p in user_msg["content"] if p.get("type") == "text"]
                joined = "\n".join(text_parts).replace("\r\n", "\n")
                self.assertTrue(joined.startswith(prompt), msg=joined[:300])
                self.assertEqual(len(image_parts := [p for p in user_msg["content"] if p.get("type") == "image_url"]), 1)
                self.assertTrue(image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        finally:
            gw.stop()
            img_server.shutdown()
            img_server.server_close()
            img_thread.join(timeout=3.0)

    def test_auth_failure_exits_nonzero_without_fake_result(self) -> None:
        class _UnauthorizedGateway(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                body = json.dumps(
                    {"error": {"message": f"Your api key: {SECRET} is invalid", "code": "authentication_error"}}
                ).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _UnauthorizedGateway)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cwd = Path(tmp)
                host, port = server.server_address[:2]
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT)
                env["HB_BACKEND"] = "dsh"
                env["HB_INLINE_IMAGES"] = "off"
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "hb_agent.cli",
                        "--baseurl",
                        f"http://{host}:{port}/v1",
                        "--key",
                        SECRET,
                        "prompt",
                        "Please answer after searching.",
                    ],
                    cwd=str(cwd),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=90,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertNotIn("<hb_result>", proc.stdout)
                self.assertNotIn('"type":"session"', proc.stdout)
                self.assertNotIn(SECRET, proc.stdout)
                self.assertNotIn(SECRET, proc.stderr)
                self.assertIn("401", proc.stderr)
                self.assertIn("invalid", proc.stderr.lower())

                # Failure still leaves a schema-valid trace (at least the user record).
                trace_files = sorted((cwd / ".hb_traces").glob("*.jsonl"))
                self.assertGreaterEqual(len(trace_files), 1)
                rows = validate_trace(self, trace_files[-1])
                self.assertEqual(rows[0]["role"], "user")
                self.assertTrue(rows[0]["content"].startswith("Please answer after searching."))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
