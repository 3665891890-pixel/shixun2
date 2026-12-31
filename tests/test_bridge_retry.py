"""Gateway retry behaviour: transient 429/quota/ModelNotOpen must not kill a question."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from hb_agent.bridge import call_chat_completions


class _FlakyHandler(BaseHTTPRequestHandler):
    """Answer 404 ModelNotOpen for the first N requests, then 200 with a chat completion."""

    failures_left = 0

    def do_POST(self):  # noqa: N802 (http.server API)
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if _FlakyHandler.failures_left > 0:
            _FlakyHandler.failures_left -= 1
            body = json.dumps(
                {
                    "error": {
                        "code": "ModelNotOpen",
                        "message": "Your account has not activated the model.",
                        "type": "Not Found",
                    }
                }
            ).encode("utf-8")
            self.send_response(404)
        else:
            body = json.dumps(
                {
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence test server noise
        return


class GatewayRetryTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def test_model_not_open_is_retried(self):
        _FlakyHandler.failures_left = 3
        resp = call_chat_completions(
            base_url=self.base_url,
            api_key="test-key",
            payload={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            timeout_s=10,
            max_retries=1,
        )
        self.assertEqual(resp["choices"][0]["message"]["content"], "ok")
        self.assertEqual(_FlakyHandler.failures_left, 0)

    def test_persistent_error_still_raises(self):
        _FlakyHandler.failures_left = 99
        with self.assertRaises(RuntimeError):
            call_chat_completions(
                base_url=self.base_url,
                api_key="test-key",
                payload={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                timeout_s=10,
                max_retries=1,
            )


if __name__ == "__main__":
    unittest.main()
