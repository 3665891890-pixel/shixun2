"""Regression test: fetching an image URL must never dump raw binary into tool output.

A real Q2 run called web_fetch on the local image URL; OCR found no text, the old
code fell through to the generic text branch, and raw JPEG bytes (including newlines)
were written into the JSONL trace, corrupting it and crashing the local runner.
"""

import unittest
from unittest import mock

from hb_agent import ocr_plugin, web_plugins as wp


class FetchImageFallbackTests(unittest.TestCase):
    def test_image_without_ocr_text_returns_placeholder_not_binary(self):
        jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\n\xff\xd9"

        def fake_read(url, **kwargs):
            return jpeg, "image/jpeg", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_read), \
                mock.patch.object(ocr_plugin, "is_enabled", return_value=True), \
                mock.patch.object(ocr_plugin, "ocr_image",
                                  return_value={"ok": False, "text": "", "error": "未识别到文字"}):
            out = wp.fetch_page("http://127.0.0.1:1234/a.jpg", max_chars=4000, total_timeout_s=10)

        self.assertEqual(out["fetch_mode"], "image")
        self.assertEqual(out["http_status"], 200)
        self.assertIn("图片 URL", out["content"])
        self.assertIn("OCR 未能提取文字", out["content"])
        self.assertNotIn("\xff", out["content"])
        self.assertNotIn("JFIF", out["content"])

    def test_jpeg_magic_without_content_type_still_detected(self):
        jpeg = b"\xff\xd8\xff\xdb\x00\x43\x00"

        def fake_read(url, **kwargs):
            return jpeg, "application/octet-stream", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_read), \
                mock.patch.object(ocr_plugin, "is_enabled", return_value=False):
            out = wp.fetch_page("http://127.0.0.1:1234/photo", max_chars=4000, total_timeout_s=10)

        self.assertEqual(out["fetch_mode"], "image")
        self.assertNotIn("\xff", out["content"])
        self.assertIn("OCR", out["content"])


if __name__ == "__main__":
    unittest.main()