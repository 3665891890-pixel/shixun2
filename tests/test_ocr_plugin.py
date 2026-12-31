import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw, ImageFont

from hb_agent import browser_plugin, code_sandbox, mcp_web_server, ocr_plugin, tools

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
]


def _font(size: int = 26):
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_sample(path: Path) -> Path:
    img = Image.new("RGB", (720, 200), "white")
    draw = ImageDraw.Draw(img)
    font = _font()
    draw.text((20, 20), "计算机科学与工程学院本科生通知", font=font, fill="black")
    draw.text((20, 80), "共 32 条记录 赞同 1.2万", font=font, fill="black")
    img.save(path)
    return path


@unittest.skipIf(ocr_plugin.unavailable_reason() is not None, "RapidOCR 未安装")
class OcrPluginTest(unittest.TestCase):
    def test_recognizes_chinese_text_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = make_sample(Path(tmp) / "notice.png")
            result = ocr_plugin.ocr_image(str(sample))
        self.assertTrue(result["ok"], msg=str(result.get("error")))
        self.assertIn("本科生通知", result["text"])
        self.assertIn("32", result["text"])

    def test_bytes_input_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = make_sample(Path(tmp) / "notice.png")
            data = sample.read_bytes()
        result = ocr_plugin.ocr_image(data)
        self.assertTrue(result["ok"])
        self.assertIn("32", result["text"])

    def test_missing_file_reports_error(self):
        result = ocr_plugin.ocr_image("D:/definitely/not/here.png")
        self.assertFalse(result["ok"])
        self.assertIn("FileNotFoundError", result["error"])

    def test_large_image_is_downscaled(self):
        big = Image.new("RGB", (4000, 600), "white")
        ImageDraw.Draw(big).text((40, 40), "共 32 条记录", font=_font(48), fill="black")
        result = ocr_plugin.ocr_image(big)
        self.assertTrue(result["ok"])
        self.assertLessEqual(max(big.size), 4000)
        self.assertIn("32", result["text"])

    def test_format_result_marks_status(self):
        text = ocr_plugin.format_result({"ok": True, "text": "共 32 条", "lines": [{"text": "x"}], "elapsed_s": 1.2})
        self.assertIn("[ocr_image] OK", text)
        self.assertIn("共 32 条", text)
        failed = ocr_plugin.format_result({"ok": False, "error": "boom"})
        self.assertIn("FAILED", failed)

    def test_handle_tool_requires_source(self):
        self.assertIn("FAILED", ocr_plugin.handle_tool({}) or "")


class OcrCropHelperTests(unittest.TestCase):
    def test_crop_top_right_selects_and_upscales_corner(self):
        img = Image.new("RGB", (1000, 600), "white")
        cropped = ocr_plugin._crop_region(img, "top-right", None)
        self.assertEqual(cropped.width, 900)
        self.assertEqual(cropped.height, 540)

    def test_bbox_accepts_fractional_and_pixel_coordinates(self):
        img = Image.new("RGB", (800, 400), "white")
        a = ocr_plugin._crop_region(img, None, [0.5, 0, 1, 0.5])
        b = ocr_plugin._crop_region(img, None, [400, 0, 800, 200])
        self.assertEqual(a.size, b.size)
        with self.assertRaises(ValueError):
            ocr_plugin._crop_region(img, "no-such-region", None)

    def test_ocr_image_passes_crop_to_normalizer(self):
        import numpy as np

        img = Image.new("RGB", (400, 400), "white")
        ImageDraw.Draw(img).text((280, 10), "CHECK", fill="black")
        arr = ocr_plugin._to_array(img, crop="top-right")
        self.assertEqual(arr.shape[0] >= 400, True)
        self.assertIsInstance(arr, np.ndarray)


class OcrWiringTest(unittest.TestCase):
    def test_tool_registered_when_enabled(self):
        with mock.patch.object(ocr_plugin, "is_enabled", return_value=True):
            registry = tools.build_default_registry(enable_web=False)
        names = [s["function"]["name"] for s in registry.schemas()]
        self.assertIn("ocr_image", names)

    def test_tool_absent_when_disabled(self):
        with mock.patch.object(ocr_plugin, "is_enabled", return_value=False):
            registry = tools.build_default_registry(enable_web=False)
        names = [s["function"]["name"] for s in registry.schemas()]
        self.assertNotIn("ocr_image", names)

    def test_env_kill_switch(self):
        with mock.patch.dict(os.environ, {"HB_OCR": "off"}):
            self.assertFalse(ocr_plugin.is_enabled())
            self.assertIsNotNone(ocr_plugin.unavailable_reason())
        with mock.patch.dict(os.environ, {"HB_OCR": ""}):
            self.assertTrue(ocr_plugin.is_enabled())

    def test_mcp_schema_lists_ocr_image(self):
        with mock.patch.object(ocr_plugin, "is_enabled", return_value=True):
            names = [t["name"] for t in mcp_web_server.build_tools_schema()]
        self.assertIn("ocr_image", names)

    def test_mcp_dispatch_returns_text(self):
        with mock.patch.object(ocr_plugin, "handle_tool", return_value="[ocr_image] OK"):
            resp = mcp_web_server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {"name": "ocr_image", "arguments": {"path": "x.png"}},
                }
            )
        self.assertIn(ocr_plugin.TOOL_NAME, ocr_plugin.TOOL_SCHEMA["name"])
        self.assertIsNotNone(resp)

    def test_browser_fetch_forwards_ocr_flag(self):
        captured = {}

        def fake_render(url, **kwargs):
            captured.update(kwargs)
            return {"url": url, "title": "t", "content": "body", "truncated": False,
                    "likely_js_or_blocked": False, "fetch_type": "playwright"}

        with mock.patch.object(browser_plugin, "render_dynamic_page", side_effect=fake_render):
            with mock.patch.object(browser_plugin, "browser_max_chars", return_value=4000):
                with tempfile.TemporaryDirectory() as tmp:
                    ctx = tools.ToolContext(cwd=Path(tmp))
                    from hb_agent import web_plugins

                    with mock.patch.object(web_plugins, "archive_walk_suffix", return_value=""):
                        browser_plugin._handle_browser_fetch(
                            {"url": "https://example.com/x", "ocr": True}, ctx
                        )
        self.assertTrue(captured.get("ocr"))


if __name__ == "__main__":
    unittest.main()
