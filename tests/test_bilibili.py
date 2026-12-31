import json
import unittest
from unittest import mock

from hb_agent import web_plugins as wp
from hb_agent.plugins import bilibili as bilibili_plugin


class BilibiliSearchTest(unittest.TestCase):
    def test_search_parses_bv_and_strips_keyword_tags(self):
        payload = {
            "code": 0,
            "data": {
                "result": [
                    {
                        "bvid": "BV1cy4y1k7A2",
                        "title": '【<em class="keyword">何同学</em>】80年代的电脑能做什么？苹果<em class="keyword">麦金塔</em>深度体验',
                        "author": "老师好我叫何同学",
                        "description": "像素画：石西籽",
                    }
                ]
            },
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        def fake_read(url, **kwargs):
            self.assertIn("api.bilibili.com/x/web-interface/search/type", url)
            return raw, "application/json", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_read):
            rows = bilibili_plugin._search_bilibili("何同学 麦金塔 视频", 4, 5.0)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].source, "bilibili")
        self.assertEqual(rows[0].url, "https://www.bilibili.com/video/BV1cy4y1k7A2")
        self.assertNotIn("<em", rows[0].title)
        self.assertIn("像素画：石西籽", rows[0].snippet)

    def test_video_query_adds_bilibili_backend(self):
        captured = {}

        def fake_wave(queries, chosen, limit, timeout_s, errors, blocked, **kwargs):
            captured["chosen"] = list(chosen)
            return []

        with mock.patch.object(wp, "_run_search_wave", fake_wave), \
                mock.patch.object(wp, "configured_search_backends", return_value=["deepseek"]):
            wp.multi_backend_search("老师好我叫何同学 麦金塔 视频 石西籽", max_results=4)

        self.assertEqual(captured["chosen"][0], "bilibili")
        self.assertIn("deepseek", captured["chosen"])


class BilibiliFetchTest(unittest.TestCase):
    def test_video_url_uses_view_api_description(self):
        payload = {
            "code": 0,
            "data": {
                "title": "【何同学】80年代的电脑能做什么？苹果麦金塔深度体验",
                "owner": {"name": "老师好我叫何同学"},
                "desc": "制片：九老师\n动画：joyteeth\n像素画：石西籽",
            },
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        def fake_read(url, **kwargs):
            self.assertIn("api.bilibili.com/x/web-interface/view?bvid=BV1cy4y1k7A2", url)
            return raw, "application/json", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_read):
            out = wp.fetch_page("https://www.bilibili.com/video/BV1cy4y1k7A2", max_chars=4000)

        self.assertEqual(out["fetch_mode"], "bilibili-api")
        self.assertFalse(out["likely_js_or_blocked"])
        self.assertIn("像素画：石西籽", out["content"])
        self.assertEqual(out["title"], "【何同学】80年代的电脑能做什么？苹果麦金塔深度体验")


if __name__ == "__main__":
    unittest.main()