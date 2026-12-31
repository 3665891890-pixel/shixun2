"""Regression tests for the v2 round (6/15) fixes.

Covers: Weibo status/timeline API + OCR, Zhihu member answers API, Dove full
update log, persistent python_exec workdir, and chart tasks classified complex.
"""

import json
import unittest
from unittest import mock

from hb_agent import agent_core, code_sandbox, ocr_plugin, web_plugins as wp


class WeiboHandlerTests(unittest.TestCase):
    def test_status_api_returns_text_and_ocr(self):
        payload = {
            "idstr": "5351769964282267",
            "created_at": "Thu Oct 08 15:34:12 +0800 2026",
            "text_raw": "滴滴9月互动榜单新鲜出炉！",
            "user": {"idstr": "5999816956", "screen_name": "BILE比乐宠食"},
            "pic_infos": {
                "p1": {"large": {"url": "https://wx1.sinaimg.cn/a.jpg"}}
            },
        }

        def fake_read(url, **kwargs):
            if "statuses/show" in url:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                return raw, "application/json", url, 200
            return b"img", "image/jpeg", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_read), \
                mock.patch.object(ocr_plugin, "is_enabled", return_value=True), \
                mock.patch.object(ocr_plugin, "ocr_image", return_value={"ok": True, "text": "No.1 来偷浮生的半日闲"}):
            out = wp.fetch_page(
                "https://weibo.com/5999816956/5351769964282267",
                max_chars=6000,
                total_timeout_s=20,
            )

        self.assertEqual(out["fetch_mode"], "weibo-api")
        self.assertIn("滴滴9月互动榜单新鲜出炉", out["content"])
        self.assertIn("来偷浮生的半日闲", out["content"])
        self.assertEqual(out["http_status"], 200)

    def test_user_timeline_surfaces_old_result_post(self):
        page1 = {
            "data": {
                "list": [
                    {
                        "idstr": f"100{i}",
                        "created_at": "Tue Dec 15 10:00:00 +0800 2026",
                        "text_raw": f"日常抽奖微博 {i}",
                        "pic_ids": [],
                    }
                    for i in range(20)
                ]
            }
        }
        page2 = {
            "data": {
                "list": [
                    {
                        "idstr": "5351769964282267",
                        "created_at": "Thu Oct 08 15:34:12 +0800 2026",
                        "text_raw": "滴滴9月互动互动榜单新鲜出炉！",
                        "pic_ids": ["p1", "p2"],
                    }
                ]
            }
        }

        def fake_read(url, **kwargs):
            raw = json.dumps(page1 if "page=1" in url else page2, ensure_ascii=False).encode("utf-8")
            return raw, "application/json", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_read):
            out = wp.fetch_page(
                "https://weibo.com/u/5999816956", max_chars=8000, total_timeout_s=20
            )
        self.assertEqual(out["fetch_mode"], "weibo-api")
        self.assertIn("5351769964282267", out["content"])
        self.assertIn("pics=2", out["content"])


class ZhihuMemberTests(unittest.TestCase):
    def test_member_answers_uses_voteups_api(self):
        payload = {
            "data": [
                {
                    "created_time": 1786499529,
                    "question": {"title": "胖东来的模式为什么难以复制？"},
                    "reaction": {"statistics": {"like_count": 1735, "favorites": 3596}},
                }
            ]
        }

        seen = {}

        def fake_read(url, **kwargs):
            seen["url"] = url
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            return raw, "application/json", url, 200

        with mock.patch.object(wp, "_read_http_bytes", fake_read):
            out = wp.fetch_page(
                "https://www.zhihu.com/people/wang-wu-di-70-48/answers",
                max_chars=4000,
                total_timeout_s=20,
            )
        self.assertEqual(out["fetch_mode"], "zhihu-api")
        self.assertIn("sort_by=voteups", seen["url"])
        self.assertIn("胖东来的模式为什么难以复制", out["content"])
        self.assertIn("1735", out["content"])


class DoveFullLogTests(unittest.TestCase):
    def test_follows_full_public_log_link(self):
        base = (
            "<html><body><h1>Arundel</h1><p>Layout: 2.X1</p>"
            '<a href="/updates.php?tower=10180&amp;importance=minor">See full public log</a>'
            "</body></html>"
        )
        updates = (
            "<table><tr><td>5 Sep 2009</td>"
            "<td>1-3: turning, frame id added</td>"
            '<td>Rod Bickerton <span class="label">via</span> 00008070</td></tr></table>'
        )

        def fake_get(url, timeout_s=0):
            if "updates.php" in url:
                return updates, 200
            return base, 200

        with mock.patch("hb_agent.plugins.dove._dove_get_html", fake_get):
            out = wp.fetch_page(
                "https://dove.cccbr.org.uk/tower/10180",
                max_chars=8000,
                total_timeout_s=20,
            )
        self.assertEqual(out["fetch_mode"], "dove-api")
        self.assertIn("2009-09-05", out["content"])
        self.assertIn("Rod Bickerton via 00008070", out["content"])


class PythonExecPersistenceTests(unittest.TestCase):
    def test_workdir_persists_across_calls(self):
        with mock.patch.dict(code_sandbox.os.environ, {"HB_EXEC_WORKDIR": ""}, clear=False):
            code_sandbox._SESSION_WORKDIR = None
            r1 = code_sandbox.run_python("open('persist.txt','w').write('hello')")
            r2 = code_sandbox.run_python("print(open('persist.txt').read())")
        self.assertTrue(r1["ok"], r1)
        self.assertTrue(r2["ok"], r2)
        self.assertIn("hello", r2["stdout"])


class ComplexTaskTests(unittest.TestCase):
    def test_chart_prompt_is_complex(self):
        self.assertTrue(agent_core._is_complex_task("看这张折线图，哪两个 epoch 的准确率相同？"))


if __name__ == "__main__":
    unittest.main()