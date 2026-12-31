"""Regression tests for the v37/q1 retrieval failure (captcha walls + collapsed Baidu links).

Live Runner trace (37) showed: sogou/so360 answering with captcha interstitials (parsed as
"0 results"), Bing returning single-character dictionary cards, and no Baidu backend at all,
so a college news page that plainly contains the answer was never reached.
"""

from __future__ import annotations

import unittest
from unittest import mock

from hb_agent import web_plugins


class CaptchaDetectionTest(unittest.TestCase):
    def test_sogou_captcha_redirect_is_flagged(self) -> None:
        page = "<html><head><title>搜狗搜索</title></head><body>请输入验证码</body></html>"
        reason = web_plugins.detect_backend_block(page, "https://www.sogou.com/captcha/?m=1&antip=web_sh2")
        self.assertTrue(reason)

    def test_360_qcaptcha_is_flagged(self) -> None:
        page = "<html><body><div id='qcaptcha'>访问验证</div></body></html>"
        reason = web_plugins.detect_backend_block(page, "https://qcaptcha.so.com/?ret=https%3A%2F%2Fwww.so.com")
        self.assertTrue(reason)

    def test_normal_serp_is_not_flagged(self) -> None:
        page = "<html><body><div class='result c-container'><h3><a href='https://x.edu.cn/a.htm'>通知</a></h3></div></body></html>"
        self.assertEqual(web_plugins.detect_backend_block(page, "https://www.baidu.com/s?wd=1"), "")

    def test_blocked_backend_is_reported_not_counted_as_zero_results(self) -> None:
        def walled_backend(query, limit, timeout_s):
            raise web_plugins.SearchBackendBlocked("sogou captcha-redirect")

        def working_backend(query, limit, timeout_s):
            return [
                web_plugins.SearchResult(
                    title="我院学子在全国大学生信息安全竞赛中勇夺特等奖",
                    url="https://ccst.tyut.edu.cn/info/2132/8426.htm",
                    snippet="田景仁 韩振华 特等奖",
                    source="fake",
                )
            ]

        registry = {"walled": walled_backend, "working": working_backend}
        with mock.patch.dict(web_plugins._BACKEND_REGISTRY, registry):
            payload = web_plugins.multi_backend_search(
                "太原理工大学 田景仁 信息安全竞赛", backends=["walled", "working"]
            )

        self.assertEqual(payload["result_count"], 1)
        self.assertIn("walled", payload["blocked_backends"])
        self.assertIn("captcha", payload["blocked_backends"]["walled"])
        self.assertEqual(payload["errors"], {})
        text = web_plugins.format_search_response(payload)
        self.assertIn("Blocked (captcha/anti-bot", text)


class BaiduBackendTest(unittest.TestCase):
    PAGE = """
    <html><body>
    <div class="result c-container" id="1">
      <h3 class="t"><a href="http://www.baidu.com/link?url=aaa">我院学子在第20届全国大学生信息安全与对抗技术竞赛中勇夺特等奖-太原理工大学</a></h3>
      <div class="c-abstract">田景仁同学在韩振华老师指导下获得特等奖。</div>
    </div>
    <div class="result c-container" id="2">
      <h3 class="t"><a href="http://www.baidu.com/link?url=bbb">我院学子在第九届中国高校计算机大赛中取得佳绩-太原理工大学</a></h3>
      <div class="c-abstract">陈永乐老师指导。</div>
    </div>
    </body></html>
    """

    def test_parse_baidu_html(self) -> None:
        items = web_plugins.parse_baidu_html(self.PAGE, max_results=5)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].source, "baidu")
        self.assertIn("太原理工大学", items[0].title)
        self.assertIn("韩振华", items[0].snippet)
        self.assertTrue(items[0].url.startswith("http://www.baidu.com/link?url="))

    def test_baidu_links_are_not_collapsed_into_one_hit(self) -> None:
        """Canonical keys must keep the query for click-through hosts."""
        first = web_plugins._canonical_url("https://www.baidu.com/link?url=aaa")
        second = web_plugins._canonical_url("https://www.baidu.com/link?url=bbb")
        self.assertNotEqual(first, second)
        self.assertEqual(
            web_plugins._canonical_url("https://ccst.tyut.edu.cn/info/2132/8426.htm?x=1"),
            web_plugins._canonical_url("https://ccst.tyut.edu.cn/info/2132/8426.htm"),
        )

    def test_captcha_urls_are_dropped_as_junk(self) -> None:
        self.assertTrue(
            web_plugins._is_junk_result("安全验证", "https://wappass.baidu.com/static/captcha/tuxing.html?ak=1")
        )

    def test_baidu_is_a_default_backend(self) -> None:
        # No commercial search key configured → the free engines are the default list.
        no_keys = {
            "HB_SEARCH_BACKENDS": "",
            "DEEPSEEK_API_KEY": "",
            "FIRECRAWL_API_KEY": "",
            "TAVILY_API_KEY": "",
            "BOCHA_API_KEY": "",
            "SERPER_API_KEY": "",
            "BRAVE_API_KEY": "",
            "HB_SEARCH_API_URL": "",
        }
        with mock.patch.dict("os.environ", no_keys):
            backends = web_plugins.configured_search_backends()
        self.assertEqual(backends[0], "baidu")
        self.assertIn("baidu", web_plugins._BACKEND_REGISTRY)


class SoMobileBackendTest(unittest.TestCase):
    """m.so.com keeps serving after the PC engines are captcha'd (v37 rescue path)."""

    PAGE = (
        '<div class="res-list g-mohe"><a class=alink href="https://m.so.com/jump?u=https%3A%2F%2Fccst.tyut.edu.cn%2Finfo%2F2132%2F8426.htm&m=1">'
        '<h3 class="res-title"> <em>田景仁</em> 勇夺特等奖 </h3></a>'
        '<p class="g-main summary"> 韩振华 指导 </p></div>'
        '<div class="res-list"><a class=alink href="https://m.so.com/jump?u=https%3A%2F%2Ffanyi.so.com%2F%3Fsrc%3Donebox&m=2">'
        '<h3 class="res-title g-flex"> 翻译 onebox </h3></a></div>'
        '<a class=alink href="https://m.so.com/jump?u=https%3A%2F%2Fv.youku.com%2Fv_show%2Fid_XzEw.html&m=3" data-md="{}">'
        '<h3 class="res-title"> Postmodern Jukebox 改编: Creep ft. Haley Reinhart </h3></a>'
    )

    def test_parses_organic_and_drops_engine_internal_hosts(self) -> None:
        items = web_plugins.parse_so_mobile_html(self.PAGE, max_results=8)
        urls = [item.url for item in items]
        self.assertEqual(
            urls,
            [
                "https://ccst.tyut.edu.cn/info/2132/8426.htm",
                "https://v.youku.com/v_show/id_XzEw.html",
            ],
        )
        self.assertIn("韩振华", items[0].snippet)
        self.assertFalse(any("fanyi.so.com" in url for url in urls))

    def test_mobile_backend_is_registered_and_rescues_when_pc_engines_walled(self) -> None:
        self.assertIn("so_mobile", web_plugins._BACKEND_REGISTRY)

        def walled(query, limit, timeout_s):
            raise web_plugins.SearchBackendBlocked("captcha-redirect")

        def mobile(query, limit, timeout_s):
            return web_plugins.parse_so_mobile_html(self.PAGE, max_results=4)

        registry = {"baidu": walled, "sogou": walled, "so_mobile": mobile}
        with mock.patch.dict(web_plugins._BACKEND_REGISTRY, registry):
            payload = web_plugins.multi_backend_search(
                "太原理工大学 田景仁 信息安全竞赛", backends=["baidu", "sogou", "so_mobile"]
            )
        self.assertGreaterEqual(payload["result_count"], 1)
        self.assertIn("baidu", payload["blocked_backends"])
        self.assertTrue(
            any("ccst.tyut.edu.cn" in item["url"] for item in payload["results"]),
            "the college news page must survive merging",
        )


class BackendCooldownTest(unittest.TestCase):
    def test_blocked_backend_enters_cooldown_and_is_skipped(self) -> None:
        calls: list[str] = []

        def walled(query, limit, timeout_s):
            calls.append("walled")
            raise web_plugins.SearchBackendBlocked("captcha-redirect")

        def healthy(query, limit, timeout_s):
            calls.append("healthy")
            return [
                web_plugins.SearchResult(
                    title="通知正文标题",
                    url="https://example.edu.cn/a.htm",
                    snippet="通知",
                    source="healthy",
                )
            ]

        web_plugins._BACKEND_COOLDOWN.clear()
        registry = {"walled": walled, "healthy": healthy}
        try:
            with mock.patch.dict(web_plugins._BACKEND_REGISTRY, registry):
                first = web_plugins.multi_backend_search("某高校 通知", backends=["walled", "healthy"])
                walled_calls_after_first = calls.count("walled")
                second = web_plugins.multi_backend_search("某高校 通知 二", backends=["walled", "healthy"])
            self.assertEqual(walled_calls_after_first, 1)
            self.assertEqual(calls.count("walled"), 1, "a captcha'd backend must not be retried immediately")
            self.assertIn("cooldown", second["blocked_backends"]["walled"])
            self.assertEqual(first["result_count"], 1)
            self.assertEqual(second["result_count"], 1)
        finally:
            web_plugins._BACKEND_COOLDOWN.clear()


class CommercialBackendTest(unittest.TestCase):
    def test_bocha_uses_bochaai_endpoint_and_reads_summary(self) -> None:
        payload = {
            "data": {
                "webPages": {
                    "value": [
                        {
                            "name": "本科生通知",
                            "url": "https://www2.scut.edu.cn/cs/22291/list.htm",
                            "snippet": "短摘要",
                            "summary": "长摘要：2024-08-01 至 2024-09-30 共 32 条",
                        }
                    ]
                }
            }
        }

        def fake_read(url: str, **kwargs: object):
            self.assertEqual(url, "https://api.bochaai.com/v1/web-search")
            return __import__("json").dumps(payload).encode(), "application/json", url, 200

        with mock.patch.dict("os.environ", {"BOCHA_API_KEY": "sk-test"}), mock.patch.object(
            web_plugins, "_read_http_bytes", side_effect=fake_read
        ):
            results = web_plugins._search_bocha("华南理工大学 本科生通知", 3, 10)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, "bocha")
        self.assertIn("长摘要", results[0].snippet)

    def test_tavily_parses_results(self) -> None:
        payload = {
            "results": [
                {"title": "结果标题", "url": "https://example.edu.cn/a", "content": "正文摘要"}
            ]
        }

        def fake_read(url: str, **kwargs: object):
            self.assertEqual(url, "https://api.tavily.com/search")
            return __import__("json").dumps(payload).encode(), "application/json", url, 200

        with mock.patch.dict("os.environ", {"TAVILY_API_KEY": "tvly-test"}), mock.patch.object(
            web_plugins, "_read_http_bytes", side_effect=fake_read
        ):
            results = web_plugins._search_tavily("测试查询", 3, 10)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, "tavily")
        self.assertEqual(results[0].snippet, "正文摘要")


if __name__ == "__main__":
    unittest.main()
