import json
import unittest
from unittest import mock

from hb_agent import agent_core, plugin_registry, web_plugins as wp
from hb_agent.plugins import zhihu


class ZhihuSearchHookTests(unittest.TestCase):
    def test_manifest_registers_zhihu_search_for_zhihu_queries(self):
        plugin_registry.reset_loaded()
        plugin_registry.reset_global()
        backends = plugin_registry.search_backends("知乎 游戏制作人大师课")
        self.assertIn("zhihu", backends)
        self.assertEqual(plugin_registry.loaded_names(), ("zhihu",))

    def test_search_returns_direct_question_answer_urls(self):
        payload = {
            "data": [
                {"type": "ai_zhida", "object": {"type": "ai_zhida"}},
                {
                    "type": "search_result",
                    "highlight": {"title": "如何评价知乎主办的「游戏制作人大师课」？"},
                    "object": {
                        "type": "answer",
                        "id": "2116256349545828844",
                        "voteup_count": 42,
                        "excerpt": "感谢邀请",
                        "author": {"name": "Maciej Sulecki"},
                        "question": {
                            "id": "2109322627072222652",
                            "name": "如何评价知乎主办的「<em>游戏制作人大师课</em>」？",
                        },
                    },
                },
                {
                    "type": "search_result",
                    "object": {
                        "type": "article",
                        "id": "2114063329568280881",
                        "title": "知乎游戏举办<em>游戏大师课</em>",
                        "excerpt": "活动回顾",
                    },
                },
            ]
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with mock.patch.object(wp, "_read_http_bytes", return_value=(raw, "application/json", "", 200)):
            rows = zhihu.search("知乎 游戏制作人大师课", 5, 5.0)
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            rows[0].url,
            "https://www.zhihu.com/question/2109322627072222652/answer/2116256349545828844",
        )
        self.assertNotIn("<em>", rows[0].title)
        self.assertEqual(rows[0].source, "zhihu")
        self.assertEqual(rows[1].url, "https://zhuanlan.zhihu.com/p/2114063329568280881")

    def test_merged_search_ranks_zhihu_results(self):
        payload = {
            "data": [
                {
                    "type": "search_result",
                    "object": {
                        "type": "question",
                        "id": "2109322627072222652",
                        "name": "如何评价知乎主办的「游戏制作人大师课」？",
                        "excerpt": "现场有哪些值得讨论的观点",
                    },
                }
            ]
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with mock.patch.object(wp, "_read_http_bytes", return_value=(raw, "application/json", "", 200)):
            result = wp.multi_backend_search(
                "知乎 游戏制作人大师课", max_results=5, timeout_s=5.0
            )
        urls = [r.get("url") for r in result.get("results", [])]
        self.assertIn("https://www.zhihu.com/question/2109322627072222652", urls)


class ZhihuQuestionPayloadTests(unittest.TestCase):
    def test_question_payload_paginates_and_prints_author_headlines(self):
        page1 = {
            "data": [
                {
                    "id": "1",
                    "voteup_count": 3,
                    "content": "<p>编辑甲的回答</p>",
                    "author": {
                        "name": "编辑甲",
                        "url_token": "editor-a",
                        "headline": "游民星空发行媒体编辑",
                    },
                    "question": {"title": "如何评价知乎主办的「游戏制作人大师课」？"},
                }
            ],
            "paging": {"is_end": False},
        }
        page2 = {
            "data": [
                {
                    "id": "2",
                    "voteup_count": 10,
                    "content": "<p>发行编辑乙的回答</p>",
                    "author": {
                        "name": "GamerskyGames",
                        "url_token": "gamerskygames",
                        "headline": "推荐好游戏，讲述游戏背后的故事（发行编辑）",
                    },
                }
            ],
            "paging": {"is_end": True},
        }
        responses = [
            (json.dumps(page1, ensure_ascii=False).encode("utf-8"), "application/json", "", 200),
            (json.dumps(page2, ensure_ascii=False).encode("utf-8"), "application/json", "", 200),
        ]
        with mock.patch.object(wp, "_read_http_bytes", side_effect=responses) as mocked:
            out = zhihu.fetch_payload(
                "https://www.zhihu.com/question/2109322627072222652",
                max_chars=8000,
                timeout_s=5.0,
            )
        self.assertIsNotNone(out)
        self.assertEqual(out["fetch_mode"], "zhihu-api")
        self.assertIn("游民星空发行媒体编辑", out["content"])
        self.assertIn("GamerskyGames", out["content"])
        self.assertIn("发行编辑", out["content"])
        self.assertIn("编辑甲的回答", out["content"])
        self.assertEqual(mocked.call_count, 2)
        self.assertIn("offset=20", mocked.call_args_list[1].args[0])

    def test_question_payload_keeps_all_authors_when_bodies_truncate(self):
        payload = {
            "data": [
                {
                    "id": "101",
                    "voteup_count": 3,
                    "content": "<p>" + "甲" * 500 + "</p>",
                    "author": {"name": "作者甲", "url_token": "author-a", "headline": "简介甲"},
                },
                {
                    "id": "202",
                    "voteup_count": 10,
                    "content": "<p>" + "乙" * 500 + "</p>",
                    "author": {"name": "作者乙", "url_token": "author-b", "headline": "简介乙"},
                },
            ],
            "paging": {"is_end": True},
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with mock.patch.object(wp, "_read_http_bytes", return_value=(raw, "application/json", "", 200)):
            out = zhihu.fetch_payload(
                "https://www.zhihu.com/question/999",
                max_chars=700,
                timeout_s=5.0,
            )
        self.assertIsNotNone(out)
        self.assertTrue(out["truncated"])
        content = out["content"]
        self.assertIn("回答作者索引", content)
        self.assertIn("作者甲", content)
        self.assertIn("作者乙", content)
        self.assertIn("回答ID: 101", content)
        self.assertIn("回答ID: 202", content)
        self.assertIn("https://www.zhihu.com/question/999/answer/101", content)
        self.assertIn("truncated", content.lower())

    def test_voters_payload_formats_names_and_headlines(self):
        voters = {
            "data": [
                {"name": "Maciej Sulecki", "url_token": "m-s", "headline": ""},
                {"name": "编辑甲", "url_token": "editor-a", "headline": "游民星空发行媒体编辑"},
            ],
            "paging": {"totals": 2},
        }
        raw = json.dumps(voters, ensure_ascii=False).encode("utf-8")
        with mock.patch.object(wp, "_read_http_bytes", return_value=(raw, "application/json", "", 200)):
            out = zhihu.fetch_payload(
                "https://www.zhihu.com/answer/42/voters?limit=50&offset=0",
                max_chars=5000,
                timeout_s=5.0,
            )
        self.assertIsNotNone(out)
        self.assertEqual(out["fetch_mode"], "zhihu-voters-api")
        self.assertIn("Maciej Sulecki", out["content"])
        self.assertIn("游民星空发行媒体编辑", out["content"])

    def test_question_voters_resolver_supports_multihop_relation(self):
        question = {
            "data": [
                {
                    "id": "11",
                    "voteup_count": 3,
                    "content": "<p>中间答主</p>",
                    "author": {"name": "编辑甲", "url_token": "editor-a", "headline": ""},
                },
                {
                    "id": "22",
                    "voteup_count": 10,
                    "content": "<p>目标回答</p>",
                    "author": {
                        "name": "目标作者",
                        "url_token": "target-author",
                        "headline": "推荐好游戏，讲述游戏背后的故事",
                    },
                },
            ],
            "paging": {"is_end": True},
        }
        voters_11 = {"data": [{"name": "Maciej Sulecki", "url_token": "m-s", "headline": ""}]}
        voters_22 = {
            "data": [
                {"name": "编辑甲", "url_token": "editor-a", "headline": "游民星空发行媒体编辑"}
            ]
        }

        def fake_read(url, **kwargs):
            if "/questions/999/answers" in url:
                body = question
            elif "/answers/11/voters" in url:
                body = voters_11
            elif "/answers/22/voters" in url:
                body = voters_22
            else:
                return b"", "", "", 404
            return json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json", "", 200

        with mock.patch.object(wp, "_read_http_bytes", side_effect=fake_read), mock.patch.object(
            zhihu.time, "sleep", return_value=None
        ):
            first = zhihu.fetch_payload(
                "https://www.zhihu.com/question/999?voters=Maciej%20Sulecki",
                max_chars=5000,
                timeout_s=5.0,
            )
            second = zhihu.fetch_payload(
                "https://www.zhihu.com/question/999?voters=%E7%BC%96%E8%BE%91%E7%94%B2",
                max_chars=5000,
                timeout_s=5.0,
            )
        self.assertEqual(first["fetch_mode"], "zhihu-question-voters")
        self.assertIn("回答作者: 编辑甲", first["content"])
        self.assertEqual(second["fetch_mode"], "zhihu-question-voters")
        self.assertIn("回答作者: 目标作者", second["content"])
        self.assertIn("游民星空发行媒体编辑", second["content"])

    def test_prefers_browser_does_not_match_zhuanlan_articles(self):
        self.assertFalse(
            plugin_registry.prefers_browser("https://zhuanlan.zhihu.com/p/2114063329568280881")
        )
        self.assertTrue(plugin_registry.prefers_browser("https://www.zhihu.com/question/1"))


class AutoFetchCandidateTests(unittest.TestCase):
    def test_refined_search_is_not_overridden(self):
        self.assertTrue(
            agent_core._has_refined_search(
                [{"function": {"name": "web_search", "arguments": json.dumps({"query": "zhihu.com/question 游戏制作人大师课"})}}]
            )
        )
        self.assertTrue(
            agent_core._has_refined_search(
                [{"function": {"name": "web_search", "arguments": json.dumps({"query": '"游戏制作人大师课" 知乎'})}}]
            )
        )
        self.assertFalse(
            agent_core._has_refined_search(
                [{"function": {"name": "web_search", "arguments": json.dumps({"query": "游戏制作人大师课 知乎"})}}]
            )
        )

    def test_mentioned_labels_and_site_label_prefer_matching_platform(self):
        labels = plugin_registry.mentioned_labels("在知乎讨论游戏制作人大师课的问题下")
        self.assertIn("知乎", labels)
        self.assertEqual(plugin_registry.site_label("https://zhuanlan.zhihu.com/p/1"), "知乎")
        self.assertEqual(plugin_registry.site_label("https://ke.qq.com/course/1"), "")


if __name__ == "__main__":
    unittest.main()