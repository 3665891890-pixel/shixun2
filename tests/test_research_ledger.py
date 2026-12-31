from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hb_agent import mcp_web_server, tools  # noqa: E402
from hb_agent.research_ledger import ResearchLedger  # noqa: E402


class ResearchLedgerTests(unittest.TestCase):
    def test_repeated_candidate_queries_trigger_branch_hint(self) -> None:
        ledger = ResearchLedger()
        queries = [
            "Cauchy residue theorem inventor advised childhood school languages",
            "Cauchy was advised in childhood to go to school to study languages",
            "Cauchy Lagrange advised Ecole des Langues Orientales study languages",
            'Cauchy "Langues Orientales" Lagrange conseil etudes langues',
            'Cauchy biography "directed his attention to languages" Lagrange',
            'Cauchy childhood "school of languages" Lagrange mathematics later',
        ]
        hints = []
        for i, q in enumerate(queries):
            payload = {"results": [{"url": f"https://example.org/{i}"}]}
            hints.append(ledger.note_search(q, payload))
        self.assertTrue(any("检索纠偏提示" in h for h in hints))
        joined = "\n".join(hints)
        self.assertIn("候选", joined)
        self.assertIn("research-branching", joined)
        self.assertIn("不强制停止", joined)

    def test_diverse_queries_do_not_trigger_stagnation_hint(self) -> None:
        ledger = ResearchLedger()
        queries = [
            "python list sort documentation",
            "weather in tokyo tomorrow",
            "uefa champions league final score",
            "lithium battery recycling process",
            "harry potter first book publication date",
        ]
        for i, q in enumerate(queries):
            out = ledger.note_search(q, {"results": [{"url": f"https://site{i}.example/a"}]})
            self.assertNotIn("检索纠偏提示", out)
            ledger.note_fetch(f"https://site{i}.example/a", {"http_status": 200})
        self.assertEqual(ledger.search_count, 5)

    def test_search_only_streak_gets_non_binding_fetch_hint(self) -> None:
        ledger = ResearchLedger()
        out1 = ledger.note_search("first distinct query alpha", {"results": [{"url": "https://a.example/1"}]})
        out2 = ledger.note_search("second distinct query beta", {"results": [{"url": "https://b.example/2"}]})
        out3 = ledger.note_search("third distinct query gamma", {"results": [{"url": "https://c.example/3"}]})
        self.assertEqual(out1, "")
        self.assertEqual(out2, "")
        self.assertIn("连续 3 次只搜索未抓页", out3)
        self.assertIn("不强制停止", out3)
        # A fetch resets the streak.
        ledger.note_fetch("https://a.example/1", {"http_status": 200})
        out4 = ledger.note_search("fourth distinct query delta", {"results": [{"url": "https://d.example/4"}]})
        self.assertNotIn("只搜索未抓页", out4)

    def test_exact_duplicate_query_gets_immediate_hint(self) -> None:
        ledger = ResearchLedger()
        q = "example query with words"
        ledger.note_search(q, {"results": []})
        out = ledger.note_search('  "example query with words"  ', {"results": []})
        self.assertIn("完全重复", out)

    def test_repeated_fetch_failure_is_reported_but_not_forced(self) -> None:
        ledger = ResearchLedger()
        payload = {"http_status": 403, "warning": "blocked"}
        out1 = ledger.note_fetch("https://blocked.example/page", payload)
        out2 = ledger.note_fetch("https://blocked.example/page", payload)
        out3 = ledger.note_fetch("https://blocked.example/other", payload)
        self.assertEqual(out1, "")
        self.assertTrue(out2 or out3)
        joined = out2 + out3
        self.assertIn("来源失败提示", joined)
        self.assertIn("不强制停止", joined)

    def test_image_fetch_mode_hint(self) -> None:
        ledger = ResearchLedger()
        out = ledger.note_fetch(
            "https://example.org/photo.jpg",
            {"http_status": 200, "fetch_mode": "image"},
        )
        self.assertIn("图片处理提示", out)
        self.assertIn("ocr_image", out)

    def test_mcp_search_appends_ledger_hint(self) -> None:
        ledger = ResearchLedger()
        queries = [
            "Cauchy Lagrange school languages one",
            "Cauchy Lagrange school languages two",
            "Cauchy Lagrange school languages three",
            "Cauchy Lagrange school languages four",
            "Cauchy Lagrange school languages five",
        ]
        payload = {"results": [{"url": "https://example.org/same"}]}
        outputs = []
        with mock.patch.object(mcp_web_server, "multi_backend_search", return_value=payload), \
                mock.patch.object(mcp_web_server, "_LEDGER", ledger), \
                mock.patch.object(mcp_web_server, "format_search_response", return_value="RESULTS"):
            for i, q in enumerate(queries):
                resp = mcp_web_server.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": i + 1,
                        "method": "tools/call",
                        "params": {"name": "search", "arguments": {"query": q}},
                    }
                )
                outputs.append(resp["result"]["content"][0]["text"])
        self.assertTrue(any("检索纠偏提示" in o for o in outputs))

    def test_builtin_tool_context_has_independent_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = tools.ToolContext(cwd=Path(tmp))
            b = tools.ToolContext(cwd=Path(tmp))
            a.research_ledger.note_search("test query", {"results": []})
            self.assertEqual(a.research_ledger.search_count, 1)
            self.assertEqual(b.research_ledger.search_count, 0)


if __name__ == "__main__":
    unittest.main()