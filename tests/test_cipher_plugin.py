import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hb_agent import cipher_plugin  # noqa: E402
from hb_agent.agent_core import (  # noqa: E402
    _compact_cipher_tool_call,
    _is_cipher_task,
    _tool_schemas_for_prompt,
)
from hb_agent.tools import build_default_registry  # noqa: E402


class CipherPluginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [
            json.loads(line)
            for line in (ROOT / "cipher_bench" / "cipher_dataset.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.mixed_cases = [
            json.loads(line)
            for line in (ROOT / "cipher_bench" / "mixed_cipher_dataset.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_dataset_has_24_cases(self):
        self.assertEqual(len(self.cases), 24)
        self.assertEqual(len(self.mixed_cases), 12)

    def test_solver_top_candidate_covers_all_cases(self):
        for dataset in (self.cases, self.mixed_cases):
            for case in dataset:
                out = cipher_plugin.handle_tool({"ciphertext": case["prompt"]})
                lines = out.splitlines()
                self.assertGreaterEqual(len(lines), 2, case["id"])
                top = lines[1].split(":", 1)[-1]
                top_alnum = "".join(ch for ch in top.upper() if ch.isalnum())
                expected = "".join(ch for ch in case["answer"].upper() if ch.isalnum())
                self.assertIn(expected, top_alnum, f"{case['id']}: {top[:120]}")

    def test_base64_strict_check(self):
        ok, _, decoded = cipher_plugin.base64_check("VEhFIFNFQ1JFVCBDT0RFIElTIE9SQklU")
        self.assertTrue(ok)
        self.assertEqual(decoded, "THE SECRET CODE IS ORBIT")
        # Classical uppercase ciphertext that would decode to non-printable bytes.
        ok, reason, decoded = cipher_plugin.base64_check("YMJAFZQYHTIJNXFRGJW")
        self.assertFalse(ok)
        self.assertIsNone(decoded)
        self.assertTrue(reason)  

    def test_mixed_layers(self):
        b64_caesar = cipher_plugin.handle_tool({"ciphertext": self.mixed_cases[0]["prompt"]})
        self.assertIn("Base64+Caesar", b64_caesar)
        self.assertIn("ORBIT", b64_caesar.splitlines()[1])
        trap = cipher_plugin.handle_tool({"ciphertext": self.mixed_cases[8]["prompt"]})
        self.assertIn("Base64：不通过", trap)
        self.assertIn("PHOENIX", trap.splitlines()[1])

    def test_known_caesar_and_vigenere(self):
        self.assertIn("AMBER", cipher_plugin.handle_tool({"ciphertext": "YMJ AFZQY HTIJ NX FRGJW", "hint": "凯撒密码，向后移动 5 位"}))
        self.assertIn("ATTACK AT SUNRISE", cipher_plugin.handle_tool({
            "ciphertext": "ELQ GRNVQH ZPWEOTP ME OGEEOY NE WGBETWQ",
            "hint": "维吉尼亚密码，密钥为 LEMON",
        }))

    def test_hill_utf8_4x4_regression(self):
        question = (ROOT / "cipher_bench" / "hill_question.txt").read_text(encoding="utf-8")
        out = cipher_plugin.handle_tool({"ciphertext": question})
        self.assertIn("Hill 密码已破解", out)
        self.assertIn("4×4", out)
        self.assertIn("41台", out.replace(" ", ""))
        self.assertIn("云泽包装采购部", out)
        # Default-to-task-prompt path: the model can omit the long ciphertext.
        slim = cipher_plugin.handle_tool({"cipher": "hill"}, default_text=question)
        self.assertIn("Hill 密码已破解", slim)
        self.assertIn("41台", slim.replace(" ", ""))
        self.assertNotIn("逆矩阵行", slim)
        self.assertEqual(cipher_plugin.TOOL_SCHEMA["inputSchema"]["required"], [])

    def test_hill_block_size_prefers_strongest_collision(self):
        # 1740-byte 4x4 ciphertext: 6-byte aligned chunks have 2 accidental collisions,
        # while real 4-byte chunks have 20. Detection must pick 4, not 6.
        question = (ROOT / "cipher_bench" / "hill6_question.txt").read_text(encoding="utf-8")
        raw = cipher_plugin._hill_raw_bytes(cipher_plugin._extract_ciphertext(question))
        self.assertEqual(cipher_plugin._hill_block_size(raw), 4)
        out = cipher_plugin.handle_tool({"cipher": "hill"}, default_text=question)
        self.assertIn("Hill 密码已破解", out)
        self.assertIn("4×4", out)
        self.assertIn("46万元", out)
        self.assertIn("江北支行", out)

    def test_tool_schemas_are_not_prompt_family_pruned(self):
        registry = build_default_registry()
        all_schemas = registry.schemas()
        hill_question = (ROOT / "cipher_bench" / "hill_question.txt").read_text(encoding="utf-8")
        cipher_schemas = _tool_schemas_for_prompt(registry, hill_question)
        self.assertEqual(len(cipher_schemas), len(all_schemas))
        names = [s["function"]["name"] for s in cipher_schemas]
        self.assertIn("load_skill", names)
        self.assertIn("cipher_solve", names)
        normal = _tool_schemas_for_prompt(registry, "帮我查一下这个网站的最新公告")
        self.assertEqual(len(normal), len(all_schemas))

    def test_cipher_tool_call_history_is_compacted(self):
        question = (ROOT / "cipher_bench" / "hill_question.txt").read_text(encoding="utf-8")
        tc = {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "cipher_solve",
                "arguments": json.dumps(
                    {"cipher": "hill", "ciphertext": question, "hint": question},
                    ensure_ascii=False,
                ),
            },
        }
        compacted = _compact_cipher_tool_call(tc, question)
        args = json.loads(compacted["function"]["arguments"])
        self.assertEqual(args, {"cipher": "hill"})
        self.assertEqual(compacted["id"], "call_1")

    def test_cipher_task_detection(self):
        self.assertTrue(_is_cipher_task("下面是一道古典密码破译题...加密方式：凯撒密码"))
        self.assertTrue(_is_cipher_task("请破解以下密文：ABC"))
        self.assertTrue(_is_cipher_task("下面是一道 Hill 密码题，密文如下..."))
        self.assertFalse(_is_cipher_task("帮我查一下这个网站的最新公告"))


if __name__ == "__main__":
    unittest.main()