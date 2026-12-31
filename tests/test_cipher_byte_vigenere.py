"""Regression tests for byte-level Vigenere over odd-length Base64 ciphertexts."""

from __future__ import annotations

import base64
import unittest

from hb_agent import cipher_plugin


class ByteVigenereTests(unittest.TestCase):
    def test_odd_length_utf8_bytes_vigenere_period_12(self) -> None:
        plain = "字节级维吉尼亚密码通用测试：这段中文文本用于验证奇数长度密文恢复能力。"
        if len(plain) % 2 == 0:
            plain += "。"
        key = bytes([17, 201, 4, 99, 143, 8, 54, 177, 32, 220, 71, 13])
        raw = plain.encode("utf-8")
        self.assertEqual(len(raw) % 2, 1, "test ciphertext must be odd-length")
        ct_raw = bytes((b + key[i % len(key)]) & 255 for i, b in enumerate(raw))
        ct = base64.b64encode(ct_raw).decode("ascii")
        prompt = f"密文（Base64）：{ct}\n请解密上面的密文。"

        result = cipher_plugin.solve(prompt)

        self.assertIn("Vigenère", result)
        self.assertIn("已破解", result)
        self.assertIn(plain, result)

    def test_vigenere_solves_when_ciphertext_high_byte_ratio_below_half(self) -> None:
        # Generic synthetic case: uniform-looking byte ciphertext can have <50%
        # high bytes; the solver must not skip it based on that ratio.
        plain = (
            "这是用于验证字节维吉尼亚密码求解器的合成文本，包含足够多的中文内容来检查周期和字节相位。"
            * 4
        )
        key = bytes(((2 * 37 + i * 53 + 11) & 255) for i in range(12))
        raw = plain.encode("utf-8")
        ct_raw = bytes((b + key[i % len(key)]) & 255 for i, b in enumerate(raw))
        ratio = sum(1 for b in ct_raw if b >= 0x80) / len(ct_raw)
        self.assertLess(ratio, 0.5)
        result = cipher_plugin._solve_byte_vigenere_phase(ct_raw)
        self.assertIsNotNone(result)
        label, recovered = result
        self.assertIn("Vigenère", label)
        self.assertEqual(recovered, plain)


if __name__ == "__main__":
    unittest.main()