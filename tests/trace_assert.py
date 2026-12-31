"""Shared strict Harness Bench trace/output contract assertions for tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

BASE_KEYS = {"seq", "turn", "time", "role"}
CONTENT_ROLES = {"system", "user", "assistant"}


def validate_trace(tc: Any, path: Path) -> list[dict[str, Any]]:
    """Assert the JSONL trace conforms to the documented strict field schema."""
    tc.assertTrue(path.is_file(), msg=f"missing trace: {path}")
    tc.assertTrue(path.is_absolute(), msg=f"trace path not absolute: {path}")
    tc.assertEqual(path.suffix, ".jsonl")
    text = path.read_bytes().decode("utf-8")
    raw_lines = text.splitlines()
    tc.assertGreaterEqual(len(raw_lines), 1, msg="trace must contain at least one record")
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(raw_lines):
        tc.assertTrue(line.strip(), msg=f"blank trace line at {idx + 1}")
        row = json.loads(line)
        tc.assertIsInstance(row, dict)
        tc.assertEqual(set(row) - BASE_KEYS - {"content", "source", "name", "arguments", "result", "end_time"}, set())
        tc.assertIs(type(row["seq"]), int)
        tc.assertIs(type(row["turn"]), int)
        tc.assertIs(type(row["time"]), int)
        tc.assertIsInstance(row["role"], str)
        tc.assertEqual(row["seq"], idx)
        tc.assertGreaterEqual(row["turn"], 1)
        tc.assertGreater(row["time"], 1_000_000_000_000)

        role = row["role"]
        if role in CONTENT_ROLES:
            tc.assertEqual(set(row), BASE_KEYS | {"content"}, msg=f"bad fields for role {role}: {row}")
            tc.assertIsInstance(row["content"], str)
        elif role == "context":
            tc.assertIn("content", row)
            tc.assertTrue(set(row) <= BASE_KEYS | {"content", "source"})
            tc.assertIsInstance(row["content"], str)
            if "source" in row:
                tc.assertIsInstance(row["source"], str)
        elif role == "tool":
            required = BASE_KEYS | {"name", "arguments", "result"}
            tc.assertTrue(required <= set(row) <= required | {"end_time"}, msg=f"bad tool fields: {row}")
            tc.assertIsInstance(row["name"], str)
            tc.assertIsInstance(row["arguments"], dict)
            tc.assertIsInstance(row["result"], str)
            if "end_time" in row:
                tc.assertIs(type(row["end_time"]), int)
                tc.assertGreaterEqual(row["end_time"], row["time"])
        else:
            tc.fail(f"invalid trace role: {role!r}")
        rows.append(row)
    return rows


def parse_hb_result(tc: Any, stdout: str) -> dict[str, Any]:
    """Assert stdout carries exactly one well-formed <hb_result> JSON object."""
    matches = re.findall(r"<hb_result>\s*(\{.*?\})\s*</hb_result>", stdout, flags=re.DOTALL)
    tc.assertEqual(len(matches), 1, msg=f"expected exactly one <hb_result> block, got stdout={stdout!r}")
    payload = json.loads(matches[0])
    tc.assertEqual(set(payload), {"answer", "outputs", "trace"})
    tc.assertIsInstance(payload["answer"], str)
    tc.assertTrue(payload["answer"].strip())
    tc.assertIsInstance(payload["outputs"], list)
    for item in payload["outputs"]:
        tc.assertEqual(set(item), {"path", "content"})
        tc.assertIsInstance(item["path"], str)
        tc.assertTrue(item["path"] and not item["path"].startswith("/") and ".." not in item["path"].split("/"))
        tc.assertIsInstance(item["content"], str)
        tc.assertTrue(item["content"].strip())
    tc.assertIsInstance(payload["trace"], str)
    tc.assertTrue(Path(payload["trace"]).is_absolute())
    tc.assertEqual(Path(payload["trace"]).suffix, ".jsonl")
    return payload
