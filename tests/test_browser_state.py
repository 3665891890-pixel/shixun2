"""Tests for reusing a saved browser login state (login-wall questions)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hb_agent import browser_plugin  # noqa: E402


class StorageStateTest(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("HB_BROWSER_STATE", None)

    def test_disabled_by_env(self):
        os.environ["HB_BROWSER_STATE"] = "off"
        self.assertIsNone(browser_plugin._storage_state_path())

    def test_missing_file_returns_none(self):
        os.environ["HB_BROWSER_STATE"] = str(Path(tempfile.gettempdir()) / "no_such_state.json")
        self.assertIsNone(browser_plugin._storage_state_path())

    def test_existing_state_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text(json.dumps({"cookies": [{"name": "z_c0", "domain": ".zhihu.com"}]}),
                            encoding="utf-8")
            os.environ["HB_BROWSER_STATE"] = str(path)
            self.assertEqual(browser_plugin._storage_state_path(), path)

    def test_empty_state_file_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text("{}", encoding="utf-8")
            os.environ["HB_BROWSER_STATE"] = str(path)
            self.assertIsNone(browser_plugin._storage_state_path())


if __name__ == "__main__":
    unittest.main()
