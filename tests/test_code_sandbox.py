import os
import unittest
from unittest import mock

from hb_agent import code_sandbox, tools


class CodeSandboxTest(unittest.TestCase):
    def test_runs_code_and_returns_stdout(self):
        result = code_sandbox.run_python("print(sum(range(10)))")
        self.assertTrue(result["ok"])
        self.assertEqual(result["stdout"].strip(), "45")
        self.assertEqual(result["exit_code"], 0)

    def test_stderr_is_captured_on_failure(self):
        result = code_sandbox.run_python("raise ValueError('boom')")
        self.assertFalse(result["ok"])
        self.assertIn("ValueError", result["stderr"])
        self.assertIn("boom", result["stderr"])

    def test_timeout_kills_child(self):
        result = code_sandbox.run_python("import time; time.sleep(5)", timeout_s=1)
        self.assertFalse(result["ok"])
        self.assertTrue(result.get("timed_out"))
        self.assertIn("timeout", result["stderr"])
        self.assertLess(result["duration_s"], 4)

    def test_stdin_is_passed_through(self):
        result = code_sandbox.run_python(
            "import sys; print(sys.stdin.read().strip().upper())", stdin_text="abc"
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["stdout"].strip(), "ABC")

    def test_secrets_are_stripped_from_child_env(self):
        with mock.patch.dict(os.environ, {"HB_API_KEY": "sk-secret", "MY_TOKEN": "t0ken"}):
            result = code_sandbox.run_python(
                "import os; print(os.environ.get('HB_API_KEY'), os.environ.get('MY_TOKEN'))"
            )
        self.assertTrue(result["ok"])
        self.assertEqual(result["stdout"].strip(), "None None")

    def test_destructive_payload_is_blocked_without_running(self):
        result = code_sandbox.run_python("import shutil; shutil.rmtree('C:\\\\')")
        self.assertTrue(result.get("blocked"))
        self.assertFalse(result["ok"])

    def test_long_output_is_truncated(self):
        result = code_sandbox.run_python("print('x' * 20000)")
        self.assertTrue(result["ok"])
        self.assertLess(len(result["stdout"]), 2 * code_sandbox.MAX_OUTPUT_CHARS)
        self.assertIn("已省略", result["stdout"])

    def test_format_result_marks_status(self):
        text = code_sandbox.format_result(code_sandbox.run_python("print(1)"))
        self.assertIn("[python_exec] OK", text)
        self.assertIn("1", text)


class RegistryWiringTest(unittest.TestCase):
    def test_python_exec_is_registered(self):
        import tempfile
        from pathlib import Path

        registry = tools.build_default_registry(enable_web=False)
        names = [schema["function"]["name"] for schema in registry.schemas()]
        self.assertIn("python_exec", names)
        with tempfile.TemporaryDirectory() as tmp:
            ctx = tools.ToolContext(cwd=Path(tmp))
            out = registry.execute("python_exec", {"code": "print('hi')"}, ctx)
        self.assertIn("hi", out)

    def test_mcp_schema_exposes_python_exec(self):
        from hb_agent import mcp_web_server

        names = [t["name"] for t in mcp_web_server.build_tools_schema()]
        self.assertIn("python_exec", names)


if __name__ == "__main__":
    unittest.main()
