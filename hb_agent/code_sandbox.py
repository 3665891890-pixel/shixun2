"""Bounded local Python execution for coding / data / crypto-style questions.

The agent is a *local* benchmark client: writing code and running it is often
faster and more reliable than fetching a page.  This module keeps that ability
inside hard limits:

* every run happens in a fresh temp directory, never in the project tree;
* a wall-clock timeout kills the child process;
* API keys and tokens are stripped from the inherited environment;
* stdout/stderr are truncated so a runaway print loop cannot flood the context.

It is intentionally NOT a security sandbox.  It is a convenience runner for the
current user's own machine; callers must not treat it as an isolation boundary.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_TIMEOUT_S = 0  # 0 = no agent-side timer; let the script finish naturally
MAX_TIMEOUT_S = 0   # only an explicitly LLM-provided positive timeout is honoured
MAX_OUTPUT_CHARS = 6000

_SECRET_KEY_RE = re.compile(
    r"(API_?KEY|ACCESS_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_?KEY)",
    re.IGNORECASE,
)

# Coarse guards for obviously destructive shell-level payloads.  Not exhaustive:
# the runner is a convenience tool, not a sandbox.
_BLOCKED_PATTERNS = (
    r"shutil\.rmtree\(\s*['\"]?[A-Za-z]:[\\/]",
    r"\brm\s+-rf\s+/(\s|$)",
    r"\bformat\s+[A-Za-z]:",
    r"\bshutdown\b\s*/s",
    r"cipher\s*/w",
)


def _clean_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if _SECRET_KEY_RE.search(key):
            continue
        env[key] = value
    # Keep the child from importing the benchmark package by accident.
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def blocked_reason(code: str) -> str:
    """Return a human reason when the payload looks destructive, else ''."""
    for pattern in _BLOCKED_PATTERNS:
        if re.search(pattern, code or "", re.IGNORECASE):
            return "代码包含疑似破坏性系统操作，已被本地执行器拒绝。"
    return ""


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-(limit // 2) :]
    return f"{head}\n...[中间 {len(text) - limit} 字符已省略]...\n{tail}"


_SESSION_WORKDIR: Path | None = None


def _session_workdir() -> Path:
    """One shared temp working directory per agent process/task.

    v2 fastai: three consecutive python_exec calls each got a fresh temp dir, so a
    downloaded chart image disappeared between calls and the agent burnt its whole
    tool-round budget re-downloading it. Keeping one session dir makes relative files
    persist across calls within one question while still being outside the project.
    """
    global _SESSION_WORKDIR
    override = os.environ.get("HB_EXEC_WORKDIR", "").strip()
    if override:
        path = Path(override)
    elif _SESSION_WORKDIR is not None:
        path = _SESSION_WORKDIR
    else:
        path = Path(tempfile.mkdtemp(prefix="hb_exec_session_"))
        _SESSION_WORKDIR = path
        atexit.register(shutil.rmtree, str(path), ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_python(
    code: str,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    stdin_text: str = "",
) -> dict[str, object]:
    """Execute `code` with the current interpreter and return a result dict."""
    code = code or ""
    reason = blocked_reason(code)
    if reason:
        return {
            "ok": False,
            "exit_code": None,
            "stdout": "",
            "stderr": reason,
            "duration_s": 0.0,
            "blocked": True,
        }

    try:
        requested_timeout = int(timeout_s or 0)
    except (TypeError, ValueError):
        requested_timeout = 0
    timeout = requested_timeout if requested_timeout > 0 else None
    started = time.monotonic()
    workdir = _session_workdir()
    script = workdir / "main.py"
    script.write_text(code, encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script)],
            cwd=str(workdir),
            env=_clean_env(),
            input=stdin_text or "",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        duration = time.monotonic() - started
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": _truncate(proc.stdout),
            "stderr": _truncate(proc.stderr),
            "duration_s": round(duration, 3),
            "blocked": False,
        }
    except subprocess.TimeoutExpired as exc:
        duration = time.monotonic() - started
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        return {
            "ok": False,
            "exit_code": None,
            "stdout": _truncate(out),
            "stderr": _truncate(f"{err}\n[timeout] 超过 {timeout}s 已终止".strip()),
            "duration_s": round(duration, 3),
            "blocked": False,
            "timed_out": True,
        }
    except Exception as exc:  # pragma: no cover - interpreter level failure
        duration = time.monotonic() - started
        return {
            "ok": False,
            "exit_code": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "duration_s": round(duration, 3),
            "blocked": False,
        }


_NETWORK_CODE_RE = re.compile(
    r"\b(?:urllib\.request|requests\.|httpx\.|urlopen\s*\(|http\.client|aiohttp)\b|https?://",
    re.IGNORECASE,
)


def network_probe_hint(code: str) -> str:
    """Non-binding hint when python_exec is used for direct web probing."""
    if not _NETWORK_CODE_RE.search(code or ""):
        return ""
    return (
        "\n提示：这段脚本包含直接网络请求。部分站点直连会超时或被拦截；"
        "抓网页优先用 web_fetch / browser_fetch（会自动走 DeepSeek Fetch / Firecrawl 兜底），"
        "python_exec 更适合计算、解析已有文本或本地文件。"
    )


def format_result(result: dict[str, object]) -> str:
    """Render a run result as compact text for the model."""
    status = "OK" if result.get("ok") else "FAILED"
    lines = [f"[python_exec] {status} exit={result.get('exit_code')} "
             f"time={result.get('duration_s')}s"]
    stdout = str(result.get("stdout") or "").strip()
    stderr = str(result.get("stderr") or "").strip()
    if stdout:
        lines.append("--- stdout ---")
        lines.append(stdout)
    if stderr:
        lines.append("--- stderr ---")
        lines.append(stderr)
    if not stdout and not stderr:
        lines.append("(no output)")
    if result.get("timed_out"):
        lines.append("提示：脚本超时，减少循环/网络等待或拆分步骤后重试。")
    return "\n".join(lines)


TOOL_SCHEMA: dict[str, object] = {
    "name": "python_exec",
    "description": (
        "同一题内共享当前工作目录运行 Python（默认不设超时），返回 stdout/stderr；"
        "前一次下载/生成的文件可在下一次调用继续读取，用相对路径即可。"
        "适合计算、解析、编码解码、校验抓取结果；不要用它抓网页（用 web_fetch）。"
        "写穷举/随机搜索前先估算循环次数并限制范围，避免单次脚本长期不返回；"
        "如担心脚本跑太久，可由你自行显式传入 timeout_s 保护。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "完整可运行的 Python 源码"},
            "timeout_s": {
                "type": "integer",
                "description": "可选；只有显式给出正数时才按该秒数结束本次脚本，默认 0 不设限时器。",
            },
            "stdin_text": {"type": "string", "description": "可选，喂给脚本的标准输入"},
        },
        "required": ["code"],
    },
}
