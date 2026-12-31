"""Harness Bench compliant CLI entrypoint.

Contract:
    <program> --baseurl <model_url> --key <temp_key> prompt "<full_prompt>"

Outputs exactly one `<hb_result>...</hb_result>` JSON block to stdout and exits 0.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Sequence

from .agent_core import run_agent
from .config import AgentConfig, hydrate_saved_api_env
from .trace import scrub_secrets


def parse_fixed_args(argv: Sequence[str]) -> tuple[str, str, str]:
    """Parse the exact fixed 6-argument Harness Bench contract."""
    if len(argv) != 6:
        raise ValueError(
            f"Expected 6 arguments: --baseurl <url> --key <key> prompt <text>; got {len(argv)}"
        )
    if argv[0] != "--baseurl" or argv[2] != "--key" or argv[4] != "prompt":
        raise ValueError(
            "Argument names/order must be: --baseurl <url> --key <key> prompt <text>"
        )
    base_url = argv[1].strip()
    api_key = argv[3]
    prompt = argv[5]  # Preserve exact spaces, quotes, newlines, and attachment links.
    if not base_url:
        raise ValueError("--baseurl must not be empty")
    if not api_key:
        raise ValueError("--key must not be empty")
    return base_url, api_key, prompt


def format_hb_result(payload: dict[str, object]) -> str:
    """Format the single `<hb_result>...</hb_result>` stdout envelope."""
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    return f"<hb_result>\n{body}\n</hb_result>"


def main(argv: Sequence[str] | None = None) -> int:
    # Ensure UTF-8 stdout/stderr on Windows consoles.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Old shells may not contain keys saved after the shell started; pull missing
    # provider keys from the Windows user environment without overriding explicit values.
    hydrate_saved_api_env()
    try:
        base_url, api_key, prompt = parse_fixed_args(raw_args)
    except ValueError as exc:
        sys.stderr.write(f"Argument error: {exc}\n")
        return 2

    # 社媒登录态已保存时启用浏览器渲染（知乎/微博/抖音登录墙只认浏览器会话）；
    # 没有登录态时保持关闭，避免 Runner 里无意义地等 Playwright 超时。
    if not os.environ.get("HB_BROWSER_FETCH", "").strip():
        from pathlib import Path

        state_file = Path(__file__).resolve().parent.parent / ".browser_state" / "state.json"
        os.environ["HB_BROWSER_FETCH"] = "on" if state_file.is_file() else "off"

    # 如果 Runner 给的就是 DeepSeek 官方网关（api.deepseek.com）的 key，则顺手复用它调
    # DeepSeek Search / Fetch API（/v1/tools/search、/v1/tools/fetch）。显式设置的
    # DEEPSEEK_API_KEY 永远优先；中转站 key 不会被误用。
    try:
        from urllib.parse import urlparse

        host = (urlparse(base_url).hostname or "").lower()
        if (
            (host == "api.deepseek.com" or host.endswith(".deepseek.com"))
            and api_key
            and not os.environ.get("DEEPSEEK_API_KEY", "").strip()
        ):
            os.environ["DEEPSEEK_API_KEY"] = api_key
            os.environ.setdefault("DEEPSEEK_SEARCH_BASE", f"{urlparse(base_url).scheme}://{host}")
    except Exception:
        pass

    config = AgentConfig.from_cli(base_url=base_url, api_key=api_key, prompt=prompt)
    try:
        result = run_agent(config)
    except Exception as exc:
        safe_msg = str(scrub_secrets(str(exc), api_key))
        if config.debug:
            sys.stderr.write(f"[ERROR] {safe_msg}\n")
        else:
            sys.stderr.write(f"Agent error: {safe_msg}\n")
        return 1

    payload = result.to_payload(secret=api_key)
    sys.stdout.write(format_hb_result(payload) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
