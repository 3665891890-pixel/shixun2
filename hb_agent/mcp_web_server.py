"""Stdio MCP server exposing multi-backend web_search and enhanced page fetch to `dsh`.

Mounted via `@deepseek-ai/dsh-mcp-client` in `profiles/headless/cordis.patch.yml`,
giving the model `mcp__web__search` and `mcp__web__fetch` tools with zero extra
dependencies and full proxy/CA environment inheritance. When the optional
Playwright plugin is available, `mcp__web__browser_fetch` is exposed as well.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

from . import (
    browser_plugin,
    code_sandbox,
    ocr_plugin,
    research_ledger,
    scholar_plugin,
    skill_plugins,
    table_check,
)
from .web_plugins import (
    DEFAULT_FETCH_MAX_CHARS,
    DEFAULT_MAX_RESULTS,
    archive_walk_suffix,
    csv_preview_suffix,
    fetch_page,
    format_fetch_response,
    format_search_response,
    multi_backend_search,
)


SERVER_INFO = {"name": "hb-web-plugins", "version": "0.2.0"}
SERVER_INSTRUCTIONS = (
    "Web research tools following search-first, fetch-to-verify discipline: "
    "1) Call `search` first to discover candidate URLs. "
    "2) Call `fetch` on the best URLs to verify exact facts from the page body. "
    "3) If 2-3 searches fail to find evidence, change query terms or angle. "
    "If a page is JS-rendered/blocked and `browser_fetch` is available, use it to render that URL."
)

_BASE_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "search",
        "description": (
            "Search the web across multiple configured backends in parallel, deduplicate URLs, "
            "and return ranked titles, URLs, and snippets. Always search before guessing or fetching unknown URLs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string."},
                "max_results": {
                    "type": "integer",
                    "description": f"Maximum deduplicated results to return (default {DEFAULT_MAX_RESULTS}, max 20).",
                    "default": DEFAULT_MAX_RESULTS,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch",
        "description": (
            "Fetch an HTTP(S) web page and extract clean readable text (stripping scripts/styles). "
            "HTTP 403/404/5xx and JS-gated pages are reported with a warning and automatically retried "
            "through a reader/browser fallback; if the warning persists, do NOT retry the same URL again - "
            "switch to another source or query. Set render=true to force headless-browser rendering."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full HTTP(S) URL to fetch."},
                "max_chars": {
                    "type": "integer",
                    "description": f"Maximum characters of page text to return (default {DEFAULT_FETCH_MAX_CHARS}).",
                    "default": DEFAULT_FETCH_MAX_CHARS,
                },
                "render": {
                    "type": "boolean",
                    "description": "Force optional Playwright headless-browser rendering (requires plugin).",
                },
            },
            "required": ["url"],
        },
    },
]


_LEDGER = research_ledger.ResearchLedger()


def build_tools_schema() -> list[dict[str, Any]]:
    """Return MCP tool definitions, including optional plugins and skills."""
    tools = list(_BASE_TOOLS_SCHEMA)
    if browser_plugin.is_enabled():
        tools.append(browser_plugin.mcp_tool_schema())
    tools.append(skill_plugins.list_skills_tool_schema())
    tools.append(skill_plugins.load_skill_tool_schema())
    tools.append(code_sandbox.TOOL_SCHEMA)
    if ocr_plugin.is_enabled():
        tools.append(ocr_plugin.TOOL_SCHEMA)
    tools.append(scholar_plugin.TOOL_SCHEMA)
    tools.append(table_check.TOOL_SCHEMA)
    return tools


# Snapshot for backwards compatibility; `tools/list` always rebuilds dynamically.
TOOLS_SCHEMA: list[dict[str, Any]] = build_tools_schema()


def _write_message(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _handle_tool_call(params: dict[str, Any]) -> dict[str, Any]:
    name = str(params.get("name", ""))
    args = params.get("arguments") or {}
    if not isinstance(args, dict):
        return {"isError": True, "content": [{"type": "text", "text": "Invalid arguments: expected object"}]}

    try:
        if name == "search":
            query = str(args.get("query", ""))
            max_results = int(args.get("max_results", DEFAULT_MAX_RESULTS))
            payload = multi_backend_search(query, max_results=max_results)
            text = format_search_response(payload) + _LEDGER.note_search(query, payload)
            return {"content": [{"type": "text", "text": text}]}
        if name == "fetch":
            url = str(args.get("url", ""))
            max_chars = int(args.get("max_chars", DEFAULT_FETCH_MAX_CHARS))
            render = bool(args.get("render", False))
            payload = fetch_page(url, max_chars=max_chars, render=render)
            text = format_fetch_response(payload)
            prompt = os.environ.get("HB_TASK_PROMPT", "")
            text += archive_walk_suffix(url, text, prompt)
            csv_links = payload.get("csv_links") or []
            if csv_links and re.search(r"统计|多少|列出|名单|清单|表格|排名|计数", prompt):
                text += csv_preview_suffix(csv_links[0])
            text += _LEDGER.note_fetch(url, payload)
            return {"content": [{"type": "text", "text": text}]}
        if name == browser_plugin.BROWSER_TOOL_NAME:
            url = str(args.get("url", ""))
            max_chars = int(args.get("max_chars", browser_plugin.browser_max_chars()))
            payload = browser_plugin.render_dynamic_page(
                url, max_chars=max_chars, ocr=bool(args.get("ocr", False))
            )
            text = format_fetch_response(payload)
            text += archive_walk_suffix(
                str(payload.get("url") or url),
                text,
                os.environ.get("HB_TASK_PROMPT", ""),
            )
            text += _LEDGER.note_fetch(url, payload)
            return {"content": [{"type": "text", "text": text}]}
        skill_result = skill_plugins.handle_skill_tool(name, args)
        if skill_result is not None:
            return {"content": [{"type": "text", "text": skill_result}]}
        if name == code_sandbox.TOOL_SCHEMA["name"]:
            code = str(args.get("code", ""))
            result = code_sandbox.run_python(
                code,
                timeout_s=int(args.get("timeout_s", code_sandbox.DEFAULT_TIMEOUT_S)),
                stdin_text=str(args.get("stdin_text", "")),
            )
            text = code_sandbox.format_result(result) + code_sandbox.network_probe_hint(code)
            return {"content": [{"type": "text", "text": text}]}
        if name == ocr_plugin.TOOL_NAME:
            return {"content": [{"type": "text", "text": ocr_plugin.handle_tool(args) or ""}]}
        if name == scholar_plugin.TOOL_NAME:
            return {"content": [{"type": "text", "text": scholar_plugin.handle_tool(args)}]}
        if name == table_check.TOOL_NAME:
            return {"content": [{"type": "text", "text": table_check.handle_tool(args)}]}
        return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: {name}"}]}
    except Exception as exc:
        return {"isError": True, "content": [{"type": "text", "text": f"Tool '{name}' failed: {exc}"}]}


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message; return response dict or None for notifications."""
    req_id = req.get("id")
    method = str(req.get("method", ""))
    params = req.get("params") or {}

    if req_id is None:
        # Notification (e.g. notifications/initialized, notifications/cancelled)
        return None

    if method == "initialize":
        _LEDGER.reset()
        client_version = str(params.get("protocolVersion") or "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
                "instructions": SERVER_INSTRUCTIONS,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": build_tools_schema()}}
    if method == "tools/call":
        return {"jsonrpc": "2.0", "id": req_id, "result": _handle_tool_call(params)}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            _write_message(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            )
            continue
        if not isinstance(req, dict):
            continue
        resp = handle_request(req)
        if resp is not None:
            _write_message(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
