"""Pluggable tool registry for the Harness Bench base agent.

Future plugins (multi-backend web search, dynamic browser fetch, Python code
execution, sub-agent summarizers) register additional tools here without
touching the CLI, bridge, or trace modules.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import (
    cipher_plugin,
    code_sandbox,
    ocr_plugin,
    research_ledger,
    scholar_plugin,
    skill_plugins,
    table_check,
)
from .prompts import PromptAttachment, download_attachment
from .web_plugins import (
    DEFAULT_FETCH_MAX_CHARS,
    DEFAULT_MAX_RESULTS,
    fetch_page,
    format_fetch_response,
    format_search_response,
    multi_backend_search,
)


@dataclass
class ToolContext:
    """Shared context passed to tool handlers during one task run."""

    cwd: Path
    attachments: list[PromptAttachment] = field(default_factory=list)
    recorded_outputs: list[dict[str, str]] = field(default_factory=list)
    task_prompt: str = ""
    # Absolute monotonic deadline of the current run (0 = unset). Tool handlers use it to
    # bound their own wall time so a single call can never blow the whole question budget.
    deadline_monotonic: float = 0.0
    # Site plugins activated by load_skill on demand (see hb_agent.plugin_registry).
    active_plugins: set[str] = field(default_factory=set)
    # Per-run circuit breaker: host -> monotonic time when a fetch to it timed out.
    # A second URL on the same host is skipped quickly instead of burning another 45s.
    timed_out_domains: dict[str, float] = field(default_factory=dict)
    # Per-task query/URL/failure ledger that injects non-binding stagnation hints.
    research_ledger: research_ledger.ResearchLedger = field(
        default_factory=research_ledger.ResearchLedger
    )

    def resolve_cwd_path(self, rel_or_abs: str) -> Path:
        """Resolve a deliverable path and prevent escaping the task working directory."""
        candidate = Path(rel_or_abs)
        if not candidate.is_absolute():
            candidate = self.cwd / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.cwd.resolve())
        except ValueError as exc:
            raise ValueError(f"Path escapes working directory: {rel_or_abs}") from exc
        return resolved

    def record_output(self, path: Path, description: str) -> None:
        rel = path.resolve().relative_to(self.cwd.resolve()).as_posix()
        for entry in self.recorded_outputs:
            if entry["path"] == rel:
                entry["content"] = description
                return
        self.recorded_outputs.append({"path": rel, "content": description})


ToolHandler = Callable[[dict[str, Any], ToolContext], str]


@dataclass(frozen=True)
class ToolSpec:
    """OpenAI function-calling tool definition paired with its handler."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# Tools run synchronously to completion: never abandon an in-flight request with a
# client-side timer. Any exception becomes an ordinary tool result string so the
# LLM receives the failure as context and keeps control of the next step.
def _run_handler(handler: ToolHandler, args: dict[str, Any], ctx: ToolContext, name: str) -> str:
    try:
        return str(handler(args, ctx))
    except Exception as exc:  # external/network/tool exception -> context for the model
        return f"ERROR: Tool '{name}' failed: {type(exc).__name__}: {exc}"


class ToolRegistry:
    """Registry managing base tools and plug-in tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._tools.values()]

    def execute(self, name: str, raw_arguments: str | dict[str, Any], ctx: ToolContext) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"ERROR: Unknown tool '{name}'"
        try:
            if isinstance(raw_arguments, str):
                args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            else:
                args = dict(raw_arguments)
            if not isinstance(args, dict):
                return f"ERROR: Tool '{name}' arguments must be a JSON object"
        except Exception as exc:
            return f"ERROR: Tool '{name}' failed: {exc}"
        return _run_handler(spec.handler, args, ctx, name)


def _handle_write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    rel_path = str(args.get("path", "")).strip()
    if not rel_path:
        raise ValueError("'path' is required")
    content = str(args.get("content", ""))
    description = str(args.get("description", "")).strip() or f"Generated file {rel_path}"
    target = ctx.resolve_cwd_path(rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    ctx.record_output(target, description)
    return f"Wrote {len(content)} characters to {target.relative_to(ctx.cwd.resolve()).as_posix()}"


def _handle_read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    rel_path = str(args.get("path", "")).strip()
    if not rel_path:
        raise ValueError("'path' is required")
    target = ctx.resolve_cwd_path(rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {rel_path}")
    data = target.read_text(encoding="utf-8", errors="replace")
    max_chars = 16_000
    if len(data) > max_chars:
        return data[:max_chars] + f"\n... [truncated {len(data) - max_chars} chars]"
    return data


def _handle_download_attachment(args: dict[str, Any], ctx: ToolContext) -> str:
    idx = int(args.get("index", 0))
    match = next((a for a in ctx.attachments if a.index == idx), None)
    if match is None:
        raise ValueError(f"No attachment with index {idx}; available: {[a.index for a in ctx.attachments]}")
    dest = download_attachment(match, ctx.cwd / ".hb_attachments")
    return f"Downloaded {match.kind} attachment {idx} ({match.label}) to {dest.relative_to(ctx.cwd.resolve()).as_posix()}"


def _handle_web_search(args: dict[str, Any], ctx: ToolContext) -> str:
    max_results = int(args.get("max_results", DEFAULT_MAX_RESULTS))
    raw_queries = args.get("queries")
    if isinstance(raw_queries, list):
        queries = [str(q).strip() for q in raw_queries if str(q).strip()]
        if args.get("query"):
            single = str(args.get("query", "")).strip()
            if single and single not in queries:
                queries.insert(0, single)
    else:
        single = str(args.get("query", "")).strip()
        queries = [single] if single else []
    deduped: list[str] = []
    for q in queries:
        if q not in deduped:
            deduped.append(q)
    deduped = deduped[:6]
    if not deduped:
        return "ERROR: web_search requires 'query' or non-empty 'queries'."
    active_plugins = getattr(ctx, "active_plugins", None)
    ledger = getattr(ctx, "research_ledger", None)
    if len(deduped) == 1:
        payload = multi_backend_search(
            deduped[0],
            max_results=max_results,
            active_plugins=active_plugins,
        )
        text = format_search_response(payload)
        if ledger is not None:
            text += ledger.note_search(deduped[0], payload)
        return text
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(deduped)) as pool:
        futures = [
            pool.submit(
                multi_backend_search,
                q,
                max_results=max_results,
                active_plugins=active_plugins,
            )
            for q in deduped
        ]
        payloads = [f.result() for f in futures]
    blocks = []
    for q, payload in zip(deduped, payloads):
        block = f"===== Batch query: {q} =====\n" + format_search_response(payload)
        if ledger is not None:
            block += ledger.note_search(q, payload)
        blocks.append(block)
    return "\n\n".join(blocks)


def _handle_web_fetch(args: dict[str, Any], ctx: ToolContext) -> str:
    url = str(args.get("url", "")).strip()
    max_chars = int(args.get("max_chars", DEFAULT_FETCH_MAX_CHARS))
    render = bool(args.get("render", False))
    active_plugins = getattr(ctx, "active_plugins", None)
    host = ""
    try:
        from urllib.parse import urlparse

        host = (urlparse(url).hostname or "").lower()
    except Exception:
        host = ""
    timeout_s: float | None = None
    timed_out = getattr(ctx, "timed_out_domains", None)
    if host and isinstance(timed_out, dict):
        last_fail = timed_out.get(host)
        if last_fail is not None and (time.monotonic() - float(last_fail)) < 300:
            # Same run already proved this host unreachable: retry cheaply instead of
            # paying the full connect budget again, while still letting the LLM choose.
            timeout_s = 1.0
    # Generic lazy-plugin hook: a site plugin can say this URL needs the saved browser
    # session (e.g. login-walled dynamic pages).  No host names live in core code.
    if not render:
        try:
            from . import plugin_registry

            if plugin_registry.prefers_browser(url, active_plugins):
                from . import browser_plugin

                if browser_plugin.is_enabled():
                    render = True
        except Exception:
            pass
    from .web_plugins import (
        archive_walk_suffix,
        csv_preview_suffix,
        site_entry_hints,
    )

    payload = fetch_page(
        url,
        max_chars=max_chars,
        render=render,
        timeout_s=timeout_s,
        total_timeout_s=None,
        active_plugins=active_plugins,
    )
    text = format_fetch_response(payload)
    if host and isinstance(timed_out, dict):
        status_now = int(payload.get("http_status") or 0)
        warn_now = str(payload.get("warning") or "")
        if status_now == 0 or "Initial request failed" in warn_now:
            timed_out[host] = time.monotonic()
        elif status_now > 0:
            timed_out.pop(host, None)

    # Archive-counting plugin: for "统计…多少条" tasks with a date range, walk the
    # pagination server-side so the model gets a deterministic dated entry list.
    text += archive_walk_suffix(url, text, ctx.task_prompt or "")
    # Statistical/list questions: if the page publishes a CSV export, use it — it is the
    # authoritative row set from the site's "Download as CSV", far better than counting snippets.
    csv_links = payload.get("csv_links") or []
    if csv_links and re.search(r"统计|多少|列出|名单|清单|表格|排名|计数", ctx.task_prompt or ""):
        text += csv_preview_suffix(csv_links[0])
    # A blocked/deep 404 usually means a wrong path guess, not a dead site: report the
    # entry points the site root actually exposes (form actions, search/index pages).
    status_now = int(payload.get("http_status") or 0)
    if ((payload.get("likely_js_or_blocked") or status_now >= 400)
            and status_now > 0
            and "Initial request failed" not in str(payload.get("warning") or "")):
        text += site_entry_hints(url)
    ledger = getattr(ctx, "research_ledger", None)
    if ledger is not None:
        text += ledger.note_fetch(url, payload)
    return text


def _handle_list_skills(args: dict[str, Any], ctx: ToolContext) -> str:
    return skill_plugins.format_skill_index()


def _handle_load_skill(args: dict[str, Any], ctx: ToolContext) -> str:
    query = str(args.get("name", ""))
    skill = skill_plugins.resolve_skill(query)
    if skill is not None and skill.plugins:
        from . import plugin_registry

        plugin_registry.activate_context(ctx, skill.plugins)
    return skill_plugins.format_skill_body(skill) if skill is not None else skill_plugins.load_skill(query)


def _handle_python_exec(args: dict[str, Any], ctx: ToolContext) -> str:
    # Default is no timeout; if the LLM explicitly supplies timeout_s > 0, honour
    # that decision (it belongs to the model, not to an agent-side cutoff).
    try:
        timeout_s = int(args.get("timeout_s") or 0)
    except (TypeError, ValueError):
        timeout_s = 0
    code = str(args.get("code", ""))
    result = code_sandbox.run_python(
        code,
        timeout_s=timeout_s,
        stdin_text=str(args.get("stdin_text", "")),
    )
    return code_sandbox.format_result(result) + code_sandbox.network_probe_hint(code)


def _handle_ocr_image(args: dict[str, Any], ctx: ToolContext) -> str:
    return ocr_plugin.handle_tool(args) or "[ocr_image] FAILED"


def _handle_scholar_lookup(args: dict[str, Any], ctx: ToolContext) -> str:
    return scholar_plugin.handle_tool(args)


def _handle_table_check(args: dict[str, Any], ctx: ToolContext) -> str:
    return table_check.handle_tool(args)


def register_skill_tools(registry: ToolRegistry) -> None:
    """Register progressive-disclosure skill loader tools and the local code runner."""
    registry.register(
        ToolSpec(
            name="list_skills",
            description="列出可按需加载的专项技能及其适用场景。",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=_handle_list_skills,
        )
    )
    registry.register(
        ToolSpec(
            name="load_skill",
            description=skill_plugins.skill_names_description(),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名、文件名或当前任务简述。"}
                },
                "required": ["name"],
            },
            handler=_handle_load_skill,
        )
    )
    registry.register(
        ToolSpec(
            name="python_exec",
            description=(
                "在同一题内共享当前工作目录运行一段 Python（默认不设超时），返回 stdout/stderr；"
                "前一次下载/写出的文件保留在同一目录，下次可直接用相对路径读取。用于计算、解析、图表读像素、校验抓取结果；抓网页请用 web_fetch。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "完整可运行的 Python 源码"},
                    "timeout_s": {
                        "type": "integer",
                        "description": "可选；只有模型显式给出正数时才按该秒数结束本次脚本，默认 0 表示不设限时器。",
                    },
                    "stdin_text": {"type": "string", "description": "可选，喂给脚本的标准输入"},
                },
                "required": ["code"],
            },
            handler=_handle_python_exec,
        )
    )
    if ocr_plugin.is_enabled():
        registry.register(
            ToolSpec(
                name=ocr_plugin.TOOL_NAME,
                description=(
                    "对图片或网页截图做 OCR（本地 RapidOCR，CPU，1-3s），返回识别文本。"
                    "适合内容只在图片/榜单截图里、或页面正文是空壳时取字。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "http(s) 图片地址"},
                        "path": {"type": "string", "description": "本地图片绝对路径"},
                    },
                    "required": [],
                },
                handler=_handle_ocr_image,
            )
        )
    registry.register(
        ToolSpec(
            name=scholar_plugin.TOOL_NAME,
            description=scholar_plugin.TOOL_SCHEMA["description"],
            parameters=scholar_plugin.TOOL_SCHEMA["inputSchema"],
            handler=_handle_scholar_lookup,
        )
    )
    registry.register(
        ToolSpec(
            name=cipher_plugin.TOOL_NAME,
            description=cipher_plugin.TOOL_SCHEMA["description"],
            parameters=cipher_plugin.TOOL_SCHEMA["inputSchema"],
            handler=lambda args, ctx: cipher_plugin.handle_tool(args, default_text=ctx.task_prompt),
        )
    )
    registry.register(
        ToolSpec(
            name=table_check.TOOL_NAME,
            description=table_check.TOOL_SCHEMA["description"],
            parameters=table_check.TOOL_SCHEMA["inputSchema"],
            handler=_handle_table_check,
        )
    )


def register_web_tools(registry: ToolRegistry) -> None:
    """Register multi-backend `web_search` and enhanced `web_fetch` tools on a registry."""
    registry.register(
        ToolSpec(
            name="web_search",
            description=(
                "多后端联网搜索，返回去重后的标题/URL/短摘要。先搜索再作答。"
                "多个独立搜索词可放进 queries 数组并行批量查（最多6个），一次拿全，别串行多次调用。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "单个搜索词"},
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "多个独立搜索词，内部并行查询并合并结果（推荐，最多6个）",
                    },
                    "max_results": {"type": "integer", "description": f"条数上限(默认{DEFAULT_MAX_RESULTS})"},
                },
                "required": [],
            },
            handler=_handle_web_search,
        )
    )
    registry.register(
        ToolSpec(
            name="web_fetch",
            description=(
                "打开网页提取正文；403/被拦自动换阅读器兜底并给警告。"
                "需要登录态或 JavaScript 渲染的页面会自动用已保存的浏览器会话渲染，其它动态页可传 render=true；"
                "页面正文或图片里的文字可用 ocr_image 读取，纯图片内容分析用 python_exec。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "完整 http(s) URL"},
                    "max_chars": {"type": "integer", "description": f"正文字符上限(默认{DEFAULT_FETCH_MAX_CHARS})"},
                    "render": {"type": "boolean", "description": "强制无头浏览器渲染"},
                },
                "required": ["url"],
            },
            handler=_handle_web_fetch,
        )
    )


def build_default_registry(*, has_attachments: bool = False, enable_web: bool = True) -> ToolRegistry:
    """Create the starter base tool registry with Phase 2 web plugins enabled by default."""
    registry = ToolRegistry()
    register_skill_tools(registry)
    registry.register(
        ToolSpec(
            name="write_file",
            description="在工作目录写 UTF-8 文件并登记为交付产物。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对路径"},
                    "content": {"type": "string", "description": "文件内容"},
                    "description": {"type": "string", "description": "一句话简介"},
                },
                "required": ["path", "content"],
            },
            handler=_handle_write_file,
        )
    )
    if enable_web:
        register_web_tools(registry)
        from . import browser_plugin

        if browser_plugin.is_enabled():
            browser_plugin.register_tool(registry)
    if has_attachments:
        registry.register(
            ToolSpec(
                name="download_attachment",
                description="Download a numbered Markdown attachment link from the prompt into .hb_attachments/.",
                parameters={
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer", "description": "1-based attachment index from the prompt."},
                    },
                    "required": ["index"],
                },
                handler=_handle_download_attachment,
            )
        )
    return registry
