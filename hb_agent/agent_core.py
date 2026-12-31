"""Core agent runner supporting builtin non-streaming loop and optional `dsh` backend."""

from __future__ import annotations

import contextlib
import json
from concurrent.futures import ThreadPoolExecutor
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import uuid
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bridge import LocalNonStreamingBridge, call_chat_completions
from .config import AgentConfig, build_proxy_env_subset
from .governor import SearchFetchGovernor, is_self_contained_local_task, required_slots
from .prompts import extract_attachments, extract_image_urls, fetch_image_data_url
from .tools import ToolContext, ToolRegistry, build_default_registry
from .table_check import check_table_text, parse_markdown_tables
from .trace import (
    TraceWriter,
    export_trace_json,
    now_ms,
    parse_arguments_object,
    redact_prompt_for_trace,
    scrub_secrets,
)


DEFAULT_SYSTEM_PROMPT = (
    "你是自主研究与编程助手。先判断任务类型和所需证据，再选工具；"
    "专门领域或流程先 load_skill 加载技能并按步骤做，技能与本提示冲突时听技能的。"
    "结论必须有据：来自抓到的正文、解析的文件、可见图片或可复现的运行结果；"
    "工具返回 WARNING、403、登录墙或空正文时，不得声称已读过该页。"
    "工具超时或404后换来源，同一地址失败后不再重抓，别硬试同一站点；"
    "工具够用别硬套流程；独立搜索/抓取同轮并行发出，web_search可传queries批量查，先拆线索立即查证。"
    "搜索先用题面关键词，不要预先把猜测的候选写进查询；排名/统计题先核对年份、范围与榜单口径。"
    "长列表/表格页打不开时，用页面标题+编号+目标字段定向搜索，找镜像/数据库/其他来源；"
    "关系链题逐跳核实，不把中间对象当最终答案。"
    "题面已给出完整文本、表格、密文或数字时不要联网搜索；可复现的算法、模拟、数值/表格计算，"
    "先用 python_exec 验证再作答，别心算。"
    "按题目格式和颗粒度作答，问“分别/各自/哪几个”就逐项列全，不只写最常见的一个；"
    "「键=答案」时等号后只放该字段；不自行改写或删减工具输出；"
    "能核实就直答，核实不到说清边界，不编造；人数与类别不同，差值按去重类别用 python_exec 算；"
    "交付前核对摘要/表格/结论一致，长表用 table_check；"
    "准备好就收尾，只输出题目要求的答案。"
)

SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT


def system_prompt() -> str:
    """Effective system prompt: file/env override + optional task-specific appendix.

    The prompt deliberately stays short and principle-based; question-family detail lives in
    skills that the model loads on demand. New families therefore need either a new skill or
    a short appendix, not a code change:

    - ``HB_SYSTEM_PROMPT``: full replacement text
    - ``HB_SYSTEM_PROMPT_FILE``: path to a .md/.txt used as the full replacement
    - ``HB_SYSTEM_PROMPT_EXTRA``: appendix appended after the base prompt
    """
    base = os.environ.get("HB_SYSTEM_PROMPT", "").strip()
    if not base:
        path = os.environ.get("HB_SYSTEM_PROMPT_FILE", "").strip()
        if path:
            try:
                base = Path(path).read_text(encoding="utf-8").strip()
            except OSError:
                base = ""
    if not base:
        base = DEFAULT_SYSTEM_PROMPT
    extra = os.environ.get("HB_SYSTEM_PROMPT_EXTRA", "").strip()
    return f"{base} {extra}".strip() if extra else base


@dataclass(frozen=True)
class AgentRunResult:
    """Structured result emitted inside `<hb_result>...</hb_result>`."""

    answer: str
    outputs: list[dict[str, str]]
    trace_path: Path

    def to_payload(self, secret: str = "") -> dict[str, Any]:
        clean_answer = str(scrub_secrets(self.answer, secret)).strip() or "No final answer produced."
        clean_outputs = [
            {
                "path": str(scrub_secrets(item["path"], secret)),
                "content": str(scrub_secrets(item["content"], secret)),
            }
            for item in self.outputs
        ]
        return {
            "answer": clean_answer,
            "outputs": clean_outputs,
            "trace": str(self.trace_path.resolve()),
        }


def _make_trace_path(config: AgentConfig) -> Path:
    trace_dir = config.trace_dir or (config.cwd / ".hb_traces")
    trace_dir.mkdir(parents=True, exist_ok=True)
    return (trace_dir / f"trace_{uuid.uuid4().hex[:12]}.jsonl").resolve()


@contextlib.contextmanager
def _prevent_system_sleep():
    """Prevent Windows from sleeping during a long local benchmark batch.

    Display sleep is left unchanged; the request is automatically released when
    the agent process exits or this context ends.

    The ctypes setup is done BEFORE the single `yield`: an `except` wrapping the
    yield would swallow real task errors and re-yield, which surfaces as
    "generator didn't stop after throw()" and hides the underlying model error.
    """
    if sys.platform != "win32":
        yield
        return
    es_continuous = 0x80000000
    es_system_required = 0x00000001
    kernel32 = None
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    except Exception:
        # Power management must never break benchmark execution.
        kernel32 = None
    try:
        yield
    finally:
        if kernel32 is not None:
            try:
                kernel32.SetThreadExecutionState(es_continuous)
            except Exception:
                pass


def _find_portable_node_dir() -> Path | None:
    """Locate the workspace-local portable Node.js 24+ directory if installed."""
    wrapper_dir = Path(__file__).resolve().parent.parent
    candidate = wrapper_dir / ".tools" / "node"
    if (candidate / "node.exe").is_file():
        return candidate
    return None


def _find_dsh_binary() -> str | None:
    """Locate an installed `dsh` binary (excluding our own wrapper in this directory)."""
    wrapper_dir = Path(__file__).resolve().parent.parent
    override = os.environ.get("HB_DSH_BIN", "").strip()
    if override and Path(override).is_file():
        return str(Path(override).resolve())
    local_dsh = wrapper_dir / ".tools" / "dsh" / "node_modules" / ".bin" / "dsh.cmd"
    if local_dsh.is_file():
        return str(local_dsh.resolve())
    for candidate in ("dsh", "dsh.cmd", "dsh.exe"):
        found = shutil.which(candidate)
        if not found:
            continue
        try:
            Path(found).resolve().relative_to(wrapper_dir)
            continue  # Skip our own Harness Bench wrapper to avoid recursion.
        except ValueError:
            return found
    return None


_SEARCH_ENV_KEYS = (
    "DEEPSEEK_API_KEY",
    "FIRECRAWL_API_KEY",
    "TAVILY_API_KEY",
    "BOCHA_API_KEY",
    "SERPER_API_KEY",
    "BRAVE_API_KEY",
    "HB_SEARCH_API_URL",
    "HB_SEARCH_API_KEY",
    "HB_SEARCH_BACKENDS",
    "HB_USE_JINA_READER",
    "HB_ENABLE_BROWSER_FETCH",
    "HB_BROWSER_FETCH",
    "HB_BROWSER_TIMEOUT_MS",
    "HB_BROWSER_MAX_CHARS",
    "HB_TASK_PROMPT",
)

_DSH_PERSONA_PREFIX = (
    "You are a precise headless research and coding agent powered by the {{model}} model. "
    "Use `mcp__web__search`, `mcp__web__fetch`, `mcp__web__browser_fetch`, and `mcp__web__load_skill`; "
    "use `write` only for requested deliverable files and do not explore the filesystem. "
    "Classify the task first (fact check, site-specific retrieval, list counting, chart reading, "
    "coding/debugging, deliverable writing) and load a matching skill for site-specific or "
    "process-heavy work; the skill's steps win over this persona. "
    "Ground exact facts in fetched bodies, parsed files, visible images, or reproducible code checks; "
    "never claim a blocked/empty page was read. Treat a failing route as one dead end, not as absence "
    "of the fact: retry with another query, source, render mode, or an equivalent source. "
    "Do not call external LLM APIs. For long tables call `mcp__web__table_check` before finishing; "
    "make the opening summary, table, and final conclusion agree. If searches keep circling the same candidate, "
    "load research-branching and split into distinct hypotheses/sources. When ready, output only the requested answer."
)

_FINAL_ANSWER_INSTRUCTION = (
    "请基于以上已获得的信息，立即给出最终答案，直接回答题目，不要调用工具，不要解释过程。"
)

_TIMEOUT_FINAL_INSTRUCTION = (
    "时间预算即将用尽。立刻停止检索，用上面已经拿到的最有力证据给出最终答案；"
    "只写题目要求的答案；确实没有任何证据时，用一句话说明无法核实并给出已确认的部分。"
)

# debug-bench debug-BFDCA5 (2026-12-24): the gateway occasionally returns an assistant
# message with content="" AND tool_calls=[] (finish before any token).  Treating that as
# the final answer ended the run at 15s with the "timeout fallback" text and zero tools.
_EMPTY_REPLY_NUDGE = (
    "上一轮回复为空（既没有文字也没有工具调用）。不要返回空回复："
    "请立即调用工具（如 web_search / web_fetch）开始检索，或直接给出最终答案。"
)
# Reasoning models (debug-9E00FE, 2026-12-24) can spend the whole max_tokens budget
# inside reasoning_content and return content="" + tool_calls=[] with finish_reason
# "length".  Nudging alone does not help: raise the cap and tell it to shorten the CoT.
_TRUNCATED_REPLY_NUDGE = (
    "上一条回复因输出长度上限被截断（只有内部思考，没有正文和工具调用）。"
    "请精简思考，不要再长推演：立即调用一个工具（web_search / web_fetch / browser_fetch）"
    "或直接给出最终答案。"
)


def _deadline_fallback_answer(
    last_text: str,
    tool_calls_made: int,
    tool_names: set[str],
    *,
    reason: str = "模型未能继续给出有效回复",
) -> str:
    """Answer text used when the model call itself blows the wall-clock budget.

    The official Runner counts a non-zero exit as 执行失败 (worse than a weak answer:
    the whole question is void and no trace is scored).  Whatever evidence the run has
    already produced is therefore always submitted instead of raising.
    """
    text = (last_text or "").strip()
    if len(text) >= 12:
        return text
    tried = "、".join(sorted(tool_names)) or "无工具调用"
    return (
        f"未能在本题内完成核实（{reason}，已执行 {tool_calls_made} 轮工具调用：{tried}）。"
        "已获取的信息不足以给出确定答案，因此不作猜测。"
    )

_SEARCH_TOOL_NAMES = frozenset({"web_search", "mcp__web__search"})
_FETCH_TOOL_NAMES = frozenset(
    {"web_fetch", "mcp__web__fetch", "browser_fetch", "mcp__web__browser_fetch"}
)
# Read-only/non-conflicting calls can overlap within one model round; write_file and
# plugin/skill loaders stay sequential to preserve deterministic side effects.
_PARALLEL_SAFE_TOOL_NAMES = _SEARCH_TOOL_NAMES | _FETCH_TOOL_NAMES | frozenset(
    {"cipher_solve", "ocr_image"}
)

def _has_refined_search(tool_calls: list[dict[str, Any]]) -> bool:
    """True when the model is issuing a targeted/refined search (site:, domain, quotes).

    Such queries are deliberate source narrowing (e.g. "zhihu.com/question ..."); a blind
    search->fetch override on an older unrelated candidate would waste the turn.
    """
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        if str(fn.get("name") or "") not in _SEARCH_TOOL_NAMES:
            continue
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
        except Exception:
            args = {}
        query = str(args.get("query") or "")
        if re.search(
            r'(site:\S+|https?://|[\w-]+\.(?:com|cn|org|net|edu|gov)(?:/\S*)?|["“「][^"”」]{2,}["”」])',
            query,
            re.IGNORECASE,
        ):
            return True
    return False


_CIPHER_TASK_RE = re.compile(
    r"(古典密码|密文|凯撒密码|caesar|rot13|atbash|埃特巴什|仿射密码|affine|"
    r"维吉尼亚|vigen[eè]re?|栅栏密码|rail\s*fence|培根密码|bacon|普莱费尔|playfair|"
    r"波利比奥斯|polybius|列移位|columnar\s*transposition|希尔密码|hill\s*密码|hill\s*cipher|hill)",
    re.IGNORECASE,
)

_CIPHER_NO_TOOL_MSG = (
    "先不要心算或凭猜测作答。请直接调用 cipher_solve（传空对象即可，工具会自动读取当前题面并识别密码类型）；"
    "如果题目提到 Base64，先核对长度、字符集、填充与解码后是否可读。也可以用 python_exec 验证。"
)
_CIPHER_REFLECT_MSG = (
    "请停下来复核方向（不要重复同一调用）：① 密文是否真的符合 Base64——长度是 4 的倍数、仅 A-Za-z0-9+/=、"
    "填充正确、解码后是可读文本？不符合就不要再按 Base64 硬解；② 解码后的文本是否通顺英文？"
    "③ 若当前方向不对，换一种古典密码/编码（凯撒/仿射/维吉尼亚/栅栏/培根/普莱费尔/波利比奥斯/列移位/Hex/摩斯等），"
    "用可打印性和英文特征验证后再作答。"
)
_BASE64_TRAP_RE = re.compile(
    r"(Invalid base64|Incorrect padding|binascii\.Error|非 Base64 编码|UnicodeDecodeError)",
    re.IGNORECASE,
)


def _is_cipher_task(prompt: str) -> bool:
    return bool(_CIPHER_TASK_RE.search(prompt or ""))


def _compact_cipher_tool_call(tc: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Drop ciphertext/hint copied from the task prompt before storing tool calls in history.

    Some models ignore the "omit ciphertext" instruction and echo the full 2-3 KB question
    into arguments, which is sent back to the model on the next turn. The handler already
    defaults to ``ctx.task_prompt``, so equivalent prompt echoes can be safely removed.
    """
    fn = tc.get("function") or {}
    if str(fn.get("name", "")) != "cipher_solve":
        return tc
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        return tc
    if not isinstance(args, dict):
        return tc
    changed = False
    src = str(prompt or "").strip()
    if src:
        ct = str(args.get("ciphertext", "") or "").strip()
        if ct and (ct in src or src in ct):
            args.pop("ciphertext", None)
            changed = True
        hint = str(args.get("hint", "") or "").strip()
        if hint and (hint in src or src in hint):
            args.pop("hint", None)
            changed = True
    if not changed:
        return tc
    new_tc = dict(tc)
    new_fn = dict(fn)
    new_fn["arguments"] = json.dumps(args, ensure_ascii=False)
    new_tc["function"] = new_fn
    return new_tc


def _tool_schemas_for_prompt(tools: ToolRegistry, prompt: str) -> list[dict[str, Any]]:
    """Expose the full tool registry for every mix of questions.

    A benchmark always mixes families (retrieval, image, code, documents), so hiding
    tools based on a regex guessed from the prompt can leave a question without the
    tool it turns out to need (for example hiding load_skill before the model has had
    a chance to choose a skill).  Task-specific guidance belongs in skills, not in a
    prompt-predicted tool whitelist.
    """
    return tools.schemas()


_COMPLEX_TASK_RE = re.compile(
    r"(分别|各自|多场|多篇|多项|区间|截至|截止|从.{0,12}(?:年|月).{0,12}(?:到|至|-)|"
    r"统计|多少条|多少篇|多少项|共发布|列表|分页|通知|公告|档案|归档|"
    r"论文|pdf|附件|截图|图片|表格|折线图|曲线图|柱状图|坐标轴|图表|像素|epoch|"
    r"播放量最高|互动榜|最高赞|排行榜|密码|密文|解密|编码)",
    re.IGNORECASE,
)


def _is_complex_task(prompt: str) -> bool:
    """Classify tasks that legitimately need several pagination/source rounds."""
    text = prompt or ""
    return bool(required_slots(text) or _COMPLEX_TASK_RE.search(text))


def _answer_budget(config: AgentConfig) -> tuple[float, int]:
    """Time/round budget before forcing a tool-free final answer.

    Classify by generic task shape (multi-slot, pagination, files/images, comparisons)
    rather than benchmark-specific nouns: the evaluation mixes unseen families, so a
    keyword such as a particular puzzle's subject must never shorten the budget.
    Both values are env-overridable.
    """
    complex_task = _is_complex_task(config.prompt)
    # This is a tool-use safety budget, not a visible countdown. Keep it close to the
    # Runner's wall limit while reserving time for the final completion/flush.
    default_budget = 145.0 if complex_task else 135.0
    default_rounds = 10 if complex_task else 8
    raw_budget = os.environ.get("HB_TIME_BUDGET_S", "").strip()
    raw_rounds = os.environ.get("HB_MAX_TOOL_ROUNDS", "").strip()
    try:
        budget = float(raw_budget) if raw_budget else default_budget
    except ValueError:
        budget = default_budget
    try:
        rounds = int(raw_rounds) if raw_rounds else default_rounds
    except ValueError:
        rounds = default_rounds
    return max(5.0, budget), max(1, rounds)


def _ensure_headless_profile_patch(dsh_home: Path) -> None:
    """Configure dsh headless profile for Harness Bench compliance and web plugins."""
    import sys

    project_root = Path(__file__).resolve().parent.parent
    patch_path = dsh_home / "profiles" / "headless" / "cordis.patch.yml"
    patch_path.parent.mkdir(parents=True, exist_ok=True)

    mcp_env_lines: list[str] = [f"          PYTHONPATH: {json.dumps(str(project_root))}"]
    for key in sorted(build_proxy_env_subset()):
        mcp_env_lines.append(f"          {key}: !!js process.env[{json.dumps(key)}]")
    for key in _SEARCH_ENV_KEYS:
        if os.environ.get(key, "").strip():
            mcp_env_lines.append(f"          {key}: !!js process.env[{json.dumps(key)}]")
    env_lines = "\n".join(mcp_env_lines)
    py_exe = json.dumps(Path(sys.executable).resolve().as_posix())
    persona = json.dumps(_DSH_PERSONA_PREFIX, ensure_ascii=False)

    patch_yaml = (
        "# Managed by hb_agent for Harness Bench compliance + WebSearch Bench plugins.\n"
        "- id: web-search-deepseek\n"
        "  disabled: true\n"
        "- id: web-deepseek-api\n"
        "  disabled: true\n"
        "- id: llm-deepseek-account\n"
        "  disabled: true\n"
        "# Save tokens: the title provider fires an extra auxiliary LLM completion per task.\n"
        "- id: session-title-llm\n"
        "  disabled: true\n"
        "# Keep the tool surface minimal (search / fetch / write) like the reference agent:\n"
        "# no shell, no filesystem exploration, no skills/subagent/todo catalogs in the prompt.\n"
        "- id: tool-web\n"
        "  disabled: true\n"
        "# Drop list_mcp_resources / list_mcp_resource_templates from the tool surface.\n"
        "- id: mcp-resources\n"
        "  disabled: true\n"
        "- id: tool-bash\n"
        "  disabled: true\n"
        "- id: tool-pwsh\n"
        "  disabled: true\n"
        "- id: tool-jobs\n"
        "  disabled: true\n"
        "- id: tool-fs-search\n"
        "  disabled: true\n"
        "- id: tool-fs\n"
        "  config:\n"
        "    read: false\n"
        "    readImage: false\n"
        "    edit: false\n"
        "    applyPatch: false\n"
        "    write: true\n"
        "- id: tool-skill\n"
        "  disabled: true\n"
        "- id: skill-filesystem\n"
        "  disabled: true\n"
        "- id: upstream-skills\n"
        "  disabled: true\n"
        "- id: tool-todo\n"
        "  disabled: true\n"
        "- id: tool-goal\n"
        "  disabled: true\n"
        "- id: plan-mode\n"
        "  disabled: true\n"
        "- id: subagent\n"
        "  disabled: true\n"
        "- id: subagent-spawn-in-process\n"
        "  disabled: true\n"
        "- id: subagent-fork-in-process\n"
        "  disabled: true\n"
        "- id: workflow-ptc\n"
        "  disabled: true\n"
        "- id: tool-workflow\n"
        "  disabled: true\n"
        "- id: agent-team\n"
        "  disabled: true\n"
        "- id: tool-agent-team\n"
        "  disabled: true\n"
        "- id: tool-subagent\n"
        "  disabled: true\n"
        "- id: tool-subagent-control\n"
        "  disabled: true\n"
        "- id: tool-subagent-fork\n"
        "  disabled: true\n"
        "- id: repeat-tool-reminder\n"
        "  config:\n"
        "    thresholds:\n"
        "      - 2\n"
        "      - 4\n"
        "      - 6\n"
        "    exclude:\n"
        "      - todo_write\n"
        "- id: system-prompt\n"
        "  config:\n"
        f"    personaPrefix: {persona}\n"
        "- insert:\n"
        "    - id: mcp-web\n"
        "      name: '@deepseek-ai/dsh-mcp-client'\n"
        "      config:\n"
        "        serverName: web\n"
        "        transport: stdio\n"
        f"        command: {py_exe}\n"
        "        args:\n"
        "          - '-m'\n"
        "          - 'hb_agent.mcp_web_server'\n"
        "        toolCallTimeoutMs: 60000\n"
        "        startupTimeoutMs: 15000\n"
        "        failOnStartupError: false\n"
        "        env:\n"
        f"{env_lines}\n"
    )
    if not patch_path.is_file() or patch_path.read_text(encoding="utf-8") != patch_yaml:
        patch_path.write_text(patch_yaml, encoding="utf-8")


_DSH_FAILURE_REASONS = frozenset({"error", "aborted", "blocked", "interrupted", "forked"})


def _dsh_error_message(evt: dict[str, Any]) -> str:
    """Extract a concise failure reason from one dsh JSON event, or return ''."""
    if evt.get("type") == "error":
        message = evt.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
        err = evt.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str) and err["message"].strip():
            return err["message"].strip()
        return "dsh reported an error event"
    reason = evt.get("reason")
    if isinstance(reason, dict) and str(reason.get("kind", "")) in _DSH_FAILURE_REASONS:
        err = reason.get("error") or reason.get("failure")
        if isinstance(err, dict):
            message = err.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
        message = reason.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
        return f"dsh turn ended with reason: {reason.get('kind')}"
    return ""


_SCAN_SKIP_DIRS = frozenset(
    {
        ".tools",
        ".venv",
        ".git",
        "node_modules",
        "deepseek-harness",
        ".hb_traces",
        ".hb_dsh_home",
        ".hb_attachments",
        ".workbuddy",
    }
)


def _iter_workspace_files(cwd: Path) -> list[Path]:
    """List task-workspace files without walking huge tool/runtime dependency trees."""
    results: list[Path] = []
    for root, dirs, files in os.walk(cwd):
        dirs[:] = sorted(d for d in dirs if d not in _SCAN_SKIP_DIRS and not d.startswith(".hb_"))
        for name in sorted(files):
            results.append(Path(root) / name)
    return results


def _snapshot_workspace_files(cwd: Path) -> dict[Path, tuple[int, int]]:
    snap: dict[Path, tuple[int, int]] = {}
    for path in _iter_workspace_files(cwd):
        try:
            st = path.stat()
        except OSError:
            continue
        snap[path.resolve()] = (st.st_mtime_ns, st.st_size)
    return snap


def _run_with_dsh_backend(config: AgentConfig, dsh_bin: str, trace: TraceWriter) -> AgentRunResult:
    """Run the official `deepseek-harness` headless CLI through our local non-streaming bridge."""
    before_files = _snapshot_workspace_files(config.cwd)
    dsh_home = (config.cwd / ".hb_dsh_home").resolve()
    # The MCP fetch server runs as a child process and needs the original task
    # prompt to enable task-aware pagination/PDF handling without a prompt file.
    os.environ["HB_TASK_PROMPT"] = config.prompt
    _ensure_headless_profile_patch(dsh_home)

    with LocalNonStreamingBridge(
        upstream_base_url=config.base_url,
        api_key=config.api_key,
        default_model=config.model,
        force_model=bool(os.environ.get("DSH_MODEL", "").strip()),
        trace=trace,
        timeout_s=config.request_timeout_s,
        max_retries=config.max_retries,
    ) as bridge:
        child_env = dict(os.environ)
        child_env.update(build_proxy_env_subset())
        node_dir = _find_portable_node_dir()
        if node_dir is not None:
            child_env["PATH"] = f"{node_dir}{os.pathsep}{child_env.get('PATH', '')}"
        # Point dsh at our loopback non-streaming bridge; dsh bypasses proxy for 127.0.0.1.
        child_env["DEEPSEEK_BASE_URL"] = bridge.base_url
        child_env["DEEPSEEK_API_KEY"] = "bridge-local-token"
        child_env["DSH_HOME"] = str(dsh_home)
        child_env["DSH_TELEMETRY_DISABLED"] = "1"
        child_env["DSH_TELEMETRY_MODE"] = "DISABLED"

        # Pass prompt via stdin (`-`) so spaces, quotes, newlines, and `%` are preserved verbatim.
        cmd = [
            dsh_bin,
            "--profile",
            "headless",
            "--permission-mode",
            "workspace-write",
            "--approval-policy",
            "never",
            "--json",
            "-",
        ]
        dsh_timeout_raw = os.environ.get("HB_DSH_PROCESS_TIMEOUT_S", "").strip()
        dsh_timeout = float(dsh_timeout_raw) if dsh_timeout_raw else None
        proc = subprocess.run(
            cmd,
            cwd=str(config.cwd),
            env=child_env,
            input=config.prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=dsh_timeout,
        )

    final_answer = ""
    dsh_error = ""
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        error_msg = _dsh_error_message(evt)
        if error_msg and not dsh_error:
            dsh_error = error_msg
        if evt.get("type") in ("final", "result"):
            reason = evt.get("reason")
            failed_reason = (
                isinstance(reason, dict)
                and str(reason.get("kind", "")) in _DSH_FAILURE_REASONS
            )
            if not failed_reason and isinstance(evt.get("text"), str) and evt["text"].strip():
                final_answer = evt["text"].strip()

    if dsh_error:
        raise RuntimeError(f"dsh backend failed: {dsh_error}")
    if not final_answer:
        detail = (proc.stderr or proc.stdout or "").strip()[:600]
        if proc.returncode != 0:
            raise RuntimeError(f"dsh backend exited with code {proc.returncode}: {detail}")
        raise RuntimeError(f"dsh backend produced no final answer event: {detail}")

    outputs: list[dict[str, str]] = []
    root_resolved = config.cwd.resolve()
    for p in _iter_workspace_files(config.cwd):
        try:
            st = p.stat()
        except OSError:
            continue
        resolved = p.resolve()
        prev = before_files.get(resolved)
        if prev is not None and prev == (st.st_mtime_ns, st.st_size):
            continue
        rel = resolved.relative_to(root_resolved).as_posix()
        outputs.append({"path": rel, "content": f"Generated file {rel}"})
    outputs.sort(key=lambda item: item["path"])

    return AgentRunResult(answer=final_answer, outputs=outputs, trace_path=trace.path)


def _user_message_with_images(prompt: str, cache: dict[str, str | None]) -> dict[str, Any]:
    """Build the first user message, inlining Markdown images as vision parts."""
    if os.environ.get("HB_INLINE_IMAGES", "").strip().lower() in ("0", "false", "off", "no"):
        return {"role": "user", "content": prompt}
    urls = extract_image_urls(prompt)
    if not urls:
        return {"role": "user", "content": prompt}
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    failures: list[str] = []
    for url in urls:
        if url not in cache:
            try:
                cache[url] = fetch_image_data_url(url)
            except Exception as exc:
                cache[url] = None
                failures.append(f"{url} -> {type(exc).__name__}: {str(exc)[:200]}")
        data_url = cache[url]
        if data_url:
            parts.append({"type": "image_url", "image_url": {"url": data_url}})
    if failures:
        note = "以下图片附件下载失败（仅作为上下文告知，不改变任务）：\n" + "\n".join(failures)
        parts.append({"type": "text", "text": note})
    if len(parts) == 1:
        return {"role": "user", "content": prompt}
    return {"role": "user", "content": parts}


def _soft_remind_after_s() -> float:
    """Elapsed seconds before injecting a one-time soft nudge to the model.

    This is context only: it never interrupts an in-flight request or forces a stop.
    """
    raw = os.environ.get("HB_SOFT_REMIND_S", "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return 100.0


def _run_builtin_agent(
    config: AgentConfig,
    trace: TraceWriter,
    registry: ToolRegistry | None = None,
) -> AgentRunResult:
    """LLM-driven loop: the model decides everything; exceptions become context.

    There is no whole-task timer, round cap, forced final answer, or tool-call
    rewriting.  Every emitted tool_call is executed to completion and receives
    exactly one matching tool message.  Tool exceptions are returned as ordinary
    tool-result text (context for the LLM), never as a programmatic stop.
    """
    attachments = extract_attachments(config.prompt)
    tool_ctx = ToolContext(cwd=config.cwd, attachments=attachments, task_prompt=config.prompt)
    has_files = any(a.kind == "file" for a in attachments)
    tools = registry or build_default_registry(has_attachments=has_files)
    tool_schemas = _tool_schemas_for_prompt(tools, config.prompt)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt()},
        _user_message_with_images(config.prompt, {}),
    ]
    trace.write(turn=1, role="user", content=redact_prompt_for_trace(config.prompt))

    turn_no = 1
    step = 0
    tool_rounds = 0
    used_tool_names: set[str] = set()
    last_assistant_text = ""
    empty_replies = 0
    try:
        completion_cap = max(1024, int(os.environ.get("HB_MAX_COMPLETION_TOKENS", "8192")))
    except ValueError:
        completion_cap = 8192
    final_answer = ""
    loop_started = time.monotonic()
    soft_remind_after = _soft_remind_after_s()
    soft_reminded = False
    early_reminded = False
    consistency_nudged = False
    table_nudged = False

    while True:
        # One-time midpoint checkpoint: earlier than the 110s convergence reminder so
        # the model can still change strategy when it is stuck in search-only loops.
        if not early_reminded and not soft_reminded:
            elapsed = time.monotonic() - loop_started
            if 65 <= elapsed < soft_remind_after:
                early_reminded = True
                early_note = (
                    "【中途检查（仅上下文提醒，不强制停止）】已用时约 %d 秒。"
                    "请快速检查当前卡点：若连续多次只搜索未抓页，立即打开最相关 URL 或换候选；"
                    "若图片题还没看到目标图/未做 OCR，先下载并裁剪 OCR；"
                    "若表格出现大量 N/A/空单元格，先换官方数据源或 API 再补齐；"
                    "若证据已足够，可直接收尾。下一步仍由你决定。"
                ) % round(elapsed)
                messages.append({"role": "user", "content": early_note})
                trace.write(turn=turn_no, role="context", content=early_note,
                            source="midpoint-check-reminder")
        # One-time soft time reminder. It is only appended as conversational context
        # between turns; no in-flight request is interrupted and the model remains
        # free to call more tools or finish.
        if not soft_reminded:
            elapsed = time.monotonic() - loop_started
            if elapsed >= soft_remind_after:
                soft_reminded = True
                reminder = (
                    "【时间提醒】本题已用时约 %d 秒（外部 Runner 每题限时约 180 秒，预计只剩约 %d 秒）。"
                    "这只是上下文提醒，不是强制停止，下一步仍由你决定；但请现在起不要再调用联网/重型工具"
                    "（包括 web_search、web_fetch、browser_fetch、python_exec、ocr_image），"
                    "如答案含长表格且尚未校验，可先调用一次本地 table_check，"
                    "然后立即用已有证据直接输出题目要求的最终答案；"
                    "提交前核对：开头/最终结论的数字必须与正文计算一致，有矛盾以证据和计算为准统一改写；"
                    "查不到的部分如实说明不确定，不要继续重试同一站点或重新搜索。"
                ) % (round(elapsed), max(0, round(180 - elapsed)))
                messages.append({"role": "user", "content": reminder})
                trace.write(turn=turn_no, role="context", content=reminder,
                            source="soft-time-reminder")

        step += 1
        payload: dict[str, Any] = {
            "model": config.model,
            "messages": messages,
            "stream": False,
            "max_tokens": completion_cap,
        }
        if tool_schemas:
            payload["tools"] = tool_schemas

        try:
            resp = call_chat_completions(
                base_url=config.base_url,
                api_key=config.api_key,
                payload=payload,
                timeout_s=config.request_timeout_s,
                max_retries=config.max_retries,
            )
        except Exception as exc:
            # The LLM endpoint itself failed after its retries; report honestly instead
            # of fabricating an answer or hanging forever on a dead socket.
            safe = scrub_secrets(f"{type(exc).__name__}: {exc}", config.api_key)[:400]
            trace.write(turn=turn_no, role="context",
                        content=f"模型调用异常：{safe}", source="llm-request-error")
            break

        choices = resp.get("choices") or []
        if not choices:
            trace.write(turn=turn_no, role="context",
                        content="模型返回中没有 choices，暂停并等待下一次调用。",
                        source="llm-empty-response")
            break
        choice = choices[0] if isinstance(choices[0], dict) else {}
        assistant_msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = str(assistant_msg.get("content") or "")
        tool_calls = assistant_msg.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            tool_calls = []
        assistant_time = now_ms()
        trace.write(turn=turn_no, role="assistant", content=content, time_ms=assistant_time)
        if content.strip():
            last_assistant_text = content.strip()

        if not tool_calls:
            if not content.strip():
                finish_reason = str(choice.get("finish_reason") or "").lower()
                if finish_reason == "length":
                    old_cap = completion_cap
                    completion_cap = min(16384, max(old_cap + 1024, old_cap * 2))
                    trace.write(
                        turn=turn_no,
                        role="context",
                        content=f"模型因 max_tokens={old_cap} 截断且正文为空，已提高到 {completion_cap} 重试。",
                        source="finish-length-retry",
                    )
                    continue
                empty_replies += 1
                trace.write(
                    turn=turn_no,
                    role="context",
                    content=f"模型返回空回复（第 {empty_replies} 次），以用户消息形式告知其继续决定。",
                    source="empty-reply-retry",
                )
                if empty_replies >= 3:
                    break
                context_msg = (
                    "上一条模型回复为空（没有正文也没有工具调用）。"
                    "请基于已有上下文继续：可以调用工具，或直接给出最终答案。"
                )
                messages.append({"role": "user", "content": context_msg})
                continue
            mismatch = None if consistency_nudged else _detect_final_numeric_mismatch(content)
            near_deadline = bool(
                tool_ctx.deadline_monotonic
                and (tool_ctx.deadline_monotonic - time.monotonic()) < 12.0
            )
            if mismatch and not near_deadline:
                consistency_nudged = True
                answer_excerpt, conclusion_excerpt = mismatch
                note = (
                    "【最终答案一致性提醒】检测到你准备提交的答案前后矛盾："
                    f"开头答案片段「{answer_excerpt}」与正文差值结论「{conclusion_excerpt}」数字不一致。"
                    "请核对证据与计算，统一开头答案、正文和最终结论为同一个结果后再输出；"
                    "如果正文数字算错就改正正文，如果开头写错就改开头，不要保留两套答案。"
                )
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": note})
                trace.write(turn=turn_no, role="context", content=note,
                            source="final-consistency-nudge")
                continue
            table_issue = None if table_nudged else _detect_final_table_issue(content)
            if table_issue and not near_deadline:
                table_nudged = True
                note = (
                    "【表格完整性提醒】检测到准备提交的 Markdown 表格存在明显缺口："
                    f"{table_issue}。不要提交残表：请优先补齐缺失单元格/行（换官方数据源或分页/API），"
                    "若题面允许“找不到用 -”则对确实查不到的单元格按题目要求填写；"
                    "补齐后可调用一次本地 table_check 复核，再输出最终答案。"
                )
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": note})
                trace.write(turn=turn_no, role="context", content=note,
                            source="final-table-nudge")
                continue
            final_answer = content.strip()
            break

        # Stable tool-call ids: duplicate/missing ids are repaired before execution so
        # every call can be paired with exactly one tool message in the transcript.
        seen_ids: set[str] = set()
        clean_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            tname = str(fn.get("name") or tc.get("name") or "")
            targs = fn.get("arguments", tc.get("arguments", "{}"))
            if isinstance(targs, dict):
                targs = json.dumps(targs, ensure_ascii=False)
            cid = str(tc.get("id") or f"call_{step}_{idx}")
            if cid in seen_ids:
                cid = f"{cid}_{idx}"
            seen_ids.add(cid)
            clean_calls.append({
                "id": cid,
                "type": "function",
                "function": {"name": tname, "arguments": targs if isinstance(targs, str) else str(targs)},
            })
        tool_calls = clean_calls
        messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        tool_rounds += 1
        trace.write(
            turn=turn_no,
            role="context",
            content=json.dumps(
                [{"name": tc["function"]["name"],
                  "arguments": parse_arguments_object(tc["function"].get("arguments", "{}"))}
                 for tc in tool_calls],
                ensure_ascii=False,
            ),
            source="tool-call-start",
        )

        # Independent read-only calls in one response run concurrently, but we wait
        # for every one to finish (no timer, no abandoned request).  Results are
        # appended in the model's original tool_call order.
        results: dict[str, str] = {}
        jobs: list[tuple[str, str, Any]] = []
        if len(tool_calls) > 1:
            for tc in tool_calls:
                fn = tc["function"]
                tname = str(fn.get("name", ""))
                if tname in _PARALLEL_SAFE_TOOL_NAMES:
                    jobs.append((str(tc["id"]), tname, fn.get("arguments", "{}")))
        if len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(12, len(jobs))) as pool:
                future_map = {
                    pool.submit(tools.execute, tname, targs, tool_ctx): cid
                    for cid, tname, targs in jobs
                }
                for fut, cid in future_map.items():
                    try:
                        results[cid] = fut.result()
                    except BaseException as exc:  # never leave a tool_call unanswered
                        results[cid] = f"ERROR: Tool failed: {type(exc).__name__}: {exc}"

        for tc in tool_calls:
            fn = tc.get("function") or {}
            tname = str(fn.get("name", ""))
            targs = fn.get("arguments", "{}")
            cid = str(tc.get("id", f"call_{step}_{tname}"))
            used_tool_names.add(tname)
            result_text = results.get(cid)
            if result_text is None:
                result_text = tools.execute(tname, targs, tool_ctx)
            messages.append({"role": "tool", "tool_call_id": cid, "content": result_text})
            trace.write(
                turn=turn_no,
                role="tool",
                name=tname,
                arguments=parse_arguments_object(targs),
                result=result_text,
                time_ms=assistant_time,
                end_time=now_ms(),
            )

    if not final_answer:
        fb_reason = (
            "模型连续返回空回复（既无文字也无工具调用）"
            if empty_replies and not tool_rounds
            else "模型调用异常中止"
        )
        final_answer = _deadline_fallback_answer(
            last_assistant_text, tool_rounds, used_tool_names, reason=fb_reason
        )

    return AgentRunResult(
        answer=final_answer,
        outputs=list(tool_ctx.recorded_outputs),
        trace_path=trace.path,
    )


def _url_dedupe_key(url: str) -> str:
    """Normalize a URL for "already tried" comparisons (www., trailing slash, fragment)."""
    raw = (url or "").strip()
    try:
        parsed = urllib.parse.urlparse(raw)
    except ValueError:
        return raw.lower()
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/") or "/"
    return f"{host}{path}"


def _result_looks_blocked(result_text: str) -> bool:
    """True when a fetch result means the URL refused/walled us (not a real page)."""
    low = (result_text or "").lower()
    if "http 403" in low or "http 429" in low or "http 401" in low:
        return True
    return any(
        marker in low
        for marker in (
            "warning: page returned very little text",
            "error: tool 'web_fetch' failed",
            "error: tool 'browser_fetch' failed",
            "login wall",
            "登录墙",
            "the read operation timed out",
            "timed out after",
            "fetch budget exhausted",
        )
    )


_ANSWER_NUM_RE = re.compile(
    r"(?:最终答案|答案|answer)\s*[:：=]?\s*[*_`\s]*([-−]?\d+(?:\.\d+)?)", re.IGNORECASE
)
_DIFF_CLAUSE_RE = re.compile(
    r"(?:差值|相差|difference)\s*(?:为|是|[:：=]|＝)?[^\n。；;]{0,90}", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"(?<![\w.])[-−]?\d+(?:\.\d+)?")


def _normalize_number(raw: str) -> float | None:
    try:
        return float(str(raw).replace("−", "-").replace("–", "-").strip())
    except (TypeError, ValueError):
        return None


def _detect_final_numeric_mismatch(text: str) -> tuple[str, str] | None:
    """Detect an explicit answer line that contradicts a later 'difference' clause.

    Returns ``(answer_excerpt, conclusion_excerpt)`` when the two numbers disagree;
    the caller only asks the model to reconcile them (never rewrites the answer).
    """
    s = unicodedata.normalize("NFKC", str(text or ""))
    m = _ANSWER_NUM_RE.search(s)
    if not m:
        return None
    answer_num = _normalize_number(m.group(1))
    if answer_num is None:
        return None
    for clause in _DIFF_CLAUSE_RE.finditer(s):
        nums = _NUMBER_RE.findall(clause.group(0))
        if not nums:
            continue
        conclusion_num = _normalize_number(nums[-1])
        if conclusion_num is None:
            continue
        if abs(conclusion_num - answer_num) > 1e-9:
            return m.group(0).strip()[:80], clause.group(0).strip()[:120]
    return None


def _detect_final_table_issue(text: str) -> str | None:
    """Flag obviously incomplete Markdown tables in a final draft.

    Only high-signal structural issues trigger a non-binding nudge: broken column
    counts, empty cells, or a high placeholder ratio (>=25%).  Legitimate repeated
    first-column labels (e.g. state repeated across months) are not flagged.
    """
    tables = parse_markdown_tables(text)
    if not tables:
        return None
    main = max(tables, key=lambda t: len(t["rows"]))
    rows = main.get("rows") or []
    if not rows:
        return None
    res = check_table_text({"text": text, "allow_na": False})
    issues: list[str] = []
    for issue in res.get("issues") or []:
        if issue.startswith("inconsistent_columns") or issue.startswith("row_column_mismatch"):
            issues.append(issue)
        elif issue.startswith("empty_cells"):
            issues.append(issue)
    total_cells = sum(len(r) for r in rows)
    placeholders = int(res.get("placeholder_cells") or 0)
    if total_cells and placeholders / total_cells >= 0.25:
        issues.append(
            f"placeholders_too_many: {placeholders}/{total_cells} 个单元格为 N/A、- 或空占位（≥25%）"
        )
    return "；".join(issues[:3]) if issues else None


def _looks_like_auth_failure(message: str) -> bool:
    """True for credential/gateway-config errors: those must not be papered over.

    A rejected API key is not a slow model — pretending to answer would hide a real
    setup problem, so the process still exits non-zero with no `<hb_result>`.
    """
    low = (message or "").lower()
    if "http 401" in low or "http 403" in low or " 401:" in low or " 403:" in low:
        return True
    return any(
        marker in low
        for marker in (
            "unauthorized", "invalid api key", "invalid_api_key", "authentication",
            "permission denied", "accountoverdue", "insufficient balance",
            "modelnotopen", "not found: model",
        )
    )


def run_agent(config: AgentConfig, registry: ToolRegistry | None = None) -> AgentRunResult:
    """Execute one benchmark question and return the sanitized `<hb_result>` payload."""
    started = time.monotonic()
    trace_path = _make_trace_path(config)
    result: AgentRunResult | None = None
    with _prevent_system_sleep(), TraceWriter(trace_path, secret=config.api_key) as trace:
        use_dsh = config.backend == "dsh"
        dsh_bin = _find_dsh_binary() if config.backend in ("auto", "dsh") else None
        if config.backend == "auto" and dsh_bin:
            use_dsh = True

        try:
            if config.backend == "dsh" and not dsh_bin:
                raise RuntimeError(
                    "HB_BACKEND=dsh was requested, but no `dsh` binary was found (set HB_DSH_BIN)."
                )
            if use_dsh and dsh_bin:
                result = _run_with_dsh_backend(config, dsh_bin, trace)
            else:
                result = _run_builtin_agent(config, trace, registry=registry)
        except Exception as exc:
            # A hard failure (deadline, network, backend crash) must still produce a
            # well-formed answer + trace.  The Runner treats a non-zero exit as
            # 执行失败 and throws the whole question away, which is strictly worse than
            # submitting an honest "could not verify" answer.
            safe = scrub_secrets(f"{type(exc).__name__}: {exc}", config.api_key)[:400]
            if _looks_like_auth_failure(safe):
                # Credentials/config problems must stay loud: exiting non-zero without a
                # payload is the honest signal (never present a fake answer for a key
                # that was rejected).
                raise
            try:
                trace.write(turn=1, role="context",
                            content=f"agent 异常兜底：{safe}", source="agent-error-fallback")
            except Exception:
                pass
            if config.debug:
                sys.stderr.write(f"[ERROR] {safe}\n")
            result = AgentRunResult(
                answer=(
                    "本题执行异常终止（" + type(exc).__name__ + "），未能取得可核实的内容，"
                    "因此不作猜测。"
                ),
                outputs=[],
                trace_path=trace_path,
            )

    # Local-only JSON sidecar. The official stdout payload remains unchanged:
    # it still points to the strict JSONL trace accepted by the runner.
    export_trace_json(
        trace_path,
        question=config.prompt,
        answer=result.answer if result else "",
        elapsed_s=time.monotonic() - started,
    )
    assert result is not None
    return result
