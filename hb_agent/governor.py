"""Response-level search/fetch governor for the dsh bridge.

The official dsh process owns its tool loop, so prompt-only guidance is not
always enough for weak models.  This module is deliberately pure: it inspects
the outgoing message history and the model response, and may replace an
unsupported final answer / repeated search response with one concrete tool
call.  The bridge records the intervention as a trace context event.

It does not contain benchmark answers or question-specific facts.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse


SEARCH_TOOL_NAMES = frozenset({"web_search", "search", "mcp__web__search"})
FETCH_TOOL_NAMES = frozenset({"web_fetch", "fetch", "mcp__web__fetch"})
BROWSER_TOOL_NAMES = frozenset({"browser_fetch", "mcp__web__browser_fetch"})
ALL_FETCH_NAMES = FETCH_TOOL_NAMES | BROWSER_TOOL_NAMES

WEB_INTENT_RE = re.compile(
    r"(官网|网站|网页|页面|博客|频道|主页|知乎|微博|抖音|小红书|b站|youtube|"
    r"统计|多少条|共发布|多少篇|查明|查出|检索|搜索|论文|期刊|榜单|通知|"
    r"博主|大\s*v|编号|发布日期|举行日期|所在地|年龄|昵称|粉丝|互动榜|"
    r"source\s*字段|pdf|公告)",
    re.IGNORECASE,
)
EXTERNAL_HINT_RE = re.compile(
    r"(官网|网站|网页|页面|博客|频道|主页|知乎|微博|抖音|小红书|b站|youtube|"
    r"https?://|www\.|联网|上网|检索|搜索|查阅|论文|期刊|公告|通知|博主|粉丝|"
    r"榜单|排行|来源|出处|发布|新闻)",
    re.IGNORECASE,
)
# A question that explicitly supplies its own input text/data and mentions no
# external source is a local computation task, even if it contains "统计"/"正则".
LOCAL_DATA_RE = re.compile(
    r"(对字符串|给定材料|给定分数|给定数组|下面这(?:段|些|个)?|"
    r"如下(?:字符串|材料|数据|列表|文本)|样例|示例|"
    r"密文\s*[：:]|编码\s*[：:]|字符串\s*[\"“']|数组\s*[\[(]|分数\s*[\[(]|材料\s*[：:])"
)


def is_self_contained_local_task(question: str) -> bool:
    """True when the prompt carries its own input and names no external source."""
    q = question or ""
    return bool(LOCAL_DATA_RE.search(q)) and not bool(EXTERNAL_HINT_RE.search(q))


URL_RE = re.compile(r"https?://[^\s)\]>'\"]+")
RESULT_URL_RE = re.compile(r"URL:\s*(https?://[^\s)\]]+)")
INJECTED_PREFIXES = (
    "请基于以上已获得的信息",
    "你已经连续搜索",
    "你尚未抓取",
    "这是统计条数任务",
    "reminder:",
)


def message_text(content: Any) -> str:
    """Extract text from OpenAI string/list message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif block.get("type") == "tool_result":
                    parts.append(message_text(block.get("content", "")))
        return "\n".join(parts)
    return "" if content is None else str(content)


def _tool_name(tc: dict[str, Any]) -> str:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    return str(fn.get("name") or tc.get("name") or "")


def _tool_args(tc: dict[str, Any]) -> dict[str, Any]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    raw = fn.get("arguments", tc.get("arguments", {}))
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _is_blocked_result(text: str) -> bool:
    head = text[:2200]
    if (
        "WARNING:" in head
        or "Playwright fetch failed" in head
        or "Jina reader failed" in head
        or "TIMED OUT after" in head
        or "SKIPPED: 域名" in head
        or "SKIPPED: 时间预算不足" in head
        or head.lstrip().startswith("ERROR: Tool")
    ):
        return True
    statuses = [int(x) for x in re.findall(r"HTTP:\s*(\d{3})", head)]
    return any(s in {401, 403, 404, 408, 410, 429, 500, 502, 503, 504} for s in statuses)


def _is_usable_fetch(text: str) -> bool:
    return bool(text) and not _is_blocked_result(text) and len(text.strip()) >= 180


def _first_result_url(result: str) -> str:
    m = re.search(r"URL:\s*(https?://[^\s)\]]+)", result or "")
    return m.group(1).rstrip(".,;)") if m else ""


def _question_from_messages(messages: list[dict[str, Any]]) -> str:
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        text = message_text(msg.get("content", ""))
        compact = re.sub(r"\s+", " ", text).strip()
        if compact and not compact.lower().startswith(INJECTED_PREFIXES):
            return text
    return ""


@dataclass
class HistoryAnalysis:
    question: str = ""
    search_count: int = 0
    fetch_count: int = 0
    usable_fetch_count: int = 0
    blocked_fetch_count: int = 0
    last_search_url: str = ""
    last_fetch_url: str = ""
    candidate_urls: list[str] = field(default_factory=list)
    attempted_urls: list[str] = field(default_factory=list)
    usable_urls: list[str] = field(default_factory=list)
    blocked_urls: list[str] = field(default_factory=list)
    timed_out_urls: list[str] = field(default_factory=list)
    truncated_urls: set[str] = field(default_factory=set)
    fetch_max_chars: dict[str, int] = field(default_factory=dict)
    browser_fetch_count: int = 0
    has_web_intent: bool = False
    search_evidence: str = ""
    fetch_evidence: str = ""

    def append_evidence(self, field_name: str, text: str, limit: int = 16000) -> None:
        text = (text or "").strip()
        if not text:
            return
        current = getattr(self, field_name, "")
        combined = (current + "\n" + text).strip() if current else text
        if len(combined) > limit:
            combined = combined[-limit:]
        setattr(self, field_name, combined)

    def remember_candidate(self, url: str) -> None:
        url = (url or "").rstrip(".,;)")
        if url.startswith(("http://", "https://")) and url not in self.candidate_urls:
            self.candidate_urls.append(url)

    def remember_attempt(self, url: str) -> None:
        url = (url or "").rstrip(".,;)")
        if url.startswith(("http://", "https://")) and url not in self.attempted_urls:
            self.attempted_urls.append(url)

    def as_dict(self) -> dict[str, Any]:
        return {
            "search_count": self.search_count,
            "fetch_count": self.fetch_count,
            "usable_fetch_count": self.usable_fetch_count,
            "blocked_fetch_count": self.blocked_fetch_count,
            "browser_fetch_count": self.browser_fetch_count,
            "last_search_url": self.last_search_url,
            "last_fetch_url": self.last_fetch_url,
            "candidate_url_count": len(self.candidate_urls),
            "has_web_intent": self.has_web_intent,
        }


def analyze_messages(messages: list[dict[str, Any]]) -> HistoryAnalysis:
    """Reconstruct tool names, URLs and fetch quality from an OpenAI message list."""
    analysis = HistoryAnalysis()
    analysis.question = _question_from_messages(messages)
    analysis.has_web_intent = (
        bool(WEB_INTENT_RE.search(analysis.question))
        and not is_self_contained_local_task(analysis.question)
    )

    calls_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                calls_by_id[str(tc.get("id", ""))] = (_tool_name(tc), _tool_args(tc))

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                name = _tool_name(tc)
                args = _tool_args(tc)
                if name in SEARCH_TOOL_NAMES:
                    analysis.search_count += 1
                elif name in ALL_FETCH_NAMES:
                    analysis.fetch_count += 1
                    if name in BROWSER_TOOL_NAMES:
                        analysis.browser_fetch_count += 1
                    url = str(args.get("url", "")).strip()
                    if url:
                        analysis.last_fetch_url = url
                        analysis.remember_attempt(url)
                        try:
                            mc = int(args.get("max_chars") or 0)
                        except (TypeError, ValueError):
                            mc = 0
                        if mc > 0:
                            key = _url_key(url)
                            analysis.fetch_max_chars[key] = max(
                                mc, analysis.fetch_max_chars.get(key, 0)
                            )
        elif role == "tool":
            call_id = str(msg.get("tool_call_id", ""))
            name, args = calls_by_id.get(call_id, ("", {}))
            result = message_text(msg.get("content", ""))
            url = str(args.get("url", "")).strip() or _first_result_url(result)
            if name in SEARCH_TOOL_NAMES:
                analysis.append_evidence("search_evidence", result[:6000])
                found_urls = RESULT_URL_RE.findall(result)
                if not found_urls:
                    found_urls = URL_RE.findall(result)
                for found in found_urls[:10]:
                    found = found.rstrip(".,;)")
                    analysis.remember_candidate(found)
                if found_urls:
                    analysis.last_search_url = found_urls[0].rstrip(".,;)")
            elif name in ALL_FETCH_NAMES:
                analysis.append_evidence("fetch_evidence", result[:8000])
                if name in BROWSER_TOOL_NAMES:
                    analysis.browser_fetch_count += 1
                if url:
                    analysis.last_fetch_url = url
                    analysis.remember_attempt(url)
                    analysis.remember_candidate(url)
                    if "TIMED OUT after" in result[:600] or "SKIPPED: 域名" in result[:600]:
                        if url not in analysis.timed_out_urls:
                            analysis.timed_out_urls.append(url)
                    if "[truncated" in result.lower() or "truncated" in result[:300].lower():
                        analysis.truncated_urls.add(_url_key(url))
                if _is_blocked_result(result):
                    analysis.blocked_fetch_count += 1
                    if url and url not in analysis.blocked_urls:
                        analysis.blocked_urls.append(url)
                elif _is_usable_fetch(result):
                    analysis.usable_fetch_count += 1
                    if url:
                        analysis.remember_candidate(url)
                        if url not in analysis.usable_urls:
                            analysis.usable_urls.append(url)
                        analysis.last_search_url = url

    if not analysis.last_search_url:
        m = URL_RE.search(analysis.question)
        if m:
            analysis.last_search_url = m.group(0).rstrip(".,;)")
    if analysis.last_search_url:
        analysis.remember_candidate(analysis.last_search_url)
    return analysis


def _available_tool(tool_names: set[str], candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in tool_names:
            return name
    return ""


def make_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Create an OpenAI-style assistant tool_call response."""
    return {
        "id": f"call_hb_governor_{uuid.uuid4().hex[:10]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def browser_args(url: str) -> dict[str, Any]:
    """Browser fallback arguments.

    `ocr=True` makes the rendered page also produce a screenshot transcript: ranking
    boards and notice bodies are frequently published as images, and the DOM text of
    a login wall / JS shell is empty while the pixels still carry the answer.
    """
    return {"url": url, "ocr": True}


def _search_query(question: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", question)
    text = re.sub(r"\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:120]


def _domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except ValueError:
        return ""


def _url_key(url: str) -> str:
    """Normalized key for "already tried" comparisons.

    Keeps meaningful query parameters (e.g. ``?voters=<name>`` or a different API view
    on the same path) while dropping common tracking params, ``www.``, trailing slash
    and fragments.
    """
    raw = (url or "").strip()
    try:
        parsed = urlparse(raw)
    except ValueError:
        return raw.lower()
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/") or "/"
    try:
        pairs = parse_qsl(parsed.query, keep_blank_values=True)
    except Exception:
        pairs = []
    kept = sorted(
        (k, v)
        for k, v in pairs
        if not k.lower().startswith(("utm_", "gclid", "fbclid"))
    )
    query = urlencode(kept, doseq=True) if kept else ""
    return f"{host}{path}?{query}" if query else f"{host}{path}"


def choose_unblocked_candidate(analysis: HistoryAnalysis) -> str:
    """Pick a search-result URL that has not already been fetched or blocked."""
    blocked_keys = {_url_key(u) for u in analysis.blocked_urls}
    attempted_keys = {_url_key(u) for u in analysis.attempted_urls}
    usable_keys = {_url_key(u) for u in analysis.usable_urls}
    timeout_hosts = {
        _domain_of(u).removeprefix("www.") for u in analysis.timed_out_urls
    } - {""}

    def _is_timeout_host(url: str) -> bool:
        host = _domain_of(url).removeprefix("www.")
        return bool(host and host in timeout_hosts)

    fresh = [
        url
        for url in analysis.candidate_urls
        if _url_key(url) not in blocked_keys
        and _url_key(url) not in attempted_keys
        and _url_key(url) not in usable_keys
        and not _is_timeout_host(url)
    ]
    if fresh:
        return fresh[0]

    if (
        analysis.last_search_url
        and _url_key(analysis.last_search_url) not in blocked_keys
        and _url_key(analysis.last_search_url) not in attempted_keys
        and not _is_timeout_host(analysis.last_search_url)
    ):
        return analysis.last_search_url
    return ""


ALTERNATIVE_SUFFIXES = (
    ("转载", "截图", "汇总"),
    ("全文", "原文", "镜像"),
)


def alternative_search_query(
    question: str, blocked_urls: list[str], attempt: int = 0
) -> str:
    """Build a source-diversification query after primary pages are blocked.

    ``attempt`` rotates the fallback wording so the second diversification query
    is not a near-duplicate of the first one.
    """
    base = _search_query(question)
    domain_hint = ""
    for url in blocked_urls:
        host = _domain_of(url)
        from . import plugin_registry

        domain_hint = plugin_registry.site_label(url)
        if domain_hint:
            break

    suffixes = ALTERNATIVE_SUFFIXES[min(attempt, len(ALTERNATIVE_SUFFIXES) - 1)]
    if domain_hint:
        suffix = f"{domain_hint} " + " ".join(suffixes)
    elif blocked_urls:
        suffix = " ".join(suffixes)
    else:
        suffix = "不同来源 原文"
    query = f"{base} {suffix}".strip()
    return query[:160]


# --- Multi-slot answer coverage -------------------------------------------------
# Questions shaped like "<A>博士和<B>教授分别在…请查明两场报告各自的日期" ask for one
# fact per named subject.  Weak models tend to answer the first slot and stop
# (observed on a multi-speaker talk question: only the first speaker's date was reported).  These helpers only
# look at the question's surface form, never at any benchmark answer.

PARALLEL_SLOT_RE = re.compile(r"(分别|各自|各|和|与|及|、)")
SLOT_KEYWORD_RE = re.compile(
    r"(日期|时间|姓名|名字|作者|年龄|所在地|地点|国籍|名称|编号|分数|权重|"
    r"昵称|数量|多少|几名|哪几|哪两|哪三|两(?:篇|场|座|口|个|位|名|次))"
)
TITLED_NAME_RE = re.compile(
    r"([\u4e00-\u9fa5]{2,4}|[A-Za-z][A-Za-z0-9 .\-]{1,20}?)"
    r"(?:博士|教授|老师|先生|女士|同学)"
)
QUOTED_NAME_RE = re.compile(r"[「『“\"]([^」』”\"]{2,24})[」』”\"]")


def required_slots(question: str) -> list[str]:
    """Return explicitly named subjects a multi-fact question must answer per subject."""
    if not question:
        return []
    if not (PARALLEL_SLOT_RE.search(question) and SLOT_KEYWORD_RE.search(question)):
        return []
    names: list[str] = []
    for match in TITLED_NAME_RE.finditer(question):
        # The greedy character class can swallow a leading conjunction.
        name = match.group(1).strip().lstrip("和与及、，,。；; ")
        if len(name) >= 2 and name not in names:
            names.append(name)
    if len(names) < 2:
        quoted = [m.group(1).strip() for m in QUOTED_NAME_RE.finditer(question)]
        quoted = [q for q in quoted if q and q not in names]
        if len(quoted) >= 2:
            names = quoted
    return names if len(names) >= 2 else []


def missing_slots(question: str, answer: str) -> list[str]:
    """Return required subjects that the candidate final answer never mentions."""
    names = required_slots(question)
    if not names:
        return []
    text = answer or ""
    return [name for name in names if name not in text]


# --- Ranking/list evidence -----------------------------------------------------
# Search snippets and a creator's recent-post list do not prove "highest liked".
# These helpers require an ordering marker or repeated vote counts in fetched text.

RANKING_INTENT_RE = re.compile(
    r"(获赞最高|最高赞|赞同最高|点赞最高|赞最多|播放量最高|播放最多|"
    r"互动榜|粉丝互动榜|贡献榜|排名第一|榜首|排行榜)",
    re.IGNORECASE,
)
RANKING_SORT_RE = re.compile(
    r"(按[^\n。|]{0,12}(?:赞同|点赞|热度|播放)[^\n。|]{0,6}排序|"
    r"赞同排序|点赞排序|热度排序|播放量排序|"
    r"互动榜|粉丝榜|贡献榜|排行榜|排名第一|榜首)"
)
VOTE_COUNT_RE = re.compile(
    r"(?:赞同|点赞|赞|likes?|digg_count|attitude_count)\s*[:：]?\s*"
    r"([0-9]+(?:\.[0-9]+)?\s*[万wWkK]?)|"
    r"([0-9]+(?:\.[0-9]+)?\s*[万wWkK]?)\s*(?:人)?(?:赞同|点赞|赞)",
    re.IGNORECASE,
)


def ranking_subject(question: str) -> str:
    """Extract the ranked creator/channel name when the question uses quotes."""
    quoted = [m.group(1).strip() for m in QUOTED_NAME_RE.finditer(question or "")]
    for name in quoted:
        if name and len(name) <= 30:
            return name
    m = re.search(r"(?:博主|大\s*[Vv]|频道|用户)\s*[「『\"]([^」』\"]{2,30})[」』\"]", question or "")
    return m.group(1).strip() if m else ""


def is_ranking_question(question: str) -> bool:
    return bool(RANKING_INTENT_RE.search(question or ""))


def has_ranking_evidence(analysis: HistoryAnalysis) -> bool:
    """Whether fetched body text contains ordering/vote evidence for the target."""
    text = analysis.fetch_evidence or ""
    if not text:
        return False
    subject = ranking_subject(analysis.question)
    if subject and subject not in text:
        # Emoji/name normalization can differ; only enforce when the subject is simple.
        simple_subject = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", subject)
        simple_text = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", text)
        if simple_subject and simple_subject not in simple_text:
            return False
    if RANKING_SORT_RE.search(text):
        return True
    return len(VOTE_COUNT_RE.findall(text)) >= 2


def ranking_search_query(question: str, attempt: int = 0) -> str:
    base = _search_query(question)
    # Site-flavoured wording lives in lazily imported plugins; core only keeps a
    # generic ranking fallback and never branches on site names.
    from . import plugin_registry

    suffixes = plugin_registry.ranking_suffixes(question)
    if not suffixes:
        suffixes = (
            "排名 榜单 截图 数据",
            "转载 汇总 截图",
            "排行 数据 来源",
        )
    suffix = suffixes[min(attempt, len(suffixes) - 1)]
    return f"{base} {suffix}".strip()[:160]


# --- Date-range coverage -------------------------------------------------------
# Questions like "统计该学院 2024-08-01 至 2024-09-30 共发布多少条通知" are only
# answerable if the fetched listing actually reaches that window.  Observed on
# scut-count: the live column had been purged, every visible row was 2025-04, and
# the model still emitted a bare number.  A wrong exact number scores worse than
# an explicit coverage statement, so require evidence inside the asked range.

RANGE_QUESTION_RE = re.compile(
    r"(20\d\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?"
    r"\s*(?:至|到|—|－|-|~|～|起至)\s*"
    r"(20\d\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?"
)
COUNT_INTENT_RE = re.compile(r"(统计|共计|总计|共发布|发布了多少|多少条|几条|条数|数量)")
DATE_IN_TEXT_RE = re.compile(r"(20\d\d)\s*[-/年.]\s*(\d{1,2})\s*[-/月.]\s*(\d{1,2})")
COVERAGE_DISCLOSURE_RE = re.compile(
    r"(仅覆盖|只覆盖|覆盖范围|区间内|该区间|无条目|未覆盖|已清理|已归档|查无|"
    r"没有.{0,6}条|0\s*条|零条)"
)


def question_date_range(question: str) -> tuple[str, str] | None:
    """Return the closed ISO date window the question asks about, if stated."""
    match = RANGE_QUESTION_RE.search(question or "")
    if not match:
        return None
    y1, m1, d1, y2, m2, d2 = (int(part) for part in match.groups())
    try:
        start = f"{y1:04d}-{m1:02d}-{d1:02d}"
        end = f"{y2:04d}-{m2:02d}-{d2:02d}"
    except (TypeError, ValueError):
        return None
    if not (1 <= m1 <= 12 and 1 <= m2 <= 12 and 1 <= d1 <= 31 and 1 <= d2 <= 31):
        return None
    return (start, end) if start <= end else (end, start)


def is_date_range_count_question(question: str) -> bool:
    return bool(question_date_range(question) and COUNT_INTENT_RE.search(question or ""))


def evidence_dates(text: str) -> list[str]:
    """All distinct ISO dates appearing in fetched body text, sorted."""
    dates: set[str] = set()
    for y, m, d in DATE_IN_TEXT_RE.findall(text or ""):
        try:
            month, day = int(m), int(d)
        except ValueError:
            continue
        if 1 <= month <= 12 and 1 <= day <= 31:
            dates.add(f"{int(y):04d}-{month:02d}-{day:02d}")
    return sorted(dates)


def date_coverage_gap(analysis: HistoryAnalysis) -> tuple[bool, str]:
    """Whether fetched evidence misses the asked window entirely.

    Returns (gap, detail).  `detail` always names the observed coverage so the
    final answer can disclose it instead of guessing a count.
    """
    window = question_date_range(analysis.question)
    if not window:
        return False, ""
    if not is_date_range_count_question(analysis.question):
        return False, ""
    if not (analysis.fetch_evidence or "").strip():
        return False, ""
    dates = evidence_dates(analysis.fetch_evidence)
    if not dates:
        return True, "抓取到的正文中没有任何日期"
    inside = [d for d in dates if window[0] <= d <= window[1]]
    if inside:
        return False, ""
    return True, f"抓取到的列表只覆盖 {dates[0]} 至 {dates[-1]}，共 {len(dates)} 个日期"


def range_aware_query(question: str, attempt: int = 0) -> str:
    """Search query that pushes toward archived/historical copies of the listing."""
    window = question_date_range(question)
    base = _search_query(question)
    if window:
        month = window[0][:7].replace("-", "年") + "月"
        suffixes = (
            f"{month} 通知 存档 历史 列表",
            f"{month} 通知 转载 汇总 快照",
            f"{base} {month} 通知",
        )
    else:
        suffixes = ("通知 存档 历史 列表", "通知 转载 汇总 快照")
    suffix = suffixes[min(attempt, len(suffixes) - 1)]
    return f"{base} {suffix}".strip()[:160]


@dataclass
class SearchFetchGovernor:
    """Per-task intervention counters; one bridge instance serves one task."""

    max_early_fetch_overrides: int = 2
    max_search_overrides: int = 2
    max_browser_overrides: int = 1
    max_alternative_searches: int = 2
    max_coverage_overrides: int = 2
    max_ranking_overrides: int = 3
    max_range_overrides: int = 2
    early_fetch_overrides: int = 0
    search_overrides: int = 0
    browser_overrides: int = 0
    alternative_searches: int = 0
    coverage_overrides: int = 0
    ranking_overrides: int = 0
    range_overrides: int = 0
    forced_abstentions: int = 0

    def __init__(self) -> None:
        # Calls replaced by an intervention stay listed in the assistant message so the
        # gateway/platform never sees a tool call without a matching tool result.
        self.suppressed_calls: list[dict[str, Any]] = []

    def process_response(
        self,
        messages: list[dict[str, Any]],
        response: dict[str, Any],
        *,
        available_tool_names: set[str] | None = None,
        forced_final: bool = False,
    ) -> list[str]:
        """Mutate one OpenAI chat response when a deterministic correction is needed.

        Returns human-readable intervention notes for trace logging.
        """
        if forced_final:
            return []
        self.suppressed_calls = []
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            return []
        choice = choices[0]
        if not isinstance(choice, dict):
            return []
        message = choice.get("message")
        if not isinstance(message, dict):
            return []

        available = available_tool_names or set()
        fetch_name = _available_tool(
            available, ("mcp__web__fetch", "web_fetch", "fetch")
        )
        browser_name = _available_tool(
            available, ("mcp__web__browser_fetch", "browser_fetch")
        )
        search_name = _available_tool(
            available, ("mcp__web__search", "web_search", "search")
        )
        if not fetch_name and not browser_name and not search_name:
            return []

        analysis = analyze_messages(messages)
        tool_calls = message.get("tool_calls") or []
        current_names = [_tool_name(tc) for tc in tool_calls if isinstance(tc, dict)]
        notes: list[str] = []
        # Calls the governor replaces must stay visible in the assistant message: the
        # platform pairs its own logged response against the next request and flags any
        # call that never receives a tool message as 未收到工具结果 (looks like fabrication).
        self.suppressed_calls: list[dict[str, Any]] = []

        def replace_calls(new_calls: list[dict[str, Any]]) -> None:
            """Swap the executed call while keeping every original id answerable."""
            original = [tc for tc in tool_calls if isinstance(tc, dict)]
            if original and new_calls:
                new_calls[0]["id"] = str(original[0].get("id") or new_calls[0].get("id") or "")
                self.suppressed_calls = original[1:]
            message["tool_calls"] = [*new_calls, *(original[1:] if original else [])]
            choice["finish_reason"] = "tool_calls"

        def install_tool(tool_name: str, arguments: dict[str, Any], note: str) -> list[str]:
            original = [tc for tc in tool_calls if isinstance(tc, dict)]
            new_call = make_tool_call(tool_name, arguments)
            if original:
                # Keep the first call's id, and keep the remaining calls listed so every
                # id can be answered (executed or explicitly marked skipped).
                new_call["id"] = str(original[0].get("id") or new_call.get("id") or "")
                self.suppressed_calls = original[1:]
                message["tool_calls"] = [new_call, *original[1:]]
            else:
                message["tool_calls"] = [new_call]
            message["content"] = ""
            choice["finish_reason"] = "tool_calls"
            notes.append(note)
            return notes

        def install_final(text: str, note: str) -> list[str]:
            # The model may have emitted tool calls and then be closed out by the governor
            # (e.g. re-fetching a blocked URL). Those ids must still be answerable, so keep
            # them in suppressed_calls for the SKIPPED tool message.
            original = [tc for tc in tool_calls if isinstance(tc, dict)]
            if original:
                self.suppressed_calls = list(original)
            message["content"] = text
            message["tool_calls"] = []
            choice["finish_reason"] = "stop"
            notes.append(note)
            return notes

        # 1) Repeatedly searching in the current response without fetching.
        if (
            fetch_name
            and tool_calls
            and all(name in SEARCH_TOOL_NAMES for name in current_names)
            and analysis.search_count + len(current_names) >= 2
            and analysis.usable_fetch_count == 0
            and analysis.blocked_fetch_count == 0
            and self.search_overrides < self.max_search_overrides
        ):
            url = choose_unblocked_candidate(analysis)
            if not url:
                return notes
            message["content"] = ""
            replace_calls([make_tool_call(fetch_name, {"url": url})])
            self.search_overrides += 1
            note = f"连续搜索未抓取，governor 改为 fetch：{url}"
            notes.append(note)
            return notes

        # 1.5) Hard stop on re-fetching a URL that already answered 403/captcha.
        #      v37/q1 fetched the same Zhihu article four times, each returning HTTP 403,
        #      and the loop consumed the whole budget.  Once static fetch failed *and* the
        #      browser render was tried, this URL is dead for the run: switch to an
        #      untouched candidate, then to an alternative search, then close the loop.
        if tool_calls:
            retried_blocked = ""
            retried_prior = False
            retry_continuation: tuple[str, int] | None = None
            attempted_keys = {_url_key(u) for u in analysis.attempted_urls}
            blocked_keys = {_url_key(u) for u in analysis.blocked_urls}
            for tc in tool_calls:
                if not isinstance(tc, dict) or _tool_name(tc) not in FETCH_TOOL_NAMES:
                    continue
                args = _tool_args(tc)
                url = str(args.get("url", ""))
                if url and url in analysis.blocked_urls:
                    retried_blocked = url
                    break
                key = _url_key(url) if url else ""
                if key and key in attempted_keys:
                    # Re-fetching an already-attempted URL (200 but irrelevant, or blocked):
                    # allow it when the previous result was truncated (or the new call asks
                    # for a larger max_chars), since it is a continuation, not a loop.
                    try:
                        cur_max = int(args.get("max_chars") or 0)
                    except (TypeError, ValueError):
                        cur_max = 0
                    prev_max = analysis.fetch_max_chars.get(key, 0)
                    if key in analysis.truncated_urls and key not in blocked_keys:
                        if cur_max > prev_max:
                            continue
                        target_max = min(40000, max(24000, (prev_max or 12000) * 2))
                        if target_max > prev_max:
                            retry_continuation = (url, target_max)
                        continue
                    retried_blocked = url
                    retried_prior = True
                    break
            if retry_continuation and fetch_name:
                cont_url, cont_max = retry_continuation
                self.early_fetch_overrides += 1
                return install_tool(
                    fetch_name,
                    {"url": cont_url, "max_chars": cont_max},
                    f"上次结果被截断，governor 提高 max_chars={cont_max} 继续抓取同一来源：{cont_url}",
                )
            browser_exhausted = (
                browser_name is None
                or analysis.browser_fetch_count > 0
                or retried_prior
            )
            if retried_blocked and browser_exhausted:
                fresh_url = choose_unblocked_candidate(analysis)
                if fresh_url and fetch_name:
                    self.early_fetch_overrides += 1
                    return install_tool(
                        fetch_name,
                        {"url": fresh_url},
                        f"该地址已抓取过/拦截，governor 改为抓取未尝试的候选：{fresh_url}",
                    )
                if (
                    search_name
                    and analysis.search_count < 6
                    and self.alternative_searches < self.max_alternative_searches
                ):
                    query = alternative_search_query(
                        analysis.question, analysis.blocked_urls, self.alternative_searches
                    )
                    if query:
                        self.alternative_searches += 1
                        return install_tool(
                            search_name,
                            {"query": query},
                            f"候选耗尽且 {retried_blocked} 已拦截，governor 改写查询换源：{query}",
                        )
                self.forced_abstentions += 1
                return install_final(
                    "未能从可访问来源核实该信息：已知来源均返回拦截页，不再重复抓取同一地址。",
                    f"{retried_blocked} 已被拦截且无未尝试候选，governor 熔断重复抓取。",
                )

        # 2) Model is retrying a URL already classified as blocked; use browser mode once.
        if (
            browser_name
            and tool_calls
            and any(name in FETCH_TOOL_NAMES for name in current_names)
            and analysis.blocked_urls
            and analysis.browser_fetch_count == 0
            and self.browser_overrides < self.max_browser_overrides
        ):
            for tc in tool_calls:
                if not isinstance(tc, dict) or _tool_name(tc) not in FETCH_TOOL_NAMES:
                    continue
                url = _tool_args(tc).get("url", "")
                if url in analysis.blocked_urls:
                    message["content"] = ""
                    replace_calls([make_tool_call(browser_name, browser_args(url))])
                    self.browser_overrides += 1
                    notes.append(
                        f"重复抓取被拦截 URL，governor 改为浏览器渲染（含截图 OCR）：{url}"
                    )
                    return notes

        # 2.4) Ranking questions require ordering/vote evidence, not recent posts.
        if not tool_calls and is_ranking_question(analysis.question):
            ranking_answer = message_text(message.get("content", ""))
            ranking_refusal = bool(re.search(r"无法|未能|没有找到|不能确认|无法核实|暂无", ranking_answer))
            if not has_ranking_evidence(analysis):
                fresh_url = choose_unblocked_candidate(analysis)
                blocked_target = (
                    analysis.last_fetch_url
                    or (analysis.blocked_urls[-1] if analysis.blocked_urls else "")
                )
                if (
                    fresh_url
                    and fetch_name
                    and self.ranking_overrides < self.max_ranking_overrides
                ):
                    self.ranking_overrides += 1
                    return install_tool(
                        fetch_name,
                        {"url": fresh_url},
                        f"排名题缺少排序/赞同证据，governor 要求抓取候选正文：{fresh_url}",
                    )
                if (
                    blocked_target
                    and browser_name
                    and analysis.browser_fetch_count == 0
                    and self.ranking_overrides < self.max_ranking_overrides
                ):
                    self.ranking_overrides += 1
                    return install_tool(
                        browser_name,
                        browser_args(blocked_target),
                        f"排名题主来源被拦，governor 尝试浏览器渲染（含截图 OCR）：{blocked_target}",
                    )
                if (
                    search_name
                    and analysis.search_count < 7
                    and self.ranking_overrides < self.max_ranking_overrides
                ):
                    query = ranking_search_query(analysis.question, self.ranking_overrides)
                    self.ranking_overrides += 1
                    return install_tool(
                        search_name,
                        {"query": query},
                        "排名题缺少排序证据，governor 改写为高赞/榜单/转载截图查询。",
                    )
                ranking_exhausted = (
                    self.ranking_overrides >= self.max_ranking_overrides
                    or analysis.search_count >= 7
                    or analysis.fetch_count >= 6
                    or (
                        analysis.blocked_fetch_count > 0
                        and analysis.browser_fetch_count > 0
                        and not choose_unblocked_candidate(analysis)
                    )
                )
                if (
                    not ranking_refusal
                    and (analysis.search_count > 0 or analysis.fetch_count > 0)
                    and ranking_exhausted
                ):
                    self.forced_abstentions += 1
                    return install_final(
                        "无法核实该榜单/最高赞排序。",
                        "多次检索后仍无排序或赞同数字证据，governor 阻止根据近期文章和摘要猜测。",
                    )

        # 2.5) Multi-slot question answered only partially ("分别/各自" tasks).
        #      Observed failure: a multi-slot question reported only the first subject's date and stopped.
        if (
            not tool_calls
            and search_name
            and self.coverage_overrides < self.max_coverage_overrides
        ):
            answer_text = message_text(message.get("content", ""))
            missing = missing_slots(analysis.question, answer_text)
            if missing:
                base = _search_query(analysis.question)
                query = f"{missing[0]} {base}".strip()[:160]
                self.coverage_overrides += 1
                message["content"] = ""
                message["tool_calls"] = [make_tool_call(search_name, {"query": query})]
                choice["finish_reason"] = "tool_calls"
                notes.append(
                    "多要点题答案未覆盖 "
                    + "/".join(missing)
                    + f"，governor 追加检索：{query}"
                )
                return notes

        # 2.6) Date-range counting: fetched rows must actually reach the window.
        #      Observed failure: scut-count answered a bare number while every
        #      visible row was outside 2024-08-01..2024-09-30 (column purged).
        if not tool_calls and is_date_range_count_question(analysis.question):
            answer_text = message_text(message.get("content", ""))
            gap, gap_detail = date_coverage_gap(analysis)
            if gap and not COVERAGE_DISCLOSURE_RE.search(answer_text):
                window = question_date_range(analysis.question) or ("", "")
                if self.range_overrides < self.max_range_overrides:
                    fresh_url = choose_unblocked_candidate(analysis)
                    if fresh_url and fetch_name:
                        self.range_overrides += 1
                        return install_tool(
                            fetch_name,
                            {"url": fresh_url},
                            f"区间计数题正文覆盖不足（{gap_detail}），governor 改抓候选页：{fresh_url}",
                        )
                    if (
                        browser_name
                        and analysis.last_fetch_url
                        and analysis.browser_fetch_count == 0
                    ):
                        self.range_overrides += 1
                        return install_tool(
                            browser_name,
                            browser_args(analysis.last_fetch_url),
                            f"区间计数题正文覆盖不足（{gap_detail}），governor 改用浏览器渲染（含截图 OCR）：{analysis.last_fetch_url}",
                        )
                    if search_name and analysis.search_count < 7:
                        query = range_aware_query(analysis.question, self.range_overrides)
                        self.range_overrides += 1
                        return install_tool(
                            search_name,
                            {"query": query},
                            f"区间计数题正文覆盖不足（{gap_detail}），governor 改写为存档/汇总检索。",
                        )

                dates = evidence_dates(analysis.fetch_evidence)
                covered = f"{dates[0]} 至 {dates[-1]}" if dates else "无可解析日期"
                self.forced_abstentions += 1
                return install_final(
                    (
                        f"按可核实的抓取结果，目标栏目当前可访问的条目日期只覆盖 {covered}"
                        f"（共 {len(dates)} 个日期），{window[0]} 至 {window[1]} 区间内"
                        "没有抓到任何条目；该栏目可能已清理历史通知，无法给出该区间的条数。"
                    ),
                    f"区间计数题无窗口内证据（{gap_detail}），governor 以覆盖范围说明替代猜测数字。",
                )

        # 3) Model tries to give a final answer before any fetch on a web-dependent task.
        if (
            not tool_calls
            and analysis.has_web_intent
            and analysis.usable_fetch_count == 0
            and not message_text(message.get("content", "")).strip().startswith("Unable")
        ):
            answer = message_text(message.get("content", ""))
            refusal_like = bool(
                re.search(r"无法|未能|没有找到|不能确认|无法核实", answer)
            )
            blocked_without_body = (
                analysis.blocked_fetch_count > 0 and analysis.usable_fetch_count == 0
            )
            # A concrete unsupported answer is at least as risky as an early refusal.
            should_force = (
                refusal_like
                or analysis.fetch_count == 0
                or analysis.search_count >= 1
                or blocked_without_body
            )
            if not should_force:
                return notes

            fresh_url = choose_unblocked_candidate(analysis)
            blocked_target = (
                analysis.last_fetch_url
                or (analysis.blocked_urls[-1] if analysis.blocked_urls else "")
            )
            ordinary_target = fresh_url or analysis.last_search_url or analysis.last_fetch_url

            def install(tool_name: str, arguments: dict[str, Any], note: str) -> list[str]:
                message["content"] = ""
                message["tool_calls"] = [make_tool_call(tool_name, arguments)]
                choice["finish_reason"] = "tool_calls"
                notes.append(note)
                return notes

            # Prefer a different search result over repeatedly fighting one blocked page.
            if (
                fetch_name
                and ordinary_target
                and self.early_fetch_overrides < self.max_early_fetch_overrides
                and (not blocked_without_body or ordinary_target not in analysis.blocked_urls)
            ):
                self.early_fetch_overrides += 1
                return install(
                    fetch_name,
                    {"url": ordinary_target},
                    f"缺少成功抓取证据，governor 要求先 fetch：{ordinary_target}",
                )

            if (
                blocked_without_body
                and browser_name
                and blocked_target
                and analysis.browser_fetch_count == 0
                and self.browser_overrides < self.max_browser_overrides
            ):
                self.browser_overrides += 1
                return install(
                    browser_name,
                    browser_args(blocked_target),
                    f"静态抓取被拦截且模型提前作答，governor 改为浏览器渲染（含截图 OCR）：{blocked_target}",
                )

            if (
                blocked_without_body
                and search_name
                and analysis.search_count < 6
                and self.alternative_searches < self.max_alternative_searches
            ):
                query = alternative_search_query(
                    analysis.question, analysis.blocked_urls, self.alternative_searches
                )
                if query:
                    self.alternative_searches += 1
                    return install(
                        search_name,
                        {"query": query},
                        "主来源被拦截且无其他可 fetch URL，governor 改写查询寻找转载/镜像/汇总来源。",
                    )

            futile_after_block = (
                blocked_without_body
                and analysis.browser_fetch_count > 0
                and (
                    self.alternative_searches >= self.max_alternative_searches
                    or analysis.search_count >= 6
                    or analysis.fetch_count >= 6
                )
                and not fresh_url
            )
            if futile_after_block and not refusal_like:
                self.forced_abstentions += 1
                return install_final(
                    "无法通过当前可访问来源核实该信息。",
                    "静态抓取、浏览器渲染和换源检索均未取得正文，governor 熔断重复尝试并要求收口。",
                )

            if (
                search_name
                and analysis.search_count == 0
                and self.early_fetch_overrides < self.max_early_fetch_overrides
            ):
                query = _search_query(analysis.question)
                if query:
                    self.early_fetch_overrides += 1
                    return install(
                        search_name,
                        {"query": query},
                        "联网题尚未搜索，governor 自动发起首次搜索。",
                    )

        return notes
