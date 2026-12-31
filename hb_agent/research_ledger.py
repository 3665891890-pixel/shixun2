"""Per-task research ledger: stagnation detection and source-failure context.

The ledger never decides for the model and never stops a task.  It only appends a
short, non-binding context note to search/fetch tool output when the same query or
candidate keeps recurring, or when a URL/host has failed repeatedly.
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]{3,}", re.UNICODE)
_CJK_RUN_RE = re.compile(r"[\u3400-\u9fff]{2,}")

# Generic task words that are not distinctive candidate/entity tokens.
_STOP_TOKENS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "who",
    "when", "where", "how", "many", "much", "are", "was", "were", "has", "have",
    "into", "about", "after", "before", "first", "last", "new", "old", "school",
    "schools", "language", "languages", "study", "studied", "student", "students",
    "history", "historical", "list", "table", "ranking", "rank", "top", "best",
    "school", "college", "university", "teacher", "teachers", "professor",
    "professors", "subject", "subjects", "year", "years", "name", "names",
    "学校", "大学", "学院", "教师", "教授", "学科", "专业", "语言", "学习",
    "历史", "人物", "年份", "年代", "名单", "列表", "表格", "排名", "榜单",
    "多少", "哪些", "什么", "怎么", "如何", "查询", "搜索", "资料", "信息",
    "相关", "问题", "答案", "结果", "时间", "事件", "公司", "事故", "统计",
    "全部", "完整", "列出", "共有", "一共", "分别", "各自", "以及", "或者",
}


def _norm_text(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).strip().lower()


def _norm_query(text: str) -> str:
    s = _norm_text(text)
    s = re.sub(r"[\"'“”‘’`]+", " ", s)
    s = re.sub(r"[^\w\u3400-\u9fff]+", " ", s)
    return " ".join(s.split())


def _query_tokens(text: str) -> set[str]:
    """Extract ASCII words and CJK bigrams; generic task words are filtered out."""
    s = _norm_text(text)
    tokens: set[str] = set()
    for tok in _ASCII_TOKEN_RE.findall(s):
        if len(tok) >= 3 and tok not in _STOP_TOKENS and not tok.isdigit():
            tokens.add(tok)
    for run in _CJK_RUN_RE.findall(s):
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _STOP_TOKENS:
                tokens.add(bg)
    return tokens


def _url_key(url: str) -> str:
    return str(url or "").split("#", 1)[0].strip()


def _host(url: str) -> str:
    try:
        return (urlparse(str(url or "")).hostname or "").lower()
    except Exception:
        return ""


@dataclass
class _SearchRecord:
    query: str
    norm_query: str
    tokens: set[str] = field(default_factory=set)
    new_urls: int = 0
    total_urls: int = 0
    timestamp: float = 0.0


class ResearchLedger:
    """Tracks queries / observed URLs / fetch failures for one task."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.searches: list[_SearchRecord] = []
        self.seen_urls: set[str] = set()
        self.seen_domains: set[str] = set()
        self.fetch_failures: dict[str, list[Any]] = {}
        self.host_failures: dict[str, int] = {}
        self.search_count = 0
        self.fetch_count = 0
        self.searches_without_fetch = 0
        self.last_search_only_hint_count = -10
        self.last_search_hint_index = -10
        self.last_fetch_hint_index: dict[str, int] = {}

    def note_search(self, query: str, payload: dict[str, Any] | None) -> str:
        """Record one search and return an optional non-binding hint suffix."""
        q = str(query or "").strip()
        payload = payload if isinstance(payload, dict) else {}
        results = payload.get("results") or []
        urls: list[str] = []
        if isinstance(results, list):
            for item in results:
                if isinstance(item, dict):
                    u = _url_key(str(item.get("url") or ""))
                    if u:
                        urls.append(u)
        new_urls = [u for u in urls if u not in self.seen_urls]
        self.seen_urls.update(urls)
        for u in urls:
            h = _host(u)
            if h:
                self.seen_domains.add(h)

        norm_q = _norm_query(q)
        tokens = _query_tokens(q)
        self.searches.append(
            _SearchRecord(
                query=q,
                norm_query=norm_q,
                tokens=tokens,
                new_urls=len(new_urls),
                total_urls=len(urls),
                timestamp=time.time(),
            )
        )
        # Keep history bounded so a long task stays cheap.
        if len(self.searches) > 40:
            self.searches = self.searches[-40:]
        self.search_count += 1
        self.searches_without_fetch += 1

        hints: list[str] = []
        # Search-only loop: many research questions need opening a result page;
        # repeated query rewrites alone rarely create new evidence.
        if (self.searches_without_fetch >= 3
                and self.search_count - self.last_search_only_hint_count >= 3):
            self.last_search_only_hint_count = self.search_count
            hints.append(
                f"已连续 {self.searches_without_fetch} 次只搜索未抓页（本轮之前没有 web_fetch/browser_fetch）。"
                "请停止继续改写关键词：从当前结果中选 1-2 个最相关 URL 打开核实，"
                "或换候选实体/换来源类型；多跳题先确认一跳再进入下一跳。"
            )
        previous_norms = [r.norm_query for r in self.searches[:-1] if r.norm_query]
        if norm_q and norm_q in previous_norms:
            hints.append("该查询与之前完全重复，返回结果大概率重复；请改写查询或换候选/来源。")

        recent = self.searches[-4:]
        if len(self.searches) >= 5 and len(recent) == 4:
            counts: dict[str, int] = {}
            for rec in recent:
                for tok in rec.tokens:
                    counts[tok] = counts.get(tok, 0) + 1
            repeated = [
                tok for tok, cnt in counts.items()
                if cnt >= 3 and tok not in _STOP_TOKENS
            ]
            recent_new = sum(rec.new_urls for rec in self.searches[-3:])
            if repeated and self.search_count - self.last_search_hint_index >= 4:
                top = sorted(repeated, key=lambda t: (-counts[t], -len(t), t))[:4]
                self.last_search_hint_index = self.search_count
                hints.append(
                    "最近 4 次搜索反复围绕相同候选/关键词（"
                    + ", ".join(top)
                    + f"），近 3 次仅新增 {recent_new} 条 URL。请暂停同义改写："
                    "把题面线索拆成 2-4 个候选实体/假设，分别换关键词、本地语言和来源类型"
                    "（官方档案/机构史/学术/百科）并行查；若无证据再换假设。"
                    "需要流程可 load_skill('research-branching')。"
                )
            elif len(self.searches) >= 4 and recent_new == 0:
                if self.search_count - self.last_search_hint_index >= 4:
                    self.last_search_hint_index = self.search_count
                    hints.append(
                        "连续 3 次搜索没有新增 URL/来源，可能是同一批结果重复；"
                        "请换候选实体、换语言或换来源类型，不要继续同义改写。"
                    )

        if not hints:
            return ""
        return (
            "\n\n【检索纠偏提示（仅提供上下文，不强制停止；下一步由你决定）】\n"
            + "\n".join("- " + h for h in hints)
        )

    def note_fetch(self, url: str, payload: dict[str, Any] | None) -> str:
        """Record one fetch and return an optional non-binding hint suffix."""
        url = str(url or "").strip()
        payload = payload if isinstance(payload, dict) else {}
        self.fetch_count += 1
        self.searches_without_fetch = 0
        key = _url_key(url)
        host = _host(url) or key
        status_raw = payload.get("http_status", payload.get("status", 0))
        try:
            status = int(status_raw or 0)
        except (TypeError, ValueError):
            status = 0
        warning = str(payload.get("warning") or payload.get("error") or "")
        warning_low = warning.lower()
        fetch_mode = str(payload.get("fetch_mode") or "")

        if fetch_mode in ("image", "ocr", "ocr_image"):
            return (
                "\n\n【图片处理提示】该 URL 是图片，已走 OCR/图片占位流程；"
                "不要再用 web_fetch 重复抓同一图片 URL。需要看图或重试请用 ocr_image/python_exec。"
            )

        failed = (
            status == 0
            or status in (401, 403, 429)
            or status >= 500
            or "initial request failed" in warning_low
            or "timed out" in warning_low
            or "timeout" in warning_low
            or "blocked" in warning_low
            or "访问失败" in warning
            or "被拦截" in warning
        )
        if not failed:
            # A success clears the streak for this host/url.
            if host:
                self.host_failures.pop(host, None)
            if key:
                self.fetch_failures.pop(key, None)
            return ""

        rec = self.fetch_failures.setdefault(key, [0, status])
        rec[0] = int(rec[0]) + 1
        rec[1] = status
        if host:
            self.host_failures[host] = self.host_failures.get(host, 0) + 1
        count = int(rec[0])
        host_count = self.host_failures.get(host, count)

        # Do not spam the same hint on every retry.
        last_idx = self.last_fetch_hint_index.get(key, -10)
        if (count >= 2 or host_count >= 2) and self.fetch_count - last_idx >= 2:
            self.last_fetch_hint_index[key] = self.fetch_count
            status_text = f"HTTP {status}" if status else "网络失败/超时"
            return (
                f"\n\n【来源失败提示（仅提供上下文，不强制停止）】"
                f"该地址/域名已失败或拦截 {max(count, host_count)} 次（最近状态：{status_text}）；"
                "不要再次重试同一地址/站点，请换镜像、其他来源或定向搜索。"
            )
        return ""