"""On-demand site plugin: Zhihu structured APIs + ranking hints.

Loaded lazily by plugin_registry only when a matching URL/skill is used; the core
web_fetch/search code has no site-specific branches.  Shared HTTP helpers are resolved
from hb_agent.web_plugins at call time so tests and runtime use the same patched functions.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
import urllib.parse
from typing import Any


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    from .. import web_plugins as wp
    return getattr(wp, name)

def _zhihu_member_answers_api_payload(
    url: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """Top answers of a Zhihu user via the member answers API (sort_by=voteups).

    The /people/<token>/answers HTML is 35s+ in Playwright and gets killed; the JSON
    endpoint with the saved cookies returns the highest-voted questions in <1s.
    """
    match = re.search(r"zhihu\.com/people/([^/?#]+)", url)
    if not match:
        return None
    token = match.group(1)
    api_url = (
        f"https://www.zhihu.com/api/v4/members/{token}/answers"
        "?include=content%2Cvoteup_count%2Ccomment_count%2Ccreated_time%2Cquestion.title"
        "&limit=20&offset=0&sort_by=voteups"
    )
    data = None
    status = 0
    for attempt in range(2):
        try:
            raw, ctype, _final_url, status = _read_http_bytes(
                api_url,
                headers={
                    "Accept": "application/json, text/plain, */*",
                    "Referer": f"https://www.zhihu.com/people/{token}",
                    "User-Agent": BROWSER_UA,
                },
                timeout_s=timeout_s,
            )
        except Exception:
            raw, ctype = b"", ""
            status = 0
        if status < 400 and raw:
            try:
                data = json.loads(_decode_bytes(raw, ctype))
                break
            except Exception:
                data = None
        if attempt == 0:
            time.sleep(0.4)
    if status >= 400 or not raw or data is None:
        return None
    answers = data.get("data") if isinstance(data, dict) else None
    if not isinstance(answers, list) or not answers:
        return None
    lines = [f"知乎用户 {token} 的回答（API 按赞同数 sort_by=voteups 排序）:"]
    for idx, ans in enumerate(answers[:12], 1):
        if not isinstance(ans, dict):
            continue
        q = ans.get("question") if isinstance(ans.get("question"), dict) else {}
        title = str(q.get("title") or "").strip()
        reaction = ans.get("reaction") if isinstance(ans.get("reaction"), dict) else {}
        stats = reaction.get("statistics") if isinstance(reaction.get("statistics"), dict) else {}
        likes = stats.get("like_count")
        favorites = stats.get("favorites")
        created = ans.get("created_time")
        excerpt = str(ans.get("excerpt") or ans.get("content") or "")
        excerpt = re.sub(r"<[^>]+>", " ", excerpt)
        excerpt = re.sub(r"\s+", " ", html.unescape(excerpt)).strip()
        line = f"[{idx}] 问题: {title or '（未知问题）'} | 赞同: {likes} | 收藏: {favorites} | created: {created}"
        if excerpt:
            line += "\n    摘要: " + excerpt[:260]
        lines.append(line)
    text = "\n".join(lines).strip()
    cap = max(500, min(int(max_chars), 24_000))
    truncated = len(text) > cap
    if truncated:
        text = text[:cap] + f"\n\n... [truncated {len(text) - cap} chars]"
    return {
        "url": f"https://www.zhihu.com/people/{token}/answers",
        "title": f"知乎用户 {token} 的回答（按赞同排序）",
        "content_type": "application/json (zhihu member answers API)",
        "http_status": status,
        "fetch_mode": "zhihu-api",
        "likely_js_or_blocked": False,
        "truncated": truncated,
        "content": text,
    }

def _zhihu_clean_text(value: Any) -> str:
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _zhihu_fetch_question_answers(
    qid: str, *, timeout_s: float | None = None
) -> tuple[list[dict[str, Any]], int]:
    """Fetch up to 60 answers for a question using the saved login cookies."""
    headers = {
        "Accept": "application/json",
        "Referer": f"https://www.zhihu.com/question/{qid}",
        "User-Agent": BROWSER_UA,
    }
    answers: list[dict[str, Any]] = []
    status = 0
    for offset in (0, 20, 40):
        api_url = (
            f"https://www.zhihu.com/api/v4/questions/{qid}/answers"
            "?include=data%5B*%5D.content%2Cexcerpt%2Cauthor%2Cvoteup_count%2Cquestion"
            f"&limit=20&offset={offset}&order_by=default"
        )
        try:
            raw, ctype, final_url, status = _read_http_bytes(
                api_url, headers=headers, timeout_s=timeout_s
            )
        except Exception:
            break
        if status >= 400 or not raw:
            break
        try:
            data = json.loads(_decode_bytes(raw, ctype))
        except Exception:
            break
        batch = data.get("data") if isinstance(data, dict) else None
        if not isinstance(batch, list) or not batch:
            break
        answers.extend(a for a in batch if isinstance(a, dict))
        paging = data.get("paging") if isinstance(data.get("paging"), dict) else {}
        if paging.get("is_end") or len(answers) >= 60:
            break
    return answers, status


def _zhihu_question_api_payload(
    url: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """Structured answers for a Zhihu question using the saved login cookies.

    Paginates up to 60 answers.  The compact author index (name, url_token, answer id,
    votes, headline) is emitted first so the caller always sees every author even when
    the body excerpts exceed max_chars; answer ids let follow-up fetches inspect voters.
    """
    _sync_shared()
    match = re.search(r"zhihu\.com/question/(\d+)", url)
    if not match:
        return None
    qid = match.group(1)
    answers, status = _zhihu_fetch_question_answers(qid, timeout_s=timeout_s)
    if not answers:
        return None

    title = f"知乎问题 {qid}"
    index_lines = [
        f"知乎问题 {qid} 回答作者索引（共 {len(answers)} 条，按接口默认顺序；回答ID 可用于查赞同者）:"
    ]
    body_lines: list[str] = []
    for idx, ans in enumerate(answers, 1):
        author = ans.get("author") if isinstance(ans.get("author"), dict) else {}
        name = str(author.get("name") or "").strip()
        token = str(author.get("url_token") or author.get("id") or "").strip()
        headline = _zhihu_clean_text(author.get("headline"))
        votes = ans.get("voteup_count")
        aid = str(ans.get("id") or "").strip()
        qinfo = ans.get("question") if isinstance(ans.get("question"), dict) else {}
        if idx == 1 and qinfo.get("title"):
            title = str(qinfo["title"])
        info = f"[{idx}] 作者: {name or '（未知）'} | url_token: {token or '（无）'} | 回答ID: {aid or '（无）'} | 赞同: {votes}"
        if headline:
            info += f" | 简介: {headline[:160]}"
        index_lines.append(info)
        raw_content = str(ans.get("content") or ans.get("excerpt") or "")
        plain = _zhihu_clean_text(raw_content)
        answer_url = (
            f"https://www.zhihu.com/question/{qid}/answer/{aid}" if aid else ""
        )
        body = f"[{idx}] 作者: {name or '（未知）'} | 回答ID: {aid or '（无）'}"
        if answer_url:
            body += f" | URL: {answer_url}"
        if plain:
            body += "\n    正文: " + plain[:500]
        body_lines.append(body)

    if not body_lines:
        return None
    cap = max(500, min(int(max_chars), 40_000))
    index_text = "\n".join(index_lines)
    body_text = "\n\n".join(body_lines)
    truncated = False
    if len(index_text) >= cap:
        text = index_text[:cap]
        truncated = True
        note = f"\n\n... [truncated {len(index_text) - cap} chars]"
        text = text[: max(0, cap - len(note))] + note
    else:
        section = "\n\n--- 回答正文（节选） ---\n"
        remaining = cap - len(index_text) - len(section)
        if remaining <= 0:
            text = index_text
        elif len(body_text) > remaining:
            truncated = True
            body_part = body_text[:remaining]
            note = f"\n\n... [truncated {len(body_text) - remaining} chars]"
            text = index_text + section + body_part[: max(0, remaining - len(note))] + note
        else:
            text = index_text + section + body_text
    return {
        "url": f"https://www.zhihu.com/question/{qid}",
        "title": title,
        "content_type": "application/json (zhihu answers API)",
        "http_status": status,
        "fetch_mode": "zhihu-api",
        "likely_js_or_blocked": False,
        "truncated": truncated,
        "content": text,
    }


def _zhihu_voters_api_payload(
    url: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """Format /api/v4/answers/{id}/voters (who upvoted an answer)."""
    _sync_shared()
    match = re.search(r"/answers/(\d+)/voters", url) or re.search(
        r"/answer/(\d+)/voters", url
    )
    if not match:
        return None
    aid = match.group(1)
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    try:
        limit = max(1, min(50, int((qs.get("limit") or ["50"])[0])))
    except ValueError:
        limit = 50
    try:
        offset = max(0, int((qs.get("offset") or ["0"])[0]))
    except ValueError:
        offset = 0
    api_url = (
        f"https://www.zhihu.com/api/v4/answers/{aid}/voters"
        f"?limit={limit}&offset={offset}"
    )
    raw = b""
    data = None
    status = 0
    for attempt in range(2):
        try:
            raw, ctype, _final_url, status = _read_http_bytes(
                api_url,
                headers={
                    "Accept": "application/json, text/plain, */*",
                    "Referer": f"https://www.zhihu.com/answer/{aid}",
                    "User-Agent": BROWSER_UA,
                },
                timeout_s=timeout_s,
            )
        except Exception:
            raw, ctype, status = b"", "", 0
        if status < 400 and raw:
            try:
                data = json.loads(_decode_bytes(raw, ctype))
                break
            except Exception:
                data = None
        if attempt == 0:
            time.sleep(0.25)
    if status >= 400 or not raw or not isinstance(data, dict):
        return None
    voters = data.get("data") if isinstance(data.get("data"), list) else []
    paging = data.get("paging") if isinstance(data.get("paging"), dict) else {}
    total = paging.get("totals") if paging.get("totals") is not None else len(voters)
    lines = [f"知乎回答 {aid} 的赞同者（offset={offset}, 本页 {len(voters)} 人, totals={total}）:"]
    for i, voter in enumerate(voters, 1):
        if not isinstance(voter, dict):
            continue
        name = str(voter.get("name") or "").strip()
        token = str(voter.get("url_token") or voter.get("id") or "").strip()
        headline = _zhihu_clean_text(voter.get("headline"))
        line = f"[{i}] 昵称: {name or '（未知）'} | url_token: {token or '（无）'}"
        if headline:
            line += f" | 简介: {headline[:160]}"
        lines.append(line)
    text = "\n".join(lines).strip()
    cap = max(500, min(int(max_chars), 24_000))
    truncated = len(text) > cap
    if truncated:
        text = text[:cap] + f"\n\n... [truncated {len(text) - cap} chars]"
    return {
        "url": f"https://www.zhihu.com/answer/{aid}",
        "title": f"知乎回答 {aid} 的赞同者",
        "content_type": "application/json (zhihu voters API)",
        "http_status": status,
        "fetch_mode": "zhihu-voters-api",
        "likely_js_or_blocked": False,
        "truncated": truncated,
        "content": text,
    }


def _zhihu_question_voters_payload(
    qid: str, member: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """Find which answers under a question were upvoted by a given user.

    This supports multi-hop "A upvoted B's answer, B upvoted C's answer" questions
    without the caller manually issuing one voters request per answer.
    """
    _sync_shared()
    member = re.sub(r"\s+", " ", member or "").strip()
    if not member:
        return None
    answers, status = _zhihu_fetch_question_answers(qid, timeout_s=timeout_s)
    if not answers:
        return None
    wanted = member.casefold()
    checked = 0
    matches: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for idx, ans in enumerate(answers, 1):
        aid = str(ans.get("id") or "").strip()
        if not aid:
            continue
        checked += 1
        api_url = (
            f"https://www.zhihu.com/api/v4/answers/{aid}/voters?limit=50&offset=0"
        )
        try:
            raw, ctype, _final_url, vstatus = _read_http_bytes(
                api_url,
                headers={
                    "Accept": "application/json, text/plain, */*",
                    "Referer": f"https://www.zhihu.com/answer/{aid}",
                    "User-Agent": BROWSER_UA,
                },
                timeout_s=timeout_s,
            )
        except Exception:
            continue
        if vstatus == 429 or vstatus == 40352:
            break
        if vstatus >= 400 or not raw:
            continue
        try:
            vdata = json.loads(_decode_bytes(raw, ctype))
        except Exception:
            continue
        for voter in (vdata.get("data") or []) if isinstance(vdata, dict) else []:
            if not isinstance(voter, dict):
                continue
            if str(voter.get("name") or "").strip().casefold() == wanted:
                matches.append((idx, ans, voter))
                break
        time.sleep(0.08)
    lines = [
        f"知乎问题 {qid} 中，用户「{member}」赞同的回答"
        f"（已检查 {checked}/{len(answers)} 条回答的赞同者）:"
    ]
    if not matches:
        lines.append(
            "未找到匹配的赞同记录（可能赞同者超过接口返回上限、赞同列表不公开，或用户拼写不同）。"
        )
    for i, (idx, ans, voter) in enumerate(matches, 1):
        author = ans.get("author") if isinstance(ans.get("author"), dict) else {}
        name = str(author.get("name") or "").strip() or "（未知）"
        token = str(author.get("url_token") or author.get("id") or "").strip()
        headline = _zhihu_clean_text(author.get("headline"))
        aid = str(ans.get("id") or "").strip()
        votes = ans.get("voteup_count")
        voter_headline = _zhihu_clean_text(voter.get("headline"))
        lines.append(
            f"[{i}] 回答作者: {name} | url_token: {token or '（无）'} | "
            f"回答ID: {aid} | 赞同: {votes} | 原回答序号: {idx}"
        )
        lines.append(f"    回答URL: https://www.zhihu.com/question/{qid}/answer/{aid}")
        if headline:
            lines.append(f"    作者简介: {headline[:180]}")
        lines.append(
            f"    匹配赞同者: {str(voter.get('name') or '').strip()} | "
            f"赞同者简介: {voter_headline[:180] or '（空）'}"
        )
    text = "\n".join(lines).strip()
    cap = max(500, min(int(max_chars), 24_000))
    truncated = len(text) > cap
    if truncated:
        text = text[:cap] + f"\n\n... [truncated {len(text) - cap} chars]"
    return {
        "url": f"https://www.zhihu.com/question/{qid}?voters={urllib.parse.quote(member)}",
        "title": f"知乎问题 {qid} 中「{member}」赞同的回答",
        "content_type": "application/json (zhihu question voters resolver)",
        "http_status": status,
        "fetch_mode": "zhihu-question-voters",
        "likely_js_or_blocked": False,
        "truncated": truncated,
        "content": text,
    }


def _search_zhihu(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    """Search inside Zhihu (search_v3 API) using the saved login cookies.

    General engines rarely index the exact Zhihu discussion pages, returning event
    recaps instead.  This hook returns direct question/answer/article URLs in <1s.
    """
    _sync_shared()
    q = re.sub(r"site:\S+", " ", query or "", flags=re.IGNORECASE)
    q = re.sub(r"https?://\S+|(?:www\.)?zhihu\.com(?:/\S*)?", " ", q, flags=re.IGNORECASE)
    q = re.sub(r"\s+", " ", q).strip()
    if not q or q in {"知乎", "zhihu"}:
        return []
    api_url = (
        "https://www.zhihu.com/api/v4/search_v3?"
        + urllib.parse.urlencode(
            {
                "t": "general",
                "q": q[:120],
                "correction": "1",
                "offset": "0",
                "limit": "20",
                "filter_fields": "",
                "lc_idx": "0",
                "show_all_topics": "0",
            }
        )
    )
    try:
        raw, ctype, _final, status = _read_http_bytes(
            api_url,
            headers={
                "Accept": "application/json, text/plain, */*",
                "Referer": "https://www.zhihu.com/search?type=content&q=" + urllib.parse.quote(q[:120]),
                "User-Agent": BROWSER_UA,
            },
            timeout_s=timeout_s,
        )
    except Exception:
        return []
    if status >= 400 or not raw:
        return []
    try:
        data = json.loads(_decode_bytes(raw, ctype))
    except Exception:
        return []

    def _clean(val: Any) -> str:
        text = re.sub(r"<[^>]+>", " ", str(val or ""))
        return re.sub(r"\s+", " ", html.unescape(text)).strip()

    results: list[SearchResult] = []
    for item in (data.get("data") or [])[:40]:
        if not isinstance(item, dict):
            continue
        obj = item.get("object") if isinstance(item.get("object"), dict) else {}
        typ = str(obj.get("type") or "")
        highlight = item.get("highlight") if isinstance(item.get("highlight"), dict) else {}
        if typ == "answer":
            qinfo = obj.get("question") if isinstance(obj.get("question"), dict) else {}
            qid = str(qinfo.get("id") or "").strip()
            aid = str(obj.get("id") or "").strip()
            if not qid or not aid:
                continue
            title = _clean(qinfo.get("name") or highlight.get("title") or "知乎回答")
            url = f"https://www.zhihu.com/question/{qid}/answer/{aid}"
            author = obj.get("author") if isinstance(obj.get("author"), dict) else {}
            snippet = _clean(obj.get("excerpt") or highlight.get("description") or "")
            meta = f"答主: {author.get('name') or ''} | 赞同: {obj.get('voteup_count')} | 问题: {title}"
            results.append(SearchResult(title=title, url=url, snippet=f"{meta} | {snippet[:400]}", source="zhihu"))
        elif typ == "article":
            aid = str(obj.get("id") or "").strip()
            if not aid:
                continue
            title = _clean(obj.get("title") or highlight.get("title") or "知乎文章")
            snippet = _clean(obj.get("excerpt") or highlight.get("description") or "")
            results.append(
                SearchResult(
                    title=title,
                    url=f"https://zhuanlan.zhihu.com/p/{aid}",
                    snippet=snippet[:400],
                    source="zhihu",
                )
            )
        elif typ == "question":
            qid = str(obj.get("id") or "").strip()
            if not qid:
                continue
            title = _clean(obj.get("name") or obj.get("title") or highlight.get("title") or "知乎问题")
            snippet = _clean(obj.get("excerpt") or highlight.get("description") or "")
            results.append(
                SearchResult(
                    title=title,
                    url=f"https://www.zhihu.com/question/{qid}",
                    snippet=snippet[:400],
                    source="zhihu",
                )
            )
        if len(results) >= max_results:
            break
    return results[:max_results]


def search(query: str, max_results: int, timeout_s: float):
    return _search_zhihu(query, max_results, timeout_s)

def fetch_payload(url: str, *, max_chars: int, timeout_s: float | None = None) -> dict[str, Any] | None:
    _sync_shared()
    low = (url or "").lower()
    # /api/v4/answers/{id}/voters or friendly /answer/{id}/voters
    if ("/voters" in low and ("/answers/" in low or "/answer/" in low)):
        voters_payload = _zhihu_voters_api_payload(url, max_chars=max_chars, timeout_s=timeout_s)
        if voters_payload is not None:
            return voters_payload
    if "zhihu.com/question/" in low:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        member = (qs.get("voters") or [""])[0].strip()
        if member:
            match = re.search(r"zhihu\.com/question/(\d+)", url)
            if match:
                resolved = _zhihu_question_voters_payload(
                    match.group(1), member, max_chars=max_chars, timeout_s=timeout_s
                )
                if resolved is not None:
                    return resolved
        return _zhihu_question_api_payload(url, max_chars=max_chars, timeout_s=timeout_s)
    if "zhihu.com/people/" in low:
        return _zhihu_member_answers_api_payload(url, max_chars=max_chars, timeout_s=timeout_s)
    if "zhihu.com/search" in low:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        q = (qs.get("q") or [""])[0].strip()
        if q:
            rows = _search_zhihu(q, max_results=8, timeout_s=timeout_s)
            if rows:
                lines = [f"知乎站内搜索 {q}:"]
                for i, row in enumerate(rows, 1):
                    lines.append(f"{i}. {row.title}\n   URL: {row.url}\n   {row.snippet[:240]}")
                text = "\n".join(lines)
                return {
                    "url": url,
                    "title": f"知乎站内搜索：{q}",
                    "content_type": "application/json (zhihu search_v3 API)",
                    "http_status": 200,
                    "fetch_mode": "zhihu-search-api",
                    "likely_js_or_blocked": False,
                    "truncated": False,
                    "content": text[:max_chars],
                }
    return None


def prefers_browser(url: str) -> bool:
    _sync_shared()
    low = (url or "").lower()
    # Only main question/people pages may need browser fallback; zhuanlan articles are
    # served over plain HTTP, and rendering them in Playwright wasted 45s per fetch.
    return "zhihu.com/question/" in low or "zhihu.com/people/" in low


def ranking_suffixes(question: str) -> tuple[str, ...]:
    _sync_shared()
    if re.search(r"(知乎|zhihu)", question or "", re.IGNORECASE):
        return (
            "最高赞 回答 赞同数 排序",
            "高赞回答 转载 截图 汇总",
            "赞同数 排行榜 回答",
        )
    return ()

from .. import web_plugins as _wp
_OWN_NAMES: set[str] = set()
def _sync_shared() -> None:
    """Bind shared HTTP/text helpers from hb_agent.web_plugins at call time.

    Tests and runtime patch web_plugins helpers (e.g. _read_http_bytes), so we refresh
    these references on every plugin entry instead of copying them once at import.
    """
    g = globals()
    for _k in dir(_wp):
        if _k not in _OWN_NAMES:
            try:
                g[_k] = getattr(_wp, _k)
            except Exception:
                continue

_OWN_NAMES = set(globals())
