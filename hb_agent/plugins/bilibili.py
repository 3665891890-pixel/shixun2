"""On-demand site plugin: Bilibili search backend + video API + ranking hints.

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

def _search_bilibili(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    """Bilibili web search API (video search); used for B站/UP主/视频 questions.

    General engines miss niche video descriptions and take several seconds; this API
    returns the exact BV id in <1s, and `fetch_page` on the BV URL then reads the
    video description (which contains credit lists like 像素画：石西籽).
    """
    _sync_shared()
    api_url = (
        "https://api.bilibili.com/x/web-interface/search/type?search_type=video&keyword="
        + urllib.parse.quote(query[:200])
    )
    try:
        raw, ctype, _final, status = _read_http_bytes(
            api_url,
            headers={
                "Accept": "application/json",
                "Referer": "https://search.bilibili.com/",
                "User-Agent": BROWSER_UA,
            },
            timeout_s=timeout_s,
        )
    except Exception:
        return []
    if status != 200 or not raw:
        return []
    try:
        payload = json.loads(_decode_bytes(raw, ctype))
    except Exception:
        return []
    if payload.get("code") not in (0, None):
        return []
    rows = ((payload.get("data") or {}).get("result") or [])
    results: list[SearchResult] = []
    for item in rows[: max(1, min(int(max_results) * 2, 20))]:
        if not isinstance(item, dict):
            continue
        bvid = str(item.get("bvid") or "").strip()
        if not bvid:
            continue
        title = re.sub(r"<[^>]+>", "", str(item.get("title") or ""))
        title = _clean_text(title)
        author = _clean_text(str(item.get("author") or ""))
        desc = _clean_text(str(item.get("description") or ""))
        snippet = (f"UP主: {author} | " if author else "") + desc[:600]
        results.append(
            SearchResult(
                title=title or bvid,
                url=f"https://www.bilibili.com/video/{bvid}",
                snippet=snippet,
                source="bilibili",
            )
        )
    return results[:max_results]

def _bilibili_video_api_payload(
    url: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """Read a Bilibili video's title/owner/description via the public view API.

    The HTML page is JS-gated/412 without the right headers; the view API returns the
    full 简介 (credit lists such as `像素画：石西籽`) in <1s.
    """
    match = re.search(r"bilibili\.com/video/(BV[0-9A-Za-z]+)", url)
    if not match:
        return None
    bvid = match.group(1)
    api_url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
    try:
        raw, ctype, final_url, status = _read_http_bytes(
            api_url,
            headers={
                "Accept": "application/json",
                "Referer": "https://www.bilibili.com/",
                "User-Agent": BROWSER_UA,
            },
            timeout_s=timeout_s,
        )
    except Exception:
        return None
    if status >= 400 or not raw:
        return None
    try:
        payload = json.loads(_decode_bytes(raw, ctype))
    except Exception:
        return None
    if payload.get("code") not in (0, None):
        return None
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if not data:
        return None
    title = str(data.get("title") or bvid).strip()
    owner = data.get("owner") if isinstance(data.get("owner"), dict) else {}
    owner_name = str(owner.get("name") or "").strip()
    desc = str(data.get("desc") or "").strip()
    stat = data.get("stat") if isinstance(data.get("stat"), dict) else {}
    lines = [
        f"标题: {title}",
        f"BV号: {bvid}",
        f"UP主: {owner_name}",
        f"发布时间: {data.get('pubdate')}",
        f"播放: {stat.get('view')} | 点赞: {stat.get('like')} | 收藏: {stat.get('favorite')}",
        "",
        "视频简介/制作名单:",
        desc or "（无简介）",
    ]
    pages = data.get("pages")
    if isinstance(pages, list) and len(pages) > 1:
        parts = [f"{p.get('page')}. {p.get('part')}" for p in pages[:10] if isinstance(p, dict)]
        if parts:
            lines.append("\n分P: " + " | ".join(parts))
    text = "\n".join(lines).strip()
    cap = max(500, min(int(max_chars), 24_000))
    truncated = len(text) > cap
    if truncated:
        text = text[:cap] + f"\n\n... [truncated {len(text) - cap} chars]"
    return {
        "url": f"https://www.bilibili.com/video/{bvid}",
        "title": title,
        "content_type": "application/json (bilibili view API)",
        "http_status": status,
        "fetch_mode": "bilibili-api",
        "likely_js_or_blocked": False,
        "truncated": truncated,
        "content": text,
    }


def search(query: str, max_results: int, timeout_s: float):
    _sync_shared()
    return _search_bilibili(query, max_results, timeout_s)


def fetch_payload(url: str, *, max_chars: int, timeout_s: float | None = None) -> dict[str, Any] | None:
    _sync_shared()
    if "bilibili.com/video/" in (url or "").lower():
        return _bilibili_video_api_payload(url, max_chars=max_chars, timeout_s=timeout_s)
    return None


def ranking_suffixes(question: str) -> tuple[str, ...]:
    _sync_shared()
    if re.search(r"(B\s*站|bilibili|哔哩哔哩)", question or "", re.IGNORECASE):
        return (
            "播放量 排行 榜单 截图",
            "点赞 收藏 数据 汇总",
            "排行榜 转载 截图",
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
