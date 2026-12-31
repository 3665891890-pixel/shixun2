"""On-demand site plugin: Weibo status/profile API + mobile mirror + ranking hints.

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

_WEIBO_BASE62 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _weibo_bid_to_mid(token: str) -> str:
    """Convert a Weibo base62 status id (URL segment) to its numeric mid."""
    token = token.strip()
    if not token:
        return ""
    if token.isdigit():
        return token
    if any(ch not in _WEIBO_BASE62 for ch in token):
        return ""
    parts: list[str] = []
    end = len(token)
    while end > 0:
        chunk = token[max(0, end - 4):end]
        value = 0
        for ch in chunk:
            value = value * 62 + _WEIBO_BASE62.index(ch)
        parts.append(str(value).zfill(7) if end > 4 else str(value))
        end -= 4
    return "".join(reversed(parts))

def _weibo_status_mid(url: str) -> str:
    """Extract the numeric status id from weibo.com / m.weibo.cn status URLs."""
    for pat in (
        r"(?:weibo\.com|m\.weibo\.cn)/(?:status|detail)/([0-9A-Za-z]+)",
        r"weibo\.com/\d+/([0-9A-Za-z]+)",
        r"weibo\.com/p/100505\d+/([0-9A-Za-z]+)",
    ):
        m = re.search(pat, url)
        if m and m.group(1) not in ("u", "p", "status", "detail", "home"):
            return _weibo_bid_to_mid(m.group(1))
    return ""

def _weibo_uid_from_url(url: str) -> str:
    for pat in (
        r"(?:weibo\.com|m\.weibo\.cn)/u/(\d+)",
        r"weibo\.com/p/100505(\d+)",
        r"m\.weibo\.cn/profile/(\d+)",
        r"weibo\.com/(\d+)(?:[/?#]|$)",
    ):
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return ""

def _weibo_time_text(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        from datetime import datetime

        return datetime.strptime(text, "%a %b %d %H:%M:%S %z %Y").strftime("%Y-%m-%d %H:%M")
    except Exception:
        return text

def _weibo_status_api_payload(
    url: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """Read a Weibo post via the desktop status API and OCR its ranking images.

    Ranking posts (e.g. “9月粉丝互动榜”) carry the winner nicknames in the attached
    image, not in the text.  The desktop endpoint works with the saved browser
    cookies and returns `pic_infos` in <1s, unlike the 35s login-walled browser path.
    """
    mid = _weibo_status_mid(url)
    if not mid:
        return None
    api_url = f"https://weibo.com/ajax/statuses/show?id={mid}"
    try:
        raw, ctype, _final_url, status = _read_http_bytes(
            api_url,
            headers={
                "Accept": "application/json, text/plain, */*",
                "Referer": "https://weibo.com/",
                "X-Requested-With": "XMLHttpRequest",
                "User-Agent": BROWSER_UA,
            },
            timeout_s=timeout_s,
        )
    except Exception:
        return None
    if status >= 400 or not raw:
        return None
    try:
        data = json.loads(_decode_bytes(raw, ctype))
    except Exception:
        return None
    if not isinstance(data, dict) or not (data.get("idstr") or data.get("id")):
        return None

    user = data.get("user") if isinstance(data.get("user"), dict) else {}
    author = str(user.get("screen_name") or user.get("name") or "").strip()
    created = _weibo_time_text(str(data.get("created_at") or ""))
    body = str(data.get("text_raw") or data.get("text") or "")
    body = html.unescape(re.sub(r"<[^>]+>", " ", body))
    body = re.sub(r"\s+", " ", body).strip()

    image_urls: list[str] = []
    pic_infos = data.get("pic_infos") if isinstance(data.get("pic_infos"), dict) else {}
    for info in pic_infos.values():
        if not isinstance(info, dict):
            continue
        for bucket in ("large", "original", "mw2000", "bmiddle"):
            part = info.get(bucket)
            if isinstance(part, dict) and part.get("url"):
                image_urls.append(str(part["url"]))
                break
    if not image_urls:
        for pic in data.get("pics") or []:
            if isinstance(pic, dict):
                u = pic.get("large", {}).get("url") or pic.get("url")
                if u:
                    image_urls.append(str(u))
    # De-duplicate while preserving order.
    image_urls = list(dict.fromkeys(image_urls))

    lines = [
        f"微博正文 (id={mid})",
        f"作者: {author or '（未知）'}",
        f"发布时间: {created or '（未知）'}",
        "",
        body or "（无正文）",
    ]
    if data.get("retweeted_status") and isinstance(data["retweeted_status"], dict):
        rt = data["retweeted_status"]
        rt_text = re.sub(r"<[^>]+>", " ", str(rt.get("text_raw") or rt.get("text") or ""))
        rt_text = re.sub(r"\s+", " ", html.unescape(rt_text)).strip()
        if rt_text:
            lines += ["", "转发原文: " + rt_text[:800]]
    lines.append("")
    if image_urls:
        lines.append(f"附图片数: {len(image_urls)}")
    else:
        lines.append("附图片数: 0（本微博无图片）")

    ocr_lines: list[str] = []
    if image_urls:
        try:
            from .. import ocr_plugin

            if ocr_plugin.is_enabled():
                for idx, img_url in enumerate(image_urls[:4], 1):
                    try:
                        img_raw, _ict, _iu, img_status = _read_http_bytes(
                            img_url,
                            headers={
                                "Referer": "https://weibo.com/",
                                "User-Agent": BROWSER_UA,
                            },
                            timeout_s=timeout_s,
                        )
                        if img_status >= 400 or not img_raw:
                            continue
                        ocr_res = ocr_plugin.ocr_image(img_raw)
                        ocr_text = str(ocr_res.get("text") or "").strip()
                        if ocr_res.get("ok") and ocr_text:
                            ocr_lines.append(f"[图片{idx}] {ocr_text[:1600]}")
                    except Exception:
                        continue
        except Exception:
            pass

    if ocr_lines:
        lines += ["", "图片 OCR 文本（榜单/海报文字以此为准）:", "\n\n".join(ocr_lines)]
    lines += ["", "原图链接:", *image_urls[:4]]

    text = "\n".join(lines).strip()
    cap = max(500, min(int(max_chars), 24_000))
    truncated = len(text) > cap
    if truncated:
        text = text[:cap] + f"\n\n... [truncated {len(text) - cap} chars]"
    return {
        "url": f"https://weibo.com/{user.get('idstr') or user.get('id') or 'status'}/{mid}",
        "title": f"微博 {author or mid}: {body[:40]}",
        "content_type": "application/json (weibo status API + OCR)",
        "http_status": status,
        "fetch_mode": "weibo-api",
        "likely_js_or_blocked": False,
        "truncated": truncated,
        "content": text,
    }

def _weibo_user_posts_payload(
    url: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """List a Weibo user's recent posts via `mymblog` (with ranking-post filter).

    This is how a question about “2026年9月粉丝互动榜” finds the actual result post
    published in October instead of stopping at the September preview post.
    """
    uid = _weibo_uid_from_url(url)
    if not uid:
        return None
    posts: list[dict[str, Any]] = []
    seen: set[str] = set()
    pages_scanned = 0
    for page in range(1, 16):
        api_url = f"https://weibo.com/ajax/statuses/mymblog?uid={uid}&page={page}&feature=0"
        try:
            raw, ctype, _final_url, status = _read_http_bytes(
                api_url,
                headers={
                    "Accept": "application/json, text/plain, */*",
                    "Referer": f"https://weibo.com/u/{uid}",
                    "X-Requested-With": "XMLHttpRequest",
                    "User-Agent": BROWSER_UA,
                },
                timeout_s=timeout_s,
            )
        except Exception:
            break
        if status >= 400 or not raw:
            break
        try:
            payload = json.loads(_decode_bytes(raw, ctype))
        except Exception:
            break
        items = payload.get("data", {}).get("list") if isinstance(payload.get("data"), dict) else None
        if not isinstance(items, list) or not items:
            break
        pages_scanned = page
        for mb in items:
            if not isinstance(mb, dict):
                continue
            mid = str(mb.get("idstr") or mb.get("id") or "").strip()
            if not mid or mid in seen:
                continue
            seen.add(mid)
            text = str(mb.get("text_raw") or mb.get("text") or "")
            text = html.unescape(re.sub(r"<[^>]+>", " ", text))
            text = re.sub(r"\s+", " ", text).strip()
            pic_ids = mb.get("pic_ids") if isinstance(mb.get("pic_ids"), list) else []
            posts.append(
                {
                    "id": mid,
                    "created_at": str(mb.get("created_at") or "").strip(),
                    "date": _weibo_time_text(str(mb.get("created_at") or "")),
                    "text": text,
                    "pics": len(pic_ids),
                }
            )
        if len(items) < 5:
            break
    if not posts:
        return None

    relevant_re = re.compile(
        r"互动榜|互动榜单|粉丝榜|榜单|排名|排行榜|中奖|获奖|名单|公示|抽奖|粉丝互动|月榜|月度|揭晓|公布"
    )
    relevant = [p for p in posts if relevant_re.search(p["text"])]
    recent = posts[:25]
    shown: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in relevant[:50] + recent:
        if item["id"] in seen_ids:
            continue
        seen_ids.add(item["id"])
        shown.append(item)

    def _line(p: dict[str, Any]) -> str:
        snippet = p["text"][:160] + ("…" if len(p["text"]) > 160 else "")
        date = p["date"] or p["created_at"] or "（未知时间）"
        return (
            f"{date} | id={p['id']} | pics={p['pics']} | "
            f"https://weibo.com/{uid}/{p['id']} | {snippet or '（无正文）'}"
        )

    lines = [
        f"微博用户 {uid} 的微博（mymblog API，已扫描 {pages_scanned} 页，共 {len(posts)} 条）",
        f"扫描到的最早一条时间: {posts[-1]['date'] or posts[-1]['created_at']}",
        "",
        "== 可能相关的榜单/名单/公布类微博（优先看这里）==",
    ]
    if relevant:
        lines += [_line(p) for p in relevant[:50]]
    else:
        lines.append("（未找到含“榜/名单/公布”等关键词的微博）")
    lines += ["", "== 最近 25 条微博 =="]
    lines += [_line(p) for p in recent]

    text = "\n".join(lines).strip()
    cap = max(500, min(int(max_chars), 24_000))
    truncated = len(text) > cap
    if truncated:
        text = text[:cap] + f"\n\n... [truncated {len(text) - cap} chars]"
    return {
        "url": f"https://weibo.com/u/{uid}",
        "title": f"微博用户 {uid} 的微博列表",
        "content_type": "application/json (weibo mymblog API)",
        "http_status": 200,
        "fetch_mode": "weibo-api",
        "likely_js_or_blocked": False,
        "truncated": truncated,
        "content": text,
    }

def _weibo_mirror_url(url: str) -> str | None:
    """Map weibo.com profile URLs to the mobile mirror that renders without login."""
    _sync_shared()
    parsed = urllib.parse.urlparse(url)
    if "weibo.com" not in parsed.netloc:
        return None
    match = re.search(r"/u/(\d+)", parsed.path) or re.search(r"/p/100505(\d+)", parsed.path)
    if match:
        return f"https://m.weibo.cn/u/{match.group(1)}"
    return None


def rewrite_url(url: str) -> str | None:
    _sync_shared()
    return _weibo_mirror_url(url)


def fetch_payload(url: str, *, max_chars: int, timeout_s: float | None = None) -> dict[str, Any] | None:
    _sync_shared()
    if _weibo_status_mid(url):
        return _weibo_status_api_payload(url, max_chars=max_chars, timeout_s=timeout_s)
    if _weibo_uid_from_url(url):
        return _weibo_user_posts_payload(url, max_chars=max_chars, timeout_s=timeout_s)
    return None


def prefers_browser(url: str) -> bool:
    _sync_shared()
    low = (url or "").lower()
    return "weibo.com" in low or "weibo.cn" in low


def ranking_suffixes(question: str) -> tuple[str, ...]:
    _sync_shared()
    if re.search(r"(微博|weibo)", question or "", re.IGNORECASE):
        return (
            "互动榜 排名 截图 昵称",
            "榜单 转发 评论 截图 汇总",
            "互动榜 转载 汇总",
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
