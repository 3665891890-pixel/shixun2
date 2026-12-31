"""On-demand site plugin: YouTube Data API channel most-viewed helper.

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

def _youtube_top_video_payload(
    url: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """Optional YouTube Data API handler for channel most-viewed videos.

    Requires YOUTUBE_API_KEY. Without a key YouTube is blocked from this network
    (connection reset) and this returns None so normal fetch/search fallback runs.
    """
    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        return None
    match = re.search(r"youtube\.com/@([^/?#]+)", url)
    if not match:
        return None
    handle = match.group(1)
    try:
        channel_raw, ctype, _u, status = _read_http_bytes(
            "https://www.googleapis.com/youtube/v3/channels"
            f"?part=snippet%2CcontentDetails&forHandle=%40{urllib.parse.quote(handle)}&key={api_key}",
            headers={"Accept": "application/json"},
            timeout_s=timeout_s,
        )
        if status >= 400:
            return None
        payload = json.loads(_decode_bytes(channel_raw, ctype))
        items = payload.get("items") if isinstance(payload, dict) else []
        if not items:
            return None
        channel_id = items[0].get("id")
        uploads = items[0].get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
        if not channel_id and not uploads:
            return None
        search_url = (
            "https://www.googleapis.com/youtube/v3/search?part=snippet&order=viewCount"
            f"&channelId={channel_id}&type=video&maxResults=8&key={api_key}"
        )
        search_raw, sctype, _su, sstatus = _read_http_bytes(
            search_url,
            headers={"Accept": "application/json"},
            timeout_s=timeout_s,
        )
        if sstatus >= 400:
            return None
        sdata = json.loads(_decode_bytes(search_raw, sctype))
        sitems = sdata.get("items") if isinstance(sdata, dict) else []
        if not sitems:
            return None
        video_ids = [str(it.get("id", {}).get("videoId") or "") for it in sitems if isinstance(it, dict)]
        video_ids = [v for v in video_ids if v]
        stats_map: dict[str, dict[str, Any]] = {}
        if video_ids:
            v_url = (
                "https://www.googleapis.com/youtube/v3/videos?part=snippet,statistics"
                f"&id={','.join(video_ids[:8])}&key={api_key}"
            )
            vraw, vctype, _vu, vstatus = _read_http_bytes(
                v_url,
                headers={"Accept": "application/json"},
                timeout_s=timeout_s,
            )
            if vstatus < 400:
                vdata = json.loads(_decode_bytes(vraw, vctype))
                for vit in vdata.get("items") or []:
                    if isinstance(vit, dict) and vit.get("id"):
                        stats_map[str(vit["id"])] = vit
        rows: list[tuple[int, str]] = []
        for idx, it in enumerate(sitems):
            if not isinstance(it, dict):
                continue
            vid = str(it.get("id", {}).get("videoId") or "")
            snip = it.get("snippet") if isinstance(it.get("snippet"), dict) else {}
            title = str(snip.get("title") or "").strip()
            views = None
            if vid in stats_map:
                st = stats_map[vid].get("statistics") if isinstance(stats_map[vid].get("statistics"), dict) else {}
                try:
                    views = int(st.get("viewCount") or 0)
                except Exception:
                    views = None
            rows.append((views if views is not None else -1, f"{title} | videoId={vid} | views={views} | https://www.youtube.com/watch?v={vid}"))
        rows.sort(key=lambda x: x[0], reverse=True)
        lines = [f"YouTube channel @{handle} (channelId={channel_id}) 按播放量排序的候选视频:"]
        lines += [f"[{i}] {line}" for i, (_, line) in enumerate(rows[:8], 1)]
        text = "\n".join(lines)
        cap = max(500, min(int(max_chars), 24_000))
        return {
            "url": url,
            "title": f"YouTube @{handle} 最高播放视频（Data API）",
            "content_type": "application/json (youtube data api)",
            "http_status": 200,
            "fetch_mode": "youtube-api",
            "likely_js_or_blocked": False,
            "truncated": len(text) > cap,
            "content": text[:cap],
        }
    except Exception:
        return None


def fetch_payload(url: str, *, max_chars: int, timeout_s: float | None = None) -> dict[str, Any] | None:
    _sync_shared()
    if "youtube.com/@" in (url or "").lower():
        return _youtube_top_video_payload(url, max_chars=max_chars, timeout_s=timeout_s)
    return None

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
