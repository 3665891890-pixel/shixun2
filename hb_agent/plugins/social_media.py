"""On-demand site plugin: Social login-wall render hint + ranking hints.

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



def prefers_browser(url: str) -> bool:
    _sync_shared()
    low = (url or "").lower()
    return "douyin.com" in low or "xiaohongshu.com" in low


def ranking_suffixes(question: str) -> tuple[str, ...]:
    _sync_shared()
    q = question or ""
    if re.search(r"(抖音|douyin|快手)", q, re.IGNORECASE):
        return (
            "点赞 最多的视频 数据 截图",
            "视频 转载 汇总 点赞数",
            "播放量 排行 榜单",
        )
    if re.search(r"(小红书|xiaohongshu)", q, re.IGNORECASE):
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
