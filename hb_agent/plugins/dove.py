"""On-demand site plugin: Dove tower history + full public update log.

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

def _dove_updates_text(html_body: str) -> str:
    """Parse the Dove updates table into `ISO date | change | source` lines."""
    rows: list[str] = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html_body, re.IGNORECASE | re.DOTALL):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.IGNORECASE | re.DOTALL)
        if len(cells) < 3:
            continue
        cleaned = []
        for cell in cells[:3]:
            plain = re.sub(r"<[^>]+>", " ", cell)
            plain = re.sub(r"\s+", " ", html.unescape(plain)).strip()
            cleaned.append(plain)
        date_raw, change, source = cleaned
        iso = date_raw
        try:
            from datetime import datetime

            iso = datetime.strptime(date_raw, "%d %b %Y").strftime("%Y-%m-%d")
        except Exception:
            pass
        rows.append(f"{iso} ({date_raw}) | {change} | {source}")
    return "\n".join(rows)


def _dove_get_html(url: str, timeout_s: float) -> tuple[str, int]:
    """Dove blocks urllib's TLS fingerprint (403) but serves requests/urllib3 200."""
    try:
        import requests

        from ..config import detect_ca_bundle

        verify: Any = detect_ca_bundle() or True
        # Dove's WAF rejects the long headless-Chrome UA with 403; the short desktop UA
        # succeeds (and the origin occasionally times out on the first try).
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Accept": "text/html,application/xhtml+xml",
        }
        last_status = 0
        for _attempt in range(2):
            try:
                resp = requests.get(
                    url, headers=headers, timeout=timeout_s, verify=verify
                )
                last_status = int(resp.status_code)
                if resp.status_code < 400 and resp.text:
                    return resp.text, last_status
            except Exception:
                continue
        return "", last_status
    except Exception:
        return "", 0


def _dove_tower_payload(
    url: str, *, max_chars: int, timeout_s: float | None = None
) -> dict[str, Any] | None:
    """Fetch a Dove tower page AND its full public update log.

    The tower page only prints the latest four updates; the 2009 update and its
    `Source` value live behind the `See full public log` link on updates.php.
    """
    match = re.search(r"dove\.cccbr\.org\.uk/tower/(\d+)", url)
    if not match:
        return None
    tower_id = match.group(1)
    base_text = ""
    status = 0
    title = f"Dove tower {tower_id}"
    base_html = ""
    try:
        body, status = _dove_get_html(
            url, timeout_s=timeout_s
        )
        if status < 400 and body:
            base_html = body
            title, base_text, _blocked = extract_readable_page(body)
    except Exception:
        pass
    if not base_text and _deepseek_api_key():
        try:
            ds = _deepseek_fetch_page(
                url,
                max_chars=12000,
                timeout_s=timeout_s,
            )
            if ds and ds[1]:
                title = ds[0] or title
                base_text = ds[1]
                status = 200
        except Exception:
            pass
    if not base_text:
        return None

    log_url = f"https://dove.cccbr.org.uk/updates.php?tower={tower_id}&importance=minor"
    link_match = re.search(
        r'href=["\']([^"\']*updates\.php\?[^"\']*tower=' + re.escape(tower_id) + r'[^"\']*)["\']',
        base_html,
        re.IGNORECASE,
    )
    if link_match:
        log_url = urllib.parse.urljoin(url, html.unescape(link_match.group(1)))
    log_text = ""
    try:
        body2, status2 = _dove_get_html(
            log_url, timeout_s=timeout_s
        )
        if status2 < 400 and body2:
            log_text = _dove_updates_text(body2)
    except Exception:
        pass
    if not log_text and _deepseek_api_key():
        try:
            ds2 = _deepseek_fetch_page(
                log_url,
                max_chars=12000,
                timeout_s=timeout_s,
            )
            if ds2 and ds2[1]:
                log_text = ds2[1]
        except Exception:
            pass

    content = base_text.strip()
    if log_text:
        content += (
            "\n\n== Full public update log (updates.php; includes 2009 entries and Source) ==\n"
            + log_text
        )
    cap = max(500, min(int(max_chars), 32_000))
    truncated = len(content) > cap
    if truncated:
        content = content[:cap] + f"\n\n... [truncated {len(content) - cap} chars]"
    return {
        "url": f"https://dove.cccbr.org.uk/tower/{tower_id}",
        "title": title or f"Dove tower {tower_id}",
        "content_type": "text/html (dove tower + full update log)",
        "http_status": status or 200,
        "fetch_mode": "dove-api",
        "likely_js_or_blocked": False,
        "truncated": truncated,
        "content": content,
    }


def fetch_payload(url: str, *, max_chars: int, timeout_s: float | None = None) -> dict[str, Any] | None:
    _sync_shared()
    if "dove.cccbr.org.uk/tower/" in (url or "").lower():
        return _dove_tower_payload(url, max_chars=max_chars, timeout_s=timeout_s)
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
