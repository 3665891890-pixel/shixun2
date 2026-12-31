"""Optional Firecrawl fetch provider plugin (third-party scrape API).

Enabled only when ``FIRECRAWL_API_KEY`` is set (registration grants credits).
Installed through the wrapper's provider chain, never by patching dsh core:
plain HTTP -> Firecrawl (if keyed) -> headless Chromium -> Jina reader.

Self-implemented HTTP extraction remains the zero-dependency baseline, per the
course guidance that third-party providers are optional accelerators.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .config import build_ssl_context

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
DEFAULT_SCRAPE_TIMEOUT_S = 12.0


def is_enabled() -> bool:
    return bool(os.environ.get("FIRECRAWL_API_KEY", "").strip())


def unavailable_reason() -> str | None:
    if not is_enabled():
        return "FIRECRAWL_API_KEY is not set."
    return None


def scrape_markdown(url: str, *, timeout_s: float | None = None, max_chars: int = 2500) -> dict[str, Any]:
    """Scrape one URL via Firecrawl and return a fetch-shaped payload."""
    key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not key:
        raise RuntimeError(unavailable_reason() or "Firecrawl disabled")
    body = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode("utf-8")
    req = urllib.request.Request(
        FIRECRAWL_SCRAPE_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    timeout = timeout_s if timeout_s is not None else DEFAULT_SCRAPE_TIMEOUT_S
    with urllib.request.urlopen(req, timeout=timeout, context=build_ssl_context()) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    data = payload.get("data") or {}
    markdown = str(data.get("markdown") or "").strip()
    metadata = data.get("metadata") or {}
    title = str(metadata.get("title") or "")
    status = int(metadata.get("statusCode") or 200)
    truncated = len(markdown) > max_chars
    if truncated:
        markdown = markdown[:max_chars] + f"\n\n... [truncated {len(markdown) - max_chars} chars]"
    result: dict[str, Any] = {
        "url": url,
        "title": title,
        "content_type": "text/markdown (firecrawl)",
        "http_status": status,
        "fetch_mode": "firecrawl",
        "likely_js_or_blocked": len(markdown) < 120 or status >= 400,
        "truncated": truncated,
        "content": markdown,
    }
    if result["likely_js_or_blocked"]:
        result["warning"] = "Firecrawl returned little text or an error status; try another source."
    return result
