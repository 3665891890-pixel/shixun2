"""Optional Playwright headless-browser plugin for JS-rendered dynamic pages.

This module is deliberately self-contained and optional: when Playwright is not
installed, nothing here touches Chromium and the benchmark agent keeps using the
zero-dependency HTTP fetcher. Install it on demand:

    pip install playwright && playwright install chromium

Activation (environment variables):
- ``HB_BROWSER_FETCH`` (or legacy ``HB_ENABLE_BROWSER_FETCH``):
  ``auto`` (default: on when ``playwright`` is importable), ``1/true/on``, or
  ``0/false/off`` to force-disable.
- ``HB_BROWSER_TIMEOUT_MS``: navigation/render timeout in milliseconds (default 20000).
- ``HB_BROWSER_MAX_CHARS``: extracted text cap for browser-rendered pages (default 12000).

The plugin inherits proxy and temporary CA bundle environment variables from the
Harness Bench runner so Chromium can reach pages through the same network path.
"""

from __future__ import annotations

import importlib.util
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .config import CA_ENV_VARS

ROOT_DIR = Path(__file__).resolve().parents[1]


DEFAULT_BROWSER_TIMEOUT_MS = 0  # 0 = no agent-imposed browser timer
DEFAULT_BROWSER_MAX_CHARS = 2_500
MIN_FETCH_CHARS = 500
MAX_FETCH_CHARS = 40_000
BROWSER_TOOL_NAME = "browser_fetch"

_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")

# The sync Playwright API is not safe to drive from multiple threads at once.
_BROWSER_LOCK = threading.Lock()


class BrowserUnavailableError(RuntimeError):
    """Raised when the browser plugin is explicitly requested but cannot run."""


def browser_fetch_mode() -> str:
    """Return the configured mode: ``auto``, ``on``, or ``off``."""
    raw = (
        os.environ.get("HB_BROWSER_FETCH")
        or os.environ.get("HB_ENABLE_BROWSER_FETCH")
        or ""
    ).strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in _FALSY:
        return "off"
    if raw in _TRUTHY:
        return "on"
    return "auto"


def playwright_installed() -> bool:
    """Return True when the optional ``playwright`` Python package is importable."""
    try:
        return importlib.util.find_spec("playwright") is not None
    except (ImportError, ValueError):
        return False


def is_enabled() -> bool:
    """Return True when the browser plugin should be exposed and auto-fallback used."""
    mode = browser_fetch_mode()
    if mode == "off":
        return False
    return playwright_installed()


def unavailable_reason() -> str | None:
    """Return a human-readable reason when the plugin cannot run, else None."""
    mode = browser_fetch_mode()
    if mode == "off":
        return "Playwright browser plugin is disabled (HB_BROWSER_FETCH=off)."
    if not playwright_installed():
        return (
            "Playwright is not installed. Run: pip install playwright && playwright install chromium"
        )
    return None


def browser_timeout_ms() -> int:
    """Resolve the browser timeout from the environment with a safe floor."""
    try:
        value = int(os.environ.get("HB_BROWSER_TIMEOUT_MS", str(DEFAULT_BROWSER_TIMEOUT_MS)))
    except ValueError:
        value = DEFAULT_BROWSER_TIMEOUT_MS
    if value <= 0:
        return 0
    return max(2_000, min(value, 120_000))


def browser_max_chars() -> int:
    """Resolve the extracted-text cap for browser-rendered pages."""
    try:
        value = int(os.environ.get("HB_BROWSER_MAX_CHARS", str(DEFAULT_BROWSER_MAX_CHARS)))
    except ValueError:
        value = DEFAULT_BROWSER_MAX_CHARS
    return max(MIN_FETCH_CHARS, min(value, MAX_FETCH_CHARS))


def _storage_state_path() -> Path | None:
    """Resolve a saved login state (cookies) for logged-in rendering.

    Several v2 questions live behind a login wall (zhihu answer ranking, weibo fan
    interaction boards, douyin profile fields).  Rendering anonymously can never see
    them, so when the user has signed in once via ``tools/login_helper.py`` the saved
    cookies are reused for every later run.  Nothing is fabricated: the browser
    simply carries the user's own session.  Disable with ``HB_BROWSER_STATE=off``.
    """
    raw = os.environ.get("HB_BROWSER_STATE", "").strip()
    if raw.lower() in ("off", "0", "none"):
        return None
    candidate = Path(raw) if raw else ROOT_DIR / ".browser_state" / "state.json"
    try:
        if candidate.is_file() and candidate.stat().st_size > 2:
            return candidate
    except OSError:
        return None
    return None


def _playwright_proxy_config() -> dict[str, str] | None:
    """Resolve proxy URL from environment for headless Chromium."""
    proxy = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or os.environ.get("ALL_PROXY")
        or os.environ.get("all_proxy")
        or ""
    ).strip()
    if not proxy:
        return None
    try:
        from urllib.parse import urlparse

        host = (urlparse(proxy).hostname or "").lower()
        if host in {"localhost", "::1", "0.0.0.0"} or host.startswith("127."):
            # Local loopback proxy is Runner's model-call monitor; Chromium web
            # navigation should connect directly instead of hanging behind it.
            return None
    except Exception:
        pass
    bypass = (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").strip()
    cfg: dict[str, str] = {"server": proxy}
    if bypass:
        cfg["bypass"] = bypass
    return cfg


def _origin_unreachable_reason(url: str) -> str | None:
    """TCP preflight before launching Chromium.

    Avoids launching an infinite-timeout Playwright navigation against a host
    that cannot even establish a TCP connection (this used to consume the whole
    180s Runner budget).  When a real non-loopback proxy is configured we skip
    the preflight so proxy-only networks keep working.
    """
    try:
        from urllib.parse import urlparse

        from .web_plugins import (
            _connect_with_deadline,
            _should_bypass_loopback_proxy,
            connect_timeout_s,
        )

        proxies = {
            k: v for k, v in os.environ.items()
            if k.lower() in ("http_proxy", "https_proxy", "all_proxy") and v.strip()
        }
        if proxies and not _should_bypass_loopback_proxy():
            return None
        parsed = urlparse(url)
        host = parsed.hostname
        if not host:
            return None
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        sock = _connect_with_deadline(host, port, connect_timeout_s(), None)
        try:
            sock.close()
        except Exception:
            pass
        return None
    except Exception as exc:
        return (
            f"Origin host unreachable ({type(exc).__name__}: {str(exc)[:140]});"
            " browser navigation skipped — do not retry this domain with browser_fetch."
        )


def _load_sync_playwright() -> Callable[[], Any]:
    """Import Playwright lazily so the base agent stays zero-dependency."""
    if not playwright_installed():
        raise BrowserUnavailableError(
            "Playwright is not installed. Run: pip install playwright && playwright install chromium"
        )
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - broken installs
        raise BrowserUnavailableError(f"Failed to import Playwright: {exc}") from exc
    return sync_playwright


_XHR_DATA_HINT_RE = re.compile(
    r"(title|name|date|time|url|link|href|content|notice|article|list|rows|total|"
    r"标题|名称|日期|时间|链接|通知|公告|列表|内容)",
    re.IGNORECASE,
)
_XHR_URL_HINT_RE = re.compile(
    r"(list|query|search|notice|article|content|record|page|json|api|wp-json)",
    re.IGNORECASE,
)


def _compact_captured_payload(url: str, body: str, limit: int = 12_000) -> str:
    """Bound and lightly normalize an XHR/fetch response for model consumption."""
    body = (body or "").strip()
    if len(body) > limit:
        body = body[:limit] + f"\n... [XHR truncated {len(body) - limit} chars]"
    return f"[captured-xhr] {url}\n{body}"


def _render_page_text(
    url: str,
    *,
    timeout_ms: int = 0,
    block_heavy_resources: bool = True,
    ocr: bool = False,
    deadline_monotonic: float | None = None,
) -> tuple[str, str]:
    """Render one URL in headless Chromium and return ``(title, readable_text)``.

    No agent-imposed timers: navigation and reads run to completion (Playwright
    timeout=0).  Any browser/network exception propagates to the caller and is
    returned to the LLM as context.  ``timeout_ms`` / ``deadline_monotonic`` are
    accepted only for backwards compatibility and ignored.
    """
    from .web_plugins import BROWSER_UA, extract_readable_page, text_looks_blocked

    sync_playwright = _load_sync_playwright()
    proxy_cfg = _playwright_proxy_config()
    ignore_https = any(os.environ.get(key, "").strip() for key in CA_ENV_VARS)
    if ocr:
        block_heavy_resources = False

    # Blocking lock: concurrent renders wait for the active one instead of being
    # abandoned by a watchdog while a request is still on the wire.
    with _BROWSER_LOCK:
        with sync_playwright() as p:
            launch_kwargs: dict[str, Any] = {
                "headless": True,
                "timeout": 0,
                "args": ["--disable-blink-features=AutomationControlled"],
            }
            if proxy_cfg:
                launch_kwargs["proxy"] = proxy_cfg
            browser = p.chromium.launch(**launch_kwargs)
            try:
                context_kwargs: dict[str, Any] = {
                    "user_agent": BROWSER_UA,
                    "ignore_https_errors": ignore_https,
                    "locale": "zh-CN",
                    "viewport": {"width": 1280, "height": 900},
                }
                state_path = _storage_state_path()
                if state_path is not None:
                    context_kwargs["storage_state"] = str(state_path)
                context = browser.new_context(**context_kwargs)
                context.add_init_script(
                    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
                )
                if block_heavy_resources:

                    def _route_handler(route: Any) -> None:
                        try:
                            if route.request.resource_type in ("image", "media", "font"):
                                route.abort()
                            else:
                                route.continue_()
                        except Exception:
                            pass

                    context.route("**/*", _route_handler)
                page = context.new_page()
                page.set_default_timeout(0)
                captured_xhr: list[str] = []

                def _capture_data_response(response: Any) -> None:
                    # JS list pages (e.g. university CMS) often render an empty shell and
                    # load notices through XHR JSON. Keep bounded data-like responses so
                    # the agent can count rows even when DOM extraction sees only nav text.
                    try:
                        if len(captured_xhr) >= 8:
                            return
                        request = response.request
                        if getattr(request, "resource_type", "") not in ("xhr", "fetch"):
                            return
                        if response.status >= 400:
                            return
                        response_url = response.url
                        content_type = (response.headers or {}).get("content-type", "")
                        looks_json = "json" in content_type.lower()
                        if not looks_json and not _XHR_URL_HINT_RE.search(response_url):
                            return
                        body = response.text()
                        if len(body) < 80 or len(body) > 30_000:
                            return
                        if not _XHR_DATA_HINT_RE.search(body[:6000]):
                            return
                        captured_xhr.append(_compact_captured_payload(response_url, body))
                    except Exception:
                        # Response bodies may be unavailable after navigation; capture is best-effort.
                        pass

                page.on("response", _capture_data_response)
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=0)
                except Exception as nav_exc:
                    # Non-network errors propagate; a navigation that already rendered
                    # partial DOM can still be returned as context.
                    if "timeout" not in str(nav_exc).lower():
                        raise
                    try:
                        page.wait_for_timeout(500)
                    except Exception:
                        pass
                # Give client-side JS a short fixed render window (no request truncation).
                try:
                    page.wait_for_timeout(1200)
                except Exception:
                    pass
                # Lazy-loaded feeds (YouTube /videos, weibo mobile, douyin) need a
                # scroll + settle before the list items exist in the DOM.
                if "youtube.com" in url:
                    try:
                        btn = page.query_selector(
                            'button[aria-label*="Accept"], button[aria-label*="同意"]'
                        )
                        if btn:
                            btn.click(timeout=0)
                    except Exception:
                        pass
                try:
                    page.mouse.wheel(0, 2_400)
                    page.wait_for_timeout(1200)
                except Exception:
                    pass
                title, text, _ = extract_readable_page(page.content())
                # Zhihu's readable body drops answer author headers but keeps answer text;
                # append profile links so "答主英文昵称/作者" questions can be answered.
                if "zhihu.com" in url:
                    try:
                        people = page.eval_on_selector_all(
                            "a[href*='/people/']",
                            """els => { const out=[]; const seen=new Set();
                                for (const e of els) {
                                  const t=(e.textContent||'').trim();
                                  const h=e.getAttribute('href')||'';
                                  if (!t || !h || !h.includes('/people/') || seen.has(h)) continue;
                                  seen.add(h); out.push(t + ' -> ' + h);
                                  if (out.length >= 20) break;
                                }
                                return out; }""",
                        )
                        if people:
                            text = text.rstrip() + "\n\nAuthor profile links (nickname -> url):\n" + "\n".join(people)
                    except Exception:
                        pass
                # Anti-bot interstitials (Cloudflare "Just a moment", 安全验证) often
                # clear themselves after a few seconds of JS execution.
                for _ in range(2):
                    if not text_looks_blocked(text, title):
                        break
                    try:
                        page.wait_for_timeout(3000)
                        title, text, _ = extract_readable_page(page.content())
                    except Exception:
                        break
                if captured_xhr:
                    text = (
                        text
                        + "\n\nCaptured dynamic XHR/fetch data (may contain the actual list rows; "
                        "count dates/titles here if the visible page is a JS shell):\n"
                        + "\n\n".join(captured_xhr)
                    )
                if ocr:
                    # Pixel-only content (image notices, ranking boards) survives here even
                    # when DOM extraction is empty.
                    from .ocr_plugin import screenshot_ocr_text

                    ocr_text = screenshot_ocr_text(page)
                    if ocr_text.strip():
                        text = (
                            text
                            + "\n\nScreenshot OCR text (from the rendered viewport; useful when the "
                            "page body is an image or the DOM text looks empty):\n"
                            + ocr_text.strip()
                        )
                    else:
                        text = text + "\n\nScreenshot OCR text: (no text recognised or OCR unavailable)"
                return title, text
            finally:
                try:
                    browser.close()
                except Exception:
                    pass


# Keep a reference to the real implementation so unit tests that monkeypatch
# `_render_page_text` continue to run in-process (and stay fast).
_REAL_RENDER_PAGE_TEXT = _render_page_text


def _worker_python() -> str:
    """Interpreter used for the disposable browser worker subprocess."""
    import sys

    exe = sys.executable or ""
    name = Path(exe).name.lower() if exe else ""
    if name.startswith("python"):
        return exe
    for rel in (Path(".venv") / "Scripts" / "python.exe", Path(".venv") / "bin" / "python"):
        candidate = ROOT_DIR / rel
        if candidate.is_file():
            return str(candidate)
    return exe or "python"


def _kill_process_tree(proc: Any) -> None:
    import subprocess

    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=2)
    except Exception:
        pass


def _render_page_text_isolated(
    url: str,
    *,
    timeout_ms: int = 0,
    ocr: bool,
    deadline_monotonic: float | None = None,
) -> tuple[str, str]:
    """Run Playwright in a disposable subprocess and wait for it to finish.

    No timeout / kill: an in-flight navigation or screenshot read is never
    truncated by the agent.  Failures are serialized back as exceptions and
    injected into the LLM context by the caller.
    """
    import json
    import subprocess

    request = {
        "url": url,
        "timeout_ms": 0,
        "ocr": bool(ocr),
    }
    env = dict(os.environ)
    root = str(ROOT_DIR)
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root + (os.pathsep + existing_py if existing_py else "")
    env["PYTHONIOENCODING"] = "utf-8"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.Popen(
            [
                _worker_python(),
                "-m",
                "hb_agent.browser_plugin",
                "--worker",
                json.dumps(request, ensure_ascii=False),
            ],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
    except Exception as exc:
        raise BrowserUnavailableError(f"Playwright worker launch failed: {exc}") from exc
    try:
        stdout, stderr = proc.communicate()
    except KeyboardInterrupt:
        _kill_process_tree(proc)
        raise
    marker = "__HB_BROWSER_JSON__"
    payload = None
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(marker):
            try:
                payload = json.loads(line[len(marker):])
            except json.JSONDecodeError:
                payload = None
            break
    if not isinstance(payload, dict):
        lines = (stderr or stdout or "").strip().splitlines()
        detail = lines[-1] if lines else "no worker output"
        raise BrowserUnavailableError(f"Playwright worker crashed: {detail[:200]}")
    if not payload.get("ok"):
        raise BrowserUnavailableError(str(payload.get("error") or "Playwright worker failed")[:300])
    return str(payload.get("title") or ""), str(payload.get("text") or "")


def render_dynamic_page(
    url: str,
    *,
    max_chars: int | None = None,
    timeout_ms: int | None = None,
    ocr: bool = False,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Fetch a dynamic/JS-heavy page with Playwright and return a fetch payload.

    ``deadline_monotonic`` (time.monotonic() based) hard-bounds the whole render.
    """
    clean_url = url.strip()
    if not clean_url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    reason = unavailable_reason()
    if reason:
        raise BrowserUnavailableError(reason)

    limit = max_chars if max_chars is not None else browser_max_chars()
    cap = max(MIN_FETCH_CHARS, min(int(limit), MAX_FETCH_CHARS))
    wait_ms = timeout_ms if timeout_ms is not None else browser_timeout_ms()

    try:
        isolate = (
            _render_page_text is _REAL_RENDER_PAGE_TEXT
            and os.environ.get("HB_BROWSER_SUBPROCESS", "1").strip().lower()
            not in ("0", "false", "off", "no")
        )
        if _render_page_text is _REAL_RENDER_PAGE_TEXT:
            unreachable = _origin_unreachable_reason(clean_url)
            if unreachable:
                raise BrowserUnavailableError(unreachable)
        if isolate:
            title, text = _render_page_text_isolated(
                clean_url,
                timeout_ms=wait_ms,
                ocr=ocr,
                deadline_monotonic=deadline_monotonic,
            )
        else:
            title, text = _render_page_text(
                clean_url, timeout_ms=wait_ms, ocr=ocr, deadline_monotonic=deadline_monotonic
            )
    except BrowserUnavailableError:
        raise
    except Exception as exc:
        message = str(exc)
        lowered = message.lower()
        if "executable doesn't exist" in lowered or "browsertype.launch" in lowered:
            raise BrowserUnavailableError(
                "Playwright Chromium browser is not installed. Run: playwright install chromium"
            ) from exc
        raise BrowserUnavailableError(f"Playwright fetch failed: {message[:200]}") from exc

    from .web_plugins import text_looks_blocked

    text = text.strip()
    truncated = len(text) > cap
    if truncated:
        text = text[:cap] + f"\n\n... [truncated {len(text) - cap} chars]"

    payload: dict[str, Any] = {
        "url": clean_url,
        "title": title,
        "content_type": "text/html (playwright rendered)",
        "fetch_mode": "playwright",
        "likely_js_or_blocked": text_looks_blocked(text, title),
        "truncated": truncated,
        "content": text,
    }
    if ocr:
        payload["ocr_used"] = True
    if payload["likely_js_or_blocked"]:
        payload["warning"] = (
            "Even after headless browser rendering, this page returned very little text "
            "(possible login wall or anti-bot check). Do NOT guess facts from it; try another source."
        )
    return payload


def mcp_tool_schema() -> dict[str, Any]:
    """Return the MCP tool definition advertised when the plugin is active."""
    return {
        "name": BROWSER_TOOL_NAME,
        "description": (
            "Optional Playwright headless-browser fetch: render a JavaScript-heavy or anti-bot "
            "dynamic page in Chromium and extract clean readable text. Use when the normal "
            "fetch tool reports a JS-gated/blocked page or the page's content loads dynamically."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full HTTP(S) URL to render."},
                "max_chars": {
                    "type": "integer",
                    "description": f"Maximum characters of rendered page text to return (default {DEFAULT_BROWSER_MAX_CHARS}).",
                    "default": DEFAULT_BROWSER_MAX_CHARS,
                },
                "ocr": {
                    "type": "boolean",
                    "description": (
                        "Also screenshot the page and OCR it (RapidOCR). Use when content is an image, "
                        "a ranking board screenshot, or the DOM text is nearly empty."
                    ),
                    "default": False,
                },
            },
            "required": ["url"],
        },
    }


_IMAGE_PATH_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")


def _is_direct_image_url(url: str) -> bool:
    """True when the URL itself is an image file, not an HTML page to render."""
    try:
        from urllib.parse import urlparse
        path = (urlparse(url).path or "").lower().rstrip("/")
        return path.endswith(_IMAGE_PATH_SUFFIXES)
    except Exception:
        return False


def _handle_browser_fetch(args: dict[str, Any], ctx: Any) -> str:
    """Tool handler for the builtin `ToolRegistry`."""
    from .web_plugins import archive_walk_suffix, format_fetch_response

    url = str(args.get("url", "")).strip()
    if _is_direct_image_url(url):
        # Chromium navigation to a bare image is pointless and used to wait for the
        # full render timeout (38s in a preflight trace).  OCR text if requested, then
        # point the model at the image tools that actually work on pixels.
        if bool(args.get("ocr", False)):
            from . import ocr_plugin
            ocr_text = ocr_plugin.handle_tool({"url": url}) or ""
            if ocr_text and "FAILED:" not in ocr_text:
                return ocr_text
        return (
            "[browser_fetch] 跳过：这是直接图片文件 URL，不是网页，浏览器渲染会白等超时。"
            "读取图片文字用 ocr_image；统计/辨认图中物体、颜色或形状请用 python_exec "
            "下载图片后用 PIL/OpenCV 做像素与连通域分析（若消息已提供图片，也可直接观察）。"
        )
    raw_max = args.get("max_chars", browser_max_chars())
    try:
        max_chars = int(raw_max)
    except (TypeError, ValueError):
        max_chars = browser_max_chars()
    try:
        from . import plugin_registry

        structured = plugin_registry.fetch_payload(
            url,
            max_chars=max_chars,
            timeout_s=None,
            active=getattr(ctx, "active_plugins", None),
        )
        if structured is not None:
            payload = structured
        else:
            payload = render_dynamic_page(
                url,
                max_chars=max_chars,
                ocr=bool(args.get("ocr", False)),
            )
    except Exception as exc:
        return (
            f"ERROR: Tool 'browser_fetch' failed: {exc}\n"
            "（这是一次真实的工具执行失败，已作为上下文提供给你；可换来源或自行决定是否重试。）"
        )
    text = format_fetch_response(payload)
    task_prompt = str(getattr(ctx, "task_prompt", "") or os.environ.get("HB_TASK_PROMPT", ""))
    text += archive_walk_suffix(
        str(payload.get("url") or url), text, task_prompt
    )
    ledger = getattr(ctx, "research_ledger", None)
    if ledger is not None:
        text += ledger.note_fetch(url, payload)
    return text


def register_tool(registry: Any) -> None:
    """Register the optional `browser_fetch` tool on a ToolRegistry (duck-typed)."""
    from .tools import ToolSpec

    registry.register(
        ToolSpec(
            name=BROWSER_TOOL_NAME,
            description=(
                "Optional Playwright headless-browser fetch for JavaScript-heavy or blocked dynamic pages; "
                "renders the page in Chromium and returns clean readable text. "
                "Use it for login-walled/dynamic pages (the saved login state is loaded), "
                "and pass ocr=true when the page content is an image or ranking-board screenshot. "
                "Do not use it on a direct image-file URL; use ocr_image or python_exec instead."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full HTTP(S) URL to render."},
                    "max_chars": {
                        "type": "integer",
                        "description": f"Maximum characters to return (default {DEFAULT_BROWSER_MAX_CHARS}).",
                    },
                    "ocr": {
                        "type": "boolean",
                        "description": "同时截图并 OCR（内容为图片/榜单截图/正文近乎为空时使用）。",
                    },
                },
                "required": ["url"],
            },
            handler=_handle_browser_fetch,
        )
    )


def _worker_main() -> int:
    """Entry point for `python -m hb_agent.browser_plugin --worker <json>`."""
    import json
    import sys

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if len(sys.argv) < 3 or sys.argv[1] != "--worker":
        sys.stderr.write("usage: python -m hb_agent.browser_plugin --worker <json>\n")
        return 2
    try:
        request = json.loads(sys.argv[2])
        title, text = _render_page_text(
            str(request.get("url", "")),
            timeout_ms=0,
            ocr=bool(request.get("ocr", False)),
        )
        payload = {"ok": True, "title": title, "text": text}
    except BaseException as exc:  # noqa: BLE001 - serialize any worker failure to parent
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print("__HB_BROWSER_JSON__" + json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main())
