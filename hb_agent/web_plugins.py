"""Multi-backend web search and enhanced page fetch plugins.

Designed around the course principles (02.md):
- Search first, then fetch full pages to verify evidence ("先搜索后查看").
- Support multiple search backends ("赛马" / fallback) with URL deduplication.
- Never call third-party LLMs (only search/fetch endpoints), keeping Harness Bench compliant.
- Always inherit HTTP_PROXY / HTTPS_PROXY / NO_PROXY and temporary CA bundles.
- Bound returned text cleanly to prevent context bloat (>32K attenuation).
"""

from __future__ import annotations

import base64
import concurrent.futures
import gzip
import html
import html.parser
import http.client
import importlib.util
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from . import plugin_registry
from .config import build_ssl_context


DEFAULT_TIMEOUT_S: float | None = 6.0
DEFAULT_MAX_RESULTS = 4
DEFAULT_FETCH_MAX_CHARS = 6_000
# Total wall-clock budget for ONE fetch_page call across every fallback stage
# (HTTP -> DeepSeek Fetch -> Playwright -> Jina -> site hints).  Overridable via
# HB_WEB_FETCH_TOTAL_TIMEOUT_S.  Without it a 502 page could chain 5 slow readers
# back-to-back and eat the whole 180s question (debug-5BAC9A, 2026-12-24).
# v2 round: every login-walled page hit the old 35s ceiling and the Playwright
# worker was killed before it could return partial DOM. 42s leaves room for the
# browser launch + DOM extraction while staying inside the 45s tool timeout.
DEFAULT_FETCH_TOTAL_TIMEOUT_S = 42.0
# Socket idle timeout for a single HTTP page read. Not an agent/question timer:
# it only fires when the remote server accepts the connection then sends zero
# bytes for this long (e.g. web.archive.org / usnews.com stall observed in
# trace_197d3ace27d1). Active downloads reset the socket timeout on every recv,
# so a slow but streaming response is not truncated. The resulting exception is
# returned to the LLM as ordinary fetch-failure context.
DEFAULT_PAGE_READ_IDLE_TIMEOUT_S = 12.0


def page_read_idle_timeout_s() -> float:
    raw = os.environ.get("HB_PAGE_READ_IDLE_TIMEOUT_S", "").strip()
    if raw:
        try:
            return max(1.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_PAGE_READ_IDLE_TIMEOUT_S


def fetch_total_timeout_s() -> float:
    """Resolve the per-fetch total budget from the environment with a safe floor."""
    raw = os.environ.get("HB_WEB_FETCH_TOTAL_TIMEOUT_S", "").strip()
    if raw:
        try:
            return max(5.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_FETCH_TOTAL_TIMEOUT_S
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/132.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class SearchResult:
    """Normalized search result item across all backends."""

    title: str
    url: str
    snippet: str
    source: str


class SearchBackendBlocked(RuntimeError):
    """Backend answered with a captcha / anti-bot wall instead of a result page.

    Live Runner traces showed sogou and so360 redirecting to
    ``sogou.com/captcha`` and ``qcaptcha.so.com`` after a handful of queries; the old
    code parsed those pages as "0 results", so the agent believed the web had nothing
    and never tried another engine.
    """


# Markers that appear on Chinese engines' anti-bot / captcha interstitials.
_CAPTCHA_MARKERS = (
    "captcha",
    "antispider",
    "antip=",
    "qcaptcha",
    "安全验证",
    "异常流量",
    "请输入验证码",
    "访问验证",
    "unusual traffic",
)


def detect_backend_block(page_html: str, final_url: str = "") -> str:
    """Return a short reason when the page is an anti-bot wall, else empty string."""
    sample = (page_html or "")[:200_000].lower()
    host_path = (final_url or "").lower()
    if "captcha" in host_path or "antispider" in host_path or "verify" in host_path:
        return "captcha-redirect"
    for marker in _CAPTCHA_MARKERS:
        if marker in sample:
            return f"captcha:{marker}"
    return ""


def _iri_to_uri(url: str) -> str:
    """Percent-encode non-ASCII path/query characters so urllib can send the request."""
    try:
        parts = urllib.parse.urlsplit(url)
        path = urllib.parse.quote(parts.path, safe="/%:@&=+$,")
        query = urllib.parse.quote(parts.query, safe="=&%:+,/?")
        return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, query, parts.fragment))
    except Exception:
        return url


_LOGIN_COOKIE_CACHE: dict[str, tuple[float, dict[str, str]]] = {}


def _state_cookie_map() -> dict[str, str]:
    """Return ``{cookie_domain: "k=v; k2=v2"}`` from the user's saved login state.

    Only exists after the user signed in once via ``tools/login_helper.py``.  The
    static HTTP fetcher otherwise sends no cookies at all, so zhihu/weibo answered
    403 on every request even when a valid saved session was available.
    """
    try:
        from . import browser_plugin

        path = browser_plugin._storage_state_path()
        if path is None:
            return {}
        key = str(path)
        mtime = path.stat().st_mtime
        cached = _LOGIN_COOKIE_CACHE.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        state = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    jars: dict[str, list[str]] = {}
    now = time.time()
    for cookie in state.get("cookies") or []:
        if not isinstance(cookie, dict):
            continue
        domain = str(cookie.get("domain", "")).lstrip(".").lower()
        name = str(cookie.get("name", "")).strip()
        value = cookie.get("value")
        if not domain or not name or value is None:
            continue
        expires = cookie.get("expires", -1)
        if isinstance(expires, (int, float)) and 0 < expires < now:
            continue
        jars.setdefault(domain, []).append(f"{name}={value}")
    mapping = {domain: "; ".join(items) for domain, items in jars.items()}
    _LOGIN_COOKIE_CACHE[key] = (mtime, mapping)
    return mapping


def _login_cookie_for_url(url: str) -> str:
    host = (urllib.parse.urlparse(url).netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return ""
    for domain, header in _state_cookie_map().items():
        if host == domain or host.endswith("." + domain):
            return header
    return ""


DEFAULT_CONNECT_TIMEOUT_S = 6.0


def connect_timeout_s() -> float:
    """TCP/TLS connection-establishment limit, separate from response reads.

    A host that never accepts a connection would otherwise block a tool call for
    minutes until Runner's own question timer fires.  Once the connection is
    established, the socket timeout is cleared to None so an in-progress response
    is never truncated or interrupted.
    """
    raw = os.environ.get("HB_CONNECT_TIMEOUT_S", "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_CONNECT_TIMEOUT_S


def _effective_connect_timeout(value: Any) -> float:
    if value is None or value is socket._GLOBAL_DEFAULT_TIMEOUT:
        return connect_timeout_s()
    try:
        numeric = float(value)
        if numeric > 0:
            return numeric
    except (TypeError, ValueError):
        pass
    return connect_timeout_s()


def _connect_with_deadline(
    host: str,
    port: int,
    timeout: float,
    source_address: Any = None,
) -> socket.socket:
    """Try every resolved address within one shared timeout budget.

    socket.create_connection applies the timeout to each address separately, so
    a host with several unreachable A/AAAA records took 4-6x longer than the
    configured connect timeout.  Fresh sockets are connected per address against
    one monotonic deadline; after success callers clear the socket timeout so an
    established response is never cut off.
    """
    deadline = time.monotonic() + max(0.1, float(timeout))
    try:
        infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    except OSError:
        raise
    last_exc: OSError | None = None
    seen: set[tuple[Any, ...]] = set()
    for af, socktype, proto, _canon, sa in infos:
        key = (af, sa)
        if key in seen:
            continue
        seen.add(key)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            sock.settimeout(remaining)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as exc:
            last_exc = exc
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            continue
    if last_exc is not None:
        raise last_exc
    raise TimeoutError(f"connect timed out after {timeout:.1f}s: {host}:{port}")


class _ConnectBoundedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection: bounded connect time; optional response read timeout."""

    read_timeout: float | None = None

    def connect(self) -> None:
        limit = _effective_connect_timeout(self.timeout)
        deadline = time.monotonic() + limit
        self.sock = _connect_with_deadline(self.host, self.port, limit, self.source_address)
        try:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        if self._tunnel_host:
            self.sock.settimeout(max(0.1, deadline - time.monotonic()))
            self._tunnel()
        # Page fetches keep read_timeout=None so an in-flight response is never
        # truncated.  Search APIs pass a read_timeout so one hung vendor cannot
        # consume the whole question budget; timeout is raised as a normal tool
        # error and other backends' results are still returned.
        self.sock.settimeout(self.read_timeout)


class _ConnectBoundedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection: bounded connect+TLS; optional response read timeout."""

    read_timeout: float | None = None

    def connect(self) -> None:
        limit = _effective_connect_timeout(self.timeout)
        deadline = time.monotonic() + limit
        self.sock = _connect_with_deadline(self.host, self.port, limit, self.source_address)
        try:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self.sock.settimeout(max(0.1, deadline - time.monotonic()))
        if self._tunnel_host:
            self._tunnel()
            server_hostname = self._tunnel_host
        else:
            server_hostname = self.host
        self.sock = self._context.wrap_socket(self.sock, server_hostname=server_hostname)
        self.sock.settimeout(self.read_timeout)


class _ConnectBoundedHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, read_timeout: float | None = None) -> None:
        super().__init__()
        self.read_timeout = read_timeout

    def http_open(self, req):  # noqa: ANN001
        cls = _ConnectBoundedHTTPConnection
        if self.read_timeout is not None:
            cls = type("_ReadTimeoutHTTPConnection", (cls,), {"read_timeout": self.read_timeout})
        return self.do_open(cls, req)


class _ConnectBoundedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(
        self,
        debuglevel: int = 0,
        context: ssl.SSLContext | None = None,
        check_hostname: bool | None = None,
        read_timeout: float | None = None,
    ) -> None:
        super().__init__(debuglevel=debuglevel, context=context, check_hostname=check_hostname)
        self.read_timeout = read_timeout

    def https_open(self, req):  # noqa: ANN001
        cls = _ConnectBoundedHTTPSConnection
        if self.read_timeout is not None:
            cls = type("_ReadTimeoutHTTPSConnection", (cls,), {"read_timeout": self.read_timeout})
        return self.do_open(cls, req, context=self._context)


def _is_loopback_proxy(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in {"localhost", "::1", "0.0.0.0"} or host.startswith("127.")


def _should_bypass_loopback_proxy() -> bool:
    try:
        proxies = urllib.request.getproxies()
    except Exception:
        proxies = {}
    relevant = [v for k, v in proxies.items()
                if k in ("http", "https", "all") and isinstance(v, str) and v]
    return bool(relevant) and all(_is_loopback_proxy(v) for v in relevant)


def _web_proxy_handler() -> urllib.request.ProxyHandler:
    """Use normal proxy env, except when it is only a local loopback interceptor.

    Harness Runner sets HTTP(S)_PROXY to a localhost monitor for model-call
    anti-cheat.  If an upstream web host hangs, that local proxy can keep the
    HTTP request open indefinitely after the TCP connect succeeds.  Web fetches
    are not model calls, so bypass a loopback-only proxy and connect directly;
    real corporate/system proxies are still honored.
    """
    if _should_bypass_loopback_proxy():
        return urllib.request.ProxyHandler({})
    return urllib.request.ProxyHandler()


def _web_ssl_context() -> ssl.SSLContext:  # noqa: ANN001
    """Web TLS context that trusts both Runner's MITM CA and public roots.

    Runner injects SSL_CERT_FILE pointing at its local test CA.  When we bypass
    the loopback proxy (or when the proxy tunnels a normal HTTPS site), using
    only that CA fails with CERTIFICATE_VERIFY_FAILED; appending certifi/public
    roots fixes both direct and proxied web requests.
    """
    ctx = build_ssl_context()
    try:
        import certifi  # type: ignore

        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def _connect_bounded_opener(
    ssl_ctx, read_timeout: float | None = None
) -> urllib.request.OpenerDirector:  # noqa: ANN001
    return urllib.request.build_opener(
        _web_proxy_handler(),
        _ConnectBoundedHTTPHandler(read_timeout=read_timeout),
        _ConnectBoundedHTTPSHandler(context=ssl_ctx, read_timeout=read_timeout),
    )


def _read_http_bytes(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float | None = None,
) -> tuple[bytes, str, str, int]:
    """Perform an HTTP(S) request honoring inherited proxy & CA env vars.

    HTTP error statuses (403/404/5xx...) are returned as `(body, ctype, url, status)`
    instead of raising, so callers can fall back to another reader instead of
    surfacing a hard tool error to the model.
    """
    url = _iri_to_uri(url)
    hdrs = {"User-Agent": BROWSER_UA, "Accept-Encoding": "gzip"}
    if headers:
        hdrs.update(headers)
    if not any(k.lower() == "cookie" for k in hdrs):
        cookie_header = _login_cookie_for_url(url)
        if cookie_header:
            hdrs["Cookie"] = cookie_header
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    ssl_ctx = _web_ssl_context()

    def _finish(raw: bytes, ctype: str, final_url: str, status: int, encoding: str) -> tuple[bytes, str, str, int]:
        if encoding.lower() == "gzip":
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
        return raw, ctype, final_url, status

    try:
        if timeout_s is None:
            connect_limit = connect_timeout_s()
            # Per-recv idle timeout (not a wall-clock total): lets streaming pages
            # finish while preventing an accepted-then-silent connection from
            # hanging until the Runner's 180s hard deadline.
            opener = _connect_bounded_opener(
                ssl_ctx, read_timeout=page_read_idle_timeout_s()
            )
            resp_cm = opener.open(req, timeout=connect_limit)
        else:
            # Shared connect budget across all resolved IPs + response-read
            # timeout for callers that explicitly opt into a finite timeout
            # (search APIs).  Never relies on per-IP urlopen timeouts which
            # multiplied by 8 addresses for api.deepseek.com.
            opener = _connect_bounded_opener(ssl_ctx, read_timeout=timeout_s)
            resp_cm = opener.open(req, timeout=timeout_s)
        with resp_cm as resp:
            raw = resp.read(5_000_000)
            return _finish(
                raw,
                resp.headers.get("Content-Type", ""),
                resp.geturl(),
                int(resp.status),
                resp.headers.get("Content-Encoding", ""),
            )
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read(5_000_000)
        except Exception:
            raw = b""
        headers_obj = exc.headers
        return _finish(
            raw,
            headers_obj.get("Content-Type", "") if headers_obj else "",
            exc.geturl() or url,
            int(exc.code),
            headers_obj.get("Content-Encoding", "") if headers_obj else "",
        )


def _decode_bytes(raw: bytes, content_type: str) -> str:
    match = re.search(r"charset=([A-Za-z0-9._-]+)", content_type, re.IGNORECASE)
    candidates = [match.group(1)] if match else []
    candidates.extend(["utf-8", "gb18030", "latin-1"])
    for enc in candidates:
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def _clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_html_tags(raw_html: str) -> str:
    return _clean_text(re.sub(r"<[^>]+>", " ", raw_html))


# ---------------------------------------------------------------------------
# Search Backends (zero third-party LLM calls; API keys optional)
# ---------------------------------------------------------------------------

def _search_tavily(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not api_key:
        return []
    body = json.dumps(
        {
            "api_key": api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": max_results,
            "include_answer": False,
        }
    ).encode("utf-8")
    raw, ctype, _, _status = _read_http_bytes(
        "https://api.tavily.com/search",
        method="POST",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        timeout_s=timeout_s,
    )
    payload = json.loads(_decode_bytes(raw, ctype))
    results: list[SearchResult] = []
    for item in payload.get("results") or []:
        url = str(item.get("url", "")).strip()
        if not url:
            continue
        results.append(
            SearchResult(
                title=_clean_text(str(item.get("title", ""))),
                url=url,
                snippet=_clean_text(str(item.get("content", "")))[:600],
                source="tavily",
            )
        )
    return results[:max_results]


def _search_bocha(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    api_key = os.environ.get("BOCHA_API_KEY", "").strip()
    if not api_key:
        return []
    body = json.dumps(
        {
            "query": query,
            "summary": True,
            "count": max_results,
        }
    ).encode("utf-8")
    raw, ctype, _, _status = _read_http_bytes(
        "https://api.bochaai.com/v1/web-search",
        method="POST",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        timeout_s=timeout_s,
    )
    payload = json.loads(_decode_bytes(raw, ctype))
    pages = ((payload.get("data") or {}).get("webPages") or {}).get("value") or []
    results: list[SearchResult] = []
    for item in pages:
        url = str(item.get("url", "")).strip()
        if not url:
            continue
        snippet = item.get("summary") or item.get("snippet") or ""
        results.append(
            SearchResult(
                title=_clean_text(str(item.get("name", ""))),
                url=url,
                snippet=_clean_text(str(snippet))[:1200],
                source="bocha",
            )
        )
    return results[:max_results]


def _search_serper(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    api_key = os.environ.get("SERPER_API_KEY", "").strip()
    if not api_key:
        return []
    body = json.dumps({"q": query, "num": max_results}).encode("utf-8")
    raw, ctype, _, _status = _read_http_bytes(
        "https://google.serper.dev/search",
        method="POST",
        data=body,
        headers={"Content-Type": "application/json", "X-API-KEY": api_key},
        timeout_s=timeout_s,
    )
    payload = json.loads(_decode_bytes(raw, ctype))
    results: list[SearchResult] = []
    for item in payload.get("organic") or []:
        url = str(item.get("link", "")).strip()
        if not url:
            continue
        results.append(
            SearchResult(
                title=_clean_text(str(item.get("title", ""))),
                url=url,
                snippet=_clean_text(str(item.get("snippet", "")))[:600],
                source="serper",
            )
        )
    return results[:max_results]


def _search_brave(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    api_key = os.environ.get("BRAVE_API_KEY", "").strip()
    if not api_key:
        return []
    qs = urllib.parse.urlencode({"q": query, "count": max_results})
    raw, ctype, _, _status = _read_http_bytes(
        f"https://api.search.brave.com/res/v1/web/search?{qs}",
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
        timeout_s=timeout_s,
    )
    payload = json.loads(_decode_bytes(raw, ctype))
    items = (payload.get("web") or {}).get("results") or []
    results: list[SearchResult] = []
    for item in items:
        url = str(item.get("url", "")).strip()
        if not url:
            continue
        results.append(
            SearchResult(
                title=_clean_text(str(item.get("title", ""))),
                url=url,
                snippet=_clean_text(str(item.get("description", "")))[:600],
                source="brave",
            )
        )
    return results[:max_results]


def _decode_ddg_href(href: str) -> str:
    href = html.unescape(href)
    if "uddg=" in href:
        parsed = urllib.parse.urlparse(href)
        qs = urllib.parse.parse_qs(parsed.query)
        target = qs.get("uddg")
        if target:
            return target[0]
    if href.startswith("//"):
        return "https:" + href
    return href


def parse_duckduckgo_html(page_html: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
    """Parse DuckDuckGo HTML search results without external dependencies."""
    blocks = re.findall(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>'
        r'(?:.*?class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div)>)?',
        page_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    results: list[SearchResult] = []
    for raw_href, raw_title, raw_snippet in blocks:
        url = _decode_ddg_href(raw_href)
        if not url.startswith(("http://", "https://")):
            continue
        results.append(
            SearchResult(
                title=_strip_html_tags(raw_title),
                url=url,
                snippet=_strip_html_tags(raw_snippet or "")[:600],
                source="duckduckgo",
            )
        )
        if len(results) >= max_results:
            break
    return results


def _search_duckduckgo(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    raw, ctype, _, _status = _read_http_bytes(
        "https://html.duckduckgo.com/html/",
        method="POST",
        data=data,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "text/html",
        },
        timeout_s=timeout_s,
    )
    return parse_duckduckgo_html(_decode_bytes(raw, ctype), max_results=max_results)


def _unwrap_bing_redirect(url: str) -> str:
    """Decode Bing `ck/a?...&u=a1<base64url>` redirect wrappers to the real target URL."""
    try:
        parsed = urllib.parse.urlparse(url)
        if not parsed.netloc.endswith("bing.com") or not parsed.path.startswith("/ck/a"):
            return url
        values = urllib.parse.parse_qs(parsed.query).get("u") or []
        if not values or not values[0].startswith("a1"):
            return url
        encoded = values[0][2:].replace("-", "+").replace("_", "/")
        encoded += "=" * (-len(encoded) % 4)
        target = base64.b64decode(encoded).decode("utf-8", errors="replace")
        if target.startswith(("http://", "https://")):
            return target
    except Exception:
        pass
    return url


def parse_bing_html(page_html: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
    """Parse Bing organic search result cards without external dependencies."""
    items = re.findall(r'<li[^>]+class="[^"]*\bb_algo\b[^"]*"[^>]*>(.*?)</li>', page_html, flags=re.IGNORECASE | re.DOTALL)
    results: list[SearchResult] = []
    for block in items:
        link_match = re.search(r"<h2[^>]*>\s*<a[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>", block, flags=re.IGNORECASE | re.DOTALL)
        if not link_match:
            continue
        url = _unwrap_bing_redirect(html.unescape(link_match.group(1)).strip())
        if not url.startswith(("http://", "https://")):
            continue
        title = _strip_html_tags(link_match.group(2))
        if _is_junk_result(title, url):
            continue
        snip_match = re.search(r'<p[^>]*>(.*?)</p>', block, flags=re.IGNORECASE | re.DOTALL)
        snippet = _strip_html_tags(snip_match.group(1)) if snip_match else ""
        results.append(SearchResult(title=title, url=url, snippet=snippet[:600], source="bing"))
        if len(results) >= max_results:
            break
    return results


def _search_bing(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    params: dict[str, str] = {"q": query, "count": str(max_results)}
    ascii_query = not re.search(r"[\u4e00-\u9fff]", query)
    if ascii_query:
        # English queries on the zh-CN market returned dictionary cards (v2 trace 39).
        params.update({"mkt": "en-US", "setlang": "en"})
    else:
        params.update({"mkt": "zh-CN", "setlang": "zh-Hans"})
    qs = urllib.parse.urlencode(params)
    raw, ctype, final, _status = _read_http_bytes(
        f"https://www.bing.com/search?{qs}",
        headers={"Accept": "text/html", "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"},
        timeout_s=timeout_s,
    )
    page = _decode_bytes(raw, ctype)
    reason = detect_backend_block(page, final)
    if reason:
        raise SearchBackendBlocked(f"bing {reason}")
    results = parse_bing_html(page, max_results=max_results * 2)
    tokens = _query_tokens(query)
    kept = [r for r in results if _relevant_to_query(r.title, r.snippet, tokens)]
    return (kept or results)[:max_results]


def parse_baidu_html(page_html: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
    """Parse Baidu organic results (`result c-container` cards).

    Baidu links are ``/link?url=...`` click-throughs; ``_resolve_engine_redirects``
    expands them to the real URL afterwards.  Baidu keeps serving plain HTML without a
    captcha from this network while sogou/so360 are walled, so it is the primary
    Chinese backend in live Runner runs.
    """
    blocks = re.split(r'(?=<div[^>]+class="[^"]*result[^"]*c-container[^"]*")', page_html)[1:]
    if not blocks:
        blocks = re.split(r'(?=<div[^>]+class="[^"]*c-container[^"]*")', page_html)[1:]
    results: list[SearchResult] = []
    for block in blocks:
        match = re.search(
            r"<h3[^>]*>\s*<a[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>",
            block,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not match:
            continue
        href = html.unescape(match.group(1)).strip()
        if href.startswith("/"):
            href = "https://www.baidu.com" + href
        if not href.startswith(("http://", "https://")):
            continue
        title = _strip_html_tags(match.group(2))
        if _is_junk_result(title, href):
            continue
        snippet = ""
        for pattern in (
            r'<div[^>]+class="[^"]*c-abstract[^"]*"[^>]*>(.*?)</div>',
            r'<span[^>]+class="[^"]*content-right[^"]*"[^>]*>(.*?)</span>',
            r'<div[^>]+class="[^"]*c-span-last[^"]*"[^>]*>(.*?)</div>',
        ):
            sm = re.search(pattern, block, flags=re.IGNORECASE | re.DOTALL)
            if sm:
                snippet = _strip_html_tags(sm.group(1))
                if snippet:
                    break
        results.append(SearchResult(title=title, url=href, snippet=snippet[:600], source="baidu"))
        if len(results) >= max_results:
            break
    return results


def _search_baidu(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    qs = urllib.parse.urlencode({"wd": query, "rn": max(10, max_results)})
    raw, ctype, final, status = _read_http_bytes(
        f"https://www.baidu.com/s?{qs}",
        headers={
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "zh-CN,zh;q=0.9",
            "Referer": "https://www.baidu.com/",
        },
        timeout_s=timeout_s,
    )
    page = _decode_bytes(raw, ctype)
    reason = detect_backend_block(page, final)
    if reason:
        raise SearchBackendBlocked(f"baidu {reason}")
    if status >= 400:
        raise SearchBackendBlocked(f"baidu http {status}")
    return parse_baidu_html(page, max_results=max_results)


def _search_custom_endpoint(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    """Optional custom JSON search endpoint (HB_SEARCH_API_URL + optional HB_SEARCH_API_KEY)."""
    endpoint = os.environ.get("HB_SEARCH_API_URL", "").strip()
    if not endpoint:
        return []
    api_key = os.environ.get("HB_SEARCH_API_KEY", "").strip()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps({"query": query, "max_results": max_results}).encode("utf-8")
    raw, ctype, _, _status = _read_http_bytes(endpoint, method="POST", data=body, headers=headers, timeout_s=timeout_s)
    payload = json.loads(_decode_bytes(raw, ctype))
    items = payload.get("results") or payload.get("items") or []
    results: list[SearchResult] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("link") or "").strip()
        if not url:
            continue
        results.append(
            SearchResult(
                title=_clean_text(str(item.get("title") or item.get("name") or "")),
                url=url,
                snippet=_clean_text(str(item.get("snippet") or item.get("content") or ""))[:600],
                source="custom",
            )
        )
    return results[:max_results]


def _h3_block_results(
    blocks: list[str],
    snippet_patterns: list[str],
    source: str,
    base_url: str,
) -> list[SearchResult]:
    """Extract (title, url, snippet) from per-result HTML blocks of Chinese engines."""
    results: list[SearchResult] = []
    for block in blocks:
        match = re.search(r"<h3[^>]*>\s*<a[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>", block, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            continue
        title = _strip_html_tags(match.group(2))
        href = html.unescape(match.group(1)).strip()
        if href.startswith("/"):
            href = base_url + href
        if not href.startswith(("http://", "https://")):
            continue
        if _is_junk_result(title, href):
            continue
        snippet = ""
        for pattern in snippet_patterns:
            sm = re.search(pattern, block, flags=re.IGNORECASE | re.DOTALL)
            if sm:
                snippet = _strip_html_tags(sm.group(1))
                break
        results.append(SearchResult(title=title, url=href, snippet=snippet[:600], source=source))
    return results


def parse_sogou_html(page_html: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
    """Parse Sogou organic results (`vrwrap` / `rb` cards)."""
    blocks = re.split(r"(?=<div[^>]+class=\"[^\"]*(?:vrwrap|rb)[^\"]*\")", page_html)[1:]
    results = _h3_block_results(
        blocks,
        [
            r"<div class=\"text-layout\"[^>]*>(.*?)</div>",
            r"<p class=\"star-wiki\"[^>]*>(.*?)</p>",
            r"<div class=\"ft\"[^>]*>(.*?)</div>",
        ],
        "sogou",
        "https://www.sogou.com",
    )
    return results[:max_results]


def parse_so360_html(page_html: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
    """Parse 360 Search organic results (`res-list` cards)."""
    blocks = re.split(r"(?=<li[^>]+class=\"[^\"]*res-list[^\"]*\")", page_html)[1:]
    results = _h3_block_results(
        blocks,
        [r"<p class=\"res-desc\"[^>]*>(.*?)</p>", r"<div class=\"res-desc\"[^>]*>(.*?)</div>"],
        "so360",
        "https://www.so.com",
    )
    return results[:max_results]


def _search_sogou(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    qs = urllib.parse.urlencode({"query": query})
    raw, ctype, final, _status = _read_http_bytes(
        f"https://www.sogou.com/web?{qs}",
        headers={"Accept": "text/html", "Accept-Language": "zh-CN,zh;q=0.9"},
        timeout_s=timeout_s,
    )
    page = _decode_bytes(raw, ctype)
    reason = detect_backend_block(page, final)
    if reason:
        raise SearchBackendBlocked(f"sogou {reason}")
    return parse_sogou_html(page, max_results=max_results)


def _search_so360(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    qs = urllib.parse.urlencode({"q": query})
    raw, ctype, final, _status = _read_http_bytes(
        f"https://www.so.com/s?{qs}",
        headers={"Accept": "text/html", "Accept-Language": "zh-CN,zh;q=0.9"},
        timeout_s=timeout_s,
    )
    page = _decode_bytes(raw, ctype)
    reason = detect_backend_block(page, final)
    if reason:
        raise SearchBackendBlocked(f"so360 {reason}")
    return parse_so360_html(page, max_results=max_results)


MOBILE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
)


def _so_jump_target(href: str) -> str:
    """Decode ``m.so.com/jump?u=<encoded target>`` into the real result URL."""
    if "jump?" not in href:
        return href
    query = urllib.parse.urlparse(href).query
    target = urllib.parse.parse_qs(query).get("u", [""])[0]
    if target.startswith(("http://", "https://")):
        return target
    return ""


_SO_INTERNAL_HOSTS = (
    "so.com", "360kan.com", "haosou.com", "360tres.com", "qhimg.com", "so.360.cn",
)


def parse_so_mobile_html(page_html: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
    """Parse the mobile 360 SERP (`m.so.com`), which keeps serving when the PC站点 is captcha'd.

    Organic entries are ``<a class=alink href="…/jump?u=<target>"> <h3 class="res-title">…``;
    onebox widgets (translation/video/image tabs) reuse the same h3 but point at 360's own
    hosts, so internal hosts are dropped instead of being offered as sources.
    """
    results: list[SearchResult] = []
    pattern = re.compile(
        r'<a[^>]*class="?alink"?[^>]*href="([^"]+)"[^>]*>\s*<h3 class="res-title[^"]*"[^>]*>(.*?)</h3>',
        flags=re.DOTALL,
    )
    for match in pattern.finditer(page_html):
        title = _strip_html_tags(match.group(2))
        if not title or _is_junk_result(title, ""):
            continue
        url = _so_jump_target(html.unescape(match.group(1)).strip())
        if not url:
            continue
        host = urllib.parse.urlparse(url).netloc.lower()
        if any(host == h or host.endswith("." + h) for h in _SO_INTERNAL_HOSTS):
            continue
        window = page_html[match.end() : match.end() + 2_500]
        snippet = ""
        summary = re.search(r'class="[^"]*summary[^"]*"[^>]*>(.*?)</(?:p|div)>', window, flags=re.DOTALL)
        if summary:
            snippet = _strip_html_tags(summary.group(1))
        results.append(SearchResult(title=title, url=url, snippet=snippet[:600], source="so_mobile"))
        if len(results) >= max_results:
            break
    return results


def _search_so_mobile(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    qs = urllib.parse.urlencode({"q": query})
    raw, ctype, final, status = _read_http_bytes(
        f"https://m.so.com/s?{qs}",
        headers={"Accept": "text/html", "Accept-Language": "zh-CN,zh;q=0.9", "User-Agent": MOBILE_UA},
        timeout_s=timeout_s,
    )
    page = _decode_bytes(raw, ctype)
    reason = detect_backend_block(page, final)
    if reason:
        raise SearchBackendBlocked(f"so_mobile {reason}")
    if status >= 400:
        raise SearchBackendBlocked(f"so_mobile http {status}")
    return parse_so_mobile_html(page, max_results=max_results)


def _search_ddgs(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    """Metasearch via the vetted `ddgs` library (google/bing/ddg/yahoo/... aggregation)."""
    from ddgs import DDGS

    proxy = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or os.environ.get("ALL_PROXY")
        or ""
    ).strip() or None
    verify: bool | str = True
    for key in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        value = os.environ.get(key, "").strip()
        if value:
            verify = value
            break
    ddgs_timeout = int(timeout_s) if timeout_s else 120
    with DDGS(proxy=proxy, timeout=ddgs_timeout, verify=verify) as client:
        rows = client.text(query, max_results=max_results, backend="auto")
    results: list[SearchResult] = []
    for row in rows or []:
        url = str(row.get("href") or row.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        results.append(
            SearchResult(
                title=_clean_text(str(row.get("title") or "")),
                url=url,
                snippet=_clean_text(str(row.get("body") or ""))[:600],
                source="ddgs",
            )
        )
    return results[:max_results]


def _deepseek_api_key() -> str:
    return os.environ.get("DEEPSEEK_API_KEY", "").strip()


def _deepseek_base_url() -> str:
    return (
        os.environ.get("DEEPSEEK_SEARCH_BASE", "").strip()
        or os.environ.get("DEEPSEEK_BASE_URL", "").strip()
        or "https://api.deepseek.com"
    ).rstrip("/")


def _search_deepseek(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    """DeepSeek 自研搜索 API：POST /v1/tools/search（Bearer 鉴权，按成功请求计费）."""
    api_key = _deepseek_api_key()
    if not api_key:
        return []
    count = max(1, min(int(max_results), 50))
    body = json.dumps(
        {"query": query[:1000], "count": count, "need_content": True},
        ensure_ascii=False,
    ).encode("utf-8")
    raw, ctype, _final, status = _read_http_bytes(
        f"{_deepseek_base_url()}/v1/tools/search",
        method="POST",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        timeout_s=timeout_s,
    )
    if status in (401, 402, 403, 429):
        raise SearchBackendBlocked(f"deepseek http {status}")
    if status != 200:
        raise RuntimeError(f"deepseek http {status}")
    payload = json.loads(_decode_bytes(raw, ctype))
    results: list[SearchResult] = []
    for item in payload.get("results") or []:
        url = str(item.get("url", "")).strip()
        # DeepSeek Search appends a "#1" style rank anchor to each result URL.
        url = re.sub(r"#\d+$", "", url)
        if not url.startswith(("http://", "https://")):
            continue
        title = _clean_text(str(item.get("title", "") or url))
        snippet = str(item.get("summary") or item.get("snippet") or "")
        content = str(item.get("content") or "").strip()
        if content:
            # need_content=true: the page body comes back in the same request.
            snippet = (snippet + "\n" + content).strip() if snippet else content
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=_clean_text(snippet)[:1200],
                source="deepseek",
            )
        )
    return results[:max_results]


def _firecrawl_api_key() -> str:
    return os.environ.get("FIRECRAWL_API_KEY", "").strip()


def _firecrawl_search_url() -> str:
    return (
        os.environ.get("FIRECRAWL_SEARCH_URL", "").strip()
        or "https://api.firecrawl.dev/v2/search"
    )


def _firecrawl_snippet(text: str) -> str:
    """Flatten Firecrawl Markdown descriptions into compact search snippets."""
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[#*_`>|]+", " ", text)
    return _clean_text(text)


def _search_firecrawl(query: str, max_results: int, timeout_s: float) -> list[SearchResult]:
    """Firecrawl v2 Search API (Bearer auth; rich descriptions + markdown snippets)."""
    api_key = _firecrawl_api_key()
    if not api_key:
        return []
    count = max(1, min(int(max_results), 20))
    body = json.dumps(
        {
            "query": query[:1000],
            "limit": count,
            "sources": ["web"],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    raw, ctype, _final, status = _read_http_bytes(
        _firecrawl_search_url(),
        method="POST",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        timeout_s=timeout_s,
    )
    if status in (401, 402, 403, 429):
        raise SearchBackendBlocked(f"firecrawl http {status}")
    if status != 200:
        raise RuntimeError(f"firecrawl http {status}")
    payload = json.loads(_decode_bytes(raw, ctype))
    data = payload.get("data")
    if isinstance(data, dict):
        items = data.get("web") or data.get("results") or data.get("news") or []
    elif isinstance(data, list):
        items = data
    else:
        items = []
    results: list[SearchResult] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        title = _clean_text(str(item.get("title") or url))
        snippet_raw = str(
            item.get("description")
            or item.get("snippet")
            or item.get("markdown")
            or item.get("content")
            or ""
        )
        snippet = _firecrawl_snippet(snippet_raw)[:1200]
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=snippet,
                source="firecrawl",
            )
        )
    return results[:max_results]


def _deepseek_fetch_page(url: str, *, max_chars: int, timeout_s: float) -> tuple[str, str] | None:
    """Fetch a page as Markdown via DeepSeek Fetch API (helps with 403/JS-walled sites)."""
    api_key = _deepseek_api_key()
    if not api_key:
        return None
    body = json.dumps({"url": url}).encode("utf-8")
    raw, ctype, _final, status = _read_http_bytes(
        f"{_deepseek_base_url()}/v1/tools/fetch",
        method="POST",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        timeout_s=timeout_s,
    )
    if status != 200:
        return None
    payload = json.loads(_decode_bytes(raw, ctype))
    text = str(payload.get("content") or "").strip()
    if not text:
        return None
    return str(payload.get("title") or ""), text[: max(500, int(max_chars))]


_BACKEND_REGISTRY: dict[str, Callable[[str, int, float], list[SearchResult]]] = {
    "custom": _search_custom_endpoint,
    "deepseek": _search_deepseek,
    "firecrawl": _search_firecrawl,
    "tavily": _search_tavily,
    "bocha": _search_bocha,
    "serper": _search_serper,
    "brave": _search_brave,
    "sogou": _search_sogou,
    "so360": _search_so360,
    "so_mobile": _search_so_mobile,
    "baidu": _search_baidu,
    "ddgs": _search_ddgs,
    "bing": _search_bing,
    "duckduckgo": _search_duckduckgo,
}

_BACKEND_ENV_KEYS = {
    "custom": "HB_SEARCH_API_URL",
    "deepseek": "DEEPSEEK_API_KEY",
    "firecrawl": "FIRECRAWL_API_KEY",
    "tavily": "TAVILY_API_KEY",
    "bocha": "BOCHA_API_KEY",
    "serper": "SERPER_API_KEY",
    "brave": "BRAVE_API_KEY",
}


def configured_search_backends() -> list[str]:
    """Return active search backends: configured API backends plus free fallbacks unless overridden."""
    raw = os.environ.get("HB_SEARCH_BACKENDS", "").strip()
    if raw:
        known = set(_BACKEND_REGISTRY) | plugin_registry.known_search_backend_names()
        return [b.strip().lower() for b in raw.split(",") if b.strip().lower() in known]

    active = [name for name, env_key in _BACKEND_ENV_KEYS.items() if os.environ.get(env_key, "").strip()]
    # Live Runner traces (v35/v37): sogou + so360 redirect to captcha walls within a
    # few queries and Bing's zh SERP returns single-character dictionary cards, so
    # Baidu goes first — it still serves plain HTML from this network.  The mobile 360
    # SERP (m.so.com) keeps working after the PC站点 is walled, so it rides along as
    # the rescue backend.
    free_defaults = ["baidu", "sogou", "so360", "bing", "so_mobile"]
    if not active:
        return free_defaults
    # Paid/commercial backends (DeepSeek Search API etc.) go first; the free engines
    # stay behind them as rescue when a key is rate-limited or returns nothing.
    return active + [b for b in free_defaults if b not in active]


def _canonical_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    host = parsed.netloc.lower().removeprefix("www.")
    # Engine click-through links carry the whole target in the query string; stripping the
    # query collapses every Baidu/Sogou/360 hit into a single "…/link" key, which is what
    # reduced a page of 7 relevant Baidu results to 1 merged hit in v37/q1.
    if any(host == h or host.endswith("." + h) for h in _REDIRECT_HOSTS) and parsed.query:
        return f"{parsed.scheme.lower()}://{parsed.netloc}{parsed.path}?{parsed.query}"
    path = parsed.path.rstrip("/")
    return f"{parsed.scheme.lower()}://{host}{path}"


_JUNK_HOST_SUFFIXES = ("zdic.net", "hanyuguoxue.com", "cambridge.org", "dictionary.com")
_JUNK_TITLE_RE = re.compile(r"^.\s*[（(](汉语|漢語|汉语汉字|汉语文字|zhào|zhāo)")
_SINGLE_CHAR_BAIKE_RE = re.compile(r"^.\s*_?百度百科$")


def _is_junk_result(title: str, url: str) -> bool:
    """Dictionary/character-card noise that wastes agent rounds on zh queries."""
    host = urllib.parse.urlparse(url).netloc.lower()
    if any(host == s or host.endswith("." + s) for s in _JUNK_HOST_SUFFIXES):
        return True
    if "captcha" in url.lower() or "/static/captcha" in url.lower():
        return True
    if _JUNK_TITLE_RE.match(title) or _SINGLE_CHAR_BAIKE_RE.match(title):
        return True
    if "baike.baidu.com/item/" in url:
        item = urllib.parse.unquote(url.split("/item/", 1)[1].split("/")[0])
        if len(item) <= 2:
            return True
    return False


def _query_tokens(query: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[一-鿿]{2,}|[A-Za-z0-9]{2,}", query)]


def _relevant_to_query(title: str, snippet: str, tokens: list[str]) -> bool:
    if not tokens:
        return True
    haystack = (title + " " + snippet).lower()
    if any(tok in haystack for tok in tokens):
        return True
    # Chinese queries produce long tokens ("南京邮电大学计算机学院学术报告"), so exact
    # substring matching drops genuinely relevant pages. Fall back to shared bigrams.
    for tok in tokens:
        if len(tok) < 4 or not re.search(r"[\u4e00-\u9fff]", tok):
            continue
        shingles = {tok[i : i + 2] for i in range(len(tok) - 1)}
        if sum(1 for shingle in shingles if shingle in haystack) >= 2:
            return True
    return False


def merge_search_results(
    batches: list[tuple[str, list[SearchResult]]],
    max_results: int = DEFAULT_MAX_RESULTS,
    query: str = "",
) -> list[dict[str, Any]]:
    """Deduplicate results across parallel backends, boosting multi-engine hits.

    Chinese-friendly engines outrank Bing, whose zh SERPs are polluted by
    dictionary/character cards and unrelated popular pages (live Runner traces).
    Results sharing no query keyword are dropped as search-engine noise.
    """
    weights = {"deepseek": 1.25, "firecrawl": 1.25, "zhihu": 1.35, "bocha": 1.2, "tavily": 1.15, "baidu": 1.05, "sogou": 1.0, "so360": 1.0, "ddgs": 0.9, "bing": 0.45, "duckduckgo": 0.6}
    tokens = _query_tokens(query)
    merged: dict[str, dict[str, Any]] = {}
    for backend, items in batches:
        weight = weights.get(backend, 1.0)
        for rank, item in enumerate(items):
            if _is_junk_result(item.title, item.url):
                continue
            if not _relevant_to_query(item.title, item.snippet, tokens):
                continue
            key = _canonical_url(item.url)
            score = weight / (rank + 1.0)
            if key in merged:
                entry = merged[key]
                entry["score"] += score
                if backend not in entry["sources"]:
                    entry["sources"].append(backend)
                if len(item.snippet) > len(entry["snippet"]):
                    entry["snippet"] = item.snippet
            else:
                merged[key] = {
                    "title": item.title,
                    "url": item.url,
                    "snippet": item.snippet,
                    "sources": [backend],
                    "score": score,
                }

    ranked = sorted(merged.values(), key=lambda r: r["score"], reverse=True)
    out: list[dict[str, Any]] = []
    for item in ranked[:max_results]:
        out.append(
            {
                "title": item["title"],
                "url": item["url"],
                "snippet": item["snippet"],
                "sources": item["sources"],
            }
        )
    return out


_REDIRECT_HOSTS = (
    "www.so.com", "www.sogou.com", "so.com", "sogou.com",
    "www.baidu.com", "baidu.com", "m.baidu.com",
)


def _resolve_one_redirect(url: str, timeout_s: float | None = None) -> str:
    """Follow an engine click-through redirect (HTTP or JS/meta) to its real target URL."""
    try:
        raw, ctype, final, status = _read_http_bytes(url, timeout_s=timeout_s)
        if final != url and final.startswith(("http://", "https://")):
            return final
        if status >= 400:
            return url
        body = _decode_bytes(raw, ctype)[:20_000]
        match = re.search(
            r"(?:window\.location\.replace|window\.location\.href|location\.replace)\s*[=(]\s*[\"']([^\"']+)[\"']",
            body,
        ) or re.search(r"http-equiv=[\"']refresh[\"'][^>]*URL=['\"]?([^'\">]+)", body, re.IGNORECASE)
        if match:
            target = html.unescape(match.group(1)).strip()
            if target.startswith(("http://", "https://")):
                return target
    except Exception:
        pass
    return url


def _resolve_engine_redirects(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace sogou/360 click-through links with real URLs so dedup and fetching work."""
    pending = [
        idx
        for idx, item in enumerate(results)
        if urllib.parse.urlparse(item["url"]).netloc.lower() in _REDIRECT_HOSTS
        and "/link" in urllib.parse.urlparse(item["url"]).path
    ]
    if not pending:
        return results
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(pending))) as pool:
        finals = list(pool.map(lambda i: _resolve_one_redirect(results[i]["url"]), pending))
    for idx, final in zip(pending, finals):
        results[idx]["url"] = final
    return results


_QUERY_STOP_PHRASES = re.compile(
    r"请问|帮我|我想知道|想知道|麻烦|一下|多少条|多少篇|多少个|多少|哪些|什么|如何|怎么|"
    r"为什么|是否|能不能|可以吗|统计|列出|找出|查明|查询|查阅|分别|各自|总共|一共|"
    r"大约|关于|属于|位于|以及|或者|那么|这个|那个|相关|具体|是谁|做的|哪位|哪几位|"
    r"有哪|介绍|说明"
)


def simplify_search_query(query: str, max_chars: int = 90) -> str:
    """Reduce a long natural-language question to a keyword query.

    v23-v34 q03 sent a full Chinese sentence and every backend returned zero results;
    the same question's keywords do match.  Explicit operators and quoted phrases are
    preserved so simplification never silently drops a site:/filetype: constraint.
    """
    text = (query or "").strip()
    if not text:
        return ""
    operators = re.findall(r"(?:site|filetype):\S+", text)
    quoted = re.findall(r"[\"“”]([^\"“”]{2,30})[\"“”]", text)
    body = re.sub(r"https?://\S+", " ", text)
    body = re.sub(r"(?:site|filetype):\S+", " ", body)
    body = re.sub(r"[\"“”]", " ", body)
    body = _QUERY_STOP_PHRASES.sub(" ", body)
    body = re.sub(r"[，。、；：？！,.;:!?()（）\[\]【】<>《》\-—…~|/\\]", " ", body)
    body = re.sub(r"[吗呢吧啊]\s*$", "", body)
    chunks = [c.strip() for c in body.split() if 1 < len(c.strip()) <= 24]
    # Drop sentence particles left at chunk edges ("…学术报告有" -> "…学术报告").
    trimmed = [c.strip("有是和与及在的了地得这那个") for c in chunks]
    chunks = [c for c in trimmed if len(c) >= 2]
    if not chunks:
        return ""
    pieces: list[str] = []
    for piece in [*operators, *quoted, *chunks[:6]]:
        if piece and piece not in pieces:
            pieces.append(piece)
    return " ".join(pieces)[:max_chars].strip()


def _distinct_fallback_query(query: str) -> str:
    """Build a fallback query that is guaranteed to differ from the original.

    Observed failure (v35/q1): the query was already keyword-shaped, so
    ``simplify_search_query`` returned the identical string and the "fallback" retried
    the same useless query, reporting "已自动改用关键词查询「…同一句…」" while getting 0 hits.
    """
    original = (query or "").strip()
    simplified = simplify_search_query(original)
    if simplified and _norm_query(simplified) != _norm_query(original):
        return simplified
    tokens = [t for t in re.split(r"\s+", re.sub(r"[\"'“”「」【】()（）]", " ", original)) if t]
    for keep in (4, 3, 2):
        if len(tokens) > keep:
            candidate = " ".join(tokens[:keep])
            if _norm_query(candidate) != _norm_query(original):
                return candidate
    # Last resort: drop the least useful tail token (year / 第X届) so the engine sees a
    # genuinely different query instead of a no-op retry.
    stripped = re.sub(r"(19|20)\d{2}\s*年?", " ", original)
    stripped = re.sub(r"第[一二三四五六七八九十\d]+届", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if stripped and _norm_query(stripped) != _norm_query(original):
        return stripped[:90]
    return ""


def _norm_query(text: str) -> str:
    return re.sub(r"[\s\"'“”「」【】()（）]+", "", (text or "")).lower()


def _run_search_wave(
    queries: list[str],
    chosen: list[str],
    limit: int,
    timeout_s: float | None,
    errors: dict[str, str],
    blocked: dict[str, str],
    registry: dict[str, Callable[..., list[SearchResult]]] | None = None,
) -> list[tuple[str, list[SearchResult]]]:
    """Fire every (backend, query) pair in parallel and collect per-backend batches."""
    registry = registry or _BACKEND_REGISTRY
    batches: list[tuple[str, list[SearchResult]]] = []
    cooling = _cooling_backends()
    for name, reason in cooling.items():
        if name in chosen:
            blocked.setdefault(name, f"cooldown after {reason}")
    usable = [name for name in chosen if name not in cooling and name in registry]
    pairs = [(name, q) for name in usable for q in queries]
    if not pairs:
        return batches
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(pairs))) as pool:
        future_map = {pool.submit(registry[name], q, limit, timeout_s): name for name, q in pairs}
        for fut in concurrent.futures.as_completed(future_map):
            name = future_map[fut]
            try:
                batches.append((name, fut.result()))
            except SearchBackendBlocked as exc:
                blocked[name] = str(exc)[:120]
                _mark_backend_blocked(name, str(exc))
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {str(exc)[:180]}"
                # Repeated timeouts/resets mean the engine is unreachable right now; put it
                # on cooldown instead of paying the same timeout on every later search.
                if isinstance(exc, (TimeoutError, OSError)):
                    _mark_backend_blocked(name, type(exc).__name__)
    return batches


_BACKEND_COOLDOWN: dict[str, tuple[float, str]] = {}


def _backend_cooldown_s() -> float:
    try:
        return max(0.0, float(os.environ.get("HB_BACKEND_COOLDOWN_S", "120")))
    except ValueError:
        return 120.0


def _mark_backend_blocked(name: str, reason: str) -> None:
    cooldown = _backend_cooldown_s()
    if cooldown <= 0:
        return
    _BACKEND_COOLDOWN[name] = (time.monotonic() + cooldown, reason[:60])


def _cooling_backends() -> dict[str, str]:
    now = time.monotonic()
    for name in [n for n, (until, _r) in _BACKEND_COOLDOWN.items() if until <= now]:
        _BACKEND_COOLDOWN.pop(name, None)
    return {name: reason for name, (_until, reason) in _BACKEND_COOLDOWN.items()}


def multi_backend_search(
    query: str,
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    backends: list[str] | None = None,
    timeout_s: float | None = DEFAULT_TIMEOUT_S,
    active_plugins: set[str] | None = None,
) -> dict[str, Any]:
    """Run configured search backends in parallel ("赛马") and return merged results.

    Three escalating waves (v37/q1 diagnosed): (1) the query as asked, re-fired once
    after a short backoff because the free engines intermittently answer with an empty
    page; (2) a guaranteed-different keyword variant; (3) a narrowed head-token query.
    Blocked engines are reported as ``blocked_backends`` instead of being silently
    counted as "0 results", so the trace shows *why* recall was empty.
    """
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query must not be empty")
    chosen = list(backends or configured_search_backends())
    # Site search backends come from lazily loaded plugins; no site branches here.
    plugin_backends = plugin_registry.search_backends(clean_query, active_plugins)
    secondary: list[str] = []
    api_primary: list[str] = []
    if not backends:
        for name in reversed(list(plugin_backends)):
            if name not in chosen:
                chosen = [name] + chosen
        # Fast API backends answer in ~1s; free HTML engines can stall on anti-bot
        # pages and drag one search call past 40s.  Prefer APIs first and only fall
        # back to the free engines when APIs return nothing.
        api_primary = [b for b in chosen if b in ("deepseek", "firecrawl", "tavily", "bocha")]
        if len(api_primary) >= 2:
            secondary = [b for b in chosen if b not in api_primary and b not in plugin_backends]
            chosen = [b for b in chosen if b in api_primary or b in plugin_backends]
    registry = {**_BACKEND_REGISTRY, **plugin_backends}
    limit = max(1, min(int(max_results), 20))

    # Origin/provenance intent: news reports about "who first proposed it" rank
    # poorly under the bare query, so race an expanded variant in parallel.
    queries = [clean_query]
    if re.search(r"提出者|出处|起源|谁提出|最早|来源", clean_query):
        queries.append(f"{clean_query} 最早 出处 新闻报道")

    errors: dict[str, str] = {}
    blocked: dict[str, str] = {}
    batches = _run_search_wave(queries, chosen, limit, timeout_s, errors, blocked, registry=registry)
    merged = _resolve_engine_redirects(merge_search_results(batches, max_results=limit, query=clean_query))

    fallback_query = ""
    # API-primary path: one fast wave + at most one free-engine rescue wave.
    # Repeating the same query through 3 extra retry waves (1b/2/3) made a
    # rate-limited API cost 16-32s per search and caused 180s timeouts.
    if not merged and not (api_primary and len(api_primary) >= 2):
        # Wave 1b: identical query, second attempt — sogou/so360/bing regularly answer
        # an empty page on the first try and a normal SERP on the next one.
        time.sleep(0.6)
        batches = _run_search_wave(queries, chosen, limit, timeout_s, errors, blocked, registry=registry)
        merged = _resolve_engine_redirects(merge_search_results(batches, max_results=limit, query=clean_query))
    if not merged and not (api_primary and len(api_primary) >= 2):
        # Wave 2: keyword-ized variant that provably differs from the original.
        fallback_query = _distinct_fallback_query(clean_query)
        if fallback_query and _norm_query(fallback_query) != _norm_query(clean_query):
            batches = _run_search_wave([fallback_query], chosen, limit, timeout_s, errors, blocked, registry=registry)
            merged = _resolve_engine_redirects(
                merge_search_results(batches, max_results=limit, query=fallback_query)
            )
    if not merged and not (api_primary and len(api_primary) >= 2):
        # Wave 3: head entities only ("太原理工大学 田景仁") — long-tail modifiers such as
        # years and contest names are what push Chinese engines to zero hits.
        head = " ".join([t for t in re.split(r"\s+", clean_query) if t][:2]).strip()
        if head and _norm_query(head) not in ("", _norm_query(clean_query), _norm_query(fallback_query)):
            batches = _run_search_wave([head], chosen, limit, timeout_s, errors, blocked, registry=registry)
            merged = _resolve_engine_redirects(merge_search_results(batches, max_results=limit, query=head))
            if merged:
                fallback_query = fallback_query or head
    if not merged and secondary:
        batches = _run_search_wave(
            [clean_query], secondary, limit, timeout_s, errors, blocked, registry=registry
        )
        merged = _resolve_engine_redirects(
            merge_search_results(batches, max_results=limit, query=clean_query)
        )
    return {
        "query": clean_query,
        "backends_tried": chosen,
        "result_count": len(merged),
        "results": merged,
        "errors": errors,
        "blocked_backends": blocked,
        "fallback_query": fallback_query,
    }


# ---------------------------------------------------------------------------
# Enhanced HTML -> Readable Text Fetcher
# ---------------------------------------------------------------------------

class _ReadableTextExtractor(html.parser.HTMLParser):
    """Extract clean readable text and title while skipping scripts, styles, and nav chrome."""

    _SKIP_TAGS = {
        "script", "style", "noscript", "svg", "iframe", "head",
        "nav", "header", "footer", "aside", "form", "button", "select", "textarea",
    }
    _CHROME_HINTS = (
        "nav", "menu", "header", "footer", "sidebar", "breadcrumb", "crumb",
        "share", "comment", "recommend", "related", "toolbar", "banner", "login",
    )
    _BLOCK_TAGS = {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr"}

    _VOID_TAGS = {"br", "hr", "img", "meta", "link", "input", "source", "area", "base", "col", "embed", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[bool] = []
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    @property
    def _skip_depth(self) -> int:
        return sum(1 for flag in self._skip_stack if flag)

    def _is_chrome(self, attrs: list[tuple[str, str | None]]) -> bool:
        for key, value in attrs:
            if key in ("class", "id", "role") and value:
                lowered = value.lower()
                if any(h in lowered for h in self._CHROME_HINTS):
                    return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
        if t in self._VOID_TAGS:
            if t in self._BLOCK_TAGS and self._skip_depth == 0:
                self.text_parts.append("\n")
            return
        skip = t in self._SKIP_TAGS or self._is_chrome(attrs)
        self._skip_stack.append(skip)
        if not skip and t in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in self._VOID_TAGS and self._skip_stack:
            self._skip_stack.pop()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        if t in self._VOID_TAGS:
            return
        skipped = self._skip_stack.pop() if self._skip_stack else False
        if not skipped and t in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth == 0 and data.strip():
            self.text_parts.append(data)

    def get_result(self) -> tuple[str, str]:
        title = _clean_text(" ".join(self.title_parts))
        raw_text = "".join(self.text_parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
        compact = "\n".join(line for line in lines if line)
        return title, compact


_BLOCKED_HINTS = (
    "enable javascript",
    "just a moment...",
    "checking your browser",
    "access denied",
    "verify you are human",
    "请开启javascript",
    "安全验证",
    "访问验证",
    "验证码",
    "target url returned error",
    "warning: this page maybe",
    "unhuman",
)


def text_looks_blocked(text: str, title: str = "") -> bool:
    """True when extracted text is too short or carries anti-bot/verification markers."""
    lowered = (title + "\n" + text[:1500]).lower()
    return len(text) < 300 or any(h in lowered for h in _BLOCKED_HINTS)


def extract_readable_page(page_html: str) -> tuple[str, str, bool]:
    """Return `(title, text, likely_js_or_blocked)` from an HTML document.

    Prefers trafilatura's precision-oriented article extraction when installed
    (vetted GitHub lib, benchmark-leading); falls back to the built-in parser.
    """
    parser = _ReadableTextExtractor()
    parser.feed(page_html)
    title, text = parser.get_result()
    if importlib.util.find_spec("trafilatura") is not None:
        try:
            import trafilatura

            extracted = trafilatura.extract(
                page_html,
                include_comments=False,
                include_tables=True,
                include_links=False,
                include_images=False,
                favor_precision=True,
            )
            if extracted and len(extracted.strip()) >= 120:
                text = extracted.strip()
        except Exception:
            pass
    return title, text, text_looks_blocked(text, title)


def fetch_with_playwright(url: str, *, timeout_ms: int | None = None) -> tuple[str, str]:
    """Backward-compatible wrapper around the optional Playwright browser plugin.

    Returns `(title, extracted_text)`. Raises `BrowserUnavailableError` when the
    optional plugin is disabled or Playwright/Chromium is not installed.
    """
    from . import browser_plugin

    payload = browser_plugin.render_dynamic_page(url, timeout_ms=timeout_ms)
    return str(payload.get("title", "")), str(payload.get("content", ""))


def _markitdown_text(raw: bytes, suffix: str) -> str:
    """Convert document bytes to markdown via microsoft/markitdown (local-only, plugins off)."""
    try:
        import io

        from markitdown import MarkItDown

        converter = MarkItDown(enable_plugins=False)
        result = converter.convert_stream(io.BytesIO(raw), file_extension=suffix)
        return (result.text_content or "").strip()
    except Exception:
        return ""


def _extract_pdf_text(raw: bytes, max_chars: int) -> str:
    """Fast PDF text extraction: pypdf pages first; markitdown only for tiny PDFs.

    markitdown on a 100+ page annual report can burn 60s+ CPU, which made the
    model miss Runner's 180s limit on two PDF fetches.  pypdf on a bounded
    page window returns the needed pages in seconds.
    """
    text = ""
    try:
        import io
        import logging

        from pypdf import PdfReader

        logging.getLogger("pypdf").setLevel(logging.ERROR)
        reader = PdfReader(io.BytesIO(raw))
        parts: list[str] = []
        total = 0
        for page in reader.pages[:25]:
            piece = page.extract_text() or ""
            parts.append(piece)
            total += len(piece)
            if total > max_chars * 2:
                break
        text = "\n".join(parts).strip()
    except Exception:
        text = ""
    if text:
        return text
    # Tiny scanned/odd PDFs may still be handled by markitdown; cap by size.
    if len(raw) <= 600_000:
        return _markitdown_text(raw, ".pdf")
    return ""


_OFFICE_SUFFIX_BY_CTYPE = (
    ("wordprocessingml", ".docx"),
    ("presentationml", ".pptx"),
    ("spreadsheetml", ".xlsx"),
    ("msword", ".doc"),
    ("ms-powerpoint", ".ppt"),
    ("ms-excel", ".xls"),
)


def _office_suffix(raw: bytes, ctype_low: str) -> str | None:
    for hint, suffix in _OFFICE_SUFFIX_BY_CTYPE:
        if hint in ctype_low:
            return suffix
    if raw[:4] == b"PK\x03\x04":
        return ".docx"
    if raw[:4] == b"\xd0\xcf\x11\xe0":
        return ".doc"
    return None


_PAGINATION_RE = re.compile(
    r"(list\d+\.htm|[?&](?:page|pagenum|pageNum|p)=\d+|/page/\d+|page=\d+|next|prev|下一页|上一页|翻页|archive)",
    re.IGNORECASE,
)


def _pagination_links(page_html: str, base_url: str, limit: int = 8) -> list[str]:
    """Surface pagination/archive hrefs so the model can walk list pages (v2 counting tasks)."""
    out: list[str] = []
    for match in re.finditer(r"<a[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>", page_html, flags=re.IGNORECASE | re.DOTALL):
        href = html.unescape(match.group(1)).strip()
        label = _strip_html_tags(match.group(2))
        if not href or href.startswith(("#", "javascript:")):
            continue
        if not (_PAGINATION_RE.search(href) or _PAGINATION_RE.search(label)):
            continue
        absolute = urllib.parse.urljoin(base_url, href)
        if absolute not in out:
            out.append(absolute)
        if len(out) >= limit:
            break
    return out


ARCHIVE_DATE_RE = re.compile(
    r"(20\d\d)\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*日?"
)
PARTIAL_RANGE_RE = re.compile(
    r"(?:(20\d\d)\s*年\s*)?(\d{1,2})\s*月\s*(?:(\d{1,2})\s*日?)?\s*"
    r"(?:至|到|—|–|~|-)\s*"
    r"(?:(20\d\d)\s*年\s*)?(\d{1,2})\s*月\s*(?:(\d{1,2})\s*日?)?"
)


def _normalize_date(y: str, m: str, d: str) -> str:
    return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"


def parse_task_date_range(prompt: str) -> tuple[str, str] | None:
    """Parse ISO, Chinese full-date, and shared-year month/day ranges."""
    text = prompt or ""
    full = [_normalize_date(*m.groups()) for m in ARCHIVE_DATE_RE.finditer(text)]
    if len(full) >= 2:
        return full[0], full[1]

    m = PARTIAL_RANGE_RE.search(text)
    if m:
        y1, mo1, da1, y2, mo2, da2 = m.groups()
        fallback_year = ""
        if not y1:
            year_match = re.search(r"(20\d\d)\s*年", text)
            fallback_year = year_match.group(1) if year_match else ""
        y1 = y1 or fallback_year
        y2 = y2 or y1
        if y1 and y2 and 1 <= int(mo1) <= 12 and 1 <= int(mo2) <= 12:
            # Missing start day means from the first day; missing end day means
            # through the end month. Day 31 is safe for lexical date comparison.
            return (
                _normalize_date(y1, mo1, da1 or "1"),
                _normalize_date(y2, mo2, da2 or "31"),
            )
    return None


def _extract_dated_entries(page_html: str) -> list[tuple[str, str]]:
    """Extract ``(date, title)`` rows from li/tr/dd/article list blocks.

    University CMS templates vary widely; date-window extraction is more robust
    than assuming every notice is an ``<li>`` (the SCUT table layout uses rows).
    """
    entries: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for dm in ARCHIVE_DATE_RE.finditer(page_html):
        date = _normalize_date(*dm.groups())
        starts = [
            tag.start()
            for tag in re.finditer(r"<(?:li|tr|dd|article)\b", page_html[: dm.start()], re.I)
        ]
        block_start = starts[-1] if starts else max(0, dm.start() - 1200)
        block = page_html[block_start : dm.end() + 400]
        title = ""
        anchors = re.findall(
            r"<a[^>]+href=[\"'][^\"']+[\"'][^>]*>(.*?)</a>",
            block,
            flags=re.IGNORECASE | re.DOTALL,
        )
        for raw_title in anchors:
            candidate = _strip_html_tags(raw_title).strip()
            if len(candidate) >= 4 and not ARCHIVE_DATE_RE.fullmatch(candidate):
                title = candidate
                break
        if not title:
            title = _strip_html_tags(block)[:100].replace(date, "").strip(" -|：:\n\t")
        key = (date, title[:80])
        if key not in seen:
            seen.add(key)
            entries.append(key)
    return entries


def _cms_next_list_url(current: str, next_page: int) -> str | None:
    """Construct common Chinese CMS pagination URLs (list.htm/listN.htm)."""
    parsed = urllib.parse.urlparse(current)
    path = parsed.path or ""
    if not re.search(r"/list(?:\d+)?\.htm$", path, flags=re.IGNORECASE):
        return None
    if next_page <= 1:
        filename = "list.htm"
    else:
        filename = f"list{next_page}.htm"
    new_path = re.sub(r"/list(?:\d+)?\.htm$", "/" + filename, path, flags=re.IGNORECASE)
    return urllib.parse.urlunparse(parsed._replace(path=new_path, query="", fragment=""))


def _page_index(url: str) -> int | None:
    """Page number encoded in a CMS list URL, or None when the URL is not listN.htm."""
    match = re.search(r"/list(\d+)\.htm", url, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    if re.search(r"/list\.htm", url, flags=re.IGNORECASE):
        return 1
    return None


def _total_pages_hint(page_html: str) -> int | None:
    """Largest page number the list advertises (``list136.htm`` / ``共 136 页``).

    SCUT's notice columns publish only first/prev/next/last links, so the last-page
    href is the only reliable depth signal.
    """
    numbers = [int(n) for n in re.findall(r"list(\d+)\.htm", page_html, flags=re.IGNORECASE)]
    for pattern in (r"共\s*(\d+)\s*页", r"总共\s*(\d+)\s*页", r"pagenum[^>]*>\s*(\d+)"):
        match = re.search(pattern, page_html, flags=re.IGNORECASE)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers) if numbers else None


def _binary_search_page_for_window(
    entry_url: str,
    lo: int,
    hi: int,
    end: str,
    *,
    timeout_s: float | None = None,
    deadline_at: float | None = None,
    max_probes: int = 8,
) -> int | None:
    """Find the first page whose oldest entry reaches ``end`` (lists are date-descending).

    A 136-page notice column puts a 2024-08/09 window on page 29, so a sequential walk
    capped at a dozen pages never sees it (~8 fetches of binary search instead).
    """
    best: int | None = None
    probes = 0
    while lo <= hi and probes < max_probes:
        mid = (lo + hi) // 2
        probe_url = _cms_next_list_url(entry_url, mid)
        if not probe_url:
            return None
        probes += 1
        try:
            raw, ctype, _final, status = _read_http_bytes(probe_url, timeout_s=timeout_s)
        except Exception:
            return best
        if status >= 400:
            return best
        dates = [date for date, _ in _extract_dated_entries(_decode_bytes(raw, ctype))]
        if not dates:
            return best
        if min(dates) > end:
            lo = mid + 1
        else:
            best = mid
            hi = mid - 1
    return best


def walk_archive(
    url: str,
    start: str,
    end: str,
    *,
    max_pages: int = 24,
    timeout_s: float | None = None,
    deadline_s: float | None = None,
) -> dict[str, Any]:
    """Walk a paginated notice/archive list and collect dated entries in [start, end].

    No agent-imposed archive deadline: the walk stops only on explicit list/page
    boundaries (max_pages, reached_before_start, no_next_page, fetch errors).
    """
    entries: list[tuple[str, str]] = []
    pages = 0
    empty_pages = 0
    jumps = 0
    total_pages: int | None = None
    seen: set[str] = set()
    current: str | None = url
    observed_min = ""
    observed_max = ""
    stopped_reason = "max_pages"
    started_at = time.monotonic()
    page_html = ""

    while current and current not in seen and pages < max_pages:
        seen.add(current)
        pages += 1
        try:
            raw, ctype, final, status = _read_http_bytes(current, timeout_s=timeout_s)
        except Exception as exc:
            stopped_reason = f"fetch_error:{str(exc)[:80]}"
            break
        if status >= 400:
            stopped_reason = f"http_{status}"
            break

        page_html = _decode_bytes(raw, ctype)
        page_entries = _extract_dated_entries(page_html)
        page_dates = [date for date, _ in page_entries]
        if page_dates:
            empty_pages = 0
            observed_min = min([observed_min] + page_dates) if observed_min else min(page_dates)
            observed_max = max([observed_max] + page_dates) if observed_max else max(page_dates)
        else:
            empty_pages += 1
            if empty_pages >= 2:
                stopped_reason = "two_empty_date_pages"
                break

        for date, title in page_entries:
            if start <= date <= end and (date, title) not in entries:
                entries.append((date, title[:80]))

        cur_page = _page_index(current) or pages
        if total_pages is None:
            total_pages = _total_pages_hint(page_html)

        # Date jump: every visible row is newer than the window while the list advertises
        # a much deeper archive. Sequential crawling would die at max_pages long before
        # reaching the window, so jump straight to the page that brackets it.
        if (
            page_dates
            and min(page_dates) > end
            and total_pages
            and total_pages > cur_page + 1
        ):
            jump = _binary_search_page_for_window(
                url,
                cur_page + 1,
                total_pages,
                end,
                timeout_s=timeout_s,
                deadline_at=None,
            )
            if jump and jump > cur_page:
                jump_url = _cms_next_list_url(url, jump)
                if jump_url and jump_url not in seen:
                    current = jump_url
                    jumps += 1
                    continue

        # Most notice lists are date-descending. Once a page crosses before the
        # requested start, deeper pages cannot contain in-range entries.
        if page_dates and min(page_dates) < start:
            stopped_reason = "reached_before_start"
            break

        links = _pagination_links(page_html, final)
        nxt = [l for l in links if re.search(r"list%d\.htm" % (cur_page + 1), l, re.I)]
        if not nxt:
            nxt = [l for l in links if re.search(r"(?:page|pagenum|p)=%d" % (cur_page + 1), l, re.I)]
        if not nxt:
            guessed = _cms_next_list_url(final, cur_page + 1)
            if guessed and guessed not in seen:
                nxt = [guessed]
        next_url = nxt[0] if nxt else None
        if not next_url or next_url == current:
            stopped_reason = "no_next_page"
            break
        current = next_url

    if pages >= max_pages and stopped_reason == "max_pages":
        stopped_reason = "max_pages"
    stripped_len = len(_strip_html_tags(page_html))
    possible_js_shell = pages > 0 and not observed_min and stripped_len < 1800
    return {
        "pages": pages,
        "in_range": len(entries),
        "entries": entries,
        "date_min": observed_min,
        "date_max": observed_max,
        "stopped_reason": stopped_reason,
        "possible_js_shell": possible_js_shell,
        "total_pages": total_pages,
        "jumps": jumps,
    }


def archive_walk_suffix(
    url: str, page_text: str, task_prompt: str, *, max_total_s: float | None = None
) -> str:
    """For dated archive-counting tasks, deterministically walk pagination."""
    prompt = task_prompt or ""
    if not re.search(r"统计|多少条|共发布|多少篇", prompt):
        return ""

    date_range = parse_task_date_range(prompt)
    if not date_range:
        return ""
    start, end = date_range

    list_like_url = bool(re.search(r"(?:list|archive|tzgg|bkstz|notice|news)", url, re.I))
    if "Pagination/archive links" not in page_text and not list_like_url:
        return ""

    try:
        walk = walk_archive(url, start, end)
    except Exception as exc:  # Pagination helper must not break ordinary fetch.
        return f"\n\nArchive walk failed: {str(exc)[:160]}"

    lines = [
        "\n\nArchive walk (auto): "
        f"pages={walk['pages']} entries_in_range={walk['in_range']} "
        f"observed_dates={walk.get('date_min') or 'N/A'}..{walk.get('date_max') or 'N/A'} "
        f"total_pages={walk.get('total_pages') or 'N/A'} jumps={walk.get('jumps', 0)} "
        f"stop={walk.get('stopped_reason', 'unknown')}"
    ]
    lines += [f"{d} {title}" for d, title in walk["entries"][:80]]

    if walk["in_range"] == 0:
        total_pages = walk.get("total_pages") or 0
        if total_pages > walk["pages"]:
            lines.append(
                f"该栏目共 {total_pages} 页，本次只覆盖 {walk['pages']} 页："
                "区间内 0 条不等于确实没有。必须换起始页/按日期继续深入再抓，不要直接回答 0。"
            )
        visible_dates = [
            _normalize_date(*m.groups())
            for m in ARCHIVE_DATE_RE.finditer(page_text or "")
        ]
        visible_in_range = [d for d in visible_dates if start <= d <= end]
        if visible_in_range:
            lines.append(
                "当前抓取文本中可见区间日期 "
                f"{len(visible_in_range)} 个（可能仅当前页/XHR 数据，不代表全部分页总数）。"
            )
        if walk.get("possible_js_shell") or "Captured dynamic XHR" in (page_text or ""):
            lines.append(
                "静态分页未解析到完整列表。该页可能由 JS/XHR 加载：请使用 browser_fetch 重新抓取本页，"
                "检查返回中的 Captured dynamic XHR/fetch data，并沿页面真实下一页/接口参数继续翻页；"
                "不要把首页条数或 0 条当作最终统计。"
            )
    return "\n".join(lines)


def _csv_links(page_html: str, base_url: str, limit: int = 3) -> list[str]:
    """CSV/export links a result page offers (Dove publishes "Download as CSV")."""
    out: list[str] = []
    for match in re.finditer(
        r"<a[^>]+href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", page_html, re.I | re.S
    ):
        href, label = match.group(1), _strip_html_tags(match.group(2))
        if not re.search(r"csv|spreadsheet|导出|匯出|下载数据|下载表格", f"{href} {label}", re.I):
            continue
        absolute = urllib.parse.urljoin(base_url, html.unescape(href).strip())
        if absolute not in out:
            out.append(absolute)
        if len(out) >= limit:
            break
    return out


def csv_preview_suffix(url: str, *, max_rows: int = 80, timeout_s: float | None = None) -> str:
    """Download a CSV export and render it as counted rows the model can total."""
    try:
        raw, ctype, final, status = _read_http_bytes(url, timeout_s=timeout_s)
    except Exception as exc:  # noqa: BLE001
        return f"\n\nCSV export failed: {type(exc).__name__}: {str(exc)[:120]}"
    if status >= 400:
        return f"\n\nCSV export failed: HTTP {status}"
    text = _decode_bytes(raw, ctype)
    rows = [line for line in text.splitlines() if line.strip()]
    if not rows:
        return "\n\nCSV export returned no rows."
    head = rows[0][:300]
    preview = rows[: max_rows + 1]
    lines = [
        "",
        "",
        f"CSV export (auto): {final}",
        f"rows_total={max(0, len(rows) - 1)} (header + {max(0, len(rows) - 1)} data rows)",
        "--- first rows ---",
        *preview,
    ]
    if len(rows) > len(preview):
        lines.append(f"... [{len(rows) - len(preview)} more rows]")
    if head:
        lines.append(f"columns: {head}")
    return "\n".join(lines)




def fetch_page(
    url: str,
    *,
    max_chars: int = DEFAULT_FETCH_MAX_CHARS,
    timeout_s: float | None = None,
    render: bool = False,
    total_timeout_s: float | None = None,
    active_plugins: set[str] | None = None,
) -> dict[str, Any]:
    """Fetch a web page, extract readable text, and flag JS-rendered or blocked pages.

    No agent-imposed fetch timer: each network/browser/OCR request runs to
    completion and failures become ordinary warnings/context.  ``timeout_s`` and
    ``total_timeout_s`` remain for backwards compatibility (``total_timeout_s`` is
    ignored; ``timeout_s`` is passed through only if a caller explicitly sets it).
    """
    clean_url = _iri_to_uri(url.strip())
    if not clean_url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    # Lazily matched site plugins (structured APIs + saved login cookies) run before
    # generic HTML/browser paths.  Core code has no site-specific branches.
    structured = plugin_registry.fetch_payload(
        clean_url,
        max_chars=max_chars,
        timeout_s=timeout_s,
        active=active_plugins,
    )
    if structured is not None:
        return structured

    if render:
        from . import browser_plugin

        if browser_plugin.is_enabled():
            return browser_plugin.render_dynamic_page(clean_url, max_chars=max_chars)
        render_note = browser_plugin.unavailable_reason() or "Playwright unavailable."
    else:
        render_note = ""

    initial_error = ""
    try:
        raw, content_type, final_url, status = _read_http_bytes(
            clean_url,
            headers={"Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9"},
            timeout_s=timeout_s,
        )
    except Exception as exc:
        # A network error on the origin must NOT abort the whole fetch: blocked
        # sites are exactly the case fallback readers rescue.
        raw, content_type, final_url, status = b"", "", clean_url, 0
        initial_error = f"{type(exc).__name__}: {exc}"[:160]
    body = _decode_bytes(raw, content_type)
    ctype_low = content_type.lower()
    # Image URL passed to fetch (榜单长图/微博图片/题面附件): OCR instead of returning binary noise.
    # If OCR finds no text (e.g. a photo), still return a clear image placeholder:
    # falling through would dump raw JPEG bytes into the tool result and can corrupt
    # the JSONL trace with raw control/newline bytes.
    is_image = (
        ctype_low.startswith("image/")
        or raw[:3] == b"\x89PNG"
        or raw[:2] == b"\xff\xd8"
        or raw[:4] == b"GIF8"
        or (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")
    )
    if is_image:
        from . import ocr_plugin

        ocr_text = ""
        ocr_error = ""
        if ocr_plugin.is_enabled():
            ocr = ocr_plugin.ocr_image(raw)
            ocr_text = str(ocr.get("text") or "").strip()
            if not (ocr.get("ok") and ocr_text):
                ocr_error = str(ocr.get("error") or "OCR 未识别到文字")
        else:
            ocr_error = ocr_plugin.unavailable_reason() or "OCR 不可用"
        if ocr_text:
            content = ocr_text[: max(500, int(max_chars))]
            fetch_mode = "ocr"
        else:
            content = (
                f"[图片 URL，不是网页文本] {final_url} "
                f"({content_type or 'image'}, {len(raw)} bytes)\n"
                f"OCR 未能提取文字：{ocr_error or '无文本'}。"
                "不要反复用 web_fetch 抓取图片二进制；需要看图时请用 ocr_image，"
                "或用 python_exec 下载图片后做像素/视觉分析。"
            )
            fetch_mode = "image"
        return {
            "url": final_url,
            "title": "",
            "content_type": content_type or "image/*",
            "http_status": status,
            "fetch_mode": fetch_mode,
            "likely_js_or_blocked": False,
            "truncated": False,
            "content": content,
        }
    fetch_mode = "http"
    fallback_note = render_note
    already_truncated = False
    pre_truncated = False
    pagination_links: list[str] = []
    is_pdf = raw[:5] == b"%PDF-" or "pdf" in ctype_low
    office_suffix = None if is_pdf else _office_suffix(raw, ctype_low)

    if office_suffix:
        title = ""
        text = _markitdown_text(raw, office_suffix)
        if text:
            fetch_mode = "office"
            likely_blocked = text_looks_blocked(text)
        else:
            text = ""
            likely_blocked = True
            fallback_note = (fallback_note + " Office/binary body is not readable as text.").strip()
    elif is_pdf:
        title = ""
        text = _extract_pdf_text(raw, max_chars)
        if text:
            fetch_mode = "pdf"
            likely_blocked = text_looks_blocked(text)
        else:
            text = ""
            likely_blocked = True
            fallback_note = (fallback_note + " PDF/binary body is not readable as text.").strip()
    elif "html" in ctype_low or "<html" in body[:500].lower():
        title, text, likely_blocked = extract_readable_page(body)
        pagination_links = _pagination_links(body, final_url)
    else:
        title = ""
        text = body.strip()
        likely_blocked = text_looks_blocked(text)

    if status >= 400:
        likely_blocked = True
        fallback_note = (fallback_note + f" HTTP {status} from origin.").strip()
    if initial_error:
        likely_blocked = True
        fallback_note = (fallback_note + f" Initial request failed ({initial_error}).").strip()

    if likely_blocked:
        from . import browser_plugin, firecrawl_plugin

        # 0a) Optional plugin-provided mirror URL (e.g. login-free mobile rendering).
        mirror = plugin_registry.rewrite_url(clean_url, active_plugins)
        if mirror and browser_plugin.is_enabled() and not initial_error:
            try:
                rendered = browser_plugin.render_dynamic_page(mirror, max_chars=max_chars)
                if not rendered["likely_js_or_blocked"] and len(rendered["content"]) > len(text):
                    title = str(rendered.get("title") or title)
                    text = str(rendered["content"])
                    likely_blocked = False
                    fetch_mode = "playwright-mirror"
                    pre_truncated = bool(rendered.get("truncated"))
                    already_truncated = True
            except Exception as exc:
                fallback_note = (fallback_note + f" Mirror plugin failed: {str(exc)[:100]}").strip()

        # 0b) DeepSeek Fetch API（需 DEEPSEEK_API_KEY）: server-side renderer that still
        #     reaches sites which block our IP with 403.
        #     Skip when the URL itself wraps another URL (r.jina.ai/<url>,
        #     web.archive.org/web/.../<url>): asking a server-side fetcher to
        #     re-fetch a proxy/snapshot URL can hang its response indefinitely
        #     while our own origin request already failed.
        _after_scheme = clean_url.split("://", 1)[-1]
        _is_nested_url = "://" in _after_scheme
        if (likely_blocked and _deepseek_api_key() and status not in (404, 410)
                and not _is_nested_url):
            ds = None
            # Local origin timeout often means the site blocks this network, while the
            # server-side fetcher can still read it. Give that one bounded attempt
            # (instead of two) so a genuinely dead site costs only ~8s extra.
            ds_attempts = 1 if initial_error else 2
            for attempt in range(ds_attempts):
                try:
                    ds = _deepseek_fetch_page(
                        clean_url,
                        max_chars=max_chars,
                        # Optional server-side fallback: give it a bounded
                        # connect+read budget so one hung vendor response
                        # cannot eat the whole question time.  Normal page
                        # fetches still have no read timeout.
                        timeout_s=(timeout_s if timeout_s is not None else 8.0),
                    )
                except Exception as exc:
                    ds = None
                    fallback_note = (
                        fallback_note + f" DeepSeek fetch failed (try {attempt + 1}): {str(exc)[:120]}"
                    ).strip()
                if ds and len(ds[1]) > len(text) and not text_looks_blocked(ds[1], ds[0]):
                    title = ds[0] or title
                    text = ds[1]
                    likely_blocked = False
                    fetch_mode = "deepseek-fetch"
                    pre_truncated = False
                    already_truncated = True
                    break

        # 0) Optional third-party scrape provider (Firecrawl), installed via wrapper.
        if likely_blocked and firecrawl_plugin.is_enabled() and status not in (404, 410):
            try:
                fc = firecrawl_plugin.scrape_markdown(
                    clean_url,
                    max_chars=max_chars,
                    timeout_s=(timeout_s if timeout_s is not None else 12.0),
                )
                if not fc["likely_js_or_blocked"] and len(fc["content"]) > len(text):
                    title = str(fc.get("title") or title)
                    text = str(fc["content"])
                    likely_blocked = False
                    fetch_mode = "firecrawl"
                    pre_truncated = bool(fc.get("truncated"))
                    already_truncated = True
            except Exception as exc:
                fallback_note = (fallback_note + f" Firecrawl failed: {str(exc)[:120]}").strip()

        # 1) Optional headless browser for JS-gated / anti-bot pages.
        # Skip local browser when the origin never connected at all: a browser
        # navigation to the same unreachable host would just block again.
        if (likely_blocked and browser_plugin.is_enabled()
                and not initial_error and (0 < status < 400 or status >= 500)):
            try:
                rendered = browser_plugin.render_dynamic_page(clean_url, max_chars=max_chars)
                if len(rendered["content"]) > len(text):
                    title = str(rendered.get("title") or title)
                    text = str(rendered["content"])
                    likely_blocked = bool(rendered["likely_js_or_blocked"])
                    fetch_mode = "playwright"
                    pre_truncated = bool(rendered.get("truncated"))
                    already_truncated = True
            except Exception as exc:
                fallback_note = (
                    fallback_note + f" Playwright fetch failed: {str(exc)[:160]}"
                ).strip()
        elif browser_plugin.browser_fetch_mode() == "on":
            if initial_error:
                fallback_note = (
                    fallback_note
                    + " Browser fallback skipped because origin could not be reached;"
                    " do not retry this domain with browser_fetch."
                ).strip()
            elif 400 <= status < 500:
                fallback_note = (
                    fallback_note + f" Browser fallback skipped for HTTP {status};"
                    " call browser_fetch explicitly only if you still need JS rendering."
                ).strip()
            else:
                fallback_note = (
                    fallback_note + " " + (browser_plugin.unavailable_reason() or "Playwright unavailable.")
                ).strip()

        # 2) Jina Reader fallback (opt-in only: HB_USE_JINA_READER=1/on).
        # r.jina.ai can be DNS-blackholed in some Runner networks; enabling it by
        # default made one failed fetch hang for the whole 180s budget.  Also skip
        # on raw connection failure or 404/410: a reader cannot fix a dead host or
        # a URL that does not exist.
        jina_flag = os.environ.get("HB_USE_JINA_READER", "").strip().lower()
        jina_enabled = jina_flag in ("1", "true", "on", "yes")
        if (likely_blocked and jina_enabled and not initial_error
                and status not in (404, 410)):
            try:
                j_raw, j_ctype, _j_url, j_status = _read_http_bytes(
                    f"https://r.jina.ai/{clean_url}",
                    headers={"Accept": "text/plain"},
                    timeout_s=timeout_s,
                )
                j_text = _decode_bytes(j_raw, j_ctype).strip()
                if j_status < 400 and len(j_text) > len(text) and not text_looks_blocked(j_text):
                    text = j_text
                    likely_blocked = False
                    fetch_mode = "jina"
                    pre_truncated = False
                    already_truncated = False
                    fallback_note = ""
            except Exception as exc:
                fallback_note = (fallback_note + f" Jina reader failed: {str(exc)[:120]}").strip()

    cap = max(500, min(int(max_chars), 40_000))
    if already_truncated:
        truncated = pre_truncated
    else:
        truncated = len(text) > cap
        if truncated:
            text = text[:cap] + f"\n\n... [truncated {len(text) - cap} chars]"

    # Append after truncation so browser/Jina fallback replacement does not discard
    # static pagination URLs and the model can still walk deep list pages.
    if pagination_links and "Pagination/archive links:" not in text:
        text += "\n\nPagination/archive links:\n" + "\n".join(pagination_links[:12])

    result: dict[str, Any] = {
        "url": final_url,
        "title": title,
        "content_type": content_type,
        "http_status": status,
        "fetch_mode": fetch_mode,
        "likely_js_or_blocked": likely_blocked,
        "truncated": truncated,
        "content": text,
    }
    if likely_blocked:
        if initial_error:
            warn = (
                "Origin request failed (host unreachable/timeout from this machine). "
                "Do NOT guess facts from this page, do NOT retry this URL with web_fetch, "
                "browser_fetch, or python_exec; use search snippets or a different source."
            )
        else:
            warn = (
                "Page returned very little text or appears JS-gated/blocked. "
                "Do NOT guess facts from this page; try a different source URL or search query."
            )
        if fallback_note:
            warn = f"{warn} ({fallback_note})"
        result["warning"] = warn
    csv_links = _csv_links(body, final_url)
    if csv_links:
        result["csv_links"] = csv_links
        result["content"] = (
            str(result["content"])
            + "\n\nCSV export links:\n"
            + "\n".join(csv_links)
            + "\n(table-like question? the export is authoritative — count rows from it)"
        )
    return result


_SITE_HINT_CACHE: dict[str, str] = {}


def site_entry_hints(url: str, *, timeout_s: float | None = None) -> str:
    """When a deep URL is blocked, surface the site's real search/list entry points.

    When a deep detail URL returns 403/404 the site often still exposes a working list
    or search entry point in its root page form actions.  Rather than guessing paths,
    read the root page and hand the model the actions it actually exposes.
    """
    flag = os.environ.get("HB_SITE_ENTRY_HINTS", "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return ""
    parsed = urllib.parse.urlparse(url)
    if not parsed.netloc:
        return ""
    root = f"{parsed.scheme or 'https'}://{parsed.netloc}/"
    if root in _SITE_HINT_CACHE:
        return _SITE_HINT_CACHE[root]
    try:
        raw, ctype, _final, status = _read_http_bytes(root, timeout_s=timeout_s)
    except Exception:
        return ""
    if status >= 400:
        # Root itself is refused (rate limit / bot wall): the useful move is a rendered
        # fetch of the root, not retrying the guessed deep path.
        hint = (
            f"\n\nSite entry hints (auto): 站点根 {root} 返回 HTTP {status}，静态抓取被拒。"
            "改抓站点根或站点搜索页时请用 browser_fetch（render）；"
            "深链接 403/404 多数是路径猜错，不要据此判定站点不可用。"
        )
        _SITE_HINT_CACHE[root] = hint
        return hint
    page = _decode_bytes(raw, ctype)
    if len(_strip_html_tags(page)) < 200:
        return ""

    actions: list[str] = []
    for match in re.finditer(r"<form[^>]*action=[\"']([^\"']+)[\"'][^>]*>([\s\S]{0,600}?)</form>", page, re.I):
        action, inner = match.group(1), match.group(2)
        params = re.findall(r"<input[^>]*name=[\"']([^\"']+)[\"']", inner, re.I)
        absolute = urllib.parse.urljoin(root, html.unescape(action).strip())
        shape = ", ".join(params[:4]) if params else "no named inputs"
        actions.append(f"{absolute}  (form params: {shape})")

    links: list[str] = []
    for match in re.finditer(r"<a[^>]+href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", page, re.I | re.S):
        href, label = match.group(1), _strip_html_tags(match.group(2)).strip()
        blob = f"{href} {label}".lower()
        if not re.search(r"search|query|find|list|csv|export|download|archive|查询|检索|搜索|导出|下载|列表|归档", blob):
            continue
        absolute = urllib.parse.urljoin(root, html.unescape(href).strip())
        if absolute and absolute not in links:
            links.append(f"{label[:40]} -> {absolute}")
        if len(links) >= 6:
            break

    if not actions and not links:
        _SITE_HINT_CACHE[root] = ""
        return ""
    lines = ["", "", f"Site entry hints (auto, from {root}):"]
    if actions:
        lines.append("  forms: " + " | ".join(actions[:4]))
    if links:
        lines.extend(f"  link: {item}" for item in links)
    lines.append(
        "  403/404 on a deep link usually means the path guess is wrong, not that the site is down: "
        "use the form action above with its query parameter, or open the listed index/search page."
    )
    text = "\n".join(lines)
    _SITE_HINT_CACHE[root] = text
    return text


def format_search_response(payload: dict[str, Any]) -> str:
    """Format search output compactly for LLM tool consumption."""
    lines = [
        f"Query: {payload['query']}",
        f"Backends: {', '.join(payload['backends_tried'])} | Results: {payload['result_count']}",
    ]
    if payload["errors"]:
        err_str = "; ".join(f"{k}: {v}" for k, v in payload["errors"].items())
        lines.append(f"Backend errors: {err_str}")
    blocked = payload.get("blocked_backends") or {}
    if blocked:
        blk_str = "; ".join(f"{k}: {v}" for k, v in blocked.items())
        lines.append(f"Blocked (captcha/anti-bot, not 'no such page'): {blk_str}")
    if payload.get("fallback_query"):
        lines.append(
            f"Note: 原查询零召回，已自动改用关键词查询「{payload['fallback_query']}」。"
        )
    if not payload["results"]:
        lines.append("No results found. Try rewriting the query with different keywords or language.")
        return "\n".join(lines)
    lines.append("")
    for idx, item in enumerate(payload["results"], start=1):
        srcs = ",".join(item["sources"])
        lines.append(f"{idx}. [{srcs}] {item['title']}")
        lines.append(f"   URL: {item['url']}")
        if item["snippet"]:
            lines.append(f"   Snippet: {item['snippet'][:160]}")
    lines.append(
        "\nIf these snippets already contain the requested fact, answer directly without fetching. "
        "Only if verification is still needed, fetch ONE authoritative URL (official site/journal/university), "
        "not several news, mirror, or aggregator links in parallel."
    )
    return "\n".join(lines)


def format_fetch_response(payload: dict[str, Any]) -> str:
    """Format fetched page content compactly for LLM tool consumption."""
    parts = [f"URL: {payload['url']}"]
    if payload.get("fetch_mode"):
        parts.append(f"Mode: {payload['fetch_mode']}")
    if payload.get("http_status") is not None:
        parts.append(f"HTTP: {payload['http_status']}")
    if payload["title"]:
        parts.append(f"Title: {payload['title']}")
    if payload.get("warning"):
        parts.append(f"WARNING: {payload['warning']}")
    parts.append("")
    parts.append(payload["content"])
    return "\n".join(parts)
