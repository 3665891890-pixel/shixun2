"""Configuration and proxy/CA environment helpers for the Harness Bench agent."""

from __future__ import annotations

import os
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


CA_ENV_VARS = (
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
)

# Search/fetch provider keys that may be stored in the Windows user environment but
# missing from an already-open shell (PowerShell snapshots its environment at launch).
SAVED_API_ENV_KEYS = (
    "DEEPSEEK_API_KEY",
    "FIRECRAWL_API_KEY",
    "TAVILY_API_KEY",
    "BOCHA_API_KEY",
    "SERPER_API_KEY",
    "BRAVE_API_KEY",
    "HB_SEARCH_API_URL",
    "HB_SEARCH_API_KEY",
)


def hydrate_saved_api_env(env: dict[str, str] | None = None) -> list[str]:
    """Fill missing API keys from the Windows user environment (HKCU\\Environment).

    Existing process values always win. Returns the list of keys that were filled.
    No-op on non-Windows or when the registry is unavailable.
    """
    target = os.environ if env is None else env
    if os.name != "nt":
        return []
    try:
        import winreg
    except Exception:
        return []
    filled: list[str] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            for name in SAVED_API_ENV_KEYS:
                if str(target.get(name, "")).strip():
                    continue
                try:
                    value, _typ = winreg.QueryValueEx(key, name)
                except OSError:
                    continue
                text = str(value or "").strip()
                if text:
                    target[name] = text
                    filled.append(name)
    except OSError:
        return filled
    return filled


def detect_ca_bundle(env: Mapping[str, str] | None = None) -> str | None:
    """Return the first existing CA certificate bundle path from standard env vars."""
    source = os.environ if env is None else env
    for key in CA_ENV_VARS:
        value = source.get(key, "").strip()
        if value and Path(value).is_file():
            return value
    return None


def build_ssl_context(env: Mapping[str, str] | None = None) -> ssl.SSLContext:
    """Build an SSL context honoring temporary CA certs injected by Harness Bench Runner."""
    ca_file = detect_ca_bundle(env)
    if ca_file:
        return ssl.create_default_context(cafile=ca_file)
    return ssl.create_default_context()


def build_proxy_env_subset(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return proxy and CA env vars to preserve for child processes."""
    source = os.environ if env is None else env
    keys = (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        *CA_ENV_VARS,
    )
    return {k: source[k] for k in keys if k in source and source[k]}


@dataclass(frozen=True)
class AgentConfig:
    """Runtime settings for one Harness Bench question."""

    base_url: str
    api_key: str
    prompt: str
    cwd: Path
    model: str = "deepseek-chat"
    max_turns: int = 6
    # Single HTTP request timeout (anti-hang) is disabled by default: no agent timer.
    # Set HB_REQUEST_TIMEOUT_S explicitly only if you want a socket timeout.
    request_timeout_s: float | None = None
    max_retries: int = 2
    debug: bool = False
    backend: str = "builtin"  # "builtin" (fast/low-token) | "dsh" | "auto"
    trace_dir: Path | None = None

    @classmethod
    def from_cli(
        cls,
        *,
        base_url: str,
        api_key: str,
        prompt: str,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> "AgentConfig":
        source = os.environ if env is None else env
        work_dir = (cwd or Path.cwd()).resolve()
        raw_trace_dir = source.get("HB_TRACE_DIR", "").strip()
        trace_dir = Path(raw_trace_dir).resolve() if raw_trace_dir else work_dir / ".hb_traces"
        return cls(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            prompt=prompt,
            cwd=work_dir,
            model=source.get("DSH_MODEL", "").strip() or "deepseek-chat",
            max_turns=int(source.get("HB_MAX_TURNS", "6")),
            request_timeout_s=(
                float(source["HB_REQUEST_TIMEOUT_S"])
                if source.get("HB_REQUEST_TIMEOUT_S", "").strip()
                else None
            ),
            max_retries=int(source.get("HB_MAX_RETRIES", "2")),
            debug=source.get("HB_DEBUG", "").strip() in ("1", "true", "yes"),
            backend=source.get("HB_BACKEND", "builtin").strip().lower() or "builtin",
            trace_dir=trace_dir,
        )
