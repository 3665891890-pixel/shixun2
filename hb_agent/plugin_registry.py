"""Lazy plugin registry used by generic web tools, skills and the governor.

Design goals (course summary):
- core web_fetch / web_search / system prompt contain no per-site branches;
- site parsers live in ``hb_agent.plugins.*`` and are imported only when needed;
- a skill can explicitly activate a plugin via frontmatter ``plugin: zhihu``;
- hooks degrade gracefully: if a plugin is missing/fails, generic fetch/search runs.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, Iterable

from .plugins.manifest import PLUGINS

_LOADED: dict[str, ModuleType] = {}
_GLOBAL_ACTIVE: set[str] = set()


def _norm_names(names: Iterable[str] | None) -> set[str]:
    return {str(n).strip().lower() for n in (names or ()) if str(n).strip()}


def known_names() -> tuple[str, ...]:
    return tuple(PLUGINS)


def activate_global(names: Iterable[str] | None) -> None:
    _GLOBAL_ACTIVE.update(n for n in _norm_names(names) if n in PLUGINS)


def reset_global() -> None:
    _GLOBAL_ACTIVE.clear()


def active_names(ctx: Any = None) -> set[str]:
    names = set(_GLOBAL_ACTIVE)
    if ctx is not None:
        names.update(_norm_names(getattr(ctx, "active_plugins", None)))
    return names


def activate_context(ctx: Any, names: Iterable[str] | None) -> None:
    """Record skill-declared plugins on a ToolContext for this run."""
    if ctx is None:
        return
    current = getattr(ctx, "active_plugins", None)
    if not isinstance(current, set):
        current = set(current or ())
        try:
            setattr(ctx, "active_plugins", current)
        except Exception:
            return
    current.update(n for n in _norm_names(names) if n in PLUGINS)


def _load(name: str) -> ModuleType:
    key = str(name).strip().lower()
    spec = PLUGINS.get(key)
    if not spec:
        raise KeyError(f"Unknown plugin: {name}")
    mod = _LOADED.get(key)
    if mod is None:
        mod = importlib.import_module(f".plugins.{spec['module']}", package="hb_agent")
        _LOADED[key] = mod
    return mod


def loaded_names() -> tuple[str, ...]:
    return tuple(_LOADED)


def reset_loaded() -> None:
    _LOADED.clear()


def _url_names(url: str, active: Iterable[str] | None = None) -> list[str]:
    low = (url or "").lower()
    chosen: list[str] = []
    for name, spec in PLUGINS.items():
        patterns = spec.get("url_patterns") or ()
        if any(str(p).lower() in low for p in patterns):
            chosen.append(name)
    for name in _norm_names(active):
        if name in PLUGINS and name not in chosen:
            chosen.append(name)
    return chosen


def fetch_payload(
    url: str,
    *,
    max_chars: int,
    timeout_s: float,
    active: Iterable[str] | None = None,
) -> dict[str, Any] | None:
    """Try lazily matched plugins' structured fetch hooks before generic HTTP."""
    for name in _url_names(url, active):
        try:
            fn = getattr(_load(name), "fetch_payload", None)
            if not callable(fn):
                continue
            payload = fn(url, max_chars=max_chars, timeout_s=timeout_s)
            if payload:
                return payload
        except Exception:
            continue
    return None


def rewrite_url(url: str, active: Iterable[str] | None = None) -> str | None:
    for name in _url_names(url, active):
        try:
            fn = getattr(_load(name), "rewrite_url", None)
            if callable(fn):
                new_url = fn(url)
                if new_url:
                    return str(new_url)
        except Exception:
            continue
    return None


def prefers_browser(url: str, active: Iterable[str] | None = None) -> bool:
    for name in _url_names(url, active):
        try:
            fn = getattr(_load(name), "prefers_browser", None)
            if callable(fn) and fn(url):
                return True
        except Exception:
            continue
    return False


def ranking_suffixes(question: str) -> tuple[str, ...]:
    """Return site-flavoured search suffixes from the first matching plugin."""
    q = (question or "").lower()
    for name, spec in PLUGINS.items():
        keywords = spec.get("keywords") or ()
        if not any(str(k).lower() in q for k in keywords):
            continue
        try:
            fn = getattr(_load(name), "ranking_suffixes", None)
            if callable(fn):
                suffixes = fn(question)
                if suffixes:
                    return tuple(str(s) for s in suffixes)
        except Exception:
            continue
    return ()


def known_search_backend_names() -> set[str]:
    out: set[str] = set()
    for name, spec in PLUGINS.items():
        if spec.get("search"):
            out.add(name)
    return out


def search_backends(
    query: str,
    active: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Return lazily loaded site search backends relevant to this query/activation."""
    q = (query or "").lower()
    active_set = _norm_names(active)
    backends: dict[str, Any] = {}
    for name, spec in PLUGINS.items():
        if not spec.get("search"):
            continue
        triggers = spec.get("search_keywords") or spec.get("keywords") or ()
        matched = name in active_set or any(str(k).lower() in q for k in triggers)
        if not matched:
            continue
        try:
            fn = getattr(_load(name), "search", None)
            if callable(fn):
                backends[name] = fn
        except Exception:
            continue
    return backends

def site_label(url: str) -> str:
    """Human-readable platform label for blocked-URL reminder wording."""
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").lower()
    for spec in PLUGINS.values():
        label = str(spec.get("label") or "")
        if not label:
            continue
        for domain in spec.get("domains") or ():
            d = str(domain).lower()
            if host == d or host.endswith("." + d):
                return label
    return ""


def mentioned_labels(text: str) -> list[str]:
    """Platform labels named in the question (e.g. 知乎/微博), used to prefer matching
    candidate URLs when an automatic search->fetch override picks a page to read."""
    low = (text or "").lower()
    labels: list[str] = []
    for spec in PLUGINS.values():
        label = str(spec.get("label") or "")
        if not label or label in labels:
            continue
        keywords = spec.get("keywords") or ()
        if any(str(k).lower() in low for k in keywords):
            labels.append(label)
    return labels
