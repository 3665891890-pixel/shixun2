"""Scholarly metadata lookup (Crossref / OpenAlex) for author-paper tasks.

Why this exists: the v23-v34 traces showed an agent that had already extracted the
English first author (`Jiangang Ding`) and the DOI from a search snippet, then burned
its budget on pinyin dictionaries trying to infer the Chinese name, and finally
abstained.  Bibliographic APIs answer that class of question in one call: full author
list, title, venue, year, and DOI — and the DOI gives a citable page to fetch.

Both endpoints are free and keyless; they are queried directly (no search engine in
the loop), so a rate-limited search backend cannot take this capability down.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

TOOL_NAME = "scholar_lookup"
DEFAULT_ROWS = 5
MAX_ROWS = 10
TIMEOUT_S: float | None = None
MAX_TEXT_CHARS = 4500

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36 hb-agent/1.0 "
    "(mailto:hb-agent@example.com)"
)

TOOL_SCHEMA = {
    "name": TOOL_NAME,
    "description": (
        "查论文题录（Crossref/OpenAlex，免密）。给标题/作者/DOI/关键词，返回作者全名、题名、"
        "期刊、年份、DOI、被引数与原文链接。用于“某校某方向论文的第一作者/通讯作者是谁”"
        "“某篇论文的标题/期刊/年份”这类问题：先查题录，再用 DOI 打开原文页核实。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "标题关键词、作者名或自由文本"},
            "doi": {"type": "string", "description": "已知 DOI（如 10.1016/j.eswa.2023.119560），优先于 query"},
            "rows": {
                "type": "integer",
                "description": f"返回条数，默认 {DEFAULT_ROWS}，上限 {MAX_ROWS}",
                "default": DEFAULT_ROWS,
            },
            "affiliation": {
                "type": "string",
                "description": "可选，机构关键词（如 华南理工/South China University），用于过滤同名作者",
            },
        },
        "required": [],
    },
}


def _http_json(url: str, timeout_s: float | None = TIMEOUT_S) -> dict[str, Any]:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def _author_line(author: dict[str, Any]) -> str:
    name = " ".join(
        part for part in (author.get("given"), author.get("family")) if part
    ).strip()
    if not name:
        name = str(author.get("name") or "").strip()
    affiliations = author.get("affiliation") or []
    places: list[str] = []
    for item in affiliations:
        if isinstance(item, dict):
            label = str(item.get("name") or "").strip()
        else:
            label = str(item).strip()
        if label and label not in places:
            places.append(label)
    return f"{name}（{'；'.join(places[:2])}）" if places else name


def _format_crossref_item(item: dict[str, Any], index: int) -> list[str]:
    title = (item.get("title") or [""])[0]
    authors = item.get("author") or []
    year = (item.get("issued", {}).get("date-parts") or [[None]])[0][0]
    venue = (item.get("container-title") or [""])[0]
    doi = str(item.get("DOI") or "")
    cited = item.get("is-referenced-by-count")
    lines = [f"[{index}] {title}"]
    meta = [part for part in (str(year) if year else "", venue, doi) if part]
    lines.append("    " + " | ".join(meta))
    if authors:
        lines.append("    作者：" + "；".join(_author_line(a) for a in authors[:8]))
    if cited is not None:
        lines.append(f"    被引：{cited}")
    if doi:
        lines.append(f"    链接：https://doi.org/{doi}")
    return lines


def _crossref(query: str | None, doi: str | None, rows: int) -> list[str]:
    if doi:
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi.strip())
        try:
            payload = _http_json(url)
        except urllib.error.HTTPError as exc:
            return [f"Crossref DOI 查询失败：HTTP {exc.code}"]
        except Exception as exc:  # noqa: BLE001
            return [f"Crossref DOI 查询失败：{type(exc).__name__}: {exc}"]
        message = payload.get("message") or {}
        return ["Crossref（按 DOI）"] + _format_crossref_item(message, 1)

    params = urllib.parse.urlencode({"query.bibliographic": query or "", "rows": rows})
    try:
        payload = _http_json(f"https://api.crossref.org/works?{params}")
    except Exception as exc:  # noqa: BLE001
        return [f"Crossref 查询失败：{type(exc).__name__}: {exc}"]
    items = (payload.get("message") or {}).get("items") or []
    if not items:
        return ["Crossref：无结果"]
    lines = ["Crossref（按题名/作者）"]
    for idx, item in enumerate(items[:rows], 1):
        lines.extend(_format_crossref_item(item, idx))
    return lines


def _openalex(query: str | None, doi: str | None, rows: int) -> list[str]:
    if doi:
        url = "https://api.openalex.org/works/https://doi.org/" + urllib.parse.quote(doi.strip())
        try:
            work = _http_json(url)
        except Exception as exc:  # noqa: BLE001
            return [f"OpenAlex DOI 查询失败：{type(exc).__name__}: {exc}"]
        works: list[dict[str, Any]] = [work]
    else:
        params = urllib.parse.urlencode({"search": query or "", "per-page": rows})
        try:
            payload = _http_json(f"https://api.openalex.org/works?{params}")
        except Exception as exc:  # noqa: BLE001
            return [f"OpenAlex 查询失败：{type(exc).__name__}: {exc}"]
        works = payload.get("results") or []
    if not works:
        return ["OpenAlex：无结果"]

    lines = ["OpenAlex"]
    for idx, work in enumerate(works[:rows], 1):
        title = str(work.get("display_name") or work.get("title") or "")
        year = work.get("publication_year")
        venue = ((work.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
        doi = str(work.get("doi") or "").replace("https://doi.org/", "")
        cited = work.get("cited_by_count")
        lines.append(f"[{idx}] {title}")
        lines.append("    " + " | ".join(str(p) for p in (year, venue, doi) if p))
        names = []
        for authorship in (work.get("authorships") or [])[:8]:
            author = authorship.get("author") or {}
            label = str(author.get("display_name") or "").strip()
            places = [
                str(inst.get("display_name"))
                for inst in (authorship.get("institutions") or [])
                if inst.get("display_name")
            ]
            if label:
                names.append(f"{label}（{'；'.join(places[:1])}）" if places else label)
        if names:
            lines.append("    作者：" + "；".join(names))
        if cited is not None:
            lines.append(f"    被引：{cited}")
        if doi:
            lines.append(f"    链接：https://doi.org/{doi}")
    return lines


def lookup(
    query: str = "",
    doi: str = "",
    rows: int = DEFAULT_ROWS,
    affiliation: str = "",
) -> str:
    """Query Crossref and OpenAlex, then render a compact, citable result block."""
    query = (query or "").strip()
    doi = (doi or "").strip()
    if not query and not doi:
        return "ERROR: 需要 query 或 doi 之一"
    rows = max(1, min(int(rows or DEFAULT_ROWS), MAX_ROWS))

    blocks: list[str] = []
    if affiliation:
        blocks.append(f"机构过滤提示：{affiliation}（题录接口不保证返回机构，请按作者名交叉核对）")
    blocks.extend(_crossref(query or None, doi or None, rows))
    blocks.extend(_openalex(query or None, doi or None, rows))

    text = "\n".join(blocks)
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n... [truncated]"
    return (
        text
        + "\n\n提示：题录给出的是英文姓名；若题目要求中文姓名，请用 DOI 打开原文页/作者主页/学校新闻页核对，"
        "不要凭拼音猜测。"
    )


def handle_tool(args: dict[str, Any]) -> str:
    return lookup(
        query=str(args.get("query", "")),
        doi=str(args.get("doi", "")),
        rows=int(args.get("rows", DEFAULT_ROWS) or DEFAULT_ROWS),
        affiliation=str(args.get("affiliation", "")),
    )
