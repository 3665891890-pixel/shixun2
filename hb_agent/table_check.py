"""Deterministic Markdown table completeness checker exposed as `table_check`."""

from __future__ import annotations

import re
from typing import Any

TOOL_NAME = "table_check"

TOOL_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "校验答案中的 Markdown 表格/长清单是否完整：表格数量、数据行数、列数是否一致、"
        "首列是否重复、空单元格/占位符数量、必需关键词是否出现。"
        "长表格/榜单/名单交付前调用；FAIL 时先补齐缺失行/列再提交。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "包含 Markdown 表格的答案草稿或表格文本。",
            },
            "expected_rows": {
                "type": "integer",
                "description": "期望的数据行数（不含表头和分隔行）。",
            },
            "expected_columns": {
                "type": "integer",
                "description": "期望的列数。",
            },
            "expected_terms": {
                "type": "array",
                "items": {"type": "string"},
                "description": "最终文本中必须出现的词/名称（按不区分大小写检查）。",
            },
            "allow_na": {
                "type": "boolean",
                "description": "是否允许 NA/N/A/-/未知 等占位符，默认 true。",
                "default": True,
            },
            "min_unique_first_col": {
                "type": "integer",
                "description": "首列（如学校/景区/公司名）最少去重行数，默认按 expected_rows 推断。",
            },
        },
        "required": ["text"],
    },
}

_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_PLACEHOLDERS = {"na", "n/a", "n.a.", "-", "—", "--", "unknown", "暂无", "未知", "不详", "待补"}


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    # Keep escaped pipes as part of a cell.
    s = s.replace("\\|", "\x00")
    return [c.replace("\x00", "|").strip() for c in s.split("|")]


def _is_separator_row(line: str) -> bool:
    if "|" not in line and "-" not in line:
        return False
    cells = _split_row(line)
    non_empty = [c for c in cells if c != ""]
    return bool(non_empty) and all(_SEP_CELL_RE.match(c.replace(" ", "")) for c in non_empty)


def parse_markdown_tables(text: str) -> list[dict[str, Any]]:
    """Return all Markdown tables: {header, rows, start_line}."""
    lines = str(text or "").splitlines()
    tables: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "|" not in line:
            i += 1
            continue
        # A table starts with a header row followed by a separator row.
        if i + 1 >= len(lines) or not _is_separator_row(lines[i + 1]):
            i += 1
            continue
        header = _split_row(line)
        rows: list[list[str]] = []
        j = i + 2
        while j < len(lines):
            nxt = lines[j]
            if "|" not in nxt or not nxt.strip():
                break
            if _is_separator_row(nxt):
                break
            rows.append(_split_row(nxt))
            j += 1
        tables.append({"header": header, "rows": rows, "start_line": i + 1})
        i = j
    return tables


def _is_placeholder(cell: str) -> bool:
    c = cell.strip().lower()
    return c in _PLACEHOLDERS or c == ""


def check_table_text(args: dict[str, Any]) -> dict[str, Any]:
    text = str(args.get("text") or "")
    expected_rows = args.get("expected_rows")
    expected_columns = args.get("expected_columns")
    expected_terms = [str(t) for t in (args.get("expected_terms") or []) if str(t).strip()]
    allow_na = bool(args.get("allow_na", True))
    min_unique = args.get("min_unique_first_col")

    tables = parse_markdown_tables(text)
    result: dict[str, Any] = {
        "verdict": "PASS",
        "table_count": len(tables),
        "issues": [],
        "warnings": [],
    }
    if not tables:
        result["verdict"] = "FAIL"
        result["issues"].append("no_markdown_table: 未检测到标准 Markdown 表格（表头 + |---| 分隔行）")
        return result

    # Pick the largest table; long-answer tasks usually have one main table.
    main = max(tables, key=lambda t: len(t["rows"]))
    if len(tables) > 1:
        result["warnings"].append(f"检测到 {len(tables)} 个表格，按最大表格校验")
        other_rows = sum(len(t["rows"]) for t in tables if t is not main)
        if expected_rows and int(expected_rows) > len(main["rows"]) and len(main["rows"]) + other_rows >= int(expected_rows):
            result["warnings"].append(
                "最大表格行数不足但多个表格相加接近 expected_rows；确认是否应合并为单表"
            )

    rows = main["rows"]
    header = main["header"]
    row_count = len(rows)
    header_cols = len(header)
    cols_per_row = [len(r) for r in rows]
    col_counts = sorted(set(cols_per_row)) or [header_cols]
    expected_cols_int: int | None = None
    if expected_columns is not None:
        try:
            expected_cols_int = int(expected_columns)
        except (TypeError, ValueError):
            expected_cols_int = None

    result.update(
        {
            "rows": row_count,
            "columns": col_counts[0] if len(col_counts) == 1 else col_counts,
            "header_columns": header_cols,
            "expected_rows": int(expected_rows) if expected_rows is not None else None,
            "expected_columns": expected_cols_int,
        }
    )

    issues: list[str] = result["issues"]
    if expected_rows is not None:
        try:
            exp_rows = int(expected_rows)
            if row_count != exp_rows:
                delta = exp_rows - row_count
                word = f"缺 {delta} 行" if delta > 0 else f"多 {-delta} 行"
                issues.append(f"row_count_mismatch: rows={row_count} expected={exp_rows}（{word}）")
        except (TypeError, ValueError):
            pass

    if expected_cols_int is not None:
        if expected_cols_int != header_cols:
            issues.append(
                f"header_column_mismatch: header_columns={header_cols} expected={expected_cols_int}"
            )
        bad_cols = [(i + 1, n) for i, n in enumerate(cols_per_row) if n != expected_cols_int]
        if bad_cols:
            sample = ", ".join(f"第{i}行={n}列" for i, n in bad_cols[:8])
            issues.append(
                f"row_column_mismatch: {len(bad_cols)} 行不是 {expected_cols_int} 列（{sample}）"
            )
    elif len(col_counts) > 1 or (rows and header_cols not in col_counts):
        issues.append(f"inconsistent_columns: header={header_cols}, rows={col_counts}")

    # Empty cells and placeholders.
    empty_cells = 0
    placeholder_cells = 0
    first_col_placeholders = 0
    placeholder_rows = 0
    total_cells = 0
    for idx, r in enumerate(rows):
        row_placeholder_count = 0
        for col_idx, c in enumerate(r):
            total_cells += 1
            if not str(c).strip():
                empty_cells += 1
                row_placeholder_count += 1
                if col_idx == 0:
                    first_col_placeholders += 1
            elif _is_placeholder(c):
                placeholder_cells += 1
                row_placeholder_count += 1
                if col_idx == 0:
                    first_col_placeholders += 1
        if r and (_is_placeholder(str(r[0])) or (len(r) > 1 and row_placeholder_count == len(r))):
            placeholder_rows += 1
    unique_first_col_early = len({
        re.sub(r"\s+", " ", str(r[0]).strip()).lower()
        for r in rows
        if r and str(r[0]).strip() and not _is_placeholder(str(r[0]))
    })
    result["empty_cells"] = empty_cells
    result["placeholder_cells"] = placeholder_cells
    result["placeholder_rows"] = placeholder_rows
    result["first_col_placeholders"] = first_col_placeholders
    if empty_cells:
        issues.append(f"empty_cells: {empty_cells} 个空单元格")
    if placeholder_cells and not allow_na:
        issues.append(f"placeholders_not_allowed: {placeholder_cells} 个占位符")
    if first_col_placeholders:
        issues.append(
            f"placeholder_first_col: {first_col_placeholders} 行首列为空/占位符，疑似缺失条目"
        )
    if placeholder_rows and row_count:
        ratio = placeholder_rows / row_count
        if ratio >= 0.5 or (expected_rows is not None and placeholder_rows > 0 and
                            unique_first_col_early < row_count):
            issues.append(
                f"placeholder_rows_too_many: {placeholder_rows}/{row_count} 行大面积占位"
            )
    if expected_rows is not None and row_count and not first_col_placeholders:
        try:
            exp_r = int(expected_rows)
            # For a long list/table, distinct first-column entities should cover the
            # requested rows; allow a small margin for legitimately repeated labels.
            if unique_first_col_early < int(exp_r * 0.8):
                issues.append(
                    f"unique_first_col_too_few: unique={unique_first_col_early} "
                    f"expected~{exp_r}（首列条目大量重复/缺失）"
                )
        except (TypeError, ValueError):
            pass

    # First-column uniqueness.
    first_col = [str(r[0]).strip() for r in rows if r]
    normalized = [re.sub(r"\s+", " ", c).lower() for c in first_col]
    non_empty_keys = [c for c in normalized if c and not _is_placeholder(c)]
    unique_count = len(set(non_empty_keys))
    duplicates: dict[str, int] = {}
    for c in non_empty_keys:
        duplicates[c] = duplicates.get(c, 0) + 1
    dup_list = [k for k, v in duplicates.items() if v > 1]
    result["unique_first_col"] = unique_count
    if dup_list:
        issues.append(f"duplicate_first_col: {len(dup_list)} 个重复（如 {', '.join(dup_list[:5])}）")
    if min_unique is not None:
        try:
            mu = int(min_unique)
            if unique_count < mu:
                issues.append(f"unique_first_col_too_few: unique={unique_count} expected>={mu}")
        except (TypeError, ValueError):
            pass

    # Required terms anywhere in the answer text.
    low = text.lower()
    missing_terms = [t for t in expected_terms if t.lower() not in low]
    result["expected_terms_checked"] = len(expected_terms)
    result["missing_terms"] = missing_terms
    if missing_terms:
        issues.append("missing_terms: " + ", ".join(missing_terms))

    if issues:
        result["verdict"] = "FAIL"
    return result


def format_result(result: dict[str, Any]) -> str:
    lines = [
        f"[table_check] {result.get('verdict', 'FAIL')}",
        (
            f"tables={result.get('table_count', 0)} "
            f"rows={result.get('rows', 0)} "
            f"columns={result.get('columns', 0)} "
            f"unique_first_col={result.get('unique_first_col', 0)}"
        ),
    ]
    exp_rows = result.get("expected_rows")
    exp_cols = result.get("expected_columns")
    if exp_rows is not None or exp_cols is not None:
        lines.append(f"expected: rows={exp_rows} columns={exp_cols}")
    for issue in result.get("issues", [])[:16]:
        lines.append(f"- FAIL: {issue}")
    for warn in result.get("warnings", [])[:6]:
        lines.append(f"- WARN: {warn}")
    if result.get("verdict") == "PASS":
        lines.append("结论：表格结构满足当前校验项；仍需确认内容来自证据、不是编造。")
    else:
        lines.append(
            "结论：未通过。不要提交残表；先补齐缺失行/列/词条（优先按缺失名次区间换源或换镜像），"
            "再重新调用 table_check。"
        )
    return "\n".join(lines)


def handle_tool(args: dict[str, Any]) -> str:
    try:
        return format_result(check_table_text(args or {}))
    except Exception as exc:  # pragma: no cover - defensive tool boundary
        return f"[table_check] FAIL\n- checker_error: {type(exc).__name__}: {exc}"