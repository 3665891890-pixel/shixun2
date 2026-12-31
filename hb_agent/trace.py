"""Sanitized JSONL trace writer matching Harness Bench trace requirements.

Harness Bench strictly validates each JSONL record: field names are
case-sensitive, missing/extra/duplicate fields or wrong types are rejected.
Allowed record shapes:

- ``role`` in ``system | user | assistant``: ``seq, turn, time, role, content``
- ``role == "context"``: same plus optional string ``source``
- ``role == "tool"``: ``seq, turn, time, role, name, arguments (object), result``
  plus optional integer ``end_time`` (Unix milliseconds)

``seq`` starts at 0 and increases by 1; ``turn`` starts at 1 (system prompt
before the first turn uses 0); ``time`` is Unix milliseconds.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any


_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"',;]+", re.IGNORECASE)
_IMAGE_LINK_RE = re.compile(r"!\[(附件\s*\d+|[^\]]*)\]\([^)]+\)")
_FILE_LINK_RE = re.compile(r"(?<!!)\[(附件\s*\d+|[^\]]*)\]\([^)]+\)")

VALID_ROLES = frozenset({"system", "user", "context", "assistant", "tool"})
CONTENT_ROLES = frozenset({"system", "user", "assistant"})


def scrub_secrets(value: Any, secret: str) -> Any:
    """Recursively remove the temporary credential and Bearer headers from trace data."""
    if isinstance(value, str):
        out = value
        if secret:
            out = out.replace(secret, "[REDACTED]")
        out = _BEARER_RE.sub(r"\1[REDACTED]", out)
        return out
    if isinstance(value, list):
        return [scrub_secrets(item, secret) for item in value]
    if isinstance(value, dict):
        return {str(k): scrub_secrets(v, secret) for k, v in value.items()}
    return value


def redact_prompt_for_trace(prompt: str) -> str:
    """Keep attachment labels/numbers while omitting signed URLs in traces."""
    text = _IMAGE_LINK_RE.sub(lambda m: f"![{m.group(1)}]", prompt)
    text = _FILE_LINK_RE.sub(lambda m: f"[{m.group(1)}]", text)
    return text


def parse_arguments_object(raw: Any) -> dict[str, Any]:
    """Return tool arguments as a JSON object required by the trace schema."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {"raw": raw}
        if isinstance(parsed, dict):
            return parsed
        return {"raw": raw}
    if raw is None:
        return {}
    return {"raw": raw}


def now_ms() -> int:
    """Return current Unix timestamp in milliseconds."""
    return int(time.time() * 1000)


class TraceWriter:
    """Append-only UTF-8 JSONL writer with monotonic seq starting at 0."""

    def __init__(self, path: Path, secret: str = "") -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._secret = secret
        self._seq = 0
        self._lock = threading.Lock()
        self._fh = self.path.open("w", encoding="utf-8", newline="\n")

    def write(
        self,
        *,
        turn: int,
        role: str,
        content: Any = "",
        name: str | None = None,
        arguments: Any = None,
        result: Any = None,
        end_time: int | None = None,
        source: str | None = None,
        time_ms: int | None = None,
    ) -> None:
        """Write one sanitized trace event line using only schema-allowed fields."""
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported trace role: {role!r}")
        record: dict[str, Any] = {
            "seq": self._seq,
            "turn": int(turn),
            "time": int(time_ms) if time_ms is not None else now_ms(),
            "role": role,
        }
        if role in CONTENT_ROLES:
            record["content"] = "" if content is None else str(content)
        elif role == "context":
            record["content"] = "" if content is None else str(content)
            if source is not None:
                record["source"] = str(source)
        elif role == "tool":
            record["name"] = str(name or "")
            record["arguments"] = parse_arguments_object(arguments)
            record["result"] = "" if result is None else str(result)
            if end_time is not None:
                record["end_time"] = int(end_time)

        clean = scrub_secrets(record, self._secret)
        with self._lock:
            self._fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
            self._fh.flush()
            self._seq += 1

    def close(self) -> None:
        """Flush and close the underlying JSONL file."""
        with self._lock:
            if not self._fh.closed:
                self._fh.flush()
                self._fh.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def export_trace_json(
    jsonl_path: Path | str,
    *,
    json_path: Path | str | None = None,
    question: str = "",
    answer: str = "",
    elapsed_s: float | None = None,
) -> Path | None:
    """Export a human-inspectable JSON array sidecar from strict JSONL trace.

    The JSONL remains the submission artifact required by the official runner.
    The JSON file is optional local evidence for bench inspection and uses the
    same event records plus lightweight summary metadata.
    """
    src = Path(jsonl_path)
    if not src.exists():
        return None
    dst = Path(json_path) if json_path is not None else src.with_suffix(".json")
    events: list[dict[str, Any]] = []
    try:
        with src.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    events.append(event)
        tool_events = [e for e in events if e.get("role") == "tool"]
        summary = {
            "event_count": len(events),
            "tool_count": len(tool_events),
            "tool_names": sorted({str(e.get("name", "")) for e in tool_events if e.get("name")}),
            "question_chars": len(question or ""),
            "answer_chars": len(answer or ""),
            "elapsed_s": elapsed_s,
        }
        payload = {
            "format": "hb_agent_trace_json_export_v1",
            "source_jsonl": src.name,
            "summary": summary,
            "question": question or "",
            "answer": answer or "",
            "events": events,
        }
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return dst.resolve()
    except OSError:
        return None
