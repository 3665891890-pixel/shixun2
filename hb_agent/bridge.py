"""Non-streaming OpenAI Chat Completions client & local SSE bridge.

Harness Bench gateways return complete non-streaming JSON responses from
POST <baseurl>/chat/completions. This module:
1. Provides `call_chat_completions()` that strictly sends `stream: false`,
   inherits HTTP_PROXY / HTTPS_PROXY / NO_PROXY and temporary CA certs,
   and records sanitized trace events.
2. Provides `LocalNonStreamingBridge`, a localhost HTTP server that lets
   `deepseek-harness` (`dsh`) connect directly to `127.0.0.1` (bypassing
   DSH's proxy for loopback) using either:
   - OpenAI Chat Completions (`POST /v1/chat/completions`, stream or non-stream)
   - Anthropic Messages (`POST /v1/messages`, stream or non-stream)
   while forwarding every model request upstream to Harness Bench through
   the Runner's temporary proxy and CA certificate as non-streaming JSON.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .config import build_ssl_context
from .governor import SearchFetchGovernor
from .prompts import extract_image_urls, fetch_image_data_url
from .trace import TraceWriter, now_ms, parse_arguments_object, redact_prompt_for_trace


_FINAL_ANSWER_INSTRUCTION = (
    "请基于以上已获得的信息，立即给出最终答案，直接回答题目，不要调用工具，不要解释过程。"
)


def _chat_endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif btype == "tool_result":
                    parts.append(_extract_text_from_content(block.get("content", "")))
        return "".join(parts)
    return ""


def _extra_content(obj: dict[str, Any]) -> dict[str, Any] | None:
    """Return provider-specific OpenAI extensions such as Gemini thought signatures."""
    for key in ("extra_content", "extraContent"):
        value = obj.get(key)
        if isinstance(value, dict) and value:
            return value
    signature = obj.get("thought_signature") or obj.get("thoughtSignature")
    if isinstance(signature, str) and signature:
        return {"google": {"thought_signature": signature}}
    return None


def extract_tool_extras(message: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map tool-call IDs to provider extension payloads that must be replayed."""
    result: dict[str, dict[str, Any]] = {}
    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        call_id = str(tc.get("id", ""))
        extra = _extra_content(tc)
        if call_id and extra:
            result[call_id] = extra
    return result


RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
# Some OpenAI-compatible gateways (observed: Volcengine Ark) intermittently answer a
# valid, activated model with "ModelNotOpen" on 404.  It is a routing hiccup, not a
# real permission error, so it must be retried instead of failing the question.
TRANSIENT_ERROR_MARKERS = ("ModelNotOpen", "model is not open", "rate limit", "overloaded")


def _is_transient_error(code: int, detail: str) -> bool:
    if code in RETRYABLE_STATUS:
        return True
    low = (detail or "").lower()
    return any(marker.lower() in low for marker in TRANSIENT_ERROR_MARKERS)


def _retry_delay(attempt: int, retry_after: str | None = None, cap_s: float = 20.0) -> float:
    """Backoff for gateway 429/5xx, honoring Retry-After when the provider sends it.

    Rate limits are the dominant cause of whole-question failures: one 429 used to
    kill 11/15 questions with no trace at all. Sleeping in seconds rather than
    half-seconds keeps a rate-limited question alive without eating the 180s budget.
    """
    if retry_after:
        try:
            hinted = float(str(retry_after).strip().split(",")[0])
            if hinted > 0:
                return min(hinted, cap_s)
        except (TypeError, ValueError):
            pass
    return min(cap_s, 2.0 * (2**attempt))


def call_chat_completions(
    *,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_s: float | None = None,
    max_retries: int = 3,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Send a non-streaming POST /chat/completions honoring proxy & CA env vars.

    ``timeout_s`` defaults to None: no agent-imposed request timer, so an in-flight
    LLM call is never truncated mid-response.  ``deadline_monotonic`` is accepted for
    backwards compatibility only and is deliberately ignored.
    """
    endpoint = _chat_endpoint(base_url)
    body_obj = dict(payload)
    body_obj["stream"] = False
    # Some providers (observed: Volcengine Ark thinking models) never return when
    # max_tokens is absent, because the reasoning stream is unbounded.  Always send
    # an explicit completion cap so one call cannot eat the whole question budget.
    if not body_obj.get("max_tokens"):
        try:
            # 2048 was too small for reasoning models: on long BrowseComp puzzles the
            # whole budget went to reasoning_content, content/tool_calls came back empty
            # with finish_reason=length. 8192 lets a thinking turn finish and call tools.
            body_obj["max_tokens"] = max(512, int(os.environ.get("HB_MAX_COMPLETION_TOKENS", "8192")))
        except ValueError:
            body_obj["max_tokens"] = 8192
    body_bytes = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    ssl_ctx = build_ssl_context()
    last_err: Exception | None = None
    transient_budget = max(max_retries, 6)  # ModelNotOpen/rate-limit hiccups need more tries
    attempt = 0

    while attempt <= transient_budget:
        req = urllib.request.Request(endpoint, data=body_bytes, headers=headers, method="POST")
        try:
            # urllib uses HTTP_PROXY / HTTPS_PROXY / NO_PROXY from environment automatically.
            with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_ctx) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object from gateway, got {type(parsed).__name__}")
            if not parsed.get("choices") and isinstance(parsed.get("error"), dict):
                detail = json.dumps(parsed["error"], ensure_ascii=False)[:500]
                if _is_transient_error(0, detail) and attempt < transient_budget:
                    time.sleep(_retry_delay(attempt, cap_s=4.0))
                    attempt += 1
                    continue
                raise RuntimeError(f"Gateway error payload: {detail}")
            return parsed
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if api_key:
                detail = detail.replace(api_key, "[REDACTED]")
            last_err = RuntimeError(f"Gateway HTTP {exc.code}: {detail}")
            if _is_transient_error(exc.code, detail) and attempt < transient_budget:
                if "modelnotopen" in detail.lower():
                    # Activation-check hiccup: retry quickly and often.
                    delay = min(3.0, 0.5 * (attempt + 1))
                else:
                    delay = _retry_delay(attempt, exc.headers.get("Retry-After"), cap_s=20.0)
                time.sleep(delay)
                attempt += 1
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(_retry_delay(attempt))
                attempt += 1
                continue
            raise

    assert last_err is not None
    raise last_err


def anthropic_to_openai_request(
    req_body: dict[str, Any],
    default_model: str,
    tool_extras: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert an Anthropic Messages request (used by dsh-llm-deepseek) to OpenAI Chat Completions."""
    messages: list[dict[str, Any]] = []

    system = req_body.get("system")
    if system:
        sys_text = _extract_text_from_content(system)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for msg in req_body.get("messages", []):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "assistant" and isinstance(content, list):
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "tool_use":
                    call_id = str(block.get("id", f"call_{len(tool_calls)}"))
                    openai_tc: dict[str, Any] = {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": str(block.get("name", "")),
                            "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                        },
                    }
                    extra = _extra_content(block)
                    if extra is None and tool_extras:
                        extra = tool_extras.get(call_id)
                    if extra:
                        openai_tc["extra_content"] = extra
                    tool_calls.append(openai_tc)
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_parts) if text_parts else ("" if tool_calls else ""),
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)
        elif role == "user" and isinstance(content, list):
            tool_results: list[dict[str, Any]] = []
            other_blocks: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id", "")),
                            "content": _extract_text_from_content(block.get("content", "")),
                        }
                    )
                elif block.get("type") == "image" and isinstance(block.get("source"), dict):
                    src = block["source"]
                    if src.get("type") == "base64":
                        media = src.get("media_type", "image/png")
                        data = src.get("data", "")
                        other_blocks.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{media};base64,{data}"},
                            }
                        )
                elif block.get("type") == "text":
                    other_blocks.append({"type": "text", "text": str(block.get("text", ""))})
            messages.extend(tool_results)
            if other_blocks:
                if len(other_blocks) == 1 and other_blocks[0].get("type") == "text":
                    messages.append({"role": "user", "content": other_blocks[0]["text"]})
                else:
                    messages.append({"role": "user", "content": other_blocks})
        else:
            messages.append({"role": role, "content": content})

    out: dict[str, Any] = {
        "model": str(req_body.get("model") or default_model),
        "messages": messages,
        "stream": False,
    }
    if "max_tokens" in req_body:
        out["max_tokens"] = req_body["max_tokens"]
    if "temperature" in req_body:
        out["temperature"] = req_body["temperature"]

    tools = req_body.get("tools")
    if isinstance(tools, list) and tools:
        openai_tools: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            name = tool.get("name")
            if not name:
                continue
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": tool.get("description", ""),
                        "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
                    },
                }
            )
        if openai_tools:
            out["tools"] = openai_tools
    return out


def openai_to_anthropic_response(resp: dict[str, Any]) -> dict[str, Any]:
    """Convert a non-streaming OpenAI Chat Completions response to Anthropic Messages JSON."""
    choice = (resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content_blocks: list[dict[str, Any]] = []

    text = message.get("content")
    if isinstance(text, str) and text:
        content_blocks.append({"type": "text", "text": text})

    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_args = {}
        tool_block: dict[str, Any] = {
            "type": "tool_use",
            "id": str(tc.get("id", "toolu_0")),
            "name": str(fn.get("name", "")),
            "input": parsed_args if isinstance(parsed_args, dict) else {},
        }
        extra = _extra_content(tc)
        if extra:
            # Preserve it for Anthropic clients that retain unknown block fields.
            tool_block["extra_content"] = extra
        content_blocks.append(tool_block)

    finish = choice.get("finish_reason")
    stop_reason = "tool_use" if finish == "tool_calls" or message.get("tool_calls") else "end_turn"
    if finish == "length":
        stop_reason = "max_tokens"

    usage = resp.get("usage") or {}
    return {
        "id": str(resp.get("id", "msg_bridge")),
        "type": "message",
        "role": "assistant",
        "model": str(resp.get("model", "deepseek-chat")),
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
        },
    }


def _sse_event(event: str | None, data: dict[str, Any] | str) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    if event:
        return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")
    return f"data: {payload}\n\n".encode("utf-8")


def _encode_openai_sse(resp: dict[str, Any]) -> bytes:
    """Wrap a non-streaming OpenAI JSON response as SSE chunks for streaming clients."""
    choice = (resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    msg_id = resp.get("id", "chatcmpl-bridge")
    model = resp.get("model", "deepseek-chat")
    created = resp.get("created", int(time.time()))
    finish_reason = choice.get("finish_reason") or "stop"

    chunks: list[bytes] = []
    role_delta: dict[str, Any] = {"role": message.get("role", "assistant")}
    if isinstance(message.get("content"), str):
        role_delta["content"] = message["content"]
    if message.get("tool_calls"):
        role_delta["tool_calls"] = [
            {
                "index": i,
                "id": tc.get("id"),
                "type": tc.get("type", "function"),
                "function": tc.get("function", {}),
            }
            for i, tc in enumerate(message["tool_calls"])
        ]

    chunks.append(
        _sse_event(
            None,
            {
                "id": msg_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": role_delta, "finish_reason": None}],
            },
        )
    )
    end_chunk: dict[str, Any] = {
        "id": msg_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if "usage" in resp:
        end_chunk["usage"] = resp["usage"]
    chunks.append(_sse_event(None, end_chunk))
    chunks.append(_sse_event(None, "[DONE]"))
    return b"".join(chunks)


def _encode_anthropic_sse(anth_msg: dict[str, Any]) -> bytes:
    """Wrap an Anthropic Messages JSON object as SSE events for dsh-llm-deepseek."""
    parts: list[bytes] = []
    start_msg = dict(anth_msg)
    start_msg["content"] = []
    start_msg["stop_reason"] = None
    parts.append(_sse_event("message_start", {"type": "message_start", "message": start_msg}))

    for idx, block in enumerate(anth_msg.get("content", [])):
        btype = block.get("type")
        if btype == "text":
            parts.append(
                _sse_event(
                    "content_block_start",
                    {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}},
                )
            )
            parts.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "text_delta", "text": block.get("text", "")},
                    },
                )
            )
            parts.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif btype == "tool_use":
            parts.append(
                _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "input": {},
                        },
                    },
                )
            )
            parts.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(block.get("input", {}), ensure_ascii=False),
                        },
                    },
                )
            )
            parts.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": idx}))

    parts.append(
        _sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": anth_msg.get("stop_reason", "end_turn"), "stop_sequence": None},
                "usage": {"output_tokens": anth_msg.get("usage", {}).get("output_tokens", 0)},
            },
        )
    )
    parts.append(_sse_event("message_stop", {"type": "message_stop"}))
    return b"".join(parts)


class LocalNonStreamingBridge:
    """Loopback HTTP server translating streaming LLM clients to non-streaming Harness Bench calls."""

    def __init__(
        self,
        *,
        upstream_base_url: str,
        api_key: str,
        default_model: str = "deepseek-chat",
        force_model: bool = False,
        trace: TraceWriter | None = None,
        timeout_s: float | None = None,
        max_retries: int = 2,
        time_budget_s: float | None = None,
        max_tool_rounds: int | None = None,
    ) -> None:
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.api_key = api_key
        self.default_model = default_model
        self.force_model = force_model
        self.trace = trace
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        # Legacy arguments kept for compatibility; no whole-task time/round cutoff.
        self.time_budget_s = time_budget_s
        self.max_tool_rounds = max_tool_rounds
        self.hard_deadline_s = 0.0
        self._started_at = time.monotonic()
        self._deadline_monotonic = None
        self._tool_rounds = 0
        self._forced_final = False
        self._turn = 0
        self._seen_messages = 0
        self._pending_tools: dict[str, dict[str, Any]] = {}
        self._image_cache: dict[str, str | None] = {}
        self._tool_extras: dict[str, dict[str, Any]] = {}
        self._fallback_tool_extra: dict[str, Any] | None = None
        self._governor = SearchFetchGovernor()
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("Bridge server is not running")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def _apply_answer_budget(self, req_payload: dict[str, Any]) -> None:
        """No-op: never force a tool-free final answer or strip tool schemas.

        The bridge keeps forwarding whatever the upstream agent asks for until it
        produces its own final answer; there is no whole-task budget cutoff.
        """
        return

    def _inline_prompt_images(self, req_payload: dict[str, Any]) -> None:
        """Download Markdown image attachments and append them as OpenAI vision parts."""
        if os.environ.get("HB_INLINE_IMAGES", "").strip().lower() in ("0", "false", "off", "no"):
            return
        messages = req_payload.get("messages")
        if not isinstance(messages, list):
            return
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                text = content
                parts: list[dict[str, Any]] = [{"type": "text", "text": content}]
            elif isinstance(content, list):
                text = "".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
                parts = [part for part in content if isinstance(part, dict)]
            else:
                continue
            urls = extract_image_urls(text)
            if not urls:
                continue
            added = False
            failures: list[str] = []
            for url in urls:
                if url in self._image_cache:
                    data_url = self._image_cache[url]
                else:
                    try:
                        data_url = fetch_image_data_url(url)
                    except Exception as exc:
                        data_url = None
                        failures.append(f"{url} -> {type(exc).__name__}: {str(exc)[:200]}")
                    self._image_cache[url] = data_url
                if data_url:
                    parts.append({"type": "image_url", "image_url": {"url": data_url}})
                    added = True
            if failures:
                parts.append({
                    "type": "text",
                    "text": "以下图片附件下载失败（仅作为上下文告知，不改变任务）：\n" + "\n".join(failures),
                })
                added = True
            if added:
                msg["content"] = parts

    def _record_request(self, req_payload: dict[str, Any]) -> None:
        """Record newly seen user/tool messages in strict Harness Bench trace shape."""
        if self.trace is None:
            return
        messages = req_payload.get("messages") or []
        if not isinstance(messages, list):
            return
        with self._lock:
            if len(messages) < self._seen_messages:
                self._seen_messages = 0
            new_messages = messages[self._seen_messages :]
            self._seen_messages = len(messages)
            for msg in new_messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", ""))
                if role == "user":
                    content = redact_prompt_for_trace(_extract_text_from_content(msg.get("content", "")))
                    self._turn += 1
                    self.trace.write(turn=self._turn, role="user", content=content)
                elif role == "tool":
                    call_id = str(msg.get("tool_call_id", ""))
                    pending = self._pending_tools.pop(call_id, None)
                    if pending is None:
                        continue
                    self.trace.write(
                        turn=pending["turn"],
                        role="tool",
                        name=pending["name"],
                        arguments=pending["arguments"],
                        result=_extract_text_from_content(msg.get("content", "")),
                        time_ms=pending["time"],
                        end_time=now_ms(),
                    )
                # assistant messages are recorded from their actual model responses;
                # system prompts/context are not required in the client trace.

    def _record_response(self, resp_payload: dict[str, Any]) -> None:
        """Record an assistant response and remember its tool calls awaiting results."""
        if self.trace is None:
            return
        choice = (resp_payload.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        content_text = "" if content is None else str(content)
        tool_calls = msg.get("tool_calls") or []
        with self._lock:
            turn = self._turn or 1
            ts = now_ms()
            self.trace.write(turn=turn, role="assistant", content=content_text, time_ms=ts)
            if tool_calls:
                self._tool_rounds += 1
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                call_id = str(tc.get("id", ""))
                self._pending_tools[call_id] = {
                    "name": str(fn.get("name", "")),
                    "arguments": parse_arguments_object(fn.get("arguments", {})),
                    "turn": turn,
                    "time": ts,
                }

    def _remember_response_extras(self, resp_payload: dict[str, Any]) -> None:
        """Persist provider-specific tool metadata for the next model turn."""
        try:
            message = ((resp_payload.get("choices") or [{}])[0].get("message") or {})
            if not isinstance(message, dict):
                return
            for call_id, extra in extract_tool_extras(message).items():
                self._tool_extras[call_id] = extra
            message_extra = _extra_content(message)
            if message_extra:
                self._fallback_tool_extra = message_extra
        except Exception:
            # Provider metadata must never break response handling.
            pass

    def _inherit_governor_tool_extras(
        self,
        resp_payload: dict[str, Any],
        original_extras: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Best-effort replay of Gemini signatures when governor rewrites a tool call."""
        try:
            message = ((resp_payload.get("choices") or [{}])[0].get("message") or {})
            if not isinstance(message, dict):
                return
            original_extras = original_extras or {}
            fallback = next(iter(original_extras.values()), None) or self._fallback_tool_extra
            for tc in message.get("tool_calls") or []:
                if not isinstance(tc, dict) or _extra_content(tc):
                    continue
                extra = original_extras.get(str(tc.get("id", ""))) or fallback
                if extra:
                    tc["extra_content"] = extra
        except Exception:
            pass

    def _available_tool_names(self, req_payload: dict[str, Any]) -> set[str]:
        names: set[str] = set()
        for tool in req_payload.get("tools") or []:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            if isinstance(fn, dict) and fn.get("name"):
                names.add(str(fn["name"]))
        return names

    def _govern_response(
        self, req_payload: dict[str, Any], resp_payload: dict[str, Any]
    ) -> None:
        """Pass the upstream model response through untouched.

        The bridge never rewrites tool calls or finals.  Provider signatures are
        remembered only so they survive the bridge's own OpenAI<->Anthropic wire
        conversion; all decisions stay with the LLM.
        """
        self._remember_response_extras(resp_payload)

    def start(self) -> "LocalNonStreamingBridge":
        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # Keep stdout/stderr clean during formal Harness Bench runs.
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _send_sse(self, data: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req_body = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                    return

                want_stream = bool(req_body.get("stream"))
                path = self.path.split("?", 1)[0]

                try:
                    if path.endswith("/messages"):
                        upstream_req = anthropic_to_openai_request(
                            req_body,
                            bridge.default_model,
                            bridge._tool_extras,
                        )
                        if bridge.force_model:
                            upstream_req["model"] = bridge.default_model
                        bridge._inline_prompt_images(upstream_req)
                        bridge._apply_answer_budget(upstream_req)
                        bridge._record_request(upstream_req)
                        upstream_resp = call_chat_completions(
                            base_url=bridge.upstream_base_url,
                            api_key=bridge.api_key,
                            payload=upstream_req,
                            timeout_s=bridge.timeout_s,
                            max_retries=bridge.max_retries,
                            deadline_monotonic=None,
                        )
                        bridge._govern_response(upstream_req, upstream_resp)
                        bridge._record_response(upstream_resp)
                        anth_resp = openai_to_anthropic_response(upstream_resp)
                        if want_stream:
                            self._send_sse(_encode_anthropic_sse(anth_resp))
                        else:
                            self._send_json(200, anth_resp)
                        return

                    if path.endswith("/chat/completions"):
                        upstream_req = dict(req_body)
                        upstream_req.setdefault("model", bridge.default_model)
                        if bridge.force_model:
                            upstream_req["model"] = bridge.default_model
                        bridge._inline_prompt_images(upstream_req)
                        bridge._apply_answer_budget(upstream_req)
                        bridge._record_request(upstream_req)
                        upstream_resp = call_chat_completions(
                            base_url=bridge.upstream_base_url,
                            api_key=bridge.api_key,
                            payload=upstream_req,
                            timeout_s=bridge.timeout_s,
                            max_retries=bridge.max_retries,
                            deadline_monotonic=None,
                        )
                        bridge._govern_response(upstream_req, upstream_resp)
                        bridge._record_response(upstream_resp)
                        if want_stream:
                            self._send_sse(_encode_openai_sse(upstream_resp))
                        else:
                            self._send_json(200, upstream_resp)
                        return

                    self._send_json(404, {"error": {"message": f"Unsupported bridge path: {path}"}})
                except Exception as exc:
                    message = str(exc)
                    match = re.search(r"Gateway HTTP (\d{3})", message)
                    status = 502
                    if match:
                        upstream_code = int(match.group(1))
                        if 400 <= upstream_code < 500:
                            status = upstream_code
                    self._send_json(status, {"error": {"message": message}})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> "LocalNonStreamingBridge":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
