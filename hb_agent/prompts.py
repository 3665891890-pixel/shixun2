"""Markdown prompt parsing and attachment helpers."""

from __future__ import annotations

import base64
import mimetypes
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .config import build_ssl_context


AttachmentKind = Literal["image", "file"]

_ATTACHMENT_RE = re.compile(r"(!?)\[([^\]]*)\]\((https?://[^)\s]+)\)")


@dataclass(frozen=True)
class PromptAttachment:
    """One Markdown image or file attachment link extracted from a prompt."""

    index: int
    kind: AttachmentKind
    label: str
    url: str


def extract_attachments(prompt: str) -> list[PromptAttachment]:
    """Extract all HTTP(S) image and file attachment links while preserving order."""
    items: list[PromptAttachment] = []
    for idx, match in enumerate(_ATTACHMENT_RE.finditer(prompt), start=1):
        bang, label, url = match.group(1), match.group(2), match.group(3)
        kind: AttachmentKind = "image" if bang == "!" else "file"
        items.append(PromptAttachment(index=idx, kind=kind, label=label, url=url))
    return items


def download_attachment(
    attachment: PromptAttachment,
    dest_dir: Path,
    timeout_s: float | None = None,
) -> Path:
    """Download one attachment using inherited proxy and temporary CA settings."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_name = Path(attachment.url.split("?", 1)[0]).name or f"attachment_{attachment.index}"
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
    out_path = dest_dir / f"{attachment.index}_{safe_name}"

    ssl_ctx = build_ssl_context()
    # urllib.request.urlopen automatically honors HTTP_PROXY / HTTPS_PROXY / NO_PROXY.
    req = urllib.request.Request(
        attachment.url,
        headers={"User-Agent": "dsh-harness-bench/0.1"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_ctx) as resp:
        out_path.write_bytes(resp.read())
    return out_path


def image_to_data_url(path: Path) -> str:
    """Encode a local image file as a base64 data URL for multimodal chat inputs."""
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


_MARKDOWN_IMAGE_URL_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)\)")
_MAX_INLINE_IMAGE_BYTES = 8 * 1024 * 1024


def extract_image_urls(text: str) -> list[str]:
    """Return unique Markdown image URLs (`![alt](url)`) in first-seen order."""
    urls: list[str] = []
    for match in _MARKDOWN_IMAGE_URL_RE.finditer(text):
        url = match.group(1).replace("&amp;", "&").strip()
        if url not in urls:
            urls.append(url)
    return urls


def _sniff_image_mime(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def fetch_image_data_url(
    url: str,
    *,
    timeout_s: float | None = None,
    max_bytes: int = _MAX_INLINE_IMAGE_BYTES,
) -> str:
    """Download an image URL via inherited proxy/CA and return a base64 data URL."""
    if not url.startswith(("http://", "https://")):
        raise ValueError("image URL must start with http:// or https://")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/png,image/jpeg,image/*;q=0.8,*/*;q=0.5",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s, context=build_ssl_context()) as resp:
        data = resp.read(max_bytes + 1)
        header_mime = str(resp.headers.get_content_type() or "").lower()
    if len(data) > max_bytes:
        raise ValueError(f"image too large (> {max_bytes} bytes)")
    mime = header_mime if header_mime.startswith("image/") else _sniff_image_mime(data)
    if mime is None:
        raise ValueError(f"response is not an image (content-type={header_mime or 'unknown'})")
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"
