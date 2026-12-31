"""Screenshot / image OCR via RapidOCR (ONNX, CPU, offline).

Why this exists: several benchmark pages only expose content as pixels — image
notices, 榜单截图, canvas-rendered tables, or a rendered page whose DOM text is a
thin shell.  OCR turns those pixels back into text the model can cite.

Design notes:
* the engine is a lazily-created process-wide singleton (model load ~0.2 s, one
  inference ~3 s at 1280x900, so cost stays inside the task budget);
* inputs are accepted as a local path, raw bytes, or a PIL image, and are
  downscaled before inference to bound runtime;
* a hard kill switch (`HB_OCR=off`) keeps OCR out of runs that do not want it.
"""

from __future__ import annotations

import io
import os
import threading
import time
from pathlib import Path
from typing import Any

TOOL_NAME = "ocr_image"
MAX_SIDE = 1600
MAX_TEXT_CHARS = 6000
MAX_IMAGE_BYTES = 12 * 1024 * 1024

_ENGINE = None
_ENGINE_LOCK = threading.Lock()
_ENGINE_ERROR: str | None = None


def is_enabled() -> bool:
    flag = os.environ.get("HB_OCR", "").strip().lower()
    return flag not in ("0", "off", "false", "no")


def unavailable_reason() -> str | None:
    """Return a human reason when OCR cannot run, else None."""
    if not is_enabled():
        return "HB_OCR=off，OCR 已被环境变量关闭。"
    try:
        import numpy  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return f"RapidOCR 不可用：{type(exc).__name__}: {exc}"
    if _ENGINE_ERROR:
        return _ENGINE_ERROR
    return None


def _get_engine():
    global _ENGINE, _ENGINE_ERROR
    if _ENGINE is not None:
        return _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE
        try:
            from rapidocr_onnxruntime import RapidOCR

            _ENGINE = RapidOCR()
        except Exception as exc:  # noqa: BLE001
            _ENGINE_ERROR = f"RapidOCR 初始化失败：{type(exc).__name__}: {exc}"
            raise
    return _ENGINE


_CROP_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "top-right": (0.5, 0.0, 1.0, 0.5),
    "top-right-quarter": (0.5, 0.0, 1.0, 0.5),
    "top-left": (0.0, 0.0, 0.5, 0.5),
    "bottom-right": (0.5, 0.5, 1.0, 1.0),
    "bottom-left": (0.0, 0.5, 0.5, 1.0),
    "top": (0.0, 0.0, 1.0, 0.5),
    "bottom": (0.0, 0.5, 1.0, 1.0),
    "left": (0.0, 0.0, 0.5, 1.0),
    "right": (0.5, 0.0, 1.0, 1.0),
    "center": (0.25, 0.25, 0.75, 0.75),
}


def _crop_region(img, crop: str | None, bbox: Any):
    """Crop to a named region or bbox (fractional 0..1 or pixel coordinates).

    A small cropped corner is upscaled before OCR; otherwise RapidOCR often
    misses the small corner labels this tool is meant to read.
    """
    from PIL import Image

    region: tuple[float, float, float, float] | None = None
    if crop:
        key = str(crop).strip().lower().replace("_", "-")
        region = _CROP_REGIONS.get(key)
        if region is None:
            raise ValueError(
                f"未知 crop={crop!r}；可选：{', '.join(sorted(_CROP_REGIONS))}"
            )
    if bbox is not None:
        if isinstance(bbox, str):
            try:
                import json

                bbox = json.loads(bbox)
            except Exception as exc:  # noqa: BLE001
                raise ValueError("bbox 需要 4 个数字 [x0,y0,x1,y1]") from exc
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("bbox 需要 4 个数字 [x0,y0,x1,y1]")
        try:
            x0, y0, x1, y1 = [float(v) for v in bbox]
        except (TypeError, ValueError) as exc:
            raise ValueError("bbox 需要 4 个数字 [x0,y0,x1,y1]") from exc
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
            region = (x0, y0, x1, y1)
        else:
            w, h = img.size
            region = (x0 / max(1, w), y0 / max(1, h), x1 / max(1, w), y1 / max(1, h))
    if region is None:
        return img
    fx0, fy0, fx1, fy1 = [min(1.0, max(0.0, float(v))) for v in region]
    if fx1 <= fx0 or fy1 <= fy0:
        raise ValueError("裁剪区域无效：需满足 x1>x0 且 y1>y0")
    w, h = img.size
    box = (
        int(round(fx0 * w)),
        int(round(fy0 * h)),
        max(int(round(fx0 * w)) + 1, int(round(fx1 * w))),
        max(int(round(fy0 * h)) + 1, int(round(fy1 * h))),
    )
    cropped = img.crop(box)
    # Enlarge small corner crops so OCR sees the region at a readable size.
    long_side = max(cropped.size)
    if long_side < 900:
        scale = min(3.0, 900 / max(1, long_side))
        cropped = cropped.resize(
            (max(1, int(cropped.width * scale)), max(1, int(cropped.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return cropped


def _to_array(image: Any, *, crop: str | None = None, bbox: Any = None):
    """Normalize path/bytes/PIL image into an RGB numpy array, downscaling if needed."""
    import numpy as np
    from PIL import Image

    if isinstance(image, (bytes, bytearray)):
        if len(image) > MAX_IMAGE_BYTES:
            raise ValueError(f"图片超过 {MAX_IMAGE_BYTES // (1024 * 1024)}MB 上限")
        img = Image.open(io.BytesIO(bytes(image)))
    elif isinstance(image, Image.Image):
        img = image
    elif isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"图片不存在：{path}")
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError(f"图片超过 {MAX_IMAGE_BYTES // (1024 * 1024)}MB 上限")
        img = Image.open(path)
    else:
        raise TypeError(f"不支持的图片来源类型：{type(image).__name__}")

    img = img.convert("RGB")
    img = _crop_region(img, crop, bbox)
    long_side = max(img.size)
    if long_side > MAX_SIDE:
        scale = MAX_SIDE / long_side
        img = img.resize(
            (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
        )
    return np.array(img)


def ocr_image(
    image: Any,
    *,
    min_score: float = 0.5,
    crop: str | None = None,
    bbox: Any = None,
) -> dict[str, Any]:
    """Run OCR and return a normalized result dict."""
    reason = unavailable_reason()
    if reason:
        return {"ok": False, "error": reason, "text": "", "lines": [], "elapsed_s": 0.0}
    try:
        arr = _to_array(image, crop=crop, bbox=bbox)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "text": "",
            "lines": [],
            "elapsed_s": 0.0,
        }

    started = time.monotonic()
    try:
        engine = _get_engine()
        raw, _elapsed = engine(arr)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"OCR 推理失败：{type(exc).__name__}: {exc}",
            "text": "",
            "lines": [],
            "elapsed_s": round(time.monotonic() - started, 3),
        }

    lines: list[dict[str, Any]] = []
    for item in raw or []:
        try:
            _box, text, score = item[0], item[1], float(item[2])
        except Exception:  # noqa: BLE001
            continue
        text = str(text).strip()
        if not text or score < min_score:
            continue
        lines.append({"text": text, "score": round(score, 3)})

    text = "\n".join(line["text"] for line in lines)
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n...[OCR 文本已截断]"
    return {
        "ok": bool(lines),
        "error": "" if lines else "未识别到文字（可能是纯图片/低分辨率/验证码）。",
        "text": text,
        "lines": lines,
        "elapsed_s": round(time.monotonic() - started, 3),
        "engine": "rapidocr_onnxruntime",
    }


def ocr_url(
    url: str,
    *,
    timeout_s: float | None = None,
    crop: str | None = None,
    bbox: Any = None,
) -> dict[str, Any]:
    """Download an image URL then OCR it (bounded size, plain urllib)."""
    import urllib.request

    clean = (url or "").strip()
    if not clean.startswith(("http://", "https://")):
        return {"ok": False, "error": "只支持 http(s) 图片地址", "text": "", "lines": []}
    request = urllib.request.Request(
        clean,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
            )
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as resp:
            data = resp.read(MAX_IMAGE_BYTES + 1)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"图片下载失败：{type(exc).__name__}: {exc}",
            "text": "",
            "lines": [],
        }
    if len(data) > MAX_IMAGE_BYTES:
        return {"ok": False, "error": "图片超过体积上限", "text": "", "lines": []}
    return ocr_image(data, crop=crop, bbox=bbox)


def format_result(result: dict[str, Any], *, label: str = "") -> str:
    """Render an OCR result as compact text for the model."""
    head = f"[ocr_image{' ' + label if label else ''}]"
    if not result.get("ok"):
        return f"{head} FAILED: {result.get('error') or 'unknown error'}"
    text = str(result.get("text") or "").strip()
    lines = result.get("lines") or []
    return (
        f"{head} OK lines={len(lines)} time={result.get('elapsed_s')}s "
        f"engine={result.get('engine', 'rapidocr')}\n"
        "--- ocr text ---\n"
        f"{text}"
    )


def screenshot_ocr_text(page: Any, *, full_page: bool = False) -> str:
    """OCR a Playwright page screenshot; returns '' when OCR is unavailable."""
    if unavailable_reason():
        return ""
    try:
        shot = page.screenshot(full_page=full_page, type="png")
    except Exception:  # noqa: BLE001
        return ""
    result = ocr_image(shot)
    if not result.get("ok"):
        return ""
    return str(result.get("text") or "")


TOOL_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "对图片或网页截图做 OCR（本地 RapidOCR，CPU，约 1-3s），返回识别文本。"
        "只识别图中的文字，不能数物体、判断颜色/形状或读曲线；这类视觉任务直接观察"
        "已提供的图片，或用 python_exec 下载图片做像素分析。"
        "适合内容只在图片/榜单截图里、或页面正文是空壳时取字。"
        "问图片某个角落/局部文字时，传 crop='top-right' 等区域（或 bbox=[x0,y0,x1,y1]，"
        "支持 0-1 比例或像素），会裁剪并放大后 OCR，比整图识别更准。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "http(s) 图片地址"},
            "path": {"type": "string", "description": "本地图片绝对路径"},
            "crop": {
                "type": "string",
                "description": (
                    "可选区域裁剪：top-right / top-left / bottom-right / bottom-left / "
                    "top / bottom / left / right / center"
                ),
            },
            "bbox": {
                "type": "array",
                "items": {"type": "number"},
                "description": "可选裁剪框 [x0,y0,x1,y1]；数值均在 0-1 时按比例，否则按像素",
            },
        },
        "required": [],
    },
}


def handle_tool(args: dict[str, Any]) -> str | None:
    """MCP/registry handler for the `ocr_image` tool name."""
    url = str(args.get("url", "") or "").strip()
    path = str(args.get("path", "") or "").strip()
    crop = str(args.get("crop", "") or "").strip() or None
    bbox = args.get("bbox")
    if not url and not path:
        return "[ocr_image] FAILED: 需要 url 或 path 之一"
    if url:
        return format_result(ocr_url(url, crop=crop, bbox=bbox), label=url[:60])
    return format_result(ocr_image(path, crop=crop, bbox=bbox), label=path[-40:])
