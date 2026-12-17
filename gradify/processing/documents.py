"""Load uploaded documents into page images (grayscale + colour numpy arrays)."""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import settings


class DocumentError(ValueError):
    pass


@dataclass
class RawPage:
    index: int
    image: np.ndarray  # BGR uint8
    source_dpi: float | None  # known DPI (PDF render or EXIF), None if unknown
    from_pdf: bool


def load_document(data: bytes, mime: str, dpi: int | None = None) -> list[RawPage]:
    dpi = dpi or settings.render_dpi
    if mime == "application/pdf":
        return _load_pdf(data, dpi)
    return [_load_image(data)]


def _load_pdf(data: bytes, dpi: int) -> list[RawPage]:
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # corrupted PDF
        raise DocumentError(f"Could not open PDF: {e}") from e
    if doc.needs_pass:
        raise DocumentError("PDF is password-protected.")
    if doc.page_count == 0:
        raise DocumentError("PDF has no pages.")
    if doc.page_count > settings.max_pages_per_file:
        raise DocumentError(f"PDF has {doc.page_count} pages; the limit is {settings.max_pages_per_file}.")
    pages = []
    for i, page in enumerate(doc):
        # Guard against absurd page sizes (pixel bombs)
        w_in, h_in = page.rect.width / 72.0, page.rect.height / 72.0
        eff_dpi = dpi
        if w_in * h_in * dpi * dpi > settings.max_image_pixels:
            eff_dpi = int((settings.max_image_pixels / max(w_in * h_in, 1e-6)) ** 0.5)
        pix = page.get_pixmap(dpi=eff_dpi, colorspace="RGB", alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        pages.append(RawPage(i, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), float(eff_dpi), True))
    doc.close()
    return pages


def _load_image(data: bytes) -> RawPage:
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)  # honour camera orientation
        dpi = img.info.get("dpi")
        img = img.convert("RGB")
    except Image.DecompressionBombError as e:
        raise DocumentError("Image resolution is too large.") from e
    except Exception as e:
        raise DocumentError(f"Could not read image: {e}") from e
    arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    src_dpi = float(dpi[0]) if dpi and dpi[0] and dpi[0] > 1 else None
    return RawPage(0, arr, src_dpi, False)


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise DocumentError("Failed to encode image")
    return buf.tobytes()


def encode_jpg(img: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise DocumentError("Failed to encode image")
    return buf.tobytes()


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise DocumentError(f"Missing image {path}")
    return img
