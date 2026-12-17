"""Document quality assessment.

Every page gets a list of issues with a severity:
  * "warning" – grading proceeds but affected answers will be flagged.
  * "error"   – the page is likely unreadable; the submission is held for the
                teacher instead of being silently graded.
Thresholds were calibrated on the synthetic evaluation set (eval/) and are
deliberately conservative.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .enhance import NormalizedPage, to_gray

BLUR_ERROR = 25.0
BLUR_WARN = 70.0


def _issue(code: str, severity: str, message: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "message": message}


def assess(raw: np.ndarray, norm: NormalizedPage, source_dpi: float | None, from_pdf: bool) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    metrics: dict[str, float] = {}
    gray_raw = to_gray(raw)
    h_raw, w_raw = gray_raw.shape

    # --- resolution: estimate pixels across the page width
    short_side = min(h_raw, w_raw)
    metrics["source_short_side_px"] = float(short_side)
    if source_dpi:
        metrics["source_dpi"] = float(source_dpi)
    eff_dpi = source_dpi if source_dpi else short_side / 8.5
    if from_pdf and source_dpi:
        # rendered PDFs: check if the embedded content is a tiny raster is not knowable cheaply
        eff_dpi = max(eff_dpi, 150)
    metrics["effective_dpi"] = round(float(eff_dpi), 1)
    if short_side < 700 or eff_dpi < 90:
        issues.append(_issue("low_resolution", "error", "Image resolution is too low for reliable reading. Rescan at 200 DPI or more."))
    elif short_side < 1100 or eff_dpi < 140:
        issues.append(_issue("low_resolution", "warning", "Image resolution is low; small handwriting may be misread."))

    # --- blur (on the normalised page so scale is comparable)
    g = to_gray(norm.image)
    lap = cv2.Laplacian(g, cv2.CV_64F)
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15) > 0
    edges = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sharp = float(lap[edges].var()) if edges.any() else float(lap.var())
    metrics["sharpness"] = round(sharp, 1)
    if sharp < BLUR_ERROR:
        issues.append(_issue("blurry", "error", "The page is too blurry to read reliably. Retake the photo with the camera steady."))
    elif sharp < BLUR_WARN:
        issues.append(_issue("blurry", "warning", "The page is slightly blurry; some answers may need review."))

    # --- lighting
    mean = float(g.mean())
    metrics["brightness"] = round(mean, 1)
    k = 64
    hs, ws = g.shape[0] // k, g.shape[1] // k
    if hs > 0 and ws > 0:
        blocks = cv2.resize(g, (ws, hs), interpolation=cv2.INTER_AREA)
        bg = cv2.dilate(blocks, np.ones((3, 3), np.uint8))
        unevenness = float(np.percentile(bg, 95) - np.percentile(bg, 5))
    else:
        unevenness = 0.0
    metrics["lighting_unevenness"] = round(unevenness, 1)
    glare = float((g >= 254).mean()) if mean < 200 else 0.0
    if mean < 90:
        issues.append(_issue("dark", "error", "The page is very dark. Retake it in better light."))
    elif mean < 150 or unevenness > 110:
        issues.append(_issue("poor_lighting", "warning", "Uneven or dim lighting detected; shadows may hide marks."))
    if glare > 0.15:
        issues.append(_issue("glare", "warning", "Glare detected; parts of the page may be washed out."))

    # --- cropping: ink touching the page edges
    b = ink.astype(np.uint8)
    hh, ww = b.shape
    m = max(3, int(0.006 * ww))
    edge_ink = max(b[:m, :].mean(), b[-m:, :].mean(), b[:, :m].mean(), b[:, -m:].mean())
    metrics["edge_ink"] = round(float(edge_ink), 4)
    if not norm.page_detected and not from_pdf and edge_ink > 0.12:
        issues.append(_issue("cropped", "warning", "Content reaches the edge of the image; the page may be cropped."))

    # --- obscured: large solid dark blobs (fingers, shadows, objects)
    dark = (g < 70).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    big = [s for s in stats[1:] if s[cv2.CC_STAT_AREA] > 0.02 * hh * ww]
    if big:
        issues.append(_issue("obscured", "warning", "A large dark area covers part of the page (finger, shadow or object)."))

    # --- orientation / skew notes
    if norm.rotation:
        issues.append(_issue("rotated", "info", f"Page was rotated {norm.rotation}° and has been corrected."))
    if abs(norm.skew) > 6:
        issues.append(_issue("skewed", "info", f"Page was tilted {norm.skew:.1f}° and has been straightened."))

    # --- blank page
    ink_ratio = float(ink.mean())
    metrics["ink_ratio"] = round(ink_ratio, 4)
    if ink_ratio < 0.002:
        issues.append(_issue("blank", "warning", "The page looks blank."))

    severities = {i["severity"] for i in issues}
    level = "unusable" if "error" in severities else ("warning" if "warning" in severities else "good")
    return {"level": level, "issues": issues, "metrics": metrics}
