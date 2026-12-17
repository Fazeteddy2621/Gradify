"""Page normalisation: boundary detection, orientation, deskew, enhancement."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger(__name__)

TARGET_WIDTH = 1700  # ~8.5in at 200 DPI; all pages are normalised to this width


@dataclass
class NormalizedPage:
    image: np.ndarray  # BGR, upright, deskewed, cropped to the page
    gray: np.ndarray  # enhanced grayscale
    rotation: int = 0  # 0/90/180/270 applied (clockwise)
    skew: float = 0.0  # degrees corrected
    page_detected: bool = False  # a paper boundary was found and perspective-corrected
    notes: list[str] = field(default_factory=list)


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_to_width(img: np.ndarray, width: int = TARGET_WIDTH) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    scale = width / float(w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (width, max(1, int(round(h * scale)))), interpolation=interp)


# ---------------------------------------------------------------- boundary

def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_page_quad(img: np.ndarray) -> np.ndarray | None:
    """Find the paper outline in a photograph. Returns ordered 4x2 points or None.

    Only returns a quad when the paper is clearly distinguishable from the
    background (a scan that is all paper returns None).
    """
    gray = to_gray(img)
    h, w = gray.shape
    scale = 800.0 / max(h, w)
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    # Paper is usually the brightest large region: Otsu then largest component
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cands = []
    for src in (th, cv2.dilate(cv2.Canny(blur, 50, 150), np.ones((3, 3), np.uint8))):
        contours, _ = cv2.findContours(src, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands.extend(contours)
    area_img = small.shape[0] * small.shape[1]
    best = None
    best_area = 0.0
    for c in cands:
        area = cv2.contourArea(c)
        if area < 0.25 * area_img or area > 0.985 * area_img:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            hull = cv2.convexHull(c)
            approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(approx) != 4:
                continue
        if area > best_area:
            best, best_area = approx, area
    if best is None:
        return None
    quad = _order_quad(best) / scale
    # Ignore quads that are basically the full frame (scans)
    margin = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    if np.max(np.abs(quad - margin)) < 0.02 * max(w, h):
        return None
    return quad


def warp_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    wa = np.linalg.norm(br - bl)
    wb = np.linalg.norm(tr - tl)
    ha = np.linalg.norm(tr - br)
    hb = np.linalg.norm(tl - bl)
    W, H = int(max(wa, wb)), int(max(ha, hb))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- orientation

def rotate90(img: np.ndarray, deg_cw: int) -> np.ndarray:
    deg_cw %= 360
    if deg_cw == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg_cw == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg_cw == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def detect_orientation(gray: np.ndarray) -> tuple[int, float]:
    """Return (clockwise rotation needed to make upright, confidence 0-1).

    Uses Tesseract's orientation & script detection; falls back to 0.
    """
    try:
        import pytesseract

        small = resize_to_width(gray, 1200)
        osd = pytesseract.image_to_osd(small, output_type=pytesseract.Output.DICT, config="--psm 0 -c min_characters_to_try=20")
        rot = int(osd.get("rotate", 0)) % 360
        conf = float(osd.get("orientation_conf", 0.0))
        return rot, min(1.0, conf / 15.0)
    except Exception as e:  # too little text, tesseract missing, etc.
        log.debug("OSD failed: %s", e)
        return 0, 0.0


# ---------------------------------------------------------------- deskew

def estimate_skew(gray: np.ndarray, max_angle: float = 12.0) -> float:
    """Estimate small text skew (degrees, positive = counter-clockwise) by
    maximising the variance of the horizontal projection profile."""
    small = resize_to_width(gray, 900)
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    if bw.mean() < 1.0:
        return 0.0
    h, w = bw.shape
    center = (w / 2, h / 2)

    def score(a: float) -> float:
        M = cv2.getRotationMatrix2D(center, a, 1.0)
        r = cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        prof = r.sum(axis=1, dtype=np.float64)
        return float(np.var(prof))

    best_a, best_s = 0.0, score(0.0)
    for a in np.arange(-max_angle, max_angle + 0.01, 1.0):
        s = score(float(a))
        if s > best_s:
            best_a, best_s = float(a), s
    for a in np.arange(best_a - 1.0, best_a + 1.01, 0.1):
        s = score(float(a))
        if s > best_s:
            best_a, best_s = float(a), s
    return round(best_a, 2)


def rotate_small(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.05:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# ---------------------------------------------------------------- enhancement

def enhance(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven lighting, boost contrast, remove speckle noise."""
    k = max(15, (gray.shape[1] // 40) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    background = cv2.GaussianBlur(background, (0, 0), k / 4)
    flat = cv2.divide(gray, np.maximum(background, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = clahe.apply(flat)
    out = cv2.fastNlMeansDenoising(out, None, h=7, templateWindowSize=7, searchWindowSize=15) if out.size < 8_000_000 else cv2.medianBlur(out, 3)
    # push near-white paper to white
    out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
    return out


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink = 255, paper = 0."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 15)


# ---------------------------------------------------------------- pipeline

def normalize_page(img: np.ndarray, detect_boundary: bool = True, fix_orientation: bool = True,
                   deskew: bool = True) -> NormalizedPage:
    notes: list[str] = []
    page_detected = False
    if detect_boundary:
        quad = find_page_quad(img)
        if quad is not None:
            img = warp_quad(img, quad)
            page_detected = True
            notes.append("Paper edges detected and perspective corrected.")
    img = resize_to_width(img)
    rotation = 0
    if fix_orientation:
        rot, conf = detect_orientation(to_gray(img))
        if rot and conf >= 0.3:
            img = rotate90(img, rot)
            img = resize_to_width(img)
            rotation = rot
            notes.append(f"Page was rotated {rot}°; corrected.")
    skew = 0.0
    if deskew:
        skew = estimate_skew(to_gray(img))
        if abs(skew) >= 0.2:
            img = rotate_small(img, skew)
            notes.append(f"Deskewed by {skew:.1f}°.")
    gray = enhance(to_gray(img))
    return NormalizedPage(image=img, gray=gray, rotation=rotation, skew=skew, page_detected=page_detected, notes=notes)
