"""Register student pages onto confirmed template pages.

Teacher-confirmed answer regions live in template coordinates. Each student
page is matched to a template page with ORB features + RANSAC homography and
warped into template space, so the same regions apply to every copy. This is
what makes Gradify robust to photos taken at an angle, shifted scans and
pages uploaded out of order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

WORK_W = 1000  # features are computed at this width for speed


@dataclass
class Features:
    kps: list
    desc: Optional[np.ndarray]
    scale: float
    shape: tuple[int, int]


@dataclass
class Alignment:
    template_index: int
    H: Optional[np.ndarray]  # maps student full-res -> template full-res
    inliers: int
    inlier_ratio: float
    reproj_error: float
    method: str  # orb | resize
    confidence: float  # 0..1


_orb = None


def _get_orb():
    global _orb
    if _orb is None:
        _orb = cv2.ORB_create(nfeatures=5000, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    return _orb


def features(gray: np.ndarray) -> Features:
    h, w = gray.shape[:2]
    s = WORK_W / float(w)
    small = cv2.resize(gray, (WORK_W, int(round(h * s))), interpolation=cv2.INTER_AREA)
    kps, desc = _get_orb().detectAndCompute(small, None)
    return Features(kps, desc, s, (h, w))


def _match(a: Features, b: Features) -> tuple[Optional[np.ndarray], int, float, float]:
    """Homography mapping a (student) -> b (template) in full-res coords."""
    if a.desc is None or b.desc is None or len(a.kps) < 20 or len(b.kps) < 20:
        return None, 0, 0.0, 1e9
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = bf.knnMatch(a.desc, b.desc, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.78 * rest[0].distance]
    if len(good) < 15:
        return None, len(good), 0.0, 1e9
    src = np.float32([a.kps[m.queryIdx].pt for m in good]) / a.scale
    dst = np.float32([b.kps[m.trainIdx].pt for m in good]) / b.scale
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0 / b.scale, maxIters=4000, confidence=0.995)
    if H is None or mask is None:
        return None, 0, 0.0, 1e9
    inl = mask.ravel().astype(bool)
    n_in = int(inl.sum())
    proj = cv2.perspectiveTransform(src[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.sqrt(((proj - dst[inl]) ** 2).sum(1)).mean()) if n_in else 1e9
    return H, n_in, n_in / float(len(good)), err


def _sane(H: np.ndarray, shape: tuple[int, int]) -> bool:
    h, w = shape
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    t = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    area = cv2.contourArea(t.astype(np.float32))
    if not cv2.isContourConvex(t.astype(np.int32).reshape(-1, 1, 2)):
        return False
    ratio = area / float(w * h)
    return 0.4 < ratio < 2.5


def align_page(student_gray: np.ndarray, template_feats: list[Features],
               candidates: Optional[list[int]] = None, sfeat: Optional[Features] = None) -> Alignment:
    """Find which template page a student page is and how to warp it."""
    sfeat = sfeat or features(student_gray)
    best: Optional[Alignment] = None
    idxs = candidates if candidates is not None else range(len(template_feats))
    for i in idxs:
        H, n_in, ratio, err = _match(sfeat, template_feats[i])
        if H is None or not _sane(H, template_feats[i].shape):
            continue
        conf = float(np.clip((n_in - 25) / 175.0, 0, 1) * np.clip(1.5 - err / 4.0, 0, 1))
        a = Alignment(i, H, n_in, ratio, err, "orb", conf)
        if best is None or a.inliers > best.inliers:
            best = a
    if best is not None and best.inliers >= 25:
        return best
    # Fallback: same page proportions -> simple resize; low confidence.
    sh, sw = student_gray.shape
    i0 = (list(idxs) or [0])[0]
    th, tw = template_feats[i0].shape
    if abs(sh / sw - th / tw) < 0.04:
        S = np.array([[tw / sw, 0, 0], [0, th / sh, 0], [0, 0, 1]], np.float64)
        return Alignment(i0, S, best.inliers if best else 0, 0.0, 0.0, "resize", 0.15)
    return Alignment(i0, None, best.inliers if best else 0, 0.0, 1e9, "failed", 0.0)


def warp_to_template(student: np.ndarray, H: np.ndarray, template_shape: tuple[int, int]) -> np.ndarray:
    th, tw = template_shape
    border = 255 if student.ndim == 2 else (255, 255, 255)
    return cv2.warpPerspective(student, H, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def assign_pages(student_feats: list[Features], template_feats: list[Features]) -> list[Alignment]:
    """Align every student page; results keep student page order."""
    return [align_page(np.zeros(f.shape, np.uint8), template_feats, sfeat=f) for f in student_feats]
