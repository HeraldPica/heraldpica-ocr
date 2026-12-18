"""Coordinate validation, conversion and clipping shared by OCR stages."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


class GeometryError(ValueError):
    """Malformed or non-finite geometry."""


def normalize_xyxy(box: Sequence[float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise GeometryError("box must have four numbers: x0, y0, x1, y1")
    try:
        x0, y0, x1, y1 = (float(value) for value in box)
    except (TypeError, ValueError) as error:
        raise GeometryError(f"invalid box coordinates: {box!r}") from error
    if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
        raise GeometryError("box coordinates must be finite")
    if x1 <= x0 or y1 <= y0:
        raise GeometryError(f"box must have positive width and height: {box!r}")
    return x0, y0, x1, y1


def clip_xyxy(
    box: Sequence[float], width: int, height: int
) -> tuple[int, int, int, int] | None:
    x0, y0, x1, y1 = normalize_xyxy(box)
    left = max(0, min(int(width), int(round(x0))))
    top = max(0, min(int(height), int(round(y0))))
    right = max(0, min(int(width), int(round(x1))))
    bottom = max(0, min(int(height), int(round(y1))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def box_area(box: Sequence[float]) -> float:
    x0, y0, x1, y1 = normalize_xyxy(box)
    return (x1 - x0) * (y1 - y0)


def box_center(box: Sequence[float]) -> tuple[float, float]:
    x0, y0, x1, y1 = normalize_xyxy(box)
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    lx0, ly0, lx1, ly1 = normalize_xyxy(left)
    rx0, ry0, rx1, ry1 = normalize_xyxy(right)
    x0, y0 = max(lx0, rx0), max(ly0, ry0)
    x1, y1 = min(lx1, rx1), min(ly1, ry1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    union = (lx1 - lx0) * (ly1 - ly0) + (rx1 - rx0) * (ry1 - ry0) - intersection
    return intersection / union if union > 0 else 0.0


def xywh_to_xyxy(box: Sequence[float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise GeometryError("xywh box need four numbers")
    x, y, width, height = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x, y, width, height)) or width <= 0 or height <= 0:
        raise GeometryError("xywh width/height must be positive and finite")
    return x, y, x + width, y + height


def xyxy_to_xywh(box: Sequence[float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = normalize_xyxy(box)
    return x0, y0, x1 - x0, y1 - y0


def crop_region(gray: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Clip a box to the image and return a copy of the pixel region."""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2:
        raise GeometryError("gray image must be a 2-D numpy array")
    height, width = gray.shape
    clipped = clip_xyxy(box, width, height)
    if clipped is None:
        raise GeometryError(f"box does not overlap image of shape {gray.shape}")
    x0, y0, x1, y1 = clipped
    return np.ascontiguousarray(gray[y0:y1, x0:x1])
