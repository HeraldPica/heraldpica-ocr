"""Deterministic crop preparation shared byte-for-byte with the VLM crop path.

The area resampler is implemented in NumPy (rather than relying on cv2's
rounding) so OCR recognition and VLM visual encoding see identical 64x64
uint8 arrays for the same page and box.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SIZE = 64
PAGE_PAD = 0.06
RULING_MAX_WIDTH = 32
MIN_SIDE = 8
CANVAS_MARGIN = 1.12


def _weights(src_len: int, dst_len: int, index: int) -> tuple[int, int, np.ndarray]:
    low = index * src_len / dst_len
    high = (index + 1) * src_len / dst_len
    first = int(np.floor(low))
    last = int(np.ceil(high))
    positions = np.arange(first, last)
    coverage = np.minimum(positions + 1, high) - np.maximum(positions, low)
    return first, last, np.clip(coverage, 0.0, None)


def _resize_area(source: np.ndarray, size: int = SIZE) -> np.ndarray:
    source = np.asarray(source)
    src_h, src_w = source.shape
    work = source.astype(np.float64)
    vertical = np.zeros((size, src_w), dtype=np.float64)
    for y in range(size):
        first, last, weights = _weights(src_h, size, y)
        total = weights.sum()
        if total > 0:
            vertical[y] = (work[first:last] * weights[:, None]).sum(axis=0) / total
    output = np.zeros((size, size), dtype=np.float64)
    for x in range(size):
        first, last, weights = _weights(src_w, size, x)
        total = weights.sum()
        if total > 0:
            output[:, x] = (vertical[:, first:last] * weights).sum(axis=1) / total
    return np.clip(np.rint(output), 0, 255).astype(np.uint8)


def _otsu_threshold(crop: np.ndarray) -> int:
    histogram = np.bincount(crop.ravel(), minlength=256).astype(np.float64)
    total = histogram.sum()
    omega = np.cumsum(histogram) / total
    mu = np.cumsum(histogram * np.arange(256)) / total
    denominator = omega * (1.0 - omega)
    denominator[denominator == 0] = 1e-12
    between = (mu[-1] * omega - mu) ** 2 / denominator
    return int(np.argmax(between))


def normalise(gray: np.ndarray) -> np.ndarray:
    """Deterministic 2nd-98th percentile stretch from the legacy ingest path."""
    values = np.asarray(gray)
    if values.ndim != 2:
        raise ValueError("gray image must be 2-D")
    low, high = np.percentile(values, 2), np.percentile(values, 98)
    if high - low < 4:
        return values.astype(np.uint8, copy=False)
    stretched = (values.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def prepare(
    gray: np.ndarray,
    box: Sequence[int],
    *,
    page_pad: float = PAGE_PAD,
    ruling_max_width: int = RULING_MAX_WIDTH,
) -> np.ndarray | None:
    """Crop, trim to ink, pad square, and resize a page box to 64x64.

    This ports ``heraldglyph.databuild.ingest.prepare`` without changing the
    parameters that affect training/inference parity.  ``None`` means the
    region is blank, geometrically implausible, or ink proportion is outside
    the accepted range; callers must count it as a failed preparation.
    """
    if not isinstance(gray, np.ndarray) or gray.ndim != 2:
        raise ValueError("gray image must be a 2-D numpy array")
    if len(box) != 4:
        raise ValueError("box must contain x0, y0, x1, y1")
    height, width = gray.shape
    x0, y0, x1, y1 = (int(value) for value in box)
    if min(x1 - x0, y1 - y0) < ruling_max_width // 4:
        return None
    pad_x = int((x1 - x0) * page_pad)
    pad_y = int((y1 - y0) * page_pad)
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = gray[y0:y1, x0:x1]
    threshold = _otsu_threshold(crop)
    ink = crop <= threshold
    if ink.mean() < 0.02 or ink.mean() > 0.75:
        return None
    rows = np.where(ink.any(axis=1))[0]
    columns = np.where(ink.any(axis=0))[0]
    if not len(rows) or not len(columns):
        return None
    tight = crop[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    if max(tight.shape) < MIN_SIDE or max(tight.shape) > 4 * min(tight.shape):
        return None
    side = int(max(tight.shape) * CANVAS_MARGIN)
    canvas = np.full((side, side), 255, dtype=np.uint8)
    top = (side - tight.shape[0]) // 2
    left = (side - tight.shape[1]) // 2
    canvas[top : top + tight.shape[0], left : left + tight.shape[1]] = tight
    return _resize_area(canvas, SIZE)
