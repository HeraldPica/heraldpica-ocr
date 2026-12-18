from __future__ import annotations

import numpy as np
import pytest

from heraldpica_ocr.detect import DetectionError, detector_status, normalize_detections
from heraldpica_ocr.geometry import (
    GeometryError,
    box_iou,
    clip_xyxy,
    crop_region,
    normalize_xyxy,
    xywh_to_xyxy,
    xyxy_to_xywh,
)


def test_box_conversions_and_clipping_preserve_geometry() -> None:
    assert normalize_xyxy([1, 2, 3, 4]) == (1.0, 2.0, 3.0, 4.0)
    assert xywh_to_xyxy([1, 2, 3, 4]) == (1.0, 2.0, 4.0, 6.0)
    assert xyxy_to_xywh(xywh_to_xyxy([1, 2, 3, 4])) == (1.0, 2.0, 3.0, 4.0)
    assert clip_xyxy([-3, -2, 5, 7], 4, 6) == (0, 0, 4, 6)
    assert clip_xyxy([10, 10, 12, 12], 4, 6) is None
    assert box_iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(1 / 3)
    for bad in ([1, 2, 3], [3, 2, 3, 4], [0, 0, float("nan"), 1]):
        with pytest.raises(GeometryError):
            normalize_xyxy(bad)


def test_crop_region_is_a_copy_of_clipped_pixels() -> None:
    gray = np.arange(20).reshape(4, 5).astype(np.uint8)
    cropped = crop_region(gray, [2, 1, 9, 3])
    assert cropped.shape == (2, 3)
    assert np.array_equal(cropped, gray[1:3, 2:5])
    cropped[0, 0] = 0
    assert gray[1, 2] == 7
    with pytest.raises(GeometryError):
        crop_region(gray, [10, 10, 12, 12])


def test_detection_normalization_is_order_preserving_and_validates_ids() -> None:
    raw = [
        {"bbox": [10, 20, 30, 40], "id": "b"},
        {"box": [0, 0, 5, 5], "id": "a", "kind": "jiazhu", "parent_id": "b"},
    ]
    normalized = normalize_detections(raw)
    assert [item["id"] for item in normalized] == ["b", "a"]
    assert normalized[1]["parent_id"] == "b" and normalized[1]["kind"] == "jiazhu"
    with pytest.raises(DetectionError, match="duplicate"):
        normalize_detections([{"id": "x", "bbox": [0, 0, 1, 1]}, {"id": "x", "bbox": [0, 0, 1, 1]}])
    status = detector_status()
    assert status["learned_detector_adapter"] == "not_migrated" and status["weights_verified"] is False
