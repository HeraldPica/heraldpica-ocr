"""Detection result normalization and an explicit gap report for learned detectors.

No detector weight is bundled or silently loaded here.  A verified local
detector asset can be supplied by a caller through the generic normalized
box contract; a specific learned detector adapter is intentionally not
claimed until its weights and training provenance are verified.
"""
from __future__ import annotations

from typing import Any, Iterable

from .geometry import GeometryError, normalize_xyxy


class DetectionError(ValueError):
    """Malformed detection record."""


def normalize_detections(raw_detections: Iterable[Any]) -> list[dict[str, Any]]:
    """Validate raw boxes without relying on or inventing an input order.

    Accepted shapes: ``{"bbox": [x0,y0,x1,y1], "id": ..., "kind": ...}``,
    ``{"box": ...}`` or an iterable of 4-number boxes.  Missing ids receive
    stable positional ids; duplicate non-empty ids are rejected.  Geometry is
    preserved; the consumer layout must sort geometrically.
    """
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_detections):
        if isinstance(raw, dict):
            box = raw.get("bbox", raw.get("box"))
            box_id = raw.get("id", f"det-{index:05d}")
            kind = raw.get("kind", raw.get("role", "body"))
            score = raw.get("score")
            if not isinstance(box_id, str) or not box_id:
                raise DetectionError(f"detection {index} has invalid id")
            if box_id in seen:
                raise DetectionError(f"duplicate detection id: {box_id}")
            if kind not in {"body", "jiazhu"}:
                raise DetectionError(f"detection {box_id} has unknown kind {kind!r}")
            item: dict[str, Any] = {"id": box_id, "kind": kind}
            if score is not None:
                item["score"] = float(score)
            parent = raw.get("parent_id")
            if parent is not None:
                if not isinstance(parent, str) or not parent:
                    raise DetectionError(f"detection {box_id} has invalid parent_id")
                item["parent_id"] = parent
        else:
            box = raw
            box_id = f"det-{index:05d}"
            item = {"id": box_id, "kind": "body"}
        try:
            x0, y0, x1, y1 = normalize_xyxy(box)
        except (GeometryError, TypeError) as error:
            raise DetectionError(f"detection {index}: {error}") from error
        if box_id in seen:
            raise DetectionError(f"duplicate detection id: {box_id}")
        seen.add(box_id)
        item["bbox"] = [x0, y0, x1, y1]
        normalized.append(item)
    return normalized


def detector_status() -> dict[str, Any]:
    """Report the local detector gap instead of pretending rule sorting is a model."""
    return {
        "entry": "normalize_detections",
        "learned_detector_adapter": "not_migrated",
        "weights_verified": False,
        "reason": "No verified production single-character detector weight has been selected for this repository yet; geometry-only layout is available through layout.layout_boxes.",
        "what_is_not_claimed": "box ordering or projection grouping is not a trained detector or column recognizer",
    }
