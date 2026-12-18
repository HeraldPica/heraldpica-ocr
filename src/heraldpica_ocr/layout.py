"""Pure geometry reading order for vertical pages, including attached jiazhu.

This module is a rule-based layout entry.  It does not claim to be a learned
column or line recognizer.  Output is invariant to the input detection order.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any, Iterable

from .detect import DetectionError, normalize_detections


class LayoutError(ValueError):
    """Page geometry cannot be laid out under the requested convention."""


def _cx(box: dict[str, Any]) -> float:
    return (box["bbox"][0] + box["bbox"][2]) / 2.0


def _cy(box: dict[str, Any]) -> float:
    return (box["bbox"][1] + box["bbox"][3]) / 2.0


def _width(box: dict[str, Any]) -> float:
    return box["bbox"][2] - box["bbox"][0]


def _height(box: dict[str, Any]) -> float:
    return box["bbox"][3] - box["bbox"][1]


def _union(boxes: list[dict[str, Any]]) -> list[float]:
    return [
        min(box["bbox"][0] for box in boxes),
        min(box["bbox"][1] for box in boxes),
        max(box["bbox"][2] for box in boxes),
        max(box["bbox"][3] for box in boxes),
    ]


def _cluster_by_x(
    boxes: list[dict[str, Any]], tolerance: float
) -> list[list[dict[str, Any]]]:
    ordered = sorted(boxes, key=lambda box: (_cx(box), _cy(box), box["id"]))
    clusters: list[list[dict[str, Any]]] = []
    for box in ordered:
        if not clusters:
            clusters.append([box])
            continue
        cluster = clusters[-1]
        mean_x = sum(_cx(item) for item in cluster) / len(cluster)
        if _cx(box) - mean_x > tolerance:
            clusters.append([box])
        else:
            cluster.append(box)
    return clusters


def layout_boxes(
    raw_boxes: Iterable[Any],
    *,
    convention: str = "vertical-rl",
    tolerance_ratio: float = 0.55,
) -> dict[str, Any]:
    """Group boxes into right-to-left vertical columns and top-to-bottom glyphs.

    Detection order is irrelevant: all sorting keys derive from geometry and
    stable ids.  ``kind="jiazhu"`` boxes are attached to a host column (via
    ``parent_id`` naming a body box, or nearest horizontal column) and are
    emitted after that host column, never merged into its body character flow.
    """
    if convention != "vertical-rl":
        raise LayoutError("only vertical-rl geometry is implemented without a trained order model")
    boxes = normalize_detections(raw_boxes)
    if not boxes:
        raise LayoutError("cannot lay out an empty box list")
    body = [box for box in boxes if box["kind"] == "body"]
    annotations = [box for box in boxes if box["kind"] == "jiazhu"]
    if not body:
        raise LayoutError("layout needs at least one body box")
    median_width = float(median(_width(box) for box in body))
    body_clusters = _cluster_by_x(body, max(1.0, median_width * tolerance_ratio))
    for cluster in body_clusters:
        cluster.sort(key=lambda box: (_cy(box), _cx(box), box["id"]))
    body_clusters.sort(
        key=lambda cluster: (
            -sum(_cx(box) for box in cluster) / len(cluster),
            sum(_cx(box) for box in cluster) / len(cluster),
            cluster[0]["id"],
        )
    )
    columns: list[dict[str, Any]] = []
    body_to_column: dict[str, int] = {}
    for index, cluster in enumerate(body_clusters):
        column_id = f"col-{index + 1}"
        columns.append(
            {
                "column_id": column_id,
                "bbox": _union(cluster),
                "body_boxes": cluster,
                "jiazhu_lanes": [],
            }
        )
        for box in cluster:
            body_to_column[box["id"]] = index

    def column_xrange(index: int) -> tuple[float, float]:
        column = columns[index]
        return column["bbox"][0], column["bbox"][2]

    attached: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        parent_id = annotation.get("parent_id")
        if parent_id is not None:
            if parent_id not in body_to_column:
                raise LayoutError(
                    f"jiazhu {annotation['id']} parent_id {parent_id!r} does not name a body box"
                )
            host_index = body_to_column[parent_id]
        else:
            cx = _cx(annotation)
            host_index = min(
                range(len(columns)),
                key=lambda index: (
                    max(column_xrange(index)[0] - cx, 0.0, cx - column_xrange(index)[1]),
                    abs(cx - (column_xrange(index)[0] + column_xrange(index)[1]) / 2.0),
                    index,
                ),
            )
        attached[host_index].append(annotation)
    if annotations:
        median_jz_width = float(median(_width(box) for box in annotations))
    else:
        median_jz_width = 0.0
    for host_index, items in attached.items():
        lanes = _cluster_by_x(items, max(0.5, median_jz_width * 0.35))
        for lane in lanes:
            lane.sort(key=lambda box: (_cy(box), _cx(box), box["id"]))
        lanes.sort(
            key=lambda lane: (
                -sum(_cx(box) for box in lane) / len(lane),
                lane[0]["id"],
            )
        )
        columns[host_index]["jiazhu_lanes"] = lanes

    regions: list[dict[str, Any]] = []
    order_index = 0
    for column in columns:
        column_id = column["column_id"]
        column["body_ids"] = [box["id"] for box in column["body_boxes"]]
        column["jiazhu_ids"] = [
            box["id"] for lane in column["jiazhu_lanes"] for box in lane
        ]
        for box in column["body_boxes"]:
            order_index += 1
            regions.append(
                {
                    "region_id": f"{column_id}/b{len([r for r in regions if r['column_id'] == column_id]) + 1:03d}",
                    "source_box_id": box["id"],
                    "type": "char-cell",
                    "parent_region_id": column_id,
                    "parent_column_id": column_id,
                    "column_id": column_id,
                    "bbox": list(box["bbox"]),
                    "reading_order": order_index,
                }
            )
        for lane_index, lane in enumerate(column["jiazhu_lanes"]):
            for position, box in enumerate(lane, 1):
                order_index += 1
                regions.append(
                    {
                        "region_id": f"{column_id}/j{lane_index + 1}_{position:02d}",
                        "source_box_id": box["id"],
                        "type": "jiazhu",
                        "parent_region_id": column_id,
                        "parent_column_id": column_id,
                        "column_id": column_id,
                        "lane_index": lane_index,
                        "bbox": list(box["bbox"]),
                        "reading_order": order_index,
                    }
                )
        column.pop("body_boxes")
        column.pop("jiazhu_lanes")
        column["reading_order"] = columns.index(column) + 1
    return {
        "schema_version": "heraldpica-ocr-layout-v1",
        "reading_order": {
            "convention": convention,
            "jiazhu_insertion": "after-host-column" if annotations else None,
            "order_source": "rule-geometry",
            "trained_layout_model": False,
            "order_revision": None,
        },
        "columns": columns,
        "regions": regions,
        "source_count": len(boxes),
        "unattached_jiazhu": 0,
    }
