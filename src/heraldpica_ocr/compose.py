"""Content composition from layout order and per-box recognition reads."""
from __future__ import annotations

from typing import Any, Mapping


def _label(reads: Mapping[str, Any], source_box_id: str) -> tuple[str | None, bool]:
    if source_box_id not in reads:
        return None, False
    value = reads[source_box_id]
    if isinstance(value, str):
        return value, True
    if isinstance(value, dict):
        if value.get("decision", "accept") == "reject":
            return None, True
        char = value.get("char")
        return (char if isinstance(char, str) else None), True
    raise ValueError(f"read for {source_box_id} must be a string or mapping")


def compose_page(layout: dict[str, Any], reads: Mapping[str, Any]) -> dict[str, Any]:
    """Compose body and attached annotations separately from geometry.

    Missing reads are explicitly listed; they are not silently replaced with
    a guessed character.  Full ``text`` follows layout reading order, where
    each annotation lane comes after its host column.
    """
    regions = sorted(layout["regions"], key=lambda region: region["reading_order"])
    region_values: list[dict[str, Any]] = []
    missing: list[str] = []
    column_order: list[str] = [column["column_id"] for column in layout["columns"]]
    columns: dict[str, dict[str, Any]] = {
        column_id: {"column_id": column_id, "body_text": "", "note_lanes": [], "missing_box_ids": []}
        for column_id in column_order
    }
    note_lane_map: dict[tuple[str, int], list[str]] = {}
    for region in regions:
        source_id = region["source_box_id"]
        char, present = _label(reads, source_id)
        if not present:
            missing.append(source_id)
        if char:
            if region["type"] == "char-cell":
                columns[region["column_id"]]["body_text"] += char
            else:
                key = (region["column_id"], int(region.get("lane_index", 0)))
                note_lane_map.setdefault(key, []).append(char)
        else:
            columns[region["column_id"]]["missing_box_ids"].append(source_id)
        region_values.append(
            {
                "region_id": region["region_id"],
                "source_box_id": source_id,
                "type": region["type"],
                "reading_order": region["reading_order"],
                "text": char,
                "present": present,
            }
        )
    for (column_id, lane_index), pieces in sorted(note_lane_map.items()):
        column = columns[column_id]
        lane_text = "".join(pieces)
        column["note_lanes"].append({"lane_index": lane_index, "text": lane_text})
    column_rows = []
    for column_id in column_order:
        column = columns[column_id]
        notes_text = "".join(lane["text"] for lane in column["note_lanes"])
        column_rows.append({**column, "text": column["body_text"] + notes_text})
    full_text = "".join(column["text"] for column in column_rows)
    return {
        "text": full_text,
        "columns": column_rows,
        "regions": region_values,
        "missing_box_ids": missing,
        "jiazhu_separate_from_body": True,
    }
