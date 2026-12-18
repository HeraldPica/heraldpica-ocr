from __future__ import annotations

import pytest

from heraldpica_ocr.column import column_model_status, recognize_column
from heraldpica_ocr.compose import compose_page
from heraldpica_ocr.layout import LayoutError, layout_boxes


def _micro_page() -> list[dict]:
    boxes = []
    # Right host column (read first), top to bottom.
    for index, y in enumerate((60, 120, 180)):
        boxes.append({"id": f"r{index}", "bbox": [160, y, 200, y + 40]})
    # Left column (read after the right host column and its annotations).
    for index, y in enumerate((60, 120, 180)):
        boxes.append({"id": f"l{index}", "bbox": [40, y, 80, y + 40]})
    # Double-line annotation to the right of the host column.
    boxes.append({"id": "jz-left", "bbox": [206, 85, 222, 165], "kind": "jiazhu"})
    boxes.append({"id": "jz-right", "bbox": [224, 85, 240, 165], "kind": "jiazhu"})
    return boxes


def test_double_column_page_with_jiazhu_and_shuffled_input() -> None:
    boxes = _micro_page()
    expected = layout_boxes(boxes)
    shuffled = [boxes[i] for i in (7, 2, 5, 0, 6, 4, 1, 3)]
    actual = layout_boxes(shuffled)
    assert actual == expected
    assert expected["reading_order"]["convention"] == "vertical-rl"
    assert expected["reading_order"]["jiazhu_insertion"] == "after-host-column"
    assert expected["reading_order"]["trained_layout_model"] is False
    assert [column["column_id"] for column in expected["columns"]] == ["col-1", "col-2"]
    assert expected["columns"][0]["body_ids"] == ["r0", "r1", "r2"]
    assert expected["columns"][1]["body_ids"] == ["l0", "l1", "l2"]
    order = [(region["source_box_id"], region["type"]) for region in expected["regions"]]
    assert order == [
        ("r0", "char-cell"), ("r1", "char-cell"), ("r2", "char-cell"),
        ("jz-right", "jiazhu"), ("jz-left", "jiazhu"),
        ("l0", "char-cell"), ("l1", "char-cell"), ("l2", "char-cell"),
    ]
    assert [region["reading_order"] for region in expected["regions"]] == list(range(1, 9))
    for region in expected["regions"]:
        if region["type"] == "jiazhu":
            assert region["parent_column_id"] == "col-1"
            assert region["parent_region_id"] == "col-1"


def test_compose_keeps_annotations_separate_and_reports_missing_reads() -> None:
    layout = layout_boxes(_micro_page())
    reads = {
        "r0": "甲", "r1": {"char": "乙", "decision": "accept"}, "r2": "丙",
        "jz-right": "注", "jz-left": "釋",
        "l0": "丁", "l1": {"char": None, "decision": "reject"}, "l2": "戊",
    }
    composed = compose_page(layout, {key: value for key, value in reads.items() if key != "l2"})
    assert composed["text"] == "甲乙丙注釋丁"
    assert composed["columns"][0]["body_text"] == "甲乙丙"
    assert [lane["text"] for lane in composed["columns"][0]["note_lanes"]] == ["注", "釋"]
    assert composed["columns"][1]["body_text"] == "丁"
    assert composed["missing_box_ids"] == ["l2"]
    assert composed["regions"][3]["type"] == "jiazhu"


def test_layout_rejects_empty_or_bad_parent_and_column_model_is_explicit_gap() -> None:
    with pytest.raises(LayoutError, match="empty"):
        layout_boxes([])
    with pytest.raises(LayoutError, match="body box"):
        layout_boxes([{"id": "j", "bbox": [10, 10, 20, 20], "kind": "jiazhu"}])
    with pytest.raises(LayoutError, match="parent_id"):
        layout_boxes([
            {"id": "b", "bbox": [10, 10, 30, 40]},
            {"id": "j", "bbox": [35, 10, 45, 40], "kind": "jiazhu", "parent_id": "missing"},
        ])
    status = column_model_status()
    assert status["trained_column_or_line_model"] is False and status["decoder"] is False
    with pytest.raises(NotImplementedError):
        recognize_column()
