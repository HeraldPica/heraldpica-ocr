from __future__ import annotations

from copy import deepcopy

import pytest

from heraldpica_charset import Charset
from heraldpica_ocr.document import DocumentError, create_document
from heraldpica_ocr.layout import layout_boxes


def _fixture() -> dict:
    boxes = [
        {"id": "r0", "bbox": [160, 60, 200, 100]},
        {"id": "r1", "bbox": [160, 120, 200, 160]},
        {"id": "l0", "bbox": [40, 60, 80, 100]},
        {"id": "l1", "bbox": [40, 120, 80, 160]},
        {"id": "jz0", "bbox": [206, 70, 222, 150], "kind": "jiazhu"},
    ]
    layout = layout_boxes(boxes)
    reads = {"r0": {"char": "甲", "score": 0.9}, "r1": {"char": "乙", "score": 0.8},
             "l0": {"char": "丙", "score": 0.7}, "l1": {"char": "丁", "score": 0.6},
             "jz0": {"char": "注", "score": 0.5}}
    charset = Charset(characters=tuple("甲乙丙丁爲注"), id="charset@doc-test")
    return {"layout": layout, "reads": reads, "charset": charset, "boxes": boxes}


def _doc(fixture: dict | None = None):
    f = fixture or _fixture()
    return create_document(
        doc_id="doc:book-demo",
        page_id="book-demo/page-1",
        page_sequence=1,
        page_view="fixture-view",
        layout=f["layout"],
        reads=f["reads"],
        charset=f["charset"],
        source_image={"asset_id": "asset:image/demo/page-1@1", "width": 300, "height": 500},
        transforms=[],
        machine_id="model:ocr-rec/base-v1",
        created_at="2026-12-18T00:00:00Z",
    )


def _region_for(doc, source_box_id: str) -> str:
    return next(
        region["region_id"]
        for region in doc.to_dict()["regions"]
        if region.get("source_box_id") == source_box_id
    )


def test_page_document_retains_geometry_order_jiazhu_and_provenance() -> None:
    doc = _doc()
    payload = doc.to_dict()
    assert payload["source_image"]["asset_id"] == "asset:image/demo/page-1@1"
    assert payload["reading_order"]["jiazhu_insertion"] == "after-host-column"
    assert payload["text"] == "甲乙注丙丁"
    assert payload["body_text"] == "甲乙丙丁"
    assert "characters" not in payload["charset"]
    jz = next(region for region in payload["regions"] if region["region_id"].endswith("/j1_01"))
    assert jz["type"] == "jiazhu" and jz["parent_region_id"] == "col-1"
    assert payload["labels"][jz["region_id"]]["label"] == "注"
    assert payload["labels"][jz["region_id"]]["in_charset"] is True
    assert len(payload["revisions"]) == 1 and payload["revisions"][0]["actor_type"] == "machine"


def test_edit_then_undo_restores_text_geometry_order_and_keeps_audit_history() -> None:
    doc = _doc()
    original = doc.to_dict()
    target = _region_for(doc, "r0")
    edited = doc.edit(
        target, "乙", actor_id="reviewer-1", reason_code="ocr-error",
        evidence_refs=["adjudication:demo/1"], created_at="2026-12-18T00:01:00Z",
    )
    assert edited["revision_id"] == "revision:book-demo/page-1/r002"
    assert edited["supersedes"] == "revision:book-demo/page-1/r001"
    assert edited["before"]["label"]["label"] == "甲" and edited["before"]["source_revision"].endswith("r001")
    assert edited["after"]["label"]["label"] == "乙"
    assert doc.text() == "乙乙注丙丁"
    assert doc.to_dict()["regions"] == original["regions"]
    assert doc.to_dict()["reading_order"] == original["reading_order"]
    assert doc.to_dict()["source_image"] == original["source_image"]
    assert doc.get_label(target)["label"] == "乙"

    undone = doc.undo(created_at="2026-12-18T00:02:00Z")
    assert undone["operation"] == "undo" and undone["undoes"] == edited["revision_id"]
    assert undone["after"]["label"]["label"] == "甲"
    assert doc.text() == original["text"]
    assert doc.get_label(target)["label"] == "甲"
    assert doc.to_dict()["regions"] == original["regions"]
    assert doc.to_dict()["reading_order"] == original["reading_order"]
    assert doc.to_dict()["source_image"] == original["source_image"]
    history = doc.history()
    assert [entry["revision_id"].rsplit("/", 1)[-1] for entry in history] == ["r001", "r002", "r003"]
    assert history[0] == original["revisions"][0]
    assert history[1] == edited
    assert history[2] == undone
    with pytest.raises(DocumentError, match="nothing to undo"):
        doc.undo()


def test_variant_and_unencoded_labels_are_preserved() -> None:
    doc = _doc()
    target = _region_for(doc, "l1")
    doc.edit(target, "爲", actor_id="reviewer-1", reason_code="variant", variant_of="為")
    variant = doc.get_label(target)
    assert variant["decision"] == "accept" and variant["variant_of"] == "為"
    assert variant["in_charset"] is True
    doc.edit(
        target, "𠀀", actor_id="reviewer-2", reason_code="unencoded", placeholder="U+E000",
    )
    unencoded = doc.get_label(target)
    assert unencoded["decision"] == "unencoded" and unencoded["unencoded"] is True
    assert unencoded["in_charset"] is False and unencoded["registration_status"] == "pending-encoding"
    assert unencoded["placeholder"] == "U+E000" and unencoded["label"] == "𠀀"
    assert doc.to_dict()["labels"][target]["label"] == "𠀀"
    assert len(doc.history()) == 3


def test_invalid_edits_and_missing_inputs_are_rejected() -> None:
    doc = _doc()
    target = _region_for(doc, "r0")
    with pytest.raises(DocumentError, match="unknown"):
        doc.edit("missing", "甲", actor_id="x")
    with pytest.raises(DocumentError, match="actor_id"):
        doc.edit(target, "甲", actor_id="")
    with pytest.raises(DocumentError, match="reason_code"):
        doc.edit(target, "甲", actor_id="x", reason_code="made-up")
    with pytest.raises(DocumentError, match="placeholder"):
        doc.edit(target, "𠀀", actor_id="x")
    with pytest.raises(DocumentError, match="only character"):
        doc.edit("col-1", "甲", actor_id="x")
    f = _fixture()
    doc2 = create_document(
        doc_id="doc:d", page_id="p", layout=f["layout"], reads={"r0": "甲"},
        charset=f["charset"], source_image={"asset_id": "asset:image/demo/p@1", "width": 300, "height": 500},
    )
    missing = _region_for(doc2, "r1")
    assert doc2.get_label(missing)["decision"] == "reject" and doc2.get_label(missing)["label"] is None
