from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from heraldpica_charset import Charset
from heraldpica_ocr.document import (
    DOCUMENT_SCHEMA_VERSION,
    LEGACY_DOCUMENT_SCHEMA_VERSION,
    DocumentError,
    PageDocument,
    create_document,
)
from heraldpica_ocr.layout import layout_boxes


def _charset() -> Charset:
    return Charset(characters=tuple("甲乙丙丁爲注"), id="charset@doc-serialization")


def _document() -> PageDocument:
    boxes = [
        {"id": "r0", "bbox": [160, 60, 200, 100]},
        {"id": "r1", "bbox": [160, 120, 200, 160]},
        {"id": "l0", "bbox": [40, 60, 80, 100]},
        {"id": "l1", "bbox": [40, 120, 80, 160]},
        {"id": "jz0", "bbox": [206, 70, 222, 150], "kind": "jiazhu"},
    ]
    reads = {
        "r0": {"char": "甲", "score": 0.9},
        "r1": {"char": "乙", "score": 0.8},
        "l0": {"char": "丙", "score": 0.7},
        "l1": {"char": "丁", "score": 0.6},
        "jz0": {"char": "注", "score": 0.5},
    }
    return create_document(
        doc_id="doc:book-demo",
        page_id="book-demo/page-1",
        page_sequence=1,
        page_view="fixture-view",
        layout=layout_boxes(boxes),
        reads=reads,
        charset=_charset(),
        source_image={"asset_id": "asset:image/demo/page-1@1", "width": 300, "height": 500},
        transforms=[{"name": "identity", "status": "exact"}],
        machine_id="model:ocr-rec/base-v1",
        created_at="2026-12-18T00:00:00Z",
    )


def _region(doc: PageDocument, source_box_id: str) -> str:
    return next(
        region["region_id"]
        for region in doc.to_dict()["regions"]
        if region.get("source_box_id") == source_box_id
    )


def test_v2_roundtrip_restores_history_undo_state_charset_and_provenance(tmp_path: Path) -> None:
    doc = _document()
    original = doc.to_dict()
    target = _region(doc, "r0")
    edited = doc.edit(
        target, "乙", actor_id="reviewer-1", reason_code="ocr-error",
        evidence_refs=["adjudication:demo/1"], created_at="2026-12-18T00:01:00Z",
    )
    payload = json.loads(doc.to_json())
    assert payload["schema_version"] == DOCUMENT_SCHEMA_VERSION
    assert payload["machine_id"] == "model:ocr-rec/base-v1"
    assert payload["charset_snapshot"]["digest"] == payload["charset"]["digest"]
    assert payload["charset_snapshot"]["characters"] == list("甲乙丙丁爲注")
    assert len(payload["undo_stack"]) == 1

    reopened = PageDocument.from_dict(payload)
    assert reopened.to_dict() == payload
    assert reopened.machine_id == doc.machine_id
    assert reopened.history() == doc.history() and reopened.history()[1] == edited
    assert reopened.text() == doc.text() and reopened.text() == "乙乙注丙丁"
    assert reopened.charset == original["charset"]
    assert reopened.to_dict()["charset_snapshot"]["characters"] == list(_charset().characters)
    assert reopened.get_label(target)["label"] == "乙" and reopened.get_label(target)["in_charset"] is True
    assert reopened.to_dict()["revisions"][0] == original["revisions"][0]
    assert reopened.to_dict()["source_image"] == original["source_image"]
    assert reopened.to_dict()["transforms"] == original["transforms"]

    saved = reopened.save(tmp_path / "saved" / "page.json")
    loaded = PageDocument.load(saved)
    assert loaded.to_dict() == payload
    assert json.loads(saved.read_text(encoding="utf-8"))["schema_version"] == DOCUMENT_SCHEMA_VERSION

    # Charset membership is still enforced after reopening without an external charset.
    membership_check = PageDocument.from_dict(payload)
    other = _region(membership_check, "l1")
    with pytest.raises(DocumentError, match="placeholder"):
        membership_check.edit(other, "𠀀", actor_id="reviewer-2")
    variant_only = membership_check.edit(other, "爲", actor_id="reviewer-2", variant_of="為")
    assert membership_check.get_label(other)["in_charset"] is True and variant_only["target"] == other

    # The original pending edit can now be undone in the reopened object.
    undone = loaded.undo(created_at="2026-12-18T00:02:00Z")
    assert undone["undoes"] == edited["revision_id"]
    assert undone["after"]["label"]["label"] == "甲"
    assert loaded.get_label(target)["label"] == "甲"
    assert loaded.to_dict()["text"] == "甲乙注丙丁"
    assert loaded.history()[0] == original["revisions"][0]
    assert loaded.to_dict()["charset"] == original["charset"]
    assert loaded.to_dict()["source_image"] == original["source_image"]
    with pytest.raises(DocumentError, match="nothing to undo"):
        loaded.undo()


def test_partial_undo_then_roundtrip_and_remaining_undo(tmp_path: Path) -> None:
    doc = _document()
    target_a, target_b = _region(doc, "r0"), _region(doc, "l1")
    doc.edit(target_a, "乙", actor_id="rev-a", created_at="2026-12-18T00:01:00Z")
    doc.edit(target_b, "甲", actor_id="rev-b", created_at="2026-12-18T00:02:00Z")
    doc.undo(created_at="2026-12-18T00:03:00Z")
    assert doc.to_dict()["text"] == "乙乙注丙丁"
    saved = doc.save(tmp_path / "partial.json")
    reopened = PageDocument.load(saved)
    assert reopened.to_dict() == doc.to_dict()
    assert len(reopened.to_dict()["undo_stack"]) == 1
    reopened.undo(created_at="2026-12-18T00:04:00Z")
    assert reopened.text() == "甲乙注丙丁"
    assert reopened.history()[0] == _document().history()[0]
    with pytest.raises(DocumentError, match="nothing to undo"):
        reopened.undo()


def test_cross_process_save_close_reopen_edit_then_undo(tmp_path: Path) -> None:
    source = _document()
    doc_path = source.save(tmp_path / "cross-process.json")
    repo_root = Path(__file__).resolve().parents[1]
    charset_src = repo_root.parent / "heraldpica-charset" / "src"
    ocr_src = repo_root / "src"
    import os
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{charset_src};{ocr_src}"
    env["PYTHONUTF8"] = "1"

    edit_code = (
        "import json,sys\n"
        "from heraldpica_ocr.document import PageDocument,DocumentError\n"
        "p=sys.argv[1]\n"
        "doc=PageDocument.load(p)\n"
        "rid=next(r['region_id'] for r in doc.to_dict()['regions'] if r.get('source_box_id')=='r0')\n"
        "other=next(r['region_id'] for r in doc.to_dict()['regions'] if r.get('source_box_id')=='l1')\n"
        "try:\n"
        "    doc.edit(other,'𠀀',actor_id='proc-2')\n"
        "    raise AssertionError('out-of-charset edit was not refused')\n"
        "except DocumentError:\n"
        "    pass\n"
        "doc.edit(rid,'乙',actor_id='proc-2',created_at='2026-12-18T01:00:00Z')\n"
        "doc.save(p)\n"
        "print(json.dumps({'history':len(doc.history()),'undo_stack':len(doc.to_dict()['undo_stack']),'text':doc.text()},ensure_ascii=True))\n"
    )
    edited = subprocess.run(
        [sys.executable, "-B", "-c", edit_code, str(doc_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
    )
    assert edited.returncode == 0, edited.stderr
    assert json.loads(edited.stdout.strip().splitlines()[-1]) == {
        "history": 2, "undo_stack": 1, "text": "乙乙注丙丁",
    }

    undo_code = (
        "import json,sys\n"
        "from heraldpica_ocr.document import PageDocument\n"
        "doc=PageDocument.load(sys.argv[1])\n"
        "assert len(doc.history())==2 and len(doc.to_dict()['undo_stack'])==1\n"
        "r=doc.undo(created_at='2026-12-18T02:00:00Z')\n"
        "assert r['operation']=='undo' and r['undoes'].endswith('/r002')\n"
        "assert doc.text()=='甲乙注丙丁' and len(doc.history())==3\n"
        "assert doc.to_dict()['undo_stack']==[]\n"
        "doc.save(sys.argv[1])\n"
        "print(json.dumps({'history':len(doc.history()),'text':doc.text()},ensure_ascii=True))\n"
    )
    undone = subprocess.run(
        [sys.executable, "-B", "-c", undo_code, str(doc_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
    )
    assert undone.returncode == 0, undone.stderr
    assert json.loads(undone.stdout.strip().splitlines()[-1]) == {"history": 3, "text": "甲乙注丙丁"}

    final = PageDocument.load(doc_path)
    original = source.to_dict()
    assert final.text() == original["text"]
    assert final.to_dict()["regions"] == original["regions"]
    assert final.to_dict()["reading_order"] == original["reading_order"]
    assert final.to_dict()["source_image"] == original["source_image"]
    assert final.to_dict()["transforms"] == original["transforms"]
    assert final.to_dict()["charset"] == original["charset"]
    assert final.history()[0] == original["revisions"][0]
    assert [item["operation"] for item in final.history()] == ["machine", "edit", "undo"]
    assert final.to_dict()["undo_stack"] == []


def test_legacy_v1_payload_without_new_fields_reconstructs_undo_state() -> None:
    doc = _document()
    target = _region(doc, "r0")
    doc.edit(target, "乙", actor_id="legacy-reviewer", created_at="2026-12-18T00:01:00Z")
    v2 = doc.to_dict()
    v1 = deepcopy(v2)
    v1["schema_version"] = LEGACY_DOCUMENT_SCHEMA_VERSION
    for field in ("machine_id", "undo_stack", "charset_snapshot"):
        v1.pop(field, None)
    reopened = PageDocument.from_dict(v1, charset=_charset())
    assert reopened.to_dict()["schema_version"] == DOCUMENT_SCHEMA_VERSION
    assert reopened.to_dict()["undo_stack"] == v2["undo_stack"]
    reopened.undo(created_at="2026-12-18T00:02:00Z")
    assert reopened.text() == "甲乙注丙丁"
    with pytest.raises(DocumentError, match="nothing to undo"):
        reopened.undo()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda p: p.update({"schema_version": "heraldpica-ocr-document-v99"}), "unsupported document schema"),
        (lambda p: p["charset_snapshot"].update({"digest": "0" * 16}), "digest does not match"),
        (lambda p: p["charset_snapshot"].pop("characters"), "characters must be a list"),
        (lambda p: p.pop("charset_snapshot"), "charset snapshot is missing"),
        (lambda p: p.update({"charset_snapshot_status": "unknown"}), "charset_snapshot_status"),
        (lambda p: p.pop("charset_snapshot_status"), "charset_snapshot_status"),
        (lambda p: p["revisions"][1].update({"supersedes": "revision:wrong/r999"}), "supersedes"),
        (lambda p: p.update({"current_revision": "revision:book-demo/page-1/r099"}), "current_revision"),
        (lambda p: p["revisions"][2].update({"undoes": "revision:book-demo/page-1/r099"}), "undoes"),
        (lambda p: p["revisions"][1]["after"].update({"text": "错文字"}), "after.text"),
        (lambda p: p["undo_stack"][0]["state"].update({"text": "错文字"}), "undo_stack"),
        (lambda p: p.update({"text": "错文字"}), "document text disagrees"),
        (lambda p: next(r for r in p["regions"] if r.get("source_box_id") == "r0").update({"parent_column_id": "col-missing"}), "parent_column_id"),
        (lambda p: p["labels"][next(iter(p["labels"]))].update({"in_charset": False}), "in_charset"),
        (lambda p: p.pop("machine_id"), "machine_id"),
    ],
)
def test_corrupt_payloads_fail_explicitly_not_silently(mutation, message: str) -> None:
    doc = _document()
    target = _region(doc, "r0")
    doc.edit(target, "乙", actor_id="rev", created_at="2026-12-18T00:01:00Z")
    doc.undo(created_at="2026-12-18T00:02:00Z")
    # Add one pending edit so undo_stack and its state exist in the payload.
    doc.edit(target, "乙", actor_id="rev-2", created_at="2026-12-18T00:03:00Z")
    payload = doc.to_dict()
    mutation(payload)
    with pytest.raises(DocumentError, match=message):
        PageDocument.from_dict(payload)


def test_explicit_charset_mismatch_and_bad_file_io_fail_explicitly(tmp_path: Path) -> None:
    doc = _document()
    wrong = Charset(characters=tuple("甲乙丙丁爲注"), id="charset@other")
    with pytest.raises(DocumentError, match="explicit charset"):
        PageDocument.from_dict(doc.to_dict(), charset=wrong)
    target = _region(doc, "r0")
    doc.edit(target, "乙", actor_id="rev")
    payload = doc.to_dict()
    payload["undo_stack"] = []
    with pytest.raises(DocumentError, match="undo_stack"):
        PageDocument.from_dict(payload)

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(DocumentError, match="invalid document JSON"):
        PageDocument.load(bad_file)
    with pytest.raises(DocumentError, match="cannot read document"):
        PageDocument.load(tmp_path / "missing.json")
    with pytest.raises(DocumentError, match="directory"):
        doc.save(tmp_path)
