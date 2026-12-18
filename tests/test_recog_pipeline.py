from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from heraldpica_charset import Charset, write_charset
from heraldpica_ocr.recog.dataset import load_records
from heraldpica_ocr.recog.evaluation import evaluate_records
from heraldpica_ocr.recog.inference import infer_records
from heraldpica_ocr.recog.model import CheckpointError, load_verified_checkpoint
from heraldpica_ocr.recog.train import train_model


def _pattern(index: int) -> Image.Image:
    image = Image.new("L", (64, 64), 248)
    draw = ImageDraw.Draw(image)
    if index == 0:
        draw.rectangle((12, 28, 52, 36), fill=15)
    elif index == 1:
        draw.rectangle((28, 12, 36, 52), fill=15)
    elif index == 2:
        draw.rectangle((12, 12, 52, 52), outline=15, width=6)
    else:
        draw.line((10, 10, 54, 54), fill=15, width=8)
        draw.line((54, 10, 10, 54), fill=15, width=8)
    return image


def _write_manifest(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def small_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    pytest.importorskip("paddle")
    base = tmp_path_factory.mktemp("recog-smoke")
    charset = Charset(characters=tuple("甲乙丙丁"), id="charset@test4")
    charset_path = write_charset(charset, base / "charset.json")
    images = base / "images"
    images.mkdir()
    for index, character in enumerate(charset.characters):
        _pattern(index).save(images / f"{index}.png")
    train_rows = [
        {"id": f"train-{index}-{repeat}", "image": f"images/{index}.png", "label": character}
        for index, character in enumerate(charset.characters)
        for repeat in range(2)
    ]
    val_rows = [
        {"id": f"val-{index}", "image": f"images/{index}.png", "label": character}
        for index, character in enumerate(charset.characters)
    ]
    train_manifest = _write_manifest(base / "train.jsonl", train_rows)
    val_manifest = _write_manifest(base / "val.jsonl", val_rows)
    output = base / "run"
    summary = train_model(
        load_records(train_manifest),
        load_records(val_manifest),
        charset_path=charset_path,
        output_dir=output,
        epochs=1,
        batch_size=4,
        device="cpu",
        seed=3,
    )
    return {
        "base": base,
        "charset": charset,
        "charset_path": charset_path,
        "train_manifest": train_manifest,
        "val_manifest": val_manifest,
        "val_rows": val_rows,
        "output": output,
        "summary": summary,
    }


def test_train_small_batch_records_shapes_denominator_and_verification(small_run: dict) -> None:
    summary = small_run["summary"]
    assert summary["classes"] == 4
    assert summary["train"]["encoded"] == 8
    assert summary["validation"]["denominator"] == 4
    assert summary["epochs_completed"] == 1
    assert summary["steps_done"] == 2
    assert summary["history"][0]["valDenominator"] == 4
    assert np.isfinite(summary["history"][0]["loss"])
    assert (small_run["output"] / "best.pdparams").is_file()
    mock_manifest = json.loads((small_run["output"] / "verification.json").read_text(encoding="utf-8"))
    assert mock_manifest["weights"][0]["charset_digest"] == small_run["charset"].digest
    assert summary["charset"]["identity_status"] == "known"


def test_verified_loader_rejects_tamper_and_charset_order_mismatch(small_run: dict, tmp_path: Path) -> None:
    output = small_run["output"]
    recognizer = load_verified_checkpoint(
        output / "best.pdparams",
        output / "verification.json",
        charset_path=small_run["charset_path"],
        device="cpu",
    )
    assert recognizer.charset == small_run["charset"]
    assert recognizer.receipt["sha256"]
    empty_manifest = tmp_path / "empty-verification.json"
    empty_manifest.write_text('{"schemaVersion": 1, "weights": []}', encoding="utf-8")
    with pytest.raises(CheckpointError, match="no weights"):
        load_verified_checkpoint(output / "last.pdparams", empty_manifest, device="cpu")
    tampered = tmp_path / "tampered.pdparams"
    tampered.write_bytes((output / "best.pdparams").read_bytes() + b"x")
    with pytest.raises(CheckpointError, match="unverified"):
        load_verified_checkpoint(tampered, output / "verification.json", device="cpu")
    wrong_charset = write_charset(
        Charset(characters=tuple("乙甲丙丁"), id="charset@test4-wrong"), tmp_path / "wrong.json"
    )
    with pytest.raises(CheckpointError, match="charset"):
        load_verified_checkpoint(
            output / "best.pdparams", output / "verification.json", charset_path=wrong_charset, device="cpu"
        )


def test_inference_and_evaluation_direct_consumers(small_run: dict, tmp_path: Path) -> None:
    output = small_run["output"]
    recognizer = load_verified_checkpoint(
        output / "best.pdparams",
        output / "verification.json",
        charset_path=small_run["charset_path"],
        device="cpu",
    )
    rows = load_records(small_run["val_manifest"])
    rows.append({"id": "missing", "image": "images/not-found.png", "label": "甲"})
    prediction_rows, summary = infer_records(
        recognizer, rows, top_k=3, reject_threshold=0.0, margin=0.0, batch_size=2
    )
    assert summary["records"] == 5 and summary["errors"] == 1
    by_id = {row["id"]: row for row in prediction_rows}
    assert [row["id"] for row in prediction_rows] == [row["id"] for row in rows]
    assert by_id["missing"]["decision"] == "error" and by_id["missing"]["char"] is None
    for index in range(4):
        row = by_id[f"val-{index}"]
        assert row["decision"] == "accept"
        assert len(row["topk"]) == 3
        assert [item["score"] for item in row["topk"]] == sorted(
            [item["score"] for item in row["topk"]], reverse=True
        )
    strict_reject = infer_records(
        recognizer, rows[:1], top_k=2, reject_threshold=1.01, batch_size=1
    )[0][0]
    assert strict_reject["decision"] == "reject" and strict_reject["char"] is None

    report = evaluate_records(
        recognizer,
        rows + [{"id": "outside", "image": str(small_run["base"] / "images" / "0.png"), "label": "戊"}],
        top_k=3,
        thresholds=[0.0, 1.0],
        batch_size=2,
    )
    assert report["records_total"] == 6
    assert report["denominator"] == 4
    assert report["outside_charset_count"] == 1
    assert report["preparation_failed_count"] == 1
    assert report["strict_denominator"] == 6
    assert report["top1_correct"] <= 4
    assert report["top1_accuracy"] == pytest.approx(report["top1_correct"] / 4, abs=1e-6)
    assert report["strict_accuracy"] == pytest.approx(report["top1_correct"] / 6, abs=1e-6)
    assert report["coverage_of_all_records"] == pytest.approx(4 / 6, abs=1e-6)
    assert report["curve"][0]["answered"] == 4 and report["curve"][0]["coverage"] == 1.0
    assert report["curve"][1]["answered"] <= 4
    with pytest.raises(ValueError, match="top_k"):
        evaluate_records(recognizer, rows[:1], top_k=1, margin=0.1)
