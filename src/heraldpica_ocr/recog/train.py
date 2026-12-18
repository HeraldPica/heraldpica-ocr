"""Local single-character training loop for a small verified batch."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
import time
from typing import Any

import numpy as np

from .dataset import InputContractError, read_prepared
from .model import create_model, write_verification


def _encode_split(
    records: list[dict[str, Any]],
    charset_index: dict[str, int],
) -> tuple[list[tuple[np.ndarray, int]], dict[str, Any]]:
    encoded: list[tuple[np.ndarray, int]] = []
    outside: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    missing: list[str] = []
    for record in records:
        record_id = str(record.get("id", "unknown"))
        label = record.get("label")
        if not isinstance(label, str) or not label:
            missing.append(record_id)
            continue
        if label not in charset_index:
            outside.append({"id": record_id, "label": label})
            continue
        try:
            prepared = read_prepared(record)
        except Exception as error:
            failures.append({"id": record_id, "error": f"{type(error).__name__}: {error}"})
            continue
        encoded.append((prepared, charset_index[label]))
    if missing:
        raise InputContractError(
            "training records require a non-empty string label; missing for: " + ", ".join(missing[:5])
        )
    stats = {
        "records_total": len(records),
        "encoded": len(encoded),
        "outside_charset_count": len(outside),
        "outside_charset": outside,
        "preparation_failed_count": len(failures),
        "preparation_failures": failures,
    }
    return encoded, stats


def _logits(model: Any, paddle: Any, images: np.ndarray, batch_size: int) -> np.ndarray:
    outputs: list[np.ndarray] = []
    model.eval()
    with paddle.no_grad():
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            tensor = paddle.to_tensor(chunk[:, None, :, :].astype("float32") / 255.0 * 2.0 - 1.0)
            outputs.append(np.asarray(model(tensor).numpy(), dtype=np.float32))
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), dtype=np.float32)


def train_model(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    *,
    charset_path: str | Path,
    output_dir: str | Path,
    epochs: int = 1,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    label_smoothing: float = 0.0,
    seed: int = 17,
    device: str = "cpu",
    max_steps: int = 0,
) -> dict[str, Any]:
    """Train on small labelled batches, save best/last and a verification receipt.

    This is a local, offline smoke/training entry, not a production training
    scheduler.  Validation accuracy is internal and uses the same explicit
    denominators as ``evaluate_records``.  No dataset/model is downloaded.
    """
    if epochs < 1 or batch_size < 1 or max_steps < 0:
        raise ValueError("epochs/batch_size must be positive and max_steps non-negative")
    try:
        import paddle
        import paddle.nn as nn
        from heraldpica_charset import load_charset
    except ImportError as error:
        raise ImportError("training requires Paddle and heraldpica-charset") from error
    charset = load_charset(charset_path)
    train_data, train_stats = _encode_split(train_records, charset.index())
    val_data, val_stats = _encode_split(val_records, charset.index())
    if not train_data:
        raise InputContractError("training split has no in-charset prepared samples")
    if not val_data:
        raise InputContractError("validation split has no in-charset prepared samples")
    if device == "auto":
        device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
    if device not in {"cpu", "gpu"}:
        raise ValueError("device must be one of: cpu, gpu, auto")
    paddle.set_device("gpu:0" if device == "gpu" else "cpu")
    paddle.seed(seed)
    np.random.seed(seed)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = create_model(charset.classes)
    optimizer = paddle.optimizer.Adam(learning_rate=learning_rate, parameters=model.parameters())
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    rng = np.random.default_rng(seed)
    train_images = np.stack([item[0] for item in train_data])
    train_labels = np.asarray([item[1] for item in train_data], dtype=np.int64)
    val_images = np.stack([item[0] for item in val_data])
    val_labels = np.asarray([item[1] for item in val_data], dtype=np.int64)

    best_accuracy = -1.0
    steps_done = 0
    history: list[dict[str, Any]] = []
    stopped = False
    for epoch in range(epochs):
        started = time.perf_counter()
        model.train()
        order = rng.permutation(len(train_data))
        total_loss = 0.0
        steps = 0
        for start in range(0, len(order), batch_size):
            picked = order[start : start + batch_size]
            images = paddle.to_tensor(
                train_images[picked][:, None, :, :].astype("float32") / 255.0 * 2.0 - 1.0
            )
            labels = paddle.to_tensor(train_labels[picked])
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            total_loss += float(loss)
            steps += 1
            steps_done += 1
            if max_steps and steps_done >= max_steps:
                stopped = True
                break
        val_logits = _logits(model, paddle, val_images, batch_size)
        val_correct = int((val_logits.argmax(axis=1) == val_labels).sum())
        accuracy = val_correct / len(val_data)
        record = {
            "epoch": epoch + 1,
            "steps": steps,
            "loss": round(total_loss / max(1, steps), 6),
            "valTop1Accuracy": round(accuracy, 6),
            "valDenominator": len(val_data),
            "seconds": round(time.perf_counter() - started, 3),
        }
        history.append(record)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            paddle.save(
                {"model": model.state_dict(), "characters": list(charset.characters)},
                str(output / "best.pdparams"),
            )
        if stopped:
            break
    paddle.save(
        {"model": model.state_dict(), "characters": list(charset.characters)},
        str(output / "last.pdparams"),
    )
    run_id = f"run-{int(time.time())}-{secrets.token_hex(3)}"
    receipt = write_verification(
        output / "verification.json",
        output / "best.pdparams",
        logical_id=f"trained:{run_id}/best",
        charset=charset,
        extra={"training_run": run_id, "val_top1": best_accuracy},
    )
    summary = {
        "schemaVersion": "heraldpica-train-summary-v1",
        "run_id": run_id,
        "framework": "paddle",
        "architecture": "GlyphNet",
        "device": device,
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "max_steps": max_steps,
        "steps_done": steps_done,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "label_smoothing": label_smoothing,
        "classes": charset.classes,
        "charset": charset.identity(),
        "train": train_stats,
        "validation": {**val_stats, "denominator": len(val_data)},
        "best_val_top1": round(best_accuracy, 6),
        "history": history,
        "best_checkpoint_receipt": receipt,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary
