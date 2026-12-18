"""Internal single-character evaluation with explicit denominators."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .dataset import InputContractError, read_prepared
from .model import LoadedRecognizer
from .postprocess import decide_row, decode_probabilities, topk_rows

DEFAULT_THRESHOLDS = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)


def _validate_thresholds(thresholds: Iterable[float]) -> list[float]:
    result: list[float] = []
    for threshold in thresholds:
        value = float(threshold)
        if not np.isfinite(value) or value < 0 or value > 1:
            raise ValueError("thresholds must be finite values in [0, 1]")
        result.append(value)
    if not result:
        raise ValueError("at least one threshold is required")
    return result


def evaluate_records(
    recognizer: LoadedRecognizer,
    records: list[dict[str, Any]],
    *,
    top_k: int = 5,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    margin: float | None = 0.0,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate labelled crop records.

    Denominator policy:
    * ``denominator`` counts labelled records whose label exists in the
      checkpoint charset and whose crop was prepared successfully.
    * labels outside the charset and preparation failures are excluded from
      that primary denominator but reported separately.
    * ``strict_denominator`` is every input record; strict accuracy treats
      both exclusions as non-answers (zero credit), never as silent drops.
    """
    threshold_values = _validate_thresholds(thresholds)
    if margin is not None and float(margin) > 0 and top_k < 2:
        raise ValueError("top_k must be at least 2 to evaluate a positive margin")
    index = recognizer.charset.index()
    total = len(records)
    outside_charset: list[dict[str, Any]] = []
    preparation_failures: list[dict[str, str]] = []
    missing_labels: list[str] = []
    kept: list[tuple[str, str, np.ndarray]] = []

    for record in records:
        record_id = str(record.get("id", "unknown"))
        label = record.get("label")
        if not isinstance(label, str) or not label:
            missing_labels.append(record_id)
            continue
        if label not in index:
            outside_charset.append({"id": record_id, "label": label})
            continue
        try:
            prepared = read_prepared(record)
        except Exception as error:
            preparation_failures.append({"id": record_id, "error": f"{type(error).__name__}: {error}"})
            continue
        kept.append((record_id, label, prepared))
    if missing_labels:
        raise InputContractError(
            "evaluation records require a non-empty string label; missing for: "
            + ", ".join(missing_labels[:5])
        )
    denominator = len(kept)
    if denominator == 0:
        return {
            "denominator": 0,
            "strict_denominator": total,
            "records_total": total,
            "outside_charset_count": len(outside_charset),
            "outside_charset": outside_charset,
            "preparation_failed_count": len(preparation_failures),
            "preparation_failures": preparation_failures,
            "top1_correct": 0,
            "top1_accuracy": None,
            "topk_recall": None,
            "top_k": top_k,
            "strict_accuracy": 0.0 if total else None,
            "coverage_of_all_records": 0.0 if total else None,
            "curve": [],
            "charset": recognizer.charset.identity(),
            "checkpoint": recognizer.receipt,
        }

    rows: list[list[dict[str, Any]]] = []
    probabilities_buffer: np.ndarray | None = None
    for start in range(0, denominator, batch_size):
        chunk = kept[start : start + batch_size]
        probabilities_buffer = recognizer.predict_probabilities(
            np.stack([item[2] for item in chunk]), batch_size=batch_size
        )
        rows.extend(
            decode_probabilities(
                probabilities_buffer,
                recognizer.charset.characters,
                k=top_k,
                reject_threshold=None,
                margin=margin,
            )
        )

    confidences = np.array([float(row["score"]) for row in rows], dtype=np.float64)
    correct = np.array([row["char"] == kept[position][1] for position, row in enumerate(rows)], dtype=bool)
    topk_hits = np.array(
        [any(candidate["char"] == kept[position][1] for candidate in row["topk"]) for position, row in enumerate(rows)],
        dtype=bool,
    )
    curve: list[dict[str, Any]] = []
    for threshold in threshold_values:
        answered = np.array(
            [
                decide_row(row["topk"], reject_threshold=threshold, margin=margin)[0] == "accept"
                for row in rows
            ],
            dtype=bool,
        )
        count = int(answered.sum())
        curve.append(
            {
                "threshold": threshold,
                "answered": count,
                "coverage": round(count / denominator, 6),
                "accuracy": round(float(correct[answered].mean()), 6) if count else None,
                "errors": int((~correct[answered]).sum()) if count else 0,
            }
        )
    strict_correct = int(correct.sum())
    return {
        "records_total": total,
        "denominator": denominator,
        "strict_denominator": total,
        "outside_charset_count": len(outside_charset),
        "outside_charset": outside_charset,
        "preparation_failed_count": len(preparation_failures),
        "preparation_failures": preparation_failures,
        "top_k": top_k,
        "margin": margin,
        "top1_correct": strict_correct,
        "top1_accuracy": round(strict_correct / denominator, 6),
        "topk_correct": int(topk_hits.sum()),
        "topk_recall": round(float(topk_hits.mean()), 6),
        "strict_accuracy": round(strict_correct / total, 6),
        "coverage_of_all_records": round(denominator / total, 6),
        "mean_confidence": round(float(confidences.mean()), 6),
        "curve": curve,
        "charset": recognizer.charset.identity(),
        "checkpoint": recognizer.receipt,
    }
