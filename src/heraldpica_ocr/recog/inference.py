"""End-to-end single-character inference over JSONL crop records."""
from __future__ import annotations

from typing import Any

import numpy as np

from .dataset import InputContractError, load_records, read_prepared
from .model import LoadedRecognizer
from .postprocess import decode_probabilities


def infer_records(
    recognizer: LoadedRecognizer,
    records: list[dict[str, Any]],
    *,
    top_k: int = 5,
    reject_threshold: float | None = None,
    margin: float | None = 0.0,
    batch_size: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Predict in input order; failed inputs become explicit error rows.

    The class list comes only from the verified checkpoint's charset.  An
    out-of-table character cannot be emitted by this closed-set recognizer.
    """
    results: list[dict[str, Any] | None] = [None] * len(records)
    kept: list[tuple[int, dict[str, Any], np.ndarray]] = []
    failures: list[dict[str, str]] = []
    for position, record in enumerate(records):
        try:
            prepared = read_prepared(record)
        except Exception as error:  # one malformed crop must not abort the batch
            failure = {"id": str(record.get("id", "unknown")), "error": f"{type(error).__name__}: {error}"}
            failures.append(failure)
            results[position] = {
                "id": failure["id"],
                "char": None,
                "score": None,
                "decision": "error",
                "reason": "input_error",
                "topk": [],
                "error": failure["error"],
            }
            continue
        kept.append((position, record, prepared))

    probabilities: np.ndarray | None = None
    if kept:
        probabilities = recognizer.predict_probabilities(
            np.stack([item[2] for item in kept]), batch_size=batch_size
        )
    for offset, (position, record, _) in enumerate(kept):
        assert probabilities is not None
        decoded = decode_probabilities(
            probabilities[offset : offset + 1],
            recognizer.charset.characters,
            k=top_k,
            reject_threshold=reject_threshold,
            margin=margin,
        )[0]
        results[position] = {"id": str(record["id"]), **decoded}

    final = [item for item in results if item is not None]
    counts = {
        "records": len(records),
        "accepted": sum(item["decision"] == "accept" for item in final),
        "rejected": sum(item["decision"] == "reject" for item in final),
        "errors": len(failures),
    }
    return final, {**counts, "failures": failures}
