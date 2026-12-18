"""Pure single-character post-processing, usable without any ML framework.

Inputs are per-row probability vectors and the ordered class names.  The
module never loads a model, reads a file, or imports a charset package, so
callers can reuse candidate ranking, rejection and serialization offline.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

DEFAULT_TOP_K = 20


def _validate_inputs(
    probabilities: np.ndarray | Sequence[Sequence[float]],
    characters: Sequence[str],
    k: int,
) -> tuple[np.ndarray, int]:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError(f"probabilities must be 1-D or 2-D, got shape {values.shape}")
    if len(characters) == 0:
        raise ValueError("characters must not be empty")
    if values.shape[1] != len(characters):
        raise ValueError(
            f"score columns ({values.shape[1]}) do not match characters ({len(characters)})"
        )
    if not np.isfinite(values).all():
        raise ValueError("probabilities contain non-finite values")
    if (values < 0).any():
        raise ValueError("probabilities must be non-negative")
    try:
        k_value = int(k)
    except (TypeError, ValueError) as error:
        raise ValueError(f"k must be an integer, got {k!r}") from error
    if k_value != k or k_value < 1:
        raise ValueError("k must be a positive integer")
    return values, k_value


def topk_rows(
    probabilities: np.ndarray | Sequence[Sequence[float]],
    characters: Sequence[str],
    k: int = DEFAULT_TOP_K,
) -> list[list[dict[str, Any]]]:
    """Return descending candidate rows.

    A ``k`` larger than the number of classes is clamped to the class count.
    Ties are resolved by lower class index for reproducible output.  Scores
    are rounded to six decimal places and exposed as ``score``.
    """
    values, k_value = _validate_inputs(probabilities, characters, k)
    k_value = min(k_value, values.shape[1])
    # Negation makes ascending stable argsort equal descending probability order.
    order = np.argsort(-values, axis=1, kind="stable")[:, :k_value]
    return [
        [
            {"char": str(characters[int(index)]), "score": round(float(row[index]), 6)}
            for index in order[line]
        ]
        for line, row in enumerate(values)
    ]


def decide_row(
    candidates: Sequence[dict[str, Any]],
    reject_threshold: float | None = None,
    margin: float | None = 0.0,
) -> tuple[str, str | None]:
    """Apply inclusive confidence and top1-top2 margin boundaries.

    ``score == threshold`` and ``top1 - top2 == margin`` are accepted.
    ``margin=None``/``0.0`` disables or neutralizes the margin check.  No
    candidates always means reject, never a fabricated answer.
    """
    if not candidates:
        return "reject", "no_candidates"
    top = float(candidates[0]["score"])
    if reject_threshold is not None:
        threshold = float(reject_threshold)
        if not np.isfinite(threshold):
            raise ValueError("reject_threshold must be finite or None")
        if top < threshold:
            return "reject", "below_threshold"
    if margin is not None:
        margin_value = float(margin)
        if not np.isfinite(margin_value) or margin_value < 0:
            raise ValueError("margin must be a non-negative finite number or None")
        if len(candidates) > 1:
            gap = top - float(candidates[1]["score"])
            if gap < margin_value:
                return "reject", "below_margin"
    return "accept", None


def decode_probabilities(
    probabilities: np.ndarray | Sequence[Sequence[float]],
    characters: Sequence[str],
    k: int = DEFAULT_TOP_K,
    reject_threshold: float | None = None,
    margin: float | None = 0.0,
) -> list[dict[str, Any]]:
    """Decode rows into ``char`` (``None`` on reject), ``score``, ``topk`` and status.

    The top-1 candidate remains visible in ``topk`` even after rejection so
    a reviewer can inspect it; ``char`` is null exactly when ``decision`` is
    ``reject``.
    """
    rows = topk_rows(probabilities, characters, k)
    decoded: list[dict[str, Any]] = []
    for candidates in rows:
        decision, reason = decide_row(candidates, reject_threshold=reject_threshold, margin=margin)
        decoded.append(
            {
                "char": candidates[0]["char"] if decision == "accept" else None,
                "score": candidates[0]["score"],
                "decision": decision,
                "reason": reason,
                "topk": candidates,
            }
        )
    return decoded
