from __future__ import annotations

import numpy as np
import pytest

from heraldpica_ocr.recog.postprocess import decide_row, decode_probabilities, topk_rows


def test_topk_sorts_descending_stably_and_rounds() -> None:
    rows = topk_rows(np.array([[0.1, 0.6, 0.3], [0.2, 0.5, 0.3]], dtype=np.float32), list("甲乙丙"), 2)
    assert rows[0] == [{"char": "乙", "score": 0.6}, {"char": "丙", "score": 0.3}]
    assert rows[1] == [{"char": "乙", "score": 0.5}, {"char": "丙", "score": 0.3}]
    tied = topk_rows(np.array([[0.5, 0.5]]), ["甲", "乙"], 2)
    assert [item["char"] for item in tied[0]] == ["甲", "乙"]


def test_k_larger_than_classes_is_clamped() -> None:
    rows = topk_rows(np.array([[0.5, 0.5]], dtype=np.float32), list("甲乙"), 20)
    assert len(rows[0]) == 2


@pytest.mark.parametrize("bad", [np.array([[0.5, 0.5]]), np.array([[float("nan"), 0.5]]), np.array([[-0.1, 1.1]])])
def test_score_shape_and_domain_errors_are_explicit(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        topk_rows(bad, list("甲乙丙"), 1)


@pytest.mark.parametrize("k", [0, -1, 1.5])
def test_invalid_k_is_rejected(k: float) -> None:
    with pytest.raises(ValueError):
        topk_rows(np.array([[1.0, 0.0]]), list("甲乙"), k)


def test_reject_boundaries_are_inclusive() -> None:
    candidates = [
        {"char": "甲", "score": 0.9},
        {"char": "乙", "score": 0.1},
    ]
    assert decide_row(candidates, reject_threshold=0.9, margin=0.8) == ("accept", None)
    assert decide_row(candidates, reject_threshold=0.900001) == ("reject", "below_threshold")
    assert decide_row(candidates, reject_threshold=None, margin=0.800001) == ("reject", "below_margin")
    assert decide_row([], reject_threshold=0.0) == ("reject", "no_candidates")
    with pytest.raises(ValueError):
        decide_row(candidates, reject_threshold=float("nan"))
    with pytest.raises(ValueError):
        decide_row(candidates, margin=-0.1)


def test_decode_rejection_keeps_null_char_and_topk_candidates() -> None:
    decoded = decode_probabilities(np.array([[0.4, 0.3, 0.3]]), list("甲乙丙"), 2, reject_threshold=0.8)
    row = decoded[0]
    assert row["decision"] == "reject" and row["reason"] == "below_threshold"
    assert row["char"] is None and row["score"] == 0.4
    assert row["topk"][0]["char"] == "甲"
    accepted = decode_probabilities(np.array([[0.4, 0.3, 0.3]]), list("甲乙丙"), 2)[0]
    assert accepted["decision"] == "accept" and accepted["char"] == "甲"
