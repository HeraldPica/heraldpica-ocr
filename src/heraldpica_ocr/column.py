"""Column-model gap marker. Geometric grouping is not a column sequence model."""
from __future__ import annotations

from typing import Any


def column_model_status() -> dict[str, Any]:
    return {
        "status": "planned-gap",
        "trained_column_or_line_model": False,
        "column_level_ground_truth": False,
        "decoder": False,
        "available_interface": "layout.layout_boxes provides geometry-only grouping and reading order; it must not be reported as column accuracy.",
    }


def recognize_column(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError(
        "No verified trained column/line model or decoder is available; see column_model_status()."
    )
