"""JSONL sample manifests shared by inference, evaluation and training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .preprocess import SIZE, normalise, prepare


class InputContractError(ValueError):
    """Malformed manifest record or crop container."""


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL records, resolving image/npy paths relative to the manifest."""
    manifest = Path(path).resolve()
    rows: list[dict[str, Any]] = []
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise InputContractError(f"cannot read sample manifest {manifest}: {error}") from error
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise InputContractError(f"{manifest.name}:{number}: invalid JSON: {error}") from error
        if not isinstance(record, dict):
            raise InputContractError(f"{manifest.name}:{number}: record must be an object")
        if "id" not in record or not isinstance(record["id"], str) or not record["id"]:
            raise InputContractError(f"{manifest.name}:{number}: missing non-empty string id")
        if ("image" in record) == ("npy" in record):
            raise InputContractError(f"{manifest.name}:{number}: provide exactly one of image or npy")
        resolved = dict(record)
        for field in ("image", "npy"):
            if field in resolved:
                if not isinstance(resolved[field], str) or not resolved[field]:
                    raise InputContractError(f"{manifest.name}:{number}: {field} must be a path")
                candidate = Path(resolved[field])
                resolved[field] = str(candidate if candidate.is_absolute() else (manifest.parent / candidate).resolve())
        rows.append(resolved)
    return rows


def read_prepared(record: dict[str, Any]) -> np.ndarray:
    """Read one record into a 64x64 uint8 prepared array.

    * ``npy``: a stored 64x64 grayscale array (no extra resizing).
    * ``image`` + ``box``: crop a page region with legacy ``prepare``.
    * ``image`` without box: treat as an already-cropped glyph and resize.

    Callers treat exceptions as input contract failures; ``None`` from
    ``prepare`` is reported separately as a rejected crop.
    """
    if "npy" in record:
        array = np.asarray(np.load(record["npy"]))
        if array.shape != (SIZE, SIZE):
            raise InputContractError(f"{record['id']}: npy shape {array.shape} != ({SIZE}, {SIZE})")
        if array.dtype != np.uint8:
            raise InputContractError(f"{record['id']}: npy dtype {array.dtype} != uint8")
        return array
    with Image.open(record["image"]) as image:
        gray = np.asarray(image.convert("L"))
    if "box" in record:
        box = record["box"]
        if not isinstance(box, list) or len(box) != 4:
            raise InputContractError(f"{record['id']}: box must be [x0, y0, x1, y1]")
        if record.get("normalise"):
            gray = normalise(gray)
        prepared = prepare(gray, box)
        if prepared is None:
            raise InputContractError(f"{record['id']}: prepare returned None")
        return prepared
    return np.asarray(Image.fromarray(gray).resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)


def prepare_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[dict[str, str]]]:
    """Return index-aligned prepared arrays and explicit failure records."""
    kept_records: list[dict[str, Any]] = []
    arrays: list[np.ndarray] = []
    failures: list[dict[str, str]] = []
    for record in records:
        try:
            prepared = read_prepared(record)
        except Exception as error:  # one corrupt input must not abort the whole batch
            failures.append({"id": str(record.get("id", "unknown")), "error": f"{type(error).__name__}: {error}"})
            continue
        kept_records.append(record)
        arrays.append(prepared)
    return kept_records, arrays, failures
