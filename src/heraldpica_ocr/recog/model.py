"""Verified Paddle checkpoint loading and deterministic probability prediction.

Imports of Paddle and Charset are lazy so post-processing remains usable in
minimal environments.  A checkpoint is never loaded unless its SHA-256 and
size match an explicit verification entry.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .preprocess import SIZE

ARCHITECTURE = "GlyphNet"
FRAMEWORK = "paddle"


class CheckpointError(ValueError):
    """Unverified, malformed, or charset-incompatible checkpoint."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: str | Path) -> Any:
    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError(f"cannot read verification manifest {source}: {error}") from error


def make_receipt(
    checkpoint: str | Path,
    *,
    logical_id: str,
    charset: Any,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = Path(checkpoint)
    receipt: dict[str, Any] = {
        "logical_id": logical_id,
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
        "classes": charset.classes,
        "charset_digest": charset.digest,
        "charset_identity_status": charset.identity_status,
        "framework": FRAMEWORK,
        "architecture": ARCHITECTURE,
    }
    if extra:
        receipt.update(extra)
    return receipt


def write_verification(
    path: str | Path,
    checkpoint: str | Path,
    *,
    logical_id: str,
    charset: Any,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    receipt = make_receipt(checkpoint, logical_id=logical_id, charset=charset, extra=extra)
    manifest = {"schemaVersion": 1, "weights": [receipt]}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt


def verify_checkpoint_file(checkpoint: str | Path, verification_file: str | Path) -> dict[str, Any]:
    """Verify checkpoint bytes against one manifest entry before any framework load."""
    path = Path(checkpoint)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    manifest = _load_json(verification_file)
    entries = manifest.get("weights") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise CheckpointError("verification manifest has no weights entries")
    actual_sha = sha256_file(path)
    actual_size = path.stat().st_size
    matches = [
        entry
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("sha256") == actual_sha
        and entry.get("size") == actual_size
    ]
    if len(matches) != 1:
        raise CheckpointError(
            "unverified checkpoint: SHA-256/size does not match exactly one verification entry"
        )
    return dict(matches[0])


def _build_model(classes: int, architecture: str):
    import paddle.nn as nn

    class GlyphNet(nn.Layer):
        """Legacy-compatible single-character CNN."""

        def __init__(self, class_count: int):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2D(1, 64, 3, padding=1),
                nn.BatchNorm2D(64),
                nn.ReLU(),
                nn.MaxPool2D(2),
                nn.Conv2D(64, 128, 3, padding=1),
                nn.BatchNorm2D(128),
                nn.ReLU(),
                nn.MaxPool2D(2),
                nn.Conv2D(128, 256, 3, padding=1),
                nn.BatchNorm2D(256),
                nn.ReLU(),
                nn.MaxPool2D(2),
                nn.Conv2D(256, 384, 3, padding=1),
                nn.BatchNorm2D(384),
                nn.ReLU(),
                nn.Conv2D(384, 384, 3, padding=1),
                nn.BatchNorm2D(384),
                nn.ReLU(),
                nn.AdaptiveAvgPool2D(1),
            )
            self.dropout = nn.Dropout(0.2)
            self.classifier = nn.Linear(384, class_count)

        def forward(self, inputs):
            return self.classifier(self.dropout(self.features(inputs).flatten(1)))

    if architecture != ARCHITECTURE:
        raise CheckpointError(f"unsupported architecture {architecture!r}; expected {ARCHITECTURE!r}")
    return GlyphNet(classes)


def create_model(classes: int) -> Any:
    """Create an untrained GlyphNet for the local training entry."""
    return _build_model(classes, ARCHITECTURE)


@dataclass
class LoadedRecognizer:
    model: Any
    charset: Any
    receipt: dict[str, Any]
    device: str

    def predict_probabilities(self, prepared: np.ndarray, batch_size: int = 8) -> np.ndarray:
        """Predict softmax probabilities for uint8 [N, 64, 64] prepared crops."""
        import paddle
        import paddle.nn.functional as functional

        images = np.asarray(prepared)
        if images.ndim == 2:
            images = images[None, ...]
        if images.ndim != 3 or images.shape[1:] != (SIZE, SIZE):
            raise ValueError(f"prepared images must have shape [N, {SIZE}, {SIZE}], got {images.shape}")
        if images.dtype != np.uint8:
            raise ValueError(f"prepared images must be uint8, got {images.dtype}")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        outputs: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            tensor = paddle.to_tensor(chunk[:, None, :, :].astype("float32") / 255.0 * 2.0 - 1.0)
            with paddle.no_grad():
                probabilities = functional.softmax(self.model(tensor), axis=1).numpy()
            outputs.append(np.asarray(probabilities, dtype=np.float32))
        return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, self.charset.classes), dtype=np.float32)


def load_verified_checkpoint(
    checkpoint: str | Path,
    verification_file: str | Path,
    *,
    charset_path: str | Path | None = None,
    device: str = "cpu",
) -> LoadedRecognizer:
    """Load a checkpoint only after verification and charset identity checks."""
    receipt = verify_checkpoint_file(checkpoint, verification_file)
    try:
        import paddle
        from heraldpica_charset import Charset, CharsetError, load_charset
    except ImportError as error:
        raise ImportError(
            "recognition inference requires Paddle and heraldpica-charset; "
            "add heraldpica-charset/src to PYTHONPATH"
        ) from error
    if device not in {"cpu", "gpu", "auto"}:
        raise ValueError("device must be one of: cpu, gpu, auto")
    if device == "auto":
        device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
    paddle.set_device("gpu:0" if device == "gpu" else "cpu")
    try:
        bundle = paddle.load(str(Path(checkpoint)))
    except Exception as error:  # framework raises multiple unrelated exception types
        raise CheckpointError(f"cannot load checkpoint {checkpoint}: {error}") from error
    if not isinstance(bundle, dict) or "model" not in bundle or "characters" not in bundle:
        raise CheckpointError("checkpoint bundle must contain 'model' and 'characters'")
    bundle_characters = tuple(bundle["characters"])
    if charset_path is not None:
        charset = load_charset(charset_path)
        if charset.characters != bundle_characters:
            raise CheckpointError("checkpoint characters do not match the supplied charset in order/content")
    else:
        try:
            charset = Charset(characters=bundle_characters)
        except CharsetError as error:
            raise CheckpointError(f"invalid characters embedded in checkpoint: {error}") from error
    if receipt.get("classes") not in (None, charset.classes):
        raise CheckpointError(
            f"checkpoint classes ({charset.classes}) do not match receipt classes ({receipt.get('classes')})"
        )
    if receipt.get("charset_digest") not in (None, charset.digest):
        raise CheckpointError("checkpoint charset digest does not match the verification receipt")
    if receipt.get("framework") not in (None, FRAMEWORK):
        raise CheckpointError(f"unsupported framework receipt: {receipt.get('framework')!r}")
    model = _build_model(charset.classes, str(receipt.get("architecture") or ARCHITECTURE))
    try:
        model.set_state_dict(bundle["model"])
    except Exception as error:
        raise CheckpointError(f"state_dict incompatible with GlyphNet: {error}") from error
    model.eval()
    return LoadedRecognizer(model=model, charset=charset, receipt=receipt, device=device)
