"""Editable OCR page document with append-only revisions and undo.

The document keeps region geometry and reading order separate from mutable
character labels.  Edits and undo append revision records; the machine
original and all previous revisions remain queryable.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

DOCUMENT_SCHEMA_VERSION = "heraldpica-ocr-document-v2"
LEGACY_DOCUMENT_SCHEMA_VERSION = "heraldpica-ocr-document-v1"
SUPPORTED_DOCUMENT_SCHEMAS = {DOCUMENT_SCHEMA_VERSION, LEGACY_DOCUMENT_SCHEMA_VERSION}


class DocumentError(ValueError):
    """Invalid edit, undo state, or document contract input."""


REASON_CODES = {"ocr-error", "variant", "unencoded", "layout", "punctuation", "other"}
PRIVATE_USE_START, PRIVATE_USE_END = 0xE000, 0xF8FF


def _text_from_labels(
    labels: Mapping[str, Mapping[str, Any]],
    regions: list[dict[str, Any]],
    *,
    include_jiazhu: bool = True,
) -> str:
    pieces: list[str] = []
    for region in sorted(regions, key=lambda item: item["reading_order"]):
        if not include_jiazhu and region.get("type") == "jiazhu":
            continue
        value = labels.get(region["region_id"], {}).get("label")
        if isinstance(value, str):
            pieces.append(value)
    return "".join(pieces)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _single_char(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 1:
        raise DocumentError(f"{name} must be exactly one Unicode character")
    return value


def _make_label(
    char: str | None,
    *,
    score: float | None,
    decision: str,
    charset: Any | None,
    variant_of: str | None = None,
    placeholder: str | None = None,
    registration_status: str | None = None,
) -> dict[str, Any]:
    if decision == "reject" or char is None:
        return {
            "label": None,
            "decision": "reject",
            "score": score,
            "identity": None,
            "in_charset": False,
            "unencoded": False,
            "variant_of": None,
            "placeholder": None,
            "registration_status": None,
        }
    char = _single_char(char, "label")
    if variant_of is not None:
        variant_of = _single_char(variant_of, "variant_of")
    charset_index = charset.index() if charset is not None else None
    in_charset = (char in charset_index) if charset_index is not None else None
    if decision == "unencoded" and in_charset is True:
        raise DocumentError(f"in-charset label {char!r} cannot be marked unencoded")
    unencoded = decision == "unencoded" or (in_charset is False)
    if unencoded:
        if placeholder is None:
            if PRIVATE_USE_START <= ord(char) <= PRIVATE_USE_END:
                placeholder = char
            else:
                raise DocumentError(
                    "an out-of-charset/unencoded label requires a placeholder (e.g. a private-use character)"
                )
        return {
            "label": char,
            "decision": "unencoded",
            "score": None,
            "identity": f"char:ucd/u{ord(char):04x}",
            "in_charset": in_charset,
            "unencoded": True,
            "variant_of": variant_of,
            "placeholder": placeholder,
            "registration_status": registration_status or "pending-encoding",
        }
    if placeholder is not None or registration_status is not None:
        raise DocumentError("placeholder/registration_status only apply to unencoded labels")
    return {
        "label": char,
        "decision": "accept",
        "score": score,
        "identity": f"char:ucd/u{ord(char):04x}",
        "in_charset": in_charset,
        "unencoded": False,
        "variant_of": variant_of,
        "placeholder": None,
        "registration_status": None,
    }


def _read_to_label(read: Any, charset: Any | None) -> dict[str, Any]:
    if read is None:
        return _make_label(None, score=None, decision="reject", charset=charset)
    if isinstance(read, str):
        return _make_label(read, score=None, decision="accept", charset=charset)
    if isinstance(read, Mapping):
        decision = str(read.get("decision", "accept" if read.get("char") else "reject"))
        char = read.get("char", read.get("label"))
        variant_of = read.get("variant_of")
        placeholder = read.get("placeholder")
        if decision in {"reject", "error"} or (char is None and decision != "unencoded"):
            return _make_label(None, score=read.get("score"), decision="reject", charset=charset)
        if decision not in {"accept", "unencoded"}:
            raise DocumentError(f"unsupported read decision {decision!r}")
        return _make_label(
            char,
            score=read.get("score"),
            decision=decision,
            charset=charset,
            variant_of=variant_of,
            placeholder=placeholder,
            registration_status=read.get("registration_status"),
        )
    raise DocumentError("read must be a string, mapping or None")


class PageDocument:
    """In-memory document contract; use ``to_dict()`` for exchange/archival."""

    def __init__(
        self,
        *,
        doc_id: str,
        page_id: str,
        page_sequence: int | str,
        page_view: str,
        source_image: dict[str, Any],
        page_space: dict[str, Any],
        transforms: list[dict[str, Any]],
        regions: list[dict[str, Any]],
        reading_order: dict[str, Any],
        labels: dict[str, dict[str, Any]],
        charset: dict[str, Any] | None,
        charset_members: Any | None = None,
        revisions: list[dict[str, Any]],
        current_revision: str,
        machine_id: str,
        undo_stack: list[dict[str, Any]] | None = None,
    ) -> None:
        self.doc_id = doc_id
        self.page_id = page_id
        self.page_sequence = page_sequence
        self.page_view = page_view
        self.source_image = deepcopy(source_image)
        self.page_space = deepcopy(page_space)
        self.transforms = deepcopy(transforms)
        self.regions = deepcopy(regions)
        self.reading_order = deepcopy(reading_order)
        self.labels = deepcopy(labels)
        self.charset = deepcopy(charset)
        self._charset_view = (
            _CharsetMembershipView(charset_members) if charset_members is not None else None
        )
        self.revisions = deepcopy(revisions)
        self.current_revision = current_revision
        self.machine_id = machine_id
        self._undo_stack = deepcopy(undo_stack or [])
        self.regions_by_id = {region["region_id"]: region for region in self.regions}

    def text(self, *, include_jiazhu: bool = True) -> str:
        pieces: list[str] = []
        for region in sorted(self.regions, key=lambda item: item["reading_order"]):
            if not include_jiazhu and region["type"] == "jiazhu":
                continue
            value = self.labels.get(region["region_id"], {}).get("label")
            if isinstance(value, str):
                pieces.append(value)
        return "".join(pieces)

    def get_label(self, region_id: str) -> dict[str, Any]:
        if region_id not in self.labels:
            raise DocumentError(f"unknown region_id: {region_id}")
        return deepcopy(self.labels[region_id])

    def _snapshot(self) -> dict[str, Any]:
        return {
            "labels": deepcopy(self.labels),
            "text": self.text(),
            "reading_order": deepcopy(self.reading_order),
            "regions": deepcopy(self.regions),
        }

    def _restore(self, snapshot: dict[str, Any]) -> None:
        self.labels = deepcopy(snapshot["labels"])

    def _append_revision(self, revision: dict[str, Any]) -> None:
        self.revisions.append(deepcopy(revision))
        self.current_revision = revision["revision_id"]

    def _next_revision_id(self) -> str:
        return f"revision:{self.page_id}/r{len(self.revisions) + 1:03d}"

    def edit(
        self,
        region_id: str,
        new_label: str,
        *,
        actor_id: str,
        reason_code: str = "ocr-error",
        evidence_refs: list[str] | None = None,
        variant_of: str | None = None,
        placeholder: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Edit one character label, appending a full before/after revision."""
        if region_id not in self.regions_by_id:
            raise DocumentError(f"unknown editable region_id: {region_id}")
        region = self.regions_by_id[region_id]
        if region["type"] not in {"char-cell", "jiazhu"}:
            raise DocumentError("only character or jiazhu regions are editable")
        if region_id not in self.labels:
            raise DocumentError(f"character region has no label state: {region_id}")
        if not isinstance(actor_id, str) or not actor_id.strip():
            raise DocumentError("human edits require a non-empty actor_id")
        if reason_code not in REASON_CODES:
            raise DocumentError(f"unsupported reason_code: {reason_code!r}")
        new_label = _single_char(new_label, "new_label")
        new_value = _make_label(
            new_label,
            score=None,
            decision="accept",
            charset=self._charset_view,
            variant_of=variant_of,
            placeholder=placeholder,
        )
        old_value = deepcopy(self.labels[region_id])
        before_snapshot = self._snapshot()
        before_revision = self.current_revision
        text_before = self.text()
        self.labels[region_id] = new_value
        text_after = self.text()
        revision_id = self._next_revision_id()
        evidence = [region_id, str(self.source_image.get("asset_id", "unknown"))]
        for ref in evidence_refs or []:
            if ref not in evidence:
                evidence.append(ref)
        revision = {
            "revision_id": revision_id,
            "target": region_id,
            "operation": "edit",
            "before": {
                "label": old_value,
                "text": text_before,
                "source_revision": before_revision,
            },
            "after": {"label": new_value, "text": text_after},
            "actor_type": "human",
            "actor_id": actor_id.strip(),
            "reason_code": reason_code,
            "evidence_refs": evidence,
            "supersedes": before_revision,
            "created_at": created_at or _utc_now(),
        }
        self._append_revision(revision)
        self._undo_stack.append(
            {
                "state": before_snapshot,
                "target": region_id,
                "edit_revision_id": revision_id,
                "actor_id": actor_id.strip(),
            }
        )
        return deepcopy(revision)

    def undo(
        self,
        *,
        actor_id: str | None = None,
        reason_code: str = "other",
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Undo the most recent un-undone edit by appending another revision."""
        if not self._undo_stack:
            raise DocumentError("nothing to undo")
        if reason_code not in REASON_CODES:
            raise DocumentError(f"unsupported reason_code: {reason_code!r}")
        entry = self._undo_stack.pop()
        snapshot = entry["state"]
        target = entry["target"]
        text_before = self.text()
        old_value = deepcopy(self.labels[target])
        before_revision = self.current_revision
        self._restore(snapshot)
        text_after = self.text()
        new_value = deepcopy(self.labels[target])
        revision_id = self._next_revision_id()
        revision = {
            "revision_id": revision_id,
            "target": target,
            "operation": "undo",
            "undoes": entry["edit_revision_id"],
            "before": {
                "label": old_value,
                "text": text_before,
                "source_revision": before_revision,
            },
            "after": {"label": new_value, "text": text_after},
            "actor_type": "human",
            "actor_id": actor_id or entry["actor_id"],
            "reason_code": reason_code,
            "evidence_refs": [target, str(self.source_image.get("asset_id", "unknown"))],
            "supersedes": before_revision,
            "created_at": created_at or _utc_now(),
        }
        self._append_revision(revision)
        return deepcopy(revision)

    def history(self) -> list[dict[str, Any]]:
        return deepcopy(self.revisions)

    def revision(self, revision_id: str) -> dict[str, Any]:
        for revision in self.revisions:
            if revision["revision_id"] == revision_id:
                return deepcopy(revision)
        raise DocumentError(f"unknown revision_id: {revision_id}")

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the complete document, including undo snapshots, as UTF-8 JSON text."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent) + "\n"

    @classmethod
    def from_json(cls, text: str, *, charset: Any | None = None) -> "PageDocument":
        if not isinstance(text, str):
            raise DocumentError("document JSON text must be a string")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise DocumentError(f"invalid document JSON: {error}") from error
        return cls.from_dict(payload, charset=charset)

    @classmethod
    def from_dict(
        cls, payload: dict[str, Any], *, charset: Any | None = None
    ) -> "PageDocument":
        """Validate and deserialize a version 1/2 document payload.

        Version 2 is self-contained for charset membership (via
        ``charset_snapshot``).  Version 1 remains readable; its missing
        ``undo_stack`` is reconstructed from the validated revision chain.
        An optional ``charset`` object can supply/confirm membership for v1.
        """
        return _build_document_from_payload(payload, charset=charset)

    def save(self, path: str | Path) -> Path:
        """Atomically save this document to a local JSON file."""
        target = Path(path)
        if target.exists() and target.is_dir():
            raise DocumentError(f"document destination is a directory: {target}")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise DocumentError(f"cannot create document directory {target.parent}: {error}") from error
        text = self.to_json()
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                newline="\n",
                dir=str(target.parent),
                prefix=target.name + ".",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, target)
            temp_path = None
        except OSError as error:
            raise DocumentError(f"cannot save document {target}: {error}") from error
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return target

    @classmethod
    def load(cls, path: str | Path, *, charset: Any | None = None) -> "PageDocument":
        """Read and validate a saved document in a fresh process or session."""
        source = Path(path)
        try:
            text = source.read_text(encoding="utf-8")
        except OSError as error:
            raise DocumentError(f"cannot read document {source}: {error}") from error
        try:
            return cls.from_json(text, charset=charset)
        except DocumentError as error:
            raise DocumentError(f"{source}: {error}") from error

    def to_dict(self) -> dict[str, Any]:
        charset_snapshot: dict[str, Any] | None = None
        if self.charset is not None and self._charset_view is not None:
            charset_snapshot = deepcopy(self.charset)
            charset_snapshot["characters"] = list(self._charset_view.characters)
        charset_snapshot_status = (
            "embedded"
            if charset_snapshot is not None
            else ("unavailable" if self.charset is not None else "none")
        )
        return {
            "schema_version": DOCUMENT_SCHEMA_VERSION,
            "doc_id": self.doc_id,
            "page_id": self.page_id,
            "page_sequence": self.page_sequence,
            "page_view": self.page_view,
            "source_image": deepcopy(self.source_image),
            "page_space": deepcopy(self.page_space),
            "transforms": deepcopy(self.transforms),
            "regions": deepcopy(self.regions),
            "reading_order": deepcopy(self.reading_order),
            "charset": deepcopy(self.charset),
            "charset_snapshot": charset_snapshot,
            "charset_snapshot_status": charset_snapshot_status,
            "labels": deepcopy(self.labels),
            "text": self.text(),
            "body_text": self.text(include_jiazhu=False),
            "revisions": deepcopy(self.revisions),
            "current_revision": self.current_revision,
            "machine_id": self.machine_id,
            "undo_stack": deepcopy(self._undo_stack),
        }


class _CharsetIdentityView:
    """Minimal membership adapter for a serialized charset identity snapshot."""

    def __init__(self, identity: dict[str, Any]) -> None:
        self._identity = identity

    def index(self) -> dict[str, int]:
        characters = self._identity.get("characters")
        if characters is None:
            return {}
        if isinstance(characters, list):
            return {character: position for position, character in enumerate(characters)}
        raise DocumentError("charset identity must include an ordered characters list for membership")


class _CharsetMembershipView:
    """Membership-only view; serialized documents do not need to repeat 27k characters."""

    def __init__(self, characters: Any) -> None:
        self.characters = tuple(characters)
        self._index = {
            character: position for position, character in enumerate(self.characters)
        }

    def index(self) -> dict[str, int]:
        return self._index


_CHARSET_IDENTITY_FIELDS = (
    "schema_version",
    "id",
    "identity_status",
    "classes",
    "digest",
    "ordering_sha256",
)
_LABEL_FIELDS = {
    "label",
    "decision",
    "score",
    "identity",
    "in_charset",
    "unencoded",
    "variant_of",
    "placeholder",
    "registration_status",
}
_REVISION_FIELDS = {
    "revision_id",
    "target",
    "operation",
    "before",
    "after",
    "actor_type",
    "actor_id",
    "reason_code",
    "evidence_refs",
    "supersedes",
    "created_at",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DocumentError(message)


def _validate_charset_identity(identity: Any, name: str = "charset") -> dict[str, Any]:
    _require(isinstance(identity, dict), f"{name} must be an object")
    for field in _CHARSET_IDENTITY_FIELDS:
        _require(field in identity, f"{name} is missing {field}")
    _require(isinstance(identity["schema_version"], str) and bool(identity["schema_version"]),
             f"{name}.schema_version must be a non-empty string")
    _require(isinstance(identity["id"], str) and bool(identity["id"]),
             f"{name}.id must be a non-empty string")
    _require(identity["identity_status"] in {"known", "unknown"},
             f"{name}.identity_status must be known or unknown")
    if identity["identity_status"] == "known":
        _require(identity["id"] != "unknown", f"{name} can not claim known identity with id unknown")
    else:
        _require(identity["id"] == "unknown", f"{name} unknown identity must use id 'unknown'")
    _require(isinstance(identity["classes"], int) and not isinstance(identity["classes"], bool)
             and identity["classes"] > 0, f"{name}.classes must be a positive integer")
    digest = identity["digest"]
    _require(isinstance(digest, str) and len(digest) == 16
             and all(ch in "0123456789abcdef" for ch in digest),
             f"{name}.digest must be 16 lowercase hex characters")
    ordering = identity["ordering_sha256"]
    _require(isinstance(ordering, str) and len(ordering) == 64
             and all(ch in "0123456789abcdef" for ch in ordering),
             f"{name}.ordering_sha256 must be 64 lowercase hex characters")
    return identity


def _validate_charset_snapshot(snapshot: Any, identity: dict[str, Any] | None) -> list[str]:
    _require(isinstance(snapshot, dict), "charset_snapshot must be an object")
    for field in _CHARSET_IDENTITY_FIELDS:
        _require(field in snapshot, f"charset_snapshot is missing {field}")
    characters = snapshot.get("characters")
    _require(isinstance(characters, list), "charset_snapshot.characters must be a list")
    _require(all(isinstance(char, str) and len(char) == 1 for char in characters),
             "charset_snapshot.characters must contain single Unicode characters")
    _require(len(set(characters)) == len(characters),
             "charset_snapshot.characters must not contain duplicates")
    _require(len(characters) == snapshot.get("classes"),
             "charset_snapshot classes does not match characters length")
    digest = hashlib.sha256("".join(characters).encode("utf-8")).hexdigest()[:16]
    ordering = hashlib.sha256(
        json.dumps(characters, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _require(snapshot.get("digest") == digest, "charset_snapshot digest does not match ordered characters")
    _require(snapshot.get("ordering_sha256") == ordering,
             "charset_snapshot ordering_sha256 does not match ordered characters")
    _validate_charset_identity(snapshot, "charset_snapshot")
    if identity is not None:
        for field in _CHARSET_IDENTITY_FIELDS:
            _require(snapshot.get(field) == identity.get(field),
                     f"charset_snapshot {field} disagrees with charset identity")
    return characters


def _resolve_charset(
    payload: dict[str, Any], charset: Any | None
) -> tuple[dict[str, Any] | None, list[str] | None]:
    identity = payload.get("charset")
    if identity is not None:
        _validate_charset_identity(identity)
    parameter_identity: dict[str, Any] | None = None
    parameter_characters: list[str] | None = None
    if charset is not None:
        try:
            parameter_identity = deepcopy(charset.identity())
            parameter_characters = list(charset.characters)
        except (AttributeError, TypeError) as error:
            raise DocumentError("explicit charset must expose identity() and characters") from error
        _validate_charset_identity(parameter_identity, "explicit charset")
        parameter_snapshot = {**parameter_identity, "characters": parameter_characters}
        _validate_charset_snapshot(parameter_snapshot, parameter_identity)
        if identity is not None:
            for field in _CHARSET_IDENTITY_FIELDS:
                _require(parameter_identity.get(field) == identity.get(field),
                         f"explicit charset {field} disagrees with document charset identity")
        else:
            identity = parameter_identity
    snapshot = payload.get("charset_snapshot")
    snapshot_characters: list[str] | None = None
    if snapshot is not None:
        _require(identity is not None, "charset_snapshot present without charset identity")
        snapshot_characters = _validate_charset_snapshot(snapshot, identity)
        if parameter_characters is not None:
            _require(parameter_characters == snapshot_characters,
                     "explicit charset characters disagree with charset_snapshot")
    if parameter_characters is not None:
        return identity, parameter_characters
    return identity, snapshot_characters


def _score_value(value: Any, name: str) -> None:
    if value is None:
        return
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(float(value)), f"{name} score must be finite or null")


def _validate_label_record(
    record: Any,
    name: str,
    charset_view: _CharsetMembershipView | None,
) -> None:
    _require(isinstance(record, dict), f"{name} must be an object")
    missing = _LABEL_FIELDS - set(record)
    _require(not missing, f"{name} is missing fields: {sorted(missing)}")
    decision = record["decision"]
    _require(decision in {"reject", "accept", "unencoded"},
             f"{name} has unsupported decision {decision!r}")
    _score_value(record["score"], name)
    if decision == "reject":
        _require(record["label"] is None, f"{name} rejected label must be null")
        _require(record["identity"] is None, f"{name} rejected identity must be null")
        _require(record["in_charset"] is False, f"{name} rejected in_charset must be false")
        _require(record["unencoded"] is False, f"{name} rejected unencoded must be false")
        _require(record["variant_of"] is None, f"{name} rejected variant_of must be null")
        _require(record["placeholder"] is None, f"{name} rejected placeholder must be null")
        _require(record["registration_status"] is None,
                 f"{name} rejected registration_status must be null")
        return
    label = _single_char(record["label"], f"{name}.label")
    _require(record["identity"] == f"char:ucd/u{ord(label):04x}",
             f"{name}.identity does not match label")
    if record["variant_of"] is not None:
        _single_char(record["variant_of"], f"{name}.variant_of")
    in_charset = record["in_charset"]
    _require(in_charset in (True, False, None), f"{name}.in_charset must be boolean or null")
    if charset_view is not None:
        _require(in_charset is (label in charset_view.index()),
                 f"{name}.in_charset disagrees with charset membership")
    _require(isinstance(record["unencoded"], bool), f"{name}.unencoded must be boolean")
    if decision == "unencoded":
        _require(record["unencoded"] is True, f"{name} unencoded flag must be true")
        _require(in_charset is not True, f"{name} in-charset label can not be unencoded")
        _require(isinstance(record["placeholder"], str) and bool(record["placeholder"]),
                 f"{name}.placeholder must be a non-empty string")
        _require(isinstance(record["registration_status"], str) and bool(record["registration_status"]),
                 f"{name}.registration_status must be a non-empty string")
        _require(record["score"] is None, f"{name} unencoded score must be null")
    else:
        _require(record["unencoded"] is False, f"{name} accept flag must not be unencoded")
        _require(in_charset is not False, f"{name} out-of-charset accept must be marked unencoded")
        _require(record["placeholder"] is None, f"{name}.placeholder must be null")
        _require(record["registration_status"] is None, f"{name}.registration_status must be null")


def _build_document_from_payload(
    payload: dict[str, Any], *, charset: Any | None
) -> PageDocument:
    _require(isinstance(payload, dict), "document payload must be a JSON object")
    schema = payload.get("schema_version")
    _require(schema in SUPPORTED_DOCUMENT_SCHEMAS,
             f"unsupported document schema version: {schema!r}")
    for field in ("doc_id", "page_id", "page_sequence", "page_view", "source_image",
                  "page_space", "transforms", "regions", "reading_order", "charset",
                  "labels", "text", "body_text", "revisions", "current_revision"):
        _require(field in payload, f"document payload is missing {field}")
    _require(isinstance(payload["doc_id"], str) and bool(payload["doc_id"].strip()),
             "doc_id must be a non-empty string")
    _require(isinstance(payload["page_id"], str) and bool(payload["page_id"].strip()),
             "page_id must be a non-empty string")
    _require(isinstance(payload["page_sequence"], (int, str)) and not isinstance(payload["page_sequence"], bool),
             "page_sequence must be an integer or string")
    _require(isinstance(payload["page_view"], str) and bool(payload["page_view"].strip()),
             "page_view must be a non-empty string")
    source_image = payload["source_image"]
    _require(isinstance(source_image, dict), "source_image must be an object")
    for field in ("asset_id", "width", "height"):
        _require(field in source_image, f"source_image is missing {field}")
    _require(isinstance(source_image["asset_id"], str) and bool(source_image["asset_id"].strip()),
             "source_image.asset_id must be a non-empty string")
    _require(isinstance(source_image.get("width"), int) and not isinstance(source_image.get("width"), bool)
             and source_image["width"] > 0,
             "source_image.width must be a positive integer")
    _require(isinstance(source_image.get("height"), int) and not isinstance(source_image.get("height"), bool)
             and source_image["height"] > 0,
             "source_image.height must be a positive integer")
    _require(isinstance(payload["page_space"], dict), "page_space must be an object")
    _require(isinstance(payload["transforms"], list)
             and all(isinstance(item, dict) for item in payload["transforms"]),
             "transforms must be a list of objects")
    _require(isinstance(payload["reading_order"], dict), "reading_order must be an object")
    _require(isinstance(payload["reading_order"].get("convention"), str)
             and bool(payload["reading_order"]["convention"]),
             "reading_order.convention must be a non-empty string")

    identity, charset_characters = _resolve_charset(payload, charset)
    snapshot_status = payload.get("charset_snapshot_status")
    if schema == DOCUMENT_SCHEMA_VERSION:
        _require(
            "charset_snapshot_status" in payload,
            "v2 document requires charset_snapshot_status",
        )
        _require(
            snapshot_status in {"embedded", "unavailable", "none"},
            "charset_snapshot_status must be embedded, unavailable or none",
        )
        if snapshot_status == "embedded":
            _require(
                payload.get("charset_snapshot") is not None and identity is not None,
                "embedded charset snapshot is missing",
            )
        elif snapshot_status == "unavailable":
            _require(
                payload.get("charset_snapshot") is None and identity is not None,
                "unavailable charset snapshot must have identity and no snapshot data",
            )
        else:
            _require(
                payload.get("charset_snapshot") is None and identity is None,
                "charset_snapshot_status none must not include charset identity or snapshot",
            )
    charset_view = _CharsetMembershipView(charset_characters) if charset_characters is not None else None

    regions_payload = payload["regions"]
    _require(isinstance(regions_payload, list) and bool(regions_payload),
             "regions must be a non-empty list")
    regions: list[dict[str, Any]] = []
    regions_by_id: dict[str, dict[str, Any]] = {}
    for index, region in enumerate(regions_payload):
        _require(isinstance(region, dict), f"region {index} must be an object")
        region_id = region.get("region_id")
        _require(isinstance(region_id, str) and bool(region_id), f"region {index} lacks region_id")
        _require(region_id not in regions_by_id, f"duplicate region_id: {region_id}")
        _require(region.get("type") in {"column", "char-cell", "jiazhu"},
                 f"region {region_id} has unsupported type {region.get('type')!r}")
        order = region.get("reading_order")
        _require(isinstance(order, int) and not isinstance(order, bool) and order > 0,
                 f"region {region_id} has invalid reading_order")
        for field in ("bbox_image", "bbox_page"):
            bbox = region.get(field)
            _require(isinstance(bbox, list) and len(bbox) == 4
                     and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                             and math.isfinite(float(value)) for value in bbox),
                     f"region {region_id}.{field} must be four finite numbers")
        if region["type"] in {"char-cell", "jiazhu"}:
            _require(isinstance(region.get("source_box_id"), str) and bool(region["source_box_id"]),
                     f"region {region_id} lacks source_box_id")
            _require(isinstance(region.get("parent_column_id"), str) and bool(region["parent_column_id"]),
                     f"region {region_id} lacks parent_column_id")
            _require(isinstance(region.get("parent_region_id"), str) and bool(region["parent_region_id"]),
                     f"region {region_id} lacks parent_region_id")
        _require(isinstance(region.get("evidence_ref"), str) and bool(region["evidence_ref"]),
                 f"region {region_id} lacks evidence_ref")
        regions.append(deepcopy(region))
        regions_by_id[region_id] = region
    column_ids = {region["region_id"] for region in regions if region["type"] == "column"}
    editable_ids = {region["region_id"] for region in regions if region["type"] in {"char-cell", "jiazhu"}}
    _require(bool(column_ids), "document must contain at least one column region")
    _require(bool(editable_ids), "document must contain at least one editable character region")
    for region in regions:
        if region["type"] in {"char-cell", "jiazhu"}:
            _require(region["parent_column_id"] in column_ids,
                     f"region {region['region_id']} has a broken parent_column_id")
            _require(region["parent_region_id"] in column_ids,
                     f"region {region['region_id']} has a broken parent_region_id")

    labels = payload["labels"]
    _require(isinstance(labels, dict), "labels must be an object")
    _require(set(labels) == editable_ids,
             "labels keys must equal editable region ids")
    for region_id, label_record in labels.items():
        _validate_label_record(label_record, f"labels[{region_id}]", charset_view)

    revisions = payload["revisions"]
    _require(isinstance(revisions, list) and bool(revisions), "revisions must be a non-empty list")
    first = revisions[0]
    _require(isinstance(first, dict), "first revision must be an object")
    provided_machine_id = payload.get("machine_id")
    if schema == DOCUMENT_SCHEMA_VERSION:
        _require(isinstance(provided_machine_id, str) and bool(provided_machine_id.strip()),
                 "v2 document requires a non-empty machine_id")
    if provided_machine_id is not None:
        _require(isinstance(provided_machine_id, str) and bool(provided_machine_id.strip()),
                 "machine_id must be a non-empty string")
    machine_id = provided_machine_id or first.get("actor_id")
    _require(isinstance(machine_id, str) and bool(machine_id.strip()),
             "cannot determine machine_id")
    raw_undo_stack = payload.get("undo_stack", None)
    if schema == DOCUMENT_SCHEMA_VERSION:
        _require("undo_stack" in payload and isinstance(raw_undo_stack, list),
                 "v2 document requires an undo_stack list")
    elif "undo_stack" in payload and raw_undo_stack is not None:
        _require(isinstance(raw_undo_stack, list), "undo_stack must be a list")

    seen_revision_ids: set[str] = set()
    pending_edits: list[tuple[str, str]] = []
    edit_revisions: dict[str, dict[str, Any]] = {}
    before_states: dict[str, dict[str, Any]] = {}
    simulated_labels: dict[str, dict[str, Any]] = {}

    for index, revision in enumerate(revisions):
        _require(isinstance(revision, dict), f"revision {index} must be an object")
        missing = _REVISION_FIELDS - set(revision)
        _require(not missing, f"revision {index} is missing fields: {sorted(missing)}")
        revision_id = revision["revision_id"]
        expected_id = f"revision:{payload['page_id']}/r{index + 1:03d}"
        _require(isinstance(revision_id, str) and revision_id == expected_id,
                 f"revision {index} has invalid revision_id {revision_id!r}; expected {expected_id!r}")
        _require(revision_id not in seen_revision_ids, f"duplicate revision_id: {revision_id}")
        seen_revision_ids.add(revision_id)
        operation = revision["operation"]
        _require(operation in {"machine", "edit", "undo"},
                 f"revision {revision_id} has unsupported operation {operation!r}")
        _require(isinstance(revision["actor_id"], str) and bool(revision["actor_id"].strip()),
                 f"revision {revision_id} requires actor_id")
        _require(revision["reason_code"] in REASON_CODES,
                 f"revision {revision_id} has invalid reason_code")
        _require(isinstance(revision["evidence_refs"], list)
                 and all(isinstance(ref, str) and bool(ref) for ref in revision["evidence_refs"]),
                 f"revision {revision_id} evidence_refs must be a list of strings")
        _require(isinstance(revision["created_at"], str) and bool(revision["created_at"]),
                 f"revision {revision_id} requires created_at")
        _require(isinstance(revision["target"], str) and bool(revision["target"]),
                 f"revision {revision_id} requires target")
        if index == 0:
            _require(operation == "machine", "first revision must be the machine original")
            _require(revision["actor_type"] == "machine", "machine original actor_type must be machine")
            _require(revision["actor_id"] == machine_id,
                     "machine original actor_id disagrees with machine_id")
            _require(revision["target"] == payload["page_id"],
                     "machine original target must equal page_id")
            _require(revision["before"] is None, "machine original must have before: null")
            _require(revision["supersedes"] is None, "machine original must not supersede another revision")
            after = revision["after"]
            _require(isinstance(after, dict) and set(after) == {"labels", "text"},
                     "machine original after must contain labels and text")
            _require(isinstance(after["labels"], dict) and set(after["labels"]) == editable_ids,
                     "machine original labels keys must equal editable region ids")
            for region_id, label_record in after["labels"].items():
                _validate_label_record(label_record, f"{revision_id}.after.labels[{region_id}]", charset_view)
            simulated_labels = deepcopy(after["labels"])
            _require(isinstance(after["text"], str), "machine original text must be a string")
            _require(_text_from_labels(simulated_labels, regions) == after["text"],
                     "machine original text disagrees with its labels")
            continue

        previous_id = revisions[index - 1]["revision_id"]
        _require(revision["actor_type"] == "human", "edit/undo revision actor_type must be human")
        _require(revision["target"] in editable_ids,
                 f"revision {revision_id} target is not an editable region")
        _require(revision["supersedes"] == previous_id,
                 f"revision {revision_id} supersedes does not reference the previous revision")
        before = revision["before"]
        after = revision["after"]
        _require(isinstance(before, dict) and set(before) == {"label", "text", "source_revision"},
                 f"revision {revision_id}.before is malformed")
        _require(isinstance(after, dict) and set(after) == {"label", "text"},
                 f"revision {revision_id}.after is malformed")
        _require(before["source_revision"] == revision["supersedes"],
                 f"revision {revision_id}.before.source_revision does not match supersedes")
        _require(isinstance(before["text"], str) and isinstance(after["text"], str),
                 f"revision {revision_id} before/after text must be strings")
        _validate_label_record(before["label"], f"revision {revision_id}.before.label", charset_view)
        _validate_label_record(after["label"], f"revision {revision_id}.after.label", charset_view)
        target = revision["target"]
        _require(simulated_labels[target] == before["label"],
                 f"revision {revision_id}.before.label does not match replay state")
        _require(_text_from_labels(simulated_labels, regions) == before["text"],
                 f"revision {revision_id}.before.text does not match replay state")
        if operation == "edit":
            before_states[revision_id] = {
                "labels": deepcopy(simulated_labels),
                "text": before["text"],
                "regions": deepcopy(regions),
                "reading_order": deepcopy(payload["reading_order"]),
            }
            simulated_labels[target] = deepcopy(after["label"])
            pending_edits.append((revision_id, target))
            edit_revisions[revision_id] = revision
        else:
            _require(bool(pending_edits), f"revision {revision_id} undo has no pending edit")
            edit_id, edit_target = pending_edits[-1]
            _require(revision.get("undoes") == edit_id,
                     f"revision {revision_id}.undoes does not reference the latest pending edit")
            _require(target == edit_target,
                     f"revision {revision_id} undo target does not match its edit")
            pending_edits.pop()
            simulated_labels[target] = deepcopy(after["label"])
        _require(_text_from_labels(simulated_labels, regions) == after["text"],
                 f"revision {revision_id}.after.text does not match replay state")

    _require(simulated_labels == labels,
             "current labels disagree with the validated revision replay")
    _require(payload["text"] == _text_from_labels(simulated_labels, regions),
             "document text disagrees with current labels/geometry")
    _require(payload["body_text"] == _text_from_labels(simulated_labels, regions, include_jiazhu=False),
             "document body_text disagrees with current labels/geometry")
    _require(payload["current_revision"] == revisions[-1]["revision_id"],
             "current_revision must equal the last revision id")

    reconstructed_stack: list[dict[str, Any]] = []
    for edit_id, target in pending_edits:
        state = before_states[edit_id]
        reconstructed_stack.append(
            {
                "state": deepcopy(state),
                "target": target,
                "edit_revision_id": edit_id,
                "actor_id": edit_revisions[edit_id]["actor_id"],
            }
        )
    if raw_undo_stack is not None:
        _require(raw_undo_stack == reconstructed_stack,
                 "undo_stack does not match the validated pending edits")

    return PageDocument(
        doc_id=payload["doc_id"],
        page_id=payload["page_id"],
        page_sequence=payload["page_sequence"],
        page_view=payload["page_view"],
        source_image=deepcopy(source_image),
        page_space=deepcopy(payload["page_space"]),
        transforms=deepcopy(payload["transforms"]),
        regions=regions,
        reading_order=deepcopy(payload["reading_order"]),
        labels=deepcopy(simulated_labels),
        charset=deepcopy(identity),
        charset_members=charset_characters,
        revisions=deepcopy(revisions),
        current_revision=payload["current_revision"],
        machine_id=machine_id,
        undo_stack=reconstructed_stack,
    )


def create_document(
    *,
    doc_id: str,
    page_id: str,
    layout: dict[str, Any],
    reads: Mapping[str, Any],
    source_image: dict[str, Any],
    charset: Any | None = None,
    page_sequence: int | str = "unknown",
    page_view: str = "unknown",
    page_space: dict[str, Any] | None = None,
    transforms: list[dict[str, Any]] | None = None,
    machine_id: str = "model:ocr-rec/base-v1",
    created_at: str | None = None,
) -> PageDocument:
    """Build a page document from layout geometry and machine reads."""
    if not doc_id or not page_id:
        raise DocumentError("doc_id and page_id must be explicit")
    if not isinstance(source_image, dict):
        raise DocumentError("source_image must be a mapping with asset_id, width, height")
    required = {"asset_id", "width", "height"}
    if not required.issubset(source_image):
        raise DocumentError("source_image requires asset_id, width and height")
    source = deepcopy(source_image)
    source.setdefault("asset_version", 1)
    width, height = source.get("width"), source.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise DocumentError("source_image width and height must be positive integers")
    space = deepcopy(page_space) if page_space is not None else {
        "origin": "top-left",
        "width": width,
        "height": height,
        "unit": "px",
    }
    charset_payload: dict[str, Any] | None = None
    charset_members: Any | None = None
    if charset is not None:
        charset_payload = charset.identity()
        charset_members = tuple(charset.characters)
    regions_in = sorted(layout.get("regions", []), key=lambda item: item["reading_order"])
    if not regions_in:
        raise DocumentError("layout has no regions")
    regions: list[dict[str, Any]] = []
    labels: dict[str, dict[str, Any]] = {}
    for region in regions_in:
        region_id = region["region_id"]
        if region_id in labels:
            raise DocumentError(f"duplicate region_id: {region_id}")
        source_box_id = region["source_box_id"]
        bbox = deepcopy(region["bbox"])
        new_region = {
            "region_id": region_id,
            "source_box_id": source_box_id,
            "type": region["type"],
            "parent_region_id": region.get("parent_region_id"),
            "parent_column_id": region.get("parent_column_id"),
            "column_id": region.get("column_id"),
            "bbox_image": bbox,
            "bbox_page": deepcopy(bbox),
            "reading_order": region["reading_order"],
            "evidence_ref": source["asset_id"],
        }
        if "lane_index" in region:
            new_region["lane_index"] = region["lane_index"]
        regions.append(new_region)
        labels[region_id] = _read_to_label(reads.get(source_box_id), charset)
    order = deepcopy(layout["reading_order"])
    columns = [
        {
            "column_id": column["column_id"],
            "region_id": column["column_id"],
            "type": "column",
            "parent_region_id": None,
            "bbox_image": deepcopy(column["bbox"]),
            "bbox_page": deepcopy(column["bbox"]),
            "reading_order": column["reading_order"],
            "evidence_ref": source["asset_id"],
        }
        for column in sorted(layout["columns"], key=lambda item: item["reading_order"])
    ]
    revision_id = f"revision:{page_id}/r001"
    first_text = "".join(
        labels[region["region_id"]]["label"] or "" for region in regions
    )
    first_revision = {
        "revision_id": revision_id,
        "target": page_id,
        "operation": "machine",
        "before": None,
        "after": {"labels": deepcopy(labels), "text": first_text},
        "actor_type": "machine",
        "actor_id": machine_id,
        "reason_code": "ocr-error",
        "evidence_refs": [str(source["asset_id"])],
        "supersedes": None,
        "created_at": created_at or _utc_now(),
    }
    return PageDocument(
        doc_id=doc_id,
        page_id=page_id,
        page_sequence=page_sequence,
        page_view=page_view,
        source_image=source,
        page_space=space,
        transforms=list(transforms or []),
        regions=columns + regions,
        reading_order=order,
        labels=labels,
        charset=charset_payload,
        charset_members=charset_members,
        revisions=[first_revision],
        current_revision=revision_id,
        machine_id=machine_id,
    )
