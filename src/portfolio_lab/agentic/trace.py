"""Structured trace: append-only events with a hash chain.

A run that cannot show its steps cannot be audited or replayed.
:class:`TraceRecorder` appends events with:

- a monotonic sequence number starting at 0 (logical time only --
  no wall-clock timestamps, so identical runs trace identically);
- a kind from a closed vocabulary (unknown kinds fail closed);
- a JSON-canonical payload;
- a hash chain: each event hashes the previous event's hash plus
  its own canonical content, so deleting, reordering, or editing
  any event breaks validation of everything after it.

Serialization is JSONL (one canonical JSON object per line), the
shape log pipelines already understand. Parsing validates the full
chain; a trace that fails validation raises
:class:`TraceIntegrityError` and yields nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable

from .contracts import canonical_json, content_hash
from .errors import TraceIntegrityError, ValidationError

EVENT_KINDS = (
    "config_validated",
    "prompt_rendered",
    "allocation_chosen",
    "approval_requested",
    "approval_granted",
    "approval_denied",
    "budget_reserved",
    "budget_committed",
    "budget_refunded",
    "execution_started",
    "execution_succeeded",
    "execution_failed",
    "retry_scheduled",
    "idempotent_replay",
    "experiment_completed",
    "gate_evaluated",
    "result_recorded",
)

_GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class TraceEvent:
    seq: int
    kind: str
    payload: dict[str, Any]
    prev_hash: str
    event_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "event_hash": self.event_hash,
        }


def _event_hash(seq: int, kind: str, payload: dict, prev_hash: str) -> str:
    return content_hash(
        {"seq": seq, "kind": kind, "payload": payload, "prev_hash": prev_hash}
    )


class TraceRecorder:
    """Append-only trace builder. Not thread-safe by design (mock)."""

    def __init__(self) -> None:
        self._events: list[TraceEvent] = []

    def append(self, kind: str, payload: dict[str, Any] | None = None) -> TraceEvent:
        if kind not in EVENT_KINDS:
            raise ValidationError(
                f"unknown trace event kind {kind!r}; "
                f"vocabulary is closed: {EVENT_KINDS}"
            )
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise ValidationError("trace payload must be a dict")
        # Canonical-JSON check now, not at serialization time: a
        # payload that cannot be canonicalized must never enter
        # the chain (it could not be replayed or hashed stably).
        canonical_json(payload)
        seq = len(self._events)
        prev_hash = self._events[-1].event_hash if self._events else _GENESIS_HASH
        event = TraceEvent(
            seq=seq,
            kind=kind,
            payload=dict(payload),
            prev_hash=prev_hash,
            event_hash=_event_hash(seq, kind, payload, prev_hash),
        )
        self._events.append(event)
        return event

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        return tuple(self._events)

    @property
    def head_hash(self) -> str:
        return self._events[-1].event_hash if self._events else _GENESIS_HASH

    def kinds(self) -> tuple[str, ...]:
        return tuple(event.kind for event in self._events)

    def to_jsonl(self) -> str:
        return "".join(
            canonical_json(event.to_dict()) + "\n" for event in self._events
        )


def validate_events(events: Iterable[TraceEvent]) -> tuple[TraceEvent, ...]:
    """Validate sequence, vocabulary, and hash chain; return as tuple."""
    checked = tuple(events)
    prev_hash = _GENESIS_HASH
    for expected_seq, event in enumerate(checked):
        if not isinstance(event, TraceEvent):
            raise TraceIntegrityError("trace contains a non-TraceEvent entry")
        if event.seq != expected_seq:
            raise TraceIntegrityError(
                f"trace sequence gap: expected {expected_seq}, got {event.seq}"
            )
        if event.kind not in EVENT_KINDS:
            raise TraceIntegrityError(f"unknown trace event kind {event.kind!r}")
        if not isinstance(event.payload, dict):
            raise TraceIntegrityError(f"event {event.seq}: payload must be a dict")
        if event.prev_hash != prev_hash:
            raise TraceIntegrityError(
                f"event {event.seq}: prev_hash does not match chain head"
            )
        try:
            expected_hash = _event_hash(
                event.seq, event.kind, event.payload, event.prev_hash
            )
        except ValidationError as exc:
            raise TraceIntegrityError(
                f"event {event.seq}: payload not canonicalizable: {exc}"
            ) from exc
        if event.event_hash != expected_hash:
            raise TraceIntegrityError(
                f"event {event.seq}: event_hash mismatch (tampered payload?)"
            )
        prev_hash = event.event_hash
    return checked


def parse_jsonl(text: str) -> tuple[TraceEvent, ...]:
    """Parse and validate a JSONL trace; any defect rejects all of it."""
    if not isinstance(text, str):
        raise TraceIntegrityError("trace text must be a string")
    events: list[TraceEvent] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise TraceIntegrityError(f"trace line {line_number}: blank line")
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceIntegrityError(
                f"trace line {line_number}: invalid JSON: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise TraceIntegrityError(f"trace line {line_number}: not an object")
        if set(data) != {"seq", "kind", "payload", "prev_hash", "event_hash"}:
            raise TraceIntegrityError(
                f"trace line {line_number}: fields must be exactly "
                "seq/kind/payload/prev_hash/event_hash"
            )
        events.append(
            TraceEvent(
                seq=data["seq"],
                kind=data["kind"],
                payload=data["payload"],
                prev_hash=data["prev_hash"],
                event_hash=data["event_hash"],
            )
        )
    return validate_events(events)
