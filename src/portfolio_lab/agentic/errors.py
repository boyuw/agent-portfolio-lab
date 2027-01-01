"""Typed errors for the agentic layer.

Every boundary in this subpackage fails closed with one of these
errors instead of silently coercing, defaulting, or proceeding.
Callers can catch :class:`AgenticError` for "the guardrail said no"
and still distinguish *which* guardrail via the subclass.
"""

from __future__ import annotations


class AgenticError(Exception):
    """Base class for every fail-closed rejection in this subpackage."""


class ValidationError(AgenticError):
    """A typed boundary rejected its input (type, range, or shape)."""


class UnknownVersionError(AgenticError):
    """A prompt/config version was requested that is not registered."""


class VersionConflictError(AgenticError):
    """A version label was re-registered with different content."""


class BudgetExceededError(AgenticError):
    """A spend/reservation would exceed the budget cap.

    Raised *before* execution: the guarded action never runs.
    """


class ApprovalDeniedError(AgenticError):
    """Approval was denied or no approver was configured.

    Raised *before* execution: the guarded action never runs.
    """


class IdempotencyConflictError(AgenticError):
    """An idempotency key was reused with a different payload."""


class RetryExhaustedError(AgenticError):
    """All retry attempts failed; carries the attempt count."""

    def __init__(self, message: str, *, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


class GuardTimeoutError(AgenticError):
    """The injected clock passed the deadline (cooperative timeout)."""


class TraceIntegrityError(AgenticError):
    """A structured trace failed sequence or hash-chain validation."""


class ReplayMismatchError(AgenticError):
    """A recorded run does not replay to its recorded result."""


class GateBlockedError(AgenticError):
    """The sealed gate BLOCKed (or ABSTAINed on) a proposal."""
