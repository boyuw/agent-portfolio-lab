"""Guardrails (mock, in-process): the contract, not the infra.

Five guardrails an agent executor needs, each fail-closed and each
testable without wall clocks, threads, or a network:

- **Idempotency** -- same key + same payload returns the cached
  result without re-executing; same key + different payload raises.
- **Retry** -- bounded attempts, deterministic backoff schedule,
  injected sleeper (tests record delays instead of sleeping).
- **Timeout** -- cooperative check against an injected clock;
  documented as a mock: it cannot preempt running code.
- **Budget** -- reserve/commit/refund ledger; overspend raises
  before execution, never after.
- **Approval** -- mock approver; denial, or no approver configured
  at all, blocks execution (fail closed, not fail open).

:class:`GuardedExecutor` composes them in a fixed order:
idempotency lookup -> approval -> budget reservation -> execution
(with retry + timeout checks) -> budget commit (refund on failure)
-> idempotency record. An idempotent replay therefore needs no new
approval and spends no new budget: it was approved and paid for
when it first ran.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from .contracts import content_hash, require_finite_number, require_int, require_name
from .errors import (
    ApprovalDeniedError,
    BudgetExceededError,
    GuardTimeoutError,
    IdempotencyConflictError,
    RetryExhaustedError,
    ValidationError,
)
from .trace import TraceRecorder

T = TypeVar("T")


# ---------------------------------------------------------------- budget


@dataclass
class BudgetLedger:
    """Reserve/commit/refund ledger with a hard cap.

    ``spent`` only moves on commit; a reservation holds funds so
    concurrent-ish sequences cannot both pass the cap check, and a
    failed execution refunds its reservation in full.
    """

    cap: float
    _spent: float = field(default=0.0, init=False)
    _reserved: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.cap = require_finite_number("budget cap", self.cap, lo=0.0)
        if self.cap <= 0:
            raise ValidationError("budget cap must be > 0")

    @property
    def spent(self) -> float:
        return self._spent

    @property
    def reserved(self) -> float:
        return self._reserved

    @property
    def remaining(self) -> float:
        return self.cap - self._spent - self._reserved

    def _amount(self, amount: Any) -> float:
        value = require_finite_number("amount", amount, lo=0.0)
        if value <= 0:
            raise ValidationError("amount must be > 0")
        return value

    def reserve(self, amount: float) -> float:
        value = self._amount(amount)
        if value > self.remaining:
            raise BudgetExceededError(
                f"reserve {value:g} exceeds remaining budget "
                f"{self.remaining:g} (cap {self.cap:g}, spent {self._spent:g})"
            )
        self._reserved += value
        return value

    def commit(self, amount: float) -> None:
        value = self._amount(amount)
        if value > self._reserved:
            raise ValidationError(
                f"commit {value:g} exceeds reserved {self._reserved:g}"
            )
        self._reserved -= value
        self._spent += value

    def refund(self, amount: float) -> None:
        value = self._amount(amount)
        if value > self._reserved:
            raise ValidationError(
                f"refund {value:g} exceeds reserved {self._reserved:g}"
            )
        self._reserved -= value


# ---------------------------------------------------------------- approval


@dataclass(frozen=True)
class ApprovalRequest:
    action: str
    cost: float
    payload_hash: str


@dataclass(frozen=True)
class ApprovalToken:
    action: str
    cost: float
    payload_hash: str
    approver: str


class MockApprover:
    """Deterministic approver for tests/demos.

    ``decisions`` maps action name -> bool. An action with no entry
    is denied unless ``default`` is explicitly True -- the mock
    fails closed like the real thing should.
    """

    def __init__(
        self,
        decisions: dict[str, bool] | None = None,
        *,
        default: bool = False,
        name: str = "mock-approver",
    ) -> None:
        self._decisions = dict(decisions or {})
        for action, decision in self._decisions.items():
            require_name("approval action", action)
            if not isinstance(decision, bool):
                raise ValidationError("approval decisions must be bool")
        if not isinstance(default, bool):
            raise ValidationError("approval default must be bool")
        self._default = default
        self.name = require_name("approver name", name)
        self.requests: list[ApprovalRequest] = []

    def __call__(self, request: ApprovalRequest) -> bool:
        self.requests.append(request)
        return self._decisions.get(request.action, self._default)


class ApprovalGate:
    """Approval check; no approver configured means deny everything."""

    def __init__(
        self,
        approver: Callable[[ApprovalRequest], bool] | None = None,
        *,
        approver_name: str = "mock-approver",
    ) -> None:
        self._approver = approver
        self._approver_name = approver_name

    def require(self, action: str, cost: float, payload_hash: str) -> ApprovalToken:
        require_name("action", action)
        checked_cost = require_finite_number("cost", cost, lo=0.0)
        request = ApprovalRequest(
            action=action, cost=checked_cost, payload_hash=payload_hash
        )
        if self._approver is None:
            raise ApprovalDeniedError(
                f"no approver configured; action {action!r} denied (fail closed)"
            )
        decision = self._approver(request)
        if decision is not True:
            # Anything that is not an explicit True -- False, None,
            # a truthy string from a buggy approver -- is a denial.
            raise ApprovalDeniedError(f"approval denied for action {action!r}")
        return ApprovalToken(
            action=action,
            cost=checked_cost,
            payload_hash=payload_hash,
            approver=self._approver_name,
        )


# ---------------------------------------------------------------- idempotency


class IdempotencyStore:
    """Key -> (payload hash, result). Conflicts fail closed.

    A failed execution is *not* cached: the same key may be retried
    after a failure. A successful one is cached forever (in this
    mock's lifetime), and replaying it returns the original result
    object without re-executing.
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, Any]] = {}

    def lookup(self, key: str, payload_hash: str) -> tuple[bool, Any]:
        """Return ``(hit, result)``; raise on key/payload conflict."""
        require_name("idempotency key", key)
        entry = self._entries.get(key)
        if entry is None:
            return (False, None)
        stored_hash, result = entry
        if stored_hash != payload_hash:
            raise IdempotencyConflictError(
                f"idempotency key {key!r} reused with a different payload"
            )
        return (True, result)

    def record(self, key: str, payload_hash: str, result: Any) -> None:
        require_name("idempotency key", key)
        hit, _ = self.lookup(key, payload_hash)
        if hit:
            raise IdempotencyConflictError(
                f"idempotency key {key!r} already recorded"
            )
        self._entries[key] = (payload_hash, result)

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------- retry/timeout


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retries with a deterministic exponential schedule."""

    max_attempts: int = 3
    base_delay: float = 0.1
    multiplier: float = 2.0
    max_delay: float = 1.0

    def __post_init__(self) -> None:
        require_int("max_attempts", self.max_attempts, lo=1, hi=10)
        require_finite_number("base_delay", self.base_delay, lo=0.0)
        require_finite_number("multiplier", self.multiplier, lo=1.0)
        require_finite_number("max_delay", self.max_delay, lo=0.0)
        if self.max_delay < self.base_delay:
            raise ValidationError("max_delay must be >= base_delay")

    def delays(self) -> tuple[float, ...]:
        """Delay before attempt 2, 3, ... (length max_attempts - 1)."""
        schedule: list[float] = []
        delay = self.base_delay
        for _ in range(self.max_attempts - 1):
            schedule.append(min(delay, self.max_delay))
            delay *= self.multiplier
        return tuple(schedule)

    def run(
        self,
        fn: Callable[[], T],
        *,
        sleeper: Callable[[float], None] = time.sleep,
        trace: TraceRecorder | None = None,
        action: str = "action",
    ) -> T:
        """Run ``fn`` until success or the attempt bound is hit.

        Guardrail rejections (budget/approval/validation) are not
        retryable -- retrying a "no" is how agents burn budget --
        so :class:`ValidationError`, :class:`BudgetExceededError`,
        and :class:`ApprovalDeniedError` propagate immediately.
        """
        non_retryable = (ValidationError, BudgetExceededError, ApprovalDeniedError)
        last_error: Exception | None = None
        delays = self.delays()
        for attempt in range(1, self.max_attempts + 1):
            try:
                return fn()
            except non_retryable:
                raise
            except Exception as exc:  # noqa: BLE001 - retry boundary
                last_error = exc
                if attempt >= self.max_attempts:
                    break
                delay = delays[attempt - 1]
                if trace is not None:
                    trace.append(
                        "retry_scheduled",
                        {"action": action, "attempt": attempt, "delay": delay},
                    )
                sleeper(delay)
        raise RetryExhaustedError(
            f"{action} failed after {self.max_attempts} attempt(s): {last_error}",
            attempts=self.max_attempts,
        ) from last_error


class TimeoutGuard:
    """Cooperative timeout against an injected clock (mock).

    ``check()`` raises once the clock passes the deadline. It
    cannot preempt code that never checks -- that limitation is
    the point of calling it a mock; a real executor would enforce
    the deadline out-of-process.
    """

    def __init__(
        self,
        deadline_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.deadline_seconds = require_finite_number(
            "deadline_seconds", deadline_seconds, lo=0.0
        )
        if self.deadline_seconds <= 0:
            raise ValidationError("deadline_seconds must be > 0")
        self._clock = clock
        self._started_at: float | None = None

    def start(self) -> None:
        self._started_at = self._clock()

    def elapsed(self) -> float:
        if self._started_at is None:
            raise ValidationError("timeout guard not started")
        return self._clock() - self._started_at

    def check(self) -> None:
        if self.elapsed() > self.deadline_seconds:
            raise GuardTimeoutError(
                f"deadline {self.deadline_seconds:g}s exceeded "
                f"(elapsed {self.elapsed():g}s)"
            )


class FakeClock:
    """Manually advanced clock for deterministic timeout tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValidationError("fake clock cannot go backwards")
        self._now += seconds


# ---------------------------------------------------------------- executor


class GuardedExecutor:
    """Compose the guardrails around one callable action.

    Order (see module docstring) is fixed and traced. ``cost`` is
    charged to the budget only on success; failure refunds the
    reservation, so a crashed action does not silently spend.
    """

    def __init__(
        self,
        *,
        budget: BudgetLedger,
        approval: ApprovalGate,
        idempotency: IdempotencyStore | None = None,
        retry: RetryPolicy | None = None,
        timeout: TimeoutGuard | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        trace: TraceRecorder | None = None,
    ) -> None:
        self._budget = budget
        self._approval = approval
        self._idempotency = idempotency if idempotency is not None else IdempotencyStore()
        self._retry = retry if retry is not None else RetryPolicy(max_attempts=1)
        self._timeout = timeout
        self._sleeper = sleeper
        self._trace = trace

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._trace is not None:
            self._trace.append(kind, payload)

    def execute(
        self,
        *,
        action: str,
        cost: float,
        payload: dict[str, Any],
        fn: Callable[[], T],
        idempotency_key: str,
        requires_approval: bool = True,
    ) -> T:
        require_name("action", action)
        require_name("idempotency key", idempotency_key)
        if not isinstance(payload, dict):
            raise ValidationError("payload must be a dict")
        checked_cost = require_finite_number("cost", cost, lo=0.0)
        if checked_cost <= 0:
            raise ValidationError("cost must be > 0")
        if not isinstance(requires_approval, bool):
            raise ValidationError("requires_approval must be bool")
        payload_hash = content_hash(payload)

        hit, cached = self._idempotency.lookup(idempotency_key, payload_hash)
        if hit:
            self._emit(
                "idempotent_replay",
                {"action": action, "idempotency_key": idempotency_key},
            )
            return cached

        if requires_approval:
            self._emit(
                "approval_requested", {"action": action, "cost": checked_cost}
            )
            try:
                self._approval.require(action, checked_cost, payload_hash)
            except ApprovalDeniedError:
                self._emit("approval_denied", {"action": action})
                raise
            self._emit("approval_granted", {"action": action})

        # Reserve before execution: overspend must never run the action.
        self._budget.reserve(checked_cost)
        self._emit(
            "budget_reserved", {"action": action, "cost": checked_cost}
        )

        def attempt() -> T:
            if self._timeout is not None:
                self._timeout.check()
            result = fn()
            if self._timeout is not None:
                self._timeout.check()
            return result

        try:
            if self._timeout is not None:
                self._timeout.start()
            self._emit("execution_started", {"action": action})
            result = self._retry.run(
                attempt,
                sleeper=self._sleeper,
                trace=self._trace,
                action=action,
            )
        except Exception:
            self._budget.refund(checked_cost)
            self._emit(
                "budget_refunded", {"action": action, "cost": checked_cost}
            )
            self._emit("execution_failed", {"action": action})
            raise

        self._budget.commit(checked_cost)
        self._emit("budget_committed", {"action": action, "cost": checked_cost})
        self._emit("execution_succeeded", {"action": action})
        self._idempotency.record(idempotency_key, payload_hash, result)
        return result
