"""Guardrails: idempotency, retry, timeout, budget, approval."""

import pytest

from portfolio_lab.agentic.errors import (
    ApprovalDeniedError,
    BudgetExceededError,
    GuardTimeoutError,
    IdempotencyConflictError,
    RetryExhaustedError,
    ValidationError,
)
from portfolio_lab.agentic.guardrails import (
    ApprovalGate,
    BudgetLedger,
    FakeClock,
    GuardedExecutor,
    IdempotencyStore,
    MockApprover,
    RetryPolicy,
    TimeoutGuard,
)
from portfolio_lab.agentic.trace import TraceRecorder


def make_executor(*, cap=10.0, decisions=None, default=True, **kwargs):
    budget = BudgetLedger(cap=cap)
    approver = MockApprover(decisions or {}, default=default)
    executor = GuardedExecutor(
        budget=budget,
        approval=ApprovalGate(approver),
        sleeper=lambda _delay: None,
        **kwargs,
    )
    return executor, budget, approver


# ------------------------------------------------------------------- budget


def test_budget_reserve_commit_refund():
    ledger = BudgetLedger(cap=10.0)
    ledger.reserve(4.0)
    assert ledger.remaining == 6.0
    ledger.commit(4.0)
    assert ledger.spent == 4.0 and ledger.reserved == 0.0
    ledger.reserve(3.0)
    ledger.refund(3.0)
    assert ledger.spent == 4.0 and ledger.remaining == 6.0


def test_budget_overspend_fails_closed():
    ledger = BudgetLedger(cap=5.0)
    with pytest.raises(BudgetExceededError):
        ledger.reserve(5.01)
    ledger.reserve(5.0)
    with pytest.raises(BudgetExceededError):
        ledger.reserve(0.01)
    with pytest.raises(ValidationError):
        BudgetLedger(cap=0.0)
    with pytest.raises(ValidationError):
        ledger.reserve(True)
    with pytest.raises(ValidationError):
        ledger.commit(99.0)  # more than reserved


# ----------------------------------------------------------------- approval


def test_no_approver_denies_everything():
    gate = ApprovalGate(None)
    with pytest.raises(ApprovalDeniedError):
        gate.require("anything", 1.0, "hash")


def test_mock_approver_fails_closed_by_default():
    approver = MockApprover({"known": True})
    gate = ApprovalGate(approver)
    token = gate.require("known", 1.0, "hash")
    assert token.action == "known"
    with pytest.raises(ApprovalDeniedError):
        gate.require("unknown-action", 1.0, "hash")


def test_truthy_non_true_approval_is_denial():
    gate = ApprovalGate(lambda request: "yes")  # buggy approver
    with pytest.raises(ApprovalDeniedError):
        gate.require("act", 1.0, "hash")


# -------------------------------------------------------------- idempotency


def test_idempotency_store_conflict():
    store = IdempotencyStore()
    assert store.lookup("k", "h1") == (False, None)
    store.record("k", "h1", {"result": 1})
    assert store.lookup("k", "h1") == (True, {"result": 1})
    with pytest.raises(IdempotencyConflictError):
        store.lookup("k", "different-hash")


def test_executor_idempotent_replay_does_not_reexecute_or_respend():
    executor, budget, _approver = make_executor()
    calls = []

    def action():
        calls.append(1)
        return {"value": 42}

    first = executor.execute(
        action="run", cost=3.0, payload={"x": 1}, fn=action,
        idempotency_key="key-1",
    )
    second = executor.execute(
        action="run", cost=3.0, payload={"x": 1}, fn=action,
        idempotency_key="key-1",
    )
    assert first == second == {"value": 42}
    assert len(calls) == 1
    assert budget.spent == 3.0


def test_executor_same_key_different_payload_conflicts():
    executor, _budget, _approver = make_executor()
    executor.execute(
        action="run", cost=1.0, payload={"x": 1}, fn=lambda: 1,
        idempotency_key="key-1",
    )
    with pytest.raises(IdempotencyConflictError):
        executor.execute(
            action="run", cost=1.0, payload={"x": 2}, fn=lambda: 2,
            idempotency_key="key-1",
        )


def test_failed_execution_not_cached_and_refunded():
    executor, budget, _approver = make_executor()
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("boom")
        return "ok"

    with pytest.raises(RetryExhaustedError):
        executor.execute(
            action="run", cost=2.0, payload={}, fn=flaky,
            idempotency_key="key-1",
        )
    assert budget.spent == 0.0 and budget.reserved == 0.0
    # Same key may retry after failure.
    result = executor.execute(
        action="run", cost=2.0, payload={}, fn=flaky,
        idempotency_key="key-1",
    )
    assert result == "ok"
    assert budget.spent == 2.0


# -------------------------------------------------------------------- retry


def test_retry_schedule_deterministic_and_bounded():
    policy = RetryPolicy(max_attempts=4, base_delay=0.1, multiplier=2.0, max_delay=0.25)
    assert policy.delays() == (0.1, 0.2, 0.25)
    with pytest.raises(ValidationError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValidationError):
        RetryPolicy(base_delay=1.0, max_delay=0.5)


def test_retry_recovers_and_records_delays():
    policy = RetryPolicy(max_attempts=3, base_delay=0.1)
    sleeps = []
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("not yet")
        return "done"

    assert policy.run(flaky, sleeper=sleeps.append) == "done"
    assert sleeps == [0.1, 0.2]


def test_retry_exhaustion_reports_attempts():
    policy = RetryPolicy(max_attempts=2, base_delay=0.0)

    def always_fails():
        raise RuntimeError("nope")

    with pytest.raises(RetryExhaustedError) as excinfo:
        policy.run(always_fails, sleeper=lambda _d: None)
    assert excinfo.value.attempts == 2


def test_guardrail_rejections_are_not_retried():
    policy = RetryPolicy(max_attempts=5, base_delay=0.0)
    calls = []

    def denied():
        calls.append(1)
        raise ApprovalDeniedError("no")

    with pytest.raises(ApprovalDeniedError):
        policy.run(denied, sleeper=lambda _d: None)
    assert len(calls) == 1


# ------------------------------------------------------------------ timeout


def test_timeout_fires_on_injected_clock():
    clock = FakeClock()
    guard = TimeoutGuard(5.0, clock=clock)
    guard.start()
    clock.advance(4.0)
    guard.check()  # within deadline
    clock.advance(2.0)
    with pytest.raises(GuardTimeoutError):
        guard.check()


def test_executor_timeout_refunds_budget():
    clock = FakeClock()
    executor, budget, _approver = make_executor(
        timeout=TimeoutGuard(1.0, clock=clock)
    )

    def slow():
        clock.advance(10.0)
        return "too late"

    with pytest.raises(RetryExhaustedError):
        executor.execute(
            action="run", cost=2.0, payload={}, fn=slow,
            idempotency_key="key-1",
        )
    assert budget.spent == 0.0 and budget.reserved == 0.0


# ----------------------------------------------------------------- executor


def test_unapproved_action_never_executes():
    executor, budget, _approver = make_executor(
        decisions={"run": False}, default=False
    )
    calls = []
    with pytest.raises(ApprovalDeniedError):
        executor.execute(
            action="run", cost=1.0, payload={},
            fn=lambda: calls.append(1), idempotency_key="k",
        )
    assert calls == []
    assert budget.spent == 0.0 and budget.reserved == 0.0


def test_overspend_never_executes():
    executor, budget, _approver = make_executor(cap=2.0)
    calls = []
    with pytest.raises(BudgetExceededError):
        executor.execute(
            action="run", cost=3.0, payload={},
            fn=lambda: calls.append(1), idempotency_key="k",
        )
    assert calls == []
    assert budget.spent == 0.0


def test_executor_traces_full_lifecycle():
    trace = TraceRecorder()
    executor, _budget, _approver = make_executor(trace=trace)
    executor.execute(
        action="run", cost=1.0, payload={"x": 1}, fn=lambda: "ok",
        idempotency_key="k1",
    )
    executor.execute(
        action="run", cost=1.0, payload={"x": 1}, fn=lambda: "ok",
        idempotency_key="k1",
    )
    assert trace.kinds() == (
        "approval_requested",
        "approval_granted",
        "budget_reserved",
        "execution_started",
        "budget_committed",
        "execution_succeeded",
        "idempotent_replay",
    )


def test_executor_rejects_bad_inputs_before_anything():
    executor, budget, approver = make_executor()
    with pytest.raises(ValidationError):
        executor.execute(
            action="run", cost=True, payload={}, fn=lambda: 1,
            idempotency_key="k",
        )
    with pytest.raises(ValidationError):
        executor.execute(
            action="run", cost=1.0, payload=[1], fn=lambda: 1,
            idempotency_key="k",
        )
    with pytest.raises(ValidationError):
        executor.execute(
            action="", cost=1.0, payload={}, fn=lambda: 1,
            idempotency_key="k",
        )
    assert approver.requests == []
    assert budget.spent == 0.0
