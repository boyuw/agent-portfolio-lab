"""Agentic layer over the portfolio-lab simulator (WO-AGENTIC-1).

Additive only: the original modules (``simulate``, ``selector``,
``allocate``, ``metrics``, ``export``, ``sweep``,
``selection_certificate``) are unchanged. This subpackage wraps
them in the contracts an agent needs to drive the lab safely:

- ``contracts``    typed boundaries, fail-closed validation
- ``versioning``   prompt/config version registry (immutable labels)
- ``trace``        structured trace, hash-chained JSONL
- ``guardrails``   idempotency / retry / timeout / budget / approval
                   (mocks: the contract, not production infra)
- ``runner``       recorded runs + deterministic replay
- ``eval_harness`` golden + negative + sealed cases,
                   no-new-violation gate
- ``proposer``     HL proposer (public seeds only) + sealed gate
                   built on ``selection_certificate.gate_decision``

Everything is standard-library only and synthetic-data only,
matching the repo's scope. See ``AGENTS.md`` at the repo root and
``reports/wo-agentic-1/EVAL_SPEC.md`` for the pre-registered gates.
"""

from .contracts import ExperimentConfig, ExperimentOutcome
from .errors import (
    AgenticError,
    ApprovalDeniedError,
    BudgetExceededError,
    GateBlockedError,
    GuardTimeoutError,
    IdempotencyConflictError,
    ReplayMismatchError,
    RetryExhaustedError,
    TraceIntegrityError,
    UnknownVersionError,
    ValidationError,
    VersionConflictError,
)
from .eval_harness import check_no_new_violations, run_eval
from .guardrails import (
    ApprovalGate,
    BudgetLedger,
    GuardedExecutor,
    IdempotencyStore,
    MockApprover,
    RetryPolicy,
    TimeoutGuard,
)
from .proposer import GateVerdict, Proposal, SealedGate, propose
from .runner import RunRecord, replay, run_recorded
from .trace import TraceRecorder, parse_jsonl
from .versioning import (
    ConfigRegistry,
    PromptRegistry,
    PromptTemplate,
    default_config_registry,
    default_prompt_registry,
)

__all__ = [
    "AgenticError",
    "ApprovalDeniedError",
    "ApprovalGate",
    "BudgetExceededError",
    "BudgetLedger",
    "ConfigRegistry",
    "ExperimentConfig",
    "ExperimentOutcome",
    "GateBlockedError",
    "GateVerdict",
    "GuardTimeoutError",
    "GuardedExecutor",
    "IdempotencyConflictError",
    "IdempotencyStore",
    "MockApprover",
    "PromptRegistry",
    "PromptTemplate",
    "Proposal",
    "ReplayMismatchError",
    "RetryExhaustedError",
    "RetryPolicy",
    "RunRecord",
    "SealedGate",
    "TimeoutGuard",
    "TraceIntegrityError",
    "TraceRecorder",
    "UnknownVersionError",
    "ValidationError",
    "VersionConflictError",
    "check_no_new_violations",
    "default_config_registry",
    "default_prompt_registry",
    "parse_jsonl",
    "propose",
    "replay",
    "run_eval",
    "run_recorded",
]
