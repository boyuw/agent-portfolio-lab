"""Recorded runs and deterministic replay.

:func:`run_recorded` executes one :class:`ExperimentConfig` through
the original simulator modules (unchanged) and returns a
:class:`RunRecord`: config, config/prompt version labels and hashes,
the allocation actually used, the outcome, the structured trace,
and a content hash over all of it.

:func:`replay` re-executes the recorded config and demands the
identical allocation and outcome, byte for byte after canonical
rounding. Any tampering -- seed, allocation, skill, outcome, trace
-- is detected either by the record hash or by the replay itself.
There are no timestamps anywhere in a record: identical inputs
produce identical records, which is what makes replay a check
rather than a hope.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from ..allocate import (
    greedy_allocation,
    lp_relaxation_allocation,
    uniform_allocation,
)
from ..metrics import run_experiment
from ..simulate import Candidate, generate_candidates
from .contracts import ExperimentConfig, ExperimentOutcome, content_hash
from .errors import ReplayMismatchError, ValidationError
from .trace import TraceRecorder, parse_jsonl, validate_events
from .versioning import PromptRegistry, default_prompt_registry

RECORD_VERSION = 1


def candidates_for(config: ExperimentConfig) -> list[Candidate]:
    """Candidates from the candidate seed (demo: same as task seed)."""
    return generate_candidates(
        config.n_workflows, random.Random(config.effective_candidate_seed)
    )


def allocation_for(
    config: ExperimentConfig, candidates: list[Candidate]
) -> list[int]:
    """Allocation by strategy, delegating to the original allocators."""
    if config.allocation_strategy == "uniform":
        return uniform_allocation(config.n_workflows, config.budget)
    if config.allocation_strategy == "greedy":
        return greedy_allocation(candidates, config.budget)
    if config.allocation_strategy == "lp":
        return lp_relaxation_allocation(candidates, config.budget)
    # "explicit" is validated non-None by ExperimentConfig.
    assert config.allocation is not None
    return list(config.allocation)


def execute_config(
    config: ExperimentConfig,
) -> tuple[list[int], ExperimentOutcome]:
    """Run one config through the original simulator; no recording."""
    candidates = candidates_for(config)
    allocation = allocation_for(config, candidates)
    result = run_experiment(
        candidates,
        allocation,
        skill=config.skill,
        n_tasks=config.n_tasks,
        seed=config.seed,
        rho=config.rho,
        overconfidence=config.overconfidence,
    )
    outcome = ExperimentOutcome(
        best_single=result.best_single,
        portfolio_accuracy=result.portfolio_accuracy,
        oracle_accuracy=result.oracle_accuracy,
        chance_accuracy=result.chance_accuracy,
        lift=result.lift,
    )
    return allocation, outcome


@dataclass(frozen=True)
class RunRecord:
    """A complete, hash-sealed record of one recorded run."""

    config: ExperimentConfig
    config_label: str
    prompt_label: str
    prompt_hash: str
    allocation: tuple[int, ...]
    outcome: ExperimentOutcome
    trace_jsonl: str
    record_hash: str

    def _hashable(self) -> dict[str, Any]:
        return {
            "record_version": RECORD_VERSION,
            "config": self.config.to_dict(),
            "config_label": self.config_label,
            "prompt_label": self.prompt_label,
            "prompt_hash": self.prompt_hash,
            "allocation": list(self.allocation),
            "outcome": self.outcome.rounded(),
            "trace_jsonl": self.trace_jsonl,
        }

    def to_dict(self) -> dict[str, Any]:
        data = self._hashable()
        data["record_hash"] = self.record_hash
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "RunRecord":
        """Rebuild from untyped data, verifying the seal immediately."""
        if not isinstance(data, dict):
            raise ValidationError("RunRecord must be a dict")
        allowed = {
            "record_version", "config", "config_label", "prompt_label",
            "prompt_hash", "allocation", "outcome", "trace_jsonl",
            "record_hash",
        }
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValidationError(f"RunRecord unknown field(s): {unknown}")
        missing = sorted(allowed - set(data))
        if missing:
            raise ValidationError(f"RunRecord missing field(s): {missing}")
        if data["record_version"] != RECORD_VERSION:
            raise ValidationError(
                f"unsupported record_version {data['record_version']!r}"
            )
        record = cls(
            config=ExperimentConfig.from_dict(data["config"]),
            config_label=data["config_label"],
            prompt_label=data["prompt_label"],
            prompt_hash=data["prompt_hash"],
            allocation=tuple(data["allocation"]),
            outcome=ExperimentOutcome.from_dict(data["outcome"]),
            trace_jsonl=data["trace_jsonl"],
            record_hash=data["record_hash"],
        )
        record.verify_seal()
        return record

    def verify_seal(self) -> None:
        """Raise if any recorded field was altered after recording."""
        if content_hash(self._hashable()) != self.record_hash:
            raise ReplayMismatchError(
                "record_hash mismatch: record was altered after recording"
            )
        # The trace must also be internally valid, not just sealed.
        parse_jsonl(self.trace_jsonl)


def run_recorded(
    config: ExperimentConfig,
    *,
    config_label: str = "adhoc@v1",
    prompt_name: str = "selector-judge",
    prompt_version: str = "v1",
    prompts: PromptRegistry | None = None,
) -> RunRecord:
    """Execute ``config`` and seal the full record of the run.

    The prompt template is resolved (fail-closed on unknown version)
    and rendered with synthetic selector inputs so the record binds
    the exact prompt shape/version/hash that an agent would have
    used, even though this toy lab calls no model.
    """
    if not isinstance(config, ExperimentConfig):
        raise ValidationError("run_recorded requires an ExperimentConfig")
    registry = prompts if prompts is not None else default_prompt_registry()
    prompt = registry.get(prompt_name, prompt_version)

    trace = TraceRecorder()
    trace.append(
        "config_validated",
        {"config_hash": config.config_hash, "config_label": config_label},
    )
    rendered = prompt.render(
        {"task_type": "0", "runs": "(synthetic run set; see allocation)"}
    ) if set(prompt.variables) == {"task_type", "runs"} else None
    trace.append(
        "prompt_rendered",
        {
            "prompt_label": prompt.label,
            "prompt_hash": prompt.template_hash,
            "rendered_chars": len(rendered) if rendered is not None else 0,
        },
    )

    allocation, raw_outcome = execute_config(config)
    # Records store the canonically rounded outcome, so a record
    # rebuilt from its dict form is identical to the original.
    outcome = ExperimentOutcome(**raw_outcome.rounded())
    trace.append("allocation_chosen", {"allocation": allocation})
    trace.append("experiment_completed", {"outcome": outcome.rounded()})
    trace.append("result_recorded", {"config_label": config_label})
    validate_events(trace.events)

    # Build with a placeholder hash, then seal. The trace is part
    # of the seal, so the placeholder never escapes this function.
    draft = RunRecord(
        config=config,
        config_label=config_label,
        prompt_label=prompt.label,
        prompt_hash=prompt.template_hash,
        allocation=tuple(allocation),
        outcome=outcome,
        trace_jsonl=trace.to_jsonl(),
        record_hash="",
    )
    return RunRecord(
        config=draft.config,
        config_label=draft.config_label,
        prompt_label=draft.prompt_label,
        prompt_hash=draft.prompt_hash,
        allocation=draft.allocation,
        outcome=draft.outcome,
        trace_jsonl=draft.trace_jsonl,
        record_hash=content_hash(draft._hashable()),
    )


def replay(record: RunRecord) -> ExperimentOutcome:
    """Re-execute a recorded run; demand byte-identical results.

    Returns the replayed outcome on success. Raises
    :class:`ReplayMismatchError` on seal failure, allocation drift,
    or outcome drift -- replay never "approximately" passes.
    """
    if not isinstance(record, RunRecord):
        raise ValidationError("replay requires a RunRecord")
    record.verify_seal()
    allocation, outcome = execute_config(record.config)
    if tuple(allocation) != record.allocation:
        raise ReplayMismatchError(
            f"allocation drift: recorded {list(record.allocation)}, "
            f"replayed {allocation}"
        )
    if outcome.rounded() != record.outcome.rounded():
        raise ReplayMismatchError(
            f"outcome drift: recorded {record.outcome.rounded()}, "
            f"replayed {outcome.rounded()}"
        )
    return outcome
