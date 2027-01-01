"""HL proposer + sealed gate.

The high-level (HL) proposer searches allocation space against
**public** eval seeds only. The sealed gate then judges the winning
proposal on **sealed** seeds the proposer cannot see, using the
repo's existing selection-certificate gate
(:func:`portfolio_lab.selection_certificate.gate_decision`):
ADOPT / BLOCK / ABSTAIN, where a failed sealed case BLOCKs even if
the public score improved, and thin evidence ABSTAINs.

Separation is structural, not a promise:

- :func:`propose` has no sealed-seed parameter and this module
  holds no sealed-seed global for it to read (a test inspects the
  signature);
- the gate does not trust proposer-reported numbers -- it re-runs
  the proposal on sealed seeds itself and builds the certificate
  record from *its own* measurements;
- proposer and gate communicate only through the frozen
  :class:`Proposal` contract, validated at the boundary.

The proposer is a deterministic heuristic local search (uniform /
greedy / LP starts, then single-run moves), not an LLM: this lab
demonstrates the propose/gate contract with synthetic evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..allocate import greedy_allocation, lp_relaxation_allocation, uniform_allocation
from ..selection_certificate import gate_decision, record_hash
from .contracts import ExperimentConfig, require_int, require_probability
from .errors import GateBlockedError, ValidationError
from .runner import candidates_for, execute_config

# Public seeds are the proposer's whole world. Sealed seeds live in
# eval_harness.sealed_cases() and in SealedGate instances created by
# the *caller* -- never in a global the proposer could import.
PUBLIC_SEEDS: tuple[int, ...] = (7, 8, 9)


@dataclass(frozen=True)
class Proposal:
    """What the proposer hands the gate. Numbers are claims, not proof."""

    allocation: tuple[int, ...]
    budget: int
    n_workflows: int
    skill: float
    public_seeds: tuple[int, ...]
    public_score: float
    evaluated: int
    candidate_seed: int = 7

    def __post_init__(self) -> None:
        require_int("budget", self.budget, lo=1, hi=4096)
        require_int("n_workflows", self.n_workflows, lo=1, hi=64)
        require_probability("skill", self.skill)
        require_probability("public_score", self.public_score)
        require_int("evaluated", self.evaluated, lo=0, hi=10**6)
        if len(self.allocation) != self.n_workflows:
            raise ValidationError("proposal allocation length != n_workflows")
        for i, value in enumerate(self.allocation):
            require_int(f"allocation[{i}]", value, lo=0, hi=4096)
        if sum(self.allocation) != self.budget:
            raise ValidationError(
                f"proposal allocation sums to {sum(self.allocation)}, "
                f"budget is {self.budget}"
            )
        require_int(
            "candidate_seed", self.candidate_seed, lo=-(2**63), hi=2**63 - 1
        )
        if not self.public_seeds:
            raise ValidationError("proposal must name its public seeds")

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation": list(self.allocation),
            "budget": self.budget,
            "n_workflows": self.n_workflows,
            "skill": self.skill,
            "public_seeds": list(self.public_seeds),
            "public_score": self.public_score,
            "evaluated": self.evaluated,
            "candidate_seed": self.candidate_seed,
        }


def _score_allocation(
    template: ExperimentConfig,
    allocation: tuple[int, ...],
    public_seeds: tuple[int, ...],
    n_tasks: int,
) -> float:
    """Mean portfolio accuracy over public seeds (proposer's view)."""
    total = 0.0
    for seed in public_seeds:
        config = ExperimentConfig(
            n_workflows=template.n_workflows,
            budget=template.budget,
            skill=template.skill,
            n_tasks=n_tasks,
            seed=seed,
            rho=template.rho,
            overconfidence=template.overconfidence,
            allocation_strategy="explicit",
            allocation=allocation,
            candidate_seed=template.effective_candidate_seed,
        )
        _alloc, outcome = execute_config(config)
        total += outcome.portfolio_accuracy
    return total / len(public_seeds)


def _neighbors(allocation: tuple[int, ...]) -> list[tuple[int, ...]]:
    """All single-run moves (deterministic order)."""
    result: list[tuple[int, ...]] = []
    for src in range(len(allocation)):
        if allocation[src] == 0:
            continue
        for dst in range(len(allocation)):
            if dst == src:
                continue
            moved = list(allocation)
            moved[src] -= 1
            moved[dst] += 1
            result.append(tuple(moved))
    return result


def propose(
    template: ExperimentConfig,
    *,
    public_seeds: tuple[int, ...] = PUBLIC_SEEDS,
    n_tasks: int = 400,
    max_rounds: int = 4,
) -> Proposal:
    """Heuristic search over allocations on public seeds only.

    Starts from uniform/greedy/LP allocations (derived at the
    template seed), then hill-climbs with single-run moves scored
    on the public seeds. Deterministic: same template, same
    proposal, every time. Note what is *not* a parameter: anything
    sealed. The gate's seeds are unreachable from here.
    """
    if not isinstance(template, ExperimentConfig):
        raise ValidationError("propose requires an ExperimentConfig template")
    if not public_seeds:
        raise ValidationError("public_seeds must be non-empty")
    if len(set(public_seeds)) != len(public_seeds):
        raise ValidationError("public_seeds must be duplicate-free")
    require_int("n_tasks", n_tasks, lo=1, hi=100_000)
    require_int("max_rounds", max_rounds, lo=0, hi=20)

    candidates = candidates_for(template)
    starts = {
        tuple(uniform_allocation(template.n_workflows, template.budget)),
        tuple(greedy_allocation(candidates, template.budget)),
        tuple(lp_relaxation_allocation(candidates, template.budget)),
    }
    evaluated = 0
    best_allocation: tuple[int, ...] | None = None
    best_score = -1.0
    for start in sorted(starts):
        score = _score_allocation(template, start, public_seeds, n_tasks)
        evaluated += 1
        if score > best_score:
            best_allocation, best_score = start, score
    assert best_allocation is not None

    for _round in range(max_rounds):
        improved = False
        for neighbor in _neighbors(best_allocation):
            score = _score_allocation(template, neighbor, public_seeds, n_tasks)
            evaluated += 1
            if score > best_score:
                best_allocation, best_score = neighbor, score
                improved = True
        if not improved:
            break

    return Proposal(
        allocation=best_allocation,
        budget=template.budget,
        n_workflows=template.n_workflows,
        skill=template.skill,
        public_seeds=tuple(public_seeds),
        public_score=best_score,
        evaluated=evaluated,
        candidate_seed=template.effective_candidate_seed,
    )


@dataclass(frozen=True)
class GateVerdict:
    decision: str  # ADOPT / BLOCK / ABSTAIN
    reasons: tuple[str, ...]
    sealed_accuracy: float
    sealed_chance_accuracy: float
    sealed_lift: float
    baseline_accuracy: float
    total_sealed_tasks: int
    record_hash: str

    @property
    def adopted(self) -> bool:
        return self.decision == "ADOPT"

    def require_adopted(self) -> None:
        if not self.adopted:
            raise GateBlockedError(
                f"sealed gate {self.decision}: {'; '.join(self.reasons)}"
            )


class SealedGate:
    """Judge proposals on sealed seeds via the certificate gate.

    Thresholds are fixed at construction (pre-registered): a sealed
    case passes iff accuracy clears ``baseline + min_improvement``
    *and* lift clears ``min_lift`` on that seed. The certificate
    record is built from the gate's own sealed measurements; the
    proposal's claimed ``public_score`` is never read.
    """

    def __init__(
        self,
        *,
        sealed_seeds: tuple[int, ...],
        n_tasks_per_seed: int = 1000,
        min_n_tasks: int = 1000,
        min_improvement: float = 0.05,
        min_lift: float = 1.5,
    ) -> None:
        if not sealed_seeds:
            raise ValidationError("sealed_seeds must be non-empty")
        if len(set(sealed_seeds)) != len(sealed_seeds):
            raise ValidationError("sealed_seeds must be duplicate-free")
        self._sealed_seeds = tuple(sealed_seeds)
        self._n_tasks_per_seed = require_int(
            "n_tasks_per_seed", n_tasks_per_seed, lo=1, hi=100_000
        )
        self._min_n_tasks = require_int("min_n_tasks", min_n_tasks, lo=0, hi=10**7)
        self._min_improvement = require_probability(
            "min_improvement", min_improvement
        )
        if not isinstance(min_lift, (int, float)) or isinstance(min_lift, bool):
            raise ValidationError("min_lift must be a number")
        if min_lift < 0:
            raise ValidationError("min_lift must be >= 0")
        self._min_lift = float(min_lift)

    def evaluate(self, proposal: Proposal) -> GateVerdict:
        if not isinstance(proposal, Proposal):
            raise ValidationError("gate requires a Proposal")
        overlap = set(proposal.public_seeds) & set(self._sealed_seeds)
        if overlap:
            # A proposer that trained on the sealed seeds has
            # invalidated the gate; that is a BLOCK, not a shrug.
            return GateVerdict(
                decision="BLOCK",
                reasons=(
                    f"public seeds overlap sealed seeds: {sorted(overlap)}; "
                    "sealed evidence is compromised",
                ),
                sealed_accuracy=0.0,
                sealed_chance_accuracy=0.0,
                sealed_lift=0.0,
                baseline_accuracy=0.0,
                total_sealed_tasks=0,
                record_hash="",
            )

        accuracies: list[float] = []
        chances: list[float] = []
        lifts: list[float] = []
        baselines: list[float] = []
        sealed_cases: list[dict[str, Any]] = []
        for seed in self._sealed_seeds:
            config = ExperimentConfig(
                n_workflows=proposal.n_workflows,
                budget=proposal.budget,
                skill=proposal.skill,
                n_tasks=self._n_tasks_per_seed,
                seed=seed,
                allocation_strategy="explicit",
                allocation=proposal.allocation,
                candidate_seed=proposal.candidate_seed,
            )
            _alloc, outcome = execute_config(config)
            accuracies.append(outcome.portfolio_accuracy)
            chances.append(outcome.chance_accuracy)
            lifts.append(outcome.lift)
            baselines.append(outcome.best_single)
            passed = (
                outcome.portfolio_accuracy
                >= outcome.best_single + self._min_improvement
                and outcome.lift >= self._min_lift
            )
            sealed_cases.append(
                {"id": f"sealed-{seed}", "sealed": True, "passed": passed}
            )

        n = len(self._sealed_seeds)
        sealed_accuracy = sum(accuracies) / n
        sealed_chance = sum(chances) / n
        sealed_lift = sum(lifts) / n
        baseline = sum(baselines) / n
        total_tasks = self._n_tasks_per_seed * n

        record = {
            "portfolio_id": "wo-agentic-1-proposal",
            "budget": proposal.budget,
            "candidates": [
                {"id": f"w{i}", "runs": runs, "cost_per_run": 1.0}
                for i, runs in enumerate(proposal.allocation)
            ],
            "selector": {"skill_estimate": proposal.skill},
            "evidence": [
                {
                    "id": "ev-sealed",
                    "label": "synthetic",
                    "n_tasks": total_tasks,
                    "source": "sealed-gate re-run on held-out seeds",
                }
            ],
            "metrics": {
                "accuracy": sealed_accuracy,
                "chance_accuracy": sealed_chance,
                "baseline_accuracy": baseline,
            },
            "sealed_cases": sealed_cases,
        }
        policy = {
            "min_n_tasks": self._min_n_tasks,
            "min_improvement": self._min_improvement,
            "require_sealed_pass": True,
        }
        decision = gate_decision(record, policy)
        return GateVerdict(
            decision=decision["decision"],
            reasons=tuple(decision["reasons"]),
            sealed_accuracy=sealed_accuracy,
            sealed_chance_accuracy=sealed_chance,
            sealed_lift=sealed_lift,
            baseline_accuracy=baseline,
            total_sealed_tasks=total_tasks,
            record_hash=record_hash(record),
        )
