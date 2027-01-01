"""HL proposer (public seeds only) + sealed gate verdicts."""

import inspect

import pytest

from portfolio_lab.agentic import proposer as proposer_module
from portfolio_lab.agentic.contracts import ExperimentConfig
from portfolio_lab.agentic.errors import GateBlockedError, ValidationError
from portfolio_lab.agentic.proposer import (
    PUBLIC_SEEDS,
    Proposal,
    SealedGate,
    propose,
)

TEMPLATE = ExperimentConfig(
    n_workflows=5, budget=12, skill=0.8, n_tasks=400, seed=7,
    allocation_strategy="greedy",
)
SEALED_SEEDS = (101, 202, 303)


def make_gate(**kwargs):
    return SealedGate(
        sealed_seeds=SEALED_SEEDS, n_tasks_per_seed=1000,
        min_n_tasks=1000, **kwargs,
    )


def test_proposer_api_cannot_see_sealed_seeds():
    # Structural separation: no sealed parameter exists to pass,
    # and the module holds no sealed-seed global to read.
    params = inspect.signature(propose).parameters
    assert not any("sealed" in name for name in params)
    assert not hasattr(proposer_module, "SEALED_SEEDS")
    assert set(PUBLIC_SEEDS).isdisjoint(SEALED_SEEDS)


def test_proposer_is_deterministic_and_valid():
    first = propose(TEMPLATE)
    second = propose(TEMPLATE)
    assert first == second
    assert sum(first.allocation) == TEMPLATE.budget
    assert first.public_seeds == PUBLIC_SEEDS
    assert first.evaluated > 0
    assert 0.0 <= first.public_score <= 1.0


def test_proposer_rejects_bad_inputs():
    with pytest.raises(ValidationError):
        propose("not-a-config")
    with pytest.raises(ValidationError):
        propose(TEMPLATE, public_seeds=())
    with pytest.raises(ValidationError):
        propose(TEMPLATE, public_seeds=(7, 7))


def test_honest_proposal_adopted_by_sealed_gate():
    proposal = propose(TEMPLATE)
    verdict = make_gate().evaluate(proposal)
    assert verdict.decision == "ADOPT", verdict.reasons
    assert verdict.adopted
    verdict.require_adopted()  # does not raise
    assert verdict.sealed_accuracy > verdict.baseline_accuracy + 0.05
    assert verdict.total_sealed_tasks == 3000
    assert len(verdict.record_hash) == 64


def test_degenerate_proposal_blocked_despite_claimed_public_score():
    # Claims a stellar public score; the gate re-measures on sealed
    # seeds and never reads the claim. Chance-level selector +
    # single-workflow allocation must BLOCK.
    degenerate = Proposal(
        allocation=(12, 0, 0, 0, 0),
        budget=12,
        n_workflows=5,
        skill=0.0,
        public_seeds=PUBLIC_SEEDS,
        public_score=0.99,
        evaluated=1,
        candidate_seed=7,
    )
    verdict = make_gate().evaluate(degenerate)
    assert verdict.decision == "BLOCK"
    assert any("sealed" in reason for reason in verdict.reasons)
    with pytest.raises(GateBlockedError):
        verdict.require_adopted()


def test_thin_evidence_abstains_not_soft_passes():
    proposal = propose(TEMPLATE)
    thin_gate = SealedGate(
        sealed_seeds=(101,), n_tasks_per_seed=100, min_n_tasks=100_000
    )
    verdict = thin_gate.evaluate(proposal)
    assert verdict.decision == "ABSTAIN"
    assert any("too thin" in reason for reason in verdict.reasons)


def test_public_sealed_overlap_blocks():
    # A proposer that trained on the sealed seeds invalidates the
    # evidence; the gate blocks instead of judging compromised data.
    compromised = Proposal(
        allocation=(3, 6, 0, 0, 3),
        budget=12,
        n_workflows=5,
        skill=0.8,
        public_seeds=(101, 202),
        public_score=0.90,
        evaluated=10,
        candidate_seed=7,
    )
    verdict = make_gate().evaluate(compromised)
    assert verdict.decision == "BLOCK"
    assert any("overlap" in reason for reason in verdict.reasons)


def test_proposal_contract_fails_closed():
    with pytest.raises(ValidationError):  # allocation does not sum to budget
        Proposal(
            allocation=(1, 1, 1, 1, 1), budget=12, n_workflows=5,
            skill=0.8, public_seeds=PUBLIC_SEEDS, public_score=0.9,
            evaluated=1,
        )
    with pytest.raises(ValidationError):  # bool in allocation
        Proposal(
            allocation=(True, 3, 3, 3, 2), budget=12, n_workflows=5,
            skill=0.8, public_seeds=PUBLIC_SEEDS, public_score=0.9,
            evaluated=1,
        )
    with pytest.raises(ValidationError):  # no public seeds named
        Proposal(
            allocation=(3, 6, 0, 0, 3), budget=12, n_workflows=5,
            skill=0.8, public_seeds=(), public_score=0.9, evaluated=1,
        )


def test_gate_rejects_bad_construction():
    with pytest.raises(ValidationError):
        SealedGate(sealed_seeds=())
    with pytest.raises(ValidationError):
        SealedGate(sealed_seeds=(101, 101))
    with pytest.raises(ValidationError):
        make_gate().evaluate("not-a-proposal")
