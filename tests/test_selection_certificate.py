"""Synthetic tests for selection / certification / abstention separation."""

import copy

import pytest

from portfolio_lab.selection_certificate import (
    gate_decision,
    issue_certificate,
    validate_certificate,
    validate_portfolio_record,
)

POLICY = {"min_n_tasks": 500, "min_improvement": 0.05, "require_sealed_pass": True}


def make_record(**overrides):
    record = {
        "portfolio_id": "pf-synthetic-1",
        "budget": 12,
        "candidates": [
            {"id": "cand-a", "runs": 6, "cost_per_run": 1.0},
            {"id": "cand-b", "runs": 6, "cost_per_run": 1.0},
        ],
        "selector": {"skill_estimate": 0.8},
        "evidence": [
            {
                "id": "ev-1",
                "label": "synthetic",
                "n_tasks": 2000,
                "source": "seeded simulation, seed 7",
            }
        ],
        "metrics": {
            "accuracy": 0.90,
            "chance_accuracy": 0.51,
            "baseline_accuracy": 0.54,
        },
        "sealed_cases": [{"id": "sealed-1", "sealed": True, "passed": True}],
    }
    record.update(overrides)
    return record


def test_valid_record_passes_validation():
    assert validate_portfolio_record(make_record()) == []


def test_over_budget_allocation_is_invalid():
    record = make_record(budget=4)
    assert any("exceeds budget" in p for p in validate_portfolio_record(record))


def test_duplicate_candidate_ids_are_invalid():
    record = make_record(
        candidates=[
            {"id": "cand-a", "runs": 6, "cost_per_run": 1.0},
            {"id": "cand-a", "runs": 6, "cost_per_run": 1.0},
        ]
    )
    assert any("duplicate" in p for p in validate_portfolio_record(record))


def test_gate_adopts_when_sealed_pass_and_improvement_clears_bar():
    result = gate_decision(make_record(), POLICY)
    assert result["decision"] == "ADOPT"


def test_sealed_failure_blocks_even_when_average_improves():
    record = make_record(
        sealed_cases=[{"id": "sealed-1", "sealed": True, "passed": False}]
    )
    result = gate_decision(record, POLICY)
    assert result["decision"] == "BLOCK"
    assert "sealed-1" in result["reasons"][0]


def test_unknown_selector_skill_abstains():
    record = make_record(selector={"skill_estimate": None})
    assert gate_decision(record, POLICY)["decision"] == "ABSTAIN"


def test_thin_evidence_abstains_not_soft_passes():
    record = make_record(
        evidence=[
            {"id": "ev-1", "label": "synthetic", "n_tasks": 40, "source": "seed 1"}
        ]
    )
    assert gate_decision(record, POLICY)["decision"] == "ABSTAIN"


def test_measured_improvement_below_bar_blocks():
    record = make_record(
        metrics={"accuracy": 0.56, "chance_accuracy": 0.51, "baseline_accuracy": 0.54}
    )
    assert gate_decision(record, POLICY)["decision"] == "BLOCK"


def test_invalid_record_abstains_with_reasons():
    result = gate_decision({"portfolio_id": "x"}, POLICY)
    assert result["decision"] == "ABSTAIN"
    assert result["reasons"]


def _adopted_certificate():
    record = make_record()
    decision = gate_decision(record, POLICY)
    cert = issue_certificate(
        record,
        decision,
        claims=[
            {
                "text": "accuracy 0.90 vs baseline 0.54 on 2000 synthetic tasks",
                "evidence_ref": "ev-1",
            }
        ],
        expires="2027-06-30",
        may_not_claim=["performance on real tasks", "performance under other budgets"],
    )
    return record, cert


def test_certificate_issues_and_validates():
    record, cert = _adopted_certificate()
    assert cert["evidence_labels"] == ["synthetic"]
    assert validate_certificate(cert, record) == []


def test_block_and_abstain_cannot_be_certificated():
    record = make_record(selector={"skill_estimate": None})
    decision = gate_decision(record, POLICY)
    with pytest.raises(ValueError):
        issue_certificate(
            record,
            decision,
            claims=[{"text": "accuracy 0.90", "evidence_ref": "ev-1"}],
            expires="2027-06-30",
            may_not_claim=["real-task performance"],
        )


def test_overclaim_phrase_is_rejected():
    record = make_record()
    decision = gate_decision(record, POLICY)
    with pytest.raises(ValueError, match="overclaim"):
        issue_certificate(
            record,
            decision,
            claims=[
                {"text": "guaranteed accuracy on any task", "evidence_ref": "ev-1"}
            ],
            expires="2027-06-30",
            may_not_claim=["real-task performance"],
        )


def test_claim_without_evidence_is_rejected():
    record = make_record()
    decision = gate_decision(record, POLICY)
    with pytest.raises(ValueError, match="evidence"):
        issue_certificate(
            record,
            decision,
            claims=[{"text": "accuracy 0.90 in general"}],
            expires="2027-06-30",
            may_not_claim=["real-task performance"],
        )


def test_claim_citing_unknown_evidence_is_rejected():
    record = make_record()
    decision = gate_decision(record, POLICY)
    with pytest.raises(ValueError, match="unknown evidence"):
        issue_certificate(
            record,
            decision,
            claims=[{"text": "accuracy 0.90", "evidence_ref": "ev-404"}],
            expires="2027-06-30",
            may_not_claim=["real-task performance"],
        )


def test_missing_expiry_or_limits_is_rejected():
    record = make_record()
    decision = gate_decision(record, POLICY)
    with pytest.raises(ValueError):
        issue_certificate(
            record,
            decision,
            claims=[{"text": "accuracy 0.90", "evidence_ref": "ev-1"}],
            expires="",
            may_not_claim=[],
        )


def test_tampered_record_fails_certificate_validation():
    record, cert = _adopted_certificate()
    tampered = copy.deepcopy(record)
    tampered["metrics"]["accuracy"] = 0.99
    problems = validate_certificate(cert, tampered)
    assert any("record_hash" in p for p in problems)
