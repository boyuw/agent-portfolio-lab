"""Eval harness: golden + negative + sealed, no-new-violation."""

from portfolio_lab.agentic.contracts import ExperimentConfig
from portfolio_lab.agentic.eval_harness import (
    GoldenCase,
    NegativeCase,
    SealedCase,
    check_no_new_violations,
    golden_cases,
    negative_cases,
    run_eval,
    sealed_cases,
)


def test_full_harness_has_zero_violations():
    report = run_eval()
    assert report.passed, report.violations
    summary = report.to_dict()["summary"]
    assert summary["golden_passed"] == summary["golden_total"] == 3
    assert summary["negative_passed"] == summary["negative_total"] == 23
    assert summary["sealed_passed"] == summary["sealed_total"] == 3


def test_harness_is_deterministic_byte_identical():
    assert run_eval().to_canonical_json() == run_eval().to_canonical_json()


def test_golden_case_mismatch_is_violation():
    bogus = GoldenCase(
        name="bogus",
        config=golden_cases()[0].config,
        expected_allocation=(12, 0, 0, 0, 0),
        expected_outcome=golden_cases()[0].expected_outcome,
    )
    report = run_eval(golden=(bogus,), negative=(), sealed=())
    assert report.violations == ("golden:bogus",)
    assert not report.passed


def test_accepted_negative_payload_is_violation():
    # A payload that is actually valid must be flagged when listed
    # as a negative case: the harness must not rubber-stamp.
    sneaky = NegativeCase(
        name="actually-valid",
        payload={
            "n_workflows": 5, "budget": 12, "skill": 0.8,
            "n_tasks": 10, "seed": 1,
        },
    )
    report = run_eval(golden=(), negative=(sneaky,), sealed=())
    assert report.violations == ("negative:actually-valid",)


def test_sealed_failure_is_violation_even_if_golden_passes():
    # Chance-level selector on a sealed seed: lift ~1, must fail
    # the pre-registered min_lift and block via violations.
    degenerate = SealedCase(
        name="sealed-chance-selector",
        config=ExperimentConfig(
            n_workflows=5, budget=12, skill=0.0, n_tasks=1000,
            seed=101, allocation_strategy="greedy",
        ),
        min_accuracy=0.80,
        min_lift=3.0,
    )
    report = run_eval(
        golden=golden_cases()[:1], negative=(), sealed=(degenerate,)
    )
    assert report.to_dict()["summary"]["golden_passed"] == 1
    assert report.violations == ("sealed:sealed-chance-selector",)


def test_no_new_violation_rule():
    clean = run_eval()
    assert check_no_new_violations((), clean) == ()

    bogus = GoldenCase(
        name="bogus",
        config=golden_cases()[0].config,
        expected_allocation=(12, 0, 0, 0, 0),
        expected_outcome=golden_cases()[0].expected_outcome,
    )
    dirty = run_eval(golden=(bogus,), negative=(), sealed=())
    # New violation blocks; inherited debt is recorded, not blocking.
    assert check_no_new_violations((), dirty) == ("golden:bogus",)
    assert check_no_new_violations(("golden:bogus",), dirty) == ()


def test_case_inventories_are_nonempty_and_named():
    for cases in (golden_cases(), negative_cases(), sealed_cases()):
        assert cases
        names = [case.name for case in cases]
        assert len(set(names)) == len(names)
