"""Eval harness: golden + negative + sealed, no-new-violation gate.

Three kinds of cases, three different jobs:

- **Golden** cases pin exact known-good behavior (the demo's seed-7
  numbers). They catch regressions in the simulator or the agentic
  layer around it. Comparison is exact after canonical rounding.
- **Negative** cases pin fail-closed behavior: each payload must be
  rejected with a typed error. A negative case that *passes*
  validation is a violation -- silent coercion is the bug.
- **Sealed** cases are held-out configurations (seeds/regimes the
  proposer never sees) with pre-registered thresholds. Any sealed
  failure is a violation that blocks adoption regardless of golden
  or public-eval improvement: the no-new-violation rule.

The report is a plain deterministic dict (no timestamps, sorted
keys when serialized), so running the harness twice yields
byte-identical output and reports can be diffed in review.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import ExperimentConfig, canonical_json
from .errors import AgenticError, ValidationError
from .runner import execute_config


@dataclass(frozen=True)
class GoldenCase:
    name: str
    config: ExperimentConfig
    expected_allocation: tuple[int, ...]
    expected_outcome: dict[str, float]  # rounded to 10dp


@dataclass(frozen=True)
class NegativeCase:
    """A payload that must be rejected by the typed boundary."""

    name: str
    payload: Any


@dataclass(frozen=True)
class SealedCase:
    """Held-out config with pre-registered pass thresholds."""

    name: str
    config: ExperimentConfig
    min_accuracy: float
    min_lift: float


def golden_cases() -> tuple[GoldenCase, ...]:
    """Exact values recorded in reports/wo-agentic-1/EVAL_SPEC.md."""
    return (
        GoldenCase(
            name="demo-uniform-seed7",
            config=ExperimentConfig(
                n_workflows=5, budget=12, skill=0.8, n_tasks=2000,
                seed=7, allocation_strategy="uniform",
            ),
            expected_allocation=(3, 3, 2, 2, 2),
            expected_outcome={
                "best_single": 0.5382299667,
                "portfolio_accuracy": 0.8915,
                "oracle_accuracy": 0.9985,
                "chance_accuracy": 0.4727083333,
                "lift": 9.1653543147,
            },
        ),
        GoldenCase(
            name="demo-greedy-seed7",
            config=ExperimentConfig(
                n_workflows=5, budget=12, skill=0.8, n_tasks=2000,
                seed=7, allocation_strategy="greedy",
            ),
            expected_allocation=(3, 6, 0, 0, 3),
            expected_outcome={
                "best_single": 0.5382299667,
                "portfolio_accuracy": 0.901,
                "oracle_accuracy": 0.9995,
                "chance_accuracy": 0.5064166667,
                "lift": 8.8703772961,
            },
        ),
        GoldenCase(
            name="small-greedy-seed11",
            config=ExperimentConfig(
                n_workflows=3, budget=6, skill=0.8, n_tasks=200,
                seed=11, allocation_strategy="greedy",
            ),
            expected_allocation=(3, 2, 1),
            expected_outcome={
                "best_single": 0.5389648161,
                "portfolio_accuracy": 0.91,
                "oracle_accuracy": 0.985,
                "chance_accuracy": 0.5041666667,
                "lift": 9.9439853076,
            },
        ),
    )


_BASE_PAYLOAD: dict[str, Any] = {
    "n_workflows": 5,
    "budget": 12,
    "skill": 0.8,
    "n_tasks": 2000,
    "seed": 7,
}


def _variant(**changes: Any) -> dict[str, Any]:
    payload = dict(_BASE_PAYLOAD)
    payload.update(changes)
    return payload


def negative_cases() -> tuple[NegativeCase, ...]:
    """Every payload here must raise; acceptance is a violation."""
    return (
        NegativeCase("not-a-dict", [1, 2, 3]),
        NegativeCase("missing-seed", {k: v for k, v in _BASE_PAYLOAD.items() if k != "seed"}),
        NegativeCase("unknown-field", _variant(skilll=0.8)),
        NegativeCase("bool-budget", _variant(budget=True)),
        NegativeCase("bool-skill", _variant(skill=True)),
        NegativeCase("string-budget", _variant(budget="12")),
        NegativeCase("float-budget", _variant(budget=12.0)),
        NegativeCase("zero-workflows", _variant(n_workflows=0)),
        NegativeCase("negative-budget", _variant(budget=-1)),
        NegativeCase("skill-above-one", _variant(skill=1.5)),
        NegativeCase("skill-nan", _variant(skill=float("nan"))),
        NegativeCase("skill-inf", _variant(skill=float("inf"))),
        NegativeCase("rho-above-one", _variant(rho=1.2)),
        NegativeCase("overconfidence-negative", _variant(overconfidence=-0.1)),
        NegativeCase("zero-tasks", _variant(n_tasks=0)),
        NegativeCase("huge-tasks", _variant(n_tasks=10**9)),
        NegativeCase("bad-strategy", _variant(allocation_strategy="optimal")),
        NegativeCase(
            "allocation-without-explicit",
            _variant(allocation=[3, 3, 2, 2, 2]),
        ),
        NegativeCase(
            "explicit-without-allocation",
            _variant(allocation_strategy="explicit"),
        ),
        NegativeCase(
            "explicit-wrong-sum",
            _variant(allocation_strategy="explicit", allocation=[1, 1, 1, 1, 1]),
        ),
        NegativeCase(
            "explicit-wrong-length",
            _variant(allocation_strategy="explicit", allocation=[6, 6]),
        ),
        NegativeCase(
            "explicit-negative-entry",
            _variant(
                allocation_strategy="explicit",
                allocation=[15, -1, -1, -1, 0],
            ),
        ),
        NegativeCase(
            "explicit-bool-entry",
            _variant(
                allocation_strategy="explicit",
                allocation=[True, 3, 3, 3, 2],
            ),
        ),
    )


def sealed_cases() -> tuple[SealedCase, ...]:
    """Held-out seeds/regimes; thresholds pre-registered in the spec.

    These seeds (101/202/303) and the correlated regime (rho=0.5)
    are not used by the proposer, whose public seeds are 7/8/9.
    Thresholds sit well below the honest greedy configuration's
    expected performance and well above chance, so a pass means
    "selector + portfolio genuinely working on unseen draws".
    """
    return (
        SealedCase(
            name="sealed-seed101-greedy",
            config=ExperimentConfig(
                n_workflows=5, budget=12, skill=0.8, n_tasks=1000,
                seed=101, allocation_strategy="greedy",
            ),
            min_accuracy=0.80,
            min_lift=3.0,
        ),
        SealedCase(
            name="sealed-seed202-greedy",
            config=ExperimentConfig(
                n_workflows=5, budget=12, skill=0.8, n_tasks=1000,
                seed=202, allocation_strategy="greedy",
            ),
            min_accuracy=0.80,
            min_lift=3.0,
        ),
        SealedCase(
            name="sealed-seed303-correlated",
            config=ExperimentConfig(
                n_workflows=5, budget=12, skill=0.8, n_tasks=1000,
                seed=303, rho=0.5, allocation_strategy="greedy",
            ),
            min_accuracy=0.70,
            min_lift=1.5,
        ),
    )


@dataclass(frozen=True)
class EvalReport:
    golden: tuple[dict[str, Any], ...]
    negative: tuple[dict[str, Any], ...]
    sealed: tuple[dict[str, Any], ...]
    violations: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "golden": list(self.golden),
            "negative": list(self.negative),
            "sealed": list(self.sealed),
            "violations": list(self.violations),
            "summary": {
                "golden_total": len(self.golden),
                "golden_passed": sum(1 for c in self.golden if c["passed"]),
                "negative_total": len(self.negative),
                "negative_passed": sum(1 for c in self.negative if c["passed"]),
                "sealed_total": len(self.sealed),
                "sealed_passed": sum(1 for c in self.sealed if c["passed"]),
                "violations": len(self.violations),
            },
        }

    def to_canonical_json(self) -> str:
        return canonical_json(self.to_dict())


def run_eval(
    *,
    golden: tuple[GoldenCase, ...] | None = None,
    negative: tuple[NegativeCase, ...] | None = None,
    sealed: tuple[SealedCase, ...] | None = None,
) -> EvalReport:
    """Run all case kinds; collect violations, never raise on a case.

    A case that errors unexpectedly is recorded as a violation with
    the error named -- the harness reports, it does not crash and
    it does not silently skip.
    """
    golden = golden_cases() if golden is None else golden
    negative = negative_cases() if negative is None else negative
    sealed = sealed_cases() if sealed is None else sealed
    violations: list[str] = []

    golden_results: list[dict[str, Any]] = []
    for case in golden:
        try:
            allocation, outcome = execute_config(case.config)
            actual = outcome.rounded()
            passed = (
                tuple(allocation) == case.expected_allocation
                and actual == case.expected_outcome
            )
            detail = "" if passed else f"actual allocation={allocation} outcome={actual}"
        except Exception as exc:  # noqa: BLE001 - harness records, not crashes
            passed, detail = False, f"error: {type(exc).__name__}: {exc}"
        golden_results.append(
            {"name": case.name, "passed": passed, "detail": detail}
        )
        if not passed:
            violations.append(f"golden:{case.name}")

    negative_results: list[dict[str, Any]] = []
    for case in negative:
        try:
            ExperimentConfig.from_dict(case.payload)
        except AgenticError as exc:
            negative_results.append(
                {
                    "name": case.name,
                    "passed": True,
                    "detail": f"rejected: {type(exc).__name__}",
                }
            )
        except Exception as exc:  # noqa: BLE001
            negative_results.append(
                {
                    "name": case.name,
                    "passed": False,
                    "detail": f"wrong error type: {type(exc).__name__}: {exc}",
                }
            )
            violations.append(f"negative:{case.name}")
        else:
            negative_results.append(
                {
                    "name": case.name,
                    "passed": False,
                    "detail": "payload was accepted (silent coercion)",
                }
            )
            violations.append(f"negative:{case.name}")

    sealed_results: list[dict[str, Any]] = []
    for case in sealed:
        try:
            _allocation, outcome = execute_config(case.config)
            passed = (
                outcome.portfolio_accuracy >= case.min_accuracy
                and outcome.lift >= case.min_lift
            )
            detail = (
                f"accuracy={outcome.portfolio_accuracy:.4f} "
                f"(min {case.min_accuracy}), lift={outcome.lift:.4f} "
                f"(min {case.min_lift})"
            )
        except Exception as exc:  # noqa: BLE001
            passed, detail = False, f"error: {type(exc).__name__}: {exc}"
        sealed_results.append(
            {"name": case.name, "passed": passed, "detail": detail}
        )
        if not passed:
            violations.append(f"sealed:{case.name}")

    return EvalReport(
        golden=tuple(golden_results),
        negative=tuple(negative_results),
        sealed=tuple(sealed_results),
        violations=tuple(sorted(violations)),
    )


def check_no_new_violations(
    baseline_violations: tuple[str, ...] | list[str],
    report: EvalReport,
) -> tuple[str, ...]:
    """Violations in ``report`` that the baseline did not already have.

    The sealed-gate rule in one function: inherited violations are
    recorded debt, but a *new* violation -- above all a new sealed
    failure -- blocks, even if everything else improved.
    """
    if not isinstance(report, EvalReport):
        raise ValidationError("check_no_new_violations requires an EvalReport")
    baseline = set(baseline_violations)
    return tuple(v for v in report.violations if v not in baseline)
