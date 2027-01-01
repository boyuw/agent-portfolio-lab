"""Independent verifier for WO-AGENTIC-1 gate G9.

Re-derives the golden values using ONLY the original simulator
modules (simulate / allocate / metrics) -- no code from the
agentic subpackage -- and compares them against the values
pre-registered in EVAL_SPEC.md. Then, as a separate step, checks
that the eval harness reports zero violations. If the agentic
layer had quietly changed simulator behavior, the first check
would fail even if the harness agreed with itself.

Run:  PYTHONPATH=src python reports/wo-agentic-1/verify_golden.py
Exit code 0 = all checks pass; 1 = a check failed (named on stdout).
"""

from __future__ import annotations

import random
import sys

from portfolio_lab.allocate import greedy_allocation, uniform_allocation
from portfolio_lab.metrics import run_experiment
from portfolio_lab.simulate import generate_candidates

# Pre-registered in EVAL_SPEC.md before implementation.
EXPECTED = {
    "uniform": {
        "allocation": [3, 3, 2, 2, 2],
        "best_single": 0.5382299667,
        "portfolio_accuracy": 0.8915,
        "oracle_accuracy": 0.9985,
        "chance_accuracy": 0.4727083333,
        "lift": 9.1653543147,
    },
    "greedy": {
        "allocation": [3, 6, 0, 0, 3],
        "best_single": 0.5382299667,
        "portfolio_accuracy": 0.901,
        "oracle_accuracy": 0.9995,
        "chance_accuracy": 0.5064166667,
        "lift": 8.8703772961,
    },
}


def main() -> int:
    failures: list[str] = []

    candidates = generate_candidates(5, random.Random(7))
    allocations = {
        "uniform": uniform_allocation(5, 12),
        "greedy": greedy_allocation(candidates, 12),
    }
    for name, allocation in allocations.items():
        result = run_experiment(
            candidates, allocation, skill=0.8, n_tasks=2000, seed=7
        )
        actual = {
            "allocation": allocation,
            "best_single": round(result.best_single, 10),
            "portfolio_accuracy": round(result.portfolio_accuracy, 10),
            "oracle_accuracy": round(result.oracle_accuracy, 10),
            "chance_accuracy": round(result.chance_accuracy, 10),
            "lift": round(result.lift, 10),
        }
        if actual != EXPECTED[name]:
            failures.append(
                f"golden {name}: actual {actual} != expected {EXPECTED[name]}"
            )
        else:
            print(f"golden {name}: OK {actual}")

    # Separate step: the harness must agree there are no violations.
    from portfolio_lab.agentic.eval_harness import run_eval

    report = run_eval()
    summary = report.to_dict()["summary"]
    print(f"harness summary: {summary}")
    if report.violations:
        failures.append(f"harness violations: {list(report.violations)}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print("verify_golden: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
