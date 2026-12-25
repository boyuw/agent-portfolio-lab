"""Selection certificates: three decisions, kept separate.

A portfolio experiment makes three different decisions that are easy to
blur together:

1. **Selection** -- which candidate (or allocation) to run.
2. **Certification** -- what claim the evidence actually supports.
3. **Abstention** -- when the evidence is too thin to decide at all.

This module is a small, standard-library-only record keeper for those
decisions. It validates a candidate-portfolio record, applies a
pre-registered eval gate (ADOPT / BLOCK / ABSTAIN), and issues a
certificate only for an adopted configuration whose claims are each
tied to a named piece of evidence. Overclaims and evidence-free claims
are rejected mechanically.

It does not run experiments, estimate selector skill, or verify that
the numbers in a record are true. It checks internal consistency and
claim discipline: a well-formed certificate means the claim is stated
within its evidence, not that the underlying measurement is correct.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

EVIDENCE_LABELS = ("synthetic", "held_out", "production")

# Phrases that turn a bounded measurement into an unbounded promise.
# A certificate may not contain them in any claim.
OVERCLAIM_PHRASES = (
    "guaranteed",
    "optimal",
    "production-ready",
    "production ready",
    "state-of-the-art",
    "state of the art",
    "proven",
    "always",
    "never fails",
    "novel",
    "first-ever",
    "best possible",
)

DECISIONS = ("ADOPT", "BLOCK", "ABSTAIN")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_portfolio_record(record: Any) -> list[str]:
    """Return a list of problems with a candidate-portfolio record.

    An empty list means the record is well-formed enough for the gate.
    Expected shape::

        {
          "portfolio_id": "pf-001",
          "budget": 12,
          "candidates": [
            {"id": "cand-a", "runs": 6, "cost_per_run": 1.0},
            {"id": "cand-b", "runs": 6, "cost_per_run": 1.0},
          ],
          "selector": {"skill_estimate": 0.8},   # or None if unknown
          "evidence": [
            {"id": "ev-1", "label": "synthetic", "n_tasks": 2000,
             "source": "seeded simulation, seed 7"},
          ],
          "metrics": {"accuracy": 0.90, "chance_accuracy": 0.51,
                      "baseline_accuracy": 0.54},
          "sealed_cases": [
            {"id": "sealed-1", "sealed": True, "passed": True},
          ],
        }
    """
    problems: list[str] = []
    if not isinstance(record, dict):
        return ["record must be a dict"]

    if not record.get("portfolio_id"):
        problems.append("portfolio_id is required")

    budget = record.get("budget")
    if not _is_number(budget) or budget <= 0:
        problems.append("budget must be a positive number")

    candidates = record.get("candidates")
    if not isinstance(candidates, list) or len(candidates) < 2:
        problems.append("candidates must list at least two candidates")
        candidates = candidates if isinstance(candidates, list) else []
    seen_ids: set[str] = set()
    total_cost = 0.0
    for cand in candidates:
        if not isinstance(cand, dict) or not cand.get("id"):
            problems.append("each candidate needs an id")
            continue
        if cand["id"] in seen_ids:
            problems.append(f"duplicate candidate id: {cand['id']}")
        seen_ids.add(cand["id"])
        runs, cost = cand.get("runs"), cand.get("cost_per_run")
        if not _is_number(runs) or runs < 0:
            problems.append(f"candidate {cand['id']}: runs must be >= 0")
        if not _is_number(cost) or cost <= 0:
            problems.append(f"candidate {cand['id']}: cost_per_run must be > 0")
        if _is_number(runs) and _is_number(cost):
            total_cost += runs * cost
    if _is_number(budget) and total_cost > budget:
        problems.append(
            f"allocation cost {total_cost:g} exceeds budget {budget:g}"
        )

    selector = record.get("selector")
    if not isinstance(selector, dict) or "skill_estimate" not in selector:
        problems.append("selector.skill_estimate is required (use None if unknown)")
    else:
        skill = selector["skill_estimate"]
        if skill is not None and not (_is_number(skill) and 0.0 <= skill <= 1.0):
            problems.append("selector.skill_estimate must be None or in [0, 1]")

    evidence = record.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        problems.append("evidence must list at least one evidence item")
        evidence = evidence if isinstance(evidence, list) else []
    for item in evidence:
        if not isinstance(item, dict) or not item.get("id"):
            problems.append("each evidence item needs an id")
            continue
        if item.get("label") not in EVIDENCE_LABELS:
            problems.append(
                f"evidence {item['id']}: label must be one of {EVIDENCE_LABELS}"
            )
        n = item.get("n_tasks")
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            problems.append(f"evidence {item['id']}: n_tasks must be an int >= 0")
        if not item.get("source"):
            problems.append(f"evidence {item['id']}: source is required")

    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        problems.append("metrics dict is required")
    else:
        for key in ("accuracy", "chance_accuracy", "baseline_accuracy"):
            value = metrics.get(key)
            if not _is_number(value) or not 0.0 <= value <= 1.0:
                problems.append(f"metrics.{key} must be a number in [0, 1]")

    sealed = record.get("sealed_cases", [])
    if not isinstance(sealed, list):
        problems.append("sealed_cases must be a list")
    else:
        for case in sealed:
            if not isinstance(case, dict) or not case.get("id"):
                problems.append("each sealed case needs an id")
            elif not isinstance(case.get("passed"), bool):
                problems.append(f"sealed case {case['id']}: passed must be bool")

    return problems


def record_hash(record: dict) -> str:
    """Stable SHA-256 over the canonical JSON of a record."""
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def gate_decision(record: dict, policy: dict) -> dict:
    """Apply a pre-registered eval gate to a portfolio record.

    ``policy`` thresholds must be fixed before looking at results:
    ``min_n_tasks``, ``min_improvement`` (accuracy over the best-single
    baseline), and ``require_sealed_pass`` (default True).

    Decision semantics:

    - **BLOCK** -- measured evidence says no: a sealed regression case
      failed, or improvement is below the pre-registered bar. A sealed
      failure blocks even when average accuracy improves.
    - **ABSTAIN** -- evidence too thin to decide: malformed record,
      unknown selector skill, or total tasks below ``min_n_tasks``.
      Abstention is a decision, not a soft pass.
    - **ADOPT** -- sealed cases pass, evidence is thick enough, and
      improvement clears the bar.
    """
    reasons: list[str] = []
    problems = validate_portfolio_record(record)
    if problems:
        return {"decision": "ABSTAIN", "reasons": [f"invalid record: {p}" for p in problems]}

    sealed = [c for c in record.get("sealed_cases", []) if c.get("sealed")]
    if policy.get("require_sealed_pass", True):
        failed = [c["id"] for c in sealed if not c["passed"]]
        if failed:
            return {
                "decision": "BLOCK",
                "reasons": [f"sealed regression case(s) failed: {', '.join(failed)}"],
            }
        if not sealed:
            reasons.append("no sealed regression cases recorded")

    if record["selector"]["skill_estimate"] is None:
        return {
            "decision": "ABSTAIN",
            "reasons": reasons + ["selector skill unknown; estimate it on held-out tasks first"],
        }

    total_n = sum(item["n_tasks"] for item in record["evidence"])
    min_n = policy.get("min_n_tasks", 0)
    if total_n < min_n:
        return {
            "decision": "ABSTAIN",
            "reasons": reasons + [f"evidence too thin: {total_n} tasks < pre-registered {min_n}"],
        }

    improvement = record["metrics"]["accuracy"] - record["metrics"]["baseline_accuracy"]
    min_improvement = policy.get("min_improvement", 0.0)
    if improvement < min_improvement:
        return {
            "decision": "BLOCK",
            "reasons": reasons + [
                f"improvement {improvement:.4f} below pre-registered bar {min_improvement:.4f}"
            ],
        }

    return {
        "decision": "ADOPT",
        "reasons": reasons + [
            f"improvement {improvement:.4f} clears bar {min_improvement:.4f} "
            f"on {total_n} tasks"
        ],
    }


def _claim_problems(claims: Any, evidence_ids: set[str]) -> list[str]:
    problems: list[str] = []
    if not isinstance(claims, list) or not claims:
        return ["at least one claim is required"]
    for claim in claims:
        if not isinstance(claim, dict) or not claim.get("text"):
            problems.append("each claim needs text")
            continue
        text = claim["text"]
        lowered = text.lower()
        for phrase in OVERCLAIM_PHRASES:
            if phrase in lowered:
                problems.append(f"overclaim phrase {phrase!r} in claim: {text!r}")
        ref = claim.get("evidence_ref")
        if not ref:
            problems.append(f"claim has no evidence_ref: {text!r}")
        elif ref not in evidence_ids:
            problems.append(f"claim cites unknown evidence {ref!r}: {text!r}")
    return problems


def issue_certificate(
    record: dict,
    decision: dict,
    claims: list[dict],
    *,
    expires: str,
    may_not_claim: list[str],
) -> dict:
    """Issue a selection certificate, or raise ValueError.

    Only an ADOPT decision can be certificated. Every claim must cite
    an evidence item in the record and contain no overclaim phrase.
    ``expires`` (ISO date string) and a non-empty ``may_not_claim``
    list are mandatory: a certificate without stated limits and an
    expiry is exactly the failure mode this module exists to prevent.
    """
    if decision.get("decision") != "ADOPT":
        raise ValueError(
            f"only ADOPT can be certificated, got {decision.get('decision')!r}"
        )
    problems = validate_portfolio_record(record)
    if problems:
        raise ValueError(f"invalid record: {problems}")
    evidence_ids = {item["id"] for item in record["evidence"]}
    problems = _claim_problems(claims, evidence_ids)
    if not expires:
        problems.append("expires is required")
    if not may_not_claim:
        problems.append("may_not_claim must list at least one limit")
    if problems:
        raise ValueError("; ".join(problems))

    labels = sorted({item["label"] for item in record["evidence"]})
    return {
        "certificate_version": 1,
        "portfolio_id": record["portfolio_id"],
        "record_hash": record_hash(record),
        "decision": "ADOPT",
        "evidence_labels": labels,
        "claims": claims,
        "may_not_claim": may_not_claim,
        "expires": expires,
    }


def validate_certificate(certificate: Any, record: dict) -> list[str]:
    """Check a certificate against its record; empty list means valid.

    Catches post-issuance tampering (record hash mismatch), decision
    inflation (anything but ADOPT), and claims that cite evidence the
    record does not contain.
    """
    if not isinstance(certificate, dict):
        return ["certificate must be a dict"]
    problems: list[str] = []
    if certificate.get("decision") != "ADOPT":
        problems.append("certificate decision must be ADOPT")
    if certificate.get("portfolio_id") != record.get("portfolio_id"):
        problems.append("portfolio_id does not match record")
    if certificate.get("record_hash") != record_hash(record):
        problems.append("record_hash mismatch: record changed after issuance")
    evidence_ids = {item["id"] for item in record.get("evidence", [])}
    problems += _claim_problems(certificate.get("claims"), evidence_ids)
    if not certificate.get("expires"):
        problems.append("expires is required")
    if not certificate.get("may_not_claim"):
        problems.append("may_not_claim must list at least one limit")
    labels = {item["label"] for item in record.get("evidence", [])}
    if set(certificate.get("evidence_labels", [])) != labels:
        problems.append("evidence_labels do not match record evidence")
    return problems
