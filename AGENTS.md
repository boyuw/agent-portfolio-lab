# AGENTS.md — operating contract for agents in this repo

This repo is a toy-scale, synthetic-data companion to
arXiv:2609.18126 (portfolio of agentic workflows + imperfect
selector + compute budget). It is a teaching simulation, not a
benchmark and not the paper's method. Agents working here keep it
that way.

## Ground rules

1. **Synthetic only.** No real tasks, no real user data, no network
   calls, no model API calls. Evidence label is `synthetic` and it
   travels with every claim (see `selection_certificate.py`).
2. **Standard library only.** `pyproject.toml` declares no runtime
   dependencies; do not add any without an explicit decision
   recorded in a report. Tests run with plain `pytest`.
3. **Preserve behavior.** Existing modules' semantics and the demo's
   seed-7 numbers are golden. Change them only with a spec that
   names the new golden values *before* the change.
4. **Spec first.** Any upgrade starts with a pre-registered eval
   spec under `reports/<work-order>/EVAL_SPEC.md`: baseline commit,
   baseline test count, golden values, acceptance gates, non-goals.
   Push/commit the spec before implementing.
5. **Fail closed at boundaries.** Untyped input (JSON, proposer
   output, config files) enters only through
   `portfolio_lab.agentic.contracts`. Unknown fields, bools-as-ints,
   NaN/inf, and out-of-range values are typed rejections, never
   silent coercions. New boundaries follow the same rule.
6. **Sealed means sealed.** The proposer sees public eval seeds
   only (`agentic.proposer.PUBLIC_SEEDS`). Sealed seeds/cases live
   in the gate and the eval harness; never pass them to, or import
   them into, proposer code. A sealed failure BLOCKs adoption even
   when public scores improve (no-new-violation rule).
7. **Claims need evidence.** Selection, certification, and
   abstention are separate decisions. Use
   `selection_certificate.gate_decision` / `issue_certificate`;
   never hand-write a certificate, never use overclaim phrasing
   ("optimal", "guaranteed", "production-ready", ...), always state
   `may_not_claim` and an expiry.
8. **Determinism.** No wall-clock timestamps, no unseeded RNG, no
   dict-order dependence in records, traces, or reports. A recorded
   run must replay byte-identically (`agentic.runner.replay`).
9. **Guardrails before execution.** Agent actions that spend budget
   or need approval go through `agentic.guardrails.GuardedExecutor`
   (idempotency → approval → budget reservation → retry/timeout →
   commit/refund). Overspend and unapproved actions must never run.
   These are in-process mocks of the contract, not production
   infrastructure — say so wherever they are described.
10. **Version everything.** Prompts and configs are referenced by
    immutable registry labels (`name@version`) with content hashes
    (`agentic.versioning`). Unknown version = hard error, never a
    "latest" fallback. Changing content means a new version.
11. **Trace what you did.** Recorded runs carry a hash-chained
    structured trace (`agentic.trace`). If it isn't in the trace,
    it didn't happen; if the chain doesn't validate, nothing in it
    is trusted.
12. **Report honestly.** Every work order ends with
    `reports/<work-order>/RESUME.md`: base commit, branch, test
    counts before/after (exact), files/lines added, gate verdicts
    with evidence, and blockers. Snapshot/remote divergence found
    along the way is recorded, not smoothed over. No merge without
    the owner's explicit nod.

## Layout

```
src/portfolio_lab/            original simulator (unchanged semantics)
  simulate.py selector.py allocate.py metrics.py
  export.py sweep.py demo.py selection_certificate.py
  agentic/                    agent contracts over the simulator
    contracts.py versioning.py trace.py guardrails.py
    runner.py eval_harness.py proposer.py errors.py
tests/                        pytest; agentic tests are test_agentic_*.py
reports/<work-order>/         EVAL_SPEC.md (before) + RESUME.md (after)
docs/                         DESIGN.md, WORKED_EXAMPLE.md, upgrade notes
```

## Commands

```bash
PYTHONPATH=src python -m portfolio_lab.demo   # golden demo, seed 7
python -m pytest -q                           # full suite
python -m pytest -q tests/test_agentic_eval.py
PYTHONPATH=src python reports/wo-agentic-1/verify_golden.py
```

## Definition of done for an upgrade

- Pre-registered gates in the spec all pass, with the evidence in
  the RESUME (counts, hashes, verdicts — not adjectives).
- Pre-existing tests pass unmodified; new behavior has new tests,
  including negative (fail-closed) cases for every new boundary.
- Eval harness report has zero violations, or every violation is
  named as inherited debt with a reason it does not block.
- Added lines stay inside the spec's budget; no unrelated files
  touched; branch pushed, merge left to the owner.
