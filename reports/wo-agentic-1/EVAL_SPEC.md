# WO-AGENTIC-1 — Eval spec (pre-registered, spec-first)

Repo: `boyuw/agent-portfolio-lab` · Branch: `wo-agentic-upgrade-1`
Base HEAD (default branch, recorded before any write):
`880d05f3b754260f085c30d3b4aced87dcc2e066`
("Add selection certificates: eval gate, abstention, claim discipline")

## Snapshot divergence found at step 1 (recorded, not hidden)

The VM snapshot in `~/workspace/github-projects/agent-portfolio-lab` was
**stale relative to HEAD**: it lacked `.gitignore`,
`src/portfolio_lab/selection_certificate.py`,
`tests/test_selection_certificate.py`, and
`docs/a16z-upgrade-2026-12-24.md`, and its `README.md` was 7,466 bytes
vs 8,311 at HEAD. Every other file matched HEAD byte-size exactly.
The working copy was synced to HEAD by fetching exactly those five
files via `get_file_contents` (sizes verified: 109 / 8,311 / 12,852 /
6,091 / 5,585). No other local file was touched. All "before" numbers
below are measured on the HEAD-synced copy, not the stale snapshot.

## Baseline (before)

- Test suite: **97 passed** (`python -m pytest -q`, 21.4s).
- Golden behavior (existing code, seed 7, 5 workflows, budget 12,
  2,000 tasks, skill 0.8):
  - uniform allocation `[3,3,2,2,2]`: accuracy 0.8915,
    oracle 0.9985, chance 0.4727083333, lift 9.1653543147.
  - greedy allocation `[3,6,0,0,3]`: accuracy 0.9010,
    oracle 0.9995, chance 0.5064166667, lift 8.8703772961.
  - best single (analytic): 0.5382299667.
- Small golden (3 workflows, seed 11, budget 6, 200 tasks, skill 0.8):
  greedy `[3,2,1]`, accuracy 0.9100, oracle 0.9850,
  chance 0.5041666667, lift 9.9439853076.

## Scope

Additive only. No existing module's behavior changes; no existing test
is edited or deleted. New code lives in a new subpackage
`src/portfolio_lab/agentic/` plus `AGENTS.md`, new tests, and reports.
Synthetic data only (the repo's own seeded simulator); no network, no
real tasks, no new dependencies (standard library only, matching the
repo). Added-line budget: 2,000–5,000 lines total including tests/docs.

## Deliverables

1. `AGENTS.md` — operating contract for agents working in this repo.
2. Typed boundaries, fail-closed: frozen dataclass contracts with
   explicit validation; every invalid input raises a typed error,
   never silently coerces (bool is not an int, NaN/inf rejected,
   unknown fields rejected, out-of-range rejected).
3. Eval harness: golden cases (exact values above), negative cases
   (invalid configs must fail closed), and sealed cases (held-out
   seeds the proposer never sees) with a no-new-violation gate:
   a proposal that passes public eval but fails any sealed case is
   BLOCKed, even if its public score improves.
4. Deterministic replay: a recorded run (config + seed + trace)
   replays to byte-identical results; tampering with any recorded
   field is detected by hash mismatch.
5. Structured trace: append-only JSONL-compatible event records with
   monotonic sequence numbers, event kinds, and a content hash chain.
6. Guardrails (mock, in-process): idempotency keys (replay of same
   key+payload returns cached result; same key+different payload
   fails closed), bounded retry with deterministic backoff schedule,
   timeout via injected clock (no wall-clock dependence in tests),
   budget ledger (spend cannot exceed cap; overspend fails closed
   before execution), approval gate (mock approver; denial or
   missing approval blocks execution).
7. Prompt/config versioning: versioned config + prompt-template
   registry; every run records config version, prompt version, and
   content hashes; unknown version fails closed.
8. HL proposer + sealed gate: a heuristic proposer searches
   allocation/skill configurations against **public** eval seeds only;
   the sealed gate (built on the existing
   `selection_certificate.gate_decision`) judges the proposal on
   sealed seeds. The proposer API must make sealed data unreachable
   (no parameter, no global), verified by a negative test.

## Pre-registered acceptance gates

- G1 Behavior preserved: all 97 pre-existing tests still pass,
  unmodified; golden values above reproduced exactly (float equality
  after round-to-10dp as recorded).
- G2 New tests pass; total count reported exactly (before/after).
- G3 Fail-closed: every negative case in the harness raises / BLOCKs;
  zero silent coercions (asserted per case, not sampled).
- G4 Sealed gate: a deliberately overfit proposal (tuned to public
  seeds, degraded on sealed seeds) is BLOCKed; an honest proposal
  that clears the pre-registered bar on sealed seeds is ADOPTed;
  thin evidence ABSTAINs. No-new-violation: sealed failure blocks
  regardless of public improvement.
- G5 Replay: replay of a recorded run is byte-identical; each
  single-field tamper (seed, allocation, skill, result) is detected.
- G6 Guardrails: idempotent replay does not re-execute (call count
  asserted); retry stops at the bound; timeout fires on injected
  clock; budget overspend never executes; unapproved action never
  executes.
- G7 Determinism: harness run twice produces identical report bytes
  (no timestamps, no dict-order or RNG leakage).
- G8 Line budget: 2,000 ≤ added lines ≤ 5,000 (counted from pushed
  files); no existing file modified except none at all (additive).
- G9 Independent check: a verifier script that shares no code with
  the harness re-derives golden values from the original modules
  and compares against the harness report.

## Non-goals

No merge (branch only). No real LLM calls, no network, no persistence
beyond files the caller writes. Guardrails are mocks demonstrating
the contract, not production infrastructure. Nothing here upgrades
the toy simulation into a benchmark claim; evidence label stays
`synthetic` per the selection-certificate discipline.
