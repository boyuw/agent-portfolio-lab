# WO-AGENTIC-1 — RESUME

Repo: `boyuw/agent-portfolio-lab` · Branch: `wo-agentic-upgrade-1`
(no merge; owner decides)

- Base HEAD before: `880d05f3b754260f085c30d3b4aced87dcc2e066`
- Spec-first commit (only `reports/wo-agentic-1/EVAL_SPEC.md`):
  `1ef659931dc8d4fbb5748353d19602ed9341ca15`
- Implementation commit: this file's commit (see branch HEAD).

## Snapshot divergence (found at step 1, recorded in the spec)

The VM snapshot was stale vs HEAD: missing `.gitignore`,
`src/portfolio_lab/selection_certificate.py`,
`tests/test_selection_certificate.py`,
`docs/a16z-upgrade-2026-12-24.md`; `README.md` 7,466 vs 8,311
bytes at HEAD. All other files matched HEAD byte-size exactly.
Working copy synced to HEAD by fetching exactly those five files
via `get_file_contents` (sizes verified). "Before" numbers are on
the HEAD-synced copy.

## Tests before / after

- Before: **97 passed** (HEAD-synced baseline).
- After: **188 passed** (97 pre-existing, unmodified + 91 new).
- Demo unchanged: seed 7, greedy accuracy 0.9010, lift 8.87.

## What was added (additive only; no existing file modified)

Existing-file byte sizes re-verified against HEAD after the work:
all identical. New files:

| Area | Files | Lines |
|---|---|---|
| `AGENTS.md` | 1 | 96 |
| `src/portfolio_lab/agentic/` (contracts, errors, versioning, trace, guardrails, runner, eval_harness, proposer, `__init__`) | 9 | 2,345 |
| `tests/test_agentic_*.py` | 5 | 944 |
| `reports/wo-agentic-1/` (EVAL_SPEC, verify_golden, this RESUME) | 3 | 111 + 90 + this file |
| **Total** | **18** | **~3,700 (inside the 2,000–5,000 cap)** |

Deliverables per spec: AGENTS.md operating contract; typed
fail-closed boundaries (unknown fields / bool-as-int / NaN / range
all rejected, 23 negative cases); eval harness (3 golden exact,
23 negative, 3 sealed, no-new-violation check); deterministic
replay (hash-sealed RunRecord, single-field tamper tests);
structured trace (closed event vocabulary, hash-chained JSONL);
guardrails mock (idempotency, bounded retry with deterministic
backoff, injected-clock timeout, reserve/commit/refund budget,
mock approval — overspend/unapproved never execute, call counts
asserted); prompt/config versioning (immutable labels, unknown
version fails closed, strict rendering); HL proposer + sealed
gate (below). Standard library only, synthetic data only.

## Proposer + sealed gate evidence

- Proposer (public seeds 7/8/9 only; API has no sealed parameter,
  asserted by signature inspection): allocation `(3,3,0,1,5)`,
  public score 0.8958, 55 candidates evaluated, deterministic.
- Sealed gate (seeds 101/202/303, 1,000 tasks each, via existing
  `selection_certificate.gate_decision`): **ADOPT** — sealed
  accuracy 0.8860 vs baseline 0.5382, sealed lift 7.68.
- Degenerate proposal (single workflow, skill 0, claimed public
  score 0.99): **BLOCK** — sealed cases failed; gate re-measures
  and never reads the claimed score.
- Thin evidence (100 tasks vs pre-registered 100,000): **ABSTAIN**.
- Public/sealed seed overlap: **BLOCK** (compromised evidence).

## Gate verdicts (pre-registered in EVAL_SPEC.md)

- G1 Behavior preserved: PASS — 97/97 pre-existing tests pass
  unmodified; golden values exact (uniform lift 9.1653543147,
  greedy lift 8.8703772961).
- G2 New tests: PASS — 91 new, 188 total.
- G3 Fail-closed: PASS — 23/23 negative cases rejected with typed
  errors; guardrail negatives assert non-execution.
- G4 Sealed gate: PASS — ADOPT/BLOCK/ABSTAIN as above;
  no-new-violation check tested both ways.
- G5 Replay: PASS — byte-identical replay; 8 single-field tamper
  variants all detected.
- G6 Guardrails: PASS — idempotent replay executes once and
  spends once; retry bound/schedule exact; timeout on fake clock;
  overspend and denial never execute.
- G7 Determinism: PASS — harness report byte-identical across
  runs; identical records/traces byte-identical.
- G8 Line budget / additive: PASS — ~3,700 lines; zero existing
  files modified (byte sizes match HEAD).
- G9 Independent verifier: PASS —
  `reports/wo-agentic-1/verify_golden.py` re-derives golden values
  from the original modules only (no agentic code) and checks the
  harness reports zero violations (3 golden / 23 negative /
  3 sealed).

## Blockers / limits

None blocking. Honest limits: guardrails are in-process mocks of
the contract (timeout is cooperative, approval is a mock
approver, idempotency store is in-memory); the proposer is a
deterministic heuristic, not an LLM; all evidence is synthetic
and labeled as such. Branch is pushed for owner review; no merge
was performed.
