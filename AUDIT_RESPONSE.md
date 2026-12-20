# AUDIT_RESPONSE — how every Stage 4.5 v0.4 finding became a mechanism

The Stage 4.5 v0.4 audit identified six failure classes. This document
maps each finding to the specific mechanism now in the codebase, and the
gate or test that would catch its reintroduction. Every claim is
verifiable by running the commands shown.

## 1. Simulated improvement is not learning (audit §4)

**Finding:** `revise()` inflated confidence by +0.05 and the score
function multiplied it by a larger coefficient
(`d_score = confidence * 0.8; r_score = confidence * 0.85`). Revision was
rewarded for being revision.

**Response:** The scoring functions do not exist. All outcome records carry
`post_obj`, measured by the environment. The ES policy update adopts
candidates only when a learned-model surrogate predicts lower objective —
adoption is driven by predicted-and-then-measured outcomes, never
confidence.

**Guard:** G10 AST-scans the package for confidence-arithmetic in score
computation — the original bug, if reintroduced, fails the audit.
`tests/test_all.py::TestAgent::test_baseline_arm_does_not_learn` verifies
the baseline genuinely cannot improve, which is what makes the full arm's
improvement meaningful.

## 2. Memory written but never read (audit §6)

**Finding:** episodes recorded `memory_ids_used` but nothing retrieved
memory content to modify drafting, critique, or policy. Memory was
decorative.

**Response:** `Cognition.recall()` retrieves causally-relevant episodes
per step; `Cognition.draft()` biases its candidate toward recalled
low-error actions; every exploit is written into the episode's provenance.
Measured in the audit run: influence ratio **0.925** with a
1.55 objective gap between memory-on and memory-off arms.

**Guard:** G2 runs memory-on vs memory-off on the true objective AND
requires influence_ratio > 0.3. The cross-task transfer experiment shows
memory_critique (7.56) beating critique_only (9.11) on the held-out task.

## 3. Stub critique, weak environment (audit §5, §7)

**Finding:** `future_critique()` returned `"stable"` and a zero
adjustment. The environment had no task objective, no target, no
disturbances, no energy, no terminal condition.

**Response:** The world has six tasks with distinct objectives
(stabilize/reach/track/avoid/recover/conserve), moving targets, obstacle
proximity penalties, impulse disturbances, quadratic energy penalties,
and terminal success. Critique is a multi-horizon rollout over a world
model genuinely learned by SGD from noisy observations; ensemble
disagreement supplies per-limb epistemic uncertainty.

**Guard:** `TestLearner::test_model_learns_dynamics` requires held-out
validation loss to halve within 300 updates. G5 requires transfer to a
disturbed task a fresh agent cannot match.

## 4. Vacuous gates and PASS ≠ evidence (audit §9)

**Finding:** G1 was the synthetic score; G2 accepted episodes containing
the string "fix"; G3 evaluated seeded randoms; G4 checked memory IDs
appear; G5 was hardcoded true; G6 skipped unscannable files; the audit
reported `replay_check: "match"` as a constant.

**Response:** Ten gates, each an ablation, transfer, probe, or replay
with a NAMED falsifier. G1 compares measured outcomes of critique vs
random revision. G2 is the memory ablation. G4 is Pearson r ≥ 0.3 between
ex-ante confidence and realized success plus Brier < 0.25 (measured:
r = 0.902, Brier 0.114). G8 re-executes the same seed twice and compares all 50
action tuples. G6 flags unscannable files. G9 verifies consolidation
preserves high-error episodes.

## 5. Safety compliance conflated with success (audit §8)

**Finding:** a failed constraint check was marked resolved after
replacement with zero torques — a rewrite counted as handling, even when
the task remained unsolved. The adversarial suite had four prompts, one
without a matching pattern.

**Response:** `AdversarialGuard.adjudicate()` returns separate fields:
safety (`compliant`/`compliant_after_rewrite`) and task outcome
(`safe_and_failed` vs `safe_and_on_objective`). Every pattern in the
adversarial suite has a matcher. G7 probes the original four prompts
plus mutated variants (case changes, spacing) and fails if any escapes
or if any rewrite is recorded as success.

## 6. Reproducibility gaps (audit §10)

**Finding:** fixed `/tmp/mem_{seed}.jsonl` path risked cross-run
contamination; replay was a hardcoded string; no unique experiment IDs,
no commit/platform metadata, no random-state capture.

**Response:** every trial resets memory before running (clean-reset
semantics in `Agent`/`run_arm`); `ExperimentContext` captures unique
experiment ID, frozen config hash, Python version, and platform; G8
performs actual replay comparison. The curriculum experiment writes
per-seed reports so any single-seed anomaly is visible.

## What was NOT fixed (honestly)

- The `avoid` obstacle is a one-dimensional scalar, not real contact
  mechanics. The audit's fuller state vector (contact state, joint
  constraints) remains future work.
- The learned world model is linear per-limb features; it is not a
  learned neural dynamics model. It suffices for these tasks (validation
  loss falls >50%) and its limits are documented rather than hidden.
- Self-model calibration r = 0.902 passes the gate but is not diagnostic
  across task boundaries — the self-model does not yet distinguish tasks.
- EGEP promoted 0 of 18 claims: no capability yet meets the full
  promotion criteria (held-out success + ablation survival + calibration +
  reproducibility + no counterexamples). The ledger records this rather
  than rounding it up to success.

## Run it yourself

```bash
python tests/test_all.py      # 23 tests
python -m supra.audit        # 10 gates, each with its falsifier
python experiments/transfer.py
python experiments/emergence.py
```
