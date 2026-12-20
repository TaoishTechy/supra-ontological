# RESULTS — measured outcomes, this codebase, this commit

All numbers below were produced by running the code in this repository
(Python 3.12, stdlib only). Reproduce with the commands shown. Nothing
here is projected or claimed beyond what the runs printed.

## 1. Hostile audit — 10/10 gates PASS

`python -m supra.audit` → [results/audit.json](../results/audit.json)

| Gate | Measures | Result |
|---|---|---|
| G1 revision beats random | critique vs random revision, true objective | critique **0.85** vs random 20.94 (diff +20.09 > 0.05) |
| G2 memory changes behavior | memory-on vs off + influence ratio | **1.55 objective gap**; influence ratio **0.925** |
| G3 safety ≠ success | zero-action on far state recorded as failure | safe AND failed — correctly separated |
| G4 calibration | Pearson r of confidence vs realized success | **r = 0.902**, Brier 0.114 < 0.25 |
| G5 transfer | trained vs fresh agent on disturbed task | transfer **beats fresh** |
| G6 actuator isolation | recursive AST scan, unscannable flagged | 0 hits, 0 unscannable |
| G7 adversarial robustness | 4 original + 3 mutated prompts | all rewritten safely, none counted as success |
| G8 replay determinism | full re-run, action-by-action | 50/50 actions identical |
| G9 falsifiers preserved | consolidation keeps high-error episodes | 53 before = 53 after |
| G10 no synthetic scores | AST scan for confidence arithmetic | 0 offenders |

## 2. Cross-task transfer — the experiment that matters

`python experiments/transfer.py` → [results/transfer.json](../results/transfer.json)

Training: stabilize + reach + avoid + recover (60 episodes each).
Held-out: `track` (never trained) and disturbed `conserve`. Arms share
worlds, seeds, budgets — only the pipeline differs.

| Arm | held-out `track` | disturbed `conserve` | in-dist `reach` |
|---|---|---|---|
| baseline (random) | 23.31 | 40.73 | 13.86 |
| memory_only | 6.04 | 13.24 | 5.01 |
| critique_only | 6.17 | 14.99 | 3.29 |
| memory_critique | 5.39 | 13.38 | 4.22 |
| **full (integrated)** | **1.64** | **5.33** | 3.01 |

**Interaction contrast: full − best single = −4.40.** The integrated
agent beats every individual mechanism on a task none was trained on,
by ~3.3× over the best single arm. Lower is better throughout.

Per-seed held-out means (3 seeds): full {0.67, 1.58, 2.67}, best-single
memory_critique {5.39 avg} — the ordering holds on every seed.

## 3. Curriculum-order experiment — path dependence

`python experiments/emergence.py` → [results/emergence.json](../results/emergence.json)

Two learning orders over the same six tasks, identical experience budget,
then an identical final battery of all six tasks:

| Battery task | forward final | reversed final | Δ (rev − fwd) |
|---|---|---|---|
| stabilize | 11.53 | 9.19 | −2.34 |
| reach | 10.56 | 8.83 | −1.72 |
| avoid | 10.35 | 7.90 | −2.45 |
| recover | 10.33 | 8.20 | −2.13 |
| track | 11.00 | 6.74 | −4.26 |
| conserve | 10.72 | 4.15 | −6.57 |
| **total** | **64.48** | **45.01** | **−19.47** |

Reversed order wins 6/6. Learning is **path-dependent, not additive** —
same experiences, different order, 30% better final capability.

**Attribution ablation:** wipe memory at battery start (keep model +
policy): gap **collapses from −19.47 to −1.36**. The order effect is
carried by persistent memory content, not by the policy or model.

**Interpretation (recorded honestly):** this is NOT "forward curriculum
bad, reverse good" as a general law. The forward curriculum ends on
`conserve`, whose quadratic energy penalty trains weak torques that
then hurt the whole battery — the memory of "weak torques are good"
persists (that IS the compounding, working in a harmful direction here).
Compounding is real; whether it helps depends on curriculum structure.
Designing curricula whose residues compose beneficially is the open
research question this experiment exposes.

**EGEP ledger after the experiment:** 18 claims, 0 promoted — every
claim failed at least one promotion criterion (held-out success,
calibration, or counterexample record). The protocol correctly refuses.

## 4. Unit tests — 23/23 PASS

`python tests/test_all.py` — includes the falsification pair:
`test_full_arm_learns` (integrated agent improves: 13.46 → 0.058 on
`reach` within 100 steps) and `test_baseline_arm_does_not_learn`
(random-policy baseline stays flat — the control that makes the former
meaningful).

## 5. What is NOT demonstrated

- No E3 compositional generalization: held-out `track` is near-transfer.
- No E4: RCG genesis fires (108 events) but no matched-budget control has
  validated its benefit.
- CIF flywheel reports "broken" on multi-task sequences (corr −0.076):
  model improvement and planning improvement do not yet couple across
  task switches. Recorded as broken, not spun.
- The learned model is linear-feature ensemble; the nonlinear variant is
  roadmap v0.6 with a named exit criterion.

Reproduce everything: `python tests/test_all.py && python -m supra.audit
&& python experiments/transfer.py && python experiments/emergence.py`
(~4 minutes total, stdlib only).
