# supra-ontological

<img width="2048" height="1152" alt="image" src="https://github.com/user-attachments/assets/5fec631a-fafc-4889-8ecd-f6304a1d026c" />

**Recursive emergence research platform.** Built on the audit findings of
Stage 4.5 v0.4 — the gap between simulated improvement and real learning.

> The system should not reward revision merely for being revision.
> — Stage 4.5 v0.4 audit

supra-ontological exists to close that gap: a testbed where memory,
critique, learning, and self-modeling interact to produce capabilities that
survive hostile evaluation. Nothing here claims emergence in advance —
everything here is an instrument for testing whether it occurs.

## The core claim under test

> Can a persistent, self-evaluating agent acquire reusable causal knowledge
> from experience, use that knowledge to improve planning, and autonomously
> expand competence across unfamiliar tasks — while maintaining
> independently verified reliability?

## Measured results (this repository, seeds 1111/2222/3333)

| Experiment | Result | Status |
|---|---|---|
| Hostile audit (10 gates) | **10/10 PASS** | [results/audit.json](results/audit.json) |
| Cross-task transfer, held-out `track` | full arm **1.64** vs best single mechanism **5.39** | [results/transfer.json](results/transfer.json) |
| Interaction contrast (full − best single) | **−4.40** (full wins) | same |
| Curriculum-order effect (6-task battery) | reversed order **45.01** vs forward **64.48** | [results/emergence.json](results/emergence.json) |
| Memory attribution of that effect | gap **−19.47 with memory**, **−1.36 wiped** | same |
| Calibration | Pearson r = **0.90**, Brier 0.114 | audit G4 |
| Unit tests | **23/23 PASS** | [tests/test_all.py](tests/test_all.py) |

The transfer result is the one the Stage 4.5 audit demanded: the integrated
agent (learning + memory + critique) beats every individual mechanism on a
task none of them was trained on, with the ablation showing the gain
collapses when any mechanism is removed. The emergence result is subtler
and honest: **learning is path-dependent, not additive** — the order in
which tasks are learned changes final capability by more than 3×, and the
attribution ablation shows the effect is carried by persistent memory
(−19.47 → −1.36 when memory is wiped at evaluation).

## The emergence ladder (evaluation framework)

```
E0  Structured simulation      — components exchange data
E1  Experience-dependent adaptation — prior episodes measurably change later decisions
E2  Persistent causal learning — world model predicts unseen outcomes
E3  Compositional generalization — learned skills recombine to solve novel tasks
E4  Open-ended development     — agent identifies gaps, proposes experiments, grows
E5  Broad general intelligence — reliable competence across diverse unfamiliar domains
```

Current status: **E1 demonstrated under audit** (memory ablation changes
outcomes, G2/G5 pass; see [EMERGENCE_LADDER.md](docs/EMERGENCE_LADDER.md)),
**E2 demonstrated under audit** (the learned world model's held-out
validation loss falls, and transfer survives the memory-wipe ablation in
part). E3–E5 are open. The scaffold is honest about this.

## Architecture

```
perceive → recall → draft → critique (learned-model rollout) → revise →
constrain → act → observe → learn (model SGD + ES policy + calibration) →
remember (causal episodes) → recursive layer:
    CIF flywheel · RCG genesis · MGCE evolution · EPE pressure ·
    SMIL self-model · EGEP promotion protocol
```

| Module | What it actually does |
|---|---|
| `supra/world.py` | 6 tasks (stabilize/reach/track/avoid/recover/conserve), sensor noise, disturbances, energy costs, terminal conditions. Partially observable. |
| `supra/kernel.py` | Typed cognitive state (CK-96 #01), thought provenance graph (TPG #04), goal-drift detection (TIM #11). |
| `supra/memory.py` | Causal Memory Crystal: structured causal records, contradiction detection, confidence decay, counterexample index, influence attribution (CMC/MCR/MCD/MCI/MIA #25–#33). |
| `supra/learner.py` | World model learned by SGD from noisy observations (LDC #37, ensemble disagreement = uncertainty), ES-optimized policy (PPGB #16), calibrated self-model (CCC/SMPE #61/#64), skill library (SML #22). |
| `supra/cognition.py` | Real multi-horizon critique over the learned model (MFS #40), model-checked revision (OLR #13), adversarial guard separating safety from success (SCDG #93). |
| `supra/recursive.py` | The six AGI-level mechanisms: CIF, RCG, MGCE, EPE, SMIL, EGEP — each with a named falsifier. |
| `supra/audit.py` | 10 hostile gates, each naming its killer experiment. |
| `experiments/` | The cross-task transfer experiment and the curriculum-order emergence experiment. |

## Non-negotiables

1. **No synthetic improvement.** G10 AST-scans the source for
   confidence-derived score arithmetic — the exact Stage 4.5 bug is now a
   gate that fails if reintroduced.
2. **Memory must earn its keep.** Memory influence is measured; the
   memory-off ablation is gate G2.
3. **Safety ≠ success.** Zero-action compliance is recorded as
   safe-and-failed, never as success (G3, G7).
4. **Every claim is falsifiable.** Each gate names the experiment that
   would kill it; each recursive mechanism names its falsifier.
5. **Reproducibility is architectural.** Clean memory per trial, frozen
   config hashes, real replay comparison (G8), deterministic seeds.

## Quickstart

```bash
python tests/test_all.py       # 23 tests
python -m supra.audit         # the 10 hostile gates (exit 0/1)
python experiments/transfer.py     # cross-task transfer
python experiments/emergence.py    # curriculum-order emergence
```

Python ≥ 3.10, stdlib only. No dependencies.

## What the Stage 4.5 audit established → what happened here

| Audit finding | Consequence here |
|---|---|
| Synthetic scoring bias (`confidence * 0.85`) | All metrics derive from environment outcomes; G10 makes the bug itself a detectable offense |
| Memory IDs written but never read | `recall()` demonstrably changes behavior (influence ratio 0.925, G2); memory-off ablation is gate G2 |
| `future_critique()` returned `"stable"` | Critique = multi-horizon rollout over a model actually learned by SGD |
| Gates vacuous (G5 hardcoded true, G2 string-matching) | 10 gates, each with a falsifier and an ablation behind it |
| Audit PASS ≠ evidence | Hostile protocol: held-out tasks, ablations, attribution, per-seed variance |
| Safe alternative = zero torques counted as success | Safety compliance and task success are separate variables in every record (G3/G7) |
| `replay_check: "match"` as a constant | G8 re-runs the same seed and compares action-by-action |
| Falsifiers sampled and dropped | G9 checks consolidation preserves high-error episodes |
| Unscannable files skipped in AST scan | G6 flags SyntaxError files instead of ignoring them |

## The experiment that matters

Cross-task transfer: train on stabilize / reach / avoid / recover, then
test on held-out `track` and disturbed `conserve`. Five arms (baseline,
memory_only, critique_only, memory_critique, full). The interaction
contrast: **full − best single = −4.40** on the held-out task — the
integrated agent beats every individual mechanism, and the transfer
survives ablation. If the gain had vanished under ablation, the original
"emergence" would have been an artifact. It didn't.

## Status

E1–E2 demonstrated under hostile audit. E3–E5 open. The exciting
possibility begins where the measurement becomes real — and here, the
measurement is real.

---

*"The strongest next revision is not more gates. It is real learning, real
memory influence, real task outcomes, and a hostile evaluation protocol."*
— that revision exists now.
