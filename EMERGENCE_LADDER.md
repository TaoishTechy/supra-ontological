# EMERGENCE_LADDER — current position, with evidence and falsifiers

This document states exactly what is demonstrated, what the evidence is,
what would falsify it, and what is NOT demonstrated. Levels follow the
ladder proposed in the Stage 4.5 audit; nothing is promoted without the
audit's own criteria.

## E0 — Structured simulation ✅ (trivially)

Components exchange typed state through the kernel contract. Not a claim,
just the floor.

## E1 — Experience-dependent adaptation ✅ (demonstrated under audit)

**Claim:** prior episodes measurably change later decisions beyond random
variation.

**Evidence:**
- G2 (memory ablation): memory_critique mean 7.56 vs critique_only 9.11 on held-out
  `track`, diff 1.55 > 0.03 threshold; influence ratio 0.925.
- Memory attribution in the emergence experiment: the curriculum-order
  gap of −19.47 collapses to −1.36 when memory is wiped at evaluation —
  the change in outcomes is carried by memory content.

**Falsifier:** memory-on vs memory-off indistinguishable (G2 diff ≤
0.03, or influence ratio ≤ 0.3). G2 runs every audit; its failure would
demote E1 immediately.

**Not claimed:** E1 does not require the recalled content to be *correct*
— only consequential. Correctness is E2's problem.

## E2 — Persistent causal learning ✅ (demonstrated under audit, scoped)

**Claim:** a learned world model predicts unseen outcomes, and planning
with it beats planning without it.

**Evidence:**
- `TestLearner::test_model_learns_dynamics`: held-out validation loss
  falls by >50% within 300 SGD updates on noisy transitions.
- G1: critique-guided revision beats random revision on the true
  objective (critique 0.85 vs random 20.94 — diff 20.09 > 0.05).
- G5: the transfer arm retains its learned policy and beats a fresh
  agent on a disturbed task the fresh agent has equal time on.

**Falsifier:** G1 diff ≤ 0.05 (revision adds nothing), or validation loss
fails to fall, or transfer arm ≥ fresh arm in G5.

**Scope honestly stated:** the model is a linear ensemble over
per-limb features. It is a *learned* model (the dynamics are never given
to it), it is validated held-out, and it carries planning — but "causal
learning" here means regression on interventions the agent itself took.
No do-calculus, no confounder handling. That is E2-floor, and it is
labeled as such.

## E3 — Compositional generalization ❌ (open)

The transfer experiment's `full` arm (1.64) vs best-single (5.39) shows
*integration* beats components. But the held-out `track` task is similar
in structure to trained `reach` — that is near-transfer, not
compositional recombination of skills. No experiment here tests skills
recombining into a task whose structure is a novel composition.

**What would count:** train stabilize+reach, test a task whose objective
is the conjunction (hold posture AND track target), with the skill
library supplying both sub-skills to a composer that was never trained on
the conjunction. Not built yet.

## E4 — Open-ended development ❌ (open)

RCG genesis events fire (108 events across the emergence experiment —
sigma and recall-width adaptations), but their gains are not yet
measured against fixed-hyperparameter controls. The genesis ledger
records *decisions*, not yet *validated improvements*. The honest status
is: the mechanism exists, the evidence of benefit does not.

**What would count:** matched-budget comparison of adaptive vs frozen
exploration schedules, with the adaptive arm winning across seeds. The
falsifier is built into the design; the control arm is not yet run.

## E5 — Broad general intelligence ❌ (open)

Out of scope for this codebase's claim. The one-domain world guarantees
nothing about breadth. This line stays empty until multiple domains
exist.

## Summary table

| Level | Status | Key evidence | Killer experiment |
|---|---|---|---|
| E0 | ✅ | kernel contract | — |
| E1 | ✅ | G2 ablation + attribution −19.47→−1.36 | G2 diff ≤ 0.03 |
| E2 | ✅ scoped | held-out model loss ↓>50%, G1 diff 1.20, G5 transfer | G1/G5 fail, loss plateau |
| E3 | open | near-transfer only | conjunction task unbuilt |
| E4 | open | genesis fires, gains unmeasured | matched-budget control |
| E5 | open | single domain | — |

The ladder's purpose is to make demotion as easy as promotion: every ✅
has a named gate that, if it fails on a future audit run, removes the ✅.
