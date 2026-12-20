# ROADMAP — dependency-ordered, exit-criterion-gated

Following the audit's integration sequence (§X): build the intelligence,
not the illusion. Each phase has a named exit criterion measured by a
gate or experiment that already exists in this repo. A phase is not
exited by version-number; it is exited by measurement.

## v0.5 — Experimental integrity + foundations ✅ SHIPPED

- Outcome-grounded metrics everywhere; the synthetic score bug is now a
  detectable offense (G10).
- Ten hostile gates with named falsifiers: 10/10 PASS.
- Real memory influence with ablation: 0.99 influence ratio, G2/G5 pass.
- Learned world model (SGD, held-out validated), ES policy, calibrated
  self-model (r = 0.902).
- Cross-task transfer: full arm beats best single mechanism by −4.40 on
  held-out task.
- Curriculum-order experiment: path dependence measured (−19.47), memory
  attribution confirmed (−1.36 wiped).

**Exit criterion met:** measurements reflect real task performance and
are independently reproducible (G8 replay, per-seed reports).

## v0.6 — Learning quality

- Replace linear-feature ensemble with a small nonlinear world model
  (multilayer regression, still stdlib, still SGD); compare against the
  linear baseline under matched episodes.
- Multi-step rollout planning (current: 1–5 step rollouts over one-step
  model deltas).
- Self-model per-task calibration (currently one global estimate).

**Exit criterion:** nonlinear model's held-out loss < 50% of linear
baseline's on the same transitions, AND G4 still passes; otherwise the
linear model stays.

## v0.7 — Causal cognition

- Intervention vs. observation distinction: log both passive and
  intervention transitions; test whether the model trained on mixed data
  still predicts held-out interventions.
- Counterfactual world fork: clone state, evaluate alternative actions
  without live-environment effects (audit §IV, CWF #41).
- Model-revision trigger: restructure when prediction errors show
  persistent patterns (MRT-2 #48).

**Exit criterion:** intervention-trained model predicts held-out
interventions better than an observation-only model (falsifier: no
difference → the "causal" label is decoration).

## v0.8 — Compositional transfer (E3 attempt)

- Skill library with verified sub-skills (stabilize-skill, reach-skill).
- A composer that chains skills on a conjunction task never trained.
- Sealed test: conjunction task held out from all training.

**Exit criterion:** composed-skill arm beats single-skill arms on the
held-out conjunction (falsifier: composition adds nothing over the best
single skill).

## v0.9 — Autonomous development (E4 attempt)

- Capability gap compiler: failures → learning targets.
- Matched-budget control for RCG genesis: adaptive vs frozen exploration
  schedules, multi-seed, with confidence intervals.
- Curriculum synthesizer: agent-generated task sequences vs fixed
  curriculum.

**Exit criterion:** adaptive arm wins across seeds with CI excluding
zero (falsifier: fixed hyperparameters match adaptive — genesis is
noise).

## v1.0 — Emergence research proper

- The sealed cross-task cognitive development challenge (audit §XI):
  six arms, held-out conjunction tasks, retention-after-delay, recovery
  metrics.
- EGEP promotion: the first capability promoted by the full protocol
  (held-out success + ablation survival + calibration + reproducibility
  + documented failure boundaries).

**Exit criterion:** a capability promoted through EGEP, reproducible
from clean state, that was not individually scripted. That — not the
version number — is the milestone.

## Standing rules (all phases)

1. Every new metric ships with its falsifier and its gate.
2. Nothing is promoted that fails its own ablation.
3. Negative results are recorded in results/ and referenced in docs.
4. The ladder document is updated on every audit run: demotion is as easy
   as promotion.
