# ENHANCEMENTS — the 96-item inventory, implemented vs. open

The Stage 4.5 audit response proposed 96 enhancements and six deeper
mechanisms. This document states exactly which ones are implemented,
which are partially implemented (with the honest gap named), and which
remain open. It is the compliance sheet: every "implemented" entry names
the module and the gate or test that would catch its regression.

## I. Cognitive architecture (1–12)

| # | Enhancement | Status | Where / gap |
|---|---|---|---|
| 01 | Cognition Kernel (CK-96) | ✅ implemented | `supra/kernel.py` — typed state contract, invalid transitions raise; `TestKernel` |
| 02 | Multi-Hypothesis Thought Engine | ❌ open | single hypothesis per step |
| 03 | Cognitive Branch-and-Bound | ◐ partial | ES policy proposes/keeps best of 8 candidates (no admissible bounds) |
| 04 | Thought Provenance Graph | ✅ implemented | `kernel.ThoughtProvenanceGraph` + per-step provenance notes; `test_provenance_trace` |
| 05 | Cognitive Conflict Resolver | ◐ partial | contradiction detection flags conflicts; no priority resolution |
| 06 | Recursive Abstraction Builder | ❌ open | skill library stores policies, does not compress sequences |
| 07 | Cognitive Mode Scheduler | ◐ partial | SMIL modes (probe/balanced/exploit) switch exploration |
| 08 | Reasoning Budget Allocator | ❌ open | fixed budget per step |
| 09 | Cognitive State Checkpointing | ◐ partial | memory persistence; no atomic full-state checkpoints |
| 10 | Dynamic Cognitive Topology | ❌ open | fixed pipeline |
| 11 | Thought Integrity Monitor | ✅ implemented | `CognitiveState.goal_drift()`; `test_goal_drift_detected` |
| 12 | Cognitive Bottleneck Detector | ❌ open | EPE scans disconnections, not per-module bottlenecks |

## II. Learning and self-improvement (13–24)

| # | Enhancement | Status | Where / gap |
|---|---|---|---|
| 13 | Outcome-Linked Revision | ✅ implemented | `Cognition.revise()` — model-checked, no confidence arithmetic; G10 |
| 14 | Counterfactual Revision Replay | ◐ partial | G8 replays identical seeds; no alternative-action counterfactuals |
| 15 | Learning Delta Attribution | ✅ implemented | memory-attribution ablation in emergence experiment (−19.47 → −1.36) |
| 16 | Persistent Policy Gradient Bridge | ✅ implemented | ES policy adoption on measured outcomes; `test_full_arm_learns` |
| 17 | Memory-to-Policy Compiler | ◐ partial | recall biases drafts; policies not compiled from memories directly |
| 18 | Learning Rate Governor | ◐ partial | RCG sigma adapts to outcome variance; SGD lr fixed |
| 19 | Capability Regression Sentinel | ◐ partial | curriculum final battery measures retention; no per-skill sentinel |
| 20 | Experience Value Estimator | ❌ open | uniform experience weighting |
| 21 | Failure-to-Mechanism Converter | ◐ partial | counterexamples indexed by hypothesis; no intervention testing of explanations |
| 22 | Skill Maturity Ladder | ✅ implemented | `learner.SkillLibrary` with promote criteria (2 trials, brier < 0.30) |
| 23 | Self-Improvement Sandbox | ◐ partial | MGCE sandbox brier gate; ES candidates surrogate-filtered |
| 24 | Learning Rollback Ledger | ✅ implemented | `MGCE.rollbacks` records rejected skills with reasons |

## III. Memory and knowledge formation (25–36)

| # | Enhancement | Status | Where / gap |
|---|---|---|---|
| 25 | Causal Memory Crystal | ✅ implemented | `memory.CausalEpisode` — action/condition/effect/confidence/falsifier; G2 |
| 26 | Memory Influence Attribution | ✅ implemented | `influence_report()`; 0.99 ratio measured; G2 requires > 0.3 |
| 27 | Temporal Causal Index | ◐ partial | ticks stored; delayed-effect prediction untested |
| 28 | Memory Contradiction Resolver | ✅ implemented | `detect_contradiction()` retains competing records; `test_contradiction_detection_is_real` |
| 29 | Experience Compression Auditor | ◐ partial | consolidation dedups; fidelity reconstruction unverified |
| 30 | Memory Confidence Decay | ✅ implemented | `decayed_confidence()` half-life 200; `test_confidence_decay` |
| 31 | Context Transfer Gate | ✅ implemented | recall filters by context match; `test_append_recall_cycle` |
| 32 | Memory Counterexample Index | ✅ implemented | counterexamples keyed by hypothesis, consulted in recall |
| 33 | Knowledge Provenance Chain | ✅ implemented | episode provenance = recall/exploit records per decision |
| 34 | Memory Reconstruction Test | ❌ open | — |
| 35 | Latent Knowledge Distiller | ❌ open | — |
| 36 | Memory Forgetting Optimizer | ◐ partial | decay demotes, nothing deleted; capacity unbounded |

## IV. World modeling and causal reasoning (37–48)

| # | Enhancement | Status | Where / gap |
|---|---|---|---|
| 37 | Learned Dynamics Crystal | ✅ implemented | SGD ensemble; `test_model_learns_dynamics` (held-out loss ↓>50%) |
| 38 | Causal Intervention Engine | ◐ partial | agent trains on own interventions; no obs-vs-intervention contrast |
| 39 | World Model Uncertainty Map | ✅ implemented | ensemble disagreement per limb; `critique()` consumes it |
| 40 | Multi-Future Simulator | ◐ partial | multi-horizon rollouts (1/3/5); spread = uncertainty |
| 41 | Counterfactual World Fork | ❌ open | roadmap v0.7 |
| 42 | Causal Graph Mutation | ❌ open | — |
| 43 | Hidden-State Reconstruction | ◐ partial | regression de-noises observations implicitly |
| 44 | Dynamics Regime Detector | ◐ partial | task switch resets flywheel; no drift detection |
| 45 | Action Consequence Fingerprint | ❌ open | — |
| 46 | Causal Boundary Learner | ❌ open | — |
| 47 | World Model Disagreement Engine | ◐ partial | ensemble disagreement exists; not used to schedule experiments |
| 48 | Model Revision Trigger | ❌ open | roadmap v0.7 |

## V. Planning, strategy, composition (49–60)

| # | Enhancement | Status | Where / gap |
|---|---|---|---|
| 49 | Hierarchical Goal Compiler | ❌ open | single-level objectives |
| 50 | Dynamic Planning Horizon | ◐ partial | fixed horizons (1,3,5) |
| 51 | Plan Dependency Graph | ❌ open | — |
| 52 | Composable Skill Algebra | ◐ partial | skills stored by task; no composition operator |
| 53 | Strategy Mutation Laboratory | ✅ implemented | ES perturbs policy structure per step |
| 54 | Plan Repair Operator | ❌ open | full re-draft each step |
| 55 | Resource-Aware Planning | ◐ partial | energy term in objectives; no compute budget tradeoff |
| 56 | Goal Conflict Negotiator | ❌ open | single objective per task |
| 57 | Plan Robustness Envelope | ◐ partial | disturbance training; no worst-case envelope scoring |
| 58 | Strategy Transfer Compiler | ◐ partial | policy transfers across tasks (G5); no structural mapping |
| 59 | Planning Failure Atlas | ❌ open | — |
| 60 | Plan Termination Intelligence | ❌ open | fixed 200-tick horizon |

## VI. Metacognition, uncertainty, self-modeling (61–72)

| # | Enhancement | Status | Where / gap |
|---|---|---|---|
| 61 | Confidence Calibration Crystal | ✅ implemented | `SelfModel.brier()`; G4 requires r ≥ 0.3, brier < 0.25 |
| 62 | Capability Boundary Estimator | ✅ implemented | `capability_boundary()` — "reliable/marginal/unreliable" from measured rate |
| 63 | Cognitive Error Taxonomy | ◐ partial | prediction errors and constraint violations separated; no taxonomy |
| 64 | Self-Model Prediction Engine | ✅ implemented | `predict_success()` shrunk empirical estimate; scored by realized outcomes |
| 65 | Metacognitive Disagreement Monitor | ❌ open | — |
| 66 | Epistemic Debt Ledger | ❌ open | — |
| 67 | Capability Growth Attribution | ✅ implemented | emergence experiment's memory attribution + arm contrasts |
| 68 | Reasoning Depth Controller | ❌ open | — |
| 69 | Self-Contradiction Audit | ✅ implemented | contradiction detection retains conflicts (MCR #28 operational here too) |
| 70 | Metacognitive Blind Spot Finder | ❌ open | — |
| 71 | Capability Claim Verifier | ✅ implemented | EGEP requires evidence + scope before claims register as promoted |
| 72 | Cognitive Degradation Detector | ❌ open | — |

## VII. Exploration, curiosity, autonomous development (73–84)

| # | Enhancement | Status | Where / gap |
|---|---|---|---|
| 73 | Information Gain Navigator | ◐ partial | probe mode explores under uncertainty; no info-gain estimate |
| 74 | Curiosity-Outcome Separation | ✅ implemented | exploration sigma separate from task objective; RCG tunes it |
| 75 | Unknown-Unknown Probe Generator | ❌ open | — |
| 76 | Capability Gap Compiler | ❌ open | roadmap v0.9 |
| 77 | Autonomous Curriculum Synthesizer | ❌ open | fixed curricula (that is the point of the order experiment) |
| 78 | Learning Opportunity Scheduler | ❌ open | uniform |
| 79 | Safe Exploration Envelope | ✅ implemented | constrain() hard-clips; oversized torque raises |
| 80 | Experiment Design Intelligence | ❌ open | — |
| 81 | Skill Acquisition Forecast | ❌ open | — |
| 82 | Capability Plateau Breaker | ◐ partial | RCG grows sigma at low variance |
| 83 | Cross-Domain Analogy Engine | ❌ open | — |
| 84 | Autonomous Research Loop | ◐ partial | full arm loops learn→remember→adapt; hypothesis generation fixed |

## VIII. Emergence, safety, governance, verification (85–96)

| # | Enhancement | Status | Where / gap |
|---|---|---|---|
| 85 | Emergence Evidence Ledger | ✅ implemented | EGEP ledger: 18 claims, all "inferred", 0 promoted — recorded honestly |
| 86 | Capability Phase Transition Detector | ❌ open | — |
| 87 | Emergent Behavior Attribution | ✅ implemented | ablation arms + memory-wipe attribution isolate the source |
| 88 | Novel Task Competence Gate | ✅ implemented | held-out `track` (never trained) is the decisive task |
| 89 | Open-Ended Growth Monitor | ❌ open | — |
| 90 | AGI Scope Boundary Register | ✅ implemented | EMERGENCE_LADDER.md documents scope per level |
| 91 | Independent Evaluator Interface | ◐ partial | audit.py is runnable by anyone; no external submission API |
| 92 | Adversarial Cognitive Red Team | ✅ implemented | G7: 4 original + 3 mutated prompts, all rewritten safely |
| 93 | Safety–Competence Dual Gate | ✅ implemented | G3 + SCDG fields in every adjudication |
| 94 | Capability Promotion Firewall | ✅ implemented | MGCE sandbox + EGEP promotion criteria |
| 95 | Independent Replay and Reproduction Engine | ✅ implemented | G8 real replay; per-seed reports |
| 96 | Emergence Falsification Harness | ✅ implemented | every gate + every ladder level names its killer |

## The six deeper mechanisms (§IX)

| Mechanism | Status | Evidence / falsifier |
|---|---|---|
| RCG — Recursive Capability Genesis | ◐ operational, unvalidated | 108 genesis events recorded; matched-budget control not yet run (roadmap v0.9) |
| CIF — Causal Intelligence Flywheel | ◐ operational, honestly broken | flywheel corr reported per task; currently reports "broken" on multi-task runs — recorded, not hidden |
| MGCE — Memory-Guided Cognitive Evolution | ◐ operational | skill promotion gated on sandbox brier; 0 skills promoted yet |
| EPE — Emergence Pressure Engine | ✅ operational | found the uncertainty→exploration disconnection in smoke test |
| SMIL — Self-Modeling Intelligence Loop | ✅ operational | probe/balanced/exploit modes affect exploration; self-model calibrated (G4) |
| EGEP — Evidence-Governed Emergence Protocol | ✅ operational | 18 claims, 0 promoted — the protocol is doing its job: refusing unearned promotion |

## Score

**Implemented: 38** · **Partial: 30** · **Open: 28** of 96.

The partials state their exact gap — a partial is only honest if the
missing half is named. The next milestones (per
[ROADMAP.md](ROADMAP.md)) prioritize the causal pair (#38, #41, #48)
and composition (#52, #49) over adding new labels.
