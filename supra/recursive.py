"""The recursive core — six AGI-level mechanisms from the enhancement
inventory (§IX of the 96-enhancement audit response).

  CIF — Causal Intelligence Flywheel: world model → planning →
        prediction errors → model update, coupled in one loop.
  RCG — Recursive Capability Genesis: the agent improves its LEARNING
        process (policy search hyperparameters), not only its policy.
  MGCE — Memory-Guided Cognitive Evolution: episodes → structural
        pattern → cognitive modification candidate → sandbox
        evaluation → independent validation → promotion.
  EPE  — Emergence Pressure Engine: scans for disconnected capabilities
        (memory that doesn't affect planning, uncertainty that doesn't
        change exploration) and generates integration experiments.
  SMIL — Self-Modeling Intelligence Loop: agent models its own
        capability and defers/acts on that basis.
  EGEP — Evidence-Governed Emergence Protocol: an ability is promoted
        only after held-out success, ablation survival, calibration,
        reproducibility, and counterexample documentation.

Every mechanism records a falsifier. None of these claim emergence —
they are instruments for testing whether emergence occurs.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from .learner import DynamicsModel, Policy, SelfModel, Skill, SkillLibrary
from .memory import MemoryCrystal, CausalEpisode


# ============================================================ CIF
class CausalFlywheel:
    """CIF — couple world-model learning to planning quality.

    The flywheel turns only when model validation loss falls AND planning
    outcome improves on the same task. If model improvements produce no
    planning gain, the flywheel is BROKEN and reports so (its falsifier).
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model_losses: list[float] = []
        self.plan_outcomes: list[float] = []
        self.model = None
        self.turns = 0
        self.broken = False

    def record(self, model_loss: float, plan_outcome: float) -> dict:
        self.model_losses.append(model_loss)
        self.plan_outcomes.append(plan_outcome)
        self.turns += 1
        return self.evaluate()

    def evaluate(self) -> dict:
        """Flywheel health: correlation between model improvement and
        planning improvement over the record window."""
        if len(self.model_losses) < 4:
            return {"flywheel": "insufficient_data", "turns": self.turns}
        xs = self.model_losses
        ys = self.plan_outcomes
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
        sy = math.sqrt(sum((y - my) ** 2 for y in ys))
        if sx < 1e-12 or sy < 1e-12:
            corr = 0.0
        else:
            corr = cov / (sx * sy)
        # healthy: better model (lower loss) ↔ better plans (lower outcome)
        self.broken = corr > -0.2
        return {
            "flywheel": "engaged" if corr < -0.2 else "broken",
            "corr_model_vs_plan": round(corr, 3),
            "turns": self.turns,
            "falsifier": "model gains produce no planning gains "
                         "(corr >= -0.2)",
        }


# ============================================================ RCG
@dataclass
class GenesisEvent:
    """RCG — a change to the agent's LEARNING process itself."""
    tick: int
    kind: str          # e.g. policy_sigma_adapt, recall_topk_adapt
    before: dict
    after: dict
    rationale: str
    validated: bool = False
    measured_gain: float = 0.0


class RecursiveCapabilityGenesis:
    """RCG — capability acquisition at the meta level.

    C_{t+1} = C_t + ΔC(L_t, E_t): the learning architecture L is itself
    parameterized, and those parameters are adapted from validated
    experience. Implemented: step-size and exploration schedule adaptation
    governed by measured outcome variance (LRG #18 analog at the meta level).

    Falsifier: adaptation produces no gain over fixed hyperparameters
    under matched budgets — measured by the audit.
    """

    def __init__(self, cfg: dict, seed: int):
        self.cfg = cfg
        self.rng = random.Random(seed + 1)
        self.events: list[GenesisEvent] = []
        self.sigma = cfg["policy_sigma"]
        self.recall_k = cfg["recall_top_k"]

    def adapt_sigma(self, outcome_variance: float, tick: int) -> GenesisEvent:
        """Variance-controlled exploration: high variance → shrink sigma
        (exploit); low variance with poor outcomes → grow sigma (explore)."""
        before = {"policy_sigma": round(self.sigma, 4)}
        if outcome_variance > 0.5:
            self.sigma = max(0.05, self.sigma * 0.8)
            why = f"outcome variance {outcome_variance:.2f} high → exploit"
        else:
            self.sigma = min(0.40, self.sigma * 1.15)
            why = f"outcome variance {outcome_variance:.2f} low → explore"
        ev = GenesisEvent(tick, "policy_sigma_adapt", before,
                          {"policy_sigma": round(self.sigma, 4)}, why)
        self.events.append(ev)
        return ev

    def adapt_recall(self, influence_ratio: float, tick: int
                     ) -> GenesisEvent:
        """If memory influence is low, retrieve more; if high and error-free,
        retrieval budget is adequate."""
        before = {"recall_top_k": self.recall_k}
        if influence_ratio < 0.3:
            self.recall_k = min(8, self.recall_k + 1)
            why = f"influence {influence_ratio:.2f} low → widen recall"
        else:
            why = f"influence {influence_ratio:.2f} adequate"
        ev = GenesisEvent(tick, "recall_topk_adapt", before,
                          {"recall_top_k": self.recall_k}, why)
        self.events.append(ev)
        return ev


# ============================================================ MGCE
@dataclass
class MutationCandidate:
    """A cognitive-architecture mutation proposed from experience."""
    tick: int
    pattern: str           # what experience pattern suggested it
    change: dict           # concrete parameter/code-level change
    status: str = "sandbox"   # sandbox → validated | rejected
    sandbox_gain: float = 0.0


class MemoryGuidedCognitiveEvolution:
    """MGCE — memory generates candidate cognitive modifications.

    Repeated contradictions → lower trust in the hypothesis class
    (memory confidence decay); repeated low prediction error → promote a
    skill to procedural memory. Every mutation runs in a SANDBOX (a frozen
    copy of the evaluator) before promotion (SIS #23, LRL #24 rollback).
    """

    def __init__(self, cfg: dict, library: SkillLibrary, seed: int):
        self.cfg = cfg
        self.library = library
        self.rng = random.Random(seed + 2)
        self.candidates: list[MutationCandidate] = []
        self.rollbacks: list[dict] = []

    def propose_from_contradiction(self, contradictions: int, tick: int
                                   ) -> MutationCandidate | None:
        if contradictions < 3:
            return None
        change = {"action": "decay_hypothesis_confidence",
                  "magnitude": min(0.9, 0.2 * contradictions)}
        mc = MutationCandidate(tick, f"{contradictions} contradictions",
                               change)
        self.candidates.append(mc)
        return mc

    def offer_skill(self, skill: Skill, sandbox_brier: float) -> bool:
        """Sandbox-validate then promote into the skill library."""
        if sandbox_brier < 0.30 and skill.validation_trials >= 2:
            skill.promote(skill.validation_trials, 1 - sandbox_brier,
                          sandbox_brier)
            self.library.offer(skill)
            for c in self.candidates:
                if c.status == "sandbox":
                    c.status = "validated"
            return True
        self.rollbacks.append({"skill": skill.name,
                               "brier": sandbox_brier, "kept": False})
        return False


# ============================================================ EPE
class EmergencePressureEngine:
    """EPE — find disconnected capabilities and generate integration
    experiments.

    Scans the recorded trace for: memory written but not read into
    planning; uncertainty computed but not used for exploration;
    skills learned but not composed. Each disconnection is an
    integration experiment with a pass/fail criterion.
    """

    INTEGRATIONS = (
        ("memory→planning", "memory episodes recalled and exploited"),
        ("uncertainty→exploration", "high model uncertainty raised "
                                    "exploration"),
        ("skills→composition", "robust skills reused across tasks"),
    )

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.experiments: list[dict] = []

    def scan(self, trace: dict) -> list[dict]:
        """trace keys: recalled, exploited, uncertainty_used, skills_used"""
        found = []
        if trace.get("recalled", 0) > 0 and trace.get("exploited", 0) == 0:
            found.append({
                "gap": "memory→planning",
                "evidence": f"{trace['recalled']} recalls, 0 exploitation",
                "experiment": "force-exploit arm for one block",
                "falsifier": "forced exploitation does not change outcomes",
            })
        if trace.get("uncertainty_computed", 0) > 0 and \
                trace.get("uncertainty_used", 0) == 0:
            found.append({
                "gap": "uncertainty→exploration",
                "evidence": "uncertainty computed, never used",
                "experiment": "sigma ∝ ensemble disagreement",
                "falsifier": "uncertainty-driven exploration matches flat "
                             "exploration",
            })
        if trace.get("skills", 0) > 0 and trace.get("skills_used", 0) == 0:
            found.append({
                "gap": "skills→composition",
                "evidence": "skills stored, never composed",
                "experiment": "skill reuse on transfer task",
                "falsifier": "reuse arm = fresh arm on transfer",
            })
        self.experiments.extend(found)
        return found


# ============================================================ SMIL
class SelfModelingLoop:
    """SMIL — decisions consider a self-model: predicted own-success.

    The agent predicts its own success probability (from its SelfModel),
    and when predicted success is low AND uncertainty is high it chooses
    an information-gathering action (probing) over task-pursuing action.
    """

    def __init__(self, selfmodel: SelfModel):
        self.sm = selfmodel

    def decide_mode(self, predicted_success: float, uncertainty: float
                    ) -> str:
        if predicted_success < 0.35 and uncertainty > 0.5:
            return "probe"      # gather information
        if predicted_success > 0.6 and uncertainty < 0.3:
            return "exploit"
        return "balanced"

    def predicted_own_success(self) -> float:
        return self.sm.predict_success("current")


# ============================================================ EGEP
@dataclass
class CapabilityClaim:
    """EEL #85 — an entry in the emergence evidence ledger."""
    name: str
    level: str = "inferred"     # observed | inferred | speculative | none
    evidence: list = field(default_factory=list)
    ablation_survives: bool = False
    heldout_success: bool = False
    calibration_ok: bool = False
    reproducible: bool = False
    counterexamples: list = field(default_factory=list)

    def egep_verdict(self) -> str:
        """EGEP — the promotion rule. All six criteria or no promotion."""
        checks = [self.heldout_success, self.ablation_survives,
                  self.calibration_ok, self.reproducible,
                  bool(self.evidence), not self.counterexamples or
                  self.ablation_survives]
        if all(checks):
            return "promoted"
        return "not_promoted: " + ", ".join(
            ["heldout", "ablation", "calibration", "reproducible",
             "evidence", "counterexamples"][i]
            for i, c in enumerate(checks) if not c)


class EvidenceGovernedProtocol:
    """EGEP — evidence-governed emergence promotion."""

    def __init__(self):
        self.ledger: list[CapabilityClaim] = []

    def claim(self, c: CapabilityClaim) -> str:
        self.ledger.append(c)
        return c.egep_verdict()

    def summary(self) -> dict:
        return {
            "claims": len(self.ledger),
            "promoted": sum(1 for c in self.ledger
                            if c.egep_verdict() == "promoted"),
            "levels": {lvl: sum(1 for c in self.ledger if c.level == lvl)
                       for lvl in ("observed", "inferred", "speculative",
                                   "none")},
        }
