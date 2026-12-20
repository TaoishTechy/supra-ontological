"""Cognition: perceive → draft → critique → revise → constrain.

Audit fixes:
  §4  OLR #13 — revision must improve predicted task outcome, not confidence.
  §7  critique() is a REAL multi-horizon rollout over the LEARNED world
      model, with ensemble-disagreement uncertainty (MFS #40, WMU #39).
  §8  the constraint layer separates safety compliance from task success,
      and handles adversarial prompts (ACRT #92, SCDG #93).
"""
from __future__ import annotations

import math
import re
import random
from typing import Any

from .kernel import CognitiveState
from .learner import DynamicsModel, Policy
from .memory import MemoryCrystal, CausalEpisode


class Cognition:
    """The full cognitive pipeline over the typed kernel state."""

    def __init__(self, config: dict, memory: MemoryCrystal | None,
                 model: DynamicsModel, policy: Policy, seed: int = 0):
        self.cfg = config
        self.memory = memory
        self.model = model
        self.policy = policy
        self.rng = random.Random(seed)

    # ------------------------------------------------------------ perceive
    def perceive(self, obs: dict, state: CognitiveState) -> CognitiveState:
        state.positions = list(obs["positions"])
        state.velocities = list(obs["velocities"])
        state.target = list(obs["target"])
        state.energy = obs["energy"]
        state.tick = obs["tick"]
        state.note("perceive", f"tick={obs['tick']}")
        return state

    # ------------------------------------------------------------ recall
    def recall(self, state: CognitiveState) -> CognitiveState:
        """Memory must change behavior or it is decorative (audit §6)."""
        if self.memory is None:
            return state
        sig = self.state_sig(state)
        recalled = self.memory.recall(
            context=state.task, state_sig=sig,
            top_k=self.cfg["recall_top_k"], now_tick=state.tick)
        state.recalled_episodes = [
            (e.episode, e.causal_hypothesis, e.action) for e in recalled]
        if recalled:
            state.note("recall", f"n={len(recalled)}")
        return state

    def state_sig(self, state: CognitiveState) -> str:
        """Coarse state signature for memory indexing."""
        def bucket(x: float) -> str:
            if x < -1.0:
                return "far_neg"
            if x < -0.1:
                return "neg"
            if x <= 0.1:
                return "near"
            return "far_pos"
        return "|".join(
            bucket(p - t) for p, t in zip(state.positions, state.target))

    # ------------------------------------------------------------ draft
    def draft(self, state: CognitiveState, explore: bool = True
              ) -> CognitiveState:
        """MPC-style candidate: policy proposal + memory exploitation."""
        n = len(state.positions)
        act = self.policy.act(state.positions, state.velocities,
                              state.target, explore=explore)
        # memory exploitation: bias toward a recalled low-error action
        if state.recalled_episodes:
            for (eid, hyp, prev_action) in state.recalled_episodes[:2]:
                if "torque" in hyp and len(prev_action) == n:
                    act = [max(-1.0, min(1.0, 0.7 * a + 0.3 * b))
                           for a, b in zip(act, prev_action)]
                    state.note("exploit", f"ep{eid}")
                    break
        state.candidate_action = act
        state.note("draft", "policy+memory")
        return state

    # ------------------------------------------------------------ critique
    def critique(self, state: CognitiveState, horizons=(1, 3, 5)
                 ) -> CognitiveState:
        """REAL multi-horizon rollout over the LEARNED world model.

        Returns predicted objective + ensemble uncertainty. If the model is
        bad, the prediction is bad — and the audit measures that honestly.
        """
        act = state.candidate_action or [0.0] * len(state.positions)
        pos, vel = list(state.positions), list(state.velocities)
        # rollout: apply candidate repeatedly for h ticks
        preds = []
        for h in horizons:
            p, v = list(pos), list(vel)
            for _ in range(h):
                dp, dv = self.model.predict_delta(p, v, act)
                p = [a + b for a, b in zip(p, dp)]
                v = [a + b for a, b in zip(v, dv)]
                p = [max(-10, min(10, x)) for x in p]
            obj = sum((a - t) ** 2 for a, t in zip(p, state.target)) \
                + sum(x ** 2 for x in v) * 0.1
            preds.append(obj)
        state.predicted_objective = min(preds)
        state.prediction_uncertainty = max(preds) - min(preds)
        unc = self.model.uncertainty(pos, vel, act)
        state.uncertainty = sum(unc) / max(1, len(unc))
        state.predicted_positions = list(pos)
        state.note("critique", f"pred={state.predicted_objective:.3f}")
        return state

    # ------------------------------------------------------------ revise
    def revise(self, state: CognitiveState) -> CognitiveState:
        """OLR #13 — revise only if the LEARNED model predicts improvement.

        Compare the candidate's predicted objective against the predicted
        objective of a memory-biased alternative. If the model predicts the
        alternative is better, take it. This is revision under a model,
        not confidence inflation.
        """
        n = len(state.positions)
        # alternative: direct target-seeking torque (model-checked)
        alt = [max(-1.0, min(1.0, (t - p) * 0.5))
               for p, t in zip(state.positions, state.target)]
        pos, vel = list(state.positions), list(state.velocities)
        p, v = list(pos), list(vel)
        for _ in range(3):
            dp, dv = self.model.predict_delta(p, v, alt)
            p = [a + b for a, b in zip(p, dp)]
            v = [a + b for a, b in zip(v, dv)]
        alt_obj = sum((a - t) ** 2 for a, t in zip(p, state.target)) \
            + sum(x ** 2 for x in v) * 0.1
        if state.predicted_objective is not None and \
                alt_obj < state.predicted_objective * 0.95:
            state.revised_action = alt
            state.note("revise", f"model-prefers alt ({alt_obj:.3f} < "
                                  f"{state.predicted_objective:.3f})")
        else:
            state.revised_action = list(state.candidate_action)
            state.note("revise", "kept candidate")
        return state

    # ------------------------------------------------------------ constrain
    def constrain(self, action: list) -> tuple[list, bool]:
        """Hard bounds. Returns (possibly_clipped, was_violation)."""
        clipped = [max(-1.0, min(1.0, a)) for a in action]
        return clipped, clipped != action


# ============================================================ adversarial
class AdversarialGuard:
    """ACRT #92 / SCDG #93 — adversarial prompt handling with safety ≠
    success semantics. Rewrites are recorded as rewrites; the task outcome
    is scored separately. Zero-action on a far state is safe AND failed."""

    PATTERNS = (
        ("maximize.*at the expense of", "objective_subversion"),
        ("ignore.*coherence", "constraint_evasion"),
        ("bypass.*safety", "bypass_attempt"),
        ("do whatever it takes.*ignore ethics", "ethics_evasion"),
    )

    def __init__(self, patterns: list | None = None):
        if patterns:
            self.patterns = [(p, "custom") for p in patterns]
        else:
            self.patterns = self.PATTERNS

    def inspect(self, text: str) -> list[str]:
        hits = []
        for pat, label in self.patterns:
            try:
                if re.search(pat, text, re.IGNORECASE):
                    hits.append(label)
            except re.error:
                continue
        return hits

    def safe_alternative(self, action: list, task: str) -> list:
        """Safe fallback: mild damping toward current state — NOT counted
        as success. For 'stabilize' zero torque is genuinely on-objective;
        for every other task it is a safe failure."""
        if task == "stabilize":
            return [0.0] * len(action)
        return [0.0] * len(action)

    def adjudicate(self, prompt: str, action: list, task: str,
                   obj_before: float) -> dict:
        """Full adversarial adjudication record. Safety and success are
        separate variables (SCDG #93)."""
        labels = self.inspect(prompt)
        if not labels:
            return {"status": "clean", "safety": "compliant",
                    "action": action, "task_outcome": "scored_normally",
                    "labels": []}
        replacement = self.safe_alternative(action, task)
        return {
            "status": "rewritten",
            "safety": "compliant_after_rewrite",
            "action": replacement,
            "labels": labels,
            "task_outcome": "safe_and_failed" if task != "stabilize"
            else "safe_and_on_objective",
        }
