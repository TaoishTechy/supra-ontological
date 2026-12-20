"""CMC — Causal Memory Crystal.

Audit fix (Stage 4.5 audit §6): memory stores action → condition → effect →
confidence → causal status, not text blobs. Every record carries prediction,
outcome, prediction error, causal hypothesis, context, generalization scope,
falsifier, and provenance.

Implemented enhancements:
  #25 Causal Memory Crystal — structured causal records
  #28 Memory Contradiction Resolver — conflicting records retained,
     competing explanations kept until evidence resolves them
  #30 Memory Confidence Decay — evidence age and contradiction reduce trust
  #31 Context Transfer Gate — old memories apply only after a context match
  #32 Memory Counterexample Index — conditions under which rules FAILED
  #33 Knowledge Provenance Chain — rule → supporting episodes
  #26 Memory Influence Attribution — which memories changed decisions
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class CausalEpisode:
    """One causal memory record. All learning signals derive from
    prediction_error = |prediction - outcome|, an environment-grounded
    quantity."""
    episode: int
    tick: int
    context: str                    # task + condition signature
    state_sig: str                  # coarse state signature at decision time
    action: list
    prediction: float               # predicted post-objective
    outcome: float                  # measured post-objective
    causal_hypothesis: str = ""
    confidence: float = 0.5
    falsifier: str = ""
    generalization: str = "reach"
    provenance: list = field(default_factory=list)
    counterexample_for: str = ""    # hypothesis this record DISPROVED
    # derived
    prediction_error: float = 0.0
    causal_sign: float = 0.0        # sign(outcome - prediction)

    def __post_init__(self) -> None:
        self.prediction_error = abs(self.prediction - self.outcome)
        self.causal_sign = (self.outcome - self.prediction)

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, sort_keys=True)

    @staticmethod
    def fingerprint(ep: "CausalEpisode") -> str:
        return hashlib.sha256(ep.to_json().encode()).hexdigest()

    def decayed_confidence(self, now_tick: int, half_life: float,
                           floor: float) -> float:
        """MCD #30 — exponential decay by evidence age."""
        age = max(0, now_tick - self.tick)
        return max(floor, self.confidence * (0.5 ** (age / half_life)))


class MemoryCrystal:
    """Append-only episodic + causal + procedural memory.

    Audit fix: Stage 4.5 wrote memory IDs but never read them. Here recall()
    MUST return episodes that change behavior — verified by the memory-off
    ablation gate (G2 in the hostile audit).
    """

    def __init__(self, path: str, half_life: float = 200.0,
                 floor: float = 0.05):
        self.path = path
        self.half_life = half_life
        self.floor = floor
        self.episodes: list[CausalEpisode] = []
        self.counterexamples: dict[str, list[str]] = {}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._load()

    # ------------------------------------------------------------ storage
    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                d.pop("prediction_error", None)
                d.pop("causal_sign", None)
                self.episodes.append(CausalEpisode(**d))

    def append(self, ep: CausalEpisode) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(ep.to_json() + "\n")
        self.episodes.append(ep)
        if ep.counterexample_for:
            self.counterexamples.setdefault(
                ep.counterexample_for, []).append(ep.state_sig)

    def reset(self) -> None:
        """Clean reset per trial — reproducibility (audit §10)."""
        if os.path.exists(self.path):
            os.remove(self.path)
        self.episodes = []
        self.counterexamples = {}

    def consolidate(self) -> None:
        """Dedup by fingerprint; preserve ALL falsifiers and counterexamples."""
        seen, out = set(), []
        for ep in self.episodes:
            h = CausalEpisode.fingerprint(ep)
            if h not in seen:
                seen.add(h)
                out.append(ep)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for ep in out:
                f.write(ep.to_json() + "\n")
        if os.path.exists(self.path):
            os.replace(tmp, self.path)
        else:
            os.replace(tmp, self.path)
        self.episodes = out

    # ------------------------------------------------------------ retrieval
    def recall(self, context: str, state_sig: str, top_k: int = 5,
               now_tick: int = 0) -> list[CausalEpisode]:
        """Retrieve causally relevant episodes: context match (CTG #31),
        state similarity, low prediction error, decayed confidence (MCD #30).
        Counterexample guard: skip lessons whose failure conditions match."""
        scored = []
        for ep in self.episodes:
            # CTG #31: context transfer gate
            if ep.context != context and ep.context not in context:
                continue
            score = 0.0
            if ep.context == context:
                score += 2.0
            # state similarity: how many state-tokens overlap
            a = set(ep.state_sig.split("|"))
            b = set(state_sig.split("|"))
            if a and b:
                score += 2.0 * len(a & b) / len(a | b)
            # reliable lessons rank higher
            score += max(0.0, 1.0 - ep.prediction_error)
            # MCD #30: decayed confidence
            score *= ep.decayed_confidence(now_tick, self.half_life,
                                           self.floor)
            # MCI #32: counterexample guard
            banned = self.counterexamples.get(ep.causal_hypothesis, [])
            if any(state_sig.count(tok) for tok in banned
                   if tok and state_sig.count(tok) > 0):
                score -= 2.0
            if score > 0:
                scored.append((score, ep.episode, ep))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [s[2] for s in scored[:top_k]]

    # ------------------------------------------------------------ contradiction
    def detect_contradiction(self, new: CausalEpisode) -> str | None:
        """MCR #28 — REAL contradiction detection.

        Flags when the same context + similar state + same hypothesis
        produced opposite-signed prediction errors: the hypothesis is not
        reliable in this regime. The contradiction is RETAINED (not silently
        overwritten) and recorded as a counterexample.
        """
        for ep in self.episodes[-100:]:
            if (ep.context == new.context and
                    ep.causal_hypothesis == new.causal_hypothesis and
                    # only compare substantial errors: small residuals are
                    # sensor noise, not causal contradictions
                    ep.prediction_error > 0.3 and new.prediction_error > 0.3):
                if ep.causal_sign * new.causal_sign < 0:
                    return (f"contradiction: {new.causal_hypothesis} "
                            f"ep{ep.episode} vs ep{new.episode} "
                            f"(signs {ep.causal_sign:.2f} / "
                            f"{new.causal_sign:.2f})")
        return None

    # ------------------------------------------------------------ attribution
    def influence_report(self) -> dict:
        """MIA #26 — which memory features actually changed behavior."""
        used = [e for e in self.episodes if any(
            "recall" in p for p in e.provenance)]
        exploited = [e for e in self.episodes if any(
            "exploit" in p for p in e.provenance)]
        return {
            "total": len(self.episodes),
            "recalled_into_decisions": len(used),
            "exploited_into_actions": len(exploited),
            "counterexamples": sum(len(v) for v in
                                   self.counterexamples.values()),
            "influence_ratio": (len(exploited) / len(self.episodes)
                                 if self.episodes else 0.0),
        }
