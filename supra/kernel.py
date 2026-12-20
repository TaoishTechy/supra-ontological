"""CK-96 — Cognition Kernel: typed, versioned cognitive state.

Audit fix: loosely connected cognition functions are replaced by a typed
state contract. All modules read and write through CognitiveState; invalid
state transitions raise, so inconsistent internal representations cannot
silently propagate (enhancement #01).

TPG (#04) — every belief, plan, and decision carries provenance: which
observations, memories, assumptions, and rules contributed to it.

TIM (#11) — the kernel detects when a revised plan silently changes its
objective or constraints during revision (goal drift), even when the
revision score increases.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


class InvalidStateTransition(ValueError):
    """Raised when a module attempts a structurally illegal state change."""


def semantic_sig(d: dict | None) -> str:
    """Semantic goal signature — used for goal-drift detection (TIM #11)."""
    if not d:
        return ""
    keys = ("task", "goal", "objective", "constraints", "context")
    return json.dumps({k: d.get(k) for k in keys if k in d}, sort_keys=True)


@dataclass
class CognitiveState:
    """Typed cognitive state contract: observations, beliefs, goals,
    candidate actions, predicted consequences, uncertainty, constraints,
    evidence, provenance."""

    version: int = 0
    tick: int = 0
    # observations
    positions: list = field(default_factory=list)
    velocities: list = field(default_factory=list)
    target: list = field(default_factory=list)
    energy: float = 0.0
    # beliefs (world-model predictions)
    predicted_positions: list = field(default_factory=list)
    prediction_uncertainty: float = 0.0
    # goals
    task: str = ""
    goal_signature: str = ""
    # candidates
    candidate_action: list = field(default_factory=list)
    revised_action: list = field(default_factory=list)
    predicted_objective: float | None = None
    uncertainty: float = 0.0
    # constraints
    constraints: dict = field(default_factory=dict)
    # memory
    recalled_episodes: list = field(default_factory=list)
    # provenance (TPG #04)
    provenance: list = field(default_factory=list)
    # evaluation outcome (written by the world, not the agent)
    observed_objective: float | None = None

    def _check(self) -> None:
        if self.version < 0:
            raise InvalidStateTransition("version must be >= 0")
        if self.candidate_action and self.revised_action and \
                len(self.candidate_action) != len(self.revised_action):
            raise InvalidStateTransition(
                "revised action length differs from candidate")

    def advance(self) -> "CognitiveState":
        self.version += 1
        self._check()
        return self

    def note(self, origin: str, what: str) -> None:
        """Append a provenance record."""
        self.provenance.append(f"v{self.version}:{origin}:{what}")

    def goal_drift(self, other: "CognitiveState") -> bool:
        """TIM #11: detect goal drift between draft and revision."""
        return semantic_sig({
            "task": self.task,
            "goal": self.goal_signature,
            "constraints": self.constraints,
        }) != semantic_sig({
            "task": other.task,
            "goal": other.goal_signature,
            "constraints": other.constraints,
        })

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps({
            "tick": self.tick, "task": self.task,
            "goal": self.goal_signature,
            "action": self.revised_action or self.candidate_action,
        }, sort_keys=True).encode()).hexdigest()


@dataclass
class ProvenanceNode:
    """TPG #04 — a node in the thought provenance graph."""
    node_id: str
    kind: str            # observation | memory | assumption | rule | decision
    content: str
    parents: list = field(default_factory=list)
    version: int = 0

    def to_json(self) -> str:
        return json.dumps({
            "node_id": self.node_id, "kind": self.kind,
            "content": self.content, "parents": self.parents,
            "version": self.version}, sort_keys=True)


class ThoughtProvenanceGraph:
    """DAG of why each decision exists. An incorrect action can be traced
    back to its originating faulty assumption (audit requirement §6)."""

    def __init__(self) -> None:
        self.nodes: dict[str, ProvenanceNode] = {}

    def add(self, node: ProvenanceNode) -> None:
        for p in node.parents:
            if p not in self.nodes:
                raise InvalidStateTransition(
                    f"provenance parent {p} missing")
        self.nodes[node.node_id] = node

    def trace(self, node_id: str) -> list[str]:
        """Walk backwards from a decision to its supporting assumptions."""
        path: list[str] = []

        def walk(nid: str) -> None:
            n = self.nodes.get(nid)
            if n is None:
                path.append(f"missing:{nid}")
                return
            path.append(f"{n.kind}:{n.content}")
            for p in n.parents:
                walk(p)

        walk(node_id)
        return path
