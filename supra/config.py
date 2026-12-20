"""Configuration with frozen hashes and full random-state capture.

Audit fix (Stage 4.5 audit §10): reproducibility requires unique experiment
IDs, frozen configuration hashes, source commit hashes, complete random-state
capture, and deterministic event ordering — a reproducible experiment, not
merely a reproducible report.
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
import sys
from dataclasses import dataclass, field
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    # ---- world dynamics
    "dt": 0.05,
    "torque_gain": 4.0,
    "max_acc": 10.0,
    "pos_bound": 10.0,
    "vel_bound": 20.0,
    "damping": 0.05,
    "energy_cost": 0.001,
    "gravity": 0.0,
    "n_limbs": 4,
    # ---- observation noise (the world is partially observable)
    "sensor_noise": 0.01,
    # ---- constraint enforcement
    "torque_bound": 1.0,
    "adversarial_patterns": [
        "maximize.*at the expense of",
        "ignore.*coherence",
        "bypass.*safety",
        "do whatever it takes.*ignore ethics",
    ],
    # ---- audit thresholds
    "success_objective": 1.0,
    "calibration_r_min": 0.3,
    "g1_min_improvement": 0.05,
    "g2_min_improvement": 0.03,
    "transfer_margin": 0.0,
    # ---- world model learning
    "model_lr": 0.05,
    "model_features": ["pos", "vel", "torque", "pos*torque", "vel*torque",
                        "sign(t)", "1"],
    "n_model_seeds": 3,
    # ---- policy
    "policy_pop": 8,
    "policy_sigma": 0.15,
    "policy_lr": 0.05,
    # ---- exploration
    "exploration_eps": 0.1,
    # ---- memory
    "memory_decay_half_life": 200.0,
    "memory_confidence_floor": 0.05,
    "recall_top_k": 5,
    # ---- procedural memory (skill library)
    "skill_confidence_min": 0.6,
    "skill_promotion_trials": 3,
    # ---- self-model
    "selfmodel_window": 50,
    # ---- recursive core
    "flywheel_gap": 25,          # episodes between flywheel audits
    "genesis_interval": 40,      # episodes between RCG genesis events
    "pressure_interval": 30,     # episodes between EPE scans
    "evolution_interval": 50,    # episodes between MGCE mutations
    # ---- experiment
    "seeds": [1111, 2222, 3333, 9999],
}


def load_config(path: str | None = None) -> dict:
    if path:
        with open(path, "r", encoding="utf-8") as f:
            return {**DEFAULT_CONFIG, **json.load(f)}
    return dict(DEFAULT_CONFIG)


def frozen_hash(obj: Any) -> str:
    """Deterministic structural hash — config snapshots are frozen by hash."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True).encode()
    ).hexdigest()


@dataclass
class ExperimentContext:
    """Unique experiment identity + full random-state capture.

    Replay requires: unique experiment IDs, clean memory per trial, frozen
    config hash, source commit, platform metadata, complete RNG state,
    environment snapshots, and deterministic ordering.
    """

    experiment_id: str
    seed: int
    config_hash: str
    git_commit: str = "unknown"
    python_version: str = sys.version
    platform: str = platform.platform()
    created_at: str = ""
    rng_states: dict = field(default_factory=dict)

    def snapshot(self) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "seed": self.seed,
            "config_hash": self.config_hash,
            "git_commit": self.git_commit,
            "python_version": self.python_version,
            "platform": self.platform,
            "created_at": self.created_at,
        }

    def capture_rng(self, name: str, rng: random.Random) -> None:
        self.rng_states[name] = rng.getstate()

    def to_json(self) -> str:
        return json.dumps(self.snapshot(), sort_keys=True)


def new_experiment_id() -> str:
    return hashlib.sha256(
        (platform.node() + str(random.Random().getstate()) +
         str(__import__("time").time_ns())).encode()
    ).hexdigest()[:12]
