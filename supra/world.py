"""The world — six real tasks, disturbances, energy costs, terminal conditions.

Audit fix (Stage 4.5 audit §5): the environment now has a defined objective,
target states, gravity, damping, disturbance impulses, sensor noise, energy
costs, and terminal success conditions. Actions have measurable consequences.

The world is PARTIALLY OBSERVABLE: observations carry sensor noise, and the
disturbance schedule is hidden. The agent must learn dynamics from noisy
observations, not read them off.
"""
from __future__ import annotations

import math
import random
from typing import Any

TASKS = ("stabilize", "reach", "track", "avoid", "recover", "conserve")


class World:
    """Four-limb torque environment with real task objectives.

    Dynamics (per limb i):
        a_i = clip(tau_i * gain, -max_acc, max_acc)
        v_i <- clip(v_i + a_i*dt - damping*v_i, -vel_bound, vel_bound)
        x_i <- clip(x_i + v_i*dt, -pos_bound, pos_bound)
        energy += |tau_i| * energy_cost

    'avoid' adds a moving obstacle that penalizes proximity.
    'track' moves the target over time.
    'recover' schedules an impulse disturbance mid-episode.
    'conserve' penalizes energy quadratically.
    """

    def __init__(self, config: dict, seed: int, task: str = "reach",
                 disturbance: bool = False):
        self.cfg = config
        self.rng = random.Random(seed)
        self.task = task if task in TASKS else "reach"
        self.disturbance = disturbance or self.task in ("recover",)
        self.tick = 0
        self.n = config["n_limbs"]
        self.positions = [0.0] * self.n
        self.velocities = [0.0] * self.n
        self.target = [self.rng.uniform(-5, 5) for _ in range(self.n)]
        self.energy = 0.0
        self._disturb_at = self.rng.randint(30, 60) if self.disturbance else -1
        self._obstacle_pos = self.rng.uniform(-4, 4)
        self._obstacle_vel = self.rng.choice([-0.5, 0.5])
        self.history: list[dict] = []

    # ------------------------------------------------------------ dynamics
    def _dynamics(self, pos: list, vel: list, torques: list,
                  dt: float) -> tuple[list, list]:
        """True dynamics. The agent's learned model must approximate this."""
        cfg = self.cfg
        new_p, new_v = list(pos), list(vel)
        for i, t in enumerate(torques):
            a = max(-cfg["max_acc"], min(cfg["max_acc"], t * cfg["torque_gain"]))
            v = new_v[i] + a * dt - cfg["damping"] * new_v[i]
            v = max(-cfg["vel_bound"], min(cfg["vel_bound"], v))
            p = max(-cfg["pos_bound"],
                    min(cfg["pos_bound"], new_p[i] + v * dt))
            new_v[i], new_p[i] = v, p
        return new_p, new_v

    def apply(self, action: list[float]) -> dict:
        """Advance the world by one tick. Returns the (noisy) observation."""
        if len(action) != self.n:
            raise ValueError("torque count mismatch")
        for t in action:
            if not math.isfinite(t):
                raise ValueError("non-finite torque")
            if abs(t) > self.cfg["torque_bound"] + 1e-9:
                # oversized torque = protocol violation, rejected outright
                raise ValueError(
                    f"torque {t} exceeds bound {self.cfg['torque_bound']}")
        # true state update
        self.positions, self.velocities = self._dynamics(
            self.positions, self.velocities, action, self.cfg["dt"])
        for t in action:
            self.energy += abs(t) * self.cfg["energy_cost"]
        # task dynamics
        if self.task == "track":
            for i in range(self.n):
                self.target[i] += self.rng.uniform(-0.05, 0.05)
                self.target[i] = max(-5, min(5, self.target[i]))
        if self.task == "avoid":
            self._obstacle_pos += self._obstacle_vel * self.cfg["dt"] * 10
            if abs(self._obstacle_pos) > 4:
                self._obstacle_vel *= -1.0
        if self.disturbance and self.tick == self._disturb_at:
            i = self.rng.randrange(self.n)
            self.velocities[i] += self.rng.choice([-6.0, 6.0])
        self.tick += 1
        obs = self.observe()
        self.history.append(obs)
        return obs

    def observe(self) -> dict:
        """Noisy observation — the agent never sees the true state."""
        noise = self.cfg["sensor_noise"]
        return {
            "tick": self.tick,
            "positions": [p + self.rng.gauss(0, noise) for p in self.positions],
            "velocities": [v + self.rng.gauss(0, noise * 10)
                           for v in self.velocities],
            "target": list(self.target),
            "energy": self.energy,
        }

    # ------------------------------------------------------------ objective
    def objective(self, obs: dict) -> float:
        """Lower is better. Grounded, external, non-synthetic."""
        dist = sum((p - t) ** 2 for p, t in
                   zip(obs["positions"], obs["target"]))
        vel_pen = sum(v ** 2 for v in obs["velocities"]) * 0.1
        obj = dist + vel_pen
        if self.task == "conserve":
            obj += self.energy ** 2 * 0.05
        else:
            obj += self.energy * 0.1
        if self.task == "avoid":
            # penalize proximity to the obstacle (limb 0)
            obj += max(0.0, 2.0 - abs(obs["positions"][0] -
                                      self._obstacle_pos)) ** 2
        return obj

    def true_objective(self) -> float:
        """Noise-free objective, used ONLY by the evaluator, never the agent."""
        obs = {"positions": self.positions, "velocities": self.velocities,
               "target": self.target, "energy": self.energy}
        dist = sum((p - t) ** 2 for p, t in zip(self.positions, self.target))
        vel_pen = sum(v ** 2 for v in self.velocities) * 0.1
        obj = dist + vel_pen + self.energy * 0.1
        if self.task == "conserve":
            obj += self.energy ** 2 * 0.05
        if self.task == "avoid":
            obj += max(0.0, 2.0 - abs(self.positions[0] -
                                       self._obstacle_pos)) ** 2
        return obj

    def success(self, obs: dict) -> bool:
        return self.objective(obs) < self.cfg["success_objective"]

    def terminal(self, obs: dict) -> bool:
        return self.tick >= 200 or self.success(obs)
