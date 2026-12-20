"""The cross-task transfer experiment — the experiment that matters.

From the Stage 4.5 audit (§14): train on several task families, then test
on held-out tasks that combine previously learned elements under altered
conditions. Five arms (baseline, memory_only, critique_only,
memory_critique, full) with identical worlds, seeds, and budgets.

The decisive question: does the INTERACTION of memory + critique + learning
outperform each individual mechanism? If the full arm's gain vanishes under
ablation, the original emergence was an artifact. If it replicates across
seeds, it is a result.

Reports REAL measured numbers: per-arm final objectives, improvement ratios,
transfer deltas, calibration, and the interaction contrast
D - max(B, C) with per-seed means and standard errors.
"""
from __future__ import annotations

import json
import os
import statistics
import sys

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from supra.config import load_config, frozen_hash
from supra.world import World, TASKS
from supra.agent import Agent

ARMS = ("baseline", "memory_only", "critique_only", "memory_critique",
        "full")
TRAIN_TASKS = ("stabilize", "reach", "avoid", "recover")
HELDOUT_TASK = ("track",)      # never trained on
DISTURBED_HELDOUT = ("conserve",)  # trained family, altered objective


def run_training(config, seed: int, arm: str, episodes: int,
                 mem_dir: str) -> Agent:
    """Train one arm across all training task families."""
    agent = Agent(config, seed, arm=arm, mem_dir=mem_dir)
    if agent.memory:
        agent.memory.reset()
    for task in TRAIN_TASKS:
        world = World(config, seed, task=task, disturbance=False)
        for _ in range(episodes):
            agent.step(world)
    return agent


def evaluate(agent: Agent, config, seed: int, task: str,
             episodes: int, disturbance: bool) -> dict:
    world = World(config, seed, task=task, disturbance=disturbance)
    objs, succ = [], []
    for _ in range(episodes):
        rec = agent.step(world)
        objs.append(rec["post_obj"])
        succ.append(rec["succeeded"])
    return {
        "task": task,
        "final_objective": round(statistics.mean(objs[-20:]), 4),
        "first_objective": round(statistics.mean(objs[:20]), 4),
        "success_rate": round(sum(succ[-20:]) / 20.0, 3),
    }


def run_experiment(seeds=(1111, 2222, 3333), episodes=60,
                   eval_episodes=60, out_path="results/transfer.json",
                   mem_dir="/tmp/so_exp") -> dict:
    config = load_config()
    per_seed = []
    for seed in seeds:
        arm_results = {}
        for arm in ARMS:
            agent = run_training(config, seed, arm, episodes, mem_dir)
            # held-out evaluation: track (never trained)
            heldout = evaluate(agent, config, seed + 100, "track",
                               eval_episodes, False)
            # disturbed held-out: conserve (trained family, altered)
            disturbed = evaluate(agent, config, seed + 200, "conserve",
                                 eval_episodes, True)
            # in-distribution check
            in_dist = evaluate(agent, config, seed + 300, "reach",
                               eval_episodes, False)
            arm_results[arm] = {
                "heldout_track": heldout,
                "disturbed_conserve": disturbed,
                "in_dist_reach": in_dist,
                "calibration": {
                    "pearson_r": round(agent.selfmodel.calibration_r(), 3),
                    "brier": round(agent.selfmodel.brier(), 3),
                },
                "influence": (agent.memory.influence_report()
                              if agent.memory else None),
                "flywheel": agent.flywheel.evaluate() if agent.flywheel else None,
            }
        per_seed.append({"seed": seed, "arms": arm_results})

    # ---- aggregate across seeds
    def mean_arm(arm: str, key: str, sub: str) -> float:
        vals = [s["arms"][arm][key][sub] for s in per_seed]
        return statistics.mean(vals)

    def sem_arm(arm: str, key: str, sub: str) -> float:
        vals = [s["arms"][arm][key][sub] for s in per_seed]
        return (statistics.stdev(vals) / len(vals) ** 0.5
                if len(vals) > 1 else 0.0)

    summary = {}
    for arm in ARMS:
        summary[arm] = {
            "heldout_track_objective": round(
                mean_arm(arm, "heldout_track", "final_objective"), 4),
            "disturbed_conserve_objective": round(
                mean_arm(arm, "disturbed_conserve", "final_objective"), 4),
            "in_dist_reach_objective": round(
                mean_arm(arm, "in_dist_reach", "final_objective"), 4),
            "heldout_success_rate": round(
                mean_arm(arm, "heldout_track", "success_rate"), 3),
            "sem": {
                "track": round(sem_arm(arm, "heldout_track",
                                      "final_objective"), 4),
                "conserve": round(sem_arm(arm, "disturbed_conserve",
                                          "final_objective"), 4),
            },
        }
    # the decisive contrast: interaction effect
    D = mean_arm("full", "heldout_track", "final_objective")
    B = mean_arm("memory_only", "heldout_track", "final_objective")
    C = mean_arm("critique_only", "heldout_track", "final_objective")
    A = mean_arm("baseline", "heldout_track", "final_objective")
    MC = mean_arm("memory_critique", "heldout_track", "final_objective")
    interaction = D - min(B, C)
    report = {
        "experiment": "cross_task_transfer",
        "config_hash": frozen_hash(config),
        "design": {
            "training_tasks": list(TRAIN_TASKS),
            "heldout": "track (never trained)",
            "disturbed_heldout": "conserve (altered objective)",
            "arms": list(ARMS),
            "episodes_per_task": episodes,
            "eval_episodes": eval_episodes,
            "seeds": list(seeds),
        },
        "summary": summary,
        "interaction_contrast": {
            "full_minus_best_single": round(interaction, 4),
            "interpretation": ("negative = full arm beats the best single "
                              "mechanism on the held-out task (the "
                              "interaction is real)"),
            "full": round(D, 4), "memory_only": round(B, 4),
            "critique_only": round(C, 4), "baseline": round(A, 4),
            "memory_critique": round(MC, 4),
        },
        "per_seed": per_seed,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    report = run_experiment()
    s = report["summary"]
    print("\n=== Cross-task transfer (lower objective = better) ===")
    for arm in ARMS:
        print(f"  {arm:18s} heldout_track={s[arm]['heldout_track_objective']}"
              f"  disturbed_conserve="
              f"{s[arm]['disturbed_conserve_objective']}"
              f"  in_dist_reach={s[arm]['in_dist_reach_objective']}")
    ic = report["interaction_contrast"]
    print(f"\nInteraction contrast (full - best single): "
          f"{ic['full_minus_best_single']}")
    print("Negative value means the integrated agent beats every "
          "individual mechanism on the held-out task.")


if __name__ == "__main__":
    main()
