"""The recursive emergence experiment — does capability COMPOUND?

Clean design: two learning orders, identical total experience, then an
IDENTICAL final battery of all six tasks for both agents:

  FORWARD  : stabilize → reach → avoid → recover → track → conserve
  REVERSED : conserve → track → recover → avoid → reach → stabilize
  battery  : all six tasks, fresh worlds, evaluation only.

If learning is additive, both orders tie on the battery. If capability
compounds — later tasks benefit from earlier learned structure (world
model, policy, skills, memory) — the order that front-loads foundation
tasks wins on the battery. Also measured:

  - per-task arrival objectives (first-20 mean when a task begins)
  - flywheel health WITHIN each task (model validation loss vs planning
    outcome correlation, reset at task boundaries — the CIF loop)
  - the EGEP ledger and genesis events after the whole curriculum

Falsifier (named): FORWARD ≈ REVERSED on the battery — then capability is
additive, not recursive, and any 'emergence' is task-specific tuning.
"""
from __future__ import annotations

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from supra.config import load_config, frozen_hash
from supra.world import World
from supra.agent import Agent

CURRICULUM = ("stabilize", "reach", "avoid", "recover", "track", "conserve")


def run_curriculum(config, seed: int, order, episodes: int,
                   mem_dir: str) -> tuple[Agent, dict]:
    """Run one curriculum; record per-task arrival/final and flywheel."""
    agent = Agent(config, seed, arm="full", mem_dir=mem_dir)
    if agent.memory:
        agent.memory.reset()
    per_task = {}
    for task in order:
        world = World(config, seed, task=task, disturbance=False)
        agent.flywheel = type(agent.flywheel)(config)  # reset per task: CIF
        objs = []
        for i in range(episodes):
            rec = agent.step(world)
            objs.append(rec["post_obj"])
            if (i + 1) % 25 == 0:
                agent.recursive_tick(world)
        per_task[task] = {
            "arrival_objective": round(statistics.mean(objs[:20]), 4),
            "final_objective": round(statistics.mean(objs[-20:]), 4),
            "within_task_improvement": round(
                statistics.mean(objs[:20]) - statistics.mean(objs[-20:]), 4),
            "flywheel": agent.flywheel.evaluate(),
        }
    return agent, per_task


def run_battery(agent: Agent, config, seed: int, episodes: int = 40
                ) -> dict:
    """Identical final battery: all six tasks, fresh worlds, eval only."""
    battery = {}
    for task in CURRICULUM:
        world = World(config, seed + 500, task=task, disturbance=False)
        objs, succ = [], []
        for _ in range(episodes):
            rec = agent.step(world)
            objs.append(rec["post_obj"])
            succ.append(rec["succeeded"])
        battery[task] = {
            "objective": round(statistics.mean(objs[-20:]), 4),
            "success_rate": round(sum(succ[-20:]) / 20.0, 3),
        }
    return battery


def run_experiment(seeds=(1111, 2222, 3333), episodes=80,
                   out_path="results/emergence.json",
                   mem_dir="/tmp/so_emergence") -> dict:
    config = load_config()
    forward_tasks, reversed_tasks = {}, {}
    forward_battery, reversed_battery = {}, {}
    fw_agents = []
    for seed in seeds:
        agent_f, tasks_f = run_curriculum(
            config, seed, CURRICULUM, episodes, mem_dir + "_fwd")
        agent_r, tasks_r = run_curriculum(
            config, seed, tuple(reversed(CURRICULUM)), episodes,
            mem_dir + "_rev")
        bat_f = run_battery(agent_f, config, seed)
        bat_r = run_battery(agent_r, config, seed)
        # attribution ablation: wipe memory, keep model+policy+skills
        agent_f.memory.reset()
        agent_r.memory.reset()
        wiped_f = run_battery(agent_f, config, seed + 900)
        wiped_r = run_battery(agent_r, config, seed + 900)
        fw_agents.append(agent_f)
        wiped_forward: dict[str, list] = {}
        wiped_reversed: dict[str, list] = {}
        for task in CURRICULUM:
            forward_tasks.setdefault(task, []).append(tasks_f[task])
            reversed_tasks.setdefault(task, []).append(tasks_r[task])
            forward_battery.setdefault(task, []).append(bat_f[task])
            reversed_battery.setdefault(task, []).append(bat_r[task])
            wiped_forward.setdefault(task, []).append(wiped_f[task])
            wiped_reversed.setdefault(task, []).append(wiped_r[task])

    # ---- battery comparison (the clean measure)
    battery = {}
    for task in CURRICULUM:
        f_obj = statistics.mean([v["objective"]
                                 for v in forward_battery[task]])
        r_obj = statistics.mean([v["objective"]
                                 for v in reversed_battery[task]])
        f_sr = statistics.mean([v["success_rate"]
                                 for v in forward_battery[task]])
        r_sr = statistics.mean([v["success_rate"]
                                 for v in reversed_battery[task]])
        wf_obj = statistics.mean([v["objective"]
                                  for v in wiped_forward[task]])
        wr_obj = statistics.mean([v["objective"]
                                  for v in wiped_reversed[task]])
        battery[task] = {
            "forward_objective": round(f_obj, 4),
            "reversed_objective": round(r_obj, 4),
            "compounding_delta": round(r_obj - f_obj, 4),
            "forward_success": round(f_sr, 3),
            "reversed_success": round(r_sr, 3),
            "forward_wiped": round(wf_obj, 4),
            "reversed_wiped": round(wr_obj, 4),
        }
    deltas = [v["compounding_delta"] for v in battery.values()]
    f_total = sum(v["forward_objective"] for v in battery.values())
    r_total = sum(v["reversed_objective"] for v in battery.values())
    wf_total = sum(v["forward_wiped"] for v in battery.values())
    wr_total = sum(v["reversed_wiped"] for v in battery.values())
    kept_gap = r_total - f_total
    wiped_gap = wr_total - wf_total

    # ---- curriculum (arrival) comparison + flywheels
    curriculum = {}
    for task in CURRICULUM:
        curriculum[task] = {
            "forward_arrival": round(statistics.mean(
                [v["arrival_objective"] for v in forward_tasks[task]]), 4),
            "reversed_arrival": round(statistics.mean(
                [v["arrival_objective"] for v in reversed_tasks[task]]), 4),
            "forward_flywheel": [v["flywheel"] for v in
                                  forward_tasks[task]][0],
        }
    fw = fw_agents[0]
    report = {
        "experiment": "recursive_emergence_order",
        "config_hash": frozen_hash(config),
        "design": {
            "curriculum": list(CURRICULUM),
            "forward_order": list(CURRICULUM),
            "reversed_order": list(reversed(CURRICULUM)),
            "final_battery": "identical for both orders (clean measure)",
            "episodes_per_task": episodes,
            "seeds": list(seeds),
            "falsifier": "forward ≈ reversed on the battery → capability "
                         "is additive, not recursive",
        },
        "battery": battery,
        "battery_total": {
            "forward": round(f_total, 4), "reversed": round(r_total, 4),
            "delta": round(r_total - f_total, 4),
            "forward_wins": sum(1 for d in deltas if d > 0),
            "reversed_wins": sum(1 for d in deltas if d < 0),
        },
        "memory_attribution": {
            "gap_with_memory": round(kept_gap, 4),
            "gap_with_memory_wiped": round(wiped_gap, 4),
            "forward_wiped_total": round(wf_total, 4),
            "reversed_wiped_total": round(wr_total, 4),
            "interpretation": ("gap persists with memory → memory-mediated "
                              "compounding; gap collapses when wiped → "
                              "additive learning, path effect was memory "
                              "residue"),
        },
        "curriculum_arrivals": curriculum,
        "aggregate": {
            "egep_ledger": fw.egp.summary(),
            "genesis_events": [
                {"tick": e.tick, "kind": e.kind, "rationale": e.rationale}
                for e in fw.genesis.events[:8]],
            "genesis_total": sum(
                len(a.genesis.events) for a in fw_agents),
            "pressure_experiments": fw.pressure.experiments[:4],
        },
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    report = run_experiment()
    print("\n=== Recursive emergence: order experiment, final battery ===")
    for task, c in report["battery"].items():
        print(f"  {task:10s} fwd={c['forward_objective']:>8} "
              f"rev={c['reversed_objective']:>8} "
              f"delta={c['compounding_delta']:>+8} "
              f"succ fwd/rev {c['forward_success']}/{c['reversed_success']}")
    bt = report["battery_total"]
    print(f"\nBattery total: forward={bt['forward']} reversed={bt['reversed']}"
          f" delta={bt['delta']:+.4f}")
    print(f"Forward wins {bt['forward_wins']}/6, reversed wins "
          f"{bt['reversed_wins']}/6")
    ma = report["memory_attribution"]
    print(f"Memory attribution: gap with memory={ma['gap_with_memory']:+.4f}"
          f" gap wiped={ma['gap_with_memory_wiped']:+.4f}")
    agg = report["aggregate"]
    print(f"EGEP ledger: {agg['egep_ledger']}")
    print(f"Genesis events total across agents: {agg['genesis_total']}")


if __name__ == "__main__":
    main()
