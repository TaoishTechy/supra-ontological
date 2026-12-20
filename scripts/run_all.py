#!/usr/bin/env python3
"""run_all.py — reproduce every result in this repository.

Stdlib only, ~4 minutes. Writes results/audit.json,
results/transfer.json, results/emergence.json.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from supra.audit import run_audit
from experiments.transfer import run_experiment as run_transfer
from experiments.emergence import run_experiment as run_emergence


def main() -> int:
    print("== hostile audit ==")
    audit = run_audit(os.path.join(HERE, "results", "audit.json"))
    print(f"   {audit['passed']}/{audit['total']} gates passed")

    print("== cross-task transfer ==")
    transfer = run_transfer(out_path=os.path.join(
        HERE, "results", "transfer.json"))
    s = transfer["summary"]
    for arm in ("baseline", "memory_only", "critique_only",
                "memory_critique", "full"):
        print(f"   {arm:18s} heldout_track="
              f"{s[arm]['heldout_track_objective']}")
    ic = transfer["interaction_contrast"]
    print(f"   interaction contrast: {ic['full_minus_best_single']}")

    print("== curriculum-order emergence ==")
    em = run_emergence(out_path=os.path.join(
        HERE, "results", "emergence.json"))
    bt = em["battery_total"]
    print(f"   battery total: forward={bt['forward']} "
          f"reversed={bt['reversed']} delta={bt['delta']}")
    ma = em["memory_attribution"]
    print(f"   memory attribution: gap={ma['gap_with_memory']} "
          f"wiped={ma['gap_with_memory_wiped']}")

    print("\nAll results written to results/. Full detail:")
    print("  docs/RESULTS.md")
    return 0 if audit["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
