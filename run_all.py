"""One-command reproduction of every table and figure (E2, G8).

Run: python run_all.py
Executes Part A, B, C (core + full), D, E and writes all stamped artifacts
into ``artifacts/`` and report sections into ``report/``.
"""
from __future__ import annotations

import sys

sys.setrecursionlimit(200000)

import run_partA
import run_partB
import run_partC
import run_partC_full
import run_partD
import run_partE
import make_figures
import make_report

from autonomous_delivery_agent.config import stamp

STAGES = [
    ("Part A", run_partA.main),
    ("Part B", run_partB.main),
    ("Part C (core)", run_partC.main),
    ("Part C (full)", run_partC_full.main),
    ("Part D", run_partD.main),
    ("Part E", run_partE.main),
    ("Figures", make_figures.main),
    ("Report", make_report.main),
]


def main() -> None:
    print(stamp())
    print("Reproducing all tables and figures...\n")
    for name, fn in STAGES:
        print(f"=== {name} ===")
        fn()
        print()
    print(stamp())
    print("Done. Artifacts in artifacts/, report sections in report/.")


if __name__ == "__main__":
    main()