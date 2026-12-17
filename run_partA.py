"""Part A runner (A1, A2): build cost map, benchmark vectorised vs loop.

Produces a stamped artifact with the speed-up result. PEAS / environment
classification / agent-type write-up lives in report/partA_world_model.md (A3-A5).

Run: python run_partA.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from autonomous_delivery_agent.config import load_instance, stamp
from autonomous_delivery_agent.world import (
    build_cost_map_vectorised,
    build_cost_map_loop,
    benchmark_cost_map,
    load_grid,
)
from autonomous_delivery_agent.config.instance import TERRAINS

OUT_DIR = Path("artifacts")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    inst = load_instance()
    grid = load_grid(inst)

    vec = build_cost_map_vectorised(inst.grid, inst.terrain_cost)
    loop = build_cost_map_loop(inst.grid, inst.terrain_cost)
    assert np.array_equal(vec, loop), "vectorised and loop cost maps must match"

    bench = benchmark_cost_map(inst)

    lines = []
    lines.append(stamp())
    lines.append(f"instance_id={inst.instance_id} grid_size={inst.grid_size}")
    lines.append(f"terrain_cost={inst.terrain_cost}")
    lines.append(f"start={inst.start} stops={inst.delivery_stops}")
    lines.append(f"adversary={inst.adversary} slip={inst.slip_probability} "
                 f"depth={inst.adversary_search_depth}")
    lines.append(f"twists={inst.twists} third_twist={inst.third_twist}")
    lines.append("cost-map build (best of 20):")
    lines.append(f"  vectorised = {bench.vectorised_ms:.4f} ms")
    lines.append(f"  loop       = {bench.loop_ms:.4f} ms")
    lines.append(f"  speed-up   = {bench.speedup:.2f}x  (maps equal={bench.equal})")
    text = "\n".join(lines)

    print(text)
    (OUT_DIR / "partA_benchmark.txt").write_text(text, encoding="utf-8")

    # Persist machine-readable result for the report.
    (OUT_DIR / "partA_benchmark.json").write_text(
        json.dumps(
            {
                "stamp": stamp(),
                "instance_id": inst.instance_id,
                "grid_size": inst.grid_size,
                "terrain_cost": inst.terrain_cost,
                "vectorised_ms": bench.vectorised_ms,
                "loop_ms": bench.loop_ms,
                "speedup": bench.speedup,
                "maps_equal": bench.equal,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()