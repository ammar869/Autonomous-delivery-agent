"""Streamlit UI (E1): Interactive dashboard for Autonomous Delivery Agent.

Run: streamlit run autonomous_delivery_agent/ui/app.py
Every screen shows the group stamp (G1).
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from autonomous_delivery_agent.config import load_instance, stamp
from autonomous_delivery_agent.planning.astar import astar
from autonomous_delivery_agent.planning.bfs import bfs
from autonomous_delivery_agent.planning.delivery_problem import DeliveryProblem
from autonomous_delivery_agent.planning.greedy import greedy_best_first
from autonomous_delivery_agent.planning.heuristics import HeuristicContext, make_heuristic
from autonomous_delivery_agent.planning.ucs import ucs
from autonomous_delivery_agent.rival import build_reduced_game
from autonomous_delivery_agent.world import twists

ALGOS = {"A*": astar, "UCS": ucs, "BFS": bfs, "Greedy": greedy_best_first}
HEURISTICS = ["mst", "manhattan_scaled", "farthest", "zero"]
TERRAIN_NAMES = {-1: "Blocked", 0: "Road", 1: "Grass", 2: "Mud", 3: "Ford"}

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ROOT_DIR / "report" / "figures"


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(128, 128, 128, 0.2);
            border-radius: 10px;
            padding: 12px 16px;
        }
        .stamp-banner {
            background: linear-gradient(90deg, rgba(59,130,246,0.15), rgba(16,185,129,0.15));
            border-left: 4px solid #3b82f6;
            padding: 8px 14px;
            border-radius: 6px;
            font-size: 0.9rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _run_planner(algo_name: str, heuristic_name: str, slip: float, max_nodes: int):
    inst = load_instance()
    work = dataclasses.replace(inst, slip_probability=slip)
    h = make_heuristic(heuristic_name, HeuristicContext(work))
    t0 = time.perf_counter()
    res = ALGOS[algo_name](DeliveryProblem(work, heuristic=h), max_nodes=max_nodes)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res, elapsed_ms


def _render_grid(work, game, res, step_idx: int | None, layers: dict[str, bool]):
    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=120)
    grid = work.grid.astype(float)
    masked = np.ma.masked_where(grid < 0, grid)
    cmap = plt.cm.terrain.copy()
    cmap.set_bad(color="#1e293b")  # dark slate for blocked cells
    ax.imshow(masked, cmap=cmap, origin="upper", vmin=0, vmax=3)

    if layers["wind"]:
        wind_cells = [
            (r, c)
            for r in range(work.grid_size)
            for c in range(work.grid_size)
            if twists.is_windy(work, r, c)
        ]
        if wind_cells:
            ax.scatter(
                [c for _, c in wind_cells],
                [r for r, _ in wind_cells],
                c="#38bdf8",
                marker=".",
                s=28,
                alpha=0.75,
                label="Wind zone",
            )

    if layers["tunnels"]:
        tmap = twists.teleport_map(work)
        for a, b in tmap.items():
            ax.annotate(
                "",
                xy=(b[1], b[0]),
                xytext=(a[1], a[0]),
                arrowprops=dict(arrowstyle="->", color="#22d3ee", lw=1.6, alpha=0.85),
            )

    stops = work.delivery_stops
    ax.scatter(
        [s[1] for s in stops],
        [s[0] for s in stops],
        c="#ef4444",
        marker="*",
        s=220,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
        label="Delivery stops",
    )
    ax.scatter(
        work.start[1],
        work.start[0],
        c="#3b82f6",
        marker="s",
        s=120,
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
        label="Depot (start)",
    )

    if layers["rival"]:
        ax.scatter(
            game.rival_start[1],
            game.rival_start[0],
            c="#d946ef",
            marker="X",
            s=170,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label=f"Rival ({work.adversary})",
        )
        ax.scatter(
            game.target[1],
            game.target[0],
            c="#10b981",
            marker="P",
            s=150,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label="Rival target",
        )

    if res.states:
        ys = [s.pos[0] for s in res.states]
        xs = [s.pos[1] for s in res.states]
        ax.plot(xs, ys, c="#facc15", linewidth=2.2, alpha=0.85, zorder=3, label="Planned route")
        if step_idx is not None and 0 <= step_idx < len(res.states):
            cur = res.states[step_idx].pos
            ax.plot(xs[: step_idx + 1], ys[: step_idx + 1], c="#f97316", linewidth=3.0, zorder=4)
            ax.scatter(
                cur[1],
                cur[0],
                c="#f97316",
                marker="o",
                s=160,
                edgecolors="white",
                linewidths=1.2,
                zorder=6,
                label="Agent (step)",
            )

    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.88)
    ax.set_xticks(range(0, work.grid_size, 5))
    ax.set_yticks(range(0, work.grid_size, 5))
    if layers["gridlines"]:
        ax.grid(color="white", linestyle=":", linewidth=0.4, alpha=0.35)
    ax.set_title(f"Instance {work.instance_id} ({work.grid_size}×{work.grid_size})", fontsize=11)
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="Autonomous Delivery Agent", page_icon="🚚", layout="wide")
    _inject_css()

    inst = load_instance()
    st.title("Autonomous Delivery Agent under Uncertainty & Competition")
    st.markdown(f'<div class="stamp-banner"><strong>Group:</strong> {stamp()}</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.header("Planner Controls")
        algo = st.selectbox("Algorithm", list(ALGOS), index=0)
        heuristic_name = st.selectbox("Heuristic", HEURISTICS, index=0)
        slip = st.slider("Slip probability", 0.0, 0.5, float(inst.slip_probability), 0.01)
        max_nodes = st.slider("Max nodes", 5000, 100000, 60000, 5000)

        st.divider()
        st.header("Map Layers")
        layers = {
            "wind": st.checkbox("Wind zones (wind_drift)", value=True),
            "tunnels": st.checkbox("Teleport tunnels", value=True),
            "rival": st.checkbox("Rival & target", value=True),
            "gridlines": st.checkbox("Grid lines", value=True),
        }

        st.divider()
        st.caption(f"**Instance:** `{inst.instance_id}` ({inst.grid_size}×{inst.grid_size})")
        st.caption(f"**Adversary:** `{inst.adversary}` (depth {inst.adversary_search_depth})")
        st.caption(f"**Twists:** {', '.join(inst.twists)}")
        if st.button("Rerun with live parameters", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    work = dataclasses.replace(inst, slip_probability=slip)
    game = build_reduced_game(work)
    res, elapsed_ms = _run_planner(algo, heuristic_name, slip, max_nodes)

    tab_map, tab_cmp, tab_rival, tab_reports = st.tabs(
        ["🗺️ Route & Map", "📊 Algorithm Comparison", "⚔️ Rival & Game", "📁 OEL Artifacts & Figures"]
    )

    with tab_map:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Algorithm", f"{algo} ({heuristic_name})")
        m2.metric("Total Cost", f"{res.cost:.0f}" if res.path else "No plan")
        m3.metric("Nodes Expanded", f"{res.nodes_expanded:,}")
        m4.metric("Path Length / Time", f"{len(res.path)} steps ({elapsed_ms:.1f} ms)")

        col1, col2 = st.columns([2, 1])
        with col1:
            step_idx = None
            if res.states and len(res.states) > 1:
                step_idx = st.slider("Playback step", 0, len(res.states) - 1, 0)
            fig = _render_grid(work, game, res, step_idx, layers)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col2:
            st.subheader("Route & State Inspector")
            if res.states:
                idx = step_idx if step_idx is not None else 0
                cur_state = res.states[idx]
                r, c = cur_state.pos
                terrain_val = int(work.grid[r, c])
                st.info(
                    f"**Step {idx} / {len(res.states) - 1}**\n\n"
                    f"- Position: `({r}, {c})`\n"
                    f"- Terrain: `{TERRAIN_NAMES.get(terrain_val, terrain_val)}`\n"
                    f"- Remaining stops: `{len(work.delivery_stops) - len(cur_state.delivered)}`\n"
                    f"- Cargo: `{cur_state.cargo}`"
                )
                with st.expander("Turn-by-turn route table", expanded=False):
                    rows = [
                        {
                            "Step": i,
                            "Pos": str(s.pos),
                            "Terrain": TERRAIN_NAMES.get(int(work.grid[s.pos[0], s.pos[1]]), "?"),
                            "Action": res.path[i - 1] if i > 0 and i - 1 < len(res.path) else "START",
                            "Remaining": len(work.delivery_stops) - len(s.delivered),
                        }
                        for i, s in enumerate(res.states)
                    ]
                    st.dataframe(rows, use_container_width=True, height=320)
            else:
                st.warning("No valid plan found within the current node limit.")

    with tab_cmp:
        st.subheader("Side-by-Side Planner Benchmark (Live Instance)")
        comp_rows = []
        for name in ALGOS:
            r_alg, t_ms = _run_planner(name, heuristic_name, slip, max_nodes)
            comp_rows.append(
                {
                    "Algorithm": name,
                    "Solved": bool(r_alg.path),
                    "Cost": round(float(r_alg.cost), 2) if r_alg.path else None,
                    "Path Length": len(r_alg.path),
                    "Nodes Expanded": r_alg.nodes_expanded,
                    "Time (ms)": round(t_ms, 2),
                }
            )
        st.dataframe(comp_rows, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.caption("Nodes Expanded by Algorithm")
            st.bar_chart({row["Algorithm"]: row["Nodes Expanded"] for row in comp_rows})
        with c2:
            st.caption("Path Cost by Algorithm")
            st.bar_chart({row["Algorithm"]: (row["Cost"] or 0) for row in comp_rows})

    with tab_rival:
        st.subheader("Reduced Pursuit-Evasion Game")
        r1, r2, r3 = st.columns(3)
        r1.metric("Adversary Type", work.adversary)
        r2.metric("Rival Start", str(game.rival_start))
        r3.metric("Target", str(game.target))
        st.write(
            f"Search depth configured for this instance: **{work.adversary_search_depth}**. "
            f"Wind drift & teleport tunnels are active in the environment."
        )
        partc_path = ARTIFACTS_DIR / "partC.json"
        if partc_path.exists():
            st.json(json.loads(partc_path.read_text(encoding="utf-8")))

    with tab_reports:
        st.subheader("Generated OEL Artifacts & Figures")
        if ARTIFACTS_DIR.exists():
            json_files = sorted(ARTIFACTS_DIR.glob("*.json"))
            if json_files:
                selected = st.selectbox("Select artifact", [f.name for f in json_files])
                st.json(json.loads((ARTIFACTS_DIR / selected).read_text(encoding="utf-8")))
        if FIGURES_DIR.exists():
            pngs = sorted(FIGURES_DIR.glob("*.png"))
            if pngs:
                st.subheader("Report Figures")
                cols = st.columns(2)
                for i, png in enumerate(pngs):
                    cols[i % 2].image(str(png), caption=png.name, use_container_width=True)

    st.caption(stamp())


if __name__ == "__main__":
    main()
