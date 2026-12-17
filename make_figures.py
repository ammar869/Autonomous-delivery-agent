"""Generate stamped figures (PNG) for the report (E1, G1).

Run: python make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.setrecursionlimit(200000)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from autonomous_delivery_agent.config import load_instance, stamp
from autonomous_delivery_agent.planning.astar import astar
from autonomous_delivery_agent.planning.delivery_problem import DeliveryProblem
from autonomous_delivery_agent.planning.heuristics import HeuristicContext, make_heuristic
from autonomous_delivery_agent.rival import build_reduced_game, minimax, alphabeta_root
from autonomous_delivery_agent.rival.evaluation import Evaluation, DEFAULT_WEIGHTS
from autonomous_delivery_agent.rival.play import play_many
from autonomous_delivery_agent.experiments import run_ablation
from autonomous_delivery_agent.world import twists

FIG = Path("report/figures")
_CAP = 60000


def _stamp(fig, text):
    fig.text(0.5, 0.01, stamp() + "  |  " + text, ha="center", fontsize=7)


def fig_costmap_route(inst):
    h = make_heuristic("mst", HeuristicContext(inst))
    res = astar(DeliveryProblem(inst, heuristic=h), max_nodes=_CAP)
    fig, ax = plt.subplots(figsize=(7, 6.2))
    ax.imshow(inst.grid, cmap="terrain", origin="upper")
    for a, b in twists.teleport_map(inst).items():
        ax.annotate("", xy=(b[1], b[0]), xytext=(a[1], a[0]),
                    arrowprops=dict(arrowstyle="->", color="cyan"))
    stops = inst.delivery_stops
    ax.scatter([s[1] for s in stops], [s[0] for s in stops], c="red", marker="*",
               s=220, label="stops")
    ax.scatter(inst.start[1], inst.start[0], c="blue", marker="s", label="depot")
    if res.states:
        ax.plot([s.pos[1] for s in res.states], [s.pos[0] for s in res.states],
                c="yellow", lw=2, label="A* route")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Cost map, twists and planned route")
    _stamp(fig, "Fig. A1 cost map + route")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(FIG / "figA_costmap_route.png", dpi=120)
    plt.close(fig)


def fig_heuristic_nodes(inst):
    ctx = HeuristicContext(inst)
    names = ["zero", "manhattan_scaled", "farthest", "mst"]
    nodes = []
    for n in names:
        res = astar(DeliveryProblem(inst, heuristic=make_heuristic(n, ctx)), max_nodes=_CAP)
        nodes.append(res.nodes_expanded)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(names, nodes, color=["#999", "#4c9", "#c9c", "#c33"])
    ax.set_ylabel("nodes expanded")
    ax.set_title("A* nodes by heuristic (lower is better)")
    _stamp(fig, "Fig. B1 heuristic comparison")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(FIG / "figB_heuristic_nodes.png", dpi=120)
    plt.close(fig)


def fig_pruning(inst):
    game = build_reduced_game(inst)
    ev = Evaluation(DEFAULT_WEIGHTS)
    eval_state = lambda s: ev(game, s)
    depths, mm, ab = [], [], []
    for d in range(2, inst.adversary_search_depth + 1):
        c = [0]
        minimax(game, game.start, d, eval_state, c)
        _, _, a = alphabeta_root(game, game.start, d, eval_state)
        depths.append(d)
        mm.append(c[0])
        ab.append(a)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(depths, mm, "o-", label="Minimax")
    ax.plot(depths, ab, "s-", label="Alpha-Beta")
    ax.set_xlabel("depth")
    ax.set_ylabel("nodes")
    ax.set_title("Node counts: Minimax vs Alpha-Beta")
    ax.legend()
    _stamp(fig, "Fig. C1 pruning")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(FIG / "figC_pruning.png", dpi=120)
    plt.close(fig)


def fig_winloss(inst):
    best = {"progress": 0.5, "safety": 0.0, "race": 0.0, "mobility": 0.0}
    res = play_many(inst, best, 30, inst.adversary_search_depth, seed0=5000)
    n = len(res)
    w = sum(r.outcome == "win" for r in res)
    d = sum(r.outcome == "draw" for r in res)
    l = sum(r.outcome == "loss" for r in res)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(["win", "draw", "loss"], [w, d, l], color=["#2a2", "#aa2", "#a22"])
    ax.set_ylabel("games (of 30)")
    ax.set_title("30 games vs interceptor")
    _stamp(fig, "Fig. C2 win/draw/loss")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(FIG / "figC_winloss.png", dpi=120)
    plt.close(fig)


def fig_ablation(inst):
    ab = run_ablation(inst)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(["full", "no-pos"], [ab["full_nodes"]["mean"], ab["ablated_nodes"]["mean"]],
           color=["#c33", "#999"])
    ax.set_ylabel("mean nodes")
    ax.set_title("Ablation: heuristic with/without position component")
    _stamp(fig, "Fig. E1 ablation")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(FIG / "figE_ablation.png", dpi=120)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    inst = load_instance()
    fig_costmap_route(inst)
    fig_heuristic_nodes(inst)
    fig_pruning(inst)
    fig_winloss(inst)
    fig_ablation(inst)
    print(stamp())
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()