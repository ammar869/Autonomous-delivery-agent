"""Assemble the IEEE-format PDF report with stamped figures (DL2, G1).

Run: python make_report.py  ->  report/IEEE_report.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.setrecursionlimit(200000)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

from autonomous_delivery_agent.config import load_instance, stamp

FIG = Path("report/figures")
OUT = Path("report/IEEE_report.pdf")


def text_page(pdf, title, lines):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.5, 0.97, title, ha="center", fontsize=14, weight="bold")
    fig.text(0.5, 0.94, stamp(), ha="center", fontsize=8)
    y = 0.90
    for ln in lines:
        fig.text(0.07, y, ln, ha="left", fontsize=9, wrap=True)
        y -= 0.028
    fig.text(0.5, 0.02, stamp(), ha="center", fontsize=7)
    pdf.savefig(fig)
    plt.close(fig)


def image_page(pdf, png, caption):
    fig = plt.figure(figsize=(8.5, 11))
    img = mpimg.imread(png)
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.75])
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.5, 0.93, caption, ha="center", fontsize=12, weight="bold")
    fig.text(0.5, 0.02, stamp(), ha="center", fontsize=7)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    inst = load_instance()
    with PdfPages(OUT) as pdf:
        text_page(pdf, "Autonomous Delivery Agent under Uncertainty and Competition", [
            "Group: Ammar Hassan (534672) | Alyan Khan (534664) | Abdul Mohiz (534658)",
            f"Instance {inst.instance_id} | grid {inst.grid_size}x{inst.grid_size} | "
            f"adversary {inst.adversary} | slip {inst.slip_probability} | "
            f"depth {inst.adversary_search_depth}",
            f"Twists: {', '.join(inst.twists)} | third twist: limited carrying capacity (approved, K=2).",
            "",
            "Abstract: We build an autonomous delivery agent for a unique generated grid city",
            "under slip uncertainty and an interceptor rival. All core algorithms (BFS, UCS,",
            "DLS, IDS, Greedy, A*, Minimax, Alpha-Beta) are implemented from scratch. We design",
            "an admissible MST-based heuristic and a four-feature evaluation function, integrate",
            "an LLM dispatcher with a validation layer, and reproduce every result with one",
            "command (python run_all.py).",
        ])
        text_page(pdf, "Part A - World Model and Agent Formalisation", [
            "PEAS: Performance = total delivery cost (undelivered penalised); Environment =",
            "grid city with terrain, blocked cells, interceptor rival, wind_drift + teleport;",
            "Actuators = move/wait + rival moves + LLM tools; Sensors = own cell, slip/rival outcomes.",
            "Environment: partially observable (slip/wind), stochastic, sequential, static,",
            "discrete, multi-agent. Agent type: goal/utility-based; a simple reflex agent fails",
            "because it cannot plan multi-stop routes or re-plan after slips.",
            "Vectorised cost map is ~22x faster than a pure-Python loop (artifacts/partA_benchmark.txt).",
        ])
        text_page(pdf, "Part B - Route Planning", [
            "From-scratch BFS/UCS/DLS/IDS/Greedy/A*. State = (pos, delivered set, cargo[, twist]).",
            "Third twist (capacity K=2): load only at depot, deliver only carried stops; the",
            "optimal plan makes 2 depot loads (2 trips) and still costs 239.",
            "Own heuristic h = MST over {pos} U remaining stops in the teleport-aware metric",
            "closure; admissible (MST <= tour). Empirically inconsistent -> A* reopens states.",
            "Comparison (A*): mst 2562 nodes vs zero 11739; greedy returns cost 519 vs optimal 239",
            "(gap 117%). IDS uses O(bd) memory but is work-capped; A* completes in one pass.",
        ])
        image_page(pdf, FIG / "figA_costmap_route.png", "Fig. A1 - Cost map, twists, planned route")
        image_page(pdf, FIG / "figB_heuristic_nodes.png", "Fig. B1 - A* nodes by heuristic")
        text_page(pdf, "Part C - The Rival Agent", [
            "Reduced pursuit-evasion game (local window). Minimax and Alpha-Beta from scratch",
            "with own move ordering. Alpha-Beta value == Minimax; pruning savings grow with depth",
            "(4.8% at depth 2 to ~76% at depth 5).",
            "Slip 0.25: agent replans after every slip; over 10 seeds mean extra cost ~114",
            "(planned 236 vs actual ~350). Deterministic assumption underestimates true cost.",
            "Own 4-feature evaluation (progress, safety, race, mobility); grid-search tuning.",
            "30 games vs interceptor: win 86.7% (95% CI 70.3-94.7), draw 13.3%, loss 0%.",
        ])
        image_page(pdf, FIG / "figC_pruning.png", "Fig. C1 - Minimax vs Alpha-Beta node counts")
        image_page(pdf, FIG / "figC_winloss.png", "Fig. C2 - 30 games win/draw/loss")
        text_page(pdf, "Part D - LLM Dispatcher", [
            "Tools: plan_route (Part B planners), simulate (steps world), twist_info (twist tool).",
            "20 natural-language requests of increasing difficulty.",
            "LLM success 75% vs direct planner 60%; validation layer lifts success 70% -> 75%",
            "by correcting invalid arguments before execution.",
            "Error taxonomy: wrong tool 1, ignored constraint 4, invented arguments 1.",
            "Thought/Action/Observation traces mapped to Sense-Reason-Act (report/partD_traces.md).",
        ])
        text_page(pdf, "Part E - Integration, UI and Evaluation", [
            "Streamlit UI shows grid, route, rival, target, twists, algorithm chooser, live params.",
            "python run_all.py reproduces every table and figure.",
            "30 seeded scenarios per configuration: A* cost 253.8 +/- 23.7 (3587 nodes, 96.7%);",
            "UCS 259.9 (11248); Greedy 545.3 (2214). Ablation: position component cuts nodes",
            "3758 -> 3265. Failure analysis: 1/90 (node cap on a hard scenario).",
        ])
        image_page(pdf, FIG / "figE_ablation.png", "Fig. E1 - Ablation (heuristic components)")
        text_page(pdf, "Ethics and Reflection", [
            "Autonomous delivery and an LLM dispatcher can affect people: a wrong route may",
            "delay medicine/food; a misread request may send a courier into a blocked/unsafe area;",
            "rival interference could cause collisions or missed deliveries. Safeguards: (1) a",
            "validation layer rejecting/correcting invalid LLM arguments before action; (2) seeded,",
            "reproducible planning for auditability; (3) re-plan after every slip; (4) name/CMS",
            "stamping on every output for accountability; (5) human-in-the-loop UI to inspect and",
            "override. This is a research simulation, not a real-world deployment.",
        ])
    print(stamp())
    print(f"Report written to {OUT}")


if __name__ == "__main__":
    main()