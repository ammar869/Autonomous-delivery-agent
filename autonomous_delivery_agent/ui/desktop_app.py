"""CustomTkinter Desktop UI (Black & Yellow Material 3) for Autonomous Delivery Agent.

Run: python autonomous_delivery_agent/ui/desktop_app.py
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

import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import ListedColormap
import numpy as np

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

# Dark Telematics Color Scheme
M3 = {
    "bg": "#0D0E0D",
    "sidebar": "#151615",
    "surface": "#181918",
    "surface_container": "#181918",
    "surface_high": "#1E201E",
    "outline": "#262726",
    "primary": "#EAB308",
    "primary_hover": "#CA8A04",
    "on_primary": "#0D0E0D",
    "on_surface": "#F3F4F3",
    "on_surface_var": "#9CA09E",
    "green": "#4ADE80",
}

ctk.set_appearance_mode("dark")


class DeliveryDesktopApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Autonomous Delivery Agent — CS-370 OEL")
        self.geometry("1280x820")
        self.minsize(1050, 700)
        self.configure(fg_color=M3["bg"])

        self.inst = load_instance()
        self.res = None
        self.elapsed_ms = 0.0
        self.work = self.inst
        self.game = build_reduced_game(self.inst)
        self.map_canvas: FigureCanvasTkAgg | None = None
        self.cmp_canvas: FigureCanvasTkAgg | None = None

        self._build_layout()
        self.run_planner()

    def _build_layout(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # M3 Top App Bar
        header = ctk.CTkFrame(
            self,
            corner_radius=0,
            height=60,
            fg_color=M3["surface"],
            border_width=1,
            border_color=M3["outline"],
        )
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(
            header,
            text="Autonomous Delivery Agent",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=M3["on_surface"],
        ).pack(side="left", padx=20, pady=12)
        ctk.CTkLabel(
            header,
            text=stamp(),
            font=ctk.CTkFont(size=12),
            text_color=M3["on_surface_var"],
        ).pack(side="right", padx=20, pady=12)

        # M3 Navigation / Controls Drawer
        sidebar = ctk.CTkFrame(
            self,
            width=280,
            corner_radius=16,
            fg_color=M3["sidebar"],
            border_width=1,
            border_color=M3["outline"],
        )
        sidebar.grid(row=1, column=0, sticky="nsew", padx=(14, 7), pady=14)
        sidebar.grid_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="Planner Controls",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=M3["on_surface"],
        ).pack(anchor="w", padx=16, pady=(16, 10))

        ctk.CTkLabel(sidebar, text="Algorithm", text_color=M3["on_surface_var"]).pack(anchor="w", padx=16)
        self.algo_var = ctk.StringVar(value="A*")
        ctk.CTkOptionMenu(
            sidebar,
            values=list(ALGOS),
            variable=self.algo_var,
            corner_radius=12,
            fg_color=M3["surface_high"],
            button_color=M3["primary"],
            button_hover_color=M3["primary_hover"],
            text_color=M3["on_surface"],
            dropdown_fg_color=M3["surface_container"],
        ).pack(fill="x", padx=16, pady=(2, 12))

        ctk.CTkLabel(sidebar, text="Heuristic", text_color=M3["on_surface_var"]).pack(anchor="w", padx=16)
        self.heur_var = ctk.StringVar(value="mst")
        ctk.CTkOptionMenu(
            sidebar,
            values=HEURISTICS,
            variable=self.heur_var,
            corner_radius=12,
            fg_color=M3["surface_high"],
            button_color=M3["primary"],
            button_hover_color=M3["primary_hover"],
            text_color=M3["on_surface"],
            dropdown_fg_color=M3["surface_container"],
        ).pack(fill="x", padx=16, pady=(2, 12))

        self.slip_label = ctk.CTkLabel(
            sidebar, text=f"Slip probability: {self.inst.slip_probability:.2f}", text_color=M3["on_surface_var"]
        )
        self.slip_label.pack(anchor="w", padx=16)
        self.slip_var = ctk.DoubleVar(value=float(self.inst.slip_probability))
        ctk.CTkSlider(
            sidebar,
            from_=0.0,
            to=0.5,
            number_of_steps=50,
            variable=self.slip_var,
            button_color=M3["primary"],
            button_hover_color=M3["primary_hover"],
            progress_color=M3["primary"],
            fg_color=M3["surface_high"],
            command=lambda v: self.slip_label.configure(text=f"Slip probability: {float(v):.2f}"),
        ).pack(fill="x", padx=16, pady=(4, 12))

        self.nodes_label = ctk.CTkLabel(sidebar, text="Max nodes: 60000", text_color=M3["on_surface_var"])
        self.nodes_label.pack(anchor="w", padx=16)
        self.nodes_var = ctk.IntVar(value=60000)
        ctk.CTkSlider(
            sidebar,
            from_=5000,
            to=100000,
            number_of_steps=19,
            variable=self.nodes_var,
            button_color=M3["primary"],
            button_hover_color=M3["primary_hover"],
            progress_color=M3["primary"],
            fg_color=M3["surface_high"],
            command=lambda v: self.nodes_label.configure(text=f"Max nodes: {int(float(v))}"),
        ).pack(fill="x", padx=16, pady=(4, 14))

        ctk.CTkLabel(
            sidebar,
            text="Map Layers",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=M3["on_surface"],
        ).pack(anchor="w", padx=16, pady=(6, 6))

        self.wind_var = ctk.BooleanVar(value=True)
        self.tunnel_var = ctk.BooleanVar(value=True)
        self.rival_var = ctk.BooleanVar(value=True)
        self.grid_var = ctk.BooleanVar(value=True)

        for text, var in [
            ("Wind zones (wind_drift)", self.wind_var),
            ("Teleport tunnels", self.tunnel_var),
            ("Rival & target", self.rival_var),
            ("Grid lines", self.grid_var),
        ]:
            ctk.CTkCheckBox(
                sidebar,
                text=text,
                variable=var,
                fg_color=M3["primary"],
                hover_color=M3["primary_hover"],
                checkmark_color=M3["on_primary"],
                border_color=M3["outline"],
                text_color=M3["on_surface"],
                command=self._draw_map,
            ).pack(anchor="w", padx=16, pady=4)

        ctk.CTkButton(
            sidebar,
            text="Run Planner",
            height=42,
            corner_radius=21,
            fg_color=M3["primary"],
            hover_color=M3["primary_hover"],
            text_color=M3["on_primary"],
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self.run_planner,
        ).pack(fill="x", padx=16, pady=(18, 10))

        info_text = (
            f"Instance: {self.inst.instance_id} ({self.inst.grid_size}x{self.inst.grid_size})\n"
            f"Adversary: {self.inst.adversary} (depth {self.inst.adversary_search_depth})\n"
            f"Twists: {', '.join(self.inst.twists)}"
        )
        ctk.CTkLabel(
            sidebar, text=info_text, justify="left", font=ctk.CTkFont(size=11), text_color=M3["on_surface_var"]
        ).pack(anchor="w", padx=16, pady=(8, 12))

        # M3 Tabview
        self.tabs = ctk.CTkTabview(
            self,
            corner_radius=16,
            fg_color=M3["surface"],
            border_width=1,
            border_color=M3["outline"],
            segmented_button_fg_color=M3["surface_container"],
            segmented_button_selected_color=M3["primary"],
            segmented_button_selected_hover_color=M3["primary_hover"],
            segmented_button_unselected_color=M3["surface_container"],
            segmented_button_unselected_hover_color=M3["surface_high"],
            text_color=M3["on_surface"],
        )
        self.tabs.grid(row=1, column=1, sticky="nsew", padx=(7, 14), pady=14)
        self.tab_map = self.tabs.add("Route & Map")
        self.tab_cmp = self.tabs.add("Algorithm Comparison")
        self.tab_rival = self.tabs.add("Rival & Game")

        self._build_map_tab()
        self._build_cmp_tab()
        self._build_rival_tab()

    def _build_map_tab(self) -> None:
        self.tab_map.grid_columnconfigure(0, weight=3)
        self.tab_map.grid_columnconfigure(1, weight=1)
        self.tab_map.grid_rowconfigure(1, weight=1)

        metrics = ctk.CTkFrame(self.tab_map, fg_color="transparent")
        metrics.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=(4, 8))
        for i in range(4):
            metrics.grid_columnconfigure(i, weight=1)

        self.m_algo = self._metric_card(metrics, 0, "Algorithm", "-")
        self.m_cost = self._metric_card(metrics, 1, "Total Cost", "-")
        self.m_nodes = self._metric_card(metrics, 2, "Nodes Expanded", "-")
        self.m_len = self._metric_card(metrics, 3, "Path / Time", "-")

        self.map_frame = ctk.CTkFrame(
            self.tab_map, corner_radius=16, fg_color=M3["surface_container"], border_width=1, border_color=M3["outline"]
        )
        self.map_frame.grid(row=1, column=0, sticky="nsew", padx=(6, 6), pady=4)

        insp = ctk.CTkFrame(
            self.tab_map, corner_radius=16, fg_color=M3["surface_container"], border_width=1, border_color=M3["outline"]
        )
        insp.grid(row=1, column=1, sticky="nsew", padx=(4, 6), pady=4)
        ctk.CTkLabel(
            insp, text="Playback & State", font=ctk.CTkFont(size=15, weight="bold"), text_color=M3["on_surface"]
        ).pack(anchor="w", padx=14, pady=(14, 6))
        self.step_label = ctk.CTkLabel(insp, text="Step: 0 / 0", text_color=M3["on_surface"])
        self.step_label.pack(anchor="w", padx=14)
        self.step_slider = ctk.CTkSlider(
            insp,
            from_=0,
            to=1,
            button_color=M3["primary"],
            button_hover_color=M3["primary_hover"],
            progress_color=M3["primary"],
            fg_color=M3["surface_high"],
            command=self._on_step_change,
        )
        self.step_slider.set(0)
        self.step_slider.pack(fill="x", padx=14, pady=(4, 12))

        self.kv_frame = ctk.CTkFrame(
            insp, corner_radius=12, fg_color=M3["bg"], border_width=1, border_color=M3["outline"]
        )
        self.kv_frame.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.kv_frame.grid_columnconfigure(1, weight=1)
        self.kv_labels: dict[str, ctk.CTkLabel] = {}
        for row_i, field in enumerate(["Action", "Position", "Terrain", "Remaining", "Cargo", "Time step"]):
            ctk.CTkLabel(
                self.kv_frame, text=field, font=ctk.CTkFont(size=12), text_color=M3["on_surface_var"]
            ).grid(row=row_i, column=0, sticky="w", padx=(14, 8), pady=7)
            val_lbl = ctk.CTkLabel(
                self.kv_frame, text="-", font=ctk.CTkFont(size=12, weight="bold"), text_color=M3["on_surface"]
            )
            val_lbl.grid(row=row_i, column=1, sticky="e", padx=(8, 14), pady=7)
            self.kv_labels[field] = val_lbl

    def _metric_card(self, parent, col: int, title: str, val: str) -> ctk.CTkLabel:
        card = ctk.CTkFrame(
            parent, corner_radius=14, fg_color=M3["surface_container"], border_width=1, border_color=M3["outline"]
        )
        card.grid(row=0, column=col, sticky="ew", padx=4)
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=11), text_color=M3["on_surface_var"]).pack(
            anchor="w", padx=12, pady=(8, 0)
        )
        lbl = ctk.CTkLabel(card, text=val, font=ctk.CTkFont(size=17, weight="bold"), text_color=M3["on_surface"])
        lbl.pack(anchor="w", padx=14, pady=(2, 10))
        return lbl

    def _build_cmp_tab(self) -> None:
        self.tab_cmp.grid_rowconfigure(1, weight=1)
        self.tab_cmp.grid_columnconfigure(0, weight=1)
        ctk.CTkButton(
            self.tab_cmp,
            text="Run All 4 Algorithms Side-by-Side",
            height=38,
            corner_radius=19,
            fg_color=M3["primary"],
            hover_color=M3["primary_hover"],
            text_color=M3["on_primary"],
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.run_comparison,
        ).pack(anchor="w", padx=10, pady=10)
        self.cmp_text = ctk.CTkTextbox(
            self.tab_cmp,
            height=130,
            corner_radius=12,
            fg_color=M3["bg"],
            text_color=M3["on_surface"],
            border_width=1,
            border_color=M3["outline"],
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.cmp_text.pack(fill="x", padx=10, pady=(0, 10))
        self.cmp_frame = ctk.CTkFrame(
            self.tab_cmp, corner_radius=16, fg_color=M3["surface_container"], border_width=1, border_color=M3["outline"]
        )
        self.cmp_frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def _build_rival_tab(self) -> None:
        info = (
            f"Adversary Type: {self.inst.adversary}\n"
            f"Rival Start:    {self.game.rival_start}\n"
            f"Target:         {self.game.target}\n"
            f"Search Depth:   {self.inst.adversary_search_depth}\n"
        )
        ctk.CTkLabel(
            self.tab_rival, text=info, justify="left", font=ctk.CTkFont(family="Consolas", size=13), text_color=M3["on_surface"]
        ).pack(anchor="w", padx=14, pady=12)
        box = ctk.CTkTextbox(
            self.tab_rival,
            corner_radius=12,
            fg_color=M3["bg"],
            text_color=M3["on_surface"],
            border_width=1,
            border_color=M3["outline"],
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        box.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        partc = ARTIFACTS_DIR / "partC.json"
        if partc.exists():
            box.insert("1.0", json.dumps(json.loads(partc.read_text(encoding="utf-8")), indent=2))
        else:
            box.insert("1.0", "artifacts/partC.json not found. Run python run_partC.py first.")

    def run_planner(self) -> None:
        algo = self.algo_var.get()
        heur = self.heur_var.get()
        slip = float(self.slip_var.get())
        max_nodes = int(self.nodes_var.get())

        self.work = dataclasses.replace(self.inst, slip_probability=slip)
        self.game = build_reduced_game(self.work)
        h = make_heuristic(heur, HeuristicContext(self.work))
        t0 = time.perf_counter()
        self.res = ALGOS[algo](DeliveryProblem(self.work, heuristic=h), max_nodes=max_nodes)
        self.elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.m_algo.configure(text=f"{algo} ({heur})")
        self.m_cost.configure(text=f"{self.res.cost:.0f}" if self.res.path else "No plan")
        self.m_nodes.configure(text=f"{self.res.nodes_expanded:,}")
        self.m_len.configure(text=f"{len(self.res.path)} steps ({self.elapsed_ms:.1f} ms)")

        if self.res.states and len(self.res.states) > 1:
            self.step_slider.configure(from_=0, to=len(self.res.states) - 1, number_of_steps=len(self.res.states) - 1)
            self.step_slider.set(0)
        else:
            self.step_slider.configure(from_=0, to=1, number_of_steps=1)
            self.step_slider.set(0)

        self._update_step_info(0)
        self._draw_map(0)

    def _on_step_change(self, val: float) -> None:
        idx = int(round(val))
        self._update_step_info(idx)
        self._draw_map(idx)

    def _update_step_info(self, idx: int) -> None:
        if not self.res or not self.res.states:
            self.step_label.configure(text="Step: 0 / 0")
            for lbl in self.kv_labels.values():
                lbl.configure(text="-")
            return
        idx = max(0, min(idx, len(self.res.states) - 1))
        self.step_label.configure(text=f"Step: {idx} / {len(self.res.states) - 1}")
        s = self.res.states[idx]
        r, c = s.pos
        t_name = TERRAIN_NAMES.get(int(self.work.grid[r, c]), "?")
        rem = len(self.work.delivery_stops) - len(s.delivered)
        action = self.res.path[idx - 1] if idx > 0 and idx - 1 < len(self.res.path) else "START"
        cargo_str = ", ".join(str(x) for x in sorted(s.cargo)) if s.cargo else "Empty"
        values = {
            "Action": str(action),
            "Position": f"({r}, {c})",
            "Terrain": t_name,
            "Remaining": f"{rem} stops",
            "Cargo": cargo_str,
            "Time step": str(s.time_step),
        }
        for k, v in values.items():
            self.kv_labels[k].configure(text=v)

    def _draw_map(self, step_idx: int | None = None) -> None:
        if step_idx is None:
            step_idx = int(round(self.step_slider.get()))
        fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=100, facecolor=M3["surface_container"])
        ax.set_facecolor(M3["bg"])
        grid = self.work.grid.astype(int)
        # Muted dark-mode terrain: -1=Wall(#0A0A0C), 0=Road(#2A2A2E), 1=Grass(#1E3326), 2=Mud(#3A3226), 3=Water(#172B3A)
        dark_terrain = ListedColormap(["#0A0A0C", "#2A2A2E", "#1E3326", "#3A3226", "#172B3A"])
        ax.imshow(grid + 1, cmap=dark_terrain, origin="upper", vmin=0, vmax=4)

        if self.wind_var.get():
            wind_cells = [
                (r, c)
                for r in range(self.work.grid_size)
                for c in range(self.work.grid_size)
                if twists.is_windy(self.work, r, c)
            ]
            if wind_cells:
                ax.scatter([c for _, c in wind_cells], [r for r, _ in wind_cells], c="#38bdf8", marker=".", s=24, label="Wind")

        if self.tunnel_var.get():
            for a, b in twists.teleport_map(self.work).items():
                ax.annotate("", xy=(b[1], b[0]), xytext=(a[1], a[0]), arrowprops=dict(arrowstyle="->", color="#22d3ee", lw=1.5))

        stops = self.work.delivery_stops
        ax.scatter([s[1] for s in stops], [s[0] for s in stops], c="#ef4444", marker="*", s=200, edgecolors="white", linewidths=0.6, label="Stops")
        ax.scatter(self.work.start[1], self.work.start[0], c="#3b82f6", marker="s", s=110, edgecolors="white", linewidths=0.8, label="Depot")

        if self.rival_var.get():
            ax.scatter(self.game.rival_start[1], self.game.rival_start[0], c="#d946ef", marker="X", s=150, edgecolors="white", label="Rival")
            ax.scatter(self.game.target[1], self.game.target[0], c="#10b981", marker="P", s=140, edgecolors="white", label="Target")

        if self.res and self.res.states:
            ys = [s.pos[0] for s in self.res.states]
            xs = [s.pos[1] for s in self.res.states]
            ax.plot(xs, ys, c=M3["primary"], linewidth=2.2, label="Route")
            if 0 <= step_idx < len(self.res.states):
                cur = self.res.states[step_idx].pos
                ax.scatter(cur[1], cur[0], c="#f97316", marker="o", s=150, edgecolors="white", zorder=6, label="Agent")

        ax.tick_params(colors=M3["on_surface_var"])
        for spine in ax.spines.values():
            spine.set_color(M3["outline"])
        ax.legend(loc="upper right", fontsize=7.5, facecolor="#141417", edgecolor="#232328", labelcolor=M3["on_surface"])
        if self.grid_var.get():
            ax.grid(color="#333338", linestyle=":", linewidth=0.5, alpha=0.45)
        ax.set_title(f"Instance {self.work.instance_id} ({self.work.grid_size}x{self.work.grid_size})", fontsize=10, color=M3["on_surface"])
        fig.tight_layout()

        if self.map_canvas is not None:
            self.map_canvas.get_tk_widget().destroy()
        self.map_canvas = FigureCanvasTkAgg(fig, master=self.map_frame)
        self.map_canvas.draw()
        self.map_canvas.get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)

    def run_comparison(self) -> None:
        heur = self.heur_var.get()
        slip = float(self.slip_var.get())
        max_nodes = int(self.nodes_var.get())
        work = dataclasses.replace(self.inst, slip_probability=slip)
        h = make_heuristic(heur, HeuristicContext(work))

        lines = [f"{'Algorithm':<10} {'Solved':<8} {'Cost':<10} {'Steps':<8} {'Nodes':<10} {'Time (ms)':<10}", "-" * 60]
        names, nodes_list, cost_list = [], [], []
        for name, fn in ALGOS.items():
            t0 = time.perf_counter()
            r = fn(DeliveryProblem(work, heuristic=h), max_nodes=max_nodes)
            ms = (time.perf_counter() - t0) * 1000.0
            cost_str = f"{r.cost:.1f}" if r.path else "N/A"
            lines.append(f"{name:<10} {str(bool(r.path)):<8} {cost_str:<10} {len(r.path):<8} {r.nodes_expanded:<10} {ms:<10.2f}")
            names.append(name)
            nodes_list.append(r.nodes_expanded)
            cost_list.append(r.cost if r.path else 0.0)

        self.cmp_text.delete("1.0", "end")
        self.cmp_text.insert("1.0", "\n".join(lines))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5), dpi=100, facecolor=M3["surface_container"])
        for ax in (ax1, ax2):
            ax.set_facecolor(M3["bg"])
            ax.tick_params(colors=M3["on_surface_var"])
            for spine in ax.spines.values():
                spine.set_color(M3["outline"])
        ax1.bar(names, nodes_list, color=M3["primary"])
        ax1.set_title("Nodes Expanded", color=M3["primary"])
        ax2.bar(names, cost_list, color="#eab308")
        ax2.set_title("Path Cost", color=M3["primary"])
        fig.tight_layout()

        if self.cmp_canvas is not None:
            self.cmp_canvas.get_tk_widget().destroy()
        self.cmp_canvas = FigureCanvasTkAgg(fig, master=self.cmp_frame)
        self.cmp_canvas.draw()
        self.cmp_canvas.get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)


def main() -> None:
    app = DeliveryDesktopApp()
    app.mainloop()


if __name__ == "__main__":
    main()
