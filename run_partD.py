"""Part D runner (D1-D5): LLM dispatcher vs direct planner, validation, traces.

Run: python run_partD.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.setrecursionlimit(200000)

from autonomous_delivery_agent.config import load_instance, stamp
from autonomous_delivery_agent.llm import REQUESTS, Dispatcher, sense_reason_act
from autonomous_delivery_agent.llm.agent import _execute

OUT = Path("artifacts")
REPORT = Path("report")


def _cost(res: dict):
    return res.get("cost") if res.get("success") else None


def main() -> None:
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    inst = load_instance()

    disp_ok = Dispatcher(inst, use_validation=True)
    disp_no = Dispatcher(inst, use_validation=False)

    rows = []
    err_counter = Counter()
    for rid, text, itool, iargs in REQUESTS:
        r_ok = disp_ok.handle(text, itool, iargs)
        r_no = disp_no.handle(text, itool, iargs)
        direct = _execute(inst, itool, iargs)
        for e in r_ok.errors:
            err_counter[e.split(":")[0] if ":" in e else e] += 1
        rows.append({
            "id": rid, "text": text,
            "llm_ok": bool(r_ok.result.get("success")),
            "llm_cost": _cost(r_ok.result),
            "llm_tool": r_ok.tool,
            "direct_ok": bool(direct.get("success")),
            "direct_cost": _cost(direct),
            "val_errors": r_ok.validation_errors,
            "no_val_ok": bool(r_no.result.get("success")),
            "errors": r_ok.errors,
        })

    n = len(rows)
    llm_succ = sum(r["llm_ok"] for r in rows) / n
    direct_succ = sum(r["direct_ok"] for r in rows) / n
    noval_succ = sum(r["no_val_ok"] for r in rows) / n
    llm_costs = [r["llm_cost"] for r in rows if r["llm_cost"] is not None]
    direct_costs = [r["direct_cost"] for r in rows if r["direct_cost"] is not None]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")

    lines = [stamp(), f"instance_id={inst.instance_id}", ""]
    lines.append(f"requests={n}")
    lines.append(f"LLM success (with validation) = {llm_succ*100:.1f}%")
    lines.append(f"LLM success (no validation)   = {noval_succ*100:.1f}%")
    lines.append(f"Direct planner success        = {direct_succ*100:.1f}%")
    lines.append(f"mean cost LLM={mean(llm_costs):.1f} direct={mean(direct_costs):.1f}")
    lines.append(f"tool calls per request: LLM=1 (validate+execute), direct=1")
    lines.append("")
    lines.append("Error taxonomy (with validation):")
    for k in ["wrong_tool", "ignored", "invented"]:
        lines.append(f"  {k}: {err_counter.get(k,0)}")
    lines.append("")
    lines.append("Per-request:")
    lines.append(f"{'id':>3s} {'llm':>5s} {'direct':>6s} {'val_err':>7s} errors")
    for r in rows:
        lines.append(f"{r['id']:3d} {str(r['llm_ok']):>5s} {str(r['direct_ok']):>6s} "
                     f"{str(bool(r['val_errors'])):>7s} {','.join(r['errors'])}")
    text = "\n".join(lines)
    print(text)

    (OUT / "partD.txt").write_text(text, encoding="utf-8")
    (OUT / "partD.json").write_text(json.dumps(
        {"stamp": stamp(), "rows": rows, "llm_success": llm_succ,
         "noval_success": noval_succ, "direct_success": direct_succ,
         "errors": dict(err_counter)}, indent=2), encoding="utf-8")

    _write_report(inst, rows, llm_succ, noval_succ, direct_succ, err_counter)
    _write_traces(inst)


def _write_report(inst, rows, llm_succ, noval_succ, direct_succ, err_counter) -> None:
    md = ["# Part D — LLM Dispatcher\n", stamp(),
          f"\nInstance `{inst.instance_id}`. 20 requests; tools: `plan_route`, "
          "`simulate`, `twist_info` (twist-specific).\n"]
    md.append("## D3. LLM vs direct planner\n")
    md.append(f"- LLM success (with validation): {llm_succ*100:.1f}%")
    md.append(f"- LLM success (no validation): {noval_succ*100:.1f}%")
    md.append(f"- Direct planner success: {direct_succ*100:.1f}%")
    md.append("- Tool calls: 1 per request (validate + execute) vs 1 direct.\n")
    md.append("## D4. Validation layer\n")
    md.append(f"Validation raises success from {noval_succ*100:.1f}% to "
              f"{llm_succ*100:.1f}% by rejecting/correcting invalid arguments "
              "before execution.\n")
    md.append("## D3. Error taxonomy (with validation)\n")
    md.append(f"- wrong tool: {err_counter.get('wrong_tool',0)}")
    md.append(f"- ignored constraint: {err_counter.get('ignored',0)}")
    md.append(f"- invented arguments: {err_counter.get('invented',0)}\n")
    md.append("## D5. Traces\nSee `report/partD_traces.md` for Thought/Action/Observation "
              "traces mapped to Sense–Reason–Act.\n")
    (REPORT / "partD_analysis.md").write_text("\n".join(md), encoding="utf-8")


def _write_traces(inst) -> None:
    disp = Dispatcher(inst, use_validation=True)
    picks = [r for r in REQUESTS if r[0] in (8, 14)]
    md = ["# Part D — Thought/Action/Observation traces (D5)\n", stamp()]
    for rid, text, itool, iargs in picks:
        res = disp.handle(text, itool, iargs)
        md.append(f"\n## Request {rid}: {text!r}\n")
        md.append(f"Intended tool: {itool} {iargs}\n")
        for i, s in enumerate(res.trace.steps, 1):
            md.append(f"{i}. Thought: {s.thought}")
            md.append(f"   Action: {s.action}")
            md.append(f"   Observation: {s.observation}")
        sra = sense_reason_act(res.trace)
        md.append("\nSense–Reason–Act mapping:")
        md.append(f"- Sense (Observation): {sra['sense']}")
        md.append(f"- Reason (Thought): {sra['reason']}")
        md.append(f"- Act (Action): {sra['act']}")
    (REPORT / "partD_traces.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()