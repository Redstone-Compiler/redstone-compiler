#!/usr/bin/env python3
"""Markdown tables from `representation_loss_measure` reports.

Usage: python3 tools/repr_loss/summarize.py target/repr-loss-small target/repr-loss-big2 ...
"""
import json
import sys
from collections import Counter


def load(dirs):
    boxes, summaries, rows = [], [], []
    for d in dirs:
        r = json.load(open(f"{d}/report.json"))
        boxes += r["boxes"]
        summaries += r["summaries"]
        rows += r["rows"]
    return boxes, summaries, rows


def fmt(v):
    return "–" if v is None else f"{v:,}" if isinstance(v, int) else str(v)


def main(dirs):
    boxes, summaries, rows = load(dirs)
    print("## boxes\n")
    print("| box | levers | admissible | simulated | pin placements with answers | V seconds |")
    print("|---|---|---|---|---|---|")
    for b in boxes:
        print(f"| {b['box']} | {b['levers']} | {fmt(b['admissible'])} | {fmt(b['simulated'])} | {fmt(b['pin_placements_with_answers'])} | {b['v_seconds']:.1f} |")
    print("\n## default setting\n")
    print("| box | netlist | pins | \\|V\\| | \\|S_cnf\\| | \\|S\\| | \\|V∖S\\| | \\|S∖V\\| | irr V | irr S | irr V∖S | pins S=∅ | pins min_S>min_V (both ≠∅) | min V | min S | s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in summaries:
        if s["setting"] != "Default":
            continue
        both = s["pins_min_worse"] - s["pins_s_empty"]
        print(f"| {s['box']} | {s['netlist']} | {s['pins']} | {fmt(s['v'])} | {fmt(s['s_cnf'])} | {fmt(s['s'])} | {fmt(s['v_minus_s'])} | {fmt(s['s_minus_v'])} | {fmt(s['v_irredundant'])} | {fmt(s['s_irredundant'])} | {fmt(s['v_irredundant_minus_s'])} | {s['pins_s_empty']} | {both} (max +{s['min_worse_max']}) | {fmt(s['min_v'])} | {fmt(s['min_s'])} | {s['seconds']:.0f} |")
    print("\n## settings (each against Default on the same pin placements)\n")
    print("| box | netlist | setting | pins | \\|V\\| | \\|S\\| (Default) | \\|S_cnf∖V\\| | \\|S∖V\\| | irr S (Default) / irr V | pins S=∅ (Default) | min V | min S (Default) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    by = {}
    for r in rows:
        by.setdefault((r["box"], r["netlist"], r["setting"]), {})[r["pins"]] = r
    def mn(xs):
        xs = [x for x in xs if x is not None]
        return min(xs) if xs else None
    for (b, n, setting), rs in by.items():
        if setting == "Default":
            continue
        d = by.get((b, n, "Default"), {})
        ds = [d[p] for p in rs if p in d]
        xs = list(rs.values())
        agg = lambda rr, k: sum(r[k] for r in rr)
        print(f"| {b} | {n} | {setting} | {len(xs)} | {fmt(agg(xs,'v'))} | {fmt(agg(xs,'s'))} ({fmt(agg(ds,'s'))}) | {fmt(agg(xs,'s_cnf_minus_v'))} | {fmt(agg(xs,'s_minus_v'))} | {agg(xs,'s_irredundant')} ({agg(ds,'s_irredundant')}) / {agg(xs,'v_irredundant')} | {sum(1 for r in xs if r['s']==0)} ({sum(1 for r in ds if r['s']==0)}) | {fmt(mn(r['min_v'] for r in xs))} | {fmt(mn(r['min_s'] for r in xs))} ({fmt(mn(r['min_s'] for r in ds))}) |")
    print("\n## causes (default, all boxes)\n")
    feats, relax, combined, sampled, lost = Counter(), Counter(), Counter(), 0, 0
    for s in summaries:
        if s["setting"] != "Default":
            continue
        feats.update(s["features"])
        relax.update(s["relax"])
        combined.update(s["combined"])
        sampled += s["sampled"]
        lost += s["v_minus_s"]
    print(f"lost {lost:,}, relaxation-searched {sampled:,}\n")
    print("| features (all lost) | count |\n|---|---|")
    for k, v in feats.most_common():
        print(f"| {k} | {v:,} |")
    print("\n| minimal relaxations (sample) | count |\n|---|---|")
    for k, v in relax.most_common():
        print(f"| {k} | {v:,} |")
    print("\n| features => relaxations (sample) | count |\n|---|---|")
    for k, v in combined.most_common(25):
        print(f"| {k} | {v:,} |")


if __name__ == "__main__":
    main(sys.argv[1:])
