#!/usr/bin/env python3
"""Summarize `fast_opt_n1_bench` JSON lines (docs/fast_optimal_a_tier.md).

Usage: python3 tools/fast_opt_n1/summarize.py target/n1/matrix.jsonl

Prints one row per (instance, config, workers): cost, proven lower bound,
whether every seed proved optimality, and the wall times of the seeds.
"""
import json
import sys
from collections import OrderedDict


def main(path):
    rows = OrderedDict()
    for line in open(path):
        line = line.strip()
        if line.startswith("N1 "):
            line = line[3:]
        if not line:
            continue
        r = json.loads(line)
        key = (r["instance"], r["config"], r["workers"])
        rows.setdefault(key, []).append(r)
    print("| instance | config | workers | cost | lower | optimal | seconds (seeds) | max |")
    print("|---|---|---|---|---|---|---|---|")
    for (inst, cfg, w), rs in rows.items():
        costs = sorted({r["cost"] for r in rs}, key=lambda c: (c is None, c))
        lows = sorted({r["lower"] for r in rs}, key=lambda c: (c is None, c))
        opt = all(r["optimal"] for r in rs)
        times = [r["elapsed_s"] for r in rs]
        print(
            f"| {inst} | {cfg} | {w} | {','.join(map(str, costs))} | "
            f"{','.join(map(str, lows))} | {'yes' if opt else 'NO'} | "
            f"{' '.join(f'{t:.2f}' for t in times)} | {max(times):.2f} |"
        )


if __name__ == "__main__":
    main(sys.argv[1])
