#!/usr/bin/env python3
"""Summarize target/proven-pruning/<label>/results.json (benchmark_proven_pruning).

Per case and variant: finished runs, median time, PAR2 (unfinished = 2 x limit),
median learned clauses (cnf mode), CNF clauses, and the paired geometric-mean
time ratio against `off` over seeds where both finished.
"""
import json
import math
import statistics
import sys


def finished(row):
    return row["status"] in ("Sat", "Unsat", "placed", "infeasible")


def seconds(row):
    return row.get("solve_s") if row["mode"] == "cnf" else row["wall_s"]


def main(path):
    rows = json.load(open(path))
    cases = list(dict.fromkeys(r["case"] for r in rows))
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    cnf = rows[0]["mode"] == "cnf"
    head = "| case | variant | done | median s | PAR2 s | ratio vs off |"
    if cnf:
        head += " median learned | clauses | added |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for case in cases:
        by = {v: {r["seed"]: r for r in rows if r["case"] == case and r["variant"] == v} for v in variants}
        for v in variants:
            runs = list(by[v].values())
            if not runs:
                continue
            limit = runs[0]["limit_s"]
            done = [r for r in runs if finished(r)]
            med = statistics.median(seconds(r) for r in done) if done else float("nan")
            par2 = statistics.mean(seconds(r) if finished(r) else 2 * limit for r in runs)
            ratios = [
                seconds(r) / seconds(by["off"][s])
                for s, r in by[v].items()
                if s in by["off"] and finished(r) and finished(by["off"][s]) and seconds(by["off"][s]) > 0
            ]
            ratio = math.exp(statistics.mean(math.log(x) for x in ratios)) if ratios and v != "off" else None
            line = f"| {case} | {v} | {len(done)}/{len(runs)} | {med:.3f} | {par2:.2f} | " + (
                f"{ratio:.2f} (n={len(ratios)})" if ratio else "—") + " |"
            if cnf:
                learned = statistics.median(r["learned"] for r in runs)
                added = runs[0]["added"]
                line += f" {learned:.0f} | {runs[0]['clauses']} | {sum(added)} |"
            print(line)


if __name__ == "__main__":
    main(sys.argv[1])
