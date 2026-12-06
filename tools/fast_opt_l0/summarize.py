#!/usr/bin/env python3
"""Summarise the L0 leaf manifest (target/l0/leaves19.txt) written by
fast_opt_l0_leaves: status counts, coverage of the job list, times and sizes."""
import re, sys, statistics as st

path = sys.argv[1] if len(sys.argv) > 1 else "target/l0/leaves19.txt"
total_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 7518
rows = {}
other = []
for line in open(path):
    if not line.startswith("L0_LEAF"):
        continue
    d = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
    status = line.split()[2]
    d["status"] = status
    if status == "VERIFIED":
        rows[d["job"]] = d
    else:
        other.append((d["job"], status))
open_jobs = sorted({j for j, _ in other} - set(rows))
f = lambda k: [float(r[k]) for r in rows.values()]
i = lambda k: [int(r[k]) for r in rows.values()]
heavy = [r for r in rows.values() if r.get("heavy") == "true"]
print(f"verified={len(rows)} of {total_jobs} not_verified_lines={len(other)} still_open={len(open_jobs)} {open_jobs[:20]}")
for k in ["solve_s", "convert_s", "check_s", "wall_s"]:
    v = f(k)
    print(f"{k}: sum={sum(v):.0f} median={st.median(v):.2f} max={max(v):.1f}")
for k in ["frat_bytes", "cnf_bytes", "lrat_bytes"]:
    v = i(k)
    print(f"{k}: sum={sum(v)/1e9:.2f} GB median={st.median(v)/1e6:.1f} MB max={max(v)/1e6:.0f} MB")
print(f"lrat_steps sum={sum(i('lrat_steps'))} hints sum={sum(i('hints'))}")
print(f"no_elim={sum(r['no_elim']=='true' for r in rows.values())} lazy>0={sum(int(r['lazy_clauses'])>0 for r in rows.values())} calls>1={sum(int(r['calls'])>1 for r in rows.values())}")
if heavy:
    v = [float(r["solve_s"]) for r in heavy]
    print(f"heavy verified={len(heavy)} solve sum={sum(v):.0f} max={max(v):.0f} lrat max={max(int(r['lrat_bytes']) for r in heavy)/1e6:.0f} MB frat max={max(int(r['frat_bytes']) for r in heavy)/1e9:.1f} GB check max={max(float(r['check_s']) for r in heavy):.1f}")
