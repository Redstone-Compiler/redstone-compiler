#!/usr/bin/env python3
"""Summarize target/census/real-circuits-census.json (block_census.rs) into
Markdown tables and a short machine-readable summary.

usage: summarize.py CENSUS_JSON [SUMMARY_JSON [GREEDY_JSON]]
"""
import json
import sys

BUCKETS = ["io", "logic", "duplicate_logic", "wire", "repeater_transport",
           "repeater_isolation", "support", "junk"]
ROLE_GROUPS = [
    ("levers+mounts", ["lever", "input_pin", "lever_mount"]),
    ("outputs", ["output"]),
    ("torch NOR", ["torch_nor"]),
    ("torch NOT", ["torch_not"]),
    ("torch copy", ["torch_copy"]),
    ("torch const", ["torch_const"]),
    ("rep refresh", ["repeater_refresh"]),
    ("rep redundant", ["repeater_redundant"]),
    ("rep diode", ["repeater_diode", "repeater_unstable"]),
    ("dust OR", ["dust_or"]),
    ("dust OR carry", ["dust_or_carry"]),
    ("dust wire", ["dust_wire"]),
    ("dust dead", ["dust_dead", "dust_const"]),
    ("solid gate", ["solid_gate"]),
    ("solid carrier", ["solid_carrier"]),
    ("solid support", ["solid_support"]),
    ("solid unused", ["solid_unused", "other"]),
]

# Best known cell sizes (blocks, levers included) used for the logic floor.
FA_BEST = 63   # test/full-adder-exact-optimized-2x8x8 (Exact, not proved optimal)
HA_BEST = 18   # merged-mode half adder, haM18_certified (docs/survivor_witness.md)
NOR_GATE = 2   # torch + its block per NOR gate (NOR2 optimum 4 = 2 levers + 2)


def logic_floor(c):
    fam, n = c["family"], c["inputs"]
    if fam in ("full_adder", "full_adder_tile"):
        return FA_BEST, "FA best 63"
    if fam == "adder2":
        return HA_BEST + FA_BEST - 1, "HA 18 + FA 63 - 1 internal carry lever"
    if fam == "adder4_chain":
        return 4 * FA_BEST - 3, "4 FA 63 - 3 internal carry levers"
    if fam == "adder8":
        return HA_BEST + 7 * FA_BEST - 7, "HA 18 + 7 FA 63 - 7 internal carry levers"
    if fam == "bcd_decoder":
        return 4 + NOR_GATE * 24, "4 levers + 24 flattened NOR x (torch + block)"
    if fam == "mux4":
        return None, "-"
    return None, "-"


def main():
    data = json.load(open(sys.argv[1]))
    rows = [c for c in data["circuits"] if "error" not in c]
    errs = [c for c in data["circuits"] if "error" in c]
    out = []
    out.append("| circuit | blocks | bbox | inputs | cases | L (Lean thm, Rust) | L (+argued) | U/L | U/L argued | logic floor | U/floor |")
    out.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in rows:
        fl, _ = logic_floor(c)
        out.append("| {} | {} | {} | {} | {} | {} | {} | {:.1f} | {:.1f} | {} | {} |".format(
            c["name"], c["blocks"], "x".join(map(str, c["bbox"])), c["inputs"], c["cases"],
            c["L"], c["L_argued"], c["U_over_L"], c["U_over_L_argued"],
            fl if fl else "-", "{:.1f}".format(c["blocks"] / fl) if fl else "-"))
    out.append("")
    out.append("| circuit | " + " | ".join(BUCKETS) + " |")
    out.append("|---|" + "---:|" * len(BUCKETS))
    for c in rows:
        out.append("| {} | ".format(c["name"]) + " | ".join(
            "{} ({:.1f}%)".format(c["buckets"][b]["count"], c["buckets"][b]["pct"]) for b in BUCKETS) + " |")
    out.append("")
    out.append("| circuit | " + " | ".join(g for g, _ in ROLE_GROUPS) + " |")
    out.append("|---|" + "---:|" * len(ROLE_GROUPS))
    for c in rows:
        cells = []
        for _, keys in ROLE_GROUPS:
            k = sum(c["roles"][r]["count"] for r in keys)
            cells.append("{} ({:.1f})".format(k, 100.0 * k / c["blocks"]))
        out.append("| {} | ".format(c["name"]) + " | ".join(cells) + " |")
    out.append("")
    out.append("| circuit | d | M | L levers+M+1 | best block_bound (Lean mirror) | canonical N / restriction | distinct torch fns | distinct OR fns | gate blocks | core logic | rep delay>1 | mismatches | burned |")
    out.append("|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in rows:
        lb = c["lower_bounds"]
        bb = lb.get("block_bound_best")
        bbs = "{} (N={}, {}) on {}".format(bb["bound"]["value"], bb["bound"]["N"],
                                         "complete" if bb["bound"]["complete"] else "capped",
                                         bb["outputs"]) if bb else "n > 6"
        rb = lb.get("restricted_best")
        rbs = "{}: {}".format(rb["restriction"], rb["value"]) if rb else "-"
        out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            c["name"], lb["markov_decreases"], lb["markov_torch_bound"], lb["L_proved_terms"], bbs, rbs,
            c["distinct_torch_functions"], c["distinct_or_functions"], c["gate_blocks"],
            c["core_logic_estimate"], c["repeaters_delay_gt1"], c["case_output_mismatches"],
            c["torches_burned_out_after_walk"]))
    for e in errs:
        out.append("")
        out.append("ERROR {}: {}".format(e["name"], e["error"][:300]))
    print("\n".join(out))
    greedy = {}
    if len(sys.argv) > 3:
        for g in json.load(open(sys.argv[3]))["circuits"]:
            greedy[g["name"]] = g
    if len(sys.argv) > 2:
        summary = {
            "format": "real-circuits-census-summary/1",
            "source": "src/transform/place_and_route/local_placer/exact/block_census.rs; docs/real_circuit_census.md",
            "notes": {
                "L": "max(levers + Markov torch bound + 1 solid, block_bound on any output subset); Lean theorems, values computed in Rust (state-capped searches are still sound)",
                "L_argued": "adds the closure-canonical N search (argued equal to minGatesUpTo) and, above 6 inputs, the restriction argument (not in Lean)",
                "U": "blocks of the stored verified layout (any box)",
                "roles": "heuristic where documented (repeater counterfactual, function-equality classes)",
            },
            "circuits": [{
                "name": c["name"], "family": c["family"], "source": c["source"],
                "U": c["blocks"], "bbox": c["bbox"], "inputs": c["inputs"],
                "L": c["L"], "L_argued": c["L_argued"],
                "U_over_L": round(c["U_over_L"], 2), "U_over_L_argued": round(c["U_over_L_argued"], 2),
                "logic_floor": logic_floor(c)[0],
                "buckets_pct": {b: c["buckets"][b]["pct"] for b in BUCKETS},
                "roles": {k: v["count"] for k, v in c["roles"].items() if v["count"]},
                "distinct_torch_functions": c["distinct_torch_functions"],
                "distinct_or_functions": c["distinct_or_functions"],
                "lever_on_solid": c["roles"]["lever_mount"]["count"] > 0,
                "greedy_pruned": ({
                    "after": greedy[c["name"]]["after"],
                    "removed_by_role": greedy[c["name"]]["removed_by_role"],
                    "nbt": greedy[c["name"]]["nbt"],
                    "checks": "simulator: every case (Gray walk) after NBT reload; every ordered transition from a fresh settle when inputs <= 6; not a Spec witness check",
                    "all_ordered_transitions_ok": greedy[c["name"]].get("all_ordered_transitions_ok_after"),
                } if c["name"] in greedy else None),
            } for c in rows],
        }
        json.dump(summary, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
