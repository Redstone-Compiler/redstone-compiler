#!/usr/bin/env python3
"""Minimize a BCD decoder whose output taps OR shared primary-literal cubes."""
import argparse
from functools import reduce
from itertools import combinations
from operator import and_, or_
from pathlib import Path

from minimize_decoder import MASKS


def output_inputs(rows, ports, selected):
    """Cover each segment's rows with as few input branches as possible."""
    fanins = []
    for segment in range(7):
        expected = sum(1 << r for r, mask in enumerate(MASKS) if mask & (1 << segment))
        eligible = [i for i in selected if ports[i] & (1 << segment)]
        cover = next(subset for size in range(1, len(eligible) + 1)
                     for subset in combinations(eligible, size)
                     if reduce(or_, (rows[i] for i in subset), 0) == expected)
        fanins.append(cover)
    return fanins


def synthesize():
    # care marks the bits tested by a product. high marks required ones.
    # NOR takes mismatching literals, so every bit in high needs an inverter.
    cubes, rows, ports, covers = [], [], [], []
    for care in range(1, 16):
        for high in range(16):
            if high & ~care:
                continue
            digits = [r for r in range(16) if r & care == high]
            common = reduce(and_, (MASKS[r] for r in digits))
            if not common:
                continue
            cubes.append((care, high))
            rows.append(sum(1 << r for r in digits))
            ports.append(common)
            covers.append(sum(common << (7 * r) for r in digits))
    demand = sum(mask << (7 * r) for r, mask in enumerate(MASKS))
    candidates = {bit: [i for i, cover in enumerate(covers) if cover & (1 << bit)]
                  for bit in range(7 * len(MASKS)) if demand & (1 << bit)}
    # All useful cubes for this table need at least two literals. In
    # particular no raw input or single inverted input can drive a segment.
    assert all(care & (care - 1) for care, _ in cubes)
    best_cost = (len(cubes) + 5, 0)
    best_net = None
    seen = set()

    def search(remaining, inverted, selected):
        nonlocal best_cost, best_net
        if selected in seen:
            return
        seen.add(selected)
        count = len(selected) + bin(inverted).count("1")
        if not remaining:
            fanins = output_inputs(rows, ports, sorted(selected))
            branches = bin(inverted).count("1") + sum(bin(cubes[i][0]).count("1") for i in selected)
            cost = count, branches + sum(map(len, fanins))
            if cost < best_cost:
                best_cost = cost
                best_net = inverted, sorted(selected), fanins
            return
        if count >= best_cost[0]:
            return
        # Every completion must choose a cube for this still-uncovered entry.
        bit = min((bit for bit in candidates if remaining & (1 << bit)),
                  key=lambda bit: len(candidates[bit]))
        for i in candidates[bit]:
            search(remaining & ~covers[i], inverted | cubes[i][1], selected | {i})

    search(demand, 0, frozenset())
    inverted, selected, fanins = best_net
    names = {i: f"emitter_{j}" for j, i in enumerate(selected)}
    lines = ["out(" + ",".join(f"seg_{i}" for i in range(7)) + ")"]
    for bit in range(4):
        if inverted & (1 << bit):
            lines.append(f"not_{bit}=NOR(digit_{bit})")
    for i in selected:
        care, high = cubes[i]
        inputs = [(f"not_{b}" if high & (1 << b) else f"digit_{b}")
                  for b in range(4) if care & (1 << b)]
        lines.append(f"{names[i]}=NOR({','.join(inputs)})")
    for s, chosen in enumerate(fanins):
        lines.append(f"seg_{s}=OR({','.join(names[i] for i in chosen)})")
    return ";\n".join(lines) + ";\n", best_cost


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    netlist, (torches, pins) = synthesize()
    args.output.write_text(netlist)
    print(f"{torches} logical torches, {pins} total NOR/OR input pins")
