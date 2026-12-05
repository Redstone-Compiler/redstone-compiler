#!/usr/bin/env python3
"""Emit cumulative BCD decoder targets and verify all public bits at every stage."""
import argparse
import json
import re
from pathlib import Path

from minimize_decoder import MASKS


FINAL = Path(__file__).resolve().parents[2] / "test/alu_display/decoder_13_incremental.nor"
SEGMENTS = [f"seg_{index}" for index in range(7)]
# Digit 0, 1, 8, 9 and the six blank inputs already agree at the start.
ADDED_DIGITS = [7, 3, 2, 4, 5, 6]
GATE_COUNTS = [4, 5, 6, 8, 10, 11, 13]
CORRECT_BITS = [84, 94, 98, 100, 104, 107, 112]
INITIAL = [
    "emitter_1 emitter_7", "emitter_0", "emitter_0",
    "emitter_1 emitter_7", "emitter_1", "emitter_1 emitter_7", "emitter_7",
]

# Only listed public taps change. Internal devices and their physical sites
# can be chosen afresh by the native solver on each successive target.
TAP_CHANGES = [
    {0: "emitter_1 emitter_7 new_7", 1: "emitter_0 new_7", 2: "emitter_0 new_7"},
    {3: "emitter_1 emitter_7 new_3", 6: "emitter_7 new_3"},
    {2: "emitter_0 rest_3_to_7", 4: "emitter_1 only_2"},
    {0: "emitter_1 emitter_7 two_three_six_seven",
     5: "emitter_1 emitter_7 four_or_five", 6: "emitter_7 new_3 four_or_five"},
    {0: "emitter_1 emitter_7 two_three_six_seven only_5",
     1: "emitter_0 two_three_six_seven only_4", 3: "emitter_1 emitter_7 new_3 only_5"},
    # Use the complete checked-in circuit's seven final tap definitions.
]


def read_definitions():
    definitions = {}
    for name, op, operands in re.findall(r"(\w+)=(NOR|OR)\(([^)]*)\)", FINAL.read_text()):
        definitions[name] = op, operands.split(",")
    # This temporary torch is replaced by taps on its positive support later.
    definitions["new_7"] = "NOR", ["emitter_0", "digit_3"]
    return definitions


def make_stage(definitions, rows, probes=()):
    gates = dict(definitions)
    if rows < 16:
        taps = list(INITIAL)
        for changes in TAP_CHANGES[:rows - 10]:
            for i, inputs in changes.items():
                taps[i] = inputs
        for name, operands in zip(SEGMENTS, taps):
            gates[name] = "OR", operands.split()

    outputs = list(SEGMENTS)
    for probe in probes:
        if probe not in gates or probe in SEGMENTS:
            raise ValueError(f"unknown internal probe {probe}")
        name = "probe_" + probe
        gates[name] = "OR", [probe]
        outputs.append(name)

    # Emit reachable definitions in dependency order, including explicit probes.
    text = ["out(" + ",".join(outputs) + ");"]
    values = {f"digit_{i}": sum(((r >> i) & 1) << r for r in range(16)) for i in range(4)}
    nor = []

    def visit(name):
        if name in values:
            return
        op, terms = gates[name]
        merged = 0
        for term in terms:
            visit(term)
            merged |= values[term]
        values[name] = merged ^ (0xffff if op == "NOR" else 0)
        if op == "NOR":
            nor.append(name)
        text.append(f"{name}={op}({','.join(terms)});")

    for port in outputs:
        visit(port)
    measured = [sum(((values[p] >> r) & 1) << i for i, p in enumerate(SEGMENTS)) for r in range(16)]
    matching = [r for r, (a, b) in enumerate(zip(measured, MASKS)) if a == b]
    expected = {0, 1, 8, 9, *range(10, 16), *ADDED_DIGITS[:rows - 10]}
    correct_bits = sum(7 - bin(a ^ b).count("1") for a, b in zip(measured, MASKS))
    if set(matching) != expected or correct_bits != CORRECT_BITS[rows - 10]:
        raise ValueError(f"stage {rows} changed its public behavior")
    if not probes and len(nor) != GATE_COUNTS[rows - 10]:
        raise ValueError(f"stage {rows} changed its NOR count")
    return "\n".join(text) + "\n", dict(rows=matching, static_bits=correct_bits, logical_nor=nor,
                                      segments=measured, probes=list(probes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, choices=range(10, 17), help="write only this stage")
    parser.add_argument("--probe", action="append", default=[], help="retain this internal signal as a physical output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    definitions = read_definitions()
    manifest = {}
    for rows in [args.rows] if args.rows else range(10, 17):
        text, entry = make_stage(definitions, rows, args.probe)
        filename = f"stage-{rows}.nor"
        (args.output / filename).write_text(text)
        manifest[filename] = entry
        print(filename, len(entry["logical_nor"]), entry["static_bits"], entry["rows"])
    (args.output / "stages.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
