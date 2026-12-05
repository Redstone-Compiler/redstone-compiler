"""Generate monotone Boolean subtargets from the verified direct-cube decoder.

Each stage adds one detector. Native Exact chooses its physical realization.
All public bits are checked for every digit before writing a stage.
"""
import argparse
import itertools
import json
import re
from pathlib import Path

from minimize_decoder import MASKS

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "test/alu_display/decoder_13_torch.nor"


def generate(output, individual_links=False):
    definitions = {}
    for name, op, args in re.findall(r"(\w+)=(NOR|OR)\(([^)]*)\)", SOURCE.read_text()):
        definitions[name] = op, args.split(",")
    emitters = [name for name in definitions if name.startswith("emitter_")]
    ports = [f"seg_{i}" for i in range(7)]
    source_values = {
        f"digit_{i}": sum(((r >> i) & 1) << r for r in range(16))
        for i in range(4)
    }
    for name, (op, inputs) in definitions.items():
        merged = 0
        for source in inputs:
            merged |= source_values[source]
        source_values[name] = merged ^ (0xffff if op == "NOR" else 0)

    def describe(selected, enabled=None):
        functions = []
        port_inputs = {}
        for port in ports:
            inputs = [n for n in definitions[port][1] if n in selected
                      and (enabled is None or (n, port) in enabled)]
            if not inputs:
                return None
            port_inputs[port] = inputs
            f = 0
            for n in inputs:
                f |= source_values[n]
            functions.append(f)
        static = [sum(((f >> r) & 1) << i for i, f in enumerate(functions)) for r in range(16)]
        assert all((got & ~want) == 0 for got, want in zip(static, MASKS))
        rows = [r for r, (got, want) in enumerate(zip(static, MASKS)) if got == want]
        correct = sum(7 - bin(got ^ want).count("1") for got, want in zip(static, MASKS))
        used_inverters = {a for n in selected for a in definitions[n][1] if a.startswith("not_")}
        return rows, correct, len(selected) + len(used_inverters), port_inputs

    def score(selected):
        rows, correct, gates, _ = describe(selected)
        return len(rows), correct, -gates, tuple(sorted(selected))

    candidates = []
    for size in range(1, len(emitters) + 1):
        for group in itertools.combinations(emitters, size):
            if describe(group) is not None:
                candidates.append(frozenset(group))
        if candidates:
            break
    # Start with nonconstant electrical outputs and at least two different
    # real digits. Then add detectors without disturbing any correct bit.
    start_sets = [
        frozenset(group) for size in range(1, min(4, len(emitters) + 1))
        for group in itertools.combinations(emitters, size)
        if describe(group) and len([r for r in describe(group)[0] if r < 10]) >= 2
    ]
    sets = [max(start_sets or candidates, key=score)]
    while len(sets[-1]) < len(emitters):
        sets.append(max((sets[-1] | {n} for n in emitters if n not in sets[-1]), key=score))

    output.mkdir(parents=True, exist_ok=True)
    stages = [(f"detectors-{len(chosen)}", chosen, None, None) for chosen in sets]
    if individual_links:
        chosen = sets[0]
        enabled = {(n, p) for p in ports for n in definitions[p][1] if n in chosen}
        stages = [("step-00", chosen, enabled.copy(), None)]
        while len(chosen) < len(emitters):
            # Start by trying a detector that needs few new inputs or new
            # physical branches. Finding its emitter and routing its output are
            # separate native subproblems, each with the whole geometry open.
            used = set().union(*(set(definitions[n][1]) for n in chosen))
            def wiring_cost(n):
                pins = [p for p in ports if n in definitions[p][1]]
                return (len(set(definitions[n][1]) - used) + len(pins), len(pins), n)
            emitter = min(set(emitters) - chosen, key=wiring_cost)
            chosen = chosen | {emitter}
            stages.append((f"step-{len(stages):02}", chosen, enabled.copy(), emitter))
            for port in sorted(p for p in ports if emitter in definitions[p][1]):
                enabled.add((emitter, port))
                stages.append((f"step-{len(stages):02}", chosen, enabled.copy(), None))
    manifest = []
    for stem, chosen, enabled, probe in stages:
        rows, correct, gates, taps = describe(chosen, enabled)
        name = stem + ".nor"
        outputs = ports + (["probe_" + probe] if probe else [])
        lines = ["out(" + ",".join(outputs) + ");"]
        for n, (op, inputs) in definitions.items():
            if n in taps:
                inputs = taps[n]
            elif n not in chosen and not n.startswith("not_"):
                continue
            lines.append(f"{n}={op}({','.join(inputs)});")
        if probe:
            lines.append(f"probe_{probe}=OR({probe});")
        (output / name).write_text("\n".join(lines) + "\n")
        manifest.append(dict(file=name, emitters=sorted(chosen), probe=probe, logic_torches=gates,
                             matching_rows=rows, static_correct_bits=correct))
    assert manifest[-1]["static_correct_bits"] == 112
    (output / "stages.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--individual-links", action="store_true")
    args = parser.parse_args()
    for stage in generate(args.output, args.individual_links):
        print(stage["file"], stage["logic_torches"], stage["static_correct_bits"], stage["matching_rows"])
