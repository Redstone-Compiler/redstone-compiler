#!/usr/bin/env python3
"""Build the cold Spec cells and checked truth tables for a ripple chain.

Requires the no-default-features release example spec_search and the Lean
anytime-check executable. A slice's bounds apply only to its own Spec box,
including input levers. They cannot be added to bound a stitched layout.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools/spec_search"))
from bench import BINARY, CHECKER, box_text, nbt_cells, require, validate


MAJORITY = """module majority(a,b,cin,carry);
  input a,b,cin;
  output carry;
  assign carry = (a & b) | (a & cin) | (b & cin);
endmodule
"""


def search(root, name, source, box, inputs, outputs, publication=None):
    """Invoke the checked CLI in a fresh directory. Bind every output by name."""
    if name == "majority":
        rtl = root / f"{name}.v"
        rtl.write_text(source)
        source = rtl
    case = dict(box=box, inputs=inputs, outputs=outputs, transitions=4 ** len(inputs))
    # Single-thread, all 256 restarts. The time cap is a safety limit.
    budget = dict(nodes=1000, ms=180000 if publication else 10000)
    out = root / name
    cmd = [BINARY, source, out, "--box", box_text(case), "--profile", "benchmark",
           "--nodes", str(budget["nodes"]), "--ms", str(budget["ms"]), "--check"]
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    result = json.loads((out / "result.json").read_text())
    cert = json.loads((out / "certificate.json").read_text())
    evidence = validate(out, case, budget)
    if publication:
        check_full(out, box, result, evidence, *publication)
    print(f"{name} Spec {box_text(case)} L={evidence['lower']} U={evidence['upper']} "
          f"pins={evidence['pins']} transitions={evidence['transitions']}", flush=True)
    return dict(zip((key for key, _ in result["outputs"]), cert["outputs"]))


def check_full(out, box, result, evidence, suffix, upper, rule):
    """Compare publication artifacts only after the independent cold search."""
    joint = result["settings"]["joint"]
    require(result["cover_blocks"] is None and joint["batch"] == 1
            and joint["attempts"] == 256 and joint["accepted"] > 0
            and joint["blocks"] == evidence["upper"] <= upper and evidence["pins"] == rule,
            "joint search regression")
    require(evidence["lower"] >= 18, "free-OR bound lost")
    base = ROOT / "test" / f"native-full-adder{suffix}"
    require(nbt_cells(out / "layout.nbt", box)
            == nbt_cells(base.with_suffix(".nbt"), box), "published cells changed")
    pins = json.loads(base.with_suffix(".outputs.json").read_text())
    require(pins == json.loads((out / "layout.outputs.json").read_text()), "published pins changed")

    if suffix:
        return

    # Reversing the outputs preserves the lower bound. Removing a lever
    # must still fail witness checking even when the lower bound is valid.
    cert = json.loads((out / "certificate.json").read_text())
    cert["outputs"].reverse()
    cert["fuel"] = 0
    cells = cert["witness"]["cells"]
    cells.remove(next(c for c in cells if c[3] >= 12))
    cert["witness"]["blocks"] = len(cells)
    bad = out / "missing-lever.json"
    bad.write_text(json.dumps(cert))
    replay = subprocess.run([CHECKER, bad], capture_output=True, text=True)
    require(replay.returncode == 1 and replay.stdout.splitlines()[:2] == ["L=18", "U=rejected"],
            "invalid full-adder witness or reversed bound mishandled")


def compose(half, combine):
    """Two half adders and an OR, with row index a + 2*b + 4*cin."""
    def bit(mask, row):
        return (mask >> row) & 1

    total = carry = 0
    for row in range(8):
        ab = row & 3
        second = bit(half["sum"], ab) | ((row >> 2) << 1)
        terms = bit(half["carry"], ab) | (bit(half["carry"], second) << 1)
        total |= bit(half["sum"], second) << row
        carry |= bit(combine["y"], terms) << row
    return dict(sum=total, carry=carry)


def build(root, width):
    require(width > 0, "expected a positive width")
    root.mkdir(parents=True, exist_ok=True)
    require(not any(root.iterdir()), "use an empty Spec output directory")
    ab = ["a", "b"]
    abc = [*ab, "cin"]
    box = [3, 6, 4]
    half = search(root, "half", "half_adder", [2, 3, 4], ab, [["carry", 8], ["sum", 6]])
    combine = search(root, "combine", "or2", [2, 4, 3], ab, [["y", 14]])
    majority = search(root, "majority", MAJORITY, box, abc, [["carry", 232]])
    outputs = [["carry", 232], ["sum", 150]]
    full = search(root, "full", "full_adder", [5, 5, 5], abc, outputs, ("", 38, "any"))
    for shape, upper, pins in [([4, 5, 6], 45, "phi"), ([6, 4, 5], 36, "any")]:
        suffix = "-" + "x".join(map(str, shape))
        other = search(root, "full" + suffix, "full_adder", shape, abc, outputs, (suffix, upper, pins))
        require(other == full, "box changed the full-adder relation")
    require(majority["carry"] == full["carry"] and compose(half, combine) == full,
            "Spec cell composition disagrees with full-adder relation")
    slices = [[cell["sum"], cell["carry"]]
              for cell in [half] + [full] * (width - 1)]
    (root / "spec.json").write_text(json.dumps(dict(width=width, slices=slices)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--width", type=int, default=8)
    args = parser.parse_args()
    build(args.outdir.resolve(), args.width)
