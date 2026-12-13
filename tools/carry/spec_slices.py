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
from bench import BINARY, box_text, require, validate


MAJORITY = """module majority(a,b,cin,carry);
  input a,b,cin;
  output carry;
  assign carry = (a & b) | (a & cin) | (b & cin);
endmodule
"""
FULL = """module full_adder(a,b,cin,sum,carry);
  input a,b,cin;
  output sum,carry;
  assign sum = a ^ b ^ cin;
  assign carry = (a & b) | ((a ^ b) & cin);
endmodule
"""


def search(root, name, source, box, inputs, outputs):
    """Invoke the checked CLI in a fresh directory. Bind every output by name."""
    if name in ("majority", "full"):
        rtl = root / f"{name}.v"
        rtl.write_text(source)
        source = rtl
    case = dict(box=box, inputs=inputs, outputs=outputs, transitions=4 ** len(inputs))
    # The full joint search may end with an open root and no placement.
    budget = dict(nodes=1000, ms=2000 if name == "full" else 10000)
    out = root / name
    cmd = [BINARY, source, out, "--box", box_text(case), "--profile", "benchmark",
           "--nodes", str(budget["nodes"]), "--ms", str(budget["ms"]), "--check"]
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    result = json.loads((out / "result.json").read_text())
    cert = json.loads((out / "certificate.json").read_text())
    if name == "full" and result["blocks_including_levers"] is None:
        require(result["status"] == "unknown" and result["check"] is True
                and result["engine"] == "spec_search" and result["model"] == "Spec"
                and result["seeded"] is False and result["inputs"] == inputs
                and result["outputs"] == outputs and result["box"] == box,
                "unexpected joint Spec result")
        masks = [mask for _, mask in outputs]
        require(cert["box"] == box and cert["inputs"] == len(inputs)
                and cert["outputs"] == masks and "witness" not in cert,
                "unexpected joint certificate")
        lower = int(result["checked_lower"])
        log = (out / "checker.log").read_text().splitlines()
        expected = f"ACCEPTED, instance box {box_text(case)}, n={len(inputs)}, outputs={masks},"
        require(len(log) == 2 and log[0] == f"L={lower}" and expected in log[1],
                "joint Spec result disagrees with checker")
        evidence = dict(lower=lower, upper=None, pins=None, transitions=0)
    else:
        # This also compares the physical witness, input permutation, RCELL
        # interface and exported NBT with the Lean-checked certificate.
        evidence = validate(out, case, budget)
    print(f"{name} Spec {box_text(case)} L={evidence['lower']} U={evidence['upper']} "
          f"pins={evidence['pins']} transitions={evidence['transitions']}", flush=True)
    return dict(zip((key for key, _ in result["outputs"]), cert["outputs"]))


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
    full = search(root, "full", FULL, box, abc, [["carry", 232], ["sum", 150]])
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
