"""Verify the mapper's actual cells, carry composition and assembled NBT."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from . import at, spec_slices

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / os.environ.get("CARGO_TARGET_DIR", "target") / "release/examples"
LEAN = ROOT / "formal/.lake/build/bin"


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def verify(out, report):
    require(report["mapping"] == "spec-carry" and report["bits"] == 8, "unexpected mapping")
    require(report["blocks"] <= 1078 and report["volume"] <= 17 * 16 * 10, "carry regression")
    require(max(t for _, t in report["ticks"]) <= 80, "adder path delay regression")

    # Rebuild the half in an independent invocation of spec-search. The
    # certificate, physical witness, orientation before mirroring and masks
    # must agree with the ones used in this actual compilation.
    cells = out / "cells"
    spec_slices.build(cells, 8)
    for a, b in [("half.json", "certificate.json"), ("half.rcell", "layout.rcell")]:
        require((out / a).read_bytes() == (cells / "half" / b).read_bytes(), f"changed {a}")
    measured = json.loads((out / "carry.json").read_text())
    require(measured == json.loads((cells / "spec.json").read_text()), "wrong measured masks")
    subprocess.run([LEAN / "carry-check", out / "carry.json"], check=True)
    measured["slices"][4][1] ^= 1
    bad = out / "bad-carry.json"
    bad.write_text(json.dumps(measured))
    result = subprocess.run([LEAN / "carry-check", bad], capture_output=True, text=True)
    require(result.returncode == 1 and "REJECTED" in result.stderr, "corrupt carry accepted")

    at.check(out / "circuit.nbt")
    at.negative_tests()
    # Use the pre-existing adder regression CLI on the same file, including
    # independent settled clones, known failing pairs and twenty long walks.
    saved = out / "independent"
    saved.mkdir()
    shutil.copyfile(out / "circuit.nbt", saved / "adder.nbt")
    shutil.copyfile(out / "circuit.outputs.json", saved / "interface.json")
    subprocess.run([BIN / "adder_nbt", "--verify-only", "8", saved, "--exhaustive",
                    "--walk-steps", "5000"], stdout=subprocess.DEVNULL, check=True)
    check = json.loads((saved / "verification.json").read_text())
    require(check["static_cases"] == 65536 and check["sampled_walks"]["drives"] == 100000
            and check["sampled_walks"]["passed"] and check["blocks"] == report["blocks"],
            "incomplete arithmetic replay")

    # Verify the exact same saved-bundle contract on a smaller instance too.
    small = out / "small.v"
    small.write_text("""module renamed(a,b,sum);
  input [1:0] a,b; output [2:0] sum;
  assign sum = {1'b0,a} + {1'b0,b};
endmodule
""")
    dest = out / "small"
    cmd = [BIN / "auto_rtl", small, dest]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
    at.check(dest / "circuit.nbt")
    walk = out / "walk.json"
    walk.write_text("[0, 15, 7, 8, 0]")
    replay = [*cmd, "--replay", walk]
    require(json.loads(subprocess.check_output(replay))["additional_drives"] == 5, "walk skipped")
    for filename in ("carry.json", "half.json", "middle.rcell", "circuit.outputs.json", "circuit.nbt"):
        path = dest / filename
        data = path.read_bytes()
        path.write_bytes((out / "circuit.nbt").read_bytes())
        bad = subprocess.run(replay, capture_output=True, text=True)
        require(bad.returncode and "changed" in bad.stderr, f"{filename} tampering accepted")
        path.write_bytes(data)
