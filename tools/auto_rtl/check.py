"""Regenerate public fixtures from RTL and run the independent Lean checker."""
import gzip
import json
import os
import sys
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools"))
from carry import check as carry_check

BIN = ROOT / os.environ.get("CARGO_TARGET_DIR", "target") / "release/examples"
LEAN = ROOT / "formal/.lake/build/bin/nor-check"
CASES = ROOT / "test/auto"


def run(*args, reject=None):
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    log = result.stdout + result.stderr
    if reject is not None:
        if not result.returncode or reject not in log:
            raise RuntimeError(f"expected {reject!r} from {args}\n{log}")
    elif result.returncode:
        raise RuntimeError(f"failed {args}\n{log}")
    return result.stdout


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def verify(rtl, out, name, storage=False):
    tool = BIN / ("auto_storage" if storage else "auto_rtl")
    report = json.loads(run(tool, rtl, out))
    for suffix in ["nbt", "outputs.json"]:
        path = out / f"circuit.{suffix}"
        fixture = CASES / f"auto-{name}.{suffix}"
        decode = gzip.decompress if suffix == "nbt" else json.loads
        check(decode(path.read_bytes()) == decode(fixture.read_bytes()), fixture)
    if name == "adder8":
        carry_check.verify(out, report)
    elif not storage:
        reference, mapped = out / "reference.json", out / "mapped.json"
        verdict = run(LEAN, reference, mapped)
        check(f"ACCEPTED {report['logic_cases']} assignments" in verdict, verdict)
        check(report["skew_allowance"] == 0, "published timing regression")
    print(name, report["blocks"], "blocks")


def negative_tests(rtl, out):
    tool = BIN / "auto_rtl"
    run(tool, rtl, out, "--replay")
    run(tool, rtl, out, reject="fresh output directory")
    walk = out / "bad-walk.json"
    walk.write_text("[16]")
    run(tool, rtl, out, "--replay", walk, reject="invalid replay sequence")
    for filename in ["mapped.json", "circuit.outputs.json", "circuit.nbt"]:
        path = out / filename
        saved = path.read_bytes()
        if filename == "mapped.json":
            plan = json.loads(saved)
            plan["outputs"][0][1] = 0
            path.write_text(json.dumps(plan))
            run(LEAN, out / "reference.json", path, reject="REJECTED")
        elif filename == "circuit.nbt":
            path.write_bytes((CASES / "auto-adder8.nbt").read_bytes())
        else:
            path.write_text("{}")
        run(tool, rtl, out, "--replay", reject="changed")
        path.write_bytes(saved)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        display = ROOT / "test/alu_display"
        digit = work / "digit.v"
        digit.write_text("\n".join((display / f).read_text() for f in
                                  ["bcd_to_7seg.v", "bcd_digit_to_7seg.v"]))
        verify(CASES / "adder8.v", work / "adder", "adder8")
        verify(digit, work / "decoder", "decoder")
        negative_tests(digit, work / "decoder")
        verify(ROOT / "examples/support/rtl/storage.v", work / "storage", "storage", True)
        verify(display / "alu8.v", work / "alu", "alu8")
