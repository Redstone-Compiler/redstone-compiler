"""Start in an empty directory, then check replay and artifact binding."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / os.environ.get("CARGO_TARGET_DIR", "target") / "release/examples/spec_adder4"
RTL = ROOT / "examples/support/rtl/adder4.v"


def run(work, *args, reject=None):
    result = subprocess.run([BIN, RTL, "out", *args], cwd=work, text=True, capture_output=True)
    if reject:
        if result.returncode == 0 or reject not in result.stderr:
            raise RuntimeError(f"expected {reject!r}, got {result.stderr}")
        return
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def check(work, opposite):
    flags = ["--opposite"] if opposite else []
    name = "native-adder4-opposite" if opposite else "native-adder4"
    report = run(work, *flags)
    out = work / "out"
    if json.loads((out / "result.json").read_text()) != report:
        raise RuntimeError("saved report mismatch")
    checked = report["verified"]
    coverage = {"static_cases": 256, "lean_pinned_cases": 256,
                "nbt_transitions": 65536, "continuous_drives": 100000}
    if any(checked.get(k) != v for k, v in coverage.items()):
        raise RuntimeError("incomplete coverage")
    if opposite and checked.get("opposite_faces") != {
            "input_x": 0, "output_x": 11, "pitch": 5, "repeater_cases": 256}:
        raise RuntimeError("missing opposite-face or external connection checks")
    if run(work, *flags, "--replay") != checked:
        raise RuntimeError("replay mismatch")
    run(work, *flags, reject="fresh output directory")
    other = [] if opposite else ["--opposite"]
    run(work, *other, "--replay", reject="changed mapped.json")
    for ext in ("outputs.json", "nbt"):
        actual = (out / f"layout.{ext}").read_bytes()
        published = (ROOT / f"test/{name}.{ext}").read_bytes()
        decode = gzip.decompress if ext == "nbt" else json.loads
        if decode(actual) != decode(published):
            raise RuntimeError(f"changed {ext}")
    for name, reason in (("mapped.json", "changed mapped.json"),
                         ("layout.outputs.json", "pin metadata differs"),
                         ("layout.nbt", "saved NBT differs")):
        path = out / name
        original = path.read_bytes()
        # Substitute another valid NBT to exercise the semantic comparison.
        path.write_bytes((ROOT / "test/native-xor2.nbt").read_bytes()
                         if name.endswith(".nbt") else b"{}")
        run(work, *flags, "--replay", reject=reason)
        path.write_bytes(original)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    for fixed in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp), fixed)
