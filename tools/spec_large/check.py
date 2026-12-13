"""Run the public CLI in a fresh directory, then test saved-file replay."""
import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
CLI = TARGET / "release/examples/spec_large"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(*args, failure=None):
    result = subprocess.run([CLI, *args], cwd=ROOT, text=True, capture_output=True)
    if failure:
        check(result.returncode and failure in result.stderr, (args, result.stderr))
        return None
    check(result.returncode == 0, (args, result.stderr))
    return json.loads(result.stdout)


def test_design(root, name, count):
    folder = root / name
    result = run(name, folder)
    check(result == json.loads((folder / "report.json").read_text()), "report mismatch")
    check(result["logical"]["exhaustive_cases"] == count, "logical coverage")
    physical = result["physical"]
    check(physical["status"] == "passed_walk" and physical["nbt_roundtrip"], "replay")
    path = physical["input_sequence"]
    check(len(path) == physical["drives"], "drive count")
    if name == "decoder":
        check(set(zip(path[::2], path[1::2])) == {
            (a, b) for a in range(16) for b in range(16)
        }, "missing ordered pair")
    else:
        check(all(bin(a ^ b).count("1") == 1 for a, b in zip(path, path[1:])), "switch walk")
        check(set(path).issuperset({0, 255 | (1 << 8), 128 | (255 << 8)}), "arithmetic boundaries")
        if name == "alu8":
            check({case >> 16 for case in path} == set(range(8)), "missing operation")
        else:
            check(result["instances"] == 8, "missing adder slice")
    # Replay the exact files shipped by the viewer. The CLI checks the
    # decoded world and pin map against fresh construction before driving it.
    for suffix in ["nbt", "outputs.json"]:
        shutil.copyfile(ROOT / "test/spec_large" / f"matrix-{name}.{suffix}",
                        folder / f"circuit.{suffix}")
    check(run(name, folder, "--replay")["physical"] == physical, "inconsistent second replay")
    print(f"{name} passed {count} logical cases and {len(path)} physical drives", flush=True)


def main():
    subprocess.run([
        "cargo", "build", "--release", "--offline", "--no-default-features",
        "--example", "spec_large"
    ], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="spec-large-", dir=TARGET) as temporary:
        root = Path(temporary)
        for name, count in [("decoder", 16), ("adder8", 65536), ("alu8", 524288)]:
            test_design(root, name, count)
        folder = root / "decoder"
        run("decoder", folder, failure="fresh output directory")
        custom = root / "cases.json"
        custom.write_text("[0, 3, 15, 7]")
        check(run("decoder", folder, "--replay", custom)["physical"]["drives"] == 4, "custom walk")
        # Exercise simultaneous transitions directly, with no intermediate
        # drives or reset. Both sequences previously caused torch burnout.
        for cases in [[0, 524287, 21930], [207118, 48742]]:
            custom.write_text(json.dumps(cases))
            replay = run("alu8", root / "alu8", "--replay", custom)["physical"]
            check(replay["input_sequence"] == cases, "ALU simultaneous drive sequence")
        custom.write_text("[16]")
        run("decoder", folder, "--replay", custom, failure="out-of-range")
        pins = folder / "interface.json"
        changed = json.loads(pins.read_text())
        changed["outputs"][0]["position"] = changed["outputs"][1]["position"]
        pins.write_text(json.dumps(changed))
        run("decoder", folder, "--replay", failure="physical pin map changed")
        (root / "adder8/circuit.nbt").write_bytes((folder / "circuit.nbt").read_bytes())
        run("adder8", root / "adder8", "--replay", failure="NBT differs")
    print("CLI replay and rejection checks passed")


if __name__ == "__main__":
    main()
