"""Run Lean's pinned S0 checker on a generated adder NBT and its named pins.

Build with (cd formal && lake build spec-at-check). The pins define the
interface for the reported wire bound. Dynamic behavior needs separate replay.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools/wire_bound"))
import nbt
from spec_at import EXE, code, index


def ordered(pins, names, size):
    table = {p["name"]: p["position"] for p in pins}
    if len(pins) != len(names) or set(table) != set(names):
        raise ValueError(f"expected each named pin exactly once {names}")
    for pos in table.values():
        if len(pos) != 3 or any(type(x) is not int for x in pos):
            raise ValueError(f"malformed position {pos}")
        index(size, pos)
    return [table[name] for name in names]


def layout(path):
    reader = nbt._Reader(nbt._decompress(path.read_bytes()))
    tag = reader.take(">b")
    reader.string()
    data = reader.payload(tag)
    sy, sz, sx = data["size"]
    size = [sx, sy, sz]
    if min(size) < 1:
        raise ValueError(f"invalid dimensions {size}")
    kinds = [0] * (sx * sy * sz)
    seen = set()
    for entry in data["blocks"]:
        y, z, x = entry["pos"]
        i = index(size, (x, y, z))
        if i in seen or not 0 <= entry["state"] < len(data["palette"]):
            raise ValueError(f"bad block {entry}")
        seen.add(i)
        kinds[i] = code(data["palette"][entry["state"]])
    pins = json.loads(path.with_suffix(".outputs.json").read_text())
    bits = len(pins["inputs"]) // 2
    if not 1 <= bits <= 8:
        raise ValueError("expected a 1 to 8 bit unsigned adder")
    ins = [f"{port}_{i}" for port in ("a", "b") for i in range(bits)]
    outs = [f"sum_{i}" for i in range(bits + 1)]
    return bits, dict(name=path.stem, size=size, kinds=kinds,
                      count=sum(k != 0 for k in kinds),
                      inputs=ordered(pins["inputs"], ins, size),
                      outputs=ordered(pins["outputs"], outs, size))


def check(path):
    bits, record = layout(path)
    workers = min(8, os.cpu_count() or 1, 4**bits)
    result = subprocess.run([EXE, "--carry", str(bits), str(workers)],
                            input=json.dumps(record), text=True, capture_output=True)
    verdict = f"PASS cases={4**bits}"
    if result.returncode or not result.stdout.rstrip().endswith(verdict):
        raise RuntimeError(f"{path} failed pinned S0 check\n{result.stdout}{result.stderr}")
    print(path, result.stdout.strip(), sep="\n")


def negative_tests():
    """Keep the legacy target registry closed and reject misleading carry metadata."""
    bits, record = layout(ROOT / "test/alu_display/nbt/alu-display-adder2-exact-chain.nbt")
    args = ["--carry", str(bits), "2"]

    def reject(reason, flags):
        result = subprocess.run([EXE, *flags], input=json.dumps(record),
                                text=True, capture_output=True)
        if result.returncode != 1 or f"REJECT {reason}" not in result.stdout:
            raise RuntimeError(f"expected {reason} rejection\n{result.stdout}{result.stderr}")

    reject("unknown target", ["--parallel", "2"])
    record["outputs"].reverse()
    reject("output", args)
    record["outputs"].reverse()
    record["count"] += 1
    reject("count", args)
    record["count"] -= 1
    record["inputs"].pop()
    reject("pin mismatch", args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nbt", type=Path)
    check(parser.parse_args().nbt)
