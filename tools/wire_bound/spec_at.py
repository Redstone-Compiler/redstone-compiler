"""Export the baseline LNS fixtures and exercise the compiled pinned checker."""

import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import nbt
from run import adder, decoder, full_adder

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "formal/.lake/build/bin/spec-at-check"
OUT = ROOT / "target/spec-at"
FIXTURES = (
    "fa-exopt-62", "fa-ex13x7-109", "dec-native-350",
    "pins-fixed/dec-matrix-2627", "pins-fixed/dec-voxel-2254",
    "pins-fixed/adder2-643",
)


def code(p):
    """Search.kindIdx. A repeater's direction is its input, opposite the wall mount."""
    name = p["Name"]
    props = p.get("Properties", {})
    if name in nbt.SOLIDS:
        return 1
    if name == "minecraft:redstone_wire":
        return 2
    if name == "minecraft:redstone_torch":
        return 3
    if name == "minecraft:lever" and props["face"] == "floor":
        return 12
    if name == "minecraft:repeater" and props.get("locked", "false") == "false":
        return {"south": 8, "north": 9, "west": 10, "east": 11}[props["facing"]]
    if name == "minecraft:redstone_wall_torch" or (
            name == "minecraft:lever" and props["face"] == "wall"):
        offset = {"north": 0, "south": 1, "east": 2, "west": 3}[props["facing"]]
        return (13 if name == "minecraft:lever" else 4) + offset
    if name == "minecraft:air":
        return 0
    raise ValueError(f"unsupported S0 block: {p}")


def index(size, pos):
    if not all(0 <= v < bound for v, bound in zip(pos, size)):
        raise ValueError(f"outside box: {pos}")
    x, y, z = pos
    return (x * size[1] + y) * size[2] + z


def export(base):
    reader = nbt._Reader(nbt._decompress(base.with_suffix(".nbt").read_bytes()))
    tag = reader.take(">b")
    reader.string()
    data = reader.payload(tag)
    sy, sz, sx = data["size"]
    size = [sx, sy, sz]
    kinds = [0] * (sx * sy * sz)
    seen = set()
    for entry in data["blocks"]:
        y, z, x = entry["pos"]
        i = index(size, (x, y, z))
        if i in seen or not 0 <= entry["state"] < len(data["palette"]):
            raise ValueError(f"bad block: {entry}")
        seen.add(i)
        kinds[i] = code(data["palette"][entry["state"]])
    interface = json.loads(base.with_suffix(".interface.json").read_text())
    if base.name.startswith("fa-"):
        ins, outs = full_adder()
    elif base.name.startswith("adder"):
        ins, outs = adder(2)
    else:
        ins, outs = decoder()
    inputs, outputs = {}, {}
    for pin in interface["inputs"]:
        pos, = pin["positions"]
        inputs[pin["name"]] = pos
    for pin in interface["outputs"]:
        outputs[pin["name"]] = pin["position"]
    if (set(inputs) != set(ins) or set(outputs) != set(outs)
            or len(interface["inputs"]) != len(ins) or len(interface["outputs"]) != len(outs)):
        raise ValueError(f"pin names differ: {base}")
    return dict(name=base.name, size=size, kinds=kinds, count=int(base.name.split("-")[-1]),
                inputs=[inputs[k] for k in ins], outputs=[outputs[k] for k in outs])


def verify(path, reject=None):
    result = subprocess.run([EXE, path], text=True, capture_output=True)
    msg = (result.stdout + result.stderr).strip()
    print(path.stem, msg, flush=True)
    if reject is None:
        if result.returncode or " PASS " not in msg:
            raise RuntimeError(f"expected acceptance: {path}")
    elif result.returncode != 1 or not msg.endswith("REJECT " + reject):
        raise RuntimeError(f"expected rejection ({reject}): {path}")


def mutants(path):
    c = json.loads(path.read_text())
    l = c["layout"]
    kinds, size = l["kinds"], l["size"]
    dust = kinds.index(2)
    output = index(size, l["outputs"][0])
    lever = index(size, l["inputs"][0])
    if kinds[dust - 1] != 1:
        raise ValueError("missing dust support")

    def reject(tag, reason):
        dest = OUT / f"{path.stem}-{tag}.json"
        dest.write_text(json.dumps(c))
        verify(dest, reason)

    # Adjust the count as well, so the support test is decisive.
    kinds[dust - 1] = 0
    l["count"] -= 1
    reject("no-support", "support")
    kinds[dust - 1] = 1
    l["count"] += 1
    row = c["rows"][0]
    for tag, i in [("output", output), ("hint", lever)]:
        old = row[i]
        row[i] = int(old == 0)
        reject(tag, "state")
        row[i] = old
    l["outputs"].reverse()
    reject("swap", "pin mismatch")
    l["outputs"].reverse()
    # An inert cell's hint must also use the canonical encoding.
    row[dust - 1] = 1
    reject("solid", "encoding")
    row[dust - 1] = 0
    c["stages"] = [0] * len(kinds)
    reject("stages", "stage")


def wrong_function():
    # Reverse a repeater on the 62-block adder. Regenerating the hints leaves
    # all eight states settled, but case 3 now shows sum=1 and cout=0.
    src = OUT / "wrong-function.layout.json"
    dest = OUT / "wrong-function.json"
    layout = json.loads((OUT / "fa-exopt-62.layout.json").read_text())
    i = index(layout["size"], (0, 1, 2))
    if layout["kinds"][i] != 10:
        raise ValueError("unexpected repeater")
    layout["kinds"][i] = 11
    src.write_text(json.dumps(layout))
    subprocess.run([EXE, "--generate", src, dest], check=True)
    verify(dest, "output")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FIXTURES:
        base = ROOT / "test/real_lns" / name
        src = OUT / (base.name + ".layout.json")
        dest = OUT / (base.name + ".json")
        src.write_text(json.dumps(export(base)))
        subprocess.run([EXE, "--generate", src, dest], check=True)
        negative = base.name.startswith("adder")
        verify(dest, "support" if negative else None)
        if not negative:
            mutants(dest)
    wrong_function()


if __name__ == "__main__":
    main()
