"""Optional second repair. Put one support between two facing input levers."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import intervals
import mount
import nbt
import targets
from spec_at import ROOT, OUT

REPORT = ROOT / "docs/real_circuit_shared.json"


def check_pairs(src, dst, changes, count):
    by_mount = defaultdict(list)
    for change in changes:
        by_mount[change["new"]].append(change["lever"])
    if len(changes) != count or sum(c["added"] for c in changes) != len(by_mount):
        raise ValueError(f"{src}: expected one new block per pair")
    for q, pins in by_mount.items():
        if len(pins) != 2 or any(a+b != 2*c for a, b, c in zip(*pins, q)):
            raise ValueError(f"{src}: expected two opposite levers at {q}")

    def boundary(path):
        world = nbt.load(path)
        box = [(min(v), max(v)) for v in zip(*world)]
        levers = {p for p in world if world[p][0] == "switch"}
        return box, levers

    box, pins = boundary(src)
    if boundary(dst) != (box, pins):
        raise ValueError(f"{src}: extent or lever coordinates changed")
    return sum(x in box[0] or y in box[1] for x, y, _ in pins)


def repair(src, dst, check):
    if not check:
        return mount.repair(src, dst, shared=True)
    # A clean checkout has no witnesses. Re-create missing ones but still
    # catch damage to any existing NBT or interface before using it.
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / src.name
        changes = mount.repair(src, copy, shared=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".nbt", ".interface.json"):
            fresh, saved = copy.with_suffix(suffix), dst.with_suffix(suffix)
            if not saved.exists():
                shutil.copyfile(fresh, saved)
            elif fresh.read_bytes() != saved.read_bytes():
                raise SystemExit(f"DRIFT: {saved}")
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be 1..64")
    rows = [r for r in targets.sync(True)
            if r["func"].startswith("adder") and r["levers_off_solid"]]
    if args.check:
        previous = json.loads(REPORT.read_text())
        if [r["key"] for r in rows] != [r["key"] for r in previous["rows"]]:
            raise SystemExit(f"DRIFT: {REPORT} fixture list")
        for row, old in zip(rows, previous["rows"]):
            src = ROOT / row["lean"]["nbt"]
            if (intervals.digest(src) != old["source_sha256"]
                    or intervals.digest(src.with_suffix(".interface.json")) != old["interface_sha256"]):
                raise SystemExit(f"DRIFT: {row['key']} source or interface")
    lake = shutil.which("lake") or Path.home() / ".elan/bin/lake"
    subprocess.run([lake, "build", "spec-at-check"], cwd=ROOT / "formal", check=True)
    result = []
    for row in rows:
        src = ROOT / row["lean"]["nbt"]
        dst = OUT / "shared" / src.relative_to(intervals.FIXTURES)
        changes = repair(src, dst, args.check)
        edge = check_pairs(src, dst, changes, row["levers_off_solid"])
        res = intervals.assess(row, dst, args.workers, changes, "shared")
        res.update(source_nbt=row["lean"]["nbt"], source_sha256=intervals.digest(src),
                   boundary_levers=edge)
        result.append(res)
    if not result or any(r["status"] != "PASS" for r in result):
        raise SystemExit("shared repair failed")
    data = intervals.report(result)
    data["format"] = "redstone-compiler.spec-at-shared.v1"
    text = json.dumps(data, indent=2) + "\n"
    if args.check:
        if intervals.stable(previous) != intervals.stable(data):
            raise SystemExit(f"DRIFT: {REPORT}")
    else:
        REPORT.write_text(text)
    (OUT / "shared.json").write_text(text)
    print(len(result), "rows", REPORT)


if __name__ == "__main__":
    main()
