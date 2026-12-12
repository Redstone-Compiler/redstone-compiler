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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be 1..64")
    rows = targets.sync(True)
    lake = shutil.which("lake") or Path.home() / ".elan/bin/lake"
    subprocess.run([lake, "build", "spec-at-check"], cwd=ROOT / "formal", check=True)
    path = OUT / "shared.json"
    previous = json.loads(path.read_text()) if args.check else None
    result = []
    for row in rows:
        if not row["func"].startswith("adder") or not row["levers_off_solid"]:
            continue
        src = ROOT / row["lean"]["nbt"]
        dst = OUT / "shared" / src.relative_to(intervals.FIXTURES)
        if args.check:
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / src.name
                changes = mount.repair(src, copy, shared=True)
                for suffix in (".nbt", ".interface.json"):
                    if copy.with_suffix(suffix).read_bytes() != dst.with_suffix(suffix).read_bytes():
                        raise SystemExit(f"{dst.with_suffix(suffix)} differs")
        else:
            changes = mount.repair(src, dst, shared=True)
        edge = check_pairs(src, dst, changes, row["levers_off_solid"])
        res = intervals.assess(row, dst, args.workers, changes, "shared")
        res["boundary_levers"] = edge
        result.append(res)
    if not result or any(r["status"] != "PASS" for r in result):
        raise SystemExit("shared repair failed")
    if args.check:
        if intervals.stable(previous) != intervals.stable(dict(rows=result)):
            raise SystemExit("shared replay differs")
    else:
        path.write_text(json.dumps(dict(rows=result), indent=2) + "\n")


if __name__ == "__main__":
    main()
