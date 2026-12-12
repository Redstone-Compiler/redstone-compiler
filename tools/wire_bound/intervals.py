"""Regenerate and verify pinned intervals, or replay them with --check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import mount
import nbt
import targets
from spec_at import ROOT, EXE, OUT, export, index

REPORT = ROOT / "docs/real_circuit_intervals.json"
FIXTURES = ROOT / "test/real_lns"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parallel(blob, n):
    # wait4 isolates this checker's peak RSS from the build and previous files.
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as out:
        src.write(blob)
        src.seek(0)
        with subprocess.Popen([EXE, "--parallel", str(n)], stdin=src, stdout=out) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0)
        text = out.read().decode()
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"checker failed ({proc.returncode}): {text}")
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return text, proc.returncode, rss


def verdict(text, rc, histogram, lower, domain, n):
    """A fragment or contradictory checker reply must never certify a layout."""
    lines = text.splitlines()
    if rc == 1 and lines == ["REJECT pin mismatch"]:
        return "pin mismatch"
    hist = json.dumps(histogram, separators=(",", ":"))
    header = f"hist={hist} wire={lower} blocks={sum(histogram[1:])}"
    if not lines or lines[0] != header:
        raise RuntimeError(f"Lean/Python disagreement: {text}")
    if rc == 1 and lines[-1].startswith("REJECT "):
        return lines[-1][7:]
    sample = domain > 16
    if (rc or len(lines) != 3 + int(sample) or lines[-1] != f"PASS cases={domain}"
            or (sample and not re.fullmatch(r"sample=\d+ hint_ns=\d+ row_ns=\d+", lines[1]))
            or not re.fullmatch(rf"workers={n} check_us=\d+ total_us=\d+", lines[-2])):
        raise RuntimeError(f"invalid checker reply: {text}")
    return None


def validate(layout, workers, lower):
    domain = 1 << len(layout["inputs"])
    n = workers if domain > 16 else 1
    blob = json.dumps(layout, separators=(",", ":")).encode()
    histogram = [layout["kinds"].count(k) for k in range(17)]
    expected = sum(histogram[1:])
    start = time.monotonic()
    text, rc, rss = parallel(blob, n)
    metrics = dict(wall_ms=round((time.monotonic() - start) * 1000, 3),
                   workers=n, process_rss_bytes=rss)
    reason = verdict(text, rc, histogram, lower, domain, n)
    for field in ("hint_ns", "row_ns", "sample"):
        match = re.search(rf"\b{field}=(\d+)", text)
        if match:
            metrics[field] = int(match[1])
    return dict(status="REJECT" if reason is not None else "PASS", reason=reason,
                U=None if reason is not None else expected, kinds=histogram, blocks=expected,
                domain=domain, measurement=metrics)


def mount_diagnostics(world, layout, changes):
    """Detect SwitchGap patterns from lean_differential_p1, independently of PASS."""
    # Search.kindIdx 8..11 encode the input side, not the supporting cell below.
    inputs = ((1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0))
    neighbors = inputs + ((0, 0, 1), (0, 0, -1))

    def step(p, d):
        return tuple(a + b for a, b in zip(p, d))

    readers = {}
    for p, (kind, direction) in world.items():
        if kind == "repeater":
            k = layout["kinds"][index(layout["size"], p)]
            if not 8 <= k <= 11:
                raise ValueError(f"repeater encoding mismatch at {p}")
            direction = inputs[k - 8]
        elif kind != "torch":
            continue
        readers.setdefault(step(p, direction), []).append(p)
    hits = []
    for p, (kind, direction) in world.items():
        if kind != "switch":
            continue
        for d in neighbors:
            q = step(p, d)
            if d == direction or world.get(q, (None,))[0] != "solid":
                continue
            for r in readers.get(q, ()):
                hits.append(dict(lever=p, solid=q, reader=r, kind=world[r][0]))
    for change in changes or ():
        if change["added"]:
            q = tuple(change["new"])
            around = (step(q, d) for d in neighbors)
            change["adjacent_dust"] = [p for p in around if world.get(p, (None,))[0] == "dust"]
            change["readers"] = readers.get(q, [])
    return dict(switch_gap=hits, rust_lean_divergence_risk=bool(hits))


def assess(r, path, workers, changes=None, variant=None):
    key = r["key"]
    variant = variant or ("mounted" if changes else "original")
    result = dict(key=key, circuit=Path(key).name.rsplit("-", 1)[0],
                  source_contract=key.split("/")[0] if "/" in key else "free",
                  instance=r["lean_name"], L=r["hpwl_sup"], variant=variant,
                  nbt=str(path.relative_to(ROOT)), sha256=digest(path),
                  interface_sha256=digest(path.with_suffix(".interface.json")))
    if changes:
        result.update(changes=changes, added=sum(c["added"] for c in changes),
                      contract_note="SpecAtK with unchanged pin coordinates and unspecified repaired lever sides. "
                                    "Mount changes do not preserve the original LNS fixed or strict contracts.")
    try:
        layout = export(path.with_suffix(""))
    except ValueError as e:
        if str(e).startswith("unsupported S0 block:"):
            return dict(result, status="REJECT", U=None, reason="outside-fragment: " + str(e))
        raise
    layout.update(name=key, count=r["blocks_in_nbt"] + result.get("added", 0))
    if int(key.rsplit("-", 1)[1]) != r["blocks_in_nbt"]:
        raise ValueError(f"{key}: count disagrees with filename")
    sx, sy, _ = layout["size"]
    result["phiPins_nbt_box"] = all(x in (0, sx-1) or y in (0, sy-1) for x, y, _ in layout["inputs"])
    world = nbt.load(path)
    result.update(mount_diagnostics(world, layout, changes))
    if changes:
        src = ROOT / r["lean"]["nbt"]
        before = {p for p, (kind, _) in nbt.load(src).items() if kind == "switch"}
        after = {p for p, (kind, _) in world.items() if kind == "switch"}
        if before != after or digest(src.with_suffix(".interface.json")) != result["interface_sha256"]:
            raise ValueError(f"{key}: pin coordinates or interface changed during repair")
    faces = [set((min(v), max(v))) for v in zip(*world)]
    result["phiPins_occupied_box"] = all(x in faces[0] or y in faces[1] for x, y, _ in layout["inputs"])
    dest = OUT / variant / (key + ".layout.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(layout))
    result.update(validate(layout, workers, result["L"]))
    print(key, result["variant"], result["status"], result["reason"] or result["U"],
          result["measurement"]["wall_ms"], "ms", flush=True)
    return result


def run(rows, workers):
    results = []
    # Report local experiments explicitly. In an archive without Git the
    # source hashes are still available, but provenance cannot be established.
    git = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain=v1",
                          "--untracked-files=all", "--", "test/real_lns"],
                         cwd=ROOT, capture_output=True, text=True, check=False)
    dirty = {line[3:] for line in git.stdout.splitlines()}
    for r in rows:
        path = ROOT / r["lean"]["nbt"]
        pending = git.returncode != 0 or bool({r["lean"]["nbt"], r["lean"]["pins_src"]} & dirty)
        original = assess(r, path, workers)
        if pending:
            original["source_status"] = "uncommitted" if not git.returncode else "unknown"
        results.append(original)
        if (r["func"].startswith("adder") and r["levers_off_solid"]
                and (original["reason"] or "").startswith("support-")):
            dest = OUT / "mounted" / path.relative_to(FIXTURES)
            changes = mount.repair(path, dest)
            if len(changes) != r["levers_off_solid"]:
                raise RuntimeError(f"mount count differs: {path}")
            mounted = assess(r, dest, workers, changes)
            if pending:
                mounted["source_status"] = original["source_status"]
            results.append(mounted)
    return report(results)


def report(results):
    return dict(format="redstone-compiler.spec-at-intervals.v2",
                theorem="RedstoneFormal.Spec.Pinned.checkParallel_sound",
                lower="SpecWireInst.wire (hpwl+), per fixture",
                upper="checked block count, null on rejection",
                kinds="histogram indexed by Search.kindIdx, including air",
                trust=["structure NBT and interface conversion", "Lean JSON decoding and compiled execution",
                       "S0 semantics, no game timing claim"],
                rows=results)


def stable(data):
    # JSON roundtrip normalizes tuples. Resource readings vary between runs.
    data = json.loads(json.dumps(data))
    for row in data["rows"]:
        row.pop("measurement", None)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.workers <= 64:
        ap.error("--workers must be 1..64")
    rows = targets.sync(args.check)
    lake = shutil.which("lake") or Path.home()/".elan/bin/lake"
    subprocess.run([lake, "build", "spec-at-check"], cwd=ROOT / "formal", check=True)
    data = run(rows, args.workers)
    if args.check:
        if stable(json.loads(REPORT.read_text())) != stable(data):
            raise SystemExit(f"DRIFT: {REPORT}")
    else:
        REPORT.write_text(json.dumps(data, indent=2) + "\n")
    print(len(data["rows"]), "rows", REPORT)


if __name__ == "__main__":
    main()
