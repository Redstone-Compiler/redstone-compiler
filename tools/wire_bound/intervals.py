"""Regenerate and verify pinned intervals, or replay them with --check."""
import argparse
import concurrent.futures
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
from spec_at import ROOT, EXE, OUT, export

REPORT = ROOT / "docs/real_circuit_intervals.json"
FIXTURES = ROOT / "test/real_lns"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def part(blob, n, i):
    # Every worker sees the same immutable byte string. Capture per-child
    # peak RSS with wait4 so a compiler or previous test cannot inflate it.
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as out:
        src.write(blob)
        src.seek(0)
        with subprocess.Popen([EXE, "--part", str(n), str(i)], stdin=src, stdout=out) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0)
        text = out.read().decode()
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"part {i} failed ({proc.returncode}): {text}")
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return text, proc.returncode, rss


def validate(layout, workers, lower):
    domain = 1 << len(layout["inputs"])
    n = workers if domain > 16 else 1
    blob = json.dumps(layout, separators=(",", ":")).encode()
    histogram = [layout["kinds"].count(k) for k in range(17)]
    expected = sum(histogram[1:])
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        parts = list(pool.map(lambda i: part(blob, n, i), range(n)))
    metrics = dict(wall_ms=round((time.monotonic() - start) * 1000, 3),
                   workers=n, max_worker_rss_bytes=max(p[2] for p in parts))
    failures = []
    for i, (text, rc, _) in enumerate(parts):
        lines = text.splitlines()
        if not lines:
            raise RuntimeError("empty checker reply")
        if lines[0] != "REJECT pin mismatch":
            hist = json.dumps(histogram, separators=(",", ":"))
            if lines[0] != f"hist={hist} wire={lower} blocks={expected}":
                raise RuntimeError(f"Lean/Python disagreement: {lines[0]}")
        if rc == 1 and lines[-1].startswith("REJECT "):
            failures.append(lines[-1][7:])
        elif rc or lines[-1] != (f"PART {i}/{n} domain={domain}" if n > 1 else f"PASS cases={domain}"):
            raise RuntimeError(f"bad part {i}: {text}")
    for field in ("hint_ns", "row_ns", "sample"):
        match = re.search(rf"\b{field}=(\d+)", parts[0][0])
        if match:
            metrics[field] = int(match[1])
    if failures:
        reason = min(failures, key=lambda msg: int(re.search(r"first=(\d+)", msg)[1])
                     if "first=" in msg else -1)
    else:
        reason = None
    return dict(status="REJECT" if failures else "PASS", reason=reason,
                U=None if failures else expected, kinds=histogram, blocks=expected,
                domain=domain, measurement=metrics)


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
                                    "Mount changes do not preserve the original LNS strict contract.")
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
    return dict(format="redstone-compiler.spec-at-intervals.v1",
                theorem="RedstoneFormal.Spec.Pinned.checkStream_sound",
                lower="SpecWireInst.wire (hpwl+), per fixture",
                upper="checked block count, null on rejection",
                kinds="histogram indexed by Search.kindIdx, including air",
                trust=["structure NBT and interface conversion", "Lean JSON decoding and compiled execution",
                       "driver checks all parts of identical input", "S0 semantics, no game timing claim"],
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
