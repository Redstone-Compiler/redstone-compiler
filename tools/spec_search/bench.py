#!/usr/bin/env python3
"""Run the cold Spec benchmark with the prebuilt CLI and compiled Lean checker."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("baseline.json")
TARGET = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
BINARY = TARGET / "release/examples/spec_search"
CHECKER = ROOT / "formal/.lake/build/bin/anytime-check"

# Use the same structure NBT decoder and Search.kindIdx mapping as the pinned checks.
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools/wire_bound"))
import nbt
from spec_at import code, index


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def box_text(case):
    return "x".join(map(str, case["box"]))


def nbt_cells(path, box):
    reader = nbt._Reader(nbt._decompress(path.read_bytes()))
    tag = reader.take(">b")
    reader.string()
    data = reader.payload(tag)
    sy, sz, sx = data["size"]
    require([sx, sy, sz] == box, "NBT box changed")
    cells = {}
    for block in data["blocks"]:
        y, z, x = block["pos"]
        pos = (x, y, z)
        index(box, pos)  # checks bounds
        state = block["state"]
        require(pos not in cells and 0 <= state < len(data["palette"]), f"bad block {block}")
        cells[pos] = code(data["palette"][state])
    return {p: k for p, k in cells.items() if k}


def check_layout(directory, case, witness, upper):
    cells = nbt_cells(directory / "layout.nbt", case["box"])
    require(len(cells) == witness["blocks"] == upper, "witness block count mismatch")
    require(sorted(witness["cells"]) == sorted([*p, k] for p, k in cells.items()),
            "NBT and witness differ in position, block kind or direction")

    interface = json.loads((directory / "layout.outputs.json").read_text())
    require(interface["format"] == "redstone-compiler.outputs.v1", "missing pin interface")
    positions = {}
    rcell = (directory / "layout.rcell").read_text()
    for side, labels in (("inputs", case["inputs"]), ("outputs", [s for s, _ in case["outputs"]])):
        endpoints = interface[side]
        require(sorted(p["name"] for p in endpoints) == sorted(labels), f"wrong {side} labels")
        for pin in endpoints:
            name, pos = pin["name"], tuple(pin["position"])
            require(name not in positions and pos not in positions.values(), "duplicate pin")
            positions[name] = pos
            if side == "outputs":
                require(2 <= cells.get(pos, 0) <= 11, f"invalid output probe {name}")
        declared = re.findall(rf'^\s*{side[:-1]} "([^"]+)" at (\[[^\]]+\])', rcell, re.M)
        require(sorted((n, tuple(json.loads(p))) for n, p in declared)
                == sorted((n, positions[n]) for n in labels), f"RCELL {side} mismatch")

    # Lean enumerates switches in x, y, z order (z fastest). Input i reads bit i.
    levers = sorted(p for p, k in cells.items() if 12 <= k <= 16)
    require(sorted(witness["sigma"]) == list(range(len(case["inputs"]))), "invalid sigma")
    require(levers == [positions[case["inputs"][i]] for i in witness["sigma"]],
            "lever positions inconsistent with input labels and sigma")
    sx, sy, _ = case["box"]
    boundary = all(x in (0, sx - 1) or y in (0, sy - 1) for x, y, _ in levers)
    require(witness["pins"] == ("phi" if boundary else "any"), "wrong witness pin rule")
    identity = [sorted(witness["cells"]), witness["sigma"], positions]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def validate(directory, case, budget):
    result = json.loads((directory / "result.json").read_text())
    cert = json.loads((directory / "certificate.json").read_text())
    require(result["engine"] == "spec_search" and result["model"] == "Spec"
            and result["seeded"] is False, "expected cold Spec search")
    config, tree = result["settings"]["config"], result["settings"]["tree"]
    require(config["profile"] == "benchmark" and config["time_ms"] == budget["ms"]
            and config["max_nodes"] == budget["nodes"] and config["geo_certificate"] is None,
            "unexpected benchmark configuration")
    require(tree["threads"] == 1 and tree["lns"] is False and tree["embed"] is False,
            "expected single-thread search without background workers")
    require(result["check"] is True and result["geo_lower"] is None
            and result["tree_lower"] == result["checked_lower"], "expected checked tree bound")
    for field in ("box", "inputs", "outputs"):
        require(result[field] == case[field], f"changed {field}: {result[field]}")
    n = len(case["inputs"])
    masks = [m for _, m in case["outputs"]]
    require(cert["format"] == "anytime-search-tree/1" and cert["box"] == case["box"]
            and cert["inputs"] == n and cert["outputs"] == masks, "wrong certificate instance")
    upper = result["blocks_including_levers"]
    require(type(upper) is int and upper > 0, "missing witness")
    lower = int(result["checked_lower"])
    require(0 <= lower <= upper, "inconsistent bounds")
    require(result["status"] == ("optimal" if lower == upper else "feasible"), "wrong status")
    require(result["nbt_transitions"] == case["transitions"] == 4 ** n, "incomplete transitions")
    require(1 <= result["nodes"] <= budget["nodes"], "search node budget exceeded")
    witness = cert["witness"]
    digest = check_layout(directory, case, witness, upper)
    pins = witness["pins"]

    # A failed witness can also produce an ACCEPTED line. Require both bound
    # lines and the full instance in addition to the CLI's successful exit.
    lines = (directory / "checker.log").read_text().splitlines()
    require(len(lines) == 3 and lines[:2] == [f"L={lower}", f"U={upper}"],
            "checker bounds differ from result")
    expected = (f"ACCEPTED, instance box {box_text(case)}, n={n}, outputs={masks}, "
                f"fuel {cert['fuel']}, {len(cert['nodes'])} nodes, {len(cert['lemmas'])} lemmas, ")
    summary = re.fullmatch(
        r"anytime-check (?:.*[/\\])?certificate\.json: " + re.escape(expected)
        + r"parse (\d+) ms, check (\d+) ms \(\d+ threads, par \d+\), "
        + rf"witness {upper} cells, pins {pins}, check (\d+) ms", lines[2])
    require(summary, "checker identity mismatch")
    parse, tree, witness_time = map(int, summary.groups())
    return dict(lower=lower, upper=upper, pins=pins, transitions=result["nbt_transitions"],
                nodes=result["nodes"], cover_visits=result["cover_visits"],
                parse_ms=parse, lower_ms=tree, witness_ms=witness_time, layout_sha256=digest)


# Keep the original measurements immutable. Ratchet the CI gate when the
# default independent checker gains a stronger theorem or cheaper replay.
FLOORS = {
    "xor2": 10, "binary/06": 10, "half-subtractor": 10, "half_adder": 12, "mux": 12,
    "binary/03": 5, "binary/05": 5, "binary/10": 5, "binary/12": 5,
}


def regressions(case, measured):
    errors = []
    minimum = max(case["lower"], FLOORS.get(case["name"], 0))
    if measured["lower"] < minimum:
        errors.append(f"lower dropped below {minimum}")
    if measured["upper"] > case["upper"]:
        errors.append(f"upper exceeded {case['upper']}")
    if case["pins"] == "phi" and measured["pins"] != "phi":
        errors.append("lost boundary levers")
    return errors


def run_case(directory, case, budget):
    directory.mkdir(parents=True)
    source = case["name"]
    out = directory / "result"
    if "rtl" in case:
        source = directory / "input.v"
        source.write_text(case["rtl"])
    cmd = [BINARY, source, out, "--profile", "benchmark", "--box", box_text(case),
           "--nodes", str(budget["nodes"]), "--ms", str(budget["ms"]), "--check"]
    start = time.perf_counter()
    process = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    wall_ms = round((time.perf_counter() - start) * 1000, 2)
    if process.returncode:
        (directory / "failure.log").write_text(process.stdout + process.stderr)
        raise ValueError(f"exit {process.returncode}, see failure.log: {process.stderr[:240]}")
    measured = validate(out, case, budget)
    return dict(measured, wall_ms=wall_ms, errors=regressions(case, measured))


def main():
    baseline = json.loads(BASELINE.read_text())
    cases = baseline["cases"]
    names = [c["name"] for c in cases]
    require(len(set(names)) == len(cases) == 27 and sum(c["transitions"] for c in cases) == 468,
            "incomplete 27-case baseline")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=names, action="append", help="run only this case (repeatable)")
    parser.add_argument("--repeat", type=int, default=1, help="require every repetition to pass")
    parser.add_argument("--nodes", type=int, default=baseline["nodes"], help="tree node limit")
    parser.add_argument("--ms", type=int, default=baseline["ms"], help="search time limit in ms")
    parser.add_argument("--output", type=Path, help="fresh directory for all artifacts and report.json")
    args = parser.parse_args()
    if min(args.repeat, args.nodes, args.ms) < 1:
        parser.error("--repeat, --nodes and --ms must be positive")
    budget = dict(nodes=args.nodes, ms=args.ms)
    for exe in (BINARY, CHECKER):
        if not exe.is_file():
            parser.error(f"build {exe.relative_to(ROOT)} before benchmarking")
    if args.output:
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            parser.error("--output must be empty")
    else:
        root = Path(tempfile.mkdtemp(prefix="spec-bench-", dir=TARGET))
    print(f"Artifacts: {root}", flush=True)
    rows = []
    report = dict(baseline_commit=baseline["commit"], baseline_sha256=sha256(BASELINE),
                  cli_sha256=sha256(BINARY), checker_sha256=sha256(CHECKER),
                  system=platform.system(), arch=platform.machine(), profile="benchmark",
                  repeat=args.repeat, runs=rows, **budget)
    start = time.perf_counter()
    observed = {}
    for trial in range(1, args.repeat + 1):
        for case in cases:
            name = case["name"]
            if args.case and name not in args.case:
                continue
            row = dict(trial=trial, name=name)
            try:
                row.update(run_case(root / str(trial) / name, case, budget))
                signature = tuple(row[key] for key in
                                  ("layout_sha256", "lower", "upper", "pins", "nodes", "cover_visits"))
                if observed.setdefault(name, signature) != signature:
                    row["errors"].append("repeated run changed the layout, bounds, pins or work counts")
                row["delta"] = {k: row[k] - case[k] for k in ("lower", "upper", "nodes", "cover_visits")}
            except (KeyError, OSError, TypeError, ValueError, IndexError) as error:
                row["errors"] = [str(error)]
            rows.append(row)
            status = "FAIL " + ", ".join(row["errors"]) if row["errors"] else "PASS"
            if "wall_ms" in row:
                status += (f"  [{row['lower']},{row['upper']}] {row['pins']} "
                           f"{row['nodes']} nodes  {row['wall_ms']:.1f} ms")
            print(f"{trial}/{args.repeat} {name:<16} {status}", flush=True)

    failed = sum(bool(r["errors"]) for r in rows)
    transitions = sum(r.get("transitions", 0) for r in rows)
    wall = round((time.perf_counter() - start) * 1000, 2)
    optimal = sum("upper" in r and r["lower"] == r["upper"] for r in rows)
    report.update(failed=failed, transitions=transitions, optimal=optimal, wall_ms=wall)
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(rows)} runs, {failed} failed, {optimal} optimal, {transitions} transitions, {wall} ms")
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
