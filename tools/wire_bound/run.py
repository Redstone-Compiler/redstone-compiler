#!/usr/bin/env python3
"""Wiring lower bounds for the real circuits with pinned interfaces.

    python3 tools/wire_bound/run.py [--json OUT] [--selftest] [--dw-max K]
    python3 tools/wire_bound/run.py --lean          # print formal/RedstoneFormal/SpecWireInst.lean
    python3 tools/wire_bound/run.py --check-lean    # fail if the committed file differs

For every real circuit this prints the old lower bound L (`docs/real_circuit_census.md` 4.2),
the wiring lower bound for the circuit's pin positions, their maximum, the raw layout
size U and U/L. A raw layout may fail SpecAtK. See `docs/wire_lower_bound.md` and
`docs/spec_at_check.md` for the separate checked intervals.

What each number rests on:

* `pair`   = max over (lever, output) pairs where the output depends on the lever's bit of
             dist1 + 1.  Lean: `Spec.SpecAt.wire_dist`.  Never above `hpwl`; informative only.
* `hpwl`   = x extent + y extent + z extent + 1 of the pins.  A bound over `SpecAt` (levers
             and output cells at fixed positions, nothing else fixed).  Lean:
             `SpecAt.wire_span_hub` with the function's `*_hub` theorem; the number for these
             pin coordinates is the kernel-checked theorem `WireInst.<name>.hpwl`.
* `hpwl+`  = the same with the mount cell of every pin whose mount side is fixed added as a
             terminal (the cell a lever hangs on, the cell under an output dust or repeater,
             the cell an output torch hangs on).  A bound over `SpecAtK` (= `SpecAt` + those
             mount sides, which the pinned contract of `docs/real_circuit_lns.md` 10.1 fixes;
             `SpecAtK` is a subset of `SpecAt`).  `SpecAt` alone does not fix a lever's
             attachment, so `hpwl+` is NOT a bound over `SpecAt`.  Lean:
             `SpecAtK.wire_span_hub`; instance theorem `WireInst.<name>.wire`.
             A pin whose mount cell is not a solid block in the stored layout (the adders'
             levers hang on dust) gets no fixed mount side.
* `L`      = max(old L, hpwl+): over `SpecAtK`.  Over `SpecAt` it is max(old L, hpwl).
             Only the wiring term of this maximum is checked by the Lean instance.
* `steiner`, `steiner+`, `L+`: NOT Lean-checked.  `steiner` is the size of a smallest
             face-connected cell set through the pins (rectilinear Steiner tree length + 1),
             `steiner+` through the pins and fixed mount cells.  Lean proves that the blocks
             contain such a set (`SpecAt.steiner_hub`, `SpecAtK.steiner_hub`); the *value*
             is computed here (Dreyfus-Wagner on the Hanan grid, exact for at most `--dw-max`
             terminals; for more terminals the maximum of lower estimates: an exact value on
             a terminal subset, MST/2, and 2/3 of the MST of the xy projection).

The bounds depend only on the offsets between the pins, so they are unchanged when all pins
move by one common vector (the strict contract allows exactly that).

The dependency relation (which output depends on which input bit) is computed here from the
truth table: full adder, n-bit adder, BCD to 7-segment decoder (`MASKS` of
`examples/support/decoder_verify.rs`).  Lean checks the hub criterion for the same functions
(`SpecWire.lean`: `fullAdder_hub`, `decoder_hub`, `adder2_hub`, `adder8_hub`); the generated
instance file states the truth-table masks computed here, so a mismatch fails `lake build`.

`--lean` writes the instance theorems (pin coordinates, mount sides, the six extreme
terminals and the resulting number) for every row of both tables; `--check-lean` compares
that text with the committed `formal/RedstoneFormal/SpecWireInst.lean`, and a normal run
reports the result.  Lean's kernel re-derives every number from the coordinates, so "in
sync" means the `hpwl` and `hpwl+` columns printed here are the Lean-stated ones.

No SAT, no Rust.
"""

import argparse
import glob
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nbt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Truth tables
# ---------------------------------------------------------------------------

DECODER_MASKS = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F, 0, 0, 0, 0, 0, 0]


def full_adder():
    """inputs a, b, cin (bits 0, 1, 2); outputs sum, cout."""
    ins = ["a", "b", "cin"]
    outs = {
        "sum": lambda x: bin(x & 7).count("1") & 1 == 1,
        "cout": lambda x: bin(x & 7).count("1") >= 2,
    }
    return ins, outs


def adder(n):
    """inputs a_0..a_{n-1} (bits 0..n-1), b_0..b_{n-1} (bits n..2n-1); outputs sum_0..sum_n."""
    ins = [f"a_{i}" for i in range(n)] + [f"b_{i}" for i in range(n)]
    mask = (1 << n) - 1

    def out(j):
        return lambda x: ((x & mask) + ((x >> n) & mask)) >> j & 1 == 1

    return ins, {f"sum_{j}": out(j) for j in range(n + 1)}


def decoder():
    """inputs digit_0..digit_3; outputs seg_0..seg_6 (values 10..15 show nothing)."""
    ins = [f"digit_{i}" for i in range(4)]

    def out(j):
        return lambda x: DECODER_MASKS[x & 15] >> j & 1 == 1

    return ins, {f"seg_{j}": out(j) for j in range(7)}


def dependencies(ins, outs):
    """{output: set of inputs it depends on}: some case flips the output when the bit flips."""
    n = len(ins)
    dep = {}
    for name, f in outs.items():
        s = set()
        for k in range(n):
            bit = 1 << k
            if any(f(x) != f(x ^ bit) for x in range(1 << n) if not x & bit):
                s.add(ins[k])
        dep[name] = s
    return dep


def components(ins, outs, dep):
    """Dependency-connected pin sets (pins named `in:<name>` / `out:<name>`)."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in ins:
        find("in:" + i)
    for o in outs:
        find("out:" + o)
        for i in dep[o]:
            parent[find("in:" + i)] = find("out:" + o)
    groups = {}
    for a in list(parent):
        groups.setdefault(find(a), []).append(a)
    return sorted(groups.values(), key=lambda g: -len(g))


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def dist1(p, q):
    return sum(abs(a - b) for a, b in zip(p, q))


def hpwl(points):
    return sum(max(p[i] for p in points) - min(p[i] for p in points) for i in range(3))


def mst(points, dims=(0, 1, 2)):
    pts = sorted({tuple(p[i] for i in dims) for p in points})
    if len(pts) <= 1:
        return 0
    best = {p: dist1(pts[0], p) for p in pts[1:]}
    total = 0
    while best:
        p = min(best, key=best.get)
        total += best.pop(p)
        for q in best:
            best[q] = min(best[q], dist1(p, q))
    return total


def steiner_exact(points):
    """Length of a rectilinear Steiner minimal tree of `points` (any dimension up to 3).

    Dreyfus-Wagner over the Hanan grid (pure Python).  The relaxation step
    min_u dp[u] + dist1(u, v) is a separable distance transform, exact on a full product grid.
    """
    from operator import add

    pts = sorted(set(map(tuple, points)))
    k = len(pts)
    if k <= 1:
        return 0
    axes = [sorted({p[i] for p in pts}) for i in range(3)]
    nx, ny, nz = (len(a) for a in axes)
    n = nx * ny * nz
    strides = (ny * nz, nz, 1)
    # lines of the grid along each axis, as lists of flat indices with the gap to the previous cell
    lines = []
    for ax in range(3):
        c = axes[ax]
        if len(c) == 1:
            continue
        others = [range(len(axes[i])) if i != ax else [0] for i in range(3)]
        for ix, iy, iz in itertools.product(*others):
            base = ix * strides[0] + iy * strides[1] + iz * strides[2]
            idx = [base + i * strides[ax] for i in range(len(c))]
            gaps = [c[i] - c[i - 1] for i in range(1, len(c))]
            lines.append((idx, gaps))

    def relax(f):
        for idx, gaps in lines:
            prev = f[idx[0]]
            for i, g in zip(idx[1:], gaps):
                v = prev + g
                if v < f[i]:
                    f[i] = v
                prev = f[i]
            for j in range(len(idx) - 2, -1, -1):
                v = f[idx[j + 1]] + gaps[j]
                if v < f[idx[j]]:
                    f[idx[j]] = v
        return f

    cells = list(itertools.product(*axes))
    dp = [None] * (1 << k)
    for t, p in enumerate(pts):
        dp[1 << t] = [abs(c[0] - p[0]) + abs(c[1] - p[1]) + abs(c[2] - p[2]) for c in cells]
    for mask in range(1, 1 << k):
        if mask & (mask - 1) == 0:
            continue
        low = mask & -mask
        rest = mask ^ low
        best = None
        sub = rest
        while sub:
            # `sub` is a nonempty part without the lowest terminal; the other part holds it
            cand = map(add, dp[sub], dp[mask ^ sub])
            best = list(cand) if best is None else list(map(min, best, cand))
            sub = (sub - 1) & rest
        dp[mask] = relax(best)
    return dp[(1 << k) - 1][cells.index(pts[0])]


def farthest_subset(points, k):
    """Greedy farthest-point sample (any subset gives a sound lower bound)."""
    pts = sorted(set(map(tuple, points)))
    if len(pts) <= k:
        return pts
    a = max(pts, key=lambda p: max(dist1(p, q) for q in pts))
    chosen = [a]
    while len(chosen) < k:
        nxt = max((p for p in pts if p not in chosen), key=lambda p: min(dist1(p, q) for q in chosen))
        chosen.append(nxt)
    return chosen


def steiner_cells(points, dw_max):
    """(value, exact?, how): a lower bound on the smallest face-connected cell set through
    `points`; exact when the terminal count is at most `dw_max`."""
    pts = sorted(set(map(tuple, points)))
    if len(pts) <= dw_max:
        return steiner_exact(pts) + 1, True, f"DW exact, {len(pts)} terminals"
    cands = {
        "hpwl": hpwl(pts),
        "MST/2": math.ceil(mst(pts) / 2),
        "2/3 MST(xy)": math.ceil(2 * mst(pts, (0, 1)) / 3),
        f"DW on {dw_max} of {len(pts)}": steiner_exact(farthest_subset(pts, dw_max)),
    }
    how = max(cands, key=cands.get)
    return cands[how] + 1, False, how


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def read_interface(path):
    j = json.loads(Path(path).read_text())
    ins = {}
    for i in j.get("inputs", []):
        ps = i["positions"] if "positions" in i else [i["position"]]
        ins[i["name"]] = [tuple(p) for p in ps]
    outs = {o["name"]: tuple(o["position"]) for o in j["outputs"]}
    return ins, outs


def read_rcell(path):
    text = Path(path).read_text()
    ins, outs = {}, {}
    for kind, name, x, y, z in re.findall(
        r'^\s*(input|output)\s+"([^"]+)"\s+at\s+\[(\d+),\s*(\d+),\s*(\d+)\]', text, re.M
    ):
        if kind == "input":
            ins[name] = [(int(x), int(y), int(z))]
        else:
            outs[name] = (int(x), int(y), int(z))
    return ins, outs


# Old lower bounds: docs/real_circuit_census.md 4.2 (L: theorem-backed terms, L+: with argued terms).
OLD = {"full_adder": (17, 17), "adder2": (14, 18), "adder8": (21, 30), "decoder": (14, 18)}
FUNCS = {"full_adder": full_adder, "adder2": lambda: adder(2), "adder8": lambda: adder(8), "decoder": decoder}

T = "test/real_lns/"
A = "test/alu_display/nbt/"

# The pinned problems.  Pin geometry = the original interface (strict contract of
# docs/real_circuit_lns.md 10.1: every pin keeps its offset to every other pin; a common
# translation of all pins is allowed and does not change any bound here).  U = the best
# layout stored or reported under that contract. Keep the original geometry sources
# (nbt, iface / rcell) stable for Lean. For rows with strict_key, strict_layout reads
# the separate pins-strict fixtures, falling back to a local run or the section 11
# measurement in docs/real_circuit_lns.md. These raw counts exclude any mount repair.
STRICT = [
    dict(key="fa-exopt", func="full_adder", nbt=T + "fa-exopt-62.nbt", iface=T + "fa-exopt-62.interface.json",
         u=None, u_src="fixture test/real_lns/fa-exopt-62 (strict contract holds)"),
    dict(key="fa-ex13x7", func="full_adder", nbt=T + "fa-ex13x7-109.nbt", iface=T + "fa-ex13x7-109.interface.json",
         u=None, u_src="fixture test/real_lns/fa-ex13x7-109 (strict contract holds)"),
    dict(key="fa-baseline", func="full_adder", nbt="test/full-adder-baseline.nbt", rcell="test/full-adder-baseline.rcell",
         u=384, strict_key="fa-baseline", original=482),
    dict(key="adder2", func="adder2", nbt=T + "pins-fixed/adder2-643.nbt", iface=T + "pins-fixed/adder2-643.interface.json",
         u=599, strict_key="adder2", original=711),
    dict(key="adder8", func="adder8", nbt=T + "pins-fixed/adder8-2909.nbt", iface=T + "pins-fixed/adder8-2909.interface.json",
         u=2581, strict_key="adder8", original=3433),
    dict(key="dec-native", func="decoder", nbt=T + "dec-native-350.nbt", iface=T + "dec-native-350.interface.json",
         u=None, u_src="fixture test/real_lns/dec-native-350 (strict contract holds)"),
    dict(key="dec-matrix", func="decoder", nbt=A + "alu-display-decoder-matrix.nbt",
         iface=A + "alu-display-decoder-matrix.outputs.json",
         u=2739, strict_key="dec-matrix", original=2785),
    dict(key="dec-whole-exact", func="decoder", nbt=A + "alu-display-decoder-whole-exact.nbt",
         iface=A + "alu-display-decoder-whole-exact.outputs.json",
         u=3862, strict_key="dec-whole-exact", original=4132),
    dict(key="dec-voxel", func="decoder", nbt=A + "alu-display-decoder-whole-voxel-sat.nbt",
         iface=A + "alu-display-decoder-whole-voxel-sat.outputs.json",
         u=2570, strict_key="dec-voxel", original=4668),
]

# Every committed LNS fixture against its own pins (U = that fixture; a different pinned
# problem per row when the pins moved).
def fixtures():
    circuits = {item["key"]: item["func"] for item in STRICT}
    for sub in ("", "pins-fixed/", "pins-strict/"):
        folder = T + sub
        paths = glob.glob(os.path.join(ROOT, folder, "*.nbt"))
        order = {k: i for i, k in enumerate(circuits)}
        for path in sorted(paths, key=lambda p: (order.get(os.path.basename(p).rsplit("-", 1)[0], -1), p)):
            stem = os.path.basename(path)[:-4]
            circuit, _, count = stem.rpartition("-")
            if circuit not in circuits or not count.isdigit():
                raise ValueError(f"unknown fixture {folder}{stem}")
            yield stem, circuits[circuit], folder


DIRS = {(1, 0, 0): "east", (-1, 0, 0): "west", (0, 1, 0): "north", (0, -1, 0): "south",
        (0, 0, 1): "up", (0, 0, -1): "down"}
LEAN_FILE = "formal/RedstoneFormal/SpecWireInst.lean"


def strict_layout(key):
    """Prefer the smallest pins-strict fixture, then a local run, then the published count."""
    best = None
    for path in sorted(glob.glob(os.path.join(ROOT, "test/real_lns/pins-strict", key + "-[0-9]*.nbt"))):
        n = len(nbt.load(path))
        if best is None or n < best[0]:
            best = (n, os.path.relpath(path, ROOT))
    if best:
        return best[1], "fixture " + best[1]
    path = f"target/real-lns/{key}/pins-strict/best.nbt"
    if os.path.exists(os.path.join(ROOT, path)):
        return path, f"uncommitted run output {path}"
    return None, f"docs/real_circuit_lns.md 11.7 (no strict fixture or run output {path})"


def pin_table(world, pos, notes=None):
    """Per pin: (position, kind, mount side vector, mount cell if it is a solid block)."""
    out = {}
    for name, p in pos.items():
        cell = world.get(p)
        if cell is None:
            if notes is not None:
                notes.append(f"{name} at {p} is air in the layout")
            out[name] = (p, None, None, None)
            continue
        kind, d = cell
        if notes is not None:
            if name.startswith("in:") and kind != "switch":
                notes.append(f"{name} at {p} is {kind}, not a lever")
            if name.startswith("out:") and kind not in ("dust", "repeater", "torch"):
                notes.append(f"{name} at {p} is {kind}, not an output kind")
        mount = None
        if d is not None:
            m = tuple(a + b for a, b in zip(p, d))
            below = world.get(m)
            if below is not None and below[0] == "solid" and not (kind == "switch" and d == (0, 0, 1)):
                mount = m
        out[name] = (p, kind, d, mount)
    return out


def extremes(points):
    """Six points: (max x, min x, max y, min y, max z, min z) attained in `points`."""
    six = []
    for i in range(3):
        six.append(max(points, key=lambda q: q[i]))
        six.append(min(points, key=lambda q: q[i]))
    return six


def evaluate(key, func, nbt_path, ins_pos, outs_pos, u, u_src, dw_max, u_path=None, pins_src=""):
    ins, outs = FUNCS[func]()
    dep = dependencies(ins, outs)
    comps = components(ins, outs, dep)
    world = nbt.load(os.path.join(ROOT, nbt_path))
    blocks = len(world)
    notes = []
    missing = [i for i in ins if i not in ins_pos] + [o for o in outs if o not in outs_pos]
    if missing:
        raise SystemExit(f"{key}: interface lacks pins {missing}")
    pos = {}
    for i in ins:
        if len(ins_pos[i]) != 1:
            notes.append(f"input {i} has {len(ins_pos[i])} positions; using the first")
        pos["in:" + i] = ins_pos[i][0]
    for o in outs:
        pos["out:" + o] = outs_pos[o]
    if len(set(pos.values())) != len(pos):
        raise SystemExit(f"{key}: two pins share a cell")
    if len(comps) > 1:
        raise SystemExit(f"{key}: {len(comps)} dependency components (the hub criterion fails)")
    # kind, mount side and mount cell of every pin, as the pinned contract fixes them
    pins = pin_table(world, pos, notes)
    off_solid = {}
    for name, (pp, kind, d, mount) in pins.items():
        if d is not None and mount is None:
            m = tuple(a + b for a, b in zip(pp, d))
            under = world.get(m)
            off_solid.setdefault(under[0] if under else "air", []).append(name)
    for kind, names in off_solid.items():
        notes.append(f"{len(names)} pins stand or hang on {kind}, not on a solid block: the stored layout is not a "
                     f"`Support` layout there, their mount side is left free (no terminal): {', '.join(names)}")
    levers_off = sum(1 for name in pins if name.startswith("in:") and pins[name][2] is not None and pins[name][3] is None)
    # the upper bound layout
    u_val = blocks if u is None else u
    if u_path is not None:
        uw = nbt.load(os.path.join(ROOT, u_path))
        if len(uw) != u:
            notes.append(f"U layout {u_path} has {len(uw)} blocks, the reported strict value is {u}")
        u_val = len(uw)
        moved = [n for n in pins if pin_table(uw, {n: pins[n][0]})[n][1:] != pins[n][1:]]
        if moved:
            notes.append(f"U layout {u_path}: pin kind or mount differs at {', '.join(moved)}")
        else:
            u_src += f" ({u_val} blocks counted; every pin and mount in place)"
    order = ["in:" + i for i in ins] + ["out:" + o for o in outs]
    pts = [pins[a][0] for a in order]
    terms = []
    for a in order:
        terms.append(pins[a][0])
        if pins[a][3] is not None:
            terms.append(pins[a][3])
    pair, pair_at = 0, None
    for o in outs:
        for i in dep[o]:
            d = dist1(pos["in:" + i], pos["out:" + o]) + 1
            if d > pair:
                pair, pair_at = d, (i, o)
    st, st_exact, st_how = steiner_cells(pts, dw_max)
    stp, stp_exact, stp_how = steiner_cells(terms, dw_max)
    stp, stp_how = max((stp, stp_how), (st, st_how + " (pins only)"))
    old, old_plus = OLD[func]
    h, hp = hpwl(pts) + 1, hpwl(terms) + 1
    assert pair <= h <= hp
    L = max(old, hp)
    L_plus = max(old_plus, L, st, stp)
    n_ins = len(ins)
    masks = [sum(1 << x for x in range(1 << n_ins) if f(x)) for f in outs.values()] if n_ins <= 4 else None
    return dict(
        key=key, func=func, pins=len(pts), terminals=len(set(terms)),
        full_dependency=all(len(dep[o]) == len(ins) for o in outs),
        blocks_in_nbt=blocks, old_L=old, old_L_plus=old_plus,
        pair=pair, pair_at=pair_at, hpwl=h, hpwl_sup=hp,
        steiner=st, steiner_exact=st_exact, steiner_how=st_how,
        steiner_sup=stp, steiner_sup_how=stp_how,
        L_specAt=max(old, h), L=L, L_plus=L_plus, U=u_val, U_src=u_src,
        levers_off_solid=levers_off,
        ratio_old=round(u_val / old, 1), ratio=round(u_val / L, 1), ratio_plus=round(u_val / L_plus, 1),
        notes=notes,
        lean=dict(
            nbt=nbt_path, pins_src=pins_src, n=n_ins, m=len(outs), masks=masks,
            lev=[pins["in:" + i][0] for i in ins], out=[pins["out:" + o][0] for o in outs],
            ld=[DIRS[pins["in:" + i][2]] if pins["in:" + i][3] is not None else None for i in ins],
            od=[DIRS[pins["out:" + o][2]] if pins["out:" + o][3] is not None else None for o in outs],
            six=extremes(pts), six_k=extremes(terms),
            extent=tuple(max(q[i] for q in world) + 1 for i in range(3)),
        ),
    )


def lean_name(key):
    """`dec-whole-exact` -> decWholeExact, `pins-fixed/fa-baseline-412` -> pfFaBaseline_412."""
    parts = re.split(r"[-/]", key.replace("pins-fixed/", "pf-").replace("pins-strict/", "ps-"))
    name = parts[0]
    for part in parts[1:]:
        name += ("_" + part) if part.isdigit() else part[:1].upper() + part[1:]
    return name


def run(dw_max):
    strict, own = [], []
    by_nbt = {}
    for f in STRICT:
        if "rcell" in f:
            ins_pos, outs_pos = read_rcell(os.path.join(ROOT, f["rcell"]))
            pins_src = f["rcell"]
        else:
            ins_pos, outs_pos = read_interface(os.path.join(ROOT, f["iface"]))
            pins_src = f["iface"]
            if not ins_pos:
                raise SystemExit(f"{f['key']}: no input positions in {f['iface']}")
        u_path, u_src = None, f.get("u_src")
        if "strict_key" in f:
            u_path, u_src = strict_layout(f["strict_key"])
            u_src = f"strict-contract best, {u_src}; original {f['original']}"
        r = evaluate(f["key"], f["func"], f["nbt"], ins_pos, outs_pos, f["u"], u_src, dw_max, u_path, pins_src)
        r["lean_name"] = lean_name(f["key"])
        by_nbt[f["nbt"]] = r["lean_name"]
        strict.append(r)
    for name, func, d in fixtures():
        iface = d + name + ".interface.json"
        ins_pos, outs_pos = read_interface(os.path.join(ROOT, iface))
        key = d[len(T):] + name
        r = evaluate(key, func, d + name + ".nbt", ins_pos, outs_pos, None, "the fixture itself", dw_max, None, iface)
        r["lean_name"] = by_nbt.get(d + name + ".nbt") or lean_name(key)
        own.append(r)
    return strict, own


def table(rows):
    head = ["circuit", "pins", "old L", "pair", "hpwl", "hpwl+", "L", "U", "U/old L", "U/L",
            "steiner", "steiner+", "L+", "U/L+", "Lean"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 2) + ["---"]) + "|"]
    for r in rows:
        dagger = "†" if r["levers_off_solid"] else ""
        out.append("| " + " | ".join(str(v) for v in [
            f"`{r['key']}`", r["pins"], r["old_L"], r["pair"], r["hpwl"], r["hpwl_sup"], r["L"],
            f"{r['U']}{dagger}", r["ratio_old"], r["ratio"],
            f"{r['steiner']}" + ("" if r["steiner_exact"] else "*"), r["steiner_sup"], r["L_plus"], r["ratio_plus"],
            f"`{r['lean_name']}`",
        ]) + " |")
    return "\n".join(out)


LEGEND = """Legend:
- `hpwl`: Lean-checked over `SpecAt` (pin positions fixed): theorem `WireInst.<Lean>.hpwl`.
- `hpwl+`: Lean-checked over `SpecAtK` (fixed pin positions and specified mount sides):
  theorem `WireInst.<Lean>.wire`. This is the L used in the checked interval reports.
- `L` here combines the Rust census (old L, docs/real_circuit_census.md 4.2) with the wire
  term by max(old L, hpwl+). The Lean theorem covers only the wire term. Over `SpecAt`
  the combined bound is max(old L, hpwl).
- `steiner`, `steiner+`, `L+`, `U/L+`: NOT Lean-checked (computed Steiner minimum; `L+` also uses the
  census's argued L+).  `*`: not exact (more terminals than --dw-max), a lower estimate.
- U here is a raw block count. For checked witness counts see docs/real_circuit_intervals.json
  and docs/real_circuit_shared.json. `†` marks layouts with unsupported levers. Their raw counts
  do not establish an upper bound for `SpecAt` or `SpecAtK`; see docs/wire_lower_bound.md 6.
- All bounds are invariant under moving all pins by one common vector."""


# ---------------------------------------------------------------------------
# Lean instance file
# ---------------------------------------------------------------------------

INST = {
    "full_adder": ("ttInst bx {n} {masks}", "fullAdder_hub"),
    "decoder": ("ttInst bx {n} {masks}", "decoder_hub"),
    "adder2": ("(⟨bx, 4, adderOuts 2⟩ : Instance)", "adder2_hub"),
    "adder8": ("(⟨bx, 16, adderOuts 8⟩ : Instance)", "adder8_hub"),
}


def _pos(q):
    return "⟨" + ", ".join(str(v) if v >= 0 else f"({v})" for v in q) + "⟩"


def _wrap(items, indent, width=96):
    lines, cur = [], ""
    for i, it in enumerate(items):
        piece = it + ("," if i + 1 < len(items) else "")
        if cur and len(indent) + len(cur) + 1 + len(piece) > width:
            lines.append(indent + cur)
            cur = piece
        else:
            cur = (cur + " " + piece) if cur else piece
    lines.append(indent + cur)
    return "\n".join(lines)


def _fn(name, var, typ, items, default, doc):
    lt = typ if " " not in typ else f"({typ})"
    return (f"/-- {doc} -/\ndef {name} : Nat → {typ} := fun {var} =>\n  ([\n{_wrap(items, '    ')}\n"
            f"  ] : List {lt}).getD {var} {default}\n")


def lean_instance(r):
    d = r["lean"]
    inst, hub = INST[r["func"]]
    inst = inst.format(n=d["n"], masks="[" + ", ".join(map(str, d["masks"])) + "]" if d["masks"] else "")
    n, m = d["n"], d["m"]

    def proof(six, where):
        mem = [f"(by decide : ({_pos(q)} : Pos) ∈ {where})" for q in six]
        return "\n".join("    " + " ".join(mem[i:i + 2]) for i in (0, 2, 4))

    def ext(six):
        return " + ".join(str(six[2 * i][i] - six[2 * i + 1][i]) for i in range(3)) + " + 1"

    opt = lambda v: "none" if v is None else f"some .{v}"  # noqa: E731
    sx, sy, sz = d["extent"]
    out = [
        f"/-! ### `{r['key']}`\n\nPins: `{d['pins_src']}`; block kinds and mounts: `{d['nbt']}`\n"
        f"(stored layout inside a {sx}×{sy}×{sz} box, {r['blocks_in_nbt']} blocks). -/\n",
        f"namespace {r['lean_name']}\n",
        _fn("lev", "k", "Pos", [_pos(q) for q in d["lev"]], "⟨0, 0, 0⟩", "Lever of input bit `k`."),
        _fn("out", "j", "Pos", [_pos(q) for q in d["out"]], "⟨0, 0, 0⟩", "Cell of output `j`."),
        _fn("ld", "k", "Option Dir6", [opt(v) for v in d["ld"]], "none",
            "Side of the block lever `k` hangs on (`none`: not fixed)."),
        _fn("od", "j", "Option Dir6", [opt(v) for v in d["od"]], "none",
            "Side of the block the component on output cell `j` stands or hangs on."),
        f"/-- The pins. -/\ndef pins : List Pos := pinTerms {n} {m} lev out (fun _ => none) (fun _ => none)\n",
        f"/-- The pins and their fixed mount cells. -/\ndef terms : List Pos := pinTerms {n} {m} lev out ld od\n",
        f"/-- `hpwl` of `{r['key']}` over `SpecAt`: {ext(d['six'])} = {r['hpwl']}. -/\n"
        f"theorem hpwl {{bx : Box}} {{w : World}} (h : SpecAt ({inst}) lev out w) :\n"
        f"    {r['hpwl']} ≤ blocks w bx.cells :=\n  h.toK.wire_span_hub {hub}\n{proof(d['six'], 'pins')}\n",
        f"/-- `hpwl+` of `{r['key']}` over `SpecAtK`: {ext(d['six_k'])} = {r['hpwl_sup']}. -/\n"
        f"theorem wire {{bx : Box}} {{w : World}} (h : SpecAtK ({inst}) lev out ld od w) :\n"
        f"    {r['hpwl_sup']} ≤ blocks w bx.cells :=\n  h.wire_span_hub {hub}\n{proof(d['six_k'], 'terms')}\n",
        f"end {r['lean_name']}\n",
    ]
    return "\n".join(out)


LEAN_HEAD = """import RedstoneFormal.SpecWire

/-!
# Wiring bounds of the real circuits' pin geometries (`docs/wire_lower_bound.md` 5)

GENERATED by `python3 tools/wire_bound/run.py --lean`; do not edit by hand
(`--check-lean` compares this file with the tool's output).

Distinct fixture names may have identical geometry. Each namespace records
the lever cells `lev`, the output cells `out`, the mount sides
`ld`/`od` read from the stored layout (a lever's attachment, the support side of an output's
component; `none` where the stored mount cell is not a solid block), and two theorems for
every box `bx` and world `w`:

* `hpwl : SpecAt I lev out w → N ≤ blocks w bx.cells` (pins only),
* `wire : SpecAtK I lev out ld od w → N' ≤ blocks w bx.cells` (pins and fixed mount cells),

where `I` is the instance of the circuit's function in the box `bx` (`ttInst` with the
truth-table masks, or `adderOuts`). The numbers are the half perimeters of the terminals plus
one; the kernel recomputes them from the coordinates of six extreme terminals, each checked
to be a terminal by `decide`. The theorems hold for every box, so in particular for the box
of the stored layout.

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Spec.WireInst

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain
open RedstoneFormal.Search RedstoneFormal.Search.Lib

"""


def geometry_key(r):
    """Exact ordered target, including the circuit function and every optional mount."""
    d = r["lean"]
    return (r["func"], tuple(d["lev"]), tuple(d["out"]), tuple(d["ld"]), tuple(d["od"]))


def lean_file(strict, own):
    seen, parts = {}, []
    for r in strict + own:
        name, geometry = r["lean_name"], geometry_key(r)
        if name in seen:
            if seen[name] != geometry:
                raise ValueError(f"conflicting pin geometries for Lean namespace {name}")
            continue
        seen[name] = geometry
        parts.append(lean_instance(r))
    return LEAN_HEAD + "\n".join(parts) + "\nend RedstoneFormal.Spec.WireInst\n", sorted(seen)


def lean_status(strict, own):
    text, names = lean_file(strict, own)
    path = os.path.join(ROOT, LEAN_FILE)
    if not os.path.exists(path):
        return False, f"{LEAN_FILE} is missing (write it with --lean)"
    if Path(path).read_text() != text:
        return False, f"DRIFT: {LEAN_FILE} differs from the tool's output (regenerate with --lean and rebuild)"
    geometries = {geometry_key(r) for r in strict + own}
    return True, (f"{LEAN_FILE} is in sync: {2 * len(names)} hpwl and hpwl+ theorem statements "
                  f"({len(names)} namespaces, {len(geometries)} distinct pin geometries)")


def selftest():
    """Dreyfus-Wagner against closed forms and brute force on a tiny grid."""
    import random

    rng = random.Random(7)
    for _ in range(200):
        pts = [tuple(rng.randrange(6) for _ in range(3)) for _ in range(rng.choice([2, 3]))]
        assert steiner_exact(pts) == hpwl(pts), pts  # 2 and 3 terminals: the half perimeter
    cells = list(itertools.product(range(3), range(3), range(2)))
    index = {c: i for i, c in enumerate(cells)}
    nbr = [[index[q] for q in cells if dist1(c, q) == 1] for c in cells]
    connected = [False] * (1 << len(cells))
    for m in range(1, 1 << len(cells)):
        low = (m & -m).bit_length() - 1
        seen, stack = 1 << low, [low]
        while stack:
            for j in nbr[stack.pop()]:
                if m >> j & 1 and not seen >> j & 1:
                    seen |= 1 << j
                    stack.append(j)
        connected[m] = seen == m
    for _ in range(40):
        pts = rng.sample(cells, rng.choice([3, 4, 5]))
        need = sum(1 << index[p] for p in pts)
        brute = min(bin(m).count("1") for m in range(1, 1 << len(cells)) if connected[m] and m & need == need)
        assert steiner_exact(pts) + 1 == brute, (pts, steiner_exact(pts) + 1, brute)
    for _ in range(40):
        pts = [tuple(rng.randrange(9) for _ in range(3)) for _ in range(6)]
        exact = steiner_exact(pts) + 1
        assert steiner_cells(pts, 4)[0] <= exact, pts  # the fallback estimates are lower bounds
        assert hpwl(pts) + 1 <= exact <= mst(pts) + 1, pts
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--lean", action="store_true", help="print the Lean instance file")
    ap.add_argument("--check-lean", action="store_true", help="fail if the committed Lean instance file differs")
    ap.add_argument("--dw-max", type=int, default=11, help="largest terminal count solved exactly")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.lean or args.check_lean:
        strict, own = run(1)  # the Steiner columns are not part of the Lean file
        if args.lean:
            sys.stdout.write(lean_file(strict, own)[0])
            return
        ok, msg = lean_status(strict, own)
        print(msg)
        sys.exit(0 if ok else 1)
    strict, own = run(args.dw_max)
    print("## Pinned problems (original pin geometry, U = raw strict LNS block count)\n")
    print(table(strict))
    print("\n## Every committed LNS fixture against its own pins\n")
    print(table(own))
    print("\n" + LEGEND)
    print("- Lean: " + lean_status(strict, own)[1])
    print("\n## Notes\n")
    for r in strict + own:
        how = f"steiner: {r['steiner_how']}; steiner+: {r['steiner_sup_how']}"
        print(f"- `{r['key']}`: pair at {r['pair_at']}; {how}; full dependency: {r['full_dependency']}; U: {r['U_src']}")
        for n in r["notes"]:
            print(f"  - {n}")
    if args.json:
        Path(args.json).write_text(json.dumps({"strict": strict, "own": own}, indent=1))


if __name__ == "__main__":
    main()
