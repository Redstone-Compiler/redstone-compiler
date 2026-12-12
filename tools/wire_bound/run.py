#!/usr/bin/env python3
"""Wiring lower bounds for the real circuits with pinned interfaces.

    python3 tools/wire_bound/run.py [--json OUT] [--selftest] [--dw-max K]

For every real circuit this prints the old lower bound L (`docs/real_circuit_census.md` 4.2),
the wiring lower bound for the circuit's pin positions, their maximum, the upper bound U
(the best stored layout with the same pins) and U/L. See `docs/wire_lower_bound.md`.

What each number rests on:

* `pair`   = max over (lever, output) pairs where the output depends on the lever's bit of
             dist1 + 1.  Lean: `Spec.SpecAt.wire_dist` (`Wire.lever_dist_bound` on S0).
* `hpwl`   = x extent + y extent + z extent + 1 of the pins of one dependency-connected pin
             set.  Lean: `Spec.SpecAt.wire_span` (`Wire.fconn_span`).
* `hpwl+`  = the same with the block each pin stands or hangs on added as a terminal (the
             pinned contract fixes the pin's block kind and direction, and `Support` forces
             that block).  Lean: `SpecAt.wire_span` with `Terminal` neighbours.
* `steiner`= size of a smallest face-connected cell set through the terminals (rectilinear
             Steiner tree length + 1).  Lean proves that the blocks contain such a set
             (`SpecAt.steiner`); the *value* is computed here (Dreyfus-Wagner on the Hanan
             grid, exact for at most `--dw-max` terminals; for more terminals the maximum of
             sound lower estimates: an exact value on a terminal subset, MST/2, and 2/3 of
             the MST of the xy projection).  The computation is not checked by Lean.

The dependency relation (which output depends on which input bit) is computed here from the
truth table: full adder, n-bit adder, BCD to 7-segment decoder (`MASKS` of
`examples/support/decoder_verify.rs`).  That all pins form one dependency-connected set is
also checked in Lean for these four functions (`SpecWire.lean`: `fullAdder_hub`,
`decoder_hub`, `adder2_hub`, `adder8_hub`; `SpecAt.wire_span_hub`), with the same bit order
as here.

No SAT, no Rust.
"""

import argparse
import itertools
import json
import math
import os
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
    j = json.load(open(path))
    ins = {}
    for i in j.get("inputs", []):
        ps = i["positions"] if "positions" in i else [i["position"]]
        ins[i["name"]] = [tuple(p) for p in ps]
    outs = {o["name"]: tuple(o["position"]) for o in j["outputs"]}
    return ins, outs


def read_rcell(path):
    text = open(path).read()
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
# docs/real_circuit_lns.md 10.1: every pin keeps its offset to every other pin).  U = the best
# layout stored or reported under that contract.  `u_src` says where U comes from; when the
# strict layout is a committed fixture its NBT is read and counted.
STRICT = [
    dict(key="fa-exopt", func="full_adder", nbt=T + "fa-exopt-62.nbt", iface=T + "fa-exopt-62.interface.json",
         u=None, u_src="fixture test/real_lns/fa-exopt-62 (strict contract holds)"),
    dict(key="fa-ex13x7", func="full_adder", nbt=T + "fa-ex13x7-109.nbt", iface=T + "fa-ex13x7-109.interface.json",
         u=None, u_src="fixture test/real_lns/fa-ex13x7-109 (strict contract holds)"),
    dict(key="fa-baseline", func="full_adder", nbt="test/full-adder-baseline.nbt", rcell="test/full-adder-baseline.rcell",
         u=466, u_src="docs/real_circuit_lns.md 10.4 strict column (layout not committed; original 482)"),
    dict(key="adder2", func="adder2", nbt=T + "pins-fixed/adder2-643.nbt", iface=T + "pins-fixed/adder2-643.interface.json",
         u=None, u_src="fixture test/real_lns/pins-fixed/adder2-643 (strict contract holds)"),
    dict(key="adder8", func="adder8", nbt=T + "pins-fixed/adder8-2909.nbt", iface=T + "pins-fixed/adder8-2909.interface.json",
         u=None, u_src="fixture test/real_lns/pins-fixed/adder8-2909 (strict contract holds)"),
    dict(key="dec-native", func="decoder", nbt=T + "dec-native-350.nbt", iface=T + "dec-native-350.interface.json",
         u=None, u_src="fixture test/real_lns/dec-native-350 (strict contract holds)"),
    dict(key="dec-matrix", func="decoder", nbt=A + "alu-display-decoder-matrix.nbt",
         iface=A + "alu-display-decoder-matrix.outputs.json",
         u=None, u_src="original test/alu_display/nbt/alu-display-decoder-matrix (strict LNS found nothing smaller)"),
    dict(key="dec-whole-exact", func="decoder", nbt=A + "alu-display-decoder-whole-exact.nbt",
         iface=A + "alu-display-decoder-whole-exact.outputs.json",
         u=4092, u_src="docs/real_circuit_lns.md 10.4 strict column (layout not committed; original 4132)"),
    dict(key="dec-voxel", func="decoder", nbt=A + "alu-display-decoder-whole-voxel-sat.nbt",
         iface=A + "alu-display-decoder-whole-voxel-sat.outputs.json",
         u=2607, u_src="docs/real_circuit_lns.md 10.4 strict column (layout not committed; original 4668)"),
]

# Every committed LNS fixture against its own pins (U = that fixture; a different pinned
# problem per row when the pins moved).
OWN = [
    ("fa-exopt-62", "full_adder", T), ("fa-ex13x7-109", "full_adder", T), ("fa-baseline-264", "full_adder", T),
    ("adder2-583", "adder2", T), ("adder8-2791", "adder8", T), ("dec-native-350", "decoder", T),
    ("dec-matrix-2413", "decoder", T), ("dec-whole-exact-3090", "decoder", T), ("dec-voxel-2003", "decoder", T),
    ("fa-baseline-412", "full_adder", T + "pins-fixed/"), ("adder2-643", "adder2", T + "pins-fixed/"),
    ("adder8-2909", "adder8", T + "pins-fixed/"), ("dec-matrix-2627", "decoder", T + "pins-fixed/"),
    ("dec-whole-exact-4060", "decoder", T + "pins-fixed/"), ("dec-voxel-2254", "decoder", T + "pins-fixed/"),
]


def evaluate(key, func, nbt_path, ins_pos, outs_pos, u, u_src, dw_max):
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
    # the block each pin stands or hangs on, as fixed by the pin's kind and direction
    sup = {}
    off_solid = {}
    for name, p in pos.items():
        cell = world.get(p)
        want = "switch" if name.startswith("in:") else None
        if cell is None:
            notes.append(f"{name} at {p} is air in the layout")
            continue
        kind, d = cell
        if want and kind != want:
            notes.append(f"{name} at {p} is {kind}, not a lever")
        if not want and kind not in ("dust", "repeater", "torch"):
            notes.append(f"{name} at {p} is {kind}, not an output kind")
        if d is None:
            continue
        s = tuple(a + b for a, b in zip(p, d))
        below = world.get(s)
        if below is None:
            notes.append(f"{name}: support cell {s} is air")
        elif below[0] != "solid":
            off_solid.setdefault(below[0], []).append(name)
        else:
            sup[name] = s
    for kind, names in off_solid.items():
        notes.append(f"{len(names)} pins stand on {kind}, not on a solid block (the stored layout is not a "
                     f"`Support` layout there; those cells are not used as terminals): {', '.join(names)}")
    comp = comps[0]
    if len(comps) > 1:
        notes.append(f"{len(comps)} dependency components; bounds use the largest ({len(comp)} pins)")
    pts = [pos[a] for a in comp]
    pts_sup = pts + [sup[a] for a in comp if a in sup]
    pair, pair_at = 0, None
    for o in outs:
        for i in dep[o]:
            d = dist1(pos["in:" + i], pos["out:" + o]) + 1
            if d > pair:
                pair, pair_at = d, (i, o)
    st, st_exact, st_how = steiner_cells(pts, dw_max)
    stp, stp_exact, stp_how = steiner_cells(pts_sup, dw_max)
    stp, stp_how = max((stp, stp_how), (st, st_how + " (pins only)"))
    old, old_plus = OLD[func]
    wire = max(pair, hpwl(pts) + 1, hpwl(pts_sup) + 1)
    L = max(old, wire)
    L_plus = max(old_plus, L, st, stp)
    u_val = blocks if u is None else u
    return dict(
        key=key, func=func, pins=len(pts), terminals=len(set(pts_sup)), full_dependency=all(len(dep[o]) == len(ins) for o in outs),
        blocks_in_nbt=blocks, old_L=old, old_L_plus=old_plus,
        pair=pair, pair_at=pair_at, hpwl=hpwl(pts) + 1, hpwl_sup=hpwl(pts_sup) + 1,
        steiner=st, steiner_exact=st_exact, steiner_how=st_how,
        steiner_sup=stp, steiner_sup_how=stp_how,
        wire_L=wire, L=L, L_plus=L_plus, U=u_val, U_src=u_src,
        ratio_old=round(u_val / old, 1), ratio=round(u_val / L, 1), ratio_plus=round(u_val / L_plus, 1),
        notes=notes,
    )


def run(dw_max):
    strict, own = [], []
    for f in STRICT:
        if "rcell" in f:
            ins_pos, outs_pos = read_rcell(os.path.join(ROOT, f["rcell"]))
        else:
            ins_pos, outs_pos = read_interface(os.path.join(ROOT, f["iface"]))
            if not ins_pos:
                raise SystemExit(f"{f['key']}: no input positions in {f['iface']}")
        strict.append(evaluate(f["key"], f["func"], f["nbt"], ins_pos, outs_pos, f["u"], f["u_src"], dw_max))
    for name, func, d in OWN:
        ins_pos, outs_pos = read_interface(os.path.join(ROOT, d + name + ".interface.json"))
        own.append(evaluate(name if d == T else "pins-fixed/" + name, func, d + name + ".nbt", ins_pos, outs_pos,
                            None, "the fixture itself", dw_max))
    return strict, own


def table(rows):
    head = ["circuit", "pins", "old L", "pair", "hpwl", "hpwl+", "wire L", "L = max", "U", "U/old L", "U/L",
            "steiner", "steiner+", "L+", "U/L+"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(v) for v in [
            f"`{r['key']}`", r["pins"], r["old_L"], r["pair"], r["hpwl"], r["hpwl_sup"], r["wire_L"], r["L"],
            r["U"], r["ratio_old"], r["ratio"],
            f"{r['steiner']}" + ("" if r["steiner_exact"] else "*"), r["steiner_sup"], r["L_plus"], r["ratio_plus"],
        ]) + " |")
    return "\n".join(out)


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
    ap.add_argument("--dw-max", type=int, default=11, help="largest terminal count solved exactly")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    strict, own = run(args.dw_max)
    print("## Pinned problems (original pin geometry; U = best layout under the strict contract)\n")
    print(table(strict))
    print("\n## Every committed LNS fixture against its own pins\n")
    print(table(own))
    print("\n`*`: not exact (more terminals than --dw-max); a lower estimate of the Steiner minimum.")
    print("\n## Notes\n")
    for r in strict + own:
        how = f"steiner: {r['steiner_how']}; steiner+: {r['steiner_sup_how']}"
        print(f"- `{r['key']}`: pair at {r['pair_at']}; {how}; full dependency: {r['full_dependency']}; U: {r['U_src']}")
        for n in r["notes"]:
            print(f"  - {n}")
    if args.json:
        json.dump({"strict": strict, "own": own}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
