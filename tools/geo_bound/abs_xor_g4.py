"""Abstract-geometry experiments behind G4 (`docs/geometric_network_bound.md` 11절).

Each model lists the adjacency facts that the Lean files derive from S0 (torch under / beside
its block, repeater reads its back and drives its front, lever hangs on a block, repeater and
dust stand on a block) as choice groups over integer cells, and searches all placements
(`abs_geo.py`). "UNSAT" means no placement meets the facts; it is a measurement that guided
the Lean statements (`GeoTight4.lean`), not a proof.

Run: `python3 tools/geo_bound/abs_xor_g4.py` (about 4 minutes; the doubled `S(6,6)` model
takes most of it).
"""
import os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abs_geo  # noqa: E402
from abs_models import *  # noqa: E402,F403

BLOCKS = ['sa', 'sb', 'sc', 'sd', 's6']


def report(name, g, V):
    abs_geo.DISTINCT = None
    s = quiet_run(g, V, V[0])
    print(f"{name}: {'sat' if s else 'UNSAT'} ({len(s)} satisfiable choice combinations)", flush=True)
    show(s, V, 1)


def link(t, s, r):
    return [[('above', t, s)], [('rep', r, t, s)]]


def supp_c(r):
    out = [[('above', b, r)] for b in BLOCKS]
    out.append([('above', 's2', r), ('hang', 't2', 'sd'), ('above', 't2', 's2')])
    out.append([('above', 's2', r), ('hang', 't2', 'sd'), ('rep', 'r2', 't2', 's2')])
    out.append([('above', 's4', r), ('hang', 't4', 'sb'), ('above', 't4', 's4')])
    out.append([('above', 's4', r), ('hang', 't4', 'sb'), ('rep', 'r4', 't4', 's4')])
    return out


def group_c():
    """Tight, nodes in xorNodesC (survivors + S(2,2), S(4,4), R(3), R(5))."""
    g = [[[('hang', 't5', 'sa'), ('hang', 't3', 'sc')]], link('t5', 'sd', 'r5'), link('t3', 'sb', 'r3')]
    g.append(side('la', ['sa', 'sb'], ['ra'], ['sa', 'sb'], ['la', 'sa']))
    g.append(side('lb', ['sc', 'sd'], ['rc'], ['sc', 'sd'], ['lb', 'sc']))
    for r in ['ra', 'rc']:
        g.append(supp_c(r))
    V = ['sa', 'sb', 'sc', 'sd', 's6', 't5', 't3', 'la', 'lb', 'ra', 'rc', 'r5', 'r3',
         's2', 't2', 'r2', 's4', 't4', 'r4']
    report('C: xorNodesC tight', g, V)


def group_da():
    """Tight, nodes in xorNodesDa (D(10) on S(10,0)), R(5) case (the torch case is a direct
    dust-lighting contradiction in Lean)."""
    g = [[[('hang', 't5', 'sa'), ('hang', 't3', 'sc'), ('above', 't3', 'sb'), ('hang', 'la', 'sb'),
           ('above', 'sa', 'da'), ('rep', 'r5', 't5', 'sd')]]]
    g.append(side('lb', ['sc', 'sd'], ['rc'], ['sc', 'sd'], ['lb', 'sc']))
    g.append(stand('rc', BLOCKS))
    g.append(stand('r5', BLOCKS))
    report('C: xorNodesDa tight, R(5) link', g,
           ['sa', 'sb', 'sc', 'sd', 's6', 't5', 't3', 'la', 'lb', 'rc', 'r5', 'da'])


BASE_A = [('above', 't5', 'sd'), ('hang', 't5', 'sa'), ('above', 't3', 'sb'), ('hang', 't3', 'sc')]


def group_a_r10x2():
    """Group A survivor with R(10) on two cells, everything else on one."""
    g = [[BASE_A]]
    g.append(side('la', ['sa', 'sb'], ['ra1', 'ra2'], ['sa', 'sb'], ['la', 'sa']))
    g.append(side('lb', ['sc', 'sd'], ['rc'], ['sc', 'sd'], ['lb', 'sc']))
    for r in ['ra1', 'ra2', 'rc']:
        g.append(stand(r, BLOCKS))
    report('A: R(10) doubled', g, ['sa', 'sb', 'sc', 'sd', 's6', 't5', 't3', 'la', 'lb', 'ra1', 'ra2', 'rc'])


def s6_sources(cells, r24, has_r6):
    c1 = ['T2'] + (['R2'] if r24 == 'R2' else []) + (['R6'] if has_r6 else [])
    c2 = ['T4'] + (['R4'] if r24 == 'R4' else []) + (['R6'] if has_r6 else [])
    out = []
    for a1 in itertools.permutations(c1, len(cells)):
        for a2 in itertools.permutations(c2, len(cells)):
            used, ok = {}, True
            for c, s in list(zip(cells, a1)) + list(zip(cells, a2)):
                if s in used and used[s] != c:
                    ok = False
                used[s] = c
            if not ok:
                continue
            atoms = []
            for s, c in used.items():
                if s == 'T2': atoms.append(('above', 't2', c))
                if s == 'T4': atoms.append(('above', 't4', c))
                if s == 'R2': atoms.append(('rep', 'r2', 't2', c))
                if s == 'R4': atoms.append(('rep', 'r4', 't4', c))
            if 'R6' in used:
                c = used['R6']
                for b in [x for x in cells if x != c]:
                    out.append(atoms + [('rep', 'r6', b, c)])
            else:
                out.append(atoms)
    return out


def group_a_s6x2():
    """Group A survivors with S(6,6) on two cells (all four survivor variants)."""
    base = BASE_A + [('hang', 't2', 'sd'), ('hang', 't4', 'sb')]
    for r24 in ['R2', 'R4']:
        for has_r6 in [False, True]:
            cells = ['s6a', 's6b']
            bl = ['sa', 'sb', 'sc', 'sd'] + cells
            g = [[base]]
            g.append(side('la', ['sa', 'sb'], ['ra'], ['sa', 'sb'], ['la', 'sa']))
            g.append(side('lb', ['sc', 'sd'], ['rc'], ['sc', 'sd'], ['lb', 'sc']))
            g.append(s6_sources(cells, r24, has_r6))
            reps = ['ra', 'rc', r24.lower()] + (['r6'] if has_r6 else [])
            for r in reps:
                g.append(stand(r, bl))
            V = ['sa', 'sb', 'sc', 'sd', 't5', 't3', 't2', 't4', 'la', 'lb'] + reps + cells
            report(f'A: S(6,6) doubled ({r24}, {"R6" if has_r6 else "D6"})', g, V)


def group_b(lever_dust_adjacent):
    """Group B: S(10,0) on two cells (dust support, torch support), D(10) on the first; with
    or without the fact that D(10) is driven by the adjacent lever a (`WireRanked.dust`)."""
    atoms = [('hang', 't5', 'sa2'), ('above', 't5', 'sd'), ('hang', 't3', 'sc'), ('above', 't3', 'sb'),
             ('hang', 'la', 'sb'), ('above', 'sa1', 'da'), ('adj', 'da', 'sa2')]
    atoms += [('nadj', x, 'da') for x in ['sb', 'sc', 'sd', 's6']]
    if lever_dust_adjacent:
        atoms.append(('adj', 'da', 'la'))
    bl = ['sa1', 'sa2', 'sb', 'sc', 'sd', 's6']
    g = [[atoms], side('lb', ['sc', 'sd'], ['rc'], ['sc', 'sd'], ['lb', 'sc']), stand('rc', bl)]
    report(f'B: S(10,0) doubled, lever-dust adjacency={lever_dust_adjacent}', g,
           ['sa1', 'sa2', 'sb', 'sc', 'sd', 's6', 't5', 't3', 'la', 'lb', 'rc', 'da'])


def group_a_plus_t9():
    """A survivor plus one dangling torch T(9) (cases 0 and 3) hanging on S(6,6): one extra
    cell, the layout is tight for the 14 nodes. T(9) under S(13,13) gives its cases 0 and 3,
    so `~a` need not stand under it; case 2 still needs lever b or R(12)."""
    g = [[[('hang', 't9', 's6'), ('above', 't9', 'sd'), ('hang', 't5', 'sa'),
           ('above', 't3', 'sb'), ('hang', 't3', 'sc')]]]
    g.append(side('la', ['sa', 'sb'], ['ra'], ['sa', 'sb'], ['la', 'sa']))
    g.append(side('lb', ['sc', 'sd'], ['rc'], ['sc', 'sd'], ['lb', 'sc']))
    for r in ['ra', 'rc']:
        g.append(stand(r, BLOCKS))
    report('A + T(9): extra torch under S(13,13)', g,
           ['sa', 'sb', 'sc', 'sd', 's6', 't9', 't5', 't3', 'la', 'lb', 'ra', 'rc'])


if __name__ == '__main__':
    if sys.argv[1:] == ['t9']:
        group_a_plus_t9()
        sys.exit()
    group_c()
    group_da()
    group_a_r10x2()
    group_b(False)
    group_b(True)
    group_a_s6x2()
