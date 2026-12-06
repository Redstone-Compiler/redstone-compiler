"""Tight-embedding search for the XOR2 survivors of the G2 interference bound.

`docs/geometric_network_bound.md` 8절. At budget 15 the bound with the G2 terms leaves
four node sets (all wires repeaters, output dust or repeater). A 15-block layout would be
tight: every non-air cell is a lever or the single cell of one node. The search places
one cell per node along the edges every such network must have (torch on its
complement block, the torches under the d/b blocks, the XOR block's torch and
repeater, the a/b repeaters reading a lever or a lever block) in all 16 edge variants,
and checks S0 (`s0.py`, a re-implementation of `Physics.lean`) on the four input cases.

Run: `python3 tools/geo_bound/xor_tight.py`. Measured result: no variant has a single
placement that meets the adjacencies, so S0 is never consulted.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s0 import *  # noqa: E402,F403

H = ['E', 'W', 'S', 'N']

def attach_opts(block):
    yield st(block, 'U'), 'F'
    for e in H:
        yield st(block, e), OPP[e]

def put(cells, p, b):
    if p in cells:
        return None
    c = dict(cells); c[p] = b
    return c

def check(cells, la, lb, out):
    w = World(cells)
    if not support_ok(w):
        return False
    for a in (0, 1):
        for bb in (0, 1):
            S = settle(w, {la: bool(a), lb: bool(bb)})
            if S is None or on(w, S, out) != bool(a ^ bb):
                return False
    return True

def facing(block):
    """Repeater cells facing `block`: (pos, block, back)."""
    for e in H:
        r = st(block, e)
        yield r, ('rep', e), st(r, e)

def torch_on(block):
    for p, a in attach_opts(block):
        yield p, ('torch', a)

def torch_hung(p):
    """A torch at p hanging on a new block: (torch block, support pos)."""
    for a in ['F'] + H:
        yield ('torch', a), st(p, attdir(a))

stats = {'leaves': 0, 'hits': 0}
hits = []

def lever_src(cells, lever_block, src):
    """`src` must be the lever cell (on lever_block) or the lever block itself."""
    if src == lever_block:
        for p, a in attach_opts(lever_block):
            c = put(cells, p, ('sw', a))
            if c:
                yield c, p
    else:
        for p, a in attach_opts(lever_block):
            if p == src:
                c = put(cells, p, ('sw', a))
                if c:
                    yield c, p

def search(lever_a_on_sa, lever_b_on_sc, s6_t2_under, out_rep):
    Sa = (0, 0, 0)
    base = {Sa: ('solid',)}
    for t5, bt5 in torch_on(Sa):
        c = put(base, t5, bt5)
        Sd = st(t5, 'U'); c = c and put(c, Sd, ('solid',))
        if not c: continue
        # T2 hangs on Sd; T4 hangs on Sb. One of them is under S6, the other feeds the repeater.
        for t2, bt2 in torch_on(Sd):
            c2 = put(c, t2, bt2)
            if not c2: continue
            if s6_t2_under:
                S6 = st(t2, 'U'); c3 = put(c2, S6, ('solid',))
                if not c3: continue
                gen = place_t4_via_rep(c3, S6)
            else:
                gen = place_s6_t4_under(c2, t2)
            for c4, S6, Sb in gen:
                # T3 under Sb, hung on new Sc.
                t3 = st(Sb, 'D')
                for bt3, Sc in torch_hung(t3):
                    c5 = put(c4, t3, bt3)
                    c5 = c5 and put(c5, Sc, ('solid',))
                    if not c5: continue
                    # Ra: faces Sb (lever a on Sa) or Sa (lever a on Sb).
                    ra_target, la_block = (Sb, Sa) if lever_a_on_sa else (Sa, Sb)
                    rc_target, lb_block = (Sd, Sc) if lever_b_on_sc else (Sc, Sd)
                    for ra, bra, asrc in facing(ra_target):
                        c6 = put(c5, ra, bra)
                        if not c6: continue
                        # Ra reads lever a (or the block it hangs on).
                        for c7, la in lever_src(c6, la_block, asrc):
                            for rc, brc, bsrc in facing(rc_target):
                                c8 = put(c7, rc, brc)
                                if not c8: continue
                                for c9, lb in lever_src(c8, lb_block, bsrc):
                                    for c10, out in outputs(c9, S6, out_rep):
                                        if len(c10) != 15: continue
                                        stats['leaves'] += 1
                                        if check(c10, la, lb, out):
                                            stats['hits'] += 1
                                            hits.append(sorted(c10.items()))

def place_t4_via_rep(c3, S6):
    # R4 faces S6 and reads T4; T4 hangs on new Sb.
    for r4, br4, t4 in facing(S6):
        c = put(c3, r4, br4)
        if not c: continue
        for bt4, Sb in torch_hung(t4):
            c2 = put(c, t4, bt4)
            c2 = c2 and put(c2, Sb, ('solid',))
            if c2:
                yield c2, S6, Sb

def place_s6_t4_under(c2, t2):
    # R2 reads T2 and faces S6; T4 under S6 hangs on new Sb.
    for e in H:
        r2 = st(t2, OPP[e])          # repeater beside the torch, reading it from side e
        br2 = ('rep', e)
        if st(r2, e) != t2: continue
        c = put(c2, r2, br2)
        if not c: continue
        S6 = st(r2, OPP[e])
        c3 = put(c, S6, ('solid',))
        if not c3: continue
        t4 = st(S6, 'D')
        for bt4, Sb in torch_hung(t4):
            c4 = put(c3, t4, bt4)
            c4 = c4 and put(c4, Sb, ('solid',))
            if c4:
                yield c4, S6, Sb

def outputs(c, S6, out_rep):
    if out_rep:
        for e in H:
            r6 = st(S6, e)
            cc = put(c, r6, ('rep', OPP[e]))
            if cc:
                yield cc, r6
    else:
        d6 = st(S6, 'U')
        cc = put(c, d6, ('dust',))
        if cc:
            yield cc, d6

if __name__ == '__main__':
    for la_sa in (True, False):
        for lb_sc in (True, False):
            for t2u in (True, False):
                for orep in (True, False):
                    stats['leaves'] = 0; stats['hits'] = 0
                    search(la_sa, lb_sc, t2u, orep)
                    print(f"lever_a_on_Sa={la_sa} lever_b_on_Sc={lb_sc} T2_under_S6={t2u} out_rep={orep}: "
                          f"placements={stats['leaves']} S0-valid={stats['hits']}", flush=True)
    print('total hits', len(hits))
    for h in hits[:3]:
        print(h)
