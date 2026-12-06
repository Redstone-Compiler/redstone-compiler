"""Slack experiment for the XOR2 survivors (`docs/geometric_network_bound.md` 9절).

Same node placements as `xor_tight.py` (one cell per survivor node, the forced edges),
but a repeater or dust whose cell below is empty gets an extra solid block there. The
script reports, per edge variant, how many extra blocks the placements need and checks
S0 (`s0.py`) on the placements with the fewest extras. This is a restricted model of
slack (extra cells are only supports, every node keeps one cell), so its result is a
measurement, not a bound.

Run: `python3 tools/geo_bound/xor_slack.py`.
"""
import os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xor_tight import *  # noqa: E402,F403
import xor_tight as T  # noqa: E402

def supports(c):
    """Extra solids under unsupported repeaters/dust, or None if a non-solid is there."""
    extra = set()
    for p, b in c.items():
        if b[0] in ('rep', 'dust'):
            q = st(p, 'D')
            bq = c.get(q)
            if bq is None:
                extra.add(q)
            elif bq[0] != 'solid':
                return None
    return extra

hist = Counter()
best = {}
def leaf(c10, la, lb, out, variant):
    ex = supports(c10)
    if ex is None:
        return
    hist[(variant, len(ex))] += 1
    full = dict(c10)
    for q in ex:
        full[q] = ('solid',)
    n = len(full)
    if variant not in best or n < best[variant][0]:
        best[variant] = (n, 0, 0)
    if n <= best[variant][0] + 1:
        ok = check(full, la, lb, out)
        b = best[variant]
        if n == b[0]:
            best[variant] = (n, b[1] + 1, b[2] + (1 if ok else 0))
        if ok:
            valid.append((n, sorted(full.items())))
valid = []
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
                                        leaf(c10, la, lb, out, VARIANT[0])

VARIANT = [None]
for la_sa in (True, False):
    for lb_sc in (True, False):
        for t2u in (True, False):
            for orep in (True, False):
                VARIANT[0] = (la_sa, lb_sc, t2u, orep)
                search(la_sa, lb_sc, t2u, orep)
for v in sorted(best):
    n, cnt, ok = best[v]
    ex = sorted((k[1], m) for k, m in hist.items() if k[0] == v)
    print(f"lever_a_on_Sa={v[0]} lever_b_on_Sc={v[1]} T2_under_S6={v[2]} out_rep={v[3]}: "
          f"min_blocks={n} placements_at_min={cnt} S0_valid_at_min={ok} extras_hist={ex}", flush=True)
print('variants with placements', len(best), 'of 16')
print('S0-valid placements within min+1:', len(valid), 'least blocks', min((v[0] for v in valid), default=None))
