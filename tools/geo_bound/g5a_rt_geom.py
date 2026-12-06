"""Generate the G5a geometry lemma `rt_geom` (`formal/RedstoneFormal/Domain/GeoTight5R.lean`).

`docs/geometric_network_bound.md` 11절. The lemma states that a tight XOR2 layout in which `~a`
reaches `S(13,13)` through the torch repeater `R(5)` has no placement: the adjacency facts
(torch hangs on its block, repeater reads its back and drives its front, lever hangs on a block)
and seven distinctness facts are inconsistent over integer cells.

The proof is a case split. The script searches it, then prints Lean:

1. Split the coarse disjunctions first (which lever powers which block, above or beside).
   A branch is closed when the equalities collected so far are inconsistent or put two cells
   that must differ on the same cell (difference-constraint union-find below); the Lean leaf
   is `omega`, with the open disjunctions cleared so `omega` does not split them.
2. A branch where only horizontal unit steps (`HU`) are left and whose naive split would need
   more than `inline_max` leaves becomes a separate lemma `rt_vN` over the unit steps
   `(a_i, b_i)`: every cell is `sa` plus an integer combination of them (symbolic union-find),
   the cycles of the constraint graph become linear equations, and the needed distinctness
   facts become `x ≠ 0 ∨ y ≠ 0`. Its proof splits the steps with `rfl` patterns; a leaf is
   `decide` on closed arithmetic, or `omega` from the bounds and parity of the open steps.
   The call site discharges each hypothesis by `omega` from the position equalities.

The output is checked by Lean, so the search heuristics only affect proof size, not
soundness. Run: `python3 tools/geo_bound/g5a_rt_geom.py > /tmp/rt.lean` (about 6 s); the
file pastes the lemmas between `XorTightC5` and `xorC5_tight_false`.
"""
import itertools, sys

# Facts: ('eq', a, ca, b, cb, k)  means a.ca = b.cb + k (difference form)
#        ('lin3', f, r, b, c)     means f.c - r.c = r.c - b.c (a repeater's front)
#        ('or', [alt, ...], ...)  a disjunction (unit steps carry 'hu', p, q)
#        ('and', [fact, ...])


C = ['x', 'y', 'z']
H4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def Above(p, q):
    return ('and', [('eq', q, 'x', p, 'x', 0), ('eq', q, 'y', p, 'y', 0), ('eq', q, 'z', p, 'z', 1)])


def HU(p, q):  # HU (q.x - p.x) (q.y - p.y)
    return ('or', [('and', [('eq', q, 'x', p, 'x', u), ('eq', q, 'y', p, 'y', v)]) for u, v in H4], 'hu', p, q)


def Beside(p, q):
    return ('and', [('eq', q, 'z', p, 'z', 0), HU(p, q)])


def Hang(p, q):
    return ('or', [Above(q, p), Beside(p, q)])


def Rep(r, b, f):
    return ('and', [Beside(r, b), ('eq', f, 'z', r, 'z', 0), ('lin3', f, r, b, 'x'), ('lin3', f, r, b, 'y')])


def Same(p, q):
    return ('and', [('eq', p, 'x', q, 'x', 0), ('eq', p, 'y', q, 'y', 0), ('eq', p, 'z', q, 'z', 0)])


def And(*a):
    return ('and', list(a))


def Or(*a):
    return ('or', list(a))


class UF:
    def __init__(self):
        self.par = {}

    def find(self, a):
        if a not in self.par:
            self.par[a] = (a, 0)
        p, k = self.par[a]
        if p == a:
            return a, 0
        r, k2 = self.find(p)
        self.par[a] = (r, k + k2)
        return r, k + k2

    def union(self, a, b, k):  # a = b + k ; returns False on conflict
        ra, ka = self.find(a)
        rb, kb = self.find(b)
        if ra == rb:
            return ka == kb + k
        # a = ra + ka, b = rb + kb ; ra = rb + kb + k - ka
        self.par[ra] = (rb, kb + k - ka)
        return True

    def off(self, a, b):
        ra, ka = self.find(a)
        rb, kb = self.find(b)
        return ka - kb if ra == rb else None


def consistent(eqs, lin3s, diffs):
    """Return None if no contradiction found, else ('omega',) or ('diff', p, q)."""
    uf = UF()
    for (a, ca, b, cb, k) in eqs:
        if not uf.union((a, ca), (b, cb), k):
            return ('omega',)
    changed = True
    while changed:
        changed = False
        for (f, r, b, c) in lin3s:
            d = uf.off((b, c), (r, c))
            if d is not None and uf.off((f, c), (r, c)) is None:
                uf.union((f, c), (r, c), -d); changed = True
            elif d is not None and uf.off((f, c), (r, c)) != -d:
                return ('omega',)
            e = uf.off((f, c), (r, c))
            if e is not None and uf.off((b, c), (r, c)) is None:
                uf.union((b, c), (r, c), -e); changed = True
    for p, q in diffs:
        if all(uf.off((p, c), (q, c)) == 0 for c in C):
            return ('diff', p, q)
    return None


class Gen:
    def __init__(self, hyps, diffs):
        self.n = 0
        self.hyps = hyps          # list of (name, fact)
        self.diffs = diffs        # list of (name, p, q)
        self.leaves = 0
        self.used = set()

    def fresh(self, pre):
        self.n += 1
        return f'{pre}{self.n}'

    def flatten(self, fact):
        """Returns (pattern, eqs, lin3s, ors) where ors = list of (name, fact)."""
        k = fact[0]
        if k == 'eq':
            return ('e', [fact[1:]], [], [])
        if k == 'lin3':
            return ('l', [], [fact[1:]], [])
        if k == 'or':
            nm = self.fresh('o')
            return (nm, [], [], [(nm, fact)])
        if k == 'and':
            pats, E, L, O = [], [], [], []
            for c in fact[1]:
                p, e, l, o = self.flatten(c)
                pats.append(p); E += e; L += l; O += o
            return ('⟨' + ', '.join(pats) + '⟩', E, L, O)
        raise ValueError(k)

    def fix_names(self, pat):
        # replace placeholder 'e'/'l' with fresh names (for Lean, names must be fresh but unused)
        out = []
        i = 0
        toks = pat.replace('⟨', ' ⟨ ').replace('⟩', ' ⟩ ').replace(',', ' , ').split()
        for t in toks:
            if t in ('e', 'l'):
                out.append(self.fresh(t))
            else:
                out.append(t)
        s = ' '.join(out)
        return s.replace(' ⟨ ', '⟨').replace('⟨ ', '⟨').replace(' ⟩', '⟩').replace(' , ', ', ')

    def check(self, eqs, lin3s):
        return consistent(eqs, lin3s, [(p, q) for _, p, q in self.diffs])

    def leaf(self, res, ors, ind):
        self.leaves += 1
        cl = ' '.join(n for n, _ in ors)
        pre = (ind + f'clear {cl}\n') if cl else ''
        if res[0] == 'omega':
            return pre + ind + 'omega\n'
        p, q = res[1], res[2]
        nm = [n for n, a, b in self.diffs if (a, b) == (p, q)][0]
        self.used.add(nm)
        return pre + ind + f'exact absurd {nm} (by unfold Diff; omega)\n'

    def score(self, eqs, lin3s, o):
        nm, fact = o
        closed = 0
        for alt in fact[1]:
            save = self.n
            _, e, l, _ = self.flatten(alt)
            self.n = save
            if self.check(eqs + e, lin3s + l):
                closed += 1
        return (closed - len(fact[1]), -len(fact[1]))

    def size(self, eqs, lin3s, ors, depth):
        """Number of leaves with greedy choice (for lookahead)."""
        if self.check(eqs, lin3s):
            return 1
        if not ors or depth == 0:
            return 10 ** 6 if not ors else 3
        best = None
        for o in ors:
            tot = 0
            for alt in o[1][1]:
                save = self.n
                _, e, l, O = self.flatten(alt)
                self.n = save
                rest = [x for x in ors if x is not o] + O
                tot += self.size(eqs + e, lin3s + l, rest, depth - 1)
                if best is not None and tot >= best:
                    break
            if best is None or tot < best:
                best = tot
        return best

    def choose(self, eqs, lin3s, ors, look):
        best, bo = None, None
        coarse = [o for o in ors if len(o[1]) < 3]
        if coarse:
            ors = coarse
        for o in ors:
            tot = 0
            for alt in o[1][1]:
                save = self.n
                _, e, l, O = self.flatten(alt)
                self.n = save
                rest = [x for x in ors if x is not o] + O
                tot += self.size(eqs + e, lin3s + l, rest, look)
                if best is not None and tot >= best:
                    break
            if best is None or tot < best:
                best, bo = tot, o
        return bo

    def rec(self, eqs, lin3s, ors, ind, look):
        res = self.check(eqs, lin3s)
        if res:
            return self.leaf(res, ors, ind)
        if not ors:
            raise RuntimeError('satisfiable branch: ' + repr(eqs))
        if not any(len(x[1][1]) < 3 for x in ors) and not getattr(self, 'infine', False):
            self.infine = True
            l0, n0, u0 = self.leaves, self.n, set(self.used)
            r = self.rec(eqs, lin3s, ors, ind, look)
            self.infine = False
            if self.leaves - l0 <= self.inline_max:
                return r
            self.leaves, self.n, self.used = l0, n0, u0
            return self.vec_call(eqs, lin3s, ors, ind)
        o = self.choose(eqs, lin3s, ors, look)
        nm, fact = o
        alts = []
        for alt in fact[1]:
            p, e, l, O = self.flatten(alt)
            alts.append((self.fix_names(p), e, l, O))
        rest = [x for x in ors if x is not o]
        out = ind + f'rcases {nm} with ' + ' | '.join(a[0] for a in alts) + '\n'
        for p, e, l, O in alts:
            body = self.rec(eqs + e, lin3s + l, rest + O, ind + '  ', look)
            out += ind + '· ' + body[len(ind) + 2:] if body.startswith(ind + '  ') else body
        return out

    def run(self, look=1):
        eqs, lin3s, ors, intro = [], [], [], ''
        for name, fact in self.hyps:
            p, e, l, O = self.flatten(fact)
            p = self.fix_names(p)
            eqs += e; lin3s += l; ors += O
            if p.startswith('o') and fact[0] == 'or':
                # rename top-level or to the hypothesis name
                ors[-1] = (name, ors[-1][1])
            else:
                intro += f'  obtain {p} := {name}\n'
        return intro + self.rec(eqs, lin3s, ors, '  ', look)

# ---------------------------------------------------------------------------------------
# Unit-step lemmas



def lin_str(d, sub=None):
    terms = [(c, None if v == 1 else (sub[v] if sub else v)) for v, c in sorted(d.items(), key=lambda t: (t[0] == 1, str(t[0]))) if c]
    if not terms:
        return '0'
    out = ''
    for i, (c, n) in enumerate(terms):
        a = abs(c)
        body = str(a) if n is None else (n if a == 1 else f'{a} * {n}')
        if i == 0:
            out = ('-' + body) if c < 0 else body
        else:
            out += (' - ' if c < 0 else ' + ') + body
    return out


def dadd(a, b, s=1):
    r = dict(a)
    for k, v in b.items():
        r[k] = r.get(k, 0) + s * v
        if r[k] == 0:
            del r[k]
    return r


class SUF:
    def __init__(self):
        self.par = {}

    def find(self, a):
        if a not in self.par:
            self.par[a] = (a, {})
        p, k = self.par[a]
        if p == a:
            return a, {}
        r, k2 = self.find(p)
        k3 = dadd(k, k2)
        self.par[a] = (r, k3)
        return r, k3

    def union(self, a, b, k):
        """a = b + k. Returns None, or the residual that must vanish (a cycle)."""
        ra, ka = self.find(a)
        rb, kb = self.find(b)
        if ra == rb:
            return dadd(dadd(ka, kb, -1), k, -1)
        self.par[ra] = (rb, dadd(dadd(kb, k), ka, -1))
        return None

    def off(self, a, b):
        ra, ka = self.find(a)
        rb, kb = self.find(b)
        return dadd(ka, kb, -1) if ra == rb else None


def ev(d, asg):
    return sum(v * (1 if kk == 1 else asg[kk]) for kk, v in d.items())


def vec_call(self, eqs, lin3s, ors, ind):
    hus = []
    for nm, fact in ors:
        assert fact[2] == 'hu'
        hus.append((nm, fact[3], fact[4]))
    k = len(hus)
    uf = {c: SUF() for c in C}
    cycles = []
    for (a, ca, b, cb, kk) in eqs:
        assert ca == cb
        r = uf[ca].union((a, ca), (b, cb), {1: kk} if kk else {})
        if r:
            cycles.append(r)
    for i, (nm, p, q) in enumerate(hus):
        for c, vn in (('x', f'a{i}'), ('y', f'b{i}')):
            r = uf[c].union((q, c), (p, c), {vn: 1})
            if r:
                cycles.append(r)
    changed = True
    while changed:
        changed = False
        for (f, r_, b, c) in lin3s:
            d = uf[c].off((b, c), (r_, c))
            e = uf[c].off((f, c), (r_, c))
            if d is not None and e is None:
                uf[c].union((f, c), (r_, c), {kk: -v for kk, v in d.items()}); changed = True
            elif e is not None and d is None:
                uf[c].union((b, c), (r_, c), {kk: -v for kk, v in e.items()}); changed = True
    for (f, r_, b, c) in lin3s:
        d = uf[c].off((b, c), (r_, c))
        e = uf[c].off((f, c), (r_, c))
        assert d is not None and e is not None
        cycles.append(dadd(e, d))
    cyc = []
    for c in cycles:
        if c and c not in cyc and {k2: -v for k2, v in c.items()} not in cyc:
            cyc.append(c)
    cycles = cyc
    cand = []
    for (dn, p, q) in self.diffs:
        oz = uf['z'].off((p, 'z'), (q, 'z'))
        if oz is None:
            raise RuntimeError('z not connected ' + p + q)
        if oz:
            continue
        ox = uf['x'].off((p, 'x'), (q, 'x'))
        oy = uf['y'].off((p, 'y'), (q, 'y'))
        if ox is None or oy is None:
            raise RuntimeError('xy not connected ' + p + q)
        cand.append((dn, ox, oy))
    vars_ = [v for i in range(k) for v in (f'a{i}', f'b{i}')]
    sat_sets = []
    for combo in itertools.product(range(4), repeat=k):
        asg = {}
        for i, j in enumerate(combo):
            asg[f'a{i}'], asg[f'b{i}'] = H4[j]
        if any(ev(c, asg) != 0 for c in cycles):
            continue
        viol = frozenset(dn for dn, ox, oy in cand if ev(ox, asg) == 0 and ev(oy, asg) == 0)
        if not viol:
            raise RuntimeError('vector branch satisfiable')
        sat_sets.append(viol)
    chosen = []
    rem = list(sat_sets)
    while rem:
        cnt = {}
        for sset in rem:
            for dn in sset:
                cnt[dn] = cnt.get(dn, 0) + 1
        best = max(sorted(cnt), key=lambda d: cnt[d])
        chosen.append(best)
        rem = [sset for sset in rem if best not in sset]
    cmap = {dn: (ox, oy) for dn, ox, oy in cand}

    def dead(asg):
        for j, c in enumerate(cycles):
            if all(kk == 1 or kk in asg for kk in c) and ev(c, asg) != 0:
                return f'c{j}'
        for j, c in enumerate(cycles):
            known = sum(v * (1 if kk == 1 else asg[kk]) for kk, v in c.items() if kk == 1 or kk in asg)
            free = sum(abs(v) for kk, v in c.items() if kk != 1 and kk not in asg)
            if abs(known) > free:
                return '!omega'
        # parity of x-cycle + y-cycle pairs
        for cx in cycles:
            if any(kk != 1 and kk[0] == 'b' for kk in cx):
                continue
            cy = {'b' + kk[1:]: v for kk, v in cx.items() if kk != 1}
            for c2 in cycles:
                if {kk: v for kk, v in c2.items() if kk != 1} != cy:
                    continue
                par = 0
                for kk, v in list(cx.items()) + list(c2.items()):
                    if kk == 1:
                        par += v
                    elif kk in asg:
                        par += v * asg[kk]
                for kk, v in cx.items():
                    if kk != 1 and kk not in asg:
                        par += v
                if par % 2 != 0:
                    return '!omega'
        for dn in chosen:
            ox, oy = cmap[dn]
            if all(kk == 1 or kk in asg for kk in list(ox) + list(oy)) and ev(ox, asg) == 0 and ev(oy, asg) == 0:
                return dn
        return None

    def count(asg, order):
        if dead(asg):
            return 1
        i = order[0]
        t = 0
        for j in range(4):
            a2 = dict(asg); a2[f'a{i}'], a2[f'b{i}'] = H4[j]
            t += count(a2, order[1:])
        return t

    order, left = [], list(range(k))
    while left:
        best = None
        for i in left:
            c = count({}, order + [i] + [x for x in left if x != i])
            if best is None or c < best[0]:
                best = (c, i)
        order.append(best[1]); left.remove(best[1])
    leaves = [0]

    def gen(asg, order, ind2):
        dn = dead(asg)
        if dn == '!omega':
            leaves[0] += 1
            cl = ' '.join(chosen)
            return ind2 + (f'clear {cl}\n' + ind2 if cl else '') + 'omega\n'
        if dn:
            leaves[0] += 1
            return ind2 + f'exact absurd {dn} (by decide)\n'
        i = order[0]
        out = ind2 + f'rcases h{i} with ' + ' | '.join(['⟨rfl, rfl⟩'] * 4) + '\n'
        for j in range(4):
            a2 = dict(asg); a2[f'a{i}'], a2[f'b{i}'] = H4[j]
            body = gen(a2, order[1:], ind2 + '  ')
            out += ind2 + '· ' + body[len(ind2) + 2:]
        return out

    proof = ''.join(f'  have p{i} := HU.odd h{i}\n  have q{i} := HU.bnd h{i}\n' for i in range(k)) + gen({}, order, '  ')
    self.vcount = getattr(self, 'vcount', 0) + 1
    lname = f'{self.prefix}_v{self.vcount}'
    hyps = [f'(h{i} : HU a{i} b{i})' for i in range(k)]
    hyps += [f'(c{j} : {lin_str(c)} = 0)' for j, c in enumerate(cycles)]
    hyps += [f'({dn} : {lin_str(cmap[dn][0])} ≠ 0 ∨ {lin_str(cmap[dn][1])} ≠ 0)' for dn in chosen]
    stmt = (f'theorem {lname} ({" ".join(vars_)} : Int)\n    ' + '\n    '.join(hyps) +
            ' : False := by\n' + proof)
    self.lemmas.append(stmt)
    print(f'  {lname}: k={k} cycles={len(cycles)} diffs={len(chosen)} sat={len(sat_sets)} leaves={leaves[0]}',
          file=sys.stderr)
    sub = {}
    for i, (nm, p, q) in enumerate(hus):
        sub[f'a{i}'] = f'({q}.x - {p}.x)'
        sub[f'b{i}'] = f'({q}.y - {p}.y)'
    args = ' '.join(f'{sub[f"a{i}"]} {sub[f"b{i}"]}' for i in range(k))
    hargs = ' '.join(nm for nm, p, q in hus)
    cargs = ' '.join('(by omega)' for _ in cycles)
    dargs = ' '.join(f'(by unfold Diff at {dn}; omega)' for dn in chosen)
    for dn in chosen:
        self.used.add(dn)
    self.leaves += 1
    lines = [f'exact {lname} {args}', f'  {hargs} {cargs}'.rstrip(), f'  {dargs}'.rstrip()]
    return ''.join(ind + x + '\n' for x in lines if x.strip())


Gen.vec_call = vec_call
Gen.inline_max = 16
Gen.prefix = 'rt'
_old_init = Gen.__init__


def _init(self, *a, **k):
    _old_init(self, *a, **k)
    self.lemmas = []


Gen.__init__ = _init


# ---------------------------------------------------------------------------------------
# The `R(5)` lemma of G5a

def rt_hyps(h5):
    return [
        ('h1', Rep('r5', 't5', 'sd')),
        ('h2', Hang('t5', 'sa')),
        ('h3', Above('t3', 'sb')),
        ('h4', Hang('t3', 'sc')),
        ('h5', h5),
        ('h6', Or(And(Hang('lb', 'sc'), Rep('rc', 'bc', 'sd')), And(Hang('lb', 'sd'), Rep('rc', 'bc', 'sc')))),
        ('h7', Or(Same('ba', 'la'), Same('ba', 'sa'))),
        ('h8', Or(Same('bc', 'lb'), Same('bc', 'sc'))),
    ]


# The distinctness facts the lemma may use (the main proof supplies them from block kinds and
# classes). Found by a greedy minimisation over all 55 pairs; fixed here so that the statement
# of `rt_geom` does not depend on search heuristics.
RT_DIFFS = [('sa', 'r5'), ('sb', 'rc'), ('t5', 'la'), ('t3', 'lb'), ('t3', 'rc'), ('lb', 'ra'), ('rc', 'r5')]
H5 = {'1': And(Hang('la', 'sa'), Rep('ra', 'ba', 'sb')), '2': And(Hang('la', 'sb'), Rep('ra', 'ba', 'sa'))}
H5_LEAN = {'1': 'Hang la sa ∧ Rep ra ba sb', '2': 'Hang la sb ∧ Rep ra ba sa'}
COMMON = '''{sa sb sc sd t5 t3 la lb ra rc ba bc r5 : Pos}
    (h1 : Rep r5 t5 sd) (h2 : Hang t5 sa) (h3 : Above t3 sb) (h4 : Hang t3 sc)'''
REST = '''(h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h7 : Same ba la ∨ Same ba sa) (h8 : Same bc lb ∨ Same bc sc)'''


def main():
    diffs = [(f'd_{p}_{q}', p, q) for p, q in RT_DIFFS]
    dargs = '\n    '.join(f'({n} : Diff {p} {q})' for n, p, q in diffs)
    dnames = ' '.join(n for n, _, _ in diffs)
    out, halves = [], []
    vcount = 0
    for side in ['1', '2']:
        g = Gen(rt_hyps(H5[side]), diffs)
        g.vcount = vcount
        body = g.run(1)
        vcount = g.vcount
        unused = sorted(set(n for n, _, _ in diffs) - g.used)
        print(f'-- rt_geom_{side}: leaves={g.leaves} unused diffs={unused}', file=sys.stderr)
        out += g.lemmas
        halves.append(f'''set_option linter.unusedVariables false in
/-- `rt_geom`, lever `a` {'on `sa`, `R(10)` driving `sb`' if side == '1' else 'on `sb`, `R(10)` driving `sa`'}
(generated by `tools/geo_bound/g5a_rt_geom.py`). -/
theorem rt_geom_{side} {COMMON}
    (h5 : {H5_LEAN[side]})
    {REST}
    {dargs} : False := by
{body}''')
    print('/-! ## `~a` through `R(5)`: the adjacency facts collide (generated) -/\n')
    print('/-! ### Unit-step lemmas for the branches that survive the heights -/\n')
    print('\n'.join(out))
    print('/-! ### The case split over heights and attachments -/\n')
    print('\n'.join(halves))
    print(f'''/--
**No room for `R(5)`.** The torch `t5` (`~a`) hangs on `sa` (`S(10,10)`); the repeater `r5`
(`R(5)`) reads `t5` and drives `sd` (`S(13,13)`); the torch `t3` (`~b`) is directly under `sb`
(`S(11,11)`) and hangs on `sc` (`S(12,12)`); lever `a` hangs on `sa` or `sb` and `R(10)` (`ra`,
reading `ba`) drives the other; lever `b` and `R(12)` (`rc`, reading `bc`) likewise for `sc`,
`sd`. With seven distinctness facts every placement collides. No repeater support is used.
-/
theorem rt_geom {COMMON}
    (h5 : (Hang la sa ∧ Rep ra ba sb) ∨ (Hang la sb ∧ Rep ra ba sa))
    {REST}
    {dargs} : False := by
  rcases h5 with h5 | h5
  · exact rt_geom_1 h1 h2 h3 h4 h5 h6 h7 h8 {dnames}
  · exact rt_geom_2 h1 h2 h3 h4 h5 h6 h7 h8 {dnames}
''')


if __name__ == '__main__':
    main()
