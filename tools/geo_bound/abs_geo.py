"""Abstract geometry satisfiability for tight XOR layouts (exploration only).

Variables are cells (integer triples). A model is a list of choice groups; each choice is a
list of atoms. Atoms:
  ('above', p, q)   q directly above p
  ('hang', p, q)    p hangs on q (q below p or horizontal neighbour)
  ('rep', r, b, f)  repeater r reads b, drives f
  ('eq', p, q)
All variables pairwise distinct unless merged by 'eq'.
"""
import itertools, sys

DISTINCT = None
H4 = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)]
def add(a,b): return (a[0]+b[0],a[1]+b[1],a[2]+b[2])
def sub(a,b): return (a[0]-b[0],a[1]-b[1],a[2]-b[2])

def offsets(atom, known, unk):
    """Possible positions of unk given known var in atom (binary atoms)."""
    k = atom[0]
    if k == 'above':
        p, q = atom[1], atom[2]
        return [(0,0,1)] if known == p else [(0,0,-1)]
    if k == 'hang':
        p, q = atom[1], atom[2]
        base = [(0,0,-1)] + H4
        return base if known == p else [(-a,-b,-c) for a,b,c in base]
    if k == 'eq':
        return [(0,0,0)]
    if k == 'adj':
        return H4 + [(0,0,1),(0,0,-1)]
    if k == 'hadj':
        return H4
    raise ValueError

def check(atom, pos):
    k = atom[0]
    if k == 'above':
        return sub(pos[atom[2]], pos[atom[1]]) == (0,0,1)
    if k == 'hang':
        d = sub(pos[atom[2]], pos[atom[1]])
        return d == (0,0,-1) or d in H4
    if k == 'rep':
        r, b, f = pos[atom[1]], pos[atom[2]], pos[atom[3]]
        u = sub(b, r)
        return u in H4 and sub(r, f) == u
    if k == 'eq':
        return pos[atom[1]] == pos[atom[2]]
    if k == 'ne':
        return pos[atom[1]] != pos[atom[2]]
    if k == 'adj':
        return sub(pos[atom[2]], pos[atom[1]]) in H4 + [(0,0,1),(0,0,-1)]
    if k == 'hadj':
        return sub(pos[atom[2]], pos[atom[1]]) in H4
    if k == 'nadj':
        return sub(pos[atom[2]], pos[atom[1]]) not in H4 + [(0,0,1),(0,0,-1)]
    raise ValueError

def solve(atoms, vars_, first, limit=1):
    # union-find for eq
    parent = {v: v for v in vars_}
    def f(v):
        while parent[v] != v: v = parent[v]
        return v
    for a in atoms:
        if a[0] == 'eq':
            parent[f(a[1])] = f(a[2])
    rep = {v: f(v) for v in vars_}
    A = []
    for a in atoms:
        if a[0] == 'eq': continue
        A.append((a[0],) + tuple(rep[x] for x in a[1:]))
    used = {x for a in A for x in a[1:]} | {rep[first]}
    V = sorted(used, key=lambda v: (v != rep[first], v))
    sols = []
    pos = {}
    def cands(v):
        out = None
        for a in A:
            if v not in a[1:]: continue
            if a[0] in ('above', 'hang', 'adj', 'hadj'):
                other = a[2] if a[1] == v else a[1]
                if other in pos:
                    s = {add(pos[other], o) for o in offsets(a, other, v)}
                    out = s if out is None else out & s
            elif a[0] == 'rep':
                r, b, fv = a[1], a[2], a[3]
                s = None
                if v == r:
                    if b in pos: s = {add(pos[b], o) for o in H4}
                    elif fv in pos: s = {add(pos[fv], o) for o in H4}
                elif v == b:
                    if r in pos: s = {add(pos[r], o) for o in H4}
                    if r in pos and fv in pos: s = {add(pos[r], sub(pos[r], pos[fv]))}
                elif v == fv:
                    if r in pos: s = {add(pos[r], o) for o in H4}
                    if r in pos and b in pos: s = {add(pos[r], sub(pos[r], pos[b]))}
                if s is not None:
                    out = s if out is None else out & s
        return out
    def ok():
        for a in A:
            if all(x in pos for x in a[1:]) and not check(a, pos):
                return False
        if DISTINCT is None:
            vals = list(pos.values())
            return len(vals) == len(set(vals))
        for a, b in DISTINCT:
            a, b = rep.get(a, a), rep.get(b, b)
            if a in pos and b in pos and pos[a] == pos[b]:
                return False
        return True
    def rec():
        if len(pos) == len(V):
            sols.append(dict(pos)); return len(sols) >= limit
        # pick unassigned var with smallest candidate set
        best = None
        for v in V:
            if v in pos: continue
            c = cands(v)
            if c is None: continue
            if best is None or len(c) < len(best[1]): best = (v, c)
        if best is None:
            return False  # disconnected
        v, c = best
        for p in sorted(c):
            pos[v] = p
            if ok() and rec(): return True
            del pos[v]
        return False
    pos[V[0]] = (0,0,0)
    rec()
    return sols, rep

def run(groups, vars_, first, show=3):
    n = 0; sat = []
    for combo in itertools.product(*groups):
        atoms = [a for ch in combo for a in ch]
        n += 1
        s, rep = solve(atoms, vars_, first)
        if s:
            sat.append((combo, s[0], rep))
    print(f"combos={n} sat={len(sat)}")
    for combo, s, rep in sat[:show]:
        print(' choice:', [c for c in combo])
        print(' pos:', {v: s[rep[v]] for v in vars_})
    return sat
