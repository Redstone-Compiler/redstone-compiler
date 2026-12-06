from abs_geo import *
import itertools, io, contextlib

def side(lever, lever_blocks, reps, targets, backs):
    """Choices for one input side.
    lever: lever cell; lever_blocks: blocks it may hang on (strong mask contains its class);
    reps: repeater cells of the lever class; targets: blocks needing a source of that class
    in case 3; backs: non-repeater cells of the class a repeater may read."""
    out = []
    srcs = [lever] + reps
    for assign in itertools.permutations(srcs, len(targets)):
        tg = dict(zip(assign, targets))  # source -> target
        # lever hanging
        lopts = [tg[lever]] if lever in tg else lever_blocks
        for lb in lopts:
            # each rep: front: its target, or another rep (chain), or none
            free = [r for r in reps if r not in tg]
            # backs
            for bk in itertools.product(*[backs + [r2 for r2 in reps if r2 != r] for r in reps]):
                back = dict(zip(reps, bk))
                front = {r: tg[r] for r in reps if r in tg}
                ok = True
                for r, b in back.items():
                    if b in reps:
                        if b in front and front[b] != r:
                            ok = False; break
                        front[b] = r
                if not ok: continue
                atoms = [('hang', lever, lb)]
                for r in reps:
                    if r in front:
                        atoms.append(('rep', r, back[r], front[r]))
                    else:
                        atoms.append(('hadj', r, back[r]))
                out.append(atoms)
    return out

def stand(r, bl): return [[('above', b, r)] for b in bl]

def quiet_run(groups, V, first):
    f = io.StringIO()
    with contextlib.redirect_stdout(f):
        s = run(groups, V, first, show=0)
    return s

def show(s, V, k=2):
    for combo, sol, rep in s[:k]:
        print('  ', [a for ch in combo for a in ch])
        print('  ', {v: sol[rep[v]] for v in V if rep[v] in sol})
