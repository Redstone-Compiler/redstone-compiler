"""Classify the XOR2 budget-17 node sets (`docs/geometric_network_bound.md` 15절).

Input: the output of
`GEO_INTERFERE=1 GEO_XOR_TIGHT4=1 GEO_XOR_TIGHT5R=1 GEO_XOR_SLACK_B=1 GEO_XOR_SLACK_A=1
 [GEO_XOR_SLACK_GEN=1] GEO_ONLY=xor2 GEO_BUDGET=17 cargo test --release --lib
 geo_bound::tests::geo_node_sets -- --ignored --nocapture`.

For every set it prints
* the slack class at 17 blocks: `17 - levers - nodes` free cells (15 nodes: tight, 14: one
  spare, 13: two spares);
* whether the G6 general-list rule (`xor_slack_gen`, `Tight6.xorA_gen_bound`,
  `Tight5.xorB_bound`, `Tight6.xorBc_gen_bound`) reaches 18;
* the 13-node core it contains (A = G3 survivors `xorA r o`, B = `xorB r o`, Bc = mirror of B,
  BB = both lever blocks under dust) and the extra nodes beyond the core.

Run: `python3 tools/geo_bound/g6_classify.py sets.txt`. Pure bookkeeping (measurement).
"""
import re
import sys
from collections import Counter


def parse(s):
    out = set()
    for m in re.finditer(r'([TSDR])\(0x([0-9a-f]+)(?:,0x([0-9a-f]+))?\)', s):
        k = m.group(1)
        c = int(m.group(2), 16)
        h = int(m.group(3), 16) if m.group(3) else 0
        out.add((k, c, h))
    return out


def sw(m):
    return (m & ~6) | ((m & 2) << 1) | ((m & 4) >> 1)


def swn(n):
    return (n[0], sw(n[1]), sw(n[2]))


def fmt(nodes):
    return ' '.join(f"{k}({c:#x}" + (f",{h:#x})" if k == 'S' else ')') for k, c, h in sorted(nodes))


T = [('T', i, 0) for i in (2, 3, 4, 5)]
XOR_NODES = set([('S', 6, 6), ('S', 10, 10), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13)] + T +
                [('R', 10, 0), ('R', 12, 0), ('R', 2, 0), ('R', 4, 0), ('R', 6, 0), ('D', 6, 0)])
XOR_B_ALL = set([('S', 6, 6), ('S', 10, 0), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13)] + T +
                [('D', 10, 0), ('R', 12, 0), ('R', 2, 0), ('R', 4, 0), ('R', 6, 0), ('D', 6, 0)])
REQ_A = {('S', 6, 6), ('S', 10, 10), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13)}
REQ_B = {('S', 13, 13), ('S', 11, 11), ('S', 12, 12), ('D', 10, 0), ('S', 6, 6)}


def gen_rule(nodes, universe, req):
    lst = nodes & universe
    if not req <= lst:
        return 0
    both = ('D', 6, 0) in lst and ('R', 6, 0) in lst
    return 2 + len(lst) - int(both) + 2


def gen_value(nodes):
    return max(gen_rule(nodes, XOR_NODES, REQ_A), gen_rule(nodes, XOR_B_ALL, REQ_B),
               gen_rule({swn(x) for x in nodes}, XOR_B_ALL, REQ_B))


A_BASE = [('S', 6, 6), ('S', 10, 10), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13)] + T + \
    [('R', 10, 0), ('R', 12, 0)]
B_BASE = [('S', 6, 6), ('S', 10, 0), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13)] + T + \
    [('D', 10, 0), ('R', 12, 0)]
BB_BASE = [('S', 6, 6), ('S', 10, 0), ('S', 11, 11), ('S', 12, 0), ('S', 13, 13)] + T + \
    [('D', 10, 0), ('D', 12, 0)]


def cores():
    out = {}
    for r in (('R', 2, 0), ('R', 4, 0)):
        for o in (('D', 6, 0), ('R', 6, 0)):
            out[('A', r, o)] = set(A_BASE + [r, o])
            b = set(B_BASE + [r, o])
            out[('B', r, o)] = b
            out[('Bc', r, o)] = {swn(x) for x in b}
            out[('BB', r, o)] = set(BB_BASE + [r, o])
    return out


CORES = cores()


def main(path):
    sets = [parse(line.split('nodes=')[1]) for line in open(path) if line.startswith('GEOSET ')]
    by_slack = Counter()
    by_family = Counter()
    extras = Counter()
    for nodes in sets:
        slack = 17 - 2 - len(nodes)
        killed = gen_value(nodes) >= 18
        by_slack[(slack, killed)] += 1
        hit = [k for k, s in CORES.items() if s <= nodes]
        fam = '+'.join(sorted({k[0] for k in hit})) or 'none'
        by_family[(fam, slack, killed)] += 1
        if hit and not killed:
            ex = nodes - CORES[hit[0]]
            extras[(hit[0][0], fmt(ex) or '-')] += 1
        elif not hit:
            extras[('none', fmt(nodes))] += 1
    print(f'sets {len(sets)}')
    print('slack (free cells at 17 blocks), reaches 18 by xor_slack_gen: count')
    for k, v in sorted(by_slack.items()):
        print(f'  slack={k[0]} gen18={k[1]}: {v}')
    print('core family, slack, gen18: count')
    for k, v in sorted(by_family.items()):
        print(f'  {k[0]:6} slack={k[1]} gen18={k[2]}: {v}')
    print('remaining: core, extra nodes: count')
    for k, v in sorted(extras.items()):
        print(f'  {k[0]:5} {k[1]}: {v}')


if __name__ == '__main__':
    main(sys.argv[1])
