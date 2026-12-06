# Minimal S0 physics (formal/RedstoneFormal/Physics.lean) for search experiments.
# Unverified re-implementation; used only by xor_tight.py (docs/geometric_network_bound.md 8절).
D4 = {'E':(1,0,0),'W':(-1,0,0),'S':(0,-1,0),'N':(0,1,0)}
OPP = {'E':'W','W':'E','S':'N','N':'S','U':'D','D':'U'}
D6 = dict(D4); D6['U']=(0,0,1); D6['D']=(0,0,-1)
PERP = {'E':'SN','W':'SN','S':'EW','N':'EW'}
def st(p,d):
    v=D6[d]; return (p[0]+v[0],p[1]+v[1],p[2]+v[2])
# blocks: ('solid',), ('dust',), ('torch',att) att 'F' or wall dir toward support,
# ('rep',d) reads from d and drives OPP[d], ('sw',att)
def attdir(a): return 'D' if a=='F' else a
class World:
    def __init__(s,cells): s.c=dict(cells)
    def b(s,p): return s.c.get(p,('air',))
def isS(b): return b[0]=='solid'
def isD(b): return b[0]=='dust'
def sticks(b): return b[0] in ('dust','torch','sw')
def conn(w,c,d):
    n=st(c,d)
    if not isD(w.b(c)): return False
    bn=w.b(n)
    if sticks(bn): return True
    if bn[0]=='rep' and bn[1] in (d,OPP[d]): return True
    if not isS(w.b(st(c,'U'))) and isD(w.b(st(n,'U'))): return True
    if not isS(bn) and isD(w.b(st(n,'D'))): return True
    return False
def points(w,c,d):
    return isD(w.b(c)) and (conn(w,c,d) or all(not conn(w,c,p) for p in PERP[d]))
def strongP(w,S,b):
    if not isS(w.b(b)): return False
    dn=st(b,'D'); bd=w.b(dn)
    if bd[0]=='torch' and S['lit'].get(dn,False): return True
    for d in D4:
        n=st(b,d); bn=w.b(n)
        if bn==('rep',d) and S['lit'].get(n,False): return True
    for a in ['F']+list(D4):
        n=st(b,OPP[attdir(a)])
        if w.b(n)==('sw',a) and S['lit'].get(n,False): return True
    return False
def dustP(w,S,b):
    if not isS(w.b(b)): return False
    u=st(b,'U')
    if isD(w.b(u)) and S['lv'].get(u,0)>0: return True
    for d in D4:
        n=st(b,d)
        if points(w,n,OPP[d]) and S['lv'].get(n,0)>0: return True
    return False
def blockP(w,S,b): return strongP(w,S,b) or dustP(w,S,b)
def drives(w,S,c,e):
    n=st(c,e); bn=w.b(n)
    if bn[0]=='torch': return S['lit'].get(n,False) and OPP[e]!=attdir(bn[1])
    if bn[0]=='sw': return S['lit'].get(n,False)
    if bn[0]=='rep': return S['lit'].get(n,False) and e==bn[1]
    if isS(bn): return strongP(w,S,n)
    return False
def dneigh(w,c):
    out=[]
    for d in D4:
        n=st(c,d); l=[n]
        if isS(w.b(n)):
            if not isS(w.b(st(c,'U'))): l.append(st(n,'U'))
        else: l.append(st(n,'D'))
        out+= [p for p in l if isD(w.b(p))]
    return out
def dtarget(w,S,c):
    if any(drives(w,S,c,e) for e in D6): return 15
    m=0
    for n in dneigh(w,c): m=max(m,S['lv'].get(n,0)-1)
    return m
def repin(w,S,r,d):
    n=st(r,d); bn=w.b(n)
    if isD(bn): return S['lv'].get(n,0)>0
    if bn[0] in('torch','sw'): return S['lit'].get(n,False)
    if bn[0]=='rep': return S['lit'].get(n,False) and bn[1]==d
    if isS(bn): return blockP(w,S,n)
    return False
def settle(w,inp,iters=200):
    S={'lit':{},'lv':{}}
    for it in range(iters):
        ch=False
        for p,b in w.c.items():
            if b[0]=='sw': v=inp[p]
            elif b[0]=='torch': v=not blockP(w,S,st(p,attdir(b[1])))
            elif b[0]=='rep': v=repin(w,S,p,b[1])
            elif b[0]=='dust':
                v=dtarget(w,S,p)
                if S['lv'].get(p,0)!=v: S['lv'][p]=v; ch=True
                continue
            else: continue
            if S['lit'].get(p,False)!=v: S['lit'][p]=v; ch=True
        if not ch: return S
    return None
def on(w,S,p):
    b=w.b(p)
    if isS(b): return blockP(w,S,p)
    if isD(b): return S['lv'].get(p,0)>0
    return S['lit'].get(p,False)
def support_ok(w):
    for p,b in w.c.items():
        if b[0] in ('dust','rep') and not isS(w.b(st(p,'D'))): return False
        if b[0] in ('torch','sw') and not isS(w.b(st(p,attdir(b[1])))): return False
    return True
