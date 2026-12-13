//! Track G-cert: Lean-checkable certificates for the class-network bound
//! (`docs/geometric_network_bound.md` 11절, Lean `formal/RedstoneFormal/GeoCert.lean`).
//!
//! The certificate is a binary tree of presence decisions on *abstract nodes*
//! (`Net.Node` with the strong mask cut to the first `N` bits). Every leaf lists
//! pairwise disjoint clauses; each clause must contain a present abstract node
//! outside the decided-present set, for a reason the Lean checker re-derives:
//!
//! * a global clause (an output, a lever's block) or the support clause of a
//!   decided-present dust/repeater that no decided-present node satisfies, or
//! * the *grounding* clause: the decided-present nodes that are not grounded by
//!   rank inside the decided-present set (`G`, a least fixpoint) need a lower
//!   ranked present node outside it.
//!
//! A leaf closes when a clause is empty or `levers + |present| + |clauses| ≥ b`.
//! `GeoCert.check_sound` turns an accepted tree into "every `ClassNet` of the
//! instance has `levers + cost ≥ b`". The obligations below mirror `GeoCert.rk`,
//! `GeoCert.ur`, `GeoCert.gl` exactly (the checker recomputes them; a mismatch
//! only makes the checker reject).
//!
//! No SAT. The search is a plain DFS; it is not the goal-directed enumerator of
//! `geo_bound.rs`, but it decides the same relaxation (presence + rank
//! grounding; lever exclusivity and torch/repeater multiplicities are dropped),
//! and the measurements in the doc compare both values.

use super::geo_bound::{GeoProblem, Kind, Nd};
use std::collections::BTreeMap;
use std::fmt::Write as _;

fn sub(n: usize, a: u64, b: u64) -> bool {
    (0..n).all(|k| a >> k & 1 == 0 || b >> k & 1 == 1)
}

fn bit(x: u64, k: usize) -> bool {
    x >> k & 1 == 1
}

/// The instance in the checker's form (`GeoCert.Inst`).
pub(super) struct Inst {
    pub(super) n: usize,
    pub(super) inputs: Vec<u64>,
    pub(super) outputs: Vec<u64>,
    pub(super) merged: bool,
    pub(super) vocab: Vec<u64>,
    /// `GeoCert2` interference: a dust covering a weak case of `S(s,h)` also has `h ⊆ x`
    /// (`ContribStrong`, `GeoInterfere.lean`). Off for `geo-cert/1`.
    pub(super) contrib_strong: bool,
    /// `GeoCert2` ranked block clauses: `blockA` also as a ranked obligation whose lever
    /// attachments are unranked (a torch under, a facing repeater and a contributing dust
    /// are all ranked before the block). Off for `geo-cert/1`.
    pub(super) ranked_block: bool,
    /// Support fit of dust (`GeoCertFit.fitA`): a dust `D d` stands on a block node
    /// `S(s,h)` with `h ⊆ d ⊆ s` (`Supp.SuppFit`). Off for `geo-cert/1`.
    pub(super) dust_fit: bool,
}

impl Inst {
    pub(super) fn of_geo(p: &GeoProblem) -> Self {
        Inst { n: p.cases, inputs: p.inputs.clone(), outputs: p.outputs.clone(), merged: p.merged, vocab: p.vocab.clone(), contrib_strong: false, ranked_block: false, dust_fit: false }
    }

    fn masks(&self) -> std::ops::Range<u64> {
        0..(1u64 << self.n)
    }

    fn t(c: u64) -> Nd {
        Nd { kind: Kind::T, c, h: 0 }
    }
    fn d(c: u64) -> Nd {
        Nd { kind: Kind::D, c, h: 0 }
    }
    fn r(c: u64) -> Nd {
        Nd { kind: Kind::R, c, h: 0 }
    }
    fn s(c: u64, h: u64) -> Nd {
        Nd { kind: Kind::S, c, h }
    }

    /// `GeoCert.adm`.
    fn adm(&self, x: &Nd) -> bool {
        match x.kind {
            Kind::S => self.vocab.contains(&x.c) && x.h < (1u64 << self.n) && sub(self.n, x.h, x.c),
            _ => self.vocab.contains(&x.c) && x.c != 0,
        }
    }

    fn lever_ok(&self, k: usize, h: u64) -> bool {
        self.inputs.iter().any(|&x| bit(x, k) && sub(self.n, x, h))
    }

    fn srcs(&self, k: usize, h: u64) -> Vec<Nd> {
        self.vocab
            .iter()
            .filter(|&&x| x != 0 && bit(x, k) && sub(self.n, x, h))
            .flat_map(|&x| [Self::t(x), Self::r(x)])
            .collect()
    }

    /// `GeoCert.rawRk`: ranked obligations of a present abstract node.
    fn raw_rk(&self, a: &Nd) -> Vec<Vec<Nd>> {
        let n = self.n;
        let v = &self.vocab;
        match a.kind {
            Kind::T => {
                let t = a.c;
                let o = v
                    .iter()
                    .filter(|&&c| (0..n).all(|k| bit(c, k) == !bit(t, k)))
                    .flat_map(|&c| self.masks().map(move |m| Self::s(c, m)))
                    .collect();
                vec![o]
            }
            Kind::S => {
                let (s, h) = (a.c, a.h);
                let mut out = Vec::new();
                for k in 0..n {
                    if bit(h, k) && !self.lever_ok(k, h) {
                        out.push(self.srcs(k, h));
                    }
                    if bit(s, k) && !self.lever_ok(k, h) {
                        let mut o = self.srcs(k, h);
                        o.extend(v.iter().filter(|&&x| x != 0 && bit(x, k) && sub(n, x, s)).map(|&x| Self::d(x)));
                        out.push(o);
                    }
                }
                // `GeoCert.blockObl` over `GeoCert.caseSets (blockCases ..)`: one torch under.
                let cases: Vec<usize> = (0..n).filter(|&k| bit(s, k) && !self.lever_ok(k, h)).collect();
                for kk in case_sets(&cases) {
                    out.push(self.block_obl(s, h, &kk));
                }
                out
            }
            Kind::D => {
                let d = a.c;
                if self.merged {
                    let mut out = Vec::new();
                    for k in 0..n {
                        if !bit(d, k) || self.inputs.iter().any(|&x| bit(x, k) && sub(n, x, d)) {
                            continue;
                        }
                        let mut o: Vec<Nd> = Vec::new();
                        for &x in v.iter().filter(|&&x| bit(x, k) && sub(n, x, d)) {
                            o.push(Self::t(x));
                            o.push(Self::r(x));
                            if x != d {
                                o.push(Self::d(x));
                            }
                        }
                        for &s in v {
                            for m in self.masks() {
                                if bit(m, k) && sub(n, m, d) {
                                    o.push(Self::s(s, m));
                                }
                            }
                        }
                        out.push(o);
                    }
                    out
                } else {
                    match (0..n).find(|&k| bit(d, k)) {
                        None => vec![],
                        Some(_) if self.inputs.contains(&d) => vec![],
                        Some(_) => {
                            let mut o = vec![Self::t(d), Self::r(d)];
                            o.extend(v.iter().map(|&s| Self::s(s, d % (1u64 << n))));
                            vec![o]
                        }
                    }
                }
            }
            Kind::R => {
                let r = a.c;
                if self.inputs.contains(&r) {
                    vec![]
                } else {
                    let mut o: Vec<Nd> = self.masks().map(|m| Self::s(r, m)).collect();
                    o.push(Self::d(r));
                    o.push(Self::t(r));
                    vec![o]
                }
            }
        }
    }

    /// `GeoCert.blockObl`.
    fn block_obl(&self, s: u64, h: u64, kk: &[usize]) -> Vec<Nd> {
        let (n, v) = (self.n, &self.vocab);
        let mut o: Vec<Nd> = Vec::new();
        o.extend(v.iter().filter(|&&x| x != 0 && kk.iter().all(|&k| bit(x, k)) && sub(n, x, h)).map(|&x| Self::t(x)));
        o.extend(v.iter().filter(|&&x| x != 0 && kk.iter().any(|&k| bit(x, k)) && sub(n, x, h)).map(|&x| Self::r(x)));
        o.extend(
            v.iter()
                .filter(|&&x| x != 0 && kk.iter().any(|&k| bit(x, k) && !bit(h, k)) && sub(n, x, s))
                .map(|&x| Self::d(x)),
        );
        o
    }

    /// `GeoCert.rawUr`: unranked obligations (dust and repeater support).
    fn raw_ur(&self, a: &Nd) -> Vec<Vec<Nd>> {
        let v = &self.vocab;
        match a.kind {
            Kind::D => vec![v
                .iter()
                .filter(|&&s| sub(self.n, a.c, s))
                .flat_map(|&s| self.masks().map(move |m| Self::s(s, m)))
                .collect()],
            Kind::R => vec![v.iter().flat_map(|&s| self.masks().map(move |m| Self::s(s, m))).collect()],
            _ => vec![],
        }
    }

    /// `GeoCert.rawGl`: outputs and lever blocks.
    fn raw_gl(&self) -> Vec<Vec<Nd>> {
        let mut out: Vec<Vec<Nd>> = self.outputs.iter().map(|&o| vec![Self::t(o), Self::d(o), Self::r(o)]).collect();
        for &i in &self.inputs {
            out.push(
                self.vocab
                    .iter()
                    .flat_map(|&s| self.masks().filter(move |&m| sub(self.n, i, m)).map(move |m| Self::s(s, m)))
                    .collect(),
            );
        }
        out
    }
}

/// Indexed obligations over the atom universe (`GeoCert.Atom`): node atoms
/// `0..nodes.len()`, then lever attachments `att[j] = (lever class, block node index)`.
struct Index {
    nodes: Vec<Nd>,
    att: Vec<(u64, usize)>,
    rk: Vec<Vec<Vec<usize>>>,
    ur: Vec<Vec<Vec<usize>>>,
    gl: Vec<Vec<usize>>,
}

/// `GeoCert.caseSets`.
fn case_sets(cases: &[usize]) -> Vec<Vec<usize>> {
    let mut sets: Vec<Vec<usize>> = cases.iter().map(|&k| vec![k]).collect();
    for &a in cases {
        for &b in cases.iter().filter(|&&b| a < b) {
            sets.push(vec![a, b]);
        }
    }
    if cases.len() > 2 {
        sets.push(cases.to_vec());
    }
    sets
}

impl Index {
    fn new(inst: &Inst) -> Self {
        let mut nodes = Vec::new();
        for &c in &inst.vocab {
            if c != 0 {
                nodes.push(Inst::t(c));
                nodes.push(Inst::d(c));
                nodes.push(Inst::r(c));
            }
        }
        for &s in &inst.vocab {
            for m in inst.masks() {
                if sub(inst.n, m, s) {
                    nodes.push(Inst::s(s, m));
                }
            }
        }
        nodes.sort();
        nodes.dedup();
        let pos: BTreeMap<Nd, usize> = nodes.iter().enumerate().map(|(i, x)| (*x, i)).collect();
        let idx = |l: Vec<Vec<Nd>>| -> Vec<Vec<usize>> {
            l.into_iter()
                .map(|o| {
                    let mut v: Vec<usize> = o.iter().filter(|x| inst.adm(x)).map(|x| pos[x]).collect();
                    v.sort();
                    v.dedup();
                    v
                })
                .collect()
        };
        let nn = nodes.len();
        let mut att: Vec<(u64, usize)> = Vec::new();
        let mut att_ix: BTreeMap<(u64, usize), usize> = BTreeMap::new();
        for &i in &inst.inputs {
            for (y, x) in nodes.iter().enumerate() {
                if x.kind == Kind::S && sub(inst.n, i, x.h) && !att_ix.contains_key(&(i, y)) {
                    att_ix.insert((i, y), nn + att.len());
                    att.push((i, y));
                }
            }
        }
        let total = nn + att.len();
        let mut rk: Vec<Vec<Vec<usize>>> = nodes.iter().map(|x| idx(inst.raw_rk(x))).collect();
        let mut ur: Vec<Vec<Vec<usize>>> = nodes.iter().map(|x| idx(inst.raw_ur(x))).collect();
        // `GeoCert.blockA`: one torch per case set, or an attached lever.
        for (y, x) in nodes.iter().enumerate() {
            if x.kind != Kind::S {
                continue;
            }
            let (s, h) = (x.c, x.h);
            let cases: Vec<usize> = (0..inst.n).filter(|&k| bit(s, k)).collect();
            for kk in case_sets(&cases) {
                let mut o = inst.block_obl(s, h, &kk);
                o.retain(|x| inst.adm(x));
                let mut v: Vec<usize> = o.iter().map(|x| pos[x]).collect();
                for &l in &inst.inputs {
                    if kk.iter().any(|&k| bit(l, k)) && sub(inst.n, l, h) {
                        v.push(att_ix[&(l, y)]);
                    }
                }
                v.sort();
                v.dedup();
                if inst.ranked_block {
                    rk[y].push(v.clone());
                }
                ur[y].push(v);
            }
            // `GeoCert2.csA`: per case, a torch/repeater source, a dust with `h ⊆ x ⊆ s`, or
            // an attached lever (ranked; attachments unranked).
            if inst.contrib_strong {
                for &k in &cases {
                    let mut v: Vec<usize> = inst.srcs(k, h).iter().map(|x| pos[x]).collect();
                    v.extend(
                        inst.vocab
                            .iter()
                            .filter(|&&x| x != 0 && bit(x, k) && sub(inst.n, x, s) && sub(inst.n, h, x))
                            .map(|&x| pos[&Inst::d(x)]),
                    );
                    for &l in &inst.inputs {
                        if bit(l, k) && sub(inst.n, l, h) {
                            v.push(att_ix[&(l, y)]);
                        }
                    }
                    v.sort();
                    v.dedup();
                    rk[y].push(v);
                }
            }
        }
        // `GeoCertFit.fitA`: a dust stands on a block node with `h ⊆ d ⊆ s` (unranked).
        if inst.dust_fit {
            for (y, x) in nodes.iter().enumerate() {
                if x.kind != Kind::D {
                    continue;
                }
                let d = x.c;
                let mut v: Vec<usize> = nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, z)| z.kind == Kind::S && inst.adm(z) && sub(inst.n, d, z.c) && sub(inst.n, z.h, d))
                    .map(|(j, _)| j)
                    .collect();
                v.sort();
                ur[y].push(v);
            }
        }
        rk.resize(total, Vec::new());
        ur.resize(total, Vec::new());
        let mut gl = idx(inst.raw_gl());
        for &l in &inst.inputs {
            let mut v: Vec<usize> = att.iter().enumerate().filter(|(_, a)| a.0 == l).map(|(j, _)| nn + j).collect();
            v.sort();
            gl.push(v);
        }
        Index { nodes, att, rk, ur, gl }
    }

    fn is_node(&self, a: usize) -> bool {
        a < self.nodes.len()
    }

    fn len(&self) -> usize {
        self.nodes.len() + self.att.len()
    }
}

/// A certificate tree (children first when written).
pub(super) enum Tree {
    Leaf(Vec<Vec<usize>>),
    /// A survivor leaf (`GeoCert2.Tree2.sv`): rule index and disjoint clauses.
    Sv(usize, Vec<Vec<usize>>),
    /// An interference leaf (`GeoCertIv.Tree3.iv`): under-torch witnesses `(t, s, h, k)` and
    /// disjoint clauses; the checker adds the least overload + clash of the decided dust
    /// supports and torch supports (`GeoCertIv.ivVal`).
    Iv(Vec<(u64, u64, u64, usize)>, Vec<Vec<usize>>),
    Split(usize, Box<Tree>, Box<Tree>),
}

/// `GeoCertIv.choices`: one member of every list, in order.
fn choices(l: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![Vec::new()];
    for c in l {
        let mut next = Vec::new();
        for pre in &out {
            for &x in c {
                let mut v = pre.clone();
                v.push(x);
                next.push(v);
            }
        }
        out = next;
    }
    out
}

/// `GeoCertIv.ivVal`: least `(|us| - |dedup ys|) + |dedup ys ∩ zs|` over the choices.
fn iv_value(ucs: &[Vec<usize>], tcs: &[Vec<usize>]) -> usize {
    let ys_all = choices(ucs);
    let zs_all = choices(tcs);
    let mut best = usize::MAX;
    for ys in &ys_all {
        let mut d = ys.clone();
        d.sort();
        d.dedup();
        for zs in &zs_all {
            let v = (ucs.len() - d.len()) + d.iter().filter(|y| zs.contains(y)).count();
            best = best.min(v);
        }
    }
    if best == usize::MAX { 0 } else { best }
}

enum IvRes {
    Close(Vec<(u64, u64, u64, usize)>),
    Split(usize),
    Fail,
}

/// A survivor rule (`GeoCert2.Rule`), over abstract nodes.
///
/// * `tight`: present nodes inside `list`, `req` present, clause members inside `list`:
///   `levers + |present| + |clauses| + 1 >= b` closes (the G3/G4/G5a theorems give
///   `levers + nodes + 1` when every node lies in `list`, `nodes_count` gives one more node
///   otherwise).
/// * not `tight` (superset): `req` present and `b <= val` closes (the G5b set theorems).
#[derive(Clone, Debug)]
pub(super) struct Rule {
    pub(super) tight: bool,
    pub(super) list: Vec<Nd>,
    pub(super) req: Vec<Nd>,
    pub(super) val: usize,
}

fn nd(k: char, c: u64, h: u64) -> Nd {
    let kind = match k {
        'S' => Kind::S,
        'T' => Kind::T,
        'D' => Kind::D,
        _ => Kind::R,
    };
    Nd { kind, c, h: if kind == Kind::S { h } else { 0 } }
}

/// `Tight4.swM`.
fn swm(m: u64) -> u64 {
    (m & !6) | ((m & 2) << 1) | ((m & 4) >> 1)
}

/// `GeoCert2.xorRules`: the XOR2 (`a = 0xa`, `b = 0xc`, four cases) survivor rules, in the
/// Lean order (the certificate names a rule by its index).
pub(super) fn xor_rules() -> Vec<Rule> {
    let l = |v: &[(char, u64, u64)]| v.iter().map(|&(k, c, h)| nd(k, c, h)).collect::<Vec<_>>();
    let xor_nodes = l(&[
        ('S', 6, 6), ('S', 10, 10), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13), ('T', 2, 0), ('T', 3, 0),
        ('T', 4, 0), ('T', 5, 0), ('R', 10, 0), ('R', 12, 0), ('R', 2, 0), ('R', 4, 0), ('R', 6, 0), ('D', 6, 0),
    ]);
    let c = l(&[
        ('S', 6, 6), ('S', 10, 10), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13), ('S', 2, 2), ('S', 4, 4),
        ('T', 2, 0), ('T', 3, 0), ('T', 4, 0), ('T', 5, 0), ('R', 10, 0), ('R', 12, 0), ('R', 2, 0), ('R', 4, 0),
        ('R', 6, 0), ('D', 6, 0),
    ]);
    let da = l(&[
        ('S', 6, 6), ('S', 10, 0), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13), ('T', 2, 0), ('T', 3, 0),
        ('T', 4, 0), ('T', 5, 0), ('R', 12, 0), ('R', 2, 0), ('R', 4, 0), ('R', 6, 0), ('R', 5, 0), ('D', 6, 0),
        ('D', 10, 0),
    ]);
    let dc = l(&[
        ('S', 6, 6), ('S', 12, 0), ('S', 13, 13), ('S', 10, 10), ('S', 11, 11), ('T', 4, 0), ('T', 5, 0),
        ('T', 2, 0), ('T', 3, 0), ('R', 10, 0), ('R', 4, 0), ('R', 2, 0), ('R', 6, 0), ('R', 3, 0), ('D', 6, 0),
        ('D', 12, 0),
    ]);
    let sd = nd('S', 13, 13);
    let sb = nd('S', 11, 11);
    let mut c5 = c.clone();
    c5.push(nd('R', 5, 0));
    let mut c3 = c.clone();
    c3.push(nd('R', 3, 0));
    let tight = |list: Vec<Nd>, req: Vec<Nd>| Rule { tight: true, list, req, val: 0 };
    let mut rules = vec![
        tight(xor_nodes, vec![sd, sb]),
        tight(c, vec![sd, sb]),
        tight(da, vec![sd, sb, nd('D', 10, 0)]),
        tight(dc, vec![sd, sb, nd('D', 12, 0)]),
        tight(c5, vec![sd, sb]),
        tight(c3, vec![sd, sb]),
    ];
    let set_a = |r: u64, o: Nd| {
        let mut v = l(&[
            ('S', 6, 6), ('S', 10, 10), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13), ('T', 2, 0), ('T', 3, 0),
            ('T', 4, 0), ('T', 5, 0), ('R', 10, 0), ('R', 12, 0),
        ]);
        v.push(nd('R', r, 0));
        v.push(o);
        v
    };
    let set_b = |r: u64, o: Nd| {
        let mut v = l(&[
            ('S', 6, 6), ('S', 10, 0), ('S', 11, 11), ('S', 12, 12), ('S', 13, 13), ('T', 2, 0), ('T', 3, 0),
            ('T', 4, 0), ('T', 5, 0), ('D', 10, 0), ('R', 12, 0),
        ]);
        v.push(nd('R', r, 0));
        v.push(o);
        v
    };
    let sup = |req: Vec<Nd>| Rule { tight: false, list: Vec::new(), req, val: 17 };
    for r in [2, 4] {
        for o in [nd('D', 6, 0), nd('R', 6, 0)] {
            rules.push(sup(set_b(r, o)));
            rules.push(sup(set_b(r, o).into_iter().map(|x| Nd { kind: x.kind, c: swm(x.c), h: swm(x.h) }).collect()));
            rules.push(sup(set_a(r, o)));
        }
    }
    // G-cert2 `TightBB.xorNodesBB`: the two-dust sets (`D(10)` on `S(10,0)` beside `S(13,13)`).
    let bb = l(&[
        ('S', 6, 6), ('S', 10, 0), ('S', 11, 11), ('S', 12, 0), ('S', 13, 13), ('T', 2, 0), ('T', 3, 0),
        ('T', 4, 0), ('T', 5, 0), ('R', 2, 0), ('R', 4, 0), ('R', 6, 0), ('D', 6, 0), ('D', 10, 0),
        ('D', 12, 0),
    ]);
    rules.push(tight(bb, vec![sd, nd('D', 10, 0)]));
    rules
}

/// A rule over atom indices.
struct RuleIx {
    tight: bool,
    /// Membership in `list` per atom (node atoms only).
    inl: Vec<bool>,
    req: Vec<usize>,
    val: usize,
}

pub(super) struct CertSearch<'a> {
    inst: &'a Inst,
    ix: Index,
    b: usize,
    /// 0 unknown, 1 present, 2 absent.
    st: Vec<u8>,
    pos: Vec<usize>,
    pub(super) splits: u64,
    pub(super) leaves: u64,
    /// The least relaxed network value found below `b` (the bound fails).
    pub(super) failure: Option<(usize, Vec<Nd>)>,
    pub(super) max_nodes: u64,
    rules: Vec<RuleIx>,
    rule_set: String,
    /// Survivor leaves written.
    pub(super) sv_leaves: u64,
    /// When set, failing leaves are collected (present node sets) instead of only the least.
    pub(super) fails: Option<BTreeMap<Vec<Nd>, u64>>,
    /// Interference leaves (`GeoCertIv`): overload + clash of decided supports.
    pub(super) iv: bool,
    pub(super) iv_leaves: u64,
}

impl<'a> CertSearch<'a> {
    pub(super) fn new(inst: &'a Inst, b: usize) -> Self {
        let ix = Index::new(inst);
        let n = ix.len();
        CertSearch {
            inst,
            ix,
            b,
            st: vec![0; n],
            pos: Vec::new(),
            splits: 0,
            leaves: 0,
            failure: None,
            max_nodes: 0,
            rules: Vec::new(),
            rule_set: String::new(),
            sv_leaves: 0,
            fails: None,
            iv: false,
            iv_leaves: 0,
        }
    }

    /// Survivor rules (`GeoCert2`). A rule naming a node outside the atom table can never
    /// fire (its required node is never present), so it is kept with an unsatisfiable `req`.
    pub(super) fn set_rules(&mut self, name: &str, rules: &[Rule]) {
        self.rule_set = name.to_string();
        let n = self.ix.len();
        let find = |x: &Nd| self.ix.nodes.iter().position(|y| y == x);
        self.rules = rules
            .iter()
            .map(|r| {
                let mut inl = vec![false; n];
                for x in &r.list {
                    if let Some(i) = find(x) {
                        inl[i] = true;
                    }
                }
                let req: Vec<usize> = r.req.iter().map(|x| find(x).unwrap_or(usize::MAX)).collect();
                RuleIx { tight: r.tight, inl, req, val: r.val }
            })
            .collect();
    }

    /// The first rule that closes the current path, with its clauses.
    fn try_rules(&self, cl: &[Vec<usize>]) -> Option<(usize, Vec<Vec<usize>>)> {
        let base = self.inst.inputs.len() + self.pos_nodes();
        for (i, r) in self.rules.iter().enumerate() {
            if !r.req.iter().all(|&x| x != usize::MAX && self.st[x] == 1) {
                continue;
            }
            if !r.tight {
                if self.b <= r.val {
                    return Some((i, Vec::new()));
                }
                continue;
            }
            if !self.pos.iter().all(|&a| !self.ix.is_node(a) || r.inl[a]) {
                continue;
            }
            let inside: Vec<Vec<usize>> =
                cl.iter().filter(|c| c.iter().all(|&x| self.ix.is_node(x) && r.inl[x])).cloned().collect();
            let need = self.b.saturating_sub(base + 1);
            let pack = Self::packing(&inside, &self.ix, need);
            if base + 1 + pack.len() >= self.b {
                return Some((i, pack));
            }
        }
        None
    }

    pub(super) fn universe(&self) -> usize {
        self.ix.len()
    }

    fn pos_nodes(&self) -> usize {
        self.pos.iter().filter(|&&a| self.ix.is_node(a)).count()
    }

    /// Least fixpoint `G` of "every ranked obligation has a member in G" inside `pos`.
    fn grounded(&self) -> Vec<bool> {
        let mut g = vec![false; self.ix.len()];
        loop {
            let mut changed = false;
            for &a in &self.pos {
                if !g[a] && self.ix.rk[a].iter().all(|o| o.iter().any(|&x| g[x])) {
                    g[a] = true;
                    changed = true;
                }
            }
            if !changed {
                return g;
            }
        }
    }

    fn clauses(&self) -> Vec<Vec<usize>> {
        let mut out: Vec<Vec<usize>> = Vec::new();
        let unsat = |c: &Vec<usize>| -> Option<Vec<usize>> {
            if c.iter().any(|&x| self.st[x] == 1) {
                None
            } else {
                Some(c.iter().copied().filter(|&x| self.st[x] == 0).collect())
            }
        };
        for c in &self.ix.gl {
            out.extend(unsat(c));
        }
        for &a in &self.pos {
            for c in self.ix.ur[a].iter().chain(self.ix.rk[a].iter()) {
                out.extend(unsat(c));
            }
        }
        let g = self.grounded();
        let q: Vec<usize> = self.pos.iter().copied().filter(|&a| !g[a]).collect();
        if !q.is_empty() {
            let mut f: Vec<usize> = Vec::new();
            for &a in &q {
                let best = self.ix.rk[a]
                    .iter()
                    .filter(|o| o.iter().all(|&x| !g[x]))
                    .map(|o| o.iter().copied().filter(|&x| self.st[x] == 0).collect::<Vec<_>>())
                    .min_by_key(|v| v.len())
                    .expect("an ungrounded node has a G-disjoint obligation");
                f.extend(best);
            }
            f.sort();
            f.dedup();
            out.push(f);
        }
        for c in &mut out {
            c.sort();
            c.dedup();
        }
        out.sort_by_key(|c| c.len());
        out
    }

    /// A large set of pairwise disjoint node clauses (exact up to a small search budget,
    /// stopping once `target` clauses are found).
    fn packing(cl: &[Vec<usize>], ix: &Index, target: usize) -> Vec<Vec<usize>> {
        let cand: Vec<&Vec<usize>> = cl.iter().filter(|c| c.iter().all(|&x| ix.is_node(x))).collect();
        let mut greedy: Vec<usize> = Vec::new();
        for (i, c) in cand.iter().enumerate() {
            if greedy.iter().all(|&j| cand[j].iter().all(|x| !c.contains(x))) {
                greedy.push(i);
            }
        }
        let mut best = greedy;
        if best.len() < target && cand.len() <= 64 {
            let conflict: Vec<u64> = (0..cand.len())
                .map(|i| {
                    (0..cand.len())
                        .filter(|&j| j != i && cand[i].iter().any(|x| cand[j].contains(x)))
                        .fold(0u64, |m, j| m | 1 << j)
                })
                .collect();
            let mut budget = 20000u32;
            let mut cur = Vec::new();
            let all = if cand.len() == 64 { u64::MAX } else { (1u64 << cand.len()) - 1 };
            Self::mis(&conflict, all, &mut cur, &mut best, target, &mut budget);
        }
        best.into_iter().map(|i| cand[i].clone()).collect()
    }

    fn mis(conflict: &[u64], avail: u64, cur: &mut Vec<usize>, best: &mut Vec<usize>, target: usize, budget: &mut u32) {
        if cur.len() > best.len() {
            *best = cur.clone();
        }
        if best.len() >= target || *budget == 0 || cur.len() + avail.count_ones() as usize <= best.len() {
            return;
        }
        *budget -= 1;
        let i = avail.trailing_zeros() as usize;
        cur.push(i);
        Self::mis(conflict, avail & !(1 << i) & !conflict[i], cur, best, target, budget);
        cur.pop();
        Self::mis(conflict, avail & !(1 << i), cur, best, target, budget);
    }

    fn idx(&self, x: &Nd) -> Option<usize> {
        self.ix.nodes.binary_search(x).ok()
    }

    /// `GeoCertIv.fitNodes`: block nodes a dust `D d` can stand on (`m ⊆ d ⊆ s`).
    fn fit_nodes(&self, d: u64) -> Vec<usize> {
        let n = self.inst.n;
        let mut v = Vec::new();
        for &s in &self.inst.vocab {
            for m in self.inst.masks() {
                if sub(n, d, s) && sub(n, m, d) && sub(n, m, s) {
                    v.push(self.idx(&Inst::s(s, m)).expect("fit node in the table"));
                }
            }
        }
        v
    }

    /// `GeoCertIv.complNodes`: block nodes of the complement class of torch `t`.
    fn compl_nodes(&self, t: u64) -> Vec<usize> {
        let n = self.inst.n;
        let mut v = Vec::new();
        for &s in &self.inst.vocab {
            if (0..n).all(|k| bit(s, k) != bit(t, k)) {
                for m in self.inst.masks() {
                    if sub(n, m, s) {
                        v.push(self.idx(&Inst::s(s, m)).expect("block node in the table"));
                    }
                }
            }
        }
        v
    }

    /// The interference leaf at a failing point: close, split on an undecided atom the
    /// value needs, or fail.
    fn iv_eval(&self, base: usize) -> IvRes {
        let n = self.inst.n;
        let present = |i: usize| self.st[i] == 1;
        let dusts: Vec<u64> = self
            .pos
            .iter()
            .filter(|&&a| self.ix.is_node(a) && self.ix.nodes[a].kind == Kind::D)
            .map(|&a| self.ix.nodes[a].c)
            .collect();
        let mut ucs = Vec::new();
        for &d in &dusts {
            let f = self.fit_nodes(d);
            if let Some(&x) = f.iter().find(|&&x| self.st[x] == 0) {
                return IvRes::Split(x);
            }
            ucs.push(f.into_iter().filter(|&x| present(x)).collect::<Vec<_>>());
        }
        if base + iv_value(&ucs, &[]) >= self.b {
            return IvRes::Close(Vec::new());
        }
        // Clash: every repeater absent, torches forced under a block.
        for &x in &self.inst.vocab {
            if x == 0 {
                continue;
            }
            let r = self.idx(&Inst::r(x)).unwrap();
            match self.st[r] {
                0 => return IvRes::Split(r),
                1 => return IvRes::Fail,
                _ => {}
            }
        }
        let mut wit: Vec<(u64, u64, u64, usize)> = Vec::new();
        for &a in &self.pos {
            if !self.ix.is_node(a) || self.ix.nodes[a].kind != Kind::S {
                continue;
            }
            let (s, h) = (self.ix.nodes[a].c, self.ix.nodes[a].h);
            for k in 0..n {
                if !bit(h, k) || self.inst.lever_ok(k, h) {
                    continue;
                }
                let us: Vec<usize> = self
                    .inst
                    .vocab
                    .iter()
                    .filter(|&&u| u != 0 && bit(u, k) && sub(n, u, h))
                    .map(|&u| self.idx(&Inst::t(u)).unwrap())
                    .collect();
                let pres: Vec<usize> = us.iter().copied().filter(|&x| present(x)).collect();
                if pres.len() != 1 {
                    continue;
                }
                if let Some(&x) = us.iter().find(|&&x| self.st[x] == 0) {
                    return IvRes::Split(x);
                }
                let t = self.ix.nodes[pres[0]].c;
                if !wit.iter().any(|w| w.0 == t) {
                    wit.push((t, s, h, k));
                }
            }
        }
        let mut tcs = Vec::new();
        for w in &wit {
            let c = self.compl_nodes(w.0);
            if let Some(&x) = c.iter().find(|&&x| self.st[x] == 0) {
                return IvRes::Split(x);
            }
            tcs.push(c.into_iter().filter(|&x| present(x)).collect::<Vec<_>>());
        }
        if base + iv_value(&ucs, &tcs) >= self.b {
            IvRes::Close(wit)
        } else {
            IvRes::Fail
        }
    }

    fn split(&mut self, x: usize) -> Tree {
        self.splits += 1;
        self.st[x] = 1;
        self.pos.push(x);
        // `GeoCert.effNeg`: the lever's other attachments are absent.
        let mut blocked = Vec::new();
        if !self.ix.is_node(x) {
            let lever = self.ix.att[x - self.ix.nodes.len()].0;
            for (j, a) in self.ix.att.iter().enumerate() {
                let k = self.ix.nodes.len() + j;
                if a.0 == lever && k != x && self.st[k] == 0 {
                    self.st[k] = 2;
                    blocked.push(k);
                }
            }
        }
        let yes = self.dfs();
        for k in blocked {
            self.st[k] = 0;
        }
        self.pos.pop();
        self.st[x] = 2;
        let no = self.dfs();
        self.st[x] = 0;
        Tree::Split(x, Box::new(yes), Box::new(no))
    }

    pub(super) fn run(&mut self) -> Tree {
        self.dfs()
    }

    fn dfs(&mut self) -> Tree {
        let cl = self.clauses();
        if let Some(e) = cl.iter().find(|c| c.is_empty()) {
            self.leaves += 1;
            return Tree::Leaf(vec![e.clone()]);
        }
        let base = self.inst.inputs.len() + self.pos_nodes();
        let pack = Self::packing(&cl, &self.ix, self.b.saturating_sub(base));
        let value = base + pack.len();
        if value >= self.b {
            self.leaves += 1;
            return Tree::Leaf(pack);
        }
        if !self.rules.is_empty() {
            if let Some((i, pack)) = self.try_rules(&cl) {
                self.leaves += 1;
                self.sv_leaves += 1;
                return Tree::Sv(i, pack);
            }
        }
        if cl.is_empty() && self.iv {
            match self.iv_eval(base) {
                IvRes::Close(w) => {
                    self.leaves += 1;
                    self.iv_leaves += 1;
                    return Tree::Iv(w, Vec::new());
                }
                IvRes::Split(x) => return self.split(x),
                IvRes::Fail => {}
            }
        }
        if cl.is_empty() {
            let v = self.inst.inputs.len() + self.pos_nodes();
            if let Some(f) = &mut self.fails {
                let set: Vec<Nd> =
                    self.pos.iter().filter(|&&i| self.ix.is_node(i)).map(|&i| self.ix.nodes[i]).collect();
                *f.entry(set).or_insert(0) += 1;
            }
            if self.failure.as_ref().is_none_or(|f| v < f.0) {
                self.failure =
                    Some((v, self.pos.iter().filter(|&&i| self.ix.is_node(i)).map(|&i| self.ix.nodes[i]).collect()));
            }
            self.leaves += 1;
            return Tree::Leaf(vec![]);
        }
        if self.max_nodes > 0 && self.splits + self.leaves > self.max_nodes {
            self.failure.get_or_insert((0, Vec::new()));
            return Tree::Leaf(vec![]);
        }
        // Branch on the member of the smallest clause that occurs in the most clauses.
        let x = *cl[0]
            .iter()
            .max_by_key(|&&x| (cl.iter().filter(|c| c.contains(&x)).count(), std::cmp::Reverse(x)))
            .unwrap();
        self.split(x)
    }

    fn node_json(x: &Nd) -> String {
        let k = match x.kind {
            Kind::T => "T",
            Kind::S => "S",
            Kind::D => "D",
            Kind::R => "R",
        };
        format!("[\"{k}\",{},{}]", x.c, x.h)
    }

    /// Format `geo-cert/1`: instance, node table, tree nodes children first (root last).
    pub(super) fn to_json(&self, tree: &Tree, name: &str) -> String {
        let mut out = String::new();
        let list = |v: &[u64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        // `geo-cert/2` (survivor leaves) names its rule set; `geo-cert/1` has none.
        let fmt = if self.rules.is_empty() {
            "\"format\":\"geo-cert/1\"".to_string()
        } else {
            format!("\"format\":\"geo-cert/2\",\"rules\":\"{}\"", self.rule_set)
        };
        let _ = write!(
            out,
            "{{{fmt},\"name\":\"{name}\",\"N\":{},\"inputs\":[{}],\"outputs\":[{}],\"merged\":{},\"vocab\":[{}],\"bound\":{},\"table\":[{}],\"tree\":[",
            self.inst.n,
            list(&self.inst.inputs),
            list(&self.inst.outputs),
            self.inst.merged,
            list(&self.inst.vocab),
            self.b,
            self.ix
                .nodes
                .iter()
                .map(Self::node_json)
                .chain(self.ix.att.iter().map(|&(l, y)| {
                    let b = self.ix.nodes[y];
                    format!("[\"A\",{l},{},{}]", b.c, b.h)
                }))
                .collect::<Vec<_>>()
                .join(",")
        );
        let mut count = 0usize;
        let mut first = true;
        Self::emit(tree, &mut out, &mut count, &mut first);
        out.push_str("]}\n");
        out
    }

    /// Format `geo-cert-text/2` (`formal/GeoCert2Check.lean`): a JSON header line, then one
    /// line per tree node, children first. Written straight to `path` (the trees are large).
    pub(super) fn write_text(&self, tree: &Tree, name: &str, path: &str) -> std::io::Result<u64> {
        use std::io::Write as _;
        let list = |v: &[u64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        let rules = if self.rules.is_empty() { "none" } else { self.rule_set.as_str() };
        let table = self
            .ix
            .nodes
            .iter()
            .map(Self::node_json)
            .chain(self.ix.att.iter().map(|&(l, y)| {
                let b = self.ix.nodes[y];
                format!("[\"A\",{l},{},{}]", b.c, b.h)
            }))
            .collect::<Vec<_>>()
            .join(",");
        let f = std::fs::File::create(path)?;
        let mut w = std::io::BufWriter::with_capacity(1 << 22, f);
        writeln!(
            w,
            "{{\"format\":\"geo-cert-text/2\",\"name\":\"{name}\",\"N\":{},\"inputs\":[{}],\"outputs\":[{}],\"merged\":{},\"vocab\":[{}],\"bound\":{},\"rules\":\"{rules}\",\"contrib\":{},\"fit\":{},\"iv\":{},\"table\":[{table}]}}",
            self.inst.n,
            list(&self.inst.inputs),
            list(&self.inst.outputs),
            self.inst.merged,
            list(&self.inst.vocab),
            self.b,
            self.inst.contrib_strong,
            self.inst.dust_fit,
            self.iv,
        )?;
        fn clauses(w: &mut impl std::io::Write, cl: &[Vec<usize>]) -> std::io::Result<()> {
            for c in cl {
                if c.is_empty() {
                    w.write_all(b" -")?;
                } else {
                    let mut first = true;
                    for x in c {
                        write!(w, "{}{x}", if first { " " } else { "," })?;
                        first = false;
                    }
                }
            }
            writeln!(w)
        }
        fn go(w: &mut impl std::io::Write, t: &Tree, n: &mut u64) -> std::io::Result<()> {
            match t {
                Tree::Leaf(cl) => {
                    w.write_all(b"l")?;
                    clauses(w, cl)?;
                }
                Tree::Sv(i, cl) => {
                    write!(w, "v {i}")?;
                    clauses(w, cl)?;
                }
                Tree::Iv(wit, cl) => {
                    w.write_all(b"i ")?;
                    if wit.is_empty() {
                        w.write_all(b"-")?;
                    } else {
                        let ws: Vec<String> = wit.iter().map(|(t, s, h, k)| format!("{t}.{s}.{h}.{k}")).collect();
                        w.write_all(ws.join(";").as_bytes())?;
                    }
                    clauses(w, cl)?;
                }
                Tree::Split(x, yes, no) => {
                    go(w, yes, n)?;
                    go(w, no, n)?;
                    writeln!(w, "s {x}")?;
                }
            }
            *n += 1;
            Ok(())
        }
        let mut n = 0;
        go(&mut w, tree, &mut n)?;
        w.flush()?;
        Ok(n)
    }

    fn emit(t: &Tree, out: &mut String, count: &mut usize, first: &mut bool) -> usize {
        let line = match t {
            Tree::Leaf(cl) => {
                let cs: Vec<String> = cl
                    .iter()
                    .map(|c| format!("[{}]", c.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")))
                    .collect();
                format!("{{\"leaf\":[{}]}}", cs.join(","))
            }
            Tree::Iv(..) => unreachable!("interference leaves are only written as geo-cert-text/2"),
            Tree::Sv(i, cl) => {
                let cs: Vec<String> = cl
                    .iter()
                    .map(|c| format!("[{}]", c.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")))
                    .collect();
                format!("{{\"sv\":{i},\"leaf\":[{}]}}", cs.join(","))
            }
            Tree::Split(x, yes, no) => {
                let y = Self::emit(yes, out, count, first);
                let n = Self::emit(no, out, count, first);
                format!("{{\"split\":{x},\"yes\":{y},\"no\":{n}}}")
            }
        };
        if !*first {
            out.push(',');
        }
        *first = false;
        out.push_str(&line);
        *count += 1;
        *count - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::logic::LogicGraph;
    use crate::transform::place_and_route::local_placer::spec_search::class_bound;
    use crate::transform::place_and_route::local_placer::spec_search::geo_bound;
    use crate::transform::place_and_route::local_placer::spec_search::netlist::NorNetlist;

    fn problem(assignments: &[(&str, &str)], merged: bool) -> GeoProblem {
        let logic = LogicGraph::from_assignments(assignments.iter().map(|(n, e)| (n.to_string(), e.to_string())))
            .unwrap()
            .prepare_place()
            .unwrap();
        let netlist = NorNetlist::from_logic_graph(&logic).unwrap();
        geo_bound::of_class_problem(&class_bound::ClassProblem::of_netlist(&netlist, merged).unwrap())
    }

    fn instances() -> Vec<(&'static str, Vec<(&'static str, &'static str)>)> {
        vec![
            ("not", vec![("out", "~a")]),
            ("nor2", vec![("out", "~(a|b)")]),
            ("or2", vec![("out", "a|b")]),
            ("and2", vec![("out", "a&b")]),
            ("nand2", vec![("out", "~(a&b)")]),
            ("xor2", vec![("out", "a^b")]),
            ("xnor2", vec![("out", "~(a^b)")]),
            ("half_adder", vec![("s", "a^b"), ("c", "a&b")]),
            ("mux", vec![("out", "(a&~s)|(b&s)")]),
        ]
    }

    /// The largest `b` the relaxation certifies (`b` with a closed tree, `b + 1` fails).
    fn best_bound(inst: &Inst, cap: u64) -> (usize, CertSearch<'_>, Tree) {
        let mut b = inst.inputs.len() + 1;
        let mut last: Option<(CertSearch, Tree)> = None;
        loop {
            let mut s = CertSearch::new(inst, b);
            s.max_nodes = cap;
            let t = s.run();
            if s.failure.is_some() {
                let (s, t) = last.unwrap_or_else(|| {
                    let mut s = CertSearch::new(inst, inst.inputs.len());
                    let t = s.run();
                    (s, t)
                });
                return (b - 1, s, t);
            }
            last = Some((s, t));
            b += 1;
        }
    }

    /// The A-tier certificates close at the enumerator's value (small, fast).
    #[test]
    fn geo_cert_a_tier_matches_enumerator() {
        for (name, a) in instances().into_iter().take(5) {
            for merged in [false, true] {
                let p = problem(&a, merged);
                let inst = Inst::of_geo(&p);
                let (b, _, _) = best_bound(&inst, 0);
                let opt = geo_bound::Options::default();
                let en = geo_bound::geo_bound(&p, opt, 41).exact.unwrap();
                assert_eq!(b, en, "{name} merged={merged}");
            }
        }
    }

    /// Track G-cert2: XOR2 certificates with survivor leaves (`GeoCert2`), measurement:
    /// `GEO_CERT2_BOUND=16 GEO_CERT2_MERGED=0 GEO_CERT2_OUT=target/geo-cert2`.
    /// `GEO_CERT2_RULES=0` drops the rules, `GEO_CERT2_FAILS=1` lists every failing node set.
    #[test]
    #[ignore = "measurement"]
    fn geo_cert2_emit() {
        let b: usize = std::env::var("GEO_CERT2_BOUND").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let merged = std::env::var("GEO_CERT2_MERGED").ok().as_deref() == Some("1");
        let rules_on = std::env::var("GEO_CERT2_RULES").ok().as_deref() != Some("0");
        let fails = std::env::var("GEO_CERT2_FAILS").ok().as_deref() == Some("1");
        let out = std::env::var("GEO_CERT2_OUT").ok();
        // `GEO_CERT2_FULL=1`: full class vocabulary `0..2^N` (the `Spec` chain
        // `Spec.spec_certIv_bound`; the netlist vocabulary only bounds Φ).
        let full = std::env::var("GEO_CERT2_FULL").ok().as_deref() == Some("1");
        let func = std::env::var("GEO_CERT2_FUNC").unwrap_or_else(|_| "a^b".into());
        let p = problem(&[("out", func.as_str())], merged);
        let mut inst = Inst::of_geo(&p);
        if full {
            inst.vocab = (0..(1u64 << inst.n)).collect();
        }
        // `geo-cert-text/2` always has ranked block clauses (`GeoCert2.rkX`); contributor
        // clauses are on by default (`GEO_CERT2_CONTRIB=0` drops them). In merged mode they
        // are sound too: `MergedNet.proj_contribStrong_m` gives `ContribStrong` without
        // `WireRanked`.
        inst.ranked_block = true;
        inst.dust_fit = std::env::var("GEO_CERT2_FIT").ok().as_deref() == Some("1");
        let contrib_default = !merged || full;
        inst.contrib_strong = match std::env::var("GEO_CERT2_CONTRIB").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => contrib_default,
        };
        assert_eq!((inst.n, inst.inputs.clone()), (4, vec![0xa, 0xc]), "the 2-input instance of the rules");
        let rules_on = rules_on && func == "a^b";
        let t0 = std::time::Instant::now();
        let mut s = CertSearch::new(&inst, b);
        // `GEO_CERT2_IV=1`: interference leaves (needs `GEO_CERT2_FIT=1`, `GeoCertIv`).
        s.iv = std::env::var("GEO_CERT2_IV").ok().as_deref() == Some("1");
        assert!(!s.iv || inst.dust_fit, "interference leaves need the fit clauses");
        if rules_on && !merged {
            s.set_rules("xor2", &xor_rules());
        }
        if fails {
            s.fails = Some(BTreeMap::new());
        }
        let tree = s.run();
        let secs = t0.elapsed().as_secs_f64();
        if let Some(f) = &s.fails {
            for (set, n) in f {
                let txt: Vec<String> = set.iter().map(|x| format!("{:?}({},{})", x.kind, x.c, x.h)).collect();
                println!("FAIL n={} hits={n} {}", set.len(), txt.join(" "));
            }
            println!("FAILSETS {}", f.len());
        }
        if let Some(fl) = &s.failure {
            println!("GEOCERT2 merged={merged} bound={b} FAILED value={} {:?} time={secs:.3}s", fl.0, fl.1);
            return;
        }
        let mut bytes = 0;
        if let Some(dir) = &out {
            std::fs::create_dir_all(dir).unwrap();
            let fname = if func == "a^b" { "xor2".to_string() } else { std::env::var("GEO_CERT2_NAME").unwrap_or_else(|_| "f2".into()) };
            let tag = format!("{fname}-{}{}-b{b}", if merged { "merged" } else { "default" }, if full { "-full" } else { "" });
            let t1 = std::time::Instant::now();
            let path = format!("{dir}/{tag}.txt");
            let n = s.write_text(&tree, &tag, &path).unwrap();
            bytes = std::fs::metadata(&path).unwrap().len() as usize;
            println!("write {path} nodes={n} {:.3}s", t1.elapsed().as_secs_f64());
        }
        println!(
            "GEOCERT2 func={func} full={full} merged={merged} contrib={} bound={b} rules={} universe={} splits={} leaves={} sv_leaves={} iv_leaves={} bytes={bytes} time={secs:.3}s",
            inst.contrib_strong,
            rules_on && !merged,
            s.universe(),
            s.splits,
            s.leaves,
            s.sv_leaves,
            s.iv_leaves
        );
    }

    /// Certified values, tree sizes and emission (measurement):
    /// `GEO_CERT_ONLY=xor2 GEO_CERT_MERGED=0 GEO_CERT_OUT=target/geo-cert`.
    #[test]
    #[ignore = "measurement"]
    fn geo_cert_emit() {
        let only = std::env::var("GEO_CERT_ONLY").ok();
        let modes: Vec<bool> = match std::env::var("GEO_CERT_MERGED").ok().as_deref() {
            Some("0") => vec![false],
            Some("1") => vec![true],
            _ => vec![false, true],
        };
        let out = std::env::var("GEO_CERT_OUT").ok();
        let cap: u64 = std::env::var("GEO_CERT_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let fixed: Option<usize> = std::env::var("GEO_CERT_BOUND").ok().and_then(|v| v.parse().ok());
        for (name, a) in instances() {
            if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
                continue;
            }
            for &merged in &modes {
                let p = problem(&a, merged);
                let inst = Inst::of_geo(&p);
                let t0 = std::time::Instant::now();
                let (b, s, tree) = match fixed {
                    Some(b) => {
                        let mut s = CertSearch::new(&inst, b);
                        s.max_nodes = cap;
                        let t = s.run();
                        if let Some(f) = &s.failure {
                            println!("GEOCERT {name} merged={merged} bound={b} FAILED value={} {:?}", f.0, f.1);
                            continue;
                        }
                        (b, s, t)
                    }
                    None => best_bound(&inst, cap),
                };
                let secs = t0.elapsed().as_secs_f64();
                let mut bytes = 0;
                if let Some(dir) = &out {
                    std::fs::create_dir_all(dir).unwrap();
                    let tag = format!("{name}-{}-b{b}", if merged { "merged" } else { "default" });
                    let json = s.to_json(&tree, &tag);
                    bytes = json.len();
                    std::fs::write(format!("{dir}/{tag}.json"), json).unwrap();
                }
                println!(
                    "GEOCERT {name} merged={merged} bound={b} universe={} splits={} leaves={} bytes={bytes} time={secs:.3}s",
                    s.universe(),
                    s.splits,
                    s.leaves
                );
            }
        }
    }
}
