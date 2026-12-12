//! Track G1: class-network bound with support counting, by enumeration
//! (no SAT). `docs/geometric_network_bound.md`.
//!
//! The Lean theorem `Supp.class_support_bound_sound`
//! (`formal/RedstoneFormal/Domain/GeoSupport.lean`) says: if every `ClassNet`
//! of the instance and every support plan of it give
//! `levers + cost + overload >= L`, every S0 layout (under the G0
//! hypotheses) has at least `L` blocks. This file computes the least such
//! value by a goal-directed branch and bound over networks.
//!
//! The search is written over plain `Vec`s and masks so that it can be
//! translated later (Aeneas, track S1). Its completeness is an argument
//! (`docs/geometric_network_bound.md` 3절), checked by comparing the
//! support-free value with the SAT class bound (`class_bound.rs`).

/// Node kinds of `Net.Node`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub(super) enum Kind {
    T,
    S,
    D,
    R,
}

/// A network node: kind, class, strong mask (blocks only).
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub(super) struct Nd {
    pub(super) kind: Kind,
    pub(super) c: u64,
    pub(super) h: u64,
}

/// The instance (`Net.Problem`): case count, vocabulary masks (0 allowed),
/// lever classes, output classes, mode.
#[derive(Clone, Debug)]
pub(super) struct GeoProblem {
    pub(super) cases: usize,
    pub(super) vocab: Vec<u64>,
    pub(super) inputs: Vec<u64>,
    pub(super) outputs: Vec<u64>,
    pub(super) merged: bool,
}

/// What the evaluator adds on top of the plain class network.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Options {
    /// Count the support overload (`GeoSupport.lean`).
    pub(super) support: bool,
    /// Contributor interference (`GeoInterfere.lean`, `ContribStrong`): dust that weakly
    /// powers a block lies next to it, so the block's strong mask is inside the dust's
    /// class (`h ⊆ x`).
    pub(super) interference: bool,
    /// Torch support interference (`GeoInterfere.lean`, `clash`): the support of a torch
    /// under a block has no dust on top (counted with the support overload).
    pub(super) torch_support: bool,
    /// Tight XOR2 survivors (`GeoTight.lean`, `xor2_survivor_bound`): on the XOR2 instance
    /// (levers `0xa`, `0xc`), a network whose nodes are among the G2 survivors' nodes and
    /// include `S(0xd,0xd)` and `S(0xb,0xb)` needs `levers + nodes + 1` blocks.
    pub(super) xor_tight: bool,
    /// Tight G4 node sets (`GeoTight4.lean`, `xorC_bound`, `xorDa_bound`, `xorDc_bound`): on
    /// the XOR2 instance, a network with `S(0xd,0xd)`, `S(0xb,0xb)` whose nodes lie in one of
    /// the lists `XOR_NODES_C`, `XOR_NODES_DA` (with `D(0xa)`),
    /// `XOR_NODES_DC` (with `D(0xc)`) needs `levers + nodes + 1` blocks. Subsumes `xor_tight`.
    pub(super) xor_tight4: bool,
    /// G5b group B (`GeoTight5AB.lean`, `xorB_set_bound`, `xorBc_set_bound`; proved on S0 and
    /// for default-mode Φ): on the XOR2 instance, a leaf whose nodes contain one of the eight
    /// 13-node sets `xorB r o` (lever `a`'s block `S(0xa,0)` under `D(0xa)`) or their input
    /// mirrors needs `levers + 13 + 2 = 17` blocks.
    pub(super) xor_slack_b: bool,
    /// G5b group A (`GeoTight5AB.lean`, `xorA_set_bound'`, `phi_xorA_set_bound'`): the same for
    /// the four G3 survivor sets `xorA r o`. Proved: the `TightFreeC` hypotheses of
    /// `xorA_set_bound` are G5a's `xorC5_tight_false`/`xorC3_tight_false` (`tightFree_R5`/`_R3`).
    pub(super) xor_slack_a: bool,
    /// Tight G5a node sets (`GeoTight5R.lean`, `xorC5_bound`, `xorC3_bound`): on the XOR2
    /// instance, a network with `S(0xd,0xd)`, `S(0xb,0xb)` whose nodes lie in
    /// `XOR_NODES_C + R(5)` or `XOR_NODES_C + R(3)` needs `levers + nodes + 1` blocks.
    /// Subsumes the `XOR_NODES_C` case of `xor_tight4`.
    pub(super) xor_tight5r: bool,
    /// G6 general lists (`GeoTight6.lean`, `xorA_gen_bound`, `xorB_bound`, `xorBc_gen_bound` and
    /// their `phi_` versions): on the XOR2 instance, let `L` be the leaf's nodes inside the
    /// group A universe `xorNodes` (group B: `xorBAll`, or its input mirror). If `L` holds the
    /// group's five decisive nodes, every projection containing the leaf has
    /// `levers + |L| + 2` blocks (`|L|` without `R(6)` when `L` has both `D(6)` and `R(6)`).
    /// Subsumes `xor_slack_a`/`xor_slack_b` (the case `|L| = 13`).
    pub(super) xor_slack_gen: bool,
    /// Merged mode only: a repeater node `R x` (`x ⊆ d`, ranked before the dust) is a
    /// dust source without a `rep_dust` target, so it adds no cost (`MergedNet.RepSrcM`,
    /// `formal/RedstoneFormal/Domain/GeoMergedNet.lean`). The value is then a lower bound
    /// over `ClassNetM`, which `phys_projects_to_merged_network` /
    /// `phi_class_network_bound_merged` make sound for merged Φ solutions without the
    /// `WireRanked` hypothesis (a relaxation: never larger than the plain value).
    pub(super) merged_rep_src: bool,
    /// Stop after this many visits (0: no limit); the result is then a partial lower bound.
    pub(super) max_visits: u64,
}

/// Every flag off, no visit limit. Write option values as
/// `Options { <set fields>, ..Options::default() }` so that a new flag does not touch
/// every literal.
impl Default for Options {
    fn default() -> Self {
        Options {
            support: false,
            interference: false,
            torch_support: false,
            xor_tight: false,
            xor_tight4: false,
            xor_slack_b: false,
            xor_slack_a: false,
            xor_tight5r: false,
            xor_slack_gen: false,
            merged_rep_src: false,
            max_visits: 0,
        }
    }
}

/// Result of a search: the exact minimum when the search finished, otherwise the
/// largest budget proved empty plus one.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(super) struct Outcome {
    pub(super) exact: Option<usize>,
    pub(super) lower: usize,
    pub(super) witness: Vec<Nd>,
    pub(super) stats: Stats,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ob {
    Output(u64),
    Node(usize),
}

#[derive(Clone, Debug)]
struct State {
    nodes: Vec<Nd>,
    /// `prec[b]`: nodes ranked before `b`.
    prec: Vec<Vec<usize>>,
    /// Torch node under each block node.
    under: Vec<Option<usize>>,
    /// Repeater node index → distinct targets (`repIn` and `repDust`).
    rep_targets: Vec<Vec<usize>>,
    /// Lever `i` → block node it hangs on.
    attach: Vec<Option<usize>>,
    queue: Vec<Ob>,
    head: usize,
}

/// Search statistics.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Stats {
    pub(super) visits: u64,
    pub(super) leaves: u64,
    pub(super) aborted: bool,
}

/// The least `levers + cost (+ overload)` over networks, searching values `< limit`.
/// Returns the value and a witness node list.
pub(super) struct Search<'a> {
    p: &'a GeoProblem,
    opt: Options,
    full: u64,
    best: usize,
    witness: Vec<Nd>,
    /// Candidate strong masks per block class: unions of vocabulary classes inside it.
    hs: Vec<(u64, Vec<u64>)>,
    /// Least number of torch classes any network needs (OR-closure relaxation).
    min_torches: usize,
    /// When set, leaves within the budget are collected (distinct node sets with their
    /// least value) instead of tightening the budget.
    collect: Option<Vec<(Vec<Nd>, usize)>>,
    /// Called once per new collected node set (`node_sets_stream`, the anytime driver);
    /// `false` stops the search.
    on_new: Option<Box<dyn FnMut(&[Nd], usize) -> bool + 'a>>,
    /// Abort the search when set (`node_sets_stream`).
    stop: Option<&'a std::sync::atomic::AtomicBool>,
    pub(super) stats: Stats,
}

/// `Tight.xorNodes`: the nodes of the four XOR2 survivors of G2 (`h` is 0 off blocks).
const XOR_NODES: [(Kind, u64, u64); 15] = [
    (Kind::S, 6, 6),
    (Kind::S, 10, 10),
    (Kind::S, 11, 11),
    (Kind::S, 12, 12),
    (Kind::S, 13, 13),
    (Kind::T, 2, 0),
    (Kind::T, 3, 0),
    (Kind::T, 4, 0),
    (Kind::T, 5, 0),
    (Kind::R, 10, 0),
    (Kind::R, 12, 0),
    (Kind::R, 2, 0),
    (Kind::R, 4, 0),
    (Kind::R, 6, 0),
    (Kind::D, 6, 0),
];

/// `Tight4.xorNodesC`: the survivors' nodes plus `S(2,2)`, `S(4,4)`.
const XOR_NODES_C: [(Kind, u64, u64); 17] = [
    (Kind::S, 6, 6),
    (Kind::S, 10, 10),
    (Kind::S, 11, 11),
    (Kind::S, 12, 12),
    (Kind::S, 13, 13),
    (Kind::S, 2, 2),
    (Kind::S, 4, 4),
    (Kind::T, 2, 0),
    (Kind::T, 3, 0),
    (Kind::T, 4, 0),
    (Kind::T, 5, 0),
    (Kind::R, 10, 0),
    (Kind::R, 12, 0),
    (Kind::R, 2, 0),
    (Kind::R, 4, 0),
    (Kind::R, 6, 0),
    (Kind::D, 6, 0),
];

/// `Tight4.xorNodesDa`: lever `a`'s block `S(10,0)` powered by `D(10)` on top.
const XOR_NODES_DA: [(Kind, u64, u64); 16] = [
    (Kind::S, 6, 6),
    (Kind::S, 10, 0),
    (Kind::S, 11, 11),
    (Kind::S, 12, 12),
    (Kind::S, 13, 13),
    (Kind::T, 2, 0),
    (Kind::T, 3, 0),
    (Kind::T, 4, 0),
    (Kind::T, 5, 0),
    (Kind::R, 12, 0),
    (Kind::R, 2, 0),
    (Kind::R, 4, 0),
    (Kind::R, 6, 0),
    (Kind::R, 5, 0),
    (Kind::D, 6, 0),
    (Kind::D, 10, 0),
];

/// `Tight4.xorNodesDc`: the mirror of `XOR_NODES_DA` (inputs `a`, `b` swapped).
const XOR_NODES_DC: [(Kind, u64, u64); 16] = [
    (Kind::S, 6, 6),
    (Kind::S, 12, 0),
    (Kind::S, 13, 13),
    (Kind::S, 10, 10),
    (Kind::S, 11, 11),
    (Kind::T, 4, 0),
    (Kind::T, 5, 0),
    (Kind::T, 2, 0),
    (Kind::T, 3, 0),
    (Kind::R, 10, 0),
    (Kind::R, 4, 0),
    (Kind::R, 2, 0),
    (Kind::R, 6, 0),
    (Kind::R, 3, 0),
    (Kind::D, 6, 0),
    (Kind::D, 12, 0),
];

/// `Tight5.xorB` without `R(r)` and the output node `o`.
const XOR_SET_B: [(Kind, u64, u64); 11] = [
    (Kind::S, 6, 6),
    (Kind::S, 10, 0),
    (Kind::S, 11, 11),
    (Kind::S, 12, 12),
    (Kind::S, 13, 13),
    (Kind::T, 2, 0),
    (Kind::T, 3, 0),
    (Kind::T, 4, 0),
    (Kind::T, 5, 0),
    (Kind::D, 10, 0),
    (Kind::R, 12, 0),
];

/// `Tight5.xorA` without `R(r)` and the output node `o`.
const XOR_SET_A: [(Kind, u64, u64); 11] = [
    (Kind::S, 6, 6),
    (Kind::S, 10, 10),
    (Kind::S, 11, 11),
    (Kind::S, 12, 12),
    (Kind::S, 13, 13),
    (Kind::T, 2, 0),
    (Kind::T, 3, 0),
    (Kind::T, 4, 0),
    (Kind::T, 5, 0),
    (Kind::R, 10, 0),
    (Kind::R, 12, 0),
];

/// The G5b completions: `R(r)` for `r ∈ {2, 4}` and the output `D(6)` or `R(6)`.
const XOR_SET_REP: [(Kind, u64, u64); 2] = [(Kind::R, 2, 0), (Kind::R, 4, 0)];
const XOR_SET_OUT: [(Kind, u64, u64); 2] = [(Kind::D, 6, 0), (Kind::R, 6, 0)];

/// `Tight5.xorBAll`: the group B node universe (lever `a`'s side).
const XOR_B_ALL: [(Kind, u64, u64); 15] = [
    (Kind::S, 6, 6),
    (Kind::S, 10, 0),
    (Kind::S, 11, 11),
    (Kind::S, 12, 12),
    (Kind::S, 13, 13),
    (Kind::T, 2, 0),
    (Kind::T, 3, 0),
    (Kind::T, 4, 0),
    (Kind::T, 5, 0),
    (Kind::D, 10, 0),
    (Kind::R, 12, 0),
    (Kind::R, 2, 0),
    (Kind::R, 4, 0),
    (Kind::R, 6, 0),
    (Kind::D, 6, 0),
];

/// The decisive nodes of `xorA_gen_bound` and `xorB_bound`.
const XOR_REQ_A: [(Kind, u64, u64); 5] = [(Kind::S, 13, 13), (Kind::S, 11, 11), (Kind::S, 12, 12), (Kind::S, 10, 10), (Kind::S, 6, 6)];
const XOR_REQ_B: [(Kind, u64, u64); 5] = [(Kind::S, 13, 13), (Kind::S, 11, 11), (Kind::S, 12, 12), (Kind::D, 10, 0), (Kind::S, 6, 6)];

/// `Tight4.swM`: swap cases 1 and 2 (inputs `a`, `b`) in a 4-case mask.
fn swap_ab(m: u64) -> u64 {
    (m & !6) | ((m & 2) << 1) | ((m & 4) >> 1)
}

fn sub(a: u64, b: u64) -> bool {
    a & !b == 0
}

fn low_bit(m: u64) -> u64 {
    m & m.wrapping_neg()
}

impl<'a> Search<'a> {
    pub(super) fn new(p: &'a GeoProblem, opt: Options, limit: usize) -> Self {
        let full = if p.cases >= 64 { u64::MAX } else { (1u64 << p.cases) - 1 };
        let mut hs = Vec::new();
        for &s in &p.vocab {
            if hs.iter().any(|(x, _)| *x == s) {
                continue;
            }
            // Closure of unions of nonzero vocabulary classes (and levers) inside `s`.
            let mut set: Vec<u64> = vec![0];
            let gens: Vec<u64> =
                p.vocab.iter().chain(p.inputs.iter()).copied().filter(|&g| g != 0 && sub(g, s)).collect();
            let mut i = 0;
            while i < set.len() {
                let cur = set[i];
                for &g in &gens {
                    let u = cur | g;
                    if !set.contains(&u) {
                        set.push(u);
                    }
                }
                i += 1;
            }
            set.sort();
            hs.push((s, set));
        }
        let min_torches = min_torch_classes(p, full);
        Search {
            p,
            opt,
            full,
            best: limit,
            witness: Vec::new(),
            hs,
            min_torches,
            collect: None,
            on_new: None,
            stop: None,
            stats: Stats::default(),
        }
    }

    fn in_vocab(&self, c: u64) -> bool {
        self.p.vocab.contains(&c)
    }

    fn strong_masks(&self, s: u64) -> &[u64] {
        for (x, l) in &self.hs {
            if *x == s {
                return l;
            }
        }
        &[]
    }

    /// Network cost beyond the levers (`Net.cost`).
    fn cost(&self, st: &State) -> usize {
        let mut total = 0;
        for (i, x) in st.nodes.iter().enumerate() {
            total += match x.kind {
                Kind::T => st.under.iter().filter(|u| **u == Some(i)).count().max(1),
                Kind::R => st.rep_targets[i].len().max(1),
                _ => 1,
            };
        }
        total
    }

    fn reaches(st: &State, from: usize, to: usize) -> bool {
        // Is `to` ranked before `from` transitively (path to ← ... ← from in prec)?
        let mut stack = vec![from];
        let mut seen = vec![false; st.nodes.len()];
        while let Some(v) = stack.pop() {
            if v == to {
                return true;
            }
            if seen[v] {
                continue;
            }
            seen[v] = true;
            for &u in &st.prec[v] {
                stack.push(u);
            }
        }
        false
    }

    /// Add `a` before `b`; false on a cycle.
    fn before(st: &mut State, a: usize, b: usize) -> bool {
        if a == b || Self::reaches(st, a, b) {
            return false;
        }
        if !st.prec[b].contains(&a) {
            st.prec[b].push(a);
        }
        true
    }

    fn find(st: &State, x: Nd) -> Option<usize> {
        st.nodes.iter().position(|y| *y == x)
    }

    fn add(st: &mut State, x: Nd) -> usize {
        if let Some(i) = Self::find(st, x) {
            return i;
        }
        st.nodes.push(x);
        st.prec.push(Vec::new());
        st.under.push(None);
        st.rep_targets.push(Vec::new());
        let i = st.nodes.len() - 1;
        st.queue.push(Ob::Node(i));
        i
    }

    fn bound(&self, st: &State) -> usize {
        self.p.inputs.len() + self.cost(st)
    }

    #[cfg(test)]
    pub(super) fn run(&mut self) -> Outcome {
        let st = State {
            nodes: Vec::new(),
            prec: Vec::new(),
            under: Vec::new(),
            rep_targets: Vec::new(),
            attach: vec![None; self.p.inputs.len()],
            queue: self.p.outputs.iter().map(|&o| Ob::Output(o)).collect(),
            head: 0,
        };
        // Iterative deepening: the first budget with a network is the minimum.
        let limit = self.best;
        let mut lower = self.p.inputs.len();
        for budget in self.p.inputs.len()..limit {
            self.best = budget + 1;
            let t = std::time::Instant::now();
            let v0 = self.stats.visits;
            self.dfs(st.clone());
            if std::env::var("GEO_TRACE").is_ok() {
                eprintln!(
                    "GEOTRACE budget={budget} visits={} {:.3}s",
                    self.stats.visits - v0,
                    t.elapsed().as_secs_f64()
                );
            }
            if self.best <= budget {
                return Outcome {
                    exact: Some(self.best),
                    lower: self.best,
                    witness: self.witness.clone(),
                    stats: self.stats,
                };
            }
            if self.stats.aborted {
                break;
            }
            lower = budget + 1;
        }
        Outcome { exact: None, lower, witness: Vec::new(), stats: self.stats }
    }

    /// Admissible look-ahead: distinct support classes that pending torches still need
    /// (each is a new block node).
    fn lookahead(&self, st: &State) -> usize {
        let mut missing: Vec<u64> = Vec::new();
        for ob in &st.queue[st.head..] {
            if let Ob::Node(i) = *ob {
                let x = st.nodes[i];
                if x.kind == Kind::T {
                    let c = !x.c & self.full;
                    if !st.nodes.iter().any(|y| y.kind == Kind::S && y.c == c) && !missing.contains(&c) {
                        missing.push(c);
                    }
                }
            }
        }
        // Torches: at least `min_torches` torch nodes, each with a block node of its own
        // complement class (`ClassNet.torch`; distinct torch classes have distinct supports).
        let torches = st.nodes.iter().filter(|x| x.kind == Kind::T).count();
        let blocks = st.nodes.iter().filter(|x| x.kind == Kind::S).count();
        let more_t = self.min_torches.saturating_sub(torches);
        let more_s = self.min_torches.saturating_sub(blocks);
        missing.len().max(more_s) + more_t
    }

    fn dfs(&mut self, mut st: State) {
        self.stats.visits += 1;
        if self.opt.max_visits > 0 && self.stats.visits > self.opt.max_visits {
            self.stats.aborted = true;
        }
        if self.stop.is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed)) {
            self.stats.aborted = true;
        }
        if self.stats.aborted {
            return;
        }
        if self.bound(&st) + self.lookahead(&st) >= self.best {
            return;
        }
        if st.head < st.queue.len() {
            let ob = st.queue[st.head];
            st.head += 1;
            match ob {
                Ob::Output(o) => {
                    for kind in [Kind::T, Kind::D, Kind::R] {
                        if !self.class_ok(kind, o) {
                            continue;
                        }
                        let mut s2 = st.clone();
                        Self::add(&mut s2, Nd { kind, c: o, h: 0 });
                        self.dfs(s2);
                    }
                }
                Ob::Node(i) => {
                    let x = st.nodes[i];
                    match x.kind {
                        Kind::T => self.torch(st, i),
                        Kind::S => self.block(st, i),
                        Kind::D => self.dust(st, i),
                        Kind::R => self.repeater(st, i),
                    }
                }
            }
            return;
        }
        // Closing phase: unattached levers, then dust without a fitting support.
        if let Some(i) = st.attach.iter().position(|a| a.is_none()) {
            let lever = self.p.inputs[i];
            for s in self.p.vocab.clone() {
                if !sub(lever, s) {
                    continue;
                }
                for h in self.strong_masks(s).to_vec() {
                    if !sub(lever, h) {
                        continue;
                    }
                    let x = Nd { kind: Kind::S, c: s, h };
                    if Self::find(&st, x).is_some() {
                        continue; // that block declined this lever
                    }
                    let mut s2 = st.clone();
                    let j = Self::add(&mut s2, x);
                    s2.attach[i] = Some(j);
                    self.dfs(s2);
                }
            }
            return;
        }
        if let Some(d) = self.unsupported_dust(&st) {
            for s in self.p.vocab.clone() {
                if !sub(d, s) {
                    continue;
                }
                for h in self.strong_masks(s).to_vec() {
                    if !self.dust_fit(d, s, h) {
                        continue;
                    }
                    let x = Nd { kind: Kind::S, c: s, h };
                    if Self::find(&st, x).is_some() {
                        continue;
                    }
                    let mut s2 = st.clone();
                    Self::add(&mut s2, x);
                    self.dfs(s2);
                }
            }
            return;
        }
        if !st.nodes.iter().any(|x| x.kind == Kind::S) && st.nodes.iter().any(|x| x.kind == Kind::R) {
            // rep_support: some block node (only reached without any block).
            for s in self.p.vocab.clone() {
                for h in self.strong_masks(s).to_vec() {
                    let mut s2 = st.clone();
                    Self::add(&mut s2, Nd { kind: Kind::S, c: s, h });
                    self.dfs(s2);
                }
            }
            return;
        }
        self.stats.leaves += 1;
        let mut value = self.bound(&st)
            + if self.opt.torch_support {
                self.overload_torch(&st)
            } else if self.opt.support {
                self.overload(&st)
            } else {
                0
            };
        if (self.opt.xor_tight && self.xor_survivor(&st))
            || (self.opt.xor_tight4 && self.xor_tight4(&st))
            || (self.opt.xor_tight5r && self.xor_tight5r(&st))
        {
            value = value.max(self.p.inputs.len() + st.nodes.len() + 1);
        }
        if let Some(n) = self.xor_slack(&st) {
            value = value.max(self.p.inputs.len() + n + 2);
        }
        if let Some(n) = self.xor_slack_gen(&st) {
            value = value.max(self.p.inputs.len() + n + 2);
        }
        if value < self.best {
            if let Some(sets) = self.collect.as_mut() {
                let mut key = st.nodes.clone();
                key.sort();
                match sets.iter_mut().find(|(k, _)| *k == key) {
                    Some(e) => e.1 = e.1.min(value),
                    None => {
                        if let Some(f) = self.on_new.as_mut() {
                            if !f(&key, value) {
                                self.stats.aborted = true;
                            }
                        }
                        sets.push((key, value));
                    }
                }
                return;
            }
            self.best = value;
            self.witness = st.nodes.clone();
        }
    }

    /// The hypotheses of `Tight.xor2_survivor_bound` that a leaf can check: the XOR2
    /// levers, nodes among `xorNodes`, and the blocks `S(0xd,0xd)`, `S(0xb,0xb)`. Sound for
    /// the projection's node set `R ⊇ L`: if `R = L` the theorem applies; otherwise
    /// `blocks ≥ levers + |R| ≥ levers + |L| + 1` (`Tight.nodes_count`).
    fn xor_survivor(&self, st: &State) -> bool {
        let mut inputs = self.p.inputs.clone();
        inputs.sort();
        self.p.cases == 4
            && inputs == [0xa, 0xc]
            && st.nodes.iter().all(|x| XOR_NODES.contains(&(x.kind, x.c, x.h)))
            && st.nodes.contains(&Nd { kind: Kind::S, c: 0xd, h: 0xd })
            && st.nodes.contains(&Nd { kind: Kind::S, c: 0xb, h: 0xb })
    }

    /// The hypotheses of the G4 tight theorems (`GeoTight4.lean`): on the XOR2 instance, the
    /// leaf's nodes include `S(0xd,0xd)` and `S(0xb,0xb)` and lie in `xorNodesC`
    /// (`xorC_bound`), or in `xorNodesDa` with `D(0xa)` (`xorDa_bound`), or in `xorNodesDc` with
    /// `D(0xc)` (`xorDc_bound`). Each theorem gives `levers + nodes + 1` blocks when the
    /// projection has exactly these nodes; a strictly larger projection gives it by
    /// `Tight.nodes_count` (same argument as `xor_survivor`).
    fn xor_tight4(&self, st: &State) -> bool {
        let mut inputs = self.p.inputs.clone();
        inputs.sort();
        if self.p.cases != 4 || inputs != [0xa, 0xc] {
            return false;
        }
        let has = |k: Kind, c: u64, h: u64| st.nodes.contains(&Nd { kind: k, c, h });
        let within = |list: &[(Kind, u64, u64)]| st.nodes.iter().all(|x| list.contains(&(x.kind, x.c, x.h)));
        if !(has(Kind::S, 0xd, 0xd) && has(Kind::S, 0xb, 0xb)) {
            return false;
        }
        within(&XOR_NODES_C)
            ||(within(&XOR_NODES_DA) && has(Kind::D, 0xa, 0))
            || (within(&XOR_NODES_DC) && has(Kind::D, 0xc, 0))
    }

    /// The hypotheses of the G5b theorems (`GeoTight5AB.lean`): on the XOR2 instance, the leaf's
    /// nodes contain a 13-node set `xorB r o` or its input mirror (`xor_slack_b`), or `xorA r o`
    /// (`xor_slack_a`). Returns the set's size; the theorems give `levers + 13 + 2` blocks for
    /// every projection containing the set, so the rule is sound for any `R ⊇` leaf nodes.
    fn xor_slack(&self, st: &State) -> Option<usize> {
        if !(self.opt.xor_slack_a || self.opt.xor_slack_b) {
            return None;
        }
        let mut inputs = self.p.inputs.clone();
        inputs.sort();
        if self.p.cases != 4 || inputs != [0xa, 0xc] {
            return None;
        }
        let has = |(k, c, h): (Kind, u64, u64)| st.nodes.contains(&Nd { kind: k, c, h });
        let mirror = |(k, c, h): (Kind, u64, u64)| (k, swap_ab(c), swap_ab(h));
        for r in XOR_SET_REP {
            for o in XOR_SET_OUT {
                let set_b = XOR_SET_B.iter().copied().chain([r, o]);
                if self.opt.xor_slack_b
                    && (set_b.clone().all(has) || set_b.map(mirror).all(has))
                {
                    return Some(13);
                }
                if self.opt.xor_slack_a && XOR_SET_A.iter().copied().chain([r, o]).all(has) {
                    return Some(13);
                }
            }
        }
        None
    }

    /// The general-list G6 rule (`xor_slack_gen`): the largest `|L|` over the three universes
    /// (`xorNodes`, `xorBAll`, mirrored `xorBAll`) whose decisive nodes the leaf holds.
    fn xor_slack_gen(&self, st: &State) -> Option<usize> {
        if !self.opt.xor_slack_gen {
            return None;
        }
        let mut inputs = self.p.inputs.clone();
        inputs.sort();
        if self.p.cases != 4 || inputs != [0xa, 0xc] {
            return None;
        }
        let key = |x: &Nd| (x.kind, x.c, x.h);
        let mirror = |(k, c, h): (Kind, u64, u64)| (k, swap_ab(c), swap_ab(h));
        let count = |nodes: &[(Kind, u64, u64)], universe: &[(Kind, u64, u64)], req: &[(Kind, u64, u64)]| {
            let l: Vec<_> = nodes.iter().copied().filter(|x| universe.contains(x)).collect();
            if !req.iter().all(|r| l.contains(r)) {
                return None;
            }
            let both = l.contains(&(Kind::D, 6, 0)) && l.contains(&(Kind::R, 6, 0));
            Some(l.len() - usize::from(both))
        };
        let nodes: Vec<_> = st.nodes.iter().map(key).collect();
        let mirrored: Vec<_> = nodes.iter().copied().map(mirror).collect();
        [
            count(&nodes, &XOR_NODES, &XOR_REQ_A),
            count(&nodes, &XOR_B_ALL, &XOR_REQ_B),
            count(&mirrored, &XOR_B_ALL, &XOR_REQ_B),
        ]
        .into_iter()
        .flatten()
        .max()
    }

    /// The hypotheses of the G5a tight theorems (`GeoTight5R.lean`): on the XOR2 instance, the
    /// leaf's nodes include `S(0xd,0xd)` and `S(0xb,0xb)` and lie in `XOR_NODES_C` plus `R(5)`
    /// (`xorC5_bound`) or `XOR_NODES_C` plus `R(3)` (`xorC3_bound`). A strictly larger
    /// projection gives `levers + nodes + 1` by `Tight.nodes_count` (as `xor_survivor`).
    fn xor_tight5r(&self, st: &State) -> bool {
        let mut inputs = self.p.inputs.clone();
        inputs.sort();
        if self.p.cases != 4 || inputs != [0xa, 0xc] {
            return false;
        }
        let has = |k: Kind, c: u64, h: u64| st.nodes.contains(&Nd { kind: k, c, h });
        if !(has(Kind::S, 0xd, 0xd) && has(Kind::S, 0xb, 0xb)) {
            return false;
        }
        let within_plus = |extra: (Kind, u64, u64)| {
            st.nodes.iter().all(|x| XOR_NODES_C.contains(&(x.kind, x.c, x.h)) || (x.kind, x.c, x.h) == extra)
        };
        within_plus((Kind::R, 5, 0)) || within_plus((Kind::R, 3, 0))
    }

    fn class_ok(&self, kind: Kind, c: u64) -> bool {
        match kind {
            Kind::S => self.in_vocab(c),
            _ => c != 0 && self.in_vocab(c),
        }
    }

    /// Dust support: the block's strong power drives the dust, the dust powers the block
    /// (`SuppFit`). Without support counting only `d ⊆ s` (`dust_support`).
    fn dust_fit(&self, d: u64, s: u64, h: u64) -> bool {
        sub(d, s) && (!self.opt.support || sub(h, d))
    }

    fn unsupported_dust(&self, st: &State) -> Option<u64> {
        st.nodes.iter().find_map(|x| {
            (x.kind == Kind::D
                && !st.nodes.iter().any(|y| y.kind == Kind::S && self.dust_fit(x.c, y.c, y.h)))
            .then_some(x.c)
        })
    }

    /// Least overload of a support plan that also places one support of every torch
    /// that stands under a block (`GeoInterfere.lean`, `torch_under_not_dust_top`): such a
    /// torch's support cell has no dust on top. A block node `Y` with `dU` dust units,
    /// `rU` repeater units and a torch unit then needs `dU + max(rU, 1)` cells, without a
    /// torch unit `max(1, dU + rU)`. Exhaustive over dust and torch choices (small).
    fn overload_torch(&self, st: &State) -> usize {
        let blocks: Vec<usize> = (0..st.nodes.len()).filter(|&i| st.nodes[i].kind == Kind::S).collect();
        let dusts: Vec<u64> = st.nodes.iter().filter(|x| x.kind == Kind::D).map(|x| x.c).collect();
        let rep_units: usize = (0..st.nodes.len())
            .filter(|&i| st.nodes[i].kind == Kind::R)
            .map(|i| st.rep_targets[i].len().max(1))
            .sum();
        // Torch nodes that stand under some block node.
        let torches: Vec<u64> = (0..st.nodes.len())
            .filter(|&i| st.nodes[i].kind == Kind::T && st.under.iter().any(|u| *u == Some(i)))
            .map(|i| st.nodes[i].c)
            .collect();
        let dust_opts: Vec<Vec<usize>> = dusts
            .iter()
            .map(|&d| {
                (0..blocks.len())
                    .filter(|&b| {
                        let y = st.nodes[blocks[b]];
                        self.dust_fit(d, y.c, y.h)
                    })
                    .collect()
            })
            .collect();
        let torch_opts: Vec<Vec<usize>> = torches
            .iter()
            .map(|&t| {
                let c = !t & self.full;
                (0..blocks.len()).filter(|&b| st.nodes[blocks[b]].c == c).collect()
            })
            .collect();
        if dust_opts.iter().chain(torch_opts.iter()).any(|o| o.is_empty()) {
            return self.overload(st); // no plan of this shape (cannot happen at a leaf)
        }
        let mut best = usize::MAX;
        let mut du = vec![0usize; blocks.len()];
        let mut tu = vec![false; blocks.len()];
        self.overload_torch_rec(&dust_opts, &torch_opts, 0, &mut du, &mut tu, rep_units, &mut best);
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn overload_torch_rec(
        &self,
        dust_opts: &[Vec<usize>],
        torch_opts: &[Vec<usize>],
        k: usize,
        du: &mut Vec<usize>,
        tu: &mut Vec<bool>,
        rep_units: usize,
        best: &mut usize,
    ) {
        if k < dust_opts.len() {
            for &b in &dust_opts[k] {
                du[b] += 1;
                self.overload_torch_rec(dust_opts, torch_opts, k + 1, du, tu, rep_units, best);
                du[b] -= 1;
            }
            return;
        }
        let j = k - dust_opts.len();
        if j < torch_opts.len() {
            for &b in &torch_opts[j] {
                let old = tu[b];
                tu[b] = true;
                self.overload_torch_rec(dust_opts, torch_opts, k + 1, du, tu, rep_units, best);
                tu[b] = old;
            }
            return;
        }
        // Cells: every block node keeps one cell; dust-topped cells are separate; a torch
        // unit or an otherwise empty node offers one free top for a repeater.
        let mut cells = 0;
        let mut free = 0;
        for b in 0..du.len() {
            cells += (du[b] + usize::from(tu[b])).max(1);
            if du[b] == 0 || tu[b] {
                free += 1;
            }
        }
        let total = cells + rep_units.saturating_sub(free);
        *best = (*best).min(total - du.len());
    }

    /// Least overload of a support plan: units minus a maximum matching onto distinct
    /// block nodes (repeater units fit every block).
    fn overload(&self, st: &State) -> usize {
        let blocks: Vec<usize> = (0..st.nodes.len()).filter(|&i| st.nodes[i].kind == Kind::S).collect();
        let dusts: Vec<usize> = (0..st.nodes.len()).filter(|&i| st.nodes[i].kind == Kind::D).collect();
        let rep_units: usize = (0..st.nodes.len())
            .filter(|&i| st.nodes[i].kind == Kind::R)
            .map(|i| st.rep_targets[i].len().max(1))
            .sum();
        // Kuhn's matching dust → blocks.
        let mut owner: Vec<Option<usize>> = vec![None; blocks.len()];
        let mut matched = 0;
        for di in 0..dusts.len() {
            let mut seen = vec![false; blocks.len()];
            if self.augment(st, &blocks, &dusts, di, &mut seen, &mut owner) {
                matched += 1;
            }
        }
        let units = dusts.len() + rep_units;
        units - (matched + rep_units).min(blocks.len())
    }

    fn augment(
        &self,
        st: &State,
        blocks: &[usize],
        dusts: &[usize],
        di: usize,
        seen: &mut Vec<bool>,
        owner: &mut Vec<Option<usize>>,
    ) -> bool {
        let d = st.nodes[dusts[di]].c;
        for bi in 0..blocks.len() {
            let y = st.nodes[blocks[bi]];
            if seen[bi] || !self.dust_fit(d, y.c, y.h) {
                continue;
            }
            seen[bi] = true;
            let free = match owner[bi] {
                None => true,
                Some(other) => self.augment(st, blocks, dusts, other, seen, owner),
            };
            if free {
                owner[bi] = Some(di);
                return true;
            }
        }
        false
    }

    /// Choose an existing or new node `x` and continue with `k` on it.
    fn with_node(&mut self, st: &State, x: Nd, k: &mut dyn FnMut(&mut Self, State, usize)) {
        if !self.class_ok(x.kind, x.c) {
            return;
        }
        let mut s2 = st.clone();
        let j = Self::add(&mut s2, x);
        k(self, s2, j);
    }

    fn torch(&mut self, st: State, i: usize) {
        let t = st.nodes[i].c;
        let c = !t & self.full;
        if !self.in_vocab(c) {
            return;
        }
        for h in self.strong_masks(c).to_vec() {
            self.with_node(&st, Nd { kind: Kind::S, c, h }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    me.dfs(s2);
                }
            });
        }
    }

    fn block(&mut self, st: State, i: usize) {
        let y = st.nodes[i];
        // Under torch: none, or a torch class inside h.
        self.block_levers(st.clone(), i, 0, 0);
        let torches: Vec<u64> = self.p.vocab.iter().copied().filter(|&t| t != 0 && sub(t, y.h)).collect();
        for t in torches {
            self.with_node(&st, Nd { kind: Kind::T, c: t, h: 0 }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    s2.under[i] = Some(j);
                    me.block_levers(s2, i, 0, t);
                }
            });
        }
    }

    /// Decide for each unattached lever inside `h` whether it hangs here.
    fn block_levers(&mut self, st: State, i: usize, from: usize, covered: u64) {
        let y = st.nodes[i];
        if from == self.p.inputs.len() {
            self.block_strong(st, i, covered);
            return;
        }
        let lever = self.p.inputs[from];
        if st.attach[from].is_none() && sub(lever, y.h) {
            let mut s2 = st.clone();
            s2.attach[from] = Some(i);
            self.block_levers(s2, i, from + 1, covered | lever);
        }
        self.block_levers(st, i, from + 1, covered);
    }

    /// Cover the remaining strong cases by repeaters facing the block.
    fn block_strong(&mut self, st: State, i: usize, covered: u64) {
        if self.bound(&st) >= self.best {
            return;
        }
        let y = st.nodes[i];
        let rest = y.h & !covered;
        if rest == 0 {
            self.block_contrib(st, i, y.h);
            return;
        }
        let k = low_bit(rest);
        let reps: Vec<u64> = self.p.vocab.iter().copied().filter(|&r| r & k != 0 && sub(r, y.h)).collect();
        for r in reps {
            self.with_node(&st, Nd { kind: Kind::R, c: r, h: 0 }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    if !s2.rep_targets[j].contains(&i) {
                        s2.rep_targets[j].push(i);
                    }
                    me.block_strong(s2, i, covered | r);
                }
            });
        }
    }

    /// Cover the weak cases (`s \ h`) by dust ranked before the block.
    fn block_contrib(&mut self, st: State, i: usize, covered: u64) {
        if self.bound(&st) >= self.best {
            return;
        }
        let y = st.nodes[i];
        let rest = y.c & !covered;
        if rest == 0 {
            self.dfs(st);
            return;
        }
        let k = low_bit(rest);
        let strong_in = self.opt.interference;
        let ds: Vec<u64> = self
            .p
            .vocab
            .iter()
            .copied()
            .filter(|&d| d & k != 0 && sub(d, y.c) && (!strong_in || sub(y.h, d)))
            .collect();
        for d in ds {
            self.with_node(&st, Nd { kind: Kind::D, c: d, h: 0 }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    me.block_contrib(s2, i, covered | d);
                }
            });
        }
    }

    fn dust(&mut self, st: State, i: usize) {
        let d = st.nodes[i].c;
        if self.p.merged {
            self.dust_cover(st, i, 0);
        } else {
            self.dust_source(st, i, d);
        }
    }

    /// One source of class `x` for dust node `i` (`DustSrc`).
    fn dust_source(&mut self, st: State, i: usize, x: u64) {
        let d = st.nodes[i].c;
        if self.p.inputs.contains(&x) {
            self.dust_next(st.clone(), i, x);
        }
        self.with_node(&st, Nd { kind: Kind::T, c: x, h: 0 }, &mut |me, mut s2, j| {
            if Self::before(&mut s2, j, i) {
                me.dust_next(s2, i, x);
            }
        });
        self.with_node(&st, Nd { kind: Kind::R, c: x, h: 0 }, &mut |me, mut s2, j| {
            if Self::before(&mut s2, j, i) {
                if !s2.rep_targets[j].contains(&i) {
                    s2.rep_targets[j].push(i);
                }
                me.dust_next(s2, i, x);
            }
        });
        if self.p.merged && x != d {
            self.with_node(&st, Nd { kind: Kind::D, c: x, h: 0 }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    me.dust_next(s2, i, x);
                }
            });
        }
        let blocks: Vec<u64> = self.p.vocab.iter().copied().filter(|&s| sub(x, s)).collect();
        for s in blocks {
            if !self.strong_masks(s).contains(&x) {
                continue;
            }
            self.with_node(&st, Nd { kind: Kind::S, c: s, h: x }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    me.dust_next(s2, i, x);
                }
            });
        }
    }

    fn dust_next(&mut self, st: State, i: usize, x: u64) {
        if self.p.merged {
            self.dust_cover(st, i, x);
        } else {
            self.dfs(st);
        }
    }

    /// Merged mode: cover every on-case of the dust by sources inside it.
    fn dust_cover(&mut self, st: State, i: usize, covered: u64) {
        if self.bound(&st) >= self.best {
            return;
        }
        let d = st.nodes[i].c;
        let rest = d & !covered;
        if rest == 0 {
            self.dfs(st);
            return;
        }
        let k = low_bit(rest);
        let mut xs: Vec<u64> = self.p.vocab.iter().copied().filter(|&x| x & k != 0 && sub(x, d)).collect();
        for &x in &self.p.inputs {
            if x & k != 0 && sub(x, d) && !xs.contains(&x) {
                xs.push(x);
            }
        }
        for x in xs {
            self.dust_source_merged(st.clone(), i, x, covered);
        }
    }

    fn dust_source_merged(&mut self, st: State, i: usize, x: u64, covered: u64) {
        let d = st.nodes[i].c;
        let next = covered | x;
        if self.p.inputs.contains(&x) {
            self.dust_cover(st.clone(), i, next);
        }
        self.with_node(&st, Nd { kind: Kind::T, c: x, h: 0 }, &mut |me, mut s2, j| {
            if Self::before(&mut s2, j, i) {
                me.dust_cover(s2, i, next);
            }
        });
        let free_rep = self.opt.merged_rep_src;
        self.with_node(&st, Nd { kind: Kind::R, c: x, h: 0 }, &mut |me, mut s2, j| {
            if Self::before(&mut s2, j, i) {
                if !free_rep && !s2.rep_targets[j].contains(&i) {
                    s2.rep_targets[j].push(i);
                }
                me.dust_cover(s2, i, next);
            }
        });
        if x != d {
            self.with_node(&st, Nd { kind: Kind::D, c: x, h: 0 }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    me.dust_cover(s2, i, next);
                }
            });
        }
        let blocks: Vec<u64> = self.p.vocab.iter().copied().filter(|&s| sub(x, s)).collect();
        for s in blocks {
            if !self.strong_masks(s).contains(&x) {
                continue;
            }
            self.with_node(&st, Nd { kind: Kind::S, c: s, h: x }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    me.dust_cover(s2, i, next);
                }
            });
        }
    }

    fn repeater(&mut self, st: State, i: usize) {
        let r = st.nodes[i].c;
        if self.p.inputs.contains(&r) {
            self.dfs(st.clone());
        }
        for kind in [Kind::D, Kind::T] {
            self.with_node(&st, Nd { kind, c: r, h: 0 }, &mut |me, mut s2, j| {
                if Self::before(&mut s2, j, i) {
                    me.dfs(s2);
                }
            });
        }
        if self.in_vocab(r) {
            for h in self.strong_masks(r).to_vec() {
                self.with_node(&st, Nd { kind: Kind::S, c: r, h }, &mut |me, mut s2, j| {
                    if Self::before(&mut s2, j, i) {
                        me.dfs(s2);
                    }
                });
            }
        }
    }
}

/// Is `m` an OR of members of `gens` (`OrClosure`)?
fn in_closure(m: u64, gens: &[u64]) -> bool {
    gens.iter().filter(|&&g| sub(g, m)).fold(0, |a, &g| a | g) == m
}

/// The least number of torch classes from the vocabulary such that, in some order,
/// every torch's complement is an OR of levers and earlier torches and every output is
/// an OR of levers and torches. Every class network has at least that many torch nodes:
/// every class it carries is such an OR (blocks: their strong and dust sources; dust and
/// repeaters: copies or, merged, ORs of their sources).
fn min_torch_classes(p: &GeoProblem, full: u64) -> usize {
    let cands: Vec<u64> =
        p.vocab.iter().copied().filter(|&t| t != 0 && p.vocab.contains(&(!t & full))).collect();
    if cands.len() > 20 {
        return 0; // no bound rather than a truncated (unsound) one
    }
    let n = cands.len();
    let mut best = usize::MAX;
    for set in 0u64..(1u64 << n) {
        let size = set.count_ones() as usize;
        if size >= best {
            continue;
        }
        let mut gens: Vec<u64> = p.inputs.clone();
        let mut left: Vec<u64> = (0..n).filter(|&i| set >> i & 1 == 1).map(|i| cands[i]).collect();
        loop {
            let before = left.len();
            let mut k = 0;
            while k < left.len() {
                if in_closure(!left[k] & full, &gens) {
                    gens.push(left.remove(k));
                } else {
                    k += 1;
                }
            }
            if left.is_empty() || left.len() == before {
                break;
            }
        }
        if left.is_empty() && p.outputs.iter().all(|&o| in_closure(o, &gens)) {
            best = size;
        }
    }
    if best == usize::MAX { 0 } else { best }
}

/// Every distinct node set of a network (with a support plan when `opt.support`) whose
/// value is at most `budget`.
#[cfg(test)]
pub(super) fn node_sets_within(p: &GeoProblem, opt: Options, budget: usize) -> (Vec<(Vec<Nd>, usize)>, Stats) {
    let mut s = Search::new(p, opt, budget + 1);
    s.collect = Some(Vec::new());
    let st = State {
        nodes: Vec::new(),
        prec: Vec::new(),
        under: Vec::new(),
        rep_targets: Vec::new(),
        attach: vec![None; p.inputs.len()],
        queue: p.outputs.iter().map(|&o| Ob::Output(o)).collect(),
        head: 0,
    };
    s.dfs(st);
    (s.collect.take().unwrap_or_default(), s.stats)
}

/// `node_sets_within`, calling `f` on each new node set as soon as it is found (the
/// anytime driver embeds survivors while the enumeration runs); stops when `stop` is set
/// or `f` returns `false`.
pub(super) fn node_sets_stream<'a>(
    p: &'a GeoProblem,
    opt: Options,
    budget: usize,
    stop: &'a std::sync::atomic::AtomicBool,
    f: impl FnMut(&[Nd], usize) -> bool + 'a,
) -> Stats {
    let mut s = Search::new(p, opt, budget + 1);
    s.collect = Some(Vec::new());
    s.on_new = Some(Box::new(f));
    s.stop = Some(stop);
    let st = State {
        nodes: Vec::new(),
        prec: Vec::new(),
        under: Vec::new(),
        rep_targets: Vec::new(),
        attach: vec![None; p.inputs.len()],
        queue: p.outputs.iter().map(|&o| Ob::Output(o)).collect(),
        head: 0,
    };
    s.dfs(st);
    s.stats
}

/// The least value below `limit`, or `None`.
#[cfg(test)]
pub(super) fn geo_bound(p: &GeoProblem, opt: Options, limit: usize) -> Outcome {
    Search::new(p, opt, limit).run()
}

pub(super) fn of_class_problem(p: &super::class_bound::ClassProblem) -> GeoProblem {
    GeoProblem {
        cases: p.cases,
        vocab: p.functions.clone(),
        inputs: p.inputs.iter().map(|&i| p.functions[i]).collect(),
        outputs: p.outputs.iter().map(|&i| p.functions[i]).collect(),
        merged: p.merged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::logic::LogicGraph;
    use crate::transform::place_and_route::local_placer::exact::class_bound;
    use crate::transform::place_and_route::local_placer::exact::netlist::NorNetlist;

    fn problem(assignments: &[(&str, &str)], merged: bool) -> class_bound::ClassProblem {
        let logic = LogicGraph::from_assignments(
            assignments.iter().map(|(n, e)| (n.to_string(), e.to_string())),
        )
        .unwrap()
        .prepare_place()
        .unwrap();
        let netlist = NorNetlist::from_logic_graph(&logic).unwrap();
        class_bound::ClassProblem::of_netlist(&netlist, merged).unwrap()
    }

    fn fmt(w: &[Nd]) -> String {
        let mut w = w.to_vec();
        w.sort();
        w.iter()
            .map(|x| match x.kind {
                Kind::S => format!("S({:#x},{:#x})", x.c, x.h),
                k => format!("{k:?}({:#x})", x.c),
            })
            .collect::<Vec<_>>()
            .join(" ")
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
            ("and3", vec![("out", "a&b&c")]),
            ("maj3", vec![("out", "(a&b)|(a&c)|(b&c)")]),
        ]
    }

    /// The support-free enumeration equals the SAT class bound on the small instances.
    #[test]
    fn enumeration_matches_sat_class_bound_small() {
        for (name, a) in instances().into_iter().take(5) {
            for merged in [false, true] {
                let cp = problem(&a, merged);
                let sat = class_bound::class_bound(&cp, 40).map(|x| x.0);
                let p = of_class_problem(&cp);
                let en = geo_bound(&p, Options::default(), 41).exact;
                assert_eq!(en, sat, "{name} merged={merged}");
            }
        }
    }

    /// Soundness smoke test of the interference terms: on the A-tier instances the bound
    /// with every term stays at the known optimum (`docs/fast_optimal_a_tier.md`).
    #[test]
    fn interference_bound_within_known_optima_small() {
        // (name, default optimum, merged optimum)
        let optima = [("not", 3, 3), ("nor2", 4, 4), ("or2", 4, 4), ("and2", 9, 9), ("nand2", 9, 8)];
        for (name, a) in instances().into_iter().take(5) {
            let (_, opt_default, opt_merged) = *optima.iter().find(|o| o.0 == name).unwrap();
            for merged in [false, true] {
                let p = of_class_problem(&problem(&a, merged));
                let opt = Options { support: true, interference: true, torch_support: true, xor_tight: true, xor_tight4: true, xor_tight5r: true, xor_slack_b: true, xor_slack_gen: true, ..Options::default() };
                let v = geo_bound(&p, opt, 41).exact.unwrap();
                let known = if merged { opt_merged } else { opt_default };
                assert!(v <= known, "{name} merged={merged}: bound {v} exceeds optimum {known}");
            }
        }
    }

    /// `merged_rep_src` (`MergedNet.ClassNetM`) relaxes the merged class network: its
    /// value never exceeds the plain merged value, stays within the known merged optima,
    /// and changes nothing in default mode.
    #[test]
    fn merged_rep_src_is_a_relaxation_small() {
        let optima = [("not", 3), ("nor2", 4), ("or2", 4), ("and2", 9), ("nand2", 8)];
        for (name, a) in instances().into_iter().take(5) {
            let known = optima.iter().find(|o| o.0 == name).unwrap().1;
            for (support, interference, torch_support) in [(false, false, false), (true, true, true)] {
                let base = Options { support, interference, torch_support, ..Options::default() };
                let relaxed = Options { merged_rep_src: true, ..base };
                let pm = of_class_problem(&problem(&a, true));
                let plain = geo_bound(&pm, base, 41).exact.unwrap();
                let v = geo_bound(&pm, relaxed, 41).exact.unwrap();
                assert!(v <= plain, "{name}: relaxed {v} > plain {plain}");
                assert!(v <= known, "{name}: relaxed {v} exceeds merged optimum {known}");
                let pd = of_class_problem(&problem(&a, false));
                assert_eq!(geo_bound(&pd, base, 41).exact, geo_bound(&pd, relaxed, 41).exact, "{name} default");
            }
        }
    }

    /// Distinct node sets at a budget (measurement): `GEO_ONLY=xor2 GEO_BUDGET=15`.
    #[test]
    #[ignore = "measurement"]
    fn geo_node_sets() {
        let name = std::env::var("GEO_ONLY").unwrap_or_else(|_| "xor2".into());
        let budget: usize = std::env::var("GEO_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(15);
        let merged = std::env::var("GEO_MERGED").map(|v| v == "1").unwrap_or(false);
        let a = instances().into_iter().find(|(n, _)| *n == name).unwrap().1;
        let p = of_class_problem(&problem(&a, merged));
        let t = std::time::Instant::now();
        let flag = |n: &str| std::env::var(n).map(|v| v == "1").unwrap_or(false);
        let both = flag("GEO_INTERFERE");
        let opt = Options {
            support: true,
            interference: both || flag("GEO_CONTRIB"),
            torch_support: both || flag("GEO_TORCH"),
            xor_tight: flag("GEO_XOR_TIGHT"),
            xor_tight4: flag("GEO_XOR_TIGHT4"),
            xor_slack_b: flag("GEO_XOR_SLACK_B"),
            xor_slack_a: flag("GEO_XOR_SLACK_A"),
            xor_tight5r: flag("GEO_XOR_TIGHT5R"),
            xor_slack_gen: flag("GEO_XOR_SLACK_GEN"),
            merged_rep_src: flag("GEO_MERGED_REP"),
            ..Options::default()
        };
        let (sets, stats) = node_sets_within(&p, opt, budget);
        println!("GEOSETS {name} merged={merged} budget={budget} sets={} visits={} time={:.3}s", sets.len(), stats.visits, t.elapsed().as_secs_f64());
        for (set, value) in &sets {
            println!("GEOSET value={value} nodes={} {}", set.len(), fmt(set));
        }
    }

    /// Merged bound with the **full vocabulary** (every mask `0 ..= full`), the problem shape
    /// of `Spec.spec_merged_interference_bound` (`docs/spec_relations.md`): a physical layout
    /// may use classes outside the netlist vocabulary. Measurement:
    /// `GEO_ONLY=xor2 GEO_MAX_VISITS=... cargo test --release geo_bound_full_vocab -- --ignored --nocapture`.
    #[test]
    #[ignore = "measurement"]
    fn geo_bound_full_vocab() {
        let only = std::env::var("GEO_ONLY").unwrap_or_else(|_| "xor2".into());
        let cap: u64 = std::env::var("GEO_MAX_VISITS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        for (name, a) in instances() {
            if !only.split(',').any(|x| x == name) {
                continue;
            }
            let mut p = of_class_problem(&problem(&a, true));
            let full: u64 = if p.cases >= 64 { u64::MAX } else { (1u64 << p.cases) - 1 };
            let netlist_vocab = p.vocab.len();
            p.vocab = (0..=full).collect();
            for (support, interference, torch_support) in [(false, false, false), (true, true, true)] {
                let t = std::time::Instant::now();
                let opt = Options { support, interference, torch_support, merged_rep_src: true, max_visits: cap, ..Options::default() };
                let r = geo_bound(&p, opt, 41);
                println!(
                    "GEOFULL {name} vocab={} (netlist {netlist_vocab}) support={support} contrib={interference} torch={torch_support} exact={:?} lower={} aborted={} visits={} time={:.3}s [{}]",
                    p.vocab.len(),
                    r.exact,
                    r.lower,
                    r.stats.aborted,
                    r.stats.visits,
                    t.elapsed().as_secs_f64(),
                    fmt(&r.witness)
                );
            }
        }
    }

    /// Values and times on every instance (measurement; `--ignored --nocapture`).
    #[test]
    #[ignore = "measurement"]
    fn geo_bound_values() {
        let only = std::env::var("GEO_ONLY").ok();
        let modes: Vec<bool> = match std::env::var("GEO_MERGED").ok().as_deref() {
            Some("0") => vec![false],
            Some("1") => vec![true],
            _ => vec![false, true],
        };
        let sat_on = std::env::var("GEO_SAT").map(|v| v == "1").unwrap_or(false);
        let merged_rep_src = std::env::var("GEO_MERGED_REP").map(|v| v == "1").unwrap_or(false);
        for (name, a) in instances() {
            if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
                continue;
            }
            for &merged in &modes {
                let cp = problem(&a, merged);
                let p = of_class_problem(&cp);
                let sat = if sat_on {
                    let t = std::time::Instant::now();
                    let v = class_bound::class_bound(&cp, 40).map(|x| x.0);
                    format!("{v:?} ({:.3}s)", t.elapsed().as_secs_f64())
                } else {
                    "-".to_string()
                };
                let cap: u64 = std::env::var("GEO_MAX_VISITS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                // (support, contributor interference, torch support interference)
                // (support, contributor interference, torch support interference, xor tight)
                let configs: Vec<(bool, bool, bool, bool)> = match std::env::var("GEO_CONFIGS").ok().as_deref() {
                    Some("i") => vec![(true, true, true, false)],
                    Some("t") => vec![(true, true, true, true)],
                    Some("t4") => vec![(true, true, true, true)],
                    Some("t5r") => vec![(true, true, true, true)],
                    Some("parts") => vec![(true, true, false, false), (true, false, true, false), (true, true, true, false)],
                    _ => vec![(false, false, false, false), (true, false, false, false), (true, true, true, false)],
                };
                for (support, interference, torch_support, xor_tight) in configs {
                    let t = std::time::Instant::now();
                    let cfg = std::env::var("GEO_CONFIGS").ok();
                    let xor_tight4 = matches!(cfg.as_deref(), Some("t4") | Some("t5r"));
                    let xor_tight5r = cfg.as_deref() == Some("t5r");
                    let flag = |n: &str| std::env::var(n).map(|v| v == "1").unwrap_or(false);
                    let (xor_slack_b, xor_slack_a) = (flag("GEO_XOR_SLACK_B"), flag("GEO_XOR_SLACK_A"));
                    let r = geo_bound(&p, Options { support, interference, torch_support, xor_tight, xor_tight4, xor_tight5r, xor_slack_b, xor_slack_a, merged_rep_src, max_visits: cap, xor_slack_gen: flag("GEO_XOR_SLACK_GEN"), ..Options::default() }, 41);
                    let secs = t.elapsed().as_secs_f64();
                    println!(
                        "GEOBOUND {name} merged={merged} rep_src={merged_rep_src} support={support} contrib={interference} torch={torch_support} xor_tight={xor_tight} xor_tight4={xor_tight4} xor_tight5r={xor_tight5r} slack_b={xor_slack_b} slack_a={xor_slack_a} slack_gen={} exact={:?} lower={} sat={sat} time={secs:.3}s visits={} [{}]",
                        flag("GEO_XOR_SLACK_GEN"),
                        r.exact,
                        r.lower,
                        r.stats.visits,
                        fmt(&r.witness)
                    );
                }
            }
        }
    }
}
