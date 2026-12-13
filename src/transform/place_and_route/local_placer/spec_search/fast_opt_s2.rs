//! Track S2 search driver (`docs/search_driver.md`): a SAT-free, multi-threaded
//! domain search that emits `s2-search-tree/1` certificates for
//! `lake exe search-check` (Lean `Search.Core.checkS2`, `checkS2_sound`).
//!
//! The driver is not trusted. It
//!
//! * propagates with `exact_core::propagate` (Aeneas-proved equal to the Lean
//!   twin the checker runs), recorded as `fix` nodes;
//! * closes branches with the leaf rules the checker knows: the static
//!   `bound` (root only, it ignores the assignment), the **quota** leaf
//!   (`SearchQuota.lean`: the groups of `block_bound_sound` outside the forced
//!   cells), and the S0/S1 counting leaves (`budget`, `levers`, `noOut`,
//!   `noTorch`, `dead`);
//! * branches on the most constrained cell (fewest kind groups, or a one-step
//!   lookahead that counts the children propagation and the leaves leave open);
//! * shares subtrees as **lemmas**: every refuted assignment whose subtree is
//!   large enough is written once as `(assignment, tree)` and cited by `ref`
//!   wherever the same post-propagation assignment recurs; the checker checks
//!   each lemma once;
//! * runs in parallel: a sequential top phase cuts the tree at a depth into
//!   tasks, rayon solves the tasks, and the results are renumbered into one
//!   certificate (task lemmas first, then the top lemmas, then the root).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use super::s3_sem;
use super::s4_comp::{self, CompLeaf, Geo};
use super::s5_exact::{self, XDrv, XEnd};
use exact_core::{block_bound_supp, covers_at, fix_fuel, min_gates, propagate, wire_forced, ALL};
use rayon::prelude::*;
use serde_json::json;

const AIR: u32 = 1;
const SOLID: u32 = 2;
const DUST: u32 = 1 << 2;
const TORCH: u32 = 0xF8;
const REPEATER: u32 = 0xF00;
const SWITCH: u32 = 0x1F000;
const OUT: u32 = 0xFFC;
const WIRE: u32 = 0xF04;
/// Kind groups a split separates, in split order.
const GROUPS: [u32; 6] = [AIR, SWITCH, TORCH, SOLID, DUST, REPEATER];
/// Fuel of the `bound` and `quota` leaves (`minGatesUpTo`).
const FUEL: u32 = 6;

#[derive(Clone)]
pub(in super::super) struct Instance {
    pub size: (usize, usize, usize),
    pub n: usize,
    pub outs: Vec<u64>,
}

impl Instance {
    fn cells(&self) -> usize {
        self.size.0 * self.size.1 * self.size.2
    }

    fn pos(&self, i: usize) -> (usize, usize, usize) {
        let (_, sy, sz) = self.size;
        (i / (sy * sz), i / sz % sy, i % sz)
    }

    fn non_monotone(&self) -> Option<(usize, u64, u64)> {
        let cases = 1u64 << self.n;
        for (k, &f) in self.outs.iter().enumerate() {
            for x in 0..cases {
                for y in 0..cases {
                    if x & y == x && f >> x & 1 == 1 && f >> y & 1 == 0 {
                        return Some((k, x, y));
                    }
                }
            }
        }
        None
    }
}

/// Which leaves the driver may use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in super::super) enum Leaves {
    /// S1's counting leaves only (`budget`, `levers`, `noOut`, `noTorch`, `dead`).
    Count,
    /// Counting leaves, the quota leaf, and the static bound at the root.
    Full,
    /// Counting leaves and the quota leaf, without the static bound.
    Quota,
    /// `Full` plus the S3 semantic leaf (`sem`, `SearchCheckS3.lean`): a
    /// determined world is simulated and refuted. Splits go down to single kinds.
    Sem,
    /// `Quota` plus the semantic leaf, without the static bound.
    QuotaSem,
    /// S4: `Sem` plus the closed-component leaf (`comp`, `SearchCheckS4.lean`).
    Comp,
    /// `Comp` without the static bound.
    QuotaComp,
    /// S5: `Comp` plus the `DustExact` leaves (`xdrv`, `xcomp`, `xsem`,
    /// `SearchCheckS5.lean`). Refutes exact layouts only (`NoExactLayoutWithin`).
    Exact,
    /// `Exact` without the static bound.
    QuotaExact,
}

impl Leaves {
    fn sem(self) -> bool {
        matches!(self, Leaves::Sem | Leaves::QuotaSem | Leaves::Comp | Leaves::QuotaComp | Leaves::Exact | Leaves::QuotaExact)
    }
    fn comp(self) -> bool {
        matches!(self, Leaves::Comp | Leaves::QuotaComp | Leaves::Exact | Leaves::QuotaExact)
    }
    fn exact(self) -> bool {
        matches!(self, Leaves::Exact | Leaves::QuotaExact)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in super::super) enum Order {
    /// The first cell with more than one group (S0/S1).
    First,
    /// Fewest groups first.
    MinDom,
    /// One-step lookahead: fewest children left open, then fewest groups.
    Lookahead,
    /// S4: lookahead restricted to the frontier of the decided non-air cells
    /// (so components close early); with no frontier, place the next lever at
    /// the first cell that allows one.
    Grow,
}

#[derive(Clone, Copy, Debug)]
pub(in super::super) struct Config {
    pub leaves: Leaves,
    pub order: Order,
    /// Subtrees with at least this many nodes become lemmas (`usize::MAX`: none).
    pub lemma_min: usize,
    /// Cut depth of the sequential top phase (0: no parallel phase).
    pub task_depth: usize,
    /// Give up past this many nodes in total.
    pub cap: usize,
    /// S3: close branches whose box mirror lies inside an ancestor's refuted
    /// sibling (`mref`); needs `lemma_min` small enough that siblings become lemmas.
    pub mirror: bool,
}

/// The state hints of a semantic or exact leaf.
#[derive(Clone, Debug)]
pub(super) enum Hint {
    /// `sem`/`comp`: one state per lever vector.
    States(Vec<s3_sem::HintBin>),
    /// `xsem`/`xcomp`: a lever vector and its settled, non-exact state.
    Exact(usize, s3_sem::HintBin),
}

impl Hint {
    fn json(&self) -> String {
        match self {
            Hint::States(hs) => {
                format!("[{}]", hs.iter().map(s3_sem::hint_json).collect::<Vec<_>>().join(","))
            }
            Hint::Exact(j, h) => format!("[{j},{}]", s3_sem::hint_json(h)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Node {
    Bound,
    Budget,
    Levers,
    NoOut,
    NoTorch(usize, u64, u64),
    Dead,
    Quota,
    /// S3: the determined world computes the wrong function (`semOk`); the
    /// index of its state hints (a JSON fragment) in the worker's hint table.
    Sem(u32),
    Fix(u32),
    Split { cell: usize, mask: u32, yes: u32, no: u32 },
    Ref(u32),
    /// S3: the box mirror of the assignment lies inside lemma `i` (`mref`).
    MRef(u32),
    /// S4: the closed component `km` (cell bit mask) closes the assignment;
    /// the index of its state hints (`u32::MAX`: a cut, no hints).
    Comp(u64, u32),
    /// S4: too few levers within reach of an output (`reachOk`).
    Reach,
    /// S5: a determined world with a settled, non-exact state (hint index).
    XSem(u32),
    /// S5: a closed component whose restricted world has a settled, non-exact
    /// state (cells, hint index).
    XComp(u64, u32),
    /// S5: the drive leaf (index into the worker's drive table).
    XDrv(u32),
    /// Top phase only: the root of task `t`.
    Task(u32),
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct Stats {
    pub split: usize,
    pub fix: usize,
    pub refs: usize,
    pub mrefs: usize,
    pub dead: usize,
    pub budget: usize,
    pub quota: usize,
    pub sem: usize,
    pub comp_cut: usize,
    pub comp_sim: usize,
    pub reach: usize,
    pub xsem: usize,
    pub xcomp: usize,
    pub xdrv: usize,
    pub levers: usize,
    pub no_out: usize,
    pub no_torch: usize,
    pub bound: usize,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.split += o.split;
        self.fix += o.fix;
        self.refs += o.refs;
        self.mrefs += o.mrefs;
        self.dead += o.dead;
        self.budget += o.budget;
        self.quota += o.quota;
        self.sem += o.sem;
        self.comp_cut += o.comp_cut;
        self.comp_sim += o.comp_sim;
        self.reach += o.reach;
        self.xsem += o.xsem;
        self.xcomp += o.xcomp;
        self.xdrv += o.xdrv;
        self.levers += o.levers;
        self.no_out += o.no_out;
        self.no_torch += o.no_torch;
        self.bound += o.bound;
    }
}

/// Semantic-leaf profile (process-wide, for `S3_PROGRESS`).
static SEM_CALLS: AtomicUsize = AtomicUsize::new(0);
static SEM_OPEN: AtomicUsize = AtomicUsize::new(0);
static SEM_NS: AtomicUsize = AtomicUsize::new(0);
/// Statistics of emitters dropped without a certificate (diagnostics after `Cap`).
static DROPPED: std::sync::Mutex<Stats> =
    std::sync::Mutex::new(Stats {
        split: 0,
        fix: 0,
        refs: 0,
        mrefs: 0,
        dead: 0,
        budget: 0,
        quota: 0,
        sem: 0,
        comp_cut: 0,
        comp_sim: 0,
        reach: 0,
        xsem: 0,
        xcomp: 0,
        xdrv: 0,
        levers: 0,
        no_out: 0,
        no_torch: 0,
        bound: 0,
    });

impl Drop for Emitter<'_, '_> {
    fn drop(&mut self) {
        if self.sh.abort.load(Ordering::Relaxed) {
            DROPPED.lock().unwrap().add(&self.stats);
        }
    }
}

/// Read-only data shared by every worker.
struct Shared<'a> {
    inst: &'a Instance,
    cfg: Config,
    budget: usize,
    witness: Option<(usize, u64, u64)>,
    /// `(N, wireQuota)` of the quota leaf, when it applies (`n ≥ 1`).
    quota: Option<(usize, usize)>,
    total: AtomicUsize,
    abort: AtomicBool,
    /// A branch reached a complete assignment no leaf closes.
    open: AtomicBool,
    geo: Geo,
    /// S4: use the reach leaf (`S4_REACH`, default on).
    reach: bool,
    /// S5: every input bit is relevant (the drive leaf's lever end).
    all_rel: bool,
    /// S6: the lookahead also tries the semantic leaves (`S6_LOOK_SEM=1`).
    look_sem: bool,
}

impl Shared<'_> {
    /// The leaf that closes the propagated assignment `m`, if any.
    fn leaf(&self, m: &[u32]) -> Option<Node> {
        self.leaf_with(m, true)
    }

    /// `leaf`, optionally without the (expensive) semantic leaf.
    fn leaf_with(&self, m: &[u32], sem: bool) -> Option<Node> {
        let forced = m.iter().filter(|&&x| x & AIR == 0).count();
        if forced > self.budget {
            return Some(Node::Budget);
        }
        if let Some((nn, wq)) = self.quota {
            let ov = |k: u32| m.iter().filter(|&&x| x & AIR == 0 && x & k != 0).count();
            let (o_l, o_t, o_s, o_w) = (ov(SWITCH), ov(TORCH), ov(SOLID), ov(WIRE));
            let val = |ql: usize, qt: usize, qs: usize, qw: usize| {
                forced + ql.saturating_sub(o_l) + qt.saturating_sub(o_t) + qs.saturating_sub(o_s)
                    + qw.saturating_sub(o_w)
            };
            let n = self.inst.n;
            if self.budget < val(n, nn, nn.max(1), wq) && self.budget < val(n, nn + 1, nn + 1, 0) {
                return Some(Node::Quota);
            }
        }
        if m.iter().filter(|&&x| x & SWITCH != 0).count() < self.inst.n {
            return Some(Node::Levers);
        }
        if !self.inst.outs.is_empty() && m.iter().all(|&x| x & OUT == 0) {
            return Some(Node::NoOut);
        }
        if let Some((k, x, y)) = self.witness {
            if m.iter().all(|&x| x & TORCH == 0) {
                return Some(Node::NoTorch(k, x, y));
            }
        }
        if self.cfg.leaves.exact() && s5_exact::xdrv(&self.geo, m, self.all_rel).is_some() {
            return Some(Node::XDrv(0));
        }
        if self.cfg.leaves.comp() {
            if self.reach && s4_comp::reach_leaf(&self.geo, self.inst.n, &self.inst.outs, m, self.budget) {
                return Some(Node::Reach);
            }
            if let Some((km, c)) = s4_comp::comp_leaf(&self.geo, self.inst.n, &self.inst.outs, m, sem) {
                return Some(match c {
                    CompLeaf::Cut => Node::Comp(km, u32::MAX),
                    CompLeaf::Sim(_) => Node::Comp(km, 0),
                });
            }
            if sem && self.cfg.leaves.exact() {
                if let Some(km) = s4_comp::xcomp_leaf(&self.geo, m) {
                    return Some(Node::XComp(km, 0));
                }
            }
        }
        if sem && self.cfg.leaves.sem() {
            if let Some(kinds) = s3_sem::det_world(m, self.budget) {
                let w = s3_sem::World { size: self.inst.size, kinds: &kinds };
                let t0 = Instant::now();
                let r = w.refuted(self.inst.n, &self.inst.outs);
                SEM_CALLS.fetch_add(1, Ordering::Relaxed);
                SEM_NS.fetch_add(t0.elapsed().as_nanos() as usize, Ordering::Relaxed);
                if r {
                    return Some(Node::Sem(0));
                }
                if self.cfg.leaves.exact() && w.exact_refuted() {
                    return Some(Node::XSem(0));
                }
                SEM_OPEN.fetch_add(1, Ordering::Relaxed);
            }
        }
        None
    }

    /// Propagate in place; `true` when dead.
    fn prop(&self, m: &mut Vec<u32>) -> bool {
        let (sx, sy, sz) = self.inst.size;
        let fuel = fix_fuel(m.len());
        propagate(sx, sy, sz, m, fuel)
    }

    /// Whether `m` (unpropagated) closes at once: dead or a counting leaf after
    /// propagation (the lookahead does not run the semantic leaf).
    fn closes(&self, mut m: Vec<u32>) -> bool {
        self.prop(&mut m) || self.leaf_with(&m, self.look_sem).is_some()
    }

    /// The groups a split of mask `m` separates. With the semantic leaf, a mask
    /// inside one group is split into its single kinds.
    fn groups(&self, m: u32) -> Vec<u32> {
        let gs: Vec<u32> = GROUPS.into_iter().filter(move |g| m & g != 0).collect();
        if gs.len() > 1 || !self.cfg.leaves.sem() {
            return gs;
        }
        (0..17).map(|k| 1u32 << k).filter(|b| m & b != 0).collect()
    }

    /// The cell to branch on, and its groups (closing groups first).
    fn pick(&self, m: &[u32]) -> Option<(usize, Vec<u32>)> {
        let cands = (0..m.len()).filter(|&i| self.groups(m[i]).len() > 1);
        match self.cfg.order {
            Order::First => {
                let i = cands.into_iter().next()?;
                Some((i, self.groups(m[i])))
            }
            Order::MinDom => {
                let i = cands.min_by_key(|&i| (self.groups(m[i]).len(), i))?;
                Some((i, self.groups(m[i])))
            }
            Order::Grow => {
                let multi = |x: u32| self.groups(x).len() > 1;
                let fr = s4_comp::frontier(&self.geo, m, &multi);
                if fr.is_empty() {
                    // Next lever: the first cell that still allows a switch.
                    if let Some(i) = (0..m.len()).find(|&i| m[i] & SWITCH != 0 && m[i] & !SWITCH != 0) {
                        return Some((i, vec![SWITCH, ALL ^ SWITCH]));
                    }
                    return self.look(m, (0..m.len()).filter(|&i| self.groups(m[i]).len() > 1));
                }
                self.look(m, fr.into_iter())
            }
            Order::Lookahead => self.look(m, cands),
        }
    }

    /// One-step lookahead over `cands`: fewest children left open, then fewest groups.
    fn look(&self, m: &[u32], cands: impl Iterator<Item = usize>) -> Option<(usize, Vec<u32>)> {
        {
            {
                let mut best: Option<(usize, usize, usize, Vec<u32>)> = None;
                for i in cands {
                    let gs: Vec<u32> = self.groups(m[i]);
                    let mut open = Vec::new();
                    let mut shut = Vec::new();
                    for &g in &gs {
                        let mut c = m.to_vec();
                        c[i] &= g;
                        if self.closes(c) {
                            shut.push(g);
                        } else {
                            open.push(g);
                        }
                    }
                    let key = (open.len(), gs.len());
                    if best.as_ref().is_none_or(|b| key < (b.1, b.2)) {
                        shut.extend(open.iter());
                        best = Some((i, key.0, key.1, shut));
                    }
                    if key.0 == 0 {
                        break;
                    }
                }
                best.map(|(i, _, _, gs)| (i, gs))
            }
        }
    }
}

/// One worker's output: nodes, lemmas `(assignment, root)` and, in the top
/// phase, the task assignments.
struct Emitter<'a, 'b> {
    sh: &'b Shared<'a>,
    nodes: Vec<Node>,
    lemmas: Vec<(Vec<u32>, u32)>,
    /// State hints of the semantic and exact leaves.
    hints: Vec<Hint>,
    /// S5 drive leaves.
    drives: Vec<XDrv>,
    memo: HashMap<Vec<u32>, u32>,
    stats: Stats,
    depth: usize,
    max_depth: usize,
    /// `Some` in the top phase: cut at `task_depth`.
    tasks: Option<Vec<Vec<u32>>>,
    /// Lemmas of refuted `yes` siblings along the current path (`mref` targets).
    anc: Vec<u32>,
}

impl<'a, 'b> Emitter<'a, 'b> {
    fn new(sh: &'b Shared<'a>, top: bool) -> Self {
        Emitter {
            sh,
            nodes: Vec::new(),
            lemmas: Vec::new(),
            hints: Vec::new(),
            drives: Vec::new(),
            memo: HashMap::new(),
            stats: Stats::default(),
            depth: 0,
            max_depth: 0,
            tasks: top.then(Vec::new),
            anc: Vec::new(),
        }
    }

    fn push(&mut self, n: Node) -> u32 {
        match n {
            Node::Budget => self.stats.budget += 1,
            Node::Quota => self.stats.quota += 1,
            Node::Sem(_) => self.stats.sem += 1,
            Node::Reach => self.stats.reach += 1,
            Node::XSem(_) => self.stats.xsem += 1,
            Node::XComp(..) => self.stats.xcomp += 1,
            Node::XDrv(_) => self.stats.xdrv += 1,
            Node::Comp(_, h) => {
                if h == u32::MAX {
                    self.stats.comp_cut += 1
                } else {
                    self.stats.comp_sim += 1
                }
            }
            Node::Levers => self.stats.levers += 1,
            Node::NoOut => self.stats.no_out += 1,
            Node::NoTorch(..) => self.stats.no_torch += 1,
            Node::Dead => self.stats.dead += 1,
            Node::Bound => self.stats.bound += 1,
            Node::Fix(_) => self.stats.fix += 1,
            Node::Split { .. } => self.stats.split += 1,
            Node::Ref(_) => self.stats.refs += 1,
            Node::MRef(_) => self.stats.mrefs += 1,
            Node::Task(_) => {}
        }
        self.nodes.push(n);
        let t = self.sh.total.fetch_add(1, Ordering::Relaxed);
        if t % 100_000 == 0 && t > 0 && std::env::var_os("S3_PROGRESS").is_some() {
            eprintln!(
                "progress: {t} nodes at {:?}, sem calls {} ({} open, {:.1} s)",
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() % 100000,
                SEM_CALLS.load(Ordering::Relaxed),
                SEM_OPEN.load(Ordering::Relaxed),
                SEM_NS.load(Ordering::Relaxed) as f64 * 1e-9
            );
        }
        if t > self.sh.cfg.cap {
            self.sh.abort.store(true, Ordering::Relaxed);
        }
        (self.nodes.len() - 1) as u32
    }

    /// A tree refuting every extension of `masks`.
    fn solve(&mut self, mut masks: Vec<u32>) -> Option<u32> {
        if self.sh.abort.load(Ordering::Relaxed) {
            return None;
        }
        let before = masks.clone();
        if self.sh.prop(&mut masks) {
            return Some(self.push(Node::Dead));
        }
        self.depth += 1;
        self.max_depth = self.max_depth.max(self.depth);
        let inner = self.inner(masks.clone());
        self.depth -= 1;
        let inner = inner?;
        Some(if masks != before { self.push(Node::Fix(inner)) } else { inner })
    }

    fn inner(&mut self, masks: Vec<u32>) -> Option<u32> {
        if let Some(&l) = self.memo.get(&masks) {
            return Some(self.push(Node::Ref(l)));
        }
        if self.sh.cfg.mirror && self.tasks.is_none() {
            let mir = mirror_masks(self.sh.inst.size, &masks);
            if let Some(&l) = self.memo.get(&mir) {
                return Some(self.push(Node::MRef(l)));
            }
            for &l in self.anc.iter().rev() {
                let c = &self.lemmas[l as usize].0;
                if mir.iter().zip(c).all(|(&a, &b)| a & !b == 0) {
                    return Some(self.push(Node::MRef(l)));
                }
            }
        }
        if let Some(leaf) = self.sh.leaf(&masks) {
            if let Node::Sem(_) = leaf {
                let kinds = s3_sem::det_world(&masks, self.sh.budget).unwrap();
                let w = s3_sem::World { size: self.sh.inst.size, kinds: &kinds };
                let h = w.hints_bin(self.sh.inst.n, &self.sh.inst.outs).unwrap();
                self.hints.push(Hint::States(h));
                return Some(self.push(Node::Sem((self.hints.len() - 1) as u32)));
            }
            if let Node::XDrv(_) = leaf {
                let x = s5_exact::xdrv(&self.sh.geo, &masks, self.sh.all_rel).unwrap();
                self.drives.push(x);
                return Some(self.push(Node::XDrv((self.drives.len() - 1) as u32)));
            }
            if let Node::XSem(_) = leaf {
                let kinds = s3_sem::det_world(&masks, self.sh.budget).unwrap();
                let w = s3_sem::World { size: self.sh.inst.size, kinds: &kinds };
                let (j, h) = w.exact_hint_bin().unwrap();
                self.hints.push(Hint::Exact(j, h));
                return Some(self.push(Node::XSem((self.hints.len() - 1) as u32)));
            }
            if let Node::XComp(km, _) = leaf {
                let kinds = s4_comp::restricted(&masks, km);
                let w = s3_sem::World { size: self.sh.inst.size, kinds: &kinds };
                let (j, h) = w.exact_hint_bin().unwrap();
                self.hints.push(Hint::Exact(j, h));
                return Some(self.push(Node::XComp(km, (self.hints.len() - 1) as u32)));
            }
            if let Node::Comp(km, h) = leaf {
                if h != u32::MAX {
                    let kinds = s4_comp::restricted(&masks, km);
                    let w = s3_sem::World { size: self.sh.inst.size, kinds: &kinds };
                    let h = w.hints_bin(self.sh.inst.n, &self.sh.inst.outs).unwrap();
                    self.hints.push(Hint::States(h));
                    return Some(self.push(Node::Comp(km, (self.hints.len() - 1) as u32)));
                }
            }
            return Some(self.push(leaf));
        }
        if let Some(tasks) = &mut self.tasks {
            if self.depth > self.sh.cfg.task_depth {
                let t = tasks.len() as u32;
                tasks.push(masks);
                return Some(self.push(Node::Task(t)));
            }
        }
        let start = self.nodes.len();
        let Some((i, groups)) = self.sh.pick(&masks) else {
            if std::env::var_os("S3_PROGRESS").is_some() {
                eprintln!("open assignment: {masks:?}");
                if let Some(k) = s3_sem::det_world(&masks, self.sh.budget) {
                    eprintln!("{}", s3_sem::World { size: self.sh.inst.size, kinds: &k }.debug(self.sh.inst.n));
                }
            }
            self.sh.open.store(true, Ordering::Relaxed);
            self.sh.abort.store(true, Ordering::Relaxed);
            return None;
        };
        let root = self.chain(&masks, i, &groups)?;
        if self.nodes.len() - start >= self.sh.cfg.lemma_min && self.tasks.is_none() {
            let id = self.lemmas.len() as u32;
            self.lemmas.push((masks.clone(), root));
            self.memo.insert(masks, id);
            return Some(self.push(Node::Ref(id)));
        }
        Some(root)
    }

    /// The lemma a subtree root cites, through `fix` nodes (when mirroring).
    fn lemma_of(&self, mut k: u32) -> Option<u32> {
        if !self.sh.cfg.mirror {
            return None;
        }
        loop {
            match self.nodes[k as usize] {
                Node::Fix(t) => k = t,
                Node::Ref(l) => return Some(l),
                _ => return None,
            }
        }
    }

    fn chain(&mut self, masks: &[u32], i: usize, groups: &[u32]) -> Option<u32> {
        if groups.len() == 1 {
            return self.solve(masks.to_vec());
        }
        let mut yes = masks.to_vec();
        yes[i] &= groups[0];
        let yes = self.solve(yes)?;
        let mut no = masks.to_vec();
        no[i] &= ALL ^ groups[0];
        let lem = self.lemma_of(yes);
        if let Some(l) = lem {
            self.anc.push(l);
        }
        let no = self.chain(&no, i, &groups[1..]);
        if lem.is_some() {
            self.anc.pop();
        }
        let no = no?;
        Some(self.push(Node::Split { cell: i, mask: groups[0], yes, no }))
    }
}

pub(in super::super) struct Cert {
    pub(super) nodes: Vec<Node>,
    pub(super) lemmas: Vec<(Vec<u32>, u32)>,
    pub(super) hints: Vec<Hint>,
    pub(super) drives: Vec<XDrv>,
    pub(super) exact: bool,
    pub(super) root: u32,
    pub(super) stats: Stats,
    pub depth: usize,
    pub tasks: usize,
}

impl Cert {
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }
    pub fn lemmas(&self) -> usize {
        self.lemmas.len()
    }
}

/// Why the search gave up.
#[derive(Debug, PartialEq, Eq)]
pub(in super::super) enum Fail {
    /// More than `cap` nodes.
    Cap,
    /// A complete assignment that no leaf closes: no certificate exists with these leaves.
    Open,
}

/// Search for a certificate that `inst` has no layout within `budget`.
pub(in super::super) fn search(inst: &Instance, budget: usize, cfg: Config) -> Result<Cert, Fail> {
    let mut open = false;
    let r = search_inner(inst, budget, cfg, &mut open);
    r.ok_or(if open { Fail::Open } else { Fail::Cap })
}

fn search_inner(inst: &Instance, budget: usize, cfg: Config, open: &mut bool) -> Option<Cert> {
    let fs: Vec<u32> = inst.outs.iter().map(|&f| f as u32).collect();
    let n = inst.n as u32;
    let full = matches!(cfg.leaves, Leaves::Full | Leaves::Sem | Leaves::Comp) && inst.n >= 1;
    let quota = (cfg.leaves != Leaves::Count && inst.n >= 1).then(|| {
        let nn = min_gates(n, &fs, FUEL);
        let wq = usize::from(covers_at(n, &fs, nn) && wire_forced(n, &fs, nn));
        (nn as usize, wq)
    });
    let sh = Shared {
        inst,
        cfg,
        budget,
        witness: inst.non_monotone(),
        quota,
        total: AtomicUsize::new(0),
        abort: AtomicBool::new(false),
        open: AtomicBool::new(false),
        geo: Geo::new(inst.size),
        reach: env_usize("S4_REACH", 1) == 1,
        all_rel: s5_exact::all_rel(inst.n, &inst.outs),
        look_sem: env_usize("S6_LOOK_SEM", 0) == 1,
    };
    if full && block_bound_supp(n, &fs, FUEL) as usize > budget {
        return Some(Cert {
            nodes: vec![Node::Bound],
            lemmas: Vec::new(),
            hints: Vec::new(),
            drives: Vec::new(),
            exact: cfg.leaves.exact(),
            root: 0,
            stats: Stats { bound: 1, ..Stats::default() },
            depth: 1,
            tasks: 0,
        });
    }
    let base = vec![ALL; inst.cells()];
    if cfg.task_depth == 0 {
        let mut e = Emitter::new(&sh, false);
        let Some(root) = e.solve(base) else { *open = sh.open.load(Ordering::Relaxed); return None; };
        return Some(Cert {
            nodes: std::mem::take(&mut e.nodes),
            lemmas: std::mem::take(&mut e.lemmas),
            hints: std::mem::take(&mut e.hints),
            drives: std::mem::take(&mut e.drives),
            exact: cfg.leaves.exact(),
            root,
            stats: e.stats,
            depth: e.max_depth,
            tasks: 0,
        });
    }
    let mut top = Emitter::new(&sh, true);
    let Some(top_root) = top.solve(base) else { *open = sh.open.load(Ordering::Relaxed); return None; };
    let tasks = top.tasks.take().unwrap();
    let solved: Vec<Option<(Emitter, u32)>> = tasks
        .into_par_iter()
        .map(|m| {
            let mut e = Emitter::new(&sh, false);
            e.depth = cfg.task_depth;
            let r = e.solve(m)?;
            Some((e, r))
        })
        .collect();
    let Some(solved) = solved.into_iter().collect::<Option<Vec<(Emitter, u32)>>>() else { *open = sh.open.load(Ordering::Relaxed); return None; };
    // Merge: task nodes and lemmas, renumbered, then the top phase.
    let mut nodes = Vec::new();
    let mut lemmas = Vec::new();
    let mut hints: Vec<Hint> = Vec::new();
    let mut drives: Vec<XDrv> = Vec::new();
    let mut roots = Vec::new();
    let mut stats = Stats::default();
    let mut depth = top.max_depth;
    let mut solved = solved;
    for (e, r) in solved.iter_mut() {
        let r = &*r;
        let (no, lo, ho, dro) = (nodes.len() as u32, lemmas.len() as u32, hints.len() as u32, drives.len() as u32);
        nodes.extend(std::mem::take(&mut e.nodes).into_iter().map(|n| shift(n, no, lo, ho, dro)));
        hints.append(&mut e.hints);
        drives.append(&mut e.drives);
        lemmas.extend(std::mem::take(&mut e.lemmas).into_iter().map(|(m, r)| (m, r + no)));
        roots.push(r + no);
        stats.add(&e.stats);
        depth = depth.max(e.max_depth);
    }
    // Top nodes: a task placeholder becomes an alias of the task's root.
    let lo = lemmas.len() as u32;
    let ho = hints.len() as u32;
    hints.extend(top.hints.iter().cloned());
    let dro = drives.len() as u32;
    drives.extend(top.drives.iter().cloned());
    let mut map: Vec<u32> = Vec::with_capacity(top.nodes.len());
    for &n in &top.nodes {
        let new = match n {
            Node::Task(t) => {
                map.push(roots[t as usize]);
                continue;
            }
            Node::Fix(t) => Node::Fix(map[t as usize]),
            Node::Split { cell, mask, yes, no } => {
                Node::Split { cell, mask, yes: map[yes as usize], no: map[no as usize] }
            }
            Node::Ref(i) => Node::Ref(i + lo),
            Node::MRef(i) => Node::MRef(i + lo),
            Node::Sem(h) => Node::Sem(h + ho),
            Node::Comp(km, h) if h != u32::MAX => Node::Comp(km, h + ho),
            Node::XSem(h) => Node::XSem(h + ho),
            Node::XComp(km, h) => Node::XComp(km, h + ho),
            Node::XDrv(i) => Node::XDrv(i + dro),
            other => other,
        };
        nodes.push(new);
        map.push((nodes.len() - 1) as u32);
    }
    stats.add(&top.stats);
    let root = map[top_root as usize];
    Some(Cert { nodes, lemmas, hints, drives, exact: cfg.leaves.exact(), root, stats, depth, tasks: roots.len() })
}

/// The box mirror of a cell-mask list (Lean `mirrorList`): cell `(x, y, z)`
/// takes the mask of `(sx - 1 - x, y, z)` with east and west swapped in every
/// torch (bits 4, 5), repeater (8, 9) and switch (13, 14).
fn mirror_masks(size: (usize, usize, usize), m: &[u32]) -> Vec<u32> {
    let (sx, sy, sz) = size;
    let swap = |v: u32, a: u32, b: u32| {
        let (x, y) = (v >> a & 1, v >> b & 1);
        v & !(1 << a | 1 << b) | x << b | y << a
    };
    (0..m.len())
        .map(|i| {
            let (x, y, z) = (i / (sy * sz), i / sz % sy, i % sz);
            let v = m[((sx - 1 - x) * sy + y) * sz + z];
            swap(swap(swap(v, 4, 5), 8, 9), 13, 14)
        })
        .collect()
}

/// Renumber a task node: children by `no`, lemma refs by `lo`.
fn shift(n: Node, no: u32, lo: u32, ho: u32, dro: u32) -> Node {
    match n {
        Node::Fix(t) => Node::Fix(t + no),
        Node::Split { cell, mask, yes, no: nn } => Node::Split { cell, mask, yes: yes + no, no: nn + no },
        Node::Ref(i) => Node::Ref(i + lo),
        Node::MRef(i) => Node::MRef(i + lo),
        Node::Sem(h) => Node::Sem(h + ho),
        Node::Comp(km, h) if h != u32::MAX => Node::Comp(km, h + ho),
        Node::XSem(h) => Node::XSem(h + ho),
        Node::XComp(km, h) => Node::XComp(km, h + ho),
        Node::XDrv(i) => Node::XDrv(i + dro),
        other => other,
    }
}

/// Write the certificate as `s2-search-tree/1`.
pub(in super::super) fn write(inst: &Instance, budget: usize, cert: &Cert, path: &Path) {
    let mut s = String::with_capacity(cert.nodes.len() * 48);
    let (sx, sy, sz) = inst.size;
    let outs: Vec<String> = inst.outs.iter().map(|o| o.to_string()).collect();
    write!(
        s,
        "{{\"format\":\"{}\",\"box\":[{sx},{sy},{sz}],\"inputs\":{},\"outputs\":[{}],\"budget\":{budget},\"nodes\":[",
        if cert.exact {
            "s5-search-tree/1"
        } else if cert.stats.comp_cut + cert.stats.comp_sim + cert.stats.reach > 0 {
            "s4-search-tree/1"
        } else if cert.stats.sem + cert.stats.mrefs > 0 {
            "s3-search-tree/1"
        } else {
            "s2-search-tree/1"
        },
        inst.n,
        outs.join(",")
    )
    .unwrap();
    for (k, n) in cert.nodes.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        match *n {
            Node::Bound => write!(s, "{{\"leaf\":\"bound\",\"fuel\":{FUEL}}}"),
            Node::Quota => write!(s, "{{\"leaf\":\"quota\",\"fuel\":{FUEL}}}"),
            Node::Sem(h) => write!(s, "{{\"leaf\":\"sem\",\"states\":{}}}", cert.hints[h as usize].json()),
            Node::Comp(km, h) => {
                let st = if h == u32::MAX { "[]".to_string() } else { cert.hints[h as usize].json() };
                write!(s, "{{\"leaf\":\"comp\",\"cells\":{km},\"states\":{st}}}")
            }
            Node::XSem(h) => write!(s, "{{\"leaf\":\"xsem\",\"state\":{}}}", cert.hints[h as usize].json()),
            Node::XComp(km, h) => write!(s, "{{\"leaf\":\"xcomp\",\"cells\":{km},\"state\":{}}}", cert.hints[h as usize].json()),
            Node::XDrv(i) => {
                let x = &cert.drives[i as usize];
                let p = |c: usize| { let (a, b, c) = inst.pos(c); format!("[{a},{b},{c}]") };
                let walks: Vec<String> = x
                    .walks
                    .iter()
                    .map(|w| format!("[{}]", w.iter().map(|&c| p(c)).collect::<Vec<_>>().join(",")))
                    .collect();
                let (tag, at) = match x.end {
                    XEnd::Lever(e) => ("lever", e),
                    XEnd::TorchTop(e) => ("top", e),
                    XEnd::TorchLev(e) => ("lev", e),
                };
                write!(s, "{{\"leaf\":\"xdrv\",\"lever\":{},\"walks\":[{}],\"end\":\"{tag}\",\"at\":{}}}", p(x.lever), walks.join(","), p(at))
            }
            Node::Budget => write!(s, "{{\"leaf\":\"budget\"}}"),
            Node::Reach => write!(s, "{{\"leaf\":\"reach\"}}"),
            Node::Levers => write!(s, "{{\"leaf\":\"levers\"}}"),
            Node::NoOut => write!(s, "{{\"leaf\":\"noOut\"}}"),
            Node::Dead => write!(s, "{{\"leaf\":\"dead\"}}"),
            Node::NoTorch(k, x, y) => write!(s, "{{\"leaf\":\"noTorch\",\"out\":{k},\"x\":{x},\"y\":{y}}}"),
            Node::Fix(t) => write!(s, "{{\"fix\":{t}}}"),
            Node::Ref(i) => write!(s, "{{\"ref\":{i}}}"),
            Node::MRef(i) => write!(s, "{{\"mref\":{i}}}"),
            Node::Split { cell, mask, yes, no } => {
                let (x, y, z) = inst.pos(cell);
                write!(s, "{{\"split\":[{x},{y},{z}],\"mask\":{mask},\"yes\":{},\"no\":{}}}", yes, no)
            }
            Node::Task(_) => unreachable!("task placeholders are merged away"),
        }
        .unwrap();
    }
    s.push_str("],\"lemmas\":[");
    for (k, (m, r)) in cert.lemmas.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        let dom: Vec<String> = m.iter().map(|x| x.to_string()).collect();
        write!(s, "{{\"dom\":[{}],\"root\":{}}}", dom.join(","), r).unwrap();
    }
    write!(s, "],\"root\":{}}}", cert.root).unwrap();
    std::fs::write(path, s).unwrap();
}

fn out_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/search-trees")
}

fn checker() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("formal/.lake/build/bin/search-check")
}

/// Run the Lean checker on `path`: (verified, wall seconds, its report line).
fn check(path: &Path) -> Option<(bool, f64, String)> {
    let bin = checker();
    if !bin.exists() || std::env::var_os("S3_NOCHECK").is_some() {
        return None;
    }
    let t0 = Instant::now();
    let out = std::process::Command::new(bin).arg(path).output().ok()?;
    let secs = t0.elapsed().as_secs_f64();
    let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Some((line.starts_with("VERIFIED"), secs, line))
}

fn a_tier() -> Vec<(&'static str, Instance, usize)> {
    vec![
        ("inverter-1x3x2", Instance { size: (1, 3, 2), n: 1, outs: vec![0b01] }, 2),
        ("nor2-1x4x2", Instance { size: (1, 4, 2), n: 2, outs: vec![0b0001] }, 3),
        ("nor2-2x5x3", Instance { size: (2, 5, 3), n: 2, outs: vec![0b0001] }, 3),
        ("or2-2x4x3", Instance { size: (2, 4, 3), n: 2, outs: vec![0b1110] }, 3),
        ("and2-2x4x3", Instance { size: (2, 4, 3), n: 2, outs: vec![0b1000] }, 8),
        ("nand2-2x4x3", Instance { size: (2, 4, 3), n: 2, outs: vec![0b0111] }, 7),
    ]
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn run_case(name: &str, tag: &str, inst: &Instance, budget: usize, cfg: Config) -> serde_json::Value {
    let t0 = Instant::now();
    let cert = search(inst, budget, cfg);
    let search_s = t0.elapsed().as_secs_f64();
    let cert = match cert {
        Ok(c) => c,
        Err(why) => {
            let st = std::mem::take(&mut *DROPPED.lock().unwrap());
            return json!({"case": name, "mode": tag, "budget": budget, "cert": null,
                          "fail": format!("{why:?}"), "search_s": search_s, "cap": cfg.cap,
                          "partial_stats": format!("{st:?}")});
        }
    };
    let dir = out_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("s2-{name}-{tag}-b{budget}.json"));
    let t1 = Instant::now();
    write(inst, budget, &cert, &path);
    let write_s = t1.elapsed().as_secs_f64();
    let checked = check(&path);
    json!({
        "case": name, "mode": tag, "budget": budget, "nodes": cert.nodes(), "lemmas": cert.lemmas(),
        "tasks": cert.tasks, "depth": cert.depth, "search_s": search_s, "write_s": write_s,
        "verified": checked.as_ref().map(|c| c.0), "check_wall_s": checked.as_ref().map(|c| c.1),
        "checker": checked.map(|c| c.2), "stats": format!("{:?}", cert.stats),
    })
}

/// A tier at budget opt − 1 with every leaf (`Full`): the root `bound` leaf.
/// Then the counting-leaf search (`Count`, the S1 leaf set) under the driver's
/// orders, lemmas and threads. `S2_SKIP_CHECK` is not needed: without the
/// `search-check` binary the checker columns are null.
#[test]
fn fast_opt_s2_a_tier() {
    let cap = env_usize("S2_CAP", 5_000_000);
    let threads = env_usize("S2_THREADS", 4);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        for (name, inst, budget) in a_tier() {
            let cfg = Config { leaves: Leaves::Full, order: Order::Lookahead, lemma_min: 64, task_depth: 0, cap, mirror: false };
            println!("{}", run_case(name, "full", &inst, budget, cfg));
            let cfg = Config { leaves: Leaves::Quota, order: Order::Lookahead, lemma_min: usize::MAX, task_depth: 6, cap, mirror: false };
            println!("{}", run_case(name, "quota", &inst, budget, cfg));
        }
        let mut count_cases: Vec<_> = a_tier().into_iter().take(3).collect();
        if std::env::var("S2_BIG").is_ok() {
            count_cases.extend(a_tier().into_iter().skip(3));
        }
        for (name, inst, budget) in count_cases {
            for (tag, order, lemma_min, task_depth) in [
                ("count-first", Order::First, usize::MAX, 0),
                ("count-mindom", Order::MinDom, usize::MAX, 0),
                ("count-look", Order::Lookahead, usize::MAX, 0),
                ("count-look-lem", Order::Lookahead, 16, 0),
                ("count-look-lem-par", Order::Lookahead, 16, 6),
            ] {
                let cfg = Config { leaves: Leaves::Count, order, lemma_min, task_depth, cap, mirror: false };
                println!("{}", run_case(name, tag, &inst, budget, cfg));
            }
        }
    });
}

/// XOR2 2x6x4: how far the counting and quota leaves reach (`S2_XOR_BUDGETS`,
/// default `8,9`; the static bound is 9).
#[test]
fn fast_opt_s2_xor() {
    let cap = env_usize("S2_CAP", 5_000_000);
    let threads = env_usize("S2_THREADS", 4);
    let budgets: Vec<usize> = std::env::var("S2_XOR_BUDGETS")
        .unwrap_or_else(|_| "8,9".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let xor = Instance { size: (2, 6, 4), n: 2, outs: vec![0b0110] };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        for b in budgets {
            let cfg = Config { leaves: Leaves::Full, order: Order::Lookahead, lemma_min: usize::MAX, task_depth: 6, cap, mirror: false };
            println!("{}", run_case("xor2-2x6x4", "full-look-par", &xor, b, cfg));
        }
    });
}

/// No certificate at the optimum (the inverter needs 3 blocks), in either leaf set.
#[test]
fn fast_opt_s2_no_cert_at_optimum() {
    let inv = Instance { size: (1, 3, 2), n: 1, outs: vec![0b01] };
    for leaves in [Leaves::Count, Leaves::Full, Leaves::Quota] {
        for order in [Order::First, Order::MinDom, Order::Lookahead] {
            for task_depth in [0, 3] {
                let cfg = Config { leaves, order, lemma_min: 4, task_depth, cap: 10_000_000, mirror: false };
                assert!(search(&inv, 3, cfg).is_err(), "{leaves:?} {order:?} {task_depth}");
            }
        }
    }
}

/// Why XOR2 2x6x4 stops at the static bound: a complete kind assignment with
/// 9 non-air cells (3 solids; 2 floor levers, 3 west-wall torches and a dust
/// on them) survives propagation and every leaf rule at budget 9. Every leaf
/// rule only counts kinds, so a branch holding this assignment never closes,
/// and no certificate for budget ≥ 9 exists with these rules
/// (`docs/search_driver.md` §4).
#[test]
fn fast_opt_s2_xor_counting_witness() {
    let xor = Instance { size: (2, 6, 4), n: 2, outs: vec![0b0110] };
    let (_, sy, sz) = xor.size;
    let idx = |x: usize, y: usize, z: usize| (x * sy + y) * sz + z;
    let mut m = vec![AIR; xor.cells()];
    for y in [1, 3, 5] {
        m[idx(0, y, 0)] = SOLID;
        m[idx(1, y, 0)] = 1 << 5; // torch on the west wall
    }
    m[idx(0, 1, 1)] = 1 << 12; // floor lever
    m[idx(0, 3, 1)] = 1 << 12;
    m[idx(0, 5, 1)] = DUST;
    let cfg = Config { leaves: Leaves::Full, order: Order::First, lemma_min: usize::MAX, task_depth: 0, cap: 10, mirror: false };
    let fs: Vec<u32> = xor.outs.iter().map(|&f| f as u32).collect();
    let nn = min_gates(2, &fs, FUEL);
    let wq = usize::from(covers_at(2, &fs, nn) && wire_forced(2, &fs, nn));
    assert_eq!((nn, wq, block_bound_supp(2, &fs, FUEL)), (3, 1, 9));
    let sh = Shared {
        inst: &xor,
        cfg,
        budget: 9,
        witness: xor.non_monotone(),
        quota: Some((nn as usize, wq)),
        total: AtomicUsize::new(0),
        abort: AtomicBool::new(false),
        open: AtomicBool::new(false),
        geo: Geo::new(xor.size),
        reach: false,
        all_rel: true,
        look_sem: false,
    };
    let mut p = m.clone();
    assert!(!sh.prop(&mut p));
    assert_eq!(p, m, "propagation leaves the complete assignment alone");
    assert!(sh.leaf(&m).is_none(), "no leaf closes it at budget 9");
    assert!(sh.leaf(&m).is_none() && Shared { budget: 8, ..sh }.leaf(&m).is_some());
}

/// Track S3: the semantic leaf closes the counting witness of
/// `fast_opt_s2_xor_counting_witness` (it does not compute XOR).
#[test]
fn fast_opt_s3_sem_closes_witness() {
    let xor = Instance { size: (2, 6, 4), n: 2, outs: vec![0b0110] };
    let (_, sy, sz) = xor.size;
    let idx = |x: usize, y: usize, z: usize| (x * sy + y) * sz + z;
    let mut m = vec![AIR; xor.cells()];
    for y in [1, 3, 5] {
        m[idx(0, y, 0)] = SOLID;
        m[idx(1, y, 0)] = 1 << 5;
    }
    m[idx(0, 1, 1)] = 1 << 12;
    m[idx(0, 3, 1)] = 1 << 12;
    m[idx(0, 5, 1)] = DUST;
    let kinds = s3_sem::det_world(&m, 9).unwrap();
    assert!(s3_sem::World { size: xor.size, kinds: &kinds }.refuted(2, &xor.outs));
    // Tight budget: the same forced cells with every other cell still allowing
    // air (and more) determine the world too.
    let mut p = m.iter().map(|&x| if x == AIR { ALL } else { x }).collect::<Vec<_>>();
    assert!(s3_sem::det_world(&p, 9).is_some() && s3_sem::det_world(&p, 10).is_none());
    p[0] = ALL ^ AIR;
    assert!(s3_sem::det_world(&p, 9).is_none());
}

/// Track S3: XOR2 2x6x4 with the semantic leaf (`S2_XOR_BUDGETS`, default 9).
#[test]
fn fast_opt_s3_xor() {
    let cap = env_usize("S2_CAP", 5_000_000);
    let threads = env_usize("S2_THREADS", 4);
    let task_depth = env_usize("S3_TASK_DEPTH", 6);
    let budgets: Vec<usize> = std::env::var("S2_XOR_BUDGETS")
        .unwrap_or_else(|_| "9".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let xor = Instance { size: (2, 6, 4), n: 2, outs: vec![0b0110] };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        for b in budgets {
            let cfg = Config { leaves: Leaves::Sem, order: Order::Lookahead, lemma_min: s3_lemma_min(), task_depth, cap, mirror: s3_mirror() };
            println!("{}", run_case("xor2-2x6x4", "sem-look-par", &xor, b, cfg));
        }
    });
}

/// Track S3: the A tier with the semantic leaf (no regression: the root `bound`
/// still closes; NAND's quota-only search can now end in semantic leaves).
#[test]
fn fast_opt_s3_a_tier() {
    let cap = env_usize("S2_CAP", 5_000_000);
    let only = std::env::var("S3_CASE").unwrap_or_default();
    for (name, inst, budget) in a_tier() {
        if !name.contains(only.as_str()) {
            continue;
        }
        let cfg = Config { leaves: Leaves::Sem, order: Order::Lookahead, lemma_min: s3_lemma_min(), task_depth: 0, cap, mirror: s3_mirror() };
        println!("{}", run_case(name, "sem", &inst, budget, cfg));
        let cfg = Config { leaves: Leaves::QuotaSem, order: Order::Lookahead, lemma_min: s3_lemma_min(), task_depth: 6, cap, mirror: s3_mirror() };
        println!("{}", run_case(name, "quota-sem", &inst, budget, cfg));
    }
}

/// Track S4: XOR2 2x6x4 with the closed-component leaf and frontier-first
/// branching (`S2_XOR_BUDGETS`, default 9; `S4_ORDER=look` for plain lookahead).
#[test]
fn fast_opt_s4_xor() {
    let cap = env_usize("S2_CAP", 5_000_000);
    let threads = env_usize("S2_THREADS", 4);
    let task_depth = env_usize("S3_TASK_DEPTH", 6);
    let budgets: Vec<usize> = std::env::var("S2_XOR_BUDGETS")
        .unwrap_or_else(|_| "9".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let xor = Instance { size: (2, 6, 4), n: 2, outs: vec![0b0110] };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        for b in budgets {
            let cfg = Config { leaves: Leaves::Comp, order: s4_order(), lemma_min: s3_lemma_min(), task_depth, cap, mirror: s3_mirror() };
            println!("{}", run_case("xor2-2x6x4", "comp-grow-par", &xor, b, cfg));
        }
    });
}

/// Track S4: the A tier (`Comp`, static bound at the root) and every A-tier
/// case again without the static bound (`QuotaComp`); `S4_CASE` filters by name.
#[test]
fn fast_opt_s4_a_tier() {
    let cap = env_usize("S2_CAP", 5_000_000);
    let only = std::env::var("S4_CASE").unwrap_or_default();
    let threads = env_usize("S2_THREADS", 4);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        for (name, inst, budget) in a_tier() {
            if !name.contains(only.as_str()) {
                continue;
            }
            let cfg = Config { leaves: Leaves::Comp, order: s4_order(), lemma_min: s3_lemma_min(), task_depth: 0, cap, mirror: s3_mirror() };
            println!("{}", run_case(name, "comp", &inst, budget, cfg));
            let cfg = Config {
                leaves: Leaves::QuotaComp,
                order: s4_order(),
                lemma_min: s3_lemma_min(),
                task_depth: env_usize("S3_TASK_DEPTH", 6),
                cap,
                mirror: s3_mirror(),
            };
            println!("{}", run_case(name, "quota-comp", &inst, budget, cfg));
        }
    });
}

fn s4_order() -> Order {
    match std::env::var("S4_ORDER").as_deref() {
        Ok("look") => Order::Lookahead,
        _ => Order::Grow,
    }
}

fn s3_lemma_min() -> usize {
    env_usize("S3_LEMMA_MIN", 64)
}

fn s3_mirror() -> bool {
    env_usize("S3_MIRROR", 1) == 1
}

/// Track S5: the A tier refuted over `DustExact` layouts, at the default-Φ
/// optimum minus one (NAND2 2x4x3 at 8: the physical optimum is 8, default Φ 9).
/// `S5_CASE` filters by name; `S5_QUOTA=1` drops the static bound (`QuotaExact`);
/// `S5_NAND_BUDGET` overrides the NAND budget.
#[test]
fn fast_opt_s5_a_tier() {
    let cap = env_usize("S2_CAP", 5_000_000);
    let only = std::env::var("S5_CASE").unwrap_or_default();
    let threads = env_usize("S2_THREADS", 4);
    let leaves = if env_usize("S5_QUOTA", 0) == 1 { Leaves::QuotaExact } else { Leaves::Exact };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        for (name, inst, budget) in a_tier() {
            if !name.contains(only.as_str()) {
                continue;
            }
            let budget = if name.starts_with("nand2") { env_usize("S5_NAND_BUDGET", 8) } else { budget };
            let cfg = Config {
                leaves,
                order: s5_order(),
                lemma_min: s3_lemma_min(),
                task_depth: env_usize("S3_TASK_DEPTH", 6),
                cap,
                mirror: false,
            };
            println!("{}", run_case(name, "exact", &inst, budget, cfg));
        }
    });
}

/// Track S5: XOR2 2x6x4 over `DustExact` layouts (`S2_XOR_BUDGETS`, default 15).
#[test]
fn fast_opt_s5_xor() {
    let cap = env_usize("S2_CAP", 5_000_000);
    let threads = env_usize("S2_THREADS", 4);
    let task_depth = env_usize("S3_TASK_DEPTH", 6);
    let budgets: Vec<usize> = std::env::var("S2_XOR_BUDGETS")
        .unwrap_or_else(|_| "15".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let xor = Instance { size: (2, 6, 4), n: 2, outs: vec![0b0110] };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        for b in budgets {
            let cfg = Config { leaves: Leaves::Exact, order: s5_order(), lemma_min: s3_lemma_min(), task_depth, cap, mirror: false };
            println!("{}", run_case("xor2-2x6x4", "exact", &xor, b, cfg));
        }
    });
}

fn s5_order() -> Order {
    match std::env::var("S5_ORDER").as_deref() {
        Ok("grow") => Order::Grow,
        _ => Order::Lookahead,
    }
}

/// Track S5: OR2 in 1x3x2, a box where every exact-leaf kind can fire. Scans
/// budgets upward: the first budget with a surviving complete assignment
/// (`Open`) bounds the exact optimum from above, and the budget below it must
/// close with a Lean-accepted `s5-search-tree/1` certificate.
#[test]
fn fast_opt_s5_or132() {
    let inst = Instance { size: (1, 3, 2), n: 2, outs: vec![0b1110] };
    let cfg = Config { leaves: Leaves::Exact, order: Order::Lookahead, lemma_min: 64, task_depth: 0, cap: 5_000_000, mirror: false };
    let open = (1..=6).find(|&b| matches!(search(&inst, b, cfg), Err(Fail::Open))).expect("an exact OR fits in 1x3x2");
    println!("{}", json!({"case": "or2-1x3x2", "mode": "exact", "first_open_budget": open}));
    let r = run_case("or2-1x3x2", "exact", &inst, open - 1, cfg);
    println!("{r}");
    assert!(r["nodes"].as_u64().is_some(), "closed below the first open budget");
    if let Some(v) = r["verified"].as_bool() {
        assert!(v, "Lean checkS5 accepts it");
    }
}

fn fast_checker() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("formal/.lake/build/bin/search-check-fast")
}

/// Search, write `s5-search-tree-bin/1` and run `search-check-fast` (Lean
/// `checkFastS5`) on it. `S6_KEEP=1` keeps the file.
fn run_case_s6(name: &str, inst: &Instance, budget: usize, cfg: Config) -> serde_json::Value {
    let t0 = Instant::now();
    let cert = search(inst, budget, cfg);
    let search_s = t0.elapsed().as_secs_f64();
    let cert = match cert {
        Ok(c) => c,
        Err(why) => {
            return json!({"case": name, "budget": budget, "cert": null, "fail": format!("{why:?}"),
                          "search_s": search_s, "cap": cfg.cap});
        }
    };
    let dir = out_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("s6-{name}-b{budget}.s5b"));
    let t1 = Instant::now();
    let bytes = super::s5_bin::write(inst, budget, &cert, &path).unwrap();
    let write_s = t1.elapsed().as_secs_f64();
    let threads = env_usize("S6_CHECK_THREADS", 12);
    let checked = (fast_checker().exists() && std::env::var_os("S3_NOCHECK").is_none()).then(|| {
        let t2 = Instant::now();
        let out = std::process::Command::new(fast_checker())
            .args(["-t", &threads.to_string(), path.to_str().unwrap()])
            .output()
            .unwrap();
        let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (line.starts_with("VERIFIED"), t2.elapsed().as_secs_f64(), line)
    });
    if std::env::var_os("S6_KEEP").is_none() {
        let _ = std::fs::remove_file(&path);
    }
    json!({
        "case": name, "budget": budget, "nodes": cert.nodes(), "lemmas": cert.lemmas(),
        "tasks": cert.tasks, "depth": cert.depth, "search_s": search_s, "write_s": write_s, "bytes": bytes,
        "verified": checked.as_ref().map(|c| c.0), "check_wall_s": checked.as_ref().map(|c| c.1),
        "checker": checked.map(|c| c.2), "stats": format!("{:?}", cert.stats),
    })
}

/// Track S6: small S5 trees through the binary form (A tier at the default-Φ optimum
/// minus one, NAND2 2x4x3 at 7, also without the static bound, OR2 1x3x2 at 3);
/// every one must be accepted by the Lean fast checker when it is built.
#[test]
fn fast_opt_s6_small() {
    let threads = env_usize("S2_THREADS", 4);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let mut cases: Vec<(String, Instance, usize, Leaves)> = a_tier()
            .into_iter()
            .map(|(name, inst, b)| (name.to_string(), inst, if name.starts_with("nand2") { 7 } else { b }, Leaves::Exact))
            .collect();
        cases.push(("nand2-2x4x3-quota".into(), a_tier().pop().unwrap().1, 7, Leaves::QuotaExact));
        cases.push(("or2-1x3x2".into(), Instance { size: (1, 3, 2), n: 2, outs: vec![0b1110] }, 3, Leaves::Exact));
        for (name, inst, b, leaves) in cases {
            let cfg = Config { leaves, order: Order::Lookahead, lemma_min: 64, task_depth: 6, cap: 50_000_000, mirror: false };
            let r = run_case_s6(&name, &inst, b, cfg);
            println!("{r}");
            assert!(r["nodes"].as_u64().is_some(), "{name} closes");
            if let Some(v) = r["verified"].as_bool() {
                assert!(v, "{name}: Lean checkFastS5 accepts it");
            }
        }
    });
}

/// Track S6: the default-Φ NAND2 2x4x3 optimum 9. Refutes exact layouts with 8
/// blocks (`S5_NAND_BUDGET`), writes the tree straight to `s5-search-tree-bin/1`
/// and checks it with `search-check-fast`. `S2_CAP`, `S2_THREADS`, `S3_LEMMA_MIN`,
/// `S3_TASK_DEPTH`, `S5_ORDER`, `S5_QUOTA` as in `fast_opt_s5_a_tier`.
#[test]
#[ignore]
fn fast_opt_s6_nand() {
    let cap = env_usize("S2_CAP", 600_000_000);
    let threads = env_usize("S2_THREADS", 12);
    let leaves = if env_usize("S5_QUOTA", 0) == 1 { Leaves::QuotaExact } else { Leaves::Exact };
    let inst = Instance { size: (2, 4, 3), n: 2, outs: vec![0b0111] };
    let budget = env_usize("S5_NAND_BUDGET", 8);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let cfg = Config {
            leaves,
            order: s5_order(),
            lemma_min: s3_lemma_min(),
            task_depth: env_usize("S3_TASK_DEPTH", 6),
            cap,
            mirror: false,
        };
        println!("{}", run_case_s6("nand2-2x4x3", &inst, budget, cfg));
    });
}
