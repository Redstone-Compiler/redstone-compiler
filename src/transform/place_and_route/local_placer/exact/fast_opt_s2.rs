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
pub(super) struct Instance {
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
pub(super) enum Leaves {
    /// S1's counting leaves only (`budget`, `levers`, `noOut`, `noTorch`, `dead`).
    Count,
    /// Counting leaves, the quota leaf, and the static bound at the root.
    Full,
    /// Counting leaves and the quota leaf, without the static bound.
    Quota,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Order {
    /// The first cell with more than one group (S0/S1).
    First,
    /// Fewest groups first.
    MinDom,
    /// One-step lookahead: fewest children left open, then fewest groups.
    Lookahead,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Config {
    pub leaves: Leaves,
    pub order: Order,
    /// Subtrees with at least this many nodes become lemmas (`usize::MAX`: none).
    pub lemma_min: usize,
    /// Cut depth of the sequential top phase (0: no parallel phase).
    pub task_depth: usize,
    /// Give up past this many nodes in total.
    pub cap: usize,
}

#[derive(Clone, Copy, Debug)]
enum Node {
    Bound,
    Budget,
    Levers,
    NoOut,
    NoTorch(usize, u64, u64),
    Dead,
    Quota,
    Fix(u32),
    Split { cell: usize, mask: u32, yes: u32, no: u32 },
    Ref(u32),
    /// Top phase only: the root of task `t`.
    Task(u32),
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct Stats {
    pub split: usize,
    pub fix: usize,
    pub refs: usize,
    pub dead: usize,
    pub budget: usize,
    pub quota: usize,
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
        self.dead += o.dead;
        self.budget += o.budget;
        self.quota += o.quota;
        self.levers += o.levers;
        self.no_out += o.no_out;
        self.no_torch += o.no_torch;
        self.bound += o.bound;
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
}

impl Shared<'_> {
    /// The leaf that closes the propagated assignment `m`, if any.
    fn leaf(&self, m: &[u32]) -> Option<Node> {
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
        None
    }

    /// Propagate in place; `true` when dead.
    fn prop(&self, m: &mut Vec<u32>) -> bool {
        let (sx, sy, sz) = self.inst.size;
        let fuel = fix_fuel(m.len());
        propagate(sx, sy, sz, m, fuel)
    }

    /// Whether `m` (unpropagated) closes at once: dead or a leaf after propagation.
    fn closes(&self, mut m: Vec<u32>) -> bool {
        self.prop(&mut m) || self.leaf(&m).is_some()
    }

    fn groups(m: u32) -> impl Iterator<Item = u32> {
        GROUPS.into_iter().filter(move |g| m & g != 0)
    }

    /// The cell to branch on, and its groups (closing groups first).
    fn pick(&self, m: &[u32]) -> Option<(usize, Vec<u32>)> {
        let cands = (0..m.len()).filter(|&i| Self::groups(m[i]).count() > 1);
        match self.cfg.order {
            Order::First => {
                let i = cands.into_iter().next()?;
                Some((i, Self::groups(m[i]).collect()))
            }
            Order::MinDom => {
                let i = cands.min_by_key(|&i| (Self::groups(m[i]).count(), i))?;
                Some((i, Self::groups(m[i]).collect()))
            }
            Order::Lookahead => {
                let mut best: Option<(usize, usize, usize, Vec<u32>)> = None;
                for i in cands {
                    let gs: Vec<u32> = Self::groups(m[i]).collect();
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
    memo: HashMap<Vec<u32>, u32>,
    stats: Stats,
    depth: usize,
    max_depth: usize,
    /// `Some` in the top phase: cut at `task_depth`.
    tasks: Option<Vec<Vec<u32>>>,
}

impl<'a, 'b> Emitter<'a, 'b> {
    fn new(sh: &'b Shared<'a>, top: bool) -> Self {
        Emitter {
            sh,
            nodes: Vec::new(),
            lemmas: Vec::new(),
            memo: HashMap::new(),
            stats: Stats::default(),
            depth: 0,
            max_depth: 0,
            tasks: top.then(Vec::new),
        }
    }

    fn push(&mut self, n: Node) -> u32 {
        match n {
            Node::Budget => self.stats.budget += 1,
            Node::Quota => self.stats.quota += 1,
            Node::Levers => self.stats.levers += 1,
            Node::NoOut => self.stats.no_out += 1,
            Node::NoTorch(..) => self.stats.no_torch += 1,
            Node::Dead => self.stats.dead += 1,
            Node::Bound => self.stats.bound += 1,
            Node::Fix(_) => self.stats.fix += 1,
            Node::Split { .. } => self.stats.split += 1,
            Node::Ref(_) => self.stats.refs += 1,
            Node::Task(_) => {}
        }
        self.nodes.push(n);
        if self.sh.total.fetch_add(1, Ordering::Relaxed) > self.sh.cfg.cap {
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
        if let Some(leaf) = self.sh.leaf(&masks) {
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

    fn chain(&mut self, masks: &[u32], i: usize, groups: &[u32]) -> Option<u32> {
        if groups.len() == 1 {
            return self.solve(masks.to_vec());
        }
        let mut yes = masks.to_vec();
        yes[i] &= groups[0];
        let yes = self.solve(yes)?;
        let mut no = masks.to_vec();
        no[i] &= ALL ^ groups[0];
        let no = self.chain(&no, i, &groups[1..])?;
        Some(self.push(Node::Split { cell: i, mask: groups[0], yes, no }))
    }
}

pub(super) struct Cert {
    nodes: Vec<Node>,
    lemmas: Vec<(Vec<u32>, u32)>,
    root: u32,
    pub stats: Stats,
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
pub(super) enum Fail {
    /// More than `cap` nodes.
    Cap,
    /// A complete assignment that no leaf closes: no certificate exists with these leaves.
    Open,
}

/// Search for a certificate that `inst` has no layout within `budget`.
pub(super) fn search(inst: &Instance, budget: usize, cfg: Config) -> Result<Cert, Fail> {
    let mut open = false;
    let r = search_inner(inst, budget, cfg, &mut open);
    r.ok_or(if open { Fail::Open } else { Fail::Cap })
}

fn search_inner(inst: &Instance, budget: usize, cfg: Config, open: &mut bool) -> Option<Cert> {
    let fs: Vec<u32> = inst.outs.iter().map(|&f| f as u32).collect();
    let n = inst.n as u32;
    let full = cfg.leaves == Leaves::Full && inst.n >= 1;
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
    };
    if full && block_bound_supp(n, &fs, FUEL) as usize > budget {
        return Some(Cert {
            nodes: vec![Node::Bound],
            lemmas: Vec::new(),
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
            nodes: e.nodes,
            lemmas: e.lemmas,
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
    let mut roots = Vec::new();
    let mut stats = Stats::default();
    let mut depth = top.max_depth;
    for (e, r) in &solved {
        let (no, lo) = (nodes.len() as u32, lemmas.len() as u32);
        nodes.extend(e.nodes.iter().map(|&n| shift(n, no, lo)));
        lemmas.extend(e.lemmas.iter().map(|(m, r)| (m.clone(), r + no)));
        roots.push(r + no);
        stats.add(&e.stats);
        depth = depth.max(e.max_depth);
    }
    // Top nodes: a task placeholder becomes an alias of the task's root.
    let lo = lemmas.len() as u32;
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
            other => other,
        };
        nodes.push(new);
        map.push((nodes.len() - 1) as u32);
    }
    stats.add(&top.stats);
    let root = map[top_root as usize];
    Some(Cert { nodes, lemmas, root, stats, depth, tasks: roots.len() })
}

/// Renumber a task node: children by `no`, lemma refs by `lo`.
fn shift(n: Node, no: u32, lo: u32) -> Node {
    match n {
        Node::Fix(t) => Node::Fix(t + no),
        Node::Split { cell, mask, yes, no: nn } => Node::Split { cell, mask, yes: yes + no, no: nn + no },
        Node::Ref(i) => Node::Ref(i + lo),
        other => other,
    }
}

/// Write the certificate as `s2-search-tree/1`.
pub(super) fn write(inst: &Instance, budget: usize, cert: &Cert, path: &Path) {
    let mut s = String::with_capacity(cert.nodes.len() * 48);
    let (sx, sy, sz) = inst.size;
    let outs: Vec<String> = inst.outs.iter().map(|o| o.to_string()).collect();
    write!(
        s,
        "{{\"format\":\"s2-search-tree/1\",\"box\":[{sx},{sy},{sz}],\"inputs\":{},\"outputs\":[{}],\"budget\":{budget},\"nodes\":[",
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
            Node::Budget => write!(s, "{{\"leaf\":\"budget\"}}"),
            Node::Levers => write!(s, "{{\"leaf\":\"levers\"}}"),
            Node::NoOut => write!(s, "{{\"leaf\":\"noOut\"}}"),
            Node::Dead => write!(s, "{{\"leaf\":\"dead\"}}"),
            Node::NoTorch(k, x, y) => write!(s, "{{\"leaf\":\"noTorch\",\"out\":{k},\"x\":{x},\"y\":{y}}}"),
            Node::Fix(t) => write!(s, "{{\"fix\":{t}}}"),
            Node::Ref(i) => write!(s, "{{\"ref\":{i}}}"),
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
    if !bin.exists() {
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
            return json!({"case": name, "mode": tag, "budget": budget, "cert": null,
                          "fail": format!("{why:?}"), "search_s": search_s, "cap": cfg.cap});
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
            let cfg = Config { leaves: Leaves::Full, order: Order::Lookahead, lemma_min: 64, task_depth: 0, cap };
            println!("{}", run_case(name, "full", &inst, budget, cfg));
            let cfg = Config { leaves: Leaves::Quota, order: Order::Lookahead, lemma_min: usize::MAX, task_depth: 6, cap };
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
                let cfg = Config { leaves: Leaves::Count, order, lemma_min, task_depth, cap };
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
            let cfg = Config { leaves: Leaves::Full, order: Order::Lookahead, lemma_min: usize::MAX, task_depth: 6, cap };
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
                let cfg = Config { leaves, order, lemma_min: 4, task_depth, cap: 10_000_000 };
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
    let cfg = Config { leaves: Leaves::Full, order: Order::First, lemma_min: usize::MAX, task_depth: 0, cap: 10 };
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
    };
    let mut p = m.clone();
    assert!(!sh.prop(&mut p));
    assert_eq!(p, m, "propagation leaves the complete assignment alone");
    assert!(sh.leaf(&m).is_none(), "no leaf closes it at budget 9");
    assert!(sh.leaf(&m).is_none() && Shared { budget: 8, ..sh }.leaf(&m).is_some());
}
