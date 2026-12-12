//! Anytime optimizer (`docs/anytime_driver.md`): a SAT-free branch and bound that
//! holds an interval `[L, U]` on the `Spec` block optimum of a small truth-table
//! instance at every moment.
//!
//! * **U** is the best verified layout so far. A layout counts when it passes the
//!   S0 support rule (`exact_core::propagate`), has exactly `n` levers, every lever
//!   vector has a settled state in the Lean-twin simulator (`s3_sem`), some
//!   injective lever-to-bit map shows every output on a dust, torch or repeater,
//!   it has a `GateAcyclic` stage (`survivor_embed::Grid::stages`, so the settled
//!   state is unique, Lean G1) and it passes the Rust simulator (`verify::verify`:
//!   every case, every transition, torch burnout). Its Lean check is
//!   `SpecWitness.specWitOk` (the certificate's `"witness"`; `anyPins`, or
//!   `phiPins` when every lever is on the horizontal box boundary). Sources: the air
//!   completion of search nodes, the survivor embedder (`survivor_embed`) fed by a
//!   streaming class-network enumeration (`geo_bound::node_sets_stream`), and
//!   large-neighbourhood search (LNS) around the incumbent.
//! * **L** is the least lower bound over the open frontier of a best-first search
//!   over S3-style kind splits; refuted leaves count as infinity and leaves whose
//!   bound reaches `U` are pruned. Three node bounds (`Eval`):
//!   - `cert`: what `anytime-search-tree/1` (Lean `SearchAnytime.checkMin`,
//!     `checkMin_sound`) recomputes: `max(F, quota, blockBoundSupp)`, the semantic
//!     air completion (`max(F + 1, lb)`, `semOk` at budget `F`) and the refuting
//!     leaves `dead`, `levers`, `noOut`, `noTorch`;
//!   - `s4`: `cert` plus the S4 leaves proved in Lean but not in that format (the
//!     reach potential, `reachOk_sound`; closed components, `compOk_sound`);
//!   - `meas`: `s4` plus the MEASURED-ONLY quota with the support split.
//!
//!   A child's three values are raised to at least its parent's (the certificate
//!   wraps each expanded node in `cap`, Lean `expand_cap`), so `L` never drops when
//!   a node is expanded. The search orders by `meas`; `L` (certified) is the least
//!   `cert` over open and pruned leaves, `L_s4` and `L_m` likewise.
//!
//! No SAT solver is used anywhere.

use std::cmp::Ordering as COrd;
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::fmt::Write as _;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use exact_core::{block_bound_supp, covers_at, fix_fuel, min_gates, propagate, support_forced, wire_forced, ALL};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use super::class_bound::ClassProblem;
use super::encode::CellKind;
use super::geo_bound;
use super::s3_sem;
use super::s4_comp::{self, CompLeaf, Geo};
use super::survivor_embed::{self, Cell, Embedder, Grid, Ty};
use super::verify::{build_world, verify, Decoded};
use super::{ExactLayout, ExactTuning, NorNetlist};
use crate::world::block::Direction;
use crate::world::position::{DimSize, Position};

const AIR: u32 = 1;
const SOLID: u32 = 2;
const DUST: u32 = 1 << 2;
const TORCH: u32 = 0xF8;
const REPEATER: u32 = 0xF00;
const SWITCH: u32 = 0x1F000;
const OUT: u32 = 0xFFC;
const WIRE: u32 = 0xF04;
/// Kind groups a split separates (S0/S3 order).
const GROUPS: [u32; 6] = [AIR, SWITCH, TORCH, SOLID, DUST, REPEATER];
/// Fuel of the static and quota bounds (`minGatesUpTo`).
const FUEL: u32 = 6;
pub(super) const INF: u32 = u32::MAX;

/// `survivor_embed` direction codes.
const E_EAST: u8 = 0;
const E_WEST: u8 = 1;
const E_NORTH: u8 = 2;
const E_SOUTH: u8 = 3;
const E_DOWN: u8 = 5;

/// What a node bound or leaf comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(super) enum Why {
    /// `blockBoundSupp` (instance only).
    Static,
    /// The forced non-air cells.
    Forced,
    /// The quota leaf (`SearchQuota.quota_sound`).
    Quota,
    /// The air completion is refuted (`semOk` at budget `F`): `F + 1`, or infinity
    /// when every cell is decided.
    Sem,
    /// S4 reach potential (`reachOk_sound`).
    Reach,
    /// MEASURED-ONLY: the quota with the support split.
    QuotaSupp,
    Dead,
    Levers,
    NoOut,
    NoTorch,
    /// S4 closed components (`compOk_sound`).
    CompCut,
    CompSim,
    /// The node's air completion is a layout (pruned).
    Layout,
    /// The bound reached the incumbent.
    Incumbent,
    /// MEASURED-ONLY: a complete world that `spec_check` rejects.
    NotSpec,
}

impl Why {
    pub(super) fn name(self) -> &'static str {
        match self {
            Why::Static => "static",
            Why::Forced => "forced",
            Why::Quota => "quota",
            Why::Sem => "sem",
            Why::Reach => "reach",
            Why::QuotaSupp => "quota_supp",
            Why::Dead => "dead",
            Why::Levers => "levers",
            Why::NoOut => "noOut",
            Why::NoTorch => "noTorch",
            Why::CompCut => "comp_cut",
            Why::CompSim => "comp_sim",
            Why::Layout => "layout",
            Why::Incumbent => "incumbent",
            Why::NotSpec => "not_spec",
        }
    }
}

/// A verified layout: kinds in `exact_core` cell order, lever bit map.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    pub kinds: Vec<u8>,
    pub blocks: usize,
    /// Switch `k` (cell-index order) reads input bit `sigma[k]`.
    pub sigma: Vec<usize>,
    /// Every lever on the horizontal box boundary (`Spec phiPins`).
    pub phi_pins: bool,
}

/// A node evaluation (see the module comment). `cert <= s4 <= meas`.
#[derive(Clone, Debug)]
pub(super) struct Eval {
    pub cert: u32,
    pub s4: u32,
    pub meas: u32,
    /// What gives `cert` (`Sem` makes the certificate leaf a `sem` leaf).
    pub why: Why,
    /// What gives `meas`.
    pub why_meas: Why,
    pub layout: Option<Layout>,
}

impl Eval {
    fn refuted(why: Why) -> Eval {
        Eval { cert: INF, s4: INF, meas: INF, why, why_meas: why, layout: None }
    }
}

/// Which bounds and upper-bound sources to use.
#[derive(Clone, Copy, Debug)]
pub(super) struct Opts {
    /// The static bound `blockBoundSupp` (off: an ablation; the checker still uses it).
    pub static_: bool,
    pub quota: bool,
    pub reach: bool,
    pub sem: bool,
    pub comp: bool,
    /// MEASURED-ONLY quota with the support split (orders the search; `L_m` only).
    pub quota_supp: bool,
    /// One-step lookahead branching (else fewest groups).
    pub look: bool,
    pub threads: usize,
    /// Nodes expanded per parallel batch.
    pub batch: usize,
    pub limit: Duration,
    pub log_every: Duration,
    /// Survivor embedder on a streaming class-network enumeration.
    pub embed: bool,
    /// Large-neighbourhood search around the incumbent (randomized dives before).
    pub lns: bool,
    /// Warm start from the repository's witness library (`survivor_embed` tests).
    #[cfg(test)]
    pub seed_lib: bool,
    pub seed: u64,
    /// Keep at most this many frontier assignments in memory (others are replayed).
    pub max_cached: usize,
    /// LNS threads (seeds `seed + k`).
    pub lns_threads: usize,
    /// Expand the lower-bound tree (off: upper bounds only).
    pub tree: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            static_: true,
            quota: true,
            // The S4 leaves close nodes the certificate format cannot close, which
            // lowers the certified `L` (measured, `docs/anytime_driver.md`): off by default.
            reach: false,
            sem: true,
            comp: false,
            quota_supp: false,
            look: true,
            threads: 8,
            batch: 64,
            limit: Duration::from_secs(10),
            log_every: Duration::from_millis(100),
            embed: true,
            lns: true,
            #[cfg(test)]
            seed_lib: false,
            seed: 1,
            max_cached: 2_000_000,
            lns_threads: 1,
            tree: true,
        }
    }
}

/// The instance.
pub(super) struct Prob {
    #[cfg(test)]
    pub name: String,
    pub size: (usize, usize, usize),
    pub n: usize,
    /// Output truth tables (bit `x` = value in case `x`, input `i` = bit `i`).
    pub outs: Vec<u64>,
    pub sw: survivor_embed::Instance,
    pub static_lb: u32,
    /// Whether `static_lb` is the Aeneas-checked `block_bound_supp` (`n <= 2`); else
    /// the Rust 3-input value (`A-static-3input`).
    pub static_lean: bool,
    /// `(N, wireQuota)` of the quota leaf.
    quota: Option<(usize, usize)>,
    /// The support term of `blockBoundSupp` applies (`supportForced`).
    supp: bool,
    nonmono: Option<(usize, u64, u64)>,
    pub geo: Geo,
    /// Largest number of bits an output depends on.
    need: usize,
}

impl Prob {
    #[cfg(test)]
    pub(super) fn new(name: &str, size: (usize, usize, usize), assigns: &[(&str, &str)]) -> Prob {
        let mut p = Self::from_instance(size, survivor_embed::Instance::new(assigns));
        p.name = name.to_owned();
        p
    }

    /// Build the search problem directly from the caller's combinational netlist.
    /// Case bits follow `NorNetlist::input_names`, including unused inputs.
    pub(super) fn from_netlist(netlist: &NorNetlist, dim: DimSize) -> eyre::Result<Self> {
        let cells = dim.0.checked_mul(dim.1).and_then(|xy| xy.checked_mul(dim.2));
        eyre::ensure!(matches!(cells, Some(1..=128)), "expected a box of 1..=128 cells for u128 state hints");
        eyre::ensure!(netlist.state.is_empty(), "anytime search requires a combinational netlist");
        let names = netlist.input_names();
        eyre::ensure!((1..=6).contains(&names.len()), "expected 1..=6 inputs for u64 truth tables");
        eyre::ensure!(names.windows(2).all(|w| w[0] != w[1]), "duplicate input name");
        eyre::ensure!(!netlist.outputs.is_empty(), "expected at least one output");
        let mut outputs = BTreeSet::new();
        for (name, id) in &netlist.outputs {
            eyre::ensure!(*id < netlist.nets.len(), "invalid output net for {name}");
            eyre::ensure!(outputs.insert(name), "duplicate output {name}");
        }
        for net in &netlist.nets {
            eyre::ensure!(net.gate_inputs.iter().all(|&id| id < netlist.nets.len()), "invalid fan-in for {}", net.name);
        }
        netlist.check_acyclic()?;
        Ok(Self::from_instance((dim.0, dim.1, dim.2), survivor_embed::Instance::from_netlist(netlist.clone())))
    }

    fn from_instance(size: (usize, usize, usize), sw: survivor_embed::Instance) -> Self {
        let n = sw.inputs.len();
        let outs: Vec<u64> = sw.outputs.iter().map(|o| o.1).collect();
        let (static_lb, static_lean, quota, supp) = if n <= 2 {
            let fs: Vec<u32> = outs.iter().map(|&f| f as u32).collect();
            let nn = min_gates(n as u32, &fs, FUEL);
            let wq = usize::from(covers_at(n as u32, &fs, nn) && wire_forced(n as u32, &fs, nn));
            let supp = support_forced(n as u32, &fs, nn);
            (block_bound_supp(n as u32, &fs, FUEL), true, Some((nn as usize, wq)), supp)
        } else {
            let b = super::block_bound::block_bound(n, &outs, 8, 200_000);
            (b.value as u32, false, b.complete.then_some((b.gates, usize::from(b.wire))), b.support)
        };
        let need = outs.iter().map(|&f| s4_comp::dep(n, f)).max().unwrap_or(0);
        let mut p = Prob {
            #[cfg(test)]
            name: String::new(),
            size,
            n,
            outs,
            sw,
            static_lb,
            static_lean,
            quota,
            supp,
            nonmono: None,
            geo: Geo::new(size),
            need,
        };
        p.nonmono = p.non_monotone();
        p
    }

    pub(super) fn cells(&self) -> usize {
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

    /// Propagate in place; `true` when dead.
    pub(super) fn prop(&self, m: &mut Vec<u32>) -> bool {
        let (sx, sy, sz) = self.size;
        propagate(sx, sy, sz, m, fix_fuel(m.len()))
    }

    /// The counting refutations (`levers`, `noOut`, `noTorch`).
    fn count_leaf(&self, m: &[u32]) -> Option<Why> {
        if m.iter().filter(|&&x| x & SWITCH != 0).count() < self.n {
            return Some(Why::Levers);
        }
        if !self.outs.is_empty() && m.iter().all(|&x| x & OUT == 0) {
            return Some(Why::NoOut);
        }
        if self.nonmono.is_some() && m.iter().all(|&x| x & TORCH == 0) {
            return Some(Why::NoTorch);
        }
        None
    }

    /// `lb` of `anytime-search-tree/1`: `max(F, min(Q1, Q2), S)`, and the quota with
    /// the support split (MEASURED-ONLY) when asked.
    fn count_bounds(&self, m: &[u32], o: &Opts) -> (u32, Why, u32) {
        let n = self.n;
        let forced = m.iter().filter(|&&x| x & AIR == 0).count() as u32;
        let (mut lb, mut why) = (if o.static_ { self.static_lb } else { 0 }, Why::Static);
        if forced > lb {
            (lb, why) = (forced, Why::Forced);
        }
        let mut supp = lb;
        if let (true, Some((nn, wq))) = (o.quota && n > 0, self.quota) {
            let ov = |k: u32| m.iter().filter(|&&x| x & AIR == 0 && x & k != 0).count();
            let (o_l, o_t, o_s, o_w) = (ov(SWITCH), ov(TORCH), ov(SOLID), ov(WIRE));
            let val = |ql: usize, qt: usize, qs: usize, qw: usize| {
                forced as usize
                    + ql.saturating_sub(o_l)
                    + qt.saturating_sub(o_t)
                    + qs.saturating_sub(o_s)
                    + qw.saturating_sub(o_w)
            };
            let q = val(n, nn, nn.max(1), wq).min(val(n, nn + 1, nn + 1, 0)) as u32;
            if q > lb {
                (lb, why) = (q, Why::Quota);
            }
            supp = lb;
            if o.quota_supp && self.supp {
                let qs = val(n, nn, nn.max(1) + 1, wq).min(val(n, nn, nn.max(1), wq + 1)).min(val(n, nn + 1, nn + 1, 0));
                supp = supp.max(qs as u32);
            }
        }
        (lb, why, supp)
    }

    /// Bounds and leaves of a propagated assignment. `cheap`: counting bounds only
    /// (lookahead), `meas` only.
    pub(super) fn eval(&self, m: &[u32], o: &Opts, cheap: bool) -> Eval {
        if let Some(w) = self.count_leaf(m) {
            return Eval::refuted(w);
        }
        let (lb, why, supp) = self.count_bounds(m, o);
        let mut e = Eval { cert: lb, s4: lb, meas: supp, why, why_meas: if supp > lb { Why::QuotaSupp } else { why }, layout: None };
        if cheap {
            return e;
        }
        let n = self.n;
        let forced = m.iter().filter(|&&x| x & AIR == 0).count() as u32;
        if o.sem {
            // The air completion: every cell one kind or air-capable.
            let mut decided = true;
            let w0: Option<Vec<u8>> = m
                .iter()
                .map(|&x| match s3_sem::single(x) {
                    Some(k) => Some(k),
                    None if x & AIR != 0 => {
                        decided = false;
                        Some(0)
                    }
                    None => None,
                })
                .collect();
            if let Some(kinds) = w0 {
                let w = s3_sem::World { size: self.size, kinds: &kinds };
                if w.refuted(n, &self.outs) {
                    if decided {
                        return Eval::refuted(Why::Sem);
                    }
                    if forced + 1 > e.cert {
                        (e.cert, e.why) = (forced + 1, Why::Sem);
                    }
                } else if let Some((sigma, rows)) = spec_check(self, &kinds) {
                    // A `Spec` member (S0 + `GateAcyclic`); the incumbent also needs the
                    // simulator. A member the simulator rejects stays a leaf of value `F`.
                    e.layout = simulate(self, &kinds, sigma, &rows);
                } else if decided {
                    // A complete world that is neither refuted by `semOk` nor a `Spec`
                    // member by `spec_check` (no `GateAcyclic` stage, or a simulated state
                    // that does not settle): MEASURED-ONLY closure, `cert`/`s4` keep `lb`.
                    e.meas = INF;
                    e.why_meas = Why::NotSpec;
                    return e;
                }
            }
        }
        e.s4 = e.s4.max(e.cert);
        if o.comp && m.len() <= 64 {
            if let Some((_, c)) = s4_comp::comp_leaf(&self.geo, n, &self.outs, m, true) {
                e.s4 = INF;
                e.meas = INF;
                e.why_meas = match c {
                    CompLeaf::Cut => Why::CompCut,
                    CompLeaf::Sim(_) => Why::CompSim,
                };
                return e;
            }
        }
        if o.reach && self.need > 0 {
            let d = s4_comp::reach_pot(&self.geo, m);
            let mut ds: Vec<u32> = (0..m.len()).filter(|&i| m[i] & SWITCH != 0).map(|i| d[i]).collect();
            ds.sort_unstable();
            let r = ds.get(self.need - 1).copied().unwrap_or(INF);
            let r = if r >= u32::MAX / 4 { INF } else { forced + r };
            if r > e.s4 {
                e.s4 = r;
                if r > e.meas {
                    e.why_meas = Why::Reach;
                }
            }
        }
        e.meas = e.meas.max(e.s4);
        e
    }

    /// The groups a split of mask `m` separates; inside one group, single kinds.
    fn groups(&self, m: u32) -> Vec<u32> {
        let gs: Vec<u32> = GROUPS.into_iter().filter(|g| m & g != 0).collect();
        if gs.len() > 1 {
            return gs;
        }
        (0..17).map(|k| 1u32 << k).filter(|b| m & b != 0).collect()
    }

    /// The cell to branch on and its groups. Lookahead: fewest children left at
    /// the node's level (`meas <= lb`), then fewest groups.
    fn pick(&self, m: &[u32], lb: u32, o: &Opts) -> Option<(usize, Vec<u32>)> {
        let cands = (0..m.len()).filter(|&i| self.groups(m[i]).len() > 1);
        if !o.look {
            let i = cands.min_by_key(|&i| (self.groups(m[i]).len(), i))?;
            return Some((i, self.groups(m[i])));
        }
        let mut best: Option<(usize, usize, usize, Vec<u32>)> = None;
        for i in cands {
            let gs = self.groups(m[i]);
            let mut open = 0;
            for &g in &gs {
                let mut c = m.to_vec();
                c[i] &= g;
                if !self.prop(&mut c) && self.eval(&c, o, true).meas <= lb {
                    open += 1;
                }
            }
            let key = (open, gs.len());
            if best.as_ref().is_none_or(|b| key < (b.1, b.2)) {
                best = Some((i, key.0, key.1, gs));
            }
            if key.0 == 0 {
                break;
            }
        }
        best.map(|(i, _, _, gs)| (i, gs))
    }

    /// Replay the assignment of a path `(cell, group)` from the root.
    fn replay(&self, path: &[(usize, u32)]) -> Vec<u32> {
        let mut m = vec![ALL; self.cells()];
        self.prop(&mut m);
        for &(i, g) in path {
            m[i] &= g;
            self.prop(&mut m);
        }
        m
    }
}

// ---------------------------------------------------------------- layouts

/// `exact_core` kind index of a survivor-embedder cell.
fn kind_of_cell(c: &Cell) -> u8 {
    let att = |d: u8| match d {
        E_DOWN => 0,
        E_EAST => 1,
        E_WEST => 2,
        E_SOUTH => 3,
        _ => 4,
    };
    match c.ty {
        Ty::Solid => 1,
        Ty::Dust => 2,
        Ty::Torch => 3 + att(c.dir),
        Ty::Lever => 12 + att(c.dir),
        Ty::Rep => 7 + att(c.dir),
    }
}

/// The embedder cell of an `exact_core` kind index (class 0).
fn cell_of_kind(k: u8) -> Option<Cell> {
    let att = |a: u8| [E_DOWN, E_EAST, E_WEST, E_SOUTH, E_NORTH][a as usize];
    let (ty, dir) = match k {
        0 => return None,
        1 => (Ty::Solid, 0),
        2 => (Ty::Dust, 0),
        3..=7 => (Ty::Torch, att(k - 3)),
        8..=11 => (Ty::Rep, att(k - 7)),
        _ => (Ty::Lever, att(k - 12)),
    };
    Some(Cell { ty, dir, c: 0, h: 0 })
}

fn cell_kind(k: u8) -> CellKind {
    let d = |a: u8| [Direction::Bottom, Direction::East, Direction::West, Direction::South, Direction::North][a as usize];
    match k {
        0 => CellKind::Air,
        1 => CellKind::Solid,
        2 => CellKind::Dust,
        3..=7 => CellKind::Torch(d(k - 3)),
        8..=11 => CellKind::Repeater(d(k - 7)),
        _ => CellKind::Switch(d(k - 12)),
    }
}

/// Grid index (x fastest) of an `exact_core` cell index.
fn grid_index(size: (usize, usize, usize), i: usize) -> usize {
    let (sx, sy, sz) = size;
    let (x, y, z) = (i / (sy * sz), i / sz % sy, i % sz);
    x + sx * (y + sy * z)
}

pub(super) fn grid_of_kinds(size: (usize, usize, usize), kinds: &[u8]) -> Grid {
    let mut g = Grid::new([size.0 as i32, size.1 as i32, size.2 as i32]);
    for (i, &k) in kinds.iter().enumerate() {
        g.cells[grid_index(size, i)] = cell_of_kind(k);
    }
    g
}

pub(super) fn kinds_of_grid(size: (usize, usize, usize), g: &Grid) -> Vec<u8> {
    (0..size.0 * size.1 * size.2).map(|i| g.cells[grid_index(size, i)].as_ref().map_or(0, kind_of_cell)).collect()
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for p in permutations(n - 1) {
        for k in 0..=p.len() {
            let mut q = p.clone();
            q.insert(k, n - 1);
            out.push(q);
        }
    }
    out
}

/// The S0 part of the `Spec` check of a determined world: support, `n` levers, a
/// settled simulated state for every lever vector, an injective bit map under which
/// every output is shown, and a `GateAcyclic` stage. Returns the bit map and the
/// per-lever-vector power rows.
pub(super) fn spec_check(p: &Prob, kinds: &[u8]) -> Option<(Vec<usize>, Vec<Vec<bool>>)> {
    if kinds.len() != p.cells() || kinds.iter().any(|&k| k > 16) {
        return None;
    }
    let n = p.n;
    let mut m: Vec<u32> = kinds.iter().map(|&k| 1u32 << k).collect();
    let before = m.clone();
    if p.prop(&mut m) || m != before {
        return None;
    }
    let w = s3_sem::World { size: p.size, kinds };
    let rows = w.powered_rows(n)?;
    let outc: Vec<usize> = (0..kinds.len()).filter(|&i| (2..=11).contains(&kinds[i])).collect();
    let cases = 1usize << n;
    let sigma = permutations(n).into_iter().find(|sigma| {
        let vec_of = |x: usize| (0..n).map(|k| (x >> sigma[k] & 1) << k).sum::<usize>();
        p.outs.iter().all(|&f| outc.iter().any(|&o| (0..cases).all(|x| rows[vec_of(x)][o] == (f >> x & 1 == 1))))
    })?;
    grid_of_kinds(p.size, kinds).stages()?;
    Some((sigma, rows))
}

/// The `Spec` membership check of a determined world (module comment): `None`
/// unless it is a verified layout (`spec_check` and the Rust simulator).
pub(super) fn validate(p: &Prob, kinds: &[u8]) -> Option<Layout> {
    let (sigma, rows) = spec_check(p, kinds)?;
    simulate(p, kinds, sigma, &rows)
}

fn simulate(p: &Prob, kinds: &[u8], sigma: Vec<usize>, rows: &[Vec<bool>]) -> Option<Layout> {
    let (_, phi_pins) = verified_decode(p, kinds, &sigma, rows)?;
    Some(Layout { kinds: kinds.to_vec(), blocks: kinds.iter().filter(|&&k| k != 0).count(), sigma, phi_pins })
}

/// Verify the very same physical pin assignment used by the exported layout.
fn verified_decode(p: &Prob, kinds: &[u8], sigma: &[usize], rows: &[Vec<bool>]) -> Option<(Decoded, bool)> {
    let n = p.n;
    let cases = 1usize << n;
    let sw: Vec<usize> = (0..kinds.len()).filter(|&i| (12..=16).contains(&kinds[i])).collect();
    let outc: Vec<usize> = (0..kinds.len()).filter(|&i| (2..=11).contains(&kinds[i])).collect();
    let vec_of = |x: usize| (0..n).map(|k| (x >> sigma[k] & 1) << k).sum::<usize>();
    let (sx, sy, sz) = p.size;
    let total = kinds.len();
    let mut vkinds = vec![CellKind::Air; total];
    let mut functions = vec![None; total];
    for i in 0..total {
        let gi = grid_index(p.size, i);
        vkinds[gi] = cell_kind(kinds[i]);
        if kinds[i] != 0 {
            functions[gi] = Some((0..cases).fold(0u64, |a, x| a | u64::from(rows[vec_of(x)][i]) << x));
        }
    }
    let pos = |i: usize| Position(i / (sy * sz), i / sz % sy, i % sz);
    let names = p.sw.netlist.input_names();
    let inputs: Vec<(String, Position)> = sw.iter().enumerate().map(|(k, &i)| (names[sigma[k]].clone(), pos(i))).collect();
    let mut outputs = Vec::new();
    for (name, mask) in &p.sw.outputs {
        let o = outc.iter().copied().find(|&o| functions[grid_index(p.size, o)] == Some(*mask))?;
        outputs.push((name.clone(), pos(o)));
    }
    let decoded = Decoded {
        kinds: vkinds.clone(),
        functions,
        class_names: vec![None; total],
        inputs,
        outputs,
        observed: p.sw.outputs.clone(),
        kind_lits: Vec::new(),
    };
    let world = build_world(DimSize(sx, sy, sz), &vkinds);
    verify(&p.sw.netlist, &decoded, &world, &ExactTuning::default()).ok()?;
    let phi_pins = sw.iter().all(|&i| {
        let (x, y) = (i / (sy * sz), i / sz % sy);
        x == 0 || y == 0 || x + 1 == sx || y + 1 == sy
    });
    Some((decoded, phi_pins))
}

impl Layout {
    pub(super) fn to_exact_layout(&self, p: &Prob) -> eyre::Result<ExactLayout> {
        let (_, rows) = spec_check(p, &self.kinds).ok_or_else(|| eyre::eyre!("invalid S0 layout"))?;
        eyre::ensure!(
            self.sigma.len() == p.n && (0..p.n).all(|bit| self.sigma.contains(&bit)),
            "invalid lever-to-input permutation"
        );
        let (decoded, phi_pins) = verified_decode(p, &self.kinds, &self.sigma, &rows)
            .ok_or_else(|| eyre::eyre!("layout does not simulate with its declared input mapping"))?;
        eyre::ensure!(phi_pins == self.phi_pins, "incorrect lever boundary flag");
        let (sx, sy, sz) = p.size;
        let mut cells = std::collections::BTreeMap::new();
        let mut signals = std::collections::BTreeMap::new();
        for (i, &function) in decoded.functions.iter().enumerate() {
            if let Some(mask) = function {
                // Decoded uses x-fastest storage. Layout kinds use z-fastest.
                let pos = Position(i % sx, i / sx % sy, i / (sx * sy));
                cells.insert(pos, decoded.kinds[i]);
                signals.insert(pos, mask);
            }
        }
        eyre::ensure!(cells.len() == self.blocks, "incorrect block count");
        let mut inputs = Vec::with_capacity(p.n);
        for (name, pos) in decoded.inputs {
            let Some(CellKind::Switch(attach)) = cells.get(&pos) else {
                eyre::bail!("input {name} has no switch");
            };
            inputs.push((name, pos, *attach));
        }
        inputs.sort_by(|a, b| a.0.cmp(&b.0));
        let mut layout = ExactLayout {
            dim: DimSize(sx, sy, sz),
            cells,
            inputs,
            outputs: decoded.outputs,
            signals,
            delays: Default::default(),
        };
        layout.delays = layout.timing()?.outputs.into_iter().collect();
        Ok(layout)
    }
}

/// A picture of a layout (rows from the top `z`; one block of `y` columns per `x`).
pub(super) fn picture(p: &Prob, kinds: &[u8]) -> String {
    const NAMES: [&str; 17] =
        ["  .", "  S", "  D", " Tf", " Te", " Tw", " Ts", " Tn", " Re", " Rw", " Rs", " Rn", " Lf", " Le", " Lw", " Ls", " Ln"];
    let (sx, sy, sz) = p.size;
    let mut s = String::new();
    for z in (0..sz).rev() {
        s += &format!("z={z}:");
        for x in 0..sx {
            for y in 0..sy {
                s += NAMES[kinds[(x * sy + y) * sz + z] as usize];
            }
            if x + 1 < sx {
                s += "  |";
            }
        }
        s += "\n";
    }
    s
}

// ---------------------------------------------------------------- search tree

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum St {
    Open,
    Expanded,
    /// Refuted for the driver (`meas` infinite).
    Closed,
    /// `meas >= U`, or the node's air completion is a layout.
    Pruned,
}

/// One tree node. Children of an expanded node are contiguous (`first..first+kids`);
/// child `k` is the parent's assignment with `cell` restricted to group `mask`, then
/// propagated.
#[derive(Clone, Copy, Debug)]
pub(super) struct ANode {
    pub parent: u32,
    pub mask: u32,
    pub cert: u32,
    pub s4: u32,
    pub first: u32,
    pub cell: u16,
    pub kids: u8,
    pub why: Why,
    pub why_meas: Why,
    pub st: St,
}

struct Entry {
    lb: u32,
    depth: u32,
    seq: u64,
    id: u32,
    masks: Option<Box<[u32]>>,
}

impl PartialEq for Entry {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == COrd::Equal
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<COrd> {
        Some(self.cmp(o))
    }
}
impl Ord for Entry {
    /// Max-heap: least bound first, then deepest, then newest.
    fn cmp(&self, o: &Self) -> COrd {
        o.lb.cmp(&self.lb).then(self.depth.cmp(&o.depth)).then(self.seq.cmp(&o.seq))
    }
}

/// The shared incumbent.
pub(super) struct Inc {
    pub u: AtomicU32,
    pub best: Mutex<Option<Layout>>,
    /// `(t, blocks, source)` of every improvement.
    pub events: Mutex<Vec<(f64, usize, String)>>,
    pub t0: Instant,
    pub stop: AtomicBool,
    pub embed_sets: AtomicU64,
    pub embed_budget: AtomicU64,
    pub lns_rounds: AtomicU64,
}

impl Inc {
    fn offer(&self, l: Layout, src: &str) -> bool {
        let mut b = self.best.lock().unwrap();
        if b.as_ref().is_some_and(|x| x.blocks <= l.blocks) {
            return false;
        }
        self.u.store(l.blocks as u32, Ordering::SeqCst);
        self.events.lock().unwrap().push((self.t0.elapsed().as_secs_f64(), l.blocks, src.into()));
        *b = Some(l);
        true
    }
}

/// The result of one run.
pub(super) struct Report {
    /// Least `cert` over the open and pruned leaves, and `U`.
    pub l_cert: u32,
    pub l_s4: u32,
    pub l_meas: u32,
    pub u: Option<usize>,
    pub best: Option<Layout>,
    pub expanded: usize,
    pub nodes: usize,
    pub open: usize,
    pub closed: usize,
    pub pruned: usize,
    pub events: Vec<(f64, usize, String)>,
    pub secs: f64,
    /// The frontier is empty (`L_m = U`).
    pub finished: bool,
    pub tree: Vec<ANode>,
    /// Leaf counts by reason (closed and pruned, by `why_meas`).
    pub leaves: Vec<(Why, usize)>,
    pub embed_sets: u64,
    pub embed_budget: u64,
    pub lns_rounds: u64,
    /// `(t, L, L_s4, L_m, U)` at every log line.
    pub curve: Vec<(f64, u32, u32, u32, u32)>,
}

struct Expansion {
    id: u32,
    cell: usize,
    groups: Vec<u32>,
    kids: Vec<Kid>,
}

struct Kid {
    masks: Option<Vec<u32>>,
    eval: Eval,
}

/// Expand one node: branch cell and the children's evaluations.
fn expand(p: &Prob, o: &Opts, inc: &Inc, id: u32, m: &[u32], lb: u32) -> Expansion {
    let Some((cell, groups)) = p.pick(m, lb, o) else {
        return Expansion { id, cell: 0, groups: Vec::new(), kids: Vec::new() };
    };
    let kids = groups
        .iter()
        .map(|&g| {
            let mut c = m.to_vec();
            c[cell] &= g;
            if p.prop(&mut c) {
                return Kid { masks: None, eval: Eval::refuted(Why::Dead) };
            }
            let e = p.eval(&c, o, false);
            if let Some(l) = &e.layout {
                inc.offer(l.clone(), "tree");
            }
            Kid { masks: Some(c), eval: e }
        })
        .collect();
    Expansion { id, cell, groups, kids }
}

/// Least bound over the heap and the pruned leaves.
struct Mins {
    cert: u32,
    s4: u32,
    meas: u32,
}

/// Run the anytime optimizer. `log` receives one JSON line per interval.
#[cfg(test)]
pub(super) fn run(p: &Prob, o: &Opts, log: &mut dyn std::io::Write) -> Report {
    run_bounded(p, o, log, None, usize::MAX)
}

/// Start from a verified layout, if supplied. The node cap counts the root
/// (always allocated). Leave the entire split open if its children do not fit.
pub(super) fn run_bounded(
    p: &Prob,
    o: &Opts,
    log: &mut dyn std::io::Write,
    initial: Option<Layout>,
    max_nodes: usize,
) -> Report {
    let max_nodes = max_nodes.clamp(1, u32::MAX as usize);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(o.threads.max(1)).build().unwrap();
    let inc = Inc {
        u: AtomicU32::new(INF),
        best: Mutex::new(None),
        events: Mutex::new(Vec::new()),
        t0: Instant::now(),
        stop: AtomicBool::new(false),
        embed_sets: AtomicU64::new(0),
        embed_budget: AtomicU64::new(0),
        lns_rounds: AtomicU64::new(0),
    };
    if let Some(layout) = initial {
        inc.offer(layout, "synthesis");
    }
    #[cfg(test)]
    if o.seed_lib {
        for kinds in library_seeds(p) {
            if let Some(l) = validate(p, &kinds) {
                inc.offer(l, "library");
            }
        }
    }
    let mut tree: Vec<ANode> = Vec::new();
    let mut heap: BinaryHeap<Entry> = BinaryHeap::new();
    let mut seq = 0u64;
    let mut expanded = 0usize;
    let mut cached = 0usize;
    let mut leaves: HashMap<Why, usize> = HashMap::new();
    // Least bounds over the pruned leaves (permanent).
    let mut pruned = Mins { cert: INF, s4: INF, meas: INF };
    let mut curve = Vec::new();
    let (root_eval, root_masks) = {
        let mut m = vec![ALL; p.cells()];
        if p.prop(&mut m) {
            (Eval::refuted(Why::Dead), m)
        } else {
            (p.eval(&m, o, false), m)
        }
    };
    if let Some(l) = &root_eval.layout {
        inc.offer(l.clone(), "tree");
    }
    tree.push(ANode {
        parent: u32::MAX,
        mask: 0,
        cert: root_eval.cert,
        s4: root_eval.s4,
        first: 0,
        cell: 0,
        kids: 0,
        why: root_eval.why,
        why_meas: root_eval.why_meas,
        st: St::Open,
    });
    if root_eval.meas == INF {
        tree[0].st = St::Closed;
        pruned.cert = root_eval.cert;
        pruned.s4 = root_eval.s4;
    } else {
        heap.push(Entry { lb: root_eval.meas, depth: 0, seq, id: 0, masks: Some(root_masks.into_boxed_slice()) });
        cached += 1;
    }
    let mut last_log: Option<Instant> = None;
    let mut finished = false;
    let mut log_line = |tree: &[ANode], heap: &BinaryHeap<Entry>, pruned: &Mins, u: u32, expanded: usize, curve: &mut Vec<_>| {
        let t = inc.t0.elapsed().as_secs_f64();
        let l_meas = heap.peek().map_or(u, |e| e.lb.min(u)).min(pruned.meas);
        let (mut c, mut s) = (pruned.cert, pruned.s4);
        for e in heap.iter() {
            let a = &tree[e.id as usize];
            c = c.min(a.cert);
            s = s.min(a.s4);
        }
        let (c, s) = (c.min(u), s.min(u));
        curve.push((t, c, s, l_meas, u));
        let _ = writeln!(
            log,
            "{{\"t\":{t:.4},\"L\":{},\"L_s4\":{},\"L_m\":{},\"U\":{},\"open\":{},\"expanded\":{expanded},\"nodes\":{},\"embed_sets\":{},\"lns_rounds\":{}}}",
            fmt_b(c),
            fmt_b(s),
            fmt_b(l_meas),
            fmt_b(u),
            heap.len(),
            tree.len(),
            inc.embed_sets.load(Ordering::Relaxed),
            inc.lns_rounds.load(Ordering::Relaxed),
        );
    };
    std::thread::scope(|scope| {
        if o.embed {
            scope.spawn(|| embed_thread(p, &inc));
        }
        if o.lns {
            for k in 0..o.lns_threads as u64 {
                let (inc, o) = (&inc, Opts { seed: o.seed + k, ..*o });
                scope.spawn(move || lns_thread(p, &o, inc));
            }
        }
        let mut capped = false;
        loop {
            let u = inc.u.load(Ordering::SeqCst);
            // Prune the top while its bound reaches U.
            while heap.peek().is_some_and(|e| e.lb >= u) {
                let e = heap.pop().unwrap();
                if e.masks.is_some() {
                    cached -= 1;
                }
                let a = &mut tree[e.id as usize];
                a.st = St::Pruned;
                *leaves.entry(Why::Incumbent).or_default() += 1;
                pruned.cert = pruned.cert.min(a.cert);
                pruned.s4 = pruned.s4.min(a.s4);
            }
            let now = inc.t0.elapsed();
            let done = heap.is_empty();
            capped |= tree.len() >= max_nodes;
            if done || capped || now >= o.limit || last_log.is_none_or(|t| t.elapsed() >= o.log_every) {
                log_line(&tree, &heap, &pruned, u, expanded, &mut curve);
                last_log = Some(Instant::now());
            }
            if done {
                finished = true;
                break;
            }
            if capped || now >= o.limit {
                break;
            }
            if !o.tree {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            // A batch of the best entries.
            let mut batch = Vec::new();
            while batch.len() < o.batch.max(1).min(max_nodes - tree.len()) {
                match heap.pop() {
                    Some(e) if e.lb < u => {
                        if e.masks.is_some() {
                            cached -= 1;
                        }
                        batch.push(e)
                    }
                    Some(e) => {
                        heap.push(e);
                        break;
                    }
                    None => break,
                }
            }
            let paths: Vec<Option<Vec<(usize, u32)>>> = batch
                .iter()
                .map(|e| {
                    e.masks.is_none().then(|| {
                        let mut path = Vec::new();
                        let mut k = e.id;
                        while tree[k as usize].parent != u32::MAX {
                            let a = &tree[k as usize];
                            path.push((tree[a.parent as usize].cell as usize, a.mask));
                            k = a.parent;
                        }
                        path.reverse();
                        path
                    })
                })
                .collect();
            let exps: Vec<Expansion> = pool.install(|| {
                batch
                    .par_iter()
                    .zip(paths.par_iter())
                    .map(|(e, path)| {
                        let m: Vec<u32> = match (&e.masks, path) {
                            (Some(m), _) => m.to_vec(),
                            (None, Some(path)) => p.replay(path),
                            _ => unreachable!(),
                        };
                        expand(p, o, &inc, e.id, &m, e.lb)
                    })
                    .collect()
            });
            let u = inc.u.load(Ordering::SeqCst);
            for (x, e) in exps.into_iter().zip(batch) {
                if capped || x.kids.len() > max_nodes - tree.len() {
                    capped = true;
                    cached += usize::from(e.masks.is_some());
                    heap.push(e);
                    continue;
                }
                expanded += 1;
                let first = tree.len() as u32;
                if x.kids.is_empty() {
                    // Every cell decided: its evaluation already closed or pruned it.
                    let a = &mut tree[x.id as usize];
                    a.st = St::Pruned;
                    pruned.cert = pruned.cert.min(a.cert);
                    pruned.s4 = pruned.s4.min(a.s4);
                    pruned.meas = pruned.meas.min(e.lb);
                    continue;
                }
                {
                    let a = &mut tree[x.id as usize];
                    a.st = St::Expanded;
                    a.cell = x.cell as u16;
                    a.first = first;
                    a.kids = x.kids.len() as u8;
                }
                // A child's bounds are at least its parent's: every layout below the child is
                // below the parent. The certificate says the same with `cap` (`emit`), so `L`
                // never drops when a node is expanded.
                let (pc, ps) = (tree[x.id as usize].cert, tree[x.id as usize].s4);
                for (k, kid) in x.kids.into_iter().enumerate() {
                    let mut ev = kid.eval;
                    ev.cert = ev.cert.max(pc);
                    ev.s4 = ev.s4.max(ps).max(ev.cert);
                    ev.meas = ev.meas.max(e.lb).max(ev.s4);
                    let id = tree.len() as u32;
                    let lay = ev.layout.as_ref().is_some_and(|l| l.blocks as u32 <= ev.meas);
                    let st = if ev.meas == INF {
                        *leaves.entry(ev.why_meas).or_default() += 1;
                        St::Closed
                    } else if ev.meas >= u || lay {
                        *leaves.entry(if lay { Why::Layout } else { Why::Incumbent }).or_default() += 1;
                        St::Pruned
                    } else {
                        St::Open
                    };
                    if st != St::Open {
                        pruned.cert = pruned.cert.min(ev.cert);
                        pruned.s4 = pruned.s4.min(ev.s4);
                        pruned.meas = pruned.meas.min(ev.meas);
                    }
                    tree.push(ANode {
                        parent: x.id,
                        mask: x.groups[k],
                        cert: ev.cert,
                        s4: ev.s4,
                        first: 0,
                        cell: 0,
                        kids: 0,
                        why: ev.why,
                        why_meas: ev.why_meas,
                        st,
                    });
                    if st == St::Open {
                        seq += 1;
                        let masks = if cached < o.max_cached {
                            cached += 1;
                            kid.masks.map(|v| v.into_boxed_slice())
                        } else {
                            None
                        };
                        heap.push(Entry { lb: ev.meas, depth: e.depth + 1, seq, id, masks });
                    }
                }
            }
        }
        inc.stop.store(true, Ordering::SeqCst);
    });
    let u = inc.u.load(Ordering::SeqCst);
    let (t, l_cert, l_s4, l_meas, _) = *curve.last().unwrap();
    let _ = t;
    let mut lv: Vec<(Why, usize)> = leaves.into_iter().collect();
    lv.sort_by_key(|x| x.0.name());
    let best = inc.best.lock().unwrap().clone();
    let events = inc.events.lock().unwrap().clone();
    let _ = u;
    Report {
        l_cert,
        l_s4,
        l_meas,
        u: best.as_ref().map(|b| b.blocks),
        best,
        expanded,
        nodes: tree.len(),
        open: heap.len(),
        closed: tree.iter().filter(|a| a.st == St::Closed).count(),
        pruned: tree.iter().filter(|a| a.st == St::Pruned).count(),
        events,
        secs: inc.t0.elapsed().as_secs_f64(),
        finished,
        tree,
        leaves: lv,
        embed_sets: inc.embed_sets.load(Ordering::SeqCst),
        embed_budget: inc.embed_budget.load(Ordering::SeqCst),
        lns_rounds: inc.lns_rounds.load(Ordering::SeqCst),
        curve,
    }
}

fn fmt_b(x: u32) -> String {
    if x == INF {
        "null".into()
    } else {
        x.to_string()
    }
}

// ---------------------------------------------------------------- upper bounds

#[cfg(test)]
fn env_or<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The survivor embedder on a streaming merged class-network enumeration. Without
/// an incumbent, node sets with value `<= B` are embedded within `B + slack` blocks
/// as they are found, for `B = static + ANY_EMBED_UP` (default 0), then `B + 1`, ...
/// (an ascending start finds XOR2's first set sooner than a high one: measured); with
/// an incumbent, the enumeration restarts at `B = U - 1` and embeds within `U - 1`.
/// An exhausted enumeration at `U - 1` ends the thread.
fn embed_thread(p: &Prob, inc: &Inc) {
    let Some(cp) = ClassProblem::of_netlist(&p.sw.netlist, true) else { return };
    let gp = geo_bound::of_class_problem(&cp);
    // `ANY_EMBED_OPT=plain`: the plain merged network (more sets); default: the
    // support and interference counts of the lower-bound runs (fewer sets).
    #[cfg(test)]
    let (full, slack, mut up) = (
        !std::env::var("ANY_EMBED_OPT").is_ok_and(|v| v == "plain"),
        env_or("ANY_EMBED_SLACK", 2usize),
        env_or("ANY_EMBED_UP", 0usize),
    );
    #[cfg(not(test))]
    let (full, slack, mut up) = (true, 2usize, 0usize);
    let opt = geo_bound::Options {
        support: full,
        interference: full,
        torch_support: full,
        merged_rep_src: true,
        ..geo_bound::Options::default()
    };
    let dim = [p.size.0 as i32, p.size.1 as i32, p.size.2 as i32];
    while !inc.stop.load(Ordering::Relaxed) {
        let u0 = inc.u.load(Ordering::SeqCst);
        let (b, cap) = if u0 == INF {
            (p.static_lb as usize + up, p.static_lb as usize + up + slack)
        } else {
            (u0 as usize - 1, u0 as usize - 1)
        };
        if b < p.static_lb as usize {
            return;
        }
        inc.embed_budget.store(b as u64, Ordering::Relaxed);
        let mut seen: BTreeSet<Vec<geo_bound::Nd>> = BTreeSet::new();
        let mut restart = false;
        let st = geo_bound::node_sets_stream(&gp, opt, b, &inc.stop, |set, _v| {
            if inc.u.load(Ordering::SeqCst) != u0 {
                restart = true;
                return false;
            }
            if !seen.insert(set.to_vec()) {
                return true;
            }
            inc.embed_sets.fetch_add(1, Ordering::Relaxed);
            for first in 0..p.outs.len() {
                if cap < set.len() + p.n || inc.stop.load(Ordering::Relaxed) {
                    break;
                }
                let r = Embedder::new(&p.sw, true, set, dim, cap, 200_000).with_first_output(first).run();
                if let Some(g) = r.witness {
                    let kinds = kinds_of_grid(p.size, &g);
                    if let Some(l) = validate(p, &kinds) {
                        if inc.offer(l, "embed") {
                            restart = true;
                            return false;
                        }
                    }
                }
            }
            true
        });
        if restart {
            continue;
        }
        if st.aborted || u0 != INF {
            return;
        }
        // Exhausted without an incumbent: the next budget.
        up += 1;
    }
}

/// Large-neighbourhood search: free a random window of the incumbent (outside it,
/// a cell keeps its kind or becomes air) and search it depth-first for a layout
/// below `U`. Without an incumbent, randomized dives from the root.
fn lns_thread(p: &Prob, o: &Opts, inc: &Inc) {
    let mut rng = StdRng::seed_from_u64(o.seed);
    let (_, sy, sz) = p.size;
    let mut dive_budget = p.static_lb as usize + 4;
    // `ANY_LNS_R2`: share of radius-2 windows (default 0.3); `ANY_LNS_CAP`: nodes per window.
    #[cfg(test)]
    let (lns_r2, lns_cap) = (env_or("ANY_LNS_R2", 0.3), env_or("ANY_LNS_CAP", 20_000usize));
    #[cfg(not(test))]
    let (lns_r2, lns_cap) = (0.3, 20_000usize);
    while !inc.stop.load(Ordering::Relaxed) {
        let best = inc.best.lock().unwrap().clone();
        inc.lns_rounds.fetch_add(1, Ordering::Relaxed);
        let (masks, budget) = match &best {
            Some(b) => {
                let r: i32 = if rng.gen_bool(1.0 - lns_r2) { 1 } else { 2 };
                let c = rng.gen_range(0..p.cells());
                let (cx, cy, cz) = ((c / (sy * sz)) as i32, (c / sz % sy) as i32, (c % sz) as i32);
                let m: Vec<u32> = (0..p.cells())
                    .map(|i| {
                        let (x, y, z) = ((i / (sy * sz)) as i32, (i / sz % sy) as i32, (i % sz) as i32);
                        if (x - cx).abs() <= r && (y - cy).abs() <= r && (z - cz).abs() <= r {
                            ALL
                        } else {
                            AIR | 1 << b.kinds[i]
                        }
                    })
                    .collect();
                (m, b.blocks - 1)
            }
            None => {
                if rng.gen_bool(0.05) {
                    dive_budget = (dive_budget + 1).min(p.cells());
                }
                (vec![ALL; p.cells()], dive_budget)
            }
        };
        if let Some(l) = dfs(p, o, masks, budget, lns_cap, &mut rng, &inc.stop) {
            inc.offer(l, if best.is_some() { "lns" } else { "dive" });
        }
    }
}

/// Depth-first search for a layout within `budget` blocks below `masks`: non-air
/// groups first (in random order), the air completion checked at every node.
fn dfs(p: &Prob, o: &Opts, mut masks: Vec<u32>, budget: usize, cap: usize, rng: &mut StdRng, stop: &AtomicBool) -> Option<Layout> {
    if p.prop(&mut masks) {
        return None;
    }
    let lo = Opts { look: false, quota_supp: true, ..*o };
    let mut stack = vec![masks];
    let mut visits = 0;
    while let Some(m) = stack.pop() {
        visits += 1;
        if visits > cap || stop.load(Ordering::Relaxed) {
            return None;
        }
        let e = p.eval(&m, &lo, false);
        if let Some(l) = e.layout {
            if l.blocks <= budget {
                return Some(l);
            }
        }
        if e.meas as usize > budget {
            continue;
        }
        let Some((cell, mut groups)) = p.pick(&m, e.meas, &lo) else { continue };
        groups.shuffle(rng);
        // Air first on the stack: popped last.
        groups.sort_by_key(|&g| u8::from(g != AIR));
        for g in groups {
            let mut c = m.clone();
            c[cell] &= g;
            if !p.prop(&mut c) {
                stack.push(c);
            }
        }
    }
    None
}

/// The repository's verified witnesses for a warm start (`survivor_embed` tests,
/// `merged_xor14`), when the instance and box match.
#[cfg(test)]
fn library_seeds(p: &Prob) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for (name, dim, _, rows) in survivor_embed::tests::witnesses() {
        if name != p.name || dim != [p.size.0 as i32, p.size.1 as i32, p.size.2 as i32] {
            continue;
        }
        let g = survivor_embed::tests::grid_of(dim, &rows);
        out.push(kinds_of_grid(p.size, &g));
    }
    // `ANY_SEED_FILE`: one witness per line, `{"cells": [[x, y, z, kind], ...], ...}`
    // (the bench's `WITNESS` lines), for this instance's box.
    if let Ok(text) = std::env::var("ANY_SEED_FILE").and_then(|f| std::fs::read_to_string(f).map_err(|_| std::env::VarError::NotPresent)) {
        for line in text.lines() {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim_start_matches("WITNESS ")) else { continue };
            let mut k = vec![0u8; p.cells()];
            let (_, sy, sz) = p.size;
            let mut ok = true;
            for c in v["cells"].as_array().into_iter().flatten() {
                let c: Vec<usize> = c.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                let i = (c[0] * sy + c[1]) * sz + c[2];
                ok &= c[0] < p.size.0 && c[1] < sy && c[2] < sz;
                if ok {
                    k[i] = c[3] as u8;
                }
            }
            if ok {
                out.push(k);
            }
        }
    }
    if p.name == "xor2" && p.size == (2, 6, 4) {
        let g = survivor_embed::tests::grid_of([2, 3, 4], &super::merged_xor14::layout());
        let small = kinds_of_grid((2, 3, 4), &g);
        let mut k = vec![0u8; p.cells()];
        for x in 0..2 {
            for y in 0..3 {
                for z in 0..4 {
                    k[(x * 6 + y) * 4 + z] = small[(x * 3 + y) * 4 + z];
                }
            }
        }
        out.push(k);
    }
    out
}

/// The benchmark instances.
#[cfg(test)]
pub(super) fn instance(name: &str) -> Prob {
    match name {
        "nand2" => Prob::new(name, (2, 4, 3), &[("out", "~(a&b)")]),
        "and2" => Prob::new(name, (2, 4, 3), &[("out", "a&b")]),
        "xor2" => Prob::new(name, (2, 6, 4), &[("out", "a^b")]),
        "mux" => Prob::new(name, (3, 6, 4), &[("out", "(a&~s)|(b&s)")]),
        "half_adder" => Prob::new(name, (3, 6, 4), &[("s", "a^b"), ("c", "a&b")]),
        "inverter" => Prob::new(name, (1, 3, 2), &[("out", "~a")]),
        _ => panic!("unknown instance {name}"),
    }
}

#[cfg(test)]
pub(super) fn out_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/anytime")
}

// ---------------------------------------------------------------- certificate

#[cfg(test)]
pub(super) fn emit(p: &Prob, r: &Report, path: &Path, max_depth: usize) -> Option<u32> {
    try_emit(p, r, path, max_depth).unwrap()
}

/// Write the tree as `anytime-search-tree/1` (Track A, `SearchAnytime.checkMin`):
/// expanded nodes become split chains with `fix` wherever propagation changes the
/// assignment, refuted leaves their S3 leaf, every other leaf (open, pruned, closed
/// by an S4 or measured-only bound) a `sem` leaf when its certified bound is the
/// semantic `F + 1`, else `{"leaf":"open"}` (Lean recomputes `lb`). With a witness.
///
/// Every expanded node is wrapped as `{"cap":v,"child":chain}` (with `"states"` when
/// `v` comes from the semantic leaf), `v` the node's own Lean bound (`lean_cap`). The
/// checker then values the node `max(v, min over children)`, so expanding a node never
/// lowers the certified `L` (`SearchAnytime.expand_cap`): without `cap`, `expand_mono`
/// only keeps `L` when the children's value is at least the leaf's, which a child's
/// recomputed `lb` need not be.
///
/// Returns the `L` the checker should compute for `n <= 2`; `None` for 3 inputs, whose
/// Lean `lb` (fuel 2) exact-core cannot reproduce (its `block_bound_supp` covers `n <= 2`).
/// `max_depth`: expanded nodes at this depth are written as leaves (a truncation; the
/// checker's `L` is then at most the full tree's, and still a valid lower bound).
pub(super) fn try_emit(p: &Prob, r: &Report, path: &Path, max_depth: usize) -> std::io::Result<Option<u32>> {
    let (sx, sy, sz) = p.size;
    let mut nodes: Vec<String> = Vec::new();
    let mut root_masks = vec![ALL; p.cells()];
    let value = emit_node(p, &r.tree, 0, &mut root_masks, &mut nodes, max_depth);
    let root = nodes.len() - 1;
    let mut s = String::with_capacity(nodes.iter().map(|x| x.len() + 1).sum::<usize>() + 1024);
    let outs: Vec<String> = p.outs.iter().map(|o| o.to_string()).collect();
    write!(
        s,
        "{{\"format\":\"anytime-search-tree/1\",\"box\":[{sx},{sy},{sz}],\"inputs\":{},\"outputs\":[{}],\"fuel\":{},\"nodes\":[",
        p.n,
        outs.join(","),
        emit_fuel(p)
    )
    .unwrap();
    s.push_str(&nodes.join(","));
    write!(s, "],\"lemmas\":[],\"root\":{root}").unwrap();
    if let Some(b) = &r.best {
        let cells: Vec<String> = (0..p.cells())
            .filter(|&i| b.kinds[i] != 0)
            .map(|i| {
                let (x, y, z) = p.pos(i);
                format!("[{x},{y},{z},{}]", b.kinds[i])
            })
            .collect();
        let sigma: Vec<String> = b.sigma.iter().map(|x| x.to_string()).collect();
        write!(
            s,
            ",\"witness\":{{\"cells\":[{}],\"sigma\":[{}],\"blocks\":{},\"pins\":\"{}\"}}",
            cells.join(","),
            sigma.join(","),
            b.blocks,
            if b.phi_pins { "phi" } else { "any" }
        )
        .unwrap();
    }
    s.push('}');
    std::fs::write(path, s)?;
    Ok((p.n <= 2).then_some(value))
}

/// The checker's `minGatesUpTo` fuel: 6 (S3's) for `n <= 2`. For 3 inputs the checker
/// computes `quotaPre`/`blockBoundSupp` once per certificate (`mkCtx`), and that cost
/// grows fast with the fuel (measured on MUX 3x6x4, compiled `anytime-check`: fuel 2
/// gives `lb` 10 in 7.9 s, fuel 3 gives 12, the Rust 3-input value, in 180 s; fuel 4 and 6 also 12, 257 s and
/// 260 s). Default 2;
/// `ANY_EMIT_FUEL=3` buys the Rust value at three minutes per check.
fn emit_fuel(p: &Prob) -> u32 {
    if p.n <= 2 {
        return FUEL;
    }
    #[cfg(test)]
    let fuel = env_or("ANY_EMIT_FUEL", 2);
    #[cfg(not(test))]
    let fuel = 2;
    fuel
}

/// Lean's `lbA` at a propagated assignment, for `n <= 2` (there `static_lb` and `quota`
/// are exact-core's `block_bound_supp` / `min_gates` at fuel 6, the checker's values). For
/// 3 inputs the forced-cell count `F`, which is at most `lbA`.
fn lean_lb(p: &Prob, m: &[u32]) -> u32 {
    let forced = m.iter().filter(|&&x| x & AIR == 0).count();
    if p.n == 0 || p.n > 2 {
        return forced as u32;
    }
    let Some((nn, wq)) = p.quota else { return forced as u32 };
    let ov = |k: u32| m.iter().filter(|&&x| x & AIR == 0 && x & k != 0).count();
    let (o_l, o_t, o_s, o_w) = (ov(SWITCH), ov(TORCH), ov(SOLID), ov(WIRE));
    let val = |ql: usize, qt: usize, qs: usize, qw: usize| {
        forced + ql.saturating_sub(o_l) + qt.saturating_sub(o_t) + qs.saturating_sub(o_s) + qw.saturating_sub(o_w)
    };
    let q = val(p.n, nn, nn.max(1), wq).min(val(p.n, nn + 1, nn + 1, 0)) as u32;
    (forced as u32).max(q).max(p.static_lb)
}

/// The air completion of `m` when it is refuted with an undecided cell: Lean's `semV`
/// value `max(F + 1, lbA)` (as far as `lean_lb` knows it) and the state hints.
fn air_sem(p: &Prob, m: &[u32]) -> Option<(u32, String)> {
    let mut decided = true;
    let kinds: Option<Vec<u8>> = m
        .iter()
        .map(|&x| match s3_sem::single(x) {
            Some(k) => Some(k),
            None if x & AIR != 0 => {
                decided = false;
                Some(0)
            }
            None => None,
        })
        .collect();
    let kinds = kinds?;
    if decided {
        return None;
    }
    let w = s3_sem::World { size: p.size, kinds: &kinds };
    if !w.refuted(p.n, &p.outs) {
        return None;
    }
    let forced = m.iter().filter(|&&x| x & AIR == 0).count() as u32;
    let st = w.hints_json(p.n, &p.outs)?;
    Some(((forced + 1).max(lean_lb(p, m)), st))
}

/// The `cap` of an expanded node at its propagated assignment `m`: `(v, states)`.
fn lean_cap(p: &Prob, m: &[u32]) -> (u32, Option<String>) {
    let lb = lean_lb(p, m);
    match air_sem(p, m) {
        Some((v, st)) if v > lb => (v, Some(st)),
        _ => (lb, None),
    }
}

/// Emit the subtree of node `k` at the unpropagated assignment `pre` (children
/// first); returns the value the checker computes for it (for `n <= 2`).
fn emit_node(p: &Prob, tree: &[ANode], k: usize, pre: &mut Vec<u32>, out: &mut Vec<String>, depth: usize) -> u32 {
    let a = tree[k];
    let mut m = pre.clone();
    if p.prop(&mut m) {
        out.push("{\"leaf\":\"dead\"}".into());
        return INF;
    }
    let (inner, value) = match a.st {
        St::Expanded if depth > 0 => {
            let kids: Vec<usize> = (a.first as usize..a.first as usize + a.kids as usize).collect();
            let cell = a.cell as usize;
            let (chain, v) = emit_chain(p, tree, &m, cell, &kids, out, depth - 1);
            let (cap, st) = lean_cap(p, &m);
            match st {
                Some(st) => out.push(format!("{{\"cap\":{cap},\"states\":{st},\"child\":{chain}}}")),
                None => out.push(format!("{{\"cap\":{cap},\"child\":{chain}}}")),
            }
            (out.len() - 1, v.max(cap))
        }
        _ => emit_leaf(p, &a, &m, out),
    };
    if m != *pre {
        out.push(format!("{{\"fix\":{inner}}}"));
    }
    value
}

/// Split chain over the children of an expanded node (groups in order).
fn emit_chain(p: &Prob, tree: &[ANode], m: &[u32], cell: usize, kids: &[usize], out: &mut Vec<String>, depth: usize) -> (usize, u32) {
    let g = tree[kids[0]].mask;
    let mut yes = m.to_vec();
    yes[cell] &= g;
    let vy = emit_node(p, tree, kids[0], &mut yes, out, depth);
    let iy = out.len() - 1;
    if kids.len() == 1 {
        return (iy, vy);
    }
    let mut no = m.to_vec();
    no[cell] &= !g;
    let (ino, vno) = if kids.len() == 2 {
        let v = emit_node(p, tree, kids[1], &mut no, out, depth);
        (out.len() - 1, v)
    } else {
        emit_chain(p, tree, &no, cell, &kids[1..], out, depth)
    };
    let (x, y, z) = p.pos(cell);
    out.push(format!("{{\"split\":[{x},{y},{z}],\"mask\":{g},\"yes\":{iy},\"no\":{ino}}}"));
    (out.len() - 1, vy.min(vno))
}

/// A leaf at the propagated assignment `m`; its value is the checker's (`n <= 2`).
fn emit_leaf(p: &Prob, a: &ANode, m: &[u32], out: &mut Vec<String>) -> (usize, u32) {
    let s = match a.why {
        Why::Dead => ("{\"leaf\":\"dead\"}".to_string(), INF),
        Why::Levers => ("{\"leaf\":\"levers\"}".to_string(), INF),
        Why::NoOut => ("{\"leaf\":\"noOut\"}".to_string(), INF),
        Why::NoTorch => {
            let (k, x, y) = p.nonmono.unwrap();
            (format!("{{\"leaf\":\"noTorch\",\"out\":{k},\"x\":{x},\"y\":{y}}}"), INF)
        }
        Why::Sem => {
            let kinds: Vec<u8> = m.iter().map(|&x| s3_sem::single(x).unwrap_or(0)).collect();
            let w = s3_sem::World { size: p.size, kinds: &kinds };
            let st = w.hints_json(p.n, &p.outs).unwrap_or_else(|| "[]".into());
            let forced = m.iter().filter(|&&x| x & AIR == 0).count() as u32;
            let decided = m.iter().all(|&x| s3_sem::single(x).is_some());
            (format!("{{\"leaf\":\"sem\",\"states\":{st}}}"), if decided { INF } else { (forced + 1).max(lean_lb(p, m)) })
        }
        _ => ("{\"leaf\":\"open\"}".to_string(), lean_lb(p, m)),
    };
    out.push(s.0);
    (out.len() - 1, s.1)
}

/// Run `lake exe anytime-check` on a certificate: `(accepted, L line, U line, output)`.
#[cfg(test)]
pub(super) fn check(path: &Path) -> Option<(bool, String, String, String)> {
    let lean = std::env::var("ANYTIME_CHECK").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("formal/.lake/build/bin/anytime-check")
    });
    if !lean.exists() {
        return None;
    }
    let o = std::process::Command::new(&lean).arg(path).output().ok()?;
    let text = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    let line = |k: &str| text.lines().find(|l| l.starts_with(k)).unwrap_or("").to_string();
    Some((o.status.success(), line("L="), line("U="), text))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kind conversions round-trip and the library witnesses validate.
    #[test]
    fn anytime_validate_library() {
        for name in ["xor2", "mux", "half_adder"] {
            let p = instance(name);
            let seeds = library_seeds(&p);
            assert!(!seeds.is_empty(), "{name}");
            for k in seeds {
                let g = grid_of_kinds(p.size, &k);
                assert_eq!(kinds_of_grid(p.size, &g), k);
                let l = validate(&p, &k).unwrap_or_else(|| panic!("{name}\n{}", picture(&p, &k)));
                println!("{name} {} blocks phiPins={}\n{}", l.blocks, l.phi_pins, picture(&p, &k));
            }
        }
    }

    /// MUX 3x6x4 in 14 blocks, levers on the horizontal boundary (`Spec phiPins`): found
    /// by LNS from the 17-block library witness (`docs/anytime_driver.md` 3.2). It passes
    /// `validate` (S0 twin, `GateAcyclic`, Rust simulator); `anytime-check` accepts it as a
    /// `specWitOk` witness. Lean: `Spec.mux14_spec` and `Spec.mux14_phiAdm_merged`
    /// (`SpecIntervals.lean`, a free-pin merged-Φ solution).
    #[test]
    fn anytime_mux14_witness() {
        let p = instance("mux");
        let cells = [
            (0, 0, 0, 1), (0, 0, 1, 2), (0, 1, 0, 6), (0, 1, 1, 7), (0, 1, 2, 13), (0, 2, 1, 1), (0, 2, 2, 2),
            (0, 3, 1, 15), (1, 0, 1, 4), (1, 0, 2, 7), (1, 1, 2, 1), (2, 0, 1, 1), (2, 0, 2, 2), (2, 1, 1, 15),
        ];
        let mut k = vec![0u8; p.cells()];
        for (x, y, z, c) in cells {
            k[(x * 6 + y) * 4 + z] = c;
        }
        let l = validate(&p, &k).expect("a verified layout");
        assert_eq!(l.blocks, 14);
        assert!(l.phi_pins);
        println!("{}", picture(&p, &k));
    }

    /// A short run on NAND2 2x4x3 keeps `L <= U` and validates its incumbent; the
    /// emitted certificate's leaf minimum is the driver's `L`.
    #[test]
    fn anytime_nand2_short() {
        let p = instance("nand2");
        let o = Opts { limit: Duration::from_millis(1500), threads: 4, embed: false, ..Opts::default() };
        let r = run(&p, &o, &mut std::io::sink());
        assert!(r.l_cert >= p.static_lb);
        if let Some(b) = &r.best {
            assert!(validate(&p, &b.kinds).is_some());
            assert!(r.l_cert as usize <= b.blocks);
        }
        println!("L={} U={:?} expanded={} events={:?}", r.l_cert, r.u, r.expanded, r.events);
        std::fs::create_dir_all(out_dir()).unwrap();
        let path = out_dir().join("nand2-unit.json");
        let v = emit(&p, &r, &path, usize::MAX).unwrap();
        assert_eq!(v.min(r.u.map_or(INF, |u| u as u32)), r.l_cert);
    }

    /// Measurement: `ANY_INST=xor2[,mux] ANY_SECS=60 [ANY_TAG=..] [ANY_S4=1 (or ANY_REACH=1,
    /// ANY_COMP=1) ANY_NO_SEM=1 ANY_NO_QUOTA=1 ANY_NO_STATIC=1 ANY_SUPP=1 ANY_NO_EMBED=1 ANY_NO_LNS=1
    /// ANY_LIB=1 ANY_MINDOM=1 ANY_THREADS=8 ANY_EMIT=1 ANY_CHECK=1]` writes
    /// `target/anytime/<inst>-<tag>.jsonl` (the curve) and a summary line `ANYTIME ...`;
    /// with `ANY_EMIT=1` also the certificate `<inst>-<tag>.json`, checked with
    /// `anytime-check` when `ANY_CHECK=1`.
    #[test]
    #[ignore = "measurement"]
    fn anytime_bench() {
        let flag = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        let names: String = env_or("ANY_INST", "nand2".to_string());
        for name in names.split(',') {
            let p = instance(name);
            let o = Opts {
                static_: !flag("ANY_NO_STATIC"),
                quota: !flag("ANY_NO_QUOTA"),
                reach: flag("ANY_S4") || flag("ANY_REACH"),
                sem: !flag("ANY_NO_SEM"),
                comp: flag("ANY_S4") || flag("ANY_COMP"),
                quota_supp: flag("ANY_SUPP"),
                look: !flag("ANY_MINDOM"),
                threads: env_or("ANY_THREADS", 8),
                batch: env_or("ANY_BATCH", 64),
                limit: Duration::from_secs_f64(env_or("ANY_SECS", 10.0)),
                log_every: Duration::from_millis(env_or("ANY_LOG_MS", 100)),
                embed: !flag("ANY_NO_EMBED"),
                lns: !flag("ANY_NO_LNS"),
                seed_lib: flag("ANY_LIB"),
                seed: env_or("ANY_SEED", 1),
                max_cached: env_or("ANY_MAX_CACHED", 2_000_000),
                lns_threads: env_or("ANY_LNS_THREADS", 1),
                tree: !flag("ANY_NO_TREE"),
            };
            let tag: String = env_or("ANY_TAG", "run".to_string());
            std::fs::create_dir_all(out_dir()).unwrap();
            let path = out_dir().join(format!("{name}-{tag}.jsonl"));
            let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
            let r = run(&p, &o, &mut f);
            drop(f);
            let at = |s: f64| {
                r.curve
                    .iter()
                    .filter(|c| c.0 <= s)
                    .next_back()
                    .map(|c| format!("[{},{},{},{}]", fmt_b(c.1), fmt_b(c.2), fmt_b(c.3), fmt_b(c.4)))
                    .unwrap_or_default()
            };
            println!(
                "ANYTIME {name} {:?} tag={tag} static={} lean_static={} L={} L_s4={} L_m={} U={:?} finished={} expanded={} nodes={} open={} closed={} pruned={} embed_sets={} embed_budget={} lns_rounds={} secs={:.2} at1={} at10={} at60={} leaves={:?}",
                p.size,
                p.static_lb,
                p.static_lean,
                fmt_b(r.l_cert),
                fmt_b(r.l_s4),
                fmt_b(r.l_meas),
                r.u,
                r.finished,
                r.expanded,
                r.nodes,
                r.open,
                r.closed,
                r.pruned,
                r.embed_sets,
                r.embed_budget,
                r.lns_rounds,
                r.secs,
                at(1.0),
                at(10.0),
                at(60.0),
                r.leaves.iter().map(|(w, c)| format!("{}={c}", w.name())).collect::<Vec<_>>()
            );
            println!("EVENTS {:?}", r.events);
            let mut last = (0, 0, 0, 0);
            let mut steps = Vec::new();
            for c in &r.curve {
                if (c.1, c.2, c.3, c.4) != last {
                    last = (c.1, c.2, c.3, c.4);
                    steps.push(format!("{:.3}:[{},{},{},{}]", c.0, fmt_b(c.1), fmt_b(c.2), fmt_b(c.3), fmt_b(c.4)));
                }
            }
            println!("STEPS {}", steps.join(" "));
            if let Some(b) = &r.best {
                let cells: Vec<String> = (0..p.cells())
                    .filter(|&i| b.kinds[i] != 0)
                    .map(|i| {
                        let (x, y, z) = p.pos(i);
                        format!("[{x},{y},{z},{}]", b.kinds[i])
                    })
                    .collect();
                println!("WITNESS {{\"cells\":[{}],\"sigma\":{:?},\"blocks\":{}}}", cells.join(","), b.sigma, b.blocks);
                println!("BEST {} blocks phiPins={} sigma={:?}\n{}", b.blocks, b.phi_pins, b.sigma, picture(&p, &b.kinds));
            }
            if flag("ANY_EMIT") {
                let path = out_dir().join(format!("{name}-{tag}.json"));
                let t = Instant::now();
                let v = emit(&p, &r, &path, env_or("ANY_EMIT_DEPTH", usize::MAX));
                let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                println!(
                    "EMITTED {} root={} L_expected={} bytes={size} write={:.2}s",
                    path.display(),
                    v.map_or("unknown (3 inputs)".into(), fmt_b),
                    v.map_or("unknown (3 inputs)".into(), |v| fmt_b(v.min(r.u.map_or(INF, |u| u as u32)))),
                    t.elapsed().as_secs_f64()
                );
                if flag("ANY_CHECK") {
                    let t = Instant::now();
                    match check(&path) {
                        Some((ok, l, u, text)) => println!(
                            "CHECKED accepted={ok} {l} {u} wall={:.2}s\n{}",
                            t.elapsed().as_secs_f64(),
                            text.lines().filter(|x| x.contains("anytime-check") || x.contains("REJECTED")).collect::<Vec<_>>().join("\n")
                        ),
                        None => println!("CHECKED no checker"),
                    }
                }
            }
        }
    }
}
