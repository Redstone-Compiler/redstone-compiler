//! Track S1 emitter (`docs/exact_core_aeneas.md`): the S0 search of
//! `fast_opt_s0.rs` rebuilt on the pure crate `exact-core`, whose functions
//! Aeneas translates to Lean (`formal-aeneas/ExactCore.lean`) and which
//! `formal-aeneas/AeneasBridge/` proves equal to the Lean twin the checker runs
//! (`formal/RedstoneFormal/SearchCore.lean`).
//!
//! Differences from S0:
//!
//! * the partial assignment is `exact-core`'s list of cell masks, and the two
//!   propagators (support, attachment) run over the whole box to a fixpoint
//!   with `exact_core::propagate` (proved equal to `Search.Core.propagate` and
//!   sound, `rust_propagate_sound`), recorded as one `fix` node (or a `dead`
//!   leaf) instead of one `prop` node per step;
//! * the root `bound` leaf uses `exact_core::block_bound_supp` instead of
//!   `block_bound.rs`. Its equality with Lean `blockBoundSupp` is not proved
//!   (only tested); the checker evaluates the Lean function itself, so a
//!   mismatch could only make it reject a tree.
//!
//! The trees have format `s1-search-tree/1` and are checked by
//! `lake exe search-check` with `Search.Core.checkS1` (`checkS1_sound`).
//! The search itself (split order, leaves tried) is the unverified driver.

use std::path::PathBuf;
use std::time::Instant;

use exact_core::{block_bound_supp, fix_fuel, propagate, ALL};
use serde_json::{json, Value};

const AIR: u32 = 1;
const SOLID: u32 = 2;
const DUST: u32 = 1 << 2;
const TORCH: u32 = 0xF8;
const REPEATER: u32 = 0xF00;
const SWITCH: u32 = 0x1F000;
const OUT: u32 = 0xFFC;
/// Kind groups a split separates, in split order (as S0).
const GROUPS: [u32; 6] = [AIR, SWITCH, TORCH, SOLID, DUST, REPEATER];
/// Fuel of the `bound` leaf.
const BOUND_FUEL: u32 = 6;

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

    fn pos(&self, i: usize) -> Value {
        let (_, sy, sz) = self.size;
        json!([i / (sy * sz), i / sz % sy, i % sz])
    }

    /// A witness `(k, x, y)` for the `noTorch` leaf.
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    /// The `bound` leaf is allowed at the root.
    Bound,
    /// Splits, propagation and the counting leaves only.
    Search,
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct Stats {
    pub split: usize,
    pub fix: usize,
    pub dead: usize,
    pub budget: usize,
    pub levers: usize,
    pub no_out: usize,
    pub no_torch: usize,
    pub bound: usize,
}

struct Emitter<'a> {
    inst: &'a Instance,
    budget: usize,
    witness: Option<(usize, u64, u64)>,
    nodes: Vec<Value>,
    depth: usize,
    max_depth: usize,
    stats: Stats,
    /// Give up past this many nodes.
    cap: usize,
}

impl Emitter<'_> {
    fn push(&mut self, node: Value) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn count(masks: &[u32], f: impl Fn(u32) -> bool) -> usize {
        masks.iter().filter(|&&m| f(m)).count()
    }

    /// The first counting leaf that closes `masks` (already propagated).
    fn leaf(&mut self, masks: &[u32]) -> Option<Value> {
        if Self::count(masks, |m| m & AIR == 0) > self.budget {
            self.stats.budget += 1;
            return Some(json!({"leaf": "budget"}));
        }
        if Self::count(masks, |m| m & SWITCH != 0) < self.inst.n {
            self.stats.levers += 1;
            return Some(json!({"leaf": "levers"}));
        }
        if !self.inst.outs.is_empty() && Self::count(masks, |m| m & OUT != 0) == 0 {
            self.stats.no_out += 1;
            return Some(json!({"leaf": "noOut"}));
        }
        if let Some((k, x, y)) = self.witness {
            if Self::count(masks, |m| m & TORCH != 0) == 0 {
                self.stats.no_torch += 1;
                return Some(json!({"leaf": "noTorch", "out": k, "x": x, "y": y}));
            }
        }
        None
    }

    /// A tree refuting every extension of `masks`, or `None`.
    fn solve(&mut self, mut masks: Vec<u32>) -> Option<usize> {
        if self.nodes.len() > self.cap {
            return None;
        }
        self.depth += 1;
        self.max_depth = self.max_depth.max(self.depth);
        let (sx, sy, sz) = self.inst.size;
        let before = masks.clone();
        let fuel = fix_fuel(masks.len());
        let dead = propagate(sx, sy, sz, &mut masks, fuel);
        let root = if dead {
            self.stats.dead += 1;
            Some(self.push(json!({"leaf": "dead"})))
        } else {
            let inner = match self.leaf(&masks) {
                Some(leaf) => Some(self.push(leaf)),
                None => self.branch(masks.clone()),
            };
            match inner {
                Some(t) if masks != before => {
                    self.stats.fix += 1;
                    Some(self.push(json!({"fix": t})))
                }
                other => other,
            }
        };
        self.depth -= 1;
        root
    }

    fn branch(&mut self, masks: Vec<u32>) -> Option<usize> {
        let (i, groups) = (0..masks.len()).find_map(|i| {
            let groups: Vec<u32> = GROUPS.into_iter().filter(|g| masks[i] & g != 0).collect();
            (groups.len() > 1).then_some((i, groups))
        })?;
        self.split_chain(masks, i, &groups)
    }

    fn split_chain(&mut self, masks: Vec<u32>, i: usize, groups: &[u32]) -> Option<usize> {
        if groups.len() == 1 {
            return self.solve(masks);
        }
        let mut yes = masks.clone();
        yes[i] &= groups[0];
        let yes = self.solve(yes)?;
        let mut no = masks;
        no[i] &= ALL ^ groups[0];
        let no = self.split_chain(no, i, &groups[1..])?;
        self.stats.split += 1;
        let cell = self.inst.pos(i);
        Some(self.push(json!({"split": cell, "mask": groups[0], "yes": yes, "no": no})))
    }
}

pub(super) struct Emitted {
    pub nodes: Vec<Value>,
    pub depth: usize,
    pub stats: Stats,
}

/// Emit an S1 tree for `inst` at `budget`; the root is the last node.
pub(super) fn emit(inst: &Instance, budget: usize, mode: Mode, cap: usize) -> Option<Emitted> {
    let mut e = Emitter {
        inst,
        budget,
        witness: inst.non_monotone(),
        nodes: Vec::new(),
        depth: 0,
        max_depth: 0,
        stats: Stats::default(),
        cap,
    };
    if mode == Mode::Bound && inst.n >= 1 {
        let fs: Vec<u32> = inst.outs.iter().map(|&f| f as u32).collect();
        let bound = block_bound_supp(inst.n as u32, &fs, BOUND_FUEL) as usize;
        if bound > budget {
            e.stats.bound += 1;
            e.push(json!({"leaf": "bound", "fuel": BOUND_FUEL}));
            return Some(Emitted { nodes: e.nodes, depth: 1, stats: e.stats });
        }
    }
    e.solve(vec![ALL; inst.cells()])?;
    Some(Emitted { nodes: e.nodes, depth: e.max_depth, stats: e.stats })
}

pub(super) fn tree_json(inst: &Instance, budget: usize, nodes: &[Value]) -> Value {
    json!({
        "format": "s1-search-tree/1",
        "box": [inst.size.0, inst.size.1, inst.size.2],
        "inputs": inst.n,
        "outputs": inst.outs,
        "budget": budget,
        "nodes": nodes,
    })
}

fn out_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/search-trees")
}

/// The S0 instances (inverter 1x3x2, NOR2 1x4x2 and 2x5x3) at budget opt − 1,
/// in both modes, with exact-core propagation. `S1_BIG=1` adds OR/AND/NAND
/// 2x4x3 in search mode (node cap `S1_CAP`, default 20M).
#[test]
fn fast_opt_s1_emit_trees() {
    let inverter = Instance { size: (1, 3, 2), n: 1, outs: vec![0b01] };
    let nor = Instance { size: (1, 4, 2), n: 2, outs: vec![0b0001] };
    let nor_big = Instance { size: (2, 5, 3), n: 2, outs: vec![0b0001] };
    let or = Instance { size: (2, 4, 3), n: 2, outs: vec![0b1110] };
    let and = Instance { size: (2, 4, 3), n: 2, outs: vec![0b1000] };
    let nand = Instance { size: (2, 4, 3), n: 2, outs: vec![0b0111] };
    let mut cases = vec![
        ("inverter-1x3x2", &inverter, 2, Mode::Bound),
        ("inverter-1x3x2", &inverter, 2, Mode::Search),
        ("nor2-1x4x2", &nor, 3, Mode::Bound),
        ("nor2-1x4x2", &nor, 3, Mode::Search),
        ("nor2-2x5x3", &nor_big, 3, Mode::Bound),
        ("nor2-2x5x3", &nor_big, 3, Mode::Search),
        ("or2-2x4x3", &or, 3, Mode::Bound),
        ("and2-2x4x3", &and, 8, Mode::Bound),
        ("nand2-2x4x3", &nand, 7, Mode::Bound),
    ];
    if std::env::var("S1_BIG").is_ok() {
        cases.push(("or2-2x4x3", &or, 3, Mode::Search));
        cases.push(("nand2-2x4x3", &nand, 7, Mode::Search));
        cases.push(("and2-2x4x3", &and, 8, Mode::Search));
    }
    let cap: usize = std::env::var("S1_CAP").ok().and_then(|s| s.parse().ok()).unwrap_or(20_000_000);
    let dir = out_dir();
    std::fs::create_dir_all(&dir).unwrap();
    for (name, inst, budget, mode) in cases {
        let mode_name = if mode == Mode::Bound { "bound" } else { "search" };
        let t0 = Instant::now();
        let Some(out) = emit(inst, budget, mode, cap) else {
            println!(
                "{}",
                json!({"case": name, "mode": mode_name, "budget": budget, "tree": null,
                       "emit_s": t0.elapsed().as_secs_f64(), "cap": cap})
            );
            continue;
        };
        let secs = t0.elapsed().as_secs_f64();
        let path = dir.join(format!("s1-{name}-{mode_name}-b{budget}.json"));
        std::fs::write(&path, serde_json::to_string(&tree_json(inst, budget, &out.nodes)).unwrap())
            .unwrap();
        println!(
            "{}",
            json!({"case": name, "mode": mode_name, "budget": budget, "nodes": out.nodes.len(),
                   "depth": out.depth, "emit_s": secs, "stats": format!("{:?}", out.stats)})
        );
    }
}

/// No tree at the optimum: the inverter needs 3 blocks.
#[test]
fn fast_opt_s1_no_tree_at_optimum() {
    let inverter = Instance { size: (1, 3, 2), n: 1, outs: vec![0b01] };
    assert!(emit(&inverter, 3, Mode::Bound, usize::MAX).is_none());
    assert!(emit(&inverter, 3, Mode::Search, usize::MAX).is_none());
}

/// `exact_core::block_bound_supp` agrees with `block_bound.rs` (the older
/// unverified mirror of `blockBoundSupp`) on every one- and two-input function
/// and every pair of two-input functions.
#[test]
fn fast_opt_s1_bound_matches_block_bound() {
    use super::block_bound::block_bound;
    for f in 0..4u64 {
        let old = block_bound(1, &[f], 6, 1_000_000);
        assert!(old.complete);
        assert_eq!(block_bound_supp(1, &[f as u32], 6) as usize, old.value, "n=1 f={f}");
    }
    for f in 0..16u64 {
        for g in 0..16u64 {
            let old = block_bound(2, &[f, g], 6, 1_000_000);
            if old.complete {
                assert_eq!(
                    block_bound_supp(2, &[f as u32, g as u32], 6) as usize,
                    old.value,
                    "f={f} g={g}"
                );
            }
        }
    }
}
