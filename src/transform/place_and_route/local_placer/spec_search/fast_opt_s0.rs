//! Track S0 prototype emitter (`docs/search_proof_trees.md`): a small,
//! unverified domain search that writes proof trees for the Lean checker
//! `lake exe search-check` (`formal/RedstoneFormal/SearchCheck.lean`,
//! theorem `Search.check_sound`).
//!
//! The search mirrors the checker's partial assignments exactly: one bit mask
//! of the 17 block kinds per box cell (air outside the box), the two registered
//! propagators (`prune-unsupported`, `force-support`) run to a fixpoint, then
//! the leaf rules, then an exhaustive split of one cell by kind group. Speed
//! is not the goal; the trees exercise the checker end to end.
//!
//! The test writes `target/search-trees/<case>-<mode>-b<budget>.json` and
//! prints one JSON line per tree (nodes, depth, emit time).

use std::path::PathBuf;
use std::time::Instant;

use serde_json::{json, Value};

use super::block_bound::block_bound;

const NUM_KINDS: u32 = 17;
const ALL: u32 = (1 << NUM_KINDS) - 1;
const AIR: u32 = 1;
const SOLID: u32 = 2;
const DUST: u32 = 1 << 2;
const TORCH: u32 = 0xF8;
const REPEATER: u32 = 0xF00;
const SWITCH: u32 = 0x1F000;
const OUT: u32 = 0xFFC;
/// Kind groups a split separates, in split order.
const GROUPS: [u32; 6] = [AIR, SWITCH, TORCH, SOLID, DUST, REPEATER];
/// Fuel of the `bound` leaf (`blockBoundSupp n fs fuel`, max torch functions searched).
const BOUND_FUEL: usize = 6;

type Pos = (i64, i64, i64);

/// `Dir6.all` of `Physics.lean`: east, west, south, north, up, down.
const DIR6: [Pos; 6] = [(1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)];
const DOWN: Pos = (0, 0, -1);

/// `Search.needs ∘ kindOf`: the direction of the solid block kind `i` needs.
fn needs(i: u32) -> Option<Pos> {
    // Wall directions east, west, south, north = DIR6[0..4].
    match i {
        2 | 3 | 8..=11 | 12 => Some(DOWN),
        4..=7 => Some(DIR6[(i - 4) as usize]),
        13..=16 => Some(DIR6[(i - 13) as usize]),
        _ => None,
    }
}

fn add(p: Pos, d: Pos) -> Pos {
    (p.0 + d.0, p.1 + d.1, p.2 + d.2)
}

#[derive(Clone)]
struct Instance {
    size: (i64, i64, i64),
    n: usize,
    outs: Vec<u64>,
}

impl Instance {
    /// `Box.cells`: `x` outermost, `z` innermost.
    fn cells(&self) -> Vec<Pos> {
        let mut cells = Vec::new();
        for x in 0..self.size.0 {
            for y in 0..self.size.1 {
                for z in 0..self.size.2 {
                    cells.push((x, y, z));
                }
            }
        }
        cells
    }

    fn index(&self, p: Pos) -> Option<usize> {
        let (sx, sy, sz) = self.size;
        if (0..sx).contains(&p.0) && (0..sy).contains(&p.1) && (0..sz).contains(&p.2) {
            Some(((p.0 * sy + p.1) * sz + p.2) as usize)
        } else {
            None
        }
    }

    /// A witness `(k, x, y)` for the `noTorch` leaf: `x ⊆ y`, `f_k x`, `¬ f_k y`.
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

/// A partial assignment: masks of the box cells, air outside.
#[derive(Clone)]
struct Dom {
    masks: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// The `bound` leaf is allowed (closes A-tier instances at the root).
    Bound,
    /// Only splits, propagators and the counting leaves.
    Search,
}

struct Emitter<'a> {
    inst: &'a Instance,
    cells: Vec<Pos>,
    budget: usize,
    mode: Mode,
    witness: Option<(usize, u64, u64)>,
    nodes: Vec<Value>,
    depth: usize,
    max_depth: usize,
}

fn cell_json(p: Pos) -> Value {
    json!([p.0, p.1, p.2])
}

impl<'a> Emitter<'a> {
    fn get(&self, d: &Dom, p: Pos) -> u32 {
        self.inst.index(p).map_or(AIR, |i| d.masks[i])
    }

    fn push(&mut self, node: Value) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// `pruneMask`: kinds whose support cell still allows solid.
    fn prune_mask(&self, d: &Dom, p: Pos) -> u32 {
        (0..NUM_KINDS)
            .filter(|&i| needs(i).is_none_or(|e| self.get(d, add(p, e)) & SOLID != 0))
            .fold(0, |m, i| m | 1 << i)
    }

    /// `commonNeed`: the first direction every allowed kind of `p` needs.
    fn common_need(&self, d: &Dom, p: Pos) -> Option<Pos> {
        let m = self.get(d, p);
        DIR6.into_iter()
            .find(|&e| (0..NUM_KINDS).all(|i| m >> i & 1 == 0 || needs(i) == Some(e)))
    }

    fn count(&self, d: &Dom, f: impl Fn(u32) -> bool) -> usize {
        d.masks.iter().filter(|&&m| f(m)).count()
    }

    /// The first leaf rule that closes `d`.
    fn leaf(&self, d: &Dom) -> Option<Value> {
        if let Some(&p) = self.cells.iter().find(|&&p| self.get(d, p) == 0) {
            return Some(json!({"leaf": "empty", "cell": cell_json(p)}));
        }
        if self.count(d, |m| m & AIR == 0) > self.budget {
            return Some(json!({"leaf": "budget"}));
        }
        if self.count(d, |m| m & SWITCH != 0) < self.inst.n {
            return Some(json!({"leaf": "levers"}));
        }
        if !self.inst.outs.is_empty() && self.count(d, |m| m & OUT != 0) == 0 {
            return Some(json!({"leaf": "noOut"}));
        }
        if let Some((k, x, y)) = self.witness {
            if self.count(d, |m| m & TORCH != 0) == 0 {
                return Some(json!({"leaf": "noTorch", "out": k, "x": x, "y": y}));
            }
        }
        None
    }

    /// Propagate to a fixpoint, recording the steps; `Err` closes with an
    /// `empty` leaf on a cell outside the box that `force-support` emptied.
    fn propagate(&self, d: &mut Dom, steps: &mut Vec<(&'static str, Pos)>) -> Result<(), Pos> {
        loop {
            let mut changed = false;
            for &p in &self.cells {
                let i = self.inst.index(p).unwrap();
                let m = d.masks[i];
                if m == 0 {
                    return Ok(());
                }
                let pruned = m & self.prune_mask(d, p);
                if pruned != m {
                    d.masks[i] = pruned;
                    steps.push(("prune-unsupported", p));
                    changed = true;
                    if pruned == 0 {
                        return Ok(());
                    }
                }
                if let Some(e) = self.common_need(d, p) {
                    let q = add(p, e);
                    match self.inst.index(q) {
                        None => {
                            steps.push(("force-support", p));
                            return Err(q);
                        }
                        Some(j) if d.masks[j] & SOLID != d.masks[j] => {
                            d.masks[j] &= SOLID;
                            steps.push(("force-support", p));
                            changed = true;
                        }
                        Some(_) => {}
                    }
                }
            }
            if !changed {
                return Ok(());
            }
        }
    }

    /// A tree refuting every extension of `d`, or `None`.
    fn solve(&mut self, mut d: Dom) -> Option<usize> {
        self.depth += 1;
        self.max_depth = self.max_depth.max(self.depth);
        let mut steps = Vec::new();
        let mut root = match self.propagate(&mut d, &mut steps) {
            Err(q) => Some(self.push(json!({"leaf": "empty", "cell": cell_json(q)}))),
            Ok(()) => match self.leaf(&d) {
                Some(leaf) => Some(self.push(leaf)),
                None => self.branch(d),
            },
        };
        for &(name, p) in steps.iter().rev() {
            let then = root?;
            root = Some(self.push(json!({"prop": name, "cell": cell_json(p), "then": then})));
        }
        self.depth -= 1;
        root
    }

    fn branch(&mut self, d: Dom) -> Option<usize> {
        let (p, groups) = self.cells.iter().find_map(|&p| {
            let m = self.get(&d, p);
            let groups: Vec<u32> = GROUPS.into_iter().filter(|g| m & g != 0).collect();
            (groups.len() > 1).then_some((p, groups))
        })?;
        self.split_chain(d, p, &groups)
    }

    /// `split p g₁ (yes: g₁) (no: split p g₂ …)`; the last group needs no split.
    fn split_chain(&mut self, d: Dom, p: Pos, groups: &[u32]) -> Option<usize> {
        if groups.len() == 1 {
            return self.solve(d);
        }
        let i = self.inst.index(p).unwrap();
        let mut yes = d.clone();
        yes.masks[i] &= groups[0];
        let yes = self.solve(yes)?;
        let mut no = d;
        no.masks[i] &= ALL ^ groups[0];
        let no = self.split_chain(no, p, &groups[1..])?;
        Some(self.push(json!({"split": cell_json(p), "mask": groups[0], "yes": yes, "no": no})))
    }
}

/// Emit a tree for `inst` at `budget`; the root is the last node.
fn emit(inst: &Instance, budget: usize, mode: Mode) -> Option<(Vec<Value>, usize)> {
    let mut e = Emitter {
        inst,
        cells: inst.cells(),
        budget,
        mode,
        witness: inst.non_monotone(),
        nodes: Vec::new(),
        depth: 0,
        max_depth: 0,
    };
    if e.mode == Mode::Bound && inst.n >= 1 {
        let bound = block_bound(inst.n, &inst.outs, BOUND_FUEL, 1_000_000);
        if bound.complete && bound.value > budget {
            e.push(json!({"leaf": "bound", "fuel": BOUND_FUEL}));
            return Some((e.nodes, 1));
        }
    }
    let dom = Dom { masks: vec![ALL; e.cells.len()] };
    e.solve(dom)?;
    Some((e.nodes, e.max_depth))
}

fn out_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/search-trees")
}

/// Inverter 1x3x2 and NOR2 1x4x2 (A tier, optima 3 and 4) at budget opt − 1,
/// in both modes, plus the larger NOR2 2x5x3 in bound mode.
#[test]
fn fast_opt_s0_emit_trees() {
    let inverter = Instance { size: (1, 3, 2), n: 1, outs: vec![0b01] };
    let nor = Instance { size: (1, 4, 2), n: 2, outs: vec![0b0001] };
    let nor_big = Instance { size: (2, 5, 3), n: 2, outs: vec![0b0001] };
    let cases = [
        ("inverter-1x3x2", &inverter, 2, Mode::Bound),
        ("inverter-1x3x2", &inverter, 2, Mode::Search),
        ("nor2-1x4x2", &nor, 3, Mode::Bound),
        ("nor2-1x4x2", &nor, 3, Mode::Search),
        ("nor2-2x5x3", &nor_big, 3, Mode::Bound),
        ("nor2-2x5x3", &nor_big, 3, Mode::Search),
    ];
    let dir = out_dir();
    std::fs::create_dir_all(&dir).unwrap();
    for (name, inst, budget, mode) in cases {
        let t0 = Instant::now();
        let (nodes, depth) = emit(inst, budget, mode)
            .unwrap_or_else(|| panic!("{name}: no tree at budget {budget}"));
        let secs = t0.elapsed().as_secs_f64();
        let mode_name = if mode == Mode::Bound { "bound" } else { "search" };
        let tree = json!({
            "format": "s0-search-tree/1",
            "box": [inst.size.0, inst.size.1, inst.size.2],
            "inputs": inst.n,
            "outputs": inst.outs,
            "budget": budget,
            "nodes": nodes,
        });
        let path = dir.join(format!("{name}-{mode_name}-b{budget}.json"));
        std::fs::write(&path, serde_json::to_string(&tree).unwrap()).unwrap();
        println!(
            "{}",
            json!({"case": name, "mode": mode_name, "budget": budget, "nodes": nodes.len(),
                   "depth": depth, "emit_s": secs})
        );
    }
}

/// The emitter must not refute a budget that a layout meets: the bound mode
/// declines the optimum itself, and the search mode finds no tree for the
/// inverter at its optimum 3 (its counting leaves are sound).
#[test]
fn fast_opt_s0_no_tree_at_optimum() {
    let inverter = Instance { size: (1, 3, 2), n: 1, outs: vec![0b01] };
    assert!(emit(&inverter, 3, Mode::Bound).is_none());
    assert!(emit(&inverter, 3, Mode::Search).is_none());
}
