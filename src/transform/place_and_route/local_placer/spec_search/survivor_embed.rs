//! Track W (`docs/survivor_witness.md`): close optima without SAT by embedding the
//! lower-bound enumerator's survivors.
//!
//! `geo_bound::node_sets_within` lists every class-network node set whose value is at
//! most a budget `B` (a lower bound on blocks, Lean-backed relative to the evaluator's
//! completeness argument). A layout with `B` blocks projects to one of them. This file
//! searches, for one survivor node set, a layout in a box whose cells are copies of
//! the survivor's nodes (plus one lever per input) and whose total is at most `B`. A hit
//! is an upper bound equal to the lower bound, so the optimum is closed without SAT.
//!
//! The search is network-guided: it places the output first, then repeatedly takes the
//! open demand with the fewest candidates (a missing support block, a missing case bit
//! of a dust or block, a repeater's input) and tries every survivor node that can fill
//! it. Classes are fixed per cell, so every placement is checked locally against the
//! relations it definitely creates (a torch beside dust, a lever on a block, ...);
//! merged dust (an OR of several sources) is allowed in merged mode only. A complete
//! candidate is checked by the class-level S0 evaluator below (the Lean `cellSettled`
//! rules on the state read off the classes), gets a `GateAcyclic` stage, and is then
//! run through the Rust simulator (`verify::verify`: every case, every transition,
//! torch burnout). No SAT is used.
#[cfg(test)]
use std::time::Instant;

use super::encode::CellKind;
use super::geo_bound::{Kind, Nd};
use super::netlist::NorNetlist;
use super::verify::{build_world, verify, Decoded};
use super::verify::SimulationLimits;
#[cfg(test)]
use crate::graph::logic::LogicGraph;
use crate::world::block::Direction;
use crate::world::position::{DimSize, Position};

/// Directions: east (+x), west, north (+y), south, up (+z), down.
const DELTA: [[i32; 3]; 6] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const EAST: u8 = 0;
const WEST: u8 = 1;
const NORTH: u8 = 2;
const SOUTH: u8 = 3;
const UP: u8 = 4;
const DOWN: u8 = 5;
/// Torch and lever attachments (Lean `Attach.all`): floor, then the four walls.
const ATTACH: [u8; 5] = [DOWN, EAST, WEST, NORTH, SOUTH];

fn opp(d: u8) -> u8 {
    d ^ 1
}

fn perp(d: u8) -> [u8; 2] {
    if d < 2 {
        [NORTH, SOUTH]
    } else {
        [EAST, WEST]
    }
}

fn step(p: [i32; 3], d: u8) -> [i32; 3] {
    let e = DELTA[d as usize];
    [p[0] + e[0], p[1] + e[1], p[2] + e[2]]
}

fn direction(d: u8) -> Direction {
    [Direction::East, Direction::West, Direction::North, Direction::South, Direction::Top, Direction::Bottom][d as usize]
}

/// Cell types; `dir` is the attachment (torch, lever) or the read side (repeater).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ty {
    Solid,
    Dust,
    Torch,
    Rep,
    Lever,
}

/// A placed cell with its class `c` (bit `k` = case `k`) and, for blocks, strong mask `h`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Cell {
    pub(super) ty: Ty,
    pub(super) dir: u8,
    pub(super) c: u64,
    pub(super) h: u64,
}

impl Cell {
    fn kind(self) -> CellKind {
        match self.ty {
            Ty::Solid => CellKind::Solid,
            Ty::Dust => CellKind::Dust,
            Ty::Torch => CellKind::Torch(direction(self.dir)),
            Ty::Rep => CellKind::Repeater(direction(self.dir)),
            Ty::Lever => CellKind::Switch(direction(self.dir)),
        }
    }
}

/// A box of cells (`None` is air; outside the box is air).
#[derive(Clone, Debug)]
pub(super) struct Grid {
    pub(super) dim: [i32; 3],
    pub(super) cells: Vec<Option<Cell>>,
}

impl Grid {
    pub(super) fn new(dim: [i32; 3]) -> Self {
        Self { dim, cells: vec![None; (dim[0] * dim[1] * dim[2]) as usize] }
    }

    fn idx(&self, p: [i32; 3]) -> Option<usize> {
        if (0..3).all(|i| p[i] >= 0 && p[i] < self.dim[i]) {
            Some((p[0] + self.dim[0] * (p[1] + self.dim[1] * p[2])) as usize)
        } else {
            None
        }
    }

    fn pos(&self, i: usize) -> [i32; 3] {
        let i = i as i32;
        [i % self.dim[0], (i / self.dim[0]) % self.dim[1], i / (self.dim[0] * self.dim[1])]
    }

    fn at(&self, p: [i32; 3]) -> Option<Cell> {
        self.idx(p).and_then(|i| self.cells[i])
    }

    fn is(&self, p: [i32; 3], ty: Ty) -> bool {
        self.at(p).is_some_and(|c| c.ty == ty)
    }

    fn solid(&self, p: [i32; 3]) -> bool {
        self.is(p, Ty::Solid)
    }

    fn dust(&self, p: [i32; 3]) -> bool {
        self.is(p, Ty::Dust)
    }

    pub(super) fn blocks(&self) -> usize {
        self.cells.iter().filter(|c| c.is_some()).count()
    }

    /// Lean `conn`: dust at `c` connects toward `d`, flat or by a stair.
    fn conn(&self, c: [i32; 3], d: u8) -> bool {
        let n = step(c, d);
        self.dust(c)
            && (self.at(n).is_some_and(|x| matches!(x.ty, Ty::Dust | Ty::Torch | Ty::Lever))
                || self.at(n).is_some_and(|x| x.ty == Ty::Rep && (x.dir == d || x.dir == opp(d)))
                || (!self.solid(step(c, UP)) && self.dust(step(n, UP)))
                || (!self.solid(n) && self.dust(step(n, DOWN))))
    }

    /// Lean `points`: a line or a cross; an unconnected dust is a cross.
    fn points(&self, c: [i32; 3], d: u8) -> bool {
        self.dust(c) && (self.conn(c, d) || perp(d).iter().all(|&p| !self.conn(c, p)))
    }

    /// Lean `dustNeighbors`: the dust whose level `c` reads (flat, up a stair, down a stair).
    fn dust_neighbors(&self, c: [i32; 3]) -> Vec<[i32; 3]> {
        let mut out = Vec::new();
        for d in 0..4u8 {
            let n = step(c, d);
            if self.dust(n) {
                out.push(n);
            }
            let m = if self.solid(n) {
                if self.solid(step(c, UP)) {
                    continue;
                }
                step(n, UP)
            } else {
                step(n, DOWN)
            };
            if self.dust(m) {
                out.push(m);
            }
        }
        out
    }

    /// The dust levels of case `q` read off the classes: the least fixed point of Lean
    /// `dustTarget` (15 where driven, else the best neighbour minus one) with the gate
    /// and block states read off the classes. Indexed by cell.
    fn dust_levels(&self, q: u32) -> Vec<u8> {
        let mut lv = vec![0u8; self.cells.len()];
        let dusts: Vec<usize> = (0..self.cells.len()).filter(|&i| self.cells[i].is_some_and(|x| x.ty == Ty::Dust)).collect();
        let mut driven = vec![false; self.cells.len()];
        for &i in &dusts {
            if self.drive_mask(self.pos(i)) >> q & 1 == 1 {
                driven[i] = true;
                lv[i] = 15;
            }
        }
        loop {
            let mut changed = false;
            for &i in &dusts {
                if driven[i] {
                    continue;
                }
                let best = self.dust_neighbors(self.pos(i)).iter().map(|&n| lv[self.idx(n).unwrap()].saturating_sub(1)).max().unwrap_or(0);
                if best > lv[i] {
                    lv[i] = best;
                    changed = true;
                }
            }
            if !changed {
                return lv;
            }
        }
    }

    /// Dust levels per case for the dust that is not at 15 whenever lit (the Lean `WitL.lv`
    /// table): `(cell, level of case 0, 1, ...)`, 15 in the unlit cases (Lean reads the
    /// table only where the class bit is set, and `lvCheck` wants every entry in `1..15`).
    pub(super) fn level_table(&self, full: u64) -> Vec<(usize, Vec<u8>)> {
        let cases = full.count_ones() as usize;
        let per: Vec<Vec<u8>> = (0..cases as u32).map(|q| self.dust_levels(q)).collect();
        (0..self.cells.len())
            .filter(|&i| self.cells[i].is_some_and(|x| x.ty == Ty::Dust))
            .filter(|&i| (0..cases).any(|q| per[q][i] != 0 && per[q][i] != 15))
            .map(|i| (i, (0..cases).map(|q| if per[q][i] == 0 { 15 } else { per[q][i] }).collect()))
            .collect()
    }

    /// Strong power of a block over all cases (lit torch below, lit repeater facing it,
    /// lit lever on it).
    fn strong_mask(&self, b: [i32; 3]) -> u64 {
        if !self.solid(b) {
            return 0;
        }
        let mut m = 0;
        if let Some(t) = self.at(step(b, DOWN)).filter(|t| t.ty == Ty::Torch) {
            m |= t.c;
        }
        for d in 0..4u8 {
            if let Some(r) = self.at(step(b, d)).filter(|r| r.ty == Ty::Rep && r.dir == d) {
                m |= r.c;
            }
        }
        for a in ATTACH {
            if let Some(l) = self.at(step(b, opp(a))).filter(|l| l.ty == Ty::Lever && l.dir == a) {
                m |= l.c;
            }
        }
        m
    }

    /// Lean `hard`: a strong source of the block is present.
    fn hard(&self, b: [i32; 3]) -> bool {
        self.solid(b)
            && (self.is(step(b, DOWN), Ty::Torch)
                || (0..4u8).any(|d| self.at(step(b, d)).is_some_and(|r| r.ty == Ty::Rep && r.dir == d))
                || ATTACH.iter().any(|&a| self.at(step(b, opp(a))).is_some_and(|l| l.ty == Ty::Lever && l.dir == a)))
    }

    /// Weak power of a block: dust on top of it or pointing into it.
    fn weak_mask(&self, b: [i32; 3]) -> u64 {
        if !self.solid(b) {
            return 0;
        }
        let mut m = 0;
        if let Some(d) = self.at(step(b, UP)).filter(|d| d.ty == Ty::Dust) {
            m |= d.c;
        }
        for d in 0..4u8 {
            let n = step(b, d);
            if self.points(n, opp(d)) {
                m |= self.at(n).unwrap().c;
            }
        }
        m
    }

    fn block_mask(&self, b: [i32; 3]) -> u64 {
        self.strong_mask(b) | self.weak_mask(b)
    }

    /// What drives dust at `c` at full strength, over all cases (Lean `drivesDust`).
    fn drive_mask(&self, c: [i32; 3]) -> u64 {
        let mut m = 0;
        for e in 0..6u8 {
            let n = step(c, e);
            match self.at(n) {
                Some(x) if x.ty == Ty::Torch && opp(e) != x.dir => m |= x.c,
                Some(x) if x.ty == Ty::Lever => m |= x.c,
                Some(x) if x.ty == Ty::Rep && x.dir == e => m |= x.c,
                Some(x) if x.ty == Ty::Solid => m |= self.strong_mask(n),
                _ => {}
            }
        }
        m
    }

    /// What the back side of a repeater at `r` reading side `d` delivers.
    fn rep_input_mask(&self, r: [i32; 3], d: u8) -> u64 {
        let n = step(r, d);
        match self.at(n) {
            None => 0,
            Some(x) => match x.ty {
                Ty::Dust | Ty::Torch | Ty::Lever => x.c,
                Ty::Rep => {
                    if x.dir == d {
                        x.c
                    } else {
                        0
                    }
                }
                Ty::Solid => self.block_mask(n),
            },
        }
    }

    fn support_of(&self, p: [i32; 3], cell: Cell) -> Option<[i32; 3]> {
        match cell.ty {
            Ty::Dust | Ty::Rep => Some(step(p, DOWN)),
            Ty::Torch | Ty::Lever => Some(step(p, cell.dir)),
            Ty::Solid => None,
        }
    }

    /// The class-level S0 check: the state read off the classes (lit = class bit; dust
    /// levels from `dust_levels`, which must be positive exactly in the class's cases) is
    /// settled in every case (Lean `cellSettled`), every block shows its class and strong
    /// mask, and the support rules hold.
    pub(super) fn settled_by_classes(&self, full: u64) -> Result<(), String> {
        let levels: Vec<Vec<u8>> = (0..full.count_ones()).map(|q| self.dust_levels(q)).collect();
        for i in 0..self.cells.len() {
            let Some(x) = self.cells[i] else { continue };
            let p = self.pos(i);
            if let Some(s) = self.support_of(p, x) {
                if !self.solid(s) {
                    return Err(format!("{p:?}: unsupported"));
                }
            }
            let ok = match x.ty {
                Ty::Lever => true,
                Ty::Torch => x.c == full & !self.block_mask(step(p, x.dir)),
                Ty::Rep => x.c == self.rep_input_mask(p, x.dir),
                Ty::Dust => levels.iter().enumerate().all(|(q, lv)| (lv[i] > 0) == (x.c >> q & 1 == 1)),
                Ty::Solid => self.block_mask(p) == x.c && self.strong_mask(p) == x.h,
            };
            if !ok {
                return Err(format!("{p:?}: {x:?} not settled"));
            }
        }
        Ok(())
    }

    /// Lean `Geo.feeds w s t f j` with the source and sink kinds read off the cells.
    fn feeds(&self, s: [i32; 3], t: [i32; 3]) -> Option<bool> {
        let (Some(a), Some(b)) = (self.at(s), self.at(t)) else { return None };
        let adj4 = |d: u8| t == step(s, d);
        let r = match (a.ty, b.ty) {
            (_, Ty::Torch | Ty::Lever) => return None,
            (Ty::Dust, Ty::Dust) => (0..4u8).any(|d| {
                adj4(d)
                    || (t == step(step(s, d), UP) && !self.solid(step(s, UP)))
                    || (s == step(step(t, d), UP) && !self.solid(step(t, UP)))
            }),
            (Ty::Dust, Ty::Solid) => t == step(s, DOWN) || (0..4u8).any(|d| adj4(d) && self.points(s, d)),
            (Ty::Dust | Ty::Torch | Ty::Solid, Ty::Rep) => (0..4u8).any(|d| adj4(d) && b.dir == opp(d)),
            (Ty::Torch, Ty::Solid) => t == step(s, UP),
            (Ty::Torch, Ty::Dust) => (0..6u8).any(|d| d != UP && t == step(s, d)),
            (Ty::Rep, _) => {
                t == step(s, opp(a.dir)) && (b.ty != Ty::Rep || b.dir == a.dir)
            }
            (Ty::Solid, Ty::Solid) => false,
            (Ty::Solid, Ty::Dust) => self.hard(s) && (0..6u8).any(|d| t == step(s, d)),
            (Ty::Lever, Ty::Solid) => t == step(s, a.dir),
            (Ty::Lever, Ty::Dust) => (0..6u8).any(|d| d != a.dir && t == step(s, d)),
            (Ty::Lever, Ty::Rep) => (0..4u8).any(|d| d != a.dir && adj4(d) && b.dir == opp(d)),
        };
        Some(r)
    }

    /// A `GateAcyclic` stage (Lean `FeedsStaged ∧ TorchStaged`): the longest path where a
    /// relation into a repeater or from a torch's support into the torch costs one.
    /// Arc construction stays here. The relaxation itself is the Rust function
    /// translated and verified in formal-aeneas/AeneasBridge/Stages.lean.
    pub(super) fn stages(&self) -> Option<Vec<usize>> {
        // Use dense vertex IDs so a strict cycle in a sparse world costs at
        // most one relaxation round per placed block, independent of air.
        let placed: Vec<_> = (0..self.cells.len()).filter(|&i| self.cells[i].is_some()).collect();
        let mut edges = Vec::new();
        for (from, &i) in placed.iter().enumerate() {
            for (to, &j) in placed.iter().enumerate() {
                if i != j && self.feeds(self.pos(i), self.pos(j)) == Some(true) {
                    edges.push(stage_relax::Arc { from, to, strict: self.cells[j]?.ty == Ty::Rep });
                }
            }
            let x = self.cells[i]?;
            if x.ty == Ty::Torch {
                let support = self.idx(step(self.pos(i), x.dir))?;
                let source = placed.binary_search(&support).ok()?;
                edges.push(stage_relax::Arc { from: source, to: from, strict: true });
            }
        }
        let dense = stage_relax::stages(placed.len(), &edges)?;
        let mut stages = vec![0; self.cells.len()];
        for (i, stage) in placed.into_iter().zip(dense) {
            stages[i] = stage;
        }
        Some(stages)
    }

    /// Dust that feeds dust has the same class (Lean `Wit.noDecayCheck`).
    pub(super) fn wires_one_class(&self) -> bool {
        let dusts: Vec<usize> = (0..self.cells.len()).filter(|&i| self.dust(self.pos(i))).collect();
        dusts.iter().all(|&i| {
            dusts.iter().all(|&j| {
                i == j || self.feeds(self.pos(i), self.pos(j)) != Some(true) || self.cells[i].unwrap().c == self.cells[j].unwrap().c
            })
        })
    }

    /// The box rules of the free-pin Φ instance that the classes do not decide
    /// (`TreeLibraryPhi`: `boundaryB`, `noSwitchSideCheck`, `repeaterBoxCheck`,
    /// `noLockCheck`).
    pub(super) fn phi_rules_ok(&self) -> bool {
        let inside = |p: [i32; 3]| self.idx(p).is_some();
        (0..self.cells.len()).all(|i| {
            let Some(x) = self.cells[i] else { return true };
            let p = self.pos(i);
            match x.ty {
                Ty::Lever => {
                    let boundary = p[0] == 0 || p[1] == 0 || p[0] == self.dim[0] - 1 || p[1] == self.dim[1] - 1;
                    boundary
                        && (0..6u8).all(|d| {
                            let b = step(p, d);
                            let torch = ATTACH.iter().any(|&a| self.at(step(b, opp(a))).is_some_and(|t| t.ty == Ty::Torch && t.dir == a));
                            let rep = self.solid(b) && (0..4u8).any(|e| self.at(step(b, e)).is_some_and(|r| r.ty == Ty::Rep && r.dir == opp(e)));
                            d == x.dir || (!torch && !rep)
                        })
                }
                Ty::Rep => {
                    let out = step(p, opp(x.dir));
                    inside(step(p, x.dir)) && inside(out) && !perp(x.dir).iter().any(|&q| self.at(out).is_some_and(|r| r.ty == Ty::Rep && r.dir == q))
                }
                _ => true,
            }
        })
    }

    /// Rows `(x, y, z, kind, class)` of the occupied cells.
    pub(super) fn rows(&self) -> Vec<(usize, usize, usize, CellKind, u64)> {
        (0..self.cells.len())
            .filter_map(|i| {
                self.cells[i].map(|x| {
                    let p = self.pos(i);
                    (p[0] as usize, p[1] as usize, p[2] as usize, x.kind(), x.c)
                })
            })
            .collect()
    }

    pub(super) fn picture(&self) -> String {
        let mut out = String::new();
        for z in (0..self.dim[2]).rev() {
            out += &format!("z={z}: ");
            for x in 0..self.dim[0] {
                for y in 0..self.dim[1] {
                    let s = match self.at([x, y, z]) {
                        None => ".".to_string(),
                        Some(c) => {
                            let k = match c.ty {
                                Ty::Solid => "S",
                                Ty::Dust => "D",
                                Ty::Torch => "T",
                                Ty::Rep => "R",
                                Ty::Lever => "L",
                            };
                            let d = match c.ty {
                                Ty::Torch | Ty::Lever | Ty::Rep => ["e", "w", "n", "s", "u", "f"][c.dir as usize],
                                _ => "",
                            };
                            format!("{k}{d}{:x}", c.c)
                        }
                    };
                    out += &format!("{s:>6}");
                }
                out += "  |";
            }
            out += "\n";
        }
        out
    }
}

/// The instance: names, the netlist (for the simulator), lever and output classes.
pub(super) struct Instance {
    pub(super) netlist: NorNetlist,
    pub(super) full: u64,
    /// Lever class of input `i` (case bit `i`).
    pub(super) inputs: Vec<u64>,
    pub(super) outputs: Vec<(String, u64)>,
}

impl Instance {
    #[cfg(test)]
    pub(super) fn new(assignments: &[(&str, &str)]) -> Self {
        let graph = LogicGraph::from_assignments(assignments.iter().map(|(n, e)| (n.to_string(), e.to_string())))
            .unwrap()
            .prepare_place()
            .unwrap();
        Self::from_netlist(NorNetlist::from_logic_graph(&graph).unwrap())
    }

    /// The caller validates that every case fits in one bit of a u64.
    pub(super) fn from_netlist(netlist: NorNetlist) -> Self {
        let bits = netlist.case_bits();
        let cases = 1usize << bits;
        let full = if cases >= 64 { u64::MAX } else { (1u64 << cases) - 1 };
        let inputs = (0..netlist.input_names().len())
            .map(|i| (0..cases).filter(|k| k >> i & 1 == 1).fold(0u64, |m, k| m | 1 << k))
            .collect();
        let values = netlist.net_values();
        let outputs = netlist
            .outputs
            .iter()
            .map(|(name, net)| {
                (name.clone(), values[*net].iter().enumerate().fold(0u64, |m, (k, &on)| m | (u64::from(on) << k)))
            })
            .collect();
        Self { netlist, full, inputs, outputs }
    }

    /// The simulator check (`verify::verify`) of a layout in its own box.
    pub(super) fn simulate(&self, g: &Grid) -> Result<(), String> {
        let dim = DimSize(g.dim[0] as usize, g.dim[1] as usize, g.dim[2] as usize);
        let kinds: Vec<CellKind> = g.cells.iter().map(|c| c.map_or(CellKind::Air, |x| x.kind())).collect();
        let functions = g.cells.iter().map(|c| c.map(|x| x.c)).collect();
        let names = self.netlist.input_names();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for i in 0..g.cells.len() {
            let Some(x) = g.cells[i] else { continue };
            let p = g.pos(i);
            let position = Position(p[0] as usize, p[1] as usize, p[2] as usize);
            if x.ty == Ty::Lever {
                let k = self.inputs.iter().position(|&m| m == x.c).ok_or("lever class")?;
                inputs.push((names[k].clone(), position));
            }
        }
        for (name, mask) in &self.outputs {
            let i = (0..g.cells.len())
                .find(|&i| g.cells[i].is_some_and(|x| x.c == *mask && matches!(x.ty, Ty::Dust | Ty::Torch | Ty::Rep)))
                .ok_or("no output cell")?;
            let p = g.pos(i);
            outputs.push((name.clone(), Position(p[0] as usize, p[1] as usize, p[2] as usize)));
        }
        let decoded = Decoded {
            kinds: kinds.clone(),
            functions,
            class_names: vec![None; kinds.len()],
            inputs,
            outputs,
            observed: self.outputs.clone(),
        };
        let world = build_world(dim, &kinds);
        verify(&self.netlist, &decoded, &world, &SimulationLimits::default())
            .map_err(|e| format!("{} at {:?}", e.message, e.position))
    }
}

/// Which survivor item a placement uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Item {
    Node(usize),
    Lever(usize),
}

#[derive(Clone, Copy, Debug)]
enum Demand {
    /// A missing support block under/behind the cell at this index.
    Support(usize),
    /// A missing case bit of a dust's sources.
    DustBit(usize, u64),
    /// A missing strong bit of a block.
    StrongBit(usize, u64),
    /// A missing weak bit of a block.
    WeakBit(usize, u64),
    /// A repeater's empty input cell.
    RepIn(usize),
    /// An output class not yet shown by any dust, torch or repeater.
    Output(u64),
}

/// Search statistics and result for one survivor.
#[derive(Clone, Debug, Default)]
pub(super) struct EmbedResult {
    pub(super) witness: Option<Grid>,
    pub(super) visits: u64,
    pub(super) complete_candidates: u64,
    pub(super) aborted: bool,
}

pub(super) struct Embedder<'a> {
    inst: &'a Instance,
    merged: bool,
    nodes: Vec<Nd>,
    budget: usize,
    grid: Grid,
    uses: Vec<u32>,
    lever_used: Vec<bool>,
    placed: Vec<usize>,
    max_visits: u64,
    res: EmbedResult,
    /// The extra rules of the free-pin Φ instance (`TreeLibraryPhi.phiWitOkσ`): levers on
    /// the horizontal box boundary, no torch or read repeater on a block beside a lever
    /// (other than its own), repeaters inside the box, no repeater lock.
    phi: bool,
    /// The output placed first (on every cell of a mirror quadrant).
    first: usize,
}

impl<'a> Embedder<'a> {
    pub(super) fn new(inst: &'a Instance, merged: bool, nodes: &[Nd], dim: [i32; 3], budget: usize, max_visits: u64) -> Self {
        Self {
            inst,
            merged,
            nodes: nodes.to_vec(),
            budget,
            grid: Grid::new(dim),
            uses: vec![0; nodes.len()],
            lever_used: vec![false; inst.inputs.len()],
            placed: Vec::new(),
            max_visits,
            res: EmbedResult::default(),
            phi: false,
            first: 0,
        }
    }

    /// Start from output `first` instead of output 0.
    pub(super) fn with_first_output(mut self, first: usize) -> Self {
        self.first = first;
        self
    }

    /// Enforce the free-pin Φ rules (see the `phi` field).
    pub(super) fn with_phi(mut self, phi: bool) -> Self {
        self.phi = phi;
        self
    }

    fn full(&self) -> u64 {
        self.inst.full
    }

    /// Cells still needed: every unused node and every unplaced lever.
    fn owed(&self) -> usize {
        self.uses.iter().filter(|&&u| u == 0).count() + self.lever_used.iter().filter(|&&u| !u).count()
    }

    fn sub(a: u64, b: u64) -> bool {
        a & !b == 0
    }

    /// A dust source of class `x` into a dust of class `c`: inside it (merged dust is an
    /// OR) or, in default mode, equal to it.
    fn dust_src_ok(&self, x: u64, c: u64) -> bool {
        if self.merged {
            Self::sub(x, c)
        } else {
            x == c
        }
    }

    /// The relations the cell at `p` definitely has with what is placed (monotone: they
    /// never disappear when more cells are added).
    fn local_ok(&self, p: [i32; 3]) -> bool {
        let g = &self.grid;
        let Some(x) = g.at(p) else { return true };
        let full = self.full();
        if let Some(s) = g.support_of(p, x) {
            if g.idx(s).is_none() {
                return false;
            }
            if let Some(y) = g.at(s) {
                if y.ty != Ty::Solid {
                    return false;
                }
                match x.ty {
                    Ty::Torch if y.c != full & !x.c => return false,
                    Ty::Lever if !Self::sub(x.c, y.h) => return false,
                    Ty::Dust if !Self::sub(x.c, y.c) => return false,
                    _ => {}
                }
            }
        }
        match x.ty {
            Ty::Dust => {
                // Flat neighbours always read each other: a wire has one class (in both
                // modes: the relation runs both ways and lit dust never decays to 0).
                for d in 0..4u8 {
                    if g.at(step(p, d)).is_some_and(|y| y.ty == Ty::Dust && y.c != x.c) {
                        return false;
                    }
                }
                for e in 0..6u8 {
                    let n = step(p, e);
                    let src = match g.at(n) {
                        Some(y) if y.ty == Ty::Torch && opp(e) != y.dir => y.c,
                        Some(y) if y.ty == Ty::Lever => y.c,
                        Some(y) if y.ty == Ty::Rep && y.dir == e => y.c,
                        Some(y) if y.ty == Ty::Solid => y.h,
                        _ => 0,
                    };
                    if src != 0 && !self.dust_src_ok(src, x.c) {
                        return false;
                    }
                }
            }
            Ty::Solid => {
                if !Self::sub(g.strong_mask(p), x.h) {
                    return false;
                }
                // Readers: torches on it, repeaters behind it.
                for e in 0..6u8 {
                    let n = step(p, e);
                    if let Some(y) = g.at(n) {
                        if y.ty == Ty::Torch && step(n, y.dir) == p && x.c != full & !y.c {
                            return false;
                        }
                        if y.ty == Ty::Rep && step(n, y.dir) == p && x.c != y.c {
                            return false;
                        }
                    }
                }
            }
            Ty::Rep => {
                if let Some(y) = g.at(step(p, x.dir)) {
                    let ok = match y.ty {
                        Ty::Rep => y.dir == x.dir && y.c == x.c,
                        _ => y.c == x.c,
                    };
                    if !ok {
                        return false;
                    }
                }
                if let Some(y) = g.at(step(p, opp(x.dir))) {
                    if y.ty == Ty::Rep && y.dir == x.dir && y.c != x.c {
                        return false;
                    }
                }
            }
            Ty::Lever if self.phi => {
                let dim = g.dim;
                if !(p[0] == 0 || p[1] == 0 || p[0] == dim[0] - 1 || p[1] == dim[1] - 1) {
                    return false;
                }
            }
            _ => {}
        }
        true
    }

    fn place(&mut self, i: usize, cell: Cell, item: Item) -> bool {
        self.grid.cells[i] = Some(cell);
        match item {
            Item::Node(k) => self.uses[k] += 1,
            Item::Lever(k) => self.lever_used[k] = true,
        }
        self.placed.push(i);
        let p = self.grid.pos(i);
        for dx in -2..=2 {
            for dy in -2..=2 {
                for dz in -2..=2 {
                    if !self.local_ok([p[0] + dx, p[1] + dy, p[2] + dz]) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn unplace(&mut self, i: usize, item: Item) {
        self.grid.cells[i] = None;
        match item {
            Item::Node(k) => self.uses[k] -= 1,
            Item::Lever(k) => self.lever_used[k] = false,
        }
        self.placed.pop();
    }

    /// Promised dust sources: placed torches, levers, facing repeaters, and blocks with a
    /// strong mask (their own demand makes them strong).
    fn dust_promise(&self, p: [i32; 3]) -> u64 {
        let g = &self.grid;
        let mut m = 0;
        for e in 0..6u8 {
            match g.at(step(p, e)) {
                Some(y) if y.ty == Ty::Torch && opp(e) != y.dir => m |= y.c,
                Some(y) if y.ty == Ty::Lever => m |= y.c,
                Some(y) if y.ty == Ty::Rep && y.dir == e => m |= y.c,
                Some(y) if y.ty == Ty::Solid => m |= y.h,
                _ => {}
            }
        }
        m
    }

    /// The placed dust connected to dust `i` (Lean `dustNeighbors`, current geometry).
    fn dust_comp(&self, i: usize) -> Vec<usize> {
        let g = &self.grid;
        let mut comp = vec![i];
        let mut k = 0;
        while k < comp.len() {
            for n in g.dust_neighbors(g.pos(comp[k])) {
                let j = g.idx(n).unwrap();
                if !comp.contains(&j) {
                    comp.push(j);
                }
            }
            k += 1;
        }
        comp
    }

    fn demand_of(&self, i: usize) -> Option<Demand> {
        let g = &self.grid;
        let x = g.cells[i].unwrap();
        let p = g.pos(i);
        if let Some(s) = g.support_of(p, x) {
            if g.at(s).is_none() {
                return Some(Demand::Support(i));
            }
        }
        match x.ty {
            Ty::Dust => {
                let promise = self.dust_comp(i).iter().fold(0, |m, &j| m | self.dust_promise(g.pos(j)));
                let miss = x.c & !promise;
                (miss != 0).then(|| Demand::DustBit(i, miss & miss.wrapping_neg()))
            }
            Ty::Solid => {
                let miss = x.h & !g.strong_mask(p);
                if miss != 0 {
                    return Some(Demand::StrongBit(i, miss & miss.wrapping_neg()));
                }
                let miss = x.c & !(x.h | g.weak_mask(p));
                (miss != 0).then(|| Demand::WeakBit(i, miss & miss.wrapping_neg()))
            }
            Ty::Rep => g.at(step(p, x.dir)).is_none().then_some(Demand::RepIn(i)),
            _ => None,
        }
    }

    /// Node items of a type whose class satisfies `ok`.
    fn items(&self, ty: Kind, ok: impl Fn(u64, u64) -> bool) -> Vec<(Item, u64, u64)> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == ty && ok(n.c, n.h))
            .map(|(k, n)| (Item::Node(k), n.c, n.h))
            .collect()
    }

    fn levers(&self, ok: impl Fn(u64) -> bool) -> Vec<(Item, u64)> {
        (0..self.inst.inputs.len())
            .filter(|&k| !self.lever_used[k] && ok(self.inst.inputs[k]))
            .map(|k| (Item::Lever(k), self.inst.inputs[k]))
            .collect()
    }

    fn empty(&self, p: [i32; 3]) -> Option<usize> {
        self.grid.idx(p).filter(|&i| self.grid.cells[i].is_none())
    }

    fn candidates(&self, d: Demand) -> Vec<(usize, Cell, Item)> {
        let g = &self.grid;
        let full = self.full();
        let mut out = Vec::new();
        let cell = |ty, dir, c, h| Cell { ty, dir, c, h };
        let torches_at = |out: &mut Vec<(usize, Cell, Item)>, n: [i32; 3], t: &[(Item, u64, u64)], avoid: Option<[i32; 3]>| {
            if let Some(i) = self.empty(n) {
                for &(item, c, _) in t {
                    for a in ATTACH {
                        if Some(step(n, a)) != avoid {
                            out.push((i, cell(Ty::Torch, a, c, 0), item));
                        }
                    }
                }
            }
        };
        match d {
            Demand::Support(i) => {
                let x = g.cells[i].unwrap();
                let s = g.support_of(g.pos(i), x).unwrap();
                if let Some(j) = self.empty(s) {
                    let ok = |c: u64, h: u64| match x.ty {
                        Ty::Dust => Self::sub(x.c, c),
                        Ty::Torch => c == full & !x.c,
                        Ty::Lever => Self::sub(x.c, h),
                        _ => true,
                    };
                    for (item, c, h) in self.items(Kind::S, ok) {
                        out.push((j, cell(Ty::Solid, 0, c, h), item));
                    }
                }
            }
            Demand::DustBit(i, bit) => {
                let x = g.cells[i].unwrap();
                let fits = |c: u64| c & bit != 0 && self.dust_src_ok(c, x.c);
                let ts = self.items(Kind::T, |c, _| fits(c));
                let rs = self.items(Kind::R, |c, _| fits(c));
                let ss = self.items(Kind::S, |_, h| fits(h));
                let ls = self.levers(fits);
                // A source beside any dust of the wire.
                let comp = self.dust_comp(i);
                for &ci in &comp {
                    let p = g.pos(ci);
                    for e in 0..6u8 {
                        if e == DOWN {
                            continue;
                        }
                        let n = step(p, e);
                        let Some(j) = self.empty(n) else { continue };
                        torches_at(&mut out, n, &ts, Some(p));
                        for &(item, c) in &ls {
                            for a in ATTACH {
                                if step(n, a) != p {
                                    out.push((j, cell(Ty::Lever, a, c, 0), item));
                                }
                            }
                        }
                        if e < 4 {
                            for &(item, c, _) in &rs {
                                out.push((j, cell(Ty::Rep, e, c, 0), item));
                            }
                        }
                        for &(item, c, h) in &ss {
                            out.push((j, cell(Ty::Solid, 0, c, h), item));
                        }
                    }
                }
                // Or extend the wire by one more dust of the same node: flat, up a stair
                // onto a placed block, or down a stair past an empty cell.
                if let Some(k) = self.nodes.iter().position(|n| n.kind == Kind::D && n.c == x.c) {
                    let mut seen = Vec::new();
                    for &ci in &comp {
                        let p = g.pos(ci);
                        for d in 0..4u8 {
                            let n = step(p, d);
                            let mut sites = vec![n];
                            if g.solid(n) && !g.solid(step(p, UP)) {
                                sites.push(step(n, UP));
                            }
                            if self.empty(n).is_some() {
                                sites.push(step(n, DOWN));
                            }
                            for q in sites {
                                if let Some(j) = self.empty(q) {
                                    if !seen.contains(&j) {
                                        seen.push(j);
                                        out.push((j, cell(Ty::Dust, 0, x.c, 0), Item::Node(k)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Demand::StrongBit(i, bit) => {
                let x = g.cells[i].unwrap();
                let p = g.pos(i);
                let fits = |c: u64| c & bit != 0 && Self::sub(c, x.h);
                let ts = self.items(Kind::T, |c, _| fits(c));
                torches_at(&mut out, step(p, DOWN), &ts, None);
                for (item, c) in self.levers(fits) {
                    for e in [EAST, WEST, NORTH, SOUTH, UP] {
                        if let Some(j) = self.empty(step(p, e)) {
                            out.push((j, cell(Ty::Lever, opp(e), c, 0), item));
                        }
                    }
                }
                for (item, c, _) in self.items(Kind::R, |c, _| fits(c)) {
                    for e in 0..4u8 {
                        if let Some(j) = self.empty(step(p, e)) {
                            out.push((j, cell(Ty::Rep, e, c, 0), item));
                        }
                    }
                }
            }
            Demand::WeakBit(i, bit) => {
                let x = g.cells[i].unwrap();
                let p = g.pos(i);
                let ds = self.items(Kind::D, |c, _| c & bit != 0 && Self::sub(c, x.c));
                for e in [UP, EAST, WEST, NORTH, SOUTH] {
                    if let Some(j) = self.empty(step(p, e)) {
                        for &(item, c, _) in &ds {
                            out.push((j, cell(Ty::Dust, 0, c, 0), item));
                        }
                    }
                }
            }
            Demand::RepIn(i) => {
                let x = g.cells[i].unwrap();
                let n = step(g.pos(i), x.dir);
                if let Some(j) = self.empty(n) {
                    for (item, c, _) in self.items(Kind::D, |c, _| c == x.c) {
                        out.push((j, cell(Ty::Dust, 0, c, 0), item));
                    }
                    let ts = self.items(Kind::T, |c, _| c == x.c);
                    torches_at(&mut out, n, &ts, None);
                    for (item, c) in self.levers(|c| c == x.c) {
                        for a in ATTACH {
                            out.push((j, cell(Ty::Lever, a, c, 0), item));
                        }
                    }
                    for (item, c, _) in self.items(Kind::R, |c, _| c == x.c) {
                        out.push((j, cell(Ty::Rep, x.dir, c, 0), item));
                    }
                    for (item, c, h) in self.items(Kind::S, |c, _| c == x.c) {
                        out.push((j, cell(Ty::Solid, 0, c, h), item));
                    }
                }
            }
            Demand::Output(o) => {
                // Every empty cell, nearest to the placed cells first (a later output
                // shares nodes with what is placed, so it is usually close).
                let dist = |j: usize| {
                    let q = g.pos(j);
                    self.placed
                        .iter()
                        .map(|&k| {
                            let r = g.pos(k);
                            (q[0] - r[0]).abs() + (q[1] - r[1]).abs() + (q[2] - r[2]).abs()
                        })
                        .min()
                        .unwrap_or(0)
                };
                let mut js: Vec<(i32, usize)> = (0..g.cells.len()).filter(|&j| g.cells[j].is_none()).map(|j| (dist(j), j)).collect();
                js.sort();
                for (_, j) in js {
                    out.extend(self.output_cells(j, o));
                }
            }
        }
        out
    }

    fn output_cells(&self, j: usize, o: u64) -> Vec<(usize, Cell, Item)> {
        let mut out = Vec::new();
        for (k, n) in self.nodes.iter().enumerate() {
            if n.c != o {
                continue;
            }
            match n.kind {
                Kind::D => out.push((j, Cell { ty: Ty::Dust, dir: 0, c: o, h: 0 }, Item::Node(k))),
                Kind::T => {
                    for a in ATTACH {
                        out.push((j, Cell { ty: Ty::Torch, dir: a, c: o, h: 0 }, Item::Node(k)));
                    }
                }
                Kind::R => {
                    for d in 0..4 {
                        out.push((j, Cell { ty: Ty::Rep, dir: d, c: o, h: 0 }, Item::Node(k)));
                    }
                }
                Kind::S => {}
            }
        }
        out
    }

    fn shows(&self, o: u64) -> bool {
        self.placed.iter().any(|&i| {
            let x = self.grid.cells[i].unwrap();
            x.c == o && matches!(x.ty, Ty::Dust | Ty::Torch | Ty::Rep)
        })
    }

    fn dfs(&mut self) {
        if self.res.witness.is_some() || self.res.aborted {
            return;
        }
        self.res.visits += 1;
        if self.max_visits > 0 && self.res.visits > self.max_visits {
            self.res.aborted = true;
            return;
        }
        // The open demand with the fewest candidates.
        let mut best: Option<Vec<(usize, Cell, Item)>> = None;
        for k in 0..self.placed.len() {
            if let Some(d) = self.demand_of(self.placed[k]) {
                let c = self.candidates(d);
                if best.as_ref().is_none_or(|b| c.len() < b.len()) {
                    let empty = c.is_empty();
                    best = Some(c);
                    if empty {
                        return;
                    }
                }
            }
        }
        if best.is_none() {
            if let Some(&(_, o)) = self.inst.outputs.iter().find(|(_, o)| !self.shows(*o)) {
                best = Some(self.candidates(Demand::Output(o)));
            }
        }
        let Some(cands) = best else {
            self.complete();
            return;
        };
        for (i, cell, item) in cands {
            let fresh = match item {
                Item::Node(k) => self.uses[k] == 0,
                Item::Lever(_) => true,
            };
            // Cells after this one: every node and lever still owed.
            let owed = self.owed() - usize::from(fresh);
            if self.placed.len() + 1 + owed > self.budget {
                continue;
            }
            if self.place(i, cell, item) {
                self.dfs();
            }
            self.unplace(i, item);
            if self.res.witness.is_some() || self.res.aborted {
                return;
            }
        }
    }

    fn complete(&mut self) {
        if self.owed() != 0 {
            return;
        }
        self.res.complete_candidates += 1;
        let g = &self.grid;
        if g.settled_by_classes(self.full()).is_err() || g.stages().is_none() || !g.wires_one_class() || (self.phi && !g.phi_rules_ok()) {
            return;
        }
        if self.inst.simulate(g).is_ok() {
            self.res.witness = Some(g.clone());
        }
    }

    /// Search with the first output on every cell of one mirror quadrant (the physics is
    /// invariant under the x and y box mirrors).
    pub(super) fn run(mut self) -> EmbedResult {
        let o = self.inst.outputs[self.first].1;
        let dim = self.grid.dim;
        'outer: for i in 0..self.grid.cells.len() {
            let p = self.grid.pos(i);
            if 2 * p[0] > dim[0] - 1 || 2 * p[1] > dim[1] - 1 {
                continue;
            }
            for (j, cell, item) in self.output_cells(i, o) {
                if self.place(j, cell, item) {
                    self.dfs();
                }
                self.unplace(j, item);
                if self.res.witness.is_some() || self.res.aborted {
                    break 'outer;
                }
            }
        }
        self.res
    }
}

/// Parses a survivor line of `geo_bound`'s `GEOSET` output (`T(0x2) S(0x6,0x0) ...`).
pub(super) fn parse_nodes(s: &str) -> Vec<Nd> {
    s.split_whitespace()
        .filter_map(|t| {
            let (k, rest) = t.split_once('(')?;
            let rest = rest.trim_end_matches(')');
            let mut it = rest.split(',').map(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).unwrap());
            let c = it.next()?;
            let h = it.next().unwrap_or(0);
            let kind = match k {
                "T" => Kind::T,
                "S" => Kind::S,
                "D" => Kind::D,
                "R" => Kind::R,
                _ => return None,
            };
            Some(Nd { kind, c, h })
        })
        .collect()
}

pub(super) fn fmt_nodes(w: &[Nd]) -> String {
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

/// The witness as a Lean block list (`Pos × Block × class × stage`).
pub(super) fn lean_rows(g: &Grid) -> String {
    let stage = g.stages().unwrap();
    let dir4 = |d: u8| ["east", "west", "north", "south"][d as usize];
    let attach = |d: u8| if d == DOWN { ".floor".to_string() } else { format!("(.wall .{})", dir4(d)) };
    let mut rows = Vec::new();
    for i in 0..g.cells.len() {
        let Some(x) = g.cells[i] else { continue };
        let p = g.pos(i);
        let b = match x.ty {
            Ty::Solid => ".solid".to_string(),
            Ty::Dust => ".dust".to_string(),
            Ty::Torch => format!(".torch {}", attach(x.dir)),
            Ty::Rep => format!(".repeater .{}", dir4(x.dir)),
            Ty::Lever => format!(".switch {}", attach(x.dir)),
        };
        rows.push(format!("(⟨{}, {}, {}⟩, {b}, {}, {})", p[0], p[1], p[2], x.c, stage[i]));
    }
    rows.join(",\n    ")
}

/// The dust level table of a witness for Lean `WitL.lv` (empty when every lit dust is at 15).
pub(super) fn lean_levels(g: &Grid, full: u64) -> String {
    let rows: Vec<String> = g
        .level_table(full)
        .iter()
        .map(|(i, lv)| {
            let p = g.pos(*i);
            let l: Vec<String> = lv.iter().map(|v| v.to_string()).collect();
            format!("(⟨{}, {}, {}⟩, [{}])", p[0], p[1], p[2], l.join(", "))
        })
        .collect();
    format!("[{}]", rows.join(", "))
}

/// The witness as `TreeLibraryPhi` cells (`(position, SearchSpec.kindOf code)`) and the
/// lever bit map `σ` (input index per lever, levers in `Box.cells` order: `x`, then `y`,
/// then `z`).
pub(super) fn lean_phi_cells(g: &Grid, inputs: &[u64]) -> (String, String) {
    let mut cells = Vec::new();
    let mut levers = Vec::new();
    for i in 0..g.cells.len() {
        let Some(x) = g.cells[i] else { continue };
        let p = g.pos(i);
        let wall = |d: u8| match d {
            EAST => 0,
            WEST => 1,
            SOUTH => 2,
            NORTH => 3,
            _ => unreachable!(),
        };
        let code = match x.ty {
            Ty::Solid => 1,
            Ty::Dust => 2,
            Ty::Torch => {
                if x.dir == DOWN {
                    3
                } else {
                    4 + wall(x.dir)
                }
            }
            Ty::Rep => 8 + wall(x.dir),
            Ty::Lever => {
                levers.push((p[0], p[1], p[2], inputs.iter().position(|&m| m == x.c).unwrap()));
                if x.dir == DOWN {
                    12
                } else {
                    13 + wall(x.dir)
                }
            }
        };
        cells.push(format!("(⟨{}, {}, {}⟩, {code})", p[0], p[1], p[2]));
    }
    levers.sort();
    let sigma: Vec<String> = levers.iter().map(|l| l.3.to_string()).collect();
    (format!("[{}]", cells.join(", ")), format!("[{}]", sigma.join(", ")))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::transform::place_and_route::local_placer::spec_search::{class_bound, geo_bound};
    use rayon::prelude::*;

    pub(super) fn instances() -> Vec<(&'static str, Vec<(&'static str, &'static str)>)> {
        vec![
            ("xor2", vec![("out", "a^b")]),
            ("xnor2", vec![("out", "~(a^b)")]),
            ("half_adder", vec![("s", "a^b"), ("c", "a&b")]),
            ("mux", vec![("out", "(a&~s)|(b&s)")]),
            ("and3", vec![("out", "a&b&c")]),
        ]
    }

    #[test]
    fn sparse_stages_follow_physical_positions() {
        let mut g = Grid::new([3, 3, 3]);
        let cell = |ty| Some(Cell { ty, dir: DOWN, c: 0, h: 0 });
        g.cells[4] = cell(Ty::Solid);
        g.cells[13] = cell(Ty::Torch);
        g.cells[22] = cell(Ty::Solid);
        let stages = g.stages().unwrap();
        assert_eq!((stages[0], stages[4], stages[13], stages[22]), (0, 0, 1, 1));
        // A missing support must not alias a different dense vertex.
        g.cells[4] = None;
        assert!(g.stages().is_none());
    }

    #[test]
    fn stages_reject_feedback_through_torch_support() {
        let mut g = Grid::new([2, 1, 2]);
        let cell = |ty, dir| Some(Cell { ty, dir, c: 0, h: 0 });
        g.cells[0] = cell(Ty::Torch, EAST);
        g.cells[1] = cell(Ty::Solid, DOWN);
        g.cells[2] = cell(Ty::Solid, DOWN);
        assert!(g.stages().is_some());
        // The powered block above the torch feeds dust on the torch's support.
        g.cells[3] = cell(Ty::Dust, DOWN);
        assert!(g.stages().is_none());
    }

    fn assignments(name: &str) -> Vec<(&'static str, &'static str)> {
        instances().into_iter().find(|(n, _)| *n == name).unwrap().1
    }

    /// The first merged XOR2 survivor at budget 14 (`docs/geometric_network_bound.md` 10.1).
    const XOR14_SURVIVOR: &str =
        "T(0x2) T(0x3) T(0x4) T(0x5) S(0x6,0x0) S(0xa,0xa) S(0xb,0x0) S(0xc,0xc) S(0xd,0x0) D(0x6) D(0xb) D(0xd)";

    /// The embedder rediscovers a 14-block merged XOR2 layout from survivor 1 alone, in
    /// the benchmark box 2x6x4, and the layout passes the simulator.
    #[test]
    fn embeds_merged_xor14_survivor() {
        let inst = Instance::new(&assignments("xor2"));
        let nodes = parse_nodes(XOR14_SURVIVOR);
        assert_eq!(nodes.len(), 12);
        let t = Instant::now();
        let r = Embedder::new(&inst, true, &nodes, [2, 6, 4], 14, 0).run();
        let g = r.witness.expect("a 14-block witness");
        println!("visits={} time={:.3}s\n{}", r.visits, t.elapsed().as_secs_f64(), g.picture());
        assert!(g.blocks() <= 14);
        g.settled_by_classes(inst.full).unwrap();
        assert!(g.stages().is_some());
        inst.simulate(&g).unwrap();
    }

    /// The hand-built witness of `merged_xor14.rs` passes the class-level S0 check (a
    /// cross-check of this file's evaluator against the Lean-verified layout).
    #[test]
    fn evaluator_accepts_known_xor14() {
        let inst = Instance::new(&assignments("xor2"));
        let g = grid_of([2, 3, 4], &super::super::merged_xor14::layout());
        g.settled_by_classes(inst.full).unwrap();
        assert!(g.stages().is_some());
        inst.simulate(&g).unwrap();
    }

    /// A grid from `(x, y, z, kind, class)` rows; blocks get the strong mask they show.
    pub(in crate::transform::place_and_route::local_placer::spec_search) fn grid_of(dim: [i32; 3], rows: &[(usize, usize, usize, CellKind, u64)]) -> Grid {
        let mut g = Grid::new(dim);
        let dir = |d: Direction| match d {
            Direction::East => EAST,
            Direction::West => WEST,
            Direction::North => NORTH,
            Direction::South => SOUTH,
            Direction::Top => UP,
            Direction::Bottom => DOWN,
            Direction::None => unreachable!(),
        };
        for &(x, y, z, kind, c) in rows {
            let (ty, d) = match kind {
                CellKind::Solid => (Ty::Solid, 0),
                CellKind::Dust => (Ty::Dust, 0),
                CellKind::Torch(d) => (Ty::Torch, dir(d)),
                CellKind::Repeater(d) => (Ty::Rep, dir(d)),
                CellKind::Switch(d) => (Ty::Lever, dir(d)),
                CellKind::Air => continue,
            };
            let i = g.idx([x as i32, y as i32, z as i32]).unwrap();
            g.cells[i] = Some(Cell { ty, dir: d, c, h: 0 });
        }
        for i in 0..g.cells.len() {
            if g.cells[i].is_some_and(|x| x.ty == Ty::Solid) {
                let h = g.strong_mask(g.pos(i));
                g.cells[i].as_mut().unwrap().h = h;
            }
        }
        g
    }

    /// The embedder's witnesses (`docs/survivor_witness.md`): `(instance, box, blocks,
    /// rows)`. Each passes the class-level S0 check, has a `GateAcyclic` stage, has the
    /// stated block count and passes the simulator (every case, every transition, torch
    /// burnout). The Lean twins are `SurvivorWitness.{xnor15, and3_12, mux17, muxD18,
    /// haM18}` and `SurvivorWitnessPhi.muxD18b` (the second 18-block MUX, Φ box rules on).
    pub(in crate::transform::place_and_route::local_placer::spec_search) fn witnesses() -> Vec<(&'static str, [i32; 3], usize, Vec<(usize, usize, usize, CellKind, u64)>)> {
        use CellKind::*;
        use Direction::*;
        vec![
        ("xnor2", [2, 6, 4], 15, vec![(0, 0, 0, Torch(East), 9), (1, 0, 0, Solid, 6), (1, 0, 1, Dust, 6), (1, 1, 1, Torch(North), 2), (1, 2, 1, Solid, 13), (0, 0, 2, Solid, 11), (1, 0, 2, Torch(West), 4), (0, 1, 2, Solid, 10), (0, 2, 2, Torch(South), 5), (1, 2, 2, Dust, 13), (0, 0, 3, Dust, 11), (1, 0, 3, Torch(North), 3), (0, 1, 3, Switch(Bottom), 10), (1, 1, 3, Solid, 12), (1, 2, 3, Switch(South), 12)]),
        ("and3", [3, 6, 4], 12, vec![(0, 0, 0, Torch(East), 128), (1, 0, 0, Solid, 127), (2, 0, 0, Solid, 240), (0, 1, 0, Switch(East), 170), (1, 1, 0, Solid, 170), (2, 1, 0, Switch(South), 240), (0, 0, 1, Torch(North), 51), (1, 0, 1, Dust, 127), (2, 0, 1, Torch(Bottom), 15), (0, 1, 1, Solid, 204), (1, 1, 1, Torch(Bottom), 85), (0, 2, 1, Switch(South), 204)]),
        ("mux", [3, 6, 4], 17, vec![(0, 0, 0, Solid, 202), (0, 0, 1, Dust, 202), (1, 0, 1, Torch(East), 10), (2, 0, 1, Solid, 245), (0, 1, 1, Torch(North), 192), (0, 2, 1, Solid, 63), (0, 3, 1, Solid, 204), (1, 3, 1, Switch(West), 204), (1, 0, 2, Torch(North), 85), (2, 0, 2, Dust, 245), (1, 1, 2, Solid, 170), (2, 1, 2, Switch(North), 240), (0, 2, 2, Dust, 63), (1, 2, 2, Torch(East), 15), (2, 2, 2, Solid, 240), (0, 3, 2, Torch(Bottom), 51), (1, 1, 3, Switch(Bottom), 170)]),
        ("mux", [3, 6, 4], 18, vec![(1, 0, 0, Torch(North), 85), (1, 1, 0, Solid, 170), (2, 1, 0, Switch(West), 170), (0, 0, 1, Torch(East), 10), (1, 0, 1, Solid, 245), (1, 1, 1, Repeater(North), 240), (2, 1, 1, Torch(North), 15), (1, 2, 1, Switch(East), 240), (2, 2, 1, Solid, 240), (1, 3, 1, Switch(East), 204), (2, 3, 1, Solid, 204), (0, 0, 2, Solid, 202), (1, 0, 2, Repeater(East), 192), (2, 0, 2, Torch(North), 192), (2, 1, 2, Solid, 63), (2, 2, 2, Repeater(North), 51), (2, 3, 2, Torch(Bottom), 51), (0, 0, 3, Dust, 202)]),
        ("mux", [3, 6, 4], 18, vec![(0, 1, 0, Torch(North), 85), (0, 2, 0, Solid, 170), (0, 3, 0, Switch(South), 170), (0, 0, 1, Torch(North), 10), (0, 1, 1, Solid, 245), (0, 2, 1, Repeater(North), 240), (1, 2, 1, Torch(North), 15), (0, 3, 1, Switch(East), 240), (1, 3, 1, Solid, 240), (1, 4, 1, Solid, 204), (2, 4, 1, Switch(West), 204), (0, 0, 2, Solid, 202), (0, 1, 2, Repeater(North), 192), (0, 2, 2, Torch(East), 192), (1, 2, 2, Solid, 63), (1, 3, 2, Repeater(North), 51), (1, 4, 2, Torch(Bottom), 51), (0, 0, 3, Dust, 202)]),
        ("half_adder", [3, 6, 4], 18, vec![(1, 0, 0, Solid, 6), (1, 0, 1, Dust, 6), (2, 0, 1, Torch(North), 2), (2, 1, 1, Solid, 13), (0, 0, 2, Solid, 11), (1, 0, 2, Torch(West), 4), (0, 1, 2, Solid, 12), (1, 1, 2, Switch(West), 12), (2, 1, 2, Dust, 13), (0, 2, 2, Solid, 7), (1, 2, 2, Torch(West), 8), (0, 0, 3, Dust, 11), (1, 0, 3, Switch(North), 10), (0, 1, 3, Torch(Bottom), 3), (1, 1, 3, Solid, 10), (2, 1, 3, Torch(West), 5), (0, 2, 3, Dust, 7), (1, 2, 3, Torch(South), 5)]),
        ]
    }

    /// A dust wire (track W2): an inverter whose output dust is lit through another dust
    /// (level 14). The class-level check reads the level off the wire, the simulator
    /// agrees, and the level table is what Lean `SurvivorWitness.wireInv` lists.
    #[test]
    fn wire_inverter_levels() {
        use CellKind::*;
        use Direction::*;
        let inst = Instance::new(&[("out", "~a")]);
        let rows = vec![
            (0, 0, 1, Solid, 2),
            (0, 0, 2, Switch(Bottom), 2),
            (0, 1, 1, Torch(South), 1),
            (0, 2, 0, Solid, 1),
            (0, 2, 1, Dust, 1),
            (0, 3, 0, Solid, 1),
            (0, 3, 1, Dust, 1),
        ];
        let g = grid_of([1, 4, 3], &rows);
        g.settled_by_classes(inst.full).unwrap();
        assert!(g.stages().is_some() && g.wires_one_class());
        inst.simulate(&g).unwrap();
        let t = g.level_table(inst.full);
        assert_eq!(t.len(), 1);
        assert_eq!(g.pos(t[0].0), [0, 3, 1]);
        assert_eq!(t[0].1, vec![14, 15]);
        println!("{}\n{}\nLEVELS {}", g.picture(), lean_rows(&g), lean_levels(&g, inst.full));
    }

    #[test]
    fn survivor_witnesses_simulate() {
        for (name, dim, n, rows) in witnesses() {
            let inst = Instance::new(&assignments(name));
            let g = grid_of(dim, &rows);
            assert_eq!(g.blocks(), n, "{name}");
            g.settled_by_classes(inst.full).unwrap_or_else(|e| panic!("{name} {n}: {e}"));
            assert!(g.stages().is_some(), "{name} {n}");
            inst.simulate(&g).unwrap_or_else(|e| panic!("{name} {n}: {e}"));
        }
    }

    fn env_flag(n: &str) -> bool {
        std::env::var(n).map(|v| v == "1").unwrap_or(false)
    }

    /// Survivors at a budget, cached under `target/sw/` (one node set per line).
    fn survivors(name: &str, merged: bool, budget: usize) -> Vec<(Vec<Nd>, usize)> {
        let opt = geo_bound::Options {
            support: !env_flag("SW_NO_SUPPORT"),
            interference: !env_flag("SW_NO_SUPPORT"),
            torch_support: !env_flag("SW_NO_SUPPORT"),
            xor_tight: !merged && name == "xor2",
            merged_rep_src: merged,
            ..geo_bound::Options::default()
        };
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "target/sw/{name}-{}-{budget}{}.txt",
            if merged { "merged" } else { "default" },
            if env_flag("SW_NO_SUPPORT") { "-nosupp" } else { "" }
        ));
        if let Ok(text) = std::fs::read_to_string(&path) {
            return text
                .lines()
                .filter_map(|l| {
                    let (v, rest) = l.split_once(' ')?;
                    Some((parse_nodes(rest), v.parse().ok()?))
                })
                .collect();
        }
        let a = assignments(name);
        let logic = LogicGraph::from_assignments(a.iter().map(|(n, e)| (n.to_string(), e.to_string())))
            .unwrap()
            .prepare_place()
            .unwrap();
        let netlist = NorNetlist::from_logic_graph(&logic).unwrap();
        let cp = class_bound::ClassProblem::of_netlist(&netlist, merged).unwrap();
        let p = geo_bound::of_class_problem(&cp);
        let t = Instant::now();
        let (sets, stats) = geo_bound::node_sets_within(&p, opt, budget);
        println!(
            "SURVIVORS {name} merged={merged} budget={budget} sets={} visits={} time={:.1}s",
            sets.len(),
            stats.visits,
            t.elapsed().as_secs_f64()
        );
        let text: String = sets.iter().map(|(s, v)| format!("{v} {}\n", fmt_nodes(s))).collect();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        sets
    }

    /// Measurement: `SW_ONLY=xor2 SW_MERGED=1 SW_BUDGET=14 SW_BOX=2x6x4` embeds every
    /// survivor at the budget (`SW_MAX_VISITS` per survivor, 0 = no limit).
    #[test]
    #[ignore = "measurement"]
    fn survivor_witness_search() {
        let name = std::env::var("SW_ONLY").unwrap_or_else(|_| "xor2".into());
        let merged = env_flag("SW_MERGED");
        let budget: usize = std::env::var("SW_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(14);
        let dim: Vec<i32> = std::env::var("SW_BOX")
            .unwrap_or_else(|_| "2x6x4".into())
            .split('x')
            .map(|v| v.parse().unwrap())
            .collect();
        let max_visits: u64 = std::env::var("SW_MAX_VISITS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000_000);
        // `SW_EXTRA=k`: embed the budget-`B` survivors within `B + k` blocks (copies of
        // nodes, dust wires). `SW_PHI=1`: the free-pin Φ box rules. `SW_SETS=a,b`: only
        // these survivor indices.
        let extra: usize = std::env::var("SW_EXTRA").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let phi = env_flag("SW_PHI");
        // `SW_FIRST=k`: place output `k` first (`NorNetlist` order; the half adder's
        // outputs are `c` then `s`, so `SW_FIRST=1` starts from the sum).
        let first: usize = std::env::var("SW_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let only: Option<Vec<usize>> = std::env::var("SW_SETS").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect());
        let inst = Instance::new(&assignments(&name));
        // `SW_SURV=xor2 SW_ADD="T(0x8) S(0x7,0x0) D(0x7)"`: embed another instance's
        // survivors (same inputs) with extra nodes added to every set, a heuristic node
        // set for a composite circuit (no lower-bound meaning).
        let surv = std::env::var("SW_SURV").unwrap_or_else(|_| name.clone());
        let add = parse_nodes(&std::env::var("SW_ADD").unwrap_or_default());
        let sets: Vec<(Vec<Nd>, usize)> = survivors(&surv, merged, budget)
            .into_iter()
            .map(|(mut s, v)| {
                s.extend(add.iter().copied());
                (s, v + add.len())
            })
            .collect();
        let t = Instant::now();
        let results: Vec<(usize, EmbedResult, f64)> = sets
            .par_iter()
            .enumerate()
            .filter(|(k, _)| only.as_ref().is_none_or(|o| o.contains(k)))
            .map(|(k, (nodes, _))| {
                let t = Instant::now();
                let r = Embedder::new(&inst, merged, nodes, [dim[0], dim[1], dim[2]], budget + extra, max_visits).with_phi(phi).with_first_output(first).run();
                (k, r, t.elapsed().as_secs_f64())
            })
            .collect();
        let mut found = 0;
        for (k, r, secs) in &results {
            println!(
                "SWSET {name} merged={merged} budget={budget}+{extra} phi={phi} set={k} value={} nodes={} found={} blocks={} visits={} complete={} aborted={} time={secs:.3}s [{}]",
                sets[*k].1,
                sets[*k].0.len(),
                r.witness.is_some(),
                r.witness.as_ref().map_or(0, |g| g.blocks()),
                r.visits,
                r.complete_candidates,
                r.aborted,
                fmt_nodes(&sets[*k].0)
            );
            if let Some(g) = &r.witness {
                found += 1;
                println!("{}", g.picture());
                println!("RUST {:?}", g.rows());
                println!("LEAN\n    {}", lean_rows(g));
                println!("LEVELS {}", lean_levels(g, inst.full));
                let (cells, sigma) = lean_phi_cells(g, &inst.inputs);
                println!("PHICELLS {cells}\nPHISIGMA {sigma}");
            }
        }
        println!(
            "SWSUMMARY {name} merged={merged} budget={budget}+{extra} phi={phi} box={dim:?} sets={} found={found} aborted={} time={:.3}s",
            sets.len(),
            results.iter().filter(|r| r.1.aborted).count(),
            t.elapsed().as_secs_f64()
        );
    }
}
