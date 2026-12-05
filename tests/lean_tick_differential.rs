//! Differential test P5: tick-by-tick runs of the Rust simulator against the
//! Lean S1 tick semantics (`formal/RedstoneFormal/Tick.lean`, executed by
//! `lake exe tick-check`).
//!
//! Plan and results: `docs/lean_g1_run_observation.md`. The worlds are the
//! ones of P1 (every admissible world of the small boxes, one per symmetry
//! class) and P2 (seeded 4x4x3 samples); the generator below is a copy of the
//! one in `tests/lean_differential.rs` and the pinned counts tie the two
//! together. For each world this test records, per simulator cycle, which
//! torches, repeaters and levers are lit:
//!
//! * `fresh` runs: `from_settled_with_limits_and_trace` with the levers set to
//!   input `k` (all torches lit at the start, as the simulator does);
//! * `trans` runs: from the fresh settled state of input `j`, drive the levers
//!   to `k` (`drive_inputs_with_limits`), with burnout counted.
//!
//! `lake exe tick-check ../target/lean-tick` replays the same start in Lean
//! and classifies every run.

#![allow(dead_code)]

use std::fs;
use std::io::Write as _;
use std::path::PathBuf;

use rayon::prelude::*;
use redstone_compiler::world::block::{Block, BlockKind, Direction, RedstoneState};
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::Simulator;
use redstone_compiler::world::{World, World3D};
use serde_json::{json, Value};

// ---- copied from tests/lean_differential.rs (generator) ----

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Dir4 {
    East = 0,
    West = 1,
    North = 2,
    South = 3,
}

impl Dir4 {
    const ALL: [Dir4; 4] = [Dir4::East, Dir4::West, Dir4::North, Dir4::South];

    fn delta(self) -> [i64; 3] {
        match self {
            Dir4::East => [1, 0, 0],
            Dir4::West => [-1, 0, 0],
            Dir4::North => [0, 1, 0],
            Dir4::South => [0, -1, 0],
        }
    }

    fn from_delta(dx: i64, dy: i64) -> Self {
        match (dx, dy) {
            (1, 0) => Dir4::East,
            (-1, 0) => Dir4::West,
            (0, 1) => Dir4::North,
            (0, -1) => Dir4::South,
            _ => unreachable!("not a horizontal unit step"),
        }
    }

    fn opposite(self) -> Self {
        match self {
            Dir4::East => Dir4::West,
            Dir4::West => Dir4::East,
            Dir4::North => Dir4::South,
            Dir4::South => Dir4::North,
        }
    }

    fn is_perp(self, other: Dir4) -> bool {
        (self.delta()[0] == 0) != (other.delta()[0] == 0)
    }

    fn name(self) -> &'static str {
        match self {
            Dir4::East => "east",
            Dir4::West => "west",
            Dir4::North => "north",
            Dir4::South => "south",
        }
    }

    fn rust(self) -> Direction {
        match self {
            Dir4::East => Direction::East,
            Dir4::West => Direction::West,
            Dir4::North => Direction::North,
            Dir4::South => Direction::South,
        }
    }

    fn redstone_bit(self) -> usize {
        match self {
            Dir4::East => RedstoneState::East as usize,
            Dir4::West => RedstoneState::West as usize,
            Dir4::North => RedstoneState::North as usize,
            Dir4::South => RedstoneState::South as usize,
        }
    }
}

/// Where a torch or lever hangs: the direction of its supporting block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attach {
    Floor,
    Wall(Dir4),
}

impl Attach {
    const ALL: [Attach; 5] = [
        Attach::Floor,
        Attach::Wall(Dir4::East),
        Attach::Wall(Dir4::West),
        Attach::Wall(Dir4::North),
        Attach::Wall(Dir4::South),
    ];

    fn delta(self) -> [i64; 3] {
        match self {
            Attach::Floor => [0, 0, -1],
            Attach::Wall(d) => d.delta(),
        }
    }

    fn code(self) -> u8 {
        match self {
            Attach::Floor => 0,
            Attach::Wall(d) => 1 + d as u8,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Attach::Floor => "floor",
            Attach::Wall(d) => d.name(),
        }
    }

    fn rust(self) -> Direction {
        match self {
            Attach::Floor => Direction::Bottom,
            Attach::Wall(d) => d.rust(),
        }
    }

    fn map(self, f: impl Fn(Dir4) -> Dir4) -> Self {
        match self {
            Attach::Floor => Attach::Floor,
            Attach::Wall(d) => Attach::Wall(f(d)),
        }
    }
}

/// `Repeater(d)` reads from side `d` and drives `d.opposite()`, as in rsdsl and
/// the Rust block's `direction`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Air,
    Solid,
    Dust,
    Torch(Attach),
    Repeater(Dir4),
    Switch(Attach),
}

impl Kind {
    fn code(self) -> u8 {
        match self {
            Kind::Air => 0,
            Kind::Solid => 1,
            Kind::Dust => 2,
            Kind::Torch(a) => 3 + a.code(),
            Kind::Repeater(d) => 8 + d as u8,
            Kind::Switch(a) => 12 + a.code(),
        }
    }

    fn map_dirs(self, f: impl Fn(Dir4) -> Dir4) -> Self {
        match self {
            Kind::Torch(a) => Kind::Torch(a.map(f)),
            Kind::Repeater(d) => Kind::Repeater(f(d)),
            Kind::Switch(a) => Kind::Switch(a.map(f)),
            other => other,
        }
    }
}

const DIR6: [[i64; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

fn add(p: [i64; 3], d: [i64; 3]) -> [i64; 3] {
    [p[0] + d[0], p[1] + d[1], p[2] + d[2]]
}

fn sub(p: [i64; 3], d: [i64; 3]) -> [i64; 3] {
    [p[0] - d[0], p[1] - d[1], p[2] - d[2]]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dim {
    x: usize,
    y: usize,
    z: usize,
}

impl Dim {
    const fn new(x: usize, y: usize, z: usize) -> Self {
        Self { x, y, z }
    }

    fn cells(self) -> usize {
        self.x * self.y * self.z
    }

    fn pos(self, i: usize) -> [i64; 3] {
        [
            (i % self.x) as i64,
            ((i / self.x) % self.y) as i64,
            (i / (self.x * self.y)) as i64,
        ]
    }

    fn index(self, p: [i64; 3]) -> Option<usize> {
        let inside = |v: i64, n: usize| v >= 0 && (v as usize) < n;
        (inside(p[0], self.x) && inside(p[1], self.y) && inside(p[2], self.z))
            .then(|| p[0] as usize + self.x * (p[1] as usize + self.y * p[2] as usize))
    }

    fn position(self, i: usize) -> Position {
        let p = self.pos(i);
        Position(p[0] as usize, p[1] as usize, p[2] as usize)
    }

    fn label(self) -> String {
        format!("{}x{}x{}", self.x, self.y, self.z)
    }
}

fn key(dim: Dim, i: usize) -> String {
    let p = dim.pos(i);
    format!("{},{},{}", p[0], p[1], p[2])
}

/// Outside the box is air (`@outside(Air)` in the model).
fn kind_at(dim: Dim, w: &[Kind], p: [i64; 3]) -> Kind {
    dim.index(p).map_or(Kind::Air, |i| w[i])
}

/// The model's Domain: the kinds `choice Kind` offers a cell of the box when
/// nothing is fixed, there are no outputs (so no repeater points out of the
/// box) and every lever site is allowed.
fn domain(dim: Dim, i: usize) -> Vec<Kind> {
    let p = dim.pos(i);
    let has = |d: [i64; 3]| dim.index(add(p, d)).is_some();
    let below = [0, 0, -1];
    let mut kinds = vec![Kind::Air, Kind::Solid];
    if has(below) {
        kinds.push(Kind::Dust);
    }
    for a in Attach::ALL {
        if has(a.delta()) {
            kinds.push(Kind::Torch(a));
        }
    }
    for d in Dir4::ALL {
        if has(below) && has(d.delta()) && has(d.opposite().delta()) {
            kinds.push(Kind::Repeater(d));
        }
    }
    for a in Attach::ALL {
        if has(a.delta()) {
            kinds.push(Kind::Switch(a));
        }
    }
    kinds
}

fn needs_solid_below(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::Dust | Kind::Repeater(_) | Kind::Torch(Attach::Floor) | Kind::Switch(Attach::Floor)
    )
}

/// Support, NoLock and SwitchGap of `exact_placer.rsdsl`.
fn admissible(dim: Dim, w: &[Kind]) -> bool {
    (0..w.len()).all(|i| cell_admissible(dim, w, i))
}

/// The rules of `admissible` that the block in cell `i` must satisfy. Turning
/// a cell that fails them into air never makes another cell fail.
fn cell_admissible(dim: Dim, w: &[Kind], i: usize) -> bool {
    {
        let kind = w[i];
        let p = dim.pos(i);
        match kind {
            Kind::Dust => {
                if kind_at(dim, w, add(p, [0, 0, -1])) != Kind::Solid {
                    return false;
                }
            }
            Kind::Repeater(d) => {
                if kind_at(dim, w, add(p, [0, 0, -1])) != Kind::Solid {
                    return false;
                }
                // "리피터가 다른 리피터 옆구리를 치면 잠김 → 금지"
                if let Kind::Repeater(q) = kind_at(dim, w, add(p, d.opposite().delta())) {
                    if d.is_perp(q) {
                        return false;
                    }
                }
            }
            Kind::Torch(a) => {
                if kind_at(dim, w, add(p, a.delta())) != Kind::Solid {
                    return false;
                }
            }
            Kind::Switch(a) => {
                if kind_at(dim, w, add(p, a.delta())) != Kind::Solid {
                    return false;
                }
                // "스위치 옆 블록의 약전원은 토치는 무시하고 리피터는 받음 → 그런 배치 금지"
                for d in DIR6 {
                    if d == a.delta() {
                        continue;
                    }
                    let t = add(p, d);
                    for b in Attach::ALL {
                        if kind_at(dim, w, sub(t, b.delta())) == Kind::Torch(b) {
                            return false;
                        }
                    }
                    if kind_at(dim, w, t) == Kind::Solid {
                        for e in Dir4::ALL {
                            if kind_at(dim, w, add(t, e.delta())) == Kind::Repeater(e.opposite()) {
                                return false;
                            }
                        }
                    }
                }
            }
            Kind::Air | Kind::Solid => {}
        }
    }
    true
}

/// A horizontal symmetry: optional x/y swap (into the swapped box), then
/// mirrors of the target box.
#[derive(Clone, Copy, Debug)]
struct Sym {
    swap: bool,
    flip_x: bool,
    flip_y: bool,
}

impl Sym {
    fn all() -> Vec<Sym> {
        let mut syms = Vec::new();
        for swap in [false, true] {
            for flip_x in [false, true] {
                for flip_y in [false, true] {
                    syms.push(Sym {
                        swap,
                        flip_x,
                        flip_y,
                    });
                }
            }
        }
        syms
    }

    fn target(self, dim: Dim) -> Dim {
        if self.swap {
            Dim::new(dim.y, dim.x, dim.z)
        } else {
            dim
        }
    }

    fn cell(self, dim: Dim, i: usize) -> usize {
        let target = self.target(dim);
        let p = dim.pos(i);
        let (mut x, mut y) = if self.swap {
            (p[1], p[0])
        } else {
            (p[0], p[1])
        };
        if self.flip_x {
            x = target.x as i64 - 1 - x;
        }
        if self.flip_y {
            y = target.y as i64 - 1 - y;
        }
        target.index([x, y, p[2]]).unwrap()
    }

    fn dir(self, d: Dir4) -> Dir4 {
        let [dx, dy, _] = d.delta();
        let (mut dx, mut dy) = if self.swap { (dy, dx) } else { (dx, dy) };
        if self.flip_x {
            dx = -dx;
        }
        if self.flip_y {
            dy = -dy;
        }
        Dir4::from_delta(dx, dy)
    }

    fn world(self, dim: Dim, w: &[Kind]) -> Vec<Kind> {
        let mut out = vec![Kind::Air; w.len()];
        for (i, &kind) in w.iter().enumerate() {
            out[self.cell(dim, i)] = kind.map_dirs(|d| self.dir(d));
        }
        out
    }
}

/// The symmetries that map the box onto itself.
fn box_symmetries(dim: Dim) -> Vec<Sym> {
    Sym::all()
        .into_iter()
        .filter(|s| s.target(dim) == dim)
        .collect()
}

fn codes_under(dim: Dim, s: Sym, w: &[Kind], out: &mut [u8]) {
    for (i, &kind) in w.iter().enumerate() {
        out[s.cell(dim, i)] = kind.map_dirs(|d| s.dir(d)).code();
    }
}

struct Enumeration {
    admissible: usize,
    canonical: Vec<Vec<Kind>>,
}

/// Every admissible world of the box; `canonical` keeps the one whose cell
/// codes are lexicographically smallest in each symmetry class.
fn enumerate(dim: Dim) -> Enumeration {
    struct Search {
        dim: Dim,
        domains: Vec<Vec<Kind>>,
        syms: Vec<Sym>,
        w: Vec<Kind>,
        own: Vec<u8>,
        image: Vec<u8>,
        result: Enumeration,
    }

    fn go(s: &mut Search, i: usize) {
        if i == s.w.len() {
            if !admissible(s.dim, &s.w) {
                return;
            }
            s.result.admissible += 1;
            for (j, kind) in s.w.iter().enumerate() {
                s.own[j] = kind.code();
            }
            for k in 0..s.syms.len() {
                codes_under(s.dim, s.syms[k], &s.w, &mut s.image);
                if s.image < s.own {
                    return;
                }
            }
            s.result.canonical.push(s.w.clone());
            return;
        }
        for k in 0..s.domains[i].len() {
            let kind = s.domains[i][k];
            // Cells are filled bottom-up, so the cell below is already known.
            if needs_solid_below(kind)
                && kind_at(s.dim, &s.w, add(s.dim.pos(i), [0, 0, -1])) != Kind::Solid
            {
                continue;
            }
            s.w[i] = kind;
            go(s, i + 1);
        }
        s.w[i] = Kind::Air;
    }

    let n = dim.cells();
    let mut search = Search {
        dim,
        domains: (0..n).map(|i| domain(dim, i)).collect(),
        syms: box_symmetries(dim),
        w: vec![Kind::Air; n],
        own: vec![0; n],
        image: vec![0; n],
        result: Enumeration {
            admissible: 0,
            canonical: Vec::new(),
        },
    };
    go(&mut search, 0);
    search.result
}

fn rust_world(dim: Dim, w: &[Kind], switch_on: impl Fn(usize) -> bool) -> World {
    rust_world_with_delays(dim, w, switch_on, &|_| 1)
}

/// `rust_world` with the repeater in cell `i` set to delay `delay(i)` (P3 keeps
/// the delays stored in the NBT; the Lean semantics ignores them).
fn rust_world_with_delays(
    dim: Dim,
    w: &[Kind],
    switch_on: impl Fn(usize) -> bool,
    delay: &(dyn Fn(usize) -> usize + Sync),
) -> World {
    let mut blocks = Vec::new();
    for (i, &kind) in w.iter().enumerate() {
        let (kind, direction) = match kind {
            Kind::Air => continue,
            Kind::Solid => (
                BlockKind::Cobble {
                    on_count: 0,
                    on_base_count: 0,
                },
                Direction::None,
            ),
            Kind::Dust => (
                BlockKind::Redstone {
                    on_count: 0,
                    state: 0,
                    strength: 0,
                },
                Direction::None,
            ),
            Kind::Torch(a) => (BlockKind::Torch { is_on: true }, a.rust()),
            Kind::Repeater(d) => (
                BlockKind::Repeater {
                    is_on: false,
                    is_locked: false,
                    delay: delay(i),
                    lock_input1: None,
                    lock_input2: None,
                },
                d.rust(),
            ),
            Kind::Switch(a) => (
                BlockKind::Switch {
                    is_on: switch_on(i),
                },
                a.rust(),
            ),
        };
        blocks.push((dim.position(i), Block { kind, direction }));
    }
    World {
        size: DimSize(dim.x, dim.y, dim.z),
        blocks,
    }
}

/// What one simulator run ended in. Cells are box indices, in ascending order.

fn blocks_json(dim: Dim, w: &[Kind]) -> Value {
    let mut blocks = Vec::new();
    for (i, &kind) in w.iter().enumerate() {
        let p = dim.pos(i);
        let pos = json!([p[0], p[1], p[2]]);
        let block = match kind {
            Kind::Air => continue,
            Kind::Solid => json!({"pos": pos, "kind": "solid"}),
            Kind::Dust => json!({"pos": pos, "kind": "dust"}),
            Kind::Torch(a) => json!({"pos": pos, "kind": "torch", "attach": a.name()}),
            Kind::Repeater(d) => json!({"pos": pos, "kind": "repeater", "dir": d.name()}),
            Kind::Switch(a) => json!({"pos": pos, "kind": "switch", "attach": a.name()}),
        };
        blocks.push(block);
    }
    Value::Array(blocks)
}

const P2_DIM: Dim = Dim::new(4, 4, 3);
const P2_SEED: u64 = 0x5EED_0002_4443;
/// Distinct worlds (up to the box's symmetries) to sample.
const P2_WORLDS: usize = P2_PINNED.worlds;
/// `diff-check` enumerates `2^components` Lean assignments per lever
/// assignment; these caps keep a world below a few milliseconds there.
const P2_MAX_SWITCHES: usize = 3;
const P2_MAX_COMPONENTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct P2Pinned {
    worlds: usize,
    samples: usize,
    asymmetric_images: usize,
    records: usize,
}

const P2_PINNED: P2Pinned = P2Pinned {
    worlds: 10_000,
    samples: 16_890,
    asymmetric_images: 0,
    records: 153_586,
};

/// SplitMix64: a fixed, dependency-free generator so the sample is the same on
/// every machine.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Relative sampling weight of a kind (per orientation).
fn p2_weight(kind: Kind) -> usize {
    match kind {
        Kind::Air => 24,
        Kind::Solid => 24,
        Kind::Dust => 16,
        Kind::Torch(_) => 4,
        Kind::Repeater(_) => 2,
        Kind::Switch(_) => 2,
    }
}

fn is_component(kind: Kind) -> bool {
    matches!(kind, Kind::Torch(_) | Kind::Repeater(_))
}

/// One admissible world: every cell bottom-up from its Domain (respecting the
/// solid-below rule), then cells that break Support, NoLock or SwitchGap turned
/// into air until none does, then random levers and torches/repeaters turned
/// into air down to the caps. Air never breaks another cell's rules, so the
/// result is admissible. The distribution is not uniform over admissible
/// worlds.
fn p2_sample(dim: Dim, rng: &mut SplitMix64) -> Vec<Kind> {
    let n = dim.cells();
    let mut w = vec![Kind::Air; n];
    for i in 0..n {
        let below = kind_at(dim, &w, add(dim.pos(i), [0, 0, -1]));
        let options = domain(dim, i)
            .into_iter()
            .filter(|&k| !needs_solid_below(k) || below == Kind::Solid)
            .collect::<Vec<_>>();
        let total = options.iter().map(|&k| p2_weight(k)).sum::<usize>();
        let mut pick = rng.below(total);
        for k in options {
            if pick < p2_weight(k) {
                w[i] = k;
                break;
            }
            pick -= p2_weight(k);
        }
    }
    loop {
        let bad = (0..n)
            .filter(|&i| !cell_admissible(dim, &w, i))
            .collect::<Vec<_>>();
        if bad.is_empty() {
            break;
        }
        for i in bad {
            w[i] = Kind::Air;
        }
    }
    let mut trim = |w: &mut Vec<Kind>, class: fn(Kind) -> bool, cap: usize| loop {
        let cells = (0..n).filter(|&i| class(w[i])).collect::<Vec<_>>();
        if cells.len() <= cap {
            break;
        }
        w[cells[rng.below(cells.len())]] = Kind::Air;
    };
    trim(&mut w, |k| matches!(k, Kind::Switch(_)), P2_MAX_SWITCHES);
    trim(&mut w, is_component, P2_MAX_COMPONENTS);
    debug_assert!(admissible(dim, &w));
    w
}

fn canonical_codes(dim: Dim, w: &[Kind]) -> Vec<u8> {
    let mut best: Option<Vec<u8>> = None;
    let mut image = vec![0; w.len()];
    for s in box_symmetries(dim) {
        codes_under(dim, s, w, &mut image);
        if best.as_ref().is_none_or(|b| image < *b) {
            best = Some(image.clone());
        }
    }
    best.unwrap()
}

/// Distinct sampled worlds (by symmetry class) that have at least one lever
/// and one torch or repeater, and how many samples it took.
fn p2_worlds() -> (Vec<Vec<Kind>>, usize) {
    let mut rng = SplitMix64(P2_SEED);
    let mut seen = std::collections::HashSet::new();
    let mut worlds = Vec::new();
    let mut samples = 0;
    while worlds.len() < P2_WORLDS {
        samples += 1;
        let w = p2_sample(P2_DIM, &mut rng);
        if !w.iter().any(|&k| matches!(k, Kind::Switch(_))) || !w.iter().any(|&k| is_component(k)) {
            continue;
        }
        if seen.insert(canonical_codes(P2_DIM, &w)) {
            worlds.push(w);
        }
    }
    (worlds, samples)
}

// ---- end of copy ----

// ===== P5 =====================================================================

const MAX_CYCLES: usize = 256;
const MAX_EVENTS: usize = 50_000;
/// Worlds with at most this many levers get every transition `j -> k`; larger
/// ones only `0 -> k` and `k -> 0` (as in P1).
const FULL_TRANSITION_SWITCHES: usize = 3;
/// The repeater delay the P1/P2 worlds use.
const REPEATER_DELAY: usize = 1;

/// Torches, repeaters and levers in cell order: the Lean gates.
fn gates(w: &[Kind]) -> Vec<usize> {
    (0..w.len())
        .filter(|&i| matches!(w[i], Kind::Torch(_) | Kind::Repeater(_) | Kind::Switch(_)))
        .collect()
}

/// Lit gates of a simulator world as a bitmask over `gates`.
fn frame(dim: Dim, gates: &[usize], world: &World3D) -> u64 {
    let mut mask = 0;
    for (bit, &i) in gates.iter().enumerate() {
        let on = match world[dim.position(i)].kind {
            BlockKind::Torch { is_on } | BlockKind::Switch { is_on } => is_on,
            BlockKind::Repeater { is_on, .. } => is_on,
            _ => false,
        };
        if on {
            mask |= 1 << bit;
        }
    }
    mask
}

/// One recorded simulator run: the gate frame after every cycle.
struct TickRun {
    /// `None` for a fresh start (all torches lit); otherwise the lever input the
    /// start state was settled for, and that state's frame.
    from: Option<(usize, u64)>,
    to: usize,
    status: &'static str,
    frames: Vec<u64>,
    burned_out: Vec<usize>,
}

fn status_of(message: &str) -> &'static str {
    if message.contains("exceeded max") {
        "limit"
    } else {
        "error"
    }
}

fn tick_runs(dim: Dim, w: &[Kind]) -> Vec<TickRun> {
    let gates = gates(w);
    let switches = (0..w.len())
        .filter(|&i| matches!(w[i], Kind::Switch(_)))
        .collect::<Vec<_>>();
    let on = |k: usize, i: usize| {
        switches
            .iter()
            .position(|&s| s == i)
            .is_some_and(|bit| k & (1 << bit) != 0)
    };
    let inputs = |k: usize| {
        switches
            .iter()
            .map(|&i| (dim.position(i), on(k, i)))
            .collect::<Vec<_>>()
    };
    let burned = |sim: &Simulator| {
        (0..w.len())
            .filter(|&i| matches!(w[i], Kind::Torch(_)) && sim.is_torch_burned_out(dim.position(i)))
            .collect::<Vec<_>>()
    };
    let cases = 1usize << switches.len();
    let mut runs = Vec::new();
    let mut settled = Vec::new();
    for k in 0..cases {
        let world = rust_world_with_delays(dim, w, |i| on(k, i), &|_| REPEATER_DELAY);
        match Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 1) {
            Ok(sim) => {
                let frames = sim
                    .snapshots()
                    .iter()
                    .map(|s| frame(dim, &gates, &s.world))
                    .collect();
                runs.push(TickRun {
                    from: None,
                    to: k,
                    status: "ok",
                    frames,
                    burned_out: burned(&sim),
                });
                settled.push(Some(sim));
            }
            Err(error) => {
                let frames = error
                    .snapshots()
                    .iter()
                    .map(|s| frame(dim, &gates, &s.world))
                    .collect();
                runs.push(TickRun {
                    from: None,
                    to: k,
                    status: status_of(error.message()),
                    frames,
                    burned_out: Vec::new(),
                });
                settled.push(None);
            }
        }
    }
    let full = switches.len() <= FULL_TRANSITION_SWITCHES;
    for j in 0..cases {
        let Some(start) = &settled[j] else {
            continue;
        };
        let start_frame = frame(dim, &gates, start.world());
        for k in 0..cases {
            if k == j || !(full || j == 0 || k == 0) {
                continue;
            }
            let mut sim = start.clone();
            sim.clear_trace();
            let result = sim.drive_inputs_with_limits(inputs(k), MAX_CYCLES, MAX_EVENTS);
            let frames = sim
                .snapshots()
                .iter()
                .map(|s| frame(dim, &gates, &s.world))
                .collect();
            let status = match &result {
                Ok(()) => "ok",
                Err(error) => status_of(&error.to_string()),
            };
            runs.push(TickRun {
                from: Some((j, start_frame)),
                to: k,
                status,
                frames,
                burned_out: burned(&sim),
            });
        }
    }
    runs
}

fn tick_json(dim: Dim, w: &[Kind], id: String, runs: &[TickRun]) -> Value {
    let gates = gates(w);
    let switches = (0..w.len())
        .filter(|&i| matches!(w[i], Kind::Switch(_)))
        .map(|i| key(dim, i))
        .collect::<Vec<_>>();
    let runs = runs
        .iter()
        .map(|r| {
            let mut run = json!({
                "to": r.to,
                "status": r.status,
                "frames": r.frames,
                "burned_out": r.burned_out.iter().map(|&i| key(dim, i)).collect::<Vec<_>>(),
            });
            if let Some((j, start)) = r.from {
                run["from"] = json!(j);
                run["start"] = json!(start);
            }
            run
        })
        .collect::<Vec<_>>();
    json!({
        "id": id,
        "dim": [dim.x, dim.y, dim.z],
        "blocks": blocks_json(dim, w),
        "gates": gates.iter().map(|&i| key(dim, i)).collect::<Vec<_>>(),
        "switches": switches,
        "repeater_delay": REPEATER_DELAY,
        "runs": runs,
    })
}

fn out_dir() -> PathBuf {
    std::env::var_os("LEAN_TICK_DIR").map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join("lean-tick")
        },
        PathBuf::from,
    )
}

fn write_lines(path: &std::path::Path, lines: &[(usize, Value)]) {
    let mut file = std::io::BufWriter::new(fs::File::create(path).unwrap());
    for (_, line) in lines {
        serde_json::to_writer(&mut file, line).unwrap();
        file.write_all(b"\n").unwrap();
    }
    file.flush().unwrap();
}

fn world_line(dim: Dim, w: &[Kind], id: String) -> (usize, Value) {
    let runs = tick_runs(dim, w);
    (runs.len(), tick_json(dim, w, id, &runs))
}

/// P1 boxes: admissible worlds and symmetry classes (pinned in
/// `tests/lean_differential.rs`), and the P5 runs written.
const BOXES: [(Dim, usize, usize, usize); 4] = [
    (Dim::new(3, 1, 2), 1_883, 982, 6_228),
    (Dim::new(2, 2, 2), 40_609, 5_344, 71_525),
    (Dim::new(3, 1, 3), 98_006, 49_418, 582_653),
    (Dim::new(4, 1, 2), 30_016, 15_077, 151_452),
];

/// Writes `target/lean-tick/p5-<box>.jsonl`, one line per P1 symmetry class.
#[test]
fn p5_p1_worlds_write_tick_fixtures() {
    let dir = out_dir();
    fs::create_dir_all(&dir).unwrap();
    let mut written = Vec::new();
    for (dim, admissible_worlds, classes, _) in BOXES {
        let started = std::time::Instant::now();
        let label = dim.label();
        let enumeration = enumerate(dim);
        assert_eq!(
            enumeration.admissible, admissible_worlds,
            "P1 enumeration of {label} drifted"
        );
        assert_eq!(
            enumeration.canonical.len(),
            classes,
            "P1 classes of {label} drifted"
        );
        let lines = enumeration
            .canonical
            .par_iter()
            .enumerate()
            .map(|(index, w)| world_line(dim, w, format!("{label}-{index:06}")))
            .collect::<Vec<_>>();
        let total = lines.iter().map(|(n, _)| n).sum::<usize>();
        let path = dir.join(format!("p5-{label}.jsonl"));
        write_lines(&path, &lines);
        println!(
            "LEAN_TICK box={label} worlds={} runs={total} elapsed={:?}",
            lines.len(),
            started.elapsed()
        );
        written.push(total);
    }
    let pinned = BOXES.iter().map(|b| b.3).collect::<Vec<_>>();
    assert_eq!(written, pinned, "P5 runs of the P1 boxes drifted");
}

/// Writes `target/lean-tick/p5-p2-4x4x3.jsonl` for the P2 sample.
#[test]
fn p5_p2_worlds_write_tick_fixtures() {
    let dir = out_dir();
    fs::create_dir_all(&dir).unwrap();
    let started = std::time::Instant::now();
    let (worlds, samples) = p2_worlds();
    assert_eq!(
        (worlds.len(), samples),
        (P2_PINNED.worlds, P2_PINNED.samples),
        "P2 sample drifted"
    );
    let label = P2_DIM.label();
    let lines = worlds
        .par_iter()
        .enumerate()
        .map(|(index, w)| world_line(P2_DIM, w, format!("p2-{label}-{index:05}")))
        .collect::<Vec<_>>();
    let total = lines.iter().map(|(n, _)| n).sum::<usize>();
    let path = dir.join(format!("p5-p2-{label}.jsonl"));
    write_lines(&path, &lines);
    println!(
        "LEAN_TICK p2 worlds={} runs={total} elapsed={:?}",
        lines.len(),
        started.elapsed()
    );
    assert_eq!(total, P5_P2_RUNS, "P5 runs of the P2 sample drifted");
}

const P5_P2_RUNS: usize = 143_785;

/// The cycle latencies P5 maps onto Lean delays: a torch flips one cycle after
/// its support changes, a repeater with delay `d` flips `d + 2` cycles after
/// its input does (`tick-check` uses `rep = d + 2`).
#[test]
fn rust_cycle_latencies() {
    let lit = |dim: Dim, w: &[Kind], world: &World3D| frame(dim, &gates(w), world);
    // lever -> solid -> torch -> dust -> solid -> torch
    let dim = Dim::new(6, 1, 2);
    let mut w = vec![Kind::Solid; 6];
    w.extend([
        Kind::Switch(Attach::Wall(Dir4::East)),
        Kind::Solid,
        Kind::Torch(Attach::Wall(Dir4::West)),
        Kind::Dust,
        Kind::Solid,
        Kind::Torch(Attach::Wall(Dir4::West)),
    ]);
    assert!(admissible(dim, &w));
    let world = rust_world_with_delays(dim, &w, |_| false, &|_| 1);
    let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 256, 50_000, 1).unwrap();
    sim.clear_trace();
    sim.drive_inputs_with_limits(vec![(dim.position(6), true)], 256, 50_000)
        .unwrap();
    let frames = sim
        .snapshots()
        .iter()
        .map(|s| lit(dim, &w, &s.world))
        .collect::<Vec<_>>();
    // gates: lever (bit 0), torch (bit 1), torch (bit 2)
    assert_eq!(&frames[..2], &[0b001, 0b101]);
    // lever -> solid -> repeater(delay d) -> solid -> torch
    let dim = Dim::new(5, 1, 2);
    let mut w = vec![Kind::Solid; 5];
    w.extend([
        Kind::Switch(Attach::Wall(Dir4::East)),
        Kind::Solid,
        Kind::Repeater(Dir4::West),
        Kind::Solid,
        Kind::Torch(Attach::Wall(Dir4::West)),
    ]);
    assert!(admissible(dim, &w));
    for d in 1..=3 {
        let world = rust_world_with_delays(dim, &w, |_| false, &|_| d);
        let mut sim =
            Simulator::from_settled_with_limits_and_trace(&world, 256, 50_000, 1).unwrap();
        sim.clear_trace();
        sim.drive_inputs_with_limits(vec![(dim.position(5), true)], 256, 50_000)
            .unwrap();
        let frames = sim
            .snapshots()
            .iter()
            .map(|s| lit(dim, &w, &s.world))
            .collect::<Vec<_>>();
        // gates: lever (bit 0), repeater (bit 1), torch (bit 2)
        let repeater_on = frames.iter().position(|f| f & 0b010 != 0).unwrap() + 1;
        let torch_off = frames.iter().position(|f| f & 0b100 == 0).unwrap() + 1;
        assert_eq!(
            (repeater_on, torch_off),
            (d + 2, d + 3),
            "delay {d}: {frames:?}"
        );
    }
}

/// The merged-dust Exact layouts of `docs/lean_merged_dust_mode.md` (1x4x3,
/// OR/NOR, 18 (layout, output) pairs, 14 distinct layouts) that the Rust
/// simulator used to leave unsettled after the simultaneous lever swap
/// `a=1,b=0 -> a=0,b=1`: one cycle delivered the repeater's input edges as
/// on-then-off while the input dust ended at 15. Cells in box order
/// (`x + 1*(y + 4*z)`), `#` solid, `*` dust, `R<d>` repeater whose input is on
/// side `d`, `L<a>`/`T<a>` lever/torch attached on side `a` (`_` floor).
const MERGED_DUST_REJECTS: [(&str, &str); 14] = [
    ("or-01", "# # # . * * Rs . Ln # Ls ."),
    ("or-02", "# # # . * * Rs . Ln # Ls #"),
    ("or-03", "# # # . * * Rs # Ln # Ls ."),
    ("or-04", "# # # . * * Rs # Ln # Ls #"),
    ("or-05", "# # # . * * Rs # Ln # Ls *"),
    ("or-06", "# # # . * * Rs # Ln # Ls T_"),
    ("or-07", "# # # # * * Rs . Ln # Ls ."),
    ("or-08", "# # # # * * Rs . Ln # Ls #"),
    ("or-09", "# # # # * * Rs # Ln # Ls ."),
    ("or-10", "# # # # * * Rs # Ln # Ls #"),
    ("or-11", "# # # # * * Rs # Ln # Ls *"),
    ("or-12", "# # # # * * Rs # Ln # Ls T_"),
    ("or-13", "# # # # * * Rs * Ln # Ls ."),
    ("or-14", "# # # # * * Rs * Ln # Ls #"),
];

fn parse_cells(text: &str) -> Vec<Kind> {
    let dir = |c: char| match c {
        'e' => Dir4::East,
        'w' => Dir4::West,
        'n' => Dir4::North,
        's' => Dir4::South,
        _ => panic!("bad direction {c}"),
    };
    let attach = |c: char| if c == '_' { Attach::Floor } else { Attach::Wall(dir(c)) };
    text.split_whitespace()
        .map(|g| {
            let mut chars = g.chars();
            match chars.next().unwrap() {
                '.' => Kind::Air,
                '#' => Kind::Solid,
                '*' => Kind::Dust,
                'R' => Kind::Repeater(dir(chars.next().unwrap())),
                'L' => Kind::Switch(attach(chars.next().unwrap())),
                'T' => Kind::Torch(attach(chars.next().unwrap())),
                c => panic!("bad glyph {c}"),
            }
        })
        .collect()
}

/// Writes `target/lean-tick/p5-merged-dust-1x4x3.jsonl` for the layouts above
/// and checks that every Rust transition run now ends settled with the
/// repeater `(0,2,1)` lit whenever a lever is on (both levers power the solid
/// `(0,1,2)` above its input dust). `lake exe tick-check` replays them.
#[test]
fn p5_merged_dust_rejects_write_tick_fixtures() {
    let dim = Dim::new(1, 4, 3);
    let dir = out_dir();
    fs::create_dir_all(&dir).unwrap();
    let mut lines = Vec::new();
    for (name, text) in MERGED_DUST_REJECTS {
        let w = parse_cells(text);
        assert_eq!(w.len(), dim.cells());
        assert!(admissible(dim, &w), "{name} is not admissible");
        let gates = gates(&w);
        let repeater = gates.iter().position(|&i| key(dim, i) == "0,2,1").unwrap();
        let runs = tick_runs(dim, &w);
        for run in runs.iter().filter(|r| r.from.is_some()) {
            assert_eq!(run.status, "ok", "{name} {:?}->{}", run.from, run.to);
            let last = *run.frames.last().unwrap();
            assert_eq!(
                last & (1 << repeater) != 0,
                run.to != 0,
                "{name} {:?}->{}: repeater after the run, frames {:?}",
                run.from,
                run.to,
                run.frames
            );
        }
        lines.push((runs.len(), tick_json(dim, &w, format!("merged-1x4x3-{name}"), &runs)));
    }
    write_lines(&dir.join("p5-merged-dust-1x4x3.jsonl"), &lines);
}
