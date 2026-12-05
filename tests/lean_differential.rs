//! Differential tests P1–P4: every admissible world in small boxes (P1),
//! seeded 4x4x3 samples (P2), the repository's NBT outputs (P3) and the worlds
//! of PR #69's regressions (P4), settled by the Rust simulator and written as
//! JSON fixtures for the Lean semantics.
//!
//! Plan: `docs/lean_exact_placer_verification.md` §6. Results, fixture format
//! and how to read them: `docs/lean_differential_p1.md`,
//! `docs/lean_differential_p2_p4.md`.
//!
//! The worlds use the Exact placer's blocks (`Air`, `Solid`, `Dust`,
//! `Torch(a)`, `Repeater(d)`, `Switch(a)`) and satisfy the model's Domain,
//! Support, SwitchGap and NoLock rules (`exact_placer.rsdsl`). Worlds that
//! differ by a horizontal symmetry of the box are written once, but every
//! symmetric image is simulated too: an image whose Rust answers are not the
//! mapped answers of its class is written as an extra line (`<id>-symXYZ`), so
//! the reduction hides nothing on the Rust side. For each world and
//! lever assignment the test records what `src/world/simulator.rs` settles to
//! along three paths (the Exact verifier's `settle_case`, a fresh start with the
//! levers already set, and the verifier's transitions) and the dust shapes after
//! an NBT round trip. `lake exe diff-check ../target/lean-diff` (in `formal/`)
//! then judges every record with `RedstoneFormal.Physics.settledOn`.
//!
//! Agreement is decided on the Lean side. This file fails when the enumeration
//! drifts (pinned counts), when the simulator stops being symmetric, or when a
//! recorded divergence (the `divergence_*` tests, mirrored by
//! `formal/RedstoneFormal/DiffFixtures.lean`) changes behaviour.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::PathBuf;

use rayon::prelude::*;
use redstone_compiler::nbt::NBTRoot;
use redstone_compiler::world::block::{Block, BlockKind, Direction, RedstoneState};
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::{World, World3D};
use serde_json::{json, Map, Value};

/// The Exact verifier's default limits (`ExactTuning::sim_max_*`).
const MAX_CYCLES: usize = 256;
const MAX_EVENTS: usize = 50_000;

/// Worlds with at most this many levers get every transition `j -> k`; larger
/// ones only `k -> 0` (and `0 -> k`, which is the settle path).
const FULL_TRANSITION_SWITCHES: usize = 3;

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
#[derive(Clone, Debug, PartialEq, Eq)]
enum Outcome {
    Settled {
        lit: Vec<usize>,
        level: Vec<(usize, usize)>,
        burned_out: Vec<usize>,
        locked: Vec<usize>,
    },
    /// `limit` (cycle or event limit) or `error`, with the simulator's message.
    Failed {
        status: &'static str,
        message: String,
    },
}

impl Outcome {
    fn of(dim: Dim, w: &[Kind], result: &Result<Simulator, String>) -> Self {
        let sim = match result {
            Ok(sim) => sim,
            Err(message) => {
                return Outcome::Failed {
                    status: if message.contains("exceeded max") {
                        "limit"
                    } else {
                        "error"
                    },
                    message: message.clone(),
                }
            }
        };
        let world = sim.world();
        let (mut lit, mut level, mut burned_out, mut locked) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, &kind) in w.iter().enumerate() {
            let position = dim.position(i);
            match (kind, world[position].kind) {
                (Kind::Torch(_), BlockKind::Torch { is_on }) => {
                    if is_on {
                        lit.push(i);
                    }
                    if sim.is_torch_burned_out(position) {
                        burned_out.push(i);
                    }
                }
                (Kind::Switch(_), BlockKind::Switch { is_on }) => {
                    if is_on {
                        lit.push(i);
                    }
                }
                (
                    Kind::Repeater(_),
                    BlockKind::Repeater {
                        is_on, is_locked, ..
                    },
                ) => {
                    if is_on {
                        lit.push(i);
                    }
                    if is_locked {
                        locked.push(i);
                    }
                }
                (Kind::Dust, BlockKind::Redstone { strength, .. }) => level.push((i, strength)),
                (Kind::Air, BlockKind::Air) | (Kind::Solid, BlockKind::Cobble { .. }) => {}
                (kind, block) => panic!("simulator changed {kind:?} into {block:?}"),
            }
        }
        Outcome::Settled {
            lit,
            level,
            burned_out,
            locked,
        }
    }

    fn json(&self, dim: Dim) -> Value {
        match self {
            Outcome::Failed { status, message } => json!({"status": status, "message": message}),
            Outcome::Settled {
                lit,
                level,
                burned_out,
                locked,
            } => {
                let keys = |cells: &[usize]| cells.iter().map(|&i| key(dim, i)).collect::<Vec<_>>();
                let level = level
                    .iter()
                    .map(|&(i, l)| (key(dim, i), json!(l)))
                    .collect::<Map<_, _>>();
                json!({
                    "status": "ok",
                    "lit": keys(lit),
                    "level": level,
                    "burned_out": keys(burned_out),
                    "locked": keys(locked),
                })
            }
        }
    }

    /// The same outcome with cells renamed by `f` (for the symmetry check);
    /// messages are dropped.
    fn renamed(&self, f: impl Fn(usize) -> usize) -> Self {
        let cells = |v: &[usize]| {
            let mut v = v.iter().map(|&i| f(i)).collect::<Vec<_>>();
            v.sort_unstable();
            v
        };
        match self {
            Outcome::Failed { status, .. } => Outcome::Failed {
                status,
                message: String::new(),
            },
            Outcome::Settled {
                lit,
                level,
                burned_out,
                locked,
            } => {
                let mut level = level.iter().map(|&(i, l)| (f(i), l)).collect::<Vec<_>>();
                level.sort_unstable();
                Outcome::Settled {
                    lit: cells(lit),
                    level,
                    burned_out: cells(burned_out),
                    locked: cells(locked),
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Via {
    /// The Exact verifier's `settle_case`: settle with every lever off, drive.
    Settle,
    /// `from_settled_with_limits_and_trace` with the levers already set.
    Fresh,
    /// The verifier's transition: settle case `from`, idle, drive.
    Transition { from: usize },
}

struct Run {
    via: Via,
    /// Lever assignment (bit `b` is the `b`-th lever in cell order).
    case: usize,
    outcome: Outcome,
    /// For a fresh run that hit a limit: the same levers started from every
    /// other torch assignment.
    alt: Option<AltStarts>,
}

/// A fresh start that hit a limit, retried with each assignment of the torches
/// (`from_preserving_torch_states_*` keeps them) instead of all of them lit.
/// If some start settles, the limit came from the start state, not from a
/// missing settled state; `diff-check` judges `first` with `settledOn`.
struct AltStarts {
    tried: usize,
    settled: usize,
    /// The outcome of the first start (lowest mask) that settled without a
    /// burned-out torch, or else of the first start that settled.
    first: Option<Outcome>,
}

/// Torch starts are enumerated only for worlds with at most this many torches.
const ALT_MAX_TORCHES: usize = 10;

fn alt_starts(
    dim: Dim,
    w: &[Kind],
    world: &World,
    (max_cycles, max_events): (usize, usize),
    saved: Option<&[bool]>,
) -> Option<AltStarts> {
    let torches = (0..w.len())
        .filter(|&i| matches!(w[i], Kind::Torch(_)))
        .collect::<Vec<_>>();
    // Too many torches to enumerate: try only the torch states stored in the
    // NBT (P3), the start `from_preserving_torch_states_*` is made for.
    let masks: Vec<usize> = if torches.len() <= ALT_MAX_TORCHES {
        (0..(1usize << torches.len()) - 1).collect()
    } else if saved.is_some() {
        vec![usize::MAX]
    } else {
        return None;
    };
    let torch_on = |mask: usize, bit: usize, i: usize| match (mask, saved) {
        (usize::MAX, Some(saved)) => saved[i],
        _ => mask & (1 << bit) != 0,
    };
    let mut alt = AltStarts {
        tried: 0,
        settled: 0,
        first: None,
    };
    // The all-lit start (the last mask) already failed.
    for mask in masks {
        let mut start = world.clone();
        for (position, block) in &mut start.blocks {
            if let BlockKind::Torch { is_on } = &mut block.kind {
                let i = dim
                    .index([position.0 as i64, position.1 as i64, position.2 as i64])
                    .unwrap();
                let bit = torches.iter().position(|&t| t == i).unwrap();
                *is_on = torch_on(mask, bit, i);
            }
        }
        alt.tried += 1;
        let result = Simulator::from_preserving_torch_states_with_limits_and_trace(
            &start, max_cycles, max_events, 0,
        )
        .map_err(|error| error.message().to_owned());
        if result.is_ok() {
            alt.settled += 1;
            let outcome = Outcome::of(dim, w, &result);
            let clean = |o: &Outcome| matches!(o, Outcome::Settled { burned_out, .. } if burned_out.is_empty());
            if alt.first.is_none() || (!alt.first.as_ref().is_some_and(clean) && clean(&outcome)) {
                alt.first = Some(outcome);
            }
            if alt.first.as_ref().is_some_and(clean) {
                break;
            }
        }
    }
    Some(alt)
}

struct WorldRun {
    switches: Vec<usize>,
    runs: Vec<Run>,
    /// Stored dust shapes after the NBT round trip, or the failure.
    nbt: Result<NbtRoundTrip, String>,
}

struct NbtRoundTrip {
    dim: [usize; 3],
    shape: Vec<(usize, Vec<Dir4>)>,
    kind_mismatch: Vec<usize>,
}

fn simulate(dim: Dim, w: &[Kind]) -> WorldRun {
    simulate_with_delays(dim, w, &|_| 1, None, (MAX_CYCLES, MAX_EVENTS), None)
}

/// With `walk`, only the lever assignments in it are settled and started
/// fresh, and the transitions are its consecutive pairs (P3 worlds with many
/// levers); otherwise every assignment, as in P1.
fn simulate_with_delays(
    dim: Dim,
    w: &[Kind],
    delay: &(dyn Fn(usize) -> usize + Sync),
    walk: Option<&[usize]>,
    limits: (usize, usize),
    saved: Option<&[bool]>,
) -> WorldRun {
    let (max_cycles, max_events) = limits;
    let rust_world = |dim: Dim, w: &[Kind], on: &dyn Fn(usize) -> bool| {
        rust_world_with_delays(dim, w, on, delay)
    };
    let switches = (0..w.len())
        .filter(|&i| matches!(w[i], Kind::Switch(_)))
        .collect::<Vec<_>>();
    let case_ids = match walk {
        Some(walk) => {
            let mut ids = walk.to_vec();
            ids.sort_unstable();
            ids.dedup();
            ids
        }
        None => (0..1usize << switches.len()).collect::<Vec<_>>(),
    };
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
    let drive = |from: &Simulator, k: usize| -> Result<Simulator, String> {
        let mut sim = from.clone();
        sim.drive_inputs_with_limits(inputs(k), max_cycles, max_events)
            .map_err(|error| error.to_string())?;
        Ok(sim)
    };

    let base = Simulator::from_settled_with_limits_and_trace(
        &rust_world(dim, w, &|_| false),
        max_cycles,
        max_events,
        0,
    )
    .map_err(|error| format!("initial settle: {}", error.message()));

    let mut runs = Vec::new();
    let settled = case_ids
        .iter()
        .map(|&k| {
            (
                k,
                base.as_ref()
                    .map_err(Clone::clone)
                    .and_then(|b| drive(b, k)),
            )
        })
        .collect::<Vec<_>>();
    for (case, result) in &settled {
        runs.push(Run {
            via: Via::Settle,
            case: *case,
            outcome: Outcome::of(dim, w, result),
            alt: None,
        });
    }
    for &case in &case_ids {
        let world = rust_world(dim, w, &|i| on(case, i));
        let result =
            Simulator::from_settled_with_limits_and_trace(&world, max_cycles, max_events, 0)
                .map_err(|error| error.message().to_owned());
        let outcome = Outcome::of(dim, w, &result);
        let alt = match &outcome {
            Outcome::Failed {
                status: "limit", ..
            } => alt_starts(dim, w, &world, limits, saved),
            _ => None,
        };
        runs.push(Run {
            via: Via::Fresh,
            case,
            outcome,
            alt,
        });
    }
    let full = switches.len() <= FULL_TRANSITION_SWITCHES;
    for (from, start) in &settled {
        let from = *from;
        let Ok(start) = start else {
            continue;
        };
        let mut idle = start.clone();
        if idle.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES).is_err() {
            continue;
        }
        for &case in &case_ids {
            // `0 -> k` is the settle path above (without the idle gap).
            let wanted = match walk {
                Some(walk) => walk.windows(2).any(|p| p == [from, case]),
                None => full || case == 0,
            };
            if case == from || from == 0 || !wanted {
                continue;
            }
            runs.push(Run {
                via: Via::Transition { from },
                case,
                outcome: Outcome::of(dim, w, &drive(&idle, case)),
                alt: None,
            });
        }
    }

    let nbt_source = match &base {
        Ok(sim) => sim.world().clone(),
        Err(_) => {
            let mut world = World3D::from(&rust_world(dim, w, &|_| false));
            world.initialize_redstone_states();
            world
        }
    };
    WorldRun {
        switches,
        runs,
        nbt: nbt_round_trip(dim, w, &nbt_source),
    }
}

/// Writes `settled` to NBT bytes, reads it back, and reports the stored dust
/// shapes and any block whose kind or direction did not survive.
fn nbt_round_trip(dim: Dim, w: &[Kind], settled: &World3D) -> Result<NbtRoundTrip, String> {
    let bytes = NBTRoot::from(settled)
        .to_gzip_bytes()
        .map_err(|error| error.to_string())?;
    let back = NBTRoot::from_nbt_bytes(&bytes)
        .map_err(|error| error.to_string())?
        .to_world();
    let back_dim = [back.size.0, back.size.1, back.size.2];
    let back = World3D::from(&back);
    let mut shape = Vec::new();
    let mut kind_mismatch = Vec::new();
    for (i, &kind) in w.iter().enumerate() {
        let position = dim.position(i);
        let (before, after) = (settled[position], back[position]);
        if std::mem::discriminant(&before.kind) != std::mem::discriminant(&after.kind)
            || before.direction != after.direction
        {
            kind_mismatch.push(i);
        }
        if kind == Kind::Dust {
            if let BlockKind::Redstone { state, .. } = after.kind {
                let dirs = Dir4::ALL
                    .into_iter()
                    .filter(|d| state & d.redstone_bit() != 0)
                    .collect();
                shape.push((i, dirs));
            }
        }
    }
    Ok(NbtRoundTrip {
        dim: back_dim,
        shape,
        kind_mismatch,
    })
}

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

fn world_json(dim: Dim, w: &[Kind], id: String, run: &WorldRun) -> Value {
    let inputs = |k: usize| {
        run.switches
            .iter()
            .enumerate()
            .map(|(bit, &i)| (key(dim, i), json!(k & (1 << bit) != 0)))
            .collect::<Map<_, _>>()
    };
    let cases = run
        .runs
        .iter()
        .map(|r| {
            let via = match r.via {
                Via::Settle => "settle".to_owned(),
                Via::Fresh => "fresh".to_owned(),
                Via::Transition { from } => format!("{from}>{}", r.case),
            };
            let mut case =
                json!({"via": via, "inputs": inputs(r.case), "rust": r.outcome.json(dim)});
            if let Some(alt) = &r.alt {
                case["alt"] = json!({
                    "tried": alt.tried,
                    "settled": alt.settled,
                    "rust": alt.first.as_ref().map(|o| o.json(dim)),
                });
            }
            case
        })
        .collect::<Vec<_>>();
    let nbt = match &run.nbt {
        Err(message) => json!({"status": "error", "message": message}),
        Ok(nbt) => json!({
            "status": "ok",
            "dim": nbt.dim,
            "shape": nbt.shape.iter().map(|(i, dirs)| {
                (key(dim, *i), json!(dirs.iter().map(|d| d.name()).collect::<Vec<_>>()))
            }).collect::<Map<_, _>>(),
            "kind_mismatch": nbt.kind_mismatch.iter().map(|&i| key(dim, i)).collect::<Vec<_>>(),
        }),
    };
    json!({
        "id": id,
        "dim": [dim.x, dim.y, dim.z],
        "blocks": blocks_json(dim, w),
        "switches": run.switches.iter().map(|&i| key(dim, i)).collect::<Vec<_>>(),
        "nbt": nbt,
        "cases": cases,
    })
}

/// `target/lean-diff`, or `$LEAN_DIFF_DIR` (used for the P4 mutation runs).
fn out_dir() -> PathBuf {
    std::env::var_os("LEAN_DIFF_DIR").map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join("lean-diff")
        },
        PathBuf::from,
    )
}

/// The P1 boxes with their pinned counts: admissible worlds, symmetry classes,
/// symmetric images on which Rust answers differently from its answer on the
/// class representative (written as extra fixture lines), and Rust records in
/// the fixture file. 3x1x2 and 2x2x2 are the plan's boxes; 3x1x3 adds dust
/// stairs and stacked torches, 4x1x2 adds repeater chains.
const BOXES: [(Dim, Pinned); 4] = [
    (Dim::new(3, 1, 2), Pinned::new(1_883, 982, 0, 7_211)),
    (Dim::new(2, 2, 2), Pinned::new(40_609, 5_344, 0, 76_753)),
    (Dim::new(3, 1, 3), Pinned::new(98_006, 49_418, 0, 630_722)),
    (Dim::new(4, 1, 2), Pinned::new(30_016, 15_077, 0, 166_503)),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pinned {
    admissible: usize,
    classes: usize,
    asymmetric_images: usize,
    records: usize,
}

impl Pinned {
    const fn new(
        admissible: usize,
        classes: usize,
        asymmetric_images: usize,
        records: usize,
    ) -> Self {
        Self {
            admissible,
            classes,
            asymmetric_images,
            records,
        }
    }
}

impl Sym {
    fn tag(self) -> String {
        format!(
            "sym{}{}{}",
            u8::from(self.swap),
            u8::from(self.flip_x),
            u8::from(self.flip_y)
        )
    }
}

/// Path, levers on before a transition, levers on after.
type RunKey = (&'static str, Vec<usize>, Vec<usize>);

/// A world's runs keyed by lever *sets*, with cells renamed by `rename`.
fn run_summary(run: &WorldRun, rename: impl Fn(usize) -> usize) -> BTreeMap<RunKey, Outcome> {
    let levers = |k: usize| {
        let mut on = run
            .switches
            .iter()
            .enumerate()
            .filter(|(bit, _)| k & (1 << bit) != 0)
            .map(|(_, &i)| rename(i))
            .collect::<Vec<_>>();
        on.sort_unstable();
        on
    };
    run.runs
        .iter()
        .map(|r| {
            let (path, from) = match r.via {
                Via::Settle => ("settle", Vec::new()),
                Via::Fresh => ("fresh", Vec::new()),
                Via::Transition { from } => ("transition", levers(from)),
            };
            ((path, from, levers(r.case)), r.outcome.renamed(&rename))
        })
        .collect()
}

/// Whether `image` (the run of `s` applied to the world of `base`) is `base`
/// moved by `s`: same outcomes on mapped cells and levers, same dust shapes on
/// mapped cells and directions.
fn runs_symmetric(dim: Dim, s: Sym, base: &WorldRun, image: &WorldRun) -> bool {
    if run_summary(base, |i| s.cell(dim, i)) != run_summary(image, |i| i) {
        return false;
    }
    match (&base.nbt, &image.nbt) {
        (Ok(a), Ok(b)) => {
            let mut mapped = a
                .shape
                .iter()
                .map(|(i, dirs)| {
                    let mut dirs = dirs.iter().map(|&d| s.dir(d)).collect::<Vec<_>>();
                    dirs.sort_unstable();
                    (s.cell(dim, *i), dirs)
                })
                .collect::<Vec<_>>();
            mapped.sort_unstable();
            let mut got = b.shape.clone();
            got.sort_unstable();
            mapped == got
        }
        (Err(_), Err(_)) => true,
        _ => false,
    }
}

/// The fixture line of `w` with its record count, plus one line per symmetric
/// image (all eight horizontal symmetries, into the swapped box when the box
/// is not square) on which Rust does not give the mapped answer.
fn world_lines(dim: Dim, w: &[Kind], id: String) -> Vec<(usize, Value)> {
    let base = simulate(dim, w);
    let mut lines = vec![(base.runs.len(), world_json(dim, w, id.clone(), &base))];
    let mut seen = vec![(dim, w.to_vec())];
    for s in Sym::all() {
        let target = s.target(dim);
        let image = s.world(dim, w);
        if seen.contains(&(target, image.clone())) {
            continue;
        }
        let run = simulate(target, &image);
        if !runs_symmetric(dim, s, &base, &run) {
            let id = format!("{id}-{}", s.tag());
            lines.push((run.runs.len(), world_json(target, &image, id, &run)));
        }
        seen.push((target, image));
    }
    lines
}

fn write_lines(path: &std::path::Path, lines: &[&(usize, Value)]) {
    let mut file = std::io::BufWriter::new(fs::File::create(path).unwrap());
    for (_, line) in lines {
        serde_json::to_writer(&mut file, line).unwrap();
        file.write_all(b"\n").unwrap();
    }
    file.flush().unwrap();
}

/// Writes `target/lean-diff/p1-<box>.jsonl`: one line per symmetry class, plus
/// one per symmetric image (all eight horizontal symmetries, into the swapped
/// box when the box is not square) on which the Rust simulator does not give
/// the mapped answer. The Lean semantics treats every direction alike, so the
/// remaining images need no line of their own.
#[test]
fn p1_exhaustive_small_boxes_write_fixtures() {
    let dir = out_dir();
    fs::create_dir_all(&dir).unwrap();
    for (dim, expected) in BOXES {
        let label = dim.label();
        let enumeration = enumerate(dim);
        let worlds = enumeration
            .canonical
            .par_iter()
            .enumerate()
            .map(|(index, w)| world_lines(dim, w, format!("{label}-{index:06}")))
            .collect::<Vec<_>>();
        let lines = worlds.iter().flatten().collect::<Vec<_>>();
        let actual = Pinned {
            admissible: enumeration.admissible,
            classes: enumeration.canonical.len(),
            asymmetric_images: lines.len() - enumeration.canonical.len(),
            records: lines.iter().map(|(n, _)| n).sum(),
        };
        let path = dir.join(format!("p1-{label}.jsonl"));
        write_lines(&path, &lines);
        println!("LEAN_DIFF box={label} {actual:?} path={}", path.display());
        assert_eq!(actual, expected, "P1 enumeration of {label} drifted");
    }
}

#[test]
fn symmetry_classes_partition_admissible_worlds() {
    for (dim, _) in BOXES {
        let enumeration = enumerate(dim);
        let total = enumeration
            .canonical
            .iter()
            .map(|w| {
                let mut images = Vec::new();
                for s in box_symmetries(dim) {
                    let image = s.world(dim, w);
                    assert!(admissible(dim, &image));
                    if !images.contains(&image) {
                        images.push(image);
                    }
                }
                images.len()
            })
            .sum::<usize>();
        assert_eq!(total, enumeration.admissible, "{}", dim.label());
    }
}

// ===== P2: seeded random worlds in a 4x4x3 box ================================
//
// docs/lean_differential_p2_p4.md. The box is too large to enumerate, so
// admissible worlds are sampled with a fixed seed. Each world is written and
// checked exactly like a P1 class (all three Rust paths, NBT round trip, and
// every symmetric image simulated, asymmetric ones written as extra lines).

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

/// Writes `target/lean-diff/p2-4x4x3.jsonl`.
#[test]
fn p2_random_4x4x3_write_fixtures() {
    let dir = out_dir();
    fs::create_dir_all(&dir).unwrap();
    let started = std::time::Instant::now();
    let (worlds, samples) = p2_worlds();
    for w in &worlds {
        assert!(admissible(P2_DIM, w));
    }
    let label = P2_DIM.label();
    let lines = worlds
        .par_iter()
        .enumerate()
        .map(|(index, w)| world_lines(P2_DIM, w, format!("p2-{label}-{index:05}")))
        .collect::<Vec<_>>();
    let lines = lines.iter().flatten().collect::<Vec<_>>();
    let actual = P2Pinned {
        worlds: worlds.len(),
        samples,
        asymmetric_images: lines.len() - worlds.len(),
        records: lines.iter().map(|(n, _)| n).sum(),
    };
    let path = dir.join(format!("p2-{label}.jsonl"));
    write_lines(&path, &lines);
    println!(
        "LEAN_DIFF p2 {actual:?} elapsed={:?} path={}",
        started.elapsed(),
        path.display()
    );
    assert_eq!(actual, P2_PINNED, "P2 sample drifted");
}

// ===== P3: the repository's NBT outputs ======================================
//
// Every `test/*.nbt` read with `NBTRoot::to_world` and, when its blocks are in
// the Lean fragment, simulated along the P1 paths and written for `diff-check`.

/// Why a world is outside the Lean v0 fragment, or `None`.
#[allow(clippy::type_complexity)]
fn p3_kinds(world: &World) -> Result<(Dim, Vec<Kind>, Vec<usize>, Vec<bool>), String> {
    let dim = Dim::new(world.size.0, world.size.1, world.size.2);
    let mut w = vec![Kind::Air; dim.cells()];
    let mut delays = vec![1; dim.cells()];
    let mut saved = vec![false; dim.cells()];
    let attach = |d: Direction| match d {
        Direction::Bottom => Some(Attach::Floor),
        Direction::East => Some(Attach::Wall(Dir4::East)),
        Direction::West => Some(Attach::Wall(Dir4::West)),
        Direction::North => Some(Attach::Wall(Dir4::North)),
        Direction::South => Some(Attach::Wall(Dir4::South)),
        _ => None,
    };
    for (position, block) in &world.blocks {
        let i = dim
            .index([position.0 as i64, position.1 as i64, position.2 as i64])
            .ok_or("block outside the world size")?;
        w[i] = match block.kind {
            BlockKind::Air => Kind::Air,
            BlockKind::Cobble { .. } => Kind::Solid,
            BlockKind::Redstone { .. } => Kind::Dust,
            BlockKind::Torch { is_on } => {
                saved[i] = is_on;
                Kind::Torch(
                    attach(block.direction).ok_or(format!("torch facing {:?}", block.direction))?,
                )
            }
            BlockKind::Switch { .. } => Kind::Switch(
                attach(block.direction).ok_or(format!("lever facing {:?}", block.direction))?,
            ),
            BlockKind::Repeater { delay, .. } => {
                delays[i] = delay;
                match attach(block.direction) {
                    Some(Attach::Wall(d)) => Kind::Repeater(d),
                    _ => return Err(format!("repeater facing {:?}", block.direction)),
                }
            }
            BlockKind::RedstoneBlock => return Err("redstone block".into()),
            BlockKind::Piston { .. } => return Err("piston".into()),
        };
    }
    Ok((dim, w, delays, saved))
}

/// A repeater whose output faces the side of a perpendicular repeater: the
/// second one can lock, which Lean v0 does not model.
fn has_lock_geometry(dim: Dim, w: &[Kind]) -> bool {
    (0..w.len()).any(|i| match w[i] {
        Kind::Repeater(d) => matches!(
            kind_at(dim, w, add(dim.pos(i), d.opposite().delta())),
            Kind::Repeater(q) if d.is_perp(q)
        ),
        _ => false,
    })
}

/// The limits the whole-decoder runners verify their long circuits with
/// (`docs/whole_decoder_construct.md`); with the Exact verifier's defaults the
/// long decoders do not settle.
const P3_MAX_CYCLES: usize = 4_096;
const P3_MAX_EVENTS: usize = 2_000_000;

/// Worlds with at most this many levers get every assignment (2^levers);
/// larger ones a seeded walk of `P3_WALK_LEN` assignments, then all off again.
const P3_MAX_SWITCHES: usize = 8;
const P3_WALK_LEN: usize = 64;
/// Lever assignments are bit masks in a `usize`.
const P3_MAX_WALK_SWITCHES: usize = 63;

/// All off, all on, then random assignments (fixed seed per lever count).
fn p3_walk(switches: usize) -> Vec<usize> {
    let all = (1usize << switches) - 1;
    let mut rng = SplitMix64(0x5EED_0003 ^ switches as u64);
    let mut walk = vec![0, all];
    while walk.len() < P3_WALK_LEN {
        walk.push(rng.next() as usize & all);
    }
    walk.push(0);
    walk
}

#[test]
fn p3_repository_nbt_write_fixtures() {
    let dir = out_dir();
    fs::create_dir_all(&dir).unwrap();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test");
    let mut paths = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "nbt") {
                paths.push(path);
            }
        }
    }
    paths.sort();
    let mut admissible_lines = Vec::new();
    let mut inadmissible_lines = Vec::new();
    let mut outside = Vec::new();
    let started = std::time::Instant::now();
    let results = paths
        .par_iter()
        .map(|path| {
            let name = path
                .strip_prefix(&root)
                .unwrap()
                .with_extension("")
                .to_string_lossy()
                .replace('/', ":");
            let bytes = fs::read(path).unwrap();
            let nbt = match NBTRoot::from_nbt_bytes(&bytes) {
                Ok(nbt) => nbt,
                Err(error) => return (name, Err(format!("nbt read: {error}"))),
            };
            // `to_world` panics on a block name it does not know.
            let world = match std::panic::catch_unwind(|| nbt.to_world()) {
                Ok(world) => world,
                Err(_) => return (name, Err("block unknown to NBTRoot::to_world".into())),
            };
            let (dim, w, delays, saved) = match p3_kinds(&world) {
                Ok(v) => v,
                Err(reason) => return (name, Err(reason)),
            };
            if has_lock_geometry(dim, &w) {
                return (name, Err("repeater lock geometry".into()));
            }
            let switches = w.iter().filter(|k| matches!(k, Kind::Switch(_))).count();
            if switches > P3_MAX_WALK_SWITCHES {
                return (
                    name,
                    Err(format!("{switches} levers (> {P3_MAX_WALK_SWITCHES})")),
                );
            }
            let walk = (switches > P3_MAX_SWITCHES).then(|| p3_walk(switches));
            let run = simulate_with_delays(
                dim,
                &w,
                &|i| delays[i],
                walk.as_deref(),
                (P3_MAX_CYCLES, P3_MAX_EVENTS),
                Some(&saved),
            );
            let ok = admissible(dim, &w);
            let delays_over_one = delays.iter().filter(|&&d| d > 1).count();
            let line = (
                run.runs.len(),
                world_json(dim, &w, format!("p3-{name}"), &run),
            );
            (
                name,
                Ok((
                    ok,
                    line,
                    dim,
                    switches,
                    delays_over_one,
                    w.iter().filter(|&&k| is_component(k)).count(),
                )),
            )
        })
        .collect::<Vec<_>>();
    for (name, result) in results {
        match result {
            Ok((ok, line, dim, switches, delays_over_one, components)) => {
                println!(
                    "LEAN_DIFF p3 {name} dim={} levers={switches} components={components} delay>1={delays_over_one} admissible={ok} records={}",
                    dim.label(),
                    line.0
                );
                if ok {
                    admissible_lines.push(line);
                } else {
                    inadmissible_lines.push(line);
                }
            }
            Err(reason) => {
                println!("LEAN_DIFF p3 {name} outside: {reason}");
                outside.push((name, reason));
            }
        }
    }
    write_lines(
        &dir.join("p3-nbt.jsonl"),
        &admissible_lines.iter().collect::<Vec<_>>(),
    );
    write_lines(
        &dir.join("p3-nbt-inadmissible.jsonl"),
        &inadmissible_lines.iter().collect::<Vec<_>>(),
    );
    println!(
        "LEAN_DIFF p3 files={} admissible={} inadmissible={} outside={} elapsed={:?}",
        paths.len(),
        admissible_lines.len(),
        inadmissible_lines.len(),
        outside.len(),
        started.elapsed()
    );
}

// ===== P4: worlds of PR #69's physical-path regressions ======================
//
// `docs/alu_display_compiler_progress.md` "물리 경로에서 발견한 문제" 1, 8 and 9 were
// fixed in the simulator with unit tests that drive a solid block or dust
// directly (`externally_driven_cobble_survives_normalization_and_controls_torch`,
// `normalized_dust_recovery_notifies_downstream_repeater`,
// `normalized_cobble_release_notifies_both_downstream_repeaters`). Lean v0 has
// levers as its only inputs, so each world is written with a lever in place of
// the external drive and checked along the P1 paths (the transitions `j>k`
// cover the unit tests' input sequences).

fn p4_worlds() -> Vec<(&'static str, Dim, Vec<Kind>)> {
    let east = Attach::Wall(Dir4::East);
    // 1: a lever powers the support of a floor torch.
    let one = Dim::new(2, 1, 3);
    let w1 = fixture(
        one,
        &[
            ([0, 0, 1], Kind::Switch(east)),
            ([1, 0, 1], Kind::Solid),
            ([1, 0, 2], Kind::Torch(Attach::Floor)),
        ],
    );
    // 8: dust, dust, dust, repeater, dust on a row of solids; levers beside
    // the first and the third dust.
    let eight = Dim::new(7, 3, 3);
    let mut blocks = Vec::new();
    for x in 1..=5 {
        blocks.push(([x, 1, 0], Kind::Solid));
        blocks.push((
            [x, 1, 1],
            if x == 4 {
                Kind::Repeater(Dir4::West)
            } else {
                Kind::Dust
            },
        ));
    }
    for x in [1, 3] {
        blocks.push(([x, 2, 0], Kind::Solid));
        blocks.push(([x, 2, 1], Kind::Switch(Attach::Floor)));
    }
    let w8 = fixture(eight, &blocks);
    // 9: a lever powers a block read by two perpendicular repeaters.
    let nine = Dim::new(5, 5, 2);
    let w9 = fixture(
        nine,
        &[
            ([1, 2, 1], Kind::Switch(east)),
            ([2, 2, 1], Kind::Solid),
            ([3, 2, 0], Kind::Solid),
            ([3, 2, 1], Kind::Repeater(Dir4::West)),
            ([2, 3, 0], Kind::Solid),
            ([2, 3, 1], Kind::Repeater(Dir4::South)),
        ],
    );
    vec![
        ("pr69-1-lever-torch", one, w1),
        ("pr69-8-lever-dust-repeater", eight, w8),
        ("pr69-9-lever-two-repeaters", nine, w9),
    ]
}

fn lit_at(sim: &Simulator, p: [usize; 3]) -> bool {
    sim.world()[Position(p[0], p[1], p[2])].kind.is_powered()
}

/// Writes `target/lean-diff/p4-pr69.jsonl` and replays the unit tests' input
/// sequences with levers, idling between inputs as the verifier does.
#[test]
fn p4_pr69_regressions_write_fixtures() {
    let dir = out_dir();
    fs::create_dir_all(&dir).unwrap();
    let worlds = p4_worlds();
    let lines = worlds
        .iter()
        .map(|(name, dim, w)| world_lines(*dim, w, format!("p4-{name}")))
        .collect::<Vec<_>>();
    let lines = lines.iter().flatten().collect::<Vec<_>>();
    for (n, line) in &lines {
        println!("LEAN_DIFF p4 {} records={n}", line["id"]);
    }
    assert_eq!(lines.len(), 3, "no asymmetric image");
    write_lines(&dir.join("p4-pr69.jsonl"), &lines);

    let start = |dim: Dim, w: &[Kind]| {
        Simulator::from_settled_with_limits_and_trace(
            &rust_world(dim, w, |_| false),
            MAX_CYCLES,
            MAX_EVENTS,
            0,
        )
        .unwrap()
    };
    let step = |sim: &mut Simulator, inputs: Vec<(Position, bool)>| {
        sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES).unwrap();
        sim.drive_inputs_with_limits(inputs, MAX_CYCLES, MAX_EVENTS)
            .unwrap();
    };
    // 1: repeated ON/OFF of the torch's support.
    let (_, dim, w) = &worlds[0];
    let mut sim = start(*dim, w);
    for on in [true, true, false, false, true, false] {
        step(&mut sim, vec![(Position(0, 0, 1), on)]);
        assert_eq!(lit_at(&sim, [1, 0, 2]), !on);
        assert!(!sim.is_torch_burned_out(Position(1, 0, 2)));
    }
    // 8: both levers, then the right one released (the left keeps the chain
    // lit), then the left one released.
    let (_, dim, w) = &worlds[1];
    let mut sim = start(*dim, w);
    let (left, right) = (Position(1, 2, 1), Position(3, 2, 1));
    for (inputs, lit) in [
        (vec![(left, true), (right, true)], true),
        (vec![(left, true), (right, false)], true),
        (vec![(left, false), (right, false)], false),
    ] {
        step(&mut sim, inputs);
        assert_eq!(lit_at(&sim, [3, 1, 1]), lit, "dust before the repeater");
        assert_eq!(lit_at(&sim, [4, 1, 1]), lit, "repeater");
        assert_eq!(lit_at(&sim, [5, 1, 1]), lit, "dust after the repeater");
    }
    // 9: both repeaters follow the block through ON, OFF, ON.
    let (_, dim, w) = &worlds[2];
    let mut sim = start(*dim, w);
    for on in [true, false, true] {
        step(&mut sim, vec![(Position(1, 2, 1), on)]);
        assert_eq!(lit_at(&sim, [3, 2, 1]), on);
        assert_eq!(lit_at(&sim, [2, 3, 1]), on);
    }
}

// ===== recorded divergences ===================================================
//
// Every record on which `diff-check` found the Rust state rejected by
// `settledOn`, or Rust unstable while Lean has a settled state, falls into the
// classes below (docs/lean_differential_p1.md). Each test pins today's Rust
// behaviour on one representative; `formal/RedstoneFormal/DiffFixtures.lean`
// proves the Lean side for the same world.

fn fixture(dim: Dim, blocks: &[([i64; 3], Kind)]) -> Vec<Kind> {
    let mut w = vec![Kind::Air; dim.cells()];
    for &(p, kind) in blocks {
        w[dim.index(p).unwrap()] = kind;
    }
    assert!(admissible(dim, &w), "fixture must be admissible");
    w
}

fn torch_state(sim: &Simulator, p: [i64; 3]) -> (bool, bool) {
    let position = Position(p[0] as usize, p[1] as usize, p[2] as usize);
    let BlockKind::Torch { is_on } = sim.world()[position].kind else {
        panic!("no torch at {p:?}");
    };
    (is_on, sim.is_torch_burned_out(position))
}

const SOUTH: Attach = Attach::Wall(Dir4::South);

/// 2x2x2-001998: two torches whose loop has exactly one settled state
/// (`twoTorchLoop_settled`), but the simulator's all-lit start toggles both
/// torches together forever. Time-dependent: S0 uniqueness without an acyclic
/// stage order does not give convergence.
#[test]
fn divergence_two_torch_loop_oscillates_from_all_lit_start() {
    let dim = Dim::new(2, 2, 2);
    let w = fixture(
        dim,
        &[
            ([1, 0, 0], Kind::Solid),
            ([0, 1, 0], Kind::Torch(Attach::Wall(Dir4::East))),
            ([1, 1, 0], Kind::Solid),
            ([0, 0, 1], Kind::Torch(Attach::Wall(Dir4::North))),
            ([1, 0, 1], Kind::Dust),
            ([0, 1, 1], Kind::Solid),
            ([1, 1, 1], Kind::Dust),
        ],
    );
    let error = Simulator::from_settled_with_limits_and_trace(
        &rust_world(dim, &w, |_| false),
        MAX_CYCLES,
        MAX_EVENTS,
        0,
    )
    .expect_err("the all-lit start oscillates");
    assert!(
        error.message().contains("max cycle limit"),
        "{}",
        error.message()
    );
}

/// 2x2x2-004256 with the lever on: a torch-dust clock that has no settled state
/// (`leverClock_unsettled_on`). Rust stops it by burning the torch out.
/// Time-dependent (burnout is outside S0).
#[test]
fn divergence_clock_burns_out_under_lever() {
    let dim = Dim::new(2, 2, 2);
    let w = fixture(
        dim,
        &[
            ([0, 0, 0], Kind::Solid),
            ([1, 0, 0], Kind::Solid),
            ([0, 1, 0], Kind::Torch(SOUTH)),
            ([1, 1, 0], Kind::Switch(SOUTH)),
            ([0, 0, 1], Kind::Dust),
            ([1, 0, 1], Kind::Torch(Attach::Floor)),
            ([0, 1, 1], Kind::Solid),
        ],
    );
    let mut sim = Simulator::from_settled_with_limits_and_trace(
        &rust_world(dim, &w, |_| false),
        MAX_CYCLES,
        MAX_EVENTS,
        0,
    )
    .unwrap();
    assert_eq!(torch_state(&sim, [0, 1, 0]), (false, false));
    sim.drive_inputs_with_limits(vec![(Position(1, 1, 0), true)], MAX_CYCLES, MAX_EVENTS)
        .unwrap();
    assert_eq!(torch_state(&sim, [0, 1, 0]), (false, true), "burned out");
    assert_eq!(torch_state(&sim, [1, 0, 1]), (false, false));
}

/// 2x2x2-004258, transition lever on -> off: Lean has one settled state, with
/// the torch at (1,1,1) lit (`burnoutWorld_settled_off`). Rust's burnout is
/// permanent, so the torch that burned out during the clock stays dark and
/// `settledOn` rejects the record (`burnoutWorld_rejects_rust`). Time-dependent.
#[test]
fn divergence_burnout_is_permanent_after_release() {
    let dim = Dim::new(2, 2, 2);
    let w = fixture(
        dim,
        &[
            ([0, 0, 0], Kind::Solid),
            ([1, 0, 0], Kind::Solid),
            ([0, 1, 0], Kind::Torch(SOUTH)),
            ([1, 1, 0], Kind::Switch(SOUTH)),
            ([0, 0, 1], Kind::Dust),
            ([1, 0, 1], Kind::Torch(Attach::Floor)),
            ([0, 1, 1], Kind::Solid),
            ([1, 1, 1], Kind::Torch(Attach::Wall(Dir4::West))),
        ],
    );
    let mut sim = Simulator::from_settled_with_limits_and_trace(
        &rust_world(dim, &w, |_| false),
        MAX_CYCLES,
        MAX_EVENTS,
        0,
    )
    .unwrap();
    let lever = Position(1, 1, 0);
    sim.drive_inputs_with_limits(vec![(lever, true)], MAX_CYCLES, MAX_EVENTS)
        .unwrap();
    sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES).unwrap();
    sim.drive_inputs_with_limits(vec![(lever, false)], MAX_CYCLES, MAX_EVENTS)
        .unwrap();
    assert_eq!(torch_state(&sim, [1, 0, 1]), (true, false));
    assert_eq!(
        torch_state(&sim, [1, 1, 1]),
        (false, true),
        "stays burned out"
    );
    assert_eq!(torch_state(&sim, [0, 1, 0]), (false, true));
}

/// 3x1x3-047589-sym010 with both levers on, started fresh: the lever on
/// (1,0,2) keeps the dust lit, so the dust on (2,0,1) powers that block and the
/// torch on it must be dark; Lean has exactly that one settled state
/// (`missedTorch_settled`, `missedTorch_unique`). During the start-up the
/// block's power moves from the stale strong power of the torch below to the
/// dust's weak power without the block's count ever reaching zero, so no event
/// reaches the torch. P1 found Rust leaving the torch lit in this orientation
/// only (`missedTorch_rejects_rust` is that state). The closing normalization
/// now also re-evaluates torches when one disagrees with its support, so both
/// orientations agree with Lean.
#[test]
fn fresh_start_reevaluates_torch_whose_support_changed_source() {
    let dim = Dim::new(3, 1, 3);
    let east = Attach::Wall(Dir4::East);
    let w = fixture(
        dim,
        &[
            ([0, 0, 0], Kind::Switch(east)),
            ([1, 0, 0], Kind::Solid),
            ([2, 0, 0], Kind::Torch(Attach::Wall(Dir4::West))),
            ([1, 0, 1], Kind::Torch(east)),
            ([2, 0, 1], Kind::Solid),
            ([0, 0, 2], Kind::Switch(east)),
            ([1, 0, 2], Kind::Solid),
            ([2, 0, 2], Kind::Dust),
        ],
    );
    let fresh = |w: &[Kind]| {
        Simulator::from_settled_with_limits_and_trace(
            &rust_world(dim, w, |_| true),
            MAX_CYCLES,
            MAX_EVENTS,
            0,
        )
        .unwrap()
    };
    let sim = fresh(&w);
    assert_eq!(
        torch_state(&sim, [1, 0, 1]),
        (false, false),
        "torch on the dust-powered block is dark"
    );
    assert!(
        matches!(
            sim.world()[Position(2, 0, 2)].kind,
            BlockKind::Redstone { strength: 15, .. }
        ),
        "the dust on the torch's support is lit"
    );
    let mirror = Sym {
        swap: false,
        flip_x: true,
        flip_y: false,
    };
    let mirrored = fresh(&mirror.world(dim, &w));
    assert_eq!(torch_state(&mirrored, [1, 0, 1]), (false, false));
    // The Exact verifier's path (settle with the levers off, then drive) does
    // not hit it in either orientation.
    for w in [w.clone(), mirror.world(dim, &w)] {
        let mut sim = Simulator::from_settled_with_limits_and_trace(
            &rust_world(dim, &w, |_| false),
            MAX_CYCLES,
            MAX_EVENTS,
            0,
        )
        .unwrap();
        let levers = (0..w.len())
            .filter(|&i| matches!(w[i], Kind::Switch(_)))
            .map(|i| (dim.position(i), true))
            .collect();
        sim.drive_inputs_with_limits(levers, MAX_CYCLES, MAX_EVENTS)
            .unwrap();
        assert_eq!(torch_state(&sim, [1, 0, 1]), (false, false));
    }
}
