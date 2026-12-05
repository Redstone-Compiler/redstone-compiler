//! Representation loss of the Exact placer's constraint model Φ in small
//! boxes (`docs/representation_loss.md`).
//!
//! For a box, fixed lever sites and one fixed output cell:
//!
//! * **V** (physical answers): every block layout of the box over the
//!   placer's block alphabet (Support, Domain, NoLock and SwitchGap of
//!   `exact_placer.rsdsl`, levers only on the given sites) whose output cell
//!   (dust, repeater or torch, the model's observation contract) passes the
//!   Exact verifier's own simulator check: every settled input case reached
//!   from every other one (`j -> k`, idle in between) shows the truth table,
//!   no limit is hit and no torch burns out. Uniqueness of the settled state
//!   is judged afterwards by Lean (`lake exe diff-check` on the fixtures this
//!   file writes).
//! * **S** (Φ answers): the `Kind` projections of the CNF models of the
//!   default encoding, then what the placer's worker loop keeps after lazy
//!   loop clauses, the structural gate-cycle check and simulator verification
//!   (`ExactLocalPlacer::worker`).
//!
//! Layouts are counted as raw layouts (no symmetry reduction): the pins are
//! fixed, so the model's mirror rule is off too.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use serde_json::{json, Map, Value};

use super::encode::{CellKind, Encoding, CARDINALS, TORCH_ATTACH};
use super::solver::{SatSolver, SolveResult, StopSignal};
use super::verify;
use super::*;
use crate::world::block::BlockKind;
use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use crate::world::World;

const MAX_CYCLES: usize = 256;
const MAX_EVENTS: usize = 50_000;

fn delta(d: Direction) -> [i64; 3] {
    match d {
        Direction::East => [1, 0, 0],
        Direction::West => [-1, 0, 0],
        Direction::North => [0, 1, 0],
        Direction::South => [0, -1, 0],
        Direction::Top => [0, 0, 1],
        Direction::Bottom => [0, 0, -1],
        _ => unreachable!(),
    }
}

fn opposite(d: Direction) -> Direction {
    match d {
        Direction::East => Direction::West,
        Direction::West => Direction::East,
        Direction::North => Direction::South,
        Direction::South => Direction::North,
        Direction::Top => Direction::Bottom,
        Direction::Bottom => Direction::Top,
        _ => unreachable!(),
    }
}

fn is_perp(a: Direction, b: Direction) -> bool {
    (delta(a)[0] == 0) != (delta(b)[0] == 0)
}

const DIR6: [Direction; 6] = [
    Direction::East,
    Direction::West,
    Direction::North,
    Direction::South,
    Direction::Top,
    Direction::Bottom,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Geo {
    x: usize,
    y: usize,
    z: usize,
}

impl Geo {
    fn of(dim: DimSize) -> Self {
        Self { x: dim.0, y: dim.1, z: dim.2 }
    }
    fn cells(self) -> usize {
        self.x * self.y * self.z
    }
    fn pos(self, i: usize) -> [i64; 3] {
        [(i % self.x) as i64, ((i / self.x) % self.y) as i64, (i / (self.x * self.y)) as i64]
    }
    fn position(self, i: usize) -> Position {
        let p = self.pos(i);
        Position(p[0] as usize, p[1] as usize, p[2] as usize)
    }
    fn index(self, p: [i64; 3]) -> Option<usize> {
        let inside = |v: i64, n: usize| v >= 0 && (v as usize) < n;
        (inside(p[0], self.x) && inside(p[1], self.y) && inside(p[2], self.z))
            .then(|| p[0] as usize + self.x * (p[1] as usize + self.y * p[2] as usize))
    }
    fn step(self, i: usize, d: Direction) -> Option<usize> {
        let p = self.pos(i);
        let e = delta(d);
        self.index([p[0] + e[0], p[1] + e[1], p[2] + e[2]])
    }
    fn label(self) -> String {
        format!("{}x{}x{}", self.x, self.y, self.z)
    }
    fn key(self, i: usize) -> String {
        let p = self.pos(i);
        format!("{},{},{}", p[0], p[1], p[2])
    }
}

fn kind_at(geo: Geo, w: &[CellKind], i: usize, d: Direction) -> CellKind {
    geo.step(i, d).map_or(CellKind::Air, |j| w[j])
}

fn needs_solid_below(kind: CellKind) -> bool {
    matches!(
        kind,
        CellKind::Dust
            | CellKind::Repeater(_)
            | CellKind::Torch(Direction::Bottom)
            | CellKind::Switch(Direction::Bottom)
    )
}

/// The kinds `choice Kind` offers a cell with nothing fixed and no driving
/// output (so no repeater points out of the box), without switches.
fn domain(geo: Geo, i: usize) -> Vec<CellKind> {
    let has = |d: Direction| geo.step(i, d).is_some();
    let mut kinds = vec![CellKind::Air, CellKind::Solid];
    if has(Direction::Bottom) {
        kinds.push(CellKind::Dust);
    }
    for a in TORCH_ATTACH {
        if has(a) {
            kinds.push(CellKind::Torch(a));
        }
    }
    for d in CARDINALS {
        if has(Direction::Bottom) && has(d) && has(opposite(d)) {
            kinds.push(CellKind::Repeater(d));
        }
    }
    kinds
}

/// Support, NoLock and SwitchGap (as `tests/lean_differential.rs`).
fn cell_admissible(geo: Geo, w: &[CellKind], i: usize) -> bool {
    match w[i] {
        CellKind::Dust => kind_at(geo, w, i, Direction::Bottom) == CellKind::Solid,
        CellKind::Repeater(d) => {
            if kind_at(geo, w, i, Direction::Bottom) != CellKind::Solid {
                return false;
            }
            if let CellKind::Repeater(q) = kind_at(geo, w, i, opposite(d)) {
                if is_perp(d, q) {
                    return false;
                }
            }
            true
        }
        CellKind::Torch(a) => kind_at(geo, w, i, a) == CellKind::Solid,
        CellKind::Switch(a) => {
            if kind_at(geo, w, i, a) != CellKind::Solid {
                return false;
            }
            for d in DIR6 {
                if d == a {
                    continue;
                }
                let Some(t) = geo.step(i, d) else { continue };
                for b in TORCH_ATTACH {
                    if let Some(u) = geo.step(t, opposite(b)) {
                        if w[u] == CellKind::Torch(b) {
                            return false;
                        }
                    }
                }
                if w[t] == CellKind::Solid {
                    for e in CARDINALS {
                        if kind_at(geo, w, t, e) == CellKind::Repeater(opposite(e)) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        CellKind::Air | CellKind::Solid => true,
    }
}

fn admissible(geo: Geo, w: &[CellKind]) -> bool {
    (0..w.len()).all(|i| cell_admissible(geo, w, i))
}

fn code(kind: CellKind) -> u8 {
    let dir = |d: Direction| match d {
        Direction::Bottom => 0,
        Direction::East => 1,
        Direction::West => 2,
        Direction::North => 3,
        Direction::South => 4,
        _ => unreachable!(),
    };
    match kind {
        CellKind::Air => 0,
        CellKind::Solid => 1,
        CellKind::Dust => 2,
        CellKind::Torch(a) => 3 + dir(a),
        CellKind::Repeater(d) => 8 + dir(d),
        CellKind::Switch(a) => 13 + dir(a),
    }
}

fn blocks(w: &[CellKind]) -> usize {
    w.iter().filter(|k| **k != CellKind::Air).count()
}

/// One lever per input (in netlist input order) and the output cell.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Pins {
    switches: Vec<(usize, Direction)>,
    output: usize,
}

/// A layout's observable behaviour, as the Exact verifier sees it.
struct Observation {
    /// Bit `k`: the cell is powered after settling from all-off and driving
    /// case `k` (`settle_case`).
    settle: Vec<u64>,
    /// The cell's value after every transition `j -> k` (idle in between),
    /// when it does not depend on `j`; `None` when it does.
    transition: Vec<Option<u64>>,
}

fn inputs_of(geo: Geo, switches: &[usize], case: usize) -> Vec<(Position, bool)> {
    switches
        .iter()
        .enumerate()
        .map(|(bit, &i)| (geo.position(i), case & (1 << bit) != 0))
        .collect()
}

fn powered_bits(geo: Geo, sim: &Simulator, out: &mut [u64], bit: u64) {
    for (i, mask) in out.iter_mut().enumerate() {
        if sim.world()[geo.position(i)].kind.is_powered() {
            *mask |= bit;
        }
    }
}

/// Settle path for every case, or `None` if the verifier would reject the
/// layout for any output (a failed settle).
fn settle_functions(geo: Geo, w: &[CellKind], switches: &[usize]) -> Option<(Simulator, Vec<Simulator>, Vec<u64>)> {
    let world = World::from(&verify::build_world(DimSize(geo.x, geo.y, geo.z), w));
    let base = Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 0).ok()?;
    let cases = 1usize << switches.len();
    let mut settle = vec![0u64; w.len()];
    let mut sims = Vec::with_capacity(cases);
    for case in 0..cases {
        let mut sim = base.clone();
        sim.drive_inputs_with_limits(inputs_of(geo, switches, case), MAX_CYCLES, MAX_EVENTS).ok()?;
        powered_bits(geo, &sim, &mut settle, 1 << case);
        sims.push(sim);
    }
    Some((base, sims, settle))
}

/// The verifier's transition check (`verify_rows`), for every cell at once.
fn observe(geo: Geo, w: &[CellKind], switches: &[usize]) -> Option<Observation> {
    let (_, sims, settle) = settle_functions(geo, w, switches)?;
    let cases = sims.len();
    let mut transition: Vec<Option<u64>> = vec![None; w.len()];
    for (from, start) in sims.iter().enumerate() {
        let mut idle = start.clone();
        idle.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES).ok()?;
        let mut seen = vec![0u64; w.len()];
        for to in 0..cases {
            let mut sim = idle.clone();
            sim.drive_inputs_with_limits(inputs_of(geo, switches, to), MAX_CYCLES, MAX_EVENTS).ok()?;
            for (position, block) in sim.world().iter_block() {
                if block.kind.is_torch() && sim.is_torch_burned_out(position) {
                    return None;
                }
            }
            powered_bits(geo, &sim, &mut seen, 1 << to);
        }
        for (i, value) in seen.into_iter().enumerate() {
            if from == 0 {
                transition[i] = Some(value);
            } else if transition[i] != Some(value) {
                transition[i] = None;
            }
        }
    }
    Some(Observation { settle, transition })
}

/// Physical answers of one box with a fixed number of levers anywhere: every
/// admissible world, bucketed by (pins, output cell, function) for the
/// target functions.
struct VCensus {
    geo: Geo,
    admissible: u64,
    simulated: u64,
    /// Worlds whose settle-path and transition functions differ at a target
    /// output (the verifier accepts by transitions only).
    settle_disagreements: u64,
    buckets: HashMap<Pins, Vec<(u64, Vec<u8>)>>,
    elapsed: Duration,
}

fn decode_world(codes: &[u8]) -> Vec<CellKind> {
    let dir = |c: u8| match c {
        0 => Direction::Bottom,
        1 => Direction::East,
        2 => Direction::West,
        3 => Direction::North,
        _ => Direction::South,
    };
    codes
        .iter()
        .map(|&c| match c {
            0 => CellKind::Air,
            1 => CellKind::Solid,
            2 => CellKind::Dust,
            3..=7 => CellKind::Torch(dir(c - 3)),
            8..=12 => CellKind::Repeater(dir(c - 8)),
            _ => CellKind::Switch(dir(c - 13)),
        })
        .collect()
}

fn v_census(dim: DimSize, levers: usize, targets: &[u64]) -> VCensus {
    let geo = Geo::of(dim);
    let n = geo.cells();
    let start = Instant::now();
    let domains: Vec<Vec<CellKind>> = (0..n)
        .map(|i| {
            let mut d = domain(geo, i);
            for a in TORCH_ATTACH {
                if geo.step(i, a).is_some() {
                    d.push(CellKind::Switch(a));
                }
            }
            d
        })
        .collect();
    // Split the search on the first layer so rayon has work to share.
    let split = (geo.x * geo.y).min(n);
    let mut prefixes = Vec::new();
    fn prefix(geo: Geo, domains: &[Vec<CellKind>], w: &mut Vec<CellKind>, i: usize, split: usize, levers: usize, out: &mut Vec<Vec<CellKind>>) {
        if i == split {
            out.push(w.clone());
            return;
        }
        for &k in &domains[i] {
            if needs_solid_below(k) && kind_at(geo, w, i, Direction::Bottom) != CellKind::Solid {
                continue;
            }
            // Count only the cells before `i`: `w[i]` still holds the previous
            // candidate, which made every attachment after the first lever
            // direction look like a second lever (found by `dominance_v_census`).
            if matches!(k, CellKind::Switch(_)) && w[..i].iter().filter(|c| matches!(c, CellKind::Switch(_))).count() >= levers {
                continue;
            }
            w[i] = k;
            prefix(geo, domains, w, i + 1, split, levers, out);
        }
        w[i] = CellKind::Air;
    }
    prefix(geo, &domains, &mut vec![CellKind::Air; n], 0, split, levers, &mut prefixes);

    struct Acc {
        admissible: u64,
        simulated: u64,
        settle_disagreements: u64,
        buckets: HashMap<Pins, Vec<(u64, Vec<u8>)>>,
    }
    let merged = Mutex::new(Acc { admissible: 0, simulated: 0, settle_disagreements: 0, buckets: HashMap::new() });
    prefixes.into_par_iter().for_each(|mut w| {
        let mut acc = Acc { admissible: 0, simulated: 0, settle_disagreements: 0, buckets: HashMap::new() };
        fn go(geo: Geo, domains: &[Vec<CellKind>], w: &mut Vec<CellKind>, i: usize, used: usize, levers: usize, targets: &[u64], acc: &mut Acc) {
            if i == w.len() {
                if used != levers || !admissible(geo, w) {
                    return;
                }
                acc.admissible += 1;
                leaf(geo, w, targets, acc);
                return;
            }
            for &k in &domains[i] {
                if needs_solid_below(k) && kind_at(geo, w, i, Direction::Bottom) != CellKind::Solid {
                    continue;
                }
                let lever = matches!(k, CellKind::Switch(_));
                if lever && used >= levers {
                    continue;
                }
                // Attachments to cells already placed can be checked now.
                if let CellKind::Torch(a) | CellKind::Switch(a) = k {
                    if let Some(j) = geo.step(i, a) {
                        if j < i && w[j] != CellKind::Solid {
                            continue;
                        }
                    }
                }
                w[i] = k;
                go(geo, domains, w, i + 1, used + usize::from(lever), levers, targets, acc);
            }
            w[i] = CellKind::Air;
        }
        fn leaf(geo: Geo, w: &[CellKind], targets: &[u64], acc: &mut Acc) {
            let observable = |k: CellKind| matches!(k, CellKind::Dust | CellKind::Repeater(_) | CellKind::Torch(_));
            if !w.iter().any(|&k| observable(k)) {
                return;
            }
            let switches: Vec<usize> = (0..w.len()).filter(|&i| matches!(w[i], CellKind::Switch(_))).collect();
            let Some((_, _, settle)) = settle_functions(geo, w, &switches) else { return };
            if !(0..w.len()).any(|i| observable(w[i]) && targets.contains(&settle[i])) {
                return;
            }
            acc.simulated += 1;
            let Some(obs) = observe(geo, w, &switches) else { return };
            let codes: Vec<u8> = w.iter().map(|&k| code(k)).collect();
            let pins_switches: Vec<(usize, Direction)> = switches
                .iter()
                .map(|&i| match w[i] {
                    CellKind::Switch(a) => (i, a),
                    _ => unreachable!(),
                })
                .collect();
            for i in 0..w.len() {
                if !observable(w[i]) {
                    continue;
                }
                let Some(f) = obs.transition[i] else { continue };
                if !targets.contains(&f) {
                    if targets.contains(&obs.settle[i]) {
                        acc.settle_disagreements += 1;
                    }
                    continue;
                }
                if obs.settle[i] != f {
                    acc.settle_disagreements += 1;
                }
                acc.buckets
                    .entry(Pins { switches: pins_switches.clone(), output: i })
                    .or_default()
                    .push((f, codes.clone()));
            }
        }
        let i0 = split;
        let used = w.iter().filter(|c| matches!(c, CellKind::Switch(_))).count();
        go(geo, &domains, &mut w, i0, used, levers, targets, &mut acc);
        let mut m = merged.lock().unwrap();
        m.admissible += acc.admissible;
        m.simulated += acc.simulated;
        m.settle_disagreements += acc.settle_disagreements;
        for (k, mut v) in acc.buckets {
            m.buckets.entry(k).or_default().append(&mut v);
        }
    });
    let acc = merged.into_inner().unwrap();
    VCensus {
        geo,
        admissible: acc.admissible,
        simulated: acc.simulated,
        settle_disagreements: acc.settle_disagreements,
        buckets: acc.buckets,
        elapsed: start.elapsed(),
    }
}

fn graph_placer(assignments: &[(&str, &str)]) -> eyre::Result<ExactLocalPlacer> {
    let graph = crate::graph::logic::LogicGraph::from_assignments(
        assignments.iter().map(|(n, e)| (n.to_string(), e.to_string())),
    )?
    .prepare_place()?;
    ExactLocalPlacer::new(&graph)
}

fn config_for(dim: DimSize, pins: &Pins, placer: &ExactLocalPlacer) -> ExactPlacerConfig {
    let geo = Geo::of(dim);
    let names = placer.netlist().input_names();
    let mut config = ExactPlacerConfig::new(dim);
    for (name, &(cell, attach)) in names.iter().zip(&pins.switches) {
        config = config.with_input_site(name.clone(), geo.position(cell), attach);
    }
    let output = placer.netlist().outputs[0].0.clone();
    config.with_output_sites(output, [geo.position(pins.output)])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Setting {
    Default,
    NoGateCycleCheck,
    Timing,
    UnpoweredWires,
    LazyDustMerge,
    RawTruthBits,
}

impl Setting {
    const ALL: [Setting; 6] = [
        Setting::Default,
        Setting::NoGateCycleCheck,
        Setting::Timing,
        Setting::UnpoweredWires,
        Setting::LazyDustMerge,
        Setting::RawTruthBits,
    ];
    fn apply(self, config: &mut ExactPlacerConfig) {
        match self {
            Setting::Default => {}
            Setting::NoGateCycleCheck => config.tuning.gate_cycle_check = false,
            Setting::Timing => config.timing = true,
            Setting::UnpoweredWires => config.allow_unpowered_wires = true,
            Setting::LazyDustMerge => {
                config.model_params.insert("lazy_dust_merge".into(), true.into());
            }
            Setting::RawTruthBits => {
                config.model_params.insert("raw_truth_bits".into(), true.into());
            }
        }
    }
}

/// What the placer's worker loop does with each `Kind` projection.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Fate {
    Verified,
    Rejected(String),
}

struct SCensus {
    /// `Kind` projections of the plain CNF models.
    cnf: HashSet<Vec<u8>>,
    /// Projections the worker loop reached after lazy clauses and the
    /// gate-cycle check, with the simulator's verdict.
    pipeline: HashMap<Vec<u8>, Fate>,
    complete: bool,
    encode_time: Duration,
    cnf_time: Duration,
    pipeline_time: Duration,
    variables: i32,
    clauses: usize,
    vocabulary: Vec<u64>,
    /// Models the lazy loop clauses refined, and those the gate-cycle check cut.
    lazy_refined: usize,
    gate_refined: usize,
}

fn kinds_codes(kinds: &[CellKind]) -> Vec<u8> {
    kinds.iter().map(|&k| code(k)).collect()
}

fn s_census(placer: &ExactLocalPlacer, config: &ExactPlacerConfig, budget: Duration) -> eyre::Result<SCensus> {
    let netlist = placer.netlist();
    let started = Instant::now();
    let encoding = Encoding::build(netlist, config)?;
    let encode_time = started.elapsed();
    let stop = AtomicBool::new(false);
    let deadline = Instant::now() + budget;
    let signal = StopSignal { stop: &stop, deadline: Some(deadline), restart: None };
    let mut complete = true;

    let started = Instant::now();
    let mut cnf = HashSet::new();
    {
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&encoding.cnf);
        loop {
            match solver.solve(&[], &signal) {
                SolveResult::Sat => {
                    let (kinds, lits) = verify::decode_kinds(&encoding, &solver);
                    cnf.insert(kinds_codes(&kinds));
                    solver.add_clause(&lits.iter().map(|l| -l).collect::<Vec<_>>());
                }
                SolveResult::Unsat => break,
                _ => {
                    complete = false;
                    break;
                }
            }
        }
    }
    let cnf_time = started.elapsed();

    // The worker loop of `ExactLocalPlacer::worker` with the default tuning:
    // no staged search, no objective, one worker.
    let started = Instant::now();
    let mut pipeline = HashMap::new();
    let (mut lazy_refined, mut gate_refined) = (0, 0);
    {
        let mut solver = SatSolver::new(config.seed);
        solver.add_cnf(&encoding.cnf);
        let index = acyclic::LazyIndex::new(&encoding);
        let gate_cycle_check = config.tuning.gate_cycle_check && netlist.state.is_empty();
        let mut aux = acyclic::AuxVars::new(&encoding);
        aux.explain_output_inputs = netlist.state.is_empty()
            && config.given_signals.is_empty()
            && config.carry.is_none()
            && !config.relax_soundness
            && config.absent_inputs.is_empty();
        aux.learn_feedback_order =
            config.stage_levels == 0 && encoding.cuts.is_empty() && !config.tuning.eager_feedback;
        loop {
            match solver.solve(&[], &signal) {
                SolveResult::Sat => {}
                SolveResult::Unsat => break,
                _ => {
                    complete = false;
                    break;
                }
            }
            let mut lazy = acyclic::LazyStats::default();
            if acyclic::refine(&encoding, &index, &mut solver, &mut aux, &mut lazy) > 0 {
                lazy_refined += 1;
                continue;
            }
            if gate_cycle_check && gate_cycles::refine(&encoding, &mut solver) > 0 {
                gate_refined += 1;
                continue;
            }
            let mut decoded = verify::decode(&encoding, &solver, netlist);
            let world = verify::build_world(config.dim, &decoded.kinds);
            let fate = match verify::verify_candidate(&encoding, netlist, &mut decoded, &world, &config.tuning) {
                Ok(()) => Fate::Verified,
                Err(failure) => Fate::Rejected(failure.message),
            };
            pipeline.insert(kinds_codes(&decoded.kinds), fate);
            solver.add_clause(&decoded.kind_lits.iter().map(|l| -l).collect::<Vec<_>>());
        }
    }
    Ok(SCensus {
        cnf,
        pipeline,
        complete,
        encode_time,
        cnf_time,
        pipeline_time: started.elapsed(),
        variables: encoding.cnf.num_vars(),
        clauses: encoding.cnf.clause_count(),
        vocabulary: encoding.classes.iter().map(|c| c.function).collect(),
        lazy_refined,
        gate_refined,
    })
}

/// Is this exact layout a model of the CNF built with `setting` (plus
/// `extra`), with every cell fixed?
fn fixed_sat(placer: &ExactLocalPlacer, base: &ExactPlacerConfig, w: &[CellKind], tweak: &dyn Fn(&mut ExactPlacerConfig)) -> eyre::Result<bool> {
    let geo = Geo::of(base.dim);
    let mut config = base.clone();
    tweak(&mut config);
    for (i, &k) in w.iter().enumerate() {
        config.fixed_cells.insert(geo.position(i), k);
    }
    let encoding = match Encoding::build(placer.netlist(), &config) {
        Ok(e) => e,
        // A fixed kind outside the domain (e.g. a dust without support) is
        // impossible; the grounder may report that as an error.
        Err(_) => return Ok(false),
    };
    let stop = AtomicBool::new(false);
    let signal = StopSignal { stop: &stop, deadline: Some(Instant::now() + Duration::from_secs(60)), restart: None };
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&encoding.cnf);
    Ok(matches!(solver.solve(&[], &signal), SolveResult::Sat))
}

/// Static features of a lost layout, read from its simulation.
fn features(geo: Geo, w: &[CellKind], pins: &Pins, vocabulary: &[u64], full: u64) -> Vec<&'static str> {
    let switches: Vec<usize> = pins.switches.iter().map(|&(i, _)| i).collect();
    let mut out = Vec::new();
    let Some((_, _, settle)) = settle_functions(geo, w, &switches) else {
        return vec!["settle-failed"];
    };
    let mut dead = false;
    let mut dead_torch = false;
    let mut outside = false;
    let mut always = false;
    for (i, &k) in w.iter().enumerate() {
        match k {
            CellKind::Dust | CellKind::Repeater(_) if settle[i] == 0 => dead = true,
            CellKind::Torch(_) if settle[i] == 0 => dead_torch = true,
            CellKind::Air => {}
            _ => {
                let f = settle[i];
                if f == full && !vocabulary.contains(&full) {
                    always = true;
                } else if f != 0 && !vocabulary.contains(&f) {
                    outside = true;
                }
            }
        }
    }
    if dead {
        out.push("dead-wire");
    }
    if dead_torch {
        out.push("dead-torch");
    }
    if always {
        out.push("always-on");
    }
    if outside {
        out.push("outside-vocabulary");
    }
    out
}

/// Minimal sets of relaxations under which the fixed layout satisfies Φ.
fn relaxations(placer: &ExactLocalPlacer, base: &ExactPlacerConfig, w: &[CellKind]) -> eyre::Result<String> {
    let names = ["U", "R", "M", "G"]; // unpowered wires, raw bits, merged dust, no gate check
    let apply = |config: &mut ExactPlacerConfig, mask: usize| {
        if mask & 1 != 0 {
            Setting::UnpoweredWires.apply(config);
        }
        if mask & 2 != 0 {
            Setting::RawTruthBits.apply(config);
        }
        if mask & 4 != 0 {
            Setting::LazyDustMerge.apply(config);
        }
        if mask & 8 != 0 {
            Setting::NoGateCycleCheck.apply(config);
        }
    };
    let mut found: Vec<usize> = Vec::new();
    let mut masks: Vec<usize> = (1..16).collect();
    masks.sort_by_key(|m| (m.count_ones(), *m));
    for mask in masks {
        // gate_cycle_check is not part of the CNF; only lazily applied.
        if mask & 8 != 0 {
            continue;
        }
        if found.iter().any(|f| f & mask == *f) {
            continue;
        }
        if fixed_sat(placer, base, w, &|c| apply(c, mask))? {
            found.push(mask);
        }
    }
    if found.is_empty() {
        return Ok("none".into());
    }
    Ok(found
        .iter()
        .map(|m| (0..4).filter(|b| m & (1 << b) != 0).map(|b| names[b]).collect::<Vec<_>>().join("+"))
        .collect::<Vec<_>>()
        .join("|"))
}

fn picture(geo: Geo, w: &[CellKind], pins: &Pins) -> String {
    let glyph = |k: CellKind| -> String {
        let d = |d: Direction| match d {
            Direction::Bottom => "_",
            Direction::East => "e",
            Direction::West => "w",
            Direction::North => "n",
            Direction::South => "s",
            _ => "?",
        };
        match k {
            CellKind::Air => ".".into(),
            CellKind::Solid => "#".into(),
            CellKind::Dust => "*".into(),
            CellKind::Torch(a) => format!("T{}", d(a)),
            CellKind::Repeater(r) => format!("R{}", d(r)),
            CellKind::Switch(a) => format!("L{}", d(a)),
        }
    };
    let mut s = String::new();
    for z in (0..geo.z).rev() {
        let _ = writeln!(s, "z={z}");
        for y in (0..geo.y).rev() {
            let row = (0..geo.x)
                .map(|x| {
                    let i = x + geo.x * (y + geo.y * z);
                    let mut g = glyph(w[i]);
                    if i == pins.output {
                        g.push('!');
                    }
                    format!("{g:>4}")
                })
                .collect::<String>();
            let _ = writeln!(s, "  y={y} {row}");
        }
    }
    s
}

/// Lean fixtures in the P1 format: the settle path for every case.
fn fixture_line(geo: Geo, w: &[CellKind], id: &str) -> Option<Value> {
    let switches: Vec<usize> = (0..w.len()).filter(|&i| matches!(w[i], CellKind::Switch(_))).collect();
    let (_, sims, _) = settle_functions(geo, w, &switches)?;
    let name = |d: Direction| match d {
        Direction::Bottom => "floor",
        Direction::East => "east",
        Direction::West => "west",
        Direction::North => "north",
        Direction::South => "south",
        _ => unreachable!(),
    };
    let mut blocks_json = Vec::new();
    for (i, &k) in w.iter().enumerate() {
        let p = geo.pos(i);
        let pos = json!([p[0], p[1], p[2]]);
        blocks_json.push(match k {
            CellKind::Air => continue,
            CellKind::Solid => json!({"pos": pos, "kind": "solid"}),
            CellKind::Dust => json!({"pos": pos, "kind": "dust"}),
            CellKind::Torch(a) => json!({"pos": pos, "kind": "torch", "attach": name(a)}),
            CellKind::Repeater(d) => json!({"pos": pos, "kind": "repeater", "dir": name(d)}),
            CellKind::Switch(a) => json!({"pos": pos, "kind": "switch", "attach": name(a)}),
        });
    }
    let mut cases = Vec::new();
    for (case, sim) in sims.iter().enumerate() {
        let (mut lit, mut level, mut burned, mut locked) = (Vec::new(), Map::new(), Vec::new(), Vec::new());
        for (i, &k) in w.iter().enumerate() {
            let position = geo.position(i);
            match (k, sim.world()[position].kind) {
                (CellKind::Torch(_), BlockKind::Torch { is_on }) => {
                    if is_on {
                        lit.push(geo.key(i));
                    }
                    if sim.is_torch_burned_out(position) {
                        burned.push(geo.key(i));
                    }
                }
                (CellKind::Switch(_), BlockKind::Switch { is_on }) if is_on => lit.push(geo.key(i)),
                (CellKind::Repeater(_), BlockKind::Repeater { is_on, is_locked, .. }) => {
                    if is_on {
                        lit.push(geo.key(i));
                    }
                    if is_locked {
                        locked.push(geo.key(i));
                    }
                }
                (CellKind::Dust, BlockKind::Redstone { strength, .. }) => {
                    level.insert(geo.key(i), json!(strength));
                }
                _ => {}
            }
        }
        let inputs = switches
            .iter()
            .enumerate()
            .map(|(bit, &i)| (geo.key(i), json!(case & (1 << bit) != 0)))
            .collect::<Map<_, _>>();
        cases.push(json!({"via": "settle", "inputs": inputs, "rust": {
            "status": "ok", "lit": lit, "level": level, "burned_out": burned, "locked": locked}}));
    }
    Some(json!({
        "id": id,
        "dim": [geo.x, geo.y, geo.z],
        "blocks": blocks_json,
        "switches": switches.iter().map(|&i| geo.key(i)).collect::<Vec<_>>(),
        "nbt": {"status": "error", "message": "not written"},
        "cases": cases,
    }))
}

struct Netlist {
    name: &'static str,
    expr: &'static str,
    inputs: usize,
    function: u64,
}

const NETLISTS: [Netlist; 8] = [
    Netlist { name: "buffer", expr: "a", inputs: 1, function: 0b10 },
    Netlist { name: "inverter", expr: "~a", inputs: 1, function: 0b01 },
    Netlist { name: "or", expr: "a|b", inputs: 2, function: 0b1110 },
    Netlist { name: "nor", expr: "~(a|b)", inputs: 2, function: 0b0001 },
    Netlist { name: "and", expr: "a&b", inputs: 2, function: 0b1000 },
    Netlist { name: "nand", expr: "~(a&b)", inputs: 2, function: 0b0111 },
    Netlist { name: "xor", expr: "a^b", inputs: 2, function: 0b0110 },
    Netlist { name: "xnor", expr: "~(a^b)", inputs: 2, function: 0b1001 },
];

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn out_dir() -> std::path::PathBuf {
    let dir = std::path::PathBuf::from(
        std::env::var("REPR_LOSS_DIR").unwrap_or_else(|_| "target/repr-loss".into()),
    );
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn parse_boxes(spec: &str) -> Vec<(DimSize, usize)> {
    // "1x3x2:1,2x3x2:1,1x4x2:2"
    spec.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            let (dim, levers) = s.split_once(':').expect("box:levers");
            let d: Vec<usize> = dim.split('x').map(|v| v.parse().unwrap()).collect();
            (DimSize(d[0], d[1], d[2]), levers.parse().unwrap())
        })
        .collect()
}

/// World counts only (no S): `REPR_BOXES="1x3x2:1,..."`.
#[test]
#[ignore]
fn representation_loss_world_counts() {
    let spec = std::env::var("REPR_BOXES").unwrap_or_else(|_| "1x3x2:1,1x4x2:2".into());
    for (dim, levers) in parse_boxes(&spec) {
        let targets: Vec<u64> = NETLISTS.iter().filter(|n| n.inputs == levers).map(|n| n.function).collect();
        let v = v_census(dim, levers, &targets);
        let hits: usize = v.buckets.values().map(|b| b.len()).sum();
        eprintln!(
            "COUNT {} levers={levers} admissible={} simulated={} pins={} hits={hits} settle_disagreements={} elapsed={:.1}s",
            v.geo.label(), v.admissible, v.simulated, v.buckets.len(), v.settle_disagreements, v.elapsed.as_secs_f64()
        );
    }
}

/// Layouts of `set` from which no single block (other than a lever) can be
/// removed with the result still in `set`.
fn irredundant(set: &HashSet<Vec<u8>>, pins: &Pins) -> HashSet<Vec<u8>> {
    let fixed: Vec<usize> = pins.switches.iter().map(|&(i, _)| i).collect();
    set.iter()
        .filter(|w| {
            let mut v = (*w).clone();
            for i in 0..v.len() {
                if v[i] == 0 || fixed.contains(&i) {
                    continue;
                }
                let old = v[i];
                v[i] = 0;
                let redundant = set.contains(&v);
                v[i] = old;
                if redundant {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect()
}

fn min_blocks<'a>(set: impl Iterator<Item = &'a Vec<u8>>) -> Option<usize> {
    set.map(|c| c.iter().filter(|&&b| b != 0).count()).min()
}

fn histogram<'a>(set: impl Iterator<Item = &'a Vec<u8>>) -> BTreeMap<usize, usize> {
    let mut h = BTreeMap::new();
    for c in set {
        *h.entry(c.iter().filter(|&&b| b != 0).count()).or_default() += 1;
    }
    h
}

fn bump(map: &mut BTreeMap<String, usize>, key: impl Into<String>, by: usize) {
    *map.entry(key.into()).or_default() += by;
}

#[derive(Default)]
struct Summary {
    pins: usize,
    incomplete: usize,
    v: usize,
    s_cnf: usize,
    s_lazy: usize,
    s: usize,
    v_minus_s: usize,
    s_minus_v: usize,
    s_cnf_minus_v: usize,
    v_irr: usize,
    s_irr: usize,
    v_irr_minus_s: usize,
    s_empty_v_not: usize,
    min_worse: usize,
    min_worse_max: usize,
    min_v: Option<usize>,
    min_s: Option<usize>,
    seconds: f64,
    features: BTreeMap<String, usize>,
    relax: BTreeMap<String, usize>,
    combined: BTreeMap<String, usize>,
    post: BTreeMap<String, usize>,
    rejections: BTreeMap<String, usize>,
    s_minus_v_causes: BTreeMap<String, usize>,
    sampled: usize,
}

fn opt_min(a: Option<usize>, b: Option<usize>) -> Option<usize> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, None) => x,
        (None, y) => y,
    }
}

/// The measurement. Environment:
/// * `REPR_BOXES`: `"1x3x2:1,1x4x2:2"` (box and lever count);
/// * `REPR_MAX_PINS`: pin placements per box and netlist for the default
///   setting, most answers first (0: all);
/// * `REPR_SETTING_PINS`: the same for the comparison settings (0: all);
/// * `REPR_SETTINGS`: comma list of settings (default all);
/// * `REPR_BUDGET_S`: time limit per AllSAT run;
/// * `REPR_SAMPLE`: lost layouts per pin placement whose relaxations are
///   searched, beyond those within one block of `min_blocks(V)`;
/// * `REPR_LEAN_CAP`: most V layouts written as Lean fixtures;
/// * `REPR_NETLISTS`: comma list of netlist names (default all);
/// * `REPR_LOSS_DIR`: output directory (default `target/repr-loss`).
#[test]
#[ignore]
fn representation_loss_measure() -> eyre::Result<()> {
    let spec = std::env::var("REPR_BOXES").unwrap_or_else(|_| "1x3x2:1,1x4x2:2".into());
    let max_pins = env_usize("REPR_MAX_PINS", 0);
    let setting_pins = env_usize("REPR_SETTING_PINS", 0);
    let budget = Duration::from_secs(env_usize("REPR_BUDGET_S", 120) as u64);
    let sample = env_usize("REPR_SAMPLE", 40);
    let lean_cap = env_usize("REPR_LEAN_CAP", 200_000);
    let settings: Vec<Setting> = match std::env::var("REPR_SETTINGS") {
        Ok(s) => Setting::ALL.into_iter().filter(|x| s.split(',').any(|n| n == format!("{x:?}"))).collect(),
        Err(_) => Setting::ALL.to_vec(),
    };
    let dir = out_dir();
    let run_started = Instant::now();
    let mut rows = Vec::new();
    let mut summaries = Vec::new();
    let mut boxes = Vec::new();
    let mut lean_worlds: BTreeMap<String, (Geo, Vec<u8>)> = BTreeMap::new();
    let mut lean_candidates = 0usize;
    let mut examples = String::new();
    let mut shown: HashSet<String> = HashSet::new();
    for (dim, levers) in parse_boxes(&spec) {
        let netlists: Vec<&Netlist> = NETLISTS.iter().filter(|n| n.inputs == levers).collect();
        let targets: Vec<u64> = netlists.iter().map(|n| n.function).collect();
        let v = v_census(dim, levers, &targets);
        let only = std::env::var("REPR_NETLISTS").ok();
        let netlists: Vec<&Netlist> = netlists
            .into_iter()
            .filter(|n| only.as_ref().is_none_or(|o| o.split(',').any(|x| x == n.name)))
            .collect();
        let geo = v.geo;
        eprintln!(
            "V {} levers={levers} admissible={} simulated={} pins={} settle_disagreements={} {:.1}s",
            geo.label(), v.admissible, v.simulated, v.buckets.len(), v.settle_disagreements, v.elapsed.as_secs_f64()
        );
        boxes.push(json!({"box": geo.label(), "levers": levers, "admissible": v.admissible,
            "simulated": v.simulated, "pin_placements_with_answers": v.buckets.len(),
            "settle_disagreements": v.settle_disagreements, "v_seconds": v.elapsed.as_secs_f64()}));
        for netlist in netlists {
            let placer = graph_placer(&[("out", netlist.expr)])?;
            let mut candidates: Vec<(&Pins, HashSet<Vec<u8>>)> = v
                .buckets
                .iter()
                .map(|(pins, worlds)| {
                    (pins, worlds.iter().filter(|(f, _)| *f == netlist.function).map(|(_, w)| w.clone()).collect::<HashSet<_>>())
                })
                .filter(|(_, w)| !w.is_empty())
                .collect();
            candidates.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));
            let realizable = candidates.len();
            for &setting in &settings {
                let limit = if setting == Setting::Default { max_pins } else { setting_pins };
                let chosen = if limit == 0 { &candidates[..] } else { &candidates[..limit.min(candidates.len())] };
                if chosen.is_empty() {
                    continue;
                }
                let mut sum = Summary::default();
                let mut best_s: Option<(usize, Vec<u8>, String, Pins)> = None;
                let started = Instant::now();
                for (pins, vset) in chosen {
                    let base = config_for(dim, pins, &placer);
                    let pin_label = format!(
                        "{} out={}",
                        pins.switches.iter().map(|(i, a)| format!("{}@{:?}", geo.key(*i), a)).collect::<Vec<_>>().join(" "),
                        geo.key(pins.output)
                    );
                    let mut config = base.clone();
                    setting.apply(&mut config);
                    let s = s_census(&placer, &config, budget)?;
                    let verified: HashSet<Vec<u8>> =
                        s.pipeline.iter().filter(|(_, f)| **f == Fate::Verified).map(|(k, _)| k.clone()).collect();
                    let v_irr = irredundant(vset, pins);
                    let s_irr = irredundant(&verified, pins);
                    let (min_v, min_s) = (min_blocks(vset.iter()), min_blocks(verified.iter()));
                    sum.pins += 1;
                    sum.incomplete += usize::from(!s.complete);
                    sum.v += vset.len();
                    sum.s_cnf += s.cnf.len();
                    sum.s_lazy += s.pipeline.len();
                    sum.s += verified.len();
                    let lost: Vec<&Vec<u8>> = vset.difference(&verified).collect();
                    sum.v_minus_s += lost.len();
                    let unsound: Vec<&Vec<u8>> = verified.difference(vset).collect();
                    sum.s_minus_v += unsound.len();
                    sum.s_cnf_minus_v += s.cnf.difference(vset).count();
                    sum.v_irr += v_irr.len();
                    sum.s_irr += s_irr.len();
                    sum.v_irr_minus_s += v_irr.difference(&verified).count();
                    if verified.is_empty() {
                        sum.s_empty_v_not += 1;
                    }
                    let worse = match (min_v, min_s) {
                        (Some(a), Some(b)) if b > a => Some(b - a),
                        (Some(_), None) => Some(usize::MAX),
                        _ => None,
                    };
                    if let Some(d) = worse {
                        sum.min_worse += 1;
                        if d != usize::MAX {
                            sum.min_worse_max = sum.min_worse_max.max(d);
                        }
                    }
                    if let Some(m) = min_s {
                        if best_s.as_ref().is_none_or(|b| m < b.0) {
                            let mut smallest: Vec<&Vec<u8>> =
                                verified.iter().filter(|c| c.iter().filter(|&&b| b != 0).count() == m).collect();
                            smallest.sort();
                            best_s = Some((m, smallest[0].clone(), pin_label.clone(), (*pins).clone()));
                        }
                    }
                    sum.min_v = opt_min(sum.min_v, min_v);
                    sum.min_s = opt_min(sum.min_s, min_s);
                    for (k, fate) in &s.pipeline {
                        if let Fate::Rejected(m) = fate {
                            let m = m.split(" in case").next().unwrap_or(m).split(" after").next().unwrap_or(m);
                            let m = m.split(" carrying").next().unwrap_or(m);
                            bump(&mut sum.rejections, format!("{}{}", m, if vset.contains(k) { " [in V]" } else { "" }), 1);
                        }
                    }
                    let mut row = json!({
                        "box": geo.label(), "netlist": netlist.name, "pins": pin_label, "setting": format!("{setting:?}"),
                        "v": vset.len(), "s_cnf": s.cnf.len(), "s_lazy": s.pipeline.len(), "s": verified.len(),
                        "v_minus_s": lost.len(), "s_minus_v": unsound.len(),
                        "s_cnf_minus_v": s.cnf.difference(vset).count(),
                        "v_irredundant": v_irr.len(), "s_irredundant": s_irr.len(),
                        "v_irredundant_minus_s": v_irr.difference(&verified).count(),
                        "min_v": min_v, "min_s": min_s, "min_s_cnf": min_blocks(s.cnf.iter()),
                        "complete": s.complete, "variables": s.variables, "clauses": s.clauses,
                        "seconds": (s.encode_time + s.cnf_time + s.pipeline_time).as_secs_f64(),
                        "hist_v": histogram(vset.iter()), "hist_s": histogram(verified.iter()),
                    });
                    if setting == Setting::Default {
                        let full = (1u64 << (1 << levers)) - 1;
                        // Relaxations for everything within one block of the
                        // minimum, and a deterministic sample of the rest.
                        let mut ordered = lost.clone();
                        ordered.sort_by_key(|c| (c.iter().filter(|&&b| b != 0).count(), (*c).clone()));
                        let near = min_v.unwrap_or(0) + 1;
                        let rest: Vec<&&Vec<u8>> = ordered.iter().filter(|c| c.iter().filter(|&&b| b != 0).count() > near).collect();
                        let step = (rest.len() / sample.max(1)).max(1);
                        let picked: HashSet<&Vec<u8>> = rest.iter().step_by(step).map(|c| **c).collect();
                        let mut causes: BTreeMap<String, usize> = BTreeMap::new();
                        for (n, c) in ordered.iter().enumerate() {
                            let w = decode_world(c);
                            let nblocks = blocks(&w);
                            if s.cnf.contains(*c) {
                                let why = match s.pipeline.get(*c) {
                                    None => "post:lazy-or-gate-cycle".to_string(),
                                    Some(Fate::Rejected(m)) => format!("post:simulator({})", m.split(" in case").next().unwrap_or(m)),
                                    Some(Fate::Verified) => unreachable!(),
                                };
                                bump(&mut sum.post, why.clone(), 1);
                                bump(&mut causes, why, 1);
                                continue;
                            }
                            let feats = features(geo, &w, pins, &s.vocabulary, full);
                            let feat = if feats.is_empty() { "-".to_string() } else { feats.join(",") };
                            bump(&mut sum.features, feat.clone(), 1);
                            let in_sample = nblocks <= near
                                || picked.contains(*c);
                            let _ = n;
                            if !in_sample {
                                continue;
                            }
                            sum.sampled += 1;
                            let relax = relaxations(&placer, &base, &w)?;
                            bump(&mut sum.relax, relax.clone(), 1);
                            let label = format!("{feat} => {relax}");
                            bump(&mut sum.combined, label.clone(), 1);
                            bump(&mut causes, label.clone(), 1);
                            let key = format!("{} {} {label}", geo.label(), netlist.name);
                            if shown.insert(key) {
                                let _ = writeln!(
                                    examples,
                                    "### {} {} [{pin_label}] V\\S, {nblocks} blocks (min V {min_v:?}, min S {min_s:?}): {label}\n```text\n{}```\n",
                                    geo.label(), netlist.name, picture(geo, &w, pins)
                                );
                            }
                        }
                        // The smallest physical layouts of a pin placement
                        // whose Φ minimum is worse.
                        if worse.is_some() {
                            if let Some(c) = ordered.first() {
                                let _ = writeln!(
                                    examples,
                                    "### MIN-GAP {} {} [{pin_label}] min V {min_v:?}, min S {min_s:?}\n```text\n{}```\n",
                                    geo.label(), netlist.name, picture(geo, &decode_world(c), pins)
                                );
                            }
                        }
                        for c in &unsound {
                            let w = decode_world(c);
                            let switches: Vec<usize> = pins.switches.iter().map(|&(i, _)| i).collect();
                            let why = match observe(geo, &w, &switches) {
                                None => "verifier accepted, V observation failed".to_string(),
                                Some(o) => format!("output transition fn={:?} settle={:b}", o.transition[pins.output], o.settle[pins.output]),
                            };
                            bump(&mut sum.s_minus_v_causes, why.clone(), 1);
                            let _ = writeln!(examples, "### S\\V {} {} [{pin_label}]: {why}\n```text\n{}```\n", geo.label(), netlist.name, picture(geo, &w, pins));
                        }
                        // Irredundant physical layouts Φ loses, with the
                        // relaxation that brings each one back.
                        let mut irr_lost: Vec<&Vec<u8>> = v_irr.difference(&verified).collect();
                        irr_lost.sort();
                        for c in irr_lost {
                            let w = decode_world(c);
                            let feats = features(geo, &w, pins, &s.vocabulary, full);
                            let why = if s.cnf.contains(c) {
                                format!("post:{:?}", s.pipeline.get(c))
                            } else {
                                relaxations(&placer, &base, &w)?
                            };
                            let _ = writeln!(
                                examples,
                                "### IRR-LOSS {} {} [{pin_label}] {} blocks: {} => {why}\n```text\n{}```\n",
                                geo.label(), netlist.name, blocks(&w), feats.join(","), picture(geo, &w, pins)
                            );
                        }
                        row["v_minus_s_causes"] = json!(causes);
                        // Lean fixtures: layouts that could hold state (a
                        // repeater, or two torches).
                        for c in vset {
                            let w = decode_world(c);
                            let torches = w.iter().filter(|k| matches!(k, CellKind::Torch(_))).count();
                            let repeaters = w.iter().filter(|k| matches!(k, CellKind::Repeater(_))).count();
                            if repeaters >= 1 || torches >= 2 {
                                let id = format!("{}-{}", geo.label(), c.iter().map(|b| format!("{b:x}")).collect::<String>());
                                if !lean_worlds.contains_key(&id) {
                                    lean_candidates += 1;
                                    lean_worlds.insert(id, (geo, c.clone()));
                                }
                            }
                        }
                    }
                    // CNF models outside V, and physical layouts the
                    // worker loop drops after the CNF accepted them.
                    let mut odd: Vec<&Vec<u8>> = s.cnf.iter().filter(|c| !vset.contains(*c) || s.pipeline.get(*c) != Some(&Fate::Verified)).collect();
                    odd.sort();
                    for c in odd {
                        let fate = match s.pipeline.get(c) {
                            None => "lazy-or-gate-cycle".to_string(),
                            Some(Fate::Verified) => "verified".to_string(),
                            Some(Fate::Rejected(m)) => format!("simulator: {m}"),
                        };
                        let what = if vset.contains(c) { "POST-LOSS (in V)" } else { "CNF\\V" };
                        let key = format!("{what} {} {} {setting:?} {}", geo.label(), netlist.name, fate.split(" in case").next().unwrap_or(&fate));
                        if shown.insert(key) {
                            let _ = writeln!(
                                examples,
                                "### {what} {} {} {setting:?} [{pin_label}]: {fate}\n```text\n{}```\n",
                                geo.label(), netlist.name, picture(geo, &decode_world(c), pins)
                            );
                        }
                    }
                    rows.push(row);
                }
                sum.seconds = started.elapsed().as_secs_f64();
                eprintln!(
                    "SUMMARY {} {} {setting:?}: pins={}/{realizable} incomplete={} |V|={} |S_cnf|={} |S_lazy|={} |S|={} |V\\S|={} |S\\V|={} |S_cnf\\V|={} irr V={} S={} V\\S={} S-empty={} min-worse={} (max +{}) min V={:?} S={:?} sampled={} {:.1}s",
                    geo.label(), netlist.name, sum.pins, sum.incomplete, sum.v, sum.s_cnf, sum.s_lazy, sum.s, sum.v_minus_s,
                    sum.s_minus_v, sum.s_cnf_minus_v, sum.v_irr, sum.s_irr, sum.v_irr_minus_s, sum.s_empty_v_not,
                    sum.min_worse, sum.min_worse_max, sum.min_v, sum.min_s, sum.sampled, sum.seconds
                );
                if let Some((m, c, label, pins)) = &best_s {
                    let _ = writeln!(
                        examples,
                        "### S-MIN {} {} {setting:?} [{label}] {m} blocks (box min V {:?})\n```text\n{}```\n",
                        geo.label(), netlist.name, sum.min_v, picture(geo, &decode_world(c), pins)
                    );
                }
                if setting == Setting::Default {
                    eprintln!("  features: {:?}", sum.features);
                    eprintln!("  relax: {:?}", sum.relax);
                    eprintln!("  post: {:?}", sum.post);
                    eprintln!("  rejections: {:?}", sum.rejections);
                    if !sum.s_minus_v_causes.is_empty() {
                        eprintln!("  S\\V: {:?}", sum.s_minus_v_causes);
                    }
                }
                summaries.push(json!({
                    "box": geo.label(), "netlist": netlist.name, "setting": format!("{setting:?}"),
                    "pins": sum.pins, "realizable_pins": realizable, "incomplete": sum.incomplete,
                    "v": sum.v, "s_cnf": sum.s_cnf, "s_lazy": sum.s_lazy, "s": sum.s,
                    "v_minus_s": sum.v_minus_s, "s_minus_v": sum.s_minus_v, "s_cnf_minus_v": sum.s_cnf_minus_v,
                    "v_irredundant": sum.v_irr, "s_irredundant": sum.s_irr, "v_irredundant_minus_s": sum.v_irr_minus_s,
                    "pins_s_empty": sum.s_empty_v_not, "pins_min_worse": sum.min_worse, "min_worse_max": sum.min_worse_max,
                    "min_v": sum.min_v, "min_s": sum.min_s, "seconds": sum.seconds,
                    "features": sum.features, "relax": sum.relax, "combined": sum.combined, "post": sum.post,
                    "rejections": sum.rejections, "s_minus_v_causes": sum.s_minus_v_causes, "sampled": sum.sampled,
                }));
                let report = json!({"boxes": boxes, "summaries": summaries, "rows": rows,
                    "elapsed_s": run_started.elapsed().as_secs_f64()});
                std::fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
                std::fs::write(dir.join("examples.md"), &examples)?;
            }
        }
    }
    // Lean fixtures, deterministically thinned to the cap.
    let lean = dir.join("lean");
    std::fs::create_dir_all(&lean)?;
    let step = (lean_worlds.len() / lean_cap.max(1)).max(1);
    let mut lines = String::new();
    let mut written = 0;
    for (n, (id, (geo, c))) in lean_worlds.iter().enumerate() {
        if n % step != 0 {
            continue;
        }
        if let Some(line) = fixture_line(*geo, &decode_world(c), id) {
            lines.push_str(&line.to_string());
            lines.push('\n');
            written += 1;
        }
    }
    std::fs::write(lean.join("v-worlds.jsonl"), lines)?;
    eprintln!(
        "LEAN candidates={lean_candidates} written={written} (every {step}th) to {} total {:.1}s",
        lean.display(),
        run_started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Small regression: the enumeration of a tiny box is pinned, and the
/// smallest inverter of a 1x3x2 box is in both V and S.
#[test]
fn representation_loss_smoke() -> eyre::Result<()> {
    let dim = DimSize(1, 3, 2);
    let v = v_census(dim, 1, &[0b01]);
    let placer = graph_placer(&[("out", "~a")])?;
    let mut checked = 0;
    for (pins, worlds) in &v.buckets {
        let vset: HashSet<&Vec<u8>> = worlds.iter().map(|(_, w)| w).collect();
        let s = s_census(&placer, &config_for(dim, pins, &placer), Duration::from_secs(60))?;
        assert!(s.complete);
        for (k, fate) in &s.pipeline {
            if *fate == Fate::Verified {
                assert!(vset.contains(k), "S \\ V: {}", picture(v.geo, &decode_world(k), pins));
            }
        }
        checked += 1;
    }
    assert!(checked > 0);
    Ok(())
}

/// What `lazy_dust_merge` still loses among irredundant layouts
/// (`REPR_BOXES`, `REPR_NETLISTS`): for each, whether the merged-dust CNF
/// admits it with every cell fixed, and the worker loop's verdict.
#[test]
#[ignore]
fn representation_loss_merge_residual() -> eyre::Result<()> {
    let spec = std::env::var("REPR_BOXES").unwrap_or_else(|_| "1x4x3:2".into());
    let only = std::env::var("REPR_NETLISTS").unwrap_or_else(|_| "and,nand".into());
    for (dim, levers) in parse_boxes(&spec) {
        let netlists: Vec<&Netlist> =
            NETLISTS.iter().filter(|n| n.inputs == levers && only.split(',').any(|x| x == n.name)).collect();
        let v = v_census(dim, levers, &netlists.iter().map(|n| n.function).collect::<Vec<_>>());
        for netlist in netlists {
            let placer = graph_placer(&[("out", netlist.expr)])?;
            let mut buckets: Vec<_> = v.buckets.iter().collect();
            buckets.sort_by(|a, b| a.0.cmp(b.0));
            for (pins, worlds) in buckets {
                let vset: HashSet<Vec<u8>> =
                    worlds.iter().filter(|(f, _)| *f == netlist.function).map(|(_, w)| w.clone()).collect();
                if vset.is_empty() {
                    continue;
                }
                let mut config = config_for(dim, pins, &placer);
                Setting::LazyDustMerge.apply(&mut config);
                let s = s_census(&placer, &config, Duration::from_secs(120))?;
                let verified: HashSet<Vec<u8>> =
                    s.pipeline.iter().filter(|(_, f)| **f == Fate::Verified).map(|(k, _)| k.clone()).collect();
                let mut lost: Vec<Vec<u8>> = irredundant(&vset, pins).difference(&verified).cloned().collect();
                lost.sort();
                for c in lost {
                    let w = decode_world(&c);
                    let cnf = s.cnf.contains(&c);
                    let fate = s.pipeline.get(&c).cloned();
                    let full = (1u64 << (1 << levers)) - 1;
                    let feats = features(v.geo, &w, pins, &s.vocabulary, full);
                    let raw = fixed_sat(&placer, &config, &w, &|c| Setting::RawTruthBits.apply(c))?;
                    let unpowered = fixed_sat(&placer, &config, &w, &|c| Setting::UnpoweredWires.apply(c))?;
                    eprintln!(
                        "RESIDUAL {} {} {} blocks: in merged CNF={cnf} fate={fate:?} features={feats:?} +raw={raw} +unpowered={unpowered}\n{}",
                        v.geo.label(), netlist.name, blocks(&w), picture(v.geo, &w, pins)
                    );
                }
            }
        }
    }
    Ok(())
}

/// Differential check of `formal/RedstoneFormal/MergedDust.lean` against the
/// merged-dust mode (`lazy_dust_merge`), `docs/lean_merged_dust_mode.md`.
///
/// For every pin placement (`REPR_SETTING_PINS`, 0: all) of `REPR_BOXES` and
/// `REPR_NETLISTS`:
///
/// * `S \ V` must be empty (`g1_merged`); CNF models outside V are counted
///   with the stage that removed them (`merged_eager_not_physical` predicts the
///   lazy loop clauses);
/// * every layout of `V \ S` is classified by the hypotheses `physical_merged`
///   leaves to other rules: features read from simulation (dead wire, dead
///   torch, a constant-1 or out-of-vocabulary cell), and, for a sample, whether
///   the merged CNF with every cell fixed becomes satisfiable once unpowered
///   wires (`U`) and raw truth bits (`R`) are allowed. A layout with no feature
///   that the CNF rejects, or that the lazy stages drop, is reported as
///   `unexplained` (Lean predicts none among gate-acyclic layouts).
///
/// `REPR_MERGED_SAMPLE` (default 20) bounds the fixed-CNF checks per pin
/// placement beyond those within two blocks of `min_blocks(V)`.
#[test]
#[ignore]
fn representation_loss_merged_lean() -> eyre::Result<()> {
    let spec = std::env::var("REPR_BOXES").unwrap_or_else(|_| "1x4x2:2,2x2x2:2".into());
    let only = std::env::var("REPR_NETLISTS").ok();
    let setting_pins = env_usize("REPR_SETTING_PINS", 0);
    let sample = env_usize("REPR_MERGED_SAMPLE", 20);
    let budget = Duration::from_secs(env_usize("REPR_BUDGET_S", 300) as u64);
    let dir = out_dir();
    std::fs::create_dir_all(&dir)?;
    let started_all = Instant::now();
    let mut summaries = Vec::new();
    let mut examples = String::new();
    let mut shown: HashSet<String> = HashSet::new();
    for (dim, levers) in parse_boxes(&spec) {
        let netlists: Vec<&Netlist> = NETLISTS
            .iter()
            .filter(|n| n.inputs == levers && only.as_ref().is_none_or(|o| o.split(',').any(|x| x == n.name)))
            .collect();
        let v = v_census(dim, levers, &netlists.iter().map(|n| n.function).collect::<Vec<_>>());
        let geo = v.geo;
        let full = (1u64 << (1 << levers)) - 1;
        for netlist in netlists {
            let placer = graph_placer(&[("out", netlist.expr)])?;
            let mut candidates: Vec<(&Pins, HashSet<Vec<u8>>)> = v
                .buckets
                .iter()
                .map(|(pins, worlds)| {
                    (pins, worlds.iter().filter(|(f, _)| *f == netlist.function).map(|(_, w)| w.clone()).collect::<HashSet<_>>())
                })
                .filter(|(_, w)| !w.is_empty())
                .collect();
            candidates.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));
            let realizable = candidates.len();
            let chosen = if setting_pins == 0 { &candidates[..] } else { &candidates[..setting_pins.min(candidates.len())] };
            let started = Instant::now();
            let mut t: BTreeMap<String, usize> = BTreeMap::new();
            let mut classes: BTreeMap<String, usize> = BTreeMap::new();
            let mut cnf_out: BTreeMap<String, usize> = BTreeMap::new();
            let (mut min_v, mut min_s) = (None, None);
            for (pins, vset) in chosen {
                let mut config = config_for(dim, pins, &placer);
                Setting::LazyDustMerge.apply(&mut config);
                let s = s_census(&placer, &config, budget)?;
                let verified: HashSet<Vec<u8>> =
                    s.pipeline.iter().filter(|(_, f)| **f == Fate::Verified).map(|(k, _)| k.clone()).collect();
                let pin_label = format!(
                    "{} out={}",
                    pins.switches.iter().map(|(i, a)| format!("{}@{:?}", geo.key(*i), a)).collect::<Vec<_>>().join(" "),
                    geo.key(pins.output)
                );
                min_v = opt_min(min_v, min_blocks(vset.iter()));
                min_s = opt_min(min_s, min_blocks(verified.iter()));
                bump(&mut t, "pins", 1);
                bump(&mut t, "incomplete", usize::from(!s.complete));
                bump(&mut t, "v", vset.len());
                bump(&mut t, "s_cnf", s.cnf.len());
                bump(&mut t, "s", verified.len());
                bump(&mut t, "lazy_refined_models", s.lazy_refined);
                bump(&mut t, "gate_refined_models", s.gate_refined);
                let unsound = verified.difference(vset).count();
                bump(&mut t, "s_minus_v", unsound);
                for c in s.cnf.difference(vset) {
                    let fate = match s.pipeline.get(c) {
                        None => "lazy-or-gate-cycle".to_string(),
                        Some(Fate::Verified) => "VERIFIED (unsound)".to_string(),
                        Some(Fate::Rejected(m)) => format!("simulator: {}", m.split(" in case").next().unwrap_or(m)),
                    };
                    if fate.starts_with("simulator") || fate.starts_with("VERIFIED") {
                        let key = format!("CNF {} {} {fate}", geo.label(), netlist.name);
                        if shown.insert(key) {
                            let _ = writeln!(
                                examples,
                                "### CNF\\V {} {} [{pin_label}]: {fate}\n```text\n{}```\n",
                                geo.label(), netlist.name, picture(geo, &decode_world(c), pins)
                            );
                        }
                    }
                    bump(&mut cnf_out, fate, 1);
                }
                let mut lost: Vec<&Vec<u8>> = vset.difference(&verified).collect();
                lost.sort_by_key(|c| (c.iter().filter(|&&b| b != 0).count(), (*c).clone()));
                bump(&mut t, "v_minus_s", lost.len());
                let near = min_blocks(vset.iter()).unwrap_or(0) + 2;
                let far: Vec<&&Vec<u8>> = lost.iter().filter(|c| c.iter().filter(|&&b| b != 0).count() > near).collect();
                let step = (far.len() / sample.max(1)).max(1);
                let picked: HashSet<&Vec<u8>> = far.iter().step_by(step).map(|c| **c).collect();
                for c in lost {
                    let w = decode_world(c);
                    let nblocks = blocks(&w);
                    let feats = features(geo, &w, pins, &s.vocabulary, full);
                    let restricted = feats.iter().any(|f| matches!(*f, "dead-wire" | "dead-torch" | "always-on" | "outside-vocabulary"));
                    let class = if s.cnf.contains(c) {
                        let stage = match s.pipeline.get(c) {
                            None => "post:lazy-or-gate-cycle".to_string(),
                            Some(Fate::Rejected(m)) => format!("post:simulator({})", m.split(" in case").next().unwrap_or(m)),
                            Some(Fate::Verified) => unreachable!(),
                        };
                        format!("{stage} [{}]", if restricted { feats.join(",") } else { "no-feature".to_string() })
                    } else {
                        let checked = nblocks <= near || picked.contains(c);
                        let mut label = if restricted { feats.join(",") } else { "no-feature".to_string() };
                        if checked {
                            bump(&mut t, "fixed_checked", 1);
                            let ur = fixed_sat(&placer, &config, &w, &|cfg| {
                                Setting::UnpoweredWires.apply(cfg);
                                Setting::RawTruthBits.apply(cfg);
                            })?;
                            label = format!("{label} => {}", if ur { "U+R sat" } else { "U+R unsat" });
                        }
                        label
                    };
                    let unexplained = !restricted || (class.starts_with("post:") && !feats.contains(&"dead-wire"));
                    bump(&mut classes, class.clone(), 1);
                    if unexplained {
                        let key = format!("{} {} {class}", geo.label(), netlist.name);
                        if shown.insert(key) {
                            let _ = writeln!(
                                examples,
                                "### {} {} [{pin_label}] {nblocks} blocks: {class}\n```text\n{}```\n",
                                geo.label(), netlist.name, picture(geo, &w, pins)
                            );
                        }
                    }
                }
            }
            let seconds = started.elapsed().as_secs_f64();
            eprintln!(
                "MERGED {} {}: pins={}/{realizable} totals={t:?} min V={min_v:?} S={min_s:?} {seconds:.1}s\n  CNF\\V: {cnf_out:?}\n  V\\S: {classes:?}",
                geo.label(), netlist.name, t.get("pins").copied().unwrap_or(0)
            );
            summaries.push(json!({"box": geo.label(), "netlist": netlist.name, "realizable_pins": realizable,
                "totals": t, "cnf_minus_v": cnf_out, "v_minus_s": classes, "min_v": min_v, "min_s": min_s,
                "seconds": seconds}));
            std::fs::write(dir.join("merged.json"), serde_json::to_vec_pretty(&json!({"summaries": summaries,
                "elapsed_s": started_all.elapsed().as_secs_f64()}))?)?;
            std::fs::write(dir.join("merged-examples.md"), &examples)?;
        }
    }
    Ok(())
}

/// Gate cells (torches, repeaters, levers) in box order, as P5 frames list them.
fn gate_cells(w: &[CellKind]) -> Vec<usize> {
    (0..w.len())
        .filter(|&i| matches!(w[i], CellKind::Torch(_) | CellKind::Repeater(_) | CellKind::Switch(_)))
        .collect()
}

fn gate_frame(geo: Geo, gates: &[usize], world: &crate::world::World3D) -> u64 {
    let mut mask = 0;
    for (bit, &i) in gates.iter().enumerate() {
        let on = match world[geo.position(i)].kind {
            BlockKind::Torch { is_on } | BlockKind::Switch { is_on } | BlockKind::Repeater { is_on, .. } => is_on,
            _ => false,
        };
        if on {
            mask |= 1 << bit;
        }
    }
    mask
}

/// Lit gates and dust levels of a simulator state, for the reports.
fn state_text(geo: Geo, w: &[CellKind], sim: &Simulator) -> String {
    let mut parts = Vec::new();
    for (i, &k) in w.iter().enumerate() {
        match (k, sim.world()[geo.position(i)].kind) {
            (CellKind::Dust, BlockKind::Redstone { strength, .. }) => parts.push(format!("{}={strength}", geo.key(i))),
            (CellKind::Solid, b) if b.is_powered() => parts.push(format!("{}#on", geo.key(i))),
            (_, BlockKind::Torch { is_on } | BlockKind::Switch { is_on } | BlockKind::Repeater { is_on, .. }) => {
                parts.push(format!("{}:{}", geo.key(i), u8::from(is_on)))
            }
            _ => {}
        }
    }
    parts.join(" ")
}

/// The merged-mode CNF layouts the simulator rejected
/// (`docs/lean_merged_dust_mode.md`, observation 3): pictures, the verifier's
/// transition table at the output, the end states, and P5 tick fixtures
/// (`merged-rejects.jsonl`, read by `lake exe tick-check`) whose transition
/// runs start from the verifier's own start states (settle from all-off,
/// drive case `j`, idle).
#[test]
#[ignore]
fn representation_loss_merged_rejects() -> eyre::Result<()> {
    let spec = std::env::var("REPR_BOXES").unwrap_or_else(|_| "1x4x3:2".into());
    let only = std::env::var("REPR_NETLISTS").unwrap_or_else(|_| "or,nor".into());
    let budget = Duration::from_secs(env_usize("REPR_BUDGET_S", 300) as u64);
    let dir = out_dir();
    let mut report = String::new();
    let mut lines = Vec::new();
    let mut found = 0usize;
    for (dim, levers) in parse_boxes(&spec) {
        let netlists: Vec<&Netlist> =
            NETLISTS.iter().filter(|n| n.inputs == levers && only.split(',').any(|x| x == n.name)).collect();
        let v = v_census(dim, levers, &netlists.iter().map(|n| n.function).collect::<Vec<_>>());
        let geo = v.geo;
        for netlist in netlists {
            let placer = graph_placer(&[("out", netlist.expr)])?;
            let mut pins_list: Vec<(&Pins, HashSet<Vec<u8>>)> = v
                .buckets
                .iter()
                .map(|(p, ws)| (p, ws.iter().filter(|(f, _)| *f == netlist.function).map(|(_, w)| w.clone()).collect()))
                .filter(|(_, s): &(&Pins, HashSet<Vec<u8>>)| !s.is_empty())
                .collect();
            pins_list.sort_by(|a, b| a.0.cmp(b.0));
            for (pins, vset) in pins_list {
                let mut config = config_for(dim, pins, &placer);
                Setting::LazyDustMerge.apply(&mut config);
                let s = s_census(&placer, &config, budget)?;
                let mut rejected: Vec<(&Vec<u8>, &String)> = s
                    .pipeline
                    .iter()
                    .filter_map(|(c, f)| match f {
                        Fate::Rejected(m) if !vset.contains(c) => Some((c, m)),
                        _ => None,
                    })
                    .collect();
                rejected.sort();
                for (c, message) in rejected {
                    found += 1;
                    let w = decode_world(c);
                    let id = format!("{}-{}-{found:02}", geo.label(), netlist.name);
                    let switches: Vec<usize> = pins.switches.iter().map(|p| p.0).collect();
                    let _ = writeln!(report, "## {id} ({} blocks)\n\nverifier: `{message}`\n\n```text\n{}```\n", blocks(&w), picture(geo, &w, pins));
                    let (_, sims, settle) = settle_functions(geo, &w, &switches).expect("CNF layouts settle");
                    let cases = sims.len();
                    let _ = writeln!(report, "settle path at output: {:04b} (bit k = case k)\n", settle[pins.output]);
                    let gates = gate_cells(&w);
                    let mut runs = Vec::new();
                    // fresh runs (P5 `fresh`): all torches lit, levers at k
                    for k in 0..cases {
                        let mut w3 = verify::build_world(DimSize(geo.x, geo.y, geo.z), &w);
                        for (bit, &i) in switches.iter().enumerate() {
                            if let BlockKind::Switch { is_on } = &mut w3[geo.position(i)].kind {
                                *is_on = k & (1 << bit) != 0;
                            }
                        }
                        let world = World::from(&w3);
                        let (status, frames) = match Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 1) {
                            Ok(sim) => ("ok", sim.snapshots().iter().map(|s| gate_frame(geo, &gates, &s.world)).collect::<Vec<_>>()),
                            Err(e) => (if e.message().contains("exceeded max") { "limit" } else { "error" },
                                e.snapshots().iter().map(|s| gate_frame(geo, &gates, &s.world)).collect()),
                        };
                        runs.push(json!({"to": k, "status": status, "frames": frames, "burned_out": Vec::<String>::new()}));
                    }
                    let _ = writeln!(report, "| from \\ to | {} |\n|---|{}", (0..cases).map(|k| k.to_string()).collect::<Vec<_>>().join(" | "), "---|".repeat(cases));
                    let mut ends = String::new();
                    for (from, start) in sims.iter().enumerate() {
                        let mut idle = start.clone();
                        idle.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
                        let start_frame = gate_frame(geo, &gates, idle.world());
                        let mut row = Vec::new();
                        for to in 0..cases {
                            let mut sim = idle.clone();
                            sim.set_trace_limit(1);
                            let result = sim.drive_inputs_with_limits(inputs_of(geo, &switches, to), MAX_CYCLES, MAX_EVENTS);
                            let burned: Vec<String> = (0..w.len())
                                .filter(|&i| matches!(w[i], CellKind::Torch(_)) && sim.is_torch_burned_out(geo.position(i)))
                                .map(|i| geo.key(i))
                                .collect();
                            let out = sim.world()[geo.position(pins.output)].kind.is_powered();
                            let want = netlist.function & (1 << to) != 0;
                            let status = match &result {
                                Ok(()) => "ok",
                                Err(e) if e.to_string().contains("exceeded max") => "limit",
                                Err(_) => "error",
                            };
                            let same_as_settle = state_text(geo, &w, &sim) == state_text(geo, &w, &sims[to]);
                            row.push(format!(
                                "{}{}{}{}",
                                u8::from(out),
                                if out == want { "" } else { " WRONG" },
                                if status == "ok" { String::new() } else { format!(" {status}") },
                                if burned.is_empty() { String::new() } else { format!(" burnout {burned:?}") }
                            ));
                            if !same_as_settle || out != want {
                                let _ = writeln!(ends, "- {from}->{to}: end `{}`\n  settle({to}) `{}`", state_text(geo, &w, &sim), state_text(geo, &w, &sims[to]));
                            }
                            if out != want {
                                let mut traced = idle.clone();
                                traced.set_trace_limit(100_000);
                                let _ = traced.drive_inputs_with_limits(inputs_of(geo, &switches, to), MAX_CYCLES, MAX_EVENTS);
                                let _ = writeln!(ends, "  events of {from}->{to} (cycle, event, target <- direction, block before):\n```text");
                                for e in traced.trace() {
                                    let _ = writeln!(ends, "  c{} {} {:?} <-{} [{}]", e.cycle, e.event_type, e.target_position, e.direction, e.block_before);
                                }
                                let _ = writeln!(ends, "```");
                            }
                            if from != to {
                                let frames: Vec<u64> = sim.snapshots().iter().map(|s| gate_frame(geo, &gates, &s.world)).collect();
                                runs.push(json!({"from": from, "start": start_frame, "to": to, "status": status,
                                    "frames": frames, "burned_out": burned}));
                            }
                        }
                        let _ = writeln!(report, "| {from} | {} |", row.join(" | "));
                    }
                    let _ = writeln!(report, "\nstates that differ from the settle path:\n{ends}");
                    let line = fixture_line(geo, &w, &id).expect("settles");
                    lines.push(json!({
                        "id": id,
                        "dim": [geo.x, geo.y, geo.z],
                        "blocks": line["blocks"],
                        "gates": gates.iter().map(|&i| geo.key(i)).collect::<Vec<_>>(),
                        "switches": line["switches"],
                        "repeater_delay": 1,
                        "runs": runs,
                    }));
                    eprintln!("REJECT {id}: {message}");
                }
            }
        }
    }
    eprintln!("REJECTED {found}");
    std::fs::write(dir.join("merged-rejects.md"), &report)?;
    let mut text = String::new();
    for l in &lines {
        text.push_str(&serde_json::to_string(l)?);
        text.push('\n');
    }
    std::fs::write(dir.join("merged-rejects.jsonl"), text)?;
    Ok(())
}

/// Dominance track T3 (`docs/exact_dominance.md`): on the physical answers V
/// with free pins (levers on the default sites, any output cell), the fewest
/// blocks with each dominance family must equal the fewest blocks without,
/// and the maps behind the families (remove an isolated solid, shift toward
/// the low faces, mirror the box) should keep V closed. Mirror closure is the
/// physical assumption behind the existing mirror rule; Lean proves the S0
/// x-mirror (`Mirror.settled_mirror_iff`), not the simulator's transition check.
/// `REPR_BOXES="1x3x2:1,..."`; serial; take the shared CPU lock.
#[test]
#[ignore]
fn dominance_v_census() {
    let spec = std::env::var("REPR_BOXES")
        .unwrap_or_else(|_| "1x3x2:1,1x4x2:1,2x2x2:1,1x4x2:2,2x2x2:2".into());
    let dir_of = |c: u8| -> Option<(u8, u8)> {
        match c {
            3..=7 => Some((3, c - 3)),
            8..=12 => Some((8, c - 8)),
            13..=17 => Some((13, c - 13)),
            _ => None,
        }
    };
    for (dim, levers) in parse_boxes(&spec) {
        let geo = Geo::of(dim);
        let n = geo.cells();
        let targets: Vec<(&str, u64)> =
            NETLISTS.iter().filter(|t| t.inputs == levers).map(|t| (t.name, t.function)).collect();
        let functions: Vec<u64> = targets.iter().map(|t| t.1).collect();
        let v = v_census(dim, levers, &functions);
        let boundary = |i: usize| {
            let p = geo.pos(i);
            p[0] == 0 || p[1] == 0 || p[0] as usize + 1 == geo.x || p[1] as usize + 1 == geo.y
        };
        for (name, f) in targets {
            // Free pins: every lever on a default site, any output cell.
            let set: HashSet<Vec<u8>> = v
                .buckets
                .iter()
                .filter(|(pins, _)| pins.switches.iter().all(|&(i, _)| boundary(i)))
                .flat_map(|(_, b)| b.iter().filter(|(g, _)| *g == f).map(|(_, w)| w.clone()))
                .collect();
            let cost = |w: &Vec<u8>| w.iter().filter(|&&c| c != 0).count();
            let component = |c: u8| c >= 2;
            let neighbours = |i: usize| {
                [Direction::East, Direction::West, Direction::North, Direction::South, Direction::Top, Direction::Bottom]
                    .into_iter()
                    .filter_map(move |d| geo.step(i, d))
            };
            let isolated = |w: &Vec<u8>| {
                (0..n).filter(|&i| w[i] == 1 && neighbours(i).all(|j| !component(w[j]))).collect::<Vec<_>>()
            };
            // Solids nothing reads (dominance D1′): no dust next to them, nothing
            // hanging on them or taking its input from them, no repeater on top.
            let unread = |w: &Vec<u8>| {
                let dir = |d: u8| match d {
                    0 => Direction::Bottom,
                    1 => Direction::East,
                    2 => Direction::West,
                    3 => Direction::North,
                    _ => Direction::South,
                };
                (0..n)
                    .filter(|&i| w[i] == 1)
                    .filter(|&i| {
                        let reads = neighbours(i).any(|j| {
                            w[j] == 2 || dir_of(w[j]).is_some_and(|(_, d)| geo.step(j, dir(d)) == Some(i))
                        });
                        let supports = geo.step(i, Direction::Top).is_some_and(|u| (8..=12).contains(&w[u]));
                        !reads && !supports
                    })
                    .collect::<Vec<_>>()
            };
            let axis_repeater = |w: &Vec<u8>, i: usize, axis: usize| {
                dir_of(w[i]).is_some_and(|(base, d)| base == 8 && if axis == 0 { d == 1 || d == 2 } else { d == 3 || d == 4 })
            };
            // The shift D2 justifies, if the layout violates its anchor.
            let shift = |w: &Vec<u8>| -> Option<[i64; 3]> {
                let touches = |f: &dyn Fn([i64; 3]) -> bool| (0..n).any(|i| w[i] != 0 && f(geo.pos(i)));
                let edge = |axis: usize, extent: usize| {
                    (0..n).any(|i| {
                        let at = geo.pos(i)[axis] as usize;
                        (at == 1 || at + 2 == extent) && axis_repeater(w, i, axis)
                    })
                };
                if geo.z > 1 && !touches(&|p| p[2] == 0) {
                    Some([0, 0, 1])
                } else if geo.x > 2 && !touches(&|p| p[0] == 0 || p[0] as usize + 1 == geo.x) && !edge(0, geo.x) {
                    Some([1, 0, 0])
                } else if geo.y > 2 && !touches(&|p| p[1] == 0 || p[1] as usize + 1 == geo.y) && !edge(1, geo.y) {
                    Some([0, 1, 0])
                } else {
                    None
                }
            };
            let shifted = |w: &Vec<u8>, s: [i64; 3]| {
                let mut out = vec![0u8; n];
                for i in 0..n {
                    if w[i] != 0 {
                        let p = geo.pos(i);
                        out[geo.index([p[0] - s[0], p[1] - s[1], p[2] - s[2]]).unwrap()] = w[i];
                    }
                }
                out
            };
            let mirrored = |w: &Vec<u8>, fx: bool, fy: bool| {
                let mut out = vec![0u8; n];
                for i in 0..n {
                    let p = geo.pos(i);
                    let q = [if fx { geo.x as i64 - 1 - p[0] } else { p[0] }, if fy { geo.y as i64 - 1 - p[1] } else { p[1] }, p[2]];
                    let c = match dir_of(w[i]) {
                        Some((base, d)) => {
                            let d = match d {
                                1 | 2 if fx => 3 - d,
                                3 | 4 if fy => 7 - d,
                                d => d,
                            };
                            base + d
                        }
                        None => w[i],
                    };
                    out[geo.index(q).unwrap()] = c;
                }
                out
            };
            let mirrors: Vec<(bool, bool)> = [(true, false), (false, true), (true, true)]
                .into_iter()
                .filter(|&(fx, fy)| (!fx || geo.x > 1) && (!fy || geo.y > 1))
                .collect();
            // Mirror rule key: torch cells in the placer's order (height, y, x).
            let torch_key = |w: &Vec<u8>| (0..n).map(|i| (3..=7).contains(&w[i])).collect::<Vec<bool>>();
            let lex_leader = |w: &Vec<u8>| mirrors.iter().all(|&(fx, fy)| torch_key(w) <= torch_key(&mirrored(w, fx, fy)));
            let d1 = |w: &Vec<u8>| isolated(w).is_empty();
            let d1b = |w: &Vec<u8>| unread(w).is_empty();
            let d2 = |w: &Vec<u8>| shift(w).is_none();
            let min_of = |pred: &dyn Fn(&Vec<u8>) -> bool| set.iter().filter(|w| pred(w)).map(cost).min();
            let (mut d1_out, mut d1b_out, mut d2_out, mut mirror_out) = (0, 0, 0, 0);
            for w in &set {
                let iso = isolated(w);
                if !iso.is_empty() {
                    let mut y = w.clone();
                    for i in iso {
                        y[i] = 0;
                    }
                    d1_out += usize::from(!set.contains(&y));
                }
                let un = unread(w);
                if !un.is_empty() {
                    let mut y = w.clone();
                    for i in un {
                        y[i] = 0;
                    }
                    d1b_out += usize::from(!set.contains(&y));
                }
                if let Some(s) = shift(w) {
                    d2_out += usize::from(!set.contains(&shifted(w, s)));
                }
                for &(fx, fy) in &mirrors {
                    let m = mirrored(w, fx, fy);
                    if !set.contains(&m) {
                        mirror_out += 1;
                        if std::env::var("DOM_V_DEBUG").is_ok() && mirror_out <= 3 {
                            let wk = decode_world(w);
                            let mk = decode_world(&m);
                            let sw: Vec<usize> = (0..n).filter(|&i| matches!(mk[i], CellKind::Switch(_))).collect();
                            let ow: Vec<usize> = (0..n).filter(|&i| matches!(wk[i], CellKind::Switch(_))).collect();
                            println!("  mirror ({fx},{fy}) leaves V:\n{}\n  ->\n{}  admissible {} obs_w {:?} obs_m {:?}",
                                (0..n).map(|i| format!("{}:{:?}", geo.key(i), wk[i])).collect::<Vec<_>>().join(" "),
                                (0..n).map(|i| format!("{}:{:?}", geo.key(i), mk[i])).collect::<Vec<_>>().join(" "),
                                admissible(geo, &mk),
                                observe(geo, &wk, &ow).map(|o| (o.settle, o.transition)),
                                observe(geo, &mk, &sw).map(|o| (o.settle, o.transition)));
                        }
                    }
                }
            }
            println!(
                "DOM_V {} levers={levers} {name}: |V_free|={} min={:?} min_D1={:?} min_D1b={:?} min_D2={:?} min_mirror={:?} \
                 min_all={:?} | images outside V: isolated {d1_out}, unread {d1b_out}, shift {d2_out}, mirror {mirror_out}",
                geo.label(),
                set.len(),
                min_of(&|_| true),
                min_of(&d1),
                min_of(&d1b),
                min_of(&d2),
                min_of(&lex_leader),
                min_of(&|w| d1b(w) && d2(w) && lex_leader(w)),
            );
        }
    }
}
