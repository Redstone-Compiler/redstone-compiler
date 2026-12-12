//! Block census of real-circuit layouts and honest global lower bounds
//! (`docs/real_circuit_census.md`).
//!
//! For every stored, verified layout of a real circuit (full adders, 2/4/8-bit
//! adders, every BCD to 7-segment decoder variant) this module
//!
//! * simulates every input case (Gray-code walk on the Rust simulator, outputs
//!   checked against an independent truth table) and records, for every
//!   non-air cell, the set of cases in which it is powered (its *function*);
//! * classifies every block by role from those functions and the geometry:
//!   levers, lever mounts, output cells, torches (NOR / NOT / duplicate copy /
//!   constant), repeaters (by a counterfactual: the repeater replaced by dust),
//!   dust (carries an OR of two or more primary signals / carries one primary
//!   signal / dead), solids (torch support / signal carrier / support only /
//!   unused);
//! * computes a global lower bound on the `Spec` block optimum from bounds that
//!   hold for the whole function: levers, the Markov torch bound
//!   (`Domain/TorchBound.lean`), and the static block bound
//!   (`Domain/BlockBound.lean` + `Domain/SupportBound.lean`, Rust
//!   `block_bound.rs`) on output subsets, plus an argued restriction bound for
//!   more than six inputs.
//!
//! Role assignment is heuristic where it says so (`docs/real_circuit_census.md`
//! section 2). No SAT solver is used.
//!
//! Run (release only; heavy, take the CPU lock):
//! `CENSUS=1 cargo test --release --lib block_census::census_real_circuits -- --ignored --nocapture`
//! Options: `CENSUS_ONLY=substr,substr`, `CENSUS_STATES=200000` (block-bound
//! state cap), `CENSUS_CF_CASES=64` (cases per repeater counterfactual when the
//! input count is above 6), `CENSUS_CANON_STATES=2000000` (closure-canonical
//! N search cap), `CENSUS_OUT=path.json`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use eyre::{bail, eyre};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::block_bound::{block_bound, BlockBound};
use crate::graph::logic::LogicGraph;
use crate::nbt::NBTRoot;
use crate::physical_cell::PhysicalCellDocument;
use crate::world::block::{Block, BlockKind, Direction};
use crate::world::position::Position;
use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use crate::world::{World, World3D};

/// Output bits of one input case (bit `j` = output `j`).
type Truth = Arc<dyn Fn(usize) -> u64 + Send + Sync>;

/// Segment masks (`seg_i` is bit `i`), digits 10..15 blank.
const SEG: [u64; 16] = [
    0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f, 0, 0, 0, 0, 0, 0,
];

#[derive(Clone)]
struct Circuit {
    name: String,
    family: &'static str,
    source: String,
    world: World3D,
    /// Input `i` is bit `i` of a case; every contact is driven.
    inputs: Vec<(String, Vec<Position>)>,
    /// Observed function outputs (probes excluded).
    outputs: Vec<(String, Position)>,
    truth: Truth,
    note: Option<String>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_world(path: &Path) -> eyre::Result<World3D> {
    let world = NBTRoot::from_nbt_bytes(&std::fs::read(path)?)?.to_world();
    Ok(World3D::from(&world))
}

fn rel(path: &Path) -> String {
    path.strip_prefix(root()).unwrap_or(path).to_string_lossy().into_owned()
}

/// A combinational `.rcell` with expectations; the stored NBT is the world.
fn rcell_circuit(stem: &str, family: &'static str) -> eyre::Result<Circuit> {
    let rcell = root().join("test").join(format!("{stem}.rcell"));
    let document: PhysicalCellDocument = std::fs::read_to_string(&rcell)?.parse()?;
    let build = document.build()?;
    let nbt = root().join("test").join(format!("{stem}.nbt"));
    let world = if nbt.exists() { read_world(&nbt)? } else { build.world.clone() };
    let graph = LogicGraph::from_assignments(
        document
            .expectations
            .iter()
            .map(|e| (e.output.clone(), e.expression.clone())),
    )?;
    let truth = graph.truth_table()?;
    let inputs = truth
        .input_names
        .iter()
        .map(|name| {
            let contacts = build.input_contacts.get(name).cloned().unwrap_or_default();
            (name.clone(), contacts)
        })
        .collect::<Vec<_>>();
    let outputs = document
        .outputs
        .iter()
        .map(|o| {
            let p = build.outputs[&o.name];
            (o.name.clone(), p)
        })
        .collect::<Vec<_>>();
    let tables = outputs
        .iter()
        .map(|(name, _)| truth.output_tables[name].clone())
        .collect::<Vec<_>>();
    let truth: Truth = Arc::new(move |case| {
        tables
            .iter()
            .enumerate()
            .fold(0u64, |m, (j, t)| m | u64::from(t[case]) << j)
    });
    Ok(Circuit {
        name: stem.to_owned(),
        family,
        source: rel(if nbt.exists() { &nbt } else { &rcell }),
        world,
        inputs,
        outputs,
        truth,
        note: None,
    })
}

#[derive(serde::Deserialize)]
struct Pin {
    name: String,
    position: [usize; 3],
}

#[derive(serde::Deserialize)]
struct Pins {
    #[serde(default)]
    inputs: Vec<Pin>,
    outputs: Vec<Pin>,
}

fn pos(p: &[usize; 3]) -> Position {
    Position(p[0], p[1], p[2])
}

fn switches(world: &World3D) -> Vec<Position> {
    world
        .iter_block()
        .into_iter()
        .filter(|(_, b)| b.kind.is_switch())
        .map(|(p, _)| p)
        .collect()
}

fn suffix_index(name: &str, prefix: &str) -> Option<usize> {
    name.strip_prefix(prefix)?.strip_prefix('_')?.parse().ok()
}

/// A BCD decoder from `test/alu_display/nbt/`. Unnamed levers are matched to
/// digit bits by trying every permutation against the segment table.
fn decoder_circuit(file: &str) -> eyre::Result<Circuit> {
    let nbt = root().join("test/alu_display/nbt").join(file);
    let world = read_world(&nbt)?;
    let pins: Pins = serde_json::from_slice(&std::fs::read(nbt.with_extension("outputs.json"))?)?;
    let mut outputs = pins
        .outputs
        .iter()
        .map(|p| (suffix_index(&p.name, "seg").unwrap(), (p.name.clone(), pos(&p.position))))
        .collect::<Vec<_>>();
    outputs.sort_by_key(|(i, _)| *i);
    let outputs = outputs.into_iter().map(|(_, o)| o).collect::<Vec<_>>();
    let truth: Truth = Arc::new(|case| SEG[case]);
    let mut circuit = Circuit {
        name: file.trim_end_matches(".nbt").to_owned(),
        family: "bcd_decoder",
        source: rel(&nbt),
        world,
        inputs: Vec::new(),
        outputs,
        truth,
        note: None,
    };
    if pins.inputs.len() == 4 {
        let mut inputs = pins
            .inputs
            .iter()
            .map(|p| (suffix_index(&p.name, "digit").unwrap(), (p.name.clone(), vec![pos(&p.position)])))
            .collect::<Vec<_>>();
        inputs.sort_by_key(|(i, _)| *i);
        circuit.inputs = inputs.into_iter().map(|(_, i)| i).collect();
        return Ok(circuit);
    }
    let levers = switches(&circuit.world);
    if levers.len() != 4 {
        bail!("{file}: interface lists no inputs and the world has {} levers", levers.len());
    }
    let cases = (0..16).collect::<Vec<_>>();
    for perm in permutations(4) {
        let mut trial = circuit.clone();
        trial.inputs = perm
            .iter()
            .enumerate()
            .map(|(bit, &k)| (format!("digit_{bit}"), vec![levers[k]]))
            .collect();
        if let Ok(walk) = walk_outputs(&trial, &trial.world, &cases) {
            if walk.iter().zip(&cases).all(|(&got, &c)| got == (trial.truth)(c)) {
                trial.note = Some("levers matched to digit bits by trying every permutation".into());
                return Ok(trial);
            }
        }
    }
    bail!("{file}: no lever permutation implements the decoder")
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for p in permutations(n - 1) {
        for i in 0..=p.len() {
            let mut q = p.clone();
            q.insert(i, n - 1);
            out.push(q);
        }
    }
    out
}

/// An unsigned adder `{0,a} + {0,b}` from `test/alu_display/nbt/`. Each lever's
/// bit is found from the sum with only that lever on; `a`/`b` within a bit are
/// interchangeable (addition commutes), so the lower-position lever is `a`.
fn alu_adder_circuit(file: &str, width: usize) -> eyre::Result<Circuit> {
    let nbt = root().join("test/alu_display/nbt").join(file);
    let world = read_world(&nbt)?;
    let pins: Pins = serde_json::from_slice(&std::fs::read(nbt.with_extension("outputs.json"))?)?;
    let mut outputs = pins
        .outputs
        .iter()
        .map(|p| (suffix_index(&p.name, "sum").unwrap(), (p.name.clone(), pos(&p.position))))
        .collect::<Vec<_>>();
    outputs.sort_by_key(|(i, _)| *i);
    let outputs = outputs.into_iter().map(|(_, o)| o).collect::<Vec<_>>();
    let levers = switches(&world);
    if levers.len() != 2 * width {
        bail!("{file}: expected {} levers, found {}", 2 * width, levers.len());
    }
    // Probe: every lever alone.
    let probe = Circuit {
        name: String::new(),
        family: "",
        source: String::new(),
        world: world.clone(),
        inputs: levers.iter().enumerate().map(|(i, &p)| (format!("l{i}"), vec![p])).collect(),
        outputs: outputs.clone(),
        truth: Arc::new(|_| 0),
        note: None,
    };
    let cases = (0..levers.len()).map(|i| 1usize << i).collect::<Vec<_>>();
    let seen = walk_outputs(&probe, &world, &cases)?;
    let mut by_bit: BTreeMap<usize, Vec<Position>> = BTreeMap::new();
    for (i, &sum) in seen.iter().enumerate() {
        if sum.count_ones() != 1 || sum.trailing_zeros() as usize >= width {
            bail!("{file}: lever {i} alone gives sum {sum:#b}");
        }
        by_bit.entry(sum.trailing_zeros() as usize).or_default().push(levers[i]);
    }
    let mut a = Vec::new();
    let mut b = Vec::new();
    for bit in 0..width {
        let mut ls = by_bit.get(&bit).cloned().unwrap_or_default();
        if ls.len() != 2 {
            bail!("{file}: bit {bit} has {} levers", ls.len());
        }
        ls.sort();
        a.push((format!("a_{bit}"), vec![ls[0]]));
        b.push((format!("b_{bit}"), vec![ls[1]]));
    }
    let mask = (1usize << width) - 1;
    let truth: Truth = Arc::new(move |case| ((case & mask) + (case >> width & mask)) as u64);
    Ok(Circuit {
        name: file.trim_end_matches(".nbt").to_owned(),
        family: if width == 2 { "adder2" } else { "adder8" },
        source: rel(&nbt),
        world,
        inputs: a.into_iter().chain(b).collect(),
        outputs,
        truth,
        note: Some("levers matched to operand bits from single-lever sums".into()),
    })
}

fn all_circuits() -> Vec<(&'static str, eyre::Result<Circuit>)> {
    let rcells: [(&str, &'static str); 13] = [
        ("full-adder-exact-optimized-2x8x8", "full_adder"),
        ("full-adder-exact-2x13x7", "full_adder"),
        ("full-adder-right-inputs-compacted-2x10x10", "full_adder"),
        ("full-adder-2x13x9", "full_adder"),
        ("full-adder-right-inputs-2x14x10", "full_adder"),
        ("full-adder-2x17x10", "full_adder"),
        ("full-adder-baseline", "full_adder"),
        ("full-adder-2x20x20", "full_adder"),
        ("adder-carry-tile-2x16x10", "full_adder_tile"),
        ("adder2-exact-2x14x10", "adder2"),
        ("adder2-synth-exact-2x16x8", "adder2"),
        ("adder-carry-chain4-13x16x10", "adder4_chain"),
        ("mux4-synth-exact-2x16x10", "mux4"),
    ];
    let mut out: Vec<(&'static str, eyre::Result<Circuit>)> = Vec::new();
    for (stem, family) in rcells {
        out.push((stem, rcell_circuit(stem, family)));
    }
    out.push(("alu-display-adder2-verified-73x10x9", alu_adder_circuit("alu-display-adder2-verified-73x10x9.nbt", 2)));
    out.push(("alu-display-adder8-verified", alu_adder_circuit("alu-display-adder8-verified.nbt", 8)));
    for file in [
        "alu-display-decoder-native-exact.nbt",
        "alu-display-decoder-matrix.nbt",
        "alu-display-decoder-whole-exact.nbt",
        "alu-display-decoder-whole-voxel-sat.nbt",
        "alu-display-decoder-coordinates-4537.nbt",
        "alu-display-decoder-coordinates-24x24-seed4.nbt",
        "alu-display-decoder-exact-verified.nbt",
        "alu-display-decoder-layered-verified.nbt",
        "alu-display-decoder-digit-verified.nbt",
    ] {
        let stem: &'static str = Box::leak(file.trim_end_matches(".nbt").to_owned().into_boxed_str());
        out.push((stem, decoder_circuit(file)));
    }
    out
}

// ---------------------------------------------------------------------------
// Simulation

fn new_sim(world: &World3D) -> eyre::Result<Simulator> {
    let w = World::from(world);
    let mut sim = Simulator::from_settled_with_limits_and_trace(&w, 4096, 4_000_000, 0)
        .map_err(|e| eyre!("{}", e.message()))?;
    sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
    Ok(sim)
}

fn drive(sim: &mut Simulator, inputs: &[(String, Vec<Position>)], prev: Option<usize>, case: usize) -> eyre::Result<()> {
    let states = inputs
        .iter()
        .enumerate()
        .filter(|(i, _)| prev.map_or(true, |p| (p ^ case) >> i & 1 == 1))
        .flat_map(|(i, (_, ps))| ps.iter().map(move |&p| (p, case >> i & 1 == 1)))
        .collect::<Vec<_>>();
    sim.drive_inputs_with_limits(states, 4096, 4_000_000)?;
    sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
    Ok(())
}

fn read_outputs(sim: &Simulator, outputs: &[(String, Position)]) -> u64 {
    outputs
        .iter()
        .enumerate()
        .fold(0u64, |m, (j, (_, p))| m | u64::from(sim.world()[*p].kind.is_powered()) << j)
}

/// Observed outputs along a walk over `cases` on `world`.
fn walk_outputs(c: &Circuit, world: &World3D, cases: &[usize]) -> eyre::Result<Vec<u64>> {
    let mut sim = new_sim(world)?;
    let mut prev = None;
    let mut out = Vec::with_capacity(cases.len());
    for &case in cases {
        drive(&mut sim, &c.inputs, prev, case)?;
        out.push(read_outputs(&sim, &c.outputs));
        prev = Some(case);
    }
    Ok(out)
}

/// Per-cell functions over a case walk.
struct Functions {
    cells: Vec<Position>,
    index: HashMap<Position, usize>,
    /// `on[cell]`: bit `k` = powered in the `k`-th case of `cases`.
    on: Vec<Vec<u64>>,
    /// Smallest positive dust strength seen (dust only; 0 = never on).
    min_strength: Vec<u8>,
    cases: Vec<usize>,
    mismatches: usize,
    burned: usize,
}

fn gray_cases(n: usize) -> Vec<usize> {
    (0..1usize << n).map(|k| k ^ (k >> 1)).collect()
}

fn simulate(c: &Circuit, cases: Vec<usize>) -> eyre::Result<Functions> {
    let cells = c.world.iter_block().into_iter().map(|(p, _)| p).collect::<Vec<_>>();
    let index = cells.iter().enumerate().map(|(i, &p)| (p, i)).collect::<HashMap<_, _>>();
    let words = cases.len().div_ceil(64);
    let mut on = vec![vec![0u64; words]; cells.len()];
    let mut min_strength = vec![0u8; cells.len()];
    let mut sim = new_sim(&c.world)?;
    let mut prev = None;
    let mut mismatches = 0;
    for (k, &case) in cases.iter().enumerate() {
        drive(&mut sim, &c.inputs, prev, case)?;
        if read_outputs(&sim, &c.outputs) != (c.truth)(case) {
            mismatches += 1;
        }
        let w = sim.world();
        for (i, &p) in cells.iter().enumerate() {
            let kind = w[p].kind;
            if kind.is_powered() {
                on[i][k / 64] |= 1 << (k % 64);
            }
            if let BlockKind::Redstone { strength, .. } = kind {
                if strength > 0 && (min_strength[i] == 0 || (strength as u8) < min_strength[i]) {
                    min_strength[i] = strength as u8;
                }
            }
        }
        prev = Some(case);
    }
    let burned = cells.iter().filter(|&&p| sim.is_torch_burned_out(p)).count();
    Ok(Functions { cells, index, on, min_strength, cases, mismatches, burned })
}

// ---------------------------------------------------------------------------
// Roles

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
enum Role {
    Lever,
    InputPin,
    LeverMount,
    Output,
    TorchNor,
    TorchNot,
    TorchCopy,
    TorchConst,
    RepRefresh,
    RepDiode,
    RepUnstable,
    RepRedundant,
    DustOr,
    DustOrCarry,
    DustWire,
    DustDead,
    DustConst,
    SolidGate,
    SolidCarrier,
    SolidSupport,
    SolidUnused,
    Other,
}

impl Role {
    fn key(self) -> &'static str {
        match self {
            Role::Lever => "lever",
            Role::InputPin => "input_pin",
            Role::LeverMount => "lever_mount",
            Role::Output => "output",
            Role::TorchNor => "torch_nor",
            Role::TorchNot => "torch_not",
            Role::TorchCopy => "torch_copy",
            Role::TorchConst => "torch_const",
            Role::RepRefresh => "repeater_refresh",
            Role::RepDiode => "repeater_diode",
            Role::RepUnstable => "repeater_unstable",
            Role::RepRedundant => "repeater_redundant",
            Role::DustOr => "dust_or",
            Role::DustOrCarry => "dust_or_carry",
            Role::DustWire => "dust_wire",
            Role::DustDead => "dust_dead",
            Role::DustConst => "dust_const",
            Role::SolidGate => "solid_gate",
            Role::SolidCarrier => "solid_carrier",
            Role::SolidSupport => "solid_support",
            Role::SolidUnused => "solid_unused",
            Role::Other => "other",
        }
    }

    /// Coarse bucket for "where do the blocks go".
    fn bucket(self) -> &'static str {
        match self {
            Role::Lever | Role::InputPin | Role::LeverMount | Role::Output => "io",
            Role::TorchNor | Role::TorchNot | Role::SolidGate | Role::DustOr => "logic",
            Role::TorchCopy => "duplicate_logic",
            Role::DustWire | Role::DustOrCarry | Role::SolidCarrier => "wire",
            Role::RepRefresh | Role::RepRedundant => "repeater_transport",
            Role::RepDiode | Role::RepUnstable => "repeater_isolation",
            Role::SolidSupport => "support",
            Role::TorchConst | Role::DustDead | Role::DustConst | Role::SolidUnused | Role::Other => "junk",
        }
    }
}

const ALL_ROLES: [Role; 22] = [
    Role::Lever,
    Role::InputPin,
    Role::LeverMount,
    Role::Output,
    Role::TorchNor,
    Role::TorchNot,
    Role::TorchCopy,
    Role::TorchConst,
    Role::RepRefresh,
    Role::RepDiode,
    Role::RepUnstable,
    Role::RepRedundant,
    Role::DustOr,
    Role::DustOrCarry,
    Role::DustWire,
    Role::DustDead,
    Role::DustConst,
    Role::SolidGate,
    Role::SolidCarrier,
    Role::SolidSupport,
    Role::SolidUnused,
    Role::Other,
];

const BUCKETS: [&str; 8] = [
    "io",
    "logic",
    "duplicate_logic",
    "wire",
    "repeater_transport",
    "repeater_isolation",
    "support",
    "junk",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RepVerdict {
    Redundant,
    Refresh,
    Diode,
    Unstable,
}

/// Replace each repeater by dust and walk `cases`; classify by the first
/// failing case: the cell is powered where the repeater was off (power came
/// back through it: diode), or otherwise (signal lost or weakened downstream:
/// refresh / strong drive). HEURISTIC.
fn repeater_counterfactuals(c: &Circuit, f: &Functions, cases: &[usize]) -> HashMap<Position, RepVerdict> {
    let reps = f
        .cells
        .iter()
        .copied()
        .filter(|&p| c.world[p].kind.is_repeater())
        .collect::<Vec<_>>();
    let case_k = f.cases.iter().enumerate().map(|(k, &c)| (c, k)).collect::<HashMap<_, _>>();
    reps.par_iter()
        .map(|&r| {
            let mut world = c.world.clone();
            world[r] = Block {
                kind: BlockKind::Redstone { on_count: 0, state: 0, strength: 0 },
                direction: Direction::None,
            };
            let ri = f.index[&r];
            let verdict = (|| -> RepVerdict {
                let Ok(mut sim) = new_sim(&world) else { return RepVerdict::Unstable };
                let mut prev = None;
                for &case in cases {
                    if drive(&mut sim, &c.inputs, prev, case).is_err() {
                        return RepVerdict::Unstable;
                    }
                    prev = Some(case);
                    if read_outputs(&sim, &c.outputs) == (c.truth)(case) {
                        continue;
                    }
                    let k = case_k[&case];
                    let was_on = f.on[ri][k / 64] >> (k % 64) & 1 == 1;
                    let now_on = sim.world()[r].kind.is_powered();
                    return if !was_on && now_on { RepVerdict::Diode } else { RepVerdict::Refresh };
                }
                RepVerdict::Redundant
            })();
            (r, verdict)
        })
        .collect()
}

fn bits_eq_const(v: &[u64], ncases: usize) -> Option<bool> {
    let full_words = ncases / 64;
    let rem = ncases % 64;
    let tail = if rem == 0 { 0 } else { (1u64 << rem) - 1 };
    let all0 = v.iter().all(|&w| w == 0);
    if all0 {
        return Some(false);
    }
    let all1 = v[..full_words].iter().all(|&w| w == u64::MAX) && (rem == 0 || v[full_words] == tail);
    all1.then_some(true)
}

fn complement(v: &[u64], ncases: usize) -> Vec<u64> {
    let rem = ncases % 64;
    let mut out = v.iter().map(|w| !w).collect::<Vec<_>>();
    if rem != 0 {
        let last = out.len() - 1;
        out[last] &= (1u64 << rem) - 1;
    }
    out
}

struct Census {
    roles: HashMap<Position, Role>,
    /// What stands on each support-only solid.
    support_of: BTreeMap<&'static str, usize>,
    distinct_torch_functions: usize,
    distinct_or_functions: usize,
    gate_blocks: usize,
    repeaters_delay_gt1: usize,
    repeater_input_min_strength: BTreeMap<u8, usize>,
}

fn classify(c: &Circuit, f: &Functions, reps: &HashMap<Position, RepVerdict>) -> Census {
    let n = f.cases.len();
    let w = &c.world;
    let mut roles = HashMap::new();
    let block = |p: Position| w[p];
    let inside = |p: Position| w.size.bound_on(p);

    // Primary signals: lever and torch functions.
    let mut primary: HashSet<&[u64]> = HashSet::new();
    let input_cells: HashSet<Position> = c.inputs.iter().flat_map(|(_, ps)| ps.iter().copied()).collect();
    for (i, &p) in f.cells.iter().enumerate() {
        let b = block(p);
        if b.kind.is_switch() || b.kind.is_torch() || input_cells.contains(&p) {
            primary.insert(&f.on[i]);
        }
    }
    let lever_fns: HashSet<&[u64]> = f
        .cells
        .iter()
        .enumerate()
        .filter(|(_, &p)| block(p).kind.is_switch() || input_cells.contains(&p))
        .map(|(i, _)| f.on[i].as_slice())
        .collect();

    // Torches.
    let mut torch_groups: BTreeMap<&[u64], Vec<Position>> = BTreeMap::new();
    for (i, &p) in f.cells.iter().enumerate() {
        if block(p).kind.is_torch() {
            torch_groups.entry(&f.on[i]).or_default().push(p);
        }
    }
    let mut distinct_torch_functions = 0;
    for (fun, ps) in &torch_groups {
        if bits_eq_const(fun, n).is_some() {
            for &p in ps {
                roles.insert(p, Role::TorchConst);
            }
            continue;
        }
        if lever_fns.contains(fun) {
            for &p in ps {
                roles.insert(p, Role::TorchCopy);
            }
            continue;
        }
        distinct_torch_functions += 1;
        let support = complement(fun, n);
        let not = primary.contains(support.as_slice());
        for (k, &p) in ps.iter().enumerate() {
            roles.insert(p, if k > 0 { Role::TorchCopy } else if not { Role::TorchNot } else { Role::TorchNor });
        }
    }

    // Dust.
    let mut or_seen: HashSet<&[u64]> = HashSet::new();
    let mut or_functions = 0;
    for (i, &p) in f.cells.iter().enumerate() {
        if !block(p).kind.is_redstone() || input_cells.contains(&p) {
            continue;
        }
        let fun = f.on[i].as_slice();
        let role = match bits_eq_const(fun, n) {
            Some(false) => Role::DustDead,
            Some(true) => Role::DustConst,
            None if primary.contains(fun) => Role::DustWire,
            None => {
                if or_seen.insert(fun) {
                    or_functions += 1;
                    Role::DustOr
                } else {
                    Role::DustOrCarry
                }
            }
        };
        roles.insert(p, role);
    }

    // Repeaters.
    let mut repeaters_delay_gt1 = 0;
    let mut repeater_input_min_strength = BTreeMap::new();
    for &p in &f.cells {
        let b = block(p);
        if let BlockKind::Repeater { delay, .. } = b.kind {
            if delay > 1 {
                repeaters_delay_gt1 += 1;
            }
            let role = match reps.get(&p) {
                Some(RepVerdict::Redundant) => Role::RepRedundant,
                Some(RepVerdict::Refresh) => Role::RepRefresh,
                Some(RepVerdict::Diode) => Role::RepDiode,
                Some(RepVerdict::Unstable) => Role::RepUnstable,
                None => Role::RepRefresh,
            };
            roles.insert(p, role);
            if let Some(back) = p.walk(b.direction).filter(|&q| inside(q)) {
                if let Some(&bi) = f.index.get(&back) {
                    if block(back).kind.is_redstone() {
                        *repeater_input_min_strength.entry(f.min_strength[bi]).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    // Solids.
    let mut mounts = HashSet::new();
    let mut gates = HashSet::new();
    let mut repeater_reads = HashSet::new();
    let mut strong_fed = HashSet::new();
    for &p in &f.cells {
        let b = block(p);
        match b.kind {
            BlockKind::Switch { .. } => {
                if let Some(q) = p.walk(b.direction) {
                    mounts.insert(q);
                    strong_fed.insert(q);
                }
            }
            BlockKind::Torch { .. } => {
                if let Some(q) = p.walk(b.direction) {
                    gates.insert(q);
                }
                strong_fed.insert(p.up());
            }
            BlockKind::Repeater { .. } => {
                if let Some(q) = p.walk(b.direction) {
                    repeater_reads.insert(q);
                }
                if let Some(q) = p.walk(b.direction.inverse()) {
                    strong_fed.insert(q);
                }
            }
            _ => {}
        }
    }
    let mut support_of: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut gate_blocks = 0;
    for (i, &p) in f.cells.iter().enumerate() {
        if !block(p).kind.is_cobble() {
            continue;
        }
        let powered = f.on[i].iter().any(|&w| w != 0);
        let dust_adjacent = p
            .forwards()
            .into_iter()
            .chain([p.up()])
            .filter(|&q| inside(q))
            .any(|q| block(q).kind.is_redstone());
        let role = if mounts.contains(&p) {
            Role::LeverMount
        } else if gates.contains(&p) {
            gate_blocks += 1;
            Role::SolidGate
        } else if powered && (repeater_reads.contains(&p) || (strong_fed.contains(&p) && dust_adjacent)) {
            Role::SolidCarrier
        } else {
            let top = p.up();
            let top_kind = if inside(top) { block(top).kind } else { BlockKind::Air };
            if top_kind.is_air() || top_kind.is_cobble() {
                Role::SolidUnused
            } else {
                let key = match roles.get(&top) {
                    Some(r) => r.key(),
                    None if top_kind.is_switch() => "lever",
                    None => "other",
                };
                *support_of.entry(key).or_insert(0) += 1;
                Role::SolidSupport
            }
        };
        roles.insert(p, role);
    }

    // Interface overrides.
    for &p in &f.cells {
        if block(p).kind.is_switch() {
            roles.insert(p, Role::Lever);
        } else if input_cells.contains(&p) {
            roles.insert(p, Role::InputPin);
        }
    }
    for (_, p) in &c.outputs {
        roles.insert(*p, Role::Output);
    }
    for &p in &f.cells {
        roles.entry(p).or_insert(Role::Other);
    }
    Census {
        roles,
        support_of,
        distinct_torch_functions,
        distinct_or_functions: or_functions,
        gate_blocks,
        repeaters_delay_gt1,
        repeater_input_min_strength,
    }
}

// ---------------------------------------------------------------------------
// Lower bounds

/// Markov decreases over single-bit-up chains (`decreasesM`, TorchBound.lean).
fn markov_decreases(n: usize, truth: &Truth) -> usize {
    let mut best = vec![0usize; 1 << n];
    let values = (0..1usize << n).map(|x| truth(x)).collect::<Vec<_>>();
    for x in 1usize..1 << n {
        best[x] = (0..n)
            .filter(|b| x >> b & 1 == 1)
            .map(|b| {
                let y = x ^ 1 << b;
                best[y] + usize::from(values[y] & !values[x] != 0)
            })
            .max()
            .unwrap();
    }
    best[(1 << n) - 1]
}

fn markov_bound(d: usize) -> usize {
    (usize::BITS - d.leading_zeros()) as usize
}

/// Truth-table masks of the outputs restricted to the live inputs `live`
/// (others 0). Bit `x` of mask = value at live assignment `x`.
fn restricted_masks(truth: &Truth, nout: usize, live: &[usize]) -> Vec<u64> {
    let mut masks = vec![0u64; nout];
    for x in 0..1usize << live.len() {
        let case = live.iter().enumerate().fold(0usize, |m, (i, &l)| m | (x >> i & 1) << l);
        let v = truth(case);
        for (j, m) in masks.iter_mut().enumerate() {
            *m |= (v >> j & 1) << x;
        }
    }
    masks
}

/// Fewest distinct torch functions `N` such that every output is an OR of
/// levers and torch functions, each torch the complement of such an OR
/// (`minGatesUpTo` of `Domain/BlockSearch.lean`), by a breadth-first search
/// whose state is the OR-closure, kept as its join-irreducible generators.
///
/// ARGUED equivalence with `minGatesUpTo` (not Lean-checked): the next options
/// and the cover test depend only on the closure, so sets with the same
/// closure are interchangeable, and a minimum cover never adds a function that
/// is already in the closure. Returns `(N, complete)`; when a cap stops the
/// search, `N` is one more than the last depth fully refuted (still a lower
/// bound).
fn min_torch_functions(n: usize, outputs: &[u64], max_depth: usize, max_states: usize) -> (usize, bool) {
    let cases = 1usize << n;
    let full = if cases >= 64 { u64::MAX } else { (1u64 << cases) - 1 };
    let inputs = (0..n)
        .map(|i| (0..cases).filter(|c| c >> i & 1 == 1).fold(0u64, |m, c| m | 1 << c))
        .collect::<Vec<_>>();
    let in_closure = |gens: &[u64], t: u64| gens.iter().filter(|&&g| g & !t == 0).fold(0u64, |m, &g| m | g) == t;
    let goal = |gens: &[u64]| outputs.iter().all(|&t| in_closure(gens, t));
    // Canonical generators: drop every generator that is the OR of the others below it.
    let canon = |mut gens: Vec<u64>| {
        gens.sort_unstable();
        gens.dedup();
        let keep = gens
            .iter()
            .filter(|&&g| {
                g != 0 && gens.iter().filter(|&&h| h != g && h & !g == 0).fold(0u64, |m, &h| m | h) != g
            })
            .copied()
            .collect::<Vec<_>>();
        keep
    };
    let start = canon(inputs);
    if goal(&start) {
        return (0, true);
    }
    let mut seen: HashSet<Vec<u64>> = HashSet::from([start.clone()]);
    let mut layer = vec![start];
    for depth in 1..=max_depth {
        let mut next = Vec::new();
        for gens in &layer {
            // Every element of the closure (ORs of generator subsets).
            let mut closure: HashSet<u64> = HashSet::from([0u64]);
            for &g in gens {
                let grown = closure.iter().map(|&x| x | g).collect::<Vec<_>>();
                closure.extend(grown);
            }
            for &c in &closure {
                let t = !c & full;
                if in_closure(gens, t) {
                    continue;
                }
                let mut grown = gens.clone();
                grown.push(t);
                let grown = canon(grown);
                if goal(&grown) {
                    return (depth, true);
                }
                if seen.insert(grown.clone()) {
                    next.push(grown);
                }
            }
            if seen.len() > max_states {
                return (depth + 1, false);
            }
        }
        if next.is_empty() {
            return (max_depth + 1, true);
        }
        layer = next;
    }
    (max_depth + 1, false)
}

fn bb_json(b: &BlockBound) -> Value {
    json!({"value": b.value, "N": b.gates, "w": b.wire, "s": b.support, "complete": b.complete})
}

struct Bounds {
    json: Value,
    l_proved: usize,
    l_rust: usize,
    l_argued: usize,
}

fn lower_bounds(c: &Circuit, states: usize, canon_states: usize) -> Bounds {
    let n = c.inputs.len();
    let nout = c.outputs.len();
    let started = Instant::now();
    let d = markov_decreases(n, &c.truth);
    let m = markov_bound(d);
    // Levers + torches (Markov) + at least one solid: separate Lean theorems,
    // cell classes are disjoint (argued sum of proved terms).
    let l_markov = n + m + 1;
    let lean_instance = matches!(c.family, "full_adder" | "adder2");
    let mut entries = Vec::new();
    let mut best_bb: Option<(String, BlockBound)> = None;
    let mut best_restricted: Option<(String, BlockBound, usize)> = None;
    let max_gates = 16;
    if n <= 6 {
        let masks = restricted_masks(&c.truth, nout, &(0..n).collect::<Vec<_>>());
        // Output subsets: all outputs, each single output (Lean theorem allows
        // any sublist of observed outputs).
        let mut subsets: Vec<(String, Vec<u64>)> = vec![("all".into(), masks.clone())];
        if nout > 1 {
            for (j, (name, _)) in c.outputs.iter().enumerate() {
                subsets.push((name.clone(), vec![masks[j]]));
            }
        }
        for (label, fs) in subsets {
            let t = Instant::now();
            let b = block_bound(n, &fs, max_gates, states);
            let bb_seconds = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let (nn, complete) = min_torch_functions(n, &fs, max_gates, canon_states);
            let value = (n + nn + nn.max(1)).max(b.value);
            entries.push(json!({"outputs": label, "bound": bb_json(&b), "seconds": bb_seconds,
                "canon_N": nn, "canon_complete": complete, "canon_value": value, "canon_seconds": t.elapsed().as_secs_f64()}));
            if best_bb.as_ref().map_or(true, |(_, x)| b.value > x.value) {
                best_bb = Some((label.clone(), b));
            }
            if best_restricted.as_ref().map_or(true, |(_, _, v)| value > *v) {
                best_restricted = Some((format!("canonical N search, outputs {label}"), b, value));
            }
        }
    } else {
        // Restriction to live inputs (others 0): argued, not in Lean.
        let live_sets: Vec<(String, Vec<usize>)> = restriction_choices(c);
        for (label, live) in live_sets {
            let masks = restricted_masks(&c.truth, nout, &live);
            let fs = masks.into_iter().filter(|&m| m != 0).collect::<Vec<_>>();
            let t = Instant::now();
            let b = block_bound(live.len(), &fs, max_gates, states);
            let bb_seconds = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let (nn, complete) = min_torch_functions(live.len(), &fs, max_gates, canon_states);
            let nn = nn.max(b.gates);
            let value = n + nn + nn.max(1);
            entries.push(json!({"restriction": label, "live_inputs": live.len(), "bound": bb_json(&b), "seconds": bb_seconds,
                "canon_N": nn, "canon_complete": complete, "canon_seconds": t.elapsed().as_secs_f64(), "value_full_levers": value}));
            if best_restricted.as_ref().map_or(true, |(_, _, v)| value > *v) {
                best_restricted = Some((label, b, value));
            }
        }
    }
    let l_rust = best_bb.as_ref().map_or(0, |(_, b)| b.value).max(l_markov);
    let l_argued = best_restricted.as_ref().map_or(0, |(_, _, v)| *v).max(l_rust);
    let json = json!({
        "inputs": n,
        "outputs": nout,
        "markov_decreases": d,
        "markov_torch_bound": m,
        "markov_status": if lean_instance { "Lean kernel-computed for this function (TorchBound.lean examples) + general theorem" } else { "Lean theorem (drops_lt_pow_all / torch_lower_bound_staged); d computed in Rust" },
        "l_levers_torches_solid": l_markov,
        "block_bound_runs": entries,
        "block_bound_best": best_bb.as_ref().map(|(l, b)| json!({"outputs": l, "bound": bb_json(b)})),
        "block_bound_status": "Lean theorem block_bound_sound / block_bound_support (any output sublist); computed in Rust block_bound.rs (state-capped, sound when incomplete)",
        "restricted_best": best_restricted.as_ref().map(|(l, b, v)| json!({"restriction": l, "bound": bb_json(b), "value": v})),
        "restricted_status": "ARGUED (not in Lean). n <= 6: n + N + max(1, N) with N from the closure-canonical search (argued equal to minGatesUpTo). n > 6: fixing levers outside the live set to 0 restricts every torch to a NOR over the live inputs, so N(restricted) <= distinct torch functions; all n levers still count",
        "L_proved_terms": l_markov,
        "L_lean_general_rust_computed": l_rust,
        "L_with_argued": l_argued,
        "seconds": started.elapsed().as_secs_f64(),
    });
    Bounds { json, l_proved: l_markov, l_rust, l_argued }
}

/// Live input sets for circuits with more than six inputs.
fn restriction_choices(c: &Circuit) -> Vec<(String, Vec<usize>)> {
    let idx = |name: &str| c.inputs.iter().position(|(n, _)| n == name);
    let mut out = Vec::new();
    let mut push = |label: &str, names: &[&str]| {
        let live = names.iter().filter_map(|n| idx(n)).collect::<Vec<_>>();
        if live.len() == names.len() {
            out.push((label.to_owned(), live));
        }
    };
    // adder8 (a_i, b_i) and the carry chain (a0.., b0.., cin).
    push("a0,a1,b0,b1 (2-bit adder)", &["a_0", "a_1", "b_0", "b_1"]);
    push("a0,a1,a2,b0,b1,b2 (3-bit adder)", &["a_0", "a_1", "a_2", "b_0", "b_1", "b_2"]);
    push("a0,a1,b0,b1 (2-bit adder)", &["a0", "a1", "b0", "b1"]);
    push("a0,b0,cin (full adder)", &["a0", "b0", "cin"]);
    push("a0,a1,b0,b1,cin", &["a0", "a1", "b0", "b1", "cin"]);
    out
}

// ---------------------------------------------------------------------------
// Report

fn bbox(world: &World3D) -> (Position, Position) {
    let blocks = world.iter_block();
    let lo = blocks.iter().fold(Position(usize::MAX, usize::MAX, usize::MAX), |a, (p, _)| {
        Position(a.0.min(p.0), a.1.min(p.1), a.2.min(p.2))
    });
    let hi = blocks.iter().fold(Position(0, 0, 0), |a, (p, _)| Position(a.0.max(p.0), a.1.max(p.1), a.2.max(p.2)));
    (lo, hi)
}

/// Deterministic case sample: 0, all ones, every single input, xorshift.
fn sample_cases(n: usize, count: usize) -> Vec<usize> {
    let mut s = vec![0usize, (1 << n) - 1];
    s.extend((0..n).map(|i| 1usize << i));
    let mut x = 0x9e3779b97f4a7c15u64;
    while s.len() < count {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.push((x as usize) & ((1 << n) - 1));
    }
    s
}

fn census_one(c: &Circuit, states: usize, canon_states: usize, cf_cases: usize) -> eyre::Result<Value> {
    let started = Instant::now();
    let n = c.inputs.len();
    let cases = gray_cases(n);
    let f = simulate(c, cases.clone())?;
    let sim_seconds = started.elapsed().as_secs_f64();
    let cf: Vec<usize> = if n <= 6 { cases.clone() } else { sample_cases(n, cf_cases) };
    let t = Instant::now();
    let reps = repeater_counterfactuals(c, &f, &cf);
    let cf_seconds = t.elapsed().as_secs_f64();
    let census = classify(c, &f, &reps);
    let total = f.cells.len();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut buckets: BTreeMap<&str, usize> = BTreeMap::new();
    for role in census.roles.values() {
        *counts.entry(role.key()).or_insert(0) += 1;
        *buckets.entry(role.bucket()).or_insert(0) += 1;
    }
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for (_, b) in c.world.iter_block() {
        *kinds.entry(b.kind.name()).or_insert(0) += 1;
    }
    let pct = |k: usize| (1000.0 * k as f64 / total as f64).round() / 10.0;
    let roles_json = ALL_ROLES
        .iter()
        .map(|r| (r.key().to_owned(), json!({"count": counts.get(r.key()).copied().unwrap_or(0), "pct": pct(counts.get(r.key()).copied().unwrap_or(0))})))
        .collect::<serde_json::Map<_, _>>();
    let buckets_json = BUCKETS
        .iter()
        .map(|b| (b.to_string(), json!({"count": buckets.get(b).copied().unwrap_or(0), "pct": pct(buckets.get(b).copied().unwrap_or(0))})))
        .collect::<serde_json::Map<_, _>>();
    let (lo, hi) = bbox(&c.world);
    let dims = (hi.0 - lo.0 + 1, hi.1 - lo.1 + 1, hi.2 - lo.2 + 1);
    let t = Instant::now();
    let bounds = lower_bounds(c, states, canon_states);
    let bound_seconds = t.elapsed().as_secs_f64();
    let core = n + census.distinct_torch_functions + census.gate_blocks.min(census.distinct_torch_functions) + census.distinct_or_functions;
    Ok(json!({
        "name": c.name,
        "family": c.family,
        "source": c.source,
        "note": c.note,
        "blocks": total,
        "bbox": [dims.0, dims.1, dims.2],
        "bbox_volume": dims.0 * dims.1 * dims.2,
        "density": total as f64 / (dims.0 * dims.1 * dims.2) as f64,
        "kinds": kinds,
        "inputs": n,
        "input_contacts_are_levers": c.inputs.iter().all(|(_, ps)| ps.iter().all(|&p| c.world[p].kind.is_switch())),
        "outputs": c.outputs.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        "cases": f.cases.len(),
        "case_output_mismatches": f.mismatches,
        "torches_burned_out_after_walk": f.burned,
        "counterfactual_cases": cf.len(),
        "roles": roles_json,
        "buckets": buckets_json,
        "support_only_blocks_under": census.support_of,
        "distinct_torch_functions": census.distinct_torch_functions,
        "distinct_or_functions": census.distinct_or_functions,
        "gate_blocks": census.gate_blocks,
        "repeaters_delay_gt1": census.repeaters_delay_gt1,
        "repeater_back_dust_min_on_strength": census.repeater_input_min_strength.iter().map(|(k, v)| (k.to_string(), *v)).collect::<BTreeMap<_, _>>(),
        "core_logic_estimate": core,
        "core_logic_note": "levers + distinct torch functions + their gate blocks + distinct dust OR functions (this layout's own logic, 1 cell each)",
        "lower_bounds": bounds.json,
        "L_proved_terms": bounds.l_proved,
        "L": bounds.l_rust,
        "L_argued": bounds.l_argued,
        "U_over_L": total as f64 / bounds.l_rust as f64,
        "U_over_L_argued": total as f64 / bounds.l_argued as f64,
        "seconds": {"simulate": sim_seconds, "repeater_counterfactuals": cf_seconds, "bounds": bound_seconds},
    }))
}

#[test]
#[ignore = "measurement; CENSUS=1, run with --ignored --nocapture"]
fn census_real_circuits() -> eyre::Result<()> {
    if std::env::var("CENSUS").is_err() {
        eprintln!("set CENSUS=1");
        return Ok(());
    }
    let only = std::env::var("CENSUS_ONLY").ok();
    let states = std::env::var("CENSUS_STATES").ok().and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let canon_states = std::env::var("CENSUS_CANON_STATES").ok().and_then(|s| s.parse().ok()).unwrap_or(2_000_000);
    let cf_cases = std::env::var("CENSUS_CF_CASES").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let out_path = std::env::var("CENSUS_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root().join("target/census/real-circuits-census.json"));
    let mut results = Vec::new();
    for (stem, circuit) in all_circuits() {
        if let Some(only) = &only {
            if !only.split(',').any(|s| stem.contains(s)) {
                continue;
            }
        }
        let t = Instant::now();
        let value = match circuit.and_then(|c| census_one(&c, states, canon_states, cf_cases)) {
            Ok(v) => v,
            Err(e) => json!({"name": stem, "error": format!("{e:?}")}),
        };
        eprintln!(
            "{stem}: blocks={} L={} L_argued={} U/L={} buckets={} ({:.1}s)",
            value["blocks"], value["L"], value["L_argued"], value["U_over_L"], value["buckets"], t.elapsed().as_secs_f64()
        );
        results.push(value);
    }
    if let Some(dir) = out_path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&json!({"format": "redstone-compiler.real-circuit-census.v1", "states": states, "circuits": results}))?,
    )?;
    eprintln!("wrote {}", out_path.display());
    Ok(())
}

#[test]
fn census_markov_matches_lean_examples() {
    // decreasesM 3 fullAdder = 1, decreasesM 4 adder2 = 2 (TorchBound.lean).
    let fa: Truth = Arc::new(|x| {
        let s = (x & 1) + (x >> 1 & 1) + (x >> 2 & 1);
        ((s & 1) | (s >> 1) << 1) as u64
    });
    assert_eq!(markov_decreases(3, &fa), 1);
    let add2: Truth = Arc::new(|x| ((x & 3) + (x >> 2 & 3)) as u64);
    assert_eq!(markov_decreases(4, &add2), 2);
    assert_eq!(markov_bound(2), 2);
    assert_eq!(markov_bound(1), 1);
    assert_eq!(markov_bound(0), 0);
}

#[test]
fn census_classifies_the_compact_full_adder() -> eyre::Result<()> {
    let c = rcell_circuit("full-adder-exact-optimized-2x8x8", "full_adder")?;
    let f = simulate(&c, gray_cases(3))?;
    assert_eq!(f.mismatches, 0);
    let reps = repeater_counterfactuals(&c, &f, &gray_cases(3));
    let census = classify(&c, &f, &reps);
    assert_eq!(census.roles.len(), f.cells.len());
    assert!(census.distinct_torch_functions >= 1);
    Ok(())
}

#[test]
fn census_canonical_search_matches_block_bound_on_small_functions() {
    // Same N as `block_bound` (the Lean `minGatesUpTo` mirror) where the latter completes.
    let a = 0b1010u64;
    let b = 0b1100u64;
    for f in 0u64..16 {
        let bb = block_bound(2, &[f], 8, 1_000_000);
        let (nn, complete) = min_torch_functions(2, &[f], 8, 1_000_000);
        assert!(bb.complete && complete);
        assert_eq!(bb.gates, nn, "function {f:#06b}");
    }
    let maj = (0..8u64).filter(|c| c.count_ones() >= 2).fold(0, |m, c| m | 1 << c);
    assert_eq!(block_bound(3, &[maj], 8, 2_000_000).gates, min_torch_functions(3, &[maj], 8, 2_000_000).0);
    let _ = (a, b);
}

// ---------------------------------------------------------------------------
// Greedy pruning: how many blocks can go without breaking the function

/// True when every case of the walk shows the expected outputs, the walk
/// settles, and no torch burned out.
fn walk_ok(c: &Circuit, world: &World3D, cases: &[usize]) -> bool {
    let Ok(mut sim) = new_sim(world) else { return false };
    let mut prev = None;
    for &case in cases {
        if drive(&mut sim, &c.inputs, prev, case).is_err() {
            return false;
        }
        if read_outputs(&sim, &c.outputs) != (c.truth)(case) {
            return false;
        }
        prev = Some(case);
    }
    !world.iter_block().iter().any(|(p, b)| b.kind.is_torch() && sim.is_torch_burned_out(*p))
}

/// Every ordered pair of cases `(i, j)`: fresh settle, drive `i`, drive `j`,
/// outputs of `j`, no burnout.
fn transitions_ok(c: &Circuit, world: &World3D) -> bool {
    let cases = 1usize << c.inputs.len();
    (0..cases * cases).into_par_iter().all(|k| walk_ok(c, world, &[k / cases, k % cases]))
}

/// Cells a deletion must keep: levers, their mounts, outputs, input contacts,
/// and solids that something stands on or hangs from.
fn pinned(c: &Circuit, world: &World3D, p: Position) -> bool {
    let b = world[p];
    if b.kind.is_air() || b.kind.is_switch() {
        return true;
    }
    if c.outputs.iter().any(|(_, q)| *q == p) || c.inputs.iter().any(|(_, ps)| ps.contains(&p)) {
        return true;
    }
    if b.kind.is_cobble() {
        let top = p.up();
        if world.size.bound_on(top) && !world[top].kind.is_air() && !world[top].kind.is_cobble() {
            return true;
        }
        let hangs = p
            .forwards()
            .into_iter()
            .chain([p.up()])
            .filter(|&q| world.size.bound_on(q))
            .any(|q| {
                let qb = world[q];
                (qb.kind.is_torch() || qb.kind.is_switch()) && q.walk(qb.direction) == Some(p)
            });
        if hangs {
            return true;
        }
    }
    false
}

/// One top-down pass: delete each unpinned block whose removal keeps
/// `walk_ok` on `cases`. HEURISTIC upper-bound improvement: checked on the
/// walk's cases (all cases up to 6 inputs, a sample above), not on every
/// ordered transition.
fn greedy_prune(c: &Circuit, cases: &[usize]) -> (World3D, Vec<Position>) {
    let mut world = c.world.clone();
    let mut order = world.iter_block().into_iter().map(|(p, _)| p).collect::<Vec<_>>();
    order.sort_by_key(|p| (std::cmp::Reverse(p.2), p.0, p.1));
    let mut removed = Vec::new();
    for p in order {
        if pinned(c, &world, p) {
            continue;
        }
        let mut trial = world.clone();
        trial[p] = Block::default();
        if walk_ok(c, &trial, cases) {
            world = trial;
            removed.push(p);
        }
    }
    (world, removed)
}

#[test]
#[ignore = "measurement; CENSUS=1, run with --ignored --nocapture"]
fn census_greedy_prune() -> eyre::Result<()> {
    if std::env::var("CENSUS").is_err() {
        eprintln!("set CENSUS=1");
        return Ok(());
    }
    let only = std::env::var("CENSUS_ONLY").ok();
    let cf_cases = std::env::var("CENSUS_CF_CASES").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let dir = root().join("target/census/pruned");
    std::fs::create_dir_all(&dir)?;
    let circuits = all_circuits()
        .into_iter()
        .filter(|(stem, _)| only.as_ref().map_or(true, |o| o.split(',').any(|s| stem.contains(s))))
        .filter_map(|(_, c)| c.ok())
        .collect::<Vec<_>>();
    let results = circuits
        .par_iter()
        .map(|c| -> Value {
            let t = Instant::now();
            let n = c.inputs.len();
            let all = gray_cases(n);
            let check = if n <= 6 { all.clone() } else { sample_cases(n, cf_cases) };
            let f = match simulate(c, all.clone()) {
                Ok(f) => f,
                Err(e) => return json!({"name": c.name, "error": format!("{e:?}")}),
            };
            let reps = repeater_counterfactuals(c, &f, &check);
            let census = classify(c, &f, &reps);
            let (world, removed) = greedy_prune(c, &check);
            let mut by_role: BTreeMap<&str, usize> = BTreeMap::new();
            for p in &removed {
                *by_role.entry(census.roles[p].key()).or_insert(0) += 1;
            }
            // Re-check: save, reload, Gray walk over every case, and every
            // ordered pair of cases from a fresh settle (up to 6 inputs).
            let path = dir.join(format!("{}-pruned.nbt", c.name));
            crate::nbt::NBTRoot::from(&world).save(&path);
            let reloaded = read_world(&path).unwrap_or_else(|_| World3D::new(world.size));
            let full_ok = walk_ok(c, &reloaded, &all);
            let pairs_ok = (n <= 6).then(|| transitions_ok(c, &reloaded));
            let original_pairs_ok = (n <= 6).then(|| transitions_ok(c, &c.world));
            json!({
                "name": c.name,
                "blocks": f.cells.len(),
                "removed": removed.len(),
                "after": f.cells.len() - removed.len(),
                "removed_by_role": by_role,
                "check_cases": check.len(),
                "full_walk_ok_after": full_ok,
                "all_ordered_transitions_ok_after": pairs_ok,
                "all_ordered_transitions_ok_original": original_pairs_ok,
                "nbt": rel(&path),
                "seconds": t.elapsed().as_secs_f64(),
            })
        })
        .collect::<Vec<_>>();
    for r in &results {
        eprintln!("{}: {} -> {} (removed {}) full_ok={} pairs={} orig_pairs={} {}", r["name"], r["blocks"], r["after"], r["removed"], r["full_walk_ok_after"], r["all_ordered_transitions_ok_after"], r["all_ordered_transitions_ok_original"], r["removed_by_role"]);
    }
    std::fs::write(
        root().join("target/census/greedy-prune.json"),
        serde_json::to_string_pretty(&json!({"format": "redstone-compiler.census-greedy-prune.v1", "circuits": results}))?,
    )?;
    Ok(())
}

#[test]
#[ignore = "diagnostic; CENSUS=1"]
fn census_lever_mounts() {
    if std::env::var("CENSUS").is_err() {
        return;
    }
    for (stem, c) in all_circuits() {
        let Ok(c) = c else { continue };
        let mounts = c
            .world
            .iter_block()
            .into_iter()
            .filter(|(_, b)| b.kind.is_switch())
            .map(|(p, b)| {
                let q = p.walk(b.direction);
                let kind = q.filter(|&q| c.world.size.bound_on(q)).map(|q| c.world[q].kind.name());
                format!("{:?}->{:?}", b.direction, kind)
            })
            .collect::<Vec<_>>();
        eprintln!("{stem}: {mounts:?}");
    }
}
