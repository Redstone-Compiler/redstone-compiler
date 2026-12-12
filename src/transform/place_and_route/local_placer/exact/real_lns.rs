//! SAT-free anytime large-neighbourhood search over whole, verified real
//! layouts (adders, BCD decoders, full adders). Design, verification argument
//! and measurements: `docs/real_circuit_lns.md`.
//!
//! The search never calls a SAT solver. Every move is an edit of the stored
//! world (remove blocks, replace repeaters by dust, reroute a dust segment,
//! multi-block removals inside a small window, compaction slices, one-step
//! rigid translations chosen by a minimum cut (`shift`), repeater-run folding).
//! A move is accepted only when
//! the edited world, written to NBT bytes and read back, passes the circuit's
//! own original verification protocol (every static case, every transition the
//! original checked, torch burnout after every drive) and the edit makes no
//! block newly unsupported. For adder8 we additionally check four known
//! failing transitions on fresh simulators. An adder candidate must then pass
//! seeded random operand walks (`Circuit::walk_gate`: uniform and
//! carry-structured `Stress` drives, seed derived from the run seed and the
//! acceptance index, so the search cannot fit one fixed sample), the
//! incumbent passes a larger sample every few minutes and at the end, and a
//! failure rolls the search back to the last incumbent that passed one
//! (docs section 12). Cheap filters (static cases in most-recently-failed
//! order, known killer transitions and operand pairs) only decide which
//! candidates reach that full check; they never accept anything.
//!
//! Entry points (all `#[ignore]`, gated by env vars):
//! * `real_lns_probe`: loads every circuit, verifies the stored layout with the
//!   full protocol and prints block counts and timings.
//! * `real_lns_run`: the anytime loop; `RL_CIRCUITS`, `RL_SECS`, `RL_TAG`,
//!   `RL_THREADS`, `RL_RESUME`, `RL_SEED`, `RL_PINS=fixed|strict` (keep the
//!   start's interface contract, `check_contract`), `RL_PLATEAU` (sideways
//!   steps), `RL_LOOKAHEAD`, `RL_MOVES`, `RL_FILTER_CASES`; adders:
//!   `RL_ACC_UNIFORM`/`RL_ACC_STRESS` (walk drives per accepted candidate),
//!   `RL_DEEP_UNIFORM`/`RL_DEEP_STRESS`/`RL_DEEP_SECS` (incumbent sample); a
//!   circuit entry `key:threads:start.nbt` starts from a saved layout. Output
//!   under `target/real-lns/` (`step-<blocks>.nbt` per improving move,
//!   `side-<index>-<blocks>.nbt` per equal-count move).
//! * `real_lns_verify` / `real_lns_contract`: re-verify a saved NBT (with the
//!   contract clauses, which are part of `passed` for files under
//!   `pins-fixed/`/`pins-strict/`; `RL_EXHAUSTIVE=1` adds every input pair of
//!   the adders) / check only the contract. `RL_WALK_STEPS=N` adds 20 seeded
//!   uniform walks of N drives to a saved adder's verification,
//!   `RL_STRESS_STEPS=N` 20 carry-structured ones.
//! * `real_lns_walks` / `real_lns_walk_diag`: failure counts of the operand
//!   walks on saved adders (bisecting step files) / the torch toggle trains
//!   of one operand transition.
//! * `real_lns_dump`: ASCII layers of a layout (`RL_DUMP`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde_json::json;

use crate::graph::logic::LogicGraph;
use crate::nbt::{NBTRoot, ToNBT};
use crate::physical_cell::PhysicalCellDocument;
use crate::world::block::{Block, BlockKind, Direction};
use crate::world::position::Position;
use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use crate::world::{World, World3D};

// ---------------------------------------------------------------------------
// Circuits and their original verification protocols
// ---------------------------------------------------------------------------

/// How the original verifier checked transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Transitions {
    /// One simulator settled once; for every ordered pair `(from, to)` of the
    /// static cases: idle, drive `from`, check, idle, drive `to`, check
    /// (`examples/support/decoder_verify.rs`, `adder_nbt` widths <= 2).
    PairsContinuous,
    /// For every ordered pair: fresh simulator, drive `from`, check, idle
    /// `MANUAL_INPUT_IDLE_CYCLES`, drive `to`, check
    /// (`PhysicalCellDocument::settled_transition_failure`).
    PairsFresh,
    /// One simulator; for every static case in order: idle, drive, check
    /// (`adder_nbt` widths > 2, the "continuous walk").
    Walk,
}

#[derive(Clone)]
pub(crate) struct Circuit {
    pub name: String,
    pub source: String,
    /// The stored layout as read from NBT (canonical size).
    pub world: World3D,
    pub input_names: Vec<String>,
    /// Driven positions of every input (switches, or contacts for RCELL).
    pub inputs: Vec<Vec<Position>>,
    pub outputs: Vec<(String, Position)>,
    /// Static cases: bit `i` is input `i`.
    pub cases: Vec<u64>,
    /// Expected outputs per case: bit `j` is output `j`.
    pub expected: Vec<u64>,
    pub transitions: Transitions,
    /// Fresh simulators start settled (`from_settled_*`) rather than from the
    /// all-torches-lit start.
    pub fresh_settled: bool,
    /// The original verifier idled before the first drive of a static case.
    pub idle_before_static: bool,
    pub idle: usize,
    pub max_cycles: usize,
    pub max_events: usize,
    pub protocol: String,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load_nbt(path: &Path) -> eyre::Result<World3D> {
    let world = NBTRoot::from_nbt_bytes(&std::fs::read(path)?)?.to_world();
    Ok(World3D::from(&world))
}

fn pins(path: &Path) -> eyre::Result<(Vec<(String, Position)>, Vec<(String, Position)>)> {
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let list = |key: &str| -> Vec<(String, Position)> {
        value[key]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|item| {
                        let p = &item["position"];
                        (
                            item["name"].as_str().unwrap().to_owned(),
                            Position(
                                p[0].as_u64().unwrap() as usize,
                                p[1].as_u64().unwrap() as usize,
                                p[2].as_u64().unwrap() as usize,
                            ),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    Ok((list("inputs"), list("outputs")))
}

fn suffix(name: &str, prefix: &str) -> Option<usize> {
    name.strip_prefix(prefix)?.strip_prefix('_')?.parse().ok()
}

const SEG_MASKS: [u8; 16] = [
    0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f, 0, 0, 0, 0, 0, 0,
];

/// A BCD to 7-segment decoder with its interface file: 16 fresh static cases
/// and all 256 ordered transitions (`examples/support/decoder_verify.rs`).
fn decoder(stem: &str) -> eyre::Result<Circuit> {
    let dir = root().join("test/alu_display/nbt");
    let nbt = dir.join(format!("{stem}.nbt"));
    let world = load_nbt(&nbt)?;
    let (ins, outs) = pins(&dir.join(format!("{stem}.outputs.json")))?;
    let mut ins = ins
        .into_iter()
        .map(|(n, p)| (suffix(&n, "digit").unwrap(), n, p))
        .collect::<Vec<_>>();
    ins.sort();
    eyre::ensure!(
        ins.len() == 4 && outs.len() == 7,
        "{stem}: decoder interface"
    );
    let outputs = outs;
    let cases = (0..16u64).collect::<Vec<_>>();
    let expected = cases
        .iter()
        .map(|&v| {
            outputs.iter().enumerate().fold(0u64, |acc, (j, (n, _))| {
                let bit = suffix(n, "seg").unwrap();
                acc | (u64::from(SEG_MASKS[v as usize] >> bit & 1) << j)
            })
        })
        .collect();
    Ok(Circuit {
        name: stem.trim_start_matches("alu-display-").to_owned(),
        source: format!("test/alu_display/nbt/{stem}.nbt"),
        world,
        input_names: ins.iter().map(|(_, n, _)| n.clone()).collect(),
        inputs: ins.iter().map(|(_, _, p)| vec![*p]).collect(),
        outputs,
        cases,
        expected,
        transitions: Transitions::PairsContinuous,
        fresh_settled: true,
        idle_before_static: true,
        idle: 61,
        max_cycles: 4096,
        max_events: 2_000_000,
        protocol: "decoder_verify: 16 fresh static inputs + 256 ordered transitions (512 drives, \
                   61 idle cycles), outputs and torch burnout after every drive"
            .into(),
    })
}

/// `examples/adder_nbt.rs::static_cases`, copied so the case list is the same.
fn adder_cases(width: usize) -> Vec<(usize, usize)> {
    const SEED: u64 = 0xadd8_2026_1108_0001;
    if width <= 4 {
        return (0..1 << width)
            .flat_map(|a| (0..1 << width).map(move |b| (a, b)))
            .collect();
    }
    let mask = (1 << width) - 1;
    let mut cases = vec![
        (0, 0),
        (mask, 0),
        (0, mask),
        (mask, 1),
        (1, mask),
        (mask, mask),
        (mask >> 1, 1),
        (0x55 & mask, 0xaa & mask),
        (0xaa & mask, 0x55 & mask),
    ];
    for bit in 1..=width {
        let carry = (1 << bit) - 1;
        cases.extend([(carry, 1), (1, carry), (carry, mask ^ carry)]);
    }
    let mut state = SEED;
    for _ in 0..256 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        cases.push(((state & 255) as usize, ((state >> 8) & 255) as usize));
    }
    cases
}

/// The stored adders' input lever positions. The fixtures' interface files
/// list only outputs; these come from the producing runs' `interface.json`
/// (`target/alu-display/adder-2-large-smallbeam`, `target/alu-display/adder-8`,
/// whose `adder.nbt` are byte-identical to the fixtures).
fn adder_inputs(width: usize) -> Vec<(&'static str, [usize; 3])> {
    if width == 2 {
        vec![
            ("a_0", [3, 4, 4]),
            ("a_1", [25, 4, 4]),
            ("b_0", [3, 6, 4]),
            ("b_1", [25, 6, 4]),
        ]
    } else {
        vec![
            ("a_0", [3, 7, 4]),
            ("a_1", [3, 17, 4]),
            ("a_2", [16, 35, 4]),
            ("a_3", [3, 65, 4]),
            ("a_4", [16, 83, 4]),
            ("a_5", [3, 113, 4]),
            ("a_6", [16, 131, 4]),
            ("a_7", [3, 161, 4]),
            ("b_0", [3, 5, 4]),
            ("b_1", [3, 15, 4]),
            ("b_2", [16, 33, 4]),
            ("b_3", [3, 63, 4]),
            ("b_4", [16, 81, 4]),
            ("b_5", [3, 111, 4]),
            ("b_6", [16, 129, 4]),
            ("b_7", [3, 159, 4]),
        ]
    }
}

fn adder(width: usize) -> eyre::Result<Circuit> {
    let stem = if width == 2 {
        "alu-display-adder2-verified-73x10x9"
    } else {
        "alu-display-adder8-verified"
    };
    let ins = adder_inputs(width)
        .into_iter()
        .map(|(n, p)| (n.to_owned(), p))
        .collect();
    adder_from(format!("adder{width}"), stem, width, Some(ins))
}

/// The `adder_nbt --exact-chain` adders (`docs/carry_tiles.md`): the same
/// `adder_nbt` protocol (2 bit: all ordered pairs; 4 bit: all 256 inputs as
/// fresh static cases and as one walk; 8 bit: the 289-case list), levers from
/// the fixture's own `outputs.json`.
fn adder_chain(width: usize) -> eyre::Result<Circuit> {
    adder_from(
        format!("adder{width}x"),
        &format!("alu-display-adder{width}-exact-chain"),
        width,
        None,
    )
}

fn adder_from(
    name: String,
    stem: &str,
    width: usize,
    ins: Option<Vec<(String, [usize; 3])>>,
) -> eyre::Result<Circuit> {
    let dir = root().join("test/alu_display/nbt");
    let world = load_nbt(&dir.join(format!("{stem}.nbt")))?;
    let (listed, outputs) = pins(&dir.join(format!("{stem}.outputs.json")))?;
    let ins = ins.unwrap_or_else(|| {
        listed
            .into_iter()
            .map(|(n, p)| (n, [p.0, p.1, p.2]))
            .collect()
    });
    eyre::ensure!(ins.len() == 2 * width, "{stem}: {} inputs", ins.len());
    for (n, p) in &ins {
        let b = world[Position(p[0], p[1], p[2])];
        eyre::ensure!(b.kind.is_switch(), "{stem}: input {n} is not a lever");
    }
    let raw = adder_cases(width);
    let cases = raw
        .iter()
        .map(|&(a, b)| {
            ins.iter().enumerate().fold(0u64, |acc, (i, (n, _))| {
                let bit = if let Some(k) = suffix(n, "a") {
                    a >> k & 1
                } else {
                    b >> suffix(n, "b").unwrap() & 1
                };
                acc | ((bit as u64) << i)
            })
        })
        .collect();
    let expected = raw
        .iter()
        .map(|&(a, b)| {
            outputs.iter().enumerate().fold(0u64, |acc, (j, (n, _))| {
                acc | ((((a + b) >> suffix(n, "sum").unwrap()) & 1) as u64) << j
            })
        })
        .collect();
    let (transitions, protocol) = if width <= 2 {
        (
            Transitions::PairsContinuous,
            "adder_nbt verify (2 bit): 16 fresh static cases + all 256 ordered transitions \
             (61 idle cycles), integer oracle a+b, torch burnout after every drive",
        )
    } else if width <= 4 {
        (
            Transitions::Walk,
            "adder_nbt verify (4 bit): all 256 inputs as fresh static cases + the same 256 as \
             one continuous walk (61 idle cycles), integer oracle a+b, torch burnout after \
             every drive",
        )
    } else {
        (
            Transitions::Walk,
            "adder_nbt verify (8 bit): 289 fresh static cases (33 directed + 256 seeded random) \
             + the same 289 as one continuous walk (61 idle cycles), integer oracle a+b, torch \
             burnout after every drive",
        )
    };
    Ok(Circuit {
        name,
        source: format!("test/alu_display/nbt/{stem}.nbt"),
        world,
        input_names: ins.iter().map(|(n, _)| n.to_string()).collect(),
        inputs: ins
            .iter()
            .map(|(_, p)| vec![Position(p[0], p[1], p[2])])
            .collect(),
        outputs,
        cases,
        expected,
        transitions,
        fresh_settled: true,
        idle_before_static: false,
        idle: 61,
        max_cycles: 4096,
        max_events: 2_000_000,
        protocol: protocol.into(),
    })
}

/// The adder with every input pair as a static case (a check beyond the
/// original protocol, for `RL_EXHAUSTIVE`).
fn adder_all_cases(c: &Circuit) -> Option<Circuit> {
    let width = c.adder_width()?;
    let mut all = c.clone();
    all.cases.clear();
    all.expected.clear();
    for a in 0..1usize << width {
        for b in 0..1usize << width {
            let (case, want) = c.operand_words(a, b);
            all.cases.push(case);
            all.expected.push(want);
        }
    }
    Some(all)
}

/// An RCELL full adder: the stored NBT, the cell's input contacts and outputs,
/// every input row fresh, and every ordered transition from a fresh settle
/// (`PhysicalCellDocument::{verify, settled_transition_failure}`). Probes are
/// internal diagnostics and are not part of the interface (see the doc).
fn rcell(stem: &str) -> eyre::Result<Circuit> {
    let text = std::fs::read_to_string(root().join(format!("test/{stem}.rcell")))?;
    let doc: PhysicalCellDocument = text.parse()?;
    let build = doc.build()?;
    let world = load_nbt(&root().join(format!("test/{stem}.nbt")))?;
    let names = build.inputs.keys().cloned().collect::<Vec<_>>();
    let outputs = build
        .outputs
        .iter()
        .map(|(n, p)| (n.clone(), *p))
        .collect::<Vec<_>>();
    let out_names = outputs
        .iter()
        .map(|(n, _)| n.clone())
        .collect::<BTreeSet<_>>();
    let graph = LogicGraph::from_assignments(
        doc.expectations
            .iter()
            .filter(|e| out_names.contains(&e.output))
            .map(|e| (e.output.clone(), e.expression.clone())),
    )?;
    let truth = graph.truth_table()?;
    let n = names.len();
    let cases = (0..1u64 << n).collect::<Vec<_>>();
    let expected = cases
        .iter()
        .map(|&case| {
            // The truth table indexes by its own input order.
            let mask = truth
                .input_names
                .iter()
                .enumerate()
                .fold(0usize, |m, (k, name)| {
                    let i = names.iter().position(|x| x == name).unwrap();
                    m | (((case >> i) & 1) as usize) << k
                });
            outputs
                .iter()
                .enumerate()
                .fold(0u64, |acc, (j, (name, _))| {
                    acc | (u64::from(truth.output_tables[name][mask]) << j)
                })
        })
        .collect();
    // The stored NBT must be the cell as built.
    for (p, b) in build.world.iter_block() {
        eyre::ensure!(
            world[p].kind.name() == b.kind.name(),
            "{stem}: NBT differs from the RCELL at {p:?}"
        );
    }
    Ok(Circuit {
        name: stem.to_owned(),
        source: format!("test/{stem}.nbt"),
        world,
        input_names: names.clone(),
        inputs: names
            .iter()
            .map(|k| build.input_contacts[k].clone())
            .collect(),
        outputs,
        cases,
        expected,
        transitions: Transitions::PairsFresh,
        fresh_settled: doc.settled_start,
        idle_before_static: false,
        idle: MANUAL_INPUT_IDLE_CYCLES,
        max_cycles: 256,
        max_events: 50_000,
        protocol: "RCELL verify: every input row fresh + every ordered transition from a fresh \
                   settle (MANUAL_INPUT_IDLE_CYCLES idle), outputs and torch burnout after every \
                   drive; probes dropped"
            .into(),
    })
}

/// `name`, or `name@pruned`: the same circuit and protocol started from track
/// 1's greedy single-block deletion (`target/census/pruned/<stem>-pruned.nbt`).
pub(crate) fn circuit(name: &str) -> eyre::Result<Circuit> {
    let (base, pruned) = match name.strip_suffix("@pruned") {
        Some(b) => (b, true),
        None => (name, false),
    };
    let mut c = circuit_inner(base)?;
    c.name = name.to_owned();
    if pruned {
        let stem = Path::new(&c.source)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let rel = format!("target/census/pruned/{stem}-pruned.nbt");
        let back = load_nbt(&root().join(&rel))?;
        let mut w = World3D::new(c.world.size);
        for (p, b) in back.iter_block() {
            eyre::ensure!(in_bounds(&w, p), "{rel}: block outside the source box");
            w[p] = b;
        }
        c.world = w;
        c.source = rel;
    }
    Ok(c)
}

fn circuit_inner(name: &str) -> eyre::Result<Circuit> {
    match name {
        "adder2" => adder(2),
        "adder8" => adder(8),
        "adder2x" => adder_chain(2),
        "adder4x" => adder_chain(4),
        "adder8x" => adder_chain(8),
        "fa13x9" => rcell("full-adder-2x13x9"),
        "fa-baseline" => rcell("full-adder-baseline"),
        "fa-right" => rcell("full-adder-right-inputs-2x14x10"),
        "fa-exopt" => rcell("full-adder-exact-optimized-2x8x8"),
        "fa-ex13x7" => rcell("full-adder-exact-2x13x7"),
        "dec-native" => decoder("alu-display-decoder-native-exact"),
        "dec-matrix" => decoder("alu-display-decoder-matrix"),
        "dec-whole-exact" => decoder("alu-display-decoder-whole-exact"),
        "dec-digit" => decoder("alu-display-decoder-digit-verified"),
        "dec-voxel" => decoder("alu-display-decoder-whole-voxel-sat"),
        "dec-coord" => decoder("alu-display-decoder-coordinates-4537"),
        _ => eyre::bail!("unknown circuit {name}"),
    }
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fail {
    Settle,
    Static(usize),
    /// Ordered pair of case indices (or a walk position `(i, i)`).
    Transition(usize, usize),
    /// Index into ADDER8_REGRESSIONS, independent of the static case array.
    AdderPair(usize),
    /// An operand transition `(a, b) -> (a', b')` of an adder that failed in
    /// a random walk or as a remembered killer pair.
    Walk((usize, usize), (usize, usize)),
}

/// A failing drive of a random operand walk: the operands driven before it on
/// the same simulator (`None` at a walk's first drive) and at the drive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct WalkFail {
    pub walk: usize,
    pub step: usize,
    pub prev: Option<(usize, usize)>,
    pub cur: (usize, usize),
    /// The layout did not settle from the all-off state.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub settle: bool,
}

/// How a walk draws its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum WalkKind {
    /// Both operands uniform (the fixture gate's `sampled_walks`).
    Uniform,
    /// Carry-structured operands: all bits generate/kill `(x, x)`, all bits
    /// propagate `(x, !x)`, a propagate chain broken at one bit, a propagate
    /// run above or below generate/kill bits, and uniform pairs. The known
    /// burnouts sit in transitions between such words (ripple glitch trains
    /// through a long propagate chain), where uniform pairs rarely land.
    Stress,
}

impl WalkKind {
    /// The operands of one drive: two numbers from `rng`, a third for the
    /// class of a `Stress` drive.
    fn draw(self, rng: &mut StdRng, width: usize) -> (usize, usize) {
        let n = 1usize << width;
        let mask = n - 1;
        let (x, y) = (rng.gen_range(0..n), rng.gen_range(0..n));
        match self {
            WalkKind::Uniform => (x, y),
            WalkKind::Stress => {
                let k = y % width;
                match rng.gen_range(0..16usize) {
                    0..=4 => (x, x),
                    5..=9 => (x, x ^ mask),
                    10 | 11 => (x, x ^ mask ^ (1 << k)),
                    12 => (x, x ^ (mask >> k)),
                    13 => (x, x ^ (mask << k & mask)),
                    _ => (x, y),
                }
            }
        }
    }
}

/// Cycles of the simulator's torch burnout window and the toggles inside it
/// that burn a torch out (`TORCH_BURNOUT_WINDOW_CYCLES`,
/// `TORCH_BURNOUT_TOGGLE_LIMIT` in `world/simulator.rs`, private there).
const BURNOUT_WINDOW: usize = 60;
const BURNOUT_TOGGLES: usize = 8;

/// The random walks of one acceptance or deep check: `walks` simulators,
/// walk `k` seeded with `seed + k`, `uniform` and `stress` drives per walk.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct WalkPlan {
    pub seed: u64,
    pub walks: usize,
    pub uniform: usize,
    pub stress: usize,
}

impl WalkPlan {
    /// `uniform` and `stress` drives in total, split over `walks` simulators.
    fn split(seed: u64, walks: usize, uniform: usize, stress: usize) -> Option<Self> {
        let walks = walks.max(1);
        (uniform + stress > 0).then(|| Self {
            seed,
            walks,
            uniform: uniform.div_ceil(walks),
            stress: stress.div_ceil(walks),
        })
    }

    fn json(&self) -> serde_json::Value {
        json!({"seed_hex": format!("{:016x}", self.seed), "walks": self.walks,
               "uniform_per_walk": self.uniform, "stress_per_walk": self.stress})
    }
}

impl Circuit {
    fn fresh(&self, world: &World) -> Option<Simulator> {
        if self.fresh_settled {
            Simulator::from_settled_with_limits_and_trace(
                world,
                self.max_cycles,
                self.max_events,
                0,
            )
            .ok()
        } else {
            Simulator::from_with_limits_and_trace(world, self.max_cycles, self.max_events, 0).ok()
        }
    }

    fn drive(&self, sim: &mut Simulator, case: usize) -> bool {
        self.drive_word(sim, self.cases[case])
    }

    fn drive_word(&self, sim: &mut Simulator, v: u64) -> bool {
        let states = self
            .inputs
            .iter()
            .enumerate()
            .flat_map(|(i, ps)| ps.iter().map(move |p| (*p, (v >> i) & 1 == 1)))
            .collect();
        sim.drive_inputs_with_limits(states, self.max_cycles, self.max_events)
            .is_ok()
    }

    fn outputs_ok(&self, sim: &Simulator, case: usize, torches: &[Position]) -> bool {
        self.word_ok(sim, self.expected[case], torches)
    }

    fn word_ok(&self, sim: &Simulator, want: u64, torches: &[Position]) -> bool {
        self.outputs
            .iter()
            .enumerate()
            .all(|(j, (_, p))| sim.world()[*p].kind.is_powered() == ((want >> j) & 1 == 1))
            && !torches.iter().any(|p| sim.is_torch_burned_out(*p))
    }

    fn step(&self, sim: &mut Simulator, case: usize, torches: &[Position]) -> bool {
        sim.advance_idle_cycles(self.idle).is_ok()
            && self.drive(sim, case)
            && self.outputs_ok(sim, case, torches)
    }

    fn static_case(&self, world: &World, case: usize, torches: &[Position]) -> bool {
        let Some(mut sim) = self.fresh(world) else {
            return false;
        };
        if self.idle_before_static {
            self.step(&mut sim, case, torches)
        } else {
            self.drive(&mut sim, case) && self.outputs_ok(&sim, case, torches)
        }
    }

    /// One isolated transition (fresh simulator): a filter only.
    fn pair(&self, world: &World, from: usize, to: usize, torches: &[Position]) -> bool {
        let Some(mut sim) = self.fresh(world) else {
            return false;
        };
        if self.idle_before_static {
            self.step(&mut sim, from, torches) && self.step(&mut sim, to, torches)
        } else {
            self.drive(&mut sim, from)
                && self.outputs_ok(&sim, from, torches)
                && self.step(&mut sim, to, torches)
        }
    }

    /// The transition part of the original protocol, in its order.
    fn transitions(&self, world: &World, torches: &[Position]) -> Result<(), Fail> {
        let n = self.cases.len();
        match self.transitions {
            Transitions::PairsContinuous => {
                let mut sim = self.fresh(world).ok_or(Fail::Settle)?;
                for from in 0..n {
                    for to in 0..n {
                        if !self.step(&mut sim, from, torches) || !self.step(&mut sim, to, torches)
                        {
                            return Err(Fail::Transition(from, to));
                        }
                    }
                }
            }
            Transitions::Walk => {
                let mut sim = self.fresh(world).ok_or(Fail::Settle)?;
                for i in 0..n {
                    if !self.step(&mut sim, i, torches) {
                        return Err(Fail::Transition(i, i));
                    }
                }
            }
            Transitions::PairsFresh => {
                let bad = (0..n * n)
                    .into_par_iter()
                    .find_first(|&k| !self.pair(world, k / n, k % n, torches));
                if let Some(k) = bad {
                    return Err(Fail::Transition(k / n, k % n));
                }
            }
        }
        Ok(())
    }

    /// Input word and expected output word of the adder for operands `a`, `b`.
    fn operand_words(&self, a: usize, b: usize) -> (u64, u64) {
        let word = self
            .input_names
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, n)| {
                let bit = match suffix(n, "a") {
                    Some(k) => a >> k & 1,
                    None => b >> suffix(n, "b").unwrap() & 1,
                };
                acc | ((bit as u64) << i)
            });
        let want = self
            .outputs
            .iter()
            .enumerate()
            .fold(0u64, |acc, (j, (n, _))| {
                acc | ((((a + b) >> suffix(n, "sum").unwrap()) & 1) as u64) << j
            });
        (word, want)
    }

    /// One isolated operand transition on a fresh simulator: drive `prev`,
    /// check, idle, drive `cur`, check.
    fn operand_pair(
        &self,
        world: &World,
        torches: &[Position],
        prev: (usize, usize),
        cur: (usize, usize),
    ) -> bool {
        let Some(mut sim) = self.fresh(world) else {
            return false;
        };
        let (w0, e0) = self.operand_words(prev.0, prev.1);
        let (w1, e1) = self.operand_words(cur.0, cur.1);
        self.drive_word(&mut sim, w0)
            && self.word_ok(&sim, e0, torches)
            && sim.advance_idle_cycles(self.idle).is_ok()
            && self.drive_word(&mut sim, w1)
            && self.word_ok(&sim, e1, torches)
    }

    /// Operand width of an adder (inputs `a_i`/`b_i`, outputs `sum_j`): the
    /// circuits whose oracle is known for every input word.
    pub(crate) fn adder_width(&self) -> Option<usize> {
        let width = self.input_names.len() / 2;
        (self.name.starts_with("adder") && (1..=8).contains(&width)).then_some(width)
    }

    /// Seeded continuous operand walks beyond the original protocol (adders
    /// only). Every drive is the original walk's step: idle, drive, sum and
    /// torch burnout. Walk `k` uses `StdRng` seeded with `seed + k` and draws
    /// two numbers per drive, so its operands do not depend on scheduling.
    /// With `all`, a failing walk continues on a fresh simulator and every
    /// failure is returned; otherwise the first failure of the lowest failing
    /// walk is returned alone.
    pub(crate) fn operand_walks(
        &self,
        world: &World,
        seed: u64,
        walks: usize,
        steps: usize,
        kind: WalkKind,
        all: bool,
    ) -> Vec<WalkFail> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let Some(width) = self.adder_width() else {
            return Vec::new();
        };
        let torches = torch_positions(world);
        let torches = &torches;
        let lowest = AtomicUsize::new(usize::MAX);
        let lowest = &lowest;
        let mut fails = (0..walks)
            .into_par_iter()
            .flat_map_iter(move |walk| {
                let mut out = Vec::new();
                let mut rng = StdRng::seed_from_u64(seed.wrapping_add(walk as u64));
                let Some(mut sim) = self.fresh(world) else {
                    lowest.fetch_min(walk, Ordering::Relaxed);
                    out.push(WalkFail {
                        walk,
                        step: 0,
                        prev: None,
                        cur: (0, 0),
                        settle: true,
                    });
                    return out;
                };
                let mut prev = None;
                for step in 0..steps {
                    if !all && lowest.load(Ordering::Relaxed) < walk {
                        break;
                    }
                    let cur = kind.draw(&mut rng, width);
                    let (word, want) = self.operand_words(cur.0, cur.1);
                    if sim.advance_idle_cycles(self.idle).is_ok()
                        && self.drive_word(&mut sim, word)
                        && self.word_ok(&sim, want, torches)
                    {
                        prev = Some(cur);
                        continue;
                    }
                    out.push(WalkFail {
                        walk,
                        step,
                        prev,
                        cur,
                        settle: false,
                    });
                    if !all {
                        lowest.fetch_min(walk, Ordering::Relaxed);
                        break;
                    }
                    prev = None;
                    match self.fresh(world) {
                        Some(s) => sim = s,
                        None => break,
                    }
                }
                out
            })
            .collect::<Vec<_>>();
        fails.sort_by_key(|f| (f.walk, f.step));
        if !all {
            fails.truncate(1);
        }
        fails
    }

    /// How close the walks of `operand_walks` come to torch burnout: for
    /// every drive, the most state changes of one torch inside any burnout
    /// window, as seen in the simulator trace (the lit state before each
    /// event aimed at the torch). Returns the histogram over passing drives,
    /// index = that maximum (capped at `BURNOUT_TOGGLES`), and after it one
    /// more entry, the number of failing drives (wrong sum or a burned
    /// torch). This is an indicator, not the simulator's own count: its
    /// toggle history is private, and passing drives are seen at the cap, so
    /// the trace sees changes the burnout rule does not count. Several times
    /// slower than `operand_walks` (the trace formats every event).
    pub(crate) fn walk_margins(
        &self,
        world: &World,
        seed: u64,
        walks: usize,
        steps: usize,
        kind: WalkKind,
    ) -> Vec<usize> {
        let Some(width) = self.adder_width() else {
            return Vec::new();
        };
        let torches = torch_positions(world);
        let torches = &torches;
        let is_torch = torches
            .iter()
            .map(|p| [p.0, p.1, p.2])
            .collect::<HashSet<_>>();
        let is_torch = &is_torch;
        (0..walks)
            .into_par_iter()
            .map(move |walk| {
                let mut hist = vec![0usize; BURNOUT_TOGGLES + 2];
                let mut rng = StdRng::seed_from_u64(seed.wrapping_add(walk as u64));
                let Some(mut sim) = self.fresh(world) else {
                    hist[BURNOUT_TOGGLES + 1] += steps;
                    return hist;
                };
                sim.set_trace_limit(usize::MAX / 2);
                for _ in 0..steps {
                    let cur = kind.draw(&mut rng, width);
                    let (word, want) = self.operand_words(cur.0, cur.1);
                    sim.clear_trace();
                    let ok = sim.advance_idle_cycles(self.idle).is_ok()
                        && self.drive_word(&mut sim, word)
                        && self.word_ok(&sim, want, torches);
                    if !ok {
                        hist[BURNOUT_TOGGLES + 1] += 1;
                        match self.fresh(world) {
                            Some(s) => sim = s,
                            None => break,
                        }
                        sim.set_trace_limit(usize::MAX / 2);
                        continue;
                    }
                    // Every toggle of a torch happens in an event aimed at
                    // it, so consecutive sightings see every state.
                    let mut seen: HashMap<[usize; 3], (bool, Vec<usize>)> = HashMap::new();
                    for e in sim.trace() {
                        if !is_torch.contains(&e.target_position) {
                            continue;
                        }
                        let lit = e.block_before.contains("is_on: true");
                        let entry = seen
                            .entry(e.target_position)
                            .or_insert_with(|| (lit, Vec::new()));
                        if entry.0 != lit {
                            entry.0 = lit;
                            entry.1.push(e.cycle);
                        }
                    }
                    let mut most = 0;
                    for (p, (lit, cycles)) in &mut seen {
                        let end = sim.world()[Position(p[0], p[1], p[2])].kind.is_powered();
                        if *lit != end {
                            cycles.push(sim.trace().last().map_or(0, |e| e.cycle));
                        }
                        for i in 0..cycles.len() {
                            let n = cycles[i..]
                                .iter()
                                .take_while(|c| **c - cycles[i] <= BURNOUT_WINDOW)
                                .count();
                            most = most.max(n);
                        }
                    }
                    hist[most.min(BURNOUT_TOGGLES)] += 1;
                }
                hist
            })
            .reduce(
                || vec![0usize; BURNOUT_TOGGLES + 2],
                |a, b| a.iter().zip(&b).map(|(x, y)| x + y).collect(),
            )
    }

    /// The additional acceptance check of the adders: the remembered killer
    /// pairs as isolated transitions, then the plan's stress and uniform
    /// walks. `Ok` for every other circuit.
    fn walk_gate(
        &self,
        world: &World,
        pairs: &[((usize, usize), (usize, usize))],
        plan: Option<&WalkPlan>,
    ) -> Result<(), Fail> {
        if self.adder_width().is_none() {
            return Ok(());
        }
        let torches = torch_positions(world);
        let bad = pairs
            .par_iter()
            .find_first(|&&(prev, cur)| !self.operand_pair(world, &torches, prev, cur));
        if let Some(&(prev, cur)) = bad {
            return Err(Fail::Walk(prev, cur));
        }
        let Some(plan) = plan else {
            return Ok(());
        };
        for (kind, steps, seed) in [
            (WalkKind::Stress, plan.stress, plan.seed ^ 0x5745_5353),
            (WalkKind::Uniform, plan.uniform, plan.seed),
        ] {
            if steps == 0 {
                continue;
            }
            if let Some(f) = self
                .operand_walks(world, seed, plan.walks, steps, kind, false)
                .first()
            {
                if f.settle {
                    return Err(Fail::Settle);
                }
                return Err(Fail::Walk(f.prev.unwrap_or((0, 0)), f.cur));
            }
        }
        Ok(())
    }

    fn adder8_regressions(&self, world: &World, torches: &[Position]) -> Result<(), Fail> {
        if self.name.starts_with("adder8") {
            for (i, &(prev, cur)) in ADDER8_REGRESSIONS.iter().enumerate() {
                if !self.operand_pair(world, torches, prev, cur) {
                    return Err(Fail::AdderPair(i));
                }
            }
        }
        Ok(())
    }

    /// Original protocol plus isolated regressions on the eight-bit adder.
    pub(crate) fn full(&self, world: &World) -> Result<(), Fail> {
        let torches = torch_positions(world);
        let bad = (0..self.cases.len())
            .into_par_iter()
            .find_first(|&c| !self.static_case(world, c, &torches));
        if let Some(c) = bad {
            return Err(Fail::Static(c));
        }
        self.transitions(world, &torches)?;
        self.adder8_regressions(world, &torches)
    }

    fn base_unsupported(&self) -> HashSet<Position> {
        self.world
            .iter_block()
            .into_iter()
            .filter(|(p, _)| unsupported(&self.world, *p))
            .map(|(p, _)| p)
            .collect()
    }

    fn protected(&self) -> HashSet<Position> {
        let mut set = HashSet::new();
        for ps in &self.inputs {
            for p in ps {
                set.insert(*p);
                let b = self.world[*p];
                if b.kind.is_switch() {
                    if let Some(s) = p.walk(b.direction) {
                        set.insert(s);
                    }
                }
            }
        }
        for (_, p) in &self.outputs {
            set.insert(*p);
        }
        set
    }
}

fn torch_positions(world: &World) -> Vec<Position> {
    world
        .blocks
        .iter()
        .filter(|(_, b)| b.kind.is_torch())
        .map(|(p, _)| *p)
        .collect()
}

/// Bytes of the world as NBT, and the world read back from them.
fn roundtrip(world: &World3D) -> eyre::Result<(Vec<u8>, World)> {
    let bytes = world.to_nbt().to_gzip_bytes()?;
    let back = NBTRoot::from_nbt_bytes(&bytes)?.to_world();
    Ok((bytes, back))
}

// ---------------------------------------------------------------------------
// Physical support
// ---------------------------------------------------------------------------

fn in_bounds(w: &World3D, p: Position) -> bool {
    w.size.bound_on(p)
}

fn at(w: &World3D, p: Position) -> Block {
    if in_bounds(w, p) {
        w[p]
    } else {
        Block::default()
    }
}

/// Dust and repeaters need a solid below; torches and levers need a solid on
/// the side they attach to.
fn unsupported(w: &World3D, p: Position) -> bool {
    let b = at(w, p);
    match b.kind {
        BlockKind::Redstone { .. } | BlockKind::Repeater { .. } => {
            p.down().is_none_or(|d| !at(w, d).kind.is_cobble())
        }
        BlockKind::Torch { .. } | BlockKind::Switch { .. } => p
            .walk(b.direction)
            .is_none_or(|s| s == p || !at(w, s).kind.is_cobble()),
        _ => false,
    }
}

fn neighbours6(p: Position) -> Vec<Position> {
    let mut v = vec![
        Position(p.0 + 1, p.1, p.2),
        Position(p.0, p.1 + 1, p.2),
        p.up(),
    ];
    if p.0 > 0 {
        v.push(Position(p.0 - 1, p.1, p.2));
    }
    if p.1 > 0 {
        v.push(Position(p.0, p.1 - 1, p.2));
    }
    if p.2 > 0 {
        v.push(Position(p.0, p.1, p.2 - 1));
    }
    v
}

/// Blocks that rest on or hang from `p`.
fn dependents(w: &World3D, p: Position) -> Vec<Position> {
    if !at(w, p).kind.is_cobble() {
        return Vec::new();
    }
    neighbours6(p)
        .into_iter()
        .filter(|&q| {
            let b = at(w, q);
            match b.kind {
                BlockKind::Redstone { .. } | BlockKind::Repeater { .. } => q.down() == Some(p),
                BlockKind::Torch { .. } | BlockKind::Switch { .. } => {
                    q.walk(b.direction) == Some(p)
                }
                _ => false,
            }
        })
        .collect()
}

fn dust_block() -> Block {
    Block {
        kind: BlockKind::Redstone {
            on_count: 0,
            state: 0,
            strength: 0,
        },
        direction: Direction::None,
    }
}

fn cobble_block() -> Block {
    Block {
        kind: BlockKind::Cobble {
            on_count: 0,
            on_base_count: 0,
        },
        direction: Direction::None,
    }
}

fn bbox(w: &World3D) -> [usize; 3] {
    let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
    for (p, _) in w.iter_block() {
        let q = [p.0, p.1, p.2];
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    if lo[0] == usize::MAX {
        return [0; 3];
    }
    [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1]
}

// ---------------------------------------------------------------------------
// `Spec` membership facts (docs/spec_relations.md): support, lever mounts,
// `GateAcyclic`
// ---------------------------------------------------------------------------

fn dir_code(d: Direction) -> Option<u8> {
    Some(match d {
        Direction::East => 0,
        Direction::West => 1,
        Direction::North => 2,
        Direction::South => 3,
        Direction::Top => 4,
        Direction::Bottom => 5,
        Direction::None => return None,
    })
}

/// The world as a `survivor_embed::Grid` (cell types and attachment/read
/// directions; classes are not needed for the stage function).
fn grid_of(w: &World3D) -> Option<super::survivor_embed::Grid> {
    use super::survivor_embed::{Cell, Grid, Ty};
    let s = w.size;
    let mut g = Grid::new([s.0 as i32, s.1 as i32, s.2 as i32]);
    for (p, b) in w.iter_block() {
        let (ty, dir) = match b.kind {
            BlockKind::Cobble { .. } => (Ty::Solid, 0),
            BlockKind::Redstone { .. } => (Ty::Dust, 0),
            BlockKind::Torch { .. } => (Ty::Torch, dir_code(b.direction)?),
            BlockKind::Repeater { .. } => (Ty::Rep, dir_code(b.direction)?),
            BlockKind::Switch { .. } => (Ty::Lever, dir_code(b.direction)?),
            _ => return None,
        };
        let i = p.0 + s.0 * (p.1 + s.1 * p.2);
        g.cells[i] = Some(Cell {
            ty,
            dir,
            c: 0,
            h: 0,
        });
    }
    Some(g)
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct SpecFacts {
    blocks: usize,
    /// Dust/repeaters without a solid below, torches without a solid on
    /// their attachment side (levers excluded).
    unsupported_signal: usize,
    /// Levers whose attachment side is not a solid block.
    unmounted_levers: usize,
    /// A `GateAcyclic` stage function exists (`survivor_embed::Grid::stages`,
    /// Lean `FeedsStaged ∧ TorchStaged`).
    gate_acyclic: Option<bool>,
}

pub(crate) fn spec_facts(w: &World3D) -> SpecFacts {
    let mut unsupported_signal = 0;
    let mut unmounted_levers = 0;
    for (p, b) in w.iter_block() {
        if unsupported(w, p) {
            if b.kind.is_switch() {
                unmounted_levers += 1;
            } else {
                unsupported_signal += 1;
            }
        }
    }
    SpecFacts {
        blocks: w.iter_block().len(),
        unsupported_signal,
        unmounted_levers,
        gate_acyclic: grid_of(w).map(|g| g.stages().is_some()),
    }
}

/// Mount every unmounted lever on a solid block: re-attach it to an adjacent
/// solid, or to a new solid in an adjacent air cell, keeping the first choice
/// (existing solids first) under which the full protocol still passes.
/// Returns the repaired circuit and the number of blocks added.
pub(crate) fn mount_levers(c: &Circuit) -> eyre::Result<Option<(Circuit, usize)>> {
    let mut cur = c.clone();
    let mut added = 0;
    let levers = cur
        .inputs
        .iter()
        .flatten()
        .copied()
        .filter(|p| at(&cur.world, *p).kind.is_switch() && unsupported(&cur.world, *p))
        .collect::<Vec<_>>();
    for p in levers {
        let lever = at(&cur.world, p);
        let mut options = Vec::new();
        for d in [
            Direction::Bottom,
            Direction::East,
            Direction::West,
            Direction::North,
            Direction::South,
        ] {
            let Some(s) = p.walk(d) else { continue };
            if !in_bounds(&cur.world, s) {
                continue;
            }
            let k = at(&cur.world, s).kind;
            if k.is_cobble() {
                options.push((0, d, s));
            } else if k.is_air() {
                options.push((1, d, s));
            }
        }
        options.sort_by_key(|o| o.0);
        let mut done = false;
        for (cost, d, s) in options {
            let mut next = cur.clone();
            next.world[p] = Block {
                kind: lever.kind,
                direction: d,
            };
            if cost == 1 {
                next.world[s] = cobble_block();
            }
            let (_, back) = roundtrip(&next.world)?;
            if next.full(&back).is_ok() {
                cur = next;
                added += cost;
                done = true;
                break;
            }
        }
        if !done {
            return Ok(None);
        }
    }
    Ok(Some((cur, added)))
}

// ---------------------------------------------------------------------------
// Moves
// ---------------------------------------------------------------------------

pub(crate) const MOVE_KINDS: [&str; 10] = [
    "remove",
    "cascade",
    "run",
    "reroute",
    "window",
    "window_sub",
    "steiner",
    "slice",
    "shift",
    "fold",
];
const SHIFT: usize = 8;
const FOLD: usize = 9;

#[derive(Clone, Debug)]
pub(crate) struct Move {
    kind: usize,
    edits: Vec<(Position, Block)>,
    before: Vec<(Position, Block)>,
    /// Slice deletion `(axis, k, incumbent version)` instead of edits.
    slice: Option<(Cut, u64)>,
    /// Blocks in the deleted plane (slice moves only).
    slice_gain: isize,
    /// Interface cells the move relocates (`shift`): old and new position.
    pins: Vec<(Position, Position)>,
    /// What produced the move (`shift`: axis, direction, rule set, scope).
    note: String,
}

impl Move {
    fn new(kind: usize, w: &World3D, edits: Vec<(Position, Block)>) -> Self {
        let before = edits.iter().map(|(p, _)| (*p, at(w, *p))).collect();
        Move {
            kind,
            edits,
            before,
            slice: None,
            slice_gain: 0,
            pins: Vec::new(),
            note: String::new(),
        }
    }

    fn gain(&self) -> isize {
        if self.slice.is_some() {
            return self.slice_gain;
        }
        let removed = self.before.iter().filter(|(_, b)| !b.kind.is_air()).count() as isize;
        let added = self.edits.iter().filter(|(_, b)| !b.kind.is_air()).count() as isize;
        removed - added
    }

    fn fresh_on(&self, w: &World3D) -> bool {
        self.before.iter().all(|(p, b)| at(w, *p) == *b)
    }

    fn apply(&self, w: &World3D) -> World3D {
        let mut out = w.clone();
        for (p, b) in &self.edits {
            out[*p] = *b;
        }
        out
    }

    fn key(&self) -> Vec<(usize, usize, usize, String)> {
        if let Some((cut, v)) = self.slice {
            let band = cut.band.unwrap_or((9, 0, 0));
            return vec![
                (cut.axis, cut.k, v as usize, format!("slice{}", cut.low)),
                (band.0, band.1, band.2, "band".into()),
            ];
        }
        let mut k = self
            .edits
            .iter()
            .map(|(p, b)| (p.0, p.1, p.2, b.kind.name()))
            .collect::<Vec<_>>();
        k.sort();
        k
    }
}

struct Ctx<'a> {
    w: &'a World3D,
    protected: &'a HashSet<Position>,
    base_unsupported: &'a HashSet<Position>,
}

impl Ctx<'_> {
    fn removable(&self, p: Position) -> bool {
        !self.protected.contains(&p) && !at(self.w, p).kind.is_air()
    }

    /// The edited world adds no unsupported block (relative to the stored
    /// layout's own exceptions).
    fn supported(&self, m: &Move, after: &World3D) -> bool {
        let mut seen = HashSet::new();
        for (p, _) in &m.edits {
            for q in std::iter::once(*p).chain(neighbours6(*p)) {
                if seen.insert(q)
                    && in_bounds(after, q)
                    && unsupported(after, q)
                    && !self.base_unsupported.contains(&q)
                {
                    return false;
                }
            }
        }
        true
    }

    fn remove(&self, p: Position) -> Option<Move> {
        (self.removable(p) && dependents(self.w, p).is_empty())
            .then(|| Move::new(0, self.w, vec![(p, Block::default())]))
    }

    fn cascade_set(&self, p: Position, limit: usize) -> Option<BTreeSet<Position>> {
        let mut set = BTreeSet::new();
        let mut queue = VecDeque::from([p]);
        while let Some(q) = queue.pop_front() {
            if !self.removable(q) {
                return None;
            }
            if set.insert(q) {
                if set.len() > limit {
                    return None;
                }
                queue.extend(dependents(self.w, q));
            }
        }
        Some(set)
    }

    fn cascade(&self, p: Position) -> Option<Move> {
        let set = self.cascade_set(p, 8)?;
        (set.len() >= 2).then(|| {
            Move::new(
                1,
                self.w,
                set.into_iter().map(|q| (q, Block::default())).collect(),
            )
        })
    }

    fn is_wire(&self, p: Position) -> bool {
        matches!(
            at(self.w, p).kind,
            BlockKind::Redstone { .. } | BlockKind::Repeater { .. }
        )
    }

    /// A straight run of dust/repeaters and, optionally, the supports that
    /// carry nothing else.
    fn run(&self, p: Position, dir: Direction, len: usize, supports: bool) -> Option<Move> {
        let mut cells = Vec::new();
        let mut q = p;
        while cells.len() < len && self.is_wire(q) && self.removable(q) {
            cells.push(q);
            q = q.walk(dir)?;
        }
        if cells.len() < 2 {
            return None;
        }
        let mut edits = cells
            .iter()
            .map(|c| (*c, Block::default()))
            .collect::<Vec<_>>();
        if supports {
            let removed = cells.iter().copied().collect::<HashSet<_>>();
            for c in &cells {
                if let Some(d) = c.down() {
                    if self.removable(d)
                        && dependents(self.w, d).iter().all(|x| removed.contains(x))
                    {
                        edits.push((d, Block::default()));
                    }
                }
            }
        }
        Some(Move::new(2, self.w, edits))
    }

    fn is_dust(&self, p: Position) -> bool {
        matches!(at(self.w, p).kind, BlockKind::Redstone { .. })
    }

    /// Wire neighbours of a wire cell: same-plane dust or repeaters (a
    /// repeater only along its axis), and dust one step up or down a stair
    /// that no solid cuts.
    fn wire_nb(&self, q: Position) -> Vec<Position> {
        let b = at(self.w, q);
        if b.kind.is_repeater() {
            return [q.walk(b.direction), q.walk(b.direction.inverse())]
                .into_iter()
                .flatten()
                .filter(|r| in_bounds(self.w, *r) && self.is_wire(*r))
                .collect();
        }
        if !self.is_dust(q) {
            return Vec::new();
        }
        let mut v = Vec::new();
        for r in q.cardinal() {
            if !in_bounds(self.w, r) {
                continue;
            }
            let rb = at(self.w, r);
            if self.is_dust(r)
                || (rb.kind.is_repeater()
                    && (r.walk(rb.direction) == Some(q)
                        || r.walk(rb.direction.inverse()) == Some(q)))
            {
                v.push(r);
                continue;
            }
            let up = r.up();
            if self.is_dust(up) && !at(self.w, q.up()).kind.is_cobble() {
                v.push(up);
            }
            if let Some(dn) = r.down() {
                if self.is_dust(dn) && !rb.kind.is_cobble() {
                    v.push(dn);
                }
            }
        }
        v
    }

    /// The maximal wire path through `p`: dust and repeaters with at most two
    /// wire neighbours, following stairs and repeater axes.
    fn wire_path(&self, p: Position) -> Vec<Position> {
        if !self.is_wire(p) || self.wire_nb(p).len() > 2 {
            return vec![p];
        }
        let mut path = VecDeque::from([p]);
        let mut seen = HashSet::from([p]);
        for front in [true, false] {
            let mut cur = p;
            loop {
                let next = self.wire_nb(cur).into_iter().find(|r| !seen.contains(r));
                let Some(n) = next else { break };
                seen.insert(n);
                if front {
                    path.push_front(n);
                } else {
                    path.push_back(n);
                }
                if self.wire_nb(n).len() > 2 || path.len() > 48 {
                    break;
                }
                cur = n;
            }
        }
        path.into_iter().collect()
    }

    /// Replace the interior of a wire segment by the cheapest dust path (same
    /// plane or stairs) between its two kept ends. A dust cell costs one
    /// block, a new support one more; freed supports can be reused.
    fn reroute(&self, p: Position, rng: &mut StdRng) -> Option<Move> {
        let path = self.wire_path(p);
        if path.len() < 4 {
            return None;
        }
        let span = rng.gen_range(3..=path.len().min(16));
        let i = rng.gen_range(0..=path.len() - span);
        let (a, b) = (path[i], path[i + span - 1]);
        let interior = &path[i + 1..i + span - 1];
        if interior.iter().any(|c| !self.removable(*c)) {
            return None;
        }
        let removed = interior.iter().copied().collect::<HashSet<_>>();
        let freed = interior
            .iter()
            .filter_map(|c| c.down())
            .filter(|d| {
                self.removable(*d) && dependents(self.w, *d).iter().all(|x| removed.contains(x))
            })
            .collect::<HashSet<_>>();
        let old_cost = removed.len() + freed.len();
        let ours = |r: Position| r == a || r == b || removed.contains(&r);
        let lo = (
            a.0.min(b.0).saturating_sub(3),
            a.1.min(b.1).saturating_sub(3),
            a.2.min(b.2).saturating_sub(2),
        );
        let hi = (a.0.max(b.0) + 3, a.1.max(b.1) + 3, a.2.max(b.2) + 2);
        let air_after = |c: Position| at(self.w, c).kind.is_air() || removed.contains(&c);
        // Cost of putting dust at `c`, or `None` when it would touch foreign
        // wiring or lacks room for a support.
        let free = |c: Position| -> Option<usize> {
            if !in_bounds(self.w, c)
                || c.0 < lo.0
                || c.1 < lo.1
                || c.2 < lo.2
                || c.0 > hi.0
                || c.1 > hi.1
                || c.2 > hi.2
                || self.protected.contains(&c)
                || !air_after(c)
            {
                return None;
            }
            for r in c.cardinal() {
                if ours(r) {
                    continue;
                }
                let k = at(self.w, r).kind;
                if !(k.is_air() || k.is_cobble()) {
                    return None;
                }
                for s in [Some(r.up()), r.down()].into_iter().flatten() {
                    if !ours(s) && self.is_dust(s) {
                        return None;
                    }
                }
            }
            let above = at(self.w, c.up()).kind;
            if !(above.is_air() || above.is_cobble() || removed.contains(&c.up())) {
                return None;
            }
            let d = c.down()?;
            let below = at(self.w, d);
            if below.kind.is_cobble() && !removed.contains(&d) {
                Some(1)
            } else if air_after(d) && !self.protected.contains(&d) {
                Some(2)
            } else {
                None
            }
        };
        // Same-plane and stair steps from `c`.
        let steps = |c: Position| -> Vec<Position> {
            let mut v = Vec::new();
            for r in c.cardinal() {
                v.push(r);
                if air_after(c.up()) {
                    v.push(r.up());
                }
                if let Some(dn) = r.down() {
                    if air_after(r) {
                        v.push(dn);
                    }
                }
            }
            v
        };
        let mut dist: HashMap<Position, usize> = HashMap::new();
        let mut prev: HashMap<Position, Position> = HashMap::new();
        let mut heap = std::collections::BinaryHeap::new();
        dist.insert(a, 0);
        heap.push(std::cmp::Reverse((0usize, a.0, a.1, a.2)));
        let mut found = false;
        while let Some(std::cmp::Reverse((d0, x, y, z))) = heap.pop() {
            let c = Position(x, y, z);
            if d0 > *dist.get(&c).unwrap_or(&usize::MAX) {
                continue;
            }
            if d0 >= old_cost {
                break;
            }
            for r in steps(c) {
                if r == b {
                    if c != a {
                        prev.insert(b, c);
                        found = true;
                    }
                    continue;
                }
                if let Some(step) = free(r) {
                    let nd = d0 + step;
                    if nd < old_cost && nd < *dist.get(&r).unwrap_or(&usize::MAX) {
                        dist.insert(r, nd);
                        prev.insert(r, c);
                        heap.push(std::cmp::Reverse((nd, r.0, r.1, r.2)));
                    }
                }
            }
            if found {
                break;
            }
        }
        if !found {
            return None;
        }
        let mut new_path = Vec::new();
        let mut c = prev[&b];
        while c != a {
            new_path.push(c);
            c = prev[&c];
        }
        let new_set = new_path.iter().copied().collect::<HashSet<_>>();
        if new_set == removed {
            return None;
        }
        let mut edits: BTreeMap<Position, Block> = BTreeMap::new();
        for c in &removed {
            edits.insert(*c, Block::default());
        }
        let mut supports_kept = HashSet::new();
        for d in &freed {
            edits.insert(*d, Block::default());
        }
        for c in &new_path {
            edits.insert(*c, dust_block());
            let d = c.down().unwrap();
            if !new_set.contains(&d) {
                if !at(self.w, d).kind.is_cobble() || freed.contains(&d) {
                    edits.insert(d, cobble_block());
                }
                supports_kept.insert(d);
            }
        }
        for d in &supports_kept {
            if at(self.w, *d).kind.is_cobble() {
                edits.remove(d);
            }
        }
        let edits = edits
            .into_iter()
            .filter(|(q, blk)| at(self.w, *q) != *blk)
            .collect::<Vec<_>>();
        let m = Move::new(3, self.w, edits);
        (m.gain() > 0).then_some(m)
    }

    /// Rip-up and reroute of one dust net inside a window: the dust component
    /// through `p` (cells within Chebyshev `radius`), its pins (cells touching
    /// anything outside the component other than their own support) frozen,
    /// every other cell removed with the supports only it used, and the pin
    /// groups reconnected by a greedy Steiner tree of dust paths (same plane
    /// or stairs). Accepted as a candidate only when strictly cheaper.
    fn steiner(&self, p: Position, radius: usize) -> Option<Move> {
        if !self.is_dust(p) {
            return None;
        }
        let inside = |q: &Position| {
            q.0.abs_diff(p.0) <= radius
                && q.1.abs_diff(p.1) <= radius
                && q.2.abs_diff(p.2) <= radius
        };
        // The dust component.
        let mut comp = BTreeSet::from([p]);
        let mut queue = VecDeque::from([p]);
        while let Some(q) = queue.pop_front() {
            for r in self.wire_nb(q) {
                if self.is_dust(r) && inside(&r) && self.removable(r) && comp.insert(r) {
                    if comp.len() > 80 {
                        return None;
                    }
                    queue.push_back(r);
                }
            }
        }
        if comp.len() < 4 {
            return None;
        }
        let supports = comp.iter().filter_map(|c| c.down()).collect::<HashSet<_>>();
        // A neighbour "touches" the net unless it is air, net dust, or a
        // plain support of net dust that carries nothing else.
        let plain_support = |q: Position| {
            supports.contains(&q)
                && at(self.w, q).kind.is_cobble()
                && dependents(self.w, q).iter().all(|x| comp.contains(x))
                && neighbours6(q).into_iter().all(|r| {
                    let k = at(self.w, r).kind;
                    k.is_air() || k.is_cobble() || comp.contains(&r)
                })
        };
        let touches = |c: Position| -> bool {
            let mut around = neighbours6(c);
            for r in c.cardinal() {
                around.push(r.up());
                around.extend(r.down());
            }
            around
                .into_iter()
                .any(|r| !comp.contains(&r) && !at(self.w, r).kind.is_air() && !plain_support(r))
                || !self.wire_nb(c).iter().all(|r| comp.contains(r))
        };
        let pins = comp
            .iter()
            .copied()
            .filter(|c| touches(*c))
            .collect::<BTreeSet<_>>();
        let interior = comp
            .iter()
            .copied()
            .filter(|c| !pins.contains(c))
            .collect::<HashSet<_>>();
        if pins.len() < 2 || interior.len() < 2 {
            return None;
        }
        let freed = interior
            .iter()
            .filter_map(|c| c.down())
            .filter(|d| {
                self.removable(*d)
                    && !pins.iter().any(|x| x.down() == Some(*d))
                    && dependents(self.w, *d).iter().all(|x| interior.contains(x))
            })
            .collect::<HashSet<_>>();
        let old_cost = interior.len() + freed.len();
        // Pin groups: pins adjacent through the original wiring.
        let mut group: HashMap<Position, usize> = HashMap::new();
        let mut groups = 0;
        for &q in &pins {
            if group.contains_key(&q) {
                continue;
            }
            let mut stack = vec![q];
            group.insert(q, groups);
            while let Some(x) = stack.pop() {
                for r in self.wire_nb(x) {
                    if pins.contains(&r) && !group.contains_key(&r) {
                        group.insert(r, groups);
                        stack.push(r);
                    }
                }
            }
            groups += 1;
        }
        if groups < 2 {
            return None;
        }
        let air_after = |c: Position| {
            at(self.w, c).kind.is_air() || interior.contains(&c) || freed.contains(&c)
        };
        let lo = (
            p.0.saturating_sub(radius + 1),
            p.1.saturating_sub(radius + 1),
            p.2.saturating_sub(radius),
        );
        let hi = (p.0 + radius + 1, p.1 + radius + 1, p.2 + radius);
        let mut tree: HashSet<Position> = pins.iter().copied().filter(|q| group[q] == 0).collect();
        let mut connected = HashSet::from([0usize]);
        let mut new_cells: Vec<Position> = Vec::new();
        let mut new_supports: HashSet<Position> = HashSet::new();
        let mut spent = 0usize;
        while connected.len() < groups {
            let ours =
                |r: Position, new_cells: &[Position]| pins.contains(&r) || new_cells.contains(&r);
            let free = |c: Position,
                        new_cells: &[Position],
                        new_supports: &HashSet<Position>|
             -> Option<usize> {
                if !in_bounds(self.w, c)
                    || c.0 < lo.0
                    || c.1 < lo.1
                    || c.2 < lo.2
                    || c.0 > hi.0
                    || c.1 > hi.1
                    || c.2 > hi.2
                    || self.protected.contains(&c)
                    || !air_after(c)
                    || new_cells.contains(&c)
                    || new_supports.contains(&c)
                {
                    return None;
                }
                for r in c.cardinal() {
                    if ours(r, new_cells) {
                        continue;
                    }
                    let k = if interior.contains(&r) {
                        BlockKind::Air
                    } else {
                        at(self.w, r).kind
                    };
                    if !(k.is_air() || k.is_cobble()) {
                        return None;
                    }
                    for s in [Some(r.up()), r.down()].into_iter().flatten() {
                        if !ours(s, new_cells) && !interior.contains(&s) && self.is_dust(s) {
                            return None;
                        }
                    }
                }
                let up = c.up();
                if !(air_after(up) || at(self.w, up).kind.is_cobble()) || new_cells.contains(&up) {
                    return None;
                }
                let d = c.down()?;
                if new_cells.contains(&d) {
                    return None;
                }
                if (at(self.w, d).kind.is_cobble() && !freed.contains(&d))
                    || new_supports.contains(&d)
                {
                    Some(1)
                } else if air_after(d) && !self.protected.contains(&d) {
                    Some(2)
                } else {
                    None
                }
            };
            let steps = |c: Position| -> Vec<Position> {
                let mut v = Vec::new();
                for r in c.cardinal() {
                    v.push(r);
                    if air_after(c.up()) {
                        v.push(r.up());
                    }
                    if let Some(dn) = r.down() {
                        if air_after(r) {
                            v.push(dn);
                        }
                    }
                }
                v
            };
            let budget = old_cost.saturating_sub(spent);
            let mut dist: HashMap<Position, usize> = HashMap::new();
            let mut prev: HashMap<Position, Position> = HashMap::new();
            let mut heap = std::collections::BinaryHeap::new();
            for &t in &tree {
                dist.insert(t, 0);
                heap.push(std::cmp::Reverse((0usize, t.0, t.1, t.2)));
            }
            let mut hit: Option<(Position, Position)> = None;
            'search: while let Some(std::cmp::Reverse((d0, x, y, z))) = heap.pop() {
                let c = Position(x, y, z);
                if d0 > *dist.get(&c).unwrap_or(&usize::MAX) {
                    continue;
                }
                for r in steps(c) {
                    if let Some(g) = group.get(&r) {
                        if !connected.contains(g) {
                            hit = Some((c, r));
                            break 'search;
                        }
                        continue;
                    }
                    if let Some(step) = free(r, &new_cells, &new_supports) {
                        let nd = d0 + step;
                        if nd < budget && nd < *dist.get(&r).unwrap_or(&usize::MAX) {
                            dist.insert(r, nd);
                            prev.insert(r, c);
                            heap.push(std::cmp::Reverse((nd, r.0, r.1, r.2)));
                        }
                    }
                }
            }
            let (mut c, target) = hit?;
            let g = group[&target];
            spent += dist[&c];
            while !tree.contains(&c) {
                new_cells.push(c);
                let d = c.down().unwrap();
                if !(at(self.w, d).kind.is_cobble() && !freed.contains(&d)) {
                    new_supports.insert(d);
                }
                tree.insert(c);
                c = prev[&c];
            }
            for (q, gq) in &group {
                if *gq == g {
                    tree.insert(*q);
                }
            }
            connected.insert(g);
            if spent >= old_cost {
                return None;
            }
        }
        let mut edits: BTreeMap<Position, Block> = BTreeMap::new();
        for c in interior.iter().chain(freed.iter()) {
            edits.insert(*c, Block::default());
        }
        for c in &new_cells {
            edits.insert(*c, dust_block());
        }
        for d in &new_supports {
            edits.insert(*d, cobble_block());
        }
        let edits = edits
            .into_iter()
            .filter(|(q, blk)| at(self.w, *q) != *blk)
            .collect::<Vec<_>>();
        let m = Move::new(6, self.w, edits);
        (m.gain() > 0).then_some(m)
    }

    /// Sideways move: the straight repeater chain through `p` becomes dust,
    /// except every `keep`-th repeater and those whose output is not a wire
    /// (a repeater that powers a solid block stays a repeater). Block count
    /// is unchanged; the point is what reroutes and merges afterwards.
    fn fold(&self, p: Position, keep: usize) -> Option<Move> {
        let b = at(self.w, p);
        if !b.kind.is_repeater() {
            return None;
        }
        let same = |q: Position| {
            let x = at(self.w, q);
            x.kind.is_repeater() && x.direction == b.direction
        };
        let mut chain = VecDeque::from([p]);
        for d in [b.direction, b.direction.inverse()] {
            let mut q = p;
            while let Some(r) = q.walk(d) {
                if !in_bounds(self.w, r) || !same(r) || chain.len() > 64 {
                    break;
                }
                if d == b.direction {
                    chain.push_front(r);
                } else {
                    chain.push_back(r);
                }
                q = r;
            }
        }
        // `chain` runs from the input end to the output end.
        let mut edits = Vec::new();
        for (i, q) in chain.iter().enumerate() {
            let out = q.walk(b.direction.inverse());
            let feeds_wire = out.is_some_and(|o| self.is_wire(o));
            if !feeds_wire || (keep > 0 && i % keep == keep - 1) || self.protected.contains(q) {
                continue;
            }
            edits.push((*q, dust_block()));
        }
        (!edits.is_empty()).then(|| Move::new(FOLD, self.w, edits))
    }

    /// Removable blocks of the cube `[p - 1, p + side - 2]` (side 3 or 4).
    fn window_blocks(&self, p: Position, side: usize) -> Vec<Position> {
        let mut v = Vec::new();
        for dz in 0..side {
            for dy in 0..side {
                for dx in 0..side {
                    let (Some(x), Some(y), Some(z)) = (
                        (p.0 + dx).checked_sub(1),
                        (p.1 + dy).checked_sub(1),
                        (p.2 + dz).checked_sub(1),
                    ) else {
                        continue;
                    };
                    let q = Position(x, y, z);
                    if in_bounds(self.w, q) && self.removable(q) {
                        v.push(q);
                    }
                }
            }
        }
        v
    }

    /// Window move: an exhaustive (for pairs) and sampled (for triples) search
    /// over the reduced vocabulary {keep, air, repeater -> dust} inside the
    /// window, each removal closed under its dependents.
    fn window(&self, p: Position, side: usize, rng: &mut StdRng) -> Vec<Move> {
        let blocks = self.window_blocks(p, side);
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut add = |picks: &[Position], sub: Option<Position>, out: &mut Vec<Move>| {
            let mut set = BTreeSet::new();
            for q in picks {
                match self.cascade_set(*q, 8) {
                    Some(s) => set.extend(s),
                    None => return,
                }
            }
            let mut edits = set
                .iter()
                .map(|q| (*q, Block::default()))
                .collect::<Vec<_>>();
            if let Some(r) = sub {
                if set.contains(&r) || !at(self.w, r).kind.is_repeater() {
                    return;
                }
                edits.push((r, dust_block()));
            }
            let m = Move::new(if sub.is_some() { 5 } else { 4 }, self.w, edits);
            if m.gain() > 0 && seen.insert(m.key()) {
                out.push(m);
            }
        };
        let n = blocks.len();
        let near = |x: &Position, y: &Position| x.manhattan_distance(y) <= 3;
        for i in 0..n {
            for j in i + 1..n {
                if near(&blocks[i], &blocks[j]) {
                    add(&[blocks[i], blocks[j]], None, &mut out);
                }
            }
        }
        for _ in 0..(2 * n).min(60) {
            let Some(first) = blocks.choose(rng) else {
                break;
            };
            let close = blocks
                .iter()
                .filter(|q| *q != first && near(first, q))
                .copied()
                .collect::<Vec<_>>();
            if close.len() < 2 {
                continue;
            }
            let mut picks = close.choose_multiple(rng, 2).copied().collect::<Vec<_>>();
            picks.push(*first);
            add(&picks, None, &mut out);
        }
        let reps = blocks
            .iter()
            .copied()
            .filter(|q| at(self.w, *q).kind.is_repeater())
            .collect::<Vec<_>>();
        for r in &reps {
            for q in &blocks {
                add(&[*q], Some(*r), &mut out);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Slice deletion (compaction): remove one axis-aligned plane, shift the rest
// ---------------------------------------------------------------------------

fn same_block(a: Block, b: Block) -> bool {
    a.kind.name() == b.kind.name() && a.direction == b.direction
}

fn coord(p: Position, axis: usize) -> usize {
    [p.0, p.1, p.2][axis]
}

/// A cut: delete the cells `axis = k` (inside `band` when given: cells whose
/// `band.0` coordinate lies in `[band.1, band.2]`) and close the gap by moving
/// the cells beyond it (the `axis > k` side, or `axis < k` when `low`) one
/// step towards `k`, restricted to the band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cut {
    axis: usize,
    k: usize,
    band: Option<(usize, usize, usize)>,
    low: bool,
}

impl Cut {
    fn in_band(&self, p: Position) -> bool {
        self.band
            .is_none_or(|(b, lo, hi)| (lo..=hi).contains(&coord(p, b)))
    }
}

fn shifted(p: Position, cut: &Cut) -> Option<Position> {
    if !cut.in_band(p) {
        return Some(p);
    }
    let c = coord(p, cut.axis);
    let mut q = [p.0, p.1, p.2];
    if c == cut.k {
        return None;
    }
    if !cut.low && c > cut.k {
        q[cut.axis] -= 1;
    } else if cut.low && c < cut.k {
        q[cut.axis] += 1;
    }
    Some(Position(q[0], q[1], q[2]))
}

/// Cuts whose deleted cells each continue a straight run of identical blocks
/// across the plane on at least one side and hold no interface cell: whole
/// planes `axis = k` (any axis; empty planes shrink only the box), and bands of
/// a horizontal plane (all heights, an interval of the other horizontal axis)
/// whose seams on the moving side touch nothing across them.
///
/// With `fixed` (the current input and output groups), only cuts that move
/// each group as a whole are kept (contract clause 1): a whole plane that
/// splits a group falls back to bands, and a band that splits a group is
/// replaced by the maximal sub-bands between clean seams that do not.
fn slice_candidates(
    cur: &Circuit,
    protected: &HashSet<Position>,
    fixed: Option<&[Vec<Position>; 2]>,
) -> Vec<(Cut, usize)> {
    let w = &cur.world;
    let blocks = w.iter_block();
    let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
    for (p, _) in &blocks {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(coord(*p, axis));
            hi[axis] = hi[axis].max(coord(*p, axis));
        }
    }
    if lo[0] == usize::MAX {
        return Vec::new();
    }
    let pos = |axis: usize, k: usize, b: usize, bv: usize, z: usize| -> Position {
        let mut q = [0usize; 3];
        q[axis] = k;
        q[b] = bv;
        q[2] = z;
        if axis == 2 {
            q[2] = k;
        }
        Position(q[0], q[1], q[2])
    };
    let straight = |p: Position, axis: usize| -> bool {
        let b = at(w, p);
        if b.kind.is_air() {
            return true;
        }
        if protected.contains(&p) {
            return false;
        }
        let mut a = [p.0, p.1, p.2];
        let mut c = a;
        a[axis] -= 1;
        c[axis] += 1;
        same_block(at(w, Position(a[0], a[1], a[2])), b)
            || same_block(at(w, Position(c[0], c[1], c[2])), b)
    };
    let mut out = Vec::new();
    for axis in 0..3 {
        for k in lo[axis] + 1..hi[axis] {
            // Whole plane.
            let mut count = 0usize;
            let mut ok = true;
            let others = [0usize, 1, 2]
                .into_iter()
                .filter(|&x| x != axis)
                .collect::<Vec<_>>();
            for u in lo[others[0]]..=hi[others[0]] {
                for v in lo[others[1]]..=hi[others[1]] {
                    let mut q = [0usize; 3];
                    q[axis] = k;
                    q[others[0]] = u;
                    q[others[1]] = v;
                    let p = Position(q[0], q[1], q[2]);
                    if !at(w, p).kind.is_air() {
                        count += 1;
                    }
                    ok &= straight(p, axis);
                }
            }
            if ok {
                let cut = Cut {
                    axis,
                    k,
                    band: None,
                    low: false,
                };
                if fixed.is_none_or(|g| cut_keeps_groups(&cut, g)) {
                    out.push((cut, count));
                    continue;
                }
            }
            if axis == 2 {
                continue;
            }
            // Bands of a horizontal plane: runs of straight columns.
            let b = 1 - axis;
            let column_ok =
                |bv: usize| (lo[2]..=hi[2]).all(|z| straight(pos(axis, k, b, bv, z), axis));
            let column_count = |bv: usize| {
                (lo[2]..=hi[2])
                    .filter(|&z| !at(w, pos(axis, k, b, bv, z)).kind.is_air())
                    .count()
            };
            for low in [false, true] {
                let moving = |a: usize| if low { a < k } else { a > k };
                // Seam between b-coordinates `s` and `s + 1` on the moving side.
                let seam_clean = |s: usize| {
                    (lo[axis]..=hi[axis]).filter(|&a| moving(a)).all(|a| {
                        (lo[2]..=hi[2]).all(|z| {
                            at(w, pos(axis, a, b, s, z)).kind.is_air()
                                || at(w, pos(axis, a, b, s + 1, z)).kind.is_air()
                        })
                    })
                };
                let mut bv = lo[b];
                while bv <= hi[b] {
                    if !column_ok(bv) {
                        bv += 1;
                        continue;
                    }
                    let start = bv;
                    while bv <= hi[b] && column_ok(bv) {
                        bv += 1;
                    }
                    let end = bv - 1;
                    let mut l = start;
                    while l <= end && l > lo[b] && !seam_clean(l - 1) {
                        l += 1;
                    }
                    let mut h = end;
                    while h >= l && h < hi[b] && !seam_clean(h) {
                        if h == 0 {
                            break;
                        }
                        h -= 1;
                    }
                    let mk = |l: usize, h: usize| Cut {
                        axis,
                        k,
                        band: Some((b, l, h)),
                        low,
                    };
                    let Some(groups) = fixed else {
                        if l <= h {
                            let count = (l..=h).map(column_count).sum::<usize>();
                            out.push((mk(l, h), count));
                        }
                        continue;
                    };
                    if l > h {
                        continue;
                    }
                    if cut_keeps_groups(&mk(l, h), groups) {
                        let count = (l..=h).map(column_count).sum::<usize>();
                        out.push((mk(l, h), count));
                        continue;
                    }
                    // Sub-bands between clean seams that keep every group whole:
                    // for each start, the widest end; then drop nested ones.
                    let starts = (l..=h)
                        .filter(|&s| s == lo[b] || seam_clean(s - 1))
                        .collect::<Vec<_>>();
                    let ends = (l..=h)
                        .filter(|&e| e == hi[b] || seam_clean(e))
                        .collect::<Vec<_>>();
                    let mut subs: Vec<(usize, usize)> = Vec::new();
                    for &s in &starts {
                        if let Some(&e) = ends
                            .iter()
                            .rev()
                            .find(|&&e| e >= s && cut_keeps_groups(&mk(s, e), groups))
                        {
                            if !subs.iter().any(|&(s0, e0)| s0 <= s && e <= e0) {
                                subs.push((s, e));
                            }
                        }
                    }
                    for (s, e) in subs {
                        let count = (s..=e).map(column_count).sum::<usize>();
                        out.push((mk(s, e), count));
                    }
                }
            }
        }
    }
    out
}

fn slice_world(w: &World3D, cut: &Cut) -> World3D {
    let mut out = World3D::new(w.size);
    for (p, b) in w.iter_block() {
        if let Some(q) = shifted(p, cut) {
            if !in_bounds(&out, q) {
                continue;
            }
            out[q] = b;
        }
    }
    out
}

fn slice_circuit(cur: &Circuit, cut: &Cut) -> Option<Circuit> {
    let mut next = cur.clone();
    next.world = slice_world(&cur.world, cut);
    if next.world.iter_block().len() + 0 > cur.world.iter_block().len() {
        return None;
    }
    for ps in &mut next.inputs {
        for p in ps.iter_mut() {
            *p = shifted(*p, cut)?;
        }
    }
    for (_, p) in &mut next.outputs {
        *p = shifted(*p, cut)?;
    }
    Some(next)
}

fn unsupported_set(w: &World3D) -> HashSet<Position> {
    w.iter_block()
        .into_iter()
        .filter(|(p, _)| unsupported(w, *p))
        .map(|(p, _)| p)
        .collect()
}

// ---------------------------------------------------------------------------
// Interface contract (`RL_PINS=fixed`, docs/real_circuit_lns.md section 10)
// ---------------------------------------------------------------------------

/// Lowest and highest occupied coordinate per axis.
fn box_lohi(w: &World3D) -> Option<([usize; 3], [usize; 3])> {
    let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
    for (p, _) in w.iter_block() {
        let q = [p.0, p.1, p.2];
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    (lo[0] != usize::MAX).then_some((lo, hi))
}

/// Faces of the occupied box a cell lies on: bit `2a` is the low face of
/// axis `a`, bit `2a + 1` the high face.
fn face_mask(p: Position, lo: [usize; 3], hi: [usize; 3]) -> u8 {
    let q = [p.0, p.1, p.2];
    let mut m = 0;
    for a in 0..3 {
        if q[a] == lo[a] {
            m |= 1 << (2 * a);
        }
        if q[a] == hi[a] {
            m |= 1 << (2 * a + 1);
        }
    }
    m
}

/// The four side faces (x and y), Lean `hBoundary` on the occupied box.
const H_FACES: u8 = 0b1111;

/// One layout's interface geometry: the input group (every driven position,
/// then the solid each lever hangs on) and the output group, each cell with
/// its block and its faces of the occupied box.
#[derive(Clone, Debug)]
pub(crate) struct Iface {
    /// Input pins (flattened driven positions) with their lever mounts.
    input_pins: Vec<Position>,
    mounts: Vec<Option<Position>>,
    outputs: Vec<Position>,
    input_blocks: Vec<Block>,
    output_blocks: Vec<Block>,
    input_faces: Vec<u8>,
    output_faces: Vec<u8>,
}

impl Iface {
    fn of(inputs: &[Vec<Position>], outputs: &[(String, Position)], w: &World3D) -> Self {
        let (lo, hi) = box_lohi(w).unwrap_or(([0; 3], [0; 3]));
        let input_pins = inputs.iter().flatten().copied().collect::<Vec<_>>();
        let mounts = input_pins
            .iter()
            .map(|p| {
                let b = at(w, *p);
                if b.kind.is_switch() {
                    p.walk(b.direction)
                } else {
                    None
                }
            })
            .collect();
        let outputs = outputs.iter().map(|(_, p)| *p).collect::<Vec<_>>();
        Iface {
            input_blocks: input_pins.iter().map(|p| at(w, *p)).collect(),
            output_blocks: outputs.iter().map(|p| at(w, *p)).collect(),
            input_faces: input_pins.iter().map(|p| face_mask(*p, lo, hi)).collect(),
            output_faces: outputs.iter().map(|p| face_mask(*p, lo, hi)).collect(),
            input_pins,
            mounts,
            outputs,
        }
    }

    pub(crate) fn of_circuit(c: &Circuit) -> Self {
        Self::of(&c.inputs, &c.outputs, &c.world)
    }

    /// Lever pins and how many lie on the horizontal boundary (`phiPins`).
    fn levers(&self) -> (usize, usize) {
        let mut n = 0;
        let mut hb = 0;
        for (b, f) in self.input_blocks.iter().zip(&self.input_faces) {
            if b.kind.is_switch() {
                n += 1;
                if f & H_FACES != 0 {
                    hb += 1;
                }
            }
        }
        (n, hb)
    }
}

fn delta(a: Position, b: Position) -> [i64; 3] {
    [
        b.0 as i64 - a.0 as i64,
        b.1 as i64 - a.1 as i64,
        b.2 as i64 - a.2 as i64,
    ]
}

/// The contract clauses for a candidate interface against the start's.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub(crate) struct ContractCheck {
    /// Clause 1: the input group (pins and lever mounts) and the output group
    /// each moved as a whole (pairwise offsets unchanged) and every pin keeps
    /// its block kind and facing.
    pub groups: bool,
    pub input_shift: Option<[i64; 3]>,
    pub output_shift: Option<[i64; 3]>,
    /// Clause 2: a pin on a face of the start's occupied box lies on the same
    /// face of the candidate's occupied box.
    pub faces: bool,
    /// Clause 3: a lever on the horizontal boundary in the start still is.
    pub phi_levers: bool,
    /// `phiPins` lever status: (levers, on the horizontal boundary), start
    /// and candidate.
    pub levers_start: (usize, usize),
    pub levers_now: (usize, usize),
    /// Strict: clause 1 for all pins together (one common shift).
    pub strict: bool,
    pub violations: Vec<String>,
}

impl ContractCheck {
    pub(crate) fn fixed_ok(&self) -> bool {
        self.groups && self.faces && self.phi_levers
    }
}

pub(crate) fn check_contract(start: &Iface, now: &Iface) -> ContractCheck {
    let mut r = ContractCheck {
        groups: true,
        faces: true,
        phi_levers: true,
        levers_start: start.levers(),
        levers_now: now.levers(),
        ..Default::default()
    };
    if start.input_pins.len() != now.input_pins.len() || start.outputs.len() != now.outputs.len() {
        r.groups = false;
        r.faces = false;
        r.phi_levers = false;
        r.violations.push("pin count".into());
        return r;
    }
    // Clause 1, inputs: pins and mounts share one shift.
    let mut shift_in = None;
    for i in 0..start.input_pins.len() {
        let d = delta(start.input_pins[i], now.input_pins[i]);
        let s = *shift_in.get_or_insert(d);
        if d != s {
            r.groups = false;
            r.violations
                .push(format!("input pin {i} shift {d:?} != {s:?}"));
        }
        if !same_block(start.input_blocks[i], now.input_blocks[i]) {
            r.groups = false;
            r.violations.push(format!("input pin {i} block changed"));
        }
        match (start.mounts[i], now.mounts[i]) {
            (None, None) => {}
            (Some(a), Some(b)) if delta(a, b) == s => {}
            _ => {
                r.groups = false;
                r.violations.push(format!("input pin {i} mount moved"));
            }
        }
    }
    let mut shift_out = None;
    for j in 0..start.outputs.len() {
        let d = delta(start.outputs[j], now.outputs[j]);
        let s = *shift_out.get_or_insert(d);
        if d != s {
            r.groups = false;
            r.violations
                .push(format!("output {j} shift {d:?} != {s:?}"));
        }
        if !same_block(start.output_blocks[j], now.output_blocks[j]) {
            r.groups = false;
            r.violations.push(format!("output {j} block changed"));
        }
    }
    r.input_shift = shift_in;
    r.output_shift = shift_out;
    // Clause 2: faces kept (as a superset of the start's faces).
    let pairs = start
        .input_faces
        .iter()
        .zip(&now.input_faces)
        .map(|(a, b)| ("input", a, b))
        .chain(
            start
                .output_faces
                .iter()
                .zip(&now.output_faces)
                .map(|(a, b)| ("output", a, b)),
        );
    for (k, (what, a, b)) in pairs.enumerate() {
        if a & b != *a {
            r.faces = false;
            r.violations
                .push(format!("{what} pin #{k} faces {a:06b} -> {b:06b}"));
        }
    }
    // Clause 3: levers on the horizontal boundary stay there.
    for i in 0..start.input_pins.len() {
        if start.input_blocks[i].kind.is_switch()
            && start.input_faces[i] & H_FACES != 0
            && now.input_faces[i] & H_FACES == 0
        {
            r.phi_levers = false;
            r.violations
                .push(format!("lever {i} left the horizontal boundary"));
        }
    }
    r.strict = r.groups && (shift_out.is_none() || shift_in.is_none() || shift_in == shift_out);
    r
}

/// Positions of the current input group (pins and lever mounts) and output
/// group, for the cheap clause-1 test of a cut.
fn pin_groups(c: &Circuit) -> [Vec<Position>; 2] {
    let mut ins = Vec::new();
    for p in c.inputs.iter().flatten() {
        ins.push(*p);
        let b = at(&c.world, *p);
        if b.kind.is_switch() {
            ins.extend(p.walk(b.direction));
        }
    }
    [ins, c.outputs.iter().map(|(_, p)| *p).collect()]
}

/// A cut keeps clause 1 when it moves each group as a whole.
fn cut_keeps_groups(cut: &Cut, groups: &[Vec<Position>; 2]) -> bool {
    groups.iter().all(|g| {
        let mut shift = None;
        g.iter().all(|p| match shifted(*p, cut) {
            None => false,
            Some(q) => *shift.get_or_insert(delta(*p, q)) == delta(*p, q),
        })
    })
}

// ---------------------------------------------------------------------------
// Rigid translation (`shift`): the best one-step compaction as a minimum cut
// (docs/real_circuit_lns.md section 11)
// ---------------------------------------------------------------------------

const FLOW_INF: i64 = 1 << 40;

/// Dinic maximum flow on a small graph (edge `e ^ 1` is the reverse of `e`).
struct Flow {
    head: Vec<i32>,
    next: Vec<i32>,
    to: Vec<u32>,
    cap: Vec<i64>,
}

impl Flow {
    fn new(n: usize) -> Self {
        Flow {
            head: vec![-1; n],
            next: Vec::new(),
            to: Vec::new(),
            cap: Vec::new(),
        }
    }

    fn edge(&mut self, a: usize, b: usize, c: i64) {
        for (u, v, c) in [(a, b, c), (b, a, 0)] {
            self.to.push(v as u32);
            self.cap.push(c);
            self.next.push(self.head[u]);
            self.head[u] = self.to.len() as i32 - 1;
        }
    }

    fn max_flow(&mut self, s: usize, t: usize) -> i64 {
        let n = self.head.len();
        let mut flow = 0;
        let mut level = vec![-1i32; n];
        let mut it = vec![-1i32; n];
        loop {
            level.iter_mut().for_each(|l| *l = -1);
            level[s] = 0;
            let mut queue = VecDeque::from([s]);
            while let Some(u) = queue.pop_front() {
                let mut e = self.head[u];
                while e >= 0 {
                    let v = self.to[e as usize] as usize;
                    if self.cap[e as usize] > 0 && level[v] < 0 {
                        level[v] = level[u] + 1;
                        queue.push_back(v);
                    }
                    e = self.next[e as usize];
                }
            }
            if level[t] < 0 {
                return flow;
            }
            it.copy_from_slice(&self.head);
            loop {
                let mut path: Vec<usize> = Vec::new();
                let mut u = s;
                let found = loop {
                    if u == t {
                        break true;
                    }
                    let mut advanced = false;
                    while it[u] >= 0 {
                        let e = it[u] as usize;
                        let v = self.to[e] as usize;
                        if self.cap[e] > 0 && level[v] == level[u] + 1 {
                            path.push(e);
                            u = v;
                            advanced = true;
                            break;
                        }
                        it[u] = self.next[e];
                    }
                    if !advanced {
                        match path.pop() {
                            None => break false,
                            Some(e) => {
                                let parent = self.to[e ^ 1] as usize;
                                it[parent] = self.next[e];
                                u = parent;
                            }
                        }
                    }
                };
                if !found {
                    break;
                }
                let f = path.iter().map(|&e| self.cap[e]).min().unwrap();
                for &e in &path {
                    self.cap[e] -= f;
                    self.cap[e ^ 1] += f;
                }
                flow += f;
                if flow >= FLOW_INF {
                    return flow;
                }
            }
        }
    }

    /// Nodes reachable from `s` in the residual graph (the smallest source
    /// side of a minimum cut).
    fn source_side(&self, s: usize) -> Vec<bool> {
        let mut seen = vec![false; self.head.len()];
        seen[s] = true;
        let mut stack = vec![s];
        while let Some(u) = stack.pop() {
            let mut e = self.head[u];
            while e >= 0 {
                let v = self.to[e as usize] as usize;
                if self.cap[e as usize] > 0 && !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
                e = self.next[e as usize];
            }
        }
        seen
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sk {
    Air,
    Solid,
    Dust,
    /// Repeater and the horizontal axis it runs along.
    Rep(usize),
    Torch,
    Lever,
    Other,
}

fn sk(b: Block) -> Sk {
    match b.kind {
        BlockKind::Air => Sk::Air,
        BlockKind::Cobble { .. } => Sk::Solid,
        BlockKind::Redstone { .. } => Sk::Dust,
        BlockKind::Repeater { .. } => match b.direction {
            Direction::East | Direction::West => Sk::Rep(0),
            _ => Sk::Rep(1),
        },
        BlockKind::Torch { .. } => Sk::Torch,
        BlockKind::Switch { .. } => Sk::Lever,
        _ => Sk::Other,
    }
}

/// One rigid-translation problem: cells labelled "move" go one step along
/// `axis` (towards higher coordinates when `forward`), the rest stay.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShiftSpec {
    axis: usize,
    forward: bool,
    /// Treat more lateral contacts as sliding (a wire running along the axis
    /// beside or under a solid, a repeater beside a solid).
    liberal: bool,
    /// Only cells inside `[lo, hi]` may move.
    window: Option<([usize; 3], [usize; 3])>,
    /// This cell must move (gate relocation; allows zero-gain answers).
    seed: Option<Position>,
}

/// The interface constraint of a shift: cells that must stay, and groups
/// that must move together.
struct ShiftPins {
    stay: HashSet<Position>,
    tied: Vec<Vec<Position>>,
}

fn shift_pins(c: &Circuit, fixed: bool, strict: bool) -> ShiftPins {
    let [ins, outs] = pin_groups(c);
    if strict {
        ShiftPins {
            stay: ins.into_iter().chain(outs).collect(),
            tied: Vec::new(),
        }
    } else if fixed {
        ShiftPins {
            stay: ins.into_iter().collect(),
            tied: vec![outs],
        }
    } else {
        ShiftPins {
            stay: HashSet::new(),
            tied: Vec::new(),
        }
    }
}

/// The best set of cells to move one step for `spec`, as a minimum cut.
///
/// Every block is a 0/1 variable (stay/move). Two identical blocks adjacent
/// along the axis (dust, solid, or repeaters in a chain along the axis) form a
/// stretchable link: when the one behind moves and the one ahead stays they
/// merge (one block fewer), in the opposite case the vacated cell gets a copy
/// (one block more). That objective is linear in the labels. Everything else
/// that touches is rigid (equal labels) unless the contact is one that slides
/// without a signal relation; a moving block may not run into, or come to rest
/// against, a staying one it could interact with. Pins follow `pins`.
/// The answer is only a candidate: the simulator decides.
fn shift_move(c: &Circuit, spec: &ShiftSpec, pins: &ShiftPins, kind: usize) -> Option<Move> {
    let w = &c.world;
    let (lo, hi) = box_lohi(w)?;
    let a = spec.axis;
    let b = 1 - a;
    let s: i64 = if spec.forward { 1 } else { -1 };
    let size = [w.size.0, w.size.1, w.size.2];
    let idx = |p: Position| p.0 + size[0] * (p.1 + size[1] * p.2);
    let off = |p: Position, d: [i64; 3]| -> Option<Position> {
        let q = [p.0 as i64 + d[0], p.1 as i64 + d[1], p.2 as i64 + d[2]];
        (0..3)
            .all(|k| q[k] >= 0 && (q[k] as usize) < size[k])
            .then(|| Position(q[0] as usize, q[1] as usize, q[2] as usize))
    };
    let unit = |axis: usize, v: i64| {
        let mut d = [0i64; 3];
        d[axis] = v;
        d
    };
    let add = |x: [i64; 3], y: [i64; 3]| [x[0] + y[0], x[1] + y[1], x[2] + y[2]];
    let ahead = unit(a, s);
    let in_window = |p: Position| {
        spec.window.is_none_or(|(l, h)| {
            let q = [p.0, p.1, p.2];
            (0..3).all(|k| l[k] <= q[k] && q[k] <= h[k])
        })
    };
    let blocks = w
        .iter_block()
        .into_iter()
        .filter(|(p, _)| {
            // Variables: the window and one ring around it (the ring is
            // anchored; it carries the constraints across the border).
            spec.window.is_none_or(|(l, h)| {
                let q = [p.0, p.1, p.2];
                (0..3).all(|k| l[k] <= q[k] + 2 && q[k] <= h[k] + 2)
            })
        })
        .collect::<Vec<_>>();
    if blocks.is_empty() {
        return None;
    }
    let mut node = vec![u32::MAX; size[0] * size[1] * size[2]];
    for (i, (p, _)) in blocks.iter().enumerate() {
        node[idx(*p)] = i as u32;
    }
    let n = blocks.len();
    let (src, sink) = (n, n + 1);
    let mut g = Flow::new(n + 2);
    let mut weight = vec![0i64; n];
    let get = |p: Option<Position>| -> Option<(usize, Block)> {
        let p = p?;
        let i = node[idx(p)];
        (i != u32::MAX).then(|| (i as usize, blocks[i as usize].1))
    };
    let mergeable = |x: Block, y: Block| -> bool {
        match (sk(x), sk(y)) {
            (Sk::Solid, Sk::Solid) | (Sk::Dust, Sk::Dust) => true,
            (Sk::Rep(u), Sk::Rep(v)) => u == a && v == a && x.direction == y.direction,
            _ => false,
        }
    };
    // A dust cell that continues along the axis (it does not point sideways).
    let axis_line = |p: Position| -> bool {
        [1i64, -1].into_iter().any(|v| {
            off(p, unit(a, v)).is_some_and(|q| {
                matches!(sk(at(w, q)), Sk::Dust) || matches!(sk(at(w, q)), Sk::Rep(u) if u == a)
            })
        })
    };
    // A lateral contact (across `b` when `horizontal`, else across z) that
    // carries no signal relation, so the two cells may slide past each other.
    let lateral_free = |p: Position, x: Block, q: Position, y: Block, horizontal: bool| -> bool {
        let (kx, ky) = (sk(x), sk(y));
        if kx == Sk::Solid && ky == Sk::Solid {
            return true;
        }
        if horizontal {
            if kx == Sk::Rep(a) && ky == Sk::Rep(a) {
                return true;
            }
            if spec.liberal {
                let slides =
                    |k: Sk, pos: Position| k == Sk::Rep(a) || (k == Sk::Dust && axis_line(pos));
                if (slides(kx, p) && ky == Sk::Solid) || (slides(ky, q) && kx == Sk::Solid) {
                    return true;
                }
                if slides(kx, p) && slides(ky, q) && (kx != Sk::Dust || ky != Sk::Dust) {
                    return true;
                }
            }
            false
        } else {
            // `p` is the lower cell: a wire under a solid only loses or gains
            // a stair cut-off.
            spec.liberal && matches!(kx, Sk::Dust | Sk::Rep(_)) && ky == Sk::Solid
        }
    };
    let tie = |g: &mut Flow, i: usize, j: usize| {
        g.edge(i, j, FLOW_INF);
        g.edge(j, i, FLOW_INF);
    };
    let mut reward = 0i64;
    for (i, (p, x)) in blocks.iter().enumerate() {
        let (p, x) = (*p, *x);
        let coord_a = [p.0, p.1, p.2][a];
        // Anchors: the leading face of the occupied box, the window border.
        let at_face = if spec.forward {
            coord_a == hi[a]
        } else {
            coord_a == lo[a]
        };
        if at_face || !in_window(p) || pins.stay.contains(&p) {
            g.edge(i, sink, FLOW_INF);
        }
        // Along the axis: the cell ahead.
        match get(off(p, ahead)) {
            Some((j, y)) => {
                if mergeable(x, y) {
                    weight[i] -= 1;
                    weight[j] += 1;
                } else {
                    // No collision; a gap opens only between two repeaters
                    // that run side by side across the axis (or, liberal, a
                    // solid beside such a repeater).
                    g.edge(i, j, FLOW_INF);
                    let (kx, ky) = (sk(x), sk(y));
                    let cross = |k: Sk| k == Sk::Rep(b);
                    let gap_free = (cross(kx) && cross(ky))
                        || (spec.liberal
                            && ((cross(kx) && ky == Sk::Solid) || (kx == Sk::Solid && cross(ky))));
                    if !gap_free {
                        g.edge(j, i, FLOW_INF);
                    }
                }
            }
            None => {}
        }
        // The cell ahead is empty: `p` would move into free space.
        let into_air = off(p, ahead).is_some_and(|t| at(w, t).kind.is_air());
        if into_air {
            // A one-cell gap must not close onto something that reacts.
            if let Some((j, y)) = get(off(p, unit(a, 2 * s))) {
                let inert = sk(x) == Sk::Solid && sk(y) == Sk::Solid;
                if !inert {
                    g.edge(i, j, FLOW_INF);
                }
            }
        }
        // Lateral contacts now (rigid unless sliding) ...
        for (d, horizontal) in [(unit(b, 1), true), (unit(2, 1), false)] {
            if let Some((j, y)) = get(off(p, d)) {
                if !lateral_free(p, x, off(p, d).unwrap(), y, horizontal) {
                    tie(&mut g, i, j);
                }
            }
        }
        // ... and after the step: `p` moving beside or under/over a staying
        // cell ahead-diagonal of it.
        for (d, horizontal, p_low) in [
            (unit(b, 1), true, true),
            (unit(b, -1), true, true),
            (unit(2, 1), false, true),
            (unit(2, -1), false, false),
        ]
        .into_iter()
        .filter(|_| into_air)
        {
            let q = off(p, add(ahead, d));
            if let Some((j, y)) = get(q) {
                let q = q.unwrap();
                let free = if p_low {
                    lateral_free(p, x, q, y, horizontal)
                } else {
                    lateral_free(q, y, p, x, horizontal)
                };
                if !free {
                    g.edge(i, j, FLOW_INF);
                }
            }
        }
        // Dust stairs (one step up, any horizontal direction) are rigid.
        if sk(x) == Sk::Dust {
            for d in [unit(a, 1), unit(a, -1), unit(b, 1), unit(b, -1)] {
                if let Some((j, y)) = get(off(p, add(d, unit(2, 1)))) {
                    if sk(y) == Sk::Dust {
                        tie(&mut g, i, j);
                    }
                }
            }
            // A stair that the step would create.
            for d in [
                unit(a, 2 * s),
                add(ahead, unit(b, 1)),
                add(ahead, unit(b, -1)),
            ]
            .into_iter()
            .filter(|_| into_air)
            {
                for up in [1i64, -1] {
                    if let Some((j, y)) = get(off(p, add(d, unit(2, up)))) {
                        if sk(y) == Sk::Dust {
                            g.edge(i, j, FLOW_INF);
                        }
                    }
                }
            }
        }
    }
    for group in &pins.tied {
        let ids = group
            .iter()
            .filter_map(|p| get(Some(*p)).map(|(i, _)| i))
            .collect::<Vec<_>>();
        if ids.len() != group.len() {
            // A tied pin outside the window: the whole group stays.
            for &i in &ids {
                g.edge(i, sink, FLOW_INF);
            }
        }
        for pair in ids.windows(2) {
            tie(&mut g, pair[0], pair[1]);
        }
    }
    for (i, &wt) in weight.iter().enumerate() {
        if wt < 0 {
            g.edge(src, i, -wt);
            reward -= wt;
        } else if wt > 0 {
            g.edge(i, sink, wt);
        }
    }
    if let Some(seed) = spec.seed {
        let (i, _) = get(Some(seed))?;
        g.edge(src, i, FLOW_INF);
    }
    let flow = g.max_flow(src, sink);
    if flow >= FLOW_INF {
        return None;
    }
    let gain = reward - flow;
    if gain < 0 || (gain == 0 && spec.seed.is_none()) {
        return None;
    }
    let moved = g.source_side(src);
    if !moved[..n].iter().any(|m| *m) {
        return None;
    }
    // The edited cells.
    let mut after: HashMap<Position, Block> = HashMap::new();
    for (i, (p, x)) in blocks.iter().enumerate() {
        if !moved[i] {
            continue;
        }
        let t = off(*p, ahead)?;
        after.entry(*p).or_insert_with(Block::default);
        after.insert(t, *x);
    }
    // Stretch: the vacated cell of a mover whose identical neighbour behind
    // stays keeps a copy.
    for (i, (p, x)) in blocks.iter().enumerate() {
        if !moved[i] {
            continue;
        }
        if let Some((j, y)) = get(off(*p, unit(a, -s))) {
            if !moved[j] && mergeable(y, *x) {
                after.insert(*p, *x);
            }
        }
    }
    let edits = after
        .into_iter()
        .filter(|(q, blk)| !same_block(at(w, *q), *blk))
        .collect::<BTreeMap<_, _>>()
        .into_iter()
        .collect::<Vec<_>>();
    if edits.is_empty() {
        return None;
    }
    let mut m = Move::new(kind, w, edits);
    m.note = format!(
        "{}{}{}{}{}",
        ["x", "y"][a],
        if spec.forward { "+" } else { "-" },
        if spec.liberal { " liberal" } else { " rigid" },
        if spec.window.is_some() {
            " window"
        } else {
            " whole"
        },
        if spec.seed.is_some() { " seed" } else { "" },
    );
    for p in c
        .inputs
        .iter()
        .flatten()
        .chain(c.outputs.iter().map(|(_, p)| p))
    {
        if let Some((i, _)) = get(Some(*p)) {
            if moved[i] {
                m.pins.push((*p, off(*p, ahead)?));
            }
        }
    }
    // The cut value is the block change; trust the edit list if a window
    // border ever makes them differ.
    (m.gain() >= 0 && (m.gain() > 0 || spec.seed.is_some())).then_some(m)
}

/// The eight whole-layout (or one-window) shift problems.
fn shift_specs(window: Option<([usize; 3], [usize; 3])>) -> Vec<ShiftSpec> {
    let mut v = Vec::new();
    for axis in [0usize, 1] {
        for forward in [false, true] {
            for liberal in [false, true] {
                v.push(ShiftSpec {
                    axis,
                    forward,
                    liberal,
                    window,
                    seed: None,
                });
            }
        }
    }
    v
}

/// Candidates of one shift problem. An improving answer is returned as is.
/// A zero-gain answer of a seeded problem (a gate slid along its wires) is
/// looked one step ahead: if, in a window around it, some shift now improves
/// that did not before, the two steps are returned as one improving move
/// (`2-step`); otherwise the zero-gain move itself (a sideways candidate).
fn shift_candidates(
    cur: &Circuit,
    spec: &ShiftSpec,
    pins: &ShiftPins,
    fixed: bool,
    strict: bool,
    lookahead: bool,
) -> Vec<Move> {
    let Some(m0) = shift_move(cur, spec, pins, SHIFT) else {
        return Vec::new();
    };
    if m0.gain() > 0 || !lookahead {
        return vec![m0];
    }
    let Some(next0) = next_circuit(cur, &m0) else {
        return vec![m0];
    };
    // A window around the edit, full height.
    let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
    for (p, _) in &m0.edits {
        let q = [p.0, p.1, p.2];
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    for k in 0..2 {
        lo[k] = lo[k].saturating_sub(12);
        hi[k] += 12;
    }
    lo[2] = 0;
    hi[2] = usize::MAX / 2;
    let pins0 = shift_pins(&next0, fixed, strict);
    let mut best: Option<Move> = None;
    for spec1 in shift_specs(Some((lo, hi))) {
        // Only what the first step enabled.
        if shift_move(cur, &spec1, pins, SHIFT).is_some() {
            continue;
        }
        if let Some(m1) = shift_move(&next0, &spec1, &pins0, SHIFT) {
            if best.as_ref().is_none_or(|b| m1.gain() > b.gain()) {
                best = Some(m1);
            }
        }
    }
    let Some(m1) = best else {
        return vec![m0];
    };
    let Some(next1) = next_circuit(&next0, &m1) else {
        return vec![m0];
    };
    let cells = m0
        .edits
        .iter()
        .chain(&m1.edits)
        .map(|(p, _)| *p)
        .collect::<BTreeSet<_>>();
    let edits = cells
        .into_iter()
        .filter(|q| !same_block(at(&cur.world, *q), at(&next1.world, *q)))
        .map(|q| (q, at(&next1.world, q)))
        .collect::<Vec<_>>();
    let mut m = Move::new(SHIFT, &cur.world, edits);
    m.note = format!("2-step: {} then {}", m0.note, m1.note);
    let old = cur
        .inputs
        .iter()
        .flatten()
        .chain(cur.outputs.iter().map(|(_, p)| p));
    let new = next1
        .inputs
        .iter()
        .flatten()
        .chain(next1.outputs.iter().map(|(_, p)| p));
    for (a, b) in old.zip(new) {
        if a != b {
            m.pins.push((*a, *b));
        }
    }
    if m.gain() > 0 {
        vec![m]
    } else {
        vec![m0]
    }
}

/// The circuit after a move (world and interface).
fn next_circuit(cur: &Circuit, m: &Move) -> Option<Circuit> {
    if let Some((cut, _)) = m.slice {
        return slice_circuit(cur, &cut);
    }
    let mut next = cur.clone();
    next.world = m.apply(&cur.world);
    if !m.pins.is_empty() {
        let map = m.pins.iter().copied().collect::<HashMap<_, _>>();
        for p in next.inputs.iter_mut().flatten() {
            if let Some(q) = map.get(p) {
                *p = *q;
            }
        }
        for (_, p) in next.outputs.iter_mut() {
            if let Some(q) = map.get(p) {
                *p = *q;
            }
        }
    }
    Some(next)
}

// ---------------------------------------------------------------------------
// The anytime loop
// ---------------------------------------------------------------------------

#[derive(Clone, Default, Debug)]
struct Stat {
    tried: usize,
    passed_filter: usize,
    full_fail: usize,
    accepted: usize,
    blocks_removed: isize,
    secs: f64,
}

struct Hints {
    /// Static case order: most recently failing first.
    order: Vec<usize>,
    /// Transitions that failed a full check recently.
    killers: Vec<(usize, usize)>,
    /// Operand transitions of an adder that failed a random walk, most
    /// recent first (`Fail::Walk`).
    pairs: Vec<((usize, usize), (usize, usize))>,
}

impl Hints {
    fn bump(&mut self, c: usize) {
        if let Some(k) = self.order.iter().position(|&x| x == c) {
            self.order.remove(k);
            self.order.insert(0, c);
        }
    }
}

/// Filter: the first `limit` static cases in most-recently-failed order
/// (early exit), then the known killer transitions as isolated pairs. Never
/// accepts anything.
fn filter(c: &Circuit, world: &World, hints: &Hints, limit: usize) -> Result<(), Fail> {
    let torches = torch_positions(world);
    for &k in hints.order.iter().take(limit) {
        if !c.static_case(world, k, &torches) {
            return Err(Fail::Static(k));
        }
    }
    for &(f, t) in &hints.killers {
        if !c.pair(world, f, t, &torches) {
            return Err(Fail::Transition(f, t));
        }
    }
    for &(prev, cur) in hints.pairs.iter().take(8) {
        if !c.operand_pair(world, &torches, prev, cur) {
            return Err(Fail::Walk(prev, cur));
        }
    }
    Ok(())
}

pub(crate) struct RunOptions {
    pub secs: f64,
    pub threads: usize,
    pub seed: u64,
    pub tag: String,
    pub resume: bool,
    /// `RL_PINS=fixed`: every accepted candidate keeps the start's interface
    /// contract (`check_contract`, docs section 10).
    pub pins_fixed: bool,
    /// `RL_PINS=strict`: as `fixed`, and all pins move together (one group).
    pub pins_strict: bool,
    /// Start from this saved layout (with its `.interface.json`) instead of
    /// the stored one; the contract is still against the stored layout.
    pub from: Option<PathBuf>,
    /// `RL_PLATEAU=n`: up to `n` consecutive equal-count (`sideways`)
    /// acceptances of `shift`/`fold` moves since the last improvement; a
    /// layout already visited is never accepted again.
    pub plateau: usize,
    /// `RL_FILTER_CASES=n`: static cases the filter runs (the full check
    /// always runs all of them).
    pub filter_cases: usize,
    /// `RL_MOVES=a,b`: restrict the search to these kinds (empty: all).
    pub moves: Vec<String>,
    /// `RL_LOOKAHEAD=0` turns the 2-step shift off (default on; it only
    /// runs while a sideways budget is granted).
    pub lookahead: bool,
    /// Adders only, `RL_ACC_UNIFORM`/`RL_ACC_STRESS`: random-walk drives every
    /// candidate must pass after the original protocol, under a seed derived
    /// from the run seed and the acceptance index (docs section 12).
    pub acc_uniform: usize,
    pub acc_stress: usize,
    /// `RL_DEEP_UNIFORM`/`RL_DEEP_STRESS`/`RL_DEEP_SECS`: the larger sample
    /// the incumbent must pass every `deep_secs` seconds and at the end of
    /// the run; a failure rolls the search back to the last incumbent that
    /// passed one.
    pub deep_uniform: usize,
    pub deep_stress: usize,
    pub deep_secs: f64,
    /// `RL_DEBUG_ROLLBACK=n`: force one rollback once `n` moves are accepted
    /// (exercises the rollback path; never set in measured runs).
    pub debug_rollback: Option<usize>,
}

struct Outcome {
    start: usize,
    best: usize,
    best_box: [usize; 3],
    stats: Vec<Stat>,
    curve: Vec<(f64, usize)>,
}

fn out_dir(c: &Circuit, tag: &str) -> PathBuf {
    root().join("target/real-lns").join(&c.name).join(tag)
}

fn run(c: &Circuit, o: &RunOptions) -> eyre::Result<Outcome> {
    let dir = out_dir(c, &o.tag);
    std::fs::create_dir_all(&dir)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(o.threads.max(1))
        .build()?;
    pool.install(|| run_in(c, o, &dir))
}

/// The interface as JSON: every input's driven positions and every output.
fn interface_json(c: &Circuit) -> serde_json::Value {
    json!({
        "format": "redstone-compiler.real-lns-interface.v1",
        "inputs": c.input_names.iter().zip(&c.inputs).map(|(n, ps)| json!({
            "name": n, "positions": ps.iter().map(|p| [p.0, p.1, p.2]).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "outputs": c.outputs.iter().map(|(n, p)| json!({"name": n, "position": [p.0, p.1, p.2]}))
            .collect::<Vec<_>>(),
    })
}

/// The same interface in the viewer's `redstone-compiler.outputs.v1` form.
fn outputs_json(c: &Circuit) -> serde_json::Value {
    json!({
        "format": "redstone-compiler.outputs.v1",
        "inputs": c.input_names.iter().zip(&c.inputs).map(|(n, ps)| json!({
            "name": n, "position": [ps[0].0, ps[0].1, ps[0].2],
        })).collect::<Vec<_>>(),
        "outputs": c.outputs.iter().map(|(n, p)| json!({"name": n, "position": [p.0, p.1, p.2]}))
            .collect::<Vec<_>>(),
    })
}

fn read_interface(c: &mut Circuit, path: &Path) -> eyre::Result<()> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let pos = |p: &serde_json::Value| {
        Position(
            p[0].as_u64().unwrap() as usize,
            p[1].as_u64().unwrap() as usize,
            p[2].as_u64().unwrap() as usize,
        )
    };
    for (i, item) in v["inputs"].as_array().unwrap().iter().enumerate() {
        eyre::ensure!(item["name"] == json!(c.input_names[i]), "interface order");
        c.inputs[i] = item["positions"]
            .as_array()
            .unwrap()
            .iter()
            .map(pos)
            .collect();
    }
    for (j, item) in v["outputs"].as_array().unwrap().iter().enumerate() {
        eyre::ensure!(item["name"] == json!(c.outputs[j].0), "interface order");
        c.outputs[j].1 = pos(&item["position"]);
    }
    Ok(())
}

fn volume(b: [usize; 3]) -> usize {
    b[0] * b[1] * b[2]
}

/// Positions a kind sweeps over.
fn sweep_for(kind: usize, w: &World3D, rng: &mut StdRng) -> Vec<Position> {
    let mut v = w
        .iter_block()
        .into_iter()
        .filter(|(_, b)| match kind {
            2 | 3 => matches!(
                b.kind,
                BlockKind::Redstone { .. } | BlockKind::Repeater { .. }
            ),
            6 => matches!(b.kind, BlockKind::Redstone { .. }),
            FOLD => matches!(b.kind, BlockKind::Repeater { .. }),
            _ => true,
        })
        .map(|(p, _)| p)
        .collect::<Vec<_>>();
    v.shuffle(rng);
    v
}

fn run_in(c0: &Circuit, o: &RunOptions, dir: &Path) -> eyre::Result<Outcome> {
    let started = Instant::now();
    let start_blocks = c0.world.iter_block().len();
    let mut cur = c0.clone();
    let mut t_offset = 0.0;
    let curve_path = dir.join("curve.jsonl");
    // Accepted moves so far in this directory (the index in the step files'
    // names and of the per-acceptance walk seed).
    let mut seq = 0usize;
    if o.resume && curve_path.is_file() {
        if dir.join("best.nbt").is_file() {
            let back = load_nbt(&dir.join("best.nbt"))?;
            let mut fresh = World3D::new(c0.world.size);
            for (p, b) in back.iter_block() {
                fresh[p] = b;
            }
            cur.world = fresh;
            read_interface(&mut cur, &dir.join("best.interface.json"))?;
        }
        // The clock continues from the previous chunks' end: at least one
        // chunk budget per earlier chunk (`start`/`resume` lines), the
        // previous summary's `t_end` when it is later. The last curve line
        // alone is the last acceptance, not the end of the chunk (the old
        // offset bug).
        let previous: Option<serde_json::Value> = std::fs::read(dir.join("summary.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
        let text = std::fs::read_to_string(&curve_path).unwrap_or_default();
        let mut chunks = 0usize;
        for line in text.lines().filter(|l| !l.is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)?;
            if v["move"] == "start" || v["move"] == "resume" {
                chunks += 1;
            }
            seq = seq.max(v["seq"].as_u64().unwrap_or(0) as usize);
            t_offset = f64::max(t_offset, v["t"].as_f64().unwrap_or(0.0));
        }
        t_offset = t_offset.max(chunks as f64 * o.secs);
        if let Some(t) = previous.as_ref().and_then(|v| v["t_end"].as_f64()) {
            t_offset = t_offset.max(t);
        }
        let (_, back) = roundtrip(&cur.world)?;
        if let Err(f) = cur.full(&back) {
            eyre::bail!("{}: resumed layout fails its protocol: {f:?}", cur.name);
        }
        append(
            &curve_path,
            &json!({"t": t_offset, "blocks": cur.world.iter_block().len(),
                    "box": bbox(&cur.world), "move": "resume", "gain": 0}),
        )?;
    } else {
        if let Some(from) = &o.from {
            load_into(&mut cur, from)?;
        }
        // Start state: the stored layout must pass the full protocol after an
        // NBT roundtrip, or there is nothing to preserve.
        let (_, back) = roundtrip(&cur.world)?;
        if let Err(f) = cur.full(&back) {
            eyre::bail!("{}: stored layout fails its own protocol: {f:?}", cur.name);
        }
        // A fresh run owns its directory: the step files of an earlier run
        // under the same tag go, and `best.*` is the start itself, so that a
        // later `RL_RESUME` after a chunk without acceptances cannot pick up
        // a stale layout.
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if (name.starts_with("step-") || name.starts_with("side-")) && name.ends_with(".nbt") {
                std::fs::remove_file(&path)?;
            }
        }
        let (bytes, _) = roundtrip(&cur.world)?;
        std::fs::write(dir.join("best.nbt"), &bytes)?;
        std::fs::write(
            dir.join("best.interface.json"),
            serde_json::to_vec_pretty(&interface_json(&cur))?,
        )?;
        std::fs::write(
            dir.join("best.outputs.json"),
            serde_json::to_vec_pretty(&outputs_json(&cur))?,
        )?;
        std::fs::write(&curve_path, "")?;
        append(
            &curve_path,
            &json!({"t": 0.0, "blocks": cur.world.iter_block().len(), "box": bbox(&cur.world),
                    "move": "start", "gain": 0, "verify_ms": 0,
                    "from": o.from.as_ref().map(|p| p.strip_prefix(root()).unwrap_or(p).display().to_string())}),
        )?;
    }
    if o.pins_fixed || o.pins_strict {
        // A resumed or loaded start must itself keep the contract in force.
        let r = check_contract(&Iface::of_circuit(c0), &Iface::of_circuit(&cur));
        eyre::ensure!(
            r.fixed_ok() && (!o.pins_strict || r.strict),
            "{}: the start layout breaks the interface contract: {:?}",
            cur.name,
            r.violations
        );
    }
    // From the stored layout, so the gate is on from the first chunk.
    let keep_acyclic = grid_of(&c0.world).is_some_and(|g| g.stages().is_some());
    if o.from.is_some() || (o.resume && t_offset > 0.0) {
        // A loaded or resumed start is held to what every accepted step is:
        // gate-acyclic when the stored layout is, and no more unsupported
        // blocks than the stored layout has (slices shift positions, so
        // counts are compared, as in `verify_saved`).
        eyre::ensure!(
            !keep_acyclic || grid_of(&cur.world).is_some_and(|g| g.stages().is_some()),
            "{}: the start layout is not gate-acyclic",
            cur.name
        );
        let (now, base) = (
            unsupported_set(&cur.world).len(),
            c0.base_unsupported().len(),
        );
        eyre::ensure!(
            now <= base,
            "{}: the start layout has {now} unsupported blocks, the stored layout {base}",
            cur.name
        );
    }
    // Adders: the random-walk checks beyond the original protocol.
    let adder = cur.adder_width().is_some();
    let walk_threads = (o.threads * 2).clamp(2, 16);
    let walk_name = cur.name.clone();
    let walk_name = &walk_name;
    let acc_plan = move |seq: usize| {
        WalkPlan::split(
            fxhash(&format!("{}/{walk_name}/acc/{seq}", o.seed)),
            walk_threads,
            o.acc_uniform,
            o.acc_stress,
        )
        .filter(|_| adder)
    };
    let deep_plan = move |seq: usize, round: usize| {
        WalkPlan::split(
            fxhash(&format!("{}/{walk_name}/deep/{seq}/{round}", o.seed)),
            walk_threads,
            o.deep_uniform,
            o.deep_stress,
        )
        .filter(|_| adder)
    };
    let mut deep_round = 0usize;
    // The start must pass a deep check itself: it is the first checkpoint.
    if let Some(plan) = deep_plan(seq, deep_round) {
        let t0 = Instant::now();
        let (_, back) = roundtrip(&cur.world)?;
        if let Err(f) = cur.walk_gate(&back, &[], Some(&plan)) {
            eyre::bail!(
                "{}: the start layout fails the random walks: {f:?}",
                cur.name
            );
        }
        append(
            &curve_path,
            &json!({"t": t_offset, "blocks": cur.world.iter_block().len(), "move": "deep",
                    "seq": seq, "passed": true, "walk": plan.json(),
                    "ms": t0.elapsed().as_millis() as u64}),
        )?;
    }
    let mut checkpoint = (cur.clone(), seq, t_offset);
    let mut deep_at = Instant::now();
    let mut deep_version = 0u64;
    let (mut rollbacks, mut rolled_back, mut deep_checks) = (0usize, 0usize, 1usize);
    let mut walk_fails = 0usize;
    let mut rng = StdRng::seed_from_u64(o.seed ^ fxhash(&cur.name) ^ (t_offset as u64));
    let mut hints = Hints {
        order: (0..cur.cases.len()).collect(),
        killers: Vec::new(),
        pairs: Vec::new(),
    };
    let kinds = MOVE_KINDS.len();
    let mut stats = vec![Stat::default(); kinds];
    let mut blocks = cur.world.iter_block().len();
    let mut curve = vec![(t_offset, blocks)];
    let mut sweeps: Vec<(Vec<Position>, usize)> = vec![(Vec::new(), 0); kinds];
    let mut dry = vec![false; kinds];
    let mut produced_in_sweep = vec![0usize; kinds];
    let mut slices: Vec<(Cut, usize)> = Vec::new();
    let mut slices_fresh = true;
    let mut retry: Vec<Move> = Vec::new();
    let mut tabu: HashSet<Vec<(usize, usize, usize, String)>> = HashSet::new();
    let mut version = 0u64;
    let mut last_beat = Instant::now();
    let batch = (o.threads * 4).max(8);
    let mut protected = cur.protected();
    let mut allowed_unsupported = unsupported_set(&cur.world);
    let mut stuck_since: Option<f64> = None;
    // The interface contract is always against the start layout (also after
    // a resume).
    let start_iface = Iface::of_circuit(c0);
    let fixed = o.pins_fixed || o.pins_strict;
    let strict_mode = o.pins_strict;
    let ok = move |r: &ContractCheck| r.fixed_ok() && (!strict_mode || r.strict);
    let mut strict_accepted = 0usize;
    let mut no_shrink = 0usize;
    // `RL_MOVES=a,b` keeps only those kinds; `RL_MOVES=-a,-b` drops them.
    let enabled = |k: usize| {
        let listed = |name: &str| o.moves.iter().any(|m| m == name);
        let by_list = if o.moves.iter().all(|m| m.starts_with('-')) {
            !listed(&format!("-{}", MOVE_KINDS[k]))
        } else {
            listed(MOVE_KINDS[k])
        };
        by_list && (k != FOLD || o.plateau > 0)
    };
    let filter_cases = o.filter_cases.max(1);
    // Whole-layout shift problems, tried once per incumbent.
    let mut shift_globals: Vec<ShiftSpec> = Vec::new();
    let mut shift_fresh = true;
    // Sideways acceptance: layouts already visited and the remaining budget.
    let mut visited: HashSet<u64> = HashSet::from([world_hash(&cur.world)]);
    // The sideways budget is granted when `shift` finds no improving move in
    // a whole sweep (and again at exhaustion), and withdrawn by the next
    // improvement.
    let mut plateau_left = 0usize;
    let mut plateau_granted = false;
    let mut sideways_accepted = 0usize;
    let (mut direct_tried, mut direct_accepted) = (0usize, 0usize);
    // Back to the last incumbent that passed a deep check: the incumbent was
    // shown to fail an operand transition, so every state accepted since the
    // checkpoint is suspect. The failing pairs stay in `hints.pairs` and are
    // checked on every later candidate.
    macro_rules! rollback {
        ($reason:expr) => {{
            let t = t_offset + started.elapsed().as_secs_f64();
            let from_blocks = blocks;
            cur = checkpoint.0.clone();
            blocks = cur.world.iter_block().len();
            version += 1;
            deep_version = version;
            deep_at = Instant::now();
            protected = cur.protected();
            allowed_unsupported = unsupported_set(&cur.world);
            rollbacks += 1;
            rolled_back += seq - checkpoint.1;
            curve.retain(|(x, _)| *x <= checkpoint.2);
            curve.push((t, blocks));
            let (bytes, _) = roundtrip(&cur.world)?;
            std::fs::write(dir.join("best.nbt"), &bytes)?;
            std::fs::write(
                dir.join("best.interface.json"),
                serde_json::to_vec_pretty(&interface_json(&cur))?,
            )?;
            std::fs::write(
                dir.join("best.outputs.json"),
                serde_json::to_vec_pretty(&outputs_json(&cur))?,
            )?;
            append(
                &curve_path,
                &json!({"t": t, "blocks": blocks, "box": bbox(&cur.world), "move": "rollback",
                        "gain": 0, "from_blocks": from_blocks, "to_seq": checkpoint.1,
                        "discarded_after_seq": checkpoint.1, "discarded_to_seq": seq,
                        "reason": $reason}),
            )?;
            dry = vec![false; kinds];
            slices_fresh = true;
            shift_fresh = true;
            for s in sweeps.iter_mut() {
                s.1 = s.0.len();
            }
            produced_in_sweep = vec![1; kinds];
            retry.clear();
            tabu.clear();
            plateau_left = 0;
            plateau_granted = false;
            stuck_since = None;
        }};
    }
    // The larger sample on the incumbent; a pass makes it the checkpoint.
    macro_rules! deep_check {
        () => {{
            deep_round += 1;
            if let Some(plan) = deep_plan(seq, deep_round) {
                let t0 = Instant::now();
                let (_, back) = roundtrip(&cur.world)?;
                let verdict = cur.walk_gate(&back, &hints.pairs, Some(&plan));
                deep_checks += 1;
                let t = t_offset + started.elapsed().as_secs_f64();
                append(
                    &curve_path,
                    &json!({"t": t, "blocks": blocks, "move": "deep", "seq": seq,
                            "passed": verdict.is_ok(), "walk": plan.json(),
                            "failure": verdict.err().map(|f| format!("{f:?}")),
                            "ms": t0.elapsed().as_millis() as u64}),
                )?;
                match verdict {
                    Ok(()) => {
                        checkpoint = (cur.clone(), seq, t);
                        deep_version = version;
                        deep_at = Instant::now();
                    }
                    Err(f) => {
                        if let Fail::Walk(a, b) = f {
                            hints.pairs.retain(|x| *x != (a, b));
                            hints.pairs.insert(0, (a, b));
                            hints.pairs.truncate(48);
                        }
                        rollback!(format!("deep check: {f:?}"));
                    }
                }
            }
        }};
    }
    while started.elapsed().as_secs_f64() < o.secs {
        if adder && version != deep_version && deep_at.elapsed().as_secs_f64() >= o.deep_secs {
            deep_check!();
        }
        if o.debug_rollback.is_some_and(|n| seq >= n) && rollbacks == 0 && seq > checkpoint.1 {
            rollback!("RL_DEBUG_ROLLBACK");
            continue;
        }
        // Pick a kind: gain per CPU second with an exploration floor; kinds
        // whose whole neighbourhood produced nothing new are dry until the
        // next acceptance.
        if slices_fresh {
            let mut groups = pin_groups(&cur);
            if strict_mode {
                let outs = std::mem::take(&mut groups[1]);
                groups[0].extend(outs);
            }
            slices = slice_candidates(&cur, &protected, fixed.then_some(&groups));
            slices.shuffle(&mut rng);
            slices_fresh = false;
        }
        if shift_fresh {
            shift_globals = shift_specs(None);
            shift_fresh = false;
        }
        let avail = (0..kinds)
            .filter(|&k| {
                enabled(k)
                    && !dry[k]
                    && (k != 7 || !slices.is_empty())
                    && (k != FOLD || plateau_left > 0)
            })
            .collect::<Vec<_>>();
        if avail.is_empty() {
            // Every neighbourhood is exhausted around the incumbent.
            if stuck_since.is_none() {
                stuck_since = Some(t_offset + started.elapsed().as_secs_f64());
                append(
                    &curve_path,
                    &json!({"t": stuck_since, "blocks": blocks, "box": bbox(&cur.world),
                            "move": "exhausted", "gain": 0}),
                )?;
            }
            // Randomised kinds (window triples, reroute spans, steiner radii)
            // can still produce new candidates: reopen them.
            for k in [3, 4, 6, SHIFT, FOLD] {
                dry[k] = false;
                sweeps[k].1 = sweeps[k].0.len();
            }
            tabu.retain(|_| rng.gen_bool(0.5));
            plateau_left = o.plateau;
            plateau_granted = true;
            if !(0..kinds).any(|k| enabled(k) && !dry[k] && (k != FOLD || plateau_left > 0)) {
                break;
            }
            continue;
        }
        let weight = |k: usize| {
            let s = &stats[k];
            (s.blocks_removed.max(0) as f64 + 1.0) / (s.secs + 5.0) + 0.02
        };
        let total = avail.iter().map(|&k| weight(k)).sum::<f64>();
        let mut pick = rng.gen_range(0.0..total);
        let mut kind = avail[0];
        for &k in &avail {
            pick -= weight(k);
            if pick <= 0.0 {
                kind = k;
                break;
            }
        }
        let ctx = Ctx {
            w: &cur.world,
            protected: &protected,
            base_unsupported: &allowed_unsupported,
        };
        let spins = shift_pins(&cur, fixed, strict_mode);
        let (box_lo, box_hi) = box_lohi(&cur.world).unwrap_or(([0; 3], [0; 3]));
        let sideways_ok = plateau_left > 0;
        // Seeded shift problems: while a sideways budget is left, or (for
        // the 2-step lookahead alone) once `shift` has no direct improvement.
        let seed_ok = sideways_ok || (o.lookahead && o.plateau > 0 && plateau_granted);
        let mut cands: Vec<Move> = std::mem::take(&mut retry)
            .into_iter()
            .filter(|m| m.slice.is_none() && m.pins.is_empty() && m.fresh_on(&cur.world))
            .collect();
        if kind == SHIFT {
            while let Some(spec) = shift_globals.pop() {
                if let Some(m) = shift_move(&cur, &spec, &spins, SHIFT) {
                    if m.gain() > 0 && !tabu.contains(&m.key()) {
                        produced_in_sweep[kind] += 1;
                        cands.push(m);
                    }
                }
            }
        }
        let mut fresh_count = 0usize;
        if kind == 7 {
            while cands.len() < batch {
                let Some((cut, count)) = slices.pop() else {
                    break;
                };
                let m = Move {
                    kind: 7,
                    edits: Vec::new(),
                    before: Vec::new(),
                    slice: Some((cut, version)),
                    slice_gain: count as isize,
                    pins: Vec::new(),
                    note: String::new(),
                };
                if !tabu.contains(&m.key()) {
                    cands.push(m);
                    fresh_count += 1;
                }
            }
            if slices.is_empty() {
                dry[7] = true;
            }
        } else {
            let mut scanned = 0usize;
            // Shift problems of this round, solved in parallel afterwards.
            let mut pending: Vec<ShiftSpec> = Vec::new();
            while cands.len() < batch && scanned < batch * 8 {
                let (list, cursor) = &mut sweeps[kind];
                if *cursor >= list.len() && !pending.is_empty() {
                    break;
                }
                if *cursor >= list.len() {
                    if !list.is_empty() && produced_in_sweep[kind] == 0 {
                        if kind == SHIFT && o.plateau > 0 && !plateau_granted {
                            // No improving shift left: allow sideways ones.
                            plateau_granted = true;
                            plateau_left = o.plateau;
                            produced_in_sweep[kind] = 1;
                        } else {
                            dry[kind] = true;
                        }
                    }
                    *list = sweep_for(kind, &cur.world, &mut rng);
                    *cursor = 0;
                    produced_in_sweep[kind] = 0;
                    if list.is_empty() || dry[kind] {
                        dry[kind] = true;
                        break;
                    }
                }
                let p = list[*cursor];
                *cursor += 1;
                scanned += 1;
                if at(&cur.world, p).kind.is_air() {
                    continue;
                }
                let mut ms: Vec<Move> = match kind {
                    0 => ctx.remove(p).into_iter().collect(),
                    1 => ctx.cascade(p).into_iter().collect(),
                    2 => {
                        let dir = [
                            Direction::East,
                            Direction::West,
                            Direction::North,
                            Direction::South,
                        ][rng.gen_range(0..4)];
                        let len = rng.gen_range(2..=8);
                        ctx.run(p, dir, len, rng.gen_bool(0.5))
                            .into_iter()
                            .collect()
                    }
                    3 => (0..3).filter_map(|_| ctx.reroute(p, &mut rng)).collect(),
                    4 | 5 => {
                        let side = if rng.gen_bool(0.5) { 3 } else { 4 };
                        let mut v = ctx
                            .window(p, side, &mut rng)
                            .into_iter()
                            .filter(|m| m.kind == kind)
                            .collect::<Vec<_>>();
                        v.shuffle(&mut rng);
                        v.truncate(batch);
                        v
                    }
                    6 => ctx.steiner(p, rng.gen_range(2..=4)).into_iter().collect(),
                    SHIFT => {
                        // A window around `p` (full height); with a sideways
                        // budget, sometimes `p` itself is forced to move.
                        const HALF: [usize; 10] = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48];
                        let axis = rng.gen_range(0..2);
                        let (ha, hb) = (HALF[rng.gen_range(0..10)], HALF[rng.gen_range(0..10)]);
                        let mut lo = [0usize; 3];
                        let mut hi = [0usize; 3];
                        let q = [p.0, p.1, p.2];
                        for (k, h) in [(axis, ha), (1 - axis, hb)] {
                            lo[k] = q[k].saturating_sub(h);
                            hi[k] = q[k] + h;
                        }
                        lo[2] = box_lo[2];
                        hi[2] = box_hi[2];
                        let seed = (seed_ok && rng.gen_bool(0.7)).then_some(p);
                        pending.push(ShiftSpec {
                            axis,
                            forward: rng.gen_bool(0.5),
                            liberal: rng.gen_bool(0.5),
                            window: Some((lo, hi)),
                            seed,
                        });
                        Vec::new()
                    }
                    FOLD => {
                        let keep = [0usize, 0, 15, 8, 4][rng.gen_range(0..5)];
                        ctx.fold(p, keep).into_iter().collect()
                    }
                    _ => Vec::new(),
                };
                ms.retain(|m| {
                    (m.gain() > 0 || (m.gain() == 0 && sideways_ok && m.kind >= SHIFT))
                        && !tabu.contains(&m.key())
                });
                {
                    // The same shift is found from many windows.
                    let mut seen = HashSet::new();
                    for c in &cands {
                        seen.insert(c.key());
                    }
                    ms.retain(|m| seen.insert(m.key()));
                }
                produced_in_sweep[kind] += ms.len();
                fresh_count += ms.len();
                cands.extend(ms);
            }
            if !pending.is_empty() {
                let cur_ref = &cur;
                let spins_ref = &spins;
                let lookahead = o.lookahead;
                let found = pending
                    .par_iter()
                    .map(|spec| {
                        shift_candidates(cur_ref, spec, spins_ref, fixed, strict_mode, lookahead)
                    })
                    .collect::<Vec<_>>();
                let mut seen = cands.iter().map(|c| c.key()).collect::<HashSet<_>>();
                for m in found.into_iter().flatten() {
                    if (m.gain() > 0 || (m.gain() == 0 && sideways_ok))
                        && !tabu.contains(&m.key())
                        && seen.insert(m.key())
                    {
                        produced_in_sweep[kind] += 1;
                        cands.push(m);
                    }
                }
            }
        }
        if cands.is_empty() {
            continue;
        }
        let _ = fresh_count;
        // Parallel filter.
        let hints_ref = &hints;
        let cur_ref = &cur;
        let allowed_ref = &allowed_unsupported;
        let start_ref = &start_iface;
        let cur_blocks = blocks;
        let cur_volume = volume(bbox(&cur.world));
        // `None`: rejected before simulation (support, interface contract,
        // or no shrink at all); such candidates go to the tabu list.
        let results = cands
            .par_iter()
            .map(|m| {
                let t0 = Instant::now();
                let verdict = (|| {
                    if let Some((cut, _)) = m.slice {
                        let next = slice_circuit(cur_ref, &cut)?;
                        let n = next.world.iter_block().len();
                        if !(n < cur_blocks
                            || (n == cur_blocks && volume(bbox(&next.world)) < cur_volume))
                        {
                            return None;
                        }
                        let before = allowed_ref
                            .iter()
                            .filter_map(|p| shifted(*p, &cut))
                            .collect::<HashSet<_>>();
                        if !unsupported_set(&next.world).is_subset(&before) {
                            return None;
                        }
                        if fixed && !ok(&check_contract(start_ref, &Iface::of_circuit(&next))) {
                            return None;
                        }
                        Some(filter(
                            &next,
                            &World::from(&next.world),
                            hints_ref,
                            filter_cases,
                        ))
                    } else {
                        let next = next_circuit(cur_ref, m)?;
                        if !ctx.supported(m, &next.world) {
                            return None;
                        }
                        if fixed && !ok(&check_contract(start_ref, &Iface::of_circuit(&next))) {
                            return None;
                        }
                        Some(filter(
                            &next,
                            &World::from(&next.world),
                            hints_ref,
                            filter_cases,
                        ))
                    }
                })();
                (verdict, t0.elapsed().as_secs_f64())
            })
            .collect::<Vec<_>>();
        let mut passing = Vec::new();
        for (m, (r, secs)) in cands.iter().zip(results) {
            let s = &mut stats[m.kind];
            s.tried += 1;
            s.secs += secs;
            match r {
                Some(Ok(())) => {
                    s.passed_filter += 1;
                    passing.push(m.clone());
                }
                Some(Err(Fail::Static(k))) => {
                    hints.bump(k);
                    tabu.insert(m.key());
                }
                _ => {
                    tabu.insert(m.key());
                }
            }
        }
        // Full checks, best gain first, one at a time on the live incumbent.
        passing.sort_by_key(|m| -m.gain());
        let mut accepted_any = false;
        let mut improved_any = false;
        let mut sideways_last = false;
        let mut incumbent_fails: Option<String> = None;
        for m in passing {
            if accepted_any {
                // The incumbent changed. A plain edit whose cells are
                // untouched goes straight to the full check on the new
                // incumbent (it passed the filter one step earlier); the rest
                // is refiltered next round.
                let direct = !sideways_last
                    && m.slice.is_none()
                    && m.pins.is_empty()
                    && m.gain() > 0
                    && m.fresh_on(&cur.world)
                    && Ctx {
                        w: &cur.world,
                        protected: &protected,
                        base_unsupported: &allowed_unsupported,
                    }
                    .supported(&m, &m.apply(&cur.world));
                if !direct {
                    if m.slice.is_none() && m.pins.is_empty() && retry.len() < 64 {
                        retry.push(m);
                    }
                    continue;
                }
            }
            let is_direct = accepted_any;
            direct_tried += usize::from(is_direct);
            let t0 = Instant::now();
            let Some(next) = next_circuit(&cur, &m) else {
                continue;
            };
            let old_box = volume(bbox(&cur.world));
            let new_blocks = next.world.iter_block().len();
            let improves = new_blocks < blocks
                || (new_blocks == blocks && volume(bbox(&next.world)) < old_box);
            let next_hash = world_hash(&next.world);
            let sideways = !improves
                && new_blocks == blocks
                && m.kind >= SHIFT
                && plateau_left > 0
                && !visited.contains(&next_hash);
            if !(improves || sideways) || (new_blocks == blocks && visited.contains(&next_hash)) {
                // Passed the filter but shrinks nothing: never again.
                no_shrink += 1;
                tabu.insert(m.key());
                continue;
            }
            let contract = check_contract(&start_iface, &Iface::of_circuit(&next));
            if fixed && !ok(&contract) {
                tabu.insert(m.key());
                continue;
            }
            let (bytes, back) = roundtrip(&next.world)?;
            // A gate-acyclic incumbent stays gate-acyclic (`Spec` keeps
            // `GateAcyclic`); the simulator alone would not notice a latent ring.
            let plan = acc_plan(seq + 1);
            let mut walk_ms = 0u64;
            let verdict = if keep_acyclic
                && grid_of(&World3D::from(&back)).is_none_or(|g| g.stages().is_none())
            {
                Err(Fail::Settle)
            } else {
                next.full(&back).and_then(|()| {
                    let t1 = Instant::now();
                    let r = next.walk_gate(&back, &hints.pairs, plan.as_ref());
                    walk_ms = t1.elapsed().as_millis() as u64;
                    r
                })
            };
            stats[m.kind].secs += t0.elapsed().as_secs_f64();
            match verdict {
                Ok(()) => {
                    // Incumbent = the re-read world at the canonical size.
                    let mut w = World3D::new(c0.world.size);
                    for (p, b) in &back.blocks {
                        w[*p] = *b;
                    }
                    let gain = blocks as isize - w.iter_block().len() as isize;
                    cur = next;
                    cur.world = w;
                    blocks = cur.world.iter_block().len();
                    version += 1;
                    protected = cur.protected();
                    allowed_unsupported = unsupported_set(&cur.world);
                    visited.insert(next_hash);
                    let s = &mut stats[m.kind];
                    s.accepted += 1;
                    s.blocks_removed += gain;
                    accepted_any = true;
                    direct_accepted += usize::from(is_direct);
                    sideways_last = sideways;
                    if sideways {
                        plateau_left -= 1;
                        sideways_accepted += 1;
                    } else {
                        improved_any = true;
                        plateau_left = 0;
                        plateau_granted = false;
                    }
                    strict_accepted += usize::from(contract.strict);
                    let t = t_offset + started.elapsed().as_secs_f64();
                    curve.push((t, blocks));
                    // Every accepted state is kept, so a later failure can be
                    // bisected: `step-<blocks>` for a move that removes
                    // blocks, `side-<index>-<blocks>` for an equal-count one
                    // (sideways steps and volume-only improvements).
                    seq += 1;
                    let file = if gain > 0 {
                        format!("step-{blocks:05}.nbt")
                    } else {
                        format!("side-{seq:05}-{blocks:05}.nbt")
                    };
                    std::fs::write(dir.join(&file), &bytes)?;
                    std::fs::write(dir.join("best.nbt"), &bytes)?;
                    std::fs::write(
                        dir.join("best.interface.json"),
                        serde_json::to_vec_pretty(&interface_json(&cur))?,
                    )?;
                    std::fs::write(
                        dir.join("best.outputs.json"),
                        serde_json::to_vec_pretty(&outputs_json(&cur))?,
                    )?;
                    append(
                        &curve_path,
                        &json!({"t": t, "blocks": blocks, "box": bbox(&cur.world),
                                "move": MOVE_KINDS[m.kind], "gain": gain,
                                "edits": m.edits.len(), "cut": m.slice.map(|(c, _)| format!("{c:?}")),
                                "verify_ms": t0.elapsed().as_millis() as u64,
                                "seq": seq, "file": file, "walk_ms": walk_ms,
                                "walk": plan.map(|p| p.json()),
                                "sideways": sideways, "pins_moved": m.pins.len(), "note": m.note,
                                "contract": contract.fixed_ok(), "strict": contract.strict}),
                    )?;
                }
                Err(f) => {
                    stats[m.kind].full_fail += 1;
                    tabu.insert(m.key());
                    match f {
                        Fail::Static(k) => hints.bump(k),
                        Fail::Transition(a, b) => {
                            if !hints.killers.contains(&(a, b)) {
                                hints.killers.insert(0, (a, b));
                                hints.killers.truncate(12);
                            }
                        }
                        Fail::Walk(a, b) => {
                            walk_fails += 1;
                            hints.pairs.retain(|x| *x != (a, b));
                            hints.pairs.insert(0, (a, b));
                            hints.pairs.truncate(48);
                            // The same transition on the incumbent: when it
                            // fails there too, the defect was accepted
                            // earlier (it slipped through its sample).
                            let w = World::from(&cur.world);
                            if !cur.operand_pair(&w, &torch_positions(&w), a, b) {
                                incumbent_fails = Some(format!("incumbent fails {a:?} -> {b:?}"));
                            }
                        }
                        Fail::AdderPair(_) | Fail::Settle => {}
                    }
                }
            }
            if incumbent_fails.is_some() {
                break;
            }
        }
        if let Some(reason) = incumbent_fails {
            if seq > checkpoint.1 {
                rollback!(reason);
                continue;
            }
            // The checkpoint itself fails the new pair: nothing earlier to
            // return to in this run.
            append(
                &curve_path,
                &json!({"t": t_offset + started.elapsed().as_secs_f64(), "blocks": blocks,
                        "move": "checkpoint-fails", "seq": seq, "reason": reason}),
            )?;
            eyre::bail!(
                "{}: the checkpoint fails a random-walk pair: {reason}",
                cur.name
            );
        }
        if accepted_any {
            if improved_any {
                stuck_since = None;
                dry = vec![false; kinds];
            } else {
                // A sideways step: the exhaustive window kinds are not
                // re-swept for it.
                for (k, d) in dry.iter_mut().enumerate() {
                    if k != 4 && k != 5 {
                        *d = false;
                    }
                }
            }
            slices_fresh = true;
            shift_fresh = true;
            // A slice shifts coordinates: restart every sweep.
            for s in sweeps.iter_mut() {
                s.1 = s.0.len();
            }
            produced_in_sweep = vec![1; kinds];
            if tabu.len() > 200_000 {
                tabu.clear();
            }
        }
        if last_beat.elapsed().as_secs_f64() > 60.0 {
            last_beat = Instant::now();
            let mut line = format!(
                "[{}] t={:.0}s blocks={} box={:?}",
                cur.name,
                t_offset + started.elapsed().as_secs_f64(),
                blocks,
                bbox(&cur.world)
            );
            for (k, s) in stats.iter().enumerate() {
                let _ = write!(
                    line,
                    " {}={}/{}/{}{}",
                    MOVE_KINDS[k],
                    s.accepted,
                    s.passed_filter,
                    s.tried,
                    if dry[k] { "d" } else { "" }
                );
            }
            println!("{line}");
        }
    }
    // The macros also reset the search state for the next round; nothing
    // reads it after this last check.
    #[allow(unused_assignments)]
    if adder && version != deep_version {
        deep_check!();
    }
    let t_end = t_offset + started.elapsed().as_secs_f64();
    let histogram = |w: &World3D| {
        let mut h = BTreeMap::new();
        for (_, b) in w.iter_block() {
            *h.entry(b.kind.name()).or_insert(0usize) += 1;
        }
        h
    };
    let summary = json!({
        "kinds_start": histogram(&c0.world), "kinds_best": histogram(&cur.world),
        "circuit": cur.name, "source": cur.source, "protocol": cur.protocol,
        "start_blocks": start_blocks, "start_box": bbox(&c0.world),
        "best_blocks": blocks, "best_box": bbox(&cur.world), "t_end": t_end,
        "t_offset": t_offset, "exhausted_at": stuck_since,
        "threads": o.threads, "seed": o.seed, "keeps_gate_acyclic": keep_acyclic,
        "pins": if strict_mode { "strict" } else if fixed { "fixed" } else { "free" },
        "contract_best": check_contract(&start_iface, &Iface::of_circuit(&cur)),
        "strict_accepted": strict_accepted, "no_shrink_tabu": no_shrink,
        "sideways_accepted": sideways_accepted, "plateau": o.plateau,
        "direct_full_checks": direct_tried, "direct_accepted": direct_accepted,
        "filter_cases": filter_cases, "moves_enabled": o.moves, "lookahead": o.lookahead,
        "from": o.from.as_ref().map(|p| p.display().to_string()),
        "moves": stats.iter().enumerate().map(|(k, s)| json!({
            "move": MOVE_KINDS[k], "tried": s.tried, "passed_filter": s.passed_filter,
            "full_fail": s.full_fail, "accepted": s.accepted, "blocks_removed": s.blocks_removed,
            "cpu_secs": s.secs,
        })).collect::<Vec<_>>(),
        "killers": hints.killers.len(),
        "accepted_seq": seq, "walk_pairs": hints.pairs,
        "acc_walk": acc_plan(0).map(|p| p.json()), "deep_walk": deep_plan(0, 0).map(|p| p.json()),
        "deep_secs": o.deep_secs, "deep_checks": deep_checks, "walk_fails": walk_fails,
        "rollbacks": rollbacks, "rolled_back_accepts": rolled_back,
        "debug_rollback": o.debug_rollback,
        "checkpoint_seq": checkpoint.1,
    });
    std::fs::write(
        dir.join(format!("summary-{:.0}.json", t_end)),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    std::fs::write(
        dir.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    append(
        &curve_path,
        &json!({"t": t_end, "blocks": blocks, "box": bbox(&cur.world), "move": "end", "gain": 0}),
    )?;
    Ok(Outcome {
        start: start_blocks,
        best: blocks,
        best_box: bbox(&cur.world),
        stats,
        curve,
    })
}

fn append(path: &Path, v: &serde_json::Value) -> eyre::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{v}")?;
    Ok(())
}

/// Order-independent content hash of a layout (cells, kinds, facings).
fn world_hash(w: &World3D) -> u64 {
    let mut h = 0u64;
    for (p, b) in w.iter_block() {
        h = h.wrapping_add(fxhash(&format!(
            "{},{},{},{},{:?}",
            p.0,
            p.1,
            p.2,
            b.kind.name(),
            b.direction
        )));
    }
    h
}

fn fxhash(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    })
}

/// Replace a circuit's layout by a saved one (same canonical size) and its
/// `.interface.json` when present.
fn load_into(c: &mut Circuit, path: &Path) -> eyre::Result<()> {
    let back = load_nbt(path)?;
    let mut w = World3D::new(c.world.size);
    for (p, b) in back.iter_block() {
        eyre::ensure!(
            in_bounds(&w, p),
            "{}: block outside the source box",
            path.display()
        );
        w[p] = b;
    }
    c.world = w;
    let iface = path.with_extension("interface.json");
    if iface.is_file() {
        read_interface(c, &iface)?;
    }
    Ok(())
}

// A 289-case walk missed these transitions on the 2581-, 2765- and
// 2643-block candidates. Exercise them on every accepted eight-bit move.
const ADDER8_REGRESSIONS: [((usize, usize), (usize, usize)); 4] = [
    ((63, 60), (93, 162)),
    ((187, 59), (75, 191)),
    ((244, 255), (222, 175)),
    ((252, 248), (139, 127)),
];

/// An additional sample for saved files (`RL_WALK_STEPS`): 20 seeded uniform
/// walks; the first failing walk in seed order, independent of how rayon
/// schedules the simulators. `RL_STRESS_STEPS` adds 20 carry-structured walks
/// (`WalkKind::Stress`) under their own seed.
fn sampled_walks(c: &Circuit, world: &World, steps: usize, kind: WalkKind) -> serde_json::Value {
    const SEED: u64 = 0xadda_8f00_deca_2026;
    const STRESS_SEED: u64 = 0x57e5_5f00_deca_2026;
    const WALKS: usize = 20;
    let seed = match kind {
        WalkKind::Uniform => SEED,
        WalkKind::Stress => STRESS_SEED,
    };
    let t0 = Instant::now();
    let failure = c
        .operand_walks(world, seed, WALKS, steps, kind, false)
        .first()
        .map(|f| {
            if f.settle {
                json!({"walk": f.walk, "error": "settle"})
            } else {
                json!({"walk": f.walk, "step": f.step, "prev": f.prev, "cur": f.cur})
            }
        });
    json!({"seed_hex": format!("{seed:016x}"), "walks": WALKS, "steps_per_walk": steps,
           "drives": WALKS * steps, "kind": kind, "idle_cycles": c.idle,
           "secs": t0.elapsed().as_secs_f64(),
           "passed": failure.is_none(), "first_failure": failure})
}

/// `RL_<key>` as a positive count, `None` when unset.
fn env_steps(key: &str) -> eyre::Result<Option<usize>> {
    match std::env::var(key) {
        Ok(s) => {
            let steps = s.parse::<usize>()?;
            eyre::ensure!(steps > 0, "{key} must be positive");
            Ok(Some(steps))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Independent re-verification of a saved NBT with the circuit's protocol.
pub(crate) fn verify_saved(c: &Circuit, path: &Path) -> eyre::Result<serde_json::Value> {
    let t0 = Instant::now();
    let bytes = std::fs::read(path)?;
    let world = NBTRoot::from_nbt_bytes(&bytes)?.to_world();
    let w3 = World3D::from(&world);
    // The stored layout's own exceptions to the support rule, before any
    // slice moved the interface.
    let base = c.base_unsupported();
    let start_iface = Iface::of_circuit(c);
    let start = c;
    let mut c = c.clone();
    let iface = path.with_extension("interface.json");
    if iface.is_file() {
        read_interface(&mut c, &iface)?;
    }
    let c = &c;
    // The interface contract against the start layout `c` was loaded with.
    let contract = check_contract(&start_iface, &Iface::of(&c.inputs, &c.outputs, &w3));
    // Slices shift positions, so compare counts: the search never adds an
    // unsupported block (each accepted step keeps the set within the shifted
    // previous one).
    let unsupported_now = unsupported_set(&w3).len();
    let new_unsupported = unsupported_now.saturating_sub(base.len());
    let verdict = c.full(&world);
    // `RL_EXHAUSTIVE=1`: for the adders, every input pair as a fresh static
    // case (65,536 for 8 bits), beyond the original 289-case protocol.
    let exhaustive = if std::env::var("RL_EXHAUSTIVE").is_ok_and(|v| v == "1") {
        adder_all_cases(c).map(|all| {
            let torches = torch_positions(&world);
            let bad = (0..all.cases.len())
                .into_par_iter()
                .find_first(|&k| !all.static_case(&world, k, &torches));
            json!({"static_cases": all.cases.len(), "passed": bad.is_none(), "first_failure": bad})
        })
    } else {
        None
    };
    let exhaustive_ok = exhaustive
        .as_ref()
        .is_none_or(|v| v["passed"] == json!(true));
    let (walks, stress) = if c.adder_width().is_some() {
        (
            env_steps("RL_WALK_STEPS")?
                .map(|steps| sampled_walks(c, &world, steps, WalkKind::Uniform)),
            env_steps("RL_STRESS_STEPS")?
                .map(|steps| sampled_walks(c, &world, steps, WalkKind::Stress)),
        )
    } else {
        (None, None)
    };
    let walks_ok = [&walks, &stress]
        .iter()
        .all(|w| w.as_ref().is_none_or(|v| v["passed"] == json!(true)));
    // The contract of the directory the fixture is stored in, and the start
    // layout's `GateAcyclic`, are part of `passed`.
    let required = path
        .components()
        .filter_map(|p| p.as_os_str().to_str())
        .find(|p| *p == "pins-fixed" || *p == "pins-strict");
    let contract_ok = match required {
        Some("pins-strict") => contract.fixed_ok() && contract.strict,
        Some(_) => contract.fixed_ok(),
        None => true,
    };
    let facts = spec_facts(&w3);
    let source_acyclic = grid_of(&start.world).is_some_and(|g| g.stages().is_some());
    let acyclic_ok = !source_acyclic || facts.gate_acyclic == Some(true);
    Ok(json!({
        "format": "redstone-compiler.real-lns-verification.v1",
        "exhaustive_static": exhaustive,
        "isolated_adder_pairs": c.name.starts_with("adder8").then_some(ADDER8_REGRESSIONS),
        "sampled_walks": walks,
        "stress_walks": stress,
        "circuit": c.name,
        "source": c.source,
        "nbt": path.strip_prefix(root()).unwrap_or(path).display().to_string(),
        "nbt_fnv1a64": format!("{:016x}", fxhash_bytes(&bytes)),
        "blocks": world.blocks.len(),
        "box": bbox(&w3),
        "protocol": c.protocol,
        "inputs": c.input_names, "outputs": c.outputs.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        "static_cases": c.cases.len(),
        "transitions": format!("{:?}", c.transitions),
        "transition_checks": match c.transitions {
            Transitions::Walk => c.cases.len(),
            _ => c.cases.len() * c.cases.len(),
        },
        "nbt_roundtrip": true,
        "unsupported_blocks": unsupported_now,
        "unsupported_blocks_in_source": base.len(),
        "new_unsupported_blocks": new_unsupported,
        "spec_facts": facts,
        "contract_start": c.source,
        "contract": contract,
        "contract_fixed": contract.fixed_ok(),
        "contract_required": required,
        "contract_required_ok": contract_ok,
        "gate_acyclic_required": source_acyclic,
        "passed": verdict.is_ok() && new_unsupported == 0 && exhaustive_ok && walks_ok
            && contract_ok && acyclic_ok,
        "failure": verdict.err().map(|f| format!("{f:?}")),
        "verification_ms": t0.elapsed().as_millis() as u64,
    }))
}

fn fxhash_bytes(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
        (h ^ *x as u64).wrapping_mul(0x100_0000_01b3)
    })
}

// ---------------------------------------------------------------------------
// Tests and runners
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn env_list(key: &str, default: &str) -> Vec<String> {
        std::env::var(key)
            .unwrap_or_else(|_| default.into())
            .split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect()
    }

    fn env_num<T: std::str::FromStr>(key: &str, default: T) -> T {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    #[test]
    fn adder8_saved_transition_regressions() -> eyre::Result<()> {
        let c = circuit("adder8")?;
        let dir = root().join("test/real_lns");
        for subdir in ["", "pins-fixed", "pins-strict"] {
            for entry in std::fs::read_dir(dir.join(subdir))? {
                let path = entry?.path();
                if !path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("adder8-")
                    || path.extension().is_none_or(|ext| ext != "nbt")
                {
                    continue;
                }
                let mut layout = c.clone();
                read_interface(&mut layout, &path.with_extension("interface.json"))?;
                let world = NBTRoot::from_nbt_bytes(&std::fs::read(&path)?)?.to_world();
                assert_eq!(
                    layout.adder8_regressions(&world, &torch_positions(&world)),
                    Ok(()),
                    "{}",
                    path.display()
                );
            }
        }
        Ok(())
    }

    /// The random operand walks accept the stored exact-chain adders, do not
    /// depend on scheduling, and reject a layout with one torch removed.
    #[test]
    fn real_lns_walks_smoke() -> eyre::Result<()> {
        for name in ["adder2x", "adder4x"] {
            let c = circuit(name)?;
            let (_, back) = roundtrip(&c.world)?;
            assert_eq!(c.full(&back), Ok(()), "{name}");
            let plan = WalkPlan::split(7, 4, 200, 200).unwrap();
            assert_eq!(c.walk_gate(&back, &[], Some(&plan)), Ok(()), "{name}");
            let torch = c
                .world
                .iter_block()
                .into_iter()
                .filter(|(_, b)| matches!(b.kind, BlockKind::Torch { .. }))
                .map(|(p, _)| p)
                .max()
                .unwrap();
            let mut broken = c.clone();
            broken.world[torch] = Block::default();
            let world = World::from(&broken.world);
            for kind in [WalkKind::Uniform, WalkKind::Stress] {
                let a = broken.operand_walks(&world, 7, 4, 100, kind, false);
                let b = broken.operand_walks(&world, 7, 4, 100, kind, false);
                assert_eq!(
                    a, b,
                    "{name} {kind:?}: scheduling changed the first failure"
                );
                let every = broken.operand_walks(&world, 7, 4, 100, kind, true);
                assert_eq!(a.first(), every.first(), "{name} {kind:?}");
            }
            assert!(
                matches!(
                    broken.walk_gate(&world, &[], Some(&plan)),
                    Err(Fail::Walk(..) | Fail::Settle)
                ),
                "{name}: a removed torch passes the walks"
            );
        }
        Ok(())
    }

    /// Every protocol accepts its stored layout and rejects a broken one.
    #[test]
    fn real_lns_protocol_smoke() -> eyre::Result<()> {
        let c = circuit("fa13x9")?;
        let (_, back) = roundtrip(&c.world)?;
        assert_eq!(c.full(&back), Ok(()));
        // Removing an output's torch breaks it.
        let mut broken = c.world.clone();
        let (_, out) = c.outputs[0].clone();
        broken[out] = Block::default();
        assert!(c.full(&World::from(&broken)).is_err());
        let ctx_protected = c.protected();
        assert!(ctx_protected.len() >= c.inputs.len() + c.outputs.len());
        // The stage check sees a latch's ring and none in the adder.
        let latch = load_nbt(&root().join("test/rs-latch-exact-2x3x3.nbt"))?;
        assert_eq!(spec_facts(&latch).gate_acyclic, Some(false));
        assert_eq!(spec_facts(&c.world).gate_acyclic, Some(true));
        // A cut deletes exactly the blocks it counts and keeps the interface.
        let base = circuit("fa-baseline")?;
        let cuts = slice_candidates(&base, &base.protected(), None);
        assert!(cuts.iter().any(|(c, _)| c.band.is_none()));
        assert!(cuts.iter().any(|(c, _)| c.band.is_some()));
        // Fixed-pin cuts move each pin group as a whole.
        let groups = pin_groups(&base);
        let fixed_cuts = slice_candidates(&base, &base.protected(), Some(&groups));
        assert!(!fixed_cuts.is_empty());
        let start = Iface::of_circuit(&base);
        let me = check_contract(&start, &start);
        assert!(me.fixed_ok() && me.strict, "{me:?}");
        for (cut, _) in &fixed_cuts {
            let next = slice_circuit(&base, cut).expect("interface survives");
            assert!(
                check_contract(&start, &Iface::of_circuit(&next)).groups,
                "{cut:?}"
            );
        }
        for (cut, count) in &cuts {
            let next = slice_circuit(&base, cut).expect("interface survives");
            assert_eq!(
                next.world.iter_block().len() + count,
                base.world.iter_block().len(),
                "{cut:?}"
            );
            for (_, p) in &next.outputs {
                assert!(!at(&next.world, *p).kind.is_air());
            }
        }
        // The minimum-cut shift: under the strict contract no pin moves, the
        // edit list removes exactly the blocks it claims, and at least one
        // whole-layout shift of the baseline adder passes the full protocol.
        let pins = shift_pins(&base, true, true);
        let mut passed = 0;
        for axis in [0usize, 1] {
            for forward in [false, true] {
                for liberal in [false, true] {
                    let spec = ShiftSpec {
                        axis,
                        forward,
                        liberal,
                        window: None,
                        seed: None,
                    };
                    let Some(m) = shift_move(&base, &spec, &pins, SHIFT) else {
                        continue;
                    };
                    assert!(m.gain() > 0 && m.pins.is_empty(), "{spec:?}");
                    let next = next_circuit(&base, &m).unwrap();
                    assert_eq!(
                        next.world.iter_block().len() as isize + m.gain(),
                        base.world.iter_block().len() as isize
                    );
                    let r = check_contract(&start, &Iface::of_circuit(&next));
                    assert!(r.fixed_ok() && r.strict, "{spec:?} {r:?}");
                    let (_, back) = roundtrip(&next.world)?;
                    passed += usize::from(next.full(&back).is_ok());
                }
            }
        }
        assert!(passed > 0, "no whole-layout shift of fa-baseline verifies");
        // With the output group free to move as one (fixed contract), a
        // shift that relocates pins relocates all outputs together.
        let pins = shift_pins(&base, true, false);
        for forward in [false, true] {
            let spec = ShiftSpec {
                axis: 0,
                forward,
                liberal: true,
                window: None,
                seed: None,
            };
            if let Some(m) = shift_move(&base, &spec, &pins, SHIFT) {
                let next = next_circuit(&base, &m).unwrap();
                assert!(
                    check_contract(&start, &Iface::of_circuit(&next)).groups,
                    "{spec:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "loads and fully verifies every real circuit; RL_CIRCUITS"]
    fn real_lns_probe() -> eyre::Result<()> {
        let names = env_list(
            "RL_CIRCUITS",
            "fa13x9,fa-baseline,fa-right,adder2,adder8,dec-native,dec-matrix",
        );
        for name in names {
            let c = circuit(&name)?;
            let t0 = Instant::now();
            let (_, back) = roundtrip(&c.world)?;
            let verdict = c.full(&back);
            let full_ms = t0.elapsed().as_millis();
            let world = World::from(&c.world);
            let torches = torch_positions(&world);
            let t1 = Instant::now();
            let ok1 = c.static_case(&world, 0, &torches);
            let static_ms = t1.elapsed().as_secs_f64() * 1e3;
            let unsupported = c.base_unsupported().len();
            let mut kinds = BTreeMap::new();
            for (_, b) in c.world.iter_block() {
                *kinds.entry(b.kind.name()).or_insert(0usize) += 1;
            }
            println!(
                "{name}: blocks={} size={:?} box={:?} cases={} {:?} full={verdict:?} in {full_ms} ms; \
                 one static {ok1} {static_ms:.2} ms; base unsupported={unsupported}; {kinds:?}",
                c.world.iter_block().len(),
                c.world.size,
                bbox(&c.world),
                c.cases.len(),
                c.transitions,
            );
        }
        Ok(())
    }

    /// `RL_CIRCUITS=a,b RL_SECS=600 RL_TAG=t RL_THREADS=4 [RL_RESUME=1]`.
    /// Circuits run concurrently, each on its own pool of `RL_THREADS`.
    #[test]
    #[ignore = "anytime LNS on real layouts; gated by RL_SECS"]
    fn real_lns_run() -> eyre::Result<()> {
        let secs: f64 = env_num("RL_SECS", 0.0);
        if secs <= 0.0 {
            return Ok(());
        }
        let names = env_list("RL_CIRCUITS", "fa13x9,adder2,adder8,dec-native");
        let opts = RunOptions {
            secs,
            threads: env_num("RL_THREADS", 4usize),
            seed: env_num("RL_SEED", 1u64),
            tag: std::env::var("RL_TAG").unwrap_or_else(|_| "run".into()),
            resume: std::env::var("RL_RESUME").is_ok_and(|v| v == "1"),
            pins_fixed: std::env::var("RL_PINS").is_ok_and(|v| v == "fixed"),
            pins_strict: std::env::var("RL_PINS").is_ok_and(|v| v == "strict"),
            from: None,
            plateau: env_num("RL_PLATEAU", 0usize),
            filter_cases: env_num("RL_FILTER_CASES", 64usize),
            moves: env_list("RL_MOVES", ""),
            lookahead: env_num("RL_LOOKAHEAD", 1usize) != 0,
            acc_uniform: env_num("RL_ACC_UNIFORM", 1000usize),
            acc_stress: env_num("RL_ACC_STRESS", 3000usize),
            deep_uniform: env_num("RL_DEEP_UNIFORM", 10_000usize),
            deep_stress: env_num("RL_DEEP_STRESS", 20_000usize),
            deep_secs: env_num("RL_DEEP_SECS", 180.0),
            debug_rollback: std::env::var("RL_DEBUG_ROLLBACK")
                .ok()
                .and_then(|v| v.parse().ok()),
        };
        // `name`, `name:threads` or `name:threads:start.nbt` (a saved layout
        // with its `.interface.json`, relative to the repository).
        let results = std::thread::scope(|s| {
            let handles = names
                .iter()
                .map(|item| {
                    let opts = &opts;
                    s.spawn(move || -> eyre::Result<(String, Outcome)> {
                        let mut parts = item.splitn(3, ':');
                        let n = parts.next().unwrap().to_owned();
                        let threads = match parts.next() {
                            Some(t) if !t.is_empty() => t.parse()?,
                            _ => opts.threads,
                        };
                        let from = parts.next().map(|p| root().join(p));
                        let c = circuit(&n)?;
                        let o = RunOptions {
                            secs: opts.secs,
                            threads,
                            seed: opts.seed,
                            tag: opts.tag.clone(),
                            resume: opts.resume,
                            pins_fixed: opts.pins_fixed,
                            pins_strict: opts.pins_strict,
                            from,
                            plateau: opts.plateau,
                            filter_cases: opts.filter_cases,
                            moves: opts.moves.clone(),
                            lookahead: opts.lookahead,
                            acc_uniform: opts.acc_uniform,
                            acc_stress: opts.acc_stress,
                            deep_uniform: opts.deep_uniform,
                            deep_stress: opts.deep_stress,
                            deep_secs: opts.deep_secs,
                            debug_rollback: opts.debug_rollback,
                        };
                        Ok((n, run(&c, &o)?))
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for r in results {
            let (name, o) = r?;
            let at = |t: f64| {
                o.curve
                    .iter()
                    .filter(|(x, _)| *x <= t)
                    .map(|(_, b)| *b)
                    .min()
                    .unwrap_or(o.start)
            };
            println!(
                "{name}: start {} -> best {} box {:?}; @60s {} @600s {} @3600s {}",
                o.start,
                o.best,
                o.best_box,
                at(60.0),
                at(600.0),
                at(3600.0)
            );
            for (k, s) in o.stats.iter().enumerate() {
                println!(
                    "   {:<10} tried {:>7} filter-pass {:>5} full-fail {:>4} accepted {:>4} removed {:>5} cpu {:.0}s",
                    MOVE_KINDS[k], s.tried, s.passed_filter, s.full_fail, s.accepted,
                    s.blocks_removed, s.secs
                );
            }
        }
        Ok(())
    }

    /// `RL_SPEC=circuit[:path],...`: `Spec` membership facts of the stored
    /// layout or a saved one (with its `.interface.json`), and the lever-mount
    /// repair when levers hang on non-solid blocks; writes the repaired layout
    /// next to `path` as `<stem>-mounted.nbt` with its verification.
    #[test]
    #[ignore = "Spec facts and lever mounts; RL_SPEC"]
    fn real_lns_spec() -> eyre::Result<()> {
        let mut rows = Vec::new();
        for item in env_list("RL_SPEC", "") {
            let (name, path) = match item.split_once(':') {
                Some((n, p)) => (n.to_owned(), Some(root().join(p))),
                None => (item.clone(), None),
            };
            let mut c = circuit(&name)?;
            if let Some(path) = &path {
                let back = load_nbt(path)?;
                let mut w = World3D::new(c.world.size);
                for (p, b) in back.iter_block() {
                    w[p] = b;
                }
                c.world = w;
                let iface = path.with_extension("interface.json");
                if iface.is_file() {
                    read_interface(&mut c, &iface)?;
                }
            }
            let facts = spec_facts(&c.world);
            let mut row = json!({"circuit": name, "nbt": path.as_ref().map(|p| p.display().to_string())
                .unwrap_or_else(|| c.source.clone()), "facts": facts});
            if facts.unmounted_levers > 0 {
                match mount_levers(&c)? {
                    Some((m, added)) => {
                        let mf = spec_facts(&m.world);
                        row["mounted"] = json!({"added": added, "facts": mf});
                        if let Some(path) = &path {
                            let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                            let out = path.with_file_name(format!("{stem}-mounted.nbt"));
                            let (bytes, _) = roundtrip(&m.world)?;
                            std::fs::write(&out, bytes)?;
                            std::fs::write(
                                out.with_extension("interface.json"),
                                serde_json::to_vec_pretty(&interface_json(&m))?,
                            )?;
                            std::fs::write(
                                out.with_extension("outputs.json"),
                                serde_json::to_vec_pretty(&outputs_json(&m))?,
                            )?;
                            let v = verify_saved(&c, &out)?;
                            std::fs::write(
                                out.with_extension("verification.json"),
                                serde_json::to_vec_pretty(&v)?,
                            )?;
                            row["mounted"]["nbt"] = json!(out.display().to_string());
                            row["mounted"]["verified"] = v["passed"].clone();
                        }
                    }
                    None => row["mounted"] = json!(null),
                }
            }
            println!("{row}");
            rows.push(row);
        }
        let out = root().join("target/real-lns/spec.jsonl");
        std::fs::create_dir_all(out.parent().unwrap())?;
        for r in rows {
            append(&out, &r)?;
        }
        Ok(())
    }

    /// `RL_WALKS=circuit:path[,circuit:path]`: only the seeded operand walks
    /// of the adders on saved layouts, counting every failure (for bisecting
    /// step files and measuring failure densities and cost). `RL_WALK_STEPS`
    /// uniform and `RL_STRESS_STEPS` stress drives per walk in `RL_WALKERS`
    /// walks from `RL_WALK_SEED`; appends to `target/real-lns/walks.jsonl`.
    #[test]
    #[ignore = "random operand walks on saved adder NBTs; RL_WALKS"]
    fn real_lns_walks() -> eyre::Result<()> {
        let uniform = env_num("RL_WALK_STEPS", 1000usize);
        let stress = env_num("RL_STRESS_STEPS", 1000usize);
        let walks = env_num("RL_WALKERS", 20usize).max(1);
        let seed = env_num("RL_WALK_SEED", 1u64);
        let out = root().join("target/real-lns/walks.jsonl");
        std::fs::create_dir_all(out.parent().unwrap())?;
        for item in env_list("RL_WALKS", "") {
            let (name, path) = item.split_once(':').unwrap();
            let mut c = circuit(name)?;
            let path = root().join(path);
            load_into(&mut c, &path)?;
            let world = World::from(&c.world);
            let mut line = json!({
                "circuit": name, "nbt": path.strip_prefix(root()).unwrap_or(&path).display().to_string(),
                "blocks": c.world.iter_block().len(), "seed": seed, "walks": walks,
            });
            for (key, kind, steps) in [
                ("uniform", WalkKind::Uniform, uniform),
                ("stress", WalkKind::Stress, stress),
            ] {
                let t0 = Instant::now();
                let fails = c.operand_walks(&world, seed, walks, steps, kind, true);
                line[key] = json!({
                    "drives": walks * steps, "failures": fails.len(),
                    "first": fails.iter().take(4).collect::<Vec<_>>(),
                    "secs": t0.elapsed().as_secs_f64(),
                });
            }
            println!("{line}");
            append(&out, &line)?;
        }
        Ok(())
    }

    /// `RL_MARGIN=circuit:path,...`: how close saved adders come to torch
    /// burnout (`Circuit::walk_margins`, an indicator read from the trace).
    /// For the seeded walks of `real_lns_walks` (`RL_WALK_STEPS`,
    /// `RL_STRESS_STEPS`, `RL_WALKERS`, `RL_WALK_SEED`): the histogram over
    /// passing drives of the most state changes of one torch inside a
    /// burnout window, and the number of failed drives. Appends to
    /// `target/real-lns/margins.jsonl`.
    #[test]
    #[ignore = "burnout margin of saved adder NBTs; RL_MARGIN"]
    fn real_lns_margin() -> eyre::Result<()> {
        let uniform = env_num("RL_WALK_STEPS", 100usize);
        let stress = env_num("RL_STRESS_STEPS", 100usize);
        let walks = env_num("RL_WALKERS", 20usize).max(1);
        let seed = env_num("RL_WALK_SEED", 1u64);
        let out = root().join("target/real-lns/margins.jsonl");
        std::fs::create_dir_all(out.parent().unwrap())?;
        for item in env_list("RL_MARGIN", "") {
            let (name, path) = item.split_once(':').unwrap();
            let mut c = circuit(name)?;
            let path = root().join(path);
            load_into(&mut c, &path)?;
            let world = World::from(&c.world);
            let mut line = json!({
                "circuit": name, "nbt": path.strip_prefix(root()).unwrap_or(&path).display().to_string(),
                "blocks": c.world.iter_block().len(), "seed": seed, "walks": walks,
                "window_cycles": BURNOUT_WINDOW, "burnout_toggles": BURNOUT_TOGGLES,
            });
            for (key, kind, steps) in [
                ("uniform", WalkKind::Uniform, uniform),
                ("stress", WalkKind::Stress, stress),
            ] {
                let t0 = Instant::now();
                let mut hist = c.walk_margins(&world, seed, walks, steps, kind);
                let failed = hist.pop();
                line[key] = json!({
                    "drives": walks * steps, "max_changes_histogram": hist,
                    "failed_drives": failed,
                    "secs": t0.elapsed().as_secs_f64(),
                });
            }
            println!("{line}");
            append(&out, &line)?;
        }
        Ok(())
    }

    /// `RL_DIAG=circuit:path,...` and `RL_PAIR=a,b,c,d`: the torches that
    /// change state most during the operand transition `(a, b) -> (c, d)` on
    /// a fresh simulator, with the cycles of the changes (read from the
    /// simulator trace, as in `Circuit::walk_margins`). Burnout is 8 toggles
    /// of one torch within 60 cycles, so this shows how close a layout's
    /// glitch trains are to it.
    #[test]
    #[ignore = "torch toggle trains of one adder transition; RL_DIAG, RL_PAIR"]
    fn real_lns_walk_diag() -> eyre::Result<()> {
        let pair = env_list("RL_PAIR", "63,60,93,162")
            .iter()
            .map(|v| v.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        for item in env_list("RL_DIAG", "") {
            let (name, path) = item.split_once(':').unwrap();
            let mut c = circuit(name)?;
            let path = root().join(path);
            load_into(&mut c, &path)?;
            let world = World::from(&c.world);
            let torches = torch_positions(&world);
            let mut sim = c.fresh(&world).unwrap();
            let (w0, e0) = c.operand_words(pair[0], pair[1]);
            let (w1, e1) = c.operand_words(pair[2], pair[3]);
            let first = c.drive_word(&mut sim, w0) && c.word_ok(&sim, e0, &torches);
            sim.advance_idle_cycles(c.idle)?;
            sim.set_trace_limit(5_000_000);
            sim.clear_trace();
            let is_torch = torches.iter().copied().collect::<HashSet<_>>();
            let driven = c.drive_word(&mut sim, w1);
            let second = driven && c.word_ok(&sim, e1, &torches);
            // Events aimed at each torch, with the torch state seen before.
            let mut per: BTreeMap<[usize; 3], Vec<(usize, bool)>> = BTreeMap::new();
            let (mut c0, mut c1) = (usize::MAX, 0);
            for e in sim.trace() {
                c0 = c0.min(e.cycle);
                c1 = c1.max(e.cycle);
                let t = e.target_position;
                if is_torch.contains(&Position(t[0], t[1], t[2])) {
                    per.entry(t)
                        .or_default()
                        .push((e.cycle, e.block_before.contains("is_on: true")));
                }
            }
            let mut rows = per
                .iter()
                .map(|(p, v)| {
                    let mut cycles = Vec::new();
                    for k in 1..v.len() {
                        if v[k].1 != v[k - 1].1 {
                            cycles.push(v[k].0 - c0);
                        }
                    }
                    let end = sim.world()[Position(p[0], p[1], p[2])].kind.is_powered();
                    if v.last().is_some_and(|l| l.1 != end) {
                        cycles.push(c1 - c0);
                    }
                    // Most toggles inside any 60-cycle window.
                    let window = (0..cycles.len())
                        .map(|i| {
                            cycles[i..]
                                .iter()
                                .take_while(|c| **c - cycles[i] <= 60)
                                .count()
                        })
                        .max()
                        .unwrap_or(0);
                    (window, cycles.len(), *p, cycles)
                })
                .collect::<Vec<_>>();
            rows.sort_by(|a, b| b.cmp(a));
            let burned = torches
                .iter()
                .filter(|p| sim.is_torch_burned_out(**p))
                .collect::<Vec<_>>();
            println!(
                "{name} {} blocks {} pair {pair:?}: first {first} second {second} cycles {} burned {burned:?}",
                path.strip_prefix(root()).unwrap_or(&path).display(),
                c.world.iter_block().len(),
                c1.saturating_sub(c0),
            );
            for (window, n, p, cycles) in rows.iter().take(4) {
                println!("   torch {p:?}: {n} toggles, {window} within 60 cycles, at {cycles:?}");
            }
        }
        Ok(())
    }

    /// `RL_CONTRACT=circuit:path[,circuit:path]`: the interface contract of a
    /// saved layout (with its `.interface.json`) against the circuit's start
    /// layout, clause by clause, without simulation. Appends to
    /// `target/real-lns/contract.jsonl`.
    #[test]
    #[ignore = "interface contract of saved NBTs; RL_CONTRACT"]
    fn real_lns_contract() -> eyre::Result<()> {
        let out = root().join("target/real-lns/contract.jsonl");
        std::fs::create_dir_all(out.parent().unwrap())?;
        for item in env_list("RL_CONTRACT", "") {
            let (name, path) = item.split_once(':').unwrap();
            let c0 = circuit(name)?;
            let path = root().join(path);
            let w = load_nbt(&path)?;
            let mut c = c0.clone();
            read_interface(&mut c, &path.with_extension("interface.json"))?;
            let r = check_contract(
                &Iface::of_circuit(&c0),
                &Iface::of(&c.inputs, &c.outputs, &w),
            );
            println!(
                "{name} {}: groups {} faces {} phi_levers {} strict {} | levers on hBoundary start {}/{} now {}/{} | shifts in {:?} out {:?} | {} violations {:?}",
                path.display(),
                r.groups,
                r.faces,
                r.phi_levers,
                r.strict,
                r.levers_start.1,
                r.levers_start.0,
                r.levers_now.1,
                r.levers_now.0,
                r.input_shift,
                r.output_shift,
                r.violations.len(),
                r.violations.iter().take(4).collect::<Vec<_>>()
            );
            append(
                &out,
                &json!({"circuit": name, "start": c0.source,
                        "nbt": path.strip_prefix(root()).unwrap_or(&path).display().to_string(),
                        "blocks": w.iter_block().len(), "box": bbox(&w),
                        "contract": r, "fixed_ok": r.fixed_ok()}),
            )?;
        }
        Ok(())
    }

    /// `RL_DUMP=circuit[:path],... RL_DUMP_DIR=dir`: ASCII layers of a layout
    /// (one file per circuit; rows are y, columns x) with its pins, for
    /// reading a layout by eye.
    #[test]
    #[ignore = "ASCII dump of layouts; RL_DUMP"]
    fn real_lns_dump() -> eyre::Result<()> {
        let dir = PathBuf::from(std::env::var("RL_DUMP_DIR").unwrap_or_else(|_| ".".into()));
        std::fs::create_dir_all(&dir)?;
        for item in env_list("RL_DUMP", "") {
            let (name, path) = match item.split_once(':') {
                Some((n, p)) => (n.to_owned(), Some(root().join(p))),
                None => (item.clone(), None),
            };
            let mut c = circuit(&name)?;
            if let Some(path) = &path {
                load_into(&mut c, path)?;
            }
            let w = &c.world;
            let Some((lo, hi)) = box_lohi(w) else {
                continue;
            };
            let mut text = String::new();
            let _ = writeln!(
                text,
                "{name} blocks {} lo {lo:?} hi {hi:?}",
                w.iter_block().len()
            );
            for (n, ps) in c.input_names.iter().zip(&c.inputs) {
                let _ = writeln!(text, "in {n} {ps:?}");
            }
            for (n, p) in &c.outputs {
                let _ = writeln!(text, "out {n} {p:?}");
            }
            for z in lo[2]..=hi[2] {
                let _ = writeln!(text, "z={z}");
                let _ = write!(text, "     ");
                for x in lo[0]..=hi[0] {
                    let _ = write!(text, "{}", x % 10);
                }
                let _ = writeln!(text);
                for y in lo[1]..=hi[1] {
                    let _ = write!(text, "{y:4} ");
                    for x in lo[0]..=hi[0] {
                        let b = at(w, Position(x, y, z));
                        let ch = match (b.kind, b.direction) {
                            (BlockKind::Air, _) => '.',
                            (BlockKind::Cobble { .. }, _) => '#',
                            (BlockKind::Redstone { .. }, _) => '+',
                            (BlockKind::Switch { .. }, _) => 'L',
                            (BlockKind::Repeater { .. }, Direction::East) => '<',
                            (BlockKind::Repeater { .. }, Direction::West) => '>',
                            (BlockKind::Repeater { .. }, Direction::North) => '^',
                            (BlockKind::Repeater { .. }, Direction::South) => 'v',
                            (BlockKind::Torch { .. }, Direction::Bottom) => 'i',
                            (BlockKind::Torch { .. }, Direction::East) => 'e',
                            (BlockKind::Torch { .. }, Direction::West) => 'w',
                            (BlockKind::Torch { .. }, Direction::North) => 'n',
                            (BlockKind::Torch { .. }, Direction::South) => 's',
                            _ => '?',
                        };
                        text.push(ch);
                    }
                    let _ = writeln!(text);
                }
            }
            let out = dir.join(format!("{}.txt", name.replace('@', "_")));
            std::fs::write(&out, text)?;
            println!("wrote {}", out.display());
        }
        Ok(())
    }

    /// `RL_VERIFY=circuit:path[,circuit:path]`: independent re-verification of
    /// saved NBTs; writes `<path>.verification.json`.
    #[test]
    #[ignore = "re-verifies saved NBTs; RL_VERIFY"]
    fn real_lns_verify() -> eyre::Result<()> {
        for item in env_list("RL_VERIFY", "") {
            let (name, path) = item.split_once(':').unwrap();
            let c = circuit(name)?;
            let path = root().join(path);
            let v = verify_saved(&c, &path)?;
            println!("{}", serde_json::to_string_pretty(&v)?);
            std::fs::write(
                path.with_extension("verification.json"),
                serde_json::to_vec_pretty(&v)?,
            )?;
            assert_eq!(v["passed"], json!(true));
        }
        Ok(())
    }
}

#[cfg(test)]
mod reroute_diag {
    use super::*;

    #[test]
    #[ignore = "diagnostic"]
    fn real_lns_reroute_diag() -> eyre::Result<()> {
        for name in ["fa-baseline", "adder2", "dec-matrix", "adder8"] {
            let c = circuit(name)?;
            let protected = c.protected();
            let base = c.base_unsupported();
            let ctx = Ctx {
                w: &c.world,
                protected: &protected,
                base_unsupported: &base,
            };
            let mut rng = StdRng::seed_from_u64(1);
            let (mut dust, mut deg, mut lens, mut found) = (0, [0usize; 7], Vec::new(), 0);
            let (mut st, mut st_gain) = (0usize, 0isize);
            for (p, b) in c.world.iter_block() {
                if !matches!(b.kind, BlockKind::Redstone { .. }) {
                    continue;
                }
                dust += 1;
                let d = p
                    .cardinal()
                    .into_iter()
                    .filter(|r| in_bounds(&c.world, *r) && ctx.is_wire(*r))
                    .count();
                deg[d] += 1;
                let path = ctx.wire_path(p);
                lens.push(path.len());
                for _ in 0..4 {
                    if ctx.reroute(p, &mut rng).is_some() {
                        found += 1;
                    }
                }
                for r in 2..=4 {
                    if let Some(m) = ctx.steiner(p, r) {
                        st += 1;
                        st_gain += m.gain();
                    }
                }
            }
            lens.sort();
            let stairs = c
                .world
                .iter_block()
                .into_iter()
                .filter(|(p, b)| {
                    matches!(b.kind, BlockKind::Redstone { .. })
                        && [p.up()]
                            .into_iter()
                            .chain(p.down())
                            .flat_map(|q| q.cardinal())
                            .any(|r| {
                                in_bounds(&c.world, r)
                                    && matches!(at(&c.world, r).kind, BlockKind::Redstone { .. })
                            })
                })
                .count();
            println!("{name}: dust {dust} same-plane degree {deg:?} path len median {} max {} reroute found {found} steiner {st} (gain sum {st_gain}) dust-with-stair-neighbour {stairs}", lens[lens.len()/2], lens.last().unwrap());
        }
        Ok(())
    }
}
