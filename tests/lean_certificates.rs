//! Roadmap M3: certificates for the Lean checker (`lake exe cert-check`).
//!
//! For every stored result that has both a world and a specification, this
//! test writes one JSON certificate to `target/lean-cert/`: the world's blocks,
//! the input levers and output (and probe) cells, and one row per checked
//! input case with the expected observation values and the settled state the
//! Rust verifier reached (lit torches/repeaters/levers, dust levels). The Lean
//! checker re-judges every row with `RedstoneFormal.Physics.settledOn` and the
//! output read-out; its soundness theorem is `Certificate.check_sound`.
//!
//! Format, trusted base and measured results: `docs/lean_certificate_checker.md`.
//!
//! Sources (all under `test/`):
//! * combinational `.rcell` cells with `expect` lines: every input row; the world
//!   is the stored `.nbt` when there is one, else the cell as built;
//! * the sequential cells' step sequences from the Exact tests (latches and
//!   flip-flops), one row per step;
//! * the BCD to 7-segment decoders in `test/alu_display/nbt/` whose interface
//!   file names the four input levers: 16 rows.
//!
//! Stored NBTs without a truth specification are listed in `manifest.json` as
//! skipped, with the reason.
//!
//! The block serialization mirrors `blocks_json` in `tests/lean_differential.rs`
//! (same JSON for a block); it is repeated here rather than shared so the two
//! fixtures can change independently.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use redstone_compiler::nbt::NBTRoot;
use redstone_compiler::physical_cell::{PhysicalCellBuild, PhysicalCellDocument};
use redstone_compiler::world::block::{BlockKind, Direction};
use redstone_compiler::world::position::Position;
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::{World, World3D};
use serde_json::{json, Value};

const FORMAT: &str = "redstone-compiler.lean-cert.v1";

/// Segment masks of `examples/whole_decoder_exact.rs` (`seg_i` is bit `i`).
const MASKS: [u8; 16] = [
    0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f, 0, 0, 0, 0, 0, 0,
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn out_dir() -> PathBuf {
    root().join("target").join("lean-cert")
}

fn pos_json(p: Position) -> Value {
    json!([p.0, p.1, p.2])
}

fn dir_name(direction: Direction) -> Option<&'static str> {
    match direction {
        Direction::East => Some("east"),
        Direction::West => Some("west"),
        Direction::North => Some("north"),
        Direction::South => Some("south"),
        _ => None,
    }
}

fn attach_name(direction: Direction) -> Option<&'static str> {
    match direction {
        Direction::Bottom => Some("floor"),
        d => dir_name(d),
    }
}

/// The certificate's block list, and the blocks outside the Lean v0 fragment.
fn blocks_json(world: &World3D) -> (Vec<Value>, Vec<Value>) {
    let mut blocks = Vec::new();
    let mut unsupported = Vec::new();
    for (p, block) in world.iter_block() {
        let pos = pos_json(p);
        let entry = match block.kind {
            BlockKind::Cobble { .. } => Some(json!({"pos": pos, "kind": "solid"})),
            BlockKind::Redstone { .. } => Some(json!({"pos": pos, "kind": "dust"})),
            BlockKind::Torch { .. } => attach_name(block.direction)
                .map(|a| json!({"pos": pos, "kind": "torch", "attach": a})),
            BlockKind::Switch { .. } => attach_name(block.direction)
                .map(|a| json!({"pos": pos, "kind": "switch", "attach": a})),
            BlockKind::Repeater { .. } => {
                dir_name(block.direction).map(|d| json!({"pos": pos, "kind": "repeater", "dir": d}))
            }
            _ => None,
        };
        match entry {
            Some(entry) => blocks.push(entry),
            None => unsupported.push(json!({
                "pos": pos,
                "kind": block.kind.name(),
                "direction": format!("{:?}", block.direction),
            })),
        }
    }
    (blocks, unsupported)
}

/// The settled state the simulator reached, plus diagnostics Lean v0 ignores.
fn state_json(sim: &Simulator) -> Value {
    let world = sim.world();
    let mut lit = Vec::new();
    let mut level = Vec::new();
    let (mut burned_out, mut locked, mut slow_repeaters) = (0usize, 0usize, 0usize);
    for (p, block) in world.iter_block() {
        match block.kind {
            BlockKind::Torch { is_on } => {
                if is_on {
                    lit.push(pos_json(p));
                }
                if sim.is_torch_burned_out(p) {
                    burned_out += 1;
                }
            }
            BlockKind::Switch { is_on } => {
                if is_on {
                    lit.push(pos_json(p));
                }
            }
            BlockKind::Repeater {
                is_on,
                is_locked,
                delay,
                ..
            } => {
                if is_on {
                    lit.push(pos_json(p));
                }
                if is_locked {
                    locked += 1;
                }
                if delay > 1 {
                    slow_repeaters += 1;
                }
            }
            BlockKind::Redstone { strength, .. } => {
                if strength > 0 {
                    level.push(json!([p.0, p.1, p.2, strength]));
                }
            }
            _ => {}
        }
    }
    json!({
        "lit": lit,
        "level": level,
        "rust": {
            "burned_out": burned_out,
            "locked": locked,
            "slow_repeaters": slow_repeaters,
        },
    })
}

struct Port {
    name: String,
    position: Position,
    role: &'static str,
}

struct Row {
    label: String,
    inputs: BTreeMap<String, bool>,
    expect: BTreeMap<String, bool>,
    state: Value,
    /// What Rust read at the observations (for the manifest only).
    rust_matches: bool,
}

struct Cert {
    id: String,
    family: &'static str,
    nbt: Option<String>,
    rcell: Option<String>,
    truth: &'static str,
    world: World3D,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    rows: Vec<Row>,
}

impl Cert {
    fn json(&self) -> (Value, Value) {
        let (blocks, unsupported) = blocks_json(&self.world);
        let size = self.world.size;
        let rows = self
            .rows
            .iter()
            .map(|row| {
                let mut v = row.state.clone();
                let o = v.as_object_mut().unwrap();
                o.insert("label".into(), json!(row.label));
                o.insert("inputs".into(), json!(row.inputs));
                o.insert("expect".into(), json!(row.expect));
                v
            })
            .collect::<Vec<_>>();
        let ports = |ports: &[Port]| {
            ports
                .iter()
                .map(|p| json!({"name": p.name, "pos": pos_json(p.position), "role": p.role}))
                .collect::<Vec<_>>()
        };
        let cert = json!({
            "format": FORMAT,
            "id": self.id,
            "source": {"nbt": self.nbt, "rcell": self.rcell, "truth": self.truth},
            "dim": [size.0, size.1, size.2],
            "blocks": blocks,
            "unsupported": unsupported,
            "inputs": ports(&self.inputs),
            "outputs": ports(&self.outputs),
            "rows": rows,
        });
        let summary = json!({
            "id": self.id,
            "family": self.family,
            "nbt": self.nbt,
            "rcell": self.rcell,
            "truth": self.truth,
            "dim": [size.0, size.1, size.2],
            "blocks": blocks.len() + unsupported.len(),
            "unsupported": unsupported.len(),
            "rows": self.rows.len(),
            "rust_rows_correct": self.rows.iter().filter(|r| r.rust_matches).count(),
            "rust_burned_out_rows": self.rows.iter().filter(|r| r.state["rust"]["burned_out"].as_u64() != Some(0)).count(),
            "rust_locked_rows": self.rows.iter().filter(|r| r.state["rust"]["locked"].as_u64() != Some(0)).count(),
        });
        (cert, summary)
    }
}

fn read_nbt(path: &Path) -> eyre::Result<World> {
    Ok(NBTRoot::from_nbt_bytes(&fs::read(path)?)?.to_world())
}

fn rel(path: &Path) -> String {
    path.strip_prefix(root())
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned()
}

/// Same kinds and directions at the same cells (states and box size may differ).
fn same_layout(a: &World3D, b: &World3D) -> bool {
    let shape = |w: &World3D| {
        w.iter_block()
            .into_iter()
            .map(|(p, b)| (p, b.kind.name(), b.direction))
            .collect::<Vec<_>>()
    };
    shape(a) == shape(b)
}

fn observations(document: &PhysicalCellDocument) -> Vec<Port> {
    document
        .probes
        .iter()
        .map(|p| Port {
            name: p.name.clone(),
            position: p.position,
            role: "probe",
        })
        .chain(document.outputs.iter().map(|o| Port {
            name: o.name.clone(),
            position: o.position,
            role: "output",
        }))
        .collect()
}

fn input_ports(build: &PhysicalCellBuild) -> Vec<Port> {
    build
        .input_contacts
        .iter()
        .flat_map(|(name, contacts)| {
            contacts.iter().map(move |&position| Port {
                name: name.clone(),
                position,
                role: "input",
            })
        })
        .collect()
}

/// A combinational cell: every input row, as `PhysicalCellDocument::verify`
/// simulates it, but on the stored NBT world when there is one.
fn combinational(stem: &str) -> eyre::Result<Option<(Cert, Option<String>)>> {
    let rcell = root().join("test").join(format!("{stem}.rcell"));
    let document: PhysicalCellDocument = fs::read_to_string(&rcell)?.parse()?;
    if document.expectations.is_empty() || document.inputs.is_empty() {
        return Ok(None);
    }
    let mut build = document.build()?;
    let nbt = root().join("test").join(format!("{stem}.nbt"));
    let mut note = None;
    let nbt_rel = if nbt.exists() {
        let world = World3D::from(&read_nbt(&nbt)?);
        if !same_layout(&world, &build.world) {
            note = Some("stored NBT differs from the RCELL build; NBT used".to_owned());
        }
        build.world = world;
        Some(rel(&nbt))
    } else {
        None
    };
    let names = build.inputs.keys().cloned().collect::<Vec<_>>();
    let mut rows = Vec::new();
    for mask in 0..1usize << names.len() {
        let inputs = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), mask & (1 << i) != 0))
            .collect::<BTreeMap<_, _>>();
        let case = document.simulate_case(&build, inputs.clone(), 0)?;
        rows.push(Row {
            label: format!("row {mask}"),
            inputs,
            rust_matches: case.actual == case.expected,
            expect: case.expected,
            state: state_json(&case.simulator),
        });
    }
    Ok(Some((
        Cert {
            id: stem.to_owned(),
            family: "combinational-rcell",
            nbt: nbt_rel,
            rcell: Some(rel(&rcell)),
            truth: "rcell-expect",
            inputs: input_ports(&build),
            outputs: observations(&document),
            world: build.world,
            rows,
        },
        note,
    )))
}

type Step = (Vec<(&'static str, bool)>, bool);

fn steps(list: &[(&[(&'static str, bool)], bool)]) -> Vec<Step> {
    list.iter().map(|(i, q)| (i.to_vec(), *q)).collect()
}

/// `check_global_dff_stress` in the Exact tests: 2048 single-input changes.
fn dff_stress() -> Vec<Step> {
    let (mut clk, mut d, mut q) = (false, false, false);
    let mut rng = 0x7284_9123_u64;
    let mut out = Vec::new();
    for _ in 0..2048 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let input = if rng >> 63 == 0 {
            d = !d;
            ("d", d)
        } else {
            clk = !clk;
            if !clk {
                q = d;
            }
            ("clk", clk)
        };
        out.push((vec![input], q));
    }
    out
}

/// A sequential cell, driven like `run_latch_fixture` in the Exact tests: the
/// NBT's stored state, then one step at a time; each step is a row whose
/// expected `q` is the specification's and whose state is where Rust settled.
fn sequential(stem: &str, sequence: Vec<Step>) -> eyre::Result<Cert> {
    let rcell = root().join("test").join(format!("{stem}.rcell"));
    let nbt = root().join("test").join(format!("{stem}.nbt"));
    let document: PhysicalCellDocument = fs::read_to_string(&rcell)?.parse()?;
    let build = document.build()?;
    let world = read_nbt(&nbt)?;
    let mut sim =
        Simulator::from_preserving_torch_states_with_limits_and_trace(&world, 256, 50_000, 0)
            .map_err(|e| eyre::eyre!("{}", e.message()))?;
    let input = |name: &str| {
        document
            .inputs
            .iter()
            .find(|i| i.name == name)
            .unwrap()
            .position
    };
    let q = document
        .outputs
        .iter()
        .find(|o| o.name == "q")
        .unwrap()
        .position;
    let mut values = document
        .inputs
        .iter()
        .map(|i| (i.name.clone(), false))
        .collect::<BTreeMap<_, _>>();
    let mut rows = vec![Row {
        label: "stored".into(),
        inputs: values.clone(),
        expect: BTreeMap::from([("q".to_owned(), false)]),
        rust_matches: !sim.world()[q].kind.is_powered(),
        state: state_json(&sim),
    }];
    for (index, (changes, expected)) in sequence.into_iter().enumerate() {
        sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        let states = changes.iter().map(|&(n, on)| (input(n), on)).collect();
        sim.change_state_with_limits(states, 256, 50_000)?;
        for (n, on) in &changes {
            values.insert((*n).to_owned(), *on);
        }
        rows.push(Row {
            label: format!("step {index} {changes:?}"),
            inputs: values.clone(),
            expect: BTreeMap::from([("q".to_owned(), expected)]),
            rust_matches: sim.world()[q].kind.is_powered() == expected,
            state: state_json(&sim),
        });
    }
    let outputs = document
        .outputs
        .iter()
        .map(|o| Port {
            name: o.name.clone(),
            position: o.position,
            role: "output",
        })
        .collect();
    Ok(Cert {
        id: stem.to_owned(),
        family: "sequential-rcell",
        nbt: Some(rel(&nbt)),
        rcell: Some(rel(&rcell)),
        truth: "step-sequence",
        inputs: input_ports(&build),
        outputs,
        world: World3D::from(&world),
        rows,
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

fn index(name: &str, prefix: &str) -> Option<usize> {
    name.strip_prefix(prefix)?.strip_prefix('_')?.parse().ok()
}

/// A BCD decoder NBT, checked like `audit_world` in `whole_decoder_exact`:
/// settle with every digit lever off, idle, drive the digit.
fn decoder(nbt: &Path, pins: Pins) -> eyre::Result<Cert> {
    let world = read_nbt(nbt)?;
    let mut rows = Vec::new();
    for (value, &mask) in MASKS.iter().enumerate() {
        let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 4096, 2_000_000, 0)
            .map_err(|e| eyre::eyre!("{}", e.message()))?;
        sim.advance_idle_cycles(61)?;
        let mut inputs = BTreeMap::new();
        let mut drive = Vec::new();
        for pin in &pins.inputs {
            let on = value & (1 << index(&pin.name, "digit").unwrap()) != 0;
            inputs.insert(pin.name.clone(), on);
            drive.push((
                Position(pin.position[0], pin.position[1], pin.position[2]),
                on,
            ));
        }
        sim.drive_inputs_with_limits(drive, 4096, 2_000_000)?;
        let mut expect = BTreeMap::new();
        let mut matches = true;
        for pin in &pins.outputs {
            let on = mask & (1 << index(&pin.name, "seg").unwrap()) != 0;
            let p = Position(pin.position[0], pin.position[1], pin.position[2]);
            matches &= sim.world()[p].kind.is_powered() == on;
            expect.insert(pin.name.clone(), on);
        }
        rows.push(Row {
            label: format!("digit {value}"),
            inputs,
            expect,
            rust_matches: matches,
            state: state_json(&sim),
        });
    }
    let port = |pin: &Pin, role| Port {
        name: pin.name.clone(),
        position: Position(pin.position[0], pin.position[1], pin.position[2]),
        role,
    };
    Ok(Cert {
        id: nbt.file_stem().unwrap().to_string_lossy().into_owned(),
        family: "bcd-decoder",
        nbt: Some(rel(nbt)),
        rcell: None,
        truth: "bcd-7seg-masks",
        inputs: pins.inputs.iter().map(|p| port(p, "input")).collect(),
        outputs: pins.outputs.iter().map(|p| port(p, "output")).collect(),
        world: World3D::from(&world),
        rows,
    })
}

fn sequential_specs() -> Vec<(&'static str, Vec<Step>)> {
    vec![
        (
            "rs-latch-exact-2x3x3",
            steps(&[
                (&[("s", true)], true),
                (&[("s", false)], true),
                (&[("r", true)], false),
                (&[("r", false)], false),
                (&[("s", true)], true),
                (&[("r", true)], false),
                (&[("s", false)], false),
                (&[("r", false)], false),
            ]),
        ),
        (
            "d-latch-exact-2x3x4",
            steps(&[
                (&[("d", true)], false),
                (&[("en", true)], true),
                (&[("d", false)], false),
                (&[("d", true)], true),
                (&[("en", false)], true),
                (&[("d", false)], true),
                (&[("en", true)], false),
                (&[("en", false)], false),
                (&[("d", true)], false),
            ]),
        ),
        (
            "dff-exact-2x6x4",
            steps(&[
                (&[("d", true)], false),
                (&[("clk", true)], false),
                (&[("clk", false)], true),
                (&[("d", false)], true),
                (&[("clk", true)], true),
                (&[("d", true)], true),
                (&[("d", false)], true),
                (&[("clk", false)], false),
                (&[("d", true)], false),
            ]),
        ),
        ("dff-global-2x7x4", dff_stress()),
        ("dff-global-fast-2x7x4", dff_stress()),
        ("dff-global-optimized", dff_stress()),
    ]
}

#[test]
fn m3_write_certificates() -> eyre::Result<()> {
    let dir = out_dir();
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let mut summaries = Vec::new();
    let mut skipped = Vec::new();
    let mut covered = BTreeSet::new();
    let mut emit =
        |cert: Cert, note: Option<String>, covered: &mut BTreeSet<String>| -> eyre::Result<()> {
            let (value, mut summary) = cert.json();
            if let Some(note) = note {
                summary["note"] = json!(note);
            }
            if let Some(nbt) = &cert.nbt {
                covered.insert(nbt.clone());
            }
            fs::write(
                dir.join(format!("{}.json", cert.id)),
                serde_json::to_string(&value)?,
            )?;
            summaries.push(summary);
            Ok(())
        };

    let sequential_stems = sequential_specs()
        .iter()
        .map(|(s, _)| s.to_string())
        .collect::<BTreeSet<_>>();
    let mut rcells = fs::read_dir(root().join("test"))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "rcell"))
        .collect::<Vec<_>>();
    rcells.sort();
    for path in rcells {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        if sequential_stems.contains(&stem) {
            continue;
        }
        match combinational(&stem)? {
            Some((cert, note)) => emit(cert, note, &mut covered)?,
            None => skipped.push(
                json!({"file": rel(&path), "reason": "rcell without expect lines or inputs"}),
            ),
        }
    }
    for (stem, sequence) in sequential_specs() {
        emit(sequential(stem, sequence)?, None, &mut covered)?;
    }
    let decoder_dir = root().join("test/alu_display/nbt");
    let mut nbts = fs::read_dir(&decoder_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "nbt"))
        .collect::<Vec<_>>();
    nbts.sort();
    for nbt in nbts {
        let pins_path = nbt.with_extension("outputs.json");
        let pins: Pins = serde_json::from_slice(&fs::read(&pins_path)?)?;
        let is_decoder = pins.outputs.iter().all(|p| index(&p.name, "seg").is_some());
        let has_digits = pins.inputs.len() == 4
            && pins
                .inputs
                .iter()
                .all(|p| index(&p.name, "digit").is_some_and(|i| i < 4));
        if is_decoder && has_digits {
            emit(decoder(&nbt, pins)?, None, &mut covered)?;
        } else {
            covered.insert(rel(&nbt));
            skipped.push(json!({
                "file": rel(&nbt),
                "reason": if is_decoder {
                    "interface file lists no input levers"
                } else {
                    "adder: interface file lists no input levers and no truth table is stored"
                },
            }));
        }
    }
    let mut top = fs::read_dir(root().join("test"))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "nbt"))
        .collect::<Vec<_>>();
    top.sort();
    for nbt in top {
        if !covered.contains(&rel(&nbt)) {
            let stem = nbt.file_stem().unwrap().to_string_lossy().into_owned();
            let reason = if root().join("test").join(format!("{stem}.rcell")).exists() {
                "rcell without expect lines or inputs"
            } else if nbt.with_extension("outputs.json").exists() {
                "interface file only, no truth specification"
            } else {
                "no interface or truth specification"
            };
            skipped.push(json!({"file": rel(&nbt), "reason": reason}));
        }
    }
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&json!({
            "format": "redstone-compiler.lean-cert-manifest.v1",
            "certificates": summaries,
            "skipped": skipped,
        }))?,
    )?;
    Ok(())
}
