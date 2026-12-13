//! Construct whole circuits from RTL and check the exported NBT and named pins.
//! Uses deterministic geometry, with no cell library or search engine.
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use eyre::{ensure, ContextCompat, WrapErr};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::{OutputEndpoint, OutputMetadata};
use redstone_compiler::physical_cell::CellGlyph;
use redstone_compiler::transform::place_and_route::local_placer::shared::{CellKind, NorNetlist};
use redstone_compiler::world::position::Position;
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::World;
use serde_json::json;

#[path = "support/large_cases.rs"]
mod large_cases;
#[path = "support/large_matrix.rs"]
mod large_matrix;
use large_cases::Design;
use large_matrix::Plan;

const CYCLES: usize = 10_000;
const EVENTS: usize = 5_000_000;

#[derive(serde::Serialize, serde::Deserialize, PartialEq, Eq)]
struct Interface {
    inputs: Vec<OutputEndpoint>,
    outputs: Vec<OutputEndpoint>,
}

fn replay(
    world: &World,
    interface: &Interface,
    plan: &Plan,
    probes: &[Position],
    walk: &[usize],
) -> eyre::Result<()> {
    let torches = world
        .blocks
        .iter()
        .filter_map(|(p, b)| b.kind.is_torch().then_some(*p))
        .collect::<Vec<_>>();
    let mut sim = Simulator::from_settled_with_limits_and_trace(world, CYCLES, EVENTS, 0)?;
    let mut values = vec![0; plan.rows.len()];
    for (step, &case) in walk.iter().enumerate() {
        sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        let switches = interface
            .inputs
            .iter()
            .enumerate()
            .map(|(bit, p)| {
                values[bit] = ((case >> bit) & 1) as u64;
                (p.position(), values[bit] != 0)
            })
            .collect();
        sim.drive_inputs_with_limits(switches, CYCLES, EVENTS)
            .wrap_err_with(|| format!("drive {step}, input {case:#x}"))?;
        if let Some(pos) = torches.iter().find(|&&p| sim.is_torch_burned_out(p)) {
            eyre::bail!("burnout at {pos:?}, drive {step}, input {case:#x}");
        }
        plan.evaluate(&mut values);
        for (row, &pos) in probes.iter().enumerate() {
            ensure!(
                sim.world()[pos].kind.is_powered() == (values[row] & 1 == 0),
                "inverted rail {row} at {pos:?} mismatch, drive {step}, input {case:#x}"
            );
        }
        for ((name, row), port) in plan.outputs.iter().zip(&interface.outputs) {
            ensure!(
                *name == port.name
                    && sim.world()[port.position()].kind.is_powered() == (values[*row] & 1 != 0),
                "output {name} mismatch, drive {step}, input {case:#x}"
            );
        }
    }
    Ok(())
}

fn lower(source: &str) -> eyre::Result<(LogicalDesign, Plan)> {
    let logical = LogicalDesign::from_verilog_source(source)?;
    let graph = logical.lower_flat_logic_graph()?;
    let netlist = NorNetlist::from_logic_graph(&graph)?;
    Ok((logical, Plan::lower(&netlist)?))
}

fn run(design: Design, dir: &Path, read_only: bool, custom: Option<&Path>) -> eyre::Result<()> {
    let start = Instant::now();
    let source = design.source();
    let (logical, plan) = lower(&source)?;
    let logical_cases = design.check_logic(&plan)?;
    // Both the canonical ALU and its shared add/sub implementation must
    // pass the same exhaustive arithmetic check before physical replay.
    let (skew, delay) = if design == Design::Alu {
        let (_, reference) = lower(include_str!("../test/alu_display/alu8.v"))?;
        design.check_logic(&reference)?;
        (2, 4)
    } else {
        (0, 1)
    };
    let (layout, probes) = plan.place(skew)?;
    let mut document = layout.to_rcell(&logical.top);
    for glyph in document.glyphs.values_mut() {
        if let CellGlyph::Repeater { delay: ticks, .. } = glyph {
            *ticks = delay;
        }
    }
    let build = document.build()?;
    // The viewer preserves saved torch states when it loads the world.
    // Export the settled all-inputs-low state, avoiding a power-on transient.
    let nbt = Simulator::from_settled_with_limits_and_trace(
        &World::from(&build.world),
        CYCLES,
        EVENTS,
        0,
    )?
    .world()
    .to_nbt();
    let interface = Interface {
        inputs: layout
            .inputs
            .iter()
            .map(|(name, p, _)| OutputEndpoint::new(name.clone(), *p))
            .collect(),
        outputs: layout
            .outputs
            .iter()
            .map(|(name, p)| OutputEndpoint::new(name.clone(), *p))
            .collect(),
    };
    let mut metadata = json!(OutputMetadata::new(interface.outputs.clone()));
    metadata["inputs"] = json!(interface.inputs);
    let (walk, protocol) = if let Some(path) = custom {
        let cases: Vec<usize> = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            !cases.is_empty() && cases.iter().all(|&c| c < logical_cases),
            "empty or out-of-range input walk"
        );
        (cases, "custom_walk")
    } else {
        let protocol = if design == Design::Decoder {
            "all_256_ordered_pairs"
        } else {
            "directed_single_switch_walk"
        };
        (design.walk(), protocol)
    };
    if !read_only {
        fs::create_dir(dir)
            .wrap_err("expected a fresh output directory with an existing parent")?;
        fs::write(dir.join("source.v"), &source)?;
        fs::write(dir.join("logical.rcir"), logical.to_string())?;
        fs::write(dir.join("circuit.rcell"), document.to_string())?;
        fs::write(dir.join("circuit.nbt"), nbt.to_gzip_bytes()?)?;
        fs::write(
            dir.join("matrix.json"),
            serde_json::to_vec_pretty(&json!({
                "plan":plan, "inverted_rails":probes.iter().map(|p|[p.0,p.1,p.2]).collect::<Vec<_>>()
            }))?,
        )?;
        fs::write(
            dir.join("interface.json"),
            serde_json::to_vec_pretty(&interface)?,
        )?;
        fs::write(
            dir.join("circuit.outputs.json"),
            serde_json::to_vec_pretty(&metadata)?,
        )?;
    }
    ensure!(
        fs::read_to_string(dir.join("source.v"))? == source,
        "RTL differs from built-in source"
    );
    let pins: Interface = serde_json::from_slice(&fs::read(dir.join("interface.json"))?)?;
    ensure!(
        pins == interface
            && serde_json::from_slice::<serde_json::Value>(&fs::read(
                dir.join("circuit.outputs.json")
            )?)? == metadata,
        "physical pin map changed"
    );
    let world = NBTRoot::from_nbt_bytes(&fs::read(dir.join("circuit.nbt"))?)?.to_world();
    let expected = nbt.to_world();
    ensure!(
        world.size == expected.size && world.blocks == expected.blocks,
        "NBT differs from generated layout"
    );
    let built_ms = start.elapsed().as_millis();
    replay(&world, &pins, &plan, &probes, &walk)?;
    let instances = logical
        .module(&logical.top)
        .context("missing top module")?
        .instances
        .len();
    let repeaters = layout
        .cells
        .values()
        .filter(|c| matches!(c, CellKind::Repeater(_)))
        .count();
    let report = json!({
        "design": logical.top,
        "mapping": "triangular-nor-matrix",
        "source": "source.v",
        "instances": instances,
        "logical": {
            "exhaustive_cases": logical_cases,
            "input_bits": plan.inputs.len(),
            "output_bits": plan.outputs.len(),
            "nor_gates": plan.rows.len() - plan.inputs.len()
        },
        "physical": {
            "status": "passed_walk",
            "nbt_roundtrip": true,
            "blocks": world.blocks.len(),
            "dim": [layout.dim.0, layout.dim.1, layout.dim.2],
            "repeaters": repeaters,
            "repeater_delay_ticks": delay,
            "additional_repeaters_per_input_index": skew,
            "rail_probes_per_drive": probes.len(),
            "distinct_inputs": walk.iter().collect::<BTreeSet<_>>().len(),
            "protocol": protocol,
            "idle_cycles": MANUAL_INPUT_IDLE_CYCLES,
            "max_cycles": CYCLES,
            "max_events": EVENTS,
            "drives": walk.len(),
            "input_sequence": walk
        },
        "build_ms": built_ms,
        "total_ms": start.elapsed().as_millis()
    });
    if !read_only {
        fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    println!("{report}");
    Ok(())
}

fn main() -> eyre::Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    const USAGE: &str = "usage: spec_large <adder8|decoder|alu8> DIR [--replay [walk.json]]";
    ensure!(
        args.len() == 2 || ((3..=4).contains(&args.len()) && args[2] == "--replay"),
        USAGE
    );
    let design = match args[0].as_str() {
        "adder8" => Design::Adder,
        "decoder" => Design::Decoder,
        "alu8" => Design::Alu,
        _ => eyre::bail!(USAGE),
    };
    run(
        design,
        Path::new(&args[1]),
        args.len() >= 3,
        args.get(3).map(Path::new),
    )
}
