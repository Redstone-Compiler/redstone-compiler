//! One simultaneous exact SAT model for the whole four-input seven-output decoder.
//! No physical cells, global routing, or window decomposition.
//! Usage: whole_decoder_exact FRESH_DIRECTORY XxYxZ SOLVER_SECONDS
//! WHOLE_WORKERS defaults to 1; WHOLE_PIN_CONTRACT=faces restricts input/output faces.
//! Solver seconds exclude encoding; orchestrators should enforce a wall timeout.
use std::path::PathBuf;
use std::time::{Duration, Instant};

use eyre::{ensure, ContextCompat};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::{OutputEndpoint, PlacedWorld};
use redstone_compiler::physical_cell::PhysicalCellDocument;
use redstone_compiler::transform::place_and_route::local_placer::exact::{
    CellKind, ExactLayout, ExactLocalPlacer, ExactOutcome, ExactPlacerConfig, NetDriver, NorNetlist,
};
use redstone_compiler::world::position::DimSize;
use redstone_compiler::world::simulator::Simulator;
#[path = "support/whole_cofactor.rs"]
mod whole_cofactor;
#[path = "support/whole_gate_cones.rs"]
mod whole_gate_cones;
#[path = "support/whole_topology.rs"]
mod whole_topology;
const MASKS: [u8; 16] = [
    0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f, 0, 0, 0, 0, 0, 0,
];
fn index(name: &str, prefix: &str) -> eyre::Result<usize> {
    Ok(name
        .strip_prefix(prefix)
        .and_then(|s| s.strip_prefix('_'))
        .context("unexpected endpoint name")?
        .parse()?)
}
fn read_display(sim: &mut Simulator, placed: &PlacedWorld, value: usize) -> eyre::Result<u8> {
    sim.advance_idle_cycles(61)?;
    let inputs = placed
        .inputs
        .iter()
        .map(|p| Ok((p.position(), value & (1 << index(&p.name, "digit")?) != 0)))
        .collect::<eyre::Result<Vec<_>>>()?;
    sim.drive_inputs_with_limits(inputs, 4096, 2_000_000)?;
    let mut display = 0u8;
    for output in &placed.outputs {
        let bit = index(&output.name, "seg")?;
        ensure!(bit < 7, "unexpected segment");
        if sim.world()[output.position()].kind.is_powered() {
            display |= 1 << bit;
        }
    }
    ensure!(
        !sim.world()
            .iter_block()
            .iter()
            .any(|(p, _)| sim.is_torch_burned_out(*p)),
        "torch burnout"
    );
    Ok(display)
}
fn check(sim: &mut Simulator, placed: &PlacedWorld, value: usize) -> eyre::Result<()> {
    let display = read_display(sim, placed, value)?;
    ensure!(
        display == MASKS[value],
        "input {value}, got {display:#04x}, expected {:#04x}",
        MASKS[value]
    );
    Ok(())
}

/// Read the physical coordinates anew and compare every emitted bit against
/// the BCD specification, independently of the placer's symbolic labels.
fn replay_partial(path: &std::path::Path, claimed: u64) -> eyre::Result<serde_json::Value> {
    Ok(replay_partial_wires(path, claimed)?.0)
}

fn read_partial_layout(path: &std::path::Path) -> eyre::Result<PlacedWorld> {
    let cell = std::fs::read_to_string(path)?
        .parse::<PhysicalCellDocument>()?
        .build()?;
    Ok(PlacedWorld {
        inputs: cell
            .inputs
            .into_iter()
            .map(|(n, p)| OutputEndpoint::new(n, p))
            .collect(),
        outputs: cell
            .outputs
            .into_iter()
            .map(|(n, p)| OutputEndpoint::new(n, p))
            .collect(),
        world: cell.world,
    })
}

fn replay_partial_wires(path: &std::path::Path, claimed: u64) -> eyre::Result<(serde_json::Value, std::collections::BTreeMap<redstone_compiler::world::position::Position,u64>)> {
    let placed = read_partial_layout(path)?;
    let bytes = placed.world.to_nbt().to_gzip_bytes()?;
    let world = NBTRoot::from_nbt_bytes(&bytes)?.to_world();
    audit_world(&placed, &world, claimed)
}

fn audit_world(placed: &PlacedWorld, world: &redstone_compiler::world::World, claimed: u64) -> eyre::Result<(serde_json::Value, std::collections::BTreeMap<redstone_compiler::world::position::Position,u64>)> {
    ensure!(
        placed
            .inputs
            .iter()
            .map(|p| p.name.clone())
            .collect::<std::collections::BTreeSet<_>>()
            == (0..4).map(|i| format!("digit_{i}")).collect()
            && placed
                .outputs
                .iter()
                .map(|p| p.name.clone())
                .collect::<std::collections::BTreeSet<_>>()
                == (0..7).map(|i| format!("seg_{i}")).collect(),
        "incomplete decoder interface"
    );
    ensure!(placed.inputs.len() == 4 && placed.outputs.len() == 7 &&
        placed.inputs.iter().chain(&placed.outputs).all(|pin| world.size.bound_on(pin.position())),
        "malformed decoder port positions");
    for pin in &placed.inputs {
        ensure!(placed.world[pin.position()].kind.is_switch(), "input {} is not a switch", pin.name);
    }
    for pin in &placed.outputs {
        let kind = placed.world[pin.position()].kind;
        ensure!(kind.is_repeater() || kind.is_redstone() || kind.is_torch(), "output {} is not a readable device", pin.name);
    }
    let mut actual = Vec::new();
    let mut correct_bits = 0;
    let mut correct_segments = 0x7fu8;
    let mut settled_correct_rows = [u16::MAX; 7];
    let mut record_bits = |row: usize, got: Option<u8>| {
        for (bit, rows) in settled_correct_rows.iter_mut().enumerate() {
            if !got.is_some_and(|value| (value ^ MASKS[row]) & (1 << bit) == 0) {
                *rows &= !(1 << row);
            }
        }
    };
    let mut compatible = [0u64; 16];
    let solid_taps = std::env::var("WHOLE_WARM_SOLID_TAPS").is_ok_and(|v| v != "0");
    let mut wire_signatures = world
        .blocks
        .iter()
        .filter_map(|(p,b)| {
            let pin = b.kind.is_redstone() || b.kind.is_torch() || b.kind.is_repeater();
            (pin || solid_taps && b.kind.is_cobble()).then_some((*p, pin, 0u16))
        })
        .collect::<Vec<_>>();
    for (from, &expected) in MASKS.iter().enumerate() {
        let mut start = Simulator::from_settled_with_limits_and_trace(&world, 4096, 2_000_000, 0)?;
        let value = read_display(&mut start, &placed, from).ok();
        record_bits(from, value);
        actual.push(value);
        if let Some(v) = value {
            correct_bits += 7 - (v ^ expected).count_ones();
            for (p, _, f) in &mut wire_signatures {
                if start.world()[*p].kind.is_powered() {
                    *f |= 1 << from;
                }
            }
        }
        correct_segments &= value.map_or(0, |v| !(v ^ expected));
        if value.is_none() {
            for row in 0..16 { record_bits(row, None); }
            continue;
        }
        for (to, &want) in MASKS.iter().enumerate() {
            let observed = read_display(&mut start.clone(), &placed, to).ok();
            record_bits(to, observed);
            correct_segments &= observed.map_or(0, |v| !(v ^ want));
            if value == Some(expected) && observed == Some(want) {
                compatible[from] |= 1 << to;
            }
        }
    }
    let cases = |mask: u64| {
        (0..16)
            .filter(|&r| mask & (1 << r) != 0)
            .collect::<Vec<_>>()
    };
    let joint = |mask: u64| cases(mask).iter().all(|&i| compatible[i] & mask == mask);
    ensure!(
        joint(claimed),
        "claimed ordered transitions failed after reloading partial RCELL"
    );
    let static_mask = (0..16)
        .filter(|&i| actual[i] == Some(MASKS[i]))
        .fold(0u64, |s, i| s | (1 << i));
    let mut candidate = static_mask;
    let mut best = claimed;
    while candidate != 0 {
        let score = |m: u64| (m.count_ones(), (m & 0x3ff).count_ones());
        if candidate & claimed == claimed && score(candidate) > score(best) && joint(candidate) {
            best = candidate;
        }
        candidate = (candidate - 1) & static_mask;
    }
    let mut shared_sites = std::collections::BTreeMap::<_, Vec<_>>::new();
    for pin in &placed.outputs {
        let p = pin.position();
        shared_sites
            .entry([p.0, p.1, p.2])
            .or_default()
            .push(&pin.name);
    }
    // Which segments have no possible tap on this unchanged set of blocks?
    // This is a static necessary condition; a nonempty candidate set still
    // needs checks for all transitions and for the public interface.
    let missing_taps = |rows: u16| {
        (0..7)
            .filter(|&s| {
                let target = MASKS
                    .iter()
                    .enumerate()
                    .fold(0u16, |m, (r, &v)| m | (u16::from(v & (1 << s) != 0) << r));
                wire_signatures
                    .iter()
                    .all(|(_, pin, f)| !pin || (f ^ target) & rows != 0)
            })
            .collect::<Vec<_>>()
    };
    let all_settled = actual.iter().all(Option::is_some);
    let report=serde_json::json!({
        "actual_segments": actual,
        "complete_segments": (0..7).filter(|i| correct_segments & (1<<i) != 0)
            .map(|i| format!("seg_{i}")).collect::<Vec<_>>(),
        "distinct_output_sites": shared_sites.len(),
        "static_segments_without_any_tap": all_settled.then(||missing_taps(u16::MAX)),
        "missing_taps_after_one_more_row": all_settled.then(||(0..16).map(|r| missing_taps(best as u16 | (1<<r))).collect::<Vec<_>>()),
        "aliased_outputs": shared_sites.values().filter(|pins|pins.len()>1).collect::<Vec<_>>(),
        "static_correct_bits": correct_bits,
        "verified_segment_rows": settled_correct_rows,
        "static_matches": cases(static_mask),
        "transition_compatible_cases": cases(best),
        "ordered_transitions": best.count_ones().pow(2),
    });
    let settled = if all_settled { wire_signatures.into_iter().map(|(p,_,f)|(p,u64::from(f))).collect() } else { Default::default() };
    Ok((report,settled))
}

/// Reload the actual exported artifact. A full search and an equivalent
/// final detector stage use the same physical acceptance test.
/// Serialize the solved arrangement with the actual zero-input device states.
fn settled_decoder_nbt(placed: &PlacedWorld) -> eyre::Result<Vec<u8>> {
    let world = placed.world.to_nbt().to_world();
    let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 4096, 2_000_000, 0)?;
    check(&mut sim, placed, 0)?;
    let bytes = sim.world().to_nbt().to_gzip_bytes()?;
    let imported = NBTRoot::from_nbt_bytes(&bytes)?.to_world();
    // This is the startup policy of the interactive viewer.
    let mut loaded = Simulator::from_preserving_torch_states_with_limits_and_trace(&imported, 4096, 2_000_000, 0)?;
    for from in 0..16 {
        for to in 0..16 {
            check(&mut loaded, placed, from)?;
            check(&mut loaded, placed, to)?;
        }
    }
    Ok(bytes)
}

fn check_exported_decoder(bytes: &[u8], placed: &PlacedWorld) -> eyre::Result<()> {
    let world = NBTRoot::from_nbt_bytes(bytes)?.to_world();
    for value in 0..16 {
        let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 4096, 2_000_000, 0)?;
        check(&mut sim, placed, value)?;
    }
    let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 4096, 2_000_000, 0)?;
    for from in 0..16 {
        for to in 0..16 {
            check(&mut sim, placed, from)?;
            check(&mut sim, placed, to)?;
        }
    }
    Ok(())
}
fn main() -> eyre::Result<()> {
    tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::INFO)
        .try_init()
        .ok();
    let number = |name: &str, fallback: usize| -> eyre::Result<usize> {
        Ok(std::env::var(name)
            .ok()
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(fallback))
    };
    let args = std::env::args().collect::<Vec<_>>();
    if args.get(1).is_some_and(|arg| arg == "--export-verified") {
        ensure!(args.len() == 4, "expected decoder RCELL and destination NBT");
        let placed = read_partial_layout(std::path::Path::new(&args[2]))?;
        let bytes = settled_decoder_nbt(&placed)?;
        check_exported_decoder(&bytes, &placed)?;
        std::fs::write(&args[3], bytes)?;
        return Ok(());
    }
    if args.get(1).is_some_and(|arg| arg == "--check-nbt") {
        ensure!(args.len() == 4, "expected NBT and interface JSON");
        #[derive(serde::Deserialize)]
        struct Pins { inputs: Vec<OutputEndpoint>, outputs: Vec<OutputEndpoint> }
        let pins: Pins = serde_json::from_slice(&std::fs::read(&args[3])?)?;
        let world = NBTRoot::from_nbt_bytes(&std::fs::read(&args[2])?)?.to_world();
        let placed = PlacedWorld { world: (&world).into(), inputs: pins.inputs, outputs: pins.outputs };
        println!("{}", serde_json::to_string_pretty(&audit_world(&placed, &world, 0)?.0)?);
        return Ok(());
    }
    if args.get(1).is_some_and(|arg| arg == "--trim-native-stage") {
        ensure!(matches!(args.len(), 5 | 6), "expected prior-dir output-dir seconds [measured-netlist]");
        return whole_cofactor::trim_stage(args[2].as_ref(), args[3].as_ref(), Duration::from_secs(args[4].parse()?), args.get(5).map(|p|p.as_ref()));
    }
    if args.get(1).is_some_and(|arg| arg == "--wire-functions" || arg == "--wire-sites") {
        let path = args.get(2).context("missing partial RCELL path")?;
        let (_, measured) = replay_partial_wires(std::path::Path::new(path), 0)?;
        if args[1] == "--wire-sites" {
            let sites = measured.into_iter().map(|(p,f)| ([p.0,p.1,p.2], f)).collect::<Vec<_>>();
            println!("{}", serde_json::to_string(&sites)?);
            return Ok(());
        }
        let functions = measured.into_values().collect::<std::collections::BTreeSet<_>>();
        println!("{}", serde_json::to_string(&functions)?);
        return Ok(());
    }
    if args.get(1).is_some_and(|arg| arg == "--check-partial") {
        let path = args.get(2).context("missing partial RCELL path")?;
        println!(
            "{}",
            serde_json::to_string_pretty(&replay_partial(std::path::Path::new(path), 0)?)?
        );
        return Ok(());
    }
    let directory = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("target/alu-display/whole-decoder-exact"),
    );
    let dims = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("3x8x4")
        .split('x')
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(dims.len() == 3, "expected XxYxZ");
    ensure!(dims.iter().all(|&n| n > 0), "dimensions must be positive");
    let seconds = args
        .get(3)
        .map(String::as_str)
        .unwrap_or("30")
        .parse::<u64>()?;
    std::fs::create_dir_all(&directory)?;
    ensure!(
        !directory.join("attempt.json").exists(),
        "use a fresh attempt directory"
    );
    let source = format!(
        "{}\n{}",
        include_str!("../test/alu_display/bcd_to_7seg_minimized.v"),
        include_str!("../test/alu_display/bcd_digit_to_7seg.v")
    );
    let logical = LogicalDesign::from_verilog_source(&source)?;
    std::fs::write(directory.join("source.v"), source)?;
    std::fs::write(directory.join("logical.rcir"), logical.to_string())?;
    let graph = logical.lower_flat_logic_graph()?;
    let truth = graph.truth_table()?;
    ensure!(
        truth.input_names.len() == 4 && truth.output_tables.len() == 7,
        "expected four inputs/seven outputs"
    );
    for mask in 0..16 {
        let mut digit = 0;
        for (i, name) in truth.input_names.iter().enumerate() {
            if mask & (1 << i) != 0 {
                digit |= 1 << index(name, "digit")?;
            }
        }
        for (name, values) in &truth.output_tables {
            ensure!(
                values[mask] == (MASKS[digit] & (1 << index(name, "seg")?) != 0),
                "flattened graph truth mismatch"
            );
        }
    }
    let alternate = std::env::var_os("WHOLE_EQUIVALENT_NETLIST").map(PathBuf::from);
    let placer = if let Some(path) = &alternate {
        let text = std::fs::read_to_string(path)?;
        let netlist = NorNetlist::from_text(&text)?;
        ensure!(netlist.state.is_empty(), "whole decoder requires combinational logic");
        std::fs::write(directory.join("chosen-logic.nor"), text)?;
        ExactLocalPlacer::from_netlist(netlist)
    } else {
        ExactLocalPlacer::new(&graph)?
    };
    let connectivity = std::env::var("WHOLE_CONNECTIVITY").unwrap_or("off".into());
    let flatten = number("WHOLE_FLATTEN", usize::from(connectivity != "off"))? != 0;
    let placer = if flatten {
        ExactLocalPlacer::from_netlist(placer.netlist().flatten_positive_logic()?)
    } else {
        placer
    };
    let net_values = placer.netlist().net_values();
    ensure!(
        placer.netlist().input_names() == truth.input_names,
        "transformed input order differs"
    );
    let output_names = placer.netlist().outputs.iter().map(|(n,_)| n).collect::<std::collections::BTreeSet<_>>();
    ensure!(
        output_names.len() == placer.netlist().outputs.len()
            && output_names == truth.output_tables.keys().collect(),
        "transformed output names differ from original RTL"
    );
    for (name, net) in &placer.netlist().outputs {
        ensure!(
            net_values[*net] == truth.output_tables[name],
            "transformed output differs"
        );
    }
    std::fs::write(directory.join("graph.txt"), format!("{graph:#?}"))?;
    std::fs::write(
        directory.join("nor.txt"),
        format!("{:#?}", placer.netlist()),
    )?;
    let mut config = ExactPlacerConfig::new(DimSize(dims[0], dims[1], dims[2]));
    let max_repeaters = std::env::var("WHOLE_MAX_REPEATERS")
        .ok()
        .map(|raw| raw.parse::<u32>())
        .transpose()?;
    if let Some(limit) = max_repeaters {
        config
            .model_params
            .insert("max_repeaters".into(), rsdsl::IValue::Int(i64::from(limit)));
    }
    config.time_limit = Some(Duration::from_secs(seconds));
    config.workers = std::env::var("WHOLE_WORKERS")
        .unwrap_or("1".into())
        .parse()?;
    ensure!(config.workers > 0, "workers must be positive");
    config.tuning.lazy_power_ranks = number("WHOLE_LAZY_POWER_RANKS", 0)? != 0;
    config.tuning.source_region_side = number("WHOLE_SOURCE_REGION", 0)?;
    let logical_ms = number("WHOLE_PREFER_LOGICAL_MS", 0)?;
    config.tuning.prefer_forward_slices = number("WHOLE_FORWARD_SLICES", 0)? != 0;
    config.tuning.graph_source_tiles = number("WHOLE_GRAPH_TILES", 0)?;
    config.tuning.graph_region_radius = number("WHOLE_GRAPH_REGIONS", 0)?;
    config.tuning.graph_routing_guides = number("WHOLE_GRAPH_TUBES", 0)? != 0;
    config.tuning.graph_phase_guidance = number("WHOLE_GRAPH_PHASES", 0)? != 0;
    config.tuning.graph_distance_band = number("WHOLE_GRAPH_DISTANCE_BAND", 0)?;
    config.tuning.graph_path_variants=number("WHOLE_GRAPH_PATH_VARIANTS",0)?;
    config.tuning.graph_path_cover = number("WHOLE_GRAPH_PATH_COVER", 0)? != 0;
    config.tuning.graph_joint_paths = number("WHOLE_GRAPH_JOINT_PATHS", 0)? != 0;
    config.tuning.graph_pack_ms = number("WHOLE_GRAPH_PACK_MS",0)?;
    config.tuning.graph_pack_merge_distance = number("WHOLE_GRAPH_PACK_MERGE",0)?;
    config.tuning.graph_pack_trial = number("WHOLE_GRAPH_PACK_TRIAL",0)? != 0;
    let graph_core_ms = number("WHOLE_GRAPH_CORE_MS", 0)?;
    config.tuning.graph_core_slice = (graph_core_ms > 0).then(|| Duration::from_millis(graph_core_ms as u64));
    config.tuning.prefer_fanin_distance = number("WHOLE_FANIN_DISTANCE", 0)?;
    let wire_ms = number("WHOLE_PREFER_WIRE_MS", 0)?;
    ensure!(
        wire_ms == 0 || logical_ms == 0,
        "choose one temporary preference"
    );
    let prefer_ms = wire_ms.max(logical_ms);
    config.tuning.prefer_wire_centers = wire_ms > 0;
    config.tuning.prefer_logical_order =
        (prefer_ms > 0).then(|| Duration::from_millis(prefer_ms as u64));
    config.tuning.refine_torch_functions = number("WHOLE_REFINE_INVERTERS", 0)? != 0;
    config.tuning.stage_passive_closure = number("WHOLE_STAGE_PASSIVE_CLOSURE", 0)? != 0;
    config.tuning.stage_output_cones = number("WHOLE_OUTPUT_CONES", 0)? != 0;
    config.tuning.stage_passive_joins = number("WHOLE_PASSIVE_JOINS", 0)? != 0;
    config.tuning.source_neighborhood = number("WHOLE_SOURCE_NEIGHBORHOOD", 0)?;
    config.tuning.stage_local_branch = number("WHOLE_LOCAL_BRANCH", 0)? != 0;
    config.tuning.stage_edit_radius = std::env::var("WHOLE_STAGE_EDITS").ok()
        .map(|s| s.parse()).transpose()?;
    config.tuning.stage_volume_per_source = number("WHOLE_STAGE_VOLUME", 0)?;
    config.tuning.stage_block_allowance = number("WHOLE_STAGE_BLOCKS", 0)?;
    config.tuning.learn_source_masks = number("WHOLE_LEARN_SOURCE_MASKS", 0)?;
    config.tuning.all_row_islands = number("WHOLE_ALL_ROW_ISLANDS", 0)? != 0;
    config.tuning.ground_whole_cases = number("WHOLE_GROUND_CASES", 0)? != 0;
    config.tuning.output_supply_partitions = number("WHOLE_OUTPUT_SUPPLY", 0)?;
    config.tuning.bus_strength_rows = number("WHOLE_BUS_STRENGTH_ROWS", 0)?;
    config.tuning.bus_power_partitions = number("WHOLE_BUS_PARTITIONS", 0)?;
    config.tuning.bus_power = number("WHOLE_BUS_POWER", 0)? != 0;
    config.tuning.output_cone_sweeps = number("WHOLE_REVERSE_SWEEPS", 0)?;
    config.tuning.power_sweeps = number("WHOLE_POWER_SWEEPS", 0)?;
    config.tuning.power_sweep_rows = number("WHOLE_SWEEP_ROW_MASK", 65535)? as u64;
    config.tuning.gather_power = number("WHOLE_GATHER_POWER", 0)? != 0;
    config.tuning.origin_subset_limit = number("WHOLE_ORIGIN_SUBSETS", 0)?;
    config.tuning.origin_rank_layers = number("WHOLE_ORIGIN_LAYERS", 0)?;
    config.tuning.origin_plane_cuts = number("WHOLE_ORIGIN_PLANES", 0)? != 0;
    ensure!(
        !config.tuning.origin_plane_cuts || config.tuning.origin_subset_limit > 0,
        "original source plane cuts require WHOLE_ORIGIN_SUBSETS"
    );
    config.tuning.signal_forest = number("WHOLE_SIGNAL_FOREST", 0)? != 0;
    config.tuning.direct_input_inverters=number("WHOLE_DIRECT_INPUT_INVERTERS",0)?!=0;
    config.tuning.source_derivation = number("WHOLE_SOURCE_DERIVATION", 0)? != 0;
    config.tuning.eager_feedback = number("WHOLE_EAGER_FEEDBACK", 0)? != 0;
    config.tuning.driver_region_side = number("WHOLE_DRIVER_REGION", 0)?;
    config.tuning.influence_region_side = number("WHOLE_INFLUENCE_REGION", 0)?;
    config.tuning.stage_reachability = number("WHOLE_STAGE_REACHABILITY", 0)? != 0;
    config.tuning.focus_port_functions = number("WHOLE_FOCUS_PORTS", 0)? != 0;
    config.tuning.incremental_port_bits = number("WHOLE_PORT_BITS", 0)? != 0;
    config.tuning.project_port_rows = number("WHOLE_PROJECT_PORT_ROWS", 0)? != 0;
    config.tuning.raw_port_waveforms = number("WHOLE_RAW_PORT_WAVEFORMS", 0)? != 0;
    config.tuning.project_electrical_rows = number("WHOLE_PROJECT_ELECTRICAL_ROWS", 0)? != 0;
    config.tuning.stage_free_new_blocks = number("WHOLE_FREE_NEW_BLOCKS", 0)? != 0;
    config.tuning.project_port_support = number("WHOLE_PORT_SUPPORT", 0)? != 0;
    config.tuning.port_path_region_side = number("WHOLE_PORT_PATH_REGION", 0)?;
    config.tuning.lazy_port_paths = number("WHOLE_LAZY_PORT_PATHS", 0)? != 0;
    config.tuning.easy_port_rows = number("WHOLE_EASY_PORT_ROWS", 0)? != 0;
    config.tuning.distinct_port_functions = number("WHOLE_DISTINCT_PORTS", 0)? != 0;
    config.tuning.simulate_ports_first = number("WHOLE_SIMULATE_PORTS_FIRST", 0)? != 0;
    if let Ok(rows) = std::env::var("WHOLE_START_ROWS") {
        for r in rows.split(',') {
            let r = r.trim().parse::<u32>()?;
            ensure!(r < 16, "invalid decoder input row");
            config.tuning.starting_port_rows |= 1u64 << r;
        }
    }
    config.tuning.port_error_limit = std::env::var("WHOLE_PORT_ERRORS")
        .ok()
        .map(|raw| raw.parse())
        .transpose()?;
    config.tuning.stage_input_cases = number("WHOLE_STAGE_INPUT_CASES", 0)? != 0;
    config.max_refinements = number("WHOLE_MAX_REFINEMENTS", config.max_refinements)?;
    config.tuning.checkpoint_phases = number("WHOLE_CHECKPOINT_PHASES", 0)? != 0;
    config.tuning.checkpoint_source_limits=number("WHOLE_WARM_TORCH_LIMITS",0)?!=0;
    config.tuning.checkpoint_junctions=number("WHOLE_WARM_JUNCTIONS",0)?!=0;
    config.tuning.checkpoint_paired_junctions=number("WHOLE_WARM_PAIRED_JUNCTIONS",0)?!=0;
    config.tuning.checkpoint_solid_taps = number("WHOLE_WARM_SOLID_TAPS", 0)? != 0;
    config.tuning.repair_port_bits = number("WHOLE_REPAIR_PORT_BITS", 0)? != 0;
    config.tuning.share_partial_outputs = number("WHOLE_SHARE_PARTIAL_OUTPUTS", 0)? != 0;
    config.tuning.audit_public_pins = number("WHOLE_AUDIT_PUBLIC_PINS", 0)? != 0;
    let resume = std::env::var_os("WHOLE_RESUME_PARTIAL").map(PathBuf::from);
    let mut resume_embedding = serde_json::Value::Null;
    if let Some(prior) = &resume {
        ensure!(
            config.tuning.project_port_rows && config.tuning.stage_local_branch,
            "resuming a partial layout requires projected ports and local branching"
        );
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(prior.join("attempt.json"))?)?;
        ensure!(
            metadata["mode"] == "whole-model-exact"
                && metadata["status"] == "unknown"
                && metadata["partial_rcell_roundtrip"] == true,
            "expected a verified partial native Exact attempt"
        );
        ensure!(
            std::fs::read(prior.join("source.v"))? == std::fs::read(directory.join("source.v"))?,
            "different decoder RTL"
        );
        let rcell = prior.join("partial-truth-rows.rcell");
        let (replay, measured) = replay_partial_wires(&rcell, config.tuning.starting_port_rows)?;
        for r in replay["transition_compatible_cases"]
            .as_array()
            .context("missing replayed rows")?
        {
            config.tuning.starting_port_rows |=
                1u64 << r.as_u64().context("invalid replayed row")?;
        }
        let mut layout = ExactLayout::from_rcell(&std::fs::read_to_string(rcell)?.parse()?)?;
        ensure!(layout.dim.0 <= config.dim.0 && layout.dim.1 <= config.dim.1 && layout.dim.2 <= config.dim.2,
            "previous layout does not fit the new search box");
        let wires = if config.tuning.checkpoint_phases { measured } else { Default::default() };
        let offset = whole_cofactor::seed(&mut config, layout.clone(), wires);
        if layout.dim != config.dim {
            let shift = |p: &mut redstone_compiler::world::position::Position| {
                p.0 += offset[0];
                p.1 += offset[1];
            };
            layout.dim = config.dim;
            layout.cells.clone_from(&config.tuning.starting_cells);
            for (_, p, _) in &mut layout.inputs { shift(p); }
            for (_, p) in &mut layout.outputs { shift(p); }
            let embedded = directory.join("translated-partial.rcell");
            std::fs::write(&embedded, layout.to_rcell("translated_partial").to_string())?;
            let proof = replay_partial(&embedded, config.tuning.starting_port_rows)?;
            ensure!(replay["actual_segments"] == proof["actual_segments"],
                "translated checkpoint changed the measured display");
            resume_embedding = serde_json::json!({"offset": offset, "ordered_transitions": proof["ordered_transitions"]});
        }
        config.tuning.next_port_row = MASKS
            .iter()
            .enumerate()
            .filter(|(r, _)| config.tuning.starting_port_rows & (1 << r) == 0)
            .filter_map(|(r, &expected)| {
                replay["actual_segments"][r]
                    .as_u64()
                    .map(|actual| (r, (actual ^ u64::from(expected)).count_ones()))
            })
            .min_by_key(|&(r, errors)| (errors, r))
            .map(|(r, _)| r);
        if let Ok(requested) = std::env::var("WHOLE_NEXT_PORT_ROW") {
            let r: usize = requested.parse()?;
            ensure!(
                r < 16 && config.tuning.starting_port_rows & (1 << r) == 0
                    && replay["actual_segments"][r].as_u64().is_some(),
                "next repair row must be an unresolved input that settled in the checkpoint"
            );
            config.tuning.next_port_row = Some(r);
        }
        if config.tuning.incremental_port_bits {
            if let Some(r) = config.tuning.next_port_row {
                let diff = replay["actual_segments"][r].as_u64().unwrap() ^ u64::from(MASKS[r]);
                config.tuning.next_row_matching_ports = (0..7)
                    .filter(|i| diff & (1 << i) == 0)
                    .map(|i| format!("seg_{i}"))
                    .collect();
            }
        }
    }
    config.tuning.physical_cut_rounds = number("WHOLE_PHYSICAL_CUT_ROUNDS", 0)?;
    config.tuning.isolate_logical_stages = number("WHOLE_ISOLATE_STAGES", 0)? != 0;
    let logical_stage_ms = number("WHOLE_LOGICAL_STAGE_MS", 0)?;
    if logical_stage_ms > 0 {
        config.tuning.logical_stage_budget = Some(Duration::from_millis(logical_stage_ms as u64));
    }
    config.seed = number("WHOLE_SEED", 1)? as u32;
    config.optimize = number("WHOLE_OPTIMIZE", 0)? != 0;
    if config.optimize {
        config.solution_progress = Some(directory.join("incumbents"));
    }
    let delay = number("WHOLE_DELAY", 0)?;
    config.timing = delay > 0;
    config.stage_levels = number("WHOLE_STAGE_LEVELS", if delay > 0 { delay + 1 } else { 24 })?;
    config.rank_levels = number("WHOLE_RANK_LEVELS", 24)?;
    if config.timing {
        ensure!(
            config.stage_levels >= delay,
            "stage bound below output delay"
        );
        config.output_delays = truth
            .output_tables
            .keys()
            .map(|name| (name.clone(), delay))
            .collect();
    }
    for (env, param) in [
        ("WHOLE_LAZY_DUST_MERGE", "lazy_dust_merge"),
        ("WHOLE_SPARSE_COVERS", "sparse_solid_covers"),
        ("WHOLE_SHARE_PAIR_TESTS", "share_pair_tests"),
        ("WHOLE_BUS_LABELS", "bus_label_equality"),
        ("WHOLE_GROUPED_FEEDS", "grouped_feed_coverage"),
        ("WHOLE_BINARY_CASE_RANKS", "binary_case_ranks"),
        ("WHOLE_COMPACT_LABELS", "compact_signal_labels"),
        ("WHOLE_CANONICAL", "canonical_source_ranks"),
        ("WHOLE_SYMMETRY", "symmetry_breaking"),
    ] {
        config
            .model_params
            .insert(param.into(), rsdsl::IValue::Bool(number(env, 0)? != 0));
    }
    let raw_bits = number("WHOLE_RAW_TRUTH_BITS", 0)? != 0;
    if raw_bits {
        config
            .model_params
            .insert("raw_truth_bits".into(), rsdsl::IValue::Bool(true));
    }
    let case_rank = number(
        "WHOLE_CASE_RANK",
        if connectivity == "merged" { 8 } else { 0 },
    )?;
    config.model_params.insert(
        "case_rank_levels".into(),
        rsdsl::IValue::Int(case_rank as i64),
    );
    let output_mode = std::env::var("WHOLE_OUTPUT_MODE").unwrap_or("driving".into());
    ensure!(
        output_mode == "driving" || output_mode == "observable",
        "unknown output mode"
    );
    if output_mode == "driving" {
        config.driving_outputs = truth.output_tables.keys().cloned().collect();
    }
    // Optional synthesis restriction: realize each distinct logical NOR function
    // with one torch. Coordinates, attachment and ALL wiring remain free. This
    // is not a preservation lemma for arbitrary equivalent circuit topologies.
    let topology_rank = number("WHOLE_TOPOLOGY_RANK", 24)?;
    let duplicate_torches = number("WHOLE_DUPLICATE_LOGICAL_TORCHES", 0)? != 0;
    ensure!(!duplicate_torches || connectivity == "off", "duplicated logical torches use the electrical model without topology uniqueness");
    config.tuning.duplicate_origin_torches = duplicate_torches;
    let logical_torches = (duplicate_torches && config.tuning.origin_subset_limit == 0) || number("WHOLE_LOGICAL_TORCHES", 0)? != 0 || connectivity != "off";
    if connectivity == "factored" || (connectivity == "off" && logical_torches) {
        // Keep the source existence units in the mandatory final suffix.
        // During a source milestone only the selected gates need to exist.
        config.required_torch_functions = placer
            .netlist()
            .nets
            .iter()
            .enumerate()
            .filter(|(_, net)| net.driver == NetDriver::Gate)
            .map(|(n, _)| {
                net_values[n]
                    .iter()
                    .enumerate()
                    .fold(0u64, |mask, (c, &on)| mask | (u64::from(on) << c))
            })
            .collect();
    }
    if connectivity != "off" {
        let (source, extra) =
            whole_topology::model(placer.netlist(), &connectivity, topology_rank)?;
        config.extra_signal_functions.extend(extra);
        let path = directory.join("whole-topology.rsdsl");
        std::fs::write(&path, source)?;
        config.model_file = Some(path);
    } else if logical_torches {
        let functions = placer
            .netlist()
            .nets
            .iter()
            .enumerate()
            .filter(|(_, net)| net.driver == NetDriver::Gate)
            .map(|(id, _)| net_values[id].clone())
            .collect::<std::collections::BTreeSet<_>>();
        let predicates = functions
            .iter()
            .map(|values| {
                let on_cases = values
                    .iter()
                    .enumerate()
                    .filter(|(_, on)| **on)
                    .map(|(case, _)| format!("c == {case}"))
                    .collect::<Vec<_>>();
                let on = if on_cases.is_empty() {
                    "false".into()
                } else {
                    on_cases.join(" or ")
                };
                format!("all(on(k,c) == ({on}) for c: Case)")
            })
            .collect::<Vec<_>>()
            .join(" or ");
        let uniqueness = if duplicate_torches {
            ""
        } else {
            "forall k: Class where whole_gate(k) { require at_most_one(Kind[c] is Torch(_) and Carries[c,k] for c: Cell); }"
        };
        let source = format!(
            "{}\n\
fact whole_gate(k: Class) := {predicates};\n\
rule \"토치의 출력은 원본 NOR 함수 중 하나\" {{\n\
  {uniqueness}\n\
  forall c: Cell {{\n\
    require Kind[c] is Torch(_) -> any(Carries[c,k] for k: Class where whole_gate(k));\n\
  }}\n\
}}\n",
            include_str!("../src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl")
        );
        let path = directory.join("logical-torches.rsdsl");
        std::fs::write(&path, source)?;
        config.model_file = Some(path);
    }
    let pin_contract = std::env::var("WHOLE_PIN_CONTRACT").unwrap_or("free".into());
    ensure!(
        matches!(pin_contract.as_str(), "free" | "faces" | "two-input-faces" | "volume"),
        "unknown pin contract"
    );
    if pin_contract == "volume" { whole_cofactor::volume_inputs(placer.netlist(), &mut config); }
    if pin_contract == "two-input-faces" {
        use redstone_compiler::world::{block::Direction, position::Position};
        ensure!(dims[0] >= 3 && dims[1] >= 3 && dims[2] >= 2, "two input faces need X,Y >= 3 and Z >= 2");
        for bit in 0..4 {
            let (x, attach) = if bit < 2 { (0, Direction::East) } else { (dims[0]-1, Direction::West) };
            let sites = (1..dims[2]).step_by(2)
                .flat_map(|z| (0..dims[1]).map(move |y| (Position(x,y,z),attach)))
                .collect();
            config.input_sites.insert(format!("digit_{bit}"), sites);
        }
    }
    if pin_contract == "faces" {
        use redstone_compiler::world::block::Direction;
        use redstone_compiler::world::position::Position;
        ensure!(
            dims[0] >= 5 && dims[2] >= 5,
            "faces contract needs X,Z >= 5"
        );
        for (bit, (x, z)) in [(1, 1), (3, 1), (1, 3), (3, 3)].into_iter().enumerate() {
            config.input_sites.insert(
                format!("digit_{bit}"),
                vec![(Position(x, 0, z), Direction::North)],
            );
        }
        let output_y = dims[1] - 1;
        let sites = (0..dims[0])
            .flat_map(|x| (0..dims[2]).map(move |z| Position(x, output_y, z)))
            .collect::<Vec<_>>();
        for name in truth.output_tables.keys() {
            config.output_sites.insert(name.clone(), sites.clone());
        }
    }

    if number("WHOLE_PARTIAL_ORS", 0)? != 0 {
        let masks = net_values
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold(0u64, |mask, (i, &on)| mask | (u64::from(on) << i))
            })
            .collect::<Vec<_>>();
        config
            .extra_signal_functions
            .extend(whole_topology::partial_or_functions(
                placer.netlist(),
                &masks,
            )?);
    }
    let inferred = if number("WHOLE_INFER_SOURCES", 0)? != 0 {
        placer.necessary_torch_functions(&config)?
    } else {
        Default::default()
    };
    config
        .required_torch_functions
        .extend(inferred.iter().copied());
    let functions = placer.netlist().net_values();
    let unique_functions = functions
        .iter()
        .cloned()
        .collect::<std::collections::HashSet<_>>()
        .len();
    let start = Instant::now();
    let mut report = serde_json::json!({"mode":"whole-model-exact","pin_contract":pin_contract,"inputs":4,"outputs":7,"logical_static_cases":16,"net_functions":functions,"unique_net_functions":unique_functions,"nor_nets":placer.netlist().nets.len(),"nor_gates":placer.netlist().nets.iter().filter(|n|n.driver==NetDriver::Gate).count(),"dim":dims,"time_limit_seconds":seconds,"workers":config.workers,"seed":1,"optimize":false,"status":"running"});
    report["input_sites"] = serde_json::to_value(config.input_sites.iter().map(|(name, sites)| (name, sites.iter().map(|(p,d)| serde_json::json!({"position":[p.0,p.1,p.2],"attach":format!("{d:?}")})).collect::<Vec<_>>())).collect::<std::collections::BTreeMap<_,_>>())?;
    report["optimize"] = config.optimize.into();
    report["flatten"] = flatten.into();
    report["alternate_logical_netlist"] = serde_json::json!(alternate);
    report["logical_torches"] = (logical_torches || config.tuning.origin_subset_limit > 0).into();
    report["output_mode"] = output_mode.into();
    report["extra_signal_functions"] = serde_json::to_value(&config.extra_signal_functions)?;
    report["connectivity"] = connectivity.into();
    report["topology_rank_levels"] = topology_rank.into();
    report["inferred_torch_functions"] = serde_json::to_value(&inferred)?;
    report["seed"] = config.seed.into();
    report["output_delay_bound"] = if config.timing {
        delay.into()
    } else {
        serde_json::Value::Null
    };
    report["stage_levels"] = config.stage_levels.into();
    report["max_repeaters"] = max_repeaters.into();
    report["rank_levels"] = config.rank_levels.into();
    report["case_rank_levels"] = case_rank.into();
    report["output_cone_sweeps"] = config.tuning.output_cone_sweeps.into();
    report["power_sweeps"] = config.tuning.power_sweeps.into();
    report["power_sweep_row_mask"] = config.tuning.power_sweep_rows.into();
    report["direct_input_inverters"]=config.tuning.direct_input_inverters.into();
    report["raw_truth_bits"] = raw_bits.into();
    report["duplicate_logical_torches"] = duplicate_torches.into();
    report["lazy_dust_merge"] = (number("WHOLE_LAZY_DUST_MERGE", 0)? != 0).into();
    report["binary_case_ranks"] = (number("WHOLE_BINARY_CASE_RANKS", 0)? != 0).into();
    report["grouped_feed_coverage"] = (number("WHOLE_GROUPED_FEEDS", 0)? != 0).into();
    report["bus_label_equality"] = (number("WHOLE_BUS_LABELS", 0)? != 0).into();
    report["share_pair_tests"] = (number("WHOLE_SHARE_PAIR_TESTS", 0)? != 0).into();
    report["sparse_solid_covers"] = (number("WHOLE_SPARSE_COVERS", 0)? != 0).into();
    report["lazy_power_ranks"] = config.tuning.lazy_power_ranks.into();
    report["prefer_logical_ms"] = logical_ms.into();
    report["prefer_forward_slices"] = config.tuning.prefer_forward_slices.into();
    report["graph_source_tiles"] = config.tuning.graph_source_tiles.into();
    report["graph_region_radius"] = config.tuning.graph_region_radius.into();
    report["graph_routing_guides"] = config.tuning.graph_routing_guides.into();
    report["graph_phase_guidance"] = config.tuning.graph_phase_guidance.into();
    report["graph_distance_band"] = config.tuning.graph_distance_band.into();
    report["graph_path_variants"] = config.tuning.graph_path_variants.into();
    report["graph_path_cover"] = config.tuning.graph_path_cover.into();
    report["graph_joint_paths"] = config.tuning.graph_joint_paths.into();
    report["graph_pack_ms"] = config.tuning.graph_pack_ms.into();
    report["graph_pack_merge_distance"] = config.tuning.graph_pack_merge_distance.into();
    report["graph_pack_trial"] = config.tuning.graph_pack_trial.into();
    report["graph_core_ms"] = graph_core_ms.into();
    report["prefer_fanin_distance"] = config.tuning.prefer_fanin_distance.into();
    report["prefer_wire_ms"] = wire_ms.into();
    report["refine_torch_functions"] = config.tuning.refine_torch_functions.into();
    report["stage_passive_closure"] = config.tuning.stage_passive_closure.into();
    report["stage_output_cones"] = config.tuning.stage_output_cones.into();
    report["stage_passive_joins"] = config.tuning.stage_passive_joins.into();
    report["source_neighborhood"] = config.tuning.source_neighborhood.into();
    report["stage_local_branch"] = config.tuning.stage_local_branch.into();
    report["stage_edit_radius"] = config.tuning.stage_edit_radius.into();
    report["stage_volume_per_source"] = config.tuning.stage_volume_per_source.into();
    report["stage_blocks_per_source"] = config.tuning.stage_block_allowance.into();
    report["learn_source_masks"] = config.tuning.learn_source_masks.into();
    report["all_row_islands"] = config.tuning.all_row_islands.into();
    report["ground_whole_cases"] = config.tuning.ground_whole_cases.into();
    report["output_supply_partitions"] = config.tuning.output_supply_partitions.into();
    report["bus_strength_rows"] = config.tuning.bus_strength_rows.into();
    report["bus_power_partitions"] = config.tuning.bus_power_partitions.into();
    report["bus_power"] = config.tuning.bus_power.into();
    report["gather_power"] = config.tuning.gather_power.into();
    report["origin_subset_limit"] = config.tuning.origin_subset_limit.into();
    report["origin_rank_layers"] = config.tuning.origin_rank_layers.into();
    report["origin_plane_cuts"] = config.tuning.origin_plane_cuts.into();
    report["signal_forest"] = config.tuning.signal_forest.into();
    report["source_derivation"] = config.tuning.source_derivation.into();
    report["eager_feedback"] = config.tuning.eager_feedback.into();
    report["driver_region_side"] = config.tuning.driver_region_side.into();
    report["source_region_side"] = config.tuning.source_region_side.into();
    report["influence_region_side"] = config.tuning.influence_region_side.into();
    report["stage_reachability"] = config.tuning.stage_reachability.into();
    report["focus_port_functions"] = config.tuning.focus_port_functions.into();
    report["incremental_port_bits"] = config.tuning.incremental_port_bits.into();
    report["project_port_rows"] = config.tuning.project_port_rows.into();
    report["raw_port_waveforms"] = config.tuning.raw_port_waveforms.into();
    report["project_electrical_rows"] = config.tuning.project_electrical_rows.into();
    report["stage_free_new_blocks"] = config.tuning.stage_free_new_blocks.into();
    report["checkpoint_phases"] = config.tuning.checkpoint_phases.into();
    report["repair_port_bits"] = config.tuning.repair_port_bits.into();
    report["share_partial_outputs"] = config.tuning.share_partial_outputs.into();
    report["audit_public_pins"] = config.tuning.audit_public_pins.into();
    report["project_port_support"] = config.tuning.project_port_support.into();
    report["port_path_region_side"] = config.tuning.port_path_region_side.into();
    report["lazy_port_paths"] = config.tuning.lazy_port_paths.into();
    report["easy_port_rows"] = config.tuning.easy_port_rows.into();
    report["distinct_port_functions"] = config.tuning.distinct_port_functions.into();
    report["simulate_ports_first"] = config.tuning.simulate_ports_first.into();
    report["resumed_partial_attempt"] = serde_json::to_value(resume)?;
    report["resumed_box_translation"] = resume_embedding;
    report["first_extension_row"] = config.tuning.next_port_row.into();
    report["initial_extension_ports"] =
        serde_json::to_value(&config.tuning.next_row_matching_ports)?;
    report["initial_preferred_blocks"] = config.tuning.starting_cells.len().into();
    report["starting_port_rows"] = (0..16)
        .filter(|r| config.tuning.starting_port_rows & (1u64 << r) != 0)
        .collect::<Vec<_>>()
        .into();
    report["port_error_limit"] = config.tuning.port_error_limit.into();
    report["stage_input_cases"] = config.tuning.stage_input_cases.into();
    report["physical_cut_rounds"] = config.tuning.physical_cut_rounds.into();
    report["isolated_stages"] = config.tuning.isolate_logical_stages.into();
    report["logical_stage_ms"] = logical_stage_ms.into();
    report["compact_signal_labels"] = (number("WHOLE_COMPACT_LABELS", 0)? != 0).into();
    report["canonical_source_ranks"] = (number("WHOLE_CANONICAL", 0)? != 0).into();
    report["symmetry_breaking"] = (number("WHOLE_SYMMETRY", 0)? != 0).into();
    report["fixed_cells"] = config.fixed_cells.len().into();
    report["removable_cells"] = config.removable_cells.len().into();
    report["given_signals"] = config.given_signals.len().into();
    std::fs::write(directory.join("config.txt"), format!("{config:#?}"))?;
    report["output_sites"] = serde_json::to_value(
        config
            .output_sites
            .iter()
            .map(|(name, sites)| {
                (
                    name,
                    sites.iter().map(|p| [p.0, p.1, p.2]).collect::<Vec<_>>(),
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>(),
    )?;
    let gate_ms = number("WHOLE_GATE_CONE_MS", 0)? as u64;
    if gate_ms > 0 {
        let total = number("WHOLE_GATE_CONE_TOTAL_MS", gate_ms as usize * 12)? as u64;
        report["gate_cones"] = whole_gate_cones::initialize(placer.netlist(), &mut config, gate_ms, total, &directory)?;
        report["initial_preferred_blocks"] = config.tuning.starting_cells.len().into();
    }
    let cofactor_ms = number("WHOLE_COFACTOR_MS", 0)? as u64;
    if cofactor_ms > 0 || std::env::var_os("WHOLE_RESUME_COFACTOR").is_some() {
        let box_arg = std::env::var("WHOLE_COFACTOR_DIM").unwrap_or_else(|_|format!("{}x3x3", dims[0]));
        let box_size = box_arg.split('x').map(str::parse::<usize>).collect::<Result<Vec<_>,_>>()?;
        ensure!(box_size.len()==3 && box_size.iter().all(|&n| n>0),"invalid cofactor box");
        report["cofactor_start"] = whole_cofactor::initialize(placer.netlist(), &mut config, DimSize(box_size[0],box_size[1],box_size[2]), cofactor_ms, &directory)?;
        report["initial_preferred_blocks"] = config.tuning.starting_cells.len().into();
        report["initial_extension_ports"]=serde_json::to_value(&config.tuning.next_row_matching_ports)?;
        report["first_extension_row"]=config.tuning.next_port_row.into();
        report["starting_port_rows"] = (0..16).filter(|r|config.tuning.starting_port_rows & (1<<r)!=0).collect::<Vec<_>>().into();
        let fresh = report["cofactor_start"]["status"] == "verified_partial";
        let complete = fresh && config.tuning.starting_port_rows == 0xffff;
        if complete || std::env::var_os("WHOLE_NATIVE_STAGE_ONLY").is_some() {
            report["status"] = "no-new-native-stage".into();
            if fresh {
                let rcell = directory.join("cofactor-partial.rcell");
                let placed = read_partial_layout(&rcell)?;
                let bytes = if complete { settled_decoder_nbt(&placed)? } else { placed.world.to_nbt().to_gzip_bytes()? };
                report["solution_box"] = report["cofactor_start"]["box"].clone();
                report["solution_input_contract"] = report["cofactor_start"]["input_contract"].clone();
                report["solution_output_mode"] = "observable".into();
                std::fs::write(directory.join("interface.json"), serde_json::to_vec_pretty(
                    &serde_json::json!({"inputs":placed.inputs,"outputs":placed.outputs}))?)?;
                if complete {
                    let candidate = directory.join("native-candidate.nbt");
                    std::fs::write(&candidate, &bytes)?;
                    check_exported_decoder(&std::fs::read(&candidate)?, &placed)?;
                    std::fs::copy(rcell, directory.join("decoder.rcell"))?;
                    std::fs::rename(candidate, directory.join("decoder.nbt"))?;
                    report["status"] = "verified".into();
                    report["solution_stage"] = "native-cofactor-sat".into();
                    report["static_cases"] = 16.into();
                    report["ordered_transitions"] = 256.into();
                    report["nbt_roundtrip"] = true.into();
                } else {
                    std::fs::write(directory.join("native-partial.nbt"), bytes)?;
                    report["status"] = "native-partial".into();
                }
            }
            std::fs::write(directory.join("attempt.json"), serde_json::to_vec_pretty(&report)?)?;
            println!("Native stage {} in {}", report["status"], directory.display());
            return Ok(());
        }
    }
    std::fs::write(
        directory.join("attempt.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("START dim={dims:?} inputs=4 outputs=7 NOR={} unique_functions={unique_functions} solver_limit={seconds}s", placer.netlist().gates().count());
    let presolve_ms = number("WHOLE_GRAPH_PRESOLVE_MS", 0)? as u64;
    let (outcome, stats) = if presolve_ms > 0 {
        ensure!(presolve_ms < seconds * 1000 && config.tuning.graph_region_radius > 0
            && config.tuning.prefer_logical_order.is_some(),
            "graph presolve must leave a positive unrestricted budget and have a positive graph radius and preference");
        let mut scoped = config.clone();
        scoped.model_params.insert("graph_scope".into(), true.into());
        let graph_mask = number("WHOLE_GRAPH_MASK_POWER", 0)? != 0;
        if graph_mask {
            scoped.model_params.insert("graph_mask_power".into(), true.into());
        }
        report["graph_mask_power"] = graph_mask.into();
        scoped.time_limit = Some(Duration::from_millis(presolve_ms));
        let (first, first_stats) = placer.place(&scoped)?;
        report["graph_presolve"] = serde_json::json!({
            "budget_ms": presolve_ms, "variables": first_stats.variables, "clauses": first_stats.clauses,
            "solve_ms": first_stats.solve_time.as_millis() as u64, "encode_ms": first_stats.encode_time.as_millis() as u64,
            "full_sat_candidates": first_stats.full_sat_candidates,
            "first_full_sat_ms": first_stats.first_full_sat.map(|d|d.as_millis() as u64),
            "loop_formulas": first_stats.loop_formulas, "feedback_cuts": first_stats.feedback_cuts,
            "verified_source_prefix": first_stats.verified_source_prefix,
            "verified_segment_functions": first_stats.verified_segment_functions,
            "sections": first_stats.sections,
            "status": match &first { ExactOutcome::Placed(_) => "placed", ExactOutcome::Infeasible => "infeasible_in_regions", ExactOutcome::Unknown { .. } => "unknown" },
        });
        std::fs::write(directory.join("attempt.json"), serde_json::to_vec_pretty(&report)?)?;
        if matches!(first, ExactOutcome::Placed(_)) {
            (first, first_stats)
        } else {
            config.tuning.prefer_logical_order = None;
            config.tuning.graph_region_radius = 0;
            config.tuning.graph_source_tiles = 0;
            config.time_limit = config.time_limit.map(|t| t.saturating_sub(first_stats.solve_time));
            placer.place(&config)?
        }
    } else { placer.place(&config)? };
    report["wall_ms"] = (start.elapsed().as_millis() as u64).into();
    report["encode_ms"] = (stats.encode_time.as_millis() as u64).into();
    report["solve_ms"] = (stats.solve_time.as_millis() as u64).into();
    report["variables"] = stats.variables.into();
    report["clauses"] = stats.clauses.into();
    report["full_sat_candidates"] = stats.full_sat_candidates.into();
    report["first_full_sat_ms"] =
        serde_json::to_value(stats.first_full_sat.map(|d| d.as_millis() as u64))?;
    report["loop_formulas"] = stats.loop_formulas.into();
    report["feedback_cuts"] = stats.feedback_cuts.into();
    report["verified_source_prefix"] = serde_json::to_value(&stats.verified_source_prefix)?;
    report["distinguishing_rows"] = serde_json::to_value(&stats.distinguishing_rows)?;
    report["verified_next_port_bits"] = stats.verified_next_port_bits.into();
    report["audited_full_candidate_layouts"] = stats.audited_layouts.into();
    if let Some(witness) = &stats.audited_case_rcell {
        let path = directory.join("full-candidate-maximum-rows.rcell");
        std::fs::write(&path, witness)?;
        let replay = replay_partial(&path, stats.audited_case_mask)?;
        let actual = replay["transition_compatible_cases"].as_array().context("missing replay rows")?
            .iter().filter_map(|n|n.as_u64()).fold(0u64,|mask,r|mask | 1<<r);
        ensure!(actual & stats.audited_case_mask == stats.audited_case_mask, "maximum public rows lost on NBT replay");
        report["audited_maximum_rows"] = serde_json::json!((0..16).filter(|i| stats.audited_case_mask & (1<<i)!=0).collect::<Vec<_>>());
        report["audited_nbt_replay"] = replay;
    }
    report["simulated_public_cases"] = serde_json::to_value(
        (0..16)
            .filter(|i| stats.simulated_case_mask & (1 << i) != 0)
            .collect::<Vec<_>>(),
    )?;
    report["verified_prefix_outputs"] = serde_json::to_value(&stats.verified_prefix_outputs)?;
    report["input_path_cuts"] = stats.input_path_cuts.into();
    report["refinements"] = stats.refinements.into();
    report["cost"] = serde_json::to_value(stats.cost)?;
    report["cost_optimal"] = stats.optimal.into();
    report["improvements"] = stats.improvements.into();
    report["cost_lower_bound"] = serde_json::to_value(stats.lower_bound)?;
    report["verified_segment_functions"] = serde_json::to_value(&stats.verified_segment_functions)?;
    if let Some(witness) = &stats.segment_witness {
        let path = directory.join("partial-segments.rcell");
        std::fs::write(&path, witness)?;
        let replay = replay_partial(&path, 0)?;
        let segments = replay["complete_segments"]
            .as_array()
            .context("missing verified segments")?;
        report["partial_segment_roundtrip"] = stats
            .verified_segment_functions
            .iter()
            .all(|n| segments.iter().any(|v| v.as_str() == Some(n.as_str())))
            .into();
        report["partial_segment_replay"] = replay;
    }
    if let Some(witness) = &stats.simulated_case_rcell {
        let path = directory.join("partial-truth-rows.rcell");
        std::fs::write(&path, witness)?;
        match replay_partial(&path, stats.simulated_case_mask) {
            Ok(replay) => {
                report["partial_rcell_roundtrip"] = true.into();
                report["partial_replay"] = replay;
            }
            Err(error) => {
                report["partial_rcell_roundtrip"] = false.into();
                report["partial_replay_error"] = format!("{error:#}").into();
            }
        }
    }
    match outcome {
        ExactOutcome::Unknown { last_rejection } => {
            report["status"] = "unknown".into();
            report["last_rejection"] = last_rejection.into();
        }
        ExactOutcome::Infeasible => report["status"] = "infeasible".into(),
        ExactOutcome::Placed(placement) => {
            report["output_delays"] = serde_json::to_value(&placement.delays)?;
            report["repeaters"] = placement
                .cells
                .iter()
                .filter(|(_, k)| matches!(k, CellKind::Repeater(_)))
                .count()
                .into();
            report["torches"] = placement
                .cells
                .iter()
                .filter(|(_, k)| matches!(k, CellKind::Torch(_)))
                .count()
                .into();
            let placed = &placement.placed;
            let verified = (|| -> eyre::Result<Vec<u8>> {
                ensure!(
                    placed.inputs.len() == 4
                        && placed.outputs.len() == 7
                        && placed
                            .inputs
                            .iter()
                            .map(|p| p.name.clone())
                            .collect::<std::collections::BTreeSet<_>>()
                            == (0..4).map(|i| format!("digit_{i}")).collect()
                        && placed
                            .outputs
                            .iter()
                            .map(|p| p.name.clone())
                            .collect::<std::collections::BTreeSet<_>>()
                            == (0..7).map(|i| format!("seg_{i}")).collect(),
                    "unexpected physical endpoints"
                );
                if config.timing {
                    ensure!(
                        placement.delays.len() == 7
                            && placement.delays.values().all(|&ticks| ticks <= delay),
                        "static timing bound failed"
                    );
                }
                let bytes = settled_decoder_nbt(placed)?;
                check_exported_decoder(&bytes, placed)?;
                Ok(bytes)
            })();
            report["blocks"] = placed.world.iter_block().len().into();
            match verified {
                Ok(bytes) => {
                    std::fs::write(directory.join("decoder.rcell"), placement.rcell.to_string())?;
                    std::fs::write(
                        directory.join("interface.json"),
                        serde_json::to_vec_pretty(
                            &serde_json::json!({"inputs":placed.inputs,"outputs":placed.outputs}),
                        )?,
                    )?;
                    std::fs::write(directory.join("decoder.nbt"), bytes)?;
                    report["status"] = "verified".into();
                    report["static_cases"] = 16.into();
                    report["ordered_transitions"] = 256.into();
                    report["nbt_roundtrip"] = true.into();
                }
                Err(err) => {
                    report["status"] = "verification-failed".into();
                    report["error"] = format!("{err:#}").into();
                }
            }
        }
    }
    std::fs::write(
        directory.join("attempt.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    let mut concise = report.clone();
    concise.as_object_mut().unwrap().remove("net_functions");
    println!("RESULT {concise}");
    Ok(())
}

#[cfg(test)]
mod source_tests {
    use redstone_compiler::transform::place_and_route::local_placer::exact::NorNetlist;

    use super::*;

    fn decoder() -> eyre::Result<NorNetlist> {
        let verilog = concat!(
            include_str!("../test/alu_display/bcd_to_7seg_minimized.v"),
            "\n",
            include_str!("../test/alu_display/bcd_digit_to_7seg.v")
        );
        let graph = LogicalDesign::from_verilog_source(verilog)?.lower_flat_logic_graph()?;
        ExactLocalPlacer::new(&graph)?
            .netlist()
            .flatten_positive_logic()
    }

    #[test]
    fn decoder_has_nineteen_indispensable_torch_functions() -> eyre::Result<()> {
        let p = ExactLocalPlacer::from_netlist(decoder()?);
        let cfg = ExactPlacerConfig::new(DimSize(3, 4, 2));
        assert_eq!(p.necessary_torch_functions(&cfg)?.len(), 19);
        let passive = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=OR(a,b)")?);
        assert!(passive.necessary_torch_functions(&cfg)?.is_empty());
        let invert = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a,b)")?);
        assert_eq!(
            invert.necessary_torch_functions(&cfg)?,
            [1].into_iter().collect()
        );
        Ok(())
    }

    /// Positive control for physical semantics only. Supply the known geometry,
    /// then let native Exact recover every internal waveform without any labels.
    #[test]
    #[ignore = "full 61x62x6 geometry and exhaustive simulator verification"]
    fn recover_unlisted_decoder_waveforms_from_geometry() -> eyre::Result<()> {
        use redstone_compiler::world::position::Position;
        let known = ExactLayout::from_rcell(&include_str!("../test/alu_display/decoder_matrix.rcell").parse()?)?;
        let mut cfg = ExactPlacerConfig::new(known.dim);
        let DimSize(dx, dy, dz) = known.dim;
        for z in 0..dz {
            for y in 0..dy {
                for x in 0..dx {
                    let p = Position(x, y, z);
                    cfg.fixed_cells.insert(p, known.cells.get(&p).copied().unwrap_or(CellKind::Air));
                }
            }
        }
        for (name, pos, dir) in known.inputs {
            cfg = cfg.with_input_site(name, pos, dir);
        }
        for (name, pos) in known.outputs {
            cfg = cfg.with_output_sites(name, [pos]);
        }
        for key in ["raw_truth_bits", "lazy_dust_merge", "share_pair_tests"] {
            cfg.model_params.insert(key.into(), true.into());
        }
        cfg.workers = 1;
        cfg.stage_levels = 0;
        cfg.rank_levels = 0;
        cfg.time_limit = Some(Duration::from_secs(90));
        let (result, stats) = ExactLocalPlacer::from_netlist(decoder()?).place(&cfg)?;
        assert!(matches!(result, ExactOutcome::Placed(_)));
        println!("fixed geometry: {} variables, {} clauses, {:?} SAT", stats.variables, stats.clauses, stats.solve_time);
        Ok(())
    }

    // Compare identical physical problems for individual nets from the real RTL.
    // This diagnostic never publishes a decoder or supplies placement to it.
    #[test]
    #[ignore]
    fn measure_native_decoder_cone() -> eyre::Result<()> {
        let name = std::env::var("PROBE_NET").unwrap_or_else(|_| "g55".to_owned());
        let mut netlist = decoder()?;
        let node = netlist
            .nets
            .iter()
            .position(|n| n.name == name)
            .context("unknown probe node")?;
        netlist.outputs = vec![(name.clone(), node)];
        let placer = ExactLocalPlacer::from_netlist(netlist.isolate_output_cones()?);
        let dim = std::env::var("PROBE_DIM")
            .unwrap_or_else(|_| "4x5x3".into())
            .split('x')
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let mut cfg = ExactPlacerConfig::new(DimSize(dim[0], dim[1], dim[2]));
        cfg.workers = 1;
        let limit = std::env::var("PROBE_SECONDS")
            .unwrap_or_else(|_| "15".into())
            .parse()?;
        cfg.time_limit = Some(Duration::from_secs(limit));
        let compact = std::env::var_os("PROBE_OPT").is_some();
        if compact {
            cfg.required_torch_functions = placer.necessary_torch_functions(&cfg)?;
            for param in ["share_pair_tests", "compact_signal_labels"] {
                cfg.model_params
                    .insert(param.to_owned(), rsdsl::IValue::Bool(true));
            }
        }
        for seed in std::env::var("PROBE_SEEDS")
            .unwrap_or_else(|_| "1,7,19".into())
            .split(',')
        {
            cfg.seed = seed.parse()?;
            let (result, stats) = placer.place(&cfg)?;
            let status = match result {
                ExactOutcome::Placed(_) => "verified",
                ExactOutcome::Infeasible => "unsat",
                _ => "unknown",
            };
            println!("CONE {name} compact={compact} seed={seed} gates={} status={status} solve_ms={} clauses={} cuts={} simulator_rejections={}",
                placer.netlist().gates().count(),stats.solve_time.as_millis(),stats.clauses,stats.loop_formulas+stats.feedback_cuts,stats.refinements);
        }
        Ok(())
    }
}
