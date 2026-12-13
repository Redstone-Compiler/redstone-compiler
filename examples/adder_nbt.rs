//! Bounded Verilog -> NBT arithmetic experiment, independent integer oracle.
//! cargo run --release --example adder_nbt -- 2
//! cargo run --release --example adder_nbt -- --exact-chain 8 DIR --walk-steps 5000
//! cargo run --release --example adder_nbt -- --verify-only 8 DIR --exhaustive --walk-steps 5000
//! --exact-chain also accepts a Verilog file in place of the width.
//! DIR contains adder.nbt and interface.json. By default widths 1/2/4 are
//! exhaustive statically and width 8 is sampled. Either flag also enables
//! the four isolated 8-bit carry regressions. Walks are samples, not proofs.
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use eyre::{ensure, ContextCompat, WrapErr};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::{OutputEndpoint, PlacedWorld};
use redstone_compiler::transform::place_and_route::global_pnr::candidate::UnitCandidateConfig;
use redstone_compiler::transform::place_and_route::global_pnr::policy::GlobalPnrPreset;
use redstone_compiler::transform::place_and_route::global_pnr::router::{
    GlobalRoutingStrategy, NetOrderStrategy,
};
use redstone_compiler::transform::place_and_route::global_pnr::{
    place_and_route_routable_design_with_visualization, GlobalPnrConfig,
};
use redstone_compiler::transform::place_and_route::local_placer::{
    LocalPlacerConfig, PlacementSchedulePolicy,
};
use redstone_compiler::transform::place_and_route::sampling::SamplingPolicy;
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::Simulator;
use redstone_compiler::world::{World, World3D};
use tracing_subscriber::prelude::*;

const MAX_CYCLES: usize = 4096;
const MAX_EVENTS: usize = 2_000_000;
const SEED: u64 = 0xadd8_2026_1108_0001;
// Match the saved-file regression protocol in real_lns.rs (test-only).
const WALK_SEED: u64 = 0xadda_8f00_deca_2026;
const WALKS: usize = 20;
const ADDER8_REGRESSIONS: [((usize, usize), (usize, usize)); 4] = [
    ((63, 60), (93, 162)),
    ((187, 59), (75, 191)),
    ((244, 255), (222, 175)),
    ((252, 248), (139, 127)),
];

#[derive(Default, Clone, Copy)]
struct VerifyOptions {
    exhaustive: bool,
    walk_steps: Option<usize>,
}

impl VerifyOptions {
    fn parse(mut args: impl Iterator<Item = String>) -> eyre::Result<Self> {
        let mut options = Self::default();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--exhaustive" if !options.exhaustive => options.exhaustive = true,
                "--walk-steps" if options.walk_steps.is_none() => {
                    let steps: usize =
                        args.next().context("missing --walk-steps count")?.parse()?;
                    ensure!(
                        steps > 0 && steps.checked_mul(WALKS).is_some(),
                        "invalid --walk-steps count"
                    );
                    options.walk_steps = Some(steps);
                }
                _ => eyre::bail!("unexpected or duplicate verification option: {arg}"),
            }
        }
        Ok(options)
    }
}

fn bit_index(name: &str, bus: &str, width: usize) -> Option<usize> {
    if width == 1 && name == bus {
        return Some(0);
    }
    name.strip_prefix(bus)?
        .trim_matches(|c| c == '_' || c == '[' || c == ']')
        .parse()
        .ok()
}

fn directed_cases(width: usize) -> Vec<(usize, usize)> {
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
    cases
}

pub(crate) fn static_cases(width: usize) -> Vec<(usize, usize)> {
    if width <= 4 {
        return (0..1 << width)
            .flat_map(|a| (0..1 << width).map(move |b| (a, b)))
            .collect();
    }
    let mut cases = directed_cases(width);
    let mut state = SEED;
    for _ in 0..256 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        cases.push(((state & 255) as usize, ((state >> 8) & 255) as usize));
    }
    cases
}

fn validate_interface(placed: &PlacedWorld, width: usize) -> eyre::Result<()> {
    ensure!(
        placed.inputs.len() == 2 * width && placed.outputs.len() == width + 1,
        "adder interface width mismatch"
    );
    let size = placed.world.size;
    let mut positions = HashSet::new();
    for pin in placed.inputs.iter().chain(&placed.outputs) {
        let [x, y, z] = pin.position;
        ensure!(
            x < size.0 && y < size.1 && z < size.2 && positions.insert(pin.position),
            "duplicate or out-of-bounds pin {} at {:?}",
            pin.name,
            pin.position
        );
    }
    let mut inputs = HashSet::new();
    for input in &placed.inputs {
        let endpoint = ["a", "b"]
            .into_iter()
            .find_map(|bus| bit_index(&input.name, bus, width).map(|bit| (bus, bit)))
            .context("unrecognized adder input")?;
        ensure!(
            endpoint.1 < width && inputs.insert(endpoint),
            "duplicate or out-of-range adder input {}",
            input.name
        );
    }
    let mut outputs = HashSet::new();
    for output in &placed.outputs {
        let bit = bit_index(&output.name, "sum", width + 1).context("unrecognized sum output")?;
        ensure!(
            bit <= width && outputs.insert(bit),
            "duplicate or out-of-range sum output {}",
            output.name
        );
    }
    Ok(())
}

fn drive_and_check(
    sim: &mut Simulator,
    placed: &PlacedWorld,
    torches: &[Position],
    width: usize,
    a: usize,
    b: usize,
) -> eyre::Result<()> {
    let inputs = placed
        .inputs
        .iter()
        .map(|input| {
            if let Some(bit) = bit_index(&input.name, "a", width) {
                Ok((input.position(), a & (1 << bit) != 0))
            } else {
                let bit = bit_index(&input.name, "b", width).context("unknown operand input")?;
                Ok((input.position(), b & (1 << bit) != 0))
            }
        })
        .collect::<eyre::Result<Vec<_>>>()?;
    sim.drive_inputs_with_limits(inputs, MAX_CYCLES, MAX_EVENTS)?;
    // The reference is integer arithmetic, independent of graph lowering.
    let expected = a + b;
    for output in &placed.outputs {
        let bit = bit_index(&output.name, "sum", width + 1).context("unknown sum output")?;
        ensure!(
            sim.world()[output.position()].kind.is_powered() == (expected & (1 << bit) != 0),
            "adder {width}-bit mismatch: {a}+{b}={expected}, output={}",
            output.name
        );
    }
    if let Some(pos) = torches.iter().find(|&&p| sim.is_torch_burned_out(p)) {
        eyre::bail!("adder {width}-bit torch burnout after {a}+{b} at {pos:?}");
    }
    Ok(())
}

// The circuit is stationary. Cache just the positions that can burn out instead
// of allocating and scanning the entire bounding box after every drive.
fn torch_positions(world: &World) -> Vec<Position> {
    world
        .blocks
        .iter()
        .filter_map(|(p, b)| b.kind.is_torch().then_some(*p))
        .collect()
}

fn verify_static_world(
    world: &World,
    placed: &PlacedWorld,
    torches: &[Position],
    width: usize,
    cases: &[(usize, usize)],
) -> eyre::Result<()> {
    for &(a, b) in cases {
        let mut sim =
            Simulator::from_settled_with_limits_and_trace(world, MAX_CYCLES, MAX_EVENTS, 0)?;
        drive_and_check(&mut sim, placed, torches, width, a, b)
            .wrap_err_with(|| format!("static case {a}+{b}"))?;
    }
    Ok(())
}

fn candidate_verifier(placed: &PlacedWorld) -> eyre::Result<()> {
    let width = placed.inputs.len() / 2;
    ensure!([1, 2, 4, 8].contains(&width), "unsupported adder interface");
    validate_interface(placed, width)?;
    // Reject bad assembled layouts inside PnR so it can try another layout.
    // NBT roundtrip and sequential-transition checks remain independent.
    let world = World::from(&placed.world);
    let torches = torch_positions(&world);
    let cases = static_cases(width);
    verify_static_world(&world, placed, &torches, width, &cases)?;
    let mut sim = Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 0)?;
    for (index, &(a, b)) in cases.iter().enumerate() {
        sim.advance_idle_cycles(61)?;
        drive_and_check(&mut sim, placed, &torches, width, a, b)
            .wrap_err_with(|| format!("assembled continuous walk case {}: {a}+{b}", index + 1))?;
    }
    Ok(())
}

#[cfg(not(feature = "sat"))]
fn compile_chain(_: &LogicalDesign, _: &Path) -> eyre::Result<()> {
    eyre::bail!("--exact-chain requires the sat feature")
}

#[cfg(feature = "sat")]
fn compile_chain(logical: &LogicalDesign, dir: &Path) -> eyre::Result<()> {
    use redstone_compiler::transform::place_and_route::local_placer::exact::adder::AdderTiles;
    use redstone_compiler::transform::place_and_route::local_placer::exact::ExactPlacerStats;
    let tiles = AdderTiles::solve()?;
    let layout = tiles.assemble(logical)?;
    let timing = layout.timing()?;
    let doc = layout.to_rcell("unsigned-adder");
    let build = doc.build()?;
    ensure!(
        build
            .inputs
            .values()
            .all(|&p| build.world[p].kind.is_switch()),
        "missing physical switch in carry chain"
    );
    ensure!(
        build.auto_supports.is_empty(),
        "unexpected implicit supports"
    );
    let sim = Simulator::from_settled_with_limits_and_trace(
        &World::from(&build.world),
        MAX_CYCLES,
        MAX_EVENTS,
        0,
    )?;
    let metadata = serde_json::to_vec_pretty(&doc.interface_json())?;
    std::fs::write(dir.join("adder.nbt"), sim.world().to_nbt().to_gzip_bytes()?)?;
    std::fs::write(dir.join("adder.outputs.json"), &metadata)?;
    std::fs::write(dir.join("interface.json"), &metadata)?;
    let stats = |s: &ExactPlacerStats| {
        serde_json::json!({
            "variables":s.variables,"clauses":s.clauses,"cost":s.cost,
            "optimal_within_deletions":s.optimal,
        })
    };
    std::fs::write(
        dir.join("experiment.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "mapping":"exact-chain", "seed":"test/adder-carry-tile-2x16x10.rcell",
            "scope":"two local SAT deletion searches, fixed pins, repeated full-adder core",
            "low_tile":stats(&tiles.low_stats),"full_tile_including_ghosts":stats(&tiles.full_stats),
            "outputs_ticks":timing.outputs,
        }))?,
    )?;
    Ok(())
}

fn run(
    width: usize,
    dir: &Path,
    chain: bool,
    options: VerifyOptions,
    rtl: Option<String>,
) -> eyre::Result<()> {
    let started = Instant::now();
    std::fs::write(
        dir.join("status.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"stage":"compile","bits":width}))?,
    )?;
    let source=rtl.unwrap_or_else(|| format!("module adder(a,b,sum);\n  input [{}:0] a,b;\n  output [{width}:0] sum;\n  assign sum={{1'b0,a}}+{{1'b0,b}};\nendmodule\n",width-1));
    std::fs::write(dir.join("adder.v"), &source)?;
    let logical = LogicalDesign::from_verilog_source_named(&source, "adder.v")?;
    std::fs::write(dir.join("logical.rcir"), logical.to_string())?;
    if chain {
        compile_chain(&logical, dir)?;
        return verify_saved(
            width,
            dir,
            Some(started.elapsed().as_millis()),
            false,
            options,
            None,
            started,
        );
    }
    let routable = logical.lower_to_routable_with_associative_cells(8)?;
    std::fs::write(dir.join("routable.rcir"), routable.to_string())?;
    let dim_text = std::env::var("ADDER_DIM").unwrap_or("8x8x4".into());
    let dims = dim_text
        .split('x')
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        dims.len() == 3 && dims.iter().all(|dim| *dim > 0),
        "ADDER_DIM must be positive XxYxZ"
    );
    let beam = std::env::var("ADDER_BEAM")
        .unwrap_or("64".into())
        .parse::<usize>()?;
    ensure!(beam > 0, "ADDER_BEAM must be positive");
    let cache_dir = std::env::var_os("ADDER_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("candidate-cache"));
    let cache_entries_before = std::fs::read_dir(&cache_dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter(|entry| entry.path().join("index.json").is_file())
                .count()
        })
        .unwrap_or(0);
    let mut config = GlobalPnrConfig {
        candidate: UnitCandidateConfig {
            verified_nary_cells: true,
            reserve_combinational_io_diodes: true,
            dim: DimSize(dims[0], dims[1], dims[2]),
            max_candidates: 4,
            local_config: LocalPlacerConfig {
                greedy_input_generation: true,
                input_candidate_limit: Some(16),
                schedule: PlacementSchedulePolicy::Auto,
                placement_sampling_policy: LocalPlacerConfig::ranked_sampling(beam, 0, 0),
                max_route_step: 4,
                route_step_sampling_policy: SamplingPolicy::Random(32),
                not_route_step_sampling_policy: SamplingPolicy::Random(8),
                ..Default::default()
            },
            ..Default::default()
        }
        .into(),
        candidate_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    config.search = GlobalPnrPreset::Fast.search_config();
    config.search.budget.max_layout_combinations = 1;
    config.search.policies.net_order_strategies = vec![
        NetOrderStrategy::Criticality,
        NetOrderStrategy::HighestFanoutFirst,
        NetOrderStrategy::ReverseCriticality,
    ];
    config.placement.max_attempts = 4;
    config.placement.spacing = 4;
    config.routing.strategy = GlobalRoutingStrategy::AStarBudgeted {
        max_expansions: 20_000,
    };
    config.verifier = Some(candidate_verifier);
    std::fs::write(
        dir.join("experiment.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"cache_dir":cache_dir,"cache_entries_before":cache_entries_before,"candidate_dim":dims,"beam":beam,"bits":width,"candidate_verifier":"static_cases_and_continuous_walk","mapping":"associative_cells_8","verified_nary_cells":true,"reserve_io_diodes":true,"astar_expansions":20000,"placement_attempts":4,"layout_combinations":1,"preset":"fast","sim_max_cycles":MAX_CYCLES,"sim_max_events":MAX_EVENTS,"seed":SEED,"random_cases":if width==8 {256}else{0}}),
        )?,
    )?;
    let result = place_and_route_routable_design_with_visualization(&routable, &config)?;
    let compile_ms = started.elapsed().as_millis();
    let placed = &result.placed_world;
    validate_interface(placed, width)?;
    placed.world.to_nbt().save(dir.join("adder.nbt"));
    placed.metadata().save(dir.join("adder.outputs.json"))?;
    std::fs::write(
        dir.join("interface.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"inputs":placed.inputs,"outputs":placed.outputs}),
        )?,
    )?;
    verify_saved(width, dir, Some(compile_ms), false, options, None, started)
}

fn fingerprint(bytes: &[u8]) -> String {
    let value = bytes.iter().fold(0xcbf29ce484222325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    });
    format!("fnv1a64:{value:016x}")
}

#[derive(serde::Deserialize)]
struct Interface {
    inputs: Vec<OutputEndpoint>,
    outputs: Vec<OutputEndpoint>,
}

fn archive_evidence(dir: &Path) -> eyre::Result<Option<String>> {
    let names = ["verification.json", "failure.json", "status.json"];
    if !names.iter().any(|name| dir.join(name).is_file()) {
        return Ok(None);
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let relative = format!("diagnostics/prior-{stamp}");
    let archive = dir.join(&relative);
    std::fs::create_dir_all(&archive)?;
    for name in names {
        let path = dir.join(name);
        if path.is_file() {
            std::fs::copy(&path, archive.join(name))?;
        }
    }
    Ok(Some(relative))
}

fn sampled_walks(
    world: &World,
    placed: &PlacedWorld,
    torches: &[Position],
    width: usize,
    steps: usize,
) -> eyre::Result<()> {
    // Each worker owns a simulator for an entire input sequence. Select the
    // first error by seed order, independent of Rayon's scheduling.
    let run = |walk: usize| -> eyre::Result<()> {
        let seed = WALK_SEED + walk as u64;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut sim =
            Simulator::from_settled_with_limits_and_trace(world, MAX_CYCLES, MAX_EVENTS, 0)?;
        let mut previous = None;
        for step in 0..steps {
            let a = rng.gen_range(0..1usize << width);
            let b = rng.gen_range(0..1usize << width);
            sim.advance_idle_cycles(61)
                .and_then(|_| drive_and_check(&mut sim, placed, torches, width, a, b))
                .wrap_err_with(|| {
                    format!("walk {walk} seed {seed:#x} step {step}: {previous:?} -> ({a},{b})")
                })?;
            previous = Some((a, b));
        }
        Ok(())
    };
    if let Some(err) = (0..WALKS).into_par_iter().find_map_first(|i| run(i).err()) {
        return Err(err);
    }
    Ok(())
}

fn verify_saved(
    width: usize,
    dir: &Path,
    compile_ms: Option<u128>,
    recheck: bool,
    options: VerifyOptions,
    prior_evidence: Option<String>,
    started: Instant,
) -> eyre::Result<()> {
    let verification_started = Instant::now();
    let nbt_bytes = std::fs::read(dir.join("adder.nbt"))?;
    let interface_bytes = std::fs::read(dir.join("interface.json"))?;
    let world = NBTRoot::from_nbt_bytes(&nbt_bytes)?.to_world();
    let interface: Interface = serde_json::from_slice(&interface_bytes)?;
    let placed = PlacedWorld {
        world: World3D::from(&world),
        inputs: interface.inputs,
        outputs: interface.outputs,
    };
    validate_interface(&placed, width)?;
    let torches = torch_positions(&world);
    std::fs::write(
        dir.join("status.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"stage":"verify_nbt","bits":width,"compile_ms":compile_ms}),
        )?,
    )?;
    // These pairs have failed on layouts that passed both the static truth
    // table and the original continuous walk. Check them before the long run.
    let regressions = width == 8 && (options.exhaustive || options.walk_steps.is_some());
    if regressions {
        for ((a, b), (c, d)) in ADDER8_REGRESSIONS {
            let mut sim =
                Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 0)?;
            drive_and_check(&mut sim, &placed, &torches, width, a, b)
                .and_then(|_| sim.advance_idle_cycles(61))
                .and_then(|_| drive_and_check(&mut sim, &placed, &torches, width, c, d))
                .wrap_err_with(|| format!("isolated transition ({a},{b})->({c},{d})"))?;
        }
    }
    // Keep the original transition sequence, including its order and seed,
    // independent of the static coverage requested by the caller.
    let cases = static_cases(width);
    let static_count = if options.exhaustive {
        let n = 1usize << width;
        // Clone the settled all-off simulator, including the immutable
        // connectivity caches. Never carry over state from a previous input.
        let initial =
            Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 0)?;
        let error = (0..n * n).into_par_iter().find_map_first(|i| {
            let (a, b) = (i / n, i % n);
            drive_and_check(&mut initial.clone(), &placed, &torches, width, a, b)
                .wrap_err_with(|| format!("static case {a}+{b}"))
                .err()
        });
        if let Some(err) = error {
            return Err(err);
        }
        n * n
    } else {
        verify_static_world(&world, &placed, &torches, width, &cases)?;
        cases.len()
    };
    let mut sim = Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 0)?;
    std::fs::write(
        dir.join("status.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"stage":"verify_transitions","bits":width,"static_cases_passed":static_count,"compile_ms":compile_ms}),
        )?,
    )?;
    let mut transitions = 0;
    if width <= 2 {
        for &(a, b) in &cases {
            for &(next_a, next_b) in &cases {
                sim.advance_idle_cycles(61)?;
                drive_and_check(&mut sim, &placed, &torches, width, a, b)?;
                sim.advance_idle_cycles(61)?;
                drive_and_check(&mut sim, &placed, &torches, width, next_a, next_b).wrap_err_with(
                    || format!("ordered transition ({a},{b})->({next_a},{next_b})"),
                )?;
                transitions += 1;
            }
        }
    } else {
        for &(a, b) in &cases {
            sim.advance_idle_cycles(61)?;
            drive_and_check(&mut sim, &placed, &torches, width, a, b)
                .wrap_err_with(|| format!("continuous walk case {}: {a}+{b}", transitions + 1))?;
            transitions += 1;
        }
    }
    if let Some(steps) = options.walk_steps {
        sampled_walks(&world, &placed, &torches, width, steps)?;
    }
    ensure!(
        std::fs::read(dir.join("adder.nbt"))? == nbt_bytes,
        "NBT changed during verification"
    );
    ensure!(
        std::fs::read(dir.join("interface.json"))? == interface_bytes,
        "interface changed during verification"
    );
    let summary = serde_json::json!({
        "mode": if recheck {"verify-only"} else {"compile-and-verify"},
        "verification_after_simfix": recheck,
        "simulator_normalization": "fixpoint-on-off-notification",
        "prior_evidence": prior_evidence,
        "nbt_fingerprint": fingerprint(&nbt_bytes),
        "interface_fingerprint": fingerprint(&interface_bytes),
        "nbt_unchanged": true, "interface_unchanged": true,
        "verification_ms": verification_started.elapsed().as_millis(),
        "bits": width, "compile_ms": compile_ms, "total_ms": started.elapsed().as_millis(),
        "blocks": world.blocks.len(), "nbt_roundtrip": true,
        "static_cases": static_count,
        "static_exhaustive": width <= 4 || options.exhaustive,
        "ordered_transitions_exhaustive": width <= 2,
        "ordered_transition_pairs": if width <= 2 {transitions} else {0},
        "continuous_walk_cases": if width > 2 {transitions} else {0},
        "random_seed": (width == 8).then_some(SEED),
        "random_cases": if width == 8 {256} else {0},
        "isolated_adder_pairs": regressions.then_some(ADDER8_REGRESSIONS),
        "sampled_walks": options.walk_steps.map(|steps| serde_json::json!({
            "seed_hex": format!("{WALK_SEED:016x}"), "walks": WALKS,
            "steps_per_walk": steps, "drives": steps * WALKS, "passed": true
        })),
        "eight_bit_scope": "Original walk uses directed carry/boundary plus 256 seeded random cases. Transitions are sampled."
    });
    std::fs::write(
        dir.join("verification.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    std::fs::write(dir.join("status.json"), b"{\"stage\":\"verified\"}")?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn main() -> eyre::Result<()> {
    let debug = std::env::var_os("PNR_DEBUG").is_some();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::DEBUG)
        .finish()
        .with(tracing_subscriber::filter::filter_fn(move |meta| {
            *meta.level() <= tracing::Level::INFO
                || (debug && meta.target() == "redstone_compiler::global_pnr")
        }));
    tracing::subscriber::set_global_default(subscriber).ok();
    let mut args = std::env::args().skip(1);
    let first = args.next().unwrap_or("2".into());
    let recheck = first == "--verify-only";
    let chain = first == "--exact-chain";
    ensure!(!chain || cfg!(feature = "sat"), "--exact-chain requires the sat feature");
    let arg = if recheck || chain {
        args.next().context("missing adder width")?
    } else {
        first
    };
    // Validate external RTL before touching any prior output directory.
    let (width, rtl) = if chain && arg.ends_with(".v") {
        let source = std::fs::read_to_string(&arg)?;
        let design = LogicalDesign::from_verilog_source_named(&source, &arg)?;
        (design.unsigned_adder_width()?, Some(source))
    } else {
        (arg.parse::<usize>()?, None)
    };
    ensure!(
        [1, 2, 4, 8].contains(&width),
        "expected width 1, 2, 4, or 8"
    );
    ensure!(
        !chain || width >= 2,
        "--exact-chain supports 2, 4 or 8 bits"
    );
    let mut args = args.peekable();
    let dir = args
        .next_if(|s| !s.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let prefix = if chain { "adder-exact-chain" } else { "adder" };
            PathBuf::from(format!("target/alu-display/{prefix}-{width}"))
        });
    let mut options = VerifyOptions::parse(args)?;
    // Cross-tile isolation needs a whole-world check. A chain is never
    // accepted on just the sampled fixtures, even for the 8-bit design.
    options.exhaustive |= chain;
    if recheck {
        ensure!(
            dir.join("adder.nbt").is_file() && dir.join("interface.json").is_file(),
            "verify-only requires saved adder.nbt and interface.json"
        );
    } else {
        std::fs::create_dir_all(&dir)?;
    }
    let compile_ms = ["verification.json", "status.json"]
        .into_iter()
        .find_map(|name| {
            std::fs::read(dir.join(name))
                .ok()
                .and_then(|data| serde_json::from_slice::<serde_json::Value>(&data).ok())
                .and_then(|value| {
                    value
                        .get("compile_ms")
                        .and_then(|value| value.as_u64())
                        .map(u128::from)
                })
        });
    let prior_evidence = archive_evidence(&dir)?;
    for file in ["verification.json", "failure.json"] {
        let path = dir.join(file);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
    }
    let started = Instant::now();
    let result = if recheck {
        verify_saved(
            width,
            &dir,
            compile_ms,
            true,
            options,
            prior_evidence.clone(),
            started,
        )
    } else {
        run(width, &dir, chain, options, rtl)
    };
    if let Err(error) = result {
        std::fs::write(
            dir.join("failure.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"bits":width,"mode":if recheck {"verify-only"}else{"compile-and-verify"},"prior_evidence":prior_evidence,"elapsed_ms":started.elapsed().as_millis(),"error":format!("{error:?}")}),
            )?,
        )?;
        return Err(error);
    }
    Ok(())
}
