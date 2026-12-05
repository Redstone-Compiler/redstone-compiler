//! Find a simple half of the input table from the RTL alone. Generate a
//! partial physical layout by native Exact and use its movable devices as a
//! search preference. The final solve still loads the entire original RTL.
use std::collections::BTreeMap;

use redstone_compiler::transform::place_and_route::local_placer::exact::{Net, NorNetlist};

use super::*;
#[path = "checkpoint_union.rs"]
mod checkpoint_union;
#[path = "checkpoint_gap.rs"]
mod checkpoint_gap;
#[path = "relay_path.rs"]
pub(crate) mod relay_path;

pub(super) fn volume_inputs(net: &NorNetlist, cfg: &mut ExactPlacerConfig) {
    use redstone_compiler::world::block::Direction::{Bottom, East, North, South, West};
    use redstone_compiler::world::position::Position;
    let mut sites = Vec::new();
    for x in 0..cfg.dim.0 {
        for y in 0..cfg.dim.1 {
            for z in 0..cfg.dim.2 {
                let p = Position(x, y, z);
                for d in [East, West, North, South, Bottom] {
                    if p.walk(d).is_some_and(|q| cfg.dim.bound_on(q)) {
                        sites.push((p, d));
                    }
                }
            }
        }
    }
    for name in net.input_names() {
        cfg.input_sites.insert(name, sites.clone());
    }
}

fn signature(row: &[bool]) -> u64 {
    row.iter()
        .enumerate()
        .fold(0, |f, (i, &on)| f | (u64::from(on) << i))
}

fn record_observation_care(record: &mut serde_json::Value, care: &BTreeMap<String, u64>) -> eyre::Result<()> {
    let (probes, public): (BTreeMap<_, _>, BTreeMap<_, _>) =
        care.iter().partition(|(name, _)| name.starts_with("probe_"));
    record["public_care"] = serde_json::to_value(public)?;
    if !probes.is_empty() {
        record["internal_probe_care"] = serde_json::to_value(probes)?;
    }
    Ok(())
}

fn observation_masks(net: &NorNetlist, base: &str, overrides: Option<&str>) -> eyre::Result<BTreeMap<String, u64>> {
    let parse = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16);
    let default = parse(base)?;
    let mut masks: BTreeMap<_, _> = net.outputs.iter()
        .filter(|(name, _)| name.starts_with("seg_"))
        .map(|(name, _)| (name.clone(), default)).collect();
    if let Some(fields) = overrides {
        for field in fields.split(',') {
            let (name, rows) = field.split_once(':').context("expected port:care-mask")?;
            ensure!(net.outputs.iter().any(|(port, _)| port == name), "unknown observation {name}");
            masks.insert(name.to_owned(), parse(rows)?);
        }
    }
    Ok(masks)
}

#[test]
fn auxiliary_care_is_explicit_and_recorded_separately() -> eyre::Result<()> {
    let net = NorNetlist::from_text("seg_2=OR(a,b); probe_x=NOR(b); out(seg_2,probe_x)")?;
    assert!(!observation_masks(&net, "3", None)?.contains_key("probe_x"));
    let masks = observation_masks(&net, "3", Some("probe_x:4"))?;
    let mut record = serde_json::json!({});
    record_observation_care(&mut record, &masks)?;
    assert_eq!(record["public_care"], serde_json::json!({"seg_2":3}));
    assert_eq!(record["internal_probe_care"], serde_json::json!({"probe_x":4}));
    assert!(observation_masks(&net, "3", Some("unknown:1")).is_err());
    Ok(())
}

/// Keep one observation near measured operands during a partial native stage.
/// Hardware and all other observation domains stay available to the solver.
fn relay_domain(
    net: &NorNetlist,
    cfg: &mut ExactPlacerConfig,
    request: &str,
) -> eyre::Result<serde_json::Value> {
    use redstone_compiler::world::position::Position;
    let fields: Vec<_> = request.split(',').collect();
    ensure!(fields.len() == 3, "expected output,target-hex[+target-hex...],advance-or-=radius");
    let name = fields[0];
    let targets: Vec<_> = fields[1].split('+')
        .map(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16))
        .collect::<Result<_, _>>()?;
    let id = net.outputs.iter().find(|(n, _)| n == name).context("unknown relay observation")?.1;
    let values = net.net_values();
    let wave = signature(&values[id]);
    let mut measured = cfg.tuning.starting_wire_functions.clone();
    for (input, &p) in &cfg.tuning.starting_inputs {
        measured.insert(p, signature(&values[net.input_net(input).context("unknown input")?]));
    }
    let mut positions = Vec::new();
    for &target in &targets {
        let sites: Vec<_> = measured.iter()
            .filter(|(_, f)| **f == target).map(|(&p, _)| p).collect();
        ensure!(!sites.is_empty(), "relay target {target:#x} was not measured on predecessor");
        positions.push(sites);
    }
    let distance = |p: Position| positions.iter().map(|sites| sites.iter()
        .map(|q| p.0.abs_diff(q.0) + p.1.abs_diff(q.1) + p.2.abs_diff(q.2))
        .min().unwrap()).max().unwrap();
    let before = measured.iter()
        .filter(|(p, f)| **f == wave && !matches!(cfg.tuning.starting_cells.get(p), Some(CellKind::Solid)))
        .map(|(&p, _)| distance(p)).min();
    let limit = if let Some(radius) = fields[2].strip_prefix('=') {
        radius.parse()?
    } else {
        let advance: usize = fields[2].parse()?;
        ensure!(advance > 0, "a relay must approach its target");
        before.context("no existing readable relay signal")?
            .checked_sub(advance).context("relay already within requested distance")?
    };
    let mut sites = Vec::new();
    for x in 0..cfg.dim.0 {
        for y in 0..cfg.dim.1 {
            for z in 0..cfg.dim.2 {
                let p = Position(x, y, z);
                if distance(p) <= limit && cfg.output_sites.get(name).is_none_or(|domain| domain.contains(&p)) {
                    sites.push(p);
                }
            }
        }
    }
    let count = sites.len();
    ensure!(count > 1, "relay needs multiple selectable sites");
    cfg.output_sites.insert(name.to_owned(), sites);
    Ok(serde_json::json!({"name":name,"signal":wave,"target":(targets.len() == 1).then(|| targets[0]),
                         "targets":targets,"original_distance":before,
                         "maximum_distance":limit,"selectable_sites":count}))
}

#[test]
fn relay_near_two_sources_intersects_the_existing_public_pin_domain() -> eyre::Result<()> {
    use redstone_compiler::world::position::Position;
    let net = NorNetlist::from_text("seg_2=OR(a,b); out(seg_2)")?;
    let mut cfg = ExactPlacerConfig::new(DimSize(5, 1, 1));
    cfg.tuning.starting_inputs.insert("a".into(), Position(0, 0, 0));
    cfg.tuning.starting_inputs.insert("b".into(), Position(4, 0, 0));
    cfg.output_sites.insert("seg_2".into(), vec![
        Position(0, 0, 0), Position(1, 0, 0), Position(2, 0, 0), Position(4, 0, 0),
    ]);
    let record = relay_domain(&net, &mut cfg, "seg_2,a+c,=3")?;
    assert_eq!(cfg.output_sites["seg_2"], [Position(1, 0, 0), Position(2, 0, 0)]);
    assert_eq!(record["selectable_sites"], 2);
    assert!(cfg.fixed_cells.is_empty());
    Ok(())
}

/// Remove incidental blocks in a verified predecessor before the next native
/// extension. The retained geometry is a preference in the next solve.
pub(super) fn trim_stage(
    prior: &std::path::Path,
    dest: &std::path::Path,
    budget: Duration,
    measured_net: Option<&std::path::Path>,
) -> eyre::Result<()> {
    ensure!(!dest.exists(), "use a new trim directory");
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(prior.join("attempt.json"))?)?;
    ensure!(
        meta["mode"] == "whole-model-exact",
        "expected native decoder attempt"
    );
    let source = std::fs::read_to_string(
        measured_net.map_or_else(|| prior.join("warm-logical-network.nor"), PathBuf::from),
    )?;
    let net = NorNetlist::from_text(&source)?.flatten_positive_logic()?;
    let public = prior.join(if measured_net.is_some() {
        "partial-truth-rows.rcell"
    } else {
        "cofactor-partial.rcell"
    });
    let probed = prior.join("native-probes.rcell");
    let layout_path = if probed.exists() { &probed } else { &public };
    let layout = ExactLayout::from_rcell(&std::fs::read_to_string(layout_path)?.parse()?)?;
    let (measurements, wires) = super::replay_partial_wires(&public, 0)?;
    let before = if measured_net.is_some() {
        let values = net.net_values();
        let actual = measurements["actual_segments"]
            .as_array()
            .context("missing physical truth table")?;
        ensure!(
            net.outputs.len() == 7
                && net.input_names() == (0..4).map(|i| format!("digit_{i}")).collect::<Vec<_>>(),
            "unexpected reconstructed interface"
        );
        for i in 0..7 {
            let id = net
                .outputs
                .iter()
                .find(|(p, _)| *p == format!("seg_{i}"))
                .context("missing measured segment")?
                .1;
            for (row, observed) in actual.iter().enumerate() {
                ensure!(
                    values[id][row]
                        == (observed.as_u64().context("unsettled measurement")? & (1 << i) != 0),
                    "reconstruction differs at digit {row}, seg_{i}"
                );
            }
        }
        let cube = measurements["transition_compatible_cases"]
            .as_array()
            .context("missing physical cases")?
            .iter()
            .fold(0u64, |m, r| m | (1 << r.as_u64().unwrap()));
        serde_json::json!({"cube":cube, "blocks":layout.cells.len(),"status":"verified_partial"})
    } else {
        ensure!(
            meta["cofactor_start"]["status"] == "verified_partial",
            "expected a fresh native predecessor"
        );
        meta["cofactor_start"].clone()
    };
    let mut cfg = ExactPlacerConfig::new(layout.dim);
    cfg.solid_observations.extend(net.outputs.iter()
        .filter(|(name,_)| name.starts_with("probe_solid_")).map(|(name,_)|name.clone()));
    for kind in ["public_care", "internal_probe_care"] {
        if let Some(masks) = before[kind].as_object() {
            for (name, rows) in masks {
                ensure!(net.outputs.iter().any(|(port, _)| port == name), "unknown saved observation {name}");
                cfg.output_care.insert(name.clone(), rows.as_u64().context("invalid saved observation care mask")?);
            }
        }
    }
    if let Ok(rows) = std::env::var("WHOLE_TRIM_CARE_ROWS") {
        let rows = u64::from_str_radix(rows.trim_start_matches("0x"), 16)?;
        let promised = before["cube"].as_u64().context("missing original rows")?;
        ensure!(rows & promised == promised, "trim must preserve the previously certified rows");
        for (name, _) in &net.outputs {
            if name.starts_with("seg_") {
                *cfg.output_care.entry(name.clone()).or_default() |= rows;
            }
        }
    }
    cfg.workers = 1;
    cfg.rank_levels = 0;
    cfg.stage_levels = 0;
    cfg.time_limit = Some(budget);
    cfg.extra_signal_functions.extend(wires.values().copied());
    let keep_measured_torches = std::env::var_os("WHOLE_TRIM_KEEP_TORCHES").is_some();
    if keep_measured_torches {
        for (p, kind) in &layout.cells {
            if matches!(kind, CellKind::Torch(_)) {
                if let Some(&signal) = wires.get(p) {
                    cfg.required_torch_functions.insert(signal);
                }
            }
        }
    }
    for key in [
        "raw_truth_bits",
        "lazy_dust_merge",
        "share_pair_tests",
        "grouped_feed_coverage",
    ] {
        cfg.model_params.insert(key.into(), true.into());
    }
    if before["supply_both_input_polarities"] == true {
        let values = net.net_values();
        for name in net.input_names() {
            let pattern = &values[net.input_net(&name).unwrap()];
            cfg.required_torch_functions
                .insert((u64::MAX >> (64 - pattern.len())) ^ signature(pattern));
        }
    }
    let placer = ExactLocalPlacer::from_netlist(net);
    let move_outputs = std::env::var_os("WHOLE_TRIM_MOVE_OUTPUTS").is_some();
    let (outcome, stats) = if move_outputs {
        placer.minimize_existing_with_free_outputs(&layout, &cfg)?
    } else {
        placer.minimize_existing(&layout, &cfg)?
    };
    let ExactOutcome::Placed(mut p) = outcome else {
        eyre::bail!("no verified deletion subset in time")
    };
    let mut bounds = [[0usize; 3]; 2];
    if std::env::var_os("WHOLE_TRIM_EMPTY_BORDERS").is_some() {
        use redstone_compiler::world::position::Position;
        let mut tight = ExactLayout::from_placement(layout.dim, &p);
        let lo = tight.cells.keys().fold([usize::MAX; 3], |m, p| {
            [m[0].min(p.0), m[1].min(p.1), m[2].min(p.2)]
        });
        let hi = tight.cells.keys().fold([0usize; 3], |m, p| {
            [m[0].max(p.0), m[1].max(p.1), m[2].max(p.2)]
        });
        let translate = |p: Position| Position(p.0 - lo[0], p.1 - lo[1], p.2 - lo[2]);
        tight.cells = tight
            .cells
            .into_iter()
            .map(|(p, k)| (translate(p), k))
            .collect();
        for (_, p, _) in &mut tight.inputs {
            *p = translate(*p);
        }
        for (_, p) in &mut tight.outputs {
            *p = translate(*p);
        }
        tight.dim = DimSize(hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1);
        let mut doc = tight.to_rcell("trimmed-native-stage");
        doc.expectations = p.rcell.expectations;
        p.rcell = doc;
        bounds = [lo, hi];
    }
    std::fs::create_dir_all(dest)?;
    std::fs::write(dest.join("warm-logical-network.nor"), source)?;
    std::fs::copy(prior.join("source.v"), dest.join("source.v"))?;
    if p.rcell.outputs.iter().any(|port| port.name.starts_with("probe_")) {
        std::fs::write(dest.join("native-probes.rcell"), p.rcell.to_string())?;
        p.rcell.outputs.retain(|p| !p.name.starts_with("probe_"));
        p.rcell
            .expectations
            .retain(|e| !e.output.starts_with("probe_"));
    }
    let file = dest.join("cofactor-partial.rcell");
    std::fs::write(&file, p.rcell.to_string())?;
    let measured = super::replay_partial(
        &file,
        before["cube"].as_u64().context("missing original rows")?,
    )?;
    let placed = super::read_partial_layout(&file)?;
    std::fs::write(
        dest.join("native-partial.nbt"),
        placed.world.to_nbt().to_gzip_bytes()?,
    )?;
    std::fs::write(
        dest.join("interface.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"inputs":placed.inputs,"outputs":placed.outputs}),
        )?,
    )?;
    let mut updated = before.clone();
    updated["blocks"] = p.block_count.into();
    if !cfg.output_care.is_empty() {
        record_observation_care(&mut updated, &cfg.output_care)?;
    }
    updated["kept_measured_torch_functions"] = keep_measured_torches.into();
    updated["box"] = serde_json::json!([p.rcell.size.0, p.rcell.size.1, p.rcell.size.2]);
    if std::env::var_os("WHOLE_TRIM_EMPTY_BORDERS").is_some() {
        updated["original_extent"] = serde_json::to_value(bounds)?;
    }
    updated["replay"] = measured;
    updated["deletion_minimization"] = serde_json::json!({"prior":prior,"prior_blocks":before["blocks"],"solve_ms":stats.solve_time.as_millis(),"optimal_for_fixed_pins_and_retained_kinds":stats.optimal});
    if move_outputs {
        updated["deletion_minimization"] = serde_json::json!({"prior":prior,"prior_blocks":before["blocks"],"solve_ms":stats.solve_time.as_millis(),"optimal_for_fixed_inputs_and_retained_kinds":stats.optimal,"outputs_reselected":true});
    }
    std::fs::write(
        dest.join("attempt.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"mode":"whole-model-exact","status":"native-partial","cofactor_start":updated}),
        )?,
    )?;
    println!(
        "Native deletion minimization {} to {} blocks",
        before["blocks"], p.block_count
    );
    Ok(())
}

fn cofactor(net: &NorNetlist, bit: usize, on: usize) -> Option<(NorNetlist, u64)> {
    let values = net.net_values();
    let inputs = net.input_names();
    let rows = 1usize << inputs.len();
    let full = u64::MAX >> (64 - rows);
    let cube = (0..rows)
        .filter(|r| r >> bit & 1 == on)
        .fold(0, |m, r| m | (1u64 << r));
    let mut nets: Vec<Net> = inputs
        .iter()
        .map(|name| net.nets[net.input_net(name).unwrap()].clone())
        .collect();
    let sources: Vec<_> = inputs
        .iter()
        .map(|name| signature(&values[net.input_net(name).unwrap()]))
        .collect();
    let mut known: BTreeMap<_, _> = sources
        .iter()
        .copied()
        .enumerate()
        .map(|(n, f)| (f, n))
        .collect();
    let mut recipes = BTreeMap::new();
    for subset in 1..1 << inputs.len() {
        if subset & (1 << bit) != 0 {
            continue;
        }
        let parents: Vec<_> = (0..inputs.len())
            .filter(|i| subset & (1 << i) != 0)
            .collect();
        let f = parents.iter().fold(0, |a, &i| a | sources[i]);
        recipes.insert(f, (NetDriver::Or, parents.clone()));
        recipes.insert(full ^ f, (NetDriver::Gate, parents));
    }
    let mut outputs = Vec::new();
    for (name, id) in &net.outputs {
        let f = (0..rows)
            .filter(|r| values[*id][(r & !(1 << bit)) | (on << bit)])
            .fold(0, |m, r| m | (1u64 << r));
        let n = if let Some(&n) = known.get(&f) {
            n
        } else {
            let (driver, parents) = recipes.get(&f)?;
            let n = nets.len();
            nets.push(Net {
                name: format!("projected_{f:x}"),
                node_id: n,
                driver: driver.clone(),
                gate_inputs: parents.clone(),
            });
            known.insert(f, n);
            n
        };
        outputs.push((name.clone(), n));
    }
    Some((
        NorNetlist {
            nets,
            outputs,
            state: Vec::new(),
        },
        cube,
    ))
}

/// Leave room for new routing on both sides of a smaller native layout.
pub(super) fn seed(
    config: &mut ExactPlacerConfig,
    layout: ExactLayout,
    wires: std::collections::BTreeMap<redstone_compiler::world::position::Position, u64>,
) -> [usize; 2] {
    use redstone_compiler::world::position::Position;
    let room = [config.dim.0 - layout.dim.0, config.dim.1 - layout.dim.1];
    let mut offsets = Vec::new();
    for x in [0, room[0] / 2, room[0]] {
        for y in [0, room[1] / 2, room[1]] {
            let legal = layout
                .inputs
                .iter()
                .filter(|(name, p, dir)| {
                    let moved = Position(p.0 + x, p.1 + y, p.2);
                    config.input_sites.get(name).map_or_else(
                        || {
                            moved.0 == 0
                                || moved.0 + 1 == config.dim.0
                                || moved.1 == 0
                                || moved.1 + 1 == config.dim.1
                        },
                        |sites| sites.contains(&(moved, *dir)),
                    )
                })
                .count();
            let imbalance = x.abs_diff(room[0] - x) + y.abs_diff(room[1] - y);
            offsets.push((std::cmp::Reverse(legal), imbalance, x, y));
        }
    }
    let (_, _, x, y) = offsets.into_iter().min().unwrap();
    let shift = |p: Position| Position(p.0 + x, p.1 + y, p.2);
    config.tuning.starting_cells = layout
        .cells
        .into_iter()
        .map(|(p, k)| (shift(p), k))
        .collect();
    config.tuning.starting_inputs = layout
        .inputs
        .into_iter()
        .map(|(n, p, _)| (n, shift(p)))
        .collect();
    config.tuning.starting_wire_functions = wires.into_iter().map(|(p, f)| (shift(p), f)).collect();
    [x, y]
}

pub(super) fn initialize(
    net: &NorNetlist,
    cfg: &mut ExactPlacerConfig,
    dim: DimSize,
    ms: u64,
    dir: &std::path::Path,
) -> eyre::Result<serde_json::Value> {
    ensure!(
        cfg.tuning.raw_port_waveforms
            && cfg.tuning.stage_local_branch
            && cfg.tuning.starting_cells.is_empty(),
        "movable cofactor start requires a fresh raw port local search"
    );
    ensure!(
        dim.0 <= cfg.dim.0 && dim.1 <= cfg.dim.1 && dim.2 <= cfg.dim.2,
        "cofactor box exceeds final box"
    );
    if let Some(prior) = std::env::var_os("WHOLE_RESUME_COFACTOR") {
        let root = PathBuf::from(prior);
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("attempt.json"))?)?;
        ensure!(
            meta["mode"] == "whole-model-exact"
                && matches!(
                    meta["cofactor_start"]["status"].as_str(),
                    Some("verified_partial" | "reused_verified_predecessor")
                ),
            "expected a verified native partial geometry"
        );
        ensure!(
            std::fs::read(root.join("source.v"))? == std::fs::read(dir.join("source.v"))?,
            "resume uses another RTL program"
        );
        let file = dir.join("cofactor-partial.rcell");
        std::fs::copy(root.join("cofactor-partial.rcell"), &file)?;
        let log = serde_json::json!({"status":"reused_verified_predecessor","prior_attempt":root,"fixed_cells":0,"fixed_pins":0});
        return load_partial(cfg, &file, 0, log);
    }
    let (small, mut cube) = if let Some(path) = std::env::var_os("WHOLE_WARM_NETLIST") {
        let source = std::fs::read_to_string(path)?;
        let original = NorNetlist::from_text(&source)?;
        ensure!(
            original.input_names() == net.input_names(),
            "partial synthesis changed the switch interface"
        );
        let proposed = original.flatten_positive_logic()?;
        let reference = net.net_values();
        let predictions = proposed.net_values();
        let mut agreement = u64::MAX >> (64 - reference[0].len());
        ensure!(
            proposed
                .outputs
                .iter()
                .all(|(name, _)| name.starts_with("probe_")
                    || net.outputs.iter().any(|(port, _)| port == name)),
            "unknown public port in partial synthesis"
        );
        for (name, id) in &net.outputs {
            let predicted = proposed
                .outputs
                .iter()
                .find(|(n, _)| n == name)
                .context("missing public output")?
                .1;
            agreement &= !(signature(&predictions[predicted]) ^ signature(&reference[*id]));
        }
        ensure!(
            agreement != 0,
            "partial Boolean netlist matches no complete input row"
        );
        std::fs::write(dir.join("warm-logical-network.nor"), source)?;
        (proposed, agreement)
    } else {
        (0..net.input_names().len())
            .flat_map(|bit| (0..2).filter_map(move |on| cofactor(net, bit, on)))
            .min_by_key(|(p, _)| p.nets.len())
            .context("no single-input cofactor implementable by one-level OR/NORs")?
    };
    let mut initial = ExactPlacerConfig::new(dim);
    initial.project_cared_electrical_rows = std::env::var_os("WHOLE_WARM_PROJECT_CASES").is_some();
    if let Ok(base) = std::env::var("WHOLE_WARM_CARE_ROWS") {
        let overrides = std::env::var("WHOLE_WARM_PORT_CARE").ok();
        initial.output_care = observation_masks(&small, &base, overrides.as_deref())?;
        for (name, &rows) in &initial.output_care {
            if !name.starts_with("probe_") {
                cube &= rows;
            }
        }
        ensure!(cube != 0, "no common public row required by this target");
    }
    // An internal NOR merge may be observed at the actual solid torch
    // support. The seven public pins retain their ordinary output contract.
    initial.solid_observations.extend(small.outputs.iter()
        .filter(|(name,_)| name.starts_with("probe_solid_")).map(|(name,_)|name.clone()));
    // A compact trial box has two input faces, with free positions along
    // each one. The final model retains its own independent pin contract.
    use redstone_compiler::world::block::Direction;
    use redstone_compiler::world::position::Position;
    ensure!(
        dim.0 >= 3 && dim.1 >= 2 && dim.2 >= 2,
        "partial box too small for two input faces"
    );
    let pin_contract =
        std::env::var("WHOLE_WARM_PIN_CONTRACT").unwrap_or_else(|_| "two-input-faces".into());
    ensure!(
        matches!(
            pin_contract.as_str(),
            "two-input-faces" | "boundary" | "volume"
        ),
        "unknown warm pin contract"
    );
    if pin_contract == "volume" {
        volume_inputs(net, &mut initial);
    }
    if pin_contract == "two-input-faces" {
        for (i, name) in net.input_names().into_iter().enumerate() {
            let (x, direction) = if i < 2 {
                (0, Direction::East)
            } else {
                (dim.0 - 1, Direction::West)
            };
            initial.input_sites.insert(
                name,
                (0..dim.1).map(|y| (Position(x, y, 1), direction)).collect(),
            );
        }
    }
    initial.workers = 1;
    initial.seed = cfg.seed;
    initial.rank_levels = 0;
    initial.stage_levels = std::env::var("WHOLE_WARM_STAGE_LEVELS")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let case_rank = std::env::var("WHOLE_WARM_CASE_RANK")
        .unwrap_or_else(|_| "0".into())
        .parse::<i64>()?;
    ensure!(case_rank >= 0, "negative power rank");
    if case_rank > 0 {
        initial
            .model_params
            .insert("case_rank_levels".into(), case_rank.into());
        initial
            .model_params
            .insert("binary_case_ranks".into(), true.into());
    }
    initial.tuning.power_sweeps = cfg.tuning.power_sweeps;
    initial.tuning.power_sweep_rows = cfg.tuning.power_sweep_rows;
    initial.tuning.direct_input_inverters = cfg.tuning.direct_input_inverters;
    initial.tuning.eager_feedback = cfg.tuning.eager_feedback;
    initial.tuning.all_row_islands = cfg.tuning.all_row_islands;
    initial.tuning.bus_strength_rows = cfg.tuning.bus_strength_rows;
    initial.tuning.checkpoint_phases = cfg.tuning.checkpoint_phases;
    initial.tuning.checkpoint_solid_taps = cfg.tuning.checkpoint_solid_taps;
    initial.tuning.checkpoint_junctions = cfg.tuning.checkpoint_junctions;
    initial.tuning.checkpoint_paired_junctions = cfg.tuning.checkpoint_paired_junctions;
    initial.tuning.checkpoint_source_limits = cfg.tuning.checkpoint_source_limits;
    initial.tuning.retain_removable_signals = std::env::var_os("WHOLE_WARM_KEEP_WAVES").is_some();
    if let Ok(names) = std::env::var("WHOLE_WARM_CONTINUE") {
        for name in names.split(',') {
        ensure!(name.starts_with("probe_") && small.outputs.iter().any(|(p, _)| p == &name),
            "an open continuation must name a requested intermediate probe");
        initial.tuning.continuation_ports.insert(name.to_owned());
        }
    }
    let core_ms: u64 = std::env::var("WHOLE_WARM_CORE_MS")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0);
    initial.tuning.graph_core_slice = (core_ms > 0).then(|| Duration::from_millis(core_ms));
    initial.tuning.checkpoint_geometry_only =
        std::env::var_os("WHOLE_WARM_GEOMETRY_DISTANCE").is_some();
    initial.tuning.checkpoint_route_window = std::env::var("WHOLE_WARM_ROUTE_WINDOW")
        .ok()
        .map(|s| s.parse())
        .transpose()?;
    initial.tuning.checkpoint_new_blocks = std::env::var("WHOLE_WARM_NEW_BLOCKS")
        .ok()
        .map(|s| s.parse())
        .transpose()?;
    initial.tuning.checkpoint_route_hops = std::env::var("WHOLE_WARM_ROUTE_HOPS")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0);
    initial.tuning.checkpoint_powered_paths = std::env::var_os("WHOLE_WARM_POWERED_PATHS").is_some();
    initial.tuning.checkpoint_escape_penalty = std::env::var("WHOLE_WARM_ESCAPE_COST").ok()
        .map(|value| value.parse()).transpose()?.unwrap_or(0);
    initial.tuning.checkpoint_route_slack = std::env::var("WHOLE_WARM_ROUTE_SLACK")
        .ok()
        .map(|s| s.parse())
        .transpose()?;

    initial.time_limit = Some(Duration::from_millis(ms));
    initial.max_refinements = cfg.max_refinements;
    if std::env::var_os("WHOLE_WARM_RAW_BITS").is_some() {
        initial
            .model_params
            .insert("raw_truth_bits".into(), true.into());
    }
    for key in [
        "lazy_dust_merge",
        "share_pair_tests",
        "compact_signal_labels",
    ] {
        initial.model_params.insert(key.into(), true.into());
    }
    let predecessor = std::env::var_os("WHOLE_WARM_PREDECESSOR").map(PathBuf::from);
    let mut merged_sibling = serde_json::Value::Null;
    let gap = std::env::var("WHOLE_WARM_GAP").ok();
    ensure!(gap.is_none() || predecessor.is_some(), "opening a slice needs a native predecessor");
    let mut gap_bridges = 0;
    let mut relay_public = Vec::new();
    let lift: usize = std::env::var("WHOLE_WARM_Z_SHIFT")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0);
    if let Some(path) = &predecessor {
        let mut earlier = ExactLayout::from_rcell(&std::fs::read_to_string(path)?.parse()?)?;
        ensure!(
            earlier.dim.0 <= dim.0
                && earlier.dim.1 <= dim.1
                && earlier.dim.2.checked_add(lift).is_some_and(|h| h <= dim.2),
            "predecessor box does not fit the partial search"
        );
        let (previous, mut wires) = super::replay_partial_wires(path, 0)?;
        if let Some(sibling) = std::env::var_os("WHOLE_WARM_SIBLING") {
            let common = PathBuf::from(
                std::env::var_os("WHOLE_WARM_COMMON_PARENT")
                    .context("missing common predecessor")?,
            );
            let sibling = PathBuf::from(sibling);
            let source = std::fs::read(dir.join("source.v"))?;
            for file in [&common, &sibling] {
                ensure!(
                    std::fs::read(
                        file.parent()
                            .context("missing native predecessor dir")?
                            .join("source.v")
                    )? == source,
                    "sibling belongs to another RTL source"
                );
            }
            merged_sibling = checkpoint_union::apply(&mut earlier, &mut wires, &common, &sibling)?;
        }
        if lift > 0 {
            let up = |p: Position| Position(p.0, p.1, p.2 + lift);
            earlier.cells = earlier.cells.into_iter().map(|(p, k)| (up(p), k)).collect();
            for (_, p, _) in &mut earlier.inputs {
                *p = up(*p);
            }
            for (_, p) in &mut earlier.outputs {
                *p = up(*p);
            }
            earlier.dim.2 += lift;
            wires = wires.into_iter().map(|(p, f)| (up(p), f)).collect();
        }
        let bridges = gap.as_ref().map(|cut| checkpoint_gap::insert(&mut earlier, &mut wires, dim, cut))
            .transpose()?.unwrap_or_default();
        let rows = previous["transition_compatible_cases"]
            .as_array()
            .context("missing predecessor verification")?;
        ensure!(
            !rows.is_empty()
                && rows
                    .iter()
                    .all(|r| cube & (1u64 << r.as_u64().unwrap()) != 0),
            "logical trial must preserve all digits verified on its predecessor"
        );
        let prefer_wires = std::env::var_os("WHOLE_WARM_SIGNAL_PREFERENCE").is_some();
        if prefer_wires {
            initial
                .extra_signal_functions
                .extend(wires.values().copied());
        }
        if std::env::var_os("WHOLE_WARM_PATH_EDIT").is_some() {
            let table = small.net_values();
            for (name, pos) in &earlier.outputs {
                if name.starts_with("seg_") {
                    let waveform = *wires.get(pos).context("missing measured output for operand search")?;
                    let (_, net) = small.outputs.iter().find(|(n,_)| n == name).context("missing output in stage")?;
                    let required = initial.output_care.get(name).copied().unwrap_or(0xffff);
                    let preserved = required & !(waveform ^ signature(&table[*net]));
                    relay_public.push((*pos, waveform, preserved));
                }
            }
        }
        let offset = seed(
            &mut initial,
            earlier,
            if prefer_wires {
                wires
            } else {
                Default::default()
            },
        );
        for (pos, _, _) in &mut relay_public {
            *pos = Position(pos.0 + offset[0], pos.1 + offset[1], pos.2);
        }
        gap_bridges = bridges.len();
        if gap_bridges > 0 {
            initial.tuning.prefer_device_path =
                std::env::var("WHOLE_WARM_GAP_BRANCH").map_or(true, |v| v != "0");
        }
        initial.tuning.device_phases.extend(bridges.into_iter().map(|(p,k,f)| {
            (Position(p.0 + offset[0], p.1 + offset[1], p.2), k, f)
        }));
        initial.tuning.stage_edit_radius = Some(
            std::env::var("WHOLE_WARM_EDITS")
                .unwrap_or_else(|_| "4".into())
                .parse()?,
        );
        initial.tuning.prefer_logical_order = Some(Duration::from_millis(ms * 2 / 3));
    }
    let supply_both_input_polarities = std::env::var_os("WHOLE_WARM_INPUT_POLARITIES").is_some();
    if supply_both_input_polarities {
        let values = small.net_values();
        for name in small.input_names() {
            let pattern = &values[small.input_net(&name).unwrap()];
            let inverted = (u64::MAX >> (64 - pattern.len())) ^ signature(pattern);
            initial.required_torch_functions.insert(inverted);
            initial.extra_signal_functions.insert(inverted);
        }
    }
    let roles = std::env::var_os("WHOLE_WARM_ROLES").is_some();
    if roles {
        use std::collections::BTreeSet;
        let values = small.net_values();
        let mut required = small
            .gates()
            .map(|g| signature(&values[g]))
            .collect::<BTreeSet<_>>();
        required.extend(initial.required_torch_functions.iter().copied());
        let mut allowed = required.clone();
        for (p, k) in &initial.tuning.starting_cells {
            if matches!(k, CellKind::Torch(_)) {
                if let Some(&f) = initial.tuning.starting_wire_functions.get(p) {
                    allowed.insert(f);
                }
            }
        }
        initial.required_torch_functions = required;
        initial
            .extra_signal_functions
            .extend(allowed.iter().copied());
        let predicates = allowed
            .iter()
            .map(|f| {
                let cases = (0..16)
                    .filter(|r| f & (1 << r) != 0)
                    .map(|r| format!("r == {r}"))
                    .collect::<Vec<_>>()
                    .join(" or ");
                format!(
                    "all(on(k,r) == ({}) for r: Case)",
                    if cases.is_empty() { "false" } else { &cases }
                )
            })
            .collect::<Vec<_>>()
            .join(" or ");
        ensure!(
            !predicates.is_empty(),
            "warm search needs at least one torch function"
        );
        let source=format!("{}\nfact warm_gate(k:Class) := {predicates};\nrule \"부분 논리식에서 나온 토치 함수만 사용\" {{ forall c: Cell {{ require Kind[c] is Torch(_) -> any(Carries[c,k] for k: Class where warm_gate(k)); }} }}",
            include_str!("../../src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl"));
        let path = dir.join("warm-roles.rsdsl");
        std::fs::write(&path, source)?;
        initial.model_file = Some(path);
    }
    let relay = std::env::var("WHOLE_WARM_RELAY").ok()
        .map(|request| relay_domain(&small, &mut initial, &request)).transpose()?;
    let route_phases = std::env::var("WHOLE_WARM_PATH").ok()
        .map(|request| relay_path::propose_preserving(&mut initial, &request, &relay_public)).transpose()?;
    let mut routing_room = serde_json::Value::Null;
    if let Ok(request) = std::env::var("WHOLE_WARM_ROOM") {
        ensure!(predecessor.is_some(), "a routing room requires a native predecessor");
        let mut fields = request.split(',');
        let hex = |s: &str| u16::from_str_radix(s.trim_start_matches("0x"), 16).map(u64::from);
        let target = hex(fields.next().context("missing target waveform")?)?;
        let halo: usize = fields.next().context("missing routing halo")?.parse()?;
        let parents = fields.map(hex).collect::<Result<Vec<_>, _>>()?;
        ensure!(!parents.is_empty() && parents.iter().fold(0, |a, &p| a | p) == target,
            "routing room expects the positive OR of its operand waveforms");
        let deletion_only = std::env::var_os("WHOLE_WARM_ROOM_DELETE").is_some();
        if deletion_only {
            ensure!(cube != 0xffff, "use the whole box for the final full-table solve");
        }
        super::whole_gate_cones::cone_room::scope_with_deletions(&mut initial, target, &parents, halo, deletion_only);
        routing_room = serde_json::json!({"target_waveform":target,"operand_waveforms":parents,"halo":halo,
            "deletion_only_outside":deletion_only,"deletable_cells":initial.removable_cells.len()});
    }
    if let Ok(radius) = std::env::var("WHOLE_WARM_END_ROOM") {
        ensure!(cube != 0xffff, "endpoint rooms are for partial observations");
        let centers = relay_path::scope_ends(&mut initial,
            route_phases.as_ref().context("endpoint room requires an operand search")?, radius.parse()?);
        routing_room["endpoint_centers"] = centers.into();
        routing_room["deletable_cells"] = initial.removable_cells.len().into();
    }
    if let Ok(radius) = std::env::var("WHOLE_WARM_SOFT_END_ROOM") {
        let mut trial = initial.clone();
        let centers = relay_path::scope_ends(&mut trial,
            route_phases.as_ref().context("a soft room requires an operand search")?, radius.parse()?);
        initial.tuning.checkpoint_optional_kinds.extend(trial.fixed_cells);
        initial.tuning.checkpoint_optional_kinds.extend(trial.removable_cells);
        initial.tuning.checkpoint_keep_outer = std::env::var_os("WHOLE_WARM_SOFT_KEEP_OLD").is_some();
        routing_room["reversible_endpoint_centers"] = centers.into();
        routing_room["reversible_kind_domains"] = initial.tuning.checkpoint_optional_kinds.len().into();
    }
    initial.tuning.checkpoint_root_slice = std::env::var("WHOLE_WARM_ROOT_MS").ok()
        .map(|s| s.parse().map(Duration::from_millis)).transpose()?;
    if let Ok(setting) = std::env::var("WHOLE_WARM_CONTACT_PORT") {
        let (name, radius) = setting.split_once(',').context("expected contact output name,radius")?;
        ensure!(cube != 0xffff && small.outputs.iter().any(|(n,_)|n == name),
            "contact ports require a known partial observation");
        let count = relay_path::focus_contact(&mut initial, name,
            route_phases.as_ref().context("contact port requires an operand search")?, radius.parse()?);
        routing_room["contact_port_candidates"] = count.into();
    }
    if std::env::var_os("WHOLE_WARM_OPEN_SOLID_PROBES").is_some() && !initial.solid_observations.is_empty() {
        let mut source = match &initial.model_file {
            Some(file) => std::fs::read_to_string(file)?,
            None => include_str!("../../src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl").to_owned(),
        };
        source.push_str(r#"
rule "중간 받침에 반전 토치를 붙일 자리를 남김" {
    forall o: Output where solid_output(o) {
        require any(Observe[o,c] and
            any(Kind[step(c, opposite(dir(a)))] is Air | Torch(a)
                for a: Attach where has(step(c, opposite(dir(a)))))
            for c: Cell where output_site(o,c));
    }
}
"#);
        let file = dir.join("warm-solid-probes.rsdsl");
        std::fs::write(&file, source)?;
        initial.model_file = Some(file);
    }
    let probe_names = small
        .outputs
        .iter()
        .filter(|(name, _)| name.starts_with("probe_"))
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    if std::env::var_os("WHOLE_WARM_RESELECT").is_some() {
        ensure!(predecessor.is_some() && cube != 0xffff, "reselection requires a partial predecessor");
        for x in 0..dim.0 { for y in 0..dim.1 { for z in 0..dim.2 {
            let p = Position(x,y,z);
            match initial.tuning.starting_cells.get(&p) {
                Some(CellKind::Switch(_)) => {},
                Some(&kind) => { initial.removable_cells.insert(p,kind); },
                None => { initial.fixed_cells.insert(p,CellKind::Air); },
            }
        }}}
        routing_room["deletable_cells"] = initial.removable_cells.len().into();
        routing_room["reselect_outputs"] = true.into();
    }
    let diagnostic = std::env::var_os("WHOLE_CHECK_CHECKPOINT_GEOMETRY").is_some();
    if diagnostic {
        ensure!(predecessor.is_some(), "checkpoint check needs a predecessor");
        initial.removable_cells.clear();
        for x in 0..dim.0 { for y in 0..dim.1 { for z in 0..dim.2 {
            let p = Position(x,y,z);
            initial.fixed_cells.insert(p,initial.tuning.starting_cells.get(&p).copied().unwrap_or(CellKind::Air));
        }}}
        for (n,p) in &initial.tuning.starting_inputs {
            if let Some(CellKind::Switch(d)) = initial.fixed_cells.get(p) {
                initial.input_sites.insert(n.clone(),vec![(*p,*d)]);
            }
        }
    }
    let (outcome, stats) = ExactLocalPlacer::from_netlist(small).place(&initial)?;
    if diagnostic {
        let mut differences = Vec::new();
        if let ExactOutcome::Placed(p) = &outcome {
            for (pos, predicted) in &p.signals {
                if let Some(&actual) = initial.tuning.starting_wire_functions.get(pos) {
                    if *predicted != actual {
                        differences.push(serde_json::json!({"cell":[pos.0,pos.1,pos.2],
                          "kind":format!("{:?}", initial.fixed_cells[pos]),"measured":actual,"model":predicted}));
                    }
                }
            }
        }
        let result = match &outcome {
            ExactOutcome::Placed(_) => "SAT", ExactOutcome::Infeasible => "UNSAT",
            ExactOutcome::Unknown{..} => "UNKNOWN"
        };
        return Ok(serde_json::json!({"status":"fixed-geometry-diagnostic","outcome":result,
            "fixed_cells":initial.fixed_cells.len(),"candidate_count":stats.full_sat_candidates,"refinements":stats.refinements,
            "signal_differences":differences,"solve_ms":stats.solve_time.as_millis()}));
    }
    let fixed_air = initial.fixed_cells.values().filter(|k| **k == CellKind::Air).count();
    let mut log = serde_json::json!({"cube":cube,"box":[dim.0,dim.1,dim.2],"fixed_cells":initial.fixed_cells.len(),"fixed_air_cells":fixed_air,"fixed_occupied_cells":initial.fixed_cells.len()-fixed_air,"fixed_pins":0,"input_contract":pin_contract,"variables":stats.variables,"clauses":stats.clauses,"solve_ms":stats.solve_time.as_millis()});
    log["routing_room"] = routing_room;
    log["private_root_budget_ms"] = serde_json::json!(initial.tuning.checkpoint_root_slice.map(|d| d.as_millis()));
    log["checkpoint_gap"] = serde_json::to_value(gap)?;
    log["gap_device_suggestions"] = gap_bridges.into();
    log["case_rank_levels"] = case_rank.into();
    log["stage_levels"] = initial.stage_levels.into();
    log["checkpoint_route_slack"] = initial.tuning.checkpoint_route_slack.into();
    log["checkpoint_solid_taps"] = initial.tuning.checkpoint_solid_taps.into();
    log["checkpoint_junctions"] = initial.tuning.checkpoint_junctions.into();
    log["checkpoint_source_limits"] = initial.tuning.checkpoint_source_limits.into();
    log["continuation_ports"] = serde_json::to_value(&initial.tuning.continuation_ports)?;
    log["checkpoint_route_hops"] = initial.tuning.checkpoint_route_hops.into();
    log["checkpoint_powered_paths"] = initial.tuning.checkpoint_powered_paths.into();
    log["checkpoint_escape_penalty"] = initial.tuning.checkpoint_escape_penalty.into();
    log["checkpoint_new_blocks"] = initial.tuning.checkpoint_new_blocks.into();
    log["checkpoint_route_window"] = initial.tuning.checkpoint_route_window.into();
    log["repair_core_slice_ms"] = core_ms.into();
    log["geometry_only_edit_cost"] = initial.tuning.checkpoint_geometry_only.into();
    log["predecessor_z_shift"] = lift.into();
    record_observation_care(&mut log, &initial.output_care)?;
    log["project_cared_electrical_rows"] = initial.project_cared_electrical_rows.into();
    log["electrical_case_mask"] = stats.electrical_case_mask.into();
    if relay.as_ref().and_then(|r| r["name"].as_str()).is_some_and(|name| !name.starts_with("probe_")) {
        log["public_relay_domain"] = serde_json::to_value(relay)?;
    } else {
        log["auxiliary_relay_domain"] = serde_json::to_value(relay)?;
    }
    log["relay_path_preference"] = serde_json::to_value(route_phases)?;
    log["merged_sibling_preference"] = merged_sibling;
    log["restricted_torch_roles"] = roles.into();
    log["supply_both_input_polarities"] = supply_both_input_polarities.into();
    log["predecessor"] = serde_json::to_value(&predecessor)?;
    log["verified_internal_probes"] = serde_json::json!([]);
    let file = dir.join("cofactor-partial.rcell");
    let verified_cube = match outcome {
        ExactOutcome::Placed(mut p) => {
            if !probe_names.is_empty() {
                std::fs::write(dir.join("native-probes.rcell"), p.rcell.to_string())?;
                // Only the extra observation declarations go away. The world
                // and every block picked by Exact are shared by both files.
                p.rcell.outputs.retain(|p| !p.name.starts_with("probe_"));
                p.rcell
                    .expectations
                    .retain(|e| !e.output.starts_with("probe_"));
                log["verified_internal_probes"] = serde_json::to_value(probe_names)?;
            }
            std::fs::write(&file, p.rcell.to_string())?;
            log["status"] = "verified_partial".into();
            log["blocks"] = p.block_count.into();
            cube
        }
        _ => {
            let Some(prior) = predecessor.as_ref() else {
                log["status"] = "no_partial".into();
                return Ok(log);
            };
            std::fs::copy(prior, &file)?;
            log["status"] = "reused_verified_predecessor".into();
            0
        }
    };
    load_partial(cfg, &file, verified_cube, log)
}

fn load_partial(
    cfg: &mut ExactPlacerConfig,
    file: &std::path::Path,
    verified_cube: u64,
    mut log: serde_json::Value,
) -> eyre::Result<serde_json::Value> {
    let layout = ExactLayout::from_rcell(&std::fs::read_to_string(&file)?.parse()?)?;
    ensure!(
        layout.dim.0 <= cfg.dim.0 && layout.dim.1 <= cfg.dim.1 && layout.dim.2 <= cfg.dim.2,
        "resume geometry does not fit the new box"
    );
    let (measured, wires) = super::replay_partial_wires(file, verified_cube)?;

    log["translation_into_full_box"] = serde_json::json!(seed(cfg, layout, wires));
    let rows = measured["transition_compatible_cases"]
        .as_array()
        .context("missing cofactor verification")?;
    ensure!(
        !rows.is_empty(),
        "no independently verified digit to resume"
    );
    for r in rows {
        cfg.tuning.starting_port_rows |= 1u64 << r.as_u64().context("invalid row")?;
    }
    cfg.tuning.next_port_row = (0..16)
        .filter(|r| cfg.tuning.starting_port_rows & (1 << r) == 0)
        .min_by_key(|&r| {
            let missing = measured["missing_taps_after_one_more_row"][r]
                .as_array()
                .map_or(7, Vec::len);
            let diff = measured["actual_segments"][r].as_u64().map_or(7, |actual| {
                (actual ^ u64::from(super::MASKS[r])).count_ones()
            });
            (missing, diff, r)
        });
    if let Ok(requested) = std::env::var("WHOLE_NEXT_PORT_ROW") {
        let row: usize = requested.parse()?;
        ensure!(
            row < 16 && measured["actual_segments"][row].as_u64().is_some(),
            "next repair row must be an input that settled in the checkpoint"
        );
        if cfg.tuning.starting_port_rows & (1 << row) == 0 {
            cfg.tuning.next_port_row = Some(row);
        }
    }
    if let Some(row) = cfg.tuning.next_port_row {
        if let Some(actual) = measured["actual_segments"][row].as_u64() {
            let diff = actual ^ u64::from(super::MASKS[row]);
            cfg.tuning.next_row_matching_ports = (0..7)
                .filter(|i| diff & (1 << i) == 0)
                .map(|i| format!("seg_{i}"))
                .collect();
        }
    }
    log["next_digit"] = cfg.tuning.next_port_row.into();
    log["replay"] = measured;
    Ok(log)
}
