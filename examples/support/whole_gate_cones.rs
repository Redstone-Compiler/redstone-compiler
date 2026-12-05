//! Temporary, re-grounded native gate goals. Keep the original four input
//! bits in every model and pass only backtrackable polarities to later boxes.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};

use eyre::ensure;
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::physical_cell::PhysicalCellDocument;
use redstone_compiler::transform::place_and_route::local_placer::exact::{
    CellKind, ExactLayout, ExactLocalPlacer, ExactOutcome, ExactPlacerConfig, NetDriver, NorNetlist,
};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::Simulator;

#[path = "cone_mounts.rs"]
pub(crate) mod cone_mounts;

#[path = "cone_room.rs"]
pub(crate) mod cone_room;

#[path = "cone_overpass.rs"]
mod cone_overpass;

#[path = "cone_operands.rs"]
mod cone_operands;

#[path = "cone_donor.rs"]
mod cone_donor;

#[path = "cone_advance.rs"]
mod cone_advance;

#[path = "cone_trim.rs"]
mod cone_trim;

#[path = "cone_final.rs"]
mod cone_final;

/// Remove only previously empty cells outside short operand routes in a
/// temporary native stage. The final whole-box call can keep its full domain.
pub(super) fn scope_room(cfg: &mut ExactPlacerConfig, target: u64, parents: &[u64], halo: usize) {
    cone_room::scope(cfg, target, parents, halo)
}

fn subset(net: &NorNetlist, active: &BTreeSet<usize>) -> NorNetlist {
    let mut ids = BTreeMap::new();
    let mut nets = Vec::new();
    for old in net.topological_order() {
        if !active.contains(&old) {
            continue;
        }
        let mut node = net.nets[old].clone();
        node.gate_inputs = node.gate_inputs.iter().map(|p| ids[p]).collect();
        ids.insert(old, nets.len());
        nets.push(node);
    }
    let outputs = active
        .iter()
        .filter(|&&n| !matches!(net.nets[n].driver, NetDriver::Input(_)))
        .map(|&n| (net.nets[n].name.clone(), ids[&n]))
        .collect();
    NorNetlist {
        nets,
        outputs,
        state: Vec::new(),
    }
}

fn budgeted_model(
    net: &NorNetlist,
    dim: DimSize,
    seed: u32,
    budget: Duration,
) -> ExactPlacerConfig {
    let mut cfg = ExactPlacerConfig::new(dim);
    cfg.rank_levels = 0;
    cfg.stage_levels = 0;
    cfg.time_limit = Some(budget);
    cfg.seed = seed;
    cfg.tuning.direct_input_inverters = true;
    let values = net
        .net_values()
        .iter()
        .map(|rows| {
            rows.iter()
                .enumerate()
                .fold(0u64, |f, (i, &v)| f | (u64::from(v) << i))
        })
        .collect::<Vec<_>>();
    for (n, node) in net.nets.iter().enumerate() {
        if node.driver == NetDriver::Gate {
            cfg.required_torch_functions.insert(values[n]);
        }
        if node.gate_inputs.is_empty() {
            continue;
        }
        let mut subsets = BTreeSet::from([0]);
        for &p in &node.gate_inputs {
            let extended = subsets.iter().map(|&f| f | values[p]).collect::<Vec<_>>();
            subsets.extend(extended);
        }
        cfg.extra_signal_functions.extend(subsets);
    }
    for key in [
        "lazy_dust_merge",
        "compact_signal_labels",
        "share_pair_tests",
    ] {
        cfg.model_params.insert(key.into(), true.into());
    }
    // On an expanding box, this entire face stays a boundary. The four
    // switches independently choose their cells, heights and attachments.
    let sites = (0..dim.0)
        .flat_map(|x| {
            (0..dim.2).flat_map(move |z| {
                [
                    Direction::Bottom,
                    Direction::East,
                    Direction::West,
                    Direction::South,
                    Direction::North,
                ]
                .into_iter()
                .map(move |d| (Position(x, 0, z), d))
            })
        })
        .collect::<Vec<_>>();
    for name in net.input_names() {
        cfg.input_sites.insert(name, sites.clone());
    }
    cfg
}

/// Resume only after freshly decoding the RCELL geometry as Minecraft NBT
/// and testing every selected native gate through the full transition table.
fn replay(net: &NorNetlist, path: &Path) -> eyre::Result<(ExactLayout, BTreeSet<usize>)> {
    replay_sources(net, path, false)
}

/// A refuted SAT candidate can still contain valid intermediate signals.
/// Discard its proposed probes and recover only actual input-rooted functions
/// measured at the same physical device across every ordered transition.
fn replay_sources(
    net: &NorNetlist,
    path: &Path,
    remeasure: bool,
) -> eyre::Result<(ExactLayout, BTreeSet<usize>)> {
    let doc: PhysicalCellDocument = std::fs::read_to_string(path)?.parse()?;
    let mut layout = ExactLayout::from_rcell(&doc)?;
    let placed = super::read_partial_layout(path)?;
    let world = NBTRoot::from_nbt_bytes(&placed.world.to_nbt().to_gzip_bytes()?)?.to_world();
    let rows = net.net_values();
    let raw = net.input_names();
    ensure!(
        layout
            .inputs
            .iter()
            .map(|(name, _, _)| name)
            .collect::<BTreeSet<_>>()
            == raw.iter().collect(),
        "source checkpoint has different input names"
    );
    let mut active = net
        .nets
        .iter()
        .enumerate()
        .filter_map(|(i, g)| matches!(g.driver, NetDriver::Input(_)).then_some(i))
        .collect::<BTreeSet<_>>();
    if remeasure {
        layout.outputs.clear();
    }
    let signals = placed
        .outputs
        .iter()
        .filter(|_| !remeasure)
        .map(|o| {
            let n = net
                .nets
                .iter()
                .position(|g| g.name == o.name)
                .ok_or_else(|| eyre::eyre!("unknown checkpoint output {}", o.name))?;
            active.insert(n);
            Ok((o.position(), n))
        })
        .collect::<eyre::Result<Vec<_>>>()?;
    let drive = |sim: &mut Simulator, row: usize| -> eyre::Result<()> {
        sim.advance_idle_cycles(61)?;
        sim.drive_inputs_with_limits(
            layout
                .inputs
                .iter()
                .map(|(name, p, _)| (*p, row & (1 << raw.binary_search(name).unwrap()) != 0))
                .collect(),
            4096,
            2_000_000,
        )?;
        for &(pos, n) in &signals {
            ensure!(
                sim.world()[pos].kind.is_powered() == rows[n][row],
                "source checkpoint failed on {} at row {}",
                net.nets[n].name,
                row
            );
        }
        ensure!(
            !sim.world()
                .iter_block()
                .iter()
                .any(|(p, _)| sim.is_torch_burned_out(*p)),
            "source checkpoint torch burnout"
        );
        Ok(())
    };
    let mut wire_truth = BTreeMap::new();
    let mut settled = Vec::new();
    for from in 0..16 {
        let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 4096, 2_000_000, 0)?;
        drive(&mut sim, from)?;
        for &p in layout.cells.keys() {
            *wire_truth.entry(p).or_insert(0u64) |=
                u64::from(sim.world()[p].kind.is_powered()) << from;
        }
        settled.push(sim);
    }
    let mut unstable = BTreeSet::new();
    for sim in settled {
        for to in 0..16 {
            let mut next = sim.clone();
            drive(&mut next, to)?;
            for (&p, &f) in &wire_truth {
                if next.world()[p].kind.is_powered() != (f & (1 << to) != 0) {
                    unstable.insert(p);
                }
            }
        }
    }
    wire_truth.retain(|p, _| !unstable.contains(p));
    // An unconstrained native solve can produce additional original gates
    // incidentally. Promote a probe only when every ordered transition agreed
    // at that actual block and all logical predecessors are present.
    for n in net.topological_order() {
        let source = &net.nets[n];
        if active.contains(&n) || !source.gate_inputs.iter().all(|p| active.contains(p)) {
            continue;
        }
        let target = rows[n]
            .iter()
            .enumerate()
            .fold(0, |f, (r, &v)| f | (u64::from(v) << r));
        let pos = layout
            .cells
            .iter()
            .filter(|(p, _)| wire_truth.get(p) == Some(&target))
            .filter(|(_, kind)| match source.driver {
                NetDriver::Gate => matches!(kind, CellKind::Torch(_)),
                NetDriver::Or => {
                    matches!(
                        kind,
                        CellKind::Torch(_) | CellKind::Repeater(_) | CellKind::Dust
                    ) || (**kind == CellKind::Solid && !net.outputs.iter().any(|(_, id)| *id == n))
                }
                _ => false,
            })
            .min_by_key(|(_, kind)| **kind == CellKind::Solid)
            .map(|(&p, _)| p);
        if let Some(p) = pos {
            active.insert(n);
            layout.outputs.push((source.name.clone(), p));
        }
    }
    ensure!(
        active
            .iter()
            .all(|&n| net.nets[n].gate_inputs.iter().all(|p| active.contains(p))),
        "incomplete source checkpoint dependencies"
    );
    for &n in &active {
        if net.nets[n].driver != NetDriver::Gate {
            continue;
        }
        let wave = rows[n]
            .iter()
            .enumerate()
            .fold(0, |f, (r, &v)| f | (u64::from(v) << r));
        ensure!(
            layout
                .cells
                .iter()
                .any(|(p, k)| matches!(k, CellKind::Torch(_)) && wire_truth.get(p) == Some(&wave)),
            "source checkpoint lacks a transition-stable physical torch for {}",
            net.nets[n].name
        );
    }
    layout.signals = wire_truth;
    Ok((layout, active))
}

/// The room builder uses the old block map to distinguish removable devices
/// from vacant cells. Dropping dense verified wiring here would turn those
/// previously live cells into hard Air in the next temporary neighborhood.
fn seed_from_cone(cfg: &mut ExactPlacerConfig, mut layout: ExactLayout) {
    cfg.extra_signal_functions
        .extend(layout.signals.values().copied());
    let signals = std::mem::take(&mut layout.signals);
    super::whole_cofactor::seed(cfg, layout, signals);
}

fn suggest_direct_mount(cfg: &mut ExactPlacerConfig, mounted: u64) -> Option<Position> {
    let chosen = cfg
        .tuning
        .starting_wire_functions
        .iter()
        .filter(|(p, f)| {
            **f == mounted && cfg.tuning.starting_cells.get(p) == Some(&CellKind::Solid)
        })
        .flat_map(|(&base, _)| {
            [
                Direction::Bottom,
                Direction::East,
                Direction::West,
                Direction::South,
                Direction::North,
            ]
            .into_iter()
            .filter_map(move |attach| Some((base.walk(attach.inverse())?, attach, base)))
        })
        .filter(|(p, _, _)| cfg.dim.bound_on(*p) && !cfg.tuning.starting_cells.contains_key(p))
        .min_by_key(|(p, attach, base)| {
            (
                p.forwards()
                    .iter()
                    .filter(|q| **q != *base && cfg.tuning.starting_cells.contains_key(q))
                    .count(),
                usize::from(*attach != Direction::Bottom),
                *p,
            )
        });
    if let Some((p, attach, _)) = chosen {
        cfg.tuning.device_phases.push((p, CellKind::Torch(attach), Some(mounted ^ 0xffff)));
        cfg.tuning.prefer_device_path = true;
        Some(p)
    } else {
        None
    }
}

/// Representatives where each source contributes the only powered input
/// when such a row exists. A NOR's unpowered support gets its own row too.
fn operand_rows(parents: &[u64], full: u64) -> u64 {
    let mut selected = 0;
    let union = parents.iter().fold(0, |a, b| a | b);
    let first = |bits: u64| bits & bits.wrapping_neg();
    selected |= first(full & !union);
    for (i, &operand) in parents.iter().enumerate() {
        let others = parents
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .fold(0, |a, (_, b)| a | b);
        let exclusive = operand & !others;
        selected |= first(if exclusive == 0 { operand } else { exclusive });
    }
    selected
}

fn priority(net: &NorNetlist, active: &BTreeSet<usize>, n: usize) -> (usize, usize, usize) {
    let mut priority = usize::MAX;
    for (_, end) in &net.outputs {
        let mut missing = BTreeSet::new();
        let mut pending = vec![*end];
        while let Some(id) = pending.pop() {
            if !active.contains(&id) && missing.insert(id) {
                pending.extend(&net.nets[id].gate_inputs);
            }
        }
        if missing.contains(&n) {
            priority = priority.min(missing.len());
        }
    }
    (priority, net.nets[n].gate_inputs.len(), n)
}

pub(super) fn initialize(
    net: &NorNetlist,
    final_cfg: &mut ExactPlacerConfig,
    each_ms: u64,
    total_ms: u64,
    dir: &Path,
) -> eyre::Result<serde_json::Value> {
    ensure!(
        net.state.is_empty()
            && net.input_names().len() == 4
            && final_cfg.tuning.starting_cells.is_empty(),
        "gate cone start needs a cold four-input combinational model"
    );
    let start = Instant::now();
    let deadline = start + Duration::from_millis(total_ms);
    let mut live = net
        .nets
        .iter()
        .enumerate()
        .filter_map(|(n, g)| matches!(g.driver, NetDriver::Input(_)).then_some(n))
        .collect::<BTreeSet<_>>();
    let mut previous = None::<ExactLayout>;
    let mut initial_trim = serde_json::Value::Null;
    if let Some(path) = std::env::var_os("WHOLE_GATE_CONE_RESUME") {
        let remeasure = std::env::var_os("WHOLE_GATE_CONE_REMEASURE").is_some();
        let (layout, active) = replay_sources(net, Path::new(&path), remeasure)?;
        if remeasure {
            let renamed = dir.join("remeasured-native-cone.rcell");
            std::fs::write(
                &renamed,
                layout.to_rcell("remeasured_native_cone").to_string(),
            )?;
            let (_, confirmed) = replay(net, &renamed)?;
            ensure!(
                confirmed == active,
                "reloaded physical source probes changed"
            );
        }
        ensure!(
            layout.dim.0 <= final_cfg.dim.0
                && layout.dim.1 <= final_cfg.dim.1
                && layout.dim.2 <= final_cfg.dim.2,
            "source checkpoint exceeds target box"
        );
        if let Ok(ms) = std::env::var("WHOLE_GATE_CONE_TRIM_MS") {
            let (trimmed, report) = cone_trim::compact(net, &active, &layout, dir, ms.parse()?)?;
            if let Some(compact) = trimmed {
                previous = Some(compact);
            }
            initial_trim = report;
            eprintln!("NATIVE_PREFIX_TRIM {initial_trim}");
            std::fs::write(
                dir.join("initial-trim.json"),
                serde_json::to_vec_pretty(&initial_trim)?,
            )?;
        }
        previous.get_or_insert(layout);
        live = active;
    }
    let max_refinements = std::env::var("WHOLE_GATE_CONE_REFINEMENTS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    let end_room = std::env::var("WHOLE_GATE_CONE_END_ROOM")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    let contact_radius = std::env::var("WHOLE_GATE_CONE_CONTACT_RADIUS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    let overpass = std::env::var("WHOLE_GATE_CONE_OVERPASS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    let mut donors = Vec::new();
    if let Ok(paths) = std::env::var("WHOLE_GATE_CONE_DONORS") {
        for p in paths.split(',') {
            let (donor, measured) = replay_sources(net, Path::new(p), true)?;
            ensure!(
                net.outputs.iter().any(|(_, n)| !measured.contains(n)),
                "a source donor must be an incomplete physical circuit"
            );
            donors.push(donor);
        }
    }
    let ranks = std::env::var("WHOLE_GATE_CONE_RANKS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    let volume_pins = std::env::var("WHOLE_PIN_CONTRACT").as_deref() == Ok("volume");
    let edit_radius = std::env::var("WHOLE_GATE_CONE_EDIT_RADIUS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?;
    let new_blocks = std::env::var("WHOLE_GATE_CONE_NEW_BLOCKS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?;
    let core_ms = std::env::var("WHOLE_GATE_CONE_CORE_MS")
        .ok()
        .map(|s| s.parse::<u64>())
        .transpose()?;
    let route_window = std::env::var("WHOLE_GATE_CONE_WINDOW")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    let hops = std::env::var("WHOLE_GATE_CONE_HOPS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(4);
    let room = std::env::var("WHOLE_GATE_CONE_AIR_HALO")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    let mount_ms = std::env::var("WHOLE_GATE_CONE_MOUNT_MS")
        .ok()
        .map(|s| s.parse::<u64>())
        .transpose()?
        .unwrap_or(0);
    let focus = std::env::var("WHOLE_GATE_CONE_FOCUS_NET")
        .or_else(|_| std::env::var("WHOLE_GATE_CONE_FOCUS_PORT"))
        .ok()
        .map(|name| {
            let id = net
                .outputs
                .iter()
                .find(|(n, _)| n == &name)
                .map(|(_, n)| *n)
                .or_else(|| net.nets.iter().position(|node| node.name == name))
                .ok_or_else(|| eyre::eyre!("unknown cone focus source {name}"))?;
            let mut nodes = BTreeSet::new();
            let mut queue = vec![id];
            while let Some(n) = queue.pop() {
                if nodes.insert(n) {
                    queue.extend(&net.nets[n].gate_inputs);
                }
            }
            Ok::<_, eyre::Report>(nodes)
        })
        .transpose()?;
    let edge_sweeps = std::env::var("WHOLE_GATE_CONE_EDGE_SWEEPS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    let focus_epochs = std::env::var("WHOLE_GATE_CONE_FOCUS_EPOCHS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    let continuations = std::env::var("WHOLE_GATE_CONE_CONTINUATIONS").unwrap_or_default();
    let mut reopen = std::env::var("WHOLE_GATE_CONE_REOPEN")
        .ok()
        .map(|name| {
            let n = net
                .nets
                .iter()
                .position(|g| g.name == name)
                .ok_or_else(|| eyre::eyre!("unknown source to reopen {name}"))?;
            ensure!(
                live.contains(&n) && net.nets[n].driver == NetDriver::Or,
                "reopening requires a previously measured passive OR"
            );
            Ok::<usize, eyre::Report>(n)
        })
        .transpose()?;
    let relays = std::env::var("WHOLE_GATE_CONE_RELAY").unwrap_or_default();
    let full = (1u64 << 16) - 1;
    let functions = net
        .net_values()
        .iter()
        .map(|rows| {
            rows.iter()
                .enumerate()
                .fold(0u64, |f, (i, &v)| f | (u64::from(v) << i))
        })
        .collect::<Vec<_>>();
    let advance_ms = std::env::var("WHOLE_GATE_CONE_ADVANCE_MS")
        .ok()
        .map(|s| s.parse::<u64>())
        .transpose()?
        .unwrap_or(0);
    let trim_after = std::env::var("WHOLE_GATE_CONE_TRIM_EVERY_MS")
        .ok()
        .map(|s| s.parse::<u64>())
        .transpose()?
        .unwrap_or(0);
    let mut attempted_advances = BTreeSet::new();
    let mut history = Vec::new();
    let mut recovered_hints = 0usize;
    let mut audited = BTreeMap::<usize, u32>::new();
    let mut misses = BTreeSet::new();
    let mut epoch = 0usize;
    let maxdim = final_cfg.dim;
    while live.len() + 1 < net.nets.len() && Instant::now() < deadline {
        let active_focus = focus.as_ref().filter(|nodes| {
            focus_epochs > 0
                && epoch % (focus_epochs + 1) < focus_epochs
                && nodes.iter().any(|p| !live.contains(p))
        });
        let next = net
            .nets
            .iter()
            .enumerate()
            .filter(|(n, g)| {
                !live.contains(n)
                    && active_focus.is_none_or(|nodes| nodes.contains(n))
                    && !misses.contains(n)
                    && g.gate_inputs.iter().all(|p| live.contains(p))
            })
            .min_by_key(|(n, node)| {
                let wanted = if node.driver == NetDriver::Gate {
                    functions[*n] ^ full
                } else {
                    functions[*n]
                };
                let immediate = previous.as_ref().is_some_and(|l| {
                    l.signals.iter().any(|(p, &f)| {
                        f == wanted
                            && (node.driver != NetDriver::Gate
                                || l.cells.get(p) == Some(&CellKind::Solid))
                    })
                });
                let effort = previous.as_ref().map_or(0, |l| {
                    let parents = node
                        .gate_inputs
                        .iter()
                        .map(|&p| functions[p])
                        .collect::<Vec<_>>();
                    cone_room::effort(l, wanted, &parents)
                });
                let reach = priority(net, &live, *n);
                let public_distance = if std::env::var_os("WHOLE_GATE_CONE_PREFER_PUBLIC").is_some()
                {
                    reach.0.min(4)
                } else {
                    0
                };
                (
                    focus.as_ref().is_some_and(|v| !v.contains(n)),
                    !immediate,
                    public_distance,
                    effort,
                    reach,
                )
            })
            .map(|(n, _)| n);
        let again = reopen.take();
        let Some(n) = again.or(next) else {
            if misses.is_empty() {
                break;
            }
            misses.clear();
            epoch += 1;
            continue;
        };
        let mut proposed = live.clone();
        proposed.insert(n);
        let mut small = subset(net, &proposed);
        if std::env::var_os("WHOLE_GATE_CONE_TARGET_ONLY").is_some() {
            // All prior NOR functions still need actual physical torches. The
            // replay below locates their taps and verifies the full prefix.
            small.outputs.retain(|(name, _)| *name == net.nets[n].name);
        } else if std::env::var_os("WHOLE_GATE_CONE_PUBLIC_ONLY").is_some() {
            // Internal taps remain available to the physical circuit. Check
            // them again from all transitions when extending the prefix.
            small.outputs.retain(|(name, _)| {
                *name == net.nets[n].name || net.outputs.iter().any(|(port, _)| port == name)
            });
        }
        let gates = proposed.len() - 4;
        let dim = DimSize(
            (5 + gates / 2 + epoch.min(3)).min(maxdim.0),
            (4 + gates / 2 + epoch.min(3)).min(maxdim.1),
            (3 + gates / 7).min(maxdim.2),
        );
        let budget = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_millis(each_ms));
        let dim = previous.as_ref().map_or(dim, |l| {
            let mut result = DimSize(dim.0.max(l.dim.0), dim.1.max(l.dim.1), dim.2.max(l.dim.2));
            // Expanding in the direction of routing leaves switches on the
            // two current input faces legal, while all four can still move.
            if epoch == 0
                && l.inputs
                    .iter()
                    .all(|(_, p, _)| p.0 == 0 || p.0 + 1 == l.dim.0)
                && l.inputs.iter().any(|(_, p, _)| p.0 == 0)
                && l.inputs.iter().any(|(_, p, _)| p.0 + 1 == l.dim.0)
            {
                let area = result.0 * result.1;
                result.0 = l.dim.0;
                result.1 = l.dim.1.max(area.div_ceil(l.dim.0)).min(maxdim.1);
            }
            result
        });
        let mut cfg = budgeted_model(
            &small,
            dim,
            final_cfg.seed.wrapping_add(epoch as u32 * 17),
            budget,
        );
        if std::env::var("WHOLE_GATE_CONE_SOLID_PORTS")
            .ok()
            .is_some_and(|ports| ports.split(',').any(|name| name == net.nets[n].name))
        {
            ensure!(
                net.nets[n].driver == NetDriver::Or && !net.outputs.iter().any(|(_, id)| *id == n),
                "only a nonpublic passive observation can be a solid junction"
            );
            cfg.solid_observations.insert(net.nets[n].name.clone());
        }
        if std::env::var_os("WHOLE_GATE_CONE_SINK_MOUNTS").is_some()
            && net.nets[n].driver == NetDriver::Or
            && !net.outputs.iter().any(|(_, id)| *id == n)
            && net
                .nets
                .iter()
                .any(|node| node.driver == NetDriver::Gate && node.gate_inputs.as_slice() == [n])
        {
            cfg.solid_observations.insert(net.nets[n].name.clone());
        }
        cfg.max_refinements = max_refinements.unwrap_or(final_cfg.max_refinements);
        if let Some(raw) = final_cfg.model_params.get("raw_truth_bits") {
            cfg.model_params.insert("raw_truth_bits".into(), raw.clone());
        }
        cfg.tuning.ground_whole_cases = final_cfg.tuning.ground_whole_cases;
        cfg.tuning.all_row_islands = final_cfg.tuning.all_row_islands;
        cfg.tuning.lazy_power_ranks = final_cfg.tuning.lazy_power_ranks;
        cfg.tuning.learn_source_masks = final_cfg.tuning.learn_source_masks;
        cfg.tuning.power_sweeps = final_cfg.tuning.power_sweeps;
        cfg.tuning.power_sweep_rows = final_cfg.tuning.power_sweep_rows;
        if edge_sweeps > 0 {
            cfg.tuning.power_sweeps = edge_sweeps;
            let parents = net.nets[n]
                .gate_inputs
                .iter()
                .map(|&p| functions[p])
                .collect::<Vec<_>>();
            cfg.tuning.power_sweep_rows = operand_rows(&parents, full);
        }
        if ranks > 0 || std::env::var_os("WHOLE_GATE_CONE_ORIGINS").is_some() {
            cfg.tuning.origin_subset_limit = 8;
            cfg.tuning.origin_rank_layers = ranks;
            cfg.tuning.origin_plane_cuts = true;
            cfg.model_params
                .insert("bus_label_equality".into(), true.into());
        }
        if std::env::var_os("WHOLE_GATE_CONE_MASK").is_some() {
            // These regions cover every coordinate and height. Only the
            // native original-source proof replaces row-by-row power clauses.
            cfg.tuning.graph_region_radius = dim.0.max(dim.1);
            cfg.tuning.graph_source_tiles = 2;
            cfg.tuning.prefer_logical_order = Some(budget);
            cfg.model_params.insert("graph_scope".into(), true.into());
            cfg.model_params
                .insert("graph_mask_power".into(), true.into());
        }
        if let Some(layout) = &previous {
            if volume_pins {
                super::whole_cofactor::volume_inputs(&small, &mut cfg);
            } else if layout.inputs.iter().any(|(_, p, _)| p.1 != 0) {
                cfg.input_sites.clear();
            }
            // A measured inverter can receive its switch through dust or a
            // repeater. The direct-mount shortcut would exclude that circuit.
            if volume_pins {
                cfg.tuning.direct_input_inverters = false;
            }
            for (name, p) in &layout.outputs {
                if layout.cells.get(p) == Some(&CellKind::Solid)
                    && small.outputs.iter().any(|(s, _)| s == name)
                {
                    cfg.solid_observations.insert(name.clone());
                }
            }
            seed_from_cone(&mut cfg, layout.clone());
            cfg.tuning.checkpoint_phases = true;
            cfg.tuning.checkpoint_route_slack = Some(3);
            cfg.tuning.checkpoint_route_hops = hops;
            cfg.tuning.checkpoint_solid_taps = true;
            cfg.tuning.checkpoint_junctions = final_cfg.tuning.checkpoint_junctions;
            cfg.tuning.checkpoint_paired_junctions = final_cfg.tuning.checkpoint_paired_junctions;
            cfg.tuning.checkpoint_source_limits = final_cfg.tuning.checkpoint_source_limits;
            cfg.tuning.checkpoint_route_window = route_window;
            cfg.tuning.graph_core_slice = core_ms.map(Duration::from_millis);
            cfg.tuning.checkpoint_new_blocks =
                Some(new_blocks.unwrap_or(8 + 4 * gates + 5 * net.nets[n].gate_inputs.len()));
            cfg.tuning.checkpoint_geometry_only =
                std::env::var_os("WHOLE_GATE_CONE_GEOMETRY_EDITS").is_some();
            cfg.tuning.stage_edit_radius =
                Some(edit_radius.unwrap_or_else(|| (cfg.tuning.starting_cells.len() / 6).max(2)));
            cfg.tuning.prefer_logical_order = Some(budget / 2);
        }
        let direct_site = (net.nets[n].driver == NetDriver::Gate)
            .then(|| suggest_direct_mount(&mut cfg, functions[n] ^ full)).flatten();
        let suggested_mount = direct_site.is_some();
        if !suggested_mount && mount_ms > 0 {
            let invert = net.nets[n].driver == NetDriver::Gate;
            let target = if invert {
                functions[n] ^ full
            } else {
                functions[n]
            };
            cfg.tuning.device_phases = cone_mounts::suggest(&cfg, target, invert, mount_ms);
        }
        let mut donor_hints = 0;
        if cfg.tuning.device_phases.is_empty()
            && !suggested_mount
            && previous.is_some()
            && (epoch % 2 == 1 || std::env::var_os("WHOLE_GATE_CONE_DONOR_FIRST").is_some())
        {
            let parents = net.nets[n]
                .gate_inputs
                .iter()
                .map(|&p| functions[p])
                .collect::<Vec<_>>();
            let mounted = functions[n]
                ^ if net.nets[n].driver == NetDriver::Gate {
                    full
                } else {
                    0
                };
            for donor in &donors {
                let phases = cone_donor::suggest(&cfg, donor, mounted, &parents, 3);
                if !phases.is_empty() {
                    donor_hints = phases.len();
                    cfg.tuning.device_phases = phases;
                    cfg.tuning.prefer_device_path = true;
                    break;
                }
            }
        }
        let mut relay = serde_json::Value::Null;
        if cfg.tuning.device_phases.is_empty() && !cfg.tuning.starting_cells.is_empty() {
            let spec = relays
                .split(';')
                .filter_map(|r| r.split_once('='))
                .find(|(name, _)| *name == net.nets[n].name)
                .map(|(_, s)| s.to_owned());
            let target = functions[n]
                ^ if net.nets[n].driver == NetDriver::Gate {
                    full
                } else {
                    0
                };
            let automatic = if spec.is_none() {
                if let Ok(limits) = std::env::var("WHOLE_GATE_CONE_AUTO_RELAY") {
                    cone_operands::requests(&cfg, target, epoch, &limits)?
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let requests = spec
                .as_ref()
                .map(|s| s.split('+').collect::<Vec<_>>())
                .unwrap_or_else(|| automatic.iter().map(String::as_str).collect());
            if !requests.is_empty() {
                let mut branch = cfg.clone();
                // A beam may replace old passive devices when at least one
                // real representative of each measured NOR stays correct.
                // Its proposals are still only native SAT preferences.
                let watched = if std::env::var_os("WHOLE_GATE_CONE_RELAY_REPAIR").is_some() {
                    let mut required = cfg
                        .required_torch_functions
                        .iter()
                        .filter_map(|&f| {
                            cfg.tuning
                                .starting_wire_functions
                                .iter()
                                .find_map(|(&p, &wave)| {
                                    (wave == f
                                        && matches!(
                                            cfg.tuning.starting_cells.get(&p),
                                            Some(CellKind::Torch(_))
                                        ))
                                    .then_some((p, f, full))
                                })
                        })
                        .collect::<Vec<_>>();
                    // A partial route can preserve every driving torch and
                    // still short a previously completed public dust junction.
                    // Use its actual observed tap while ranking proposals.
                    if let Some(old) = &previous {
                        for (name, p) in &old.outputs {
                            let Some((_, id)) = net.outputs.iter().find(|(s, _)| s == name) else {
                                continue;
                            };
                            if !required.iter().any(|(q, _, _)| q == p) {
                                required.push((*p, functions[*id], full));
                            }
                        }
                    }
                    for &parent in &net.nets[n].gate_inputs {
                        let f = functions[parent];
                        if required.iter().any(|(_, existing, _)| *existing == f) {
                            continue;
                        }
                        let pos = if let NetDriver::Input(ref name) = net.nets[parent].driver {
                            cfg.tuning.starting_inputs.get(name).copied()
                        } else {
                            cfg.tuning
                                .starting_wire_functions
                                .iter()
                                .filter(|(_, value)| **value == f)
                                .min_by_key(|(p, _)| {
                                    cfg.tuning.starting_cells.get(p) == Some(&CellKind::Solid)
                                })
                                .map(|(&p, _)| p)
                        };
                        if let Some(p) = pos {
                            required.push((p, f, full));
                        }
                    }
                    required
                } else {
                    Vec::new()
                };
                let mut steps = Vec::new();
                for step in requests {
                    let before = branch.tuning.device_phases.len();
                    let relay = if watched.is_empty() {
                        super::whole_cofactor::relay_path::propose(&mut branch, step)?
                    } else {
                        super::whole_cofactor::relay_path::propose_preserving(
                            &mut branch,
                            step,
                            &watched,
                        )?
                    };
                    let has_contact =
                        !relay["contact"].is_null() || !relay["second_branch"]["contact"].is_null();
                    steps.push(relay);
                    if spec.is_none() && has_contact {
                        break;
                    }
                    for &(p, k, f) in &branch.tuning.device_phases[before..] {
                        // Only the next heuristic beam reads this temporary geometry.
                        // The actual native checkpoint and edit budget do not change.
                        branch.tuning.starting_cells.insert(p, k);
                        branch.tuning.starting_wire_functions.remove(&p);
                        if let Some(f) = f {
                            branch.tuning.starting_wire_functions.insert(p, f);
                        }
                    }
                }
                cfg.tuning.device_phases = branch.tuning.device_phases;
                cfg.tuning.prefer_device_path = branch.tuning.prefer_device_path;
                relay = serde_json::Value::Array(steps);
            }
        }
        let mut endpoint_centers = 0;
        let mut junction_sites = 0;
        if let (Some(site), Some(radius)) = (direct_site, end_room.filter(|_| epoch % 3 < 2)) {
            let around = serde_json::json!({"end":[site.0,site.1,site.2]});
            endpoint_centers = super::whole_cofactor::relay_path::scope_ends(
                &mut cfg, &around, radius + epoch % 3);
        }
        if let Some(best) = relay.as_array().and_then(|steps| {
            steps
                .iter()
                .filter(|r| !r["end"].is_null() || !r["contact"].is_null())
                .min_by_key(|r| {
                    (
                        r["contact"].is_null() && r["second_branch"]["contact"].is_null(),
                        r["end_distance"].as_u64().unwrap_or(u64::MAX),
                    )
                })
        }) {
            if let Some(radius) = end_room.filter(|_| epoch % 3 < 2) {
                endpoint_centers = super::whole_cofactor::relay_path::scope_ends(
                    &mut cfg,
                    best,
                    radius + epoch % 3,
                );
            }
            if let Some(radius) = contact_radius {
                junction_sites = super::whole_cofactor::relay_path::focus_contact(
                    &mut cfg,
                    &net.nets[n].name,
                    best,
                    radius,
                );
            }
        }
        cfg.tuning.retain_removable_signals =
            std::env::var_os("WHOLE_GATE_CONE_KEEP_WAVES").is_some();
        if let Some(halo) = room.filter(|_| previous.is_some() && endpoint_centers == 0) {
            let wanted = if net.nets[n].driver == NetDriver::Gate {
                functions[n] ^ full
            } else {
                functions[n]
            };
            let parents = net.nets[n]
                .gate_inputs
                .iter()
                .map(|&p| functions[p])
                .collect::<Vec<_>>();
            let deletion_only = std::env::var_os("WHOLE_GATE_CONE_DELETE_OUTSIDE").is_some();
            let width = halo + usize::from(epoch > 0);
            if deletion_only {
                cone_room::scope_with_deletions(&mut cfg, wanted, &parents, width, true);
            } else {
                scope_room(&mut cfg, wanted, &parents, width);
            }
            if overpass > 0 && epoch > 0 {
                cone_overpass::open(&mut cfg, &parents, overpass);
            }
            for (p, _, _) in &cfg.tuning.device_phases {
                cfg.fixed_cells.remove(p);
            }
        }
        if again == Some(n)
            || continuations
                .split(',')
                .any(|port| port == net.nets[n].name)
        {
            cfg.tuning
                .continuation_ports
                .insert(net.nets[n].name.clone());
        }
        if std::env::var_os("WHOLE_GATE_CONE_KEEP_OUTER").is_some() {
            cfg.tuning.checkpoint_keep_outer = true;
            cfg.tuning.checkpoint_optional_kinds = cfg.removable_cells.clone();
        }
        cfg.extra_signal_functions.extend(
            cfg.tuning.device_phases.iter().filter_map(|(_, _, wave)| *wave)
        );
        cfg.tuning.audit_public_pins = std::env::var_os("WHOLE_GATE_CONE_AUDIT").is_some();
        if let Some((extended, proven, entry)) = cone_advance::try_advance(
            net,
            &live,
            &functions,
            n,
            &cfg,
            &relay,
            dir,
            advance_ms,
            &mut attempted_advances,
        )? {
            previous = Some(extended);
            live = proven;
            misses.clear();
            epoch = 0;
            eprintln!("GATE_CONE {entry}");
            history.push(entry);
            std::fs::write(
                dir.join("gate-cones.json"),
                serde_json::to_vec_pretty(&history)?,
            )?;
            continue;
        }
        cfg.time_limit = Some(budget.min(deadline.saturating_duration_since(Instant::now())));
        let placer = ExactLocalPlacer::from_netlist(small);
        let (outcome, stats) = placer.place(&cfg)?;
        let mut entry = serde_json::json!({"source":net.nets[n].name,"reopening":again==Some(n),"requested_gates":gates,
            "dim":[dim.0,dim.1,dim.2],"vars":stats.variables,"clauses":stats.clauses,
            "loop_formulas":stats.loop_formulas,"input_path_cuts":stats.input_path_cuts,"feedback_cuts":stats.feedback_cuts,"solve_ms":stats.solve_time.as_millis() as u64,"candidates":stats.full_sat_candidates,"suggested_direct_mount":suggested_mount,"proposed_devices":cfg.tuning.device_phases.len(),"donor_phase_devices":donor_hints,"relay":relay,
            "fixed_cells":cfg.fixed_cells.len(),"removable_cells":cfg.removable_cells.len(),"endpoint_centers":endpoint_centers,"junction_sites":junction_sites,"fixed_nonempty_cells":cfg.fixed_cells.values().filter(|&&k|k!=CellKind::Air).count(),"given_signals":cfg.given_signals.len()});
        if cfg.tuning.audit_public_pins {
            let rows = stats.audited_case_mask.count_ones();
            entry["audited_compatible_rows"] = rows.into();
            entry["audited_layouts"] = stats.audited_layouts.into();
            if rows > audited.get(&n).copied().unwrap_or(0) {
                if let Some(rcell) = &stats.audited_case_rcell {
                    audited.insert(n, rows);
                    let path =
                        dir.join(format!("partial-{}-{}-rows.rcell", net.nets[n].name, rows));
                    std::fs::write(path, rcell)?;
                }
            }
        }
        match outcome {
            ExactOutcome::Placed(witness) => {
                let layout = ExactLayout::from_placement(dim, &witness);
                entry["status"] = "verified_native_cone".into();
                entry["blocks"] = layout.cells.len().into();
                let temporary = dir.join("verified-gate-cone.next");
                std::fs::write(
                    &temporary,
                    layout.to_rcell("verified_gate_cone").to_string(),
                )?;
                match replay(net, &temporary) {
                    Ok((measured, actual)) if proposed.is_subset(&actual) => {
                        entry["additional_measured_sources"] =
                            (actual.len() - proposed.len()).into();
                        std::fs::write(
                            &temporary,
                            measured.to_rcell("verified_gate_cone").to_string(),
                        )?;
                        std::fs::rename(temporary, dir.join("verified-gate-cone.rcell"))?;
                        previous = Some(measured);
                        live = actual;
                        misses.clear();
                        epoch = 0;
                    }
                    Ok((measured, actual)) => {
                        entry["status"] = "verified_target_missing_previous_sources".into();
                        entry["missing_sources"] = proposed
                            .difference(&actual)
                            .map(|&id| net.nets[id].name.clone())
                            .collect::<Vec<_>>()
                            .into();
                        let file = dir.join(format!(
                            "measured-{}-without-prefix.rcell",
                            net.nets[n].name
                        ));
                        std::fs::write(
                            file,
                            measured.to_rcell("measured_native_target").to_string(),
                        )?;
                        misses.insert(n);
                    }
                    Err(error) => {
                        entry["status"] = "failed_independent_source_replay".into();
                        entry["reason"] = error.to_string().into();
                        misses.insert(n);
                    }
                }
            }
            other => {
                entry["status"] = if matches!(other, ExactOutcome::Infeasible) {
                    "infeasible_in_stage"
                } else {
                    "unknown"
                }
                .into();
                misses.insert(n);
            }
        }
        if std::env::var_os("WHOLE_GATE_CONE_RECOVER_AUDIT").is_some()
            && entry["status"] != "verified_native_cone"
        {
            if let Some(rcell) = &stats.audited_case_rcell {
                let raw = dir.join("candidate-geometry.rcell");
                std::fs::write(&raw, rcell)?;
                if let Ok((measured, actual)) = replay_sources(net, &raw, true) {
                    // A partial model can discover a new real intermediate
                    // even when a different physical proof obligation failed.
                    // Such geometry is only a hint for the next native model.
                    if live.is_subset(&actual) && actual.len() > live.len() {
                        let path = dir.join("remeasured-candidate-cone.rcell");
                        std::fs::write(
                            &path,
                            measured.to_rcell("remeasured_candidate_cone").to_string(),
                        )?;
                        let (verified, confirmed) = replay(net, &path)?;
                        ensure!(
                            confirmed == actual,
                            "reloaded candidate signal probes changed"
                        );
                        entry["recovered_source_hints"] = actual
                            .difference(&live)
                            .map(|&id| net.nets[id].name.clone())
                            .collect::<Vec<_>>()
                            .into();
                        previous = Some(verified);
                        live = actual;
                        misses.clear();
                        epoch = 0;
                        recovered_hints += 1;
                    }
                }
            }
        }
        if trim_after > 0
            && (entry["status"] == "verified_native_cone"
                || !entry["recovered_source_hints"].is_null())
        {
            if let Some(old) = previous.as_ref() {
                let (reduced, summary) = cone_trim::compact(net, &live, old, dir, trim_after)?;
                entry["post_trim"] = summary;
                if let Some(measured) = reduced {
                    previous = Some(measured);
                }
            }
        }
        eprintln!("GATE_CONE {entry}");
        history.push(entry);
        std::fs::write(
            dir.join("gate-cones.json"),
            serde_json::to_vec_pretty(&history)?,
        )?;
    }
    let mut final_guidance = serde_json::Value::Null;
    let mut final_seed_ports = Vec::new();
    if let Some(layout) = previous {
        for (name, n) in &net.outputs {
            if layout.signals.iter().any(|(p, &f)| {
                f == functions[*n] && matches!(layout.cells.get(p),
                    Some(CellKind::Dust | CellKind::Torch(_) | CellKind::Repeater(_)))
            }) {
                final_seed_ports.push(name.clone());
            }
        }
        seed_from_cone(final_cfg, layout);
        final_cfg.tuning.checkpoint_phases = true;
        if std::env::var_os("WHOLE_GATE_CONE_FINAL_REPAIR").is_some() {
            // The complete objective and all seven public ports are installed.
            // This first branch takes only optional corridor/repair assumptions.
            let remaining = net.nets.len().saturating_sub(live.len());
            final_cfg
                .tuning
                .stage_edit_radius
                .get_or_insert((final_cfg.tuning.starting_cells.len() / 6).max(2));
            final_cfg
                .tuning
                .prefer_logical_order
                .get_or_insert(final_cfg.time_limit.unwrap_or(Duration::from_secs(60)) / 2);
            final_cfg.tuning.checkpoint_route_slack = Some(5);
            final_cfg.tuning.checkpoint_route_hops = hops;
            final_cfg.tuning.checkpoint_solid_taps = true;
            final_cfg.tuning.checkpoint_new_blocks = Some(new_blocks.unwrap_or(24) + 5 * remaining);
            final_cfg.tuning.graph_core_slice = core_ms.map(Duration::from_millis);
            final_cfg.tuning.checkpoint_geometry_only = true;
            if let Ok(limits) = std::env::var("WHOLE_GATE_CONE_FINAL_GUIDE") {
                final_guidance = cone_final::guide(net, &live, &functions, final_cfg, &limits)?;
            }
        }
    }
    Ok(
        serde_json::json!({"elapsed_ms":start.elapsed().as_millis() as u64,"verified_gates":live.len()-4,"recovered_candidate_hints":recovered_hints,"initial_trim":initial_trim,"final_seed_physical_outputs":final_seed_ports,"final_guidance":final_guidance,"steps":history}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_mount_keeps_prior_geometry_and_proposes_one_device() {
        let mut cfg = ExactPlacerConfig::new(DimSize(3, 3, 3));
        let support = Position(1, 1, 0);
        cfg.tuning.starting_cells.insert(support, CellKind::Solid);
        cfg.tuning.starting_wire_functions.insert(support, 0x3f);
        let before = cfg.tuning.starting_cells.clone();
        let site = suggest_direct_mount(&mut cfg, 0x3f).unwrap();
        assert_eq!(cfg.tuning.starting_cells, before);
        let [(p, CellKind::Torch(dir), Some(wave))] = cfg.tuning.device_phases.as_slice() else {
            panic!("a measured support should need just one tentative torch");
        };
        assert_eq!(*p, site);
        assert_eq!(site.walk(*dir), Some(support));
        assert_eq!(*wave, 0xffc0);
    }

    #[test]
    fn dense_checkpoint_still_contains_each_removable_support() {
        let dim = DimSize(5, 4, 2);
        let floor = (0..5)
            .flat_map(|x| (0..4).map(move |y| (Position(x, y, 0), CellKind::Solid)))
            .collect::<BTreeMap<_, _>>();
        let layout = ExactLayout {
            dim,
            cells: floor.clone(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            signals: floor.keys().map(|&p| (p, 0)).collect(),
            delays: Default::default(),
        };
        let mut cfg = ExactPlacerConfig::new(dim);
        seed_from_cone(&mut cfg, layout);
        assert_eq!(cfg.tuning.starting_cells, floor);
        assert_eq!(cfg.tuning.starting_wire_functions.len(), 20);
    }
}
