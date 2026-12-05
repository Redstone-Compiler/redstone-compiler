//! Suggest a branch carrying one measured signal towards a second operand.
//! No target gate or output connection is built. Native SAT chooses those,
//! all original devices and the truth bits of each cell.
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use eyre::{ContextCompat, ensure};
use redstone_compiler::transform::place_and_route::local_placer::exact::{
    CellKind, ExactPlacerConfig,
};
use redstone_compiler::world::World;
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::Position;
use redstone_compiler::world::simulator::Simulator;

use super::super::whole_gate_cones::cone_mounts::device;

/// Reduce an intermediate extension to optional old blocks, optional proposed
/// branch devices and a free neighborhood around its possible junctions.
pub(crate) fn scope_ends(
    cfg: &mut ExactPlacerConfig,
    report: &serde_json::Value,
    radius: usize,
) -> usize {
    let mut centers = Vec::new();
    for branch in [report, &report["second_branch"]] {
        for field in ["end", "contact"] {
            if let Some([x, y, z]) =
                serde_json::from_value::<Option<[usize; 3]>>(branch[field].clone())
                    .ok()
                    .flatten()
            {
                centers.push(Position(x, y, z));
            }
        }
    }
    if centers.is_empty() {
        return 0;
    }
    let reopened: BTreeSet<[usize; 3]> = if std::env::var_os("WHOLE_WARM_PATH_REOPEN").is_some() {
        serde_json::from_value(report["changed_existing_signal_sites"].clone()).unwrap_or_default()
    } else {
        BTreeSet::new()
    };
    let proposed: BTreeMap<_, _> = cfg
        .tuning
        .device_phases
        .iter()
        .map(|&(p, k, _)| (p, k))
        .collect();
    for x in 0..cfg.dim.0 {
        for y in 0..cfg.dim.1 {
            for z in 0..cfg.dim.2 {
                let p = Position(x, y, z);
                if reopened.contains(&[x, y, z]) {
                    // Its kind survived the proposed branch, but preserving its
                    // old waveform would contradict the measured result.
                    cfg.removable_cells.remove(&p);
                    continue;
                }
                if centers
                    .iter()
                    .any(|q| x.abs_diff(q.0) + y.abs_diff(q.1) + z.abs_diff(q.2) <= radius)
                {
                    continue;
                }
                let old = cfg.tuning.starting_cells.get(&p).copied();
                let hint = proposed.get(&p).copied();
                if matches!(old, Some(CellKind::Switch(_)))
                    || (old.is_some() && hint.is_some() && hint != old)
                {
                    continue;
                }
                if let Some(k) = old.or(hint) {
                    cfg.removable_cells.insert(p, k);
                } else {
                    cfg.fixed_cells.insert(p, CellKind::Air);
                }
            }
        }
    }
    centers.len()
}

/// Focus the intermediate native observation on several sites around an
/// electrically accessible junction. No block kind is prescribed there.
pub(crate) fn focus_contact(
    cfg: &mut ExactPlacerConfig,
    name: &str,
    report: &serde_json::Value,
    radius: usize,
) -> usize {
    let contacts: Vec<_> = [report, &report["second_branch"]]
        .into_iter()
        .filter_map(|v| serde_json::from_value::<[usize; 3]>(v["contact"].clone()).ok())
        .collect();
    if contacts.is_empty() {
        return 0;
    }
    let mut sites = Vec::new();
    for x in 0..cfg.dim.0 {
        for y in 0..cfg.dim.1 {
            for z in 0..cfg.dim.2 {
                let p = Position(x, y, z);
                if contacts
                    .iter()
                    .any(|q| x.abs_diff(q[0]) + y.abs_diff(q[1]) + z.abs_diff(q[2]) <= radius)
                    && cfg
                        .output_sites
                        .get(name)
                        .is_none_or(|old| old.contains(&p))
                {
                    sites.push(p);
                }
            }
        }
    }
    let count = sites.len();
    if count > 1 {
        cfg.output_sites.insert(name.to_owned(), sites);
    }
    count
}

#[derive(Clone)]
struct Branch {
    end: Position,
    wave: u64,
    devices: Vec<(Position, CellKind)>,
}

pub(crate) fn propose(
    cfg: &mut ExactPlacerConfig,
    request: &str,
) -> eyre::Result<serde_json::Value> {
    propose_preserving(cfg, request, &[])
}

pub(crate) fn propose_preserving(
    cfg: &mut ExactPlacerConfig,
    request: &str,
    public: &[(Position, u64, u64)],
) -> eyre::Result<serde_json::Value> {
    let start = cfg.tuning.device_phases.len();
    let was_preferred = cfg.tuning.prefer_device_path;
    let mut report = propose_branches(cfg, request, public)?;
    if std::env::var_os("WHOLE_WARM_PATH_WAVES").is_some() && cfg.tuning.device_phases.len() > start
    {
        let sources = [
            report["source"].as_u64().unwrap(),
            report["target"].as_u64().unwrap(),
        ];
        let mut measurement = measure_proposed_devices(cfg, start, sources, public);
        let first_len = report["device_hints"].as_u64().unwrap_or_default() as usize;
        if measurement.is_none()
            && first_len > 0
            && start + first_len < cfg.tuning.device_phases.len()
        {
            cfg.tuning.device_phases.truncate(start + first_len);
            measurement = measure_proposed_devices(cfg, start, sources, public);
            report["discarded_unstable_second_branch"] = true.into();
            report["second_branch"]["end"] = serde_json::Value::Null;
            report["second_branch"]["contact"] = serde_json::Value::Null;
        }
        if let Some((count, changed)) = measurement {
            report["measured_signal_devices"] = count.into();
            report["changed_existing_signal_sites"] = serde_json::json!(changed);
        } else {
            cfg.tuning.device_phases.truncate(start);
            cfg.tuning.prefer_device_path = was_preferred;
            report["discarded_unstable_path"] = true.into();
            // An unverified contact cannot narrow any later observation domain.
            report["contact"] = serde_json::Value::Null;
            report["end"] = serde_json::Value::Null;
            if let Some(second) = report.get_mut("second_branch") {
                second["contact"] = serde_json::Value::Null;
                second["end"] = serde_json::Value::Null;
            }
        }
    }
    Ok(report)
}

/// Replay both partial branches together. A dust, diode or torch can carry a
/// different waveform after the second branch is added. Powered substrate has
/// additional strong/weak state and is intentionally excluded from phase bits.
fn measure_proposed_devices(
    cfg: &mut ExactPlacerConfig,
    start: usize,
    sources: [u64; 2],
    public: &[(Position, u64, u64)],
) -> Option<(usize, Vec<[usize; 3]>)> {
    let t = &cfg.tuning;
    let pins: Vec<_> = (0..4)
        .map(|i| t.starting_inputs.get(&format!("digit_{i}")).copied())
        .collect::<Option<_>>()?;
    let mut kinds = t.starting_cells.clone();
    for &(p, k, _) in &t.device_phases {
        kinds.insert(p, k);
    }
    let world = World {
        size: cfg.dim,
        blocks: kinds.iter().map(|(&p, &k)| (p, device(p, k))).collect(),
    };
    let initial = Simulator::from_settled_with_limits_and_trace(&world, 512, 50_000, 0).ok()?;
    let readable = |k: CellKind| {
        matches!(
            k,
            CellKind::Dust | CellKind::Torch(_) | CellKind::Repeater(_)
        )
    };
    let mut taps = t.starting_wire_functions.clone();
    for (bit, &p) in pins.iter().enumerate() {
        taps.insert(
            p,
            (0..16)
                .filter(|row| row & (1 << bit) != 0)
                .fold(0, |f, r| f | 1 << r),
        );
    }
    let original_sites = sources.map(|wave| {
        taps.iter()
            .filter_map(|(&p, &f)| {
                (f == wave
                    && t.starting_cells
                        .get(&p)
                        .is_some_and(|&k| readable(k) || matches!(k, CellKind::Switch(_))))
                .then_some(p)
            })
            .collect::<Vec<_>>()
    });
    let mut measured = BTreeMap::<Position, u64>::new();
    let old_signals: Vec<_> = t
        .starting_wire_functions
        .iter()
        .filter_map(|(&p, &wave)| {
            t.starting_cells
                .get(&p)
                .is_some_and(|&k| readable(k) && kinds.get(&p) == Some(&k))
                .then_some((p, wave))
        })
        .collect();
    measured.extend(old_signals.iter().map(|&(p, _)| (p, 0)));

    for p in original_sites.iter().flatten().copied().chain(
        t.device_phases[start..]
            .iter()
            .filter_map(|&(p, k, _)| readable(k).then_some(p)),
    ) {
        measured.insert(p, 0);
    }
    for row in 0..16 {
        let mut sim = initial.clone();
        let inputs = pins
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, row & (1 << i) != 0))
            .collect();
        sim.drive_inputs_with_limits(inputs, 512, 50_000).ok()?;
        let powered = |p: Position| sim.world()[p].kind.is_powered();
        if public
            .iter()
            .any(|&(p, f, care)| care & (1 << row) != 0 && powered(p) != (f & (1 << row) != 0))
        {
            return None;
        }
        for (&p, f) in &mut measured {
            *f |= u64::from(powered(p)) << row;
        }
    }
    // An endpoint cannot appear to have reached distance zero by replacing
    // the only original readable tap that still carried the other operand.
    if original_sites.iter().zip(sources).any(|(sites, wave)| {
        !sites.is_empty()
            && !sites.iter().any(|p| {
                kinds
                    .get(p)
                    .is_some_and(|&k| readable(k) || matches!(k, CellKind::Switch(_)))
                    && measured[p] == wave
            })
    }) {
        return None;
    }
    if t.device_phases[start..]
        .iter()
        .any(|&(p, k, w)| readable(k) && w.is_some_and(|f| measured[&p] != f))
    {
        return None;
    }
    let changed = old_signals
        .iter()
        .filter_map(|&(p, old)| (measured[&p] != old).then_some([p.0, p.1, p.2]))
        .collect();
    let mut count = 0;
    for (p, k, bits) in &mut cfg.tuning.device_phases[start..] {
        if readable(*k) {
            *bits = Some(measured[p]);
            count += 1;
        }
    }
    Some((count, changed))
}

fn propose_branches(
    cfg: &mut ExactPlacerConfig,
    request: &str,
    public: &[(Position, u64, u64)],
) -> eyre::Result<serde_json::Value> {
    let first_hint = cfg.tuning.device_phases.len();
    let mut report = operand(cfg, request, public, None)?;
    if std::env::var_os("WHOLE_WARM_PATH_BOTH").is_none() {
        return Ok(report);
    }
    let hints = cfg.tuning.device_phases[first_hint..].to_vec();
    let (first, tail) = request.split_once(',').unwrap();
    let (second, limits) = tail.split_once(',').unwrap();
    let reverse = format!("{second},{first},{limits}");
    let Some((end, _, Some(wave))) = hints.last().copied() else {
        // A boxed-in source may admit no outgoing tap at all. The other
        // operand can still approach it without a shared first branch.
        let source = report["source"].as_u64().unwrap();
        if report["start_distance"].is_u64()
            || cfg
                .tuning
                .starting_wire_functions
                .values()
                .any(|&f| f == source)
        {
            report["second_branch"] = operand(cfg, &reverse, public, None)?;
        }
        return Ok(report);
    };
    let mut staged = cfg.clone();
    for &(p, kind, wave) in &hints {
        staged.tuning.starting_cells.insert(p, kind);
        staged.tuning.starting_wire_functions.remove(&p);
        if let Some(f) = wave {
            staged.tuning.starting_wire_functions.insert(p, f);
        }
    }
    let mut preserve = public.to_vec();
    // Preserve both branches electrically. Ordinary SAT still decides the
    // junction, remaining devices and the seven public observations.
    if preserve.is_empty() {
        preserve.extend(
            cfg.tuning
                .starting_wire_functions
                .iter()
                .filter_map(|(&p, &f)| {
                    matches!(cfg.tuning.starting_cells.get(&p), Some(CellKind::Torch(_)))
                        .then_some((p, f, 0xffff))
                }),
        );
    }
    preserve.push((end, wave, 0xffff));
    let before = staged.tuning.device_phases.len();
    report["second_branch"] = operand(&mut staged, &reverse, &preserve, Some(end))?;
    let added = &staged.tuning.device_phases[before..];
    if added
        .iter()
        .all(|(p, _, _)| !hints.iter().any(|(q, _, _)| q == p))
    {
        cfg.tuning.device_phases.extend_from_slice(added);
    } else {
        report["second_branch"]["conflicting_devices"] = true.into();
        report["second_branch"]["end"] = serde_json::Value::Null;
        report["second_branch"]["contact"] = serde_json::Value::Null;
    }
    Ok(report)
}

fn operand(
    cfg: &mut ExactPlacerConfig,
    request: &str,
    public: &[(Position, u64, u64)],
    toward: Option<Position>,
) -> eyre::Result<serde_json::Value> {
    let args: Vec<_> = request.split(',').collect();
    ensure!(
        args.len() == 4,
        "expected source-hex,target-hex,hops,budget-ms"
    );
    let parse = |s: &str| u16::from_str_radix(s.trim_start_matches("0x"), 16).map(u64::from);
    let source = parse(args[0])?;
    let target = parse(args[1])?;
    ensure!(
        source != target && source != 0 && target != 0,
        "expected distinct live operands"
    );
    let hops: usize = args[2].parse()?;
    let begin = Instant::now();
    let deadline = begin + Duration::from_millis(args[3].parse()?);
    let t = &cfg.tuning;
    let pins: Vec<_> = (0..4)
        .map(|i| {
            t.starting_inputs
                .get(&format!("digit_{i}"))
                .copied()
                .context("missing decoder switch")
        })
        .collect::<eyre::Result<_>>()?;
    let mut taps = t.starting_wire_functions.clone();
    for (bit, &pos) in pins.iter().enumerate() {
        taps.insert(
            pos,
            (0..16)
                .filter(|r| r & (1 << bit) != 0)
                .fold(0, |f, r| f | 1 << r),
        );
    }
    let targets: Vec<_> = taps
        .iter()
        .filter(|(p, f)| **f == target && toward.is_none_or(|q| **p == q))
        .map(|(&p, _)| p)
        .collect();
    let distance = |p: Position| {
        targets
            .iter()
            .map(|q| p.0.abs_diff(q.0) + p.1.abs_diff(q.1) + p.2.abs_diff(q.2))
            .min()
            .unwrap_or(usize::MAX)
    };
    let obstruction_cost: usize = std::env::var("WHOLE_WARM_PATH_OBSTRUCTION")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut open_distance = BTreeMap::new();
    if obstruction_cost > 0 {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let mut queue = BinaryHeap::new();
        for &p in &targets {
            open_distance.insert(p, 0usize);
            queue.push(Reverse((0usize, p)));
        }
        while let Some(Reverse((cost, p))) = queue.pop() {
            if open_distance.get(&p) != Some(&cost) {
                continue;
            }
            for q in p.forwards().into_iter().filter(|q| cfg.dim.bound_on(*q)) {
                let occupied = t
                    .starting_cells
                    .get(&q)
                    .is_some_and(|&k| k != CellKind::Air);
                let next = cost.saturating_add(1).saturating_add(if occupied {
                    obstruction_cost
                } else {
                    0
                });
                if open_distance.get(&q).is_none_or(|&old| next < old) {
                    open_distance.insert(q, next);
                    queue.push(Reverse((next, q)));
                }
            }
        }
    }
    let rank_distance = |p| {
        open_distance
            .get(&p)
            .copied()
            .unwrap_or_else(|| distance(p))
    };
    let mut beam: Vec<_> = taps
        .iter()
        .filter(|(_, f)| **f == source || **f == (source ^ 0xffff))
        .map(|(&end, &wave)| Branch {
            end,
            wave,
            devices: Vec::new(),
        })
        .collect();
    ensure!(
        !targets.is_empty() && !beam.is_empty(),
        "operands must be measured on the predecessor"
    );
    let start_distance = beam
        .iter()
        .filter(|b| b.wave == source && t.starting_cells.get(&b.end) != Some(&CellKind::Solid))
        .map(|b| distance(b.end))
        .min();
    let world = World {
        size: cfg.dim,
        blocks: t
            .starting_cells
            .iter()
            .map(|(&p, &k)| (p, device(p, k)))
            .collect(),
    };
    let watched: Vec<_> = if public.is_empty() {
        taps.iter()
            .filter(|(p, _)| matches!(t.starting_cells.get(p), Some(CellKind::Torch(_))))
            .map(|(&p, &f)| (p, f, 0xffff))
            .collect()
    } else {
        public.to_vec()
    };
    let supports: BTreeSet<_> = t
        .starting_cells
        .iter()
        .filter_map(|(&pos, kind)| match kind {
            CellKind::Torch(dir) | CellKind::Switch(dir) => pos.walk(*dir),
            CellKind::Dust | CellKind::Repeater(_) => pos.down(),
            _ => None,
        })
        .collect();
    let seek_contact = std::env::var_os("WHOLE_WARM_PATH_CONTACT").is_some()
        && source | target != source
        && source | target != target;
    let preserves = |b: &Branch| -> Option<(bool, bool)> {
        let mut w = world.clone();
        if !public.is_empty() {
            w.blocks
                .retain(|(p, _)| !b.devices.iter().any(|(q, _)| q == p));
        }
        w.blocks
            .extend(b.devices.iter().map(|&(p, k)| (p, device(p, k))));
        let Ok(initial) = Simulator::from_settled_with_limits_and_trace(&w, 512, 50_000, 0) else {
            return None;
        };
        let mut own = true;
        let mut junction = seek_contact;
        for row in [0, 15, 5, 10, 3, 12, 6, 9, 1, 2, 4, 8, 7, 11, 13, 14] {
            let mut sim = initial.clone();
            let switches = pins
                .iter()
                .enumerate()
                .map(|(i, &p)| (p, row & (1 << i) != 0))
                .collect();
            if sim.drive_inputs_with_limits(switches, 512, 50_000).is_err() {
                return None;
            }
            let value = |p: Position| sim.world()[p].kind.is_powered();
            own &= value(b.end) == (b.wave & (1 << row) != 0);
            junction &= value(b.end) == ((source | target) & (1 << row) != 0);
            if (!own && !junction)
                || watched.iter().any(|&(p, f, care)| {
                    care & (1 << row) != 0 && value(p) != (f & (1 << row) != 0)
                })
            {
                return None;
            }
        }
        Some((own, junction))
    };
    let mut best: Option<Branch> = None;
    let mut contact = None;
    let mut found = BTreeSet::new();
    let distinguish_ingress = std::env::var_os("WHOLE_WARM_PATH_INGRESS").is_some();
    let beam_width: usize = std::env::var("WHOLE_WARM_PATH_BEAM")
        .unwrap_or_else(|_| "24".into())
        .parse()?;
    ensure!(beam_width > 0, "operand beam cannot be empty");
    let mut trials = 0;
    'depth: for _ in 0..hops {
        let mut successors = Vec::new();
        for b in &beam {
            let occupied: BTreeMap<_, _> = b.devices.iter().copied().collect();
            let get = |p: Position, additions: &BTreeMap<_, _>| {
                additions
                    .get(&p)
                    .or_else(|| t.starting_cells.get(&p))
                    .copied()
            };
            let mut options = Vec::new();
            if get(b.end, &occupied) == Some(CellKind::Solid) {
                for attach in Direction::iter_direction_without_top() {
                    if let Some(torch) = b.end.walk(attach.inverse()) {
                        options.push((torch, CellKind::Torch(attach)));
                    }
                }
            }
            for pos in b.end.forwards() {
                options.push((pos, CellKind::Solid));
            }
            for dir in [
                Direction::East,
                Direction::West,
                Direction::North,
                Direction::South,
            ] {
                let Some(side) = b.end.walk(dir) else {
                    continue;
                };
                options.push((side, CellKind::Repeater(dir.inverse())));
                for pos in [Some(side), side.down(), Some(side.up())]
                    .into_iter()
                    .flatten()
                {
                    options.push((pos, CellKind::Dust));
                }
            }
            for (pos, k) in options {
                if !cfg.dim.bound_on(pos) || occupied.contains_key(&pos) {
                    continue;
                }
                if let Some(old) = t.starting_cells.get(&pos) {
                    if public.is_empty()
                        || *old == k
                        || pos == b.end
                        || supports.contains(&pos)
                        || matches!(old, CellKind::Switch(_) | CellKind::Torch(_))
                        || b.devices
                            .iter()
                            .any(|(p, _)| t.starting_cells.contains_key(p))
                    {
                        continue;
                    }
                }
                let mut pedestal = None;
                if matches!(k, CellKind::Repeater(_) | CellKind::Dust) {
                    let Some(below) = pos.down() else { continue };
                    match get(below, &occupied) {
                        Some(CellKind::Solid) => {}
                        None => pedestal = Some(below),
                        Some(_) => continue,
                    }
                }
                let next_wave = if matches!(k, CellKind::Torch(_)) {
                    b.wave ^ 0xffff
                } else {
                    b.wave
                };
                // Equal endpoints reached from different faces can leave
                // different neighboring dust powered when we extend them.
                let state = (pos, k, next_wave, distinguish_ingress.then_some(b.end));
                if found.contains(&state) {
                    continue;
                }
                if Instant::now() >= deadline {
                    break 'depth;
                }
                let mut next = b.clone();
                next.end = pos;
                next.wave = next_wave;
                if let Some(below) = pedestal {
                    next.devices.push((below, CellKind::Solid));
                }
                next.devices.push((pos, k));
                trials += 1;
                match preserves(&next) {
                    Some((_, true)) => {
                        // Omit the closing device. Native SAT chooses the contact
                        // and, for a NOR observation, the inverting torch.
                        contact = Some(pos);
                        if !b.devices.is_empty() && b.wave == source {
                            best = Some(b.clone());
                        }
                        break 'depth;
                    }
                    Some((true, false)) => {}
                    _ => continue,
                }
                found.insert(state);
                if next_wave == source
                    && best.as_ref().is_none_or(|v| {
                        (distance(pos), next.devices.len()) < (distance(v.end), v.devices.len())
                    })
                {
                    best = Some(next.clone());
                }
                successors.push(next);
            }
        }
        successors.sort_by_key(|v| {
            (
                rank_distance(v.end).saturating_add(usize::from(v.wave != source)),
                v.devices.len(),
            )
        });
        successors.truncate(beam_width);
        beam = successors;
        if beam.is_empty() || !seek_contact && best.as_ref().is_some_and(|v| distance(v.end) <= 1) {
            break;
        }
    }
    let mut report = serde_json::json!({"source":source,"target":target,"start_distance":start_distance,"physical_trials":trials,"device_hints":0,"time_ms":begin.elapsed().as_millis()});
    report["best_trial_distance"] = serde_json::json!(best.as_ref().map(|b| distance(b.end)));
    report["contact"] = serde_json::json!(contact.map(|p| [p.0, p.1, p.2]));
    if let Some(b) = best
        .filter(|b| contact.is_some() || start_distance.is_none_or(|old| distance(b.end) <= old))
    {
        cfg.tuning.prefer_device_path =
            std::env::var("WHOLE_WARM_PATH_GUARD").map_or(true, |v| v != "0");
        for (p, k) in &b.devices {
            cfg.tuning
                .device_phases
                .push((*p, *k, (*p == b.end).then_some(source)));
        }
        report["device_hints"] = b.devices.len().into();
        report["end_distance"] = distance(b.end).into();
        report["end"] = serde_json::json!([b.end.0, b.end.1, b.end.2]);
    }
    tracing::info!(details=%report,"guided an incomplete native operand branch");
    Ok(report)
}

#[cfg(test)]
mod measured_waves_tests {
    use redstone_compiler::world::position::DimSize;

    use super::*;

    #[test]
    fn replays_shared_branch_devices_without_assigning_solid_phases() {
        let mut cfg = ExactPlacerConfig::new(DimSize(4, 8, 2));
        for (bit, y) in [0, 3, 5, 7].into_iter().enumerate() {
            let p = Position(0, y, 1);
            cfg.tuning.starting_inputs.insert(format!("digit_{bit}"), p);
            cfg.tuning
                .starting_cells
                .insert(p, CellKind::Switch(Direction::Bottom));
            cfg.tuning
                .starting_cells
                .insert(Position(0, y, 0), CellKind::Solid);
        }
        let old_tap = Position(3, 0, 1);
        cfg.tuning
            .starting_cells
            .insert(Position(3, 0, 0), CellKind::Solid);
        cfg.tuning.starting_cells.insert(old_tap, CellKind::Dust);
        cfg.tuning.starting_wire_functions.insert(old_tap, 0);
        for x in 1..=2 {
            cfg.tuning
                .device_phases
                .push((Position(x, 0, 0), CellKind::Solid, None));
            cfg.tuning
                .device_phases
                .push((Position(x, 0, 1), CellKind::Dust, None));
        }
        assert_eq!(
            measure_proposed_devices(&mut cfg, 0, [0xaaaa, 0xcccc], &[]),
            Some((2, vec![[3, 0, 1]]))
        );
        assert_eq!(cfg.tuning.device_phases[0].2, None);
        assert_eq!(cfg.tuning.device_phases[1].2, Some(0xaaaa));
        assert_eq!(cfg.tuning.device_phases[3].2, Some(0xaaaa));
        cfg.tuning.device_phases[1].2 = Some(0xcccc);
        assert_eq!(
            measure_proposed_devices(&mut cfg, 0, [0xaaaa, 0xcccc], &[]),
            None
        );
    }
}
