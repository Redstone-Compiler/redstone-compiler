//! Incrementally load original electrical clauses violated by an abstract
//! SAT assignment. No geometry, pins or source values are supplied.
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::{
    acyclic, Encoding, ExactPlacerConfig, SatSolver, SolveResult, StopSignal, WorkerShared,
};

pub(super) fn add_checkpoint_root_clauses(
    solver: &mut SatSolver,
    encoding: &Encoding,
    netlist: &super::NorNetlist,
    config: &ExactPlacerConfig,
) {
    use super::CellKind;
    // These clauses live only in this solver. Unit propagation can now
    // simplify the original monolithic electrical CNF before decisions.
    for (&pos, &kind) in &config.tuning.checkpoint_optional_kinds {
        let c = encoding.geometry.index(pos);
        if kind == CellKind::Air {
            solver.add_clause(&[encoding.air[c]]);
        } else if let Some(lit) = encoding.kind_lit(c, kind) {
            if config.tuning.checkpoint_keep_outer
                && config.tuning.starting_cells.get(&pos) == Some(&kind)
            {
                solver.add_clause(&[lit]);
            } else {
                solver.add_clause(&[encoding.air[c], lit]);
            }
        }
    }
    if config.tuning.checkpoint_keep_outer {
        for (name, pos) in &config.tuning.starting_inputs {
            if !encoding.geometry.dim.bound_on(*pos) {
                continue;
            }
            let net = netlist.input_net(name);
            if let Some(site) = encoding.switches.iter().find(|site| {
                site.cell == encoding.geometry.index(*pos)
                    && Some(site.net) == net
                    && config.tuning.starting_cells.get(pos) == Some(&CellKind::Switch(site.attach))
            }) {
                solver.add_clause(&[site.lit]);
            }
        }
        let values = netlist.net_values();
        for (name, net) in &netlist.outputs {
            let mask = config.output_care.get(name).copied().unwrap_or(u64::MAX);
            let function = values[*net]
                .iter()
                .enumerate()
                .fold(0u64, |v, (row, on)| v | (u64::from(*on) << row));
            let sites = encoding
                .output_sites
                .iter()
                .filter_map(|s| {
                    let pos = encoding.geometry.position(s.cell);
                    let kind = config.tuning.starting_cells.get(&pos)?;
                    let usable = matches!(
                        kind,
                        CellKind::Dust | CellKind::Repeater(_) | CellKind::Torch(_)
                    ) || (*kind == CellKind::Solid
                        && config.solid_observations.contains(name));
                    (s.name == *name
                        && usable
                        && config
                            .tuning
                            .starting_wire_functions
                            .get(&pos)
                            .is_some_and(|old| (old ^ function) & mask == 0))
                    .then_some(s.lit)
                })
                .collect::<Vec<_>>();
            if !sites.is_empty() {
                solver.add_clause(&sites);
            }
        }
    }
}

fn warm(
    solver: &mut SatSolver,
    enc: &Encoding,
    rounds: usize,
    shared: &WorkerShared,
    worker: usize,
) {
    let mut group_of = vec![usize::MAX; enc.cnf.num_vars() as usize + 1];
    let mut groups = Vec::<Vec<&[i32]>>::new();
    for &guard in enc
        .relaxations
        .iter()
        .chain(enc.coverage_relaxations.iter().map(|(_, lit)| lit))
    {
        group_of[guard as usize] = groups.len();
        groups.push(Vec::new());
    }
    for clause in enc.cnf.literals().split_inclusive(|l| *l == 0) {
        // Positive unit guard clauses stay in the base formula. A guarded
        // requirement contains the negative guard. Definitions stay eager.
        let owner = clause
            .iter()
            .filter(|l| **l < 0)
            .map(|l| group_of[(-*l) as usize])
            .find(|g| *g != usize::MAX);
        if let Some(group) = owner {
            groups[group].push(clause);
        } else {
            solver.add_stream(clause);
        }
    }
    groups.retain(|g| !g.is_empty());
    let start = Instant::now();
    let deadline = shared
        .deadline
        .map(|end| start + end.saturating_duration_since(start) / 2);
    let signal = StopSignal {
        stop: shared.stop,
        deadline,
        restart: None,
    };
    for round in 0..rounds {
        if signal.finished() || solver.solve(&[], &signal) != SolveResult::Sat {
            break;
        }
        let values = (0..=enc.cnf.num_vars())
            .map(|v| v != 0 && solver.value(v))
            .collect::<Vec<_>>();
        let old = groups.len();
        groups.retain(|clauses| {
            let violated = clauses.iter().any(|clause| {
                clause[..clause.len() - 1]
                    .iter()
                    .all(|&lit| values[lit.unsigned_abs() as usize] != (lit > 0))
            });
            if violated {
                for clause in clauses {
                    solver.add_stream(clause);
                }
            }
            !violated
        });
        tracing::info!(
            worker,
            round,
            added = old - groups.len(),
            remaining = groups.len(),
            "physical constraint generation"
        );
        if old == groups.len() || groups.is_empty() {
            break;
        }
    }
    // The normal native solve, loop checks and simulator always see the
    // original full problem, including groups never touched during warm-up.
    for group in groups {
        for clause in group {
            solver.add_stream(clause);
        }
    }
}

/// All outputs and all passive electrical relations are active immediately.
/// A temporary abstract torch may stand for an unresolved function. Inspect
/// its actual physical base and add every orientation/site implication for
/// the violated function. The final solve always has all inversion equations.
fn refine_inverters(
    enc: &Encoding,
    solver: &mut SatSolver,
    shared: &WorkerShared,
    worker: usize,
    index: &acyclic::LazyIndex,
    aux: &mut acyclic::AuxVars,
    optimize: bool,
) -> Option<usize> {
    let stream = enc.cnf.literals();
    let base = enc.inversion_groups[0].start;
    solver.add_stream(&stream[..base]);
    let now = Instant::now();
    let signal = StopSignal {
        stop: shared.stop,
        deadline: shared
            .deadline
            .map(|d| now + d.saturating_duration_since(now) * 2 / 3),
        restart: None,
    };
    let mut enabled = vec![false; enc.classes.len()];
    for _ in 0..(enc.classes.len() * 4) {
        if solver.solve(&[], &signal) != SolveResult::Sat {
            break;
        }
        let mut violated = vec![0usize; enc.classes.len()];
        for (cell, torches) in enc.torch.iter().enumerate() {
            for (&torch, dir) in torches.iter().zip(super::encode::TORCH_ATTACH) {
                if torch == -1 || !solver.value(torch) {
                    continue;
                }
                let base = enc
                    .geometry
                    .step(cell, dir)
                    .expect("valid torch attachment");
                let k = enc.class_lits[cell]
                    .iter()
                    .position(|&lit| solver.value(lit))
                    .expect("live torch");
                if enc.classes[k]
                    .complement
                    .is_none_or(|j| !solver.value(enc.class_lits[base][j]))
                {
                    violated[k] += 1;
                }
            }
        }
        if let Some(k) = (0..violated.len())
            .filter(|&k| violated[k] > 0)
            .max_by_key(|&k| violated[k])
        {
            assert!(!enabled[k], "active inversion equation violated");
            solver.add_stream(&stream[enc.inversion_groups[k].clone()]);
            enabled[k] = true;
            tracing::info!(worker, function=%enc.classes[k].name, violations=violated[k], active=enabled.iter().filter(|x| **x).count(),"resolved a physical torch function");
        } else if !optimize {
            // The deferred section contains only original-variable implications,
            // so check the live full assignment before returning it as a candidate.
            let complete = stream[base..]
                .split_inclusive(|l| *l == 0)
                .all(|cl| cl[..cl.len() - 1].iter().any(|&lit| solver.value(lit)));
            assert!(complete, "unloaded inverter equation was not witnessed");
            let mut cuts = acyclic::LazyStats::default();
            if acyclic::refine(enc, index, solver, aux, &mut cuts) == 0 {
                tracing::info!(
                    worker,
                    "all inverter functions and physical paths witnessed"
                );
                return Some(base);
            }
            shared.record_full_candidate();
            let mut total = shared.lazy.lock().unwrap();
            total.loop_formulas += cuts.loop_formulas;
            total.feedback_cuts += cuts.feedback_cuts;
            total.input_path_cuts += cuts.input_path_cuts;
        } else {
            break;
        }
    }
    for (k, group) in enc.inversion_groups.iter().enumerate() {
        if !enabled[k] {
            solver.add_stream(&stream[group.clone()]);
        }
    }
    None
}

/// Grow a box without choosing any pin, gate or route. The selector is an
/// assumption for preliminary source goals only. Removing it frees every
/// cell on the next solve, including the previously explored interior.
fn volume_selector(
    enc: &Encoding,
    solver: &mut SatSolver,
    aux: &mut acyclic::AuxVars,
    selectors: &mut BTreeMap<[usize; 3], i32>,
    volume: usize,
) -> Option<i32> {
    let d = enc.geometry.dim;
    let extent = [d.0, d.1, d.2];
    let mut size = [1usize; 3];
    while size.iter().product::<usize>() < volume {
        let axis = (0..3)
            .filter(|&i| size[i] < extent[i])
            .max_by_key(|&i| extent[i] * 1024 / size[i])?;
        size[axis] += 1;
    }
    if size == extent {
        return None;
    }
    Some(*selectors.entry(size).or_insert_with(|| {
        let selector = aux.fresh();
        for (c, &air) in enc.air.iter().enumerate() {
            let pos = enc.geometry.position(c);
            // The native mirror lex-leader prefers empty low-index XY
            // positions. A small box on the opposite side would require its
            // first torch to have a mirrored torch outside that box.
            if pos.0 < extent[0] - size[0] || pos.1 < extent[1] - size[1] || pos.2 >= size[2] {
                solver.add_clause(&[-selector, air]);
            }
        }
        selector
    }))
}

/// A reversible local branch around the last world produced by this solver.
/// When using source neighborhoods, ordinary dust, solid and repeater sites
/// are entirely free; each old source can also move within its ball.
fn neighborhoods(
    enc: &Encoding,
    net: &super::NorNetlist,
    d: &super::verify::Decoded,
    radius: usize,
) -> Vec<Vec<i32>> {
    if radius == 0 {
        return d
            .kinds
            .iter()
            .zip(&d.kind_lits)
            .filter_map(|(k, &l)| (*k != super::CellKind::Air).then_some(vec![l]))
            .collect();
    }
    let close = |a: crate::world::position::Position, b: crate::world::position::Position| {
        a.0.abs_diff(b.0) + a.1.abs_diff(b.1) + a.2.abs_diff(b.2) <= radius
    };
    let mut regions = Vec::new();
    for (name, p) in &d.inputs {
        let id = net.input_net(name).expect("decoded input net");
        regions.push(
            enc.switches
                .iter()
                .filter(|s| s.net == id && close(*p, enc.geometry.position(s.cell)))
                .map(|s| s.lit)
                .collect(),
        );
    }
    for (c, (kind, function)) in d.kinds.iter().zip(&d.functions).enumerate() {
        if !matches!(kind, super::CellKind::Torch(_)) {
            continue;
        }
        let k = enc
            .classes
            .iter()
            .position(|k| Some(k.function) == *function)
            .expect("live torch signal");
        let p = enc.geometry.position(c);
        regions.push(
            enc.torch_source_sites[k]
                .iter()
                .enumerate()
                .filter(|(i, l)| **l != -1 && close(p, enc.geometry.position(*i)))
                .map(|(_, &l)| l)
                .collect(),
        );
    }
    regions
}

/// One soft match per saved voxel. A named switch is a single choice of
/// position, input and attachment, even when every input could use that site.
fn checkpoint_neighborhood(
    enc: &Encoding,
    netlist: &super::NorNetlist,
    tuning: &super::ExactTuning,
    include_air: bool,
) -> Vec<Vec<i32>> {
    use super::CellKind;
    let mut inputs = tuning
        .starting_inputs
        .iter()
        .filter_map(|(name, &pos)| netlist.input_net(name).map(|net| (pos, net)))
        .collect::<BTreeMap<_, _>>();
    let mut regions = Vec::new();
    if !tuning.starting_cells.is_empty() {
        for (cell, &air) in enc.air.iter().enumerate() {
            let pos = enc.geometry.position(cell);
            match tuning.starting_cells.get(&pos) {
                None if include_air && !tuning.device_phases.iter().any(|(p,_,_)| *p==pos) => regions.push(vec![air]),
                None => {}
                Some(CellKind::Switch(attach)) => {
                    let net = inputs.remove(&pos);
                    regions.push(
                        enc.switches
                            .iter()
                            .filter(|s| {
                                s.cell == cell
                                    && s.attach == *attach
                                    && net.is_none_or(|n| n == s.net)
                            })
                            .map(|s| s.lit)
                            .collect(),
                    );
                }
                Some(&kind) => {
                    if let Some(lit) = enc.kind_lit(cell, kind) {
                        regions.push(vec![lit]);
                    }
                }
            }
        }
    }
    // Pin-only preferences leave the attachment free.
    for (pos, net) in inputs {
        regions.push(
            enc.switches
                .iter()
                .filter(|s| s.net == net && enc.geometry.position(s.cell) == pos)
                .map(|s| s.lit)
                .collect(),
        );
    }
    regions
}

/// Sign preferences for a false-first worker. The allocator substitutes
/// literal signs before it loads the CNF, preserving every full assignment.
pub(super) fn checkpoint_phases(
    enc: &Encoding,
    net: &super::NorNetlist,
    tuning: &super::ExactTuning,
) -> Vec<i32> {
    // The checkpoint helper keeps switch identity and orientation together.
    let mut hints = checkpoint_neighborhood(enc, net, tuning, true)
        .into_iter()
        .filter(|choices| choices.len() == 1)
        .flatten()
        .collect::<Vec<_>>();
    let prefer_wave = |hints: &mut Vec<i32>, bits: &[i32], signal: u64| {
        for (r, &lit) in bits.iter().enumerate() {
            hints.push(if signal & (1 << r) != 0 { lit } else { -lit });
        }
    };
    for &(pos,kind,signal) in &tuning.device_phases {
        if !enc.geometry.dim.bound_on(pos){continue;}
        let c=enc.geometry.index(pos);
        hints.extend(enc.kind_lit(c,kind));
        if let Some(signal)=signal {
            prefer_wave(&mut hints,&enc.values[c],signal);
            if let Some(k)=enc.classes.iter().position(|cls|cls.function==signal){hints.push(enc.class_lits[c][k]);}
        }
    }
    for (&pos, &signal) in &tuning.starting_wire_functions {
        if !enc.geometry.dim.bound_on(pos) {
            continue;
        }
        let c = enc.geometry.index(pos);
        prefer_wave(&mut hints, &enc.values[c], signal);
        if let Some(k) = enc.classes.iter().position(|k| k.function == signal) {
            hints.push(enc.class_lits[c][k]);
        }
    }
    // Supply a realizable starting observation where possible. Future goals
    // may change the waveform, its site, and every physical kind.
    if enc.port_waveforms.is_empty() && !enc.output_care.is_empty() {
        for (i,(name,target)) in enc.observed.iter().enumerate() {
            let care = enc.output_care.get(name).copied().unwrap_or(u64::MAX);
            let solid = enc.audit_pin_domains.get(i).is_some_and(|(solid,_)| *solid);
            let choice = enc.output_sites.iter().filter(|s| &s.name==name).filter_map(|s|{
                let p = enc.geometry.position(s.cell);
                let kind = tuning.starting_cells.get(&p)?;
                if solid != (*kind == super::CellKind::Solid) {return None;}
                let f = *tuning.starting_wire_functions.get(&p)?;
                let errors = f ^ target;
                (errors & care == 0).then_some((errors.count_ones(),s.cell,s.lit))
            }).min();
            if let Some((_,_,lit)) = choice {hints.push(lit);}
        }
    }
    for port in &enc.port_waveforms {
        let mask = tuning.starting_port_rows;
        let next = tuning.next_port_row.map_or(0, |row| 1 << row);
        let nearest = port
            .sites
            .iter()
            .filter_map(|&(cell, pick)| {
                if tuning.checkpoint_solid_taps
                    && tuning.starting_cells.get(&enc.geometry.position(cell)) == Some(&super::CellKind::Solid)
                { return None; }
                let signal = *tuning
                    .starting_wire_functions
                    .get(&enc.geometry.position(cell))?;
                let errors = port.target ^ signal;
                (errors & mask == 0).then_some((
                    (errors & next).count_ones(),
                    errors.count_ones(),
                    cell,
                    pick,
                    signal,
                ))
            })
            .min();
        if let Some((_, _, _, pick, signal)) = nearest {
            hints.push(pick);
            prefer_wave(&mut hints, &port.values, signal);
        }
    }
    hints.retain(|&lit| lit > 1);
    hints.sort_unstable();
    hints.dedup();
    hints
}

/// The staged candidate must physically reproduce the old public rows and
/// the requested new bits. Every final observation remains in the CNF.
fn repair_public_bit(
    enc: &Encoding,
    net: &super::NorNetlist,
    config: &ExactPlacerConfig,
    solver: &mut SatSolver,
    index: &acyclic::LazyIndex,
    aux: &mut acyclic::AuxVars,
    cuts: &mut acyclic::LazyStats,
    shared: &WorkerShared,
    worker: usize,
    partial: &[i32],
    near: Option<i32>,
    stage: i32,
    deadline: Instant,
    old: u64,
    row: usize,
    wanted: &[u64],
) -> Option<(super::verify::Decoded, u64)> {
    let now = Instant::now();
    let split = now + deadline.saturating_duration_since(now) / 2;
    let schedules = near
        .into_iter()
        .map(|lit| (Some(lit), split))
        .chain(std::iter::once((None, deadline)));
    for (guard, end) in schedules {
        let mut trial = partial.to_vec();
        trial.extend(guard);
        let signal = StopSignal {
            stop: shared.stop,
            deadline: Some(end),
            restart: None,
        };
        while solver.solve(&trial, &signal) == SolveResult::Sat {
            let mut d = super::verify::decode(enc, solver, net);
            d.outputs = super::port_functions::projected_outputs(enc, solver, old);
            let world = super::verify::build_world(config.dim, &d.kinds);
            let mut measurements = super::port_functions::choose_simulated_sites(
                enc,
                solver,
                net,
                &mut d,
                &world,
                &config.tuning,
                wanted,
            );
            let safe = enc.projected_ports.iter().zip(&enc.port_waveforms).zip(wanted).all(
                |(((name, _), wave), &rows)| d.outputs.iter().find(|(n,_)| n==name)
                    .is_some_and(|(_,pos)| measurements.accepts(enc.geometry.index(*pos), wave.target, rows))
            );
            if safe {
                let matched = super::port_functions::record_rows(net, &d, &world, config, shared, worker, old);
                tracing::info!(
                    worker,
                    row,
                    ports = wanted.iter().filter(|m| *m & (1 << row) != 0).count(),
                    near = guard.is_some(),
                    "simulated newly retained segment obligations"
                );
                return Some((d, matched));
            }
            if let Some(certified) = super::port_functions::record_measured_extension(
                enc, solver, net, &d, &world, config, shared, worker, old, row, &mut measurements,
            ) {
                return Some(certified);
            }
            let active = wanted.iter().fold(old | (1 << row), |mask, &rows| mask | rows);
            if acyclic::refine_cases(enc, index, solver, aux, cuts, active) != 0 {
                continue;
            }
            let mut block = vec![-stage];
            block.extend(d.kind_lits.iter().map(|l| -l));
            block.extend(
                enc.switches
                    .iter()
                    .filter(|s| solver.value(s.lit))
                    .map(|s| -s.lit),
            );
            for wave in &enc.port_waveforms {
                block.extend(
                    wave.sites
                        .iter()
                        .filter(|(_, l)| solver.value(*l))
                        .map(|(_, l)| -*l),
                );
            }
            // The previous obligations sharing this stage need not include
            // this extra bit, so scope the exclusion to the current trial.
            block.extend(partial.iter().map(|&l| -l));
            solver.add_clause(&block);
        }
    }
    None
}

/// If a truth-row solve already satisfies every omitted final clause, keep
/// that full assignment live for the ordinary loop and simulator checks.
/// Return the offset the worker must load before its next solve.
pub(super) fn prepare(
    solver: &mut SatSolver,
    encoding: &Encoding,
    netlist: &super::NorNetlist,
    config: &ExactPlacerConfig,
    worker: usize,
    shared: &WorkerShared,
    index: &acyclic::LazyIndex,
    aux: &mut acyclic::AuxVars,
) -> Option<usize> {
    if !encoding.inversion_groups.is_empty() {
        return refine_inverters(
            encoding,
            solver,
            shared,
            worker,
            index,
            aux,
            config.optimize,
        );
    }
    if config.tuning.physical_cut_rounds > 0 {
        warm(
            solver,
            encoding,
            config.tuning.physical_cut_rounds,
            shared,
            worker,
        );
    } else if let (Some(slice), Some(offset)) = (
        config.tuning.logical_stage_budget,
        encoding.mandatory_suffix,
    ) {
        let clauses = encoding.cnf.literals();
        solver.add_stream(&clauses[..offset]);
        let mut goals = Vec::new();
        let mut accepted_sources = Vec::new();
        let graph_area = (config.tuning.graph_region_radius > 0
            && !config.tuning.stage_input_cases
            && (!config.tuning.stage_output_cones || !encoding.graph_stage_paths.is_empty()))
            .then(|| {
                super::graph_regions::StageAreas::new(
                    encoding,
                    netlist,
                    config.tuning.graph_region_radius,
                    config.seed,
                    config.tuning.direct_input_inverters,
                )
            });
        let values = netlist.net_values();
        let start = Instant::now();
        let warm_deadline = shared.deadline.map(|end| {
            let remaining = end.saturating_duration_since(start);
            if config.tuning.project_port_rows {
                start + remaining / 8 * 7
            } else {
                start + remaining / 2
            }
        });
        let input_blocks = 2 * encoding
            .classes
            .iter()
            .filter(|k| k.input.is_some())
            .count();
        let spacing = config.tuning.stage_block_allowance;
        let block_counts = if spacing > 0 {
            let cap =
                input_blocks.saturating_add(spacing.saturating_mul(encoding.source_choices.len()));
            rsdsl::formula::totalizer(
                &mut acyclic::IncrementalCnf { solver, aux },
                &encoding.block_lits,
                cap.min(encoding.block_lits.len()),
            )
        } else {
            Vec::new()
        };
        let restrict_passive = config.tuning.stage_passive_closure
            && config.tuning.isolate_logical_stages
            && !config.tuning.stage_input_cases;
        let mut disabled_classes = BTreeMap::new();
        let recipes = if !encoding.projected_torches.is_empty() {
            super::port_functions::source_recipes(netlist, encoding)
        } else {
            Vec::new()
        };
        let mut size_selectors = BTreeMap::new();
        let local_branch = config.tuning.stage_local_branch && config.tuning.stage_reachability;
        let mut prior_kinds = checkpoint_neighborhood(encoding, netlist, &config.tuning, !config.tuning.stage_free_new_blocks);
        let mut case_mask = config.tuning.starting_port_rows;
        let mut port_bits = std::collections::BTreeSet::new();
        let mut sharing = super::port_functions::PortSharing::default();
        if let Some(row) = config.tuning.next_port_row {
            if let Some(bits) = encoding.port_row_bits.get(row) {
                for ((name, _), &bit) in encoding.projected_ports.iter().zip(bits) {
                    if config.tuning.next_row_matching_ports.contains(name) {
                        port_bits.insert(bit);
                    }
                }
            }
        }
        let mut queue = encoding.logical_stages.iter().collect::<VecDeque<_>>();
        let mut failed_at = BTreeMap::new();
        'stages: while let Some(stage @ (name, goal, case)) = queue.pop_front() {
            if failed_at.get(goal) == Some(&(goals.len(), port_bits.len())) {
                continue;
            }
            let now = Instant::now();
            if shared.stop.load(Ordering::Relaxed) || warm_deadline.is_some_and(|end| now >= end) {
                break;
            }
            goals.push(*goal);
            // A public output joins several already simulated branches. Give
            // that joint reroute time before considering unrelated gates.
            let slice = if !config.tuning.stage_output_cones
                && config.tuning.stage_reachability
                && encoding
                    .stage_ports
                    .get(goal)
                    .is_some_and(|ports| !ports.is_empty())
                && !accepted_sources.is_empty()
            {
                slice.saturating_mul(4)
            } else {
                slice
            };
            let end = now + slice;
            let stage_end = warm_deadline.map_or(end, |global| global.min(end));
            let mut signal = StopSignal {
                stop: shared.stop,
                deadline: Some(stage_end),
                restart: None,
            };
            let mut trial = goals.clone();
            let graph_sources = graph_area.as_ref().map_or_else(Vec::new, |area| {
                area.restrict(encoding, netlist, &accepted_sources, name, &mut trial)
            });
            trial.extend(port_bits.iter().copied());
            let helpers = goals
                .iter()
                .flat_map(|g| encoding.cone_sources.get(g).into_iter().flatten().copied())
                .chain(graph_sources)
                .collect::<std::collections::BTreeSet<_>>();
            let scale = helpers.len().max(goals.len());
            for g in &goals {
                trial.extend(encoding.stage_ports.get(g).into_iter().flatten().copied());
            }
            let volume_step = config.tuning.stage_volume_per_source;
            if volume_step > 0 {
                let volume = (input_blocks * 2).saturating_add(volume_step.saturating_mul(scale));
                trial.extend(volume_selector(
                    encoding,
                    solver,
                    aux,
                    &mut size_selectors,
                    volume,
                ));
            }
            // Temporary occupancy budget only. The model still chooses every
            // coordinate; no budget literal is asserted in the final solve.
            let cap = input_blocks.saturating_add(spacing.saturating_mul(scale));
            trial.extend(block_counts.get(cap).map(|lit| -*lit));
            trial.extend(encoding.prefer_logical_order);
            if config.tuning.isolate_logical_stages {
                trial.extend(
                    encoding
                        .source_choices
                        .iter()
                        .filter(|lit| !goals.contains(lit) && !helpers.contains(lit))
                        .map(|lit| -lit),
                );
            }
            if restrict_passive {
                // At a passive site each powered truth row originates at an
                // enabled switch/torch whose whole function is a subset of
                // the site's function. Eliminate the class at every position
                // with a single assumption when those sources cannot cover it.
                let sources = encoding
                    .classes
                    .iter()
                    .zip(&encoding.source_choices)
                    .filter(|(c, lit)| {
                        c.input.is_some() || goals.contains(lit) || helpers.contains(lit)
                    })
                    .map(|(c, _)| c.function)
                    .collect::<Vec<_>>();
                for (k, target) in encoding.classes.iter().enumerate() {
                    let f = target.function;
                    if sources
                        .iter()
                        .copied()
                        .filter(|s| s & !f == 0)
                        .fold(0, |a, b| a | b)
                        != f
                    {
                        let forbid = *disabled_classes.entry(k).or_insert_with(|| {
                            let selector = aux.fresh();
                            for labels in &encoding.class_lits {
                                solver.add_clause(&[-selector, -labels[k]]);
                            }
                            selector
                        });
                        trial.push(forbid);
                    }
                }
            }
            let mut mask = case_mask | case.map_or(0, |c| 1u64 << c);
            let focused = !encoding.port_milestones.is_empty();
            let mut per_port = vec![mask; encoding.projected_ports.len()];
            if focused {
                per_port.fill(config.tuning.starting_port_rows);
                for (_, lit, row) in &encoding.logical_stages {
                    if goals.contains(lit) {
                        per_port[encoding.port_milestones[lit]] |= 1 << row.unwrap();
                    }
                }
                mask = per_port.iter().fold(u64::MAX, |a, b| a & b);
            }
            let mut retained_masks = vec![case_mask; encoding.projected_ports.len()];
            if config.tuning.share_partial_outputs || config.tuning.repair_port_bits {
                for (r, bits) in encoding.port_row_bits.iter().enumerate() {
                    for (p, lit) in bits.iter().enumerate() {
                        if port_bits.contains(lit) {
                            retained_masks[p] |= 1 << r;
                            per_port[p] |= 1 << r;
                        }
                    }
                }
            }
            if case.is_some() && !encoding.projected_electrical_gates.is_empty() {
                let active = per_port.iter().fold(mask, |mask, &rows| mask | rows);
                trial.extend(encoding.projected_electrical_gates.iter().enumerate()
                    .filter(|(r, _)| active & (1 << r) == 0)
                    .map(|(_, &electrical)| -electrical));
            }
            let main_aliases = if config.tuning.share_partial_outputs {
                sharing.stage(encoding, solver, aux, &per_port)
            } else {
                Vec::new()
            };
            trial.extend(&main_aliases);
            let simulation_gate = config.tuning.stage_reachability.then(|| aux.fresh());
            trial.extend(simulation_gate);
            let mut cuts = acyclic::LazyStats::default();
            let mut recipe = super::port_functions::preferred_sources(
                encoding,
                &recipes,
                &per_port,
                config.tuning.distinct_port_functions,
            )
            .map(|sources| {
                let select = aux.fresh();
                let mut allowed = Vec::new();
                for (k, &torch) in encoding.projected_torches.iter().enumerate() {
                    let want = sources & (1 << k) != 0;
                    solver.add_clause(&[-select, if want { torch } else { -torch }]);
                    if want || encoding.classes[k].input.is_some() {
                        allowed.push(encoding.classes[k].function);
                    }
                }
                for (k, f) in encoding.classes.iter().enumerate() {
                    let target = f.function;
                    if allowed
                        .iter()
                        .filter(|s| *s & !target == 0)
                        .fold(0, |a, b| a | b)
                        != target
                    {
                        let forbid = *disabled_classes.entry(k).or_insert_with(|| {
                            let guard = aux.fresh();
                            for labels in &encoding.class_lits {
                                solver.add_clause(&[-guard, -labels[k]]);
                            }
                            guard
                        });
                        solver.add_clause(&[-select, forbid]);
                    }
                }
                select
            });
            trial.extend(recipe);
            if recipe.is_some() {
                signal.deadline = Some((now + slice * 2 / 3).min(stage_end));
            }
            if let Some(joins) = encoding.staged_joins.get(goal) {
                // Route a NOR's two-way merge and then its complete support.
                // The native solver can move every prior gate and wire.
                // These assumptions are absent when the actual torch is asked for.
                let mut before = trial
                    .iter()
                    .copied()
                    .filter(|l| {
                        l != goal
                            && !encoding
                                .stage_ports
                                .get(goal)
                                .is_some_and(|p| p.contains(l))
                    })
                    .collect::<Vec<_>>();
                let cutoff = (now + slice / 2).min(stage_end);
                for (i, &join) in joins.iter().enumerate() {
                    let start = Instant::now();
                    if start >= cutoff {
                        break;
                    }
                    before.push(join);
                    let deadline =
                        start + cutoff.saturating_duration_since(start) / (joins.len() - i) as u32;
                    let signal = StopSignal {
                        stop: shared.stop,
                        deadline: Some(deadline),
                        restart: None,
                    };
                    loop {
                        if solver.solve(&before, &signal) != SolveResult::Sat {
                            before.pop();
                            break;
                        }
                        if acyclic::refine(encoding, index, solver, aux, &mut cuts) != 0 {
                            continue;
                        }
                        let decoded = super::verify::decode(encoding, solver, netlist);
                        let world = super::verify::build_world(config.dim, &decoded.kinds);
                        if super::verify::verify(netlist, &decoded, &world, &config.tuning).is_ok()
                        {
                            prior_kinds = neighborhoods(
                                encoding,
                                netlist,
                                &decoded,
                                config.tuning.source_neighborhood,
                            );
                            tracing::info!(worker,%name,step=i+1,"routed a movable passive NOR operand union");
                        }
                        break;
                    }
                }
            }
            let mut near = None;
            if local_branch && !prior_kinds.is_empty() {
                // Limit edits to the current neighborhood for the first trial.
                // Both occupied blocks and free voxels remain unconstrained
                // when the guard is dropped on UNSAT or timeout.
                let changes = prior_kinds
                    .iter()
                    .map(|region: &Vec<i32>| {
                        if region.len() == 1 {
                            return -region[0];
                        }
                        let stay = aux.fresh();
                        let mut one = vec![-stay];
                        one.extend(region);
                        solver.add_clause(&one);
                        -stay
                    })
                    .collect::<Vec<_>>();
                let default_radius = if config.tuning.source_neighborhood > 0 {
                    1 + worker
                } else {
                    2 + worker * 2
                };
                let radius = config
                    .tuning
                    .stage_edit_radius
                    .unwrap_or(default_radius)
                    .min(changes.len());
                let count = rsdsl::formula::totalizer(
                    &mut acyclic::IncrementalCnf { solver, aux },
                    &changes,
                    radius,
                );
                near = count.get(radius).map(|&l| -l);
                trial.extend(near);
                if config.tuning.next_port_row == *case
                    && !port_bits.is_empty()
                    && goals.len() == 1
                    && !config.tuning.starting_cells.is_empty()
                {
                    // Prime phase saving with the six (or however many) bits
                    // already seen on the new row. Every block can move.
                    let mut previous = trial
                        .iter()
                        .copied()
                        .filter(|l| l != goal)
                        .collect::<Vec<_>>();
                    previous.push(-goal);
                    let warm = StopSignal {
                        stop: shared.stop,
                        deadline: Some((now + slice / 5).min(stage_end)),
                        restart: None,
                    };
                    let result = solver.solve(&previous, &warm);
                    tracing::info!(
                        worker,
                        ?case,
                        ?result,
                        retained_bits = port_bits.len(),
                        "replayed partial public signal obligations"
                    );
                }
                let near_start = Instant::now();
                signal.deadline = Some(
                    near_start
                        + stage_end.saturating_duration_since(near_start)
                            / if recipe.is_some() { 3 } else { 2 },
                );
            }
            if let Some(row) = *case {
                if !focused && case_mask != 0 && !encoding.port_row_bits.is_empty() {
                    let repair_bits =
                        config.tuning.repair_port_bits && !encoding.port_waveforms.is_empty();
                    let bit_budget = if repair_bits {
                        slice * 2 / 3
                    } else {
                        slice / 3
                    };
                    let cutoff = (now + bit_budget).min(stage_end);
                    let mut partial = trial
                        .iter()
                        .copied()
                        .filter(|l| {
                            l != goal
                                && Some(*l) != recipe
                                && Some(*l) != near
                                && !main_aliases.contains(l)
                        })
                        .collect::<Vec<_>>();
                    partial.push(-goal);
                    let mut bits = encoding.port_row_bits[row].clone();
                    let start_at = worker % bits.len();
                    bits.rotate_left(start_at);
                    bits.retain(|bit| !port_bits.contains(bit));
                    for (i, &bit) in bits.iter().enumerate() {
                        if port_bits.contains(&bit) {
                            continue;
                        }
                        let start = Instant::now();
                        if start >= cutoff {
                            break;
                        }
                        partial.push(bit);
                        let deadline = start
                            + cutoff.saturating_duration_since(start) / (bits.len() - i) as u32;
                        if repair_bits {
                            let mut wanted = retained_masks.clone();
                            let this = encoding.port_row_bits[row]
                                .iter()
                                .position(|&l| l == bit)
                                .unwrap();
                            for (p, &l) in encoding.port_row_bits[row].iter().enumerate() {
                                if l == bit || port_bits.contains(&l) {
                                    wanted[p] |= 1 << row;
                                }
                            }
                            let mut similar = Vec::new();
                            let mut bit_trial = partial.clone();
                            if config.tuning.share_partial_outputs {
                                let mask = wanted[this];
                                for (p, &l) in encoding.port_row_bits[row].iter().enumerate() {
                                    if p != this
                                        && !port_bits.contains(&l)
                                        && wanted[p] | (1 << row) == mask
                                        && super::port_functions::PortSharing::equivalent(
                                            encoding, this, p, mask,
                                        )
                                    {
                                        wanted[p] = mask;
                                        similar.push(l);
                                    }
                                }
                                bit_trial.extend(&similar);
                                bit_trial.extend(sharing.stage(encoding, solver, aux, &wanted));
                            }
                            if let Some((physical, matched)) = repair_public_bit(
                                encoding,
                                netlist,
                                config,
                                solver,
                                index,
                                aux,
                                &mut cuts,
                                shared,
                                worker,
                                &bit_trial,
                                near,
                                simulation_gate.expect("projected simulation gate"),
                                deadline,
                                case_mask,
                                row,
                                &wanted,
                            ) {
                                if matched & (1 << row) != 0 {
                                    // Physical ports can pass the complete row even though
                                    // this trial only required one more symbolic bit.
                                    case_mask |= matched;
                                    for (_, lit, r) in &encoding.logical_stages {
                                        if r.is_some_and(|r| case_mask & (1 << r) != 0)
                                            && !goals.contains(lit) { goals.push(*lit); }
                                    }
                                    queue.retain(|(_, _, r)| !r.is_some_and(|r| case_mask & (1 << r) != 0));
                                    port_bits.clear();
                                    if local_branch {
                                        prior_kinds = neighborhoods(encoding, netlist, &physical, 0);
                                    }
                                    tracing::info!(worker, row, cases=case_mask.count_ones(),
                                        "promoted complete simulated rows from a partial-bit trial");
                                    continue 'stages;
                                }
                                port_bits.insert(bit);
                                port_bits.extend(similar.iter().copied());
                                partial.extend(similar);
                            } else {
                                partial.pop();
                            }
                            continue;
                        }
                        let signal = StopSignal {
                            stop: shared.stop,
                            deadline: Some(deadline),
                            restart: None,
                        };
                        loop {
                            if solver.solve(&partial, &signal) != SolveResult::Sat {
                                partial.pop();
                                break;
                            }
                            let active = if config.tuning.project_electrical_rows {
                                retained_masks.iter().fold(case_mask | (1 << row), |mask, &rows| mask | rows)
                            } else {
                                u64::MAX
                            };
                            if acyclic::refine_cases(encoding, index, solver, aux, &mut cuts, active) != 0 {
                                continue;
                            }
                            port_bits.insert(bit);
                            let mut decoded = super::verify::decode(encoding, solver, netlist);
                            decoded.outputs = super::port_functions::projected_outputs(
                                encoding, solver, case_mask,
                            );
                            let world = super::verify::build_world(config.dim, &decoded.kinds);
                            super::port_functions::record_rows(
                                netlist, &decoded, &world, config, shared, worker, 0,
                            );
                            break;
                        }
                    }
                    trial.extend(port_bits.iter().copied().filter(|l| !goals.contains(l)));
                }
            }
            let result = loop {
                let result = solver.solve(&trial, &signal);
                if result != SolveResult::Sat {
                    if let Some(lit) = near.take() {
                        trial.retain(|&l| l != lit);
                        signal.deadline = Some(if recipe.is_some() {
                            (now + slice * 2 / 3).min(stage_end)
                        } else {
                            stage_end
                        });
                        if !signal.finished() {
                            continue;
                        }
                    }
                    if let Some(lit) = recipe.take() {
                        trial.retain(|&l| l != lit);
                        signal.deadline = Some(stage_end);
                        if !signal.finished() {
                            continue;
                        }
                    }
                    if result == SolveResult::Unsat && !signal.finished() {
                        let before = trial.len();
                        // A too-small volume or a forbidden helper is not
                        // evidence against the requested logical source.
                        trial.retain(|l| {
                            goals.contains(l)
                                || port_bits.contains(l)
                                || Some(*l) == simulation_gate
                                || !solver.failed(*l)
                        });
                        if trial.len() < before {
                            continue;
                        }
                    }
                }
                if result != SolveResult::Sat || !config.tuning.stage_reachability {
                    break result;
                }
                // Source stages already enforce every truth row; require their
                // power and feedback proofs before adding a new logical gate.
                let active_cases = if case.is_some() && config.tuning.project_electrical_rows {
                    per_port.iter().fold(mask, |mask, &rows| mask | rows)
                } else if case.is_some() && !config.tuning.project_port_rows {
                    mask
                } else {
                    u64::MAX
                };
                let ports_first = config.tuning.simulate_ports_first
                    && config.tuning.project_port_rows
                    && case.is_some();
                if !ports_first
                    && acyclic::refine_cases(encoding, index, solver, aux, &mut cuts, active_cases)
                        != 0
                {
                    continue;
                }
                if let Some(gate) = simulation_gate {
                    let mut decoded = super::verify::decode(encoding, solver, netlist);
                    if config.tuning.project_port_rows {
                        decoded.outputs =
                            super::port_functions::projected_outputs(encoding, solver, mask);
                    }
                    let physical_outputs = decoded
                        .outputs
                        .iter()
                        .map(|(n, _)| n.clone())
                        .collect::<Vec<_>>();
                    if case.is_some() {
                        // The full seven public observations are mandatory in
                        // the truth-row schedule. Simulate this same world on
                        // all selected rows and all ordered pairs of them.
                        let world = super::verify::build_world(config.dim, &decoded.kinds);
                        if ports_first {
                            super::port_functions::choose_simulated_sites(
                                encoding,
                                solver,
                                netlist,
                                &mut decoded,
                                &world,
                                &config.tuning,
                                &per_port,
                            );
                        }
                        let mut probe = decoded.clone();
                        if ports_first {
                            // During a milestone, an unrelated mislabeled wire can
                            // coexist with seven physically correct output pins.
                            // The final solve still checks all original block labels.
                            probe.functions.fill(None);
                        }
                        let valid = if focused {
                            per_port.iter().enumerate().all(|(o, &rows)| {
                                if rows == 0 {
                                    return true;
                                }
                                let mut port = probe.clone();
                                port.outputs
                                    .retain(|(n, _)| n == &encoding.projected_ports[o].0);
                                super::verify::verify_combinational_rows(
                                    netlist,
                                    &port,
                                    &world,
                                    &config.tuning,
                                    rows,
                                )
                                .is_ok()
                            })
                        } else {
                            super::verify::verify_combinational_rows(
                                netlist,
                                &probe,
                                &world,
                                &config.tuning,
                                mask,
                            )
                            .is_ok()
                        };
                        if !valid {
                            if ports_first
                                && acyclic::refine_cases(
                                    encoding,
                                    index,
                                    solver,
                                    aux,
                                    &mut cuts,
                                    active_cases,
                                ) != 0
                            {
                                continue;
                            }
                            let mut block = vec![-gate];
                            for waveform in &encoding.port_waveforms {
                                block.extend(
                                    waveform
                                        .sites
                                        .iter()
                                        .filter(|(_, site)| solver.value(*site))
                                        .map(|(_, site)| -*site),
                                );
                            }
                            // Distinct-output matching may choose different
                            // signal classes in exactly this physical layout.
                            if config.tuning.distinct_port_functions {
                                for (_, options) in &encoding.projected_ports {
                                    block.extend(options.iter().map(|o| {
                                        if solver.value(o.eligible) {
                                            -o.eligible
                                        } else {
                                            o.eligible
                                        }
                                    }));
                                }
                            }
                            block.extend(decoded.kind_lits.iter().map(|l| -l));
                            block.extend(
                                encoding
                                    .switches
                                    .iter()
                                    .filter(|s| solver.value(s.lit))
                                    .map(|s| -s.lit),
                            );
                            for labels in &encoding.class_lits {
                                block.extend(
                                    labels.iter().filter(|&&l| solver.value(l)).map(|l| -l),
                                );
                            }
                            solver.add_clause(&block);
                            continue;
                        }
                        if local_branch {
                            prior_kinds = neighborhoods(
                                encoding,
                                netlist,
                                &decoded,
                                config.tuning.source_neighborhood,
                            );
                        }
                        let matched = super::port_functions::record_rows(
                            netlist, &decoded, &world, config, shared, worker, mask,
                        );
                        // First activate a currently matching extra row. The
                        // saved solver state can change every block and pin.
                        let agreements = decoded
                            .outputs
                            .iter()
                            .filter_map(|(name, pos)| {
                                let value = decoded.functions[encoding.geometry.index(*pos)]?;
                                let want = decoded.observed.iter().find(|(n, _)| n == name)?.1;
                                Some(!(want ^ value))
                            })
                            .collect::<Vec<_>>();
                        if let Some(next) = queue
                            .iter()
                            .enumerate()
                            .filter_map(|(i, (_, _, row))| {
                                let r = (*row)?;
                                let cost = agreements.iter().filter(|f| *f & (1 << r) == 0).count();
                                Some((i, (matched & (1 << r) == 0, cost)))
                            })
                            .min_by_key(|(_, s)| *s)
                            .map(|(i, _)| i)
                        {
                            if !focused {
                                let item = queue.remove(next).unwrap();
                                queue.push_front(item);
                            }
                        }
                        tracing::info!(worker,mask, rows=mask.count_ones(),observed=?physical_outputs,"simulated all public ports on the active truth rows");
                        break result;
                    }
                    let net_id = |source: &str| {
                        netlist.nets.iter().position(|node|
                            node.name == source && node.driver == super::NetDriver::Gate)
                    };
                    let mut source_stages = accepted_sources.iter().copied()
                        .chain(std::iter::once(name.as_str()))
                        .filter(|_| !config.tuning.stage_output_cones)
                        .filter_map(net_id).collect::<Vec<_>>();
                    let requested = source_stages.len();
                    let mut extra_stages = Vec::new();
                    if graph_area.is_some() && !config.tuning.stage_output_cones {
                        for (extra, lit, _) in &encoding.logical_stages {
                            if goals.contains(lit) || !solver.value(*lit)
                                || encoding.stage_ports.get(lit).is_some_and(|ports| ports.iter().any(|&v| !solver.value(v)))
                            { continue; }
                            if let Some(n) = net_id(extra) {
                                source_stages.push(n);
                                extra_stages.push((extra.as_str(), *lit));
                            }
                        }
                    }
                    let base_outputs = decoded.outputs.len();
                    let base_observed = decoded.observed.len();
                    for &n in &source_stages {
                        let f = values[n].iter().enumerate()
                            .fold(0u64, |m, (i, &on)| m | (u64::from(on) << i));
                        let cell = decoded.functions.iter().zip(&decoded.kinds)
                            .position(|(&v,k)| v==Some(f) && matches!(k,super::CellKind::Torch(_)))
                            .expect("required source torch");
                        let probe = format!("$source{n}");
                        decoded.observed.push((probe.clone(), f));
                        decoded.outputs.push((probe, encoding.geometry.position(cell)));
                    }
                    let world = super::verify::build_world(config.dim, &decoded.kinds);
                    let mut checked = super::verify::verify(netlist, &decoded, &world, &config.tuning);
                    if checked.is_err() && !extra_stages.is_empty() {
                        // Optional probes can reveal a transition failure that
                        // does not affect the requested phase. Retain only
                        // source functions verified on the same complete world.
                        extra_stages.clear();
                        source_stages.truncate(requested);
                        decoded.outputs.truncate(base_outputs + requested);
                        decoded.observed.truncate(base_observed + requested);
                        checked = super::verify::verify(netlist, &decoded, &world, &config.tuning);
                    }
                    if let Err(failure) = checked {
                        let mut nogood = vec![-gate];
                        nogood.extend(decoded.kind_lits.iter().map(|l| -l));
                        solver.add_clause(&nogood);
                        tracing::debug!(worker,%name,?failure,"temporary source stage rejected by simulator");
                        continue;
                    }
                    if local_branch {
                        prior_kinds = neighborhoods(
                            encoding,
                            netlist,
                            &decoded,
                            config.tuning.source_neighborhood,
                        );
                    }
                    for (source, lit) in extra_stages {
                        accepted_sources.push(source);
                        goals.push(lit);
                    }
                    queue.retain(|(_, goal, _)| !goals.contains(goal));
                    let names = source_stages.iter().map(|&n| netlist.nets[n].name.clone())
                        .collect::<Vec<_>>();
                    let mut best = shared.verified_prefix.lock().unwrap();
                    if (physical_outputs.len(), names.len()) > (best.1.len(), best.0.len()) {
                        *best = (names, physical_outputs.clone());
                    }
                    tracing::info!(worker,%name, gates=goals.len(), ?physical_outputs, "simulator verified the movable source prefix");
                }
                break result;
            };
            if result == SolveResult::Sat {
                case_mask = mask;
                if case.is_none() {
                    accepted_sources.push(name.as_str());
                }
                if !config.optimize {
                    let tail = &clauses[offset..];
                    let complete = tail.split_inclusive(|lit| *lit == 0).all(|clause| {
                        clause[..clause.len() - 1]
                            .iter()
                            .any(|&lit| solver.value(lit))
                    });
                    if complete {
                        tracing::info!(
                            worker,
                            "staged candidate satisfies every clause of the full CNF"
                        );
                        return Some(offset);
                    }
                }
            } else {
                goals.pop();
                if local_branch {
                    failed_at.insert(*goal, (goals.len(), port_bits.len()));
                    queue.push_back(stage);
                }
            }
            tracing::info!(worker, %name, retained=goals.len(), loop_cuts=cuts.loop_formulas, feedback_cuts=cuts.feedback_cuts, ?result, "logical warm-up");
        }
        // None of the optional source assumptions survives this point.
        // All original observation constraints, even targets never tried
        // in warm-up, are permanently active in every final solve.
        solver.add_stream(&clauses[offset..]);
    } else {
        solver.add_cnf(&encoding.cnf);
    }
    None
}

#[test]
fn checkpoint_switch_edits_preserve_input_identity_and_attachment() -> eyre::Result<()> {
    use super::{CellKind, NorNetlist};
    use crate::world::block::Direction;
    use crate::world::position::{DimSize, Position};
    let net = NorNetlist::from_text("out=NOR(a,b)")?;
    let mut cfg = ExactPlacerConfig::new(DimSize(3, 1, 3));
    let a = Position(0, 0, 1);
    let b = Position(2, 0, 1);
    let output = Position(1, 0, 2);
    cfg = cfg.with_output_sites("out", [output]);
    let enc = Encoding::build_dsl(&net, &cfg)?;
    cfg.tuning.starting_cells.extend([
        (a, CellKind::Switch(Direction::East)),
        (b, CellKind::Switch(Direction::West)),
        (Position(1, 0, 1), CellKind::Solid),
        (output, CellKind::Torch(Direction::Bottom)),
    ]);
    cfg.tuning
        .starting_inputs
        .extend([("a".into(), a), ("b".into(), b)]);
    let regions = checkpoint_neighborhood(&enc, &net, &cfg.tuning, true);
    assert_eq!(regions.len(), enc.geometry.len());
    let expandable = checkpoint_neighborhood(&enc, &net, &cfg.tuning, false);
    assert_eq!(expandable.len(), cfg.tuning.starting_cells.len());
    assert!(expandable.iter().all(|m| regions.contains(m)));
    assert!(regions.iter().all(|r| r.len() == 1));
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&enc.cnf);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: Some(Instant::now() + std::time::Duration::from_secs(5)),
        restart: None,
    };
    let unchanged = regions.iter().map(|r| r[0]).collect::<Vec<_>>();
    assert_eq!(solver.solve(&unchanged, &signal), SolveResult::Sat);
    let bi = enc.geometry.index(b);
    let named = enc
        .switches
        .iter()
        .find(|s| {
            s.cell == bi && s.attach == Direction::West && s.net == net.input_net("b").unwrap()
        })
        .unwrap()
        .lit;
    assert_eq!(regions[bi], vec![named]);
    // Even a stale measured waveform cannot constrain a solver variable.
    // The only fixed geometry below comes from the explicit test assumptions.
    cfg.model_params
        .insert("raw_truth_bits".into(), true.into());
    cfg.tuning.starting_wire_functions.insert(output, 0b1111);
    let raw = Encoding::build_dsl(&net, &cfg)?;
    let hints = checkpoint_phases(&raw, &net, &cfg.tuning);
    let output_bits = &raw.values[raw.geometry.index(output)];
    assert!(output_bits
        .iter()
        .filter(|&&l| l > 1)
        .all(|l| hints.contains(l)));
    let mut phased = SatSolver::new(1);
    phased.prefer_true(&hints);
    phased.add_cnf(&raw.cnf);
    let known = checkpoint_neighborhood(&raw, &net, &cfg.tuning, true)
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(phased.solve(&known, &signal), SolveResult::Sat);
    assert!(phased.value(output_bits[0]));
    assert!(output_bits[1..].iter().all(|&l| !phased.value(l)));
    cfg.tuning.starting_inputs.remove("b");
    let unnamed = checkpoint_neighborhood(&enc, &net, &cfg.tuning, true);
    assert_eq!(unnamed[bi].len(), 2);
    assert!(unnamed[bi].contains(&named));
    Ok(())
}
