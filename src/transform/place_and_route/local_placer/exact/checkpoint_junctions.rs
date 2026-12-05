//! A candidate passive OR receiver with independently driven ingress faces.
//! Unlike two adjacent dust strands, diodes cannot back-power another source.
use std::collections::BTreeMap;

use super::encode::{SinkKind, SourceKind};
use super::{Encoding, NetDriver, NorNetlist};

pub(super) fn preferences(
    program: &mut rsdsl::Program,
    enc: &Encoding,
    net: &NorNetlist,
    recipes: &BTreeMap<usize, Vec<u64>>,
    paths: &BTreeMap<u64, Vec<i32>>,
    distances: &BTreeMap<u64, Vec<usize>>,
    slack: usize,
    paired: bool,
) -> Vec<i32> {
    let mut incoming = vec![Vec::new(); enc.geometry.len()];
    let mut readouts = vec![Vec::new(); enc.geometry.len()];
    let mut adjacent = vec![Vec::new(); enc.geometry.len()];
    for edge in &enc.relations {
        if paired
            && edge.lit != -1
            && edge.source_kind == SourceKind::Dust
            && edge.sink_kind == SinkKind::Dust
        {
            adjacent[edge.sink].push((edge.source, edge.lit));
        }
        if edge.lit != -1
            && edge.source_kind == SourceKind::Dust
            && edge.sink_kind == SinkKind::Repeater
        {
            readouts[edge.sink].push((edge.source, edge.lit));
        }
        if edge.lit != -1
            && edge.sink_kind == SinkKind::Dust
            && matches!(
                edge.source_kind,
                SourceKind::Torch | SourceKind::Switch | SourceKind::Repeater
            )
        {
            incoming[edge.sink].push((edge.source, edge.lit));
        }
    }
    let mut hints = Vec::new();
    for (name, n) in &net.outputs {
        if net.nets[*n].driver != NetDriver::Or || enc.output_care.contains_key(name) {
            continue;
        }
        let Some(parts) = recipes.get(n).filter(|v| (2..=4).contains(&v.len())) else {
            continue;
        };
        let Some(classes) = parts
            .iter()
            .map(|f| enc.classes.iter().position(|k| k.function == *f))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let candidates = enc
            .output_sites
            .iter()
            .filter(|s| s.name == *name && s.lit != -1 && enc.dust[s.cell] != -1)
            .collect::<Vec<_>>();
        let cost = |cell: usize| parts.iter().map(|f| distances[f][cell]).sum::<usize>();
        let Some(best) = candidates.iter().map(|s| cost(s.cell)).min() else {
            continue;
        };
        let mut options = Vec::new();
        for site in candidates
            .iter()
            .filter(|s| cost(s.cell) <= best + slack + 2)
        {
            for (join, read) in
                std::iter::once((site.cell, 1)).chain(readouts[site.cell].iter().copied())
            {
                let mut feeds = |cell: usize| -> Vec<i32> {
                    parts
                        .iter()
                        .zip(&classes)
                        .map(|(wave, &k)| {
                            let sources = incoming[cell]
                                .iter()
                                .map(|&(driver, feed)| {
                                    let mut active = vec![feed, enc.class_lits[driver][k]];
                                    if let Some(path) = paths.get(wave) {
                                        active.push(path[driver]);
                                    }
                                    program.all_literal(&active)
                                })
                                .collect::<Vec<_>>();
                            program.any_literal(&sources)
                        })
                        .collect()
                };
                let local = feeds(join);
                let remote = adjacent[join]
                    .iter()
                    .map(|&(cell, edge)| (edge, feeds(cell)))
                    .collect::<Vec<_>>();
                let mut face = vec![enc.dust[join], site.lit, read];
                face.extend(&local);
                let one = program.all_literal(&face);
                if one != -1 {
                    options.push(one);
                }
                for (edge, other) in remote {
                    let mut face = vec![enc.dust[join], site.lit, read, edge];
                    for (&here, there) in local.iter().zip(other) {
                        face.push(program.any_literal(&[here, there]));
                    }
                    let pair = program.all_literal(&face);
                    if pair != -1 {
                        options.push(pair);
                    }
                }
            }
        }
        if !options.is_empty() {
            tracing::info!(
                port = name,
                candidates = options.len(),
                operands = parts.len(),
                "buffered native OR receivers"
            );
            hints.push(program.any_literal(&options));
        }
    }
    hints
}

/// The following native stage needs to read this port without driving power
/// backwards into it. Both the repeater and its vacant, supported front cell
/// are variable choices inside the current temporary cone.
pub(super) fn require_open_ports(
    program: &mut rsdsl::Program,
    enc: &Encoding,
    ports: &std::collections::BTreeSet<String>,
) {
    for name in ports {
        let mut options = Vec::new();
        for site in enc.output_sites.iter().filter(|s| s.name == *name) {
            for (slot, d) in super::encode::CARDINALS.iter().enumerate() {
                let Some(front) = enc.geometry.step(site.cell, d.inverse()) else {
                    continue;
                };
                let Some(floor) = enc.geometry.position(front).down() else {
                    continue;
                };
                let lit = program.all_literal(&[
                    site.lit,
                    enc.repeater[site.cell][slot],
                    enc.air[front],
                    enc.solid[enc.geometry.index(floor)],
                ]);
                if lit != -1 {
                    options.push(lit);
                }
            }
        }
        tracing::info!(
            port = name,
            faces = options.len(),
            "open native continuation repeater"
        );
        program.add_clause(&options, "중간 출력 리피터 앞에 받침이 준비된 빈칸을 확보");
    }
}

/// Bound how many copies of each previously measured inversion are needed.
/// A new logical gate gets one available copy. A failed per-function bound
/// is released independently, without pinning the site of any old torch.
pub(super) fn source_limits(
    program: &mut rsdsl::Program,
    enc: &Encoding,
    net: &NorNetlist,
    tuning: &super::ExactTuning,
) -> Vec<i32> {
    use rsdsl::formula::ClauseSink;
    let mut limit = BTreeMap::<u64, usize>::new();
    for (p, k) in &tuning.starting_cells {
        if matches!(k, super::CellKind::Torch(_)) {
            if let Some(&f) = tuning.starting_wire_functions.get(p) {
                *limit.entry(f).or_default() += 1;
            }
        }
    }
    if limit.is_empty() {
        return Vec::new();
    }
    let rows = net.net_values();
    for n in net.gates() {
        let f = rows[n]
            .iter()
            .enumerate()
            .fold(0, |f, (r, &v)| f | (u64::from(v) << r));
        limit.entry(f).or_insert(1);
    }
    let classes = limit
        .iter()
        .filter_map(|(&f, &l)| {
            enc.classes
                .iter()
                .position(|k| k.function == f)
                .map(|k| (k, l))
        })
        .collect::<Vec<_>>();
    let mut copies = vec![Vec::new(); classes.len()];
    let allowed = program.fresh();
    for (c, kinds) in enc.torch.iter().enumerate() {
        let torch = program.any_literal(kinds);
        if torch == -1 {
            continue;
        }
        let mut permitted = vec![-allowed, -torch];
        for (i, &(k, _)) in classes.iter().enumerate() {
            let wave = enc.class_lits[c][k];
            if wave != -1 {
                permitted.push(wave);
                copies[i].push(program.all_literal(&[torch, wave]));
            }
        }
        program.add_clause(
            &permitted,
            "이전 원천 파형과 신규 NOR만 토치로 허용하는 시도",
        );
    }
    let mut guards = vec![allowed];
    for (xs, (_, limit)) in copies.iter().zip(classes) {
        if xs.len() > limit {
            let count = rsdsl::formula::totalizer(program, xs, limit);
            guards.push(-count[limit]);
        }
    }
    guards
}

#[cfg(test)]
mod tests {
    use super::super::*;
    #[test]
    fn retaining_a_measured_wire_still_requires_its_actual_driver() -> eyre::Result<()> {
        let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=OR(a)")?);
        let switch = Position(0, 0, 1);
        let bridge = Position(1, 0, 1);
        let tap = Position(2, 0, 1);
        for raw in [false, true] {
            let mut cfg = ExactPlacerConfig::new(DimSize(3, 1, 2))
                .with_input_site("a", switch, Direction::Bottom)
                .with_output_sites("out", [tap]);
            cfg.stage_levels = 0;
            cfg.rank_levels = 0;
            cfg.time_limit = Some(Duration::from_secs(3));
            for x in 0..3 {
                cfg.fixed_cells.insert(Position(x, 0, 0), CellKind::Solid);
            }
            cfg.fixed_cells
                .insert(switch, CellKind::Switch(Direction::Bottom));
            cfg.fixed_cells.insert(bridge, CellKind::Dust);
            cfg.removable_cells.insert(tap, CellKind::Dust);
            cfg.tuning.retain_removable_signals = true;
            cfg.tuning.starting_wire_functions.insert(tap, 0b10);
            cfg.model_params.insert("raw_truth_bits".into(), raw.into());
            assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Placed(_)));
            cfg.fixed_cells.insert(bridge, CellKind::Air);
            assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
        }
        Ok(())
    }

    #[test]
    fn continuation_leaves_a_supported_front_cell_for_the_next_stage() -> eyre::Result<()> {
        let net = NorNetlist::from_text("out=OR(a)")?;
        let mut cfg = ExactPlacerConfig::new(DimSize(4, 1, 2));
        cfg.rank_levels = 0;
        cfg.stage_levels = 0;
        cfg.time_limit = Some(Duration::from_secs(4));
        cfg.tuning.continuation_ports.insert("out".into());
        let (outcome, _) = ExactLocalPlacer::from_netlist(net).place(&cfg)?;
        let ExactOutcome::Placed(placement) = outcome else {
            panic!("{outcome:?}")
        };
        let cells = placement.cells.into_iter().collect::<BTreeMap<_, _>>();
        let port = placement.placed.outputs[0].position();
        let CellKind::Repeater(read) = cells[&port] else {
            panic!("unbuffered continuation");
        };
        let front = port.walk(read.inverse()).unwrap();
        assert!(cfg.dim.bound_on(front) && !cells.contains_key(&front));
        assert_eq!(cells.get(&front.down().unwrap()), Some(&CellKind::Solid));
        Ok(())
    }

    #[test]
    fn parallel_sources_can_feed_two_connected_dust_cells() -> eyre::Result<()> {
        use std::sync::atomic::AtomicBool;

        use super::super::solver::{SatSolver, SolveResult, StopSignal};

        let net = NorNetlist::from_text("out=OR(a,b)")?;
        let a = Position(0, 0, 1);
        let b = Position(0, 1, 1);
        let mut cfg = ExactPlacerConfig::new(DimSize(2, 2, 2))
            .with_input_site("a", a, Direction::Bottom)
            .with_input_site("b", b, Direction::Bottom)
            .with_output_sites("out", [Position(1, 0, 1)]);
        cfg.rank_levels = 0;
        cfg.stage_levels = 0;
        for y in 0..2 {
            for x in 0..2 {
                cfg.fixed_cells.insert(Position(x, y, 0), CellKind::Solid);
            }
            cfg.fixed_cells
                .insert(Position(0, y, 1), CellKind::Switch(Direction::Bottom));
            cfg.fixed_cells.insert(Position(1, y, 1), CellKind::Dust);
        }
        cfg.model_params
            .insert("lazy_dust_merge".into(), true.into());
        cfg.model_params
            .insert("raw_truth_bits".into(), true.into());
        let mut enc = Encoding::build_dsl(&net, &cfg)?;
        let mut program = enc.program.take().unwrap();
        let waves = [0b1010, 0b1100];
        let recipe = [(net.outputs[0].1, waves.to_vec())].into_iter().collect();
        let distances = waves
            .into_iter()
            .map(|f| (f, vec![0; enc.geometry.len()]))
            .collect();
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: Some(std::time::Instant::now() + Duration::from_secs(5)),
            restart: None,
        };
        for paired in [false, true] {
            let hints = super::preferences(
                &mut program,
                &enc,
                &net,
                &recipe,
                &Default::default(),
                &distances,
                1,
                paired,
            );
            let mut solver = SatSolver::new(1);
            solver.add_stream(program.literals());
            let result = (!hints.is_empty()).then(|| solver.solve(&hints, &signal));
            assert_eq!(
                result == Some(SolveResult::Sat),
                paired,
                "paired={paired}, hints={hints:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn opposite_switches_can_drive_a_buffered_receiver() -> eyre::Result<()> {
        let net = NorNetlist::from_text("out=OR(a,b)")?;
        let mut cfg = ExactPlacerConfig::new(DimSize(3, 2, 2));
        cfg.stage_levels = 0;
        cfg.rank_levels = 0;
        cfg.time_limit = Some(Duration::from_secs(5));
        for (name, x, wave) in [("a", 0, 0b1010), ("b", 2, 0b1100)] {
            let p = Position(x, 1, 1);
            cfg.tuning
                .starting_cells
                .insert(p, CellKind::Switch(Direction::Bottom));
            cfg.tuning
                .starting_cells
                .insert(Position(x, 1, 0), CellKind::Solid);
            cfg.tuning.starting_inputs.insert(name.into(), p);
            cfg.tuning.starting_wire_functions.insert(p, wave);
        }
        cfg.tuning.stage_edit_radius = Some(0);
        cfg.tuning.checkpoint_route_slack = Some(1);
        cfg.tuning.checkpoint_junctions = true;
        cfg.tuning.prefer_logical_order = Some(Duration::from_secs(4));
        let (result, _) = ExactLocalPlacer::from_netlist(net).place(&cfg)?;
        assert!(matches!(result, ExactOutcome::Placed(_)), "{result:?}");
        Ok(())
    }
}
