use std::collections::BTreeSet;
use std::time::Duration;

use super::*;
use crate::graph::logic::LogicGraph;

pub(super) fn graph(assignments: &[(&str, &str)]) -> LogicGraph {
    LogicGraph::from_assignments(
        assignments
            .iter()
            .map(|(name, expr)| (name.to_string(), expr.to_string())),
    )
    .unwrap()
    .prepare_place()
    .unwrap()
}

pub(super) fn full_adder_graph(variant: &str) -> LogicGraph {
    let mut assignments = vec![
        ("n1", "~(a|b)"),
        ("n2", "~(a|n1)"),
        ("n3", "~(b|n1)"),
        ("n4", "~(n2|n3)"),
        ("n5", "~(n4|cin)"),
        ("n6", "~(n4|n5)"),
        ("n7", "~(cin|n5)"),
        ("s", "~(n6|n7)"),
    ];
    if variant == "nor10" {
        assignments.push(("carry_n5", "~(n7|cin)"));
        assignments.push(("cout", "~(n1|carry_n5)"));
    } else {
        assignments.push(("cout", "~(n1|n5)"));
    }
    let mut graph = LogicGraph::from_assignments(
        assignments
            .into_iter()
            .map(|(name, expr)| (name.to_owned(), expr.to_owned())),
    )
    .unwrap()
    .prepare_place()
    .unwrap();
    for name in ["n1", "n2", "n3", "n4", "n5", "n6", "n7", "carry_n5"] {
        graph.graph.remove_output(name);
    }
    graph
}

fn expect_placed(placer: &ExactLocalPlacer, config: &ExactPlacerConfig) -> ExactPlacement {
    let (outcome, stats) = placer.place(config).unwrap();
    match outcome {
        ExactOutcome::Placed(placement) => *placement,
        other => panic!("expected a placement, got {other:?} ({stats:?})"),
    }
}

#[test]
fn unsatisfiable_private_checkpoint_branch_releases_all_domains() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::new(&graph(&[("y", "~a")]))?;
    let mut config = ExactPlacerConfig::new(DimSize(2, 3, 2));
    config.workers = 1;
    config.time_limit = Some(Duration::from_secs(10));
    config.tuning.checkpoint_root_slice = Some(Duration::from_secs(2));
    for x in 0..2 {
        for y in 0..3 {
            for z in 0..2 {
                config.tuning.checkpoint_optional_kinds.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    // The private trial prohibits every device. The original problem still
    // has an inverter and must reach the regular decoded-layout verifier.
    expect_placed(&placer, &config);
    Ok(())
}

#[test]
fn cold_search_modes_restore_all_output_obligations() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::new(&graph(&[("y", "~a"), ("z", "~b")]))?;
    assert_eq!(placer.netlist().outputs.len(), 2);
    for schedule in [
        "staged",
        "small-prefix",
        "public-ports",
        "sim-cases",
        "port-rows",
        "raw-electrical-rows",
        "inverters",
        "cases",
        "cuts",
    ] {
        let mut config = ExactPlacerConfig::new(DimSize(3, 3, 2));
        config.time_limit = Some(Duration::from_secs(10));
        config.workers = 1;
        config
            .model_params
            .insert("compact_signal_labels".into(), rsdsl::IValue::Bool(true));
        config
            .model_params
            .insert("sparse_solid_covers".into(), rsdsl::IValue::Bool(true));
        config
            .model_params
            .insert("share_pair_tests".into(), rsdsl::IValue::Bool(true));
        if schedule == "inverters" {
            config.tuning.refine_torch_functions = true;
        } else if schedule != "cuts" {
            config.tuning.stage_output_cones = schedule == "public-ports";
            config.tuning.stage_reachability = config.tuning.stage_output_cones;
            config.tuning.stage_passive_closure = config.tuning.stage_output_cones;
            config.tuning.project_port_rows = matches!(schedule, "port-rows" | "raw-electrical-rows");
            config.tuning.incremental_port_bits = config.tuning.project_port_rows;
            config.tuning.stage_input_cases =
                matches!(schedule, "cases" | "sim-cases") || config.tuning.project_port_rows;
            config.tuning.stage_reachability |= schedule == "sim-cases" || config.tuning.project_port_rows;
            if schedule == "raw-electrical-rows" {
                config.model_params.remove("sparse_solid_covers");
                config.model_params.insert("raw_truth_bits".into(), true.into());
                config.tuning.raw_port_waveforms = true;
                config.tuning.project_electrical_rows = true;
                config.tuning.simulate_ports_first = true;
                config.tuning.repair_port_bits = true;
                config.tuning.audit_public_pins = true;
                config.tuning.starting_port_rows = 1;
                config.tuning.next_port_row = Some(1);
            }
            if schedule == "small-prefix" {
                config.tuning.stage_block_allowance = 1;
                config.tuning.stage_volume_per_source = 1;
                config.tuning.source_derivation = true;
                config.tuning.stage_reachability = true;
            }
            config.tuning.logical_stage_budget = Some(Duration::from_millis(100));
            config.tuning.isolate_logical_stages = true;
        } else {
            config.tuning.physical_cut_rounds = 4;
        }
        let (found, _) = placer.place(&config)?;
        assert!(
            matches!(found, ExactOutcome::Placed(_)),
            "{schedule}: {found:?}"
        );
        let same = [Position(1, 1, 1)];
        let conflict = config
            .with_output_sites("y", same)
            .with_output_sites("z", same);
        let (result, _) = placer.place(&conflict)?;
        assert!(
            matches!(result, ExactOutcome::Infeasible),
            "{schedule}: {result:?}"
        );
    }
    Ok(())
}

#[test]
fn passive_nor_support_and_focused_ports_finish_the_original_model() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a,b)")?);
    let dim = DimSize(3, 1, 3);
    let mut cfg = ExactPlacerConfig::new(dim)
        .with_input_site("a", Position(0, 0, 1), Direction::East)
        .with_input_site("b", Position(2, 0, 1), Direction::West)
        .with_output_sites("out", [Position(1, 0, 2)]);
    cfg.rank_levels = 0;
    cfg.stage_levels = 0;
    cfg.workers = 1;
    cfg.time_limit = Some(Duration::from_secs(5));
    cfg.tuning.stage_reachability = true;
    cfg.tuning.stage_local_branch = true;
    cfg.tuning.isolate_logical_stages = true;
    cfg.tuning.stage_passive_closure = true;
    cfg.tuning.source_neighborhood = 1;
    cfg.tuning.logical_stage_budget = Some(Duration::from_millis(200));
    cfg.tuning.stage_passive_joins = true;
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Placed(_)));
    cfg.tuning.stage_passive_joins = false;
    cfg.tuning.stage_input_cases = true;
    cfg.tuning.project_port_rows = true;
    cfg.tuning.incremental_port_bits = true;
    cfg.tuning.focus_port_functions = true;
    cfg.tuning.simulate_ports_first = true;
    cfg.tuning.distinct_port_functions = true;
    // A wrong previous block is a preference and may always be changed.
    cfg.tuning
        .starting_cells
        .insert(Position(1, 0, 2), CellKind::Solid);
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Placed(_)));
    Ok(())
}

#[test]
fn staged_truth_rows_reject_disconnected_input_in_final_cnf() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a,b)")?);
    let dim = DimSize(5, 3, 2);
    let mut cfg = ExactPlacerConfig::new(dim)
        .with_input_site("a", Position(0, 0, 1), Direction::East)
        .with_input_site("b", Position(4, 2, 1), Direction::West)
        .with_output_sites("out", [Position(2, 0, 1)]);
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                cfg.fixed_cells.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    cfg.fixed_cells.extend([
        (Position(0, 0, 1), CellKind::Switch(Direction::East)),
        (Position(1, 0, 1), CellKind::Solid),
        (Position(2, 0, 1), CellKind::Torch(Direction::West)),
        (Position(4, 2, 1), CellKind::Switch(Direction::West)),
        (Position(3, 2, 1), CellKind::Solid),
    ]);
    cfg.tuning.stage_input_cases = true;
    cfg.tuning.logical_stage_budget = Some(Duration::from_millis(100));
    cfg.model_params
        .insert("share_pair_tests".into(), rsdsl::IValue::Bool(true));
    let enc = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    let split = enc.mandatory_suffix.unwrap();
    solver.add_stream(&enc.cnf.literals()[..split]);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: Some(Instant::now() + Duration::from_secs(5)),
        restart: None,
    };
    let inactive = enc
        .source_choices
        .iter()
        .map(|lit| -lit)
        .collect::<Vec<_>>();
    assert_eq!(solver.solve(&inactive, &signal), SolveResult::Sat);
    solver.add_stream(&enc.cnf.literals()[split..]);
    assert_eq!(solver.solve(&[], &signal), SolveResult::Unsat);
    // The torch is wired to a alone. A projected observation may use its
    // true physical function NOT(a) on rows 00, 01, 11. On row 10 the
    // desired NOR differs. Turning every guard on must expose this error.
    cfg.tuning.project_port_rows = true;
    cfg.tuning.incremental_port_bits = true;
    cfg.tuning.stage_reachability = true;
    cfg.tuning.stage_passive_closure = true;
    let en = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut projected = SatSolver::new(1);
    let split = en.mandatory_suffix.unwrap();
    projected.add_stream(&en.cnf.literals()[..split]);
    let constraints = en
        .logical_stages
        .iter()
        .map(|(_, lit, row)| if *row == Some(2) { -lit } else { *lit })
        .collect::<Vec<_>>();
    assert_eq!(projected.solve(&constraints, &signal), SolveResult::Sat);
    assert_eq!(
        projected.solve(&[en.port_row_bits[2][0]], &signal),
        SolveResult::Unsat
    );
    projected.add_stream(&en.cnf.literals()[split..]);
    assert_eq!(projected.solve(&[], &signal), SolveResult::Unsat);
    cfg.tuning.project_port_support = true;
    let supported = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_stream(&supported.cnf.literals()[..supported.mandatory_suffix.unwrap()]);
    assert_eq!(solver.solve(&[], &signal), SolveResult::Unsat);
    cfg.tuning.project_port_support = false;
    // Before requiring any rows, one physical torch can stand in for
    // several outputs. Distinct final functions must eventually diverge.
    cfg = cfg.with_output_sites("second", [Position(2, 0, 1)]);
    for (distinct, same_target, expected) in [
        (false, false, SolveResult::Sat),
        (true, false, SolveResult::Unsat),
        (true, true, SolveResult::Sat),
    ] {
        cfg.tuning.distinct_port_functions = distinct;
        let mut net = placer.netlist().clone();
        let second = if same_target {
            net.outputs[0].1
        } else {
            net.input_net("b").unwrap()
        };
        net.outputs.push(("second".into(), second));
        let enc = Encoding::build_dsl(&net, &cfg)?;
        let mut solver = SatSolver::new(1);
        solver.add_stream(&enc.cnf.literals()[..enc.mandatory_suffix.unwrap()]);
        assert_eq!(solver.solve(&[], &signal), expected);
    }
    cfg.output_sites.remove("second");
    cfg.tuning.starting_port_rows = 1 << 2;
    let enc = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_stream(&enc.cnf.literals()[..enc.mandatory_suffix.unwrap()]);
    assert_eq!(solver.solve(&[], &signal), SolveResult::Unsat);
    Ok(())
}

#[test]
fn partial_observations_may_share_until_a_distinguishing_row() -> eyre::Result<()> {
    let net = NorNetlist::from_text("first=NOR(a); second=NOR(a,b); out(first,second)")?;
    let mut cfg = ExactPlacerConfig::new(DimSize(4,3,2));
    cfg.tuning.stage_input_cases = true;
    cfg.tuning.stage_reachability = true;
    cfg.tuning.project_port_rows = true;
    cfg.tuning.raw_port_waveforms = true;
    cfg.tuning.share_partial_outputs = true;
    cfg.tuning.logical_stage_budget = Some(Duration::from_millis(10));
    cfg.model_params.insert("raw_truth_bits".into(), true.into());
    let enc = Encoding::build_dsl(&net,&cfg)?;
    assert_eq!(enc.port_waveforms.len(),2);
    let mut solver=SatSolver::new(1);
    let mut aux=acyclic::AuxVars::new(&enc);
    let mut shared=port_functions::PortSharing::default();
    assert_eq!(shared.stage(&enc,&mut solver,&mut aux,&[0b1011,0b1011]).len(),1);
    assert!(shared.stage(&enc,&mut solver,&mut aux,&[0b1111,0b1111]).is_empty());
    cfg.output_sites.insert("first".into(),vec![Position(1,1,1)]);
    let other=Encoding::build_dsl(&net,&cfg)?;
    assert!(!port_functions::PortSharing::equivalent(&other,0,1,0b1011));
    Ok(())
}

#[test]
fn unfounded_wire_cut_keeps_a_new_torch_inside_the_region() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a)")?);
    let p = Position(2, 0, 1);
    let mut cfg = ExactPlacerConfig::new(DimSize(5, 3, 2)).with_output_sites("out", [p]);
    cfg.rank_levels = 0;
    cfg.stage_levels = 0;
    cfg.input_sites.insert(
        "a".into(),
        vec![
            (Position(0, 0, 1), Direction::East),
            (Position(0, 2, 1), Direction::East),
        ],
    );
    let enc = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let assumptions = |occupied: &[(Position, CellKind)]| {
        (0..enc.geometry.len())
            .map(|cell| {
                let pos = enc.geometry.position(cell);
                let k = occupied
                    .iter()
                    .find(|(q, _)| *q == pos)
                    .map_or(CellKind::Air, |(_, k)| *k);
                enc.kind_lit(cell, k).unwrap()
            })
            .collect::<Vec<_>>()
    };
    let disconnected = [
        (Position(0, 2, 1), CellKind::Switch(Direction::East)),
        (Position(1, 2, 1), CellKind::Solid),
        (p, CellKind::Dust),
        (Position(3, 0, 1), CellKind::Dust),
        (Position(2, 0, 0), CellKind::Solid),
        (Position(3, 0, 0), CellKind::Solid),
    ];
    let bad = assumptions(&disconnected);
    let good = assumptions(&[
        (Position(0, 0, 1), CellKind::Switch(Direction::East)),
        (Position(1, 0, 1), CellKind::Solid),
        (p, CellKind::Torch(Direction::West)),
    ]);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: Some(Instant::now() + Duration::from_secs(5)),
        restart: None,
    };
    for (ranked, whole, all_rows) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&enc.cnf);
        assert_eq!(solver.solve(&good, &signal), SolveResult::Sat);
        assert_eq!(solver.solve(&bad, &signal), SolveResult::Sat);
        let mut aux = acyclic::AuxVars::new(&enc);
        aux.transition_paths = Some(port_paths::LazyPaths::new(&enc, placer.netlist()));
        aux.lazy_power_ranks = ranked;
        aux.ground_whole_cases = whole;
        if all_rows {
            aux.all_row_islands = Some(Default::default());
            aux.learn_source_masks = 1;
        }
        let mut stats = acyclic::LazyStats::default();
        assert!(
            acyclic::refine(
                &enc,
                &acyclic::LazyIndex::new(&enc),
                &mut solver,
                &mut aux,
                &mut stats
            ) > 0
        );
        assert!(stats.loop_formulas > 0);
        if all_rows {
            assert_eq!(aux.learned_source_masks.len(), 1);
        }
        assert!(stats.input_path_cuts > 0);
        assert_eq!(solver.solve(&bad, &signal), SolveResult::Unsat);
        assert_eq!(solver.solve(&good, &signal), SolveResult::Sat);
    }
    // An isolated OR of passive cells cannot synthesize the inverse of the
    // only real source. A newly placed inverter inside the same cut still can.
    for depth in [1, 3] {
        cfg.tuning.output_supply_partitions = depth;
        let supplied = Encoding::build_dsl(placer.netlist(), &cfg)?;
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&supplied.cnf);
        assert_eq!(solver.solve(&bad, &signal), SolveResult::Unsat);
        assert_eq!(solver.solve(&good, &signal), SolveResult::Sat);
    }
    cfg.tuning.output_supply_partitions = 0;
    // Full native SAT can claim NOT(a) on the dead dust. Measure the actual
    // maximum observable row subset before the unfounded-cycle cut rejects it.
    let mut probe = cfg.clone();
    probe.tuning.audit_public_pins = true;
    probe.workers = 1;
    probe.time_limit = Some(Duration::from_secs(5));
    for c in 0..enc.geometry.len() {
        probe.fixed_cells.insert(enc.geometry.position(c), CellKind::Air);
    }
    probe.fixed_cells.extend(disconnected);
    let (rejected, stats) = placer.place(&probe)?;
    assert!(matches!(rejected, ExactOutcome::Infeasible));
    assert!(stats.audited_layouts > 0);
    assert_eq!(stats.audited_case_mask, 0b10);
    assert!(stats.audited_case_rcell.is_some());
    // A ghost NOT(a) needs a torch somewhere even if the dust cycle exists.
    for side in [1, 2] {
        cfg.tuning.port_path_region_side = side;
        let proof = Encoding::build_dsl(placer.netlist(), &cfg)?;
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&proof.cnf);
        assert_eq!(solver.solve(&bad, &signal), SolveResult::Unsat);
        assert_eq!(solver.solve(&good, &signal), SolveResult::Sat);
    }
    cfg.tuning.port_path_region_side = 0;
    cfg.tuning.source_derivation = true;
    let abstract_proof = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&abstract_proof.cnf);
    assert_eq!(solver.solve(&bad, &signal), SolveResult::Unsat);
    assert_eq!(solver.solve(&good, &signal), SolveResult::Sat);
    cfg.tuning.source_derivation = false;
    cfg.tuning.signal_forest = true;
    let forest = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&forest.cnf);
    assert_eq!(solver.solve(&bad, &signal), SolveResult::Unsat);
    assert_eq!(solver.solve(&good, &signal), SolveResult::Sat);
    cfg.tuning.signal_forest = false;
    cfg.tuning.gather_power = true;
    let gather = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&gather.cnf);
    assert_eq!(solver.solve(&bad, &signal), SolveResult::Unsat);
    assert_eq!(solver.solve(&good, &signal), SolveResult::Sat);
    cfg.tuning.gather_power = false;
    cfg.tuning.prefer_wire_centers = true;
    cfg.tuning.prefer_logical_order = Some(Duration::from_secs(1));
    let routed = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&routed.cnf);
    let preference = routed.prefer_logical_order.unwrap();
    let solve = |solver: &mut SatSolver, original: &[i32], pref: i32| {
        let mut assumed = original.to_vec();
        assumed.push(pref);
        solver.solve(&assumed, &signal)
    };
    assert_eq!(solve(&mut solver, &bad, preference), SolveResult::Unsat);
    assert_eq!(solve(&mut solver, &good, preference), SolveResult::Sat);
    assert_eq!(solve(&mut solver, &bad, -preference), SolveResult::Sat);
    cfg.tuning.prefer_wire_centers = false;
    for (radius, expected) in [(1, SolveResult::Unsat), (2, SolveResult::Sat)] {
        cfg.tuning.prefer_fanin_distance = radius;
        let near = Encoding::build_dsl(placer.netlist(), &cfg)?;
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&near.cnf);
        let guard = near.prefer_logical_order.unwrap();
        assert_eq!(solve(&mut solver, &good, guard), expected);
        assert_eq!(solve(&mut solver, &good, -guard), SolveResult::Sat);
    }
    cfg.tuning.prefer_forward_slices = true;
    let slices = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&slices.cnf);
    let guard = slices.prefer_logical_order.unwrap();
    assert_eq!(solve(&mut solver, &good, guard), SolveResult::Unsat);
    assert_eq!(solve(&mut solver, &good, -guard), SolveResult::Sat);
    cfg.tuning.prefer_forward_slices = false;
    cfg.tuning.prefer_fanin_distance = 0;
    cfg.tuning.prefer_logical_order = None;
    // Disconnect a real output torch from its input. Its base is always off,
    // while the required output changes on both rows. This is possible only
    // during abstraction, before the inversion equations are restored.
    let floating = assumptions(&[
        (Position(0, 2, 1), CellKind::Switch(Direction::East)),
        (Position(1, 2, 1), CellKind::Solid),
        (p, CellKind::Torch(Direction::West)),
        (Position(1, 0, 1), CellKind::Solid),
    ]);
    cfg.tuning.refine_torch_functions = true;
    let grouped = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let split = grouped.inversion_groups[0].start;
    let mut solver = SatSolver::new(1);
    solver.add_stream(&grouped.cnf.literals()[..split]);
    assert_eq!(solver.solve(&floating, &signal), SolveResult::Sat);
    solver.add_stream(&grouped.cnf.literals()[split..]);
    assert_eq!(solver.solve(&floating, &signal), SolveResult::Unsat);
    assert_eq!(solver.solve(&good, &signal), SolveResult::Sat);
    cfg.tuning.refine_torch_functions = false;
    // A contracted input-to-output path excludes the disconnected candidate
    // already in the base CNF, even when loop checks are lazy.
    for (input, source, driver) in [
        (1, 0, 0),
        (2, 0, 0),
        (0, 1, 0),
        (0, 2, 0),
        (0, 0, 1),
        (0, 0, 2),
    ] {
        cfg.tuning.driver_region_side = driver;
        cfg.tuning.eager_feedback = true;
        cfg.tuning.influence_region_side = input;
        cfg.tuning.source_region_side = source;
        let connected = Encoding::build_dsl(placer.netlist(), &cfg)?;
        let mut early = SatSolver::new(1);
        early.add_cnf(&connected.cnf);
        assert_eq!(early.solve(&bad, &signal), SolveResult::Unsat);
        assert_eq!(early.solve(&good, &signal), SolveResult::Sat);
    }
    Ok(())
}

#[test]
fn origin_planes_detect_an_isolated_copy_of_a_real_source() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a)")?);
    let size = DimSize(5, 3, 2);
    let kinds = [
        (Position(0, 2, 1), CellKind::Switch(Direction::East)),
        (Position(1, 2, 1), CellKind::Solid),
        (Position(2, 2, 1), CellKind::Torch(Direction::West)),
        (Position(2, 0, 1), CellKind::Dust),
        (Position(3, 0, 1), CellKind::Dust),
        (Position(2, 0, 0), CellKind::Solid),
        (Position(3, 0, 0), CellKind::Solid),
    ];
    let mut cfg = ExactPlacerConfig::new(size)
        .with_input_site("a", Position(0, 2, 1), Direction::East)
        .with_output_sites("out", [Position(2, 0, 1)]);
    cfg.stage_levels = 0;
    cfg.rank_levels = 0;
    cfg.tuning.origin_subset_limit = 1;
    let stop = std::sync::atomic::AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: Some(Instant::now() + Duration::from_secs(5)),
        restart: None,
    };
    for (planes, expected) in [(false, SolveResult::Sat), (true, SolveResult::Unsat)] {
        cfg.tuning.origin_plane_cuts = planes;
        let enc = Encoding::build_dsl(placer.netlist(), &cfg)?;
        let given = (0..enc.geometry.len())
            .map(|c| {
                let pos = enc.geometry.position(c);
                let kind = kinds
                    .iter()
                    .find(|(p, _)| *p == pos)
                    .map_or(CellKind::Air, |&(_, k)| k);
                enc.kind_lit(c, kind).unwrap()
            })
            .collect::<Vec<_>>();
        let mut sat = SatSolver::new(1);
        sat.add_cnf(&enc.cnf);
        assert_eq!(sat.solve(&given, &signal), expected);
    }
    Ok(())
}

#[test]
fn logical_order_is_released_for_a_verified_three_inverter_tower() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a)")?);
    let mut cfg = ExactPlacerConfig::new(DimSize(2, 1, 7))
        .with_input_site("a", Position(0, 0, 1), Direction::East)
        .with_output_sites("out", [Position(1, 0, 6)]);
    cfg.rank_levels = 0;
    cfg.stage_levels = 0;
    cfg.tuning.prefer_logical_order = Some(Duration::from_secs(2));
    cfg.time_limit = Some(Duration::from_secs(5));
    for x in 0..2 {
        for z in 0..7 {
            let kind = match (x, z) {
                (0, 1) => CellKind::Switch(Direction::East),
                (1, 1 | 3 | 5) => CellKind::Solid,
                (1, 2 | 4 | 6) => CellKind::Torch(Direction::Bottom),
                _ => CellKind::Air,
            };
            cfg.fixed_cells.insert(Position(x, 0, z), kind);
        }
    }
    let enc = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let selector = enc
        .prefer_logical_order
        .expect("one-inverter graph has a level order");
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&enc.cnf);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: None,
        restart: None,
    };
    assert_eq!(solver.solve(&[selector], &signal), SolveResult::Unsat);
    assert_eq!(solver.solve(&[-selector], &signal), SolveResult::Sat);
    let (outcome, _) = placer.place(&cfg)?;
    assert!(matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
    Ok(())
}

#[test]
fn inversion_depth_excludes_an_unconnected_two_torch_memory() -> eyre::Result<()> {
    // The ring has two stable states, so existential truth rows alone may
    // pick the desired output separately in each row of a disconnected input.
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a)")?);
    let mut cfg = ExactPlacerConfig::new(DimSize(5, 3, 2))
        .with_input_site("a", Position(4, 1, 1), Direction::Bottom)
        .with_output_sites("out", [Position(0, 2, 1)]);
    cfg.rank_levels = 0;
    cfg.stage_levels = 0;
    for x in 0..5 {
        for y in 0..3 {
            for z in 0..2 {
                cfg.fixed_cells.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    for (p, k) in [
        (Position(0, 0, 1), CellKind::Solid),
        (Position(1, 2, 1), CellKind::Solid),
        (Position(0, 2, 1), CellKind::Torch(Direction::East)),
        (Position(1, 0, 1), CellKind::Torch(Direction::West)),
        (Position(0, 1, 1), CellKind::Repeater(Direction::North)),
        (Position(1, 1, 1), CellKind::Repeater(Direction::South)),
        (Position(0, 1, 0), CellKind::Solid),
        (Position(1, 1, 0), CellKind::Solid),
        (Position(4, 1, 1), CellKind::Switch(Direction::Bottom)),
        (Position(4, 1, 0), CellKind::Solid),
    ] {
        cfg.fixed_cells.insert(p, k);
    }
    let stop = std::sync::atomic::AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: None,
        restart: None,
    };
    for eager in [false, true] {
        cfg.tuning.eager_feedback = eager;
        let enc = Encoding::build_dsl(placer.netlist(), &cfg)?;
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&enc.cnf);
        let expected = if eager {
            SolveResult::Unsat
        } else {
            SolveResult::Sat
        };
        assert_eq!(solver.solve(&[], &signal), expected);
        if !eager {
            let mut aux = acyclic::AuxVars::new(&enc);
            aux.learn_feedback_order = true;
            aux.explain_output_inputs = true;
            let mut stats = acyclic::LazyStats::default();
            acyclic::refine(
                &enc,
                &acyclic::LazyIndex::new(&enc),
                &mut solver,
                &mut aux,
                &mut stats,
            );
            assert!(stats.feedback_cuts > 0);
            assert!(stats.input_path_cuts > 0);
            assert_eq!(solver.solve(&[], &signal), SolveResult::Unsat);
        }
    }
    Ok(())
}

#[test]
fn bus_labels_match_through_dust_with_opposite_drivers() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=OR(a,b)")?);
    let mut config = ExactPlacerConfig::new(DimSize(7, 1, 2))
        .with_input_site("a", Position(0, 0, 1), Direction::East)
        .with_input_site("b", Position(6, 0, 1), Direction::West)
        .with_output_sites("out", [Position(3, 0, 1)]);
    for x in 0..7 {
        let kind = match x {
            0 => CellKind::Switch(Direction::East),
            6 => CellKind::Switch(Direction::West),
            1 | 5 => CellKind::Solid,
            _ => CellKind::Dust,
        };
        config.fixed_cells.insert(Position(x, 0, 1), kind);
        config.fixed_cells.insert(
            Position(x, 0, 0),
            if matches!(kind, CellKind::Dust) { CellKind::Solid } else { CellKind::Air },
        );
    }
    config.rank_levels = 0;
    config.stage_levels = 0;
    config.tuning.bus_strength_rows = 2;
    config.tuning.output_supply_partitions = 3;
    config.tuning.bus_power = true;
    for name in ["bus_label_equality", "lazy_dust_merge", "grouped_feed_coverage"] {
        config.model_params.insert(name.into(), rsdsl::IValue::Bool(true));
    }
    for compact in [false, true] {
        config.model_params.insert("compact_signal_labels".into(), rsdsl::IValue::Bool(compact));
        let result = placer.place(&config)?.0;
        assert!(matches!(result, ExactOutcome::Placed(_)), "{result:?}");
    }
    Ok(())
}

#[test]
fn grouped_coverage_supplies_dust_across_a_step() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=OR(a)")?);
    let mut config = ExactPlacerConfig::new(DimSize(5, 1, 3))
        .with_input_site("a", Position(0, 0, 1), Direction::East)
        .with_output_sites("out", [Position(4, 0, 2)]);
    for x in 0..5 {
        for z in 0..3 {
            config.fixed_cells.insert(Position(x, 0, z), CellKind::Air);
        }
    }
    for (x, z, kind) in [
        (0, 1, CellKind::Switch(Direction::East)),
        (1, 1, CellKind::Solid),
        (2, 0, CellKind::Solid),
        (2, 1, CellKind::Dust),
        (3, 1, CellKind::Solid),
        (3, 2, CellKind::Dust),
        (4, 1, CellKind::Solid),
        (4, 2, CellKind::Dust),
    ] {
        config.fixed_cells.insert(Position(x, 0, z), kind);
    }
    config.rank_levels = 0;
    config.stage_levels = 0;
    config.tuning.bus_power = true;
    config.tuning.bus_strength_rows = 1;
    config.tuning.output_supply_partitions = 3;
    config.model_params.insert("lazy_dust_merge".into(), true.into());
    for grouped in [false, true] {
        config.model_params.insert("grouped_feed_coverage".into(), grouped.into());
        let result = placer.place(&config)?.0;
        assert!(matches!(result, ExactOutcome::Placed(_)), "{result:?}");
    }
    Ok(())
}

#[test]
fn case_ranks_admit_dust_or_with_opposite_power_paths() -> eyre::Result<()> {
    // Both switch supports are weakly powered by the OR dust, while each
    // supplies strong power only for its own input. The justification path
    // therefore runs in opposite directions for input cases 01 and 10.
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=OR(a,b)")?);
    let dim = DimSize(5, 3, 2);
    let mut config = ExactPlacerConfig::new(dim)
        .with_input_site("a", Position(0, 1, 1), Direction::East)
        .with_input_site("b", Position(4, 1, 1), Direction::West)
        .with_output_sites("out", [Position(2, 1, 1)]);
    for x in 0..5 {
        for y in 0..3 {
            for z in 0..2 {
                config.fixed_cells.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    for (position, kind) in [
        (Position(0, 1, 1), CellKind::Switch(Direction::East)),
        (Position(1, 1, 1), CellKind::Solid),
        (Position(2, 1, 1), CellKind::Dust),
        (Position(2, 1, 0), CellKind::Solid),
        (Position(3, 1, 1), CellKind::Solid),
        (Position(4, 1, 1), CellKind::Switch(Direction::West)),
    ] {
        config.fixed_cells.insert(position, kind);
    }
    config.time_limit = Some(Duration::from_secs(10));
    assert!(matches!(placer.place(&config)?.0, ExactOutcome::Infeasible));
    for symmetry in [false, true] {
        let mut lazy = config.clone();
        lazy.rank_levels = 0;
        lazy.stage_levels = 0;
        lazy.tuning.eager_feedback = true;
        lazy.tuning.signal_forest = true;
        lazy.tuning.gather_power = true;
        lazy.tuning.bus_power = true;
        lazy.tuning.bus_power_partitions = 3;
        lazy.tuning.bus_strength_rows = 2;
        lazy.model_params
            .insert("bus_label_equality".into(), rsdsl::IValue::Bool(true));
        lazy.tuning.source_derivation = true;
        lazy.model_params
            .insert("lazy_dust_merge".into(), rsdsl::IValue::Bool(true));
        lazy.model_params
            .insert("symmetry_breaking".into(), rsdsl::IValue::Bool(symmetry));
        let (found, _) = placer.place(&lazy)?;
        assert!(matches!(found, ExactOutcome::Placed(_)), "{found:?}");
    }
    config
        .model_params
        .insert("case_rank_levels".into(), rsdsl::IValue::Int(8));
    config
        .model_params
        .insert("symmetry_breaking".into(), rsdsl::IValue::Bool(true));
    let (outcome, stats) = placer.place(&config)?;
    assert!(
        matches!(outcome, ExactOutcome::Placed(_)),
        "{outcome:?} {stats:?}"
    );
    assert_eq!(stats.refinements, 0);
    for limit in [1, 2, 3, 7, 8] {
        config
            .model_params
            .insert("case_rank_levels".into(), rsdsl::IValue::Int(limit));
        let mut results = Vec::new();
        for binary in [false, true] {
            config
                .model_params
                .insert("binary_case_ranks".into(), rsdsl::IValue::Bool(binary));
            let (outcome, _) = placer.place(&config)?;
            assert!(!matches!(outcome, ExactOutcome::Unknown { .. }));
            results.push(matches!(outcome, ExactOutcome::Placed(_)));
        }
        assert_eq!(results[0], results[1], "case rank limit {limit}");
    }
    Ok(())
}

#[test]
fn nor_scaffold_is_verified_for_both_input_polarities() -> eyre::Result<()> {
    for inverted in [false, true] {
        let netlist = NorNetlist::from_text(if inverted {
            "na=NOR(a); out=NOR(na,b)"
        } else {
            "out=NOR(a,b)"
        })?;
        let placer = ExactLocalPlacer::from_netlist(netlist);
        let dim = DimSize(12, 11, 7);
        let mut config = ExactPlacerConfig::new(dim)
            .with_input_site("a", Position(1, 0, 1), Direction::North)
            .with_input_site("b", Position(7, 0, 1), Direction::North)
            .with_output_sites("out", [Position(5, 10, 1)]);
        for x in 0..dim.0 {
            for y in 0..dim.1 {
                for z in 0..dim.2 {
                    config.fixed_cells.insert(Position(x, y, z), CellKind::Air);
                }
            }
        }
        let template = super::nor_scaffold::nor_template(
            &[(Position(1, 1, 1), inverted), (Position(7, 1, 1), false)],
            5,
            1,
            dim,
        )?;
        config.fixed_cells.extend(template);
        config
            .fixed_cells
            .insert(Position(1, 0, 1), CellKind::Switch(Direction::North));
        config
            .fixed_cells
            .insert(Position(7, 0, 1), CellKind::Switch(Direction::North));
        config.driving_outputs.insert("out".into());
        config
            .model_params
            .insert("case_rank_levels".into(), rsdsl::IValue::Int(8));
        config.stage_levels = 48;
        config.time_limit = Some(Duration::from_secs(20));
        let (outcome, stats) = placer.place(&config)?;
        assert!(
            matches!(outcome, ExactOutcome::Placed(_)),
            "inverted={inverted} {outcome:?} {stats:?}"
        );
        assert_eq!(stats.refinements, 0);
    }
    Ok(())
}

#[test]
fn nor_netlist_folds_or_nodes_into_gate_inputs() {
    let netlist = NorNetlist::from_logic_graph(&full_adder_graph("nor10")).unwrap();
    assert_eq!(netlist.input_names(), ["a", "b", "cin"]);
    assert_eq!(netlist.gates().count(), 10);
    assert!(netlist
        .gates()
        .all(|gate| netlist.nets[gate].gate_inputs.len() == 2));
    let values = netlist.net_values();
    let outputs = netlist.outputs.iter().cloned().collect::<BTreeMap<_, _>>();
    for case in 0..8usize {
        let ones = case.count_ones();
        assert_eq!(values[outputs["s"]][case], ones % 2 == 1);
        assert_eq!(values[outputs["cout"]][case], ones >= 2);
    }
}

#[test]
fn isolated_output_cones_preserve_truth_and_only_share_inputs() {
    let source =
        NorNetlist::from_logic_graph(&graph(&[("shared", "~(a|b)"), ("out", "~(shared|c)")]))
            .unwrap();
    let isolated = source.isolate_output_cones().unwrap();
    assert_eq!(source.input_names(), isolated.input_names());
    let before = source.net_values();
    let after = isolated.net_values();
    for ((name, old), (new_name, new)) in source.outputs.iter().zip(&isolated.outputs) {
        assert_eq!(name, new_name);
        assert_eq!(before[*old], after[*new]);
    }
    let cone = |root: NetId| {
        let mut seen = std::collections::BTreeSet::new();
        let mut stack = vec![root];
        while let Some(net) = stack.pop() {
            if seen.insert(net) {
                stack.extend(isolated.nets[net].gate_inputs.iter().copied());
            }
        }
        seen
    };
    let cones = isolated
        .outputs
        .iter()
        .map(|(_, root)| cone(*root))
        .collect::<Vec<_>>();
    for (i, left) in cones.iter().enumerate() {
        for right in &cones[i + 1..] {
            assert!(left
                .intersection(right)
                .all(|&net| matches!(isolated.nets[net].driver, NetDriver::Input(_))));
        }
    }
    assert!(isolated.gates().count() > source.gates().count());
    let mut sequential = source;
    sequential.state.push(sequential.outputs[0].1);
    assert!(sequential.isolate_output_cones().is_err());
}

/// The raw expression, the prepared graph, and the NOR netlist must compute
/// the same function, including operator chains with three operands.
#[test]
fn nor_netlist_keeps_every_operand_of_long_chains() {
    let cases: [(&str, fn(&BTreeMap<&str, bool>) -> bool); 4] = [
        ("a&b&c", |v| v["a"] && v["b"] && v["c"]),
        ("a|b|c", |v| v["a"] || v["b"] || v["c"]),
        ("a^b^c", |v| v["a"] ^ v["b"] ^ v["c"]),
        ("(~b&~c&a)|(b&c&a)", |v| v["a"] && (v["b"] == v["c"])),
    ];
    for (expr, expected) in cases {
        let raw = LogicGraph::from_assignments([("out".to_owned(), expr.to_owned())]).unwrap();
        let prepared = raw.clone().prepare_place().unwrap();
        let netlist = NorNetlist::from_logic_graph(&prepared).unwrap();
        let names = netlist.input_names();
        let values = netlist.net_values();
        let out = netlist
            .outputs
            .iter()
            .find(|(name, _)| name == "out")
            .unwrap()
            .1;
        let tables = [
            ("raw", raw.truth_table().unwrap()),
            ("prepared", prepared.truth_table().unwrap()),
        ];
        for case in 0..1usize << names.len() {
            let assignment = names
                .iter()
                .enumerate()
                .map(|(bit, name)| (name.as_str(), case & (1 << bit) != 0))
                .collect::<BTreeMap<_, _>>();
            let want = expected(&assignment);
            for (stage, table) in &tables {
                let index = table
                    .input_names
                    .iter()
                    .enumerate()
                    .fold(0, |index, (bit, name)| {
                        index | (usize::from(assignment[name.as_str()]) << bit)
                    });
                assert_eq!(
                    table.output_tables["out"][index], want,
                    "{expr}: {stage}, case {assignment:?}"
                );
            }
            assert_eq!(
                values[out][case], want,
                "{expr}: netlist, case {assignment:?}"
            );
        }
    }
}

/// Every order places every gate once, after its inputs; smallest-cone-first
/// finishes the small output before starting the larger one's private logic.
#[test]
fn gate_orders_are_topological_and_finish_small_cones_first() {
    let netlist =
        NorNetlist::from_logic_graph(&graph(&[("big", "a^b^c"), ("small", "~(a|b)")])).unwrap();
    let gates = netlist.gates().collect::<BTreeSet<_>>();
    for order in [
        GateOrder::NetIndex,
        GateOrder::SmallestConeFirst,
        GateOrder::MinLive,
    ] {
        let placed = construct::gate_order(&netlist, order);
        assert_eq!(placed.iter().copied().collect::<BTreeSet<_>>(), gates);
        assert_eq!(placed.len(), gates.len());
        for (index, &gate) in placed.iter().enumerate() {
            for input in &netlist.nets[gate].gate_inputs {
                if gates.contains(input) {
                    assert!(placed[..index].contains(input), "{order:?}");
                }
            }
        }
    }
    let placed = construct::gate_order(&netlist, GateOrder::SmallestConeFirst);
    let output = |name: &str| netlist.outputs.iter().find(|(n, _)| n == name).unwrap().1;
    // `small` is a single NOR gate, so it comes first.
    assert_eq!(placed[0], output("small"));
    assert_eq!(placed.last(), Some(&output("big")));
}

#[test]
fn exact_placer_builds_a_verified_inverter() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~a")])).unwrap();
    let mut config = ExactPlacerConfig::new(DimSize(1, 3, 2));
    config.time_limit = Some(Duration::from_secs(20));
    let placement = expect_placed(&placer, &config);
    assert_eq!(placement.placed.inputs.len(), 1);
    assert_eq!(placement.placed.outputs.len(), 1);
}

#[test]
fn exact_placer_builds_a_verified_nor_gate() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")])).unwrap();
    let mut config = ExactPlacerConfig::new(DimSize(1, 4, 2));
    config.time_limit = Some(Duration::from_secs(20));
    let placement = expect_placed(&placer, &config);
    let document = placement.rcell.to_string();
    let reparsed: crate::physical_cell::PhysicalCellDocument = document.parse().unwrap();
    let build = reparsed.build().unwrap();
    let verification = reparsed.verify(&build).unwrap();
    assert!(verification.failures.is_empty(), "{document}");
    config.no_fold = true;
    expect_placed(&placer, &config);
}

#[test]
fn exact_placer_proves_a_too_small_box_infeasible() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")])).unwrap();
    let config = ExactPlacerConfig::new(DimSize(1, 2, 1));
    let (outcome, _) = placer.place(&config).unwrap();
    assert!(matches!(outcome, ExactOutcome::Infeasible), "{outcome:?}");
}

#[test]
fn exact_placer_builds_a_verified_xor() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "a^b")])).unwrap();
    let mut config = ExactPlacerConfig::new(DimSize(2, 6, 4));
    // Solve times are heavy-tailed (1-60 s across seeds, see
    // compare_xor_folding and compare_xor_models); eight workers make a slow
    // draw less likely. Connecting dust to repeater outputs moved seed 1 from
    // 2 s to 36 s alone, past 60 s with the whole suite running.
    config.workers = 8;
    config.time_limit = Some(Duration::from_secs(120));
    expect_placed(&placer, &config);
}

#[test]
fn exact_placer_builds_verified_and_and_or_gates() {
    for expr in ["a&b", "a|b"] {
        let placer = ExactLocalPlacer::new(&graph(&[("out", expr)])).unwrap();
        let mut config = ExactPlacerConfig::new(DimSize(2, 4, 3));
        config.workers = 4;
        config.time_limit = Some(Duration::from_secs(60));
        expect_placed(&placer, &config);
    }
}

/// Seconds of per-step minimization; `0` turns it off, unset keeps the
/// default.
fn step_optimize_from_env(name: &str) -> Option<Duration> {
    match std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
    {
        Some(0) => None,
        Some(seconds) => Some(Duration::from_secs(seconds)),
        None => ConstructionConfig::default().step_optimize,
    }
}

/// Seconds of minimization after each slice-removal repair; `0` turns it
/// off, unset keeps the default.
fn repair_optimize_from_env(name: &str) -> Option<Duration> {
    match std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
    {
        Some(0) => None,
        Some(seconds) => Some(Duration::from_secs(seconds)),
        None => CompactionConfig::default().repair_optimize,
    }
}

/// Slice removals per compaction round; `0` means no cap, unset keeps the
/// default.
fn removals_per_round_from_env(name: &str) -> Option<usize> {
    match std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
    {
        Some(0) => None,
        Some(cap) => Some(cap),
        None => CompactionConfig::default().max_removals_per_round,
    }
}

/// `name=value,...` model params; values are `true`, `false` or integers.
fn model_params_from_env(name: &str) -> BTreeMap<String, rsdsl::IValue> {
    std::env::var(name)
        .unwrap_or_default()
        .split(',')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (key, value) = pair
                .split_once('=')
                .expect("model params look like name=value");
            let value = match value {
                "true" => rsdsl::IValue::Bool(true),
                "false" => rsdsl::IValue::Bool(false),
                number => rsdsl::IValue::Int(number.parse().expect("integer model param")),
            };
            (key.to_owned(), value)
        })
        .collect()
}

/// `index` selects `GateOrder::NetIndex`; anything else the default.
fn gate_order_from_env(name: &str) -> GateOrder {
    match std::env::var(name).as_deref() {
        Ok("index") => GateOrder::NetIndex,
        Ok("min-live") => GateOrder::MinLive,
        _ => GateOrder::SmallestConeFirst,
    }
}

/// With `CIRCUIT_CHAIN=<n>`, NORs of more than `n` signals are built in
/// stages on one support block (`NorNetlist::chain_wide_gates`).
fn chain_from_env(netlist: NorNetlist) -> eyre::Result<NorNetlist> {
    match std::env::var("CIRCUIT_CHAIN") {
        Ok(fan_in) => netlist.chain_wide_gates(fan_in.parse()?),
        Err(_) => Ok(netlist),
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// Measurement harness for the full adder. A passing run does not by itself
/// mean a layout was found: read the `EXACT_FA result` line.
///
/// Knobs: `EXACT_FA_DIM=2x14x10`, `EXACT_FA_GRAPH=nor9|nor10`,
/// `EXACT_FA_PINS=manual|free`, `EXACT_FA_SUM_FACE=1` (sum on the y-max face),
/// `EXACT_FA_WORKERS`, `EXACT_FA_SECONDS`, `EXACT_FA_RANKS`,
/// `EXACT_FA_MINIMIZE=1`, `EXACT_FA_WRITE=<path prefix>` (writes .rcell/.nbt).
#[test]
#[ignore = "exact full-adder measurement; run explicitly with --nocapture"]
fn diagnose_exact_full_adder() -> eyre::Result<()> {
    let dim_text = std::env::var("EXACT_FA_DIM").unwrap_or_else(|_| "2x14x10".to_owned());
    let parts = dim_text
        .split('x')
        .map(|part| part.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    eyre::ensure!(parts.len() == 3, "EXACT_FA_DIM must look like 2x14x10");
    let dim = DimSize(parts[0], parts[1], parts[2]);
    let variant = std::env::var("EXACT_FA_GRAPH").unwrap_or_else(|_| "nor9".to_owned());
    let pins = std::env::var("EXACT_FA_PINS").unwrap_or_else(|_| "manual".to_owned());
    let placer = ExactLocalPlacer::new(&full_adder_graph(&variant))?
        .with_name(format!("exact-full-adder-{}x{}x{}", dim.0, dim.1, dim.2));
    let mut config = ExactPlacerConfig::new(dim);
    config.workers = env_usize("EXACT_FA_WORKERS", 8);
    config.rank_levels = env_usize("EXACT_FA_RANKS", 32);
    config.time_limit = Some(Duration::from_secs(
        env_usize("EXACT_FA_SECONDS", 600) as u64
    ));
    if pins == "manual" {
        eyre::ensure!(
            dim.0 >= 2 && dim.1 >= 14 && dim.2 >= 6,
            "manual pins need 2x14x6 or larger"
        );
        config = config
            .with_input_site("a", Position(0, 0, 3), Direction::East)
            .with_input_site("b", Position(0, 0, 1), Direction::East)
            .with_input_site("cin", Position(0, dim.1 - 1, 5), Direction::East);
    }
    if std::env::var("EXACT_FA_SUM_FACE").as_deref() == Ok("1") {
        let face = (0..dim.2)
            .flat_map(|z| (0..dim.0).map(move |x| Position(x, dim.1 - 1, z)))
            .collect::<Vec<_>>();
        config = config.with_output_sites("s", face);
    }
    println!(
        "EXACT_FA config graph={variant} dim={dim:?} pins={pins} workers={} ranks={} gates={}",
        config.workers,
        config.rank_levels,
        placer.netlist().gates().count()
    );
    let placement = if std::env::var("EXACT_FA_MINIMIZE").as_deref() == Ok("1") {
        let (best, optimal, stats) = placer.place_minimizing_blocks(&config)?;
        println!("EXACT_FA stats {stats:?} proven_optimal={optimal}");
        best
    } else {
        let (outcome, stats) = placer.place(&config)?;
        println!("EXACT_FA stats {stats:?}");
        match outcome {
            ExactOutcome::Placed(placement) => Some(*placement),
            other => {
                println!("EXACT_FA result outcome={other:?}");
                None
            }
        }
    };
    if let Some(placement) = placement {
        println!(
            "EXACT_FA result placed blocks={} inputs={:?} outputs={:?}",
            placement.block_count, placement.placed.inputs, placement.placed.outputs
        );
        println!("{}", placement.rcell);
        if let Ok(prefix) = std::env::var("EXACT_FA_WRITE") {
            std::fs::write(format!("{prefix}.rcell"), placement.rcell.to_string())?;
            crate::nbt::NBTRoot::from(&placement.placed.world).save(format!("{prefix}.nbt"));
            println!("EXACT_FA wrote {prefix}.rcell and {prefix}.nbt");
        }
    }
    Ok(())
}

/// Prints the truth vector of every torch in the manual 2x14x10 cell, to see
/// which logic functions a dense hand layout actually uses.
#[test]
#[ignore = "analysis of the manual cell; run explicitly with --nocapture"]
fn analyze_manual_full_adder_torches() -> eyre::Result<()> {
    let source = include_str!("../../../../../test/full-adder-right-inputs-2x14x10.rcell");
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let build = document.build()?;
    let netlist = NorNetlist::from_logic_graph(&full_adder_graph("nor10"))?;
    let values = netlist.net_values();
    let names = ["a", "b", "cin"];
    let mut vectors = BTreeMap::<crate::world::position::Position, Vec<bool>>::new();
    for case in 0..8usize {
        let inputs = names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.to_string(), case & (1 << index) != 0))
            .collect();
        let simulation = document.simulate_case(&build, inputs, 0)?;
        for (position, block) in simulation.simulator.world().iter_block() {
            if block.kind.is_torch() {
                vectors
                    .entry(position)
                    .or_default()
                    .push(block.kind.is_powered());
            }
        }
    }
    for (position, vector) in vectors {
        let bits = vector
            .iter()
            .map(|&b| if b { '1' } else { '0' })
            .collect::<String>();
        let matches = (0..netlist.nets.len())
            .filter(|&net| values[net] == vector)
            .map(|net| netlist.nets[net].name.clone())
            .collect::<Vec<_>>();
        let complement = (0..netlist.nets.len())
            .filter(|&net| values[net].iter().zip(&vector).all(|(a, b)| a != b))
            .map(|net| format!("~{}", netlist.nets[net].name))
            .collect::<Vec<_>>();
        println!("torch {position:?} {bits} nets={matches:?} complements={complement:?}");
    }
    Ok(())
}

fn manual_kind(block: &crate::world::block::Block) -> CellKind {
    use crate::world::block::BlockKind;
    match block.kind {
        BlockKind::Air => CellKind::Air,
        BlockKind::Cobble { .. } => CellKind::Solid,
        BlockKind::Redstone { .. } => CellKind::Dust,
        BlockKind::Torch { .. } => CellKind::Torch(block.direction),
        BlockKind::Repeater { .. } => CellKind::Repeater(block.direction),
        BlockKind::Switch { .. } => CellKind::Switch(block.direction),
        other => panic!("unexpected block {other:?}"),
    }
}

/// Fixes every block of a verified hand-made cell and asks the solver to
/// complete the class, rank, and stage labels. If this is unsatisfiable, the
/// model rejects a known-good layout; the failed assumptions name the cells.
fn assert_model_accepts_rcell(
    source: &str,
    variant: &str,
    rank_levels: usize,
    stage_levels: usize,
) {
    assert_encoder_accepts_rcell(source, variant, rank_levels, stage_levels);
}

fn assert_encoder_accepts_rcell(
    source: &str,
    variant: &str,
    rank_levels: usize,
    stage_levels: usize,
) {
    use super::encode::{Encoding, TORCH_ATTACH};
    use super::solver::{SatSolver, SolveResult, StopSignal};
    let document: crate::physical_cell::PhysicalCellDocument = source.parse().unwrap();
    let build = document.build().unwrap();
    let netlist = NorNetlist::from_logic_graph(&full_adder_graph(variant)).unwrap();
    let mut config = ExactPlacerConfig::new(build.world.size);
    config.rank_levels = rank_levels;
    config.stage_levels = stage_levels;
    config.allow_unpowered_wires = true;
    for input in &document.inputs {
        config = config.with_input_site(
            input.name.clone(),
            input.position,
            build.world[input.position].direction,
        );
    }
    for output in &document.outputs {
        let name = if output.name == "sum" {
            "s"
        } else {
            output.name.as_str()
        };
        config = config.with_output_sites(name, [output.position]);
        // An output repeater that points out of the box drives the neighbor.
        if let CellKind::Repeater(direction) = manual_kind(&build.world[output.position]) {
            let out = output.position.walk(direction.inverse());
            if out.is_none_or(|out| !config.dim.bound_on(out)) {
                config.driving_outputs.insert(name.to_owned());
            }
        }
    }
    let encoding = Encoding::build(&netlist, &config).unwrap();
    let mut assumptions = Vec::new();
    let mut described = Vec::new();
    for cell in 0..encoding.geometry.len() {
        let position = encoding.geometry.position(cell);
        let kind = manual_kind(&build.world[position]);
        let lit = match kind {
            CellKind::Air => encoding.air[cell],
            CellKind::Solid => encoding.solid[cell],
            CellKind::Dust => encoding.dust[cell],
            CellKind::Torch(attach) => {
                let index = TORCH_ATTACH.iter().position(|&d| d == attach).unwrap();
                encoding.torch[cell][index]
            }
            CellKind::Repeater(direction) => {
                let index = super::encode::CARDINALS
                    .iter()
                    .position(|&d| d == direction)
                    .unwrap();
                encoding.repeater[cell][index]
            }
            CellKind::Switch(attach) => {
                encoding
                    .switches
                    .iter()
                    .find(|site| site.cell == cell && site.attach == attach)
                    .unwrap()
                    .lit
            }
        };
        assert!(
            !encoding.cnf.is_false(lit),
            "{position:?} {kind:?} is not encodable"
        );
        assumptions.push(lit);
        described.push((lit, position, kind));
    }
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&encoding.cnf);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: Some(std::time::Instant::now() + Duration::from_secs(120)),
        restart: None,
    };
    let result = solver.solve(&assumptions, &signal);
    if result == SolveResult::Unsat {
        let core = described
            .iter()
            .filter(|(lit, _, _)| solver.failed(*lit))
            .map(|(_, position, kind)| format!("{position:?}={kind:?}"))
            .collect::<Vec<_>>();
        // Localize further: fix blocks, then assume the simulator's power
        // values and report which (cell, case) values the model refuses.
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&encoding.cnf);
        for (lit, _, _) in &described {
            solver.add_clause(&[*lit]);
        }
        let names = ["a", "b", "cin"];
        let mut value_assumptions = Vec::new();
        for case in 0..8usize {
            let inputs = names
                .iter()
                .enumerate()
                .map(|(index, name)| (name.to_string(), case & (1 << index) != 0))
                .collect();
            let simulation = document.simulate_case(&build, inputs, 0).unwrap();
            for cell in 0..encoding.geometry.len() {
                let position = encoding.geometry.position(cell);
                let block = simulation.simulator.world()[position];
                if block.kind.is_air() || block.kind.is_switch() {
                    continue;
                }
                let powered = block.kind.is_powered();
                let lit = encoding.values[cell][case];
                value_assumptions.push((if powered { lit } else { -lit }, position, case, powered));
            }
        }
        let lits = value_assumptions
            .iter()
            .map(|(lit, ..)| *lit)
            .collect::<Vec<_>>();
        let second = solver.solve(&lits, &signal);
        // Third pass: relax soundness per relation to find the disagreeing rule.
        let mut relaxed_config = config.clone();
        relaxed_config.relax_soundness = true;
        let relaxed = Encoding::build(&netlist, &relaxed_config).unwrap();
        let mut relaxed_solver = SatSolver::new(1);
        relaxed_solver.add_cnf(&relaxed.cnf);
        for (lit, _, _) in &described {
            relaxed_solver.add_clause(&[*lit]);
        }
        for (lit, ..) in &value_assumptions {
            relaxed_solver.add_clause(&[*lit]);
        }
        let guards = relaxed.relaxations.clone();
        let coverage_guards = relaxed
            .coverage_relaxations
            .iter()
            .map(|(_, guard)| -*guard)
            .collect::<Vec<_>>();
        let mut all_guards = guards.iter().map(|guard| -*guard).collect::<Vec<_>>();
        all_guards.extend(coverage_guards.iter().copied());
        let third = relaxed_solver.solve(&all_guards, &signal);
        if third == SolveResult::Unsat {
            let uncovered = relaxed
                .coverage_relaxations
                .iter()
                .filter(|(_, guard)| relaxed_solver.failed(-*guard))
                .map(|(cell, _)| format!("{:?}", relaxed.geometry.position(*cell)))
                .collect::<Vec<_>>();
            eprintln!("coverage core: {uncovered:?}");
        }
        let relation_core = if third == SolveResult::Unsat {
            relaxed
                .relations
                .iter()
                .zip(&guards)
                .filter(|(_, guard)| relaxed_solver.failed(-**guard))
                .map(|(relation, _)| {
                    format!(
                        "{:?}->{:?} {:?}->{:?}",
                        relaxed.geometry.position(relation.source),
                        relaxed.geometry.position(relation.sink),
                        relation.source_kind,
                        relation.sink_kind
                    )
                })
                .collect::<Vec<_>>()
        } else {
            vec![format!("relaxed solve is {third:?}")]
        };
        eprintln!("relation core: {relation_core:?}");
        // Cells whose simulated function is outside the class vocabulary.
        let mut functions = BTreeMap::<crate::world::position::Position, u64>::new();
        for (_, position, case, powered) in &value_assumptions {
            *functions.entry(*position).or_default() |= u64::from(*powered) << case;
        }
        let outside = functions
            .iter()
            .filter(|(_, function)| {
                **function != 0
                    && !encoding
                        .classes
                        .iter()
                        .any(|class| class.function == **function)
            })
            .map(|(position, function)| format!("{position:?}={function:08b}"))
            .collect::<Vec<_>>();
        eprintln!("functions outside vocabulary: {outside:?}");
        let value_core = if second == SolveResult::Unsat {
            value_assumptions
                .iter()
                .filter(|(lit, ..)| solver.failed(*lit))
                .map(|(_, position, case, powered)| format!("{position:?}@{case}={powered}"))
                .collect::<Vec<_>>()
        } else {
            vec![format!("value assumptions are {second:?}")]
        };
        panic!("model rejects the manual layout; core cells: {core:?}; value core: {value_core:?}");
    }
    assert_eq!(result, SolveResult::Sat);
}

#[test]
fn model_accepts_manual_right_inputs_full_adder() {
    assert_model_accepts_rcell(
        include_str!("../../../../../test/full-adder-right-inputs-2x14x10.rcell"),
        "nor10",
        24,
        24,
    );
}

#[test]
fn model_accepts_other_manual_full_adders() {
    for source in [
        include_str!("../../../../../test/full-adder-2x13x9.rcell"),
        include_str!("../../../../../test/full-adder-2x17x10.rcell"),
    ] {
        assert_model_accepts_rcell(source, "nor9", 24, 24);
    }
    // A layout the exact placer compacted with the since-removed hand-written
    // encoder. (The generated 2x13x7 cell is not checked here: it has a
    // repeater pointing out of the box, legal only with the whole max-Y face
    // as sum sites.)
    assert_model_accepts_rcell(
        include_str!("../../../../../test/full-adder-right-inputs-compacted-2x10x10.rcell"),
        "nor10",
        24,
        24,
    );
    // `full-adder-2x20x20.rcell` is intentionally absent: its carry-out support
    // ORs n1 and n5 through one dust cell that carries power in opposite
    // directions depending on the input case. A single rank per cell cannot
    // order that bridge (see docs/exact_local_placer.md, "Limitations").
}

#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn measure_exact_xor_modes() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "a^b")])).unwrap();
    for (ranks, stages) in [(24, 12), (0, 12), (24, 0), (0, 0)] {
        let mut config = ExactPlacerConfig::new(DimSize(2, 6, 4));
        config.workers = 4;
        config.rank_levels = ranks;
        config.stage_levels = stages;
        config.time_limit = Some(Duration::from_secs(60));
        let (outcome, stats) = placer.place(&config).unwrap();
        println!(
            "XOR ranks={ranks} stages={stages} placed={} solve={:?} loops={} feedback={} rejections={} vars={} clauses={}",
            matches!(outcome, ExactOutcome::Placed(_)),
            stats.solve_time,
            stats.loop_formulas,
            stats.feedback_cuts,
            stats.refinements,
            stats.variables,
            stats.clauses
        );
    }
}

/// How hard is routing alone? Fix the manual cell's torches (position, side,
/// and optionally signal class) and let the solver choose everything else.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn measure_routing_with_manual_torches() {
    use super::encode::{Encoding, TORCH_ATTACH};
    use super::solver::{SatSolver, SolveResult, StopSignal};
    let source = include_str!("../../../../../test/full-adder-right-inputs-2x14x10.rcell");
    let document: crate::physical_cell::PhysicalCellDocument = source.parse().unwrap();
    let build = document.build().unwrap();
    let netlist = NorNetlist::from_logic_graph(&full_adder_graph("nor10")).unwrap();
    let mut config = ExactPlacerConfig::new(build.world.size);
    for input in &document.inputs {
        config = config.with_input_site(input.name.clone(), input.position, Direction::East);
    }
    let encoding = Encoding::build(&netlist, &config).unwrap();
    let fix_classes = std::env::var("FIX_CLASSES").as_deref() == Ok("1");
    let mut assumptions = Vec::new();
    let names = ["a", "b", "cin"];
    let mut functions = BTreeMap::<crate::world::position::Position, u64>::new();
    for case in 0..8usize {
        let inputs = names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.to_string(), case & (1 << index) != 0))
            .collect();
        let simulation = document.simulate_case(&build, inputs, 0).unwrap();
        for (position, block) in simulation.simulator.world().iter_block() {
            if block.kind.is_torch() {
                *functions.entry(position).or_default() |=
                    u64::from(block.kind.is_powered()) << case;
            }
        }
    }
    for (position, function) in &functions {
        let cell = encoding.geometry.index(*position);
        let attach = build.world[*position].direction;
        let slot = TORCH_ATTACH.iter().position(|&d| d == attach).unwrap();
        assumptions.push(encoding.torch[cell][slot]);
        if fix_classes {
            let class = encoding
                .classes
                .iter()
                .position(|class| class.function == *function)
                .unwrap();
            assumptions.push(encoding.class_lits[cell][class]);
        }
    }
    // No other torches anywhere.
    for cell in 0..encoding.geometry.len() {
        if !functions.contains_key(&encoding.geometry.position(cell)) {
            for &torch in &encoding.torch[cell] {
                if !encoding.cnf.is_false(torch) {
                    assumptions.push(-torch);
                }
            }
        }
    }
    let workers = 8;
    let started = std::time::Instant::now();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let results = std::thread::scope(|scope| {
        (0..workers)
            .map(|worker| {
                let encoding = &encoding;
                let assumptions = &assumptions;
                let stop = &stop;
                scope.spawn(move || {
                    let mut solver = SatSolver::new(1 + worker as u32 * 7919);
                    solver.set_option("phase", i32::from(worker % 2 == 1));
                    solver.add_cnf(&encoding.cnf);
                    let signal = StopSignal {
                        stop,
                        deadline: Some(std::time::Instant::now() + Duration::from_secs(300)),
                        restart: None,
                    };
                    let result = solver.solve(assumptions, &signal);
                    if result != SolveResult::Interrupted {
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    result
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>()
    });
    println!(
        "ROUTING fix_classes={fix_classes} torches={} results={results:?} elapsed={:?}",
        functions.len(),
        started.elapsed()
    );
}

#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn measure_xnor_core_stage() {
    let mut core = LogicGraph::from_assignments(
        [
            ("n1", "~(a|b)"),
            ("n2", "~(a|n1)"),
            ("n3", "~(b|n1)"),
            ("n4", "~(n2|n3)"),
        ]
        .into_iter()
        .map(|(name, expr)| (name.to_owned(), expr.to_owned())),
    )
    .unwrap()
    .prepare_place()
    .unwrap();
    core.graph.remove_output("n2");
    core.graph.remove_output("n3");
    let placer = ExactLocalPlacer::new(&core).unwrap();
    let length = env_usize("CORE_LENGTH", 7);
    let height = env_usize("CORE_HEIGHT", 10);
    let dim = DimSize(2, length, height);
    let face = (0..height)
        .flat_map(|z| (0..2).map(move |x| Position(x, length - 1, z)))
        .collect::<Vec<_>>();
    let mut config = ExactPlacerConfig::new(dim);
    if std::env::var("CORE_PINS").as_deref() != Ok("free") {
        config = config
            .with_input_site("a", Position(0, 0, 3), Direction::East)
            .with_input_site("b", Position(0, 0, 1), Direction::East);
    }
    if std::env::var("CORE_FACE").as_deref() != Ok("0") {
        config = config
            .with_output_sites("n4", face.clone())
            .with_output_sites("n1", face);
    }
    config.workers = env_usize("CORE_WORKERS", 8);
    config.rank_levels = env_usize("CORE_RANKS", 24);
    config.stage_levels = env_usize("CORE_STAGES", 12);
    config.seed = env_usize("CORE_SEED", 1) as u32;
    config.time_limit = Some(Duration::from_secs(env_usize("CORE_SECONDS", 120) as u64));
    let (outcome, stats) = placer.place(&config).unwrap();
    println!(
        "CORE length={length} height={height} placed={} solve={:?} vars={} clauses={}",
        matches!(outcome, ExactOutcome::Placed(_)),
        stats.solve_time,
        stats.variables,
        stats.clauses
    );
    if let ExactOutcome::Placed(placement) = outcome {
        println!("{}", placement.rcell);
    }
}

/// Stage-two difficulty in the ideal case: keep the manual cell's blocks with
/// `y < SPLIT_Y` and let the solver complete the rest of the box.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn measure_completion_after_manual_prefix() {
    use super::encode::{Encoding, CARDINALS, TORCH_ATTACH};
    use super::solver::{SatSolver, SolveResult, StopSignal};
    let source = include_str!("../../../../../test/full-adder-right-inputs-2x14x10.rcell");
    let document: crate::physical_cell::PhysicalCellDocument = source.parse().unwrap();
    let build = document.build().unwrap();
    let netlist = NorNetlist::from_logic_graph(&full_adder_graph("nor10")).unwrap();
    let split = env_usize("SPLIT_Y", 7);
    let mut config = ExactPlacerConfig::new(build.world.size);
    for input in &document.inputs {
        config = config.with_input_site(input.name.clone(), input.position, Direction::East);
    }
    if std::env::var("SUM_FACE").as_deref() == Ok("1") {
        let face = (0..10)
            .flat_map(|z| (0..2).map(move |x| Position(x, 13, z)))
            .collect::<Vec<_>>();
        config = config.with_output_sites("s", face);
    }
    let encoding = Encoding::build(&netlist, &config).unwrap();
    let mut assumptions = Vec::new();
    for cell in 0..encoding.geometry.len() {
        let position = encoding.geometry.position(cell);
        if position.1 >= split {
            continue;
        }
        let lit = match manual_kind(&build.world[position]) {
            CellKind::Air => encoding.air[cell],
            CellKind::Solid => encoding.solid[cell],
            CellKind::Dust => encoding.dust[cell],
            CellKind::Torch(attach) => {
                encoding.torch[cell][TORCH_ATTACH.iter().position(|&d| d == attach).unwrap()]
            }
            CellKind::Repeater(direction) => {
                encoding.repeater[cell][CARDINALS.iter().position(|&d| d == direction).unwrap()]
            }
            CellKind::Switch(attach) => {
                encoding
                    .switches
                    .iter()
                    .find(|site| site.cell == cell && site.attach == attach)
                    .unwrap()
                    .lit
            }
        };
        assumptions.push(lit);
    }
    if let Ok(path) = std::env::var("DUMP") {
        write_dimacs(&encoding, &assumptions, &path);
        println!("COMPLETION dumped {path}");
        return;
    }
    let workers = env_usize("WORKERS", 8);
    let seconds = env_usize("SECONDS", 300) as u64;
    let started = std::time::Instant::now();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let results = std::thread::scope(|scope| {
        (0..workers)
            .map(|worker| {
                let encoding = &encoding;
                let assumptions = &assumptions;
                let stop = &stop;
                scope.spawn(move || {
                    let mut solver = SatSolver::new(1 + worker as u32 * 7919);
                    solver.set_option("phase", i32::from(worker % 2 == 1));
                    solver.add_cnf(&encoding.cnf);
                    let signal = StopSignal {
                        stop,
                        deadline: Some(std::time::Instant::now() + Duration::from_secs(seconds)),
                        restart: None,
                    };
                    let result = solver.solve(assumptions, &signal);
                    if result != SolveResult::Interrupted {
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    result
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>()
    });
    println!(
        "COMPLETION split_y={split} fixed={} results={results:?} elapsed={:?}",
        assumptions.len(),
        started.elapsed()
    );
}

fn write_dimacs(encoding: &super::encode::Encoding, units: &[i32], path: &str) {
    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let clauses = encoding.cnf.clause_count() + units.len();
    writeln!(out, "p cnf {} {}", encoding.cnf.num_vars(), clauses).unwrap();
    let mut line = Vec::new();
    for &lit in encoding.cnf.literals() {
        if lit == 0 {
            line.push("0".to_owned());
            writeln!(out, "{}", line.join(" ")).unwrap();
            line.clear();
        } else {
            line.push(lit.to_string());
        }
    }
    for unit in units {
        writeln!(out, "{unit} 0").unwrap();
    }
}

/// Writes the whole 2x14x10 manual-pin problem as DIMACS for external solvers.
#[test]
#[ignore = "export; run explicitly"]
fn export_full_adder_dimacs() {
    use super::encode::Encoding;
    let netlist = NorNetlist::from_logic_graph(&full_adder_graph("nor10")).unwrap();
    let config = ExactPlacerConfig::new(DimSize(2, 14, 10))
        .with_input_site("a", Position(0, 0, 3), Direction::East)
        .with_input_site("b", Position(0, 0, 1), Direction::East)
        .with_input_site("cin", Position(0, 13, 5), Direction::East);
    let encoding = Encoding::build(&netlist, &config).unwrap();
    write_dimacs(&encoding, &[], &std::env::var("DUMP").unwrap());
}

#[test]
fn compaction_shrinks_a_loose_nor_and_keeps_it_verified() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")])).unwrap();
    let mut config = ExactPlacerConfig::new(DimSize(2, 6, 4));
    config.workers = 4;
    config.time_limit = Some(Duration::from_secs(60));
    let loose = expect_placed(&placer, &config);
    let layout = ExactLayout::from_placement(config.dim, &loose);
    let compaction = CompactionConfig {
        workers: 4,
        attempt_time_limit: Duration::from_secs(10),
        time_limit: Some(Duration::from_secs(60)),
        ..Default::default()
    };
    let (compacted, placement, report) = placer.compact(layout, &compaction).unwrap();
    println!(
        "compaction {:?} -> {:?} {report:?}",
        config.dim, compacted.dim
    );
    let placement = placement.expect("at least one slice can be removed from a loose box");
    assert!(compacted.dim.1 * compacted.dim.2 < config.dim.1 * config.dim.2);
    let document = placement.rcell.to_string();
    let reparsed: crate::physical_cell::PhysicalCellDocument = document.parse().unwrap();
    let build = reparsed.build().unwrap();
    assert!(
        reparsed.verify(&build).unwrap().failures.is_empty(),
        "{document}"
    );
}

/// Construct-then-compact pipeline for the full adder with the requested
/// interface: both operands on the Y-min face, sum on the Y-max face.
///
/// Knobs: `PIPE_HEIGHT`, `PIPE_WINDOW`, `PIPE_STEP_SECONDS`,
/// `PIPE_COMPACT_SECONDS`, `PIPE_WRITE=<path prefix>`.
#[test]
#[ignore = "full-adder pipeline measurement; run explicitly with --nocapture"]
fn diagnose_full_adder_construct_and_compact() -> eyre::Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();
    let placer = ExactLocalPlacer::new(&full_adder_graph("nor9"))?.with_name("exact-full-adder");
    let input_policies = [
        ("a".to_owned(), InputPolicy::MinYFace),
        ("b".to_owned(), InputPolicy::MinYFace),
    ]
    .into_iter()
    .collect::<BTreeMap<_, _>>();
    let output_policies = [("s".to_owned(), OutputPolicy::MaxYFace)]
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let construction = ConstructionConfig {
        height: env_usize("PIPE_HEIGHT", 10),
        window: env_usize("PIPE_WINDOW", 2),
        max_window: env_usize("PIPE_MAX_WINDOW", 4),
        step_time_limit: Duration::from_secs(env_usize("PIPE_STEP_SECONDS", 60) as u64),
        workers: env_usize("PIPE_WORKERS", 8),
        seed: env_usize("PIPE_SEED", 1) as u32,
        rank_levels: env_usize("PIPE_RANKS", 24),
        input_policies,
        output_policies: output_policies.clone(),
        max_overlap: env_usize("PIPE_MAX_OVERLAP", 1),
        block_seam: std::env::var("PIPE_BLOCK_SEAM").as_deref() == Ok("1"),
        max_restarts: env_usize("PIPE_RESTARTS", 7),
        max_backtracks: env_usize("PIPE_BACKTRACKS", 0),
        gate_order: gate_order_from_env("PIPE_ORDER"),
        early_outputs: std::env::var("PIPE_EARLY_OUTPUTS").as_deref() != Ok("0"),
        given_frozen_signals: std::env::var("PIPE_GIVEN").as_deref() != Ok("0"),
        step_optimize: step_optimize_from_env("PIPE_STEP_OPTIMIZE"),
        no_fold: std::env::var("PIPE_FOLD").as_deref() == Ok("0"),
        model_params: model_params_from_env("PIPE_MODEL_PARAMS"),
        ..Default::default()
    };
    let (layout, placement, report) = placer.construct(&construction)?;
    println!(
        "PIPE constructed dim={:?} blocks={} seed={} restarts={:?} steps={:?} elapsed={:?}",
        layout.dim,
        placement.block_count,
        report.seed,
        report
            .restarts
            .iter()
            .map(|(seed, _)| *seed)
            .collect::<Vec<_>>(),
        report.steps,
        report.elapsed
    );
    if let Ok(prefix) = std::env::var("PIPE_WRITE") {
        std::fs::write(format!("{prefix}-loose.rcell"), placement.rcell.to_string())?;
    }
    let compaction = CompactionConfig {
        workers: env_usize("PIPE_WORKERS", 8),
        attempt_time_limit: Duration::from_secs(env_usize("PIPE_ATTEMPT_SECONDS", 20) as u64),
        seed: env_usize("PIPE_SEED", 1) as u32,
        rank_levels: env_usize("PIPE_RANKS", 24),
        window_radius: env_usize("PIPE_RADIUS", 1),
        time_limit: Some(Duration::from_secs(
            env_usize("PIPE_COMPACT_SECONDS", 1800) as u64
        )),
        output_policies,
        repair_optimize: repair_optimize_from_env("PIPE_REPAIR_OPTIMIZE"),
        max_removals_per_round: removals_per_round_from_env("PIPE_REMOVALS_PER_ROUND"),
        ..Default::default()
    };
    let (compacted, best, report) = placer.compact(layout, &compaction)?;
    println!(
        "PIPE compacted dim={:?} removed={:?} attempts={} elapsed={:?}",
        compacted.dim, report.removed, report.attempts, report.elapsed
    );
    let final_placement = best.unwrap_or(placement);
    println!(
        "PIPE result blocks={} inputs={:?} outputs={:?}",
        final_placement.block_count, final_placement.placed.inputs, final_placement.placed.outputs
    );
    println!("{}", final_placement.rcell);
    if let Ok(prefix) = std::env::var("PIPE_WRITE") {
        std::fs::write(format!("{prefix}.rcell"), final_placement.rcell.to_string())?;
        crate::nbt::NBTRoot::from(&final_placement.placed.world).save(format!("{prefix}.nbt"));
    }
    Ok(())
}

/// Compacts an existing full-adder RCELL (generated or hand-made) further.
/// Knobs: `RECOMPACT_SOURCE=<rcell path>`, `RECOMPACT_WRITE=<path prefix>`,
/// `RECOMPACT_CIRCUIT=<name>` (another `circuit_graph` circuit instead of the
/// full adder), `RECOMPACT_SEQ=<name>` (a `sequential_netlist` cell),
/// `RECOMPACT_SECONDS`, `RECOMPACT_WORKERS`, `RECOMPACT_RADIUS`,
/// `RECOMPACT_ATTEMPT_SECONDS`, `RECOMPACT_CONTINUE=0` (restart each
/// block-reduction pass after a gain), `RECOMPACT_ROUNDS=0`,
/// `RECOMPACT_REDUCTION_AXES=1` (Y windows only), `RECOMPACT_GIVEN=0` (no
/// given signals outside the window), `RECOMPACT_CORE=1` (core-guided
/// slice removal).
#[test]
#[ignore = "full-adder recompaction measurement; run explicitly with --nocapture"]
fn recompact_full_adder_rcell() -> eyre::Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();
    let path = std::env::var("RECOMPACT_SOURCE")?;
    let document: crate::physical_cell::PhysicalCellDocument =
        std::fs::read_to_string(&path)?.parse()?;
    let mut layout = ExactLayout::from_rcell(&document)?;
    // Another circuit's cell keeps its own output names and has no face policy.
    let circuit = std::env::var("RECOMPACT_CIRCUIT").ok();
    if circuit.is_none() && std::env::var("RECOMPACT_SEQ").is_err() {
        for (name, _) in layout.outputs.iter_mut() {
            if name == "sum" {
                *name = "s".to_owned();
            }
        }
    }
    // `RECOMPACT_SEQ=<name>`: a sequential cell (`sequential_netlist`).
    let sequential = std::env::var("RECOMPACT_SEQ").ok();
    let placer = match (&sequential, &circuit) {
        (Some(name), _) => {
            ExactLocalPlacer::from_netlist(NorNetlist::from_text(sequential_netlist(name)?)?)
        }
        (None, Some(circuit)) => ExactLocalPlacer::new(&circuit_graph(circuit)?)?,
        (None, None) => ExactLocalPlacer::new(&full_adder_graph("nor9"))?,
    }
    .with_name(format!(
        "exact-{}",
        sequential
            .as_deref()
            .or(circuit.as_deref())
            .unwrap_or("full-adder")
    ));
    let compaction = CompactionConfig {
        workers: env_usize("RECOMPACT_WORKERS", 8),
        window_radius: 1,
        max_window_radius: env_usize("RECOMPACT_RADIUS", 2),
        attempt_time_limit: Duration::from_secs(env_usize("RECOMPACT_ATTEMPT_SECONDS", 20) as u64),
        time_limit: Some(Duration::from_secs(
            env_usize("RECOMPACT_SECONDS", 1200) as u64
        )),
        output_policies: match circuit.as_ref().or(sequential.as_ref()) {
            Some(_) => BTreeMap::new(),
            None => [("s".to_owned(), OutputPolicy::MaxYFace)]
                .into_iter()
                .collect(),
        },
        continue_after_gain: std::env::var("RECOMPACT_CONTINUE").as_deref() != Ok("0"),
        given_outside_signals: std::env::var("RECOMPACT_GIVEN").as_deref() != Ok("0"),
        repair_optimize: repair_optimize_from_env("RECOMPACT_REPAIR_OPTIMIZE"),
        max_removals_per_round: removals_per_round_from_env("RECOMPACT_REMOVALS_PER_ROUND"),
        repeat_rounds: std::env::var("RECOMPACT_ROUNDS").as_deref() != Ok("0"),
        core_guided: std::env::var("RECOMPACT_CORE").as_deref() == Ok("1"),
        core_shell: std::env::var("RECOMPACT_CORE_SHELL")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2),
        core_max_freed: std::env::var("RECOMPACT_CORE_MAX_FREED")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(20),
        reduction_axes: match std::env::var("RECOMPACT_REDUCTION_AXES").as_deref() {
            Ok("1") => vec![1],
            _ => vec![1, 2],
        },
        ..Default::default()
    };
    println!(
        "RECOMPACT start dim={:?} cells={}",
        layout.dim,
        layout.cells.len()
    );
    let (compacted, best, report) = placer.compact(layout, &compaction)?;
    print_attempt_times("RECOMPACT", &report);
    println!(
        "RECOMPACT done dim={:?} cells={} removed={:?} reductions={} attempts={} elapsed={:?}",
        compacted.dim,
        compacted.cells.len(),
        report.removed,
        report.block_reductions,
        report.attempts,
        report.elapsed
    );
    if let (Some(placement), Ok(prefix)) = (best, std::env::var("RECOMPACT_WRITE")) {
        std::fs::write(format!("{prefix}.rcell"), placement.rcell.to_string())?;
        crate::nbt::NBTRoot::from(&placement.placed.world).save(format!("{prefix}.nbt"));
        std::fs::write(
            format!("{prefix}.outputs.json"),
            serde_json::to_string_pretty(&placement.rcell.interface_json())?,
        )?;
        println!(
            "RECOMPACT wrote {prefix}.rcell blocks={}",
            placement.block_count
        );
    }
    Ok(())
}

/// Writes the CaDiCaL input for a tiny inverter as DIMACS.
/// `DUMP=<path>`, `COMMENTS=none|legend|explained` (default `explained`).
#[test]
#[ignore = "export; run explicitly with DUMP=<path>"]
fn export_inverter_dimacs() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~a")]))
        .unwrap()
        .with_name("inverter");
    let config = ExactPlacerConfig::new(DimSize(1, 3, 2));
    let comments = match std::env::var("COMMENTS").as_deref() {
        Ok("none") => DimacsComments::None,
        Ok("legend") => DimacsComments::Legend,
        _ => DimacsComments::Explained,
    };
    placer
        .write_dimacs(&config, std::env::var("DUMP").unwrap(), comments)
        .unwrap();
}

#[test]
fn dimacs_comment_levels_only_add_comment_lines() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~a")])).unwrap();
    let config = ExactPlacerConfig::new(DimSize(1, 3, 2));
    let directory = std::env::temp_dir().join(format!("exact-dimacs-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let mut formulas = Vec::new();
    for (level, comments) in [
        ("none", DimacsComments::None),
        ("legend", DimacsComments::Legend),
        ("explained", DimacsComments::Explained),
    ] {
        let path = directory.join(format!("{level}.cnf"));
        placer.write_dimacs(&config, &path, comments).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let comment_lines = text.lines().filter(|line| line.starts_with('c')).count();
        let formula = text
            .lines()
            .filter(|line| !line.starts_with('c'))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        formulas.push((comments, comment_lines, formula));
    }
    std::fs::remove_dir_all(&directory).unwrap();
    assert_eq!(formulas[0].1, 0);
    assert!(formulas[1].1 > 0 && formulas[2].1 > formulas[1].1);
    assert!(formulas[0].2[0].starts_with("p cnf "));
    assert!(formulas
        .iter()
        .all(|(_, _, formula)| *formula == formulas[0].2));
}

/// Encode time of one compaction window of the 2x8x8 full adder (Y slices
/// 3..6 free, the rest fixed with given signals, optimizing), the shape of
/// every block-reduction attempt:
/// `cargo test --release --lib measure_window_encoding -- --ignored --nocapture`.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn measure_window_encoding() {
    let source = include_str!("../../../../../test/full-adder-exact-optimized-2x8x8.rcell");
    let document: crate::physical_cell::PhysicalCellDocument = source.parse().unwrap();
    let mut layout = ExactLayout::from_rcell(&document).unwrap();
    for (name, _) in layout.outputs.iter_mut() {
        if name == "sum" {
            *name = "s".to_owned();
        }
    }
    let placer = ExactLocalPlacer::new(&full_adder_graph("nor9")).unwrap();
    let compaction = CompactionConfig {
        output_policies: [("s".to_owned(), OutputPolicy::MaxYFace)]
            .into_iter()
            .collect(),
        given_outside_signals: std::env::var("ENCODE_GIVEN").as_deref() != Ok("0"),
        ..Default::default()
    };
    if compaction.given_outside_signals {
        placer.read_signals(&mut layout, &compaction);
        assert!(!layout.signals.is_empty());
    }
    let limit = layout.cells.len() - 1;
    let mut config = placer
        .window_config(&layout, 1, (3, 6), Some(limit), &compaction)
        .unwrap();
    config.optimize = true;
    let rounds = env_usize("ENCODE_ROUNDS", 20) as u32;
    let started = std::time::Instant::now();
    let mut encoding = None;
    for _ in 0..rounds {
        encoding = Some(Encoding::build(placer.netlist(), &config).unwrap());
    }
    let elapsed = started.elapsed() / rounds;
    let encoding = encoding.unwrap();
    if let (Some(program), true) = (&encoding.program, std::env::var("ENCODE_RULES").is_ok()) {
        let mut stats = program.rule_stats();
        stats.sort_by_key(|(_, clauses, _)| std::cmp::Reverse(*clauses));
        for (rule, clauses, time) in stats {
            println!("  RULE {time:>8.2?} {clauses:>8} {rule}");
        }
    }
    println!(
        "ENCODE window 2x8x8 y=3..6 given={} vars={} clauses={} literals={} time={elapsed:?}",
        compaction.given_outside_signals,
        encoding.cnf.num_vars(),
        encoding.cnf.clause_count(),
        encoding.cnf.literals().len() - encoding.cnf.clause_count(),
    );
}

/// Optimizes block-reduction windows of the 2x8x8 full adder with and
/// without folding fixed cells, each for `WINDOW_SECONDS` (5), and prints the
/// cost reached: does a smaller CNF change how far a short optimize gets?
/// `cargo test --release --lib compare_window_folding -- --ignored --nocapture`.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn compare_window_folding() {
    // `WINDOW_SOURCE=<rcell>` should be a loose layout (a construction
    // result): windows of an optimized cell have nothing left to gain.
    let source = match std::env::var("WINDOW_SOURCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => {
            include_str!("../../../../../test/full-adder-exact-optimized-2x8x8.rcell").to_owned()
        }
    };
    let document: crate::physical_cell::PhysicalCellDocument = source.parse().unwrap();
    let mut layout = ExactLayout::from_rcell(&document).unwrap();
    for (name, _) in layout.outputs.iter_mut() {
        if name == "sum" {
            *name = "s".to_owned();
        }
    }
    let placer = ExactLocalPlacer::new(&full_adder_graph("nor9")).unwrap();
    let compaction = CompactionConfig {
        output_policies: [("s".to_owned(), OutputPolicy::MaxYFace)]
            .into_iter()
            .collect(),
        ..Default::default()
    };
    placer.read_signals(&mut layout, &compaction);
    let seconds = env_usize("WINDOW_SECONDS", 5) as u64;
    let step = env_usize("WINDOW_STEP", 1);
    for fold in [true, false] {
        let mut costs = Vec::new();
        for low in (0..layout.dim.1.saturating_sub(2)).step_by(step) {
            let mut config = placer
                .window_config(&layout, 1, (low, low + 3), None, &compaction)
                .unwrap();
            config.optimize = true;
            config.time_limit = Some(Duration::from_secs(seconds));
            config.no_fold = !fold;
            let started = std::time::Instant::now();
            let (outcome, stats) = placer.place(&config).unwrap();
            let solved = matches!(outcome, ExactOutcome::Placed(_));
            costs.push(format!(
                "y{low}:{}{}@{:.1}s",
                stats.cost.map_or("-".to_owned(), |c| c.to_string()),
                if stats.optimal {
                    "*"
                } else if solved {
                    ""
                } else {
                    "?"
                },
                started.elapsed().as_secs_f64()
            ));
        }
        println!("FOLD fold={fold} {}", costs.join(" "));
    }
}

/// Placement time of XOR 2x6x4 (4 workers, 60 s) over `FOLD_SEEDS` (6) base
/// seeds, with automatic folding and with the original grounding order: the
/// order change alone shifts each run, so compare the distributions.
/// `cargo test --release --lib compare_xor_folding -- --ignored --nocapture`.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn compare_xor_folding() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "a^b")])).unwrap();
    let seeds = env_usize("FOLD_SEEDS", 6) as u32;
    for fold in [true, false] {
        let mut times = Vec::new();
        for seed in 1..=seeds {
            let mut config = ExactPlacerConfig::new(DimSize(2, 6, 4));
            config.workers = env_usize("FOLD_WORKERS", 4);
            config.seed = seed;
            config.time_limit = Some(Duration::from_secs(60));
            config.no_fold = !fold;
            let started = std::time::Instant::now();
            let (outcome, _) = placer.place(&config).unwrap();
            let ok = matches!(outcome, ExactOutcome::Placed(_));
            times.push(format!(
                "{}{:.1}",
                if ok { "" } else { "!" },
                started.elapsed().as_secs_f64()
            ));
        }
        println!("XORFOLD fold={fold} {}", times.join(" "));
    }
}

/// Prints a hash of the CNF for a few fixed problems, to check that a
/// grounder change keeps the solver's input identical:
/// `cargo test --release --lib print_cnf_hashes -- --ignored --nocapture`.
#[test]
#[ignore = "diagnostic; run explicitly with --nocapture"]
fn print_cnf_hashes() {
    use std::hash::{Hash, Hasher};
    for (name, graph, dim) in [
        ("xor 2x6x4", graph(&[("out", "a^b")]), DimSize(2, 6, 4)),
        ("nor 1x5x2", graph(&[("out", "~(a|b)")]), DimSize(1, 5, 2)),
        (
            "full adder 2x14x10",
            full_adder_graph("nor9"),
            DimSize(2, 14, 10),
        ),
    ] {
        let netlist = NorNetlist::from_logic_graph(&graph).unwrap();
        let encoding = Encoding::build(&netlist, &ExactPlacerConfig::new(dim)).unwrap();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        encoding.cnf.literals().hash(&mut hasher);
        println!(
            "CNFHASH {name} {:016x} vars={}",
            hasher.finish(),
            encoding.cnf.num_vars()
        );
    }
}

/// Formula sizes and encode times of the grounded model:
/// `cargo test --release --lib measure_encoders -- --ignored --nocapture`.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn measure_encoders() {
    let cases = [
        ("inverter 1x3x2", graph(&[("out", "~a")]), DimSize(1, 3, 2)),
        ("xor 2x6x4", graph(&[("out", "a^b")]), DimSize(2, 6, 4)),
        (
            "full adder 2x14x10",
            full_adder_graph("nor9"),
            DimSize(2, 14, 10),
        ),
    ];
    let only = std::env::var("ENCODE_CASE").ok();
    for (name, graph, dim) in cases {
        if only.as_deref().is_some_and(|only| !name.starts_with(only)) {
            continue;
        }
        let netlist = NorNetlist::from_logic_graph(&graph).unwrap();
        let config = ExactPlacerConfig::new(dim);
        let rounds = env_usize("ENCODE_ROUNDS", 5) as u32;
        let started = std::time::Instant::now();
        let mut encoding = None;
        for _ in 0..rounds {
            encoding = Some(Encoding::build(&netlist, &config).unwrap());
        }
        let elapsed = started.elapsed() / rounds;
        let encoding = encoding.unwrap();
        let started = std::time::Instant::now();
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&encoding.cnf);
        let load = started.elapsed();
        drop(solver);
        if let Some(program) = &encoding.program {
            if std::env::var("ENCODE_RULES").is_ok() {
                // Stats belong to the last encoding only, not to all rounds.
                for (rule, clauses, time) in program.rule_stats() {
                    println!("  RULE {time:>8.2?} {clauses:>8} {rule}");
                }
            }
        }
        println!(
            "ENCODE {name} vars={} clauses={} literals={} relations={} time={elapsed:?} load={load:?}",
            encoding.cnf.num_vars(),
            encoding.cnf.clause_count(),
            encoding.cnf.literals().len() - encoding.cnf.clause_count(),
            encoding.relations.len(),
        );
    }
}

/// Model params and replacement model files change the constraints without
/// touching Rust or the CNF.
#[test]
fn model_params_and_files_change_the_constraints() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")])).unwrap();
    let mut config = ExactPlacerConfig::new(DimSize(1, 4, 2));
    config
        .model_params
        .insert("max_repeaters".to_owned(), rsdsl::IValue::Int(0));
    let placement = expect_placed(&placer, &config);
    assert!(placement
        .cells
        .iter()
        .all(|(_, kind)| !matches!(kind, CellKind::Repeater(_))));

    config
        .model_params
        .insert("max_repaeters".to_owned(), rsdsl::IValue::Int(0));
    let error = placer.place(&config).unwrap_err().to_string();
    assert!(error.contains("max_repaeters"), "{error}");
    config.model_params.clear();

    let directory = std::env::temp_dir().join(format!("exact-model-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("variant.rsdsl");
    let variant = format!(
        "{}\nrule \"이 실험에서는 아무 배치도 허용하지 않음\" {{ require false; }}\n",
        include_str!("exact_placer.rsdsl")
    );
    std::fs::write(&path, variant).unwrap();
    config.model_file = Some(path);
    let (outcome, _) = placer.place(&config).unwrap();
    std::fs::remove_dir_all(&directory).unwrap();
    assert!(matches!(outcome, ExactOutcome::Infeasible), "{outcome:?}");
}

/// Solves a small problem with one worker and dumps every simulator
/// rejection: `EXACT_DUMP_REJECTIONS=<dir> REJECT_CASE=or|nor|xor`.
#[test]
#[ignore = "diagnostic; run explicitly with --nocapture"]
fn dump_rejections() {
    let (graph, dim) = match std::env::var("REJECT_CASE").as_deref() {
        Ok("nor") => (graph(&[("out", "~(a|b)")]), DimSize(1, 4, 2)),
        Ok("xor") => (graph(&[("out", "a^b")]), DimSize(2, 6, 4)),
        Ok("and") => (graph(&[("out", "a&b")]), DimSize(1, 6, 3)),
        _ => (graph(&[("out", "a|b")]), DimSize(1, 5, 3)),
    };
    let placer = ExactLocalPlacer::new(&graph).unwrap();
    let mut config = ExactPlacerConfig::new(dim);
    config.workers = 1;
    config.seed = env_usize("REJECT_SEED", 1) as u32;
    config.max_refinements = env_usize("REJECT_LIMIT", 64);
    config.time_limit = Some(Duration::from_secs(env_usize("SECONDS", 120) as u64));
    let started = std::time::Instant::now();
    let (outcome, stats) = placer.place(&config).unwrap();
    let label = match outcome {
        ExactOutcome::Placed(_) => "placed".to_owned(),
        ExactOutcome::Infeasible => "infeasible".to_owned(),
        ExactOutcome::Unknown { last_rejection } => format!("unknown ({last_rejection:?})"),
    };
    println!(
        "REJECT {label} refinements={} elapsed={:?}",
        stats.refinements,
        started.elapsed()
    );
}

/// Explains one block of a dumped rejection: `EXPLAIN_RCELL=<path>
/// EXPLAIN_AT=x,y,z EXPLAIN_CASE=a=1,b=0,...` prints its final state, whether
/// it burned out, and every trace event that targeted it or its neighbors.
#[test]
#[ignore = "diagnostic; run explicitly with --nocapture"]
fn explain_rejected_block() {
    use crate::world::simulator::Simulator;
    let source = std::fs::read_to_string(std::env::var("EXPLAIN_RCELL").unwrap()).unwrap();
    let source = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("expect"))
        .collect::<Vec<_>>()
        .join("\n");
    let document: crate::physical_cell::PhysicalCellDocument = source.parse().unwrap();
    let build = document.build().unwrap();
    let at = std::env::var("EXPLAIN_AT").unwrap();
    let coords = at
        .split(',')
        .map(|v| v.parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    let target = crate::world::position::Position(coords[0], coords[1], coords[2]);
    let assignments = std::env::var("EXPLAIN_CASE").unwrap_or_default();
    let mut inputs = Vec::new();
    for assignment in assignments.split(',').filter(|a| !a.is_empty()) {
        let (name, value) = assignment.split_once('=').unwrap();
        let input = document
            .inputs
            .iter()
            .find(|input| input.name == name)
            .unwrap();
        inputs.push((input.position, value == "1"));
    }
    let world = crate::world::World::from(&build.world);
    let mut simulator = Simulator::from_with_limits_and_trace(&world, 256, 50_000, 200_000)
        .map_err(|error| error.message().to_owned())
        .unwrap();
    simulator
        .drive_inputs_with_limits(inputs, 256, 50_000)
        .unwrap();
    println!(
        "EXPLAIN {at}: {:?} burned_out={}",
        simulator.world()[target],
        simulator.is_torch_burned_out(target)
    );
    let mut near = vec![target];
    near.extend(
        target
            .forwards()
            .into_iter()
            .filter(|p| world.size.bound_on(*p)),
    );
    if let Ok(extra) = std::env::var("EXPLAIN_ALSO") {
        for item in extra.split(';') {
            let c = item
                .split(',')
                .map(|v| v.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            near.push(crate::world::position::Position(c[0], c[1], c[2]));
        }
    }
    let limit = env_usize("EXPLAIN_CYCLES", 40);
    for entry in simulator.trace() {
        let position = crate::world::position::Position(
            entry.target_position[0],
            entry.target_position[1],
            entry.target_position[2],
        );
        if near.contains(&position) && entry.cycle <= limit {
            println!(
                "  c{:>4} {:?} {} dir={} before={}",
                entry.cycle,
                entry.target_position,
                entry.event_type,
                entry.direction,
                entry.block_before
            );
        }
    }
}

/// `optimize` returns a layout whose cost is proven minimal: one block fewer
/// is infeasible, and a plain placement is never cheaper.
#[test]
fn optimize_finds_and_proves_the_cheapest_layout() {
    for (graph, dim) in [
        (graph(&[("out", "~a")]), DimSize(1, 4, 2)),
        (graph(&[("out", "~(a|b)")]), DimSize(1, 5, 2)),
    ] {
        let placer = ExactLocalPlacer::new(&graph).unwrap();
        let mut config = ExactPlacerConfig::new(dim);
        config.workers = 2;
        config.time_limit = Some(Duration::from_secs(60));
        let plain = expect_placed(&placer, &config);
        config.optimize = true;
        let (outcome, stats) = placer.place(&config).unwrap();
        let ExactOutcome::Placed(best) = outcome else {
            panic!("expected a placement, got {outcome:?}");
        };
        // The default cost counts non-air blocks, switches included.
        let blocks = best.cells.len() as i64;
        assert_eq!(stats.cost, Some(blocks), "{dim:?}");
        assert!(stats.optimal, "{dim:?}: {stats:?}");
        assert!(blocks <= plain.cells.len() as i64);
        let mut tighter = config.clone();
        tighter.optimize = false;
        tighter.max_blocks = Some(best.cells.len() - 1);
        let (outcome, _) = placer.place(&tighter).unwrap();
        assert!(
            matches!(outcome, ExactOutcome::Infeasible),
            "{dim:?}: {outcome:?}"
        );
    }
}

/// Whole-model timing constraints and serialized incumbents agree with simulation.
#[test]
fn whole_model_timing_optimization_saves_verified_incumbents() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")]))?;
    let directory = std::env::temp_dir().join(format!(
        "exact-incumbent-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let mut config = ExactPlacerConfig::new(DimSize(1, 5, 2));
    config.optimize = true;
    config.workers = 2;
    config.timing = true;
    config.stage_levels = 3;
    config.output_delays.insert("out".into(), 2);
    config.solution_progress = Some(directory.clone());
    config.time_limit = Some(Duration::from_secs(30));
    let (outcome, stats) = placer.place(&config)?;
    let ExactOutcome::Placed(best) = outcome else {
        panic!("{outcome:?}")
    };
    assert!(best.delays["out"] <= 2);
    let frames: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(directory.join("frames.json"))?)?;
    assert_eq!(frames.len(), stats.improvements);
    assert!(frames
        .windows(2)
        .all(|pair| pair[0]["blocks"].as_u64() > pair[1]["blocks"].as_u64()));
    let last = frames.last().unwrap();
    let world = crate::nbt::NBTRoot::from_nbt_bytes(&std::fs::read(
        directory.join(last["file"].as_str().unwrap()),
    )?)?
    .to_world();
    let mut sim = crate::world::simulator::Simulator::from_settled_with_limits_and_trace(
        &world, 256, 200_000, 0,
    )?;
    for from in 0..4 {
        for to in 0..4 {
            for value in [from, to] {
                sim.advance_idle_cycles(61)?;
                let inputs = best
                    .placed
                    .inputs
                    .iter()
                    .map(|p| (p.position(), value & if p.name == "a" { 1 } else { 2 } != 0))
                    .collect();
                sim.drive_inputs_with_limits(inputs, 256, 200_000)?;
                assert_eq!(
                    sim.world()[best.placed.outputs[0].position()]
                        .kind
                        .is_powered(),
                    value == 0
                );
            }
        }
    }
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

/// Cost weights come from model params, so preferences change without code.
#[test]
fn optimize_uses_the_model_cost_weights() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")])).unwrap();
    let mut config = ExactPlacerConfig::new(DimSize(1, 5, 2));
    config.workers = 2;
    config.time_limit = Some(Duration::from_secs(60));
    config.optimize = true;
    config
        .model_params
        .insert("torch_cost".to_owned(), rsdsl::IValue::Int(10));
    let (outcome, stats) = placer.place(&config).unwrap();
    let ExactOutcome::Placed(best) = outcome else {
        panic!("expected a placement, got {outcome:?}");
    };
    let torches = best
        .cells
        .iter()
        .filter(|(_, kind)| matches!(kind, CellKind::Torch(_)))
        .count() as i64;
    assert_eq!(stats.cost, Some(best.cells.len() as i64 + 10 * torches));
    assert!(stats.optimal);
    assert_eq!(torches, 1, "a NOR needs exactly one torch");
}

/// Prints how far `optimize` gets: `OPT_CASE=xor|nor SECONDS=120 WORKERS=8`.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn measure_optimize() {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();
    let (graph, dim) = match std::env::var("OPT_CASE").as_deref() {
        Ok("nor") => (graph(&[("out", "~(a|b)")]), DimSize(1, 5, 2)),
        Ok("and") => (graph(&[("out", "a&b")]), DimSize(2, 4, 3)),
        Ok("xor-small") => (graph(&[("out", "a^b")]), DimSize(2, 5, 3)),
        Ok("nor-wide") => (graph(&[("out", "~(a|b)")]), DimSize(2, 4, 3)),
        _ => (graph(&[("out", "a^b")]), DimSize(2, 6, 4)),
    };
    let placer = ExactLocalPlacer::new(&graph).unwrap();
    let mut config = ExactPlacerConfig::new(dim);
    config.workers = env_usize("WORKERS", 8);
    config.time_limit = Some(Duration::from_secs(env_usize("SECONDS", 120) as u64));
    config.optimize = true;
    config.core_guided = std::env::var("OPT_CORES").as_deref() == Ok("1");
    if let Ok(torches) = std::env::var("OPT_MIN_TORCHES") {
        config.model_params.insert(
            "min_torches".to_owned(),
            rsdsl::IValue::Int(torches.parse().unwrap()),
        );
    }
    if std::env::var("OPT_SYMMETRY").as_deref() == Ok("0") {
        config
            .model_params
            .insert("symmetry_breaking".to_owned(), rsdsl::IValue::Bool(false));
    }
    let started = std::time::Instant::now();
    let (outcome, stats) = placer.place(&config).unwrap();
    println!(
        "OPT {:?} cost={:?} lower={:?} optimal={} improvements={} rejections={} elapsed={:?}",
        dim,
        stats.cost,
        stats.lower_bound,
        stats.optimal,
        stats.improvements,
        stats.refinements,
        started.elapsed()
    );
    if let ExactOutcome::Placed(placement) = outcome {
        println!("{}", placement.rcell);
    }
}

/// A/B of the model's symmetry-breaking rules: time to a first layout (XOR
/// 2x6x4, several seeds) and time to an optimality proof (small boxes):
/// `SEEDS=6 SECONDS=60 PROOF_SECONDS=120`.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn compare_symmetry_breaking() {
    let seeds = env_usize("SEEDS", 6) as u32;
    let seconds = env_usize("SECONDS", 60) as u64;
    let proof_seconds = env_usize("PROOF_SECONDS", 120) as u64;
    let with = |config: &mut ExactPlacerConfig, on: bool| {
        config
            .model_params
            .insert("symmetry_breaking".to_owned(), rsdsl::IValue::Bool(on));
    };
    if std::env::var("SKIP_FEASIBLE").is_err() {
        let placer = ExactLocalPlacer::new(&graph(&[("out", "a^b")])).unwrap();
        for on in [false, true] {
            let mut times = Vec::new();
            for seed in 0..seeds {
                let mut config = ExactPlacerConfig::new(DimSize(2, 6, 4));
                config.workers = 4;
                config.seed = 1 + seed * 104_729;
                config.time_limit = Some(Duration::from_secs(seconds));
                with(&mut config, on);
                let started = std::time::Instant::now();
                let (outcome, _) = placer.place(&config).unwrap();
                let label = if matches!(outcome, ExactOutcome::Placed(_)) {
                    "ok"
                } else {
                    "--"
                };
                times.push(format!("{label}{:.1}", started.elapsed().as_secs_f64()));
            }
            println!("SYM feasible xor symmetry={on} {times:?}");
        }
    }
    for (name, assignments, dim) in [
        ("nor-1x5x2", vec![("out", "~(a|b)")], DimSize(1, 5, 2)),
        ("nor-2x4x2", vec![("out", "~(a|b)")], DimSize(2, 4, 2)),
        ("or-2x4x3", vec![("out", "a|b")], DimSize(2, 4, 3)),
        ("and-2x4x3", vec![("out", "a&b")], DimSize(2, 4, 3)),
    ] {
        let placer = ExactLocalPlacer::new(&graph(&assignments)).unwrap();
        for on in [false, true] {
            let mut config = ExactPlacerConfig::new(dim);
            config.workers = 4;
            config.optimize = true;
            config.time_limit = Some(Duration::from_secs(proof_seconds));
            with(&mut config, on);
            let started = std::time::Instant::now();
            let (_, stats) = placer.place(&config).unwrap();
            println!(
                "SYM proof {name} symmetry={on} cost={:?} optimal={} elapsed={:.1}s",
                stats.cost,
                stats.optimal,
                started.elapsed().as_secs_f64()
            );
        }
    }
}

/// Pure core-guided search (one worker running OLL) proves the same optimum,
/// and its lower bound meets the cost.
#[test]
fn core_guided_search_proves_the_optimum() {
    for (graph, dim, expected) in [
        (graph(&[("out", "~a")]), DimSize(1, 4, 2), None),
        (graph(&[("out", "~(a|b)")]), DimSize(1, 5, 2), Some(4)),
    ] {
        let placer = ExactLocalPlacer::new(&graph).unwrap();
        let mut config = ExactPlacerConfig::new(dim);
        config.workers = 1;
        config.optimize = true;
        config.time_limit = Some(Duration::from_secs(60));
        let (_, direct) = placer.place(&config).unwrap();
        config.core_guided = true;
        let (outcome, stats) = placer.place(&config).unwrap();
        assert!(matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
        assert!(stats.optimal, "{dim:?}: {stats:?}");
        assert_eq!(stats.cost, direct.cost, "{dim:?}");
        assert_eq!(stats.lower_bound, stats.cost, "{dim:?}");
        if let Some(expected) = expected {
            assert_eq!(stats.cost, Some(expected));
        }
    }
}

/// The torch lower bound counts NOR gates over the signal vocabulary.
#[test]
fn min_torches_counts_nor_gates() {
    let bound = |assignments: &[(&str, &str)]| {
        let netlist = NorNetlist::from_logic_graph(&graph(assignments)).unwrap();
        let classes = super::encode::vocabulary(&netlist);
        let values = netlist.net_values();
        let function = |net: NetId| {
            values[net]
                .iter()
                .enumerate()
                .fold(0u64, |mask, (case, &on)| mask | (u64::from(on) << case))
        };
        let class_of = |f: u64| classes.iter().position(|c| c.function == f).unwrap();
        let inputs = netlist
            .input_names()
            .iter()
            .map(|name| class_of(function(netlist.input_net(name).unwrap())))
            .collect::<Vec<_>>();
        let targets = netlist
            .outputs
            .iter()
            .map(|(_, net)| class_of(function(*net)))
            .collect::<Vec<_>>();
        super::dsl::min_torches(&classes, &inputs, &targets, 200_000)
    };
    assert_eq!(bound(&[("out", "~a")]), 1);
    assert_eq!(bound(&[("out", "~(a|b)")]), 1);
    assert_eq!(bound(&[("out", "a|b")]), 0);
    assert_eq!(bound(&[("out", "a&b")]), 3);
    let xor = bound(&[("out", "a^b")]);
    println!("MIN_TORCHES xor={xor} full_adder={}", {
        let netlist = NorNetlist::from_logic_graph(&full_adder_graph("nor9")).unwrap();
        let classes = super::encode::vocabulary(&netlist);
        let values = netlist.net_values();
        let function = |net: NetId| {
            values[net]
                .iter()
                .enumerate()
                .fold(0u64, |mask, (case, &on)| mask | (u64::from(on) << case))
        };
        let class_of = |f: u64| classes.iter().position(|c| c.function == f).unwrap();
        let inputs = netlist
            .input_names()
            .iter()
            .map(|name| class_of(function(netlist.input_net(name).unwrap())))
            .collect::<Vec<_>>();
        let targets = netlist
            .outputs
            .iter()
            .map(|(_, net)| class_of(function(*net)))
            .collect::<Vec<_>>();
        let started = std::time::Instant::now();
        let n = super::dsl::min_torches(&classes, &inputs, &targets, 200_000);
        format!("{n} ({:?})", started.elapsed())
    });
    assert!(xor >= 3);
}

/// A/B of the implied torch lower bound (`min_torches`, computed by default)
/// against `min_torches = 0`: first-layout time for XOR 2x6x4 over seeds, and
/// the optimality proof for AND 2x4x3. `SEEDS=6 SECONDS=60`.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn compare_torch_lower_bound() {
    let seeds = env_usize("SEEDS", 6) as u32;
    let seconds = env_usize("SECONDS", 60) as u64;
    let off = |config: &mut ExactPlacerConfig, bound: bool| {
        if !bound {
            config
                .model_params
                .insert("min_torches".to_owned(), rsdsl::IValue::Int(0));
        }
    };
    let xor = ExactLocalPlacer::new(&graph(&[("out", "a^b")])).unwrap();
    for bound in [false, true] {
        let mut times = Vec::new();
        for seed in 0..seeds {
            let mut config = ExactPlacerConfig::new(DimSize(2, 6, 4));
            config.workers = 4;
            config.seed = 1 + seed * 104_729;
            config.time_limit = Some(Duration::from_secs(seconds));
            off(&mut config, bound);
            let started = std::time::Instant::now();
            let (outcome, _) = xor.place(&config).unwrap();
            let label = if matches!(outcome, ExactOutcome::Placed(_)) {
                "ok"
            } else {
                "--"
            };
            times.push(format!("{label}{:.1}", started.elapsed().as_secs_f64()));
        }
        println!("BOUND feasible xor bound={bound} {times:?}");
    }
    let and = ExactLocalPlacer::new(&graph(&[("out", "a&b")])).unwrap();
    for bound in [false, true] {
        for rep in 0..2u32 {
            let mut config = ExactPlacerConfig::new(DimSize(2, 4, 3));
            config.workers = 4;
            config.seed = 1 + rep;
            config.optimize = true;
            config.time_limit = Some(Duration::from_secs(120));
            off(&mut config, bound);
            let started = std::time::Instant::now();
            let (_, stats) = and.place(&config).unwrap();
            println!(
                "BOUND proof and bound={bound} rep={rep} cost={:?} optimal={} elapsed={:.1}s",
                stats.cost,
                stats.optimal,
                started.elapsed().as_secs_f64()
            );
        }
    }
}

/// Markov's decrease count of a (multi-output) function on `n` lever bits:
/// the most steps, over chains that add one bit at a time, at which some
/// output goes from 1 to 0 (`decreases` in `Domain/TorchBound.lean`).
fn markov_decreases(n: usize, outputs: &[u64]) -> usize {
    let mut best = vec![0usize; 1 << n];
    for x in 1usize..1 << n {
        best[x] = (0..n)
            .filter(|b| x >> b & 1 == 1)
            .map(|b| {
                let y = x ^ 1 << b;
                let drop = outputs.iter().any(|f| f >> y & 1 == 1 && f >> x & 1 == 0);
                best[y] + usize::from(drop)
            })
            .max()
            .unwrap();
    }
    best[(1 << n) - 1]
}

/// Smallest `k` with `d < 2^k`: the torch bound `torch_lower_bound_staged`
/// proves for `d` decreases.
fn markov_torch_bound(d: usize) -> usize {
    (usize::BITS - d.leading_zeros()) as usize
}

/// Fewest torches in a NOR network whose every signal is an OR of levers and
/// torch outputs (any fan-in), each torch the complement of such an OR, and
/// every target such an OR. Breadth-first over generator sets; `Err(depth)`
/// when the state cap is hit (then `depth` is still a lower bound).
fn or_closure_min_torches(
    n: usize,
    targets: &[u64],
    max_depth: usize,
    max_states: usize,
) -> Result<usize, usize> {
    let cases = 1usize << n;
    let full = if cases >= 64 {
        u64::MAX
    } else {
        (1u64 << cases) - 1
    };
    let inputs = (0..n)
        .map(|i| {
            (0..cases)
                .filter(|c| c >> i & 1 == 1)
                .fold(0u64, |m, c| m | 1 << c)
        })
        .collect::<Vec<_>>();
    let covered = |gens: &[u64], t: u64| {
        gens.iter()
            .filter(|&&g| g & !t == 0)
            .fold(0u64, |m, g| m | g)
            == t
    };
    let goal = |gens: &[u64]| targets.iter().all(|&t| covered(gens, t));
    let mut start = inputs;
    start.sort_unstable();
    if goal(&start) {
        return Ok(0);
    }
    let mut seen = std::collections::HashSet::from([start.clone()]);
    let mut layer = vec![start];
    for depth in 1..=max_depth {
        let mut next = Vec::new();
        for gens in &layer {
            for subset in 0u64..1 << gens.len() {
                let union = (0..gens.len())
                    .filter(|j| subset >> j & 1 == 1)
                    .fold(0u64, |m, j| m | gens[j]);
                let torch = !union & full;
                if covered(gens, torch) {
                    continue;
                }
                let mut grown = gens.clone();
                grown.push(torch);
                grown.sort_unstable();
                if goal(&grown) {
                    return Ok(depth);
                }
                if seen.insert(grown.clone()) {
                    next.push(grown);
                }
            }
            if seen.len() > max_states {
                return Err(depth);
            }
        }
        layer = next;
    }
    Err(max_depth + 1)
}

/// Torch lower bounds side by side (`docs/torch_lower_bound.md`): the Lean
/// Markov bound from the decrease count, the OR-closure NOR minimum, and the
/// vocabulary BFS `min_torches` that `optimize` sets. `TORCH_EXACT=1` also runs
/// Exact optimize with `torch_cost=100` and `min_torches=0` (fewest torches in
/// the box, then fewest blocks). `SECONDS=120 WORKERS=8`; the OR-closure
/// search stops at `TORCH_DEPTH=9` torches or `TORCH_STATES=2000000` sets.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn compare_torch_lower_bounds() {
    let mut cases: Vec<(&str, LogicGraph, Option<DimSize>)> = [
        ("not", vec![("out", "~a")], Some(DimSize(2, 3, 2))),
        ("or2", vec![("out", "a|b")], Some(DimSize(1, 4, 2))),
        ("nor2", vec![("out", "~(a|b)")], Some(DimSize(1, 5, 2))),
        ("and2", vec![("out", "a&b")], Some(DimSize(2, 4, 3))),
        ("nand2", vec![("out", "~(a&b)")], Some(DimSize(2, 4, 3))),
        ("xor2", vec![("out", "a^b")], Some(DimSize(2, 6, 4))),
        ("xnor2", vec![("out", "~(a^b)")], None),
        ("and3", vec![("out", "a&b&c")], None),
        ("mux", vec![("out", "(a&~s)|(b&s)")], None),
        ("maj3", vec![("out", "(a&b)|(a&c)|(b&c)")], None),
        ("xor3", vec![("out", "a^b^c")], None),
        ("half_adder", vec![("s", "a^b"), ("c", "a&b")], None),
        ("xor4", vec![("out", "a^b^c^d")], None),
    ]
    .into_iter()
    .map(|(name, assignments, dim)| (name, graph(&assignments), dim))
    .collect();
    cases.push(("full_adder", full_adder_graph("nor9"), None));
    let run_exact = std::env::var("TORCH_EXACT").as_deref() == Ok("1");
    for (name, logic, dim) in &cases {
        let netlist = NorNetlist::from_logic_graph(logic).unwrap();
        let classes = super::encode::vocabulary(&netlist);
        let values = netlist.net_values();
        let function = |net: NetId| {
            values[net]
                .iter()
                .enumerate()
                .fold(0u64, |mask, (case, &on)| mask | (u64::from(on) << case))
        };
        let names = netlist.input_names();
        let n = names.len();
        for (i, input) in names.iter().enumerate() {
            let expected = (0..1usize << n)
                .filter(|c| c >> i & 1 == 1)
                .fold(0u64, |m, c| m | 1 << c);
            assert_eq!(function(netlist.input_net(input).unwrap()), expected);
        }
        let outputs = netlist
            .outputs
            .iter()
            .map(|(_, net)| function(*net))
            .collect::<Vec<_>>();
        let class_of = |f: u64| classes.iter().position(|c| c.function == f).unwrap();
        let inputs = names
            .iter()
            .map(|name| class_of(function(netlist.input_net(name).unwrap())))
            .collect::<Vec<_>>();
        let targets = outputs.iter().map(|&f| class_of(f)).collect::<Vec<_>>();
        let started = std::time::Instant::now();
        let vocab = super::dsl::min_torches(&classes, &inputs, &targets, 200_000);
        let vocab_time = started.elapsed();
        let d = markov_decreases(n, &outputs);
        let started = std::time::Instant::now();
        let closure = match or_closure_min_torches(
            n,
            &outputs,
            env_usize("TORCH_DEPTH", 9),
            env_usize("TORCH_STATES", 2_000_000),
        ) {
            Ok(k) => format!("{k}"),
            Err(k) => format!(">={k}"),
        };
        let closure_time = started.elapsed();
        let gates = netlist.gates().count();
        println!(
            "TORCHBOUND {name} inputs={n} outputs={} nor_gates={gates} classes={} \
             decreases={d} markov={} or_closure={closure} ({closure_time:?}) \
             min_torches={vocab} ({vocab_time:?})",
            outputs.len(),
            classes.len(),
            markov_torch_bound(d),
        );
        if let (true, Some(dim)) = (run_exact, dim) {
            let placer = ExactLocalPlacer::new(logic).unwrap();
            let mut config = ExactPlacerConfig::new(*dim);
            config.workers = env_usize("WORKERS", 8);
            config.time_limit = Some(Duration::from_secs(env_usize("SECONDS", 120) as u64));
            config.optimize = true;
            config
                .model_params
                .insert("torch_cost".to_owned(), rsdsl::IValue::Int(100));
            config
                .model_params
                .insert("min_torches".to_owned(), rsdsl::IValue::Int(0));
            let started = std::time::Instant::now();
            let (outcome, stats) = placer.place(&config).unwrap();
            let torches = match &outcome {
                ExactOutcome::Placed(best) => format!(
                    "{}",
                    best.cells
                        .iter()
                        .filter(|(_, kind)| matches!(kind, CellKind::Torch(_)))
                        .count()
                ),
                other => format!("{other:?}"),
            };
            println!(
                "TORCHEXACT {name} {dim:?} torches={torches} cost={:?} lower={:?} optimal={} \
                 elapsed={:.1}s",
                stats.cost,
                stats.lower_bound,
                stats.optimal,
                started.elapsed().as_secs_f64()
            );
        }
    }
}

/// Nets that must cross the seam after each construction step: inputs and
/// gates already placed that a later gate still reads, plus the finished
/// outputs in `kept` (carried to the last slice).
fn live_after_each_step(
    netlist: &NorNetlist,
    order: &[NetId],
    kept: &BTreeSet<NetId>,
) -> Vec<usize> {
    let outputs = kept;
    let mut placed = BTreeSet::new();
    (0..order.len())
        .map(|step| {
            placed.insert(order[step]);
            placed.extend(netlist.nets[order[step]].gate_inputs.iter().copied());
            placed
                .iter()
                .filter(|&&net| {
                    outputs.contains(&net)
                        || order[step + 1..]
                            .iter()
                            .any(|&gate| netlist.nets[gate].gate_inputs.contains(&net))
                })
                .count()
        })
        .collect()
}

/// For each step of `order`, how many of its gate's inputs are still needed
/// afterwards. Each such input must both reach the gate's block and get past
/// it, so it branches right where the new torch's output has to leave.
fn continuing_inputs_each_step(
    netlist: &NorNetlist,
    order: &[NetId],
    kept: &BTreeSet<NetId>,
) -> Vec<usize> {
    (0..order.len())
        .map(|step| {
            netlist.nets[order[step]]
                .gate_inputs
                .iter()
                .filter(|&net| {
                    kept.contains(net)
                        || order[step + 1..]
                            .iter()
                            .any(|&gate| netlist.nets[gate].gate_inputs.contains(net))
                })
                .count()
        })
        .collect()
}

/// The netlist in construction order, one step per line: the gate, the
/// input cases it is on in (bits in input order), its inputs that later
/// steps use again, and the nets alive after the step.
fn print_construction_steps(netlist: &NorNetlist, order: GateOrder, early_outputs: bool) {
    let names = netlist.input_names();
    let values = netlist.net_values();
    let gates = construct::gate_order(netlist, order);
    let kept = if early_outputs {
        BTreeSet::new()
    } else {
        netlist.outputs.iter().map(|(_, net)| *net).collect()
    };
    let name = |net: NetId| netlist.nets[net].name.as_str();
    let used_after = |net: NetId, step: usize| {
        kept.contains(&net)
            || gates[step + 1..]
                .iter()
                .any(|&gate| netlist.nets[gate].gate_inputs.contains(&net))
    };
    println!("CIRCUIT steps {order:?}, cases as {}:", names.join(" "));
    let mut placed = BTreeSet::new();
    for (step, &gate) in gates.iter().enumerate() {
        let net = &netlist.nets[gate];
        let kind = if net.driver == NetDriver::Or {
            "OR"
        } else {
            "NOR"
        };
        let inputs = net.gate_inputs.iter().map(|&input| name(input));
        let continuing = net
            .gate_inputs
            .iter()
            .filter(|&&input| used_after(input, step))
            .map(|&input| name(input));
        let on = (0..1usize << names.len())
            .filter(|&case| values[gate][case])
            .map(|case| {
                (0..names.len())
                    .map(|bit| if case >> bit & 1 == 1 { '1' } else { '0' })
                    .collect::<String>()
            });
        placed.insert(gate);
        placed.extend(net.gate_inputs.iter().copied());
        let live = placed
            .iter()
            .filter(|&&net| used_after(net, step))
            .map(|&net| name(net));
        let output = netlist.outputs.iter().find(|(_, net)| *net == gate).map_or(
            String::new(),
            |(output, _)| {
                if output == name(gate) {
                    " (output)".to_owned()
                } else {
                    format!(" (output {output})")
                }
            },
        );
        println!(
            "CIRCUIT step {:>2}: {} = {kind}({}){output}\n    on [{}]\n    continuing [{}]\n    live after [{}]",
            step + 1,
            name(gate),
            inputs.collect::<Vec<_>>().join(", "),
            on.collect::<Vec<_>>().join(" "),
            continuing.collect::<Vec<_>>().join(", "),
            live.collect::<Vec<_>>().join(", "),
        );
    }
}

/// The small circuits the construction harnesses measure, by name.
fn circuit_graph(circuit: &str) -> eyre::Result<LogicGraph> {
    let (assignments, internal): (Vec<(&str, &str)>, Vec<&str>) = match circuit {
        "half-adder" => (vec![("sum", "a^b"), ("carry", "a&b")], vec![]),
        "adder2" => (
            vec![
                ("s0", "a0^b0"),
                ("c0", "a0&b0"),
                ("s1", "a1^b1^c0"),
                ("c1", "(a1&b1)|(c0&(a1^b1))"),
            ],
            vec!["c0"],
        ),
        // The same 2-bit ripple-carry adder written as NOR gates by hand: a
        // half adder for bit 0 (XNOR from four NORs, then s0 and c0) and the
        // nor9 full adder for bit 1 with c0 as its carry in.
        "adder2-nor" => (
            vec![
                ("h1", "~(a0|b0)"),
                ("h2", "~(a0|h1)"),
                ("h3", "~(b0|h1)"),
                ("h4", "~(h2|h3)"),
                ("s0", "~h4"),
                ("c0", "~(s0|h1)"),
                ("n1", "~(a1|b1)"),
                ("n2", "~(a1|n1)"),
                ("n3", "~(b1|n1)"),
                ("n4", "~(n2|n3)"),
                ("n5", "~(n4|c0)"),
                ("n6", "~(n4|n5)"),
                ("n7", "~(c0|n5)"),
                ("s1", "~(n6|n7)"),
                ("c1", "~(n1|n5)"),
            ],
            vec![
                "h1", "h2", "h3", "h4", "c0", "n1", "n2", "n3", "n4", "n5", "n6", "n7",
            ],
        ),
        "mux4" => (
            vec![("out", "(~s1&~s0&a)|(~s1&s0&b)|(s1&~s0&c)|(s1&s0&d)")],
            vec![],
        ),
        _ => (vec![("out", "(a&~s)|(b&s)")], vec![]),
    };
    if circuit == "full-adder" {
        return Ok(full_adder_graph("nor9"));
    }
    let mut graph = LogicGraph::from_assignments(
        assignments
            .iter()
            .map(|(name, expr)| (name.to_string(), expr.to_string())),
    )?
    .prepare_place()?;
    for name in internal {
        graph.graph.remove_output(name);
    }
    Ok(graph)
}

/// Runs `run` inside a compilation snapshot when the environment variable
/// `variable` names a `.snapshot` directory (its `.rsnap` archive is written
/// beside it), so the placer's frames and the final layout can be played
/// back in the viewer.
fn with_snapshot(
    variable: &str,
    design: &str,
    run: impl FnOnce() -> eyre::Result<crate::output::PlacedWorld>,
) -> eyre::Result<crate::output::PlacedWorld> {
    match std::env::var(variable) {
        Ok(directory) => crate::snapshot::compile_with_snapshot(
            crate::snapshot::SnapshotOptions::new(directory, design),
            run,
        ),
        Err(_) => run(),
    }
}

/// One line per kind of compaction window solve: how many, and where the
/// time went.
fn print_attempt_times(prefix: &str, report: &CompactionReport) {
    for ((phase, outcome), time) in &report.attempt_times {
        println!(
            "{prefix} attempts {phase:<12} {outcome:<16} count={:>4} wall={:>7.1}s encode={:>6.1}s solve={:>7.1}s",
            time.count,
            time.wall.as_secs_f64(),
            time.encode.as_secs_f64(),
            time.solve.as_secs_f64()
        );
    }
}

/// Construction plus compaction for small circuits:
/// `CIRCUIT=mux2|half-adder|adder2|adder2-nor|mux4|full-adder|netlist CIRCUIT_WIDTH=2
/// CIRCUIT_HEIGHT=10 CIRCUIT_MAX_WINDOW=4 CIRCUIT_STEP_SECONDS=60 CIRCUIT_RESTART_SECONDS=600
/// CIRCUIT_COMPACT_SECONDS=300
/// CIRCUIT_SEED=1 CIRCUIT_WORKERS=8 CIRCUIT_WRITE=<prefix>`; `CIRCUIT_NETLIST_ONLY=1` stops
/// after printing the NOR netlist and its live-net counts;
/// `CIRCUIT_PROGRESS=<directory>` records every accepted step as a frame for
/// the viewer (`?frames=<directory>/frames.json`); `CIRCUIT_SNAPSHOT=<dir>.snapshot`
/// runs inside a compilation snapshot, whose `.rsnap` holds the frames;
/// `CIRCUIT_TIMING=1` compacts timing first (`CompactionConfig::timing`) and
/// `CIRCUIT_STEP_TIMING=<seconds>` builds it so (`ConstructionConfig::step_timing`).
#[test]
#[ignore = "circuit pipeline measurement; run explicitly with --nocapture"]
fn diagnose_construct_circuit() -> eyre::Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();
    let circuit = std::env::var("CIRCUIT").unwrap_or_else(|_| "mux2".to_owned());
    let placer = match circuit.as_str() {
        // `netlist`: the netlist in `CIRCUIT_NETLIST`, in `NorNetlist::to_text`'s
        // form (`synthesize_buildable_circuits` prints them so), with
        // `CIRCUIT_CHAIN`.
        "netlist" => {
            let text = std::env::var("CIRCUIT_NETLIST")
                .map_err(|_| eyre::eyre!("CIRCUIT=netlist needs CIRCUIT_NETLIST"))?;
            ExactLocalPlacer::from_netlist(chain_from_env(NorNetlist::from_text(&text)?)?)
        }
        _ => ExactLocalPlacer::new(&circuit_graph(&circuit)?)?,
    }
    .with_name(format!("exact-{circuit}"));
    let netlist = placer.netlist();
    if circuit.starts_with("adder2") {
        // Both adder netlists must add: {c1, s1, s0} = a1a0 + b1b0.
        let names = netlist.input_names();
        let values = netlist.net_values();
        let output = |name: &str| netlist.outputs.iter().find(|(n, _)| n == name).unwrap().1;
        for case in 0..1usize << names.len() {
            let bit = |name: &str| {
                usize::from(case & (1 << names.iter().position(|n| n == name).unwrap()) != 0)
            };
            let sum = bit("a0") + 2 * bit("a1") + bit("b0") + 2 * bit("b1");
            for (name, shift) in [("s0", 0), ("s1", 1), ("c1", 2)] {
                eyre::ensure!(
                    values[output(name)][case] == (sum >> shift & 1 == 1),
                    "{circuit}: {name} is wrong in case {case}"
                );
            }
        }
    }
    println!(
        "CIRCUIT {circuit} inputs={:?} outputs={:?} gates={}",
        netlist.input_names(),
        netlist
            .outputs
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>(),
        netlist.gates().count()
    );
    for (net, driver) in netlist.nets.iter().enumerate().map(|(i, n)| (i, &n.driver)) {
        let kind = match driver {
            NetDriver::Input(_) => continue,
            NetDriver::Gate => "NOR",
            NetDriver::Or => "OR",
        };
        let inputs = netlist.nets[net]
            .gate_inputs
            .iter()
            .map(|&input| netlist.nets[input].name.as_str())
            .collect::<Vec<_>>();
        println!("CIRCUIT gate {} = {kind}{inputs:?}", netlist.nets[net].name);
    }
    let all_outputs = netlist
        .outputs
        .iter()
        .map(|(_, net)| *net)
        .collect::<BTreeSet<_>>();
    for order in [
        GateOrder::NetIndex,
        GateOrder::SmallestConeFirst,
        GateOrder::MinLive,
    ] {
        let gates = construct::gate_order(netlist, order);
        for (label, kept) in [("kept", &all_outputs), ("early", &BTreeSet::new())] {
            let live = live_after_each_step(netlist, &gates, kept);
            println!(
                "CIRCUIT live nets {order:?} outputs {label} {live:?} max={}",
                live.iter().max().unwrap_or(&0)
            );
            let continuing = continuing_inputs_each_step(netlist, &gates, kept);
            println!(
                "CIRCUIT continuing inputs {order:?} outputs {label} {continuing:?} max={}",
                continuing.iter().max().unwrap_or(&0)
            );
        }
    }
    print_construction_steps(
        netlist,
        gate_order_from_env("CIRCUIT_ORDER"),
        std::env::var("CIRCUIT_EARLY_OUTPUTS").as_deref() != Ok("0"),
    );
    if std::env::var("CIRCUIT_NETLIST_ONLY").as_deref() == Ok("1") {
        return Ok(());
    }
    let seed = env_usize("CIRCUIT_SEED", 1) as u32;
    let construction = ConstructionConfig {
        width: env_usize("CIRCUIT_WIDTH", 2),
        height: env_usize("CIRCUIT_HEIGHT", 10),
        step_time_limit: Duration::from_secs(env_usize("CIRCUIT_STEP_SECONDS", 60) as u64),
        restart_after: Some(Duration::from_secs(
            env_usize("CIRCUIT_RESTART_SECONDS", 600) as u64,
        )),
        window: 2,
        max_window: env_usize("CIRCUIT_MAX_WINDOW", 4),
        seed,
        gate_order: gate_order_from_env("CIRCUIT_ORDER"),
        early_outputs: std::env::var("CIRCUIT_EARLY_OUTPUTS").as_deref() != Ok("0"),
        given_frozen_signals: std::env::var("CIRCUIT_GIVEN").as_deref() != Ok("0"),
        step_optimize: step_optimize_from_env("CIRCUIT_STEP_OPTIMIZE"),
        model_params: model_params_from_env("CIRCUIT_MODEL_PARAMS"),
        progress: std::env::var("CIRCUIT_PROGRESS").ok().map(Into::into),
        step_timing: std::env::var("CIRCUIT_STEP_TIMING").ok().map(|seconds| {
            Duration::from_secs(seconds.parse().expect("CIRCUIT_STEP_TIMING seconds"))
        }),
        workers: env_usize("CIRCUIT_WORKERS", 8),
        ..Default::default()
    };
    with_snapshot("CIRCUIT_SNAPSHOT", &circuit, || {
        let (layout, placement, report) = placer.construct(&construction)?;
        println!(
            "CIRCUIT constructed dim={:?} blocks={} delays={:?} seed={} restarts={:?} elapsed={:?}",
            layout.dim,
            placement.block_count,
            placement.delays,
            report.seed,
            report
                .restarts
                .iter()
                .map(|(seed, _)| *seed)
                .collect::<Vec<_>>(),
            report.elapsed
        );
        if let Ok(prefix) = std::env::var("CIRCUIT_WRITE_CONSTRUCTED") {
            std::fs::write(format!("{prefix}.rcell"), placement.rcell.to_string())?;
        }
        let compaction = CompactionConfig {
            seed,
            time_limit: Some(Duration::from_secs(
                env_usize("CIRCUIT_COMPACT_SECONDS", 300) as u64,
            )),
            max_removals_per_round: removals_per_round_from_env("CIRCUIT_REMOVALS_PER_ROUND"),
            repair_optimize: repair_optimize_from_env("CIRCUIT_REPAIR_OPTIMIZE"),
            progress: std::env::var("CIRCUIT_PROGRESS").ok().map(Into::into),
            timing: std::env::var("CIRCUIT_TIMING").as_deref() == Ok("1"),
            core_guided: std::env::var("CIRCUIT_CORE").as_deref() == Ok("1"),
            workers: env_usize("CIRCUIT_WORKERS", 8),
            ..Default::default()
        };
        let (compacted, best, report) = placer.compact(layout, &compaction)?;
        let result = best.unwrap_or(placement);
        let document = result.rcell.to_string();
        let reparsed: crate::physical_cell::PhysicalCellDocument = document.parse()?;
        let build = reparsed.build()?;
        let verification = reparsed.verify(&build)?;
        println!(
            "CIRCUIT compacted dim={:?} blocks={} delays={:?} bounds={:?} removed={:?} delay_reductions={} elapsed={:?} rcell_failures={}",
            compacted.dim,
            result.block_count,
            result.delays,
            depth_bounds(placer.netlist()),
            report.removed,
            report.delay_reductions,
            report.elapsed,
            verification.failures.len()
        );
        print_attempt_times("CIRCUIT", &report);
        if let Ok(prefix) = std::env::var("CIRCUIT_WRITE") {
            std::fs::write(format!("{prefix}.rcell"), document)?;
            crate::nbt::NBTRoot::from(&result.placed.world).save(format!("{prefix}.nbt"));
        }
        assert!(verification.failures.is_empty());
        Ok(result.placed.clone())
    })?;
    Ok(())
}

/// A tile that only passes its carry on: solved once with ghost slices,
/// then chained, the last torch must follow `cin` through every tile.
#[test]
fn carry_tile_chains_its_carry() {
    let mut logic = graph(&[("cin", "~ncin"), ("ncout", "~cin")]);
    logic.graph.remove_output("cin");
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let carry = CarryTiling {
        input: "ncin".to_owned(),
        output: "ncout".to_owned(),
    };
    let mut config = ExactPlacerConfig::new(DimSize(4, 2, 4));
    config.carry = Some(carry.clone());
    config.workers = 4;
    config.time_limit = Some(Duration::from_secs(60));
    let placement = expect_placed(&placer, &config);
    let tile = ExactLayout::from_placement(config.dim, &placement);
    println!("{}", placement.rcell);
    let chain = assemble_chain(placer.netlist(), &carry, &tile, 3, "carry-chain").unwrap();
    println!("{chain}");
    let build = chain.build().unwrap();
    let verification = chain.verify(&build).unwrap();
    assert_eq!(verification.cases, 2);
    assert!(
        verification.failures.is_empty(),
        "{:?}",
        verification.failures
    );
}

/// The full adder as a carry tile. The carry in arrives inverted (`ncin`,
/// read by the carry-in torch) and the carry out leaves inverted on a block
/// (`ncout`), whose torch is the next tile's carry-in torch.
///
/// The sum is `nor9`'s. The carry is not: `nor9`'s `cout = NOR(n1, n5)`
/// goes through the XNOR `n4`, which is not monotone, so when the operands
/// change the block glitches, the next tile's sum and carry turn the glitch
/// into several, and a 4-bit chain burned a torch out. `ncout = NOR(a, b) |
/// NOR(a, cin) | NOR(b, cin)` (every prime implicant) only falls while the
/// inputs only rise, and passes a glitch on as one glitch at most.
/// `xor_carry` restores `nor9`'s carry for comparison.
pub(super) fn carry_adder_graph(xor_carry: bool) -> LogicGraph {
    let mut assignments = vec![
        ("cin", "~ncin"),
        ("n1", "~(a|b)"),
        ("n2", "~(a|n1)"),
        ("n3", "~(b|n1)"),
        ("n4", "~(n2|n3)"),
        ("n5", "~(n4|cin)"),
        ("n6", "~(n4|n5)"),
        ("n7", "~(cin|n5)"),
        ("s", "~(n6|n7)"),
    ];
    if xor_carry {
        assignments.push(("ncout", "n1|n5"));
    } else {
        assignments.push(("m1", "~(a|cin)"));
        assignments.push(("m2", "~(b|cin)"));
        // `m1 | m2` as a net of its own (an OR is a NOT over a NOR), so
        // construction ORs two terms at a time onto a block.
        assignments.push(("mm", "~(~(m1|m2))"));
        assignments.push(("ncout", "n1|mm"));
    }
    let mut logic = graph(&assignments);
    for name in [
        "cin", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "m1", "m2", "mm",
    ] {
        logic.graph.remove_output(name);
    }
    logic
}

#[test]
fn carry_adder_netlist_keeps_the_carry_terms_apart() {
    let netlist = NorNetlist::from_logic_graph(&carry_adder_graph(false)).unwrap();
    println!("{:?}", netlist.summary());
    let ncout = netlist
        .outputs
        .iter()
        .find(|(name, _)| name == "ncout")
        .unwrap()
        .1;
    // ncout = NOT(NOR(n1, mm)), mm = NOT(NOR(m1, m2)).
    let [inner] = netlist.nets[ncout].gate_inputs[..] else {
        panic!("ncout is a NOT");
    };
    assert_eq!(netlist.nets[inner].gate_inputs.len(), 2);
}

/// The carry interface of `carry_adder_graph`.
fn adder_carry() -> CarryTiling {
    CarryTiling {
        input: "ncin".to_owned(),
        output: "ncout".to_owned(),
    }
}

/// Writes an RCELL file again with its settled world and interface, for
/// fixtures and the viewer: `CELL_SOURCE=<rcell> CELL_OUT=<dir>/<name>`
/// (`write_cell`), after checking every case.
#[test]
#[ignore = "export; run explicitly with --nocapture"]
fn export_rcell_cell() -> eyre::Result<()> {
    let source = std::fs::read_to_string(std::env::var("CELL_SOURCE")?)?;
    let out = std::path::PathBuf::from(std::env::var("CELL_OUT")?);
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let build = document.build()?;
    let verification = document.verify(&build)?;
    eyre::ensure!(
        verification.failures.is_empty(),
        "{:?}",
        verification.failures
    );
    let directory = out.parent().unwrap_or(std::path::Path::new("."));
    let name = out
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| eyre::eyre!("CELL_OUT needs a file name"))?;
    write_cell(directory, name, &document, &build)
}

/// Writes a cell to `directory` as `<name>.rcell`, its settled world as
/// `<name>.nbt`, and its interface metadata (inputs and outputs, for the
/// viewer) as `<name>.outputs.json`.
fn write_cell(
    directory: &std::path::Path,
    name: &str,
    document: &crate::physical_cell::PhysicalCellDocument,
    build: &crate::physical_cell::PhysicalCellBuild,
) -> eyre::Result<()> {
    std::fs::create_dir_all(directory)?;
    let path = directory.join(name);
    std::fs::write(path.with_extension("rcell"), document.to_string())?;
    crate::nbt::NBTRoot::from(&document.export_world(build)).save(path.with_extension("nbt"));
    std::fs::write(
        path.with_extension("outputs.json"),
        serde_json::to_string_pretty(&document.interface_json())?,
    )?;
    println!("TILE wrote {}.{{rcell,nbt,outputs.json}}", path.display());
    Ok(())
}

/// File names of the kept cells: the tile by its own size (without the ghost
/// slices), a chain by its bits and box.
fn tile_file_name(size: DimSize) -> String {
    format!(
        "adder-carry-tile-{}x{}x{}",
        size.0 - CarryTiling::GHOST,
        size.1,
        size.2
    )
}

fn chain_file_name(bits: usize, size: DimSize) -> String {
    format!("adder-carry-chain{bits}-{}x{}x{}", size.0, size.1, size.2)
}

/// One run from the netlist to the files: builds the full-adder carry tile
/// (`docs/carry_tiles.md`), compacts it, chains it, checks every chain of
/// 1..=`TILE_BITS` bits in every case and the `TILE_LONG_BITS` chains with
/// sampled cases and a random input walk, and writes the tile and the
/// `TILE_WRITE_BITS` chains to `TILE_OUT` (`.rcell`, settled `.nbt`,
/// `.outputs.json`). With the defaults it takes about an hour, most of it
/// compaction (construction alone gives a valid but large tile in minutes).
///
/// Knobs: `TILE_OUT` (`target/carry-adder`), `TILE_BITS` (4),
/// `TILE_LONG_BITS` (`8,16`; empty for none), `TILE_WRITE_BITS` (`4`),
/// `TILE_SAMPLES` (200), `TILE_WALK` (200), `TILE_COMPACT_SECONDS` (2400),
/// `TILE_TIMING=1` (timing-first compaction, `CompactionConfig::timing`)
/// with `TILE_DELAY_OUTPUTS` (`ncout,s`), `TILE_DELAY_WINDOW` (3) and
/// `TILE_MAX_DELAY_WINDOW` (5), `TILE_STEP_TIMING=<seconds>`
/// (`ConstructionConfig::step_timing`),
/// `TILE_SOURCE=<tile .rcell>` (compact and check that tile instead of
/// constructing one), `TILE_PROGRESS=<directory>` (every accepted step as a
/// frame for the viewer), `TILE_SNAPSHOT=<dir>.snapshot` (run inside a
/// compilation snapshot, whose `.rsnap` holds the frames); construction: `TILE_WIDTH` (2), `TILE_HEIGHT` (10),
/// `TILE_WINDOW`, `TILE_MAX_WINDOW`, `TILE_STEP_SECONDS`,
/// `TILE_CARRY_SECONDS` (180, the carry-out step), `TILE_RESTART_SECONDS`
/// (600), `TILE_RESTARTS` (7), `TILE_SEED`, `TILE_WORKERS`; experiments:
/// `TILE_CARRY=xor` (`nor9`'s carry), `TILE_NETLIST=carry` (the carry
/// alone), `TILE_MODEL_PARAMS`.
#[test]
#[ignore = "builds the carry tile and its chains; run explicitly with --nocapture"]
fn synthesize_carry_adder() -> eyre::Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();
    let xor_carry = std::env::var("TILE_CARRY").as_deref() == Ok("xor");
    // `TILE_NETLIST=carry`: the monotone carry alone, no sum.
    let carry_only = std::env::var("TILE_NETLIST").as_deref() == Ok("carry");
    let logic = if carry_only {
        let mut logic = graph(&[
            ("cin", "~ncin"),
            ("n1", "~(a|b)"),
            ("m1", "~(a|cin)"),
            ("m2", "~(b|cin)"),
            ("ncout", "n1|m1|m2"),
        ]);
        for name in ["cin", "n1", "m1", "m2"] {
            logic.graph.remove_output(name);
        }
        logic
    } else {
        carry_adder_graph(xor_carry)
    };
    let placer = ExactLocalPlacer::new(&logic)?.with_name("exact-adder-carry-tile");
    let carry = adder_carry();
    let out = std::path::PathBuf::from(
        std::env::var("TILE_OUT").unwrap_or_else(|_| "target/carry-adder".to_owned()),
    );
    let width = env_usize("TILE_WIDTH", 2);
    let input_policies = [
        ("a".to_owned(), InputPolicy::MinYFace),
        ("b".to_owned(), InputPolicy::MinYFace),
    ]
    .into_iter()
    .collect::<BTreeMap<_, _>>();
    let output_policies = [("s".to_owned(), OutputPolicy::MaxYFace)]
        .into_iter()
        .filter(|_| !carry_only)
        .collect::<BTreeMap<_, _>>();
    // `nor9`'s carry is not monotone; without this its tile cannot be placed.
    let mut model_params = if xor_carry {
        [("monotone_signals".to_owned(), rsdsl::IValue::Bool(false))]
            .into_iter()
            .collect()
    } else {
        BTreeMap::new()
    };
    model_params.extend(model_params_from_env("TILE_MODEL_PARAMS"));
    let construction = ConstructionConfig {
        width: CarryTiling::GHOST + width,
        model_params: model_params.clone(),
        height: env_usize("TILE_HEIGHT", 10),
        window: env_usize("TILE_WINDOW", 2),
        max_window: env_usize("TILE_MAX_WINDOW", 5),
        step_time_limit: Duration::from_secs(env_usize("TILE_STEP_SECONDS", 60) as u64),
        carry_step_time_limit: Some(Duration::from_secs(
            env_usize("TILE_CARRY_SECONDS", 180) as u64
        )),
        workers: env_usize("TILE_WORKERS", 8),
        seed: env_usize("TILE_SEED", 1) as u32,
        max_restarts: env_usize("TILE_RESTARTS", 7),
        restart_after: Some(Duration::from_secs(
            env_usize("TILE_RESTART_SECONDS", 600) as u64
        )),
        input_policies,
        output_policies: output_policies.clone(),
        carry: Some(carry.clone()),
        progress: std::env::var("TILE_PROGRESS").ok().map(Into::into),
        step_timing: std::env::var("TILE_STEP_TIMING")
            .ok()
            .map(|seconds| Duration::from_secs(seconds.parse().expect("TILE_STEP_TIMING seconds"))),
        ..Default::default()
    };
    let compaction = CompactionConfig {
        progress: std::env::var("TILE_PROGRESS").ok().map(Into::into),
        workers: env_usize("TILE_WORKERS", 8),
        seed: env_usize("TILE_SEED", 1) as u32,
        time_limit: Some(Duration::from_secs(
            env_usize("TILE_COMPACT_SECONDS", 2400) as u64
        )),
        output_policies,
        carry: Some(carry.clone()),
        model_params,
        timing: std::env::var("TILE_TIMING").as_deref() == Ok("1"),
        delay_outputs: std::env::var("TILE_DELAY_OUTPUTS")
            .unwrap_or_else(|_| "ncout,s".to_owned())
            .split(',')
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
            .collect(),
        delay_window: env_usize("TILE_DELAY_WINDOW", 3),
        max_delay_window: env_usize("TILE_MAX_DELAY_WINDOW", 5),
        ..Default::default()
    };
    with_snapshot("TILE_SNAPSHOT", "adder-carry-tile", || {
        let started = std::time::Instant::now();
        let (layout, placement) = if let Ok(source) = std::env::var("TILE_SOURCE") {
            // Compact an earlier tile further instead of constructing one.
            let document: crate::physical_cell::PhysicalCellDocument =
                std::fs::read_to_string(source)?.parse()?;
            let layout = ExactLayout::from_rcell(&document)?;
            let exact = placer.window_config(&layout, 1, (0, 0), None, &compaction)?;
            let ExactOutcome::Placed(placement) = placer.place(&exact)?.0 else {
                eyre::bail!("the source tile does not verify under the model");
            };
            (layout, *placement)
        } else {
            let (layout, placement, report) = placer.construct(&construction)?;
            println!(
                "TILE constructed dim={:?} blocks={} seed={} restarts={} steps={:?} elapsed={:?}",
                layout.dim,
                placement.block_count,
                report.seed,
                report.restarts.len(),
                report.steps,
                report.elapsed
            );
            (layout, placement)
        };
        println!(
            "TILE start dim={:?} blocks={} delays={:?}",
            layout.dim,
            placement.block_count,
            layout.timing()?.outputs
        );
        let (compacted, best, report) = placer.compact(layout, &compaction)?;
        print_attempt_times("TILE", &report);
        let tile = best.unwrap_or(placement);
        println!(
            "TILE compacted dim={:?} blocks={} delays={:?} removed={:?} reductions={} delay_reductions={} elapsed={:?}",
            compacted.dim,
            tile.block_count,
            compacted.timing()?.outputs,
            report.removed,
            report.block_reductions,
            report.delay_reductions,
            report.elapsed
        );
        println!("{}", tile.rcell);
        let tile_build = tile.rcell.build()?;
        write_cell(
            &out,
            &tile_file_name(tile.rcell.size),
            &tile.rcell,
            &tile_build,
        )?;

        let bit_list = |name: &str, default: &str| {
            std::env::var(name)
                .unwrap_or_else(|_| default.to_owned())
                .split(',')
                .filter(|bits| !bits.is_empty())
                .map(|bits| bits.parse::<usize>())
                .collect::<Result<Vec<_>, _>>()
        };
        let write_bits = bit_list("TILE_WRITE_BITS", "4")?;
        let long_bits = if carry_only {
            Vec::new()
        } else {
            bit_list("TILE_LONG_BITS", "8,16")?
        };
        let exhaustive_bits = env_usize("TILE_BITS", 4);
        let mut failures = Vec::new();
        let all_bits = (1..=exhaustive_bits)
            .chain(long_bits.iter().copied())
            .chain(write_bits.iter().copied())
            .collect::<BTreeSet<_>>();
        for bits in all_bits {
            let chain = assemble_chain(
                placer.netlist(),
                &carry,
                &compacted,
                bits,
                &format!("exact-adder-carry-chain{bits}"),
            )?;
            let build = chain.build()?;
            let timing = ExactLayout::from_rcell(&chain)?.timing()?;
            println!(
                "TILE chain bits={bits} ticks cout={:?} slowest={:?}",
                timing.output("cout"),
                timing.critical()
            );
            if bits <= exhaustive_bits {
                let verification = chain.verify(&build)?;
                println!(
                    "TILE chain bits={bits} dim={:?} cases={} failures={}",
                    chain.size,
                    verification.cases,
                    verification.failures.len()
                );
                if let Some(failure) = verification.failures.first() {
                    failures.push(format!("{bits} bits: {:?}", failure.inputs));
                }
            }
            if long_bits.contains(&bits) {
                for failure in sample_adder_chain(
                    &build,
                    bits,
                    env_usize("TILE_SAMPLES", 200),
                    env_usize("TILE_WALK", 200),
                    env_usize("TILE_SEED", 1) as u64,
                )? {
                    failures.push(format!("{bits} bits: {failure}"));
                }
            }
            if write_bits.contains(&bits) {
                write_cell(&out, &chain_file_name(bits, chain.size), &chain, &build)?;
            }
        }
        println!(
            "TILE done in {:?}: tile {:?} with {} blocks, {} failures",
            started.elapsed(),
            compacted.dim,
            tile.block_count,
            failures.len()
        );
        for failure in failures.iter().take(5) {
            println!("  {failure}");
        }
        eyre::ensure!(failures.is_empty(), "a chain fails");
        Ok(tile.placed.clone())
    })?;
    Ok(())
}

/// Chains a full-adder tile RCELL (from `synthesize_carry_adder`) for
/// 1..=`TILE_BITS` bits and reports each chain's failing cases:
/// `TILE_SOURCE=<tile .rcell>`, `TILE_BITS` (6), `TILE_CARRY=xor` (a tile
/// built with `nor9`'s carry), `TILE_OUT=<directory>` (writes the chains).
#[test]
#[ignore = "carry chain check of a tile file; run explicitly with --nocapture"]
fn check_carry_adder_chain() -> eyre::Result<()> {
    let source = std::fs::read_to_string(std::env::var("TILE_SOURCE")?)?;
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let tile = ExactLayout::from_rcell(&document)?;
    let xor_carry = std::env::var("TILE_CARRY").as_deref() == Ok("xor");
    let placer = ExactLocalPlacer::new(&carry_adder_graph(xor_carry))?;
    for bits in 1..=env_usize("TILE_BITS", 6) {
        let chain = assemble_chain(
            placer.netlist(),
            &adder_carry(),
            &tile,
            bits,
            "exact-adder-chain",
        )?;
        let build = chain.build()?;
        let verification = chain.verify(&build)?;
        println!(
            "CHAIN bits={bits} cases={} failures={} first={:?}",
            verification.cases,
            verification.failures.len(),
            verification.failures.first().map(|failure| &failure.inputs)
        );
        if let Ok(directory) = std::env::var("TILE_OUT") {
            write_cell(
                std::path::Path::new(&directory),
                &chain_file_name(bits, chain.size),
                &chain,
                &build,
            )?;
        }
    }
    Ok(())
}

/// Places only the monotone carry of `carry_adder_graph` (`n1`, `m1`, `m2`
/// and the carry-out block) as a tile, in one solve, to tell a hard carry
/// step from an impossible one: `CARRY_DIM` (4x5x5, ghost slices included),
/// `CARRY_SECONDS` (120), `CARRY_WORKERS` (8), `CARRY_MODEL_PARAMS`
/// (for example `seam_isolation=false`).
#[test]
#[ignore = "carry tile feasibility probe; run explicitly with --nocapture"]
fn diagnose_carry_only_tile() -> eyre::Result<()> {
    let mut logic = graph(&[
        ("cin", "~ncin"),
        ("n1", "~(a|b)"),
        ("m1", "~(a|cin)"),
        ("m2", "~(b|cin)"),
        ("ncout", "n1|m1|m2"),
    ]);
    for name in ["cin", "n1", "m1", "m2"] {
        logic.graph.remove_output(name);
    }
    let placer = ExactLocalPlacer::new(&logic)?.with_name("carry-only-tile");
    let dim_text = std::env::var("CARRY_DIM").unwrap_or_else(|_| "4x5x5".to_owned());
    let parts = dim_text
        .split('x')
        .map(|part| part.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let mut config = ExactPlacerConfig::new(DimSize(parts[0], parts[1], parts[2]));
    config.carry = Some(CarryTiling {
        input: "ncin".to_owned(),
        output: "ncout".to_owned(),
    });
    config.workers = env_usize("CARRY_WORKERS", 8);
    config.time_limit = Some(Duration::from_secs(env_usize("CARRY_SECONDS", 120) as u64));
    config.model_params = model_params_from_env("CARRY_MODEL_PARAMS");
    let started = std::time::Instant::now();
    let (outcome, stats) = placer.place(&config)?;
    match outcome {
        ExactOutcome::Placed(placement) => {
            println!(
                "CARRY placed blocks={} in {:?}",
                placement.block_count,
                started.elapsed()
            );
            println!("{}", placement.rcell);
        }
        other => println!(
            "CARRY {other:?} in {:?} vars={} clauses={}",
            started.elapsed(),
            stats.variables,
            stats.clauses
        ),
    }
    Ok(())
}

/// The monotone carry as an ordinary cell (switches `a`, `b`, `cin`, output
/// `cout` on a torch), to compare with `diagnose_carry_only_tile`:
/// `CARRY_DIM` (2x6x6), `CARRY_SECONDS` (120), `CARRY_WORKERS` (8);
/// `CARRY_CONSTRUCT=1` builds it gate by gate instead (`CARRY_HEIGHT`, 6).
#[test]
#[ignore = "carry cell probe; run explicitly with --nocapture"]
fn diagnose_monotone_carry_cell() -> eyre::Result<()> {
    let mut logic = graph(&[
        ("n1", "~(a|b)"),
        ("m1", "~(a|cin)"),
        ("m2", "~(b|cin)"),
        ("cout", "~(n1|m1|m2)"),
    ]);
    for name in ["n1", "m1", "m2"] {
        logic.graph.remove_output(name);
    }
    let placer = ExactLocalPlacer::new(&logic)?.with_name("monotone-carry");
    if std::env::var("CARRY_CONSTRUCT").as_deref() == Ok("1") {
        let (layout, placement, report) = placer.construct(&ConstructionConfig {
            height: env_usize("CARRY_HEIGHT", 6),
            ..Default::default()
        })?;
        println!(
            "CARRY constructed dim={:?} blocks={} steps={:?}",
            layout.dim, placement.block_count, report.steps
        );
        println!("{}", placement.rcell);
        return Ok(());
    }
    let dim_text = std::env::var("CARRY_DIM").unwrap_or_else(|_| "2x6x6".to_owned());
    let parts = dim_text
        .split('x')
        .map(|part| part.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let mut config = ExactPlacerConfig::new(DimSize(parts[0], parts[1], parts[2]));
    config.workers = env_usize("CARRY_WORKERS", 8);
    config.time_limit = Some(Duration::from_secs(env_usize("CARRY_SECONDS", 120) as u64));
    let started = std::time::Instant::now();
    let (outcome, stats) = placer.place(&config)?;
    match outcome {
        ExactOutcome::Placed(placement) => {
            println!(
                "CARRY placed blocks={} in {:?}",
                placement.block_count,
                started.elapsed()
            );
            println!("{}", placement.rcell);
        }
        other => println!(
            "CARRY {other:?} in {:?} vars={} clauses={}",
            started.elapsed(),
            stats.variables,
            stats.clauses
        ),
    }
    Ok(())
}

/// What output `name` of an n-bit ripple-carry adder chain shows for
/// `a + b + cin`: `s{i}` the sum bits, `ncout{i}` the complement of the carry
/// out of bit `i`, `cout` the last carry.
fn expected_chain_output(name: &str, bits: usize, a: u64, b: u64, cin: bool) -> Option<bool> {
    let sum = a + b + u64::from(cin);
    if name == "cout" {
        return Some(sum >> bits & 1 == 1);
    }
    if let Some(bit) = name.strip_prefix("ncout") {
        let bit = bit.parse::<usize>().ok()?;
        let low = (1u64 << (bit + 1)) - 1;
        let carry = ((a & low) + (b & low) + u64::from(cin)) >> (bit + 1) & 1 == 1;
        return Some(!carry);
    }
    let bit = name.strip_prefix('s')?.parse::<usize>().ok()?;
    Some(sum >> bit & 1 == 1)
}

/// Checks an assembled full-adder chain against `a + b + cin` without
/// enumerating every case: worst-case carry patterns (full propagation,
/// generation at every bit, alternation) and `samples` random cases, each
/// from a settled start, then a random walk of `walk` input changes on one
/// simulator (every output after each change, no burned-out torch).
/// Returns the failures.
fn sample_adder_chain(
    build: &crate::physical_cell::PhysicalCellBuild,
    bits: usize,
    samples: usize,
    walk: usize,
    seed: u64,
) -> eyre::Result<Vec<String>> {
    use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
    use crate::world::World;

    let mask = (1u64 << bits) - 1;
    let assignment = |a: u64, b: u64, cin: bool| {
        let mut inputs = BTreeMap::new();
        for bit in 0..bits {
            inputs.insert(format!("a{bit}"), a >> bit & 1 == 1);
            inputs.insert(format!("b{bit}"), b >> bit & 1 == 1);
        }
        inputs.insert("cin".to_owned(), cin);
        inputs
    };
    let check = |simulator: &Simulator, a: u64, b: u64, cin: bool| -> Result<(), String> {
        for (name, position) in build.observations() {
            let expected = expected_chain_output(name, bits, a, b, cin)
                .ok_or_else(|| format!("output {name} is not an adder output"))?;
            if simulator.world()[position].kind.is_powered() != expected {
                return Err(format!("{name} wrong for {a} + {b} + {}", u8::from(cin)));
            }
        }
        for (position, block) in simulator.world().iter_block() {
            if block.kind.is_torch() && simulator.is_torch_burned_out(position) {
                return Err(format!(
                    "torch {position:?} burned out at {a} + {b} + {}",
                    u8::from(cin)
                ));
            }
        }
        Ok(())
    };
    let drive = |simulator: &mut Simulator, inputs: &BTreeMap<String, bool>| -> eyre::Result<()> {
        let contacts = inputs
            .iter()
            .flat_map(|(name, &value)| {
                build.input_contacts[name]
                    .iter()
                    .map(move |position| (*position, value))
            })
            .collect();
        simulator.drive_inputs_with_limits(contacts, 4096, 1_000_000)?;
        Ok(())
    };
    let world = World::from(&build.world);
    let settled = || {
        Simulator::from_settled_with_limits_and_trace(&world, 4096, 1_000_000, 0)
            .map_err(|error| eyre::eyre!(error.message().to_owned()))
    };
    let mut seed = seed | 1;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let alternating = 0x5555_5555_5555_5555 & mask;
    let mut cases = vec![
        (0, mask, false),
        (0, mask, true),
        (mask, mask, false),
        (mask, mask, true),
        (mask, 0, true),
        (1, mask, false),
        (alternating, !alternating & mask, true),
        (alternating, alternating, false),
    ];
    for _ in 0..samples {
        cases.push((random() & mask, random() & mask, random() & 1 == 1));
    }
    let mut failures = Vec::new();
    for &(a, b, cin) in &cases {
        let mut simulator = settled()?;
        drive(&mut simulator, &assignment(a, b, cin))?;
        if let Err(failure) = check(&simulator, a, b, cin) {
            failures.push(failure);
        }
    }
    let mut simulator = settled()?;
    for _ in 0..walk {
        let (a, b, cin) = (random() & mask, random() & mask, random() & 1 == 1);
        simulator.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        drive(&mut simulator, &assignment(a, b, cin))?;
        if let Err(failure) = check(&simulator, a, b, cin) {
            failures.push(format!("walk: {failure}"));
            simulator = settled()?;
        }
    }
    println!(
        "CHAIN bits={bits} sampled cases={} walk={walk} failures={}",
        cases.len(),
        failures.len()
    );
    Ok(failures)
}

/// Checks a long chain of a full-adder tile file with `sample_adder_chain`:
/// `TILE_SOURCE=<tile .rcell>`, `TILE_BITS` (8), `TILE_SAMPLES` (200),
/// `TILE_WALK` (200), `TILE_SEED` (1), `TILE_OUT=<directory>` (writes the chain).
#[test]
#[ignore = "long carry chain check of a tile file; run explicitly with --nocapture"]
fn check_long_carry_adder_chain() -> eyre::Result<()> {
    let source = std::fs::read_to_string(std::env::var("TILE_SOURCE")?)?;
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let tile = ExactLayout::from_rcell(&document)?;
    let placer = ExactLocalPlacer::new(&carry_adder_graph(false))?;
    let bits = env_usize("TILE_BITS", 8);
    let chain = assemble_chain(
        placer.netlist(),
        &adder_carry(),
        &tile,
        bits,
        "exact-adder-chain",
    )?;
    let build = chain.build()?;
    if let Ok(directory) = std::env::var("TILE_OUT") {
        write_cell(
            std::path::Path::new(&directory),
            &chain_file_name(bits, chain.size),
            &chain,
            &build,
        )?;
    }
    let failures = sample_adder_chain(
        &build,
        bits,
        env_usize("TILE_SAMPLES", 200),
        env_usize("TILE_WALK", 200),
        env_usize("TILE_SEED", 1) as u64,
    )?;
    for failure in failures.iter().take(5) {
        println!("  {failure}");
    }
    eyre::ensure!(failures.is_empty(), "the chain fails");
    Ok(())
}

/// Prints the torch toggles in one case of a chained full-adder tile:
/// `TILE_SOURCE`, `TILE_BITS` (8), `TILE_CASE=a,b,cin` (85,170,1),
/// `TILE_TRACE_X` (only torches at this X; all by default).
#[test]
#[ignore = "carry chain trace; run explicitly with --nocapture"]
fn trace_carry_adder_chain_case() -> eyre::Result<()> {
    use crate::world::simulator::Simulator;
    use crate::world::World;

    let source = std::fs::read_to_string(std::env::var("TILE_SOURCE")?)?;
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let tile = ExactLayout::from_rcell(&document)?;
    let placer = ExactLocalPlacer::new(&carry_adder_graph(false))?;
    let carry = CarryTiling {
        input: "ncin".to_owned(),
        output: "ncout".to_owned(),
    };
    let bits = env_usize("TILE_BITS", 8);
    let chain = assemble_chain(placer.netlist(), &carry, &tile, bits, "exact-adder-chain")?;
    let build = chain.build()?;
    let case = std::env::var("TILE_CASE").unwrap_or_else(|_| "85,170,1".to_owned());
    let values = case
        .split(',')
        .map(|value| value.parse::<u64>())
        .collect::<Result<Vec<_>, _>>()?;
    let mut simulator = Simulator::from_settled_with_limits_and_trace(
        &World::from(&build.world),
        4096,
        1_000_000,
        0,
    )
    .map_err(|error| eyre::eyre!(error.message().to_owned()))?;
    simulator.set_trace_limit(1_000_000);
    let mut contacts = Vec::new();
    for bit in 0..bits {
        for (name, value) in [("a", values[0]), ("b", values[1])] {
            for position in &build.input_contacts[&format!("{name}{bit}")] {
                contacts.push((*position, value >> bit & 1 == 1));
            }
        }
    }
    for position in &build.input_contacts["cin"] {
        contacts.push((*position, values[2] == 1));
    }
    simulator.drive_inputs_with_limits(contacts, 4096, 1_000_000)?;
    let only_x = std::env::var("TILE_TRACE_X")
        .ok()
        .and_then(|x| x.parse::<usize>().ok());
    // A torch's state as each event reaching it found it; a change between
    // two such events is a toggle.
    let mut toggles = BTreeMap::<[usize; 3], Vec<(usize, String)>>::new();
    for entry in simulator.trace() {
        if !entry.block_before.contains("Torch") {
            continue;
        }
        let states = toggles.entry(entry.target_position).or_default();
        if states
            .last()
            .is_none_or(|(_, before)| *before != entry.block_before)
        {
            states.push((entry.cycle, entry.block_before.clone()));
        }
    }
    for states in toggles.values_mut() {
        states.remove(0);
    }
    for (position, events) in &toggles {
        if only_x.is_some_and(|x| position[0] != x) {
            continue;
        }
        let burned = simulator.is_torch_burned_out(Position(position[0], position[1], position[2]));
        println!(
            "TORCH {position:?} toggles={} burned={burned} {:?}",
            events.len(),
            events
                .iter()
                .map(|(cycle, state)| format!(
                    "{cycle}:{}",
                    if state.contains("true") { "on" } else { "off" }
                ))
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

/// The kept full-adder carry tile still satisfies the model with every cell
/// fixed, and two copies chain into a 2-bit adder.
#[test]
fn carry_adder_tile_fixture_satisfies_the_model_and_chains() -> eyre::Result<()> {
    let source = include_str!("../../../../../test/adder-carry-tile-2x16x10.rcell");
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let tile = ExactLayout::from_rcell(&document)?;
    let placer = ExactLocalPlacer::new(&carry_adder_graph(false))?;
    let carry = CarryTiling {
        input: "ncin".to_owned(),
        output: "ncout".to_owned(),
    };
    let compaction = CompactionConfig {
        workers: 1,
        carry: Some(carry.clone()),
        output_policies: [("s".to_owned(), OutputPolicy::MaxYFace)]
            .into_iter()
            .collect(),
        ..Default::default()
    };
    let exact = placer.window_config(&tile, 1, (0, 0), None, &compaction)?;
    assert!(matches!(placer.place(&exact)?.0, ExactOutcome::Placed(_)));
    let chain = assemble_chain(placer.netlist(), &carry, &tile, 2, "chain")?;
    let build = chain.build()?;
    let verification = chain.verify(&build)?;
    assert_eq!(verification.cases, 32);
    assert!(verification.failures.is_empty());
    Ok(())
}

/// A fixture read for timing tests: the placer, the layout with the
/// netlist's output names, and the compaction settings that fix it.
fn timing_fixture(name: &str) -> eyre::Result<(ExactLocalPlacer, ExactLayout, CompactionConfig)> {
    let (source, graph, carry) = match name {
        "full-adder-2x8x8" => (
            include_str!("../../../../../test/full-adder-exact-optimized-2x8x8.rcell"),
            full_adder_graph("nor9"),
            None,
        ),
        "full-adder-2x13x7" => (
            include_str!("../../../../../test/full-adder-exact-2x13x7.rcell"),
            full_adder_graph("nor9"),
            None,
        ),
        "carry-tile-2x16x10" => (
            include_str!("../../../../../test/adder-carry-tile-2x16x10.rcell"),
            carry_adder_graph(false),
            Some(adder_carry()),
        ),
        other => eyre::bail!("no timing fixture `{other}`"),
    };
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let mut layout = ExactLayout::from_rcell(&document)?;
    for (output, _) in layout.outputs.iter_mut() {
        if output == "sum" {
            *output = "s".to_owned();
        }
    }
    let placer = ExactLocalPlacer::new(&graph)?;
    let compaction = CompactionConfig {
        workers: 1,
        carry,
        output_policies: [("s".to_owned(), OutputPolicy::MaxYFace)]
            .into_iter()
            .collect(),
        ..Default::default()
    };
    Ok((placer, layout, compaction))
}

/// The model with `timing` accepts each fixture with every output's delay
/// at the static timing analysis' value and rejects it with any one output a
/// tick sooner, so `timing.rs` mirrors the model's power relations.
#[test]
fn static_timing_matches_the_model() -> eyre::Result<()> {
    for name in [
        "full-adder-2x8x8",
        "full-adder-2x13x7",
        "carry-tile-2x16x10",
    ] {
        let (placer, layout, compaction) = timing_fixture(name)?;
        let timing = analyze_timing(layout.dim, &layout.cells, &layout.outputs)?;
        assert_eq!(timing.outputs.len(), layout.outputs.len());
        let longest = timing.arrival.values().copied().max().unwrap_or(0);
        let mut exact = placer.window_config(&layout, 1, (0, 0), None, &compaction)?;
        exact.timing = true;
        exact.stage_levels = longest + 1;
        exact.output_delays = timing.outputs.iter().cloned().collect();
        let (outcome, _) = placer.place(&exact)?;
        let ExactOutcome::Placed(placement) = outcome else {
            panic!("{name}: the model rejects the layout at its own delays {timing:?}");
        };
        assert_eq!(placement.delays, exact.output_delays, "{name}");
        for (output, ticks) in &timing.outputs {
            let mut sooner = exact.clone();
            sooner.output_delays.insert(output.clone(), ticks - 1);
            let (outcome, _) = placer.place(&sooner)?;
            assert!(
                matches!(outcome, ExactOutcome::Infeasible),
                "{name}: `{output}` in {} ticks should be infeasible",
                ticks - 1
            );
        }
    }
    Ok(())
}

/// Delays of the fixtures, their logic-depth bounds, and each slowest path:
/// `cargo test --release --lib report_fixture_timing -- --ignored --nocapture`.
#[test]
#[ignore = "report; run explicitly with --nocapture"]
fn report_fixture_timing() -> eyre::Result<()> {
    for name in [
        "full-adder-2x8x8",
        "full-adder-2x13x7",
        "carry-tile-2x16x10",
    ] {
        let (placer, layout, _) = timing_fixture(name)?;
        let timing = analyze_timing(layout.dim, &layout.cells, &layout.outputs)?;
        println!(
            "TIMING {name} outputs={:?} bounds={:?}",
            timing.outputs,
            depth_bounds(placer.netlist())
        );
        let show = |timing: &Timing, label: &str| {
            let Some((output, ticks)) = timing.critical() else {
                return;
            };
            let position = layout
                .outputs
                .iter()
                .find(|(name, _)| name == output)
                .unwrap()
                .1;
            let path = timing
                .path(position)
                .into_iter()
                .map(|position| {
                    format!(
                        "{:?}@({},{},{})={}",
                        layout
                            .cells
                            .get(&position)
                            .copied()
                            .unwrap_or(CellKind::Air),
                        position.0,
                        position.1,
                        position.2,
                        timing.arrival[&position]
                    )
                })
                .collect::<Vec<_>>();
            println!("  {label} {output} {ticks}: {}", path.join(" -> "));
        };
        show(&timing, "critical");
        for (input, position, _) in &layout.inputs {
            let from = analyze_timing_from(layout.dim, &layout.cells, &layout.outputs, *position)?;
            println!("  from {input}: {:?}", from.outputs);
            if std::env::var("TIMING_PATHS").is_ok() {
                show(&from, &format!("from {input}:"));
            }
        }
    }
    let chain: crate::physical_cell::PhysicalCellDocument =
        include_str!("../../../../../test/adder-carry-chain4-13x16x10.rcell").parse()?;
    let timing = ExactLayout::from_rcell(&chain)?.timing()?;
    println!(
        "TIMING carry-chain4 cout={:?} slowest={:?}",
        timing.output("cout"),
        timing.critical()
    );
    let (placer, tile, _) = timing_fixture("carry-tile-2x16x10")?;
    for bits in [8, 16] {
        let chain = assemble_chain(placer.netlist(), &adder_carry(), &tile, bits, "chain")?;
        let timing = ExactLayout::from_rcell(&chain)?.timing()?;
        println!(
            "TIMING carry-chain{bits} cout={:?} slowest={:?}",
            timing.output("cout"),
            timing.critical()
        );
    }
    Ok(())
}

/// Minimizing the critical path of a one-solve cell ends at the logic depth
/// or with a proof that the box allows nothing sooner, and never ends slower
/// than an unconstrained layout.
#[test]
fn minimizing_delay_shortens_the_critical_path() -> eyre::Result<()> {
    // XOR is slower to prove: `diagnose_delay_bound` measures it. The
    // inverter must carry its signal the length of the box.
    for (graph, dim) in [
        (graph(&[("out", "~a")]), DimSize(1, 9, 3)),
        (graph(&[("out", "~(~(a|b)|c)")]), DimSize(2, 6, 3)),
    ] {
        let placer = ExactLocalPlacer::new(&graph)?;
        let mut config = ExactPlacerConfig::new(dim);
        config.time_limit = Some(Duration::from_secs(60));
        if dim.0 == 1 {
            config = config
                .with_input_site("a", Position(0, 0, 1), Direction::Bottom)
                .with_output_sites("out", (0..dim.2).map(|z| Position(0, dim.1 - 1, z)));
        }
        let first = expect_placed(&placer, &config);
        let (placement, proven) = placer.place_minimizing_delay(&config)?;
        let placement = placement.expect("a layout");
        let slowest = |delays: &BTreeMap<String, usize>| delays.values().copied().max().unwrap();
        let bound = depth_bounds(placer.netlist()).into_values().max().unwrap();
        println!(
            "DELAY {dim:?} unconstrained={:?} minimized={:?} bound={bound} proven={proven}",
            first.delays, placement.delays
        );
        assert!(proven);
        assert!(slowest(&placement.delays) <= slowest(&first.delays));
        // Both boxes have room for the logic depth.
        assert_eq!(slowest(&placement.delays), bound);
    }
    Ok(())
}

/// One solve of `DELAY_EXPR` (`a^b`) in `DELAY_DIM` (`2,6,4`) with every
/// output at most `DELAY_TICKS` (6) redstone ticks, for `DELAY_SECONDS` (120)
/// on `DELAY_WORKERS` (4): how hard is a delay bound for the solver?
/// `cargo test --release --lib diagnose_delay_bound -- --ignored --nocapture`.
#[test]
#[ignore = "diagnostic; run explicitly with --nocapture"]
fn diagnose_delay_bound() -> eyre::Result<()> {
    let expression = std::env::var("DELAY_EXPR").unwrap_or_else(|_| "a^b".to_owned());
    let dim = std::env::var("DELAY_DIM").unwrap_or_else(|_| "2,6,4".to_owned());
    let dim = dim
        .split(',')
        .map(|value| value.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let placer = ExactLocalPlacer::new(&graph(&[("out", expression.as_str())]))?;
    let mut config = ExactPlacerConfig::new(DimSize(dim[0], dim[1], dim[2]));
    config.workers = env_usize("DELAY_WORKERS", 4);
    config.time_limit = Some(Duration::from_secs(env_usize("DELAY_SECONDS", 120) as u64));
    config.timing = std::env::var("DELAY_TIMING").as_deref() != Ok("0");
    config.stage_levels = env_usize("DELAY_STAGES", config.stage_levels);
    if config.timing {
        config.output_delays = [("out".to_owned(), env_usize("DELAY_TICKS", 6))]
            .into_iter()
            .collect();
    }
    let started = std::time::Instant::now();
    let (outcome, stats) = placer.place(&config)?;
    let result = match &outcome {
        ExactOutcome::Placed(placement) => format!("placed {:?}", placement.delays),
        ExactOutcome::Infeasible => "infeasible".to_owned(),
        ExactOutcome::Unknown { .. } => "unknown".to_owned(),
    };
    println!(
        "DELAYBOUND {expression} {dim:?} ticks={:?} stages={} {result} vars={} clauses={} elapsed={:?}",
        config.output_delays.get("out"),
        config.stage_levels,
        stats.variables,
        stats.clauses,
        started.elapsed()
    );
    if let ExactOutcome::Placed(placement) = outcome {
        println!("{}", placement.rcell);
    }
    Ok(())
}

/// One timing-first compaction window of `WINDOW_SOURCE` (a full adder
/// `.rcell`), Y slices `WINDOW_LOW..WINDOW_LOW+3`, printing the outcome:
/// `cargo test --release --lib diagnose_timing_window -- --ignored --nocapture`.
#[test]
#[ignore = "diagnostic; run explicitly with --nocapture"]
fn diagnose_timing_window() -> eyre::Result<()> {
    let source = std::fs::read_to_string(std::env::var("WINDOW_SOURCE")?)?;
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let mut layout = ExactLayout::from_rcell(&document)?;
    let placer = ExactLocalPlacer::new(&full_adder_graph("nor9"))?;
    let compaction = CompactionConfig {
        timing: std::env::var("WINDOW_TIMING").as_deref() != Ok("0"),
        ..Default::default()
    };
    layout.delays = layout.timing()?.outputs.into_iter().collect();
    if std::env::var("WINDOW_GIVEN").as_deref() == Ok("1") {
        placer.read_signals(&mut layout, &CompactionConfig::default());
    }
    println!(
        "WINDOW delays={:?} outputs={:?} signals={}",
        layout.delays,
        layout.outputs,
        layout.signals.len()
    );
    let low = env_usize("WINDOW_LOW", 3);
    let size = env_usize("WINDOW_SIZE", 3);
    let exact = placer.window_config(&layout, 1, (low, low + size), None, &compaction)?;
    println!(
        "WINDOW timing={} stage_levels={} budgets={:?}",
        exact.timing, exact.stage_levels, exact.output_delays
    );
    let (outcome, stats) = placer.place(&exact)?;
    match outcome {
        ExactOutcome::Placed(placement) => println!("WINDOW placed {:?}", placement.delays),
        other => println!("WINDOW {other:?} {:?}", stats.solve_time),
    }
    Ok(())
}

/// Timing-first compaction never lets an output settle later, and shortens
/// a path that runs through repeaters when a window can.
#[test]
fn timing_compaction_keeps_and_shortens_delays() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")]))?;
    let dim = DimSize(1, 9, 3);
    let mut config = ExactPlacerConfig::new(dim)
        .with_input_site("a", Position(0, 0, 1), Direction::Bottom)
        .with_input_site("b", Position(0, 8, 1), Direction::Bottom)
        .with_output_sites("out", (0..dim.2).map(|z| Position(0, 4, z)));
    config.workers = 2;
    // A slow start: the first seed whose layout routes through repeaters.
    let mut start = None;
    for seed in 1..20 {
        config.seed = seed;
        let placement = expect_placed(&placer, &config);
        if placement.delays["out"] >= 3 {
            start = Some(placement);
            break;
        }
    }
    let start = start.expect("a layout with repeaters on the path");
    let layout = ExactLayout::from_placement(dim, &start);
    let compaction = CompactionConfig {
        workers: 2,
        timing: true,
        axes: Vec::new(),
        minimize_blocks: false,
        time_limit: Some(Duration::from_secs(60)),
        ..Default::default()
    };
    let (compacted, best, report) = placer.compact(layout, &compaction)?;
    let delays = compacted.timing()?.outputs;
    println!(
        "TIMINGCOMPACT start={:?} end={delays:?} reductions={}",
        start.delays, report.delay_reductions
    );
    assert!(best.is_some());
    assert!(delays[0].1 < start.delays["out"]);
    assert_eq!(delays[0].1, 1, "dust both ways into the torch's block");
    Ok(())
}

/// `source` with its `plane` blocks replaced by those of `solved` (same box
/// and glyph legend), keeping its name, comments, pins, and `expect` lines.
fn splice_planes(source: &str, solved: &str) -> eyre::Result<String> {
    let planes = |text: &str| {
        let mut blocks = Vec::new();
        let mut rest = text;
        while let Some(start) = rest.find("  plane ") {
            let end = start + rest[start..].find("\n  }\n").expect("closed plane") + 5;
            blocks.push(rest[start..end].to_owned());
            rest = &rest[end..];
        }
        blocks
    };
    let glyphs = |text: &str| {
        text.lines()
            .filter(|line| line.trim_start().starts_with("glyph "))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    eyre::ensure!(glyphs(source) == glyphs(solved), "the glyph legends differ");
    let (old, new) = (planes(source), planes(solved));
    eyre::ensure!(old.len() == new.len(), "the plane counts differ");
    let mut text = source.to_owned();
    for (old, new) in old.iter().zip(&new) {
        text = text.replacen(old.as_str(), new, 1);
    }
    Ok(text)
}

/// Repairs a full-adder `.rcell` that no longer verifies (after a physics
/// fix, say) by re-solving Y windows of `REPAIR_SOURCE`, nearest
/// `REPAIR_CENTER` (the middle) first and from 3 to 6 slices wide, keeping
/// every other cell, the pins, and the box. The first window layout that
/// passes every case and every settled transition, spliced into the source
/// file (`splice_planes`), is written to `REPAIR_OUT`:
/// `cargo test --release --lib repair_full_adder_rcell -- --ignored --nocapture`.
#[test]
#[ignore = "repair tool; run explicitly with --nocapture"]
fn repair_full_adder_rcell() -> eyre::Result<()> {
    let source_path = std::env::var("REPAIR_SOURCE")?;
    let source = std::fs::read_to_string(&source_path)?;
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let mut layout = ExactLayout::from_rcell(&document)?;
    for (output, _) in layout.outputs.iter_mut() {
        if output == "sum" {
            *output = "s".to_owned();
        }
    }
    let placer = ExactLocalPlacer::new(&full_adder_graph("nor9"))?;
    let compaction = CompactionConfig {
        workers: env_usize("REPAIR_WORKERS", 8),
        attempt_time_limit: Duration::from_secs(env_usize("REPAIR_SECONDS", 60) as u64),
        output_policies: [("s".to_owned(), OutputPolicy::MaxYFace)]
            .into_iter()
            .collect(),
        given_outside_signals: false,
        ..Default::default()
    };
    let center = env_usize("REPAIR_CENTER", layout.dim.1 / 2);
    let mut windows = (3..=6usize.min(layout.dim.1))
        .flat_map(|size| (0..=layout.dim.1 - size).map(move |low| (size, low)))
        .collect::<Vec<_>>();
    windows.sort_by_key(|&(size, low)| (size, (low + size / 2).abs_diff(center)));
    for (size, low) in windows {
        let mut exact = placer.window_config(&layout, 1, (low, low + size), None, &compaction)?;
        // A layout that passes every case may still burn a torch out while
        // the inputs change; block it and ask the window for another.
        for _ in 0..env_usize("REPAIR_TRIES", 8) {
            let started = std::time::Instant::now();
            let (outcome, _) = placer.place(&exact)?;
            let ExactOutcome::Placed(placement) = outcome else {
                println!(
                    "REPAIR window y{low}..{} {} in {:?}",
                    low + size,
                    if matches!(outcome, ExactOutcome::Infeasible) {
                        "infeasible"
                    } else {
                        "unknown"
                    },
                    started.elapsed()
                );
                break;
            };
            let text = splice_planes(&source, &placement.rcell.to_string())?;
            let repaired: crate::physical_cell::PhysicalCellDocument = text.parse()?;
            let build = repaired.build()?;
            assert!(repaired.verify(&build)?.failures.is_empty());
            if let Some(failure) = repaired.settled_transition_failure(&build)? {
                println!("REPAIR window y{low}..{} placed but {failure}", low + size);
                exact.blocked.push(
                    placement
                        .cells
                        .iter()
                        .copied()
                        .filter(|(position, _)| position.1 >= low && position.1 < low + size)
                        .collect(),
                );
                continue;
            }
            println!(
                "REPAIR window y{low}..{} blocks {} -> {} delays {:?}",
                low + size,
                layout.block_count(),
                placement.block_count,
                placement.delays
            );
            std::fs::write(std::env::var("REPAIR_OUT")?, text)?;
            return Ok(());
        }
    }
    eyre::bail!("no window repaired {source_path}")
}

/// Placement time of XOR 2x6x4 (8 workers, 60 s, as in
/// `exact_placer_builds_a_verified_xor`) over `XOR_SEEDS` (6) seeds with the
/// built-in model and, given `XOR_MODEL=<path>`, with that model too:
/// `cargo test --release --lib compare_xor_models -- --ignored --nocapture`.
#[test]
#[ignore = "measurement; run explicitly with --nocapture"]
fn compare_xor_models() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "a^b")])).unwrap();
    let seeds = env_usize("XOR_SEEDS", 6) as u32;
    let models = [None]
        .into_iter()
        .chain(std::env::var("XOR_MODEL").ok().map(Some))
        .collect::<Vec<_>>();
    for model in models {
        let mut times = Vec::new();
        for seed in 1..=seeds {
            let mut config = ExactPlacerConfig::new(DimSize(2, 6, 4));
            config.workers = 8;
            config.seed = seed;
            config.time_limit = Some(Duration::from_secs(60));
            config.model_file = model.clone().map(Into::into);
            let started = std::time::Instant::now();
            let (outcome, _) = placer.place(&config).unwrap();
            let ok = matches!(outcome, ExactOutcome::Placed(_));
            times.push(format!(
                "{}{:.1}",
                if ok { "" } else { "!" },
                started.elapsed().as_secs_f64()
            ));
        }
        println!(
            "XORMODEL {} {}",
            model.as_deref().unwrap_or("built-in"),
            times.join(" ")
        );
    }
}

/// Delays of any `.rcell` (`TIMING_SOURCE`), and the slowest path to each
/// output with its torches and repeaters counted:
/// `cargo test --release --lib report_rcell_timing -- --ignored --nocapture`.
#[test]
#[ignore = "report; run explicitly with --nocapture"]
fn report_rcell_timing() -> eyre::Result<()> {
    let source = std::fs::read_to_string(std::env::var("TIMING_SOURCE")?)?;
    let document: crate::physical_cell::PhysicalCellDocument = source.parse()?;
    let layout = ExactLayout::from_rcell(&document)?;
    let timing = layout.timing()?;
    let count = |predicate: fn(&CellKind) -> bool| {
        layout.cells.values().filter(|kind| predicate(kind)).count()
    };
    println!(
        "RCELLTIMING blocks={} torches={} repeaters={} dust={} outputs={:?}",
        layout.block_count(),
        count(|kind| matches!(kind, CellKind::Torch(_))),
        count(|kind| matches!(kind, CellKind::Repeater(_))),
        count(|kind| matches!(kind, CellKind::Dust)),
        timing.outputs
    );
    for (output, position) in &layout.outputs {
        let path = timing.path(*position);
        let kinds = path
            .iter()
            .map(|position| layout.cells.get(position).copied().unwrap_or(CellKind::Air))
            .collect::<Vec<_>>();
        println!(
            "RCELLTIMING path {output}: {} torches, {} repeaters, {} cells: {}",
            kinds
                .iter()
                .filter(|kind| matches!(kind, CellKind::Torch(_)))
                .count(),
            kinds
                .iter()
                .filter(|kind| matches!(kind, CellKind::Repeater(_)))
                .count(),
            kinds.len(),
            kinds
                .iter()
                .map(|kind| match kind {
                    CellKind::Torch(_) => "T",
                    CellKind::Repeater(_) => "R",
                    CellKind::Dust => "d",
                    CellKind::Solid => "b",
                    CellKind::Switch(_) => "S",
                    CellKind::Air => ".",
                })
                .collect::<Vec<_>>()
                .join("")
        );
    }
    Ok(())
}

/// The full adder as output expressions over its inputs: `(inputs, outputs)`.
fn full_adder_functions() -> (Vec<&'static str>, Vec<(&'static str, &'static str)>) {
    (
        vec!["a", "b", "cin"],
        vec![("s", "a^b^cin"), ("cout", "(a&b)|(a&cin)|(b&cin)")],
    )
}

/// Output functions of a netlist by name, as truth-table rows.
fn output_functions(netlist: &NorNetlist) -> BTreeMap<String, Vec<bool>> {
    let values = netlist.net_values();
    netlist
        .outputs
        .iter()
        .map(|(name, net)| (name.clone(), values[*net].clone()))
        .collect()
}

/// The circuits `synthesize_buildable_circuits` takes, as output expressions
/// over the inputs. `adder2` is the 2-bit adder without carry in, the
/// function of the harness's `adder2` and hand-written `adder2-nor`.
fn synthesis_functions(
    circuit: &str,
) -> eyre::Result<(Vec<&'static str>, Vec<(&'static str, &'static str)>)> {
    Ok(match circuit {
        "full-adder" => full_adder_functions(),
        "half-adder" => (vec!["a", "b"], vec![("sum", "a^b"), ("carry", "a&b")]),
        "mux2" => (vec!["a", "b", "s"], vec![("out", "(a&~s)|(b&s)")]),
        "mux4" => (
            vec!["a", "b", "c", "d", "s0", "s1"],
            vec![("out", "(~s1&~s0&a)|(~s1&s0&b)|(s1&~s0&c)|(s1&s0&d)")],
        ),
        "adder2" => (
            vec!["a0", "a1", "b0", "b1"],
            vec![
                ("s0", "a0^b0"),
                ("s1", "a1^b1^(a0&b0)"),
                ("c1", "(a1&b1)|((a0&b0)&(a1^b1))"),
            ],
        ),
        other => eyre::bail!("no functions for circuit {other}"),
    })
}

/// Synthesis finds a full adder of 9 torches with at most 4 nets alive
/// between steps, proves none has fewer in 9 steps, and with 11 steps (two
/// OR stages) gets both outputs a torch shallower than `nor9`.
#[test]
fn synthesized_full_adders_stay_buildable() -> eyre::Result<()> {
    let (inputs, outputs) = full_adder_functions();
    let nor9 = NorNetlist::from_logic_graph(&full_adder_graph("nor9"))?;
    let expected = output_functions(&nor9);
    for (steps, depths) in [(9, [5, 6]), (11, [4, 5])] {
        let options = SynthesisOptions {
            steps,
            max_depth: Some(depths[1]),
            ..Default::default()
        };
        let SynthesisOutcome::Found(found) = synthesize(&inputs, &outputs, &options)? else {
            panic!("no netlist in {steps} steps");
        };
        let netlist = &found.netlist;
        assert_eq!(output_functions(netlist), expected);
        assert!(found.proven);
        assert_eq!(found.torches, 9);
        let order = construct::gate_order(netlist, GateOrder::NetIndex);
        assert_eq!(order.len(), steps);
        let live = live_after_each_step(netlist, &order, &BTreeSet::new());
        assert!(live.iter().all(|&live| live <= 4), "{live:?}");
        let found_depths = netlist.output_depths();
        assert!(found_depths["cout"] <= depths[0], "{found_depths:?}");
        assert!(found_depths["s"] <= depths[1], "{found_depths:?}");
    }
    Ok(())
}

/// The half adder and the 2:1 mux need fewer torches than their netlists
/// from expressions (7 gates each): 5 and 4, proven, with no step to spare.
#[test]
fn synthesized_small_circuits_need_fewer_torches() -> eyre::Result<()> {
    for (circuit, torches) in [("half-adder", 5), ("mux2", 4)] {
        let (inputs, outputs) = synthesis_functions(circuit)?;
        let at = |steps| SynthesisOptions {
            steps,
            ..Default::default()
        };
        let SynthesisOutcome::Found(found) = synthesize(&inputs, &outputs, &at(torches))? else {
            panic!("no {circuit} in {torches} steps");
        };
        assert!(found.proven);
        assert_eq!(found.torches, torches, "{circuit}");
        assert!(matches!(
            synthesize(&inputs, &outputs, &at(torches - 1))?,
            SynthesisOutcome::Infeasible
        ));
    }
    Ok(())
}

#[test]
fn synthesized_cones_reserve_space_for_carried_inputs() -> eyre::Result<()> {
    let inputs = ["a", "b", "c", "d"];
    let outputs = [("out", "~(a|b|c|d)")];
    let mut options = SynthesisOptions {
        steps: 3,
        max_live: 4,
        time_limit: Duration::from_secs(10),
        ..Default::default()
    };
    assert!(matches!(
        synthesize(&inputs, &outputs, &options)?,
        SynthesisOutcome::Found(_)
    ));
    options.preserve_inputs = true;
    assert!(matches!(
        synthesize(&inputs, &outputs, &options)?,
        SynthesisOutcome::Infeasible
    ));
    options.max_live = 5;
    let SynthesisOutcome::Found(found) = synthesize(&inputs, &outputs, &options)? else {
        panic!("four carried inputs plus one intermediate should fit");
    };
    let values = found.netlist.net_values();
    assert_eq!(
        values[found.netlist.outputs[0].1],
        (0..16).map(|case| case == 0).collect::<Vec<_>>()
    );
    let order = found
        .netlist
        .topological_order()
        .into_iter()
        .filter(|&net| !matches!(found.netlist.nets[net].driver, NetDriver::Input(_)))
        .collect::<Vec<_>>();
    for (i, _) in order.iter().enumerate() {
        let future = order[i + 1..]
            .iter()
            .flat_map(|&net| &found.netlist.nets[net].gate_inputs)
            .copied()
            .collect::<BTreeSet<_>>();
        let intermediates = order[..=i]
            .iter()
            .filter(|net| future.contains(net))
            .count();
        assert!(inputs.len() + intermediates <= options.max_live);
    }
    Ok(())
}

/// Synthesis reads its targets as expressions: `~` binds tightest, then
/// `&`, `^` and `|`; bit `k` of a table is case `k`, bit `i` of `k` input `i`.
#[test]
fn synthesis_truth_tables_follow_precedence() -> eyre::Result<()> {
    use super::synthesis::truth_table;
    let inputs = ["a", "b", "c"];
    let table = |expression| truth_table(&inputs, expression);
    let bit = |case: usize, index: usize| case >> index & 1 == 1;
    let expected = |f: fn(bool, bool, bool) -> bool| {
        (0..8usize)
            .filter(|&case| f(bit(case, 0), bit(case, 1), bit(case, 2)))
            .fold(0u64, |table, case| table | 1 << case)
    };
    assert_eq!(table("a^b^c")?, expected(|a, b, c| a ^ b ^ c));
    assert_eq!(table("a|b&c")?, expected(|a, b, c| a | (b & c)));
    assert_eq!(table("~a&b")?, expected(|a, b, _| !a & b));
    assert_eq!(table("~(a|b) ^ c")?, expected(|a, b, c| !(a | b) ^ c));
    assert!(table("a&d").is_err());
    assert!(table("(a|b").is_err());
    Ok(())
}

/// Sequential cells as NOR netlists with their state nets
/// (`NorNetlist::from_text`).
fn sequential_netlist(circuit: &str) -> eyre::Result<&'static str> {
    Ok(match circuit {
        // Set-reset latch: two cross-coupled NORs.
        "rs-latch" => "state(q); out(q); q=NOR(r,nq); nq=NOR(s,q)",
        "rs-latch-both" => "state(q); out(q,nq); q=NOR(r,nq); nq=NOR(s,q)",
        // D latch: the set-reset core, set by `d & en`, reset by `~d & en`.
        "d-latch" => {
            "state(q); out(q); nd=NOR(d); nen=NOR(en); s=NOR(nd,nen); r=NOR(d,nen); \
             q=NOR(r,nq); nq=NOR(s,q)"
        }
        // Falling-edge flip-flop: the multiplexer D latch above as the
        // master (`m`, open while `clk` is on), and a slave open while it is
        // off that shares the master's `NOR(m, clk)`. Six torches.
        "dff-neg" => {
            "state(m,q); out(q); nen=NOR(clk); a=NOR(d,nen); b=NOR(m,clk); m=NOR(a,b); \
             f=NOR(q,nen); q=NOR(b,f)"
        }
        // D latch as a multiplexer: `q = en ? d : q`, four torches.
        "d-latch-mux" => "state(q); out(q); nen=NOR(en); a=NOR(d,nen); b=NOR(q,en); q=NOR(a,b)",
        // Master-slave flip-flop from two multiplexer latches, which share
        // `NOR(m, nclk)`: six torches.
        "dff-mux" => {
            "state(m,q); out(q); nclk=NOR(clk); a=NOR(d,clk); b=NOR(m,nclk); m=NOR(a,b); \
             c=NOR(q,clk); q=NOR(b,c)"
        }
        // Master-slave D flip-flop on the rising edge: the master follows
        // `d` while `clk` is off, the slave copies the master while it is on.
        "dff" => {
            "state(m,q); out(q); nd=NOR(d); nclk=NOR(clk); ms=NOR(nd,clk); mr=NOR(d,clk); \
             m=NOR(mr,nm); nm=NOR(ms,m); ss=NOR(nm,nclk); sr=NOR(m,nclk); \
             q=NOR(sr,nq); nq=NOR(ss,q)"
        }
        other => eyre::bail!("no sequential netlist for {other}"),
    })
}

/// The latch netlists settle where a latch does: a set-reset latch holds
/// either value with both inputs off and has one state otherwise, and the
/// flip-flop's slave follows its master only while the clock is on.
#[test]
fn sequential_netlists_settle_like_latches() -> eyre::Result<()> {
    let latch = NorNetlist::from_text(sequential_netlist("rs-latch")?)?;
    assert_eq!(latch.input_names(), ["r", "s"]);
    assert_eq!(latch.case_bits(), 3);
    // Case bits: r, s, then the stored q.
    let cases = |mask: u64| {
        (0..64)
            .filter(|&case| mask & 1 << case != 0)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        cases(latch.valid_cases()),
        [0b000, 0b001, 0b011, 0b100, 0b110]
    );
    assert_eq!(latch.next_state(0b10, 0), Some(1), "set");
    assert_eq!(latch.next_state(0b01, 1), Some(0), "reset");
    assert_eq!(latch.next_state(0b00, 1), Some(1), "hold");
    let read = NorNetlist::from_text(&latch.to_text())?;
    assert_eq!(read.to_text(), latch.to_text());

    let dff = NorNetlist::from_text(sequential_netlist("dff")?)?;
    assert_eq!(dff.input_names(), ["clk", "d"]);
    // Case bits: clk, d, m, q. Eight settled cases.
    assert_eq!(dff.valid_cases().count_ones(), 8);
    // The clock rises with d = 1 and the master holding 1: q becomes 1.
    let (m, q) = (1, 2);
    assert_eq!(dff.next_state(0b11, m), Some(m | q));
    // While the clock is on, d does not reach the master.
    assert_eq!(dff.next_state(0b01, 0), Some(0));
    let plan = super::verify::SequentialPlan::new(&dff).map_err(|e| eyre::eyre!(e))?;
    assert!(plan.homing.len() <= 3, "{:?}", plan.homing);
    Ok(())
}

/// The repository's hand-made set-reset latch (`sequential/layout.rs`,
/// 8x6x3: two wall torches on their supports, each feeding the other's
/// support over a dust loop) with levers for its dust inputs. It works in
/// the simulator, so the model must accept it: every block is fixed and the
/// solver only labels classes, ranks, and stages. An unsatisfiable answer
/// prints the cells in the core.
#[test]
fn model_accepts_hand_rs_latch() -> eyre::Result<()> {
    use super::encode::{Encoding, TORCH_ATTACH};
    use super::solver::{SatSolver, SolveResult, StopSignal};
    let netlist = NorNetlist::from_text(sequential_netlist("rs-latch")?)?;
    let mut cells = BTreeMap::new();
    let p = |x, y, z| Position(x, y, z);
    // Levers on the floor, each beside an input dust that points into a support.
    for (lever, dust) in [(p(0, 2, 1), p(1, 2, 1)), (p(6, 2, 1), p(5, 2, 1))] {
        cells.insert(lever, CellKind::Switch(Direction::Bottom));
        cells.insert(lever.down().unwrap(), CellKind::Solid);
        cells.insert(dust, CellKind::Dust);
        cells.insert(dust.down().unwrap(), CellKind::Solid);
    }
    cells.insert(p(2, 2, 1), CellKind::Solid);
    cells.insert(p(4, 2, 1), CellKind::Solid);
    cells.insert(p(2, 1, 1), CellKind::Torch(Direction::North));
    cells.insert(p(4, 3, 1), CellKind::Torch(Direction::South));
    for dust in [
        p(2, 0, 1),
        p(3, 0, 1),
        p(4, 0, 1),
        p(4, 1, 1),
        p(4, 4, 1),
        p(3, 4, 1),
        p(2, 4, 1),
        p(2, 3, 1),
    ] {
        cells.insert(dust, CellKind::Dust);
        cells.insert(dust.down().unwrap(), CellKind::Solid);
    }
    let mut config = ExactPlacerConfig::new(DimSize(8, 6, 3))
        .with_input_site("r", p(0, 2, 1), Direction::Bottom)
        .with_input_site("s", p(6, 2, 1), Direction::Bottom)
        .with_output_sites("q", [p(2, 1, 1)]);
    config.workers = 1;
    let encoding = Encoding::build(&netlist, &config)?;
    let mut described = Vec::new();
    for cell in 0..encoding.geometry.len() {
        let position = encoding.geometry.position(cell);
        let kind = cells.get(&position).copied().unwrap_or(CellKind::Air);
        let lit = match kind {
            CellKind::Air => encoding.air[cell],
            CellKind::Solid => encoding.solid[cell],
            CellKind::Dust => encoding.dust[cell],
            CellKind::Torch(attach) => {
                encoding.torch[cell][TORCH_ATTACH.iter().position(|&d| d == attach).unwrap()]
            }
            CellKind::Repeater(_) => unreachable!(),
            CellKind::Switch(attach) => {
                encoding
                    .switches
                    .iter()
                    .find(|site| site.cell == cell && site.attach == attach)
                    .unwrap()
                    .lit
            }
        };
        described.push((lit, position, kind));
    }
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&encoding.cnf);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: Some(Instant::now() + Duration::from_secs(60)),
        restart: None,
    };
    let lits = described.iter().map(|(lit, ..)| *lit).collect::<Vec<_>>();
    let result = solver.solve(&lits, &signal);
    let core = described
        .iter()
        .filter(|(lit, ..)| result == SolveResult::Unsat && solver.failed(*lit))
        .map(|(_, position, kind)| format!("{position:?}={kind:?}"))
        .collect::<Vec<_>>();
    assert_eq!(
        result,
        SolveResult::Sat,
        "model rejects the hand latch; core: {core:?}"
    );
    // The whole pipeline, with every cell fixed: solve, then verify the
    // latch in the simulator.
    let placer = ExactLocalPlacer::from_netlist(netlist);
    let mut fixed = config.clone();
    for cell in 0..encoding.geometry.len() {
        let position = encoding.geometry.position(cell);
        let kind = cells.get(&position).copied().unwrap_or(CellKind::Air);
        fixed.fixed_cells.insert(position, kind);
    }
    fixed.time_limit = Some(Duration::from_secs(60));
    let direct = Encoding::build(placer.netlist(), &fixed)?;
    let mut direct_solver = SatSolver::new(1);
    direct_solver.add_cnf(&direct.cnf);
    eprintln!("fixed CNF alone: {:?}", direct_solver.solve(&[], &signal));
    let (outcome, stats) = placer.place(&fixed)?;
    assert!(
        matches!(outcome, ExactOutcome::Placed(_)),
        "{outcome:?} after {} refinements",
        stats.refinements
    );
    Ok(())
}

/// With its loop cut at the state net, the set-reset latch fits 2x3x3 in
/// 8 blocks (two torches, two repeaters crossing over, and their blocks),
/// proven to be the fewest, and the simulator accepts it in every settled
/// case and every single input change.
#[test]
fn rs_latch_places_in_eight_blocks() -> eyre::Result<()> {
    let netlist = NorNetlist::from_text(sequential_netlist("rs-latch")?)?;
    let placer = ExactLocalPlacer::from_netlist(netlist);
    let mut config = ExactPlacerConfig::new(DimSize(2, 3, 3));
    config.workers = 4;
    config.optimize = true;
    config.time_limit = Some(Duration::from_secs(120));
    let (outcome, stats) = placer.place(&config)?;
    let ExactOutcome::Placed(placement) = outcome else {
        panic!("{outcome:?}");
    };
    assert_eq!(placement.block_count, 8);
    assert!(stats.optimal);
    Ok(())
}

/// A refutation's core names the fixed cell that breaks a layout, and the
/// core alone keeps the instance infeasible.
#[test]
fn proof_core_names_the_broken_cell() -> eyre::Result<()> {
    let netlist = NorNetlist::from_text("o=NOR(a,b)")?;
    let placer = ExactLocalPlacer::from_netlist(netlist);
    let dim = DimSize(2, 3, 3);
    let mut config = ExactPlacerConfig::new(dim);
    config.time_limit = Some(Duration::from_secs(60));
    let (outcome, _) = placer.place(&config)?;
    let ExactOutcome::Placed(placement) = outcome else {
        panic!("{outcome:?}");
    };
    let kinds = placement.cells.iter().copied().collect::<BTreeMap<_, _>>();
    let (&torch, _) = kinds
        .iter()
        .find(|(_, kind)| matches!(kind, CellKind::Torch(_)))
        .expect("a NOR needs a torch");
    let layout = ExactLayout::from_placement(dim, &placement);
    let mut broken = ExactPlacerConfig::new(dim);
    for (name, position, attach) in &layout.inputs {
        broken = broken.with_input_site(name.clone(), *position, *attach);
    }
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                let position = Position(x, y, z);
                let kind = kinds.get(&position).copied().unwrap_or(CellKind::Air);
                broken.fixed_cells.insert(position, kind);
            }
        }
    }
    broken.fixed_cells.insert(torch, CellKind::Air);
    broken.soft_fixed_cells = broken.fixed_cells.keys().copied().collect();
    let core = placer
        .proof_core(&broken, Duration::from_secs(60))?
        .expect("the broken layout is infeasible");
    assert!(core.contains(&torch), "{core:?}");
    let mut only_core = broken.clone();
    only_core.fixed_cells.clear();
    only_core.soft_fixed_cells.clear();
    only_core.time_limit = Some(Duration::from_secs(60));
    for position in &core {
        only_core
            .fixed_cells
            .insert(*position, broken.fixed_cells[position]);
    }
    let (outcome, _) = placer.place(&only_core)?;
    assert!(matches!(outcome, ExactOutcome::Infeasible), "{outcome:?}");
    Ok(())
}

/// Pastes a latch fixture from its NBT, which stores a settled state with
/// every input off and `q` off, and pulls its levers one step at a time:
/// each step sets inputs and expects `q`.
fn run_latch_fixture(stem: &str, steps: &[(&[(&str, bool)], bool)]) -> eyre::Result<()> {
    use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
    let document: crate::physical_cell::PhysicalCellDocument =
        std::fs::read_to_string(format!("test/{stem}.rcell"))?.parse()?;
    let world = crate::nbt::NBTRoot::from_nbt_bytes(&std::fs::read(format!("test/{stem}.nbt"))?)?
        .to_world();
    let mut simulator =
        Simulator::from_preserving_torch_states_with_limits_and_trace(&world, 256, 50_000, 0)
            .map_err(|error| eyre::eyre!("{}", error.message()))?;
    let input = |name: &str| {
        document
            .inputs
            .iter()
            .find(|input| input.name == name)
            .unwrap()
            .position
    };
    let q = document
        .outputs
        .iter()
        .find(|output| output.name == "q")
        .unwrap()
        .position;
    assert!(
        !simulator.world()[q].kind.is_powered(),
        "{stem}: q starts off"
    );
    for (index, (inputs, expected)) in steps.iter().enumerate() {
        simulator.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        let states = inputs.iter().map(|&(name, on)| (input(name), on)).collect();
        simulator.change_state_with_limits(states, 256, 50_000)?;
        assert_eq!(
            simulator.world()[q].kind.is_powered(),
            *expected,
            "{stem}: q after step {index} {inputs:?}"
        );
        for (position, block) in simulator.world().iter_block() {
            assert!(
                !(block.kind.is_torch() && simulator.is_torch_burned_out(position)),
                "{stem}: torch at {position:?} burned out at step {index}"
            );
        }
    }
    Ok(())
}

/// The 8-block set-reset latch (`test/rs-latch-exact-2x3x3`) sets, holds,
/// and resets when pasted from its NBT.
#[test]
fn exact_rs_latch_fixture_sets_holds_and_resets() -> eyre::Result<()> {
    run_latch_fixture(
        "rs-latch-exact-2x3x3",
        &[
            (&[("s", true)], true),
            (&[("s", false)], true),
            (&[("r", true)], false),
            (&[("r", false)], false),
            (&[("s", true)], true),
            (&[("r", true)], false),
            (&[("s", false)], false),
            (&[("r", false)], false),
        ],
    )
}

/// The 16-block D latch (`test/d-latch-exact-2x3x4`, a multiplexer of four
/// torches) follows `d` while `en` is on and holds while it is off.
#[test]
fn exact_d_latch_fixture_follows_and_holds() -> eyre::Result<()> {
    run_latch_fixture(
        "d-latch-exact-2x3x4",
        &[
            (&[("d", true)], false),
            (&[("en", true)], true),
            (&[("d", false)], false),
            (&[("d", true)], true),
            (&[("en", false)], true),
            (&[("d", false)], true),
            (&[("en", true)], false),
            (&[("en", false)], false),
            (&[("d", true)], false),
        ],
    )
}

/// The falling-edge flip-flop (`test/dff-exact-2x6x4`, 29 blocks, six
/// torches) changes `q` only when `clk` falls, to the `d` it saw while `clk`
/// was on. It was placed with the D latch fixture fixed as its master
/// (`SEQ_FIX_RCELL`, 39 blocks), then compacted with nothing fixed
/// (`RECOMPACT_SEQ=dff-neg`). Without that hint, one solve finds no
/// flip-flop in 30 minutes (`docs/sequential_exact_cells.md`).
#[test]
fn exact_falling_edge_flip_flop_fixture_samples_on_the_falling_edge() -> eyre::Result<()> {
    run_latch_fixture(
        "dff-exact-2x6x4",
        &[
            (&[("d", true)], false),
            (&[("clk", true)], false),
            (&[("clk", false)], true),
            (&[("d", false)], true),
            (&[("clk", true)], true),
            (&[("d", true)], true),
            (&[("d", false)], true),
            (&[("clk", false)], false),
            (&[("d", true)], false),
        ],
    )
}

/// Cold global solve: no fixed cells, input sites, or preplaced latch.
/// Independently exercise the exported NBT, not the solver's assignment.
#[test]
fn exact_global_dff_fixture_survives_2048_single_input_changes() -> eyre::Result<()> {
    check_global_dff_stress("dff-global-2x7x4")
}

fn check_global_dff_stress(stem: &str) -> eyre::Result<()> {
    let mut clk = false;
    let mut d = false;
    let mut q = false;
    let mut rng = 0x7284_9123_u64;
    let mut steps = Vec::new();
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
        steps.push((vec![input], q));
    }
    let borrowed: Vec<_> = steps
        .iter()
        .map(|(inputs, q)| (inputs.as_slice(), *q))
        .collect();
    run_latch_fixture(stem, &borrowed)
}

/// Recheck the result against the original model, without the search-only
/// six-gate/fanin rules. Fixing here validates a found result; it is not discovery.
#[test]
fn exact_global_dff_fixture_satisfies_original_model() -> eyre::Result<()> {
    check_global_dff_model("dff-global-2x7x4", 45)
}

fn check_global_dff_model(stem: &str, expected_blocks: usize) -> eyre::Result<()> {
    let document: crate::physical_cell::PhysicalCellDocument =
        std::fs::read_to_string(format!("test/{stem}.rcell"))?.parse()?;
    let build = document.build()?;
    let placer =
        ExactLocalPlacer::from_netlist(NorNetlist::from_text(sequential_netlist("dff-neg")?)?);
    let mut config = ExactPlacerConfig::new(document.size);
    config.rank_levels = 8;
    config.stage_levels = 8;
    config.box_symmetry = None;
    config.time_limit = Some(Duration::from_secs(20));
    for x in 0..document.size.0 {
        for y in 0..document.size.1 {
            for z in 0..document.size.2 {
                let at = Position(x, y, z);
                config.fixed_cells.insert(at, manual_kind(&build.world[at]));
            }
        }
    }
    for input in &document.inputs {
        config = config.with_input_site(
            input.name.clone(),
            input.position,
            build.world[input.position].direction,
        );
    }
    for output in &document.outputs {
        config
            .output_sites
            .insert(output.name.clone(), vec![output.position]);
    }
    let (outcome, _) = placer.place(&config)?;
    let ExactOutcome::Placed(placement) = outcome else {
        panic!("{outcome:?}")
    };
    assert_eq!(placement.block_count, expected_blocks);
    Ok(())
}

#[test]
#[ignore = "diagnose the viewer repeater at NBT (1,1,0), preserving the original fixture"]
fn diagnose_global_dff_repeater_removal() -> eyre::Result<()> {
    probe_global_dff_repeaters(false)
}

#[test]
#[ignore = "remove NBT (2,3,0) in addition to the already removed (1,1,0)"]
fn diagnose_global_dff_second_repeater_removal() -> eyre::Result<()> {
    probe_global_dff_repeaters(true)
}

/// Verify a cold-search artifact against the original model and 2,048 NBT transitions.
#[test]
#[ignore = "set DFF_VERIFY_STEM to an exported RCELL/NBT prefix relative to test/"]
fn verify_dff_search_artifact() -> eyre::Result<()> {
    let stem = std::env::var("DFF_VERIFY_STEM")?;
    let document: crate::physical_cell::PhysicalCellDocument =
        std::fs::read_to_string(format!("test/{stem}.rcell"))?.parse()?;
    let layout = ExactLayout::from_rcell(&document)?;
    check_global_dff_stress(&stem)?;
    check_global_dff_model(&stem, layout.block_count())?;
    println!(
        "DFF independently verified {} blocks, 2048 transitions: {stem}",
        layout.block_count()
    );
    Ok(())
}

#[test]
fn minimize_global_dff_automatically() -> eyre::Result<()> {
    let document: crate::physical_cell::PhysicalCellDocument =
        std::fs::read_to_string("test/dff-global-2x7x4.rcell")?.parse()?;
    let layout = ExactLayout::from_rcell(&document)?;
    let placer =
        ExactLocalPlacer::from_netlist(NorNetlist::from_text(sequential_netlist("dff-neg")?)?);
    let mut config = ExactPlacerConfig::new(layout.dim);
    config.rank_levels = 8;
    config.stage_levels = 8;
    config.workers = 4;
    config.max_refinements = 2000;
    config.time_limit = Some(Duration::from_secs(120));
    let start = Instant::now();
    let (outcome, stats) = placer.minimize_existing(&layout, &config)?;
    let elapsed = start.elapsed();
    let ExactOutcome::Placed(placement) = outcome else {
        panic!("{outcome:?}")
    };
    assert!(
        placement.block_count <= 43,
        "must recover at least the known deletions automatically"
    );
    for (at, kind) in &placement.cells {
        assert_eq!(
            layout.cells.get(at),
            Some(kind),
            "must only remove, never move or replace"
        );
    }
    // Disable geometric/window rewrites to isolate the default compaction prepass.
    let compact_config = super::compact::CompactionConfig {
        axes: vec![],
        reduction_axes: vec![],
        repeat_rounds: false,
        rank_levels: 8,
        stage_levels: 8,
        workers: 4,
        max_refinements: 2000,
        ..Default::default()
    };
    let (compacted, _, report) = placer.compact(layout.clone(), &compact_config)?;
    assert_eq!(compacted.block_count(), placement.block_count);
    assert!(report
        .attempt_times
        .contains_key(&("prune", "improved-optimal")));
    let minimized_layout = ExactLayout::from_placement(layout.dim, &placement);
    assert_eq!(minimized_layout.inputs, layout.inputs);
    assert_eq!(minimized_layout.outputs, layout.outputs);
    let out = std::path::Path::new("target/dff-automatic");
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("optimized.rcell"), placement.rcell.to_string())?;
    crate::nbt::NBTRoot::from(&placement.placed.world).save(out.join("optimized.nbt"));
    std::fs::write(
        out.join("optimized.outputs.json"),
        serde_json::to_vec_pretty(&placement.rcell.interface_json())?,
    )?;
    check_global_dff_stress("../target/dff-automatic/optimized")?;
    check_global_dff_model("../target/dff-automatic/optimized", placement.block_count)?;
    std::fs::write(
        out.join("result.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "before":layout.block_count(),"after":placement.block_count,"optimal_deletion_subset":stats.optimal,
            "seconds":elapsed.as_secs_f64(),"improvements":stats.improvements,"refinements":stats.refinements,
            "stress_transitions":2048,"original_model_verified":true
        }))?,
    )?;
    println!("AUTO DFF {} -> {} blocks, subset_optimal={} elapsed={elapsed:?} improvements={} refinements={}",
        layout.block_count(),placement.block_count,stats.optimal,stats.improvements,stats.refinements);
    assert!(
        stats.optimal,
        "incomplete optimization must not be presented as minimal"
    );
    Ok(())
}

fn probe_global_dff_repeaters(second: bool) -> eyre::Result<()> {
    let directory = if second {
        "target/dff-second-repeater-probe"
    } else {
        "target/dff-repeater-probe"
    };
    let out = std::path::Path::new(directory);
    std::fs::create_dir_all(out)?;
    let source = std::fs::read_to_string("test/dff-global-2x7x4.rcell")?;
    assert_eq!(source.matches("z=1 \"#T##U..\"").count(), 1);
    let mut source = source.replace("z=1 \"#T##U..\"", "z=1 \"#.##U..\"");
    if second {
        assert_eq!(source.matches("z=3 \".rT.#VW\"").count(), 1);
        source = source.replace("z=3 \".rT.#VW\"", "z=3 \".r..#VW\"");
    }
    std::fs::write(out.join("removed.rcell"), source)?;
    let original =
        crate::nbt::NBTRoot::from_nbt_bytes(&std::fs::read("test/dff-global-2x7x4.nbt")?)?
            .to_world();
    let mut world = crate::world::World3D::new(original.size);
    for (position, block) in original.blocks {
        world[position] = block;
    }
    let at = Position(0, 1, 1); // viewer NBT uses (y,z,x)
    assert!(world[at].kind.is_repeater());
    world[at] = crate::world::block::Block::default();
    if second {
        let at = Position(0, 2, 3); // NBT (2,3,0)
        assert!(world[at].kind.is_repeater());
        world[at] = crate::world::block::Block::default();
    }
    crate::nbt::NBTRoot::from(&world).save(out.join("removed.nbt"));
    let stem = format!("../{directory}/removed");
    check_global_dff_stress(&stem)?;
    println!("Removed repeater: 2048 input transitions passed");
    check_global_dff_model(&stem, if second { 43 } else { 44 })?;
    println!("Removed repeater: original static model and full sequential verifier passed");
    Ok(())
}

/// Places a sequential cell in the smallest box of `SEQ_DIMS` that holds
/// it (comma-separated `XxYxZ`, `2x4x3,2x4x4,2x5x4,2x6x4,2x6x5`), with the
/// fewest blocks (`SEQ_OPTIMIZE=0` takes the first layout):
/// `SEQ_CIRCUIT=rs-latch|rs-latch-both|d-latch|d-latch-mux|dff|dff-mux|dff-neg` (or
/// `SEQ_NETLIST=` text),
/// `SEQ_SECONDS` (120) per box, `SEQ_WORKERS` (8), `SEQ_ALL=1` to try every
/// box, `SEQ_REFINEMENTS` (2000) simulator rejections per worker, `SEQ_SYM`
/// (`off`, `1`, or `torches,length,x`) for the box-mirror rule, `SEQ_SEED`,
/// `SEQ_WRITE=<prefix>` for `.rcell`, `.nbt` (in its first settled case with
/// the inputs off) and `.outputs.json`, `SEQ_MODEL_FILE` for another
/// model:
/// `cargo test --release --lib explore_sequential_cells -- --ignored --nocapture`.
#[test]
#[ignore = "experiment; run explicitly with --nocapture"]
fn explore_sequential_cells() -> eyre::Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();
    let circuit = std::env::var("SEQ_CIRCUIT").unwrap_or_else(|_| "rs-latch".to_owned());
    let text = match std::env::var("SEQ_NETLIST") {
        Ok(text) => text,
        Err(_) => sequential_netlist(&circuit)?.to_owned(),
    };
    let netlist = NorNetlist::from_text(&text)?;
    let plan = super::verify::SequentialPlan::new(&netlist).map_err(|e| eyre::eyre!(e))?;
    let valid = netlist.valid_cases();
    println!(
        "SEQ {circuit} inputs={:?} state={:?} torches={} settled cases={:?} homing={:?}",
        netlist.input_names(),
        netlist
            .state
            .iter()
            .map(|&net| netlist.nets[net].name.as_str())
            .collect::<Vec<_>>(),
        netlist.gates().count(),
        (0..64)
            .filter(|&case| valid & 1 << case != 0)
            .map(|case| format!("{case:0width$b}", width = netlist.case_bits()))
            .collect::<Vec<_>>(),
        plan.homing
    );
    let placer = ExactLocalPlacer::from_netlist(netlist).with_name(format!("exact-{circuit}"));
    let dims =
        std::env::var("SEQ_DIMS").unwrap_or_else(|_| "2x4x3,2x4x4,2x5x4,2x6x4,2x6x5".to_owned());
    for dim in dims.split(',') {
        let size = dim
            .split('x')
            .map(|value| value.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()?;
        let [x, y, z] = size[..] else {
            eyre::bail!("SEQ_DIMS entries are XxYxZ: {dim}");
        };
        let mut config = ExactPlacerConfig::new(DimSize(x, y, z));
        config.workers = env_usize("SEQ_WORKERS", 8);
        config.time_limit = Some(Duration::from_secs(env_usize("SEQ_SECONDS", 120) as u64));
        config.optimize = std::env::var("SEQ_OPTIMIZE").as_deref() != Ok("0");
        config.model_file = std::env::var("SEQ_MODEL_FILE").ok().map(Into::into);
        // `SEQ_SYM=off`, `1` (filled cells), or a comma list of `torches`,
        // `length`, `x`; unset keeps the default.
        if let Ok(value) = std::env::var("SEQ_SYM") {
            config.box_symmetry = (value != "off").then(|| BoxSymmetry {
                torches: value.contains("torches"),
                length_first: value.contains("length"),
                x_only: value.split(',').any(|part| part == "x"),
            });
        }
        config.seed = env_usize("SEQ_SEED", 1) as u32;
        if let Ok(options) = std::env::var("SEQ_SOLVER_OPTIONS") {
            for option in options.split(',').filter(|s| !s.is_empty()) {
                let (name, value) = option
                    .split_once('=')
                    .ok_or_else(|| eyre::eyre!("expected name=value"))?;
                config
                    .tuning
                    .solver_options
                    .insert(name.into(), value.parse()?);
            }
        }
        config.rank_levels = env_usize("SEQ_RANK", config.rank_levels);
        config.stage_levels = env_usize("SEQ_STAGE", config.stage_levels);
        config.model_params = model_params_from_env("SEQ_MODEL_PARAMS");
        // Latch layouts that are consistent in every settled case can still
        // fail a transition, so the simulator rejects many more of them.
        config.max_refinements = env_usize("SEQ_REFINEMENTS", 2000);
        // `SEQ_FIX=x,y,z=solid|dust|torch:<dir>;...` fixes cells, as hints.
        if let Ok(fixes) = std::env::var("SEQ_FIX") {
            for fix in fixes.split(';').filter(|fix| !fix.is_empty()) {
                let (at, kind) = fix
                    .split_once('=')
                    .ok_or_else(|| eyre::eyre!("SEQ_FIX entries are x,y,z=kind"))?;
                let at = at
                    .split(',')
                    .map(|value| value.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()?;
                let direction = |name: &str| match name {
                    "north" => Direction::North,
                    "south" => Direction::South,
                    "east" => Direction::East,
                    "west" => Direction::West,
                    _ => Direction::Bottom,
                };
                let kind = match kind.split_once(':') {
                    Some(("torch", d)) => CellKind::Torch(direction(d)),
                    _ if kind == "solid" => CellKind::Solid,
                    _ if kind == "dust" => CellKind::Dust,
                    _ => CellKind::Air,
                };
                config
                    .fixed_cells
                    .insert(Position(at[0], at[1], at[2]), kind);
            }
        }
        // `SEQ_FIX_RCELL=<rcell>` fixes a placed cell's blocks as hints, at
        // `SEQ_FIX_OFFSET` (`x,y,z`), its inputs renamed by `SEQ_FIX_RENAME`
        // (`old=new,...`); a renamed lever becomes that input's only site.
        if let Ok(path) = std::env::var("SEQ_FIX_RCELL") {
            let document: crate::physical_cell::PhysicalCellDocument =
                std::fs::read_to_string(&path)?.parse()?;
            let build = document.build()?;
            let offset = std::env::var("SEQ_FIX_OFFSET")
                .unwrap_or_else(|_| "0,0,0".to_owned())
                .split(',')
                .map(|value| value.trim().parse::<usize>())
                .collect::<Result<Vec<_>, _>>()?;
            let renames = std::env::var("SEQ_FIX_RENAME").unwrap_or_default();
            let rename = |name: &str| {
                renames
                    .split(',')
                    .filter_map(|pair| pair.split_once('='))
                    .find(|(old, _)| *old == name)
                    .map_or(name.to_owned(), |(_, new)| new.to_owned())
            };
            let at = |position: Position| {
                Position(
                    position.0 + offset[0],
                    position.1 + offset[1],
                    position.2 + offset[2],
                )
            };
            for (position, block) in build.world.iter_block() {
                let kind = manual_kind(&block);
                if kind != CellKind::Air {
                    config.fixed_cells.insert(at(position), kind);
                }
            }
            for input in &document.inputs {
                let attach = build.world[input.position].direction;
                config = config.with_input_site(rename(&input.name), at(input.position), attach);
            }
        }
        println!("SEQ search rank={} stage={} fixed={} inputs_fixed={} optimize={} seed={} workers={} model_params={:?}",
            config.rank_levels, config.stage_levels, config.fixed_cells.len(), config.input_sites.len(),
            config.optimize, config.seed, config.workers, config.model_params);
        let started = Instant::now();
        let (outcome, stats) = placer.place(&config)?;
        let seconds = started.elapsed().as_secs_f64();
        println!("SEQ stats vars={} clauses={} encode={:?} solve={:?} loops={} feedback={} refinements={}",
            stats.variables, stats.clauses, stats.encode_time, stats.solve_time,
            stats.loop_formulas, stats.feedback_cuts, stats.refinements);
        match outcome {
            ExactOutcome::Placed(mut placement) => {
                if std::env::var("SEQ_PRUNE").as_deref() != Ok("0") {
                    let layout = ExactLayout::from_placement(config.dim, &placement);
                    let mut prune_config = config.clone();
                    prune_config.time_limit = Some(Duration::from_secs(
                        std::env::var("SEQ_PRUNE_SECONDS").ok()
                            .and_then(|s| s.parse().ok()).unwrap_or(30),
                    ));
                    let (pruned, prune_stats) = placer.minimize_existing(&layout, &prune_config)?;
                    match pruned {
                        ExactOutcome::Placed(candidate) => {
                            println!("SEQ automatic prune {} -> {} blocks, subset_optimal={}",
                                placement.block_count, candidate.block_count, prune_stats.optimal);
                            if candidate.block_count <= placement.block_count {
                                placement = candidate;
                            }
                        }
                        other => println!("SEQ automatic prune {other:?}; retaining verified discovery"),
                    }
                }
                println!(
                    "SEQ placed {dim}: {} blocks, discovery_optimal={} discovery_refinements={} (discovery {seconds:.1}s)\n{}",
                    placement.block_count, stats.optimal, stats.refinements, placement.rcell
                );
                if let Ok(prefix) = std::env::var("SEQ_WRITE") {
                    std::fs::write(format!("{prefix}.rcell"), placement.rcell.to_string())?;
                    crate::nbt::NBTRoot::from(&placement.placed.world)
                        .save(format!("{prefix}.nbt"));
                    std::fs::write(
                        format!("{prefix}.outputs.json"),
                        serde_json::to_string_pretty(&placement.rcell.interface_json())?,
                    )?;
                }
                if std::env::var("SEQ_ALL").as_deref() != Ok("1") {
                    break;
                }
            }
            ExactOutcome::Infeasible => println!("SEQ infeasible {dim} ({seconds:.1}s)"),
            ExactOutcome::Unknown { last_rejection } => println!(
                "SEQ unknown {dim} refinements={} last rejection {last_rejection:?} ({seconds:.1}s)",
                stats.refinements
            ),
        }
    }
    Ok(())
}

/// The 8-gate full adder an e-graph found (`docs/egraph_netlists.md`), with
/// NORs of up to four signals.
const WIDE_FULL_ADDER: &str = "g3=NOR(a,b); g4=NOR(a,cin,g3); g5=NOR(b,cin,g3); \
    g6=NOR(a,g3,g4,g5); g7=NOR(cin,g4,g5); g8=NOR(b,g3,g5); s=NOR(g6,g7,g8); \
    cout=NOR(g3,g4,g5)";

/// Chaining wide NORs keeps every function, leaves no NOR wider than two
/// signals, and construction places each chain's stages consecutively,
/// right before the NOR they end in.
#[test]
fn chained_wide_gates_keep_functions_and_stay_together() -> eyre::Result<()> {
    let wide = NorNetlist::from_text(WIDE_FULL_ADDER)?;
    let nor9 = NorNetlist::from_logic_graph(&full_adder_graph("nor9"))?;
    assert_eq!(output_functions(&wide), output_functions(&nor9));
    assert_eq!(wide.gates().count(), 8);
    assert!(wide
        .gates()
        .any(|gate| wide.nets[gate].gate_inputs.len() > 2));
    let chained = wide.chain_wide_gates(2)?;
    assert_eq!(output_functions(&chained), output_functions(&wide));
    assert_eq!(chained.gates().count(), wide.gates().count());
    assert!(chained.nets.iter().all(|net| net.gate_inputs.len() <= 2));
    let ors = construct::chained_ors(&chained);
    assert_eq!(
        ors.len(),
        chained
            .nets
            .iter()
            .filter(|net| net.driver == NetDriver::Or)
            .count()
    );
    for order in [GateOrder::SmallestConeFirst, GateOrder::MinLive] {
        let placed = construct::gate_order(&chained, order);
        for (index, &net) in placed.iter().enumerate() {
            for input in &chained.nets[net].gate_inputs {
                if !matches!(chained.nets[*input].driver, NetDriver::Input(_)) {
                    assert!(
                        placed[..index].contains(input),
                        "{order:?}: not topological"
                    );
                }
            }
            if ors.contains(&net) {
                let reader = placed[index + 1];
                assert!(
                    chained.nets[reader].gate_inputs.contains(&net),
                    "{order:?}: chain split"
                );
            }
        }
    }
    Ok(())
}

/// Synthesizes circuits that construction can build (`exact::synthesize`):
/// `SYNTH_CIRCUIT` (`full-adder`; see `synthesis_functions`), for each step
/// count in `SYNTH_STEPS` (`9..=13`, as `lo..=hi`), the fewest torches with
/// at most `SYNTH_LIVE` (4) nets alive between steps and outputs at most
/// `SYNTH_DEPTH` torches deep (any), `SYNTH_SECONDS` (120) each. Prints each
/// netlist in the form `CIRCUIT=netlist CIRCUIT_NETLIST=...` reads (with
/// `CIRCUIT_ORDER=index`):
/// `cargo test --release --lib synthesize_buildable_circuits -- --ignored --nocapture`.
#[test]
#[ignore = "experiment; run explicitly with --nocapture"]
fn synthesize_buildable_circuits() -> eyre::Result<()> {
    let circuit = std::env::var("SYNTH_CIRCUIT").unwrap_or_else(|_| "full-adder".to_owned());
    let (inputs, outputs) = synthesis_functions(&circuit)?;
    let range = std::env::var("SYNTH_STEPS").unwrap_or_else(|_| "9..=13".to_owned());
    let (lo, hi) = range
        .split_once("..=")
        .ok_or_else(|| eyre::eyre!("SYNTH_STEPS is lo..=hi"))?;
    for steps in lo.parse::<usize>()?..=hi.parse::<usize>()? {
        let options = SynthesisOptions {
            steps,
            max_live: env_usize("SYNTH_LIVE", 4),
            preserve_inputs: std::env::var("SYNTH_PRESERVE_INPUTS").as_deref() == Ok("1"),
            max_depth: std::env::var("SYNTH_DEPTH")
                .ok()
                .map(|depth| depth.parse())
                .transpose()?,
            time_limit: Duration::from_secs(env_usize("SYNTH_SECONDS", 120) as u64),
        };
        let started = Instant::now();
        let outcome = synthesize(&inputs, &outputs, &options)?;
        let seconds = started.elapsed().as_secs_f64();
        let found = match outcome {
            SynthesisOutcome::Found(found) => found,
            SynthesisOutcome::Infeasible => {
                println!("SYNTH steps={steps} none, proven ({seconds:.1}s)");
                continue;
            }
            SynthesisOutcome::Unknown => {
                println!("SYNTH steps={steps} unknown, out of time ({seconds:.1}s)");
                continue;
            }
        };
        let netlist = &found.netlist;
        let order = construct::gate_order(netlist, GateOrder::NetIndex);
        let none = BTreeSet::new();
        println!(
            "SYNTH steps={steps} torches={} proven={} depths={:?} live={:?} continuing={:?} ({seconds:.1}s)\n    {}",
            found.torches,
            found.proven,
            netlist.output_depths(),
            live_after_each_step(netlist, &order, &none),
            continuing_inputs_each_step(netlist, &order, &none),
            netlist.to_text()
        );
    }
    Ok(())
}

/// Exhaust complete tiny physical-layout sets, not just a few successful solves.
#[test]
fn canonical_source_ranks_preserve_small_layout_sets() -> eyre::Result<()> {
    for (expr, dim) in [
        ("~a", DimSize(1, 3, 2)),
        ("~a", DimSize(1, 4, 2)),
        ("~(a|b)", DimSize(1, 4, 2)),
    ] {
        let placer = ExactLocalPlacer::new(&graph(&[("out", expr)]))?;
        let mut sets = Vec::new();
        for enabled in [false, true] {
            let mut config = ExactPlacerConfig::new(dim);
            config.box_symmetry = None;
            config.rank_levels = 4;
            config.stage_levels = 4;
            config.model_params.insert(
                "canonical_source_ranks".into(),
                rsdsl::IValue::Bool(enabled),
            );
            let encoding = Encoding::build(placer.netlist(), &config)?;
            let mut solver = SatSolver::new(11);
            solver.add_cnf(&encoding.cnf);
            let stop = AtomicBool::new(false);
            let signal = StopSignal {
                stop: &stop,
                deadline: Some(Instant::now() + Duration::from_secs(30)),
                restart: None,
            };
            let mut layouts = BTreeSet::new();
            loop {
                match solver.solve(&[], &signal) {
                    SolveResult::Unsat => break,
                    SolveResult::Interrupted => {
                        panic!("enumeration did not finish: {expr} enabled={enabled}")
                    }
                    SolveResult::Sat => {
                        let (kinds, lits) = verify::decode_kinds(&encoding, &solver);
                        layouts.insert(kinds);
                        solver.add_clause(&lits.into_iter().map(|lit| -lit).collect::<Vec<_>>());
                    }
                }
            }
            assert!(!layouts.is_empty());
            if expr == "~a" && dim == DimSize(1, 4, 2) {
                assert!(layouts.iter().any(|kinds| kinds
                    .iter()
                    .any(|kind| matches!(kind, CellKind::Repeater(_)))));
            }
            println!(
                "RANK PARITY {expr} enabled={enabled}: {} layouts",
                layouts.len()
            );
            sets.push(layouts);
        }
        assert_eq!(
            sets[0], sets[1],
            "{expr}: normalization changed physical layouts"
        );
    }
    Ok(())
}

#[test]
fn dff_fast_model_disabled_matches_original_cnf() -> eyre::Result<()> {
    let netlist = NorNetlist::from_text(sequential_netlist("dff-neg")?)?;
    let mut config = ExactPlacerConfig::new(DimSize(2, 7, 4));
    config.box_symmetry = None;
    config.rank_levels = 8;
    config.stage_levels = 8;
    config.model_file = Some("docs/rsdsl/dff_global_six_gate.rsdsl".into());
    let original = Encoding::build(&netlist, &config)?;
    config.model_file = Some("docs/rsdsl/dff_global_fast.rsdsl".into());
    config
        .model_params
        .insert("canonical_source_ranks".into(), rsdsl::IValue::Bool(false));
    let disabled = Encoding::build(&netlist, &config)?;
    assert_eq!(original.cnf.literals(), disabled.cnf.literals());
    Ok(())
}

#[test]
fn checkpoint_routes_and_block_budget_are_reversible() -> eyre::Result<()> {
    let net = NorNetlist::from_text("y=OR(a,b)")?;
    let dim = DimSize(5, 1, 2);
    let a = Position(0, 0, 1);
    let b = Position(4, 0, 1);
    let tap = Position(2, 0, 1);
    let mut cfg = ExactPlacerConfig::new(dim)
        .with_input_site("a", a, Direction::East)
        .with_input_site("b", b, Direction::West)
        .with_output_sites("y", [tap]);
    cfg.fixed_cells.extend([
        (a,CellKind::Switch(Direction::East)),(b,CellKind::Switch(Direction::West)),
        (Position(1,0,1),CellKind::Solid),(Position(3,0,1),CellKind::Solid),
        (Position(2,0,0),CellKind::Solid),(tap,CellKind::Dust),
    ]);
    cfg.tuning.starting_inputs.extend([("a".into(),a),("b".into(),b)]);
    cfg.tuning.starting_cells.extend([(a,CellKind::Switch(Direction::East)),(b,CellKind::Switch(Direction::West))]);
    cfg.tuning.prefer_logical_order = Some(Duration::from_secs(1));
    cfg.tuning.stage_edit_radius = Some(0);
    cfg.tuning.checkpoint_route_slack = Some(1);
    cfg.tuning.checkpoint_route_window = Some(1);
    cfg.tuning.checkpoint_route_hops = 3;
    cfg.model_params.insert("lazy_dust_merge".into(), true.into());
    for (budget, expected) in [(4,SolveResult::Sat),(0,SolveResult::Unsat)] {
        cfg.tuning.checkpoint_new_blocks = Some(budget);
        let enc = Encoding::build_dsl(&net,&cfg)?;
        let mut sat = SatSolver::new(1);
        sat.add_cnf(&enc.cnf);
        let stop = AtomicBool::new(false);
        let signal = StopSignal { stop: &stop, deadline: None, restart: None };
        assert_eq!(sat.solve(&[enc.prefer_logical_order.unwrap()],&signal),expected);
        assert_eq!(sat.solve(&[],&signal),SolveResult::Sat);
    }
    Ok(())
}

#[test]
fn partial_output_leaves_uncared_waveform_to_the_physical_solver() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("inv=NOR(a); y=OR(a,inv); out(y)")?);
    let mut cfg = ExactPlacerConfig::new(DimSize(4, 1, 2))
        .with_input_site("a", Position(2, 0, 0), Direction::East)
        .with_output_sites("y", [Position(3, 0, 1)]);
    cfg.model_params.insert("raw_truth_bits".into(), true.into());
    cfg.fixed_cells.insert(Position(3, 0, 0), CellKind::Solid);
    cfg.fixed_cells.insert(Position(3, 0, 1), CellKind::Torch(Direction::Bottom));
    // The requested net is constant high. The actual torch is NOT a.
    cfg.output_care.insert("y".into(), 1);
    let (ExactOutcome::Placed(p), _) = placer.place(&cfg)? else {
        panic!("the required low-input row agrees");
    };
    let formula = &p.rcell.expectations.iter().find(|e| e.output == "y").unwrap().expression;
    assert_eq!(super::synthesis::truth_table(&["a"], formula)?, 1);
    cfg.output_care.insert("y".into(), 2);
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
    cfg.output_care.clear();
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
    Ok(())
}

#[test]
fn projected_cared_rows_save_the_measured_omitted_output() -> eyre::Result<()> {
    let net = NorNetlist::from_text("inv=NOR(a); y=NOR(a,inv); out(y)")?;
    let placer = ExactLocalPlacer::from_netlist(net);
    let tap = Position(3, 0, 1);
    let mut cfg = ExactPlacerConfig::new(DimSize(4, 1, 2))
        .with_input_site("a", Position(2, 0, 0), Direction::East)
        .with_output_sites("y", [tap]);
    cfg.model_params.insert("raw_truth_bits".into(), true.into());
    cfg.fixed_cells.insert(Position(3, 0, 0), CellKind::Solid);
    cfg.fixed_cells.insert(tap, CellKind::Torch(Direction::Bottom));
    cfg.project_cared_electrical_rows = true;
    cfg.output_care.insert("y".into(), 2);
    let encoding = Encoding::build_dsl(placer.netlist(), &cfg)?;
    assert_eq!(encoding.electrical_rows, 2);
    let placed = expect_placed(&placer, &cfg);
    // The active input forces the torch off. At the omitted input the real
    // torch is on, although the requested net is the constant-zero function.
    assert!(placed.signals.contains(&(tap, 1)));
    assert_eq!(super::synthesis::truth_table(&["a"], &placed.rcell.expectations[0].expression)?, 1);
    assert!(placed.rcell.verify(&placed.rcell.build()?)?.failures.is_empty());
    cfg.output_care.insert("y".into(), 1);
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
    Ok(())
}

#[test]
fn projected_cared_rows_preserve_the_full_sixteen_row_cnf() -> eyre::Result<()> {
    let net = NorNetlist::from_text("y=NOR(a,b,c,d); out(y)")?;
    let mut cfg = ExactPlacerConfig::new(DimSize(3, 3, 2));
    cfg.model_params.insert("raw_truth_bits".into(), true.into());
    cfg.output_care.insert("y".into(), 0xffff);
    let all = Encoding::build_dsl(&net, &cfg)?;
    cfg.project_cared_electrical_rows = true;
    let same = Encoding::build_dsl(&net, &cfg)?;
    assert_eq!(same.electrical_rows, u64::MAX);
    assert_eq!(same.cnf.num_vars(), all.cnf.num_vars());
    assert!(same.cnf.literals() == all.cnf.literals(), "full CNF changed");
    cfg.output_care.insert("y".into(), 0x03bf);
    let nine = Encoding::build_dsl(&net, &cfg)?;
    assert_eq!(nine.electrical_rows.count_ones(), 9);
    assert!(nine.cnf.clause_count() < all.cnf.clause_count());
    Ok(())
}

#[test]
fn projected_cared_rows_fall_back_on_older_custom_models() -> eyre::Result<()> {
    let net = NorNetlist::from_text("y=NOR(a,b); out(y)")?;
    let mut cfg = ExactPlacerConfig::new(DimSize(3, 2, 2));
    cfg.model_params.insert("raw_truth_bits".into(), true.into());
    cfg.output_care.insert("y".into(), 3);
    let legacy = include_str!("exact_placer.rsdsl").lines()
        .filter(|line| !line.starts_with("fact omitted_electrical("))
        .collect::<Vec<_>>().join("\n").replace("not omitted_electrical(k)", "true");
    let path = std::env::temp_dir().join(format!("exact-legacy-rows-{}.rsdsl", std::process::id()));
    std::fs::write(&path, legacy)?;
    cfg.model_file = Some(path.clone());
    let baseline = Encoding::build_dsl(&net, &cfg)?;
    cfg.project_cared_electrical_rows = true;
    let result = Encoding::build_dsl(&net, &cfg);
    std::fs::remove_file(path)?;
    let old = result?;
    assert_eq!(old.electrical_rows, u64::MAX);
    assert!(baseline.cnf.literals() == old.cnf.literals(), "legacy CNF changed");
    Ok(())
}

#[test]
fn projected_cared_rows_include_each_outputs_required_cases() -> eyre::Result<()> {
    let net = NorNetlist::from_text("y=NOR(a,b); probe=NOR(a); out(y,probe)")?;
    let mut cfg = ExactPlacerConfig::new(DimSize(3, 2, 2));
    cfg.model_params.insert("raw_truth_bits".into(), true.into());
    cfg.project_cared_electrical_rows = true;
    cfg.output_care.insert("y".into(), 0b0011);
    // A probe with no mask requires every row, even in a partial stage.
    assert_eq!(Encoding::build_dsl(&net, &cfg)?.electrical_rows, u64::MAX);
    cfg.output_care.insert("probe".into(), 0b0101);
    assert_eq!(Encoding::build_dsl(&net, &cfg)?.electrical_rows, 0b0111);
    cfg.tuning.retain_removable_signals = true;
    cfg.removable_cells.insert(Position(1, 1, 0), CellKind::Solid);
    cfg.tuning.starting_wire_functions.insert(Position(1, 1, 0), 0b0101);
    assert_eq!(Encoding::build_dsl(&net, &cfg)?.electrical_rows, u64::MAX);
    Ok(())
}

#[test]
fn raw_bits_can_observe_an_always_on_output() -> eyre::Result<()> {
    let net = NorNetlist::from_text("inv=NOR(a); y=OR(a,inv); out(y)")?;
    let placer = ExactLocalPlacer::from_netlist(net);
    let mut cfg = ExactPlacerConfig::new(DimSize(4, 1, 2))
        .with_input_site("a", Position(0, 0, 0), Direction::East)
        .with_output_sites("y", [Position(3, 0, 1)]);
    cfg.workers = 1;
    cfg.model_params.insert("raw_truth_bits".into(), true.into());
    cfg.fixed_cells.insert(Position(3, 0, 0), CellKind::Solid);
    cfg.fixed_cells.insert(Position(3, 0, 1), CellKind::Torch(Direction::Bottom));
    let (result, _) = placer.place(&cfg)?;
    assert!(matches!(result, ExactOutcome::Placed(_)), "{result:?}");
    // Drive the mount directly. The same observable torch now turns off
    // when the lever is on, so it cannot implement this constant.
    cfg.input_sites.insert("a".into(), vec![(Position(2, 0, 0), Direction::East)]);
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
    Ok(())
}

#[test]
fn direct_truth_bits_admit_unlisted_passive_merge() -> eyre::Result<()> {
    // Two inputs meet on dust first. A repeater carries a|b to the base of
    // the output torch, where the third switch joins. The original graph
    // only names all three inputs, their NOR, and their complements.
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a,b,c)")?);
    let dim = DimSize(5, 4, 3);
    let mut cfg = ExactPlacerConfig::new(dim)
        .with_input_site("a", Position(0, 1, 1), Direction::East)
        .with_input_site("b", Position(4, 1, 1), Direction::West)
        .with_input_site("c", Position(3, 3, 1), Direction::West)
        .with_output_sites("out", [Position(2, 3, 2)]);
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                cfg.fixed_cells.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    cfg.fixed_cells.extend([
        (Position(0, 1, 1), CellKind::Switch(Direction::East)),
        (Position(1, 1, 1), CellKind::Solid),
        (Position(2, 1, 1), CellKind::Dust),
        (Position(2, 1, 0), CellKind::Solid),
        (Position(3, 1, 1), CellKind::Solid),
        (Position(4, 1, 1), CellKind::Switch(Direction::West)),
        (Position(2, 2, 1), CellKind::Repeater(Direction::South)),
        (Position(2, 2, 0), CellKind::Solid),
        (Position(2, 3, 1), CellKind::Solid),
        (Position(3, 3, 1), CellKind::Switch(Direction::West)),
        (Position(2, 3, 2), CellKind::Torch(Direction::Bottom)),
    ]);
    cfg.model_params
        .insert("lazy_dust_merge".into(), true.into());
    cfg.rank_levels = 0;
    cfg.stage_levels = 0;
    cfg.workers = 1;
    cfg.time_limit = Some(Duration::from_secs(3));
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
    cfg.model_params
        .insert("raw_truth_bits".into(), true.into());
    cfg.tuning.audit_public_pins = true;
    let (found, stats) = placer.place(&cfg)?;
    assert!(matches!(found, ExactOutcome::Placed(_)), "{found:?}");
    assert!(stats.audited_layouts > 0);
    assert_eq!(stats.audited_case_mask, 0xff);
    assert!(stats.audited_case_rcell.is_some());
    let enc = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&enc.cnf);
    let stop = AtomicBool::new(false);
    let signal = StopSignal { stop: &stop, deadline: None, restart: None };
    assert_eq!(solver.solve(&[], &signal), SolveResult::Sat);
    let mut decoded = verify::decode(&enc, &solver, placer.netlist());
    let physical = verify::build_world(dim, &decoded.kinds);
    let mut replay = port_replay::PortReplay::new(&enc, placer.netlist(), &decoded, &physical, &cfg.tuning);
    decoded.functions.fill(None);
    for pos in [Position(2, 1, 1), Position(2, 3, 2)] {
        let cell = enc.geometry.index(pos);
        decoded.outputs = vec![("out".into(), pos)];
        for target in [0xee, 0x01] {
            decoded.observed = vec![("out".into(), target)];
            for mask in [0x10, 0x15, 0x55, 0xff] {
                assert_eq!(
                    replay.accepts(cell, target, mask),
                    verify::verify_combinational_rows(placer.netlist(), &decoded, &physical, &cfg.tuning, mask).is_ok(),
                    "position={pos:?} target={target:#x} mask={mask:#x}",
                );
            }
        }
    }
    let mut sweeping=cfg.clone();
    sweeping.tuning.power_sweeps=4;
    sweeping.tuning.output_cone_sweeps=4;
    assert!(matches!(placer.place(&sweeping)?.0,ExactOutcome::Placed(_)));
    sweeping.fixed_cells.insert(Position(2,2,1), CellKind::Air);
    assert!(matches!(placer.place(&sweeping)?.0,ExactOutcome::Infeasible));

    // Read the middle dust OR(a,b) as a tentative output. Its actual
    // waveform lies outside the named vocabulary, but it agrees with the
    // target NOR(a,b,c) when c alone is on. The final table must still fail.
    let mut warm = cfg.clone();
    warm.output_sites
        .insert("out".into(), vec![Position(2, 1, 1)]);
    warm.tuning.stage_input_cases = true;
    warm.tuning.project_port_rows = true;
    warm.tuning.stage_reachability = true;
    warm.tuning.logical_stage_budget = Some(Duration::from_millis(100));
    warm.tuning.starting_port_rows = 1 << 4;
    for (free, electrical, expected) in [
        (false, false, SolveResult::Unsat),
        (true, false, SolveResult::Sat),
        (true, true, SolveResult::Sat),
    ] {
        warm.tuning.raw_port_waveforms = free;
        warm.tuning.project_electrical_rows = electrical;
        warm.tuning.incremental_port_bits = electrical;
        let enc = Encoding::build_dsl(placer.netlist(), &warm)?;
        let mut sat = SatSolver::new(1);
        let split = enc.mandatory_suffix.unwrap();
        sat.add_stream(&enc.cnf.literals()[..split]);
        let stop = std::sync::atomic::AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: Some(Instant::now() + Duration::from_secs(5)),
            restart: None,
        };
        assert_eq!(sat.solve(&[], &signal), expected);
        if free {
            let wave = &enc.port_waveforms[0];
            let measured = wave.values.iter().enumerate().fold(0u64, |mask, (r, &bit)| {
                mask | (u64::from(sat.value(bit)) << r)
            });
            if electrical {
                // The protected row 4 agrees. Row 0 must electrically realize
                // OR(a,b)=0, while the target NOR(a,b,c) requires 1 there.
                assert_eq!(measured & (1 << 4), 0);
                assert_eq!(sat.solve(&[enc.port_row_bits[0][0]], &signal), SolveResult::Unsat);
                assert_eq!(sat.solve(&[], &signal), SolveResult::Sat);
            } else {
                assert_eq!(measured, 0xee);
                assert!(!enc.classes.iter().any(|c| c.function == measured));
            }
            assert_eq!(enc.distinguishing_rows.len(), 7);
            assert_eq!(
                port_functions::projected_outputs(&enc, &sat, 1 << 4)[0].1,
                Position(2, 1, 1)
            );
        }
        sat.add_stream(&enc.cnf.literals()[split..]);
        assert_eq!(sat.solve(&[], &signal), SolveResult::Unsat);
    }
    cfg.fixed_cells.insert(Position(2, 2, 1), CellKind::Air);
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
    Ok(())
}

#[test]
fn finite_vocabulary_observes_explicit_constant_high() -> eyre::Result<()> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text(
        "inv=NOR(a); high=OR(a,inv); out(high);"
    )?);
    let output = Position(2, 1, 1);
    let mut cfg = ExactPlacerConfig::new(DimSize(3, 2, 2))
        .with_input_site("a", Position(0, 0, 1), Direction::East)
        .with_output_sites("high", [output]);
    for z in 0..2 { for y in 0..2 { for x in 0..3 {
        cfg.fixed_cells.insert(Position(x,y,z), CellKind::Air);
    }}}
    cfg.fixed_cells.extend([
        (Position(0,0,1), CellKind::Switch(Direction::East)),
        (Position(1,0,1), CellKind::Solid),
        (Position(2,1,0), CellKind::Solid),
        (output, CellKind::Torch(Direction::Bottom)),
    ]);
    cfg.workers = 1;
    cfg.time_limit = Some(Duration::from_secs(5));
    for compact in [false,true] {
        cfg.model_params.insert("compact_signal_labels".into(), compact.into());
        assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Placed(_)));
    }
    cfg.fixed_cells.insert(output, CellKind::Dust);
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
    Ok(())
}

#[test]
fn measured_solid_tap_uses_a_repeater_for_weak_power() -> eyre::Result<()> {
    use crate::nbt::{NBTRoot, ToNBT};
    use crate::world::block::BlockKind;
    use crate::world::simulator::Simulator;

    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=OR(a)")?);
    let dim = DimSize(4, 1, 2);
    let switch = Position(0, 0, 1);
    let source = Position(1, 0, 1);
    let solid = Position(2, 0, 1);
    let read = Position(3, 0, 1);
    let mut cfg = ExactPlacerConfig::new(dim)
        .with_input_site("a", switch, Direction::Bottom)
        .with_output_sites("out", [read]);
    cfg.rank_levels = 0;
    cfg.stage_levels = 0;
    cfg.workers = 1;
    cfg.time_limit = Some(Duration::from_secs(5));
    for x in 0..4 {
        cfg.fixed_cells.insert(Position(x, 0, 0), CellKind::Solid);
    }
    cfg.fixed_cells.extend([
        (switch, CellKind::Switch(Direction::Bottom)),
        (source, CellKind::Dust),
        (solid, CellKind::Solid),
        (read, CellKind::Repeater(Direction::West)),
    ]);
    cfg.model_params.insert("raw_truth_bits".into(), true.into());
    cfg.tuning.checkpoint_solid_taps = true;
    cfg.tuning.starting_cells = cfg.fixed_cells.clone();
    cfg.tuning.starting_inputs.insert("a".into(), switch);
    cfg.tuning.starting_wire_functions.insert(solid, 0b10);
    cfg.tuning.prefer_logical_order = Some(Duration::from_secs(1));
    cfg.tuning.stage_edit_radius = Some(1);
    cfg.tuning.checkpoint_route_slack = Some(0);
    cfg.tuning.checkpoint_route_hops = 2;
    cfg.tuning.checkpoint_powered_paths = true;

    let enc = Encoding::build_dsl(placer.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&enc.cnf);
    let stop = AtomicBool::new(false);
    let signal = StopSignal { stop: &stop, deadline: None, restart: None };
    assert_eq!(solver.solve(&[enc.prefer_logical_order.unwrap()], &signal), SolveResult::Sat);
    let placed = expect_placed(&placer, &cfg);
    // The speculative neighborhood forbids the only legal output repeater.
    // Native search must still find it when the neighborhood is released.
    let mut speculative = cfg.clone();
    speculative.tuning.checkpoint_optional_kinds.insert(read, CellKind::Air);
    expect_placed(&placer, &speculative);
    let nbt = placed.placed.world.to_nbt().to_gzip_bytes()?;
    let world = NBTRoot::from_nbt_bytes(&nbt)?.to_world();
    let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 256, 50_000, 0)?;
    sim.drive_inputs_with_limits(vec![(switch, true)], 256, 50_000)?;
    assert!(matches!(sim.world()[solid].kind, BlockKind::Cobble { on_count, on_base_count:0 } if on_count > 0));
    let mut optional_support = cfg.clone();
    optional_support.fixed_cells.remove(&solid);
    optional_support.removable_cells.insert(solid, CellKind::Solid);
    optional_support.tuning.retain_removable_signals = true;
    // The aggregate simulation reading of a solid can disagree with the
    // native power bit. Keeping the support must still admit the real wire.
    optional_support.tuning.starting_wire_functions.insert(solid, 0);
    for raw in [false,true] {
        optional_support.model_params.insert("raw_truth_bits".into(), raw.into());
        expect_placed(&placer, &optional_support);
    }
    assert!(sim.world()[read].kind.is_powered());
    sim.drive_inputs_with_limits(vec![(switch, false)], 256, 50_000)?;
    assert!(!sim.world()[read].kind.is_powered());

    cfg.fixed_cells.insert(read, CellKind::Dust);
    assert!(matches!(placer.place(&cfg)?.0, ExactOutcome::Infeasible));
    cfg.fixed_cells.insert(source, CellKind::Repeater(Direction::West));
    let strong = expect_placed(&placer,&cfg);
    let bytes = strong.placed.world.to_nbt().to_gzip_bytes()?;
    let world = NBTRoot::from_nbt_bytes(&bytes)?.to_world();
    let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 256, 50_000, 0)?;
    sim.drive_inputs_with_limits(vec![(switch,true)],256,50_000)?;
    assert!(matches!(sim.world()[solid].kind, BlockKind::Cobble {on_base_count,..} if on_base_count > 0));
    assert!(sim.world()[read].kind.is_powered());

    let layout = ExactLayout::from_placement(dim, &strong);
    let mut deletion = ExactPlacerConfig::new(dim);
    deletion.rank_levels = 0;
    deletion.stage_levels = 0;
    deletion.workers = 1;
    let (ExactOutcome::Placed(held), _) = placer.minimize_existing(&layout, &deletion)? else {
        panic!("original repeater read must be attainable");
    };
    let (ExactOutcome::Placed(moved), _) = placer.minimize_existing_with_free_outputs(&layout, &deletion)? else {
        panic!("source repeater must remain readable");
    };
    assert!(moved.block_count < held.block_count);
    assert!(moved.placed.outputs.iter().any(|port| {
        port.name == "out" && port.position == [source.0, source.1, source.2]
    }));

    let inverter = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a)")?);
    cfg.fixed_cells.insert(source, CellKind::Dust);
    cfg.fixed_cells.insert(read, CellKind::Torch(Direction::West));
    cfg.tuning.starting_cells = cfg.fixed_cells.clone();
    let enc = Encoding::build_dsl(inverter.netlist(), &cfg)?;
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&enc.cnf);
    assert_eq!(solver.solve(&[enc.prefer_logical_order.unwrap()], &signal), SolveResult::Sat);
    let inverted = expect_placed(&inverter, &cfg);
    let bytes = inverted.placed.world.to_nbt().to_gzip_bytes()?;
    let world = NBTRoot::from_nbt_bytes(&bytes)?.to_world();
    let mut sim = Simulator::from_settled_with_limits_and_trace(&world, 256, 50_000, 0)?;
    sim.drive_inputs_with_limits(vec![(switch, true)], 256, 50_000)?;
    assert!(!sim.world()[read].kind.is_powered());
    sim.drive_inputs_with_limits(vec![(switch, false)], 256, 50_000)?;
    assert!(sim.world()[read].kind.is_powered());
    Ok(())
}
