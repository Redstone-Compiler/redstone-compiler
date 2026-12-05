//! Default-mode (no `timing`) feedback rings: does the Exact placer accept a
//! layout whose gates sit on a cycle of physical power relations?
//!
//! `docs/lean_g1_default_mode.md` records the outcomes. Rule "정당화" orders
//! only chosen contributions (`Contrib`), so a ring whose closing relation is
//! not chosen satisfies Φ; the question is which later check removes it.

use std::time::Duration;

use super::*;

/// Lever `a` on block B; B → repeater → block C; dust on C runs back over
/// the y = 1 row onto B (dust powers the block below it). Once `a` has been
/// on, the ring keeps itself lit. `(2, 0, 2)` is the dust on B (end of the
/// ring); `(0, 0, 1)` is a dust beside the lever, outside the ring.
fn dust_latch(output: Position) -> ExactPlacerConfig {
    let dim = DimSize(5, 2, 3);
    let mut config = ExactPlacerConfig::new(dim)
        .with_input_site("a", Position(1, 0, 1), Direction::East)
        .with_output_sites("out", [output]);
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                config.fixed_cells.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    for (position, kind) in [
        (Position(0, 0, 0), CellKind::Solid),
        (Position(0, 0, 1), CellKind::Dust),
        (Position(1, 0, 1), CellKind::Switch(Direction::East)),
        (Position(2, 0, 1), CellKind::Solid),
        (Position(3, 0, 0), CellKind::Solid),
        (Position(3, 0, 1), CellKind::Repeater(Direction::West)),
        (Position(4, 0, 1), CellKind::Solid),
        (Position(4, 0, 2), CellKind::Dust),
        (Position(4, 1, 1), CellKind::Solid),
        (Position(4, 1, 2), CellKind::Dust),
        (Position(3, 1, 1), CellKind::Solid),
        (Position(3, 1, 2), CellKind::Dust),
        (Position(2, 1, 1), CellKind::Solid),
        (Position(2, 1, 2), CellKind::Dust),
        (Position(2, 0, 2), CellKind::Dust),
    ] {
        config.fixed_cells.insert(position, kind);
    }
    config.time_limit = Some(Duration::from_secs(30));
    config
}

/// The ring of `PhiExamples.lean` (four repeaters, four blocks, lever on B),
/// shifted by one in x, with an output dust beside the lever.
fn repeater_ring() -> ExactPlacerConfig {
    let dim = DimSize(4, 3, 2);
    let mut config = ExactPlacerConfig::new(dim)
        .with_input_site("a", Position(0, 0, 1), Direction::East)
        .with_output_sites("out", [Position(0, 1, 1)]);
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                config.fixed_cells.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    for (position, kind) in [
        (Position(0, 0, 1), CellKind::Switch(Direction::East)),
        (Position(1, 0, 1), CellKind::Solid), // B
        (Position(2, 0, 0), CellKind::Solid),
        (Position(2, 0, 1), CellKind::Repeater(Direction::West)), // R1: B → C
        (Position(3, 0, 1), CellKind::Solid), // C
        (Position(3, 1, 0), CellKind::Solid),
        (Position(3, 1, 1), CellKind::Repeater(Direction::South)), // R2: C → D
        (Position(3, 2, 1), CellKind::Solid), // D
        (Position(2, 2, 0), CellKind::Solid),
        (Position(2, 2, 1), CellKind::Repeater(Direction::East)), // R3: D → E
        (Position(1, 2, 1), CellKind::Solid), // E
        (Position(1, 1, 0), CellKind::Solid),
        (Position(1, 1, 1), CellKind::Repeater(Direction::North)), // R4: E → B
        (Position(0, 1, 0), CellKind::Solid),
        (Position(0, 1, 1), CellKind::Dust),
    ] {
        config.fixed_cells.insert(position, kind);
    }
    config.time_limit = Some(Duration::from_secs(30));
    config
}

#[derive(Debug, Clone, Copy)]
enum Setting {
    Default,
    NoSymmetry,
    RequireUseful,
    Lazy,
    Timing,
    StructuralCheck,
}

/// Every setting except `StructuralCheck` studies the placer without the
/// structural check, which is on by default since it closed the G1 gap.
fn configure(mut config: ExactPlacerConfig, setting: Setting) -> ExactPlacerConfig {
    config.tuning.gate_cycle_check = false;
    match setting {
        Setting::Default => {}
        Setting::NoSymmetry => config.box_symmetry = None,
        Setting::RequireUseful => {
            config.model_params.insert("require_useful".into(), true.into());
        }
        Setting::Lazy => {
            config.rank_levels = 0;
            config.stage_levels = 0;
        }
        Setting::Timing => config.timing = true,
        Setting::StructuralCheck => config.tuning.gate_cycle_check = true,
    }
    config
}

fn run(name: &str, config: &ExactPlacerConfig) -> eyre::Result<(ExactOutcome, ExactPlacerStats)> {
    let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=OR(a)")?);
    let (outcome, stats) = placer.place(config)?;
    let summary = match &outcome {
        ExactOutcome::Placed(_) => "Placed".to_string(),
        ExactOutcome::Infeasible => "Infeasible".to_string(),
        ExactOutcome::Unknown { last_rejection } => format!("Unknown({last_rejection:?})"),
    };
    eprintln!(
        "RING {name}: {summary} full_sat={} refinements={} loops={} feedback={} gate_cycles={}",
        stats.full_sat_candidates,
        stats.refinements,
        stats.loop_formulas,
        stats.feedback_cuts,
        stats.gate_cycle_cuts,
    );
    Ok((outcome, stats))
}

/// The ring is visible at the output: Φ admits it (one full CNF model) and
/// the simulator's `1 -> 0` transition check rejects it.
#[test]
fn default_mode_output_latch_is_caught_by_transitions() -> eyre::Result<()> {
    let config = configure(dust_latch(Position(2, 0, 2)), Setting::Default);
    let (outcome, stats) = run("latch@out unchecked", &config)?;
    assert_eq!(stats.full_sat_candidates, 1, "Φ admits the ring");
    assert_eq!(stats.refinements, 1);
    let ExactOutcome::Unknown { last_rejection: Some(message) } = outcome else {
        panic!("expected a simulator rejection, got {outcome:?}");
    };
    assert!(message.contains("transition 1->0"), "{message}");
    Ok(())
}

/// The ring is not observed: Φ admits it and every simulator check passes,
/// although with the lever off the world has a second settled state (ring lit).
#[test]
fn default_mode_hidden_latch_is_placed() -> eyre::Result<()> {
    let (outcome, stats) = run("latch hidden unchecked", &configure(dust_latch(Position(0, 0, 1)), Setting::Default))?;
    assert!(matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
    assert_eq!(stats.refinements, 0);
    Ok(())
}

/// With the default tuning (structural check on), both rings that pass the
/// simulator unchecked are rejected before the simulator.
#[test]
fn default_tuning_rejects_hidden_rings() -> eyre::Result<()> {
    for (name, config) in [
        ("latch hidden default", dust_latch(Position(0, 0, 1))),
        ("repeater ring default", repeater_ring()),
    ] {
        assert!(config.tuning.gate_cycle_check, "{name}: check is on by default");
        let (outcome, stats) = run(name, &config)?;
        assert!(!matches!(outcome, ExactOutcome::Placed(_)), "{name}: {outcome:?}");
        assert!(stats.gate_cycle_cuts >= 1, "{name}");
    }
    Ok(())
}

/// Every setting on both layouts; prints the outcome table for the document.
#[test]
#[ignore]
fn default_mode_ring_survey() -> eyre::Result<()> {
    for setting in [
        Setting::Default,
        Setting::NoSymmetry,
        Setting::RequireUseful,
        Setting::Lazy,
        Setting::Timing,
        Setting::StructuralCheck,
    ] {
        for (name, config) in [
            ("latch@out", dust_latch(Position(2, 0, 2))),
            ("latch hidden", dust_latch(Position(0, 0, 1))),
            ("repeater ring", repeater_ring()),
        ] {
            run(&format!("{name} {setting:?}"), &configure(config, setting))?;
        }
    }
    Ok(())
}

/// The structural check (`ExactTuning::gate_cycle_check`) removes both
/// latches before simulation.
#[test]
fn gate_cycle_check_rejects_rings() -> eyre::Result<()> {
    for config in [dust_latch(Position(2, 0, 2)), dust_latch(Position(0, 0, 1)), repeater_ring()] {
        let (outcome, stats) = run("check", &configure(config, Setting::StructuralCheck))?;
        assert!(!matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
        assert_eq!(stats.refinements, 0, "rejected before the simulator");
        assert!(stats.gate_cycle_cuts >= 1);
    }
    Ok(())
}

fn graph_placer(assignments: &[(&str, &str)]) -> eyre::Result<ExactLocalPlacer> {
    let graph = crate::graph::logic::LogicGraph::from_assignments(
        assignments.iter().map(|(n, e)| (n.to_string(), e.to_string())),
    )?
    .prepare_place()?;
    ExactLocalPlacer::new(&graph)
}

/// Every Φ layout (Kind projection of the CNF models, before loop nogoods and
/// simulation) of small default-mode instances, split by whether its present
/// relations close a gate cycle. Also the minimum block count over each part.
/// What the restriction (`gate_cycle_check`, or `timing`) can lose.
#[test]
#[ignore]
fn default_mode_gate_cycle_census() -> eyre::Result<()> {
    use super::encode::Encoding;
    use super::solver::{SatSolver, SolveResult, StopSignal};
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;
    let cases: [(&str, &[(&str, &str)], DimSize); 6] = [
        ("inverter", &[("out", "~a")], DimSize(1, 3, 2)),
        ("nor", &[("out", "~(a|b)")], DimSize(1, 4, 2)),
        ("or", &[("out", "a|b")], DimSize(1, 4, 2)),
        ("buffer", &[("out", "a")], DimSize(2, 3, 2)),
        ("inverter", &[("out", "~a")], DimSize(2, 3, 2)),
        ("or", &[("out", "a|b")], DimSize(2, 4, 2)),
    ];
    for (name, assignments, dim) in cases {
        let placer = graph_placer(assignments)?;
        for timing in [false, true] {
            let mut config = ExactPlacerConfig::new(dim);
            config.timing = timing;
            let encoding = Encoding::build(placer.netlist(), &config)?;
            let mut solver = SatSolver::new(1);
            solver.add_cnf(&encoding.cnf);
            let stop = AtomicBool::new(false);
            let signal = StopSignal {
                stop: &stop,
                deadline: Some(Instant::now() + Duration::from_secs(600)),
                restart: None,
            };
            let (mut total, mut cyclic) = (0usize, 0usize);
            let (mut best_all, mut best_acyclic) = (usize::MAX, usize::MAX);
            let mut smallest_cyclic: Option<usize> = None;
            loop {
                match solver.solve(&[], &signal) {
                    SolveResult::Sat => {
                        let (kinds, lits) = super::verify::decode_kinds(&encoding, &solver);
                        let blocks = kinds.iter().filter(|k| **k != CellKind::Air).count();
                        total += 1;
                        best_all = best_all.min(blocks);
                        if super::gate_cycles::stages(&encoding, &|lit| solver.value(lit)).is_none() {
                            cyclic += 1;
                            smallest_cyclic = Some(smallest_cyclic.map_or(blocks, |b| b.min(blocks)));
                        } else {
                            best_acyclic = best_acyclic.min(blocks);
                        }
                        // Block this Kind projection (every Feeds is a function of Kind).
                        solver.add_clause(&lits.iter().map(|l| -l).collect::<Vec<_>>());
                    }
                    SolveResult::Unsat => break,
                    other => panic!("{name}: enumeration did not finish: {other:?}"),
                }
            }
            eprintln!(
                "CENSUS {name} {}x{}x{} timing={timing}: layouts={total} gate_cyclic={cyclic} \
                 min_blocks_all={best_all} min_blocks_acyclic={best_acyclic} smallest_cyclic={:?}",
                dim.0, dim.1, dim.2,
                smallest_cyclic,
            );
            if timing {
                assert_eq!(cyclic, 0, "timing admits no gate cycle");
            }
            assert_eq!(best_all, best_acyclic, "the check keeps the minimum block count");
        }
    }
    Ok(())
}

/// Placer A/B: default, `gate_cycle_check`, `timing`. Env as
/// `benchmark_proven_pruning`: GATE_BENCH_SEEDS, GATE_BENCH_SECONDS,
/// GATE_BENCH_WORKERS, GATE_BENCH_OPTIMIZE, GATE_BENCH_CASES.
#[test]
#[ignore]
fn benchmark_gate_cycle_check() -> eyre::Result<()> {
    use std::time::Instant;
    let env = |name: &str| std::env::var(name).ok();
    let seeds: Vec<u32> = env("GATE_BENCH_SEEDS")
        .map(|s| s.split(',').map(|n| n.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![1, 2, 3, 11, 23]);
    let seconds: u64 = env("GATE_BENCH_SECONDS").and_then(|s| s.parse().ok()).unwrap_or(15);
    let workers: usize = env("GATE_BENCH_WORKERS").and_then(|s| s.parse().ok()).unwrap_or(8);
    let optimize = env("GATE_BENCH_OPTIMIZE").is_some();
    let selected = env("GATE_BENCH_CASES").unwrap_or_default();
    let label = env("GATE_BENCH_LABEL").unwrap_or_else(|| "place".into());
    let directory = std::path::Path::new("target/gate-cycle").join(label);
    std::fs::create_dir_all(&directory)?;
    let cases: Vec<(&str, Vec<(&str, &str)>, DimSize)> = vec![
        ("inverter", vec![("out", "~a")], DimSize(1, 3, 2)),
        ("nor", vec![("out", "~(a|b)")], DimSize(1, 4, 2)),
        ("and", vec![("out", "a&b")], DimSize(2, 4, 3)),
        ("or", vec![("out", "a|b")], DimSize(2, 4, 3)),
        ("xor", vec![("out", "a^b")], DimSize(2, 6, 4)),
        ("half_adder", vec![("sum", "a^b"), ("carry", "a&b")], DimSize(2, 7, 5)),
    ];
    let variants = ["off", "gate_cycles", "timing"];
    let mut rows = Vec::new();
    for (case_index, (name, assignments, dim)) in cases.into_iter().enumerate() {
        if !selected.is_empty() && !selected.split(',').any(|s| s == name) {
            continue;
        }
        let placer = graph_placer(&assignments)?;
        for (seed_index, &seed) in seeds.iter().enumerate() {
            let mut order = variants.to_vec();
            if (case_index + seed_index) % 2 == 1 {
                order.reverse();
            }
            for variant in order {
                let mut config = ExactPlacerConfig::new(dim);
                config.seed = seed;
                config.workers = workers;
                config.optimize = optimize;
                config.time_limit = Some(Duration::from_secs(seconds));
                config.tuning.gate_cycle_check = variant == "gate_cycles";
                config.timing = variant == "timing";
                let start = Instant::now();
                let (outcome, stats) = placer.place(&config)?;
                let mut row = serde_json::json!({"case":name,"seed":seed,"variant":variant,
                    "dim":[dim.0,dim.1,dim.2],"limit_s":seconds,"workers":workers,"optimize":optimize});
                row["wall_s"] = start.elapsed().as_secs_f64().into();
                row["status"] = match &outcome {
                    ExactOutcome::Placed(_) => "placed",
                    ExactOutcome::Infeasible => "infeasible",
                    ExactOutcome::Unknown { .. } => "unknown",
                }
                .into();
                row["blocks"] = match &outcome {
                    ExactOutcome::Placed(p) => p.block_count.into(),
                    _ => serde_json::Value::Null,
                };
                row["optimal"] = stats.optimal.into();
                row["clauses"] = stats.clauses.into();
                row["refinements"] = stats.refinements.into();
                row["gate_cycle_cuts"] = stats.gate_cycle_cuts.into();
                row["full_sat"] = stats.full_sat_candidates.into();
                println!("GATE_BENCH {row}");
                rows.push(row);
                std::fs::write(directory.join("results.json"), serde_json::to_vec_pretty(&rows)?)?;
            }
        }
    }
    Ok(())
}
