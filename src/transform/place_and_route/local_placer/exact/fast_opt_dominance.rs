//! Track T3 harness (`docs/exact_dominance.md`): time to a proven optimum
//! and to the UNSAT proof one block below it, with and without the dominance
//! families of `dominance.rs`. Serial; run under the shared CPU lock.
//!
//! `DOM_BENCH_MODE=place` (default): `ExactLocalPlacer::place` with
//! `optimize`, reporting wall time and whether optimality was proven.
//! `DOM_BENCH_MODE=unsat`: one CaDiCaL call on the encoding with
//! `max_blocks = optimum - 1` (the last step of an optimality proof).
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::encode::Encoding;
use super::solver::{SatSolver, StopSignal};
use super::{Dominance, ExactLocalPlacer, ExactOutcome, ExactPlacerConfig};
use crate::graph::logic::LogicGraph;
use crate::world::position::DimSize;

/// (name, assignments, box, optimum blocks measured with every family off;
/// used for the `unsat` budget).
pub(super) fn instances() -> Vec<(&'static str, Vec<(&'static str, &'static str)>, DimSize, usize)> {
    vec![
        ("inverter", vec![("out", "~a")], DimSize(1, 3, 2), 3),
        ("nor_1x4x2", vec![("out", "~(a|b)")], DimSize(1, 4, 2), 4),
        ("nor_2x5x3", vec![("out", "~(a|b)")], DimSize(2, 5, 3), 4),
        ("or", vec![("out", "a|b")], DimSize(2, 4, 3), 4),
        ("and", vec![("out", "a&b")], DimSize(2, 4, 3), 9),
        ("nand", vec![("out", "~(a&b)")], DimSize(2, 4, 3), 9),
        ("xor", vec![("out", "a^b")], DimSize(2, 6, 4), 0),
    ]
}

#[test]
#[ignore = "serial A/B of the dominance families; take the CPU lock"]
fn benchmark_dominance() -> eyre::Result<()> {
    let env = |name: &str| std::env::var(name).ok();
    let seeds: Vec<u32> = env("DOM_BENCH_SEEDS")
        .map(|s| s.split(',').map(|n| n.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![1, 2, 3]);
    let seconds: u64 = env("DOM_BENCH_SECONDS").and_then(|s| s.parse().ok()).unwrap_or(60);
    let workers: usize = env("DOM_BENCH_WORKERS").and_then(|s| s.parse().ok()).unwrap_or(8);
    let mode = env("DOM_BENCH_MODE").unwrap_or_else(|| "place".into());
    let selected = env("DOM_BENCH_CASES").unwrap_or_default();
    let chosen = env("DOM_BENCH_VARIANTS").unwrap_or_default();
    let label = env("DOM_BENCH_LABEL").unwrap_or_else(|| mode.clone());
    let directory = Path::new("target/dominance").join(label);
    std::fs::create_dir_all(&directory)?;
    let none = Dominance::default();
    let variants = [
        ("off", none),
        ("d1", Dominance { isolated_solids: true, ..none }),
        ("d1b", Dominance { unread_solids: true, ..none }),
        ("d2", Dominance { anchor: true, ..none }),
        ("d3", Dominance { input_swap: true, ..none }),
        ("all", Dominance::all()),
    ];
    let mut rows = Vec::new();
    for (case_index, (name, assignments, dim, optimum)) in instances().into_iter().enumerate() {
        if !selected.is_empty() && !selected.split(',').any(|s| s == name) {
            continue;
        }
        if mode == "unsat" && optimum == 0 {
            continue;
        }
        let graph = LogicGraph::from_assignments(
            assignments.into_iter().map(|(n, e)| (n.to_owned(), e.to_owned())),
        )?
        .prepare_place()?;
        let placer = ExactLocalPlacer::new(&graph)?;
        for (seed_index, &seed) in seeds.iter().enumerate() {
            let mut order = variants
                .iter()
                .filter(|(v, _)| chosen.is_empty() || chosen.split(',').any(|c| c == *v))
                .collect::<Vec<_>>();
            if (case_index + seed_index) % 2 == 1 {
                order.reverse();
            }
            for &(variant, dominance) in order {
                let mut config = ExactPlacerConfig::new(dim);
                config.seed = seed;
                config.workers = workers;
                config.time_limit = Some(Duration::from_secs(seconds));
                config.tuning.dominance = dominance;
                let mut row = serde_json::json!({"case":name,"seed":seed,"variant":variant,
                    "mode":mode,"dim":[dim.0,dim.1,dim.2],"limit_s":seconds,"workers":workers});
                if mode == "unsat" {
                    config.max_blocks = Some(optimum - 1);
                    let started = Instant::now();
                    let encoding = Encoding::build(placer.netlist(), &config)?;
                    row["encode_s"] = started.elapsed().as_secs_f64().into();
                    let mut solver = SatSolver::new(seed);
                    solver.count_learned();
                    solver.add_cnf(&encoding.cnf);
                    let stop = AtomicBool::new(false);
                    let signal = StopSignal {
                        stop: &stop,
                        deadline: Some(Instant::now() + Duration::from_secs(seconds)),
                        restart: None,
                    };
                    let start = Instant::now();
                    let result = solver.solve(&[], &signal);
                    row["status"] = format!("{result:?}").into();
                    row["solve_s"] = start.elapsed().as_secs_f64().into();
                    row["learned"] = solver.learned().into();
                    row["clauses"] = encoding.cnf.clause_count().into();
                    row["added"] = serde_json::json!(encoding.dominance_clauses);
                } else {
                    config.optimize = true;
                    let start = Instant::now();
                    let (outcome, stats) = placer.place(&config)?;
                    row["wall_s"] = start.elapsed().as_secs_f64().into();
                    row["status"] = match &outcome {
                        ExactOutcome::Placed(_) => "placed",
                        ExactOutcome::Infeasible => "infeasible",
                        ExactOutcome::Unknown { .. } => "unknown",
                    }
                    .into();
                    row["optimal"] = stats.optimal.into();
                    row["blocks"] = match &outcome {
                        ExactOutcome::Placed(p) => p.block_count.into(),
                        _ => serde_json::Value::Null,
                    };
                    row["encode_s"] = stats.encode_time.as_secs_f64().into();
                    row["solve_s"] = stats.solve_time.as_secs_f64().into();
                    row["clauses"] = stats.clauses.into();
                }
                println!("DOM_BENCH {row}");
                rows.push(row);
                std::fs::write(directory.join("results.json"), serde_json::to_vec_pretty(&rows)?)?;
            }
        }
    }
    Ok(())
}
