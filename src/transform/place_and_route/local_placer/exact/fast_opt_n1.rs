//! Track N1 harness (`docs/fast_optimal_a_tier.md`): wall time to a proven
//! optimum on the A tier under combinations of the static block bound, its
//! cardinality floor, merged-dust mode, dominance and proven pruning.
//! Serial; take the shared CPU lock for runs over 4 cores or 30 s.
//!
//! `N1_CONFIGS` (comma list of names below), `N1_CASES` (instance names of
//! `fast_opt_lower_bound::common_instances`, plus `xor2`, `mux`, `half_adder`),
//! `N1_SEEDS`, `N1_WORKERS` (comma lists), `N1_SECONDS`. One JSON line per run.

use std::time::{Duration, Instant};

use super::*;
use crate::graph::logic::LogicGraph;

fn graph(assignments: &[(&str, &str)]) -> LogicGraph {
    LogicGraph::from_assignments(
        assignments
            .iter()
            .map(|(name, expr)| (name.to_string(), expr.to_string())),
    )
    .unwrap()
    .prepare_place()
    .unwrap()
}

/// Named configurations; `base` is `ExactPlacerConfig::new` with `optimize`.
pub(super) fn apply(name: &str, config: &mut ExactPlacerConfig) {
    for part in name.split('+') {
        match part {
            "base" => {}
            // Static bound: seed + cardinality floor.
            "sb" => config.tuning.static_block_bound = true,
            // Static bound: seed only.
            "sbn" => {
                config.tuning.static_block_bound = true;
                config.tuning.static_block_floor = false;
            }
            "m" => {
                config
                    .model_params
                    .insert("lazy_dust_merge".into(), true.into());
            }
            "dom" => config.tuning.dominance = Dominance::all(),
            "pp" => config.tuning.proven_pruning = ProvenPruning::all(),
            "fast" => config.apply_fast_optimal(),
            other => panic!("unknown config part {other}"),
        }
    }
}

fn instances() -> Vec<(&'static str, LogicGraph, DimSize)> {
    let mut list = super::fast_opt_lower_bound::common_instances();
    list.push(("mux", graph(&[("out", "(a&~s)|(b&s)")]), DimSize(2, 6, 4)));
    list.push(("half_adder", graph(&[("s", "a^b"), ("c", "a&b")]), DimSize(3, 6, 4)));
    list
}

fn env_list<T: std::str::FromStr>(name: &str, default: &str) -> Vec<T> {
    std::env::var(name)
        .unwrap_or_else(|_| default.into())
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().ok().unwrap())
        .collect()
}

#[test]
#[ignore = "measurement; take the CPU lock"]
fn fast_opt_n1_bench() {
    let configs: Vec<String> = env_list("N1_CONFIGS", "base,sb,sbn");
    let cases: Vec<String> = env_list("N1_CASES", "not,nor2,nor2_big,or2,and2,nand2");
    let seeds: Vec<u32> = env_list("N1_SEEDS", "1,2,3");
    let workers: Vec<usize> = env_list("N1_WORKERS", "1,8");
    let seconds: u64 = env_list("N1_SECONDS", "20")[0];
    let all = instances();
    for case in &cases {
        let (name, logic, dim) = all.iter().find(|(n, _, _)| n == case).expect("instance");
        let placer = ExactLocalPlacer::new(logic).unwrap();
        for &w in &workers {
            for config_name in &configs {
                for &seed in &seeds {
                    let mut config = ExactPlacerConfig::new(*dim);
                    config.workers = w;
                    config.seed = seed;
                    config.optimize = true;
                    config.time_limit = Some(Duration::from_secs(seconds));
                    apply(config_name, &mut config);
                    let started = Instant::now();
                    let (outcome, stats) = placer.place(&config).unwrap();
                    let elapsed = started.elapsed().as_secs_f64();
                    println!(
                        "N1 {}",
                        serde_json::json!({
                            "instance": name, "dim": [dim.0, dim.1, dim.2], "config": config_name,
                            "workers": w, "seed": seed, "placed": matches!(outcome, ExactOutcome::Placed(_)),
                            "cost": stats.cost, "lower": stats.lower_bound, "optimal": stats.optimal,
                            "improvements": stats.improvements,
                            "first_full_sat_s": stats.first_full_sat.map(|d| d.as_secs_f64()),
                            "elapsed_s": elapsed,
                        })
                    );
                }
            }
        }
    }
}
