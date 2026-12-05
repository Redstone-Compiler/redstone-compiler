//! Measurement harness for track T1 of the fast-optimality goal: case-subset
//! CEGIS (`ExactTuning::case_cegis`). Results: `docs/case_subset_cegis.md`.
//!
//! `cargo test --release --lib fast_opt_cases -- --ignored --nocapture`
//! Environment: `CEGIS_SECONDS` (time limit, default 60), `CEGIS_WORKERS`
//! (comma list, default "1,8"), `CEGIS_SEEDS` (default "1"), `CEGIS_ONLY`
//! (instance name filter), `CEGIS_VARIANTS` (comma list of
//! base, empty, chain, all).

use std::time::{Duration, Instant};

use super::tests::{full_adder_graph, graph};
use super::*;
use crate::graph::logic::LogicGraph;

fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

/// Truth tables of the outputs, bit `k` = case `k` (bit `i` of `k` = input `i`).
fn output_tables(netlist: &NorNetlist) -> (usize, Vec<u64>) {
    let values = netlist.net_values();
    let n = netlist.input_names().len();
    let tables = netlist
        .outputs
        .iter()
        .map(|(_, net)| {
            values[*net]
                .iter()
                .enumerate()
                .fold(0u64, |m, (k, &on)| m | (u64::from(on) << k))
        })
        .collect();
    (n, tables)
}

/// The cases of one longest monotone input chain counted by output drops
/// (the Markov decreases of `docs/torch_lower_bound.md`): the rows where the
/// torch lower bound argument needs an inversion.
pub(super) fn decrease_chain_cases(n: usize, outputs: &[u64]) -> u64 {
    // Per case: the best (drops, changes) along a chain from 0, and its predecessor.
    let mut best = vec![(0usize, 0usize); 1 << n];
    let mut prev = vec![0usize; 1 << n];
    for x in 1usize..1 << n {
        let (score, y) = (0..n)
            .filter(|b| x >> b & 1 == 1)
            .map(|b| {
                let y = x ^ 1 << b;
                let drop = outputs.iter().any(|f| f >> y & 1 == 1 && f >> x & 1 == 0);
                let change = outputs.iter().any(|f| (f >> y ^ f >> x) & 1 == 1);
                ((best[y].0 + usize::from(drop), best[y].1 + usize::from(change)), y)
            })
            .max()
            .unwrap();
        best[x] = score;
        prev[x] = y;
    }
    let mut x = (1usize << n) - 1;
    let mut mask = 1u64 << x;
    while x != 0 {
        x = prev[x];
        mask |= 1 << x;
    }
    mask
}

fn instances() -> Vec<(&'static str, LogicGraph, DimSize)> {
    let mut list: Vec<(&'static str, LogicGraph, DimSize)> = vec![
        ("not", graph(&[("out", "~a")]), DimSize(1, 3, 2)),
        ("nor_1x4x2", graph(&[("out", "~(a|b)")]), DimSize(1, 4, 2)),
        ("nor_2x5x3", graph(&[("out", "~(a|b)")]), DimSize(2, 5, 3)),
        ("or", graph(&[("out", "a|b")]), DimSize(2, 4, 3)),
        ("and", graph(&[("out", "a&b")]), DimSize(2, 4, 3)),
        ("nand", graph(&[("out", "~(a&b)")]), DimSize(2, 4, 3)),
        ("xor", graph(&[("out", "a^b")]), DimSize(2, 6, 4)),
    ];
    if env("CEGIS_FULL_ADDER", "0") == "1" {
        list.push(("full_adder", full_adder_graph("nor10"), DimSize(2, 13, 9)));
    }
    list
}

#[test]
#[ignore = "measurement; minutes of CPU"]
fn measure_case_cegis_optimize() {
    let seconds: u64 = env("CEGIS_SECONDS", "60").parse().unwrap();
    let workers: Vec<usize> = env("CEGIS_WORKERS", "1,8")
        .split(',')
        .map(|w| w.parse().unwrap())
        .collect();
    let seeds: Vec<u32> = env("CEGIS_SEEDS", "1")
        .split(',')
        .map(|w| w.parse().unwrap())
        .collect();
    let variants = env("CEGIS_VARIANTS", "base,empty,chain,all");
    let only = std::env::var("CEGIS_ONLY").ok();
    let max_blocks = std::env::var("CEGIS_MAX_BLOCKS").ok().map(|b| b.parse::<usize>().unwrap());
    for (name, logic, dim) in instances() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        let (n, tables) = output_tables(placer.netlist());
        let all = (1u64 << (1 << n)) - 1;
        let chain = decrease_chain_cases(n, &tables);
        for &w in &workers {
            for &seed in &seeds {
                for variant in variants.split(',') {
                    let mut config = ExactPlacerConfig::new(dim);
                    config.workers = w;
                    config.seed = seed;
                    config.time_limit = Some(Duration::from_secs(seconds));
                    config.optimize = max_blocks.is_none();
                    config.max_blocks = max_blocks;
                    config.tuning.case_cegis = match variant {
                        "base" => None,
                        "empty" => Some(0),
                        "chain" => Some(chain),
                        "all" => Some(all),
                        other => Some(u64::from_str_radix(other, 2).unwrap()),
                    };
                    let started = Instant::now();
                    let (outcome, stats) = placer.place(&config).unwrap();
                    let elapsed = started.elapsed();
                    let outcome = match outcome {
                        ExactOutcome::Placed(_) => "placed".to_owned(),
                        ExactOutcome::Infeasible => "infeasible".to_owned(),
                        ExactOutcome::Unknown { .. } => "unknown".to_owned(),
                    };
                    println!(
                        "CEGIS {name} {dim:?} workers={w} seed={seed} variant={variant} \
                         start={:0width$b} outcome={outcome} cost={:?} lower={:?} optimal={} \
                         cases={:0width$b} refutations={} refinements={} candidates={} \
                         first_sat={:?} elapsed={:.3}s",
                        config.tuning.case_cegis.unwrap_or(all),
                        stats.cost,
                        stats.lower_bound,
                        stats.optimal,
                        if config.tuning.case_cegis.is_some() { stats.cegis_cases } else { all },
                        stats.cegis_refutations,
                        stats.refinements,
                        stats.full_sat_candidates,
                        stats.first_full_sat.map(|d| d.as_secs_f64()),
                        elapsed.as_secs_f64(),
                        width = 1 << n,
                    );
                }
            }
        }
    }
}

#[test]
fn decrease_chain_seeds() {
    // AND on (a, b): chain 00 → 01 → 11 (or 10), no drop; any change counts.
    assert_eq!(decrease_chain_cases(2, &[0b1000]).count_ones(), 3);
    // NOR drops on the first step.
    let nor = decrease_chain_cases(2, &[0b0001]);
    assert!(nor & 1 == 1 && nor & 0b1000 != 0);
}

/// CEGIS from no cases reaches the same proven optimum as the full model,
/// and the returned layout passed the full-case check and the simulator.
#[test]
fn case_cegis_matches_full_optimum() {
    for (logic, dim) in [
        (graph(&[("out", "~(a|b)")]), DimSize(1, 4, 2)),
        (graph(&[("out", "a|b")]), DimSize(2, 4, 3)),
        (graph(&[("out", "~a")]), DimSize(1, 3, 2)),
    ] {
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        let mut costs = Vec::new();
        for cegis in [None, Some(0), Some(0b0110)] {
            let mut config = ExactPlacerConfig::new(dim);
            config.optimize = true;
            config.time_limit = Some(Duration::from_secs(60));
            if placer.netlist().input_names().len() < 2 && cegis == Some(0b0110) {
                continue; // one-input cell: only two cases
            }
            config.tuning.case_cegis = cegis;
            let (outcome, stats) = placer.place(&config).unwrap();
            assert!(matches!(outcome, ExactOutcome::Placed(_)), "{cegis:?}: {outcome:?}");
            assert!(stats.optimal, "{cegis:?} not proven optimal");
            costs.push(stats.cost);
        }
        assert!(costs.windows(2).all(|w| w[0] == w[1]), "{costs:?}");
    }
}

/// A case set alone can refute a block budget: OR has no 3-block layout in
/// 2x4x3, and the case-free part of the model already proves it.
#[test]
fn case_cegis_infeasible_without_cases() {
    let placer = ExactLocalPlacer::new(&graph(&[("out", "a|b")])).unwrap();
    let mut config = ExactPlacerConfig::new(DimSize(2, 4, 3));
    config.max_blocks = Some(3);
    config.tuning.case_cegis = Some(0);
    let (outcome, stats) = placer.place(&config).unwrap();
    assert!(matches!(outcome, ExactOutcome::Infeasible), "{outcome:?}");
    assert_eq!(stats.cegis_cases, 0);
}
