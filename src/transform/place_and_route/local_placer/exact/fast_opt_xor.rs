//! Track N2 harness (`docs/fast_optimal_xor.md`): XOR2, half adder and MUX.
//! Serial measurements; take the shared CPU lock before running them.
//!
//! Environment (all optional):
//! - `XOR_CASE`: `xor2` (default), `half_adder`, `mux`, `xnor2`, `and2`, `nand2`.
//! - `XOR_DIM`: box as `x,y,z` (default per case).
//! - `XOR_WORKERS`, `XOR_SECONDS`, `XOR_SEED`.
//! - `XOR_MAX_BLOCKS`: feasibility at a fixed budget instead of `optimize`.
//! - `XOR_STATIC_BOUND=1`, `XOR_CLASS_BOUND=1`, `XOR_MERGE=1`, `XOR_DOMINANCE=1`,
//!   `XOR_GATE_CYCLE=0`, `XOR_CORE_GUIDED=1`.
//! - `XOR_SIGNALS`: keep only these truth tables (binary, comma separated)
//!   in the vocabulary; a restriction for upper bounds only.
//! - `XOR_PARAMS`: extra model params `name=value,...` (bool or int).
use std::time::{Duration, Instant};

use super::*;
use crate::graph::logic::LogicGraph;

pub(super) fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.is_empty())
}

fn flag(name: &str) -> bool {
    env(name).as_deref() == Some("1")
}

pub(super) fn case(name: &str) -> (LogicGraph, DimSize) {
    let (assignments, dim): (Vec<(&str, &str)>, DimSize) = match name {
        "xor2" => (vec![("out", "a^b")], DimSize(2, 6, 4)),
        "xnor2" => (vec![("out", "~(a^b)")], DimSize(2, 6, 4)),
        "half_adder" => (vec![("s", "a^b"), ("c", "a&b")], DimSize(3, 6, 4)),
        "mux" => (vec![("out", "(a&~s)|(b&s)")], DimSize(3, 6, 4)),
        "and2" => (vec![("out", "a&b")], DimSize(2, 4, 3)),
        "nand2" => (vec![("out", "~(a&b)")], DimSize(2, 4, 3)),
        other => panic!("unknown case {other}"),
    };
    let graph = LogicGraph::from_assignments(
        assignments
            .into_iter()
            .map(|(n, e)| (n.to_owned(), e.to_owned())),
    )
    .unwrap()
    .prepare_place()
    .unwrap();
    (graph, dim)
}

pub(super) fn parse_dim(text: &str) -> DimSize {
    let v: Vec<usize> = text.split(',').map(|s| s.trim().parse().unwrap()).collect();
    DimSize(v[0], v[1], v[2])
}

/// Config from the environment (see the module comment).
pub(super) fn config_from_env(dim: DimSize) -> ExactPlacerConfig {
    let mut config = ExactPlacerConfig::new(dim);
    config.workers = env("XOR_WORKERS").map_or(8, |s| s.parse().unwrap());
    config.seed = env("XOR_SEED").map_or(1, |s| s.parse().unwrap());
    config.time_limit = Some(Duration::from_secs(
        env("XOR_SECONDS").map_or(120, |s| s.parse().unwrap()),
    ));
    config.tuning.static_block_bound = flag("XOR_STATIC_BOUND");
    config.tuning.class_network_bound = flag("XOR_CLASS_BOUND");
    if let Some(list) = env("XOR_SIGNALS") {
        // Restrict the vocabulary to these truth tables (binary), a search
        // restriction for upper bounds only.
        config.signal_functions = Some(
            list.split(',')
                .map(|f| u64::from_str_radix(f, 2).unwrap())
                .collect(),
        );
    }
    if flag("XOR_DOMINANCE") {
        config.tuning.dominance = Dominance::all();
    }
    if env("XOR_GATE_CYCLE").as_deref() == Some("0") {
        config.tuning.gate_cycle_check = false;
    }
    if flag("XOR_MERGE") {
        config.model_params.insert("lazy_dust_merge".into(), true.into());
    }
    if let Some(params) = env("XOR_PARAMS") {
        for item in params.split(',') {
            let (name, value) = item.split_once('=').unwrap();
            let value = match value {
                "true" => rsdsl::IValue::from(true),
                "false" => rsdsl::IValue::from(false),
                n => rsdsl::IValue::from(n.parse::<i64>().unwrap()),
            };
            config.model_params.insert(name.into(), value);
        }
    }
    config.core_guided = flag("XOR_CORE_GUIDED");
    match env("XOR_MAX_BLOCKS") {
        Some(budget) => config.max_blocks = Some(budget.parse().unwrap()),
        None => config.optimize = true,
    }
    config
}

/// One run: `optimize` (or a fixed budget), with the improvement trace.
#[test]
#[ignore = "measurement; take the CPU lock"]
fn fast_opt_xor_run() {
    let name = env("XOR_CASE").unwrap_or_else(|| "xor2".into());
    let (logic, default_dim) = case(&name);
    let dim = env("XOR_DIM").map_or(default_dim, |d| parse_dim(&d));
    let config = config_from_env(dim);
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let started = Instant::now();
    let (outcome, stats) = placer.place(&config).unwrap();
    let wall = started.elapsed().as_secs_f64();
    let (status, cells, blocks) = match &outcome {
        ExactOutcome::Placed(p) => ("placed", format!("{:?}", p.cells), Some(p.block_count)),
        ExactOutcome::Infeasible => ("infeasible", String::new(), None),
        ExactOutcome::Unknown { .. } => ("unknown", String::new(), None),
    };
    let trace: Vec<(i64, f64)> = stats
        .improvement_trace
        .iter()
        .map(|(c, t)| (*c, t.as_secs_f64()))
        .collect();
    let last = trace.last().map_or(0.0, |t| t.1);
    let row = serde_json::json!({
        "case": name, "dim": [dim.0, dim.1, dim.2], "workers": config.workers,
        "seed": config.seed, "max_blocks": config.max_blocks, "status": status,
        "blocks": blocks, "cost": stats.cost, "optimal": stats.optimal,
        "lower": stats.lower_bound, "wall_s": wall,
        "encode_s": stats.encode_time.as_secs_f64(),
        "first_full_sat_s": stats.first_full_sat.map(|d| d.as_secs_f64()),
        "trace": trace, "after_last_improvement_s": stats.solve_time.as_secs_f64() - last,
        "vars": stats.variables, "clauses": stats.clauses,
        "refinements": stats.refinements, "loops": stats.loop_formulas,
        "gate_cycle_cuts": stats.gate_cycle_cuts,
        "static_bound": config.tuning.static_block_bound,
        "class_bound": config.tuning.class_network_bound,
        "signals": env("XOR_SIGNALS"),
        "merge": config.model_params.contains_key("lazy_dust_merge"),
        "dominance": config.tuning.dominance.any(),
    });
    println!("XOR_RUN {row}");
    println!("XOR_CELLS {cells}");
}

/// Vocabulary (signal classes) of each case.
#[test]
#[ignore = "diagnostic"]
fn fast_opt_xor_vocabulary() {
    for name in ["xor2", "xnor2", "half_adder", "mux", "and2", "nand2"] {
        let (logic, _) = case(name);
        let netlist = NorNetlist::from_logic_graph(&logic).unwrap();
        let classes = super::encode::vocabulary(&netlist);
        let listed: Vec<String> = classes
            .iter()
            .map(|c| format!("{}={:b}", c.name, c.function))
            .collect();
        for (i, net) in netlist.nets.iter().enumerate() {
            println!("  {name} net{i} {:?} {:?} {:?}", net.name, net.driver, net.gate_inputs);
        }
        let torches = vocabulary_min_torches(&netlist);
        println!("VOCAB {name} min_torches={torches} {listed:?}");
    }
}

/// Wall time of `class_bound::class_floor` (what `place` pays before encoding).
#[test]
#[ignore = "measurement"]
fn fast_opt_xor_class_floor_time() {
    for name in ["nand2", "and2", "xor2", "xnor2", "half_adder", "mux"] {
        for merge in [false, true] {
            let (logic, dim) = case(name);
            let placer = ExactLocalPlacer::new(&logic).unwrap();
            let mut config = ExactPlacerConfig::new(dim);
            config.tuning.class_network_bound = true;
            if merge {
                config.model_params.insert("lazy_dust_merge".into(), true.into());
            }
            let started = Instant::now();
            let floor = super::class_bound::class_floor(placer.netlist(), &config);
            println!(
                "XOR_CLASS_FLOOR {name} merged={merge} floor={floor:?} {:.3}s",
                started.elapsed().as_secs_f64()
            );
        }
    }
}

/// The vocabulary torch bound (`dsl::min_torches`) of a netlist.
pub(super) fn vocabulary_min_torches(netlist: &NorNetlist) -> usize {
    let classes = super::encode::vocabulary(netlist);
    let inputs: Vec<usize> = (0..classes.len()).filter(|&i| classes[i].input.is_some()).collect();
    let values = netlist.net_values();
    let targets: Vec<usize> = netlist
        .outputs
        .iter()
        .map(|(_, net)| {
            let f = values[*net]
                .iter()
                .enumerate()
                .fold(0u64, |m, (k, &on)| m | (u64::from(on) << k));
            classes.iter().position(|c| c.function == f).unwrap()
        })
        .collect();
    super::dsl::min_torches(&classes, &inputs, &targets, 1_000_000)
}

/// Ascending budgets: `max_blocks = k` for `k = XOR_FROM, XOR_FROM+1, ...`
/// until the first placement (or `XOR_TO`). Each budget is a fresh
/// encoding. Every Infeasible below the first placement is an UNSAT proof
/// that no layout with `k` blocks exists (relative to the box, pins and Φ),
/// so the first placement is optimal. The implied torch bound is added as
/// a model param, as `optimize` would.
#[test]
#[ignore = "measurement; take the CPU lock"]
fn fast_opt_xor_ascend() {
    let name = env("XOR_CASE").unwrap_or_else(|| "xor2".into());
    let (logic, default_dim) = case(&name);
    let dim = env("XOR_DIM").map_or(default_dim, |d| parse_dim(&d));
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let torches = vocabulary_min_torches(placer.netlist());
    let from: usize = env("XOR_FROM").map_or(9, |s| s.parse().unwrap());
    let to: usize = env("XOR_TO").map_or(40, |s| s.parse().unwrap());
    let started = Instant::now();
    for k in from..=to {
        let mut config = config_from_env(dim);
        config.optimize = false;
        config.max_blocks = Some(k);
        if env("XOR_NO_TORCH_BOUND").is_none() {
            config
                .model_params
                .insert("min_torches".into(), (torches as i64).into());
        }
        let step = Instant::now();
        let (outcome, stats) = placer.place(&config).unwrap();
        let status = match &outcome {
            ExactOutcome::Placed(_) => "placed",
            ExactOutcome::Infeasible => "infeasible",
            ExactOutcome::Unknown { .. } => "unknown",
        };
        println!(
            "XOR_ASCEND case={name} dim={dim:?} k={k} status={status} step_s={:.2} total_s={:.2} \
             min_torches={torches} refinements={} loops={} workers={}",
            step.elapsed().as_secs_f64(),
            started.elapsed().as_secs_f64(),
            stats.refinements,
            stats.loop_formulas,
            config.workers
        );
        if let ExactOutcome::Placed(p) = &outcome {
            println!("XOR_CELLS {:?}", p.cells);
            break;
        }
        if status == "unknown" {
            break;
        }
    }
}
