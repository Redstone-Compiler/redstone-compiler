//! Track T2 harness: static block lower bounds against Exact optima
//! (`docs/block_lower_bound.md`).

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

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// The common instance list of the fast-optimal tracks.
pub(super) fn common_instances() -> Vec<(&'static str, LogicGraph, DimSize)> {
    vec![
        ("not", graph(&[("out", "~a")]), DimSize(1, 3, 2)),
        ("nor2", graph(&[("out", "~(a|b)")]), DimSize(1, 4, 2)),
        ("nor2_big", graph(&[("out", "~(a|b)")]), DimSize(2, 5, 3)),
        ("or2", graph(&[("out", "a|b")]), DimSize(2, 4, 3)),
        ("and2", graph(&[("out", "a&b")]), DimSize(2, 4, 3)),
        ("nand2", graph(&[("out", "~(a&b)")]), DimSize(2, 4, 3)),
        ("xor2", graph(&[("out", "a^b")]), DimSize(2, 6, 4)),
        ("nand2_253", graph(&[("out", "~(a&b)")]), DimSize(2, 5, 3)),
        ("nand2_343", graph(&[("out", "~(a&b)")]), DimSize(3, 4, 3)),
        ("nand2_353", graph(&[("out", "~(a&b)")]), DimSize(3, 5, 3)),
        ("and2_353", graph(&[("out", "a&b")]), DimSize(3, 5, 3)),
        ("or2_353", graph(&[("out", "a|b")]), DimSize(3, 5, 3)),
    ]
}

/// Exact `optimize` on the common instances; prints cost, proof and layout.
/// `ONLY=name` restricts the list, `SECONDS`, `WORKERS` as usual.
#[test]
#[ignore = "measurement"]
fn fast_opt_lower_bound_optima() {
    let only = std::env::var("ONLY").ok();
    for (name, logic, dim) in common_instances() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        let mut config = ExactPlacerConfig::new(dim);
        config.workers = env_usize("WORKERS", 8);
        config.time_limit = Some(Duration::from_secs(env_usize("SECONDS", 60) as u64));
        config.optimize = true;
        config.tuning.static_block_bound = std::env::var("STATIC_BOUND").as_deref() == Ok("1");
        if std::env::var("MERGE").as_deref() == Ok("1") {
            config
                .model_params
                .insert("lazy_dust_merge".into(), true.into());
        }
        let started = Instant::now();
        let (outcome, stats) = placer.place(&config).unwrap();
        let elapsed = started.elapsed().as_secs_f64();
        let cells = match &outcome {
            ExactOutcome::Placed(best) => format!("{:?}", best.cells),
            other => format!("{other:?}"),
        };
        println!(
            "BLOCKOPT {name} {dim:?} cost={:?} lower={:?} optimal={} improvements={} \
             elapsed={elapsed:.2}s cells={cells}",
            stats.cost, stats.lower_bound, stats.optimal, stats.improvements
        );
    }
}

/// Probe: an 8-block NAND (two floor torches on the lever blocks, dust
/// between them) fixed cell by cell.
#[test]
#[ignore = "measurement"]
fn fast_opt_lower_bound_nand8_probe() {
    use crate::world::position::Position as P;
    let logic = graph(&[("out", "~(a&b)")]);
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let dim = DimSize(3, 2, 2);
    let mut config = ExactPlacerConfig::new(dim);
    config.workers = 1;
    config.time_limit = Some(Duration::from_secs(30));
    let layout = [
        (P(0, 1, 0), CellKind::Solid),
        (P(0, 1, 1), CellKind::Torch(Direction::Bottom)),
        (P(1, 1, 1), CellKind::Dust),
        (P(1, 1, 0), CellKind::Solid),
        (P(2, 1, 1), CellKind::Torch(Direction::Bottom)),
        (P(2, 1, 0), CellKind::Solid),
        (P(0, 0, 0), CellKind::Switch(Direction::North)),
        (P(2, 0, 0), CellKind::Switch(Direction::North)),
    ];
    for x in 0..3 {
        for y in 0..2 {
            for z in 0..2 {
                config.fixed_cells.insert(P(x, y, z), CellKind::Air);
            }
        }
    }
    for (p, k) in layout {
        config.fixed_cells.insert(p, k);
    }
    config.input_sites.insert("a".into(), vec![(P(0, 0, 0), Direction::North)]);
    config.input_sites.insert("b".into(), vec![(P(2, 0, 0), Direction::North)]);
    let (outcome, _) = placer.place(&config).unwrap();
    println!("NAND8 {outcome:?}");
}

/// Simulator probe of the same 8-block NAND.
#[test]
#[ignore = "measurement"]
fn fast_opt_lower_bound_nand8_sim() {
    use crate::world::position::Position as P;
    use crate::world::simulator::Simulator;
    let dim = DimSize(3, 2, 2);
    let mut kinds = vec![CellKind::Air; 12];
    let layout = [
        (P(0, 1, 0), CellKind::Solid),
        (P(0, 1, 1), CellKind::Torch(Direction::Bottom)),
        (P(1, 1, 1), CellKind::Dust),
        (P(1, 1, 0), CellKind::Solid),
        (P(2, 1, 1), CellKind::Torch(Direction::Bottom)),
        (P(2, 1, 0), CellKind::Solid),
        (P(0, 0, 0), CellKind::Switch(Direction::North)),
        (P(2, 0, 0), CellKind::Switch(Direction::North)),
    ];
    for (p, k) in layout {
        kinds[p.0 + 3 * (p.1 + 2 * p.2)] = k;
    }
    let world = super::verify::build_world(dim, &kinds);
    let tuning = ExactTuning::default();
    for case in 0..4usize {
        let mut sim = Simulator::from_settled_with_limits_and_trace(
            &crate::world::World::from(&world),
            tuning.sim_max_cycles,
            tuning.sim_max_events,
            0,
        )
        .unwrap();
        sim.drive_inputs_with_limits(
            vec![(P(0, 0, 0), case & 1 != 0), (P(2, 0, 0), case & 2 != 0)],
            tuning.sim_max_cycles,
            tuning.sim_max_events,
        )
        .unwrap();
        let w = sim.world();
        println!(
            "NAND8SIM case={case} dust={} t1={} t2={} sd={}",
            w[P(1, 1, 1)].kind.is_powered(),
            w[P(0, 1, 1)].kind.is_powered(),
            w[P(2, 1, 1)].kind.is_powered(),
            w[P(1, 1, 0)].kind.is_powered()
        );
    }
}

/// Static block bound of each common instance and of a few larger functions.
#[test]
#[ignore = "measurement"]
fn fast_opt_lower_bound_values() {
    let mut list: Vec<(&str, LogicGraph)> = common_instances()
        .into_iter()
        .map(|(name, logic, _)| (name, logic))
        .collect();
    for (name, assignments) in [
        ("xnor2", vec![("out", "~(a^b)")]),
        ("and3", vec![("out", "a&b&c")]),
        ("mux", vec![("out", "(a&~s)|(b&s)")]),
        ("maj3", vec![("out", "(a&b)|(a&c)|(b&c)")]),
        ("xor3", vec![("out", "a^b^c")]),
        ("half_adder", vec![("s", "a^b"), ("c", "a&b")]),
    ] {
        list.push((name, graph(&assignments)));
    }
    list.push(("full_adder", super::tests::full_adder_graph("nor9")));
    for (name, logic) in list {
        let netlist = NorNetlist::from_logic_graph(&logic).unwrap();
        let (n, outputs) = super::block_bound::netlist_outputs(&netlist);
        let started = Instant::now();
        let bound = super::block_bound::block_bound(
            n,
            &outputs,
            env_usize("BOUND_GATES", 8),
            env_usize("BOUND_STATES", 2_000_000),
        );
        println!("BLOCKBOUND {name} n={n} {bound:?} ({:?})", started.elapsed());
    }
}

/// A/B of `static_block_bound` on the common instances: wall time to a proven
/// optimum (`optimize`), `workers = 1` and `8`. `ONLY`, `SEEDS` (comma list),
/// `SECONDS`, `WORKER_SET` (comma list), `MERGE=1` for merged-dust mode.
#[test]
#[ignore = "measurement"]
fn fast_opt_lower_bound_bench() {
    let only = std::env::var("ONLY").ok();
    let seeds: Vec<u32> = std::env::var("SEEDS")
        .unwrap_or_else(|_| "1".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let worker_set: Vec<usize> = std::env::var("WORKER_SET")
        .unwrap_or_else(|_| "1,8".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let merge = std::env::var("MERGE").as_deref() == Ok("1");
    for (name, logic, dim) in common_instances() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        for &workers in &worker_set {
            for &seed in &seeds {
                for flag in [false, true] {
                    let mut config = ExactPlacerConfig::new(dim);
                    config.workers = workers;
                    config.seed = seed;
                    config.time_limit = Some(Duration::from_secs(env_usize("SECONDS", 60) as u64));
                    config.optimize = true;
                    config.tuning.static_block_bound = flag;
                    if merge {
                        config
                            .model_params
                            .insert("lazy_dust_merge".into(), true.into());
                    }
                    let started = Instant::now();
                    let (_, stats) = placer.place(&config).unwrap();
                    println!(
                        "{}",
                        serde_json::json!({
                            "instance": name, "dim": [dim.0, dim.1, dim.2], "merge": merge,
                            "workers": workers, "seed": seed, "static_bound": flag,
                            "cost": stats.cost, "lower": stats.lower_bound,
                            "optimal": stats.optimal, "improvements": stats.improvements,
                            "first_full_sat_s": stats.first_full_sat.map(|d| d.as_secs_f64()),
                            "elapsed_s": started.elapsed().as_secs_f64(),
                        })
                    );
                }
            }
        }
    }
}
