//! Track N3 harness and checks (`docs/fast_optimal_class_cnf.md`): the
//! class-level CNF layer (`class_cnf.rs`).
//!
//! Environment for the measurement tests: everything `fast_opt_xor` reads
//! (`XOR_CASE`, `XOR_DIM`, `XOR_WORKERS`, `XOR_SECONDS`, `XOR_SEED`,
//! `XOR_MAX_BLOCKS`, `XOR_MERGE`, ...), plus
//! - `N3_CLASS_CNF=1`: add the layer;
//! - `N3_LEVELS=k`: cap its rank levels;
//! - `N3_EDGES=1`: tie feed edges to the real relations (N5);
//! - `N3_FAST=1`: `apply_fast_optimal()` first (then `XOR_MERGE` is implied);
//! - `N3_FLOOR=1`: also seed the class-network bound (`class_network_bound`).
use std::time::Instant;

use super::class_bound::CubeKind;

use super::fast_opt_xor::{case, config_from_env, env, parse_dim};
use super::*;


fn n3_config(dim: DimSize) -> ExactPlacerConfig {
    let fast = env("N3_FAST").as_deref() == Some("1");
    let mut config = config_from_env(dim);
    if fast {
        let (workers, seed, limit, optimize, max_blocks) =
            (config.workers, config.seed, config.time_limit, config.optimize, config.max_blocks);
        let params = config.model_params.clone();
        config = ExactPlacerConfig::new(dim);
        config.apply_fast_optimal();
        for (k, v) in params {
            config.model_params.insert(k, v);
        }
        (config.workers, config.seed, config.time_limit, config.optimize, config.max_blocks) =
            (workers, seed, limit, optimize, max_blocks);
    }
    config.tuning.class_cnf = env("N3_CLASS_CNF").as_deref() == Some("1");
    config.tuning.class_cnf_edges = env("N3_EDGES").as_deref() == Some("1");
    config.tuning.class_cnf_levels = env("N3_LEVELS").map_or(0, |s| s.parse().unwrap());
    if env("N3_FLOOR").as_deref() == Some("1") {
        config.tuning.class_network_bound = true;
        config.tuning.static_block_bound = true;
    }
    config
}

/// One run (optimize or a fixed budget) with the layer's size.
#[test]
#[ignore = "measurement; take the CPU lock"]
fn fast_opt_n3_run() {
    let name = env("XOR_CASE").unwrap_or_else(|| "xor2".into());
    let (logic, default_dim) = case(&name);
    let dim = env("XOR_DIM").map_or(default_dim, |d| parse_dim(&d));
    let config = n3_config(dim);
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let layer = if config.tuning.class_cnf {
        let encoding = Encoding::build(placer.netlist(), &config).unwrap();
        encoding.class_cnf
    } else {
        None
    };
    let started = Instant::now();
    let (outcome, stats) = placer.place(&config).unwrap();
    let wall = started.elapsed().as_secs_f64();
    let (status, blocks) = match &outcome {
        ExactOutcome::Placed(p) => ("placed", Some(p.block_count)),
        ExactOutcome::Infeasible => ("infeasible", None),
        ExactOutcome::Unknown { .. } => ("unknown", None),
    };
    let trace: Vec<(i64, f64)> =
        stats.improvement_trace.iter().map(|(c, t)| (*c, t.as_secs_f64())).collect();
    let row = serde_json::json!({
        "case": name, "dim": [dim.0, dim.1, dim.2], "workers": config.workers,
        "seed": config.seed, "max_blocks": config.max_blocks, "status": status,
        "blocks": blocks, "cost": stats.cost, "optimal": stats.optimal,
        "lower": stats.lower_bound, "wall_s": wall,
        "encode_s": stats.encode_time.as_secs_f64(),
        "trace": trace, "vars": stats.variables, "clauses": stats.clauses,
        "class_cnf": config.tuning.class_cnf,
        "layer": layer.map(|l| [l.nodes, l.variables, l.clauses, l.levels]),
        "floor": config.tuning.class_network_bound,
        "merge": config.model_params.contains_key("lazy_dust_merge"),
        "fast": env("N3_FAST").as_deref() == Some("1"),
    });
    println!("XOR_RUN {row}");
    if let ExactOutcome::Placed(p) = &outcome {
        println!("XOR_CELLS {:?}", p.cells);
    }
}

/// Parses the `Debug` form of a cube, `[(T(3), true), (S(1, 0), false)]`.
pub(super) fn parse_cube(text: &str) -> Vec<(super::class_bound::Node, bool)> {
    use super::class_bound::Node;
    let mut cube = Vec::new();
    let mut rest = text.trim().trim_start_matches('[').trim_end_matches(']');
    while let Some(open) = rest.find('(') {
        // "(K(a[, b]), bool)"
        let body = &rest[open + 1..];
        let kind = body.chars().next().unwrap();
        let args_end = body.find(')').unwrap();
        let args: Vec<u64> = body[2..args_end].split(',').map(|s| s.trim().parse().unwrap()).collect();
        let after = &body[args_end + 1..];
        let close = after.find(')').unwrap();
        let present = after[..close].trim_start_matches(',').trim() == "true";
        let class = args[0] as usize;
        let node = match kind {
            'T' => Node::T(class),
            'S' => Node::S(class, args[1]),
            'D' => Node::D(class),
            'R' => Node::R(class),
            other => panic!("unknown node {other}"),
        };
        cube.push((node, present));
        rest = &after[close + 1..];
    }
    cube
}

fn graph(assignments: &[(&str, &str)]) -> crate::graph::logic::LogicGraph {
    crate::graph::logic::LogicGraph::from_assignments(
        assignments.iter().map(|(n, e)| (n.to_string(), e.to_string())),
    )
    .unwrap()
    .prepare_place()
    .unwrap()
}

/// Every cell of `cells` fixed, the rest air; switch `i` of `cells` (in
/// order) is the site of input `inputs[i]`.
fn pin_all(config: &mut ExactPlacerConfig, cells: &[(Position, CellKind)], inputs: &[String]) {
    let dim = config.dim;
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                config.fixed_cells.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    let mut next = inputs.iter();
    for &(p, kind) in cells {
        config.fixed_cells.insert(p, kind);
        if let CellKind::Switch(d) = kind {
            config.input_sites.insert(next.next().unwrap().clone(), vec![(p, d)]);
        }
    }
}

/// Feasibility of a pinned layout `[without, with]` the layer, for some
/// assignment of inputs to its switches.
fn pinned_feasible(
    placer: &ExactLocalPlacer,
    base: &ExactPlacerConfig,
    cells: &[(Position, CellKind)],
    blocks: usize,
) -> [bool; 2] {
    let names = placer.netlist().input_names();
    let orders: Vec<Vec<String>> = if names.len() == 2 {
        vec![names.clone(), vec![names[1].clone(), names[0].clone()]]
    } else {
        vec![names.clone()]
    };
    let mut result = [false; 2];
    for (slot, layer) in [false, true].into_iter().enumerate() {
        for order in &orders {
            let mut config = base.clone();
            config.optimize = false;
            config.tuning.class_network_bound = false;
            config.tuning.class_cnf = layer;
            config.max_blocks = Some(blocks);
            pin_all(&mut config, cells, order);
            if let Ok((ExactOutcome::Placed(_), _)) = placer.place(&config) {
                result[slot] = true;
            }
        }
    }
    result
}

/// Solution preservation on known layouts: an optimum found without the
/// layer, pinned cell for cell, stays feasible with the layer and with a
/// budget equal to its block count; `optimize` with the layer returns the
/// same cost. Default and merged Φ, the A tier plus AND/NAND.
#[test]
fn class_cnf_keeps_known_optima() {
    for (name, assignments, dim) in [
        ("not", vec![("out", "~a")], DimSize(1, 3, 2)),
        ("nor2", vec![("out", "~(a|b)")], DimSize(1, 4, 2)),
        ("or2", vec![("out", "a|b")], DimSize(2, 4, 3)),
        ("and2", vec![("out", "a&b")], DimSize(2, 4, 3)),
        ("nand2", vec![("out", "~(a&b)")], DimSize(2, 4, 3)),
    ] {
        let logic = graph(&assignments);
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        for (merged, edges) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut base = ExactPlacerConfig::new(dim);
            base.tuning.class_cnf_edges = edges;
            base.optimize = true;
            base.workers = 1;
            base.time_limit = Some(std::time::Duration::from_secs(60));
            base.tuning.static_block_bound = true;
            base.tuning.class_network_bound = true;
            if merged {
                base.model_params.insert("lazy_dust_merge".into(), true.into());
            }
            let (outcome, stats) = placer.place(&base).unwrap();
            let ExactOutcome::Placed(found) = outcome else { panic!("{name}: no layout") };
            assert!(stats.optimal, "{name} merged={merged}: not proven");
            let mut layered = base.clone();
            layered.tuning.class_cnf = true;
            let encoding = Encoding::build(placer.netlist(), &layered).unwrap();
            assert!(encoding.class_cnf.is_some(), "{name}: layer skipped");
            let (outcome, stats) = placer.place(&layered).unwrap();
            let ExactOutcome::Placed(again) = outcome else { panic!("{name}: layer lost the optimum") };
            assert!(stats.optimal);
            assert_eq!(again.block_count, found.block_count, "{name} merged={merged} edges={edges}");
            let feasible = pinned_feasible(&placer, &base, &found.cells, found.cells.len());
            assert_eq!(feasible, [true, true], "{name} merged={merged} edges={edges}: [without, with] layer");
        }
    }
}

/// The 20-block XOR witness of `docs/fast_optimal_xor.md` 2.3 (default Φ)
/// stays feasible with the layer at budget 20.
#[test]
fn class_cnf_keeps_xor_witness() {
    use Direction::*;
    let cells = [
        ((0, 1, 0), CellKind::Switch(North)),
        ((0, 2, 0), CellKind::Solid),
        ((1, 2, 0), CellKind::Torch(West)),
        ((0, 3, 0), CellKind::Torch(South)),
        ((0, 4, 0), CellKind::Solid),
        ((0, 2, 1), CellKind::Torch(North)),
        ((1, 2, 1), CellKind::Solid),
        ((0, 3, 1), CellKind::Solid),
        ((1, 3, 1), CellKind::Solid),
        ((0, 4, 1), CellKind::Repeater(North)),
        ((1, 4, 1), CellKind::Torch(North)),
        ((0, 5, 1), CellKind::Switch(East)),
        ((1, 5, 1), CellKind::Solid),
        ((0, 2, 2), CellKind::Solid),
        ((1, 2, 2), CellKind::Torch(Bottom)),
        ((0, 3, 2), CellKind::Repeater(North)),
        ((1, 3, 2), CellKind::Repeater(South)),
        ((0, 4, 2), CellKind::Torch(East)),
        ((1, 4, 2), CellKind::Solid),
        ((0, 2, 3), CellKind::Dust),
    ]
    .map(|((x, y, z), k)| (Position(x, y, z), k));
    let logic = graph(&[("out", "a^b")]);
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    for edges in [false, true] {
        let mut base = ExactPlacerConfig::new(DimSize(2, 6, 4));
        base.workers = 1;
        base.time_limit = Some(std::time::Duration::from_secs(120));
        base.tuning.class_cnf_edges = edges;
        assert_eq!(pinned_feasible(&placer, &base, &cells, 20), [true, true], "edges={edges}: [without, with] layer");
    }
}

/// Number of distinct network node sets per budget (`class_bound::node_sets`).
#[test]
#[ignore = "diagnostic"]
fn fast_opt_n3_node_sets() {
    let name = env("XOR_CASE").unwrap_or_else(|| "xor2".into());
    let (logic, _) = case(&name);
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let from: usize = env("N3_FROM").map_or(14, |s| s.parse().unwrap());
    let to: usize = env("N3_TO").map_or(19, |s| s.parse().unwrap());
    for merged in [false, true] {
        let problem = super::class_bound::ClassProblem::of_netlist(placer.netlist(), merged).unwrap();
        for k in from..=to {
            for kind in [CubeKind::Full, CubeKind::Wires, CubeKind::Minimal] {
                let started = Instant::now();
                let cubes = super::class_bound::network_cubes(&problem, k, 100_000, kind);
                println!(
                    "XOR_NODESETS case={name} merged={merged} k={k} kind={kind:?} cubes={:?} {:.2}s",
                    cubes.as_ref().map(|s| s.len()),
                    started.elapsed().as_secs_f64()
                );
            }
        }
    }
}

/// Two-level search / cube-and-conquer: for each budget `k` from `N3_FROM`
/// to `N3_TO`, enumerate the network node sets of cost <= k and solve one
/// cube per node set (`tuning.class_cnf_cube`, `max_blocks = k`, workers 1)
/// on `N3_THREADS` threads. All cubes infeasible refutes budget `k`; the
/// first placed cube stops the ascent. `N3_CUBE_SECONDS` limits each cube.
#[test]
#[ignore = "measurement; take the CPU lock"]
fn fast_opt_n3_cubes() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let name = env("XOR_CASE").unwrap_or_else(|| "xor2".into());
    let (logic, default_dim) = case(&name);
    let dim = env("XOR_DIM").map_or(default_dim, |d| parse_dim(&d));
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let base = n3_config(dim);
    let merged = super::class_bound::network_mode(placer.netlist(), &base).expect("outside the argument");
    let problem = super::class_bound::ClassProblem::of_netlist(placer.netlist(), merged).unwrap();
    let from: usize = env("N3_FROM").map_or(15, |s| s.parse().unwrap());
    let to: usize = env("N3_TO").map_or(20, |s| s.parse().unwrap());
    let threads: usize = env("N3_THREADS").map_or(16, |s| s.parse().unwrap());
    let cube_seconds: u64 = env("N3_CUBE_SECONDS").map_or(60, |s| s.parse().unwrap());
    let kind = match env("N3_CUBE_KIND").as_deref() {
        None | Some("full") => CubeKind::Full,
        Some("wires") => CubeKind::Wires,
        Some("minimal") => CubeKind::Minimal,
        Some(other) => panic!("unknown cube kind {other}"),
    };
    let started = Instant::now();
    for k in from..=to {
        let step = Instant::now();
        // `N3_CUBES_FILE`: cubes as printed by `XOR_CUBE_UNKNOWN` lines
        // (`[(T(3), true), (S(1, 0), true), ...]`), instead of enumerating.
        let listed = env("N3_CUBES_FILE").map(|path| {
            std::fs::read_to_string(path)
                .unwrap()
                .lines()
                .filter_map(|line| line.find('[').map(|at| parse_cube(&line[at..])))
                .collect::<Vec<_>>()
        });
        let Some(sets) = listed.or_else(|| super::class_bound::network_cubes(&problem, k, 100_000, kind))
        else {
            println!("XOR_CUBES k={k} too many node sets");
            break;
        };
        let enumerate_s = step.elapsed().as_secs_f64();
        // `N3_ONLY=i,j`: only these cube indices (deterministic enumeration).
        let order: Vec<usize> = match env("N3_ONLY") {
            Some(list) => list.split(',').map(|s| s.parse().unwrap()).collect(),
            None => (0..sets.len()).collect(),
        };
        let cube_workers: usize = env("N3_CUBE_WORKERS").map_or(1, |s| s.parse().unwrap());
        let next = AtomicUsize::new(0);
        let found = AtomicBool::new(false);
        let results = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let slot = next.fetch_add(1, Ordering::Relaxed);
                    if slot >= order.len() || found.load(Ordering::Relaxed) {
                        break;
                    }
                    let i = order[slot];
                    let mut config = base.clone();
                    config.optimize = false;
                    config.workers = cube_workers;
                    config.max_blocks = Some(k);
                    config.time_limit = Some(std::time::Duration::from_secs(cube_seconds));
                    config.tuning.class_cnf = true;
                    config.tuning.class_cnf_cube =
                        Some(sets[i].iter().map(|&(x, p)| {
                            let (a, b, c) = super::class_cnf::node_key(x);
                            (a, b, c, p)
                        }).collect());
                    let t = Instant::now();
                    let (outcome, _) = placer.place(&config).unwrap();
                    let status = match &outcome {
                        ExactOutcome::Placed(p) => {
                            found.store(true, Ordering::Relaxed);
                            println!("XOR_CELLS k={k} {:?}", p.cells);
                            "placed"
                        }
                        ExactOutcome::Infeasible => "infeasible",
                        ExactOutcome::Unknown { .. } => {
                            println!("XOR_CUBE_UNKNOWN k={k} i={i} {:?}", sets[i]);
                            "unknown"
                        }
                    };
                    results.lock().unwrap().push((i, status, t.elapsed().as_secs_f64()));
                });
            }
        });
        let results = results.into_inner().unwrap();
        let count = |s: &str| results.iter().filter(|r| r.1 == s).count();
        let slowest = results.iter().map(|r| r.2).fold(0.0, f64::max);
        let sum: f64 = results.iter().map(|r| r.2).sum();
        println!(
            "XOR_CUBES case={name} merged={merged} kind={kind:?} k={k} cubes={} enumerate_s={enumerate_s:.2} \
             infeasible={} placed={} unknown={} slowest_s={slowest:.2} cpu_s={sum:.1} \
             step_s={:.2} total_s={:.2} threads={threads}",
            sets.len(),
            count("infeasible"),
            count("placed"),
            count("unknown"),
            step.elapsed().as_secs_f64(),
            started.elapsed().as_secs_f64(),
        );
        if count("placed") > 0 || count("unknown") > 0 {
            break;
        }
    }
}

/// A-tier regression: `apply_fast_optimal()` with and without the layer,
/// workers from `N3_WORKERS` (default 1,8), seeds from `N3_SEEDS` (1,2,3).
#[test]
#[ignore = "measurement; take the CPU lock"]
fn fast_opt_n3_a_tier() {
    let list = |name: &str, default: &str| -> Vec<usize> {
        env(name).unwrap_or_else(|| default.into()).split(',').map(|s| s.parse().unwrap()).collect()
    };
    let workers = list("N3_WORKERS", "1,8");
    let seeds = list("N3_SEEDS", "1,2,3");
    for (name, logic, dim) in super::fast_opt_lower_bound::common_instances() {
        if !["not", "nor2", "nor2_big", "or2", "and2", "nand2"].contains(&name) {
            continue;
        }
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        for &w in &workers {
            for layer in [false, true] {
                for &seed in &seeds {
                    let mut config = ExactPlacerConfig::new(dim);
                    config.apply_fast_optimal();
                    config.optimize = true;
                    config.workers = w;
                    config.seed = seed as _;
                    config.time_limit = Some(std::time::Duration::from_secs(20));
                    config.tuning.class_cnf = layer;
                    let started = Instant::now();
                    let (outcome, stats) = placer.place(&config).unwrap();
                    let blocks = match &outcome {
                        ExactOutcome::Placed(p) => Some(p.cells.len()),
                        _ => None,
                    };
                    println!(
                        "XOR_ATIER {name} w={w} layer={layer} seed={seed} cost={blocks:?} optimal={} wall_s={:.3}",
                        stats.optimal,
                        started.elapsed().as_secs_f64()
                    );
                }
            }
        }
    }
}
