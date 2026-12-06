//! Track N4 harness (`docs/fast_optimal_xor_closed.md`): refine the
//! budget cubes that N3's minimal-node-set split left undecided.
//!
//! A cube from `N4_CUBES_FILE` (lines as printed by `XOR_CUBE_UNKNOWN`) is
//! split into
//! - its Full network sub-cubes (`class_bound::network_cubes_under`: every
//!   node literal fixed, the cube's literals included), which together cover
//!   every network of cost at most `k` inside the cube; and, optionally,
//! - groups of switch sites for input `N4_INPUT` (`N4_SITES=z|yz|none`): the
//!   groups partition the input's default candidate sites, so the jobs cover
//!   every placement of the cube.
//!
//! All jobs infeasible refutes the cube at budget `k`. Environment besides
//! `fast_opt_xor`'s: `N4_K`, `N4_THREADS`, `N4_CUBE_SECONDS`,
//! `N4_CUBE_WORKERS`, `N4_ONLY` (job indices).
use std::time::Instant;

use super::class_bound::CubeKind;
use super::fast_opt_n3::parse_cube;
use super::fast_opt_xor::{case, config_from_env, env, parse_dim};
use super::*;

#[test]
#[ignore = "measurement; take the CPU lock"]
fn fast_opt_n4_refine() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let name = env("XOR_CASE").unwrap_or_else(|| "xor2".into());
    let (logic, default_dim) = case(&name);
    let dim = env("XOR_DIM").map_or(default_dim, |d| parse_dim(&d));
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let mut base = config_from_env(dim);
    base.tuning.class_cnf = true;
    let merged = super::class_bound::network_mode(placer.netlist(), &base).expect("outside the argument");
    let problem = super::class_bound::ClassProblem::of_netlist(placer.netlist(), merged).unwrap();
    let k: usize = env("N4_K").map_or(19, |s| s.parse().unwrap());
    let threads: usize = env("N4_THREADS").map_or(16, |s| s.parse().unwrap());
    let cube_seconds: u64 = env("N4_CUBE_SECONDS").map_or(600, |s| s.parse().unwrap());
    let cube_workers: usize = env("N4_CUBE_WORKERS").map_or(1, |s| s.parse().unwrap());
    let input = env("N4_INPUT").unwrap_or_else(|| "a".into());
    assert!(placer.netlist().input_net(&input).is_some(), "no input `{input}`");
    let path = env("N4_CUBES_FILE").expect("N4_CUBES_FILE");
    let parents: Vec<_> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter_map(|line| line.find('[').map(|at| parse_cube(&line[at..])))
        .collect();
    let started = Instant::now();
    // Site groups of the input's switch (None: unrestricted).
    let sites = super::encode::default_input_sites(dim);
    let groups: Vec<Option<Vec<(Position, Direction)>>> = match env("N4_SITES").as_deref() {
        None | Some("none") => vec![None],
        Some(how) => {
            let mut map: std::collections::BTreeMap<(usize, usize), Vec<(Position, Direction)>> =
                Default::default();
            for &(p, d) in &sites {
                let key = match how {
                    "z" => (0, p.2),
                    "yz" => (p.1, p.2),
                    other => panic!("unknown site split {other}"),
                };
                map.entry(key).or_default().push((p, d));
            }
            map.into_values().map(Some).collect()
        }
    };
    let mut jobs = Vec::new();
    for (pi, parent) in parents.iter().enumerate() {
        // `N4_FULL=1`: split into Full network sub-cubes; otherwise the
        // cube itself (site groups only).
        let subs = if env("N4_FULL").as_deref() == Some("1") {
            super::class_bound::network_cubes_under(&problem, k, 1_000_000, CubeKind::Full, parent)
                .expect("too many sub-cubes")
        } else {
            vec![parent.clone()]
        };
        println!("XOR_N4_PARENT k={k} parent={pi} subcubes={}", subs.len());
        for (si, sub) in subs.into_iter().enumerate() {
            for (gi, group) in groups.iter().enumerate() {
                jobs.push((pi, si, gi, sub.clone(), group.clone()));
            }
        }
    }
    let enumerate_s = started.elapsed().as_secs_f64();
    let order: Vec<usize> = match env("N4_ONLY") {
        Some(list) => list.split(',').map(|s| s.parse().unwrap()).collect(),
        None => (0..jobs.len()).collect(),
    };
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
                let j = order[slot];
                let (pi, si, gi, cube, group) = &jobs[j];
                let mut config = base.clone();
                config.optimize = false;
                config.workers = cube_workers;
                config.max_blocks = Some(k);
                config.time_limit = Some(std::time::Duration::from_secs(cube_seconds));
                config.tuning.class_cnf_cube = Some(
                    cube.iter()
                        .map(|&(x, p)| {
                            let (a, b, c) = super::class_cnf::node_key(x);
                            (a, b, c, p)
                        })
                        .collect(),
                );
                if let Some(group) = group {
                    config.tuning.split_input_sites = Some((input.clone(), group.clone()));
                }
                let t = Instant::now();
                let (outcome, _) = placer.place(&config).unwrap();
                let secs = t.elapsed().as_secs_f64();
                let status = match &outcome {
                    ExactOutcome::Placed(p) => {
                        found.store(true, Ordering::Relaxed);
                        println!("XOR_CELLS k={k} {:?}", p.cells);
                        "placed"
                    }
                    ExactOutcome::Infeasible => "infeasible",
                    ExactOutcome::Unknown { .. } => {
                        println!("XOR_N4_UNKNOWN k={k} job={j} parent={pi} sub={si} group={gi} {cube:?}");
                        "unknown"
                    }
                };
                println!("XOR_N4_JOB job={j} parent={pi} sub={si} group={gi} {status} {secs:.2}");
                results.lock().unwrap().push((j, status, secs));
            });
        }
    });
    let results = results.into_inner().unwrap();
    let count = |s: &str| results.iter().filter(|r| r.1 == s).count();
    let slowest = results.iter().map(|r| r.2).fold(0.0, f64::max);
    let sum: f64 = results.iter().map(|r| r.2).sum();
    println!(
        "XOR_N4 case={name} k={k} parents={} jobs={} groups={} enumerate_s={enumerate_s:.2} infeasible={} \
         placed={} unknown={} slowest_s={slowest:.2} cpu_s={sum:.1} total_s={:.2} threads={threads}",
        parents.len(),
        jobs.len(),
        groups.len(),
        count("infeasible"),
        count("placed"),
        count("unknown"),
        started.elapsed().as_secs_f64(),
    );
}

/// A partition of an input's sites splits the symmetry-reduced problem:
/// some group places the optimum budget and every group refutes one less
/// (NOR2 1x4x2 and OR2 2x4x3, default Φ, mirror rule on).
#[test]
fn split_input_sites_partition_keeps_the_optimum() {
    for (expr, dim, optimum) in [("~(a|b)", DimSize(1, 4, 2), 4), ("a|b", DimSize(2, 4, 3), 4)] {
        let logic = crate::graph::logic::LogicGraph::from_assignments([("out".to_owned(), expr.to_owned())])
            .unwrap()
            .prepare_place()
            .unwrap();
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        let mut groups: std::collections::BTreeMap<usize, Vec<(Position, Direction)>> = Default::default();
        for (p, d) in super::encode::default_input_sites(dim) {
            groups.entry(p.2).or_default().push((p, d));
        }
        for budget in [optimum - 1, optimum] {
            let mut placed = 0;
            for group in groups.values() {
                let mut config = ExactPlacerConfig::new(dim);
                assert!(config.box_symmetry.is_some());
                config.max_blocks = Some(budget);
                config.tuning.split_input_sites = Some(("a".into(), group.clone()));
                match placer.place(&config).unwrap().0 {
                    ExactOutcome::Placed(p) => {
                        assert!(p.cells.iter().any(|(q, k)| matches!(k, CellKind::Switch(..)) && group.iter().any(|g| g.0 == *q)));
                        placed += 1;
                    }
                    ExactOutcome::Infeasible => {}
                    ExactOutcome::Unknown { .. } => panic!("unknown"),
                }
            }
            assert_eq!(placed > 0, budget == optimum, "{expr} budget {budget}");
        }
    }
}
