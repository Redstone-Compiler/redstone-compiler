//! Track L0 harness (`docs/xor_split_certificate.md`): LRAT certificates for
//! the split refutation of "XOR2 2x6x4, default Φ, budget 19" (N3 + N4).
//!
//! The refutation has three pieces:
//! - **cover**: the class-network CNF at budget `k` (`class_bound::encode_network`,
//!   unit `¬total[k − n]`) with one blocking clause `∨_{x∈M} ¬N_x` per minimal
//!   cube `M` of `network_cubes(Minimal)` is unsatisfiable
//!   (`fast_opt_l0_cover`, one LRAT);
//! - **partition**: the (y, z) groups of input `a`'s default sites (a finite
//!   fact, Lean `XorSplit.yz_groups_partition` by `decide`);
//! - **leaves**: every cube, and every cube × site group for the cubes N4
//!   refined (`L0_HARD_FILE`), is unsatisfiable at `max_blocks = k` with the
//!   class layer (`fast_opt_l0_leaves`, one LRAT each via `refute_budget`).
//!
//! Every certificate is checked by `lake exe lrat-check` (Lean's verified
//! `LRAT.check`), hashed (`shasum -a 256`) and, unless `L0_KEEP=1`, deleted;
//! the manifest line is what remains. `fast_opt_l0_leaves` resumes: jobs
//! with a `VERIFIED` line in the manifest are skipped.
//!
//! Environment (besides `fast_opt_xor`'s `XOR_CASE`, `XOR_DIM`, `XOR_SEED`):
//! `L0_K` (19), `L0_DIR` (`target/l0`), `L0_HARD_FILE` (N4's
//! `XOR_CUBE_UNKNOWN` lines), `L0_THREADS` (16), `L0_SECONDS` (per-leaf
//! limit, 3600), `L0_ONLY` (job indices), `L0_STRIDE` (every s-th job),
//! `L0_MAX_JOBS`, `L0_KEEP`, `L0_INPUT` (`a`), `L0_HEAVY_FILE` (N3's 44 cubes
//! open after 120 s), `L0_HEAVY_THREADS` (4; file `<dir>/heavy_threads`
//! overrides it live), `L0_PHASE` (`light`/`heavy`), `L0_MIN_FREE_GB` (12),
//! `L0_BATCH_SECONDS` (no new job after it; resume later).
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::class_bound::{ClassProblem, CubeKind, Node, Sink};
use super::cnf::Lit;
use super::fast_opt_n3::parse_cube;
use super::fast_opt_xor::{case, config_from_env, env, parse_dim};
use super::solver::{SatSolver, SolveResult, StopSignal};
use super::*;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn out_dir() -> PathBuf {
    env("L0_DIR").map_or_else(|| root().join("target/l0"), PathBuf::from)
}

fn budget() -> usize {
    env("L0_K").map_or(19, |s| s.parse().unwrap())
}

/// The instance: placer, base config (class layer on) and class problem.
fn instance() -> (String, ExactLocalPlacer, ExactPlacerConfig, ClassProblem) {
    let name = env("XOR_CASE").unwrap_or_else(|| "xor2".into());
    let (logic, default_dim) = case(&name);
    let dim = env("XOR_DIM").map_or(default_dim, |d| parse_dim(&d));
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let mut base = config_from_env(dim);
    base.tuning.class_cnf = true;
    base.optimize = false;
    base.workers = 1;
    let merged = super::class_bound::network_mode(placer.netlist(), &base).expect("outside the argument");
    let problem = ClassProblem::of_netlist(placer.netlist(), merged).unwrap();
    (name, placer, base, problem)
}

fn sha256(path: &Path) -> String {
    let out = std::process::Command::new("shasum").args(["-a", "256"]).arg(path).output().unwrap();
    String::from_utf8_lossy(&out.stdout).split_whitespace().next().unwrap_or("?").to_owned()
}

/// Clauses go to a recording, traced solver.
struct Recorder {
    solver: SatSolver,
    next: Lit,
}

impl Sink for Recorder {
    fn fresh(&mut self) -> Lit {
        self.next += 1;
        self.next
    }

    fn clause(&mut self, c: &[Lit]) {
        self.solver.add_clause(c);
    }
}

fn cube_text(cube: &[(Node, bool)]) -> String {
    format!("{cube:?}")
}

/// Cover certificate: enumerate the minimal cubes (deterministic), write
/// them to `<dir>/cubes<k>.txt`, then refute network ∧ budget ∧ ¬cube_i.
#[test]
#[ignore = "measurement; writes target/l0"]
fn fast_opt_l0_cover() {
    let (name, _placer, _base, problem) = instance();
    let k = budget();
    let dir = out_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let t = Instant::now();
    let cubes = super::class_bound::network_cubes(&problem, k, 100_000, CubeKind::Minimal).expect("enumeration");
    let enumerate_s = t.elapsed().as_secs_f64();
    {
        let mut out = std::io::BufWriter::new(std::fs::File::create(dir.join(format!("cubes{k}.txt"))).unwrap());
        for (i, cube) in cubes.iter().enumerate() {
            writeln!(out, "{i} {}", cube_text(cube)).unwrap();
        }
    }
    let n = problem.inputs.len();
    let frat_path = dir.join(format!("cover{k}.frat"));
    let mut rec = Recorder { solver: SatSolver::new(1), next: 0 };
    rec.solver.trace_frat(&frat_path).unwrap();
    rec.solver.record_clauses();
    let network = super::class_bound::encode_network(&problem, (k - n).max(1), &mut rec);
    let network_clauses = super::frat::clause_count(rec.solver.recorded().unwrap());
    if let Some(&lit) = network.total.get(k - n) {
        rec.solver.add_clause(&[-lit]);
    }
    // The node literal of each cube node (DIMACS variable), for the record.
    let mut map = std::io::BufWriter::new(std::fs::File::create(dir.join(format!("cover{k}.nodes"))).unwrap());
    for (x, l) in &network.node {
        writeln!(map, "{x:?} {l}").unwrap();
    }
    map.flush().unwrap();
    for cube in &cubes {
        let block: Vec<Lit> = cube
            .iter()
            .map(|&(x, present)| {
                assert!(present, "minimal cubes are positive");
                -network.node[&x]
            })
            .collect();
        rec.solver.add_clause(&block);
    }
    let stop = AtomicBool::new(false);
    let signal = StopSignal { stop: &stop, deadline: None, restart: None };
    let t = Instant::now();
    let result = rec.solver.solve(&[], &signal);
    let solve_s = t.elapsed().as_secs_f64();
    assert!(matches!(result, SolveResult::Unsat), "the cubes do not cover: {result:?}");
    rec.solver.close_proof();
    let recorded = rec.solver.recorded().unwrap().to_vec();
    drop(rec);
    let cnf = dir.join(format!("cover{k}.cnf"));
    let lrat = dir.join(format!("cover{k}.lrat"));
    let t = Instant::now();
    {
        let mut out = std::io::BufWriter::new(std::fs::File::create(&cnf).unwrap());
        super::frat::write_dimacs(&recorded, &mut out).unwrap();
        out.flush().unwrap();
    }
    let stats = {
        let mut out = std::io::BufWriter::new(std::fs::File::create(&lrat).unwrap());
        let s = super::frat::frat_to_lrat(&frat_path, &recorded, &mut out).unwrap();
        out.flush().unwrap();
        s
    };
    let convert_s = t.elapsed().as_secs_f64();
    let frat_bytes = std::fs::metadata(&frat_path).unwrap().len();
    let _ = std::fs::remove_file(&frat_path);
    let t = Instant::now();
    let (ok, text) = super::certify::lean_lrat_check(&root().join("formal"), &cnf, &lrat).unwrap();
    let check_s = t.elapsed().as_secs_f64();
    println!(
        "L0_COVER case={name} k={k} cubes={} enumerate_s={enumerate_s:.2} vars={} network_clauses={network_clauses} \
         clauses={} solve_s={solve_s:.3} convert_s={convert_s:.3} frat_bytes={frat_bytes} cnf_bytes={} \
         lrat_bytes={} lrat_steps={} hints={} check_s={check_s:.2} cnf_sha={} lrat_sha={} cubes_sha={} lean=\"{}\"",
        cubes.len(),
        recorded.iter().map(|l| l.unsigned_abs()).max().unwrap_or(0),
        stats.cnf_clauses,
        std::fs::metadata(&cnf).unwrap().len(),
        std::fs::metadata(&lrat).unwrap().len(),
        stats.lrat_steps,
        stats.hints,
        sha256(&cnf),
        sha256(&lrat),
        sha256(&dir.join(format!("cubes{k}.txt"))),
        text.trim(),
    );
    assert!(ok, "Lean rejected the cover certificate");
}

/// A leaf job: cube index and, for refined cubes, the site group index.
#[derive(Debug, Clone)]
struct Job {
    cube: usize,
    group: Option<usize>,
}

fn job_name(job: &Job) -> String {
    match job.group {
        Some(g) => format!("c{}g{}", job.cube, g),
        None => format!("c{}", job.cube),
    }
}

/// The (y, z) groups of the input's default sites, in key order.
fn site_groups(dim: DimSize) -> Vec<((usize, usize), Vec<(Position, Direction)>)> {
    let mut map: BTreeMap<(usize, usize), Vec<(Position, Direction)>> = BTreeMap::new();
    for (p, d) in super::encode::default_input_sites(dim) {
        map.entry((p.1, p.2)).or_default().push((p, d));
    }
    map.into_iter().collect()
}

/// Leaf certificates, resumable (see the module doc).
#[test]
#[ignore = "measurement; take the CPU lock"]
fn fast_opt_l0_leaves() {
    let (name, placer, base, _problem) = instance();
    let k = budget();
    let dir = out_dir();
    let work = dir.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let cubes: Vec<Vec<(Node, bool)>> = std::fs::read_to_string(dir.join(format!("cubes{k}.txt")))
        .expect("run fast_opt_l0_cover first")
        .lines()
        .map(|line| parse_cube(&line[line.find('[').unwrap()..]))
        .collect();
    let as_set = |c: &[(Node, bool)]| c.iter().copied().collect::<BTreeSet<_>>();
    let hard: BTreeSet<usize> = match env("L0_HARD_FILE") {
        Some(path) => std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter_map(|line| line.find('[').map(|at| parse_cube(&line[at..])))
            .map(|h| {
                let h = as_set(&h);
                cubes.iter().position(|c| as_set(c) == h).expect("a refined cube is not in the cover")
            })
            .collect(),
        None => BTreeSet::new(),
    };
    println!("L0_HARD k={k} {:?}", hard);
    // Cubes that N3 could not refute within 120 s (`L0_HEAVY_FILE`); with the
    // refined jobs they run at most `L0_HEAVY_THREADS` at a time, since a
    // traced FRAT proof grows by roughly 12 MB per solve second.
    let heavy: BTreeSet<usize> = match env("L0_HEAVY_FILE") {
        Some(path) => std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter_map(|line| line.find('[').map(|at| parse_cube(&line[at..])))
            .filter_map(|h| {
                let h = as_set(&h);
                cubes.iter().position(|c| as_set(c) == h)
            })
            .collect(),
        None => BTreeSet::new(),
    };
    let input = env("L0_INPUT").unwrap_or_else(|| "a".into());
    let groups = site_groups(base.dim);
    let mut jobs = Vec::new();
    for i in 0..cubes.len() {
        if hard.contains(&i) {
            jobs.extend((0..groups.len()).map(|g| Job { cube: i, group: Some(g) }));
        } else {
            jobs.push(Job { cube: i, group: None });
        }
    }
    let manifest_path = dir.join(format!("leaves{k}.txt"));
    let done: BTreeSet<String> = std::fs::read_to_string(&manifest_path)
        .unwrap_or_default()
        .lines()
        .filter(|l| l.contains(" VERIFIED "))
        .filter_map(|l| l.split_whitespace().nth(1).map(|s| s.trim_start_matches("job=").to_owned()))
        .collect();
    let stride: usize = env("L0_STRIDE").map_or(1, |s| s.parse().unwrap());
    let mut order: Vec<usize> = match env("L0_ONLY") {
        Some(list) => list.split(',').map(|s| s.parse().unwrap()).collect(),
        None => (0..jobs.len()).step_by(stride).collect(),
    };
    order.retain(|&j| !done.contains(&job_name(&jobs[j])));
    // `L0_PHASE=light|heavy`: only the light or only the heavy jobs.
    let is_heavy = |j: usize| jobs[j].group.is_some() || heavy.contains(&jobs[j].cube);
    match env("L0_PHASE").as_deref() {
        Some("light") => order.retain(|&j| !is_heavy(j)),
        Some("heavy") => order.retain(|&j| is_heavy(j)),
        _ => {}
    }
    // Heavy jobs first, so the long ones start early.
    order.sort_by_key(|&j| !is_heavy(j));
    if let Some(max) = env("L0_MAX_JOBS") {
        order.truncate(max.parse().unwrap());
    }
    let threads: usize = env("L0_THREADS").map_or(16, |s| s.parse().unwrap());
    let limit = Duration::from_secs(env("L0_SECONDS").map_or(3600, |s| s.parse().unwrap()));
    let keep = env("L0_KEEP").as_deref() == Some("1");
    // Heavy jobs at once; `<dir>/heavy_threads` overrides it while running.
    let heavy_default: usize = env("L0_HEAVY_THREADS").map_or(4, |s| s.parse().unwrap());
    let heavy_limit = || {
        std::fs::read_to_string(dir.join("heavy_threads"))
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(heavy_default)
    };
    let heavy_running = AtomicUsize::new(0);
    // No new job below this much free disk, or after the batch time.
    let min_free_gb: u64 = env("L0_MIN_FREE_GB").map_or(12, |s| s.parse().unwrap());
    let batch = env("L0_BATCH_SECONDS").map(|s| Duration::from_secs(s.parse().unwrap()));
    let free_gb = || -> u64 {
        let out = std::process::Command::new("df").arg("-k").arg(&work).output().unwrap();
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .nth(1)
            .and_then(|l| l.split_whitespace().nth(3))
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(0, |kb| kb / (1 << 20))
    };
    let taken: Vec<AtomicBool> = order.iter().map(|_| AtomicBool::new(false)).collect();
    println!(
        "L0_PLAN case={name} k={k} cubes={} jobs={} done={} todo={} threads={threads}",
        cubes.len(),
        jobs.len(),
        done.len(),
        order.len()
    );
    let manifest = std::sync::Mutex::new(
        std::fs::OpenOptions::new().create(true).append(true).open(&manifest_path).unwrap(),
    );
    let started = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                // Pick the first untaken job this thread may run.
                if batch.is_some_and(|b| started.elapsed() > b) {
                    break;
                }
                if free_gb() < min_free_gb {
                    println!("L0_WAIT disk free_gb={}", free_gb());
                    std::thread::sleep(Duration::from_secs(30));
                    continue;
                }
                let mut pick = None;
                let mut heavy_blocked = false;
                for (slot, &j) in order.iter().enumerate() {
                    if taken[slot].load(Ordering::Relaxed) {
                        continue;
                    }
                    if is_heavy(j) {
                        let running = heavy_running.load(Ordering::Relaxed);
                        if running >= heavy_limit()
                            || heavy_running
                                .compare_exchange(running, running + 1, Ordering::SeqCst, Ordering::SeqCst)
                                .is_err()
                        {
                            heavy_blocked = true;
                            continue;
                        }
                        if taken[slot].swap(true, Ordering::SeqCst) {
                            heavy_running.fetch_sub(1, Ordering::SeqCst);
                            continue;
                        }
                    } else if taken[slot].swap(true, Ordering::SeqCst) {
                        continue;
                    }
                    pick = Some(j);
                    break;
                }
                let Some(j) = pick else {
                    if heavy_blocked {
                        std::thread::sleep(Duration::from_secs(10));
                        continue;
                    }
                    break;
                };
                let job = &jobs[j];
                let stem = job_name(job);
                let mut config = base.clone();
                config.tuning.class_cnf_cube = Some(
                    cubes[job.cube]
                        .iter()
                        .map(|&(x, p)| {
                            let (a, b, c) = super::class_cnf::node_key(x);
                            (a, b, c, p)
                        })
                        .collect(),
                );
                if let Some(g) = job.group {
                    config.tuning.split_input_sites = Some((input.clone(), groups[g].1.clone()));
                }
                let t = Instant::now();
                let refuted = placer.refute_budget(&config, k, &work, &stem, limit);
                let wall = t.elapsed().as_secs_f64();
                let line = match refuted {
                    Ok(Some(r)) => {
                        let t = Instant::now();
                        let (ok, text) =
                            super::certify::lean_lrat_check(&root().join("formal"), &r.cnf, &r.lrat).unwrap();
                        let check_s = t.elapsed().as_secs_f64();
                        let (cnf_sha, lrat_sha) = (sha256(&r.cnf), sha256(&r.lrat));
                        if !keep {
                            let _ = std::fs::remove_file(&r.cnf);
                            let _ = std::fs::remove_file(&r.lrat);
                        }
                        format!(
                            "L0_LEAF job={stem} {} cube={} group={} solve_s={:.2} convert_s={:.2} check_s={check_s:.2} \
                             wall_s={wall:.2} calls={} no_elim={} vars={} base_clauses={} lazy_clauses={} \
                             frat_bytes={} cnf_bytes={} lrat_bytes={} lrat_steps={} hints={} base_hash={:016x} \
                             cnf_sha={cnf_sha} lrat_sha={lrat_sha} lean=\"{}\"",
                            if ok { "VERIFIED" } else { "FAILED" },
                            job.cube,
                            job.group.map_or("-".into(), |g| format!("{:?}", groups[g].0)),
                            r.solve_time.as_secs_f64(),
                            r.convert_time.as_secs_f64(),
                            r.solve_calls,
                            r.no_elim,
                            r.variables,
                            r.base_clauses,
                            r.lazy_clauses,
                            r.frat_bytes,
                            r.cnf_bytes,
                            r.lrat_bytes,
                            r.lrat_steps,
                            r.hints,
                            r.base_hash,
                            text.trim(),
                        )
                    }
                    Ok(None) => format!("L0_LEAF job={stem} OPEN cube={} wall_s={wall:.2}", job.cube),
                    Err(e) => format!("L0_LEAF job={stem} ERROR cube={} wall_s={wall:.2} {e}", job.cube),
                };
                if is_heavy(j) {
                    heavy_running.fetch_sub(1, Ordering::SeqCst);
                }
                let line = format!("{line} heavy={} free_gb={}", is_heavy(j), free_gb());
                println!("{line}");
                let mut m = manifest.lock().unwrap();
                writeln!(m, "{line}").unwrap();
                m.flush().unwrap();
            });
        }
    });
    let ran = taken.iter().filter(|t| t.load(Ordering::Relaxed)).count();
    println!("L0_DONE k={k} ran={ran} of={} total_s={:.1}", order.len(), started.elapsed().as_secs_f64());
}

/// The (y, z) site groups of XOR2 2x6x4 partition the default sites: 24
/// groups of 10, pairwise disjoint, union = all 240 (the Lean fact
/// `XorSplit.yz_groups_partition` restates this for the transcribed sites).
#[test]
fn l0_site_groups_partition_default_sites() {
    let dim = DimSize(2, 6, 4);
    let sites = super::encode::default_input_sites(dim);
    let groups = site_groups(dim);
    assert_eq!(sites.len(), 240);
    assert_eq!(groups.len(), 24);
    let mut seen = BTreeSet::new();
    for (_, g) in &groups {
        assert_eq!(g.len(), 10);
        for s in g {
            assert!(seen.insert((s.0 .0, s.0 .1, s.0 .2, format!("{:?}", s.1))));
        }
    }
    assert_eq!(seen.len(), sites.len());
}
