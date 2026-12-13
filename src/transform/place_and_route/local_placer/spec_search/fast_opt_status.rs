//! Fast-optimality status bench (`docs/fast_optimal_status.md`): recompute
//! every cheap **SAT-free** lower bound for each fast-optimality instance in one
//! run, so each merge shows at a glance what moved.
//!
//! Per instance it measures
//!
//! * the physical static bound `blockBoundSupp` (`block_bound::block_bound`,
//!   Lean `block_bound_support`; mode independent);
//! * the class-network enumerator `geo_bound` (`geo_bound.rs`, no SAT) in each
//!   Φ mode with the options that the Lean Φ theorems back: default Φ =
//!   support + interference + torch support + `xor_tight`
//!   (`phi_interference_bound_default`, `phi_xor2_survivor_bound`), merged Φ =
//!   support + interference + torch support + `merged_rep_src`
//!   (`phi_interference_bound_merged`);
//! * for instances with a fixed box and at most two inputs, the S3 search
//!   driver (`fast_opt_s2.rs`, semantic leaves) at budget `static − 1` (closed
//!   by the root `bound` leaf) and at budget `static` (the first budget a
//!   search has to refute), with a node cap. Certificates are checked by
//!   `search-check` when `FS_CHECKER` (or `formal/.lake/build/bin/search-check`)
//!   exists.
//!
//! Every result is one `FS_JSON {...}` line; `tools/fast_opt_status/run.py`
//! joins them with the documented optima and writes the status table.
//!
//! Environment: `FS_ONLY` (comma list of instance names), `FS_MODES`
//! (`default,merged`), `FS_MAX_VISITS` (geo visit cap, default 30 M, 0 = none),
//! `FS_UNCAPPED` (`case:mode` list run without the visit cap, default
//! `half_adder:default,mux:merged`, the two cases whose documented value needs
//! more than 30 M visits; empty to cap everything),
//! `FS_THREADS` (parallel geo cases, default 4), `FS_S_CAP` (S3 node cap,
//! default 2 M), `FS_S_THREADS` (rayon threads inside one S3 search, default 4),
//! `FS_SKIP_GEO`, `FS_SKIP_S`.
//!
//! ```bash
//! cargo test --release --no-default-features --lib fast_opt_status_bench -- --ignored --nocapture
//! ```

use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;
use serde_json::json;

use super::block_bound::{block_bound, netlist_outputs};
use super::class_bound::ClassProblem;
use super::fast_opt_s2::{self as s2, Config, Instance, Leaves, Order};
use super::geo_bound::{self, Options};
use super::netlist::NorNetlist;
use crate::graph::logic::LogicGraph;

/// (name, assignments, box used by the documented optimum and the S search).
fn instances() -> Vec<(&'static str, Vec<(&'static str, &'static str)>, Option<(usize, usize, usize)>)> {
    vec![
        ("not", vec![("out", "~a")], Some((1, 3, 2))),
        ("nor2-1x4x2", vec![("out", "~(a|b)")], Some((1, 4, 2))),
        ("nor2-2x5x3", vec![("out", "~(a|b)")], Some((2, 5, 3))),
        ("or2", vec![("out", "a|b")], Some((2, 4, 3))),
        ("and2", vec![("out", "a&b")], Some((2, 4, 3))),
        ("nand2", vec![("out", "~(a&b)")], Some((2, 4, 3))),
        ("xor2", vec![("out", "a^b")], Some((2, 6, 4))),
        ("xnor2", vec![("out", "~(a^b)")], None),
        ("half_adder", vec![("s", "a^b"), ("c", "a&b")], Some((3, 6, 4))),
        ("mux", vec![("out", "(a&~s)|(b&s)")], Some((3, 6, 4))),
        ("and3", vec![("out", "a&b&c")], None),
        ("maj3", vec![("out", "(a&b)|(a&c)|(b&c)")], None),
    ]
}

fn netlist(assignments: &[(&str, &str)]) -> NorNetlist {
    let logic = LogicGraph::from_assignments(assignments.iter().map(|(n, e)| (n.to_string(), e.to_string())))
        .unwrap()
        .prepare_place()
        .unwrap();
    NorNetlist::from_logic_graph(&logic).unwrap()
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn env_list(k: &str) -> Option<Vec<String>> {
    std::env::var(k).ok().map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
}

/// The geo options the Lean Φ theorems back in each mode.
fn lean_backed(merged: bool, max_visits: u64) -> Options {
    Options {
        support: true,
        interference: true,
        torch_support: true,
        xor_tight: !merged,
        xor_tight4: !merged,
        xor_tight5r: !merged,
        xor_slack_b: !merged,
        xor_slack_a: !merged,
        xor_slack_gen: !merged,
        merged_rep_src: merged,
        max_visits,
        ..Options::default()
    }
}

fn geo_case(name: &str, a: &[(&str, &str)], merged: bool, max_visits: u64) -> serde_json::Value {
    let nl = netlist(a);
    let Some(cp) = ClassProblem::of_netlist(&nl, merged) else {
        return json!({"kind": "geo", "case": name, "mode": mode(merged), "error": "no class problem"});
    };
    let p = geo_bound::of_class_problem(&cp);
    let opt = lean_backed(merged, max_visits);
    let t0 = Instant::now();
    let out = geo_bound::geo_bound(&p, opt, 64);
    let secs = t0.elapsed().as_secs_f64();
    json!({
        "kind": "geo", "case": name, "mode": mode(merged),
        "options": format!("{opt:?}"),
        "exact": out.exact, "lower": out.lower,
        "visits": out.stats.visits, "aborted": out.stats.aborted,
        "secs": secs,
    })
}

fn mode(merged: bool) -> &'static str {
    if merged {
        "merged"
    } else {
        "default"
    }
}

fn checker() -> Option<PathBuf> {
    let p = std::env::var_os("FS_CHECKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("formal/.lake/build/bin/search-check"));
    p.exists().then_some(p)
}

fn s_case(name: &str, inst: &Instance, budget: usize, cap: usize) -> serde_json::Value {
    let cfg = Config { leaves: Leaves::Sem, order: Order::Lookahead, lemma_min: 64, task_depth: 6, cap, mirror: true };
    let t0 = Instant::now();
    let r = s2::search(inst, budget, cfg);
    let search_s = t0.elapsed().as_secs_f64();
    let cert = match r {
        Ok(c) => c,
        Err(why) => {
            return json!({"kind": "s3", "case": name, "budget": budget, "cert": false,
                          "fail": format!("{why:?}"), "search_s": search_s, "cap": cap});
        }
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/fast-opt-status");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("s3-{name}-b{budget}.json"));
    let t1 = Instant::now();
    s2::write(inst, budget, &cert, &path);
    let write_s = t1.elapsed().as_secs_f64();
    let (verified, check_s, line) = match checker() {
        Some(bin) => {
            let t2 = Instant::now();
            match std::process::Command::new(bin).arg(&path).output() {
                Ok(o) => {
                    let line = String::from_utf8_lossy(&o.stdout).trim().to_string();
                    (Some(line.starts_with("VERIFIED")), Some(t2.elapsed().as_secs_f64()), Some(line))
                }
                Err(_) => (None, None, None),
            }
        }
        None => (None, None, None),
    };
    json!({
        "kind": "s3", "case": name, "budget": budget, "cert": true,
        "nodes": cert.nodes(), "lemmas": cert.lemmas(), "stats": format!("{:?}", cert.stats),
        "search_s": search_s, "write_s": write_s,
        "verified": verified, "check_s": check_s, "checker": line,
    })
}

/// One status run (`docs/fast_optimal_status.md`). Prints `FS_JSON` lines.
#[test]
#[ignore]
fn fast_opt_status_bench() {
    let only = env_list("FS_ONLY");
    let modes: Vec<bool> = env_list("FS_MODES")
        .unwrap_or_else(|| vec!["default".into(), "merged".into()])
        .iter()
        .map(|m| m == "merged")
        .collect();
    let max_visits = env_usize("FS_MAX_VISITS", 30_000_000) as u64;
    let uncapped = env_list("FS_UNCAPPED")
        .unwrap_or_else(|| vec!["half_adder:default".into(), "mux:merged".into()]);
    let cases: Vec<_> = instances()
        .into_iter()
        .filter(|(n, _, _)| only.as_ref().map_or(true, |o| o.iter().any(|x| x == n)))
        .collect();

    // Static physical bound (mode independent, microseconds).
    for (name, a, size) in &cases {
        let nl = netlist(a);
        let (n, outs) = netlist_outputs(&nl);
        let t0 = Instant::now();
        let b = block_bound(n, &outs, 8, 200_000);
        let secs = t0.elapsed().as_secs_f64();
        let outs_hex: Vec<String> = outs.iter().map(|o| format!("{o:#x}")).collect();
        println!(
            "FS_JSON {}",
            json!({"kind": "static", "case": name, "inputs": n, "outputs": outs_hex,
                   "box": size.map(|s| format!("{}x{}x{}", s.0, s.1, s.2)),
                   "value": b.value, "gates": b.gates, "wire": b.wire, "support": b.support,
                   "complete": b.complete, "secs": secs})
        );
    }

    if std::env::var_os("FS_SKIP_GEO").is_none() {
        let jobs: Vec<(&str, &Vec<(&str, &str)>, bool)> =
            cases.iter().flat_map(|(n, a, _)| modes.iter().map(move |&m| (*n, a, m))).collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(env_usize("FS_THREADS", 4)).build().unwrap();
        pool.install(|| {
            jobs.par_iter().for_each(|(name, a, merged)| {
                let key = format!("{name}:{}", mode(*merged));
                let cap = if uncapped.contains(&key) { 0 } else { max_visits };
                println!("FS_JSON {}", geo_case(name, a, *merged, cap));
            });
        });
    }

    if std::env::var_os("FS_SKIP_S").is_none() {
        let cap = env_usize("FS_S_CAP", 2_000_000);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(env_usize("FS_S_THREADS", 4)).build().unwrap();
        pool.install(|| {
            for (name, a, size) in &cases {
                let Some(size) = *size else { continue };
                let nl = netlist(a);
                let (n, outs) = netlist_outputs(&nl);
                if n > 2 {
                    println!("FS_JSON {}", json!({"kind": "s3", "case": name, "skipped": "S driver covers at most 2 inputs"}));
                    continue;
                }
                let stat = block_bound(n, &outs, 8, 200_000).value;
                let inst = Instance { size, n, outs: outs.clone() };
                for budget in [stat - 1, stat] {
                    println!("FS_JSON {}", s_case(name, &inst, budget, cap));
                }
            }
        });
    }
}
