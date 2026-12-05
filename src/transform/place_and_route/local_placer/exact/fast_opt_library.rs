//! Track T5 harness: LRAT certificates for "no layout within opt − 1 blocks"
//! and the certified-optimum library (`docs/certified_optimum_library.md`).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::*;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The A-tier instances of the fast-optimal goal.
fn a_tier() -> Vec<(&'static str, crate::graph::logic::LogicGraph, DimSize)> {
    super::fast_opt_lower_bound::common_instances()
        .into_iter()
        .filter(|(name, _, _)| ["not", "nor2", "nor2_big", "or2", "and2", "nand2"].contains(name))
        .collect()
}

/// Optimum by the placer (workers 8), then a traced refutation of opt − 1,
/// written to `target/fastopt-cert/<name>.{cnf,lrat}`, and the Lean check.
/// `ONLY=name`, `SECONDS`, `WORKERS`, `MERGE=1` (lazy dust merge).
#[test]
#[ignore = "measurement"]
fn fast_opt_library_certify() {
    let only = std::env::var("ONLY").ok();
    let dir = root().join("target").join("fastopt-cert");
    for (name, logic, dim) in a_tier() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        let mut config = ExactPlacerConfig::new(dim);
        if std::env::var("MERGE").as_deref() == Ok("1") {
            config
                .model_params
                .insert("lazy_dust_merge".into(), true.into());
        }
        let mut search = config.clone();
        search.workers = env_usize("WORKERS", 8);
        search.time_limit = Some(Duration::from_secs(env_usize("SECONDS", 120) as u64));
        search.optimize = true;
        let started = Instant::now();
        let (outcome, stats) = placer.place(&search).unwrap();
        let search_time = started.elapsed();
        let ExactOutcome::Placed(best) = outcome else {
            println!("CERT {name} no layout: {outcome:?}");
            continue;
        };
        let cost = stats.cost.unwrap() as usize;
        println!(
            "CERT {name} {dim:?} opt={cost} blocks={} optimal={} search={search_time:.2?}",
            best.block_count, stats.optimal
        );
        let stem = if config.model_params.contains_key("lazy_dust_merge") {
            format!("{name}-merged")
        } else {
            name.to_owned()
        };
        let refutation = placer
            .refute_budget(&config, cost - 1, &dir, &stem, Duration::from_secs(600))
            .unwrap();
        let Some(r) = refutation else {
            println!("CERT {name} budget {} not refuted", cost - 1);
            continue;
        };
        println!(
            "CERT {name} budget={} no_elim={} vars={} base={} lazy={} calls={} solve={:.2?} convert={:.2?} \
             frat={}B cnf={}B lrat={}B frat_steps={} lrat_steps={} hints={} cited={}",
            r.budget, r.no_elim, r.variables, r.base_clauses, r.lazy_clauses, r.solve_calls, r.solve_time,
            r.convert_time, r.frat_bytes, r.cnf_bytes, r.lrat_bytes, r.frat_steps, r.lrat_steps,
            r.hints, r.cited_originals
        );
        let checked = Instant::now();
        match certify::lean_lrat_check(&root().join("formal"), &r.cnf, &r.lrat) {
            Ok((ok, text)) => println!(
                "CERT {name} lean ok={ok} wall={:.2?} {}",
                checked.elapsed(),
                text.trim().replace('\n', " | ")
            ),
            Err(error) => println!("CERT {name} lean not run: {error}"),
        }
    }
}

/// A refutation is written and its LRAT cites only input clauses or
/// earlier steps, ending in the empty clause (the Lean check is separate).
#[test]
fn certify_inverter_budget_two_writes_lrat() {
    let logic = super::fast_opt_lower_bound::common_instances()
        .into_iter()
        .find(|(name, _, _)| *name == "not")
        .unwrap();
    let placer = ExactLocalPlacer::new(&logic.1).unwrap();
    let config = ExactPlacerConfig::new(logic.2);
    let dir = std::env::temp_dir().join(format!("exact-cert-test-{}", std::process::id()));
    let r = placer
        .refute_budget(&config, 2, &dir, "not", Duration::from_secs(60))
        .unwrap()
        .expect("an inverter needs 3 blocks");
    let lrat = std::fs::read_to_string(&r.lrat).unwrap();
    let last = lrat.lines().last().unwrap();
    let words = last.split_whitespace().collect::<Vec<_>>();
    assert_eq!(words[1], "0", "the last step is the empty clause");
    let cnf = std::fs::read_to_string(&r.cnf).unwrap();
    assert!(cnf.starts_with("p cnf "));
    assert_eq!(r.base_hash, placer.budget_cnf_hash(&config, 2).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

fn graph(assignments: &[(&str, &str)]) -> crate::graph::logic::LogicGraph {
    crate::graph::logic::LogicGraph::from_assignments(
        assignments
            .iter()
            .map(|(name, expr)| (name.to_string(), expr.to_string())),
    )
    .unwrap()
    .prepare_place()
    .unwrap()
}

fn key(expr: &str, dim: DimSize) -> library::KeyInfo {
    let placer = ExactLocalPlacer::new(&graph(&[("out", expr)])).unwrap();
    library::canonical_key(&placer, &ExactPlacerConfig::new(dim)).unwrap()
}

/// Renaming or reordering inputs keeps the key; a different function, box
/// or Φ mode changes it; a non-default config has no key.
#[test]
fn library_key_normalises_input_names() {
    let d = DimSize(2, 4, 3);
    assert_eq!(key("~(a|b)", d).key, key("~(y|x)", d).key);
    assert_eq!(key("a&~b", d).key, key("b&~a", d).key);
    assert_eq!(key("a&~b", d).key, key("q&~p", d).key);
    assert_ne!(key("a&b", d).key, key("a|b", d).key);
    assert_ne!(key("a&b", d).key, key("a&b", DimSize(2, 5, 3)).key);
    let placer = ExactLocalPlacer::new(&graph(&[("out", "a&b")])).unwrap();
    let mut merged = ExactPlacerConfig::new(d);
    merged.model_params.insert("lazy_dust_merge".into(), true.into());
    assert_ne!(library::canonical_key(&placer, &merged).unwrap().key, key("a&b", d).key);
    let mut other = ExactPlacerConfig::new(d);
    other.rank_levels += 1;
    assert!(library::canonical_key(&placer, &other).is_none());
}

/// Fixed pins and their box mirror share a key, with opposite `mirror`.
#[test]
fn library_key_normalises_mirrored_pins() {
    use crate::world::position::Position as P;
    let dim = DimSize(3, 4, 2);
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")])).unwrap();
    let mut config = ExactPlacerConfig::new(dim);
    config.input_sites.insert("a".into(), vec![(P(0, 0, 0), Direction::West)]);
    config.input_sites.insert("b".into(), vec![(P(1, 0, 0), Direction::North)]);
    config.output_sites.insert("out".into(), vec![P(2, 3, 1)]);
    let mut mirrored = ExactPlacerConfig::new(dim);
    mirrored.input_sites.insert("a".into(), vec![(P(2, 0, 0), Direction::East)]);
    mirrored.input_sites.insert("b".into(), vec![(P(1, 0, 0), Direction::North)]);
    mirrored.output_sites.insert("out".into(), vec![P(0, 3, 1)]);
    let k = library::canonical_key(&placer, &config).unwrap();
    let m = library::canonical_key(&placer, &mirrored).unwrap();
    assert_eq!(k.key, m.key);
    assert_ne!(k.mirror, m.mirror);
}

/// End to end on the inverter: build an entry, then a renamed inverter hits
/// it and gets a verified, optimal layout without a search.
#[test]
fn library_inverter_round_trip() {
    let dir = std::env::temp_dir().join(format!("exact-library-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dim = DimSize(1, 3, 2);
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~a")])).unwrap();
    let mut config = ExactPlacerConfig::new(dim);
    config.workers = 1;
    let key = library::add_entry(&placer, &config, &dir, Duration::from_secs(60))
        .unwrap()
        .expect("an entry");
    let renamed = ExactLocalPlacer::new(&graph(&[("y", "~x")])).unwrap();
    let mut query = ExactPlacerConfig::new(dim);
    query.optimize = true;
    query.tuning.library = Some(dir.clone());
    let (outcome, stats) = renamed.place(&query).unwrap();
    assert_eq!(stats.library_hit.as_deref(), Some(key.as_str()));
    assert!(stats.optimal);
    assert_eq!(stats.cost, Some(3));
    assert!(matches!(outcome, ExactOutcome::Placed(_)));
    // A different box misses and searches.
    let mut miss = query.clone();
    miss.dim = DimSize(1, 4, 2);
    let (_, stats) = renamed.place(&miss).unwrap();
    assert!(stats.library_hit.is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Instances of the library measurement: A tier, then renamed copies.
fn library_queries() -> Vec<(String, crate::graph::logic::LogicGraph, ExactPlacerConfig)> {
    let mut out = Vec::new();
    for (name, logic, dim) in a_tier() {
        out.push((name.to_owned(), logic, ExactPlacerConfig::new(dim)));
    }
    for (name, expr, dim) in [
        ("nor2_renamed", "~(q|p)", DimSize(2, 5, 3)),
        ("and2_renamed", "y&x", DimSize(2, 4, 3)),
        ("nand2_renamed", "~(s&r)", DimSize(2, 4, 3)),
    ] {
        out.push((name.to_owned(), graph(&[("o", expr)]), ExactPlacerConfig::new(dim)));
    }
    out
}

/// A NOR in 2x5x3 with pins fixed where the free optimum put them, and the
/// same pins mirrored.
fn pinned_nor() -> (ExactPlacerConfig, ExactPlacerConfig) {
    use crate::world::position::Position as P;
    let dim = DimSize(2, 5, 3);
    let placer = ExactLocalPlacer::new(&graph(&[("out", "~(a|b)")])).unwrap();
    let mut config = ExactPlacerConfig::new(dim);
    config.workers = 8;
    config.optimize = true;
    let (ExactOutcome::Placed(best), _) = placer.place(&config).unwrap() else {
        panic!("no NOR");
    };
    let kind_at = |p: [usize; 3]| {
        best.cells
            .iter()
            .find(|(q, _)| q.0 == p[0] && q.1 == p[1] && q.2 == p[2])
            .map(|(_, k)| *k)
    };
    let mut pinned = ExactPlacerConfig::new(dim);
    let mut mirrored = ExactPlacerConfig::new(dim);
    for input in &best.placed.inputs {
        let Some(CellKind::Switch(d)) = kind_at(input.position) else {
            panic!("input not on a switch")
        };
        let p = P(input.position[0], input.position[1], input.position[2]);
        pinned.input_sites.insert(input.name.clone(), vec![(p, d)]);
        let m = library::mirror_cells(dim, &[(p, CellKind::Switch(d))])[0];
        let CellKind::Switch(md) = m.1 else { unreachable!() };
        mirrored.input_sites.insert(input.name.clone(), vec![(m.0, md)]);
    }
    for output in &best.placed.outputs {
        let p = P(output.position[0], output.position[1], output.position[2]);
        pinned.output_sites.insert(output.name.clone(), vec![p]);
        let m = library::mirror_cells(dim, &[(p, CellKind::Solid)])[0];
        mirrored.output_sites.insert(output.name.clone(), vec![m.0]);
    }
    (pinned, mirrored)
}

/// Builds `target/fastopt-library` from the A tier (and the fixed-pin NOR,
/// `PINNED=1`). `SECONDS`, `WORKERS`.
#[test]
#[ignore = "measurement"]
fn fast_opt_library_build() {
    let dir = root().join("target").join("fastopt-library");
    let mut list = library_queries().into_iter().take(6).collect::<Vec<_>>();
    if std::env::var("PINNED").as_deref() == Ok("1") {
        list.push(("nor2_pinned".into(), graph(&[("out", "~(a|b)")]), pinned_nor().0));
    }
    for (name, logic, mut config) in list {
        config.workers = env_usize("WORKERS", 8);
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        let started = Instant::now();
        let key = library::add_entry(
            &placer,
            &config,
            &dir,
            Duration::from_secs(env_usize("SECONDS", 120) as u64),
        )
        .unwrap();
        println!("LIBBUILD {name} {:.2?} key={key:?}", started.elapsed());
    }
}

/// Lookup wall time on every query, without and with the Lean re-checks
/// (`LEAN=1`), against the library from `fast_opt_library_build`.
#[test]
#[ignore = "measurement"]
fn fast_opt_library_lookup() {
    let dir = root().join("target").join("fastopt-library");
    let formal = root().join("formal");
    let mut queries = library_queries();
    if std::env::var("PINNED").as_deref() == Ok("1") {
        let (pinned, mirrored) = pinned_nor();
        let logic = graph(&[("out", "~(a|b)")]);
        queries.push(("nor2_pinned".into(), logic.clone(), pinned));
        queries.push(("nor2_pinned_mirror".into(), logic, mirrored));
    }
    for lean in [false, true] {
        if lean && std::env::var("LEAN").as_deref() != Ok("1") {
            continue;
        }
        for (name, logic, mut config) in queries.clone() {
            let placer = ExactLocalPlacer::new(&logic).unwrap();
            config.optimize = true;
            config.workers = 1;
            config.time_limit = Some(Duration::from_secs(1));
            config.tuning.library = Some(dir.clone());
            config.tuning.library_lean = lean.then(|| formal.clone());
            // Warm the index cache once, then time.
            let _ = placer.place(&config).unwrap();
            let started = Instant::now();
            let (outcome, stats) = placer.place(&config).unwrap();
            let wall = started.elapsed();
            let times = library::last_lookup_times();
            println!(
                "LIBLOOKUP {name} lean={lean} hit={} optimal={} cost={:?} placed={} wall={wall:.2?} \
                 key={:.2?} fetch={:.2?} resolve={:.2?} lrat={:.2?} cert={:.2?} failure={:?}",
                stats.library_hit.is_some(),
                stats.optimal,
                stats.cost,
                matches!(outcome, ExactOutcome::Placed(_)),
                times.key,
                times.fetch,
                times.resolve,
                times.lean_lrat,
                times.lean_cert,
                times.failure
            );
        }
    }
}
