//! Track L2 harness: search-tree certificates in the certified-optimum library
//! (`docs/certified_optimum_library.md` §8).
//!
//! An entry is built without SAT: the witness layout is a stored fixture
//! (below), the proof tree for one block fewer comes from the S2/S3 driver
//! (`fast_opt_s2::search`), and the pair is checked by `lake exe opt-check`
//! (Lean `Search.Lib.treeEntry3_sound`).

use std::path::PathBuf;
use std::time::Instant;

use super::super::spec_search::fast_opt_s2::{self, Config, Leaves, Order};
use super::library::{self, Certificate};
use super::super::spec_search::s3_sem;
use super::*;
use crate::graph::logic::LogicGraph;
use crate::world::position::Position as P;
use Direction::{Bottom, East, North, South};

fn graph(expr: &str) -> LogicGraph {
    LogicGraph::from_assignments([("out".to_string(), expr.to_string())])
        .unwrap()
        .prepare_place()
        .unwrap()
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The committed library of this track (`L2_DIR` overrides).
fn library_dir() -> PathBuf {
    std::env::var_os("L2_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join("tools/fast_opt_l2/library"))
}

const REGENERATE: &str =
    "cargo test --release --lib local_placer::exact::fast_opt_l2::fast_opt_l2_build -- --ignored --nocapture";

/// A witness layout: cells and the levers in sorted input-name order.
struct Witness {
    cells: Vec<(Position, CellKind)>,
    levers: Vec<Position>,
}

/// Inverter 1x3x2 (3 blocks; T5 library build of 2026-12-06).
fn not_132() -> Witness {
    Witness {
        cells: vec![
            (P(0, 0, 1), CellKind::Switch(North)),
            (P(0, 1, 1), CellKind::Solid),
            (P(0, 2, 1), CellKind::Torch(South)),
        ],
        levers: vec![P(0, 0, 1)],
    }
}

/// NOR2 1x4x2 (4 blocks; same build).
fn nor_142() -> Witness {
    Witness {
        cells: vec![
            (P(0, 0, 0), CellKind::Switch(North)),
            (P(0, 1, 0), CellKind::Solid),
            (P(0, 1, 1), CellKind::Switch(Bottom)),
            (P(0, 2, 0), CellKind::Torch(South)),
        ],
        levers: vec![P(0, 0, 0), P(0, 1, 1)],
    }
}

/// NOR2 2x5x3 (4 blocks; same build).
fn nor_253() -> Witness {
    Witness {
        cells: vec![
            (P(0, 3, 2), CellKind::Switch(East)),
            (P(1, 2, 2), CellKind::Torch(North)),
            (P(1, 3, 2), CellKind::Solid),
            (P(1, 4, 2), CellKind::Switch(South)),
        ],
        levers: vec![P(1, 4, 2), P(0, 3, 2)],
    }
}

/// OR2 2x4x3 (4 blocks; same build).
fn or_243() -> Witness {
    Witness {
        cells: vec![
            (P(0, 3, 1), CellKind::Switch(East)),
            (P(1, 2, 1), CellKind::Switch(North)),
            (P(1, 3, 1), CellKind::Solid),
            (P(1, 3, 2), CellKind::Dust),
        ],
        levers: vec![P(1, 2, 1), P(0, 3, 1)],
    }
}

/// OR2 in 3x5x3: `or_243` moved two cells south so that both levers sit on the
/// box boundary (`default_input_sites`). The unshifted layout has its north
/// lever at `(1, 2, 1)`, inside a 3-wide box: a physical optimum but no
/// free-pin Φ solution (Lean `interior_lever_not_phi`, track L2b).
fn or_353() -> Witness {
    Witness {
        cells: vec![
            (P(0, 1, 1), CellKind::Switch(East)),
            (P(1, 0, 1), CellKind::Switch(North)),
            (P(1, 1, 1), CellKind::Solid),
            (P(1, 1, 2), CellKind::Dust),
        ],
        levers: vec![P(1, 0, 1), P(0, 1, 1)],
    }
}

/// AND2 2x4x3 (9 blocks; same build).
fn and_243() -> Witness {
    Witness {
        cells: vec![
            (P(0, 2, 0), CellKind::Switch(East)),
            (P(0, 3, 1), CellKind::Torch(East)),
            (P(1, 0, 1), CellKind::Solid),
            (P(1, 0, 2), CellKind::Switch(Bottom)),
            (P(1, 1, 1), CellKind::Torch(South)),
            (P(1, 2, 0), CellKind::Solid),
            (P(1, 2, 1), CellKind::Repeater(South)),
            (P(1, 3, 0), CellKind::Torch(South)),
            (P(1, 3, 1), CellKind::Solid),
        ],
        levers: vec![P(0, 2, 0), P(1, 0, 2)],
    }
}

/// NAND2 in 8 blocks (`fast_opt_lower_bound_nand8_probe`'s 3x2x2 layout with x
/// and y swapped): two levers on blocks, a floor torch on each block, a dust
/// on a block between the torches ORs them. Needs merged dust in Φ.
fn nand_8() -> Witness {
    Witness {
        cells: vec![
            (P(0, 0, 0), CellKind::Switch(East)),
            (P(0, 2, 0), CellKind::Switch(East)),
            (P(1, 0, 0), CellKind::Solid),
            (P(1, 0, 1), CellKind::Torch(Bottom)),
            (P(1, 1, 0), CellKind::Solid),
            (P(1, 1, 1), CellKind::Dust),
            (P(1, 2, 0), CellKind::Solid),
            (P(1, 2, 1), CellKind::Torch(Bottom)),
        ],
        levers: vec![P(0, 0, 0), P(0, 2, 0)],
    }
}

/// The library's instances: name, expression, box, Φ modes (merged dust?),
/// witness. All functions are symmetric, so the lever order does not matter.
/// NAND2 in default Φ is absent: its Φ optimum 9 is above the physical
/// optimum 8, which no physical certificate can exceed.
fn instances() -> Vec<(&'static str, &'static str, DimSize, Vec<bool>, Witness)> {
    let both = || vec![false, true];
    vec![
        ("not", "~a", DimSize(1, 3, 2), both(), not_132()),
        ("nor2", "~(a|b)", DimSize(1, 4, 2), both(), nor_142()),
        ("nor2_big", "~(a|b)", DimSize(2, 5, 3), both(), nor_253()),
        ("or2", "a|b", DimSize(2, 4, 3), both(), or_243()),
        ("and2", "a&b", DimSize(2, 4, 3), both(), and_243()),
        ("nand2", "~(a&b)", DimSize(2, 4, 3), vec![true], nand_8()),
        ("nand2_253", "~(a&b)", DimSize(2, 5, 3), vec![true], nand_8()),
        ("nand2_343", "~(a&b)", DimSize(3, 4, 3), vec![true], nand_8()),
        ("nand2_353", "~(a&b)", DimSize(3, 5, 3), vec![true], nand_8()),
        ("and2_353", "a&b", DimSize(3, 5, 3), both(), and_243()),
        ("or2_353", "a|b", DimSize(3, 5, 3), both(), or_353()),
    ]
}

fn config(dim: DimSize, merged: bool) -> ExactPlacerConfig {
    let mut config = ExactPlacerConfig::new(dim);
    if merged {
        config.model_params.insert("lazy_dust_merge".into(), true.into());
    }
    config
}

/// The witness as Lean kinds in cell-index order (`s3_sem::World`).
fn kinds(dim: DimSize, cells: &[(Position, CellKind)]) -> Vec<u8> {
    let mut k = vec![0u8; dim.0 * dim.1 * dim.2];
    for &(p, kind) in cells {
        k[(p.0 * dim.1 + p.1) * dim.2 + p.2] = library::lean_kind(kind);
    }
    k
}

/// The S3 driver configuration: every leaf (root `bound`, quota, semantic).
fn tree_config() -> Config {
    Config { leaves: Leaves::Sem, order: Order::Lookahead, lemma_min: 64, task_depth: 0, cap: 5_000_000, mirror: true }
}

/// Builds one entry: tree for cost − 1 by the S2/S3 driver, witness from the
/// fixture. Returns (key, tree nodes, search seconds) or why not.
fn build_entry(
    dir: &std::path::Path,
    expr: &str,
    dim: DimSize,
    merged: bool,
    witness: &Witness,
) -> Result<(String, usize, f64), String> {
    let placer = ExactLocalPlacer::new(&graph(expr)).unwrap();
    let config = config(dim, merged);
    let (_, tables) = library::canonical_tables(&placer, &config).ok_or("no free-pin key")?;
    let n = placer.netlist.input_names().len();
    let inst = fast_opt_s2::Instance { size: (dim.0, dim.1, dim.2), n, outs: tables.clone() };
    let world = kinds(dim, &witness.cells);
    if (s3_sem::World { size: inst.size, kinds: &world }).refuted(n, &tables) {
        return Err("the Rust twin refutes the witness".into());
    }
    let budget = witness.cells.len() - 1;
    let started = Instant::now();
    let cert = fast_opt_s2::search(&inst, budget, tree_config()).map_err(|e| format!("tree: {e:?}"))?;
    let search_s = started.elapsed().as_secs_f64();
    let tmp = std::env::temp_dir().join(format!("l2-tree-{}-{expr}-{merged}.json", std::process::id()));
    fast_opt_s2::write(&inst, budget, &cert, &tmp);
    let tree: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tmp).unwrap()).unwrap();
    let _ = std::fs::remove_file(&tmp);
    let key = library::add_tree_entry(&placer, &config, dir, &witness.cells, &witness.levers, &tree, REGENERATE)
        .map_err(|e| e.to_string())?
        .ok_or("no key")?;
    Ok((key, cert.nodes(), search_s))
}

/// Writes the library (`tools/fast_opt_l2/library`, or `L2_DIR`): every
/// instance and Φ mode of `instances`. No SAT call.
#[test]
#[ignore = "regenerates the committed library"]
fn fast_opt_l2_build() {
    let dir = library_dir();
    for (name, expr, dim, modes, witness) in instances() {
        for merged in modes {
            let started = Instant::now();
            match build_entry(&dir, expr, dim, merged, &witness) {
                Ok((key, nodes, search_s)) => println!(
                    "L2BUILD {name} merged={merged} cost={} nodes={nodes} search={:.3}ms total={:.2?} key={key}",
                    witness.cells.len(),
                    search_s * 1e3,
                    started.elapsed()
                ),
                Err(why) => println!("L2BUILD {name} merged={merged} FAILED {why}"),
            }
        }
    }
}

/// Every entry of the library checked by Lean (`opt-check` / `lrat-check`).
#[test]
#[ignore = "needs formal/.lake/build/bin/opt-check"]
fn fast_opt_l2_verify() {
    let formal = root().join("formal");
    let lib = library::Library::load(&library_dir()).unwrap();
    let mut keys = lib.entries.keys().cloned().collect::<Vec<_>>();
    keys.sort();
    let mut bad = 0;
    for key in keys {
        let entry = &lib.entries[&key];
        let started = Instant::now();
        let (ok, text) = library::verify_entry(&formal, entry).unwrap();
        let kind = match entry.certificate {
            Certificate::Lrat { .. } => "lrat",
            Certificate::SearchTree { .. } => "search-tree",
        };
        bad += usize::from(!ok);
        println!("L2VERIFY ok={ok} kind={kind} cost={} wall={:.2?} key={key} | {text}", entry.cost, started.elapsed());
    }
    assert_eq!(bad, 0);
}

/// Queries of the lookup measurement: every library instance under its own
/// names, and renamed copies.
fn queries() -> Vec<(String, LogicGraph, ExactPlacerConfig)> {
    let mut out = Vec::new();
    for (name, expr, dim, modes, _) in instances() {
        for merged in modes {
            out.push((format!("{name}{}", if merged { "-m" } else { "" }), graph(expr), config(dim, merged)));
        }
    }
    for (name, expr, dim, merged) in [
        ("not-renamed", "~z", DimSize(1, 3, 2), false),
        ("nor2_big-renamed", "~(q|p)", DimSize(2, 5, 3), false),
        ("and2-renamed", "y&x", DimSize(2, 4, 3), false),
        ("nand2-renamed-m", "~(s&r)", DimSize(2, 4, 3), true),
    ] {
        out.push((name.to_owned(), graph(expr), config(dim, merged)));
    }
    out
}

/// Lookup wall time on every query, without and with Lean (`opt-check`),
/// plus the Lean-only path (key, index, `opt-check`; no placer call).
#[test]
#[ignore = "measurement"]
fn fast_opt_l2_lookup() {
    let dir = library_dir();
    let formal = root().join("formal");
    for (name, logic, base) in queries() {
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        for lean in [false, true] {
            let mut config = base.clone();
            config.optimize = true;
            config.workers = 1;
            config.time_limit = Some(std::time::Duration::from_secs(1));
            config.tuning.library = Some(dir.clone());
            config.tuning.library_lean = lean.then(|| formal.clone());
            let _ = placer.place(&config).unwrap();
            let started = Instant::now();
            let (outcome, stats) = placer.place(&config).unwrap();
            let wall = started.elapsed();
            let t = library::last_lookup_times();
            println!(
                "L2LOOKUP {name} lean={lean} hit={} optimal={} cost={:?} placed={} wall={wall:.2?} key={:.2?} \
                 fetch={:.2?} resolve={:.2?} opt_check={:.2?} failure={:?}",
                stats.library_hit.is_some(),
                stats.optimal,
                stats.cost,
                matches!(outcome, ExactOutcome::Placed(_)),
                t.key,
                t.fetch,
                t.resolve,
                t.lean_opt,
                t.failure
            );
        }
        // Lean-only: key, index entry, opt-check with the renaming.
        let started = Instant::now();
        let info = library::canonical_key(&placer, &base).unwrap();
        let lib = library::Library::load(&dir).unwrap();
        let Some(entry) = lib.entries.get(&info.key) else {
            println!("L2LEANONLY {name} miss");
            continue;
        };
        let query = library::query_relabel(&placer, &info);
        let (ok, text) = library::lean_opt_check(&formal, entry, query.as_ref()).unwrap();
        println!("L2LEANONLY {name} ok={ok} wall={:.2?} | {text}", started.elapsed());
    }
}

/// End to end on the inverter: a search-tree entry (no SAT), a renamed
/// inverter hits it, and (when built) Lean accepts the certificate.
#[test]
fn library_tree_entry_round_trip() {
    let dir = std::env::temp_dir().join(format!("exact-library-l2-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dim = DimSize(1, 3, 2);
    let (key, nodes, _) = build_entry(&dir, "~a", dim, false, &not_132()).unwrap();
    assert_eq!(nodes, 1, "the root bound leaf refutes budget 2");
    let renamed = ExactLocalPlacer::new(&graph("~x")).unwrap();
    let mut query = ExactPlacerConfig::new(dim);
    query.optimize = true;
    query.tuning.library = Some(dir.clone());
    let formal = root().join("formal");
    if formal.join(".lake/build/bin/opt-check").exists() {
        query.tuning.library_lean = Some(formal);
    }
    let (outcome, stats) = renamed.place(&query).unwrap();
    assert_eq!(stats.library_hit.as_deref(), Some(key.as_str()), "{:?}", library::last_lookup_times());
    assert!(stats.optimal);
    assert_eq!(stats.cost, Some(3));
    assert!(matches!(outcome, ExactOutcome::Placed(_)));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The committed library loads, its search-tree files hash as indexed, and
/// every key is still the one its instance computes (the model has not
/// changed since the build; otherwise rerun `fast_opt_l2_build`).
#[test]
fn library_l2_committed_is_current() {
    let lib = library::Library::load(&library_dir()).unwrap();
    let mut expected = 0;
    for (_, expr, dim, modes, _) in instances() {
        for merged in modes {
            expected += 1;
            let placer = ExactLocalPlacer::new(&graph(expr)).unwrap();
            let info = library::canonical_key(&placer, &config(dim, merged)).unwrap();
            let entry = lib.entries.get(&info.key).unwrap_or_else(|| panic!("no entry for {expr} {dim:?} merged={merged}: {REGENERATE}"));
            let Certificate::SearchTree { file, hash, .. } = &entry.certificate else { panic!("not a tree entry") };
            assert_eq!(library::file_hash(file).unwrap(), *hash);
        }
    }
    assert_eq!(lib.entries.len(), expected);
}
