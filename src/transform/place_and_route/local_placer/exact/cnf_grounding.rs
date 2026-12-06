//! Track V-CNF: dumps the grounded Φ CNF of an instance together with what
//! the Lean regrounding check needs (`docs/cnf_grounding_check.md`,
//! `formal/CnfCheck.lean`): the rsdsl instance, the meaning of every named
//! variable, the Tseitin junctions and sequential counters the encoder made,
//! the clauses before the final unit propagation with their rule labels, and
//! the final CNF exactly as the solver (and an LRAT certificate) receives it.
//!
//! Nothing here solves anything. The dump is untrusted: the Lean checker
//! re-derives every clause it accepts.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rsdsl::IValue;

use super::encode::Encoding;
use super::*;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// One token per instance value. Classes become `#i` (their index in the
/// `Class` domain), cells `x,y,z`, members `Name` or `Name:arg:arg`.
fn tok(v: &IValue, classes: &HashMap<String, usize>) -> String {
    match v {
        IValue::None => "none".into(),
        IValue::Bool(b) => b.to_string(),
        IValue::Int(i) => i.to_string(),
        IValue::Sym(s) => match classes.get(s) {
            Some(i) => format!("#{i}"),
            None => s.clone(),
        },
        IValue::Cell(x, y, z) => format!("{x},{y},{z}"),
        IValue::Member(name, payload) => {
            let mut out = name.clone();
            for p in payload {
                out.push(':');
                out.push_str(&tok(p, classes));
            }
            out
        }
        IValue::Tuple(items) => items
            .iter()
            .map(|i| tok(i, classes))
            .collect::<Vec<_>>()
            .join("|"),
    }
}

fn write_dimacs_plain(path: &Path, vars: i32, literals: &[i32]) {
    let clauses = literals.iter().filter(|&&l| l == 0).count();
    let mut out = String::with_capacity(literals.len() * 6);
    writeln!(out, "p cnf {vars} {clauses}").unwrap();
    let mut first = true;
    for &l in literals {
        if l == 0 {
            out.push_str("0\n");
            first = true;
        } else {
            let _ = first;
            write!(out, "{l} ").unwrap();
            first = false;
        }
    }
    std::fs::write(path, out).unwrap();
}

/// Statistics of one dump.
pub(super) struct DumpStats {
    pub(super) vars: i32,
    pub(super) clauses: usize,
    pub(super) pre_clauses: usize,
    pub(super) junctions: usize,
    pub(super) counters: usize,
    pub(super) seconds: f64,
}

/// Writes `<stem>.cnf` (final DIMACS) and `<stem>.vcnf` (everything else).
pub(super) fn dump(
    netlist: &NorNetlist,
    config: &ExactPlacerConfig,
    dir: &Path,
    stem: &str,
) -> eyre::Result<DumpStats> {
    std::fs::create_dir_all(dir)?;
    let started = Instant::now();
    let instance = super::dsl::grounding_instance(netlist, config)?;
    rsdsl::formula::keep_unpropagated(true);
    let encoding = Encoding::build(netlist, config);
    rsdsl::formula::keep_unpropagated(false);
    let encoding = encoding?;
    let program = encoding.program.as_ref().expect("rsdsl program");
    let classes: HashMap<String, usize> = instance
        .domains
        .get("Class")
        .map(|values| {
            values
                .iter()
                .enumerate()
                .filter_map(|(i, v)| match v {
                    IValue::Sym(s) => Some((s.clone(), i)),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    let mut out = String::new();
    writeln!(out, "c vcnf 1 {stem}").unwrap();
    // ---- instance -------------------------------------------------------
    for (name, dims) in instance.grids.iter().collect::<BTreeMap<_, _>>() {
        writeln!(out, "grid {name} {} {} {}", dims[0], dims[1], dims[2]).unwrap();
    }
    for (name, values) in instance.domains.iter().collect::<BTreeMap<_, _>>() {
        let items = values.iter().map(|v| tok(v, &classes)).collect::<Vec<_>>();
        writeln!(out, "domain {name} {} {}", items.len(), items.join(" ")).unwrap();
    }
    for (name, value) in instance.params.iter().collect::<BTreeMap<_, _>>() {
        writeln!(out, "param {name} {}", tok(value, &classes)).unwrap();
    }
    for (name, rows) in instance.facts.iter().collect::<BTreeMap<_, _>>() {
        writeln!(out, "fact {name} {}", rows.len()).unwrap();
        for row in rows {
            let items = row.iter().map(|v| tok(v, &classes)).collect::<Vec<_>>();
            writeln!(out, "row {name} {}", items.join(" ")).unwrap();
        }
    }
    // ---- named variables ------------------------------------------------
    let geometry = encoding.geometry;
    let mut named = vec![false; program.num_vars() as usize + 1];
    let mut atom = |out: &mut String, lit: i32, text: String| {
        // a preferred choice member (`Air`, `Empty`) is the negated "occupied" variable
        if lit.abs() > 1 && !named[lit.unsigned_abs() as usize] {
            named[lit.unsigned_abs() as usize] = true;
            writeln!(out, "atom {lit} {text}").unwrap();
        }
    };
    for cell in 0..geometry.len() {
        let Position(x, y, z) = geometry.position(cell);
        let key = [IValue::cell(x, y, z)];
        for choice in ["Kind", "Sig"] {
            for (member, lit) in program.choice_options(choice, &key).unwrap_or_default() {
                atom(&mut out, lit, format!("{choice} {x},{y},{z} {}", tok(&member, &classes)));
            }
        }
        for (int, letter) in [("Rank", "Rank"), ("Stage", "Stage")] {
            for (i, lit) in program.int_lits(int, &key).unwrap_or_default().into_iter().enumerate() {
                atom(&mut out, lit, format!("{letter} {x},{y},{z} {}", i + 1));
            }
        }
    }
    for (tuple, _) in program.relation("Feeds").unwrap_or_default() {
        if let Some(lit) = program.var_lit("Contrib", &tuple) {
            let items = tuple.iter().map(|v| tok(v, &classes)).collect::<Vec<_>>();
            atom(&mut out, lit, format!("Contrib {}", items.join(" ")));
        }
    }
    let syms = instance.domains.get("Sym").cloned().unwrap_or_default();
    let orders = instance.domains.get("Order").cloned().unwrap_or_default();
    for g in &syms {
        for i in &orders {
            if let Some(lit) = program.var_lit("Same", &[g.clone(), i.clone()]) {
                atom(&mut out, lit, format!("Same {} {}", tok(g, &classes), tok(i, &classes)));
            }
        }
    }
    for var in 2..=program.num_vars() {
        if !named[var as usize] && !program.is_aux(var) {
            let text = program.var_name(var).replace('\n', " ");
            writeln!(out, "atom {var} Other {text}").unwrap();
        }
    }
    // ---- auxiliaries ----------------------------------------------------
    let mut junctions = program.junction_definitions();
    junctions.sort_by_key(|(lit, _, _)| lit.abs());
    for (lit, is_and, children) in &junctions {
        let items = children.iter().map(|c| c.to_string()).collect::<Vec<_>>();
        writeln!(out, "junc {lit} {} {}", if *is_and { "and" } else { "or" }, items.join(" ")).unwrap();
    }
    for (lits, k, first) in program.counters() {
        let items = lits.iter().map(|c| c.to_string()).collect::<Vec<_>>();
        writeln!(out, "ctr {k} {first} {}", items.join(" ")).unwrap();
    }
    // ---- clauses --------------------------------------------------------
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    let mut label_id = |label: &str, labels: &mut BTreeMap<String, usize>| -> usize {
        let next = labels.len();
        *labels.entry(label.to_owned()).or_insert(next)
    };
    let mut body = String::new();
    let mut pre_clauses = 0;
    if let Some((literals, origins, fixed)) = program.unpropagated() {
        for (var, &v) in fixed.iter().enumerate() {
            if v != 0 && var > 0 {
                writeln!(body, "fixed {}", if v > 0 { var as i32 } else { -(var as i32) }).unwrap();
            }
        }
        let mut index = 0;
        let mut clause = Vec::new();
        for &l in literals {
            if l != 0 {
                clause.push(l.to_string());
                continue;
            }
            let id = label_id(program.origin_label(origins[index]), &mut labels);
            writeln!(body, "pre {id} {}", clause.join(" ")).unwrap();
            clause.clear();
            index += 1;
            pre_clauses += 1;
        }
    }
    let final_labels = program.clause_labels();
    for label in &final_labels {
        let id = label_id(label, &mut labels);
        writeln!(body, "post {id}").unwrap();
    }
    for (label, id) in &labels {
        writeln!(out, "label {id} {label}").unwrap();
    }
    out.push_str(&body);
    std::fs::write(dir.join(format!("{stem}.vcnf")), out)?;
    write_dimacs_plain(
        &dir.join(format!("{stem}.cnf")),
        program.num_vars(),
        program.literals(),
    );
    Ok(DumpStats {
        vars: program.num_vars(),
        clauses: program.clause_count(),
        pre_clauses,
        junctions: junctions.len(),
        counters: program.counters().len(),
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The instances of track V-CNF with the budget of their certificate
/// (`opt − 1`, `docs/certified_optimum_library.md`, `fast_optimal_xor_closed.md`).
fn instances() -> Vec<(&'static str, crate::graph::logic::LogicGraph, DimSize, usize)> {
    let budget = |name: &str| match name {
        "not" => 2,
        "nor2" | "nor2_big" | "or2" => 3,
        "and2" | "nand2" => 8,
        "xor2" => 19,
        _ => unreachable!(),
    };
    super::fast_opt_lower_bound::common_instances()
        .into_iter()
        .filter(|(name, _, _)| {
            ["not", "nor2", "nor2_big", "or2", "and2", "nand2", "xor2"].contains(name)
        })
        .map(|(name, logic, dim)| (name, logic, dim, budget(name)))
        .collect()
}

/// Dumps every instance to `target/cnf-grounding/`. `ONLY=name,...`.
#[test]
#[ignore = "dump for lake exe cnf-check"]
fn cnf_grounding_dump() {
    let only = std::env::var("ONLY").ok();
    let dir = root().join("target").join("cnf-grounding");
    for (name, logic, dim, budget) in instances() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let placer = ExactLocalPlacer::new(&logic).unwrap();
        let mut config = ExactPlacerConfig::new(dim);
        config.max_blocks = Some(budget);
        let stats = dump(&placer.netlist, &config, &dir, name).unwrap();
        println!(
            "VCNF {name} {dim:?} budget={budget} vars={} clauses={} pre={} junctions={} counters={} dump={:.3}s",
            stats.vars, stats.clauses, stats.pre_clauses, stats.junctions, stats.counters, stats.seconds
        );
    }
}

/// The dumped final CNF is the certificate's CNF: same hash as
/// `ExactLocalPlacer::budget_cnf_hash` (inverter, budget 2).
#[test]
fn cnf_grounding_dump_matches_certificate_cnf() {
    let (_, logic, dim, budget) = instances().into_iter().next().unwrap();
    let placer = ExactLocalPlacer::new(&logic).unwrap();
    let mut config = ExactPlacerConfig::new(dim);
    config.max_blocks = Some(budget);
    let dir = std::env::temp_dir().join(format!("vcnf-test-{}", std::process::id()));
    dump(&placer.netlist, &config, &dir, "not").unwrap();
    let encoding = Encoding::build(&placer.netlist, &config).unwrap();
    let text = std::fs::read_to_string(dir.join("not.cnf")).unwrap();
    let dumped: Vec<i32> = text
        .lines()
        .skip(1)
        .flat_map(|l| l.split_whitespace().map(|t| t.parse::<i32>().unwrap()).collect::<Vec<_>>())
        .collect();
    assert_eq!(dumped, encoding.cnf.literals());
    let _ = std::fs::remove_dir_all(&dir);
}
