//! Checkable optimality certificates (`docs/certified_optimum_library.md`).
//!
//! "No layout within `budget` blocks" is an UNSAT answer of CaDiCaL. Here
//! the same CNF is solved once with the proof traced (FRAT, `frat.rs`), the
//! clauses the search adds lazily (acyclicity and gate-cycle cuts) are
//! recorded with it, and the FRAT proof is turned into LRAT for an
//! independent checker (`lake exe lrat-check`, Lean's verified
//! `Std.Tactic.BVDecide.LRAT.check`).
//!
//! What the checker establishes: the written CNF (base encoding with
//! `max_blocks = budget`, then the recorded lazy clauses) is unsatisfiable.
//! What it does not: that every Φ layout within the budget satisfies that
//! CNF (the rsdsl grounding and the lazy cuts are trusted).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::encode::Encoding;
use super::frat::{self, LratStats};
use super::solver::{SatSolver, SolveResult, StopSignal};
use super::{acyclic, gate_cycles, ExactLocalPlacer, ExactPlacerConfig};
use super::cnf::Lit;

/// A written refutation of `max_blocks = budget`.
#[derive(Debug, Clone)]
pub struct BudgetRefutation {
    pub budget: usize,
    /// Solved again with CaDiCaL's variable elimination off (see `refute_budget`).
    pub no_elim: bool,
    /// DIMACS: the base encoding's clauses, then the lazy ones.
    pub cnf: PathBuf,
    /// LRAT proof of `cnf` (ids: input clause i is i + 1).
    pub lrat: PathBuf,
    pub base_clauses: usize,
    pub lazy_clauses: usize,
    pub variables: u32,
    /// FNV-1a of the base encoding's literal stream (what a reader re-encodes).
    pub base_hash: u64,
    pub solve_calls: usize,
    pub solve_time: Duration,
    pub convert_time: Duration,
    pub frat_bytes: u64,
    pub cnf_bytes: u64,
    pub lrat_bytes: u64,
    pub frat_steps: usize,
    pub lrat_steps: usize,
    pub hints: usize,
    pub cited_originals: usize,
}

/// FNV-1a over a literal stream.
pub fn literal_hash(literals: &[Lit]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &lit in literals {
        for byte in lit.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

impl ExactLocalPlacer {
    /// The base CNF that `refute_budget` certifies for `budget`, as a hash
    /// (re-encoded, no solve).
    pub fn budget_cnf_hash(&self, config: &ExactPlacerConfig, budget: usize) -> eyre::Result<u64> {
        let mut config = config.clone();
        config.max_blocks = Some(budget);
        let encoding = Encoding::build(&self.netlist, &config)?;
        Ok(literal_hash(encoding.cnf.literals()))
    }

    /// Solves `config` with `max_blocks = budget` on one traced solver and,
    /// when it is unsatisfiable, writes `<dir>/<stem>.cnf` and `.lrat`.
    /// `None` when a layout within the budget passes the lazy cuts (no
    /// refutation; the simulator is not consulted) or `limit` runs out.
    ///
    /// CaDiCaL announces some clauses it restores after variable elimination
    /// (incremental solving with lazy cuts) as originals with literals
    /// already removed, which have no LRAT derivation; when the conversion
    /// meets one, the instance is solved again with elimination off.
    pub fn refute_budget(
        &self,
        config: &ExactPlacerConfig,
        budget: usize,
        dir: &Path,
        stem: &str,
        limit: Duration,
    ) -> eyre::Result<Option<BudgetRefutation>> {
        match self.refute_budget_with(config, budget, dir, stem, limit, false) {
            Err(error) if error.to_string().contains("is not an input clause") => {
                tracing::info!(%error, "FRAT original without derivation; solving again with elim=0");
                self.refute_budget_with(config, budget, dir, stem, limit, true)
            }
            other => other,
        }
    }

    fn refute_budget_with(
        &self,
        config: &ExactPlacerConfig,
        budget: usize,
        dir: &Path,
        stem: &str,
        limit: Duration,
        no_elim: bool,
    ) -> eyre::Result<Option<BudgetRefutation>> {
        static PROOFS: AtomicUsize = AtomicUsize::new(0);
        std::fs::create_dir_all(dir)?;
        let mut config = config.clone();
        config.max_blocks = Some(budget);
        let encoding = Encoding::build(&self.netlist, &config)?;
        let base_hash = literal_hash(encoding.cnf.literals());
        let base_clauses = encoding.cnf.clause_count();
        let frat_path = std::env::temp_dir().join(format!(
            "exact-cert-{}-{}.frat",
            std::process::id(),
            PROOFS.fetch_add(1, Ordering::Relaxed)
        ));
        let mut solver = SatSolver::new(config.seed);
        if let Ok(options) = std::env::var("EXACT_CERT_OPTIONS") {
            for option in options.split(',').filter(|o| !o.is_empty()) {
                let (name, value) = option.split_once('=').unwrap_or((option, "1"));
                solver.set_option(name, value.parse()?);
            }
        }
        if no_elim {
            solver.set_option("elim", 0);
        }
        solver.trace_frat(&frat_path)?;
        solver.record_clauses();
        solver.add_cnf(&encoding.cnf);
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: Some(Instant::now() + limit),
            restart: None,
        };
        let index = acyclic::LazyIndex::new(&encoding);
        let mut aux = acyclic::AuxVars::new(&encoding);
        let mut lazy = acyclic::LazyStats::default();
        let gate_cycle_check = config.tuning.gate_cycle_check && self.netlist.state.is_empty();
        let started = Instant::now();
        let mut calls = 0;
        let refuted = loop {
            calls += 1;
            match solver.solve(&[], &signal) {
                SolveResult::Unsat => break true,
                SolveResult::Sat => {
                    if acyclic::refine(&encoding, &index, &mut solver, &mut aux, &mut lazy) > 0 {
                        continue;
                    }
                    if gate_cycle_check && gate_cycles::refine(&encoding, &mut solver) > 0 {
                        continue;
                    }
                    break false;
                }
                SolveResult::Interrupted => break false,
            }
        };
        let solve_time = started.elapsed();
        solver.close_proof();
        let recorded = solver.recorded().expect("recording is on").to_vec();
        drop(solver);
        if !refuted {
            let _ = std::fs::remove_file(&frat_path);
            return Ok(None);
        }
        let frat_bytes = std::fs::metadata(&frat_path)?.len();
        let cnf = dir.join(format!("{stem}.cnf"));
        let lrat = dir.join(format!("{stem}.lrat"));
        let converted = Instant::now();
        {
            let mut out = std::io::BufWriter::new(std::fs::File::create(&cnf)?);
            frat::write_dimacs(&recorded, &mut out)?;
            std::io::Write::flush(&mut out)?;
        }
        let stats: LratStats = {
            let mut out = std::io::BufWriter::new(std::fs::File::create(&lrat)?);
            let stats = frat::frat_to_lrat(&frat_path, &recorded, &mut out);
            let _ = std::fs::remove_file(&frat_path);
            let stats = stats?;
            std::io::Write::flush(&mut out)?;
            stats
        };
        let convert_time = converted.elapsed();
        let _ = std::fs::remove_file(&frat_path);
        Ok(Some(BudgetRefutation {
            budget,
            no_elim,
            base_clauses,
            lazy_clauses: stats.cnf_clauses - base_clauses,
            variables: recorded.iter().map(|l| l.unsigned_abs()).max().unwrap_or(0),
            base_hash,
            solve_calls: calls,
            solve_time,
            convert_time,
            frat_bytes,
            cnf_bytes: std::fs::metadata(&cnf)?.len(),
            lrat_bytes: std::fs::metadata(&lrat)?.len(),
            frat_steps: stats.frat_steps,
            lrat_steps: stats.lrat_steps,
            hints: stats.hints,
            cited_originals: stats.cited_originals,
            cnf,
            lrat,
        }))
    }
}

/// Runs the Lean LRAT checker (`formal/`, `lake exe lrat-check`) on a CNF
/// and proof; `Ok(true)` when it accepts. `formal` is the Lean project dir.
pub fn lean_lrat_check(formal: &Path, cnf: &Path, lrat: &Path) -> eyre::Result<(bool, String)> {
    let exe = formal.join(".lake/build/bin/lrat-check");
    let output = std::process::Command::new(&exe)
        .arg(cnf)
        .arg(lrat)
        .output()
        .map_err(|error| eyre::eyre!("cannot run {}: {error}", exe.display()))?;
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    Ok((output.status.success() && text.contains("VERIFIED"), text))
}
