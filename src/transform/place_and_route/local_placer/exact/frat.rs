//! Reads a CaDiCaL FRAT proof (`SatSolver::trace_frat`) back: which original
//! clauses a refutation rests on.
//!
//! Lines are `o <id> <lits> 0` for an original clause (also those added
//! between solves), `a <id> <lits> 0 l <ids> 0` for a derived clause and the
//! clauses it was derived from, and `d`/`f` for deletions and the clauses
//! left at the end.

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

use eyre::{bail, eyre};

use super::cnf::Lit;

/// The original clauses the proof's empty clause is derived from, following
/// each derived clause back to the clauses it cites.
pub(super) fn refutation_originals(path: &Path) -> eyre::Result<Vec<Vec<Lit>>> {
    let file = std::fs::File::open(path)
        .map_err(|error| eyre!("cannot read the proof {}: {error}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    // Ranges into one flat buffer each, to keep large proofs compact.
    let mut original_lits = Vec::new();
    let mut originals: HashMap<u64, (usize, usize)> = HashMap::new();
    let mut hints = Vec::new();
    let mut derived: HashMap<u64, (usize, usize)> = HashMap::new();
    let mut empty = None;
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let mut words = line.split_ascii_whitespace();
        let (Some(tag), Some(id)) = (words.next(), words.next()) else {
            continue;
        };
        let id: u64 = id.parse()?;
        match tag {
            "o" => {
                let start = original_lits.len();
                for word in words.by_ref() {
                    let lit: Lit = word.parse()?;
                    if lit == 0 {
                        break;
                    }
                    original_lits.push(lit);
                }
                originals.insert(id, (start, original_lits.len()));
            }
            "a" => {
                let mut size = 0;
                for word in words.by_ref() {
                    if word == "0" {
                        break;
                    }
                    size += 1;
                }
                if words.next() != Some("l") {
                    bail!("derived clause {id} has no antecedents; trace with frat=1");
                }
                let start = hints.len();
                for word in words.by_ref() {
                    let hint: i64 = word.parse()?;
                    if hint == 0 {
                        break;
                    }
                    hints.push(hint.unsigned_abs());
                }
                derived.insert(id, (start, hints.len()));
                if size == 0 {
                    empty = Some(id);
                }
            }
            _ => {}
        }
    }
    let empty = empty
        .or_else(|| {
            originals
                .iter()
                .find(|(_, &(start, end))| start == end)
                .map(|(&id, _)| id)
        })
        .ok_or_else(|| eyre!("the proof derives no empty clause"))?;
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![empty];
    let mut used = Vec::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some(&(start, end)) = derived.get(&id) {
            stack.extend(&hints[start..end]);
        } else if let Some(&(start, end)) = originals.get(&id) {
            used.push(original_lits[start..end].to_vec());
        } else {
            bail!("the proof cites clause {id}, which it never introduced");
        }
    }
    Ok(used)
}

/// Size of an LRAT proof written by `frat_to_lrat`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct LratStats {
    /// Clauses of the input CNF.
    pub(super) cnf_clauses: usize,
    /// Derived clauses in the FRAT proof.
    pub(super) frat_steps: usize,
    /// Derived clauses kept (those the empty clause depends on).
    pub(super) lrat_steps: usize,
    /// Antecedent ids over the kept steps.
    pub(super) hints: usize,
    /// Input clauses the kept steps cite.
    pub(super) cited_originals: usize,
}

/// Turns a CaDiCaL FRAT proof into an LRAT proof of the CNF `clauses`
/// (0-terminated stream, the solver's input in order; the `o` lines are
/// matched to it by literal set, so the CNF is ours, not the proof's).
///
/// Ids follow the checker's convention (`Std.Tactic.BVDecide.LRAT.check`):
/// input clause `i` (0-based) is id `i + 1`, the `k`-th kept derived clause is
/// `n + k`. Only the derived clauses the empty clause depends on are kept,
/// in proof order; no deletions are written. The checker checks every step,
/// so a wrong conversion can only make it fail, not accept a satisfiable CNF.
pub(super) fn frat_to_lrat(
    frat: &Path,
    clauses: &[Lit],
    out: &mut impl std::io::Write,
) -> eyre::Result<LratStats> {
    // Input clauses by sorted literal set; duplicates are used in order.
    let mut by_set: HashMap<Vec<Lit>, Vec<usize>> = HashMap::new();
    let total = clause_count(clauses);
    let mut n = 0usize;
    for clause in clauses.split(|&l| l == 0) {
        if n == total {
            break;
        }
        let mut key = clause.to_vec();
        key.sort_unstable();
        key.dedup();
        by_set.entry(key).or_default().push(n);
        n += 1;
    }
    for list in by_set.values_mut() {
        list.reverse();
    }
    let mut first: HashMap<Vec<Lit>, usize> = HashMap::new();
    let file = std::fs::File::open(frat)
        .map_err(|error| eyre!("cannot read the proof {}: {error}", frat.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    // FRAT id -> input index.
    let mut original: HashMap<u64, usize> = HashMap::new();
    // Derived steps in proof order: (frat id, literal range, hint range).
    let mut steps: Vec<(u64, (usize, usize), (usize, usize))> = Vec::new();
    let mut step_of: HashMap<u64, usize> = HashMap::new();
    let mut lits: Vec<Lit> = Vec::new();
    let mut hints: Vec<u64> = Vec::new();
    let mut empty: Option<Result<usize, usize>> = None;
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let mut words = line.split_ascii_whitespace();
        let (Some(tag), Some(id)) = (words.next(), words.next()) else {
            continue;
        };
        match tag {
            "o" => {
                let id: u64 = id.parse()?;
                let mut key = Vec::new();
                for word in words.by_ref() {
                    let lit: Lit = word.parse()?;
                    if lit == 0 {
                        break;
                    }
                    key.push(lit);
                }
                key.sort_unstable();
                key.dedup();
                // CaDiCaL re-announces a clause as original when it restores
                // it (incremental solving after variable elimination); the
                // copy is the same input clause, which is never deleted here.
                let index = match by_set.get_mut(&key).and_then(|list| list.pop()) {
                    Some(index) => {
                        first.entry(key.clone()).or_insert(index);
                        index
                    }
                    None => *first.get(&key).ok_or_else(|| {
                        let supersets = clauses
                            .split(|&l| l == 0)
                            .filter(|c| key.iter().all(|l| c.contains(l)))
                            .take(4)
                            .map(|c| format!("{c:?}"))
                            .collect::<Vec<_>>();
                        eyre!("FRAT original {id} {key:?} is not an input clause (supersets {supersets:?})")
                    })?,
                };
                if key.is_empty() && empty.is_none() {
                    empty = Some(Err(index));
                }
                original.insert(id, index);
            }
            "a" => {
                let id: u64 = id.parse()?;
                let start = lits.len();
                for word in words.by_ref() {
                    if word == "0" {
                        break;
                    }
                    lits.push(word.parse()?);
                }
                let lit_range = (start, lits.len());
                if words.next() != Some("l") {
                    bail!("derived clause {id} has no antecedents; trace with frat=1");
                }
                let start = hints.len();
                for word in words.by_ref() {
                    let hint: i64 = word.parse()?;
                    if hint == 0 {
                        break;
                    }
                    if hint < 0 {
                        bail!("derived clause {id} is a RAT step; only RUP is converted");
                    }
                    hints.push(hint as u64);
                }
                step_of.insert(id, steps.len());
                if lit_range.0 == lit_range.1 && empty.is_none() {
                    empty = Some(Ok(steps.len()));
                }
                steps.push((id, lit_range, (start, hints.len())));
            }
            _ => {}
        }
    }
    let mut stats = LratStats {
        cnf_clauses: n,
        frat_steps: steps.len(),
        ..Default::default()
    };
    let last = match empty.ok_or_else(|| eyre!("the proof derives no empty clause"))? {
        Ok(step) => step,
        Err(index) => {
            // The input itself has the empty clause: cite it.
            writeln!(out, "{} 0 {} 0", n + 1, index + 1)?;
            stats.lrat_steps = 1;
            stats.hints = 1;
            stats.cited_originals = 1;
            return Ok(stats);
        }
    };
    // Steps the empty clause depends on.
    let mut keep = vec![false; last + 1];
    let mut cited = std::collections::HashSet::new();
    let mut stack = vec![last];
    keep[last] = true;
    while let Some(step) = stack.pop() {
        let (_, _, (start, end)) = steps[step];
        for hint in &hints[start..end] {
            if let Some(&s) = step_of.get(hint) {
                if s >= step {
                    bail!("step {} cites a later step", steps[step].0);
                }
                if !keep[s] {
                    keep[s] = true;
                    stack.push(s);
                }
            } else if let Some(&index) = original.get(hint) {
                cited.insert(index);
            } else {
                bail!("the proof cites clause {hint}, which it never introduced");
            }
        }
    }
    let mut new_id: HashMap<u64, usize> = HashMap::new();
    let mut next = n + 1;
    let mut text = String::new();
    for (step, &(id, (ls, le), (hs, he))) in steps.iter().enumerate().take(last + 1) {
        if !keep[step] {
            continue;
        }
        text.clear();
        use std::fmt::Write as _;
        write!(text, "{next}")?;
        for lit in &lits[ls..le] {
            write!(text, " {lit}")?;
        }
        text.push_str(" 0");
        for hint in &hints[hs..he] {
            let mapped = match new_id.get(hint) {
                Some(&k) => k,
                None => original[hint] + 1,
            };
            write!(text, " {mapped}")?;
        }
        text.push_str(" 0\n");
        out.write_all(text.as_bytes())?;
        new_id.insert(id, next);
        next += 1;
        stats.lrat_steps += 1;
        stats.hints += he - hs;
    }
    stats.cited_originals = cited.len();
    Ok(stats)
}

/// Clauses in a 0-terminated literal stream.
pub(super) fn clause_count(clauses: &[Lit]) -> usize {
    clauses.iter().filter(|&&l| l == 0).count()
}

/// Writes a 0-terminated literal stream as DIMACS.
pub(super) fn write_dimacs(clauses: &[Lit], out: &mut impl std::io::Write) -> eyre::Result<()> {
    let vars = clauses.iter().map(|l| l.unsigned_abs()).max().unwrap_or(0);
    writeln!(out, "p cnf {vars} {}", clause_count(clauses))?;
    let mut text = String::new();
    for &lit in clauses {
        use std::fmt::Write as _;
        if lit == 0 {
            text.push_str("0\n");
        } else {
            write!(text, "{lit} ")?;
        }
        if text.len() > 1 << 16 {
            out.write_all(text.as_bytes())?;
            text.clear();
        }
    }
    out.write_all(text.as_bytes())?;
    Ok(())
}
