//! Thin CaDiCaL binding. The `cadical` crate builds and links the bundled
//! solver, but does not expose options such as `seed`, so the C API is declared
//! here directly.

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use super::cnf::{Cnf, Lit};

// Links the static CaDiCaL library built by the `cadical` crate.
extern crate cadical;

#[repr(C)]
struct CCaDiCaL {
    _private: [u8; 0],
}

extern "C" {
    fn ccadical_init() -> *mut CCaDiCaL;
    fn ccadical_release(solver: *mut CCaDiCaL);
    fn ccadical_add(solver: *mut CCaDiCaL, lit: c_int);
    fn ccadical_assume(solver: *mut CCaDiCaL, lit: c_int);
    fn ccadical_solve(solver: *mut CCaDiCaL) -> c_int;
    fn ccadical_val(solver: *mut CCaDiCaL, lit: c_int) -> c_int;
    fn ccadical_failed(solver: *mut CCaDiCaL, lit: c_int) -> c_int;
    fn ccadical_set_option(solver: *mut CCaDiCaL, name: *const c_char, val: c_int);
    fn ccadical_set_terminate(
        solver: *mut CCaDiCaL,
        state: *mut c_void,
        terminate: Option<extern "C" fn(*mut c_void) -> c_int>,
    );
    fn ccadical_trace_proof(solver: *mut CCaDiCaL, file: *mut c_void, name: *const c_char)
        -> c_int;
    fn ccadical_close_proof(solver: *mut CCaDiCaL);
    fn ccadical_set_learn(
        solver: *mut CCaDiCaL,
        state: *mut c_void,
        max_length: c_int,
        learn: Option<extern "C" fn(*mut c_void, *mut c_int)>,
    );
    fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
    fn fclose(file: *mut c_void) -> c_int;
}

/// Stops a running search when another worker succeeds or the deadline passes.
pub(super) struct StopSignal<'a> {
    pub(super) stop: &'a AtomicBool,
    pub(super) deadline: Option<Instant>,
    /// Also stop once this counter moves past the given value (another worker
    /// found a cheaper layout, so the current bound is stale).
    pub(super) restart: Option<(&'a AtomicUsize, usize)>,
}

impl StopSignal<'_> {
    /// Stopped for good (not merely asked to restart with a new bound).
    pub(super) fn finished(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
    }
}

extern "C" fn terminate_callback(state: *mut c_void) -> c_int {
    // SAFETY: `state` points to the `StopSignal` borrowed for the whole solve call.
    let signal = unsafe { &*(state as *const StopSignal) };
    let stale = signal
        .restart
        .is_some_and(|(counter, seen)| counter.load(Ordering::Relaxed) != seen);
    c_int::from(stale || signal.finished())
}

pub(super) struct SatSolver {
    raw: *mut CCaDiCaL,
    // A polarity substitution on the external CNF. Physical model literals
    // remain unchanged for readers and incremental refinements.
    polarity: Vec<u64>,
    /// The C stream a proof is traced to (`trace_frat`), or null.
    proof: *mut c_void,
    /// Learned-clause counter (`count_learned`), a conflict proxy for benchmarks.
    learned: Option<Box<std::sync::atomic::AtomicU64>>,
    /// Every literal handed to the solver (clauses separated by 0), when
    /// `record_clauses` is on: the CNF a traced proof refutes, lazily added
    /// clauses included (`certify.rs`).
    record: Option<Vec<Lit>>,
}

extern "C" fn learn_callback(state: *mut c_void, _clause: *mut c_int) {
    // SAFETY: `state` points to the boxed counter owned by the solver.
    let counter = unsafe { &*(state as *const std::sync::atomic::AtomicU64) };
    counter.fetch_add(1, Ordering::Relaxed);
}

// The solver is used from one thread at a time.
unsafe impl Send for SatSolver {}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(super) enum SolveResult {
    Sat,
    Unsat,
    Interrupted,
}

impl SatSolver {
    pub(super) fn new(seed: u32) -> Self {
        // SAFETY: plain constructor from the bundled C API.
        let raw = unsafe { ccadical_init() };
        let solver = Self {
            raw,
            polarity: Vec::new(),
            proof: std::ptr::null_mut(),
            learned: None,
            record: None,
        };
        solver.set_option("seed", seed as i32);
        solver
    }

    /// Counts every clause CaDiCaL learns from now on (one per conflict,
    /// including units); read with `learned`. Benchmark instrumentation only.
    #[allow(dead_code)]
    pub(super) fn count_learned(&mut self) {
        let counter = self.learned.insert(Box::new(std::sync::atomic::AtomicU64::new(0)));
        let state = &**counter as *const std::sync::atomic::AtomicU64 as *mut c_void;
        // SAFETY: the boxed counter lives as long as the solver (dropped after release).
        unsafe { ccadical_set_learn(self.raw, state, c_int::MAX, Some(learn_callback)) };
    }

    #[allow(dead_code)]
    pub(super) fn learned(&self) -> u64 {
        self.learned.as_ref().map_or(0, |c| c.load(Ordering::Relaxed))
    }

    pub(super) fn set_option(&self, name: &str, value: i32) {
        let name = CString::new(name).expect("option names have no NUL");
        // SAFETY: valid solver pointer and NUL-terminated option name.
        unsafe { ccadical_set_option(self.raw, name.as_ptr(), value) };
    }

    /// A sparse initial phase model for false-first workers. Under a sign
    /// substitution, a preferred positive literal becomes a negative solver
    /// literal. Both polarities always remain possible SAT decisions.
    pub(super) fn prefer_true(&mut self, literals: &[Lit]) {
        for &lit in literals.iter().filter(|&&l| l > 1) {
            let i = lit as usize;
            if self.polarity.len() <= i / 64 {
                self.polarity.resize(i / 64 + 1, 0);
            }
            self.polarity[i / 64] |= 1u64 << (i % 64);
        }
    }

    fn mapped(&self, lit: Lit) -> Lit {
        let i = lit.unsigned_abs() as usize;
        if self
            .polarity
            .get(i / 64)
            .is_some_and(|w| w & (1u64 << (i % 64)) != 0)
        {
            -lit
        } else {
            lit
        }
    }
    pub(super) fn add_cnf(&mut self, cnf: &Cnf) {
        self.add_stream(cnf.literals());
    }

    /// Keeps a copy of every clause added from now on (`recorded`). Only
    /// without a polarity substitution, so the copy is the solver's input.
    pub(super) fn record_clauses(&mut self) {
        assert!(self.polarity.is_empty(), "recording needs the identity polarity");
        self.record = Some(Vec::new());
    }

    /// The recorded clauses as a flat 0-terminated stream.
    pub(super) fn recorded(&self) -> Option<&[Lit]> {
        self.record.as_deref()
    }

    pub(super) fn add_stream(&mut self, literals: &[Lit]) {
        debug_assert!(literals.is_empty() || literals.last() == Some(&0));
        if let Some(record) = &mut self.record {
            record.extend_from_slice(literals);
        }
        if self.polarity.is_empty() {
            for &lit in literals {
                // SAFETY: literals are nonzero except clause terminators.
                unsafe { ccadical_add(self.raw, lit) };
            }
        } else {
            for &lit in literals {
                // SAFETY: sign substitution preserves valid literals and zero.
                unsafe { ccadical_add(self.raw, self.mapped(lit)) };
            }
        }
    }

    pub(super) fn add_clause(&mut self, clause: &[Lit]) {
        if let Some(record) = &mut self.record {
            record.extend_from_slice(clause);
            record.push(0);
        }
        for &lit in clause {
            // SAFETY: see `add_cnf`.
            unsafe { ccadical_add(self.raw, self.mapped(lit)) };
        }
        // SAFETY: terminates the clause.
        unsafe { ccadical_add(self.raw, 0) };
    }

    pub(super) fn solve(&mut self, assumptions: &[Lit], signal: &StopSignal) -> SolveResult {
        for &lit in assumptions {
            // SAFETY: valid nonzero literal.
            unsafe { ccadical_assume(self.raw, self.mapped(lit)) };
        }
        let state = signal as *const StopSignal as *mut c_void;
        // SAFETY: `signal` outlives this call; the callback is removed below.
        let result = unsafe {
            ccadical_set_terminate(self.raw, state, Some(terminate_callback));
            let result = ccadical_solve(self.raw);
            ccadical_set_terminate(self.raw, std::ptr::null_mut(), None);
            result
        };
        match result {
            10 => SolveResult::Sat,
            20 => SolveResult::Unsat,
            _ => SolveResult::Interrupted,
        }
    }

    pub(super) fn value(&self, lit: Lit) -> bool {
        // SAFETY: only called after a satisfiable solve.
        unsafe { ccadical_val(self.raw, self.mapped(lit)) > 0 }
    }
}

impl SatSolver {
    /// After an unsatisfiable solve: whether assumption `lit` was in the core.
    pub(super) fn failed(&self, lit: Lit) -> bool {
        // SAFETY: only called after an unsatisfiable solve with assumptions.
        unsafe { ccadical_failed(self.raw, self.mapped(lit)) != 0 }
    }
}

impl SatSolver {
    /// Traces the proof to `path` in FRAT with antecedents: every original
    /// clause with its id (`o`), and every derived clause with the ids it
    /// was derived from (`a ... l ...`). Only right after `new`.
    pub(super) fn trace_frat(&mut self, path: &std::path::Path) -> eyre::Result<()> {
        eyre::ensure!(self.proof.is_null(), "the proof is already traced");
        self.set_option("frat", 1);
        self.set_option("binary", 0);
        let name = CString::new(path.to_string_lossy().as_bytes())?;
        let mode = CString::new("w").expect("no NUL");
        // SAFETY: NUL-terminated path and mode.
        let file = unsafe { fopen(name.as_ptr(), mode.as_ptr()) };
        eyre::ensure!(
            !file.is_null(),
            "cannot write a proof to {}",
            path.display()
        );
        // SAFETY: the solver is still configuring and `file` stays open
        // until `close_proof` or drop; CaDiCaL does not close it.
        unsafe { ccadical_trace_proof(self.raw, file, name.as_ptr()) };
        self.proof = file;
        Ok(())
    }

    /// Flushes and closes the traced proof.
    pub(super) fn close_proof(&mut self) {
        if self.proof.is_null() {
            return;
        }
        // SAFETY: a proof is traced to `self.proof`, which is closed once.
        unsafe {
            ccadical_close_proof(self.raw);
            fclose(self.proof);
        }
        self.proof = std::ptr::null_mut();
    }
}

impl Drop for SatSolver {
    fn drop(&mut self) {
        // SAFETY: the pointer was created by `ccadical_init` and is released
        // once, before the proof stream it may still write to.
        unsafe {
            ccadical_release(self.raw);
            if !self.proof.is_null() {
                fclose(self.proof);
            }
        }
    }
}

#[cfg(test)]
mod polarity_tests {
    use super::*;
    #[test]
    fn sign_guidance_preserves_models_assumptions_and_incremental_cuts() {
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: None,
            restart: None,
        };
        for hints in [&[][..], &[2, 4][..]] {
            let mut solver = SatSolver::new(1);
            solver.prefer_true(hints);
            solver.add_stream(&[-2, 3, 0, 2, -3, 0]);
            solver.add_clause(&[-4, 2]);
            for a in [false, true] {
                for b in [false, true] {
                    for c in [false, true] {
                        let inputs = [
                            if a { 2 } else { -2 },
                            if b { 3 } else { -3 },
                            if c { 4 } else { -4 },
                        ];
                        let result = solver.solve(&inputs, &signal);
                        if a == b && (!c || a) {
                            assert_eq!(result, SolveResult::Sat);
                            assert!(inputs.iter().all(|&l| solver.value(l) && !solver.value(-l)));
                        } else {
                            assert_eq!(result, SolveResult::Unsat);
                            assert!(inputs.iter().any(|&l| solver.failed(l)));
                        }
                    }
                }
            }
        }
    }
}
