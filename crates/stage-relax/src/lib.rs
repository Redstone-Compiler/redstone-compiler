//! Stage-function relaxation behind `ExactTuning::gate_cycle_check`.
//!
//! This crate is the part of `exact/gate_cycles.rs` that decides acceptance.
//! It is written in the Rust subset that Charon/Aeneas translate (no
//! iterators, closures, traits or external crates). The Lean translation and
//! the proof that an accepted stage function respects every arc live in
//! `formal-aeneas/` (`docs/aeneas_evaluation.md`). Regenerate the Lean file
//! with `formal-aeneas/extract.sh` after changing this crate.

/// A present relation (`Feeds`) or a torch support, between cell indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arc {
    pub from: usize,
    pub to: usize,
    /// Repeater sink or torch support: the stage must rise.
    pub strict: bool,
}

/// One pass over `arcs`: raises `stage[to]` to `stage[from] + strict` where
/// it is lower. Returns whether some value changed.
pub fn relax_round(stage: &mut Vec<usize>, arcs: &[Arc]) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < arcs.len() {
        let arc = arcs[i];
        let need = if arc.strict { stage[arc.from] + 1 } else { stage[arc.from] };
        if stage[arc.to] < need {
            stage[arc.to] = need;
            changed = true;
        }
        i += 1;
    }
    changed
}

/// Bellman-Ford style relaxation from all zeros, at most `cells + 1` passes.
/// Returns the stage function when a pass changes nothing: then
/// `stage[from] + strict <= stage[to]` for every arc. Returns `None` when it
/// does not settle (a cycle through a strict arc).
pub fn stages(cells: usize, arcs: &[Arc]) -> Option<Vec<usize>> {
    let mut stage = vec![0usize; cells];
    let mut round = 0;
    while round <= cells {
        if !relax_round(&mut stage, arcs) {
            return Some(stage);
        }
        round += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arc(from: usize, to: usize, strict: bool) -> Arc {
        Arc { from, to, strict }
    }

    #[test]
    fn respects_every_arc() {
        let arcs = [
            arc(0, 1, true), arc(1, 2, false), arc(2, 1, false),
            arc(2, 3, true), arc(3, 4, false), arc(0, 4, false),
        ];
        let stage = stages(5, &arcs).unwrap();
        for a in arcs {
            assert!(stage[a.from] + usize::from(a.strict) <= stage[a.to]);
        }
    }

    #[test]
    fn strict_cycle_is_rejected() {
        assert_eq!(stages(2, &[arc(0, 1, true), arc(1, 0, false)]), None);
    }
}
