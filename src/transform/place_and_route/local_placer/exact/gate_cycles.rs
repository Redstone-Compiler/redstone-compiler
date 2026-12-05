//! Structural gate-cycle check for combinational layouts (behind
//! `ExactTuning::gate_cycle_check`).
//!
//! Without `timing`, rule "정당화" orders only the relations a layout chose
//! as reasons (`Contrib`). A physical relation that was not chosen may close
//! a cycle through a repeater or a torch, and such a layout can keep itself
//! lit with every input off (a latch): its settled state is not unique.
//! `docs/lean_g1_default_mode.md` shows such layouts passing Φ.
//!
//! This check looks at every present relation (`Feeds`), not only the chosen
//! ones. A layout passes exactly when some stage function exists that never
//! decreases along a relation, rises strictly into a repeater, and rises
//! strictly from a torch's support to the torch: Lean's `FeedsStaged` and
//! `TorchStaged` (`formal/RedstoneFormal/PhiStaged.lean`), under which
//! `GateAcyclic` gives combinational G1 (`formal/RedstoneFormal/DefaultMode.lean`).
//! `stages` returns such a function (a certificate for `stagedCheck` and
//! `torchStagedCheck`); otherwise a cycle with a strict arc is excluded by a
//! clause over its relation and torch literals.
//!
//! The clause is a *restriction*, not an implied clause: it removes layouts
//! with a structural gate cycle even when the cycle never carries power.
//!
//! Acceptance is decided by `stage_relax::stages` (crate `crates/stage-relax`):
//! a model passes only when that relaxation returns a stage function. The
//! crate is translated to Lean by Aeneas, and `formal-aeneas/` proves that a
//! returned stage function respects every arc and, given that the arcs cover
//! the decoded world's `Feeds` and torch supports, is a `GateAcyclic` witness
//! (`gateAcyclic_of_stages`, `docs/aeneas_evaluation.md`). The cycle search
//! below only builds the blocking clauses.

use petgraph::algo::kosaraju_scc;
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::VecDeque;

use super::cnf::Lit;
use super::encode::{Encoding, SinkKind, TORCH_ATTACH};
use super::solver::SatSolver;

#[derive(Debug, Clone, Copy)]
struct Arc {
    from: usize,
    to: usize,
    /// Repeater sink or torch support: the stage must rise.
    strict: bool,
    lit: Lit,
}

fn arcs(encoding: &Encoding, value: &dyn Fn(Lit) -> bool) -> Vec<Arc> {
    let mut arcs = encoding
        .relations
        .iter()
        .filter(|relation| !encoding.cnf.is_false(relation.lit) && value(relation.lit))
        .map(|relation| Arc {
            from: relation.source,
            to: relation.sink,
            strict: relation.sink_kind == SinkKind::Repeater,
            lit: relation.lit,
        })
        .collect::<Vec<_>>();
    for cell in 0..encoding.geometry.len() {
        for (slot, attach) in TORCH_ATTACH.into_iter().enumerate() {
            let lit = encoding.torch[cell][slot];
            if encoding.cnf.is_false(lit) || !value(lit) {
                continue;
            }
            if let Some(support) = encoding.geometry.step(cell, attach) {
                arcs.push(Arc { from: support, to: cell, strict: true, lit });
            }
        }
    }
    arcs
}

fn components(cells: usize, arcs: &[Arc]) -> Vec<usize> {
    let mut graph = DiGraph::<(), ()>::with_capacity(cells, arcs.len());
    for _ in 0..cells {
        graph.add_node(());
    }
    for arc in arcs {
        graph.add_edge(NodeIndex::new(arc.from), NodeIndex::new(arc.to), ());
    }
    let mut component = vec![0; cells];
    for (index, scc) in kosaraju_scc(&graph).into_iter().enumerate() {
        for node in scc {
            component[node.index()] = index;
        }
    }
    component
}

/// Cycles with a strict arc, one per strongly connected component: the
/// literals of a cycle (all true in the model) through that arc.
fn strict_cycles(cells: usize, arcs: &[Arc]) -> Vec<Vec<Lit>> {
    let component = components(cells, arcs);
    let mut outgoing = vec![Vec::new(); cells];
    for (index, arc) in arcs.iter().enumerate() {
        if component[arc.from] == component[arc.to] {
            outgoing[arc.from].push(index);
        }
    }
    let mut seen_components = std::collections::HashSet::new();
    let mut cycles = Vec::new();
    for arc in arcs {
        if !arc.strict
            || component[arc.from] != component[arc.to]
            || !seen_components.insert(component[arc.from])
        {
            continue;
        }
        // Breadth-first path arc.to ⇝ arc.from inside the component.
        let mut via = vec![usize::MAX; cells];
        let mut visited = vec![false; cells];
        let mut queue = VecDeque::from([arc.to]);
        visited[arc.to] = true;
        while let Some(cell) = queue.pop_front() {
            if cell == arc.from {
                break;
            }
            for &index in &outgoing[cell] {
                let next = arcs[index].to;
                if !visited[next] {
                    visited[next] = true;
                    via[next] = index;
                    queue.push_back(next);
                }
            }
        }
        let mut lits = vec![arc.lit];
        let mut cell = arc.from;
        while cell != arc.to {
            let index = via[cell];
            lits.push(arcs[index].lit);
            cell = arcs[index].from;
        }
        lits.sort_unstable();
        lits.dedup();
        cycles.push(lits);
    }
    cycles
}

fn core_arcs(arcs: &[Arc]) -> Vec<stage_relax::Arc> {
    arcs.iter()
        .map(|arc| stage_relax::Arc { from: arc.from, to: arc.to, strict: arc.strict })
        .collect()
}

/// Accepts the model when `stage_relax::stages` finds a stage function
/// (returns 0). Otherwise adds one clause per strongly connected component
/// that holds a strict arc; returns how many.
pub(super) fn refine(encoding: &Encoding, solver: &mut SatSolver) -> usize {
    let cells = encoding.geometry.len();
    let arcs = arcs(encoding, &|lit| solver.value(lit));
    if stage_relax::stages(cells, &core_arcs(&arcs)).is_some() {
        return 0;
    }
    let cycles = strict_cycles(cells, &arcs);
    assert!(
        !cycles.is_empty(),
        "stage relaxation did not settle, but no cycle through a strict arc was found"
    );
    for cycle in &cycles {
        let clause = cycle.iter().map(|&lit| -lit).collect::<Vec<_>>();
        solver.add_clause(&clause);
    }
    cycles.len()
}

/// A stage function respecting every present relation and torch support,
/// when one exists (`stage_relax::stages`: Bellman-Ford relaxation, at most
/// `cells + 1` passes).
pub(super) fn stages(encoding: &Encoding, value: &dyn Fn(Lit) -> bool) -> Option<Vec<usize>> {
    stages_of(encoding.geometry.len(), &arcs(encoding, value))
}

fn stages_of(cells: usize, arcs: &[Arc]) -> Option<Vec<usize>> {
    stage_relax::stages(cells, &core_arcs(arcs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arc(from: usize, to: usize, strict: bool, lit: Lit) -> Arc {
        Arc { from, to, strict, lit }
    }

    #[test]
    fn cycle_without_strict_arc_is_allowed() {
        let arcs = [arc(0, 1, false, 1), arc(1, 0, false, 2), arc(1, 2, true, 3)];
        assert!(strict_cycles(3, &arcs).is_empty());
    }

    #[test]
    fn stages_respect_every_arc() {
        // A dust-style zero cycle 1 ⇄ 2 behind a repeater, then a torch arc.
        let arcs = [
            arc(0, 1, true, 1), arc(1, 2, false, 2), arc(2, 1, false, 3),
            arc(2, 3, true, 4), arc(3, 4, false, 5), arc(0, 4, false, 6),
        ];
        let stage = stages_of(5, &arcs).unwrap();
        for a in arcs {
            assert!(stage[a.from] + usize::from(a.strict) <= stage[a.to], "{a:?} {stage:?}");
        }
        assert_eq!(stages_of(2, &[arc(0, 1, true, 1), arc(1, 0, false, 2)]), None);
    }

    /// The acceptance (`stage_relax::stages`, proved sound in `formal-aeneas/`)
    /// agrees with the SCC cycle search on random graphs: it accepts exactly
    /// when no cycle runs through a strict arc. The completeness direction
    /// is measured here, not proved (`docs/aeneas_evaluation.md` 3.5).
    #[test]
    fn relaxation_agrees_with_cycle_search() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let (mut accepted, mut rejected) = (0, 0);
        for _ in 0..20_000 {
            let cells = rng.gen_range(1..=9);
            let count = rng.gen_range(0..=14);
            let arcs: Vec<Arc> = (0..count)
                .map(|index| {
                    arc(rng.gen_range(0..cells), rng.gen_range(0..cells), rng.gen_bool(0.3), index + 1)
                })
                .collect();
            let acyclic = strict_cycles(cells, &arcs).is_empty();
            let stage = stages_of(cells, &arcs);
            assert_eq!(stage.is_some(), acyclic, "{cells} {arcs:?}");
            if let Some(stage) = stage {
                for a in &arcs {
                    assert!(stage[a.from] + usize::from(a.strict) <= stage[a.to]);
                }
                accepted += 1;
            } else {
                rejected += 1;
            }
        }
        assert!(accepted > 1000 && rejected > 1000, "{accepted} {rejected}");
    }

    #[test]
    fn ring_through_repeater_is_found() {
        // 0 → 1 (repeater) → 2 → 0
        let arcs = [arc(0, 1, true, 1), arc(1, 2, false, 2), arc(2, 0, false, 3), arc(2, 3, false, 4)];
        assert_eq!(strict_cycles(4, &arcs), vec![vec![1, 2, 3]]);
    }
}
