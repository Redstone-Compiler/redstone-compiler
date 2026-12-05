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

/// Adds one clause per strongly connected component that holds a strict
/// arc; returns how many.
pub(super) fn refine(encoding: &Encoding, solver: &mut SatSolver) -> usize {
    let arcs = arcs(encoding, &|lit| solver.value(lit));
    let cycles = strict_cycles(encoding.geometry.len(), &arcs);
    for cycle in &cycles {
        let clause = cycle.iter().map(|&lit| -lit).collect::<Vec<_>>();
        solver.add_clause(&clause);
    }
    cycles.len()
}

/// A stage function respecting every present relation and torch support,
/// when one exists: the longest strict-arc count over the component DAG.
pub(super) fn stages(encoding: &Encoding, value: &dyn Fn(Lit) -> bool) -> Option<Vec<usize>> {
    stages_of(encoding.geometry.len(), &arcs(encoding, value))
}

fn stages_of(cells: usize, arcs: &[Arc]) -> Option<Vec<usize>> {
    if !strict_cycles(cells, arcs).is_empty() {
        return None;
    }
    // Bellman-Ford style relaxation; at most `cells` rounds without a
    // strict cycle (a zero-weight cycle cannot raise a value).
    let mut stage = vec![0usize; cells];
    for _ in 0..=cells {
        let mut changed = false;
        for arc in arcs {
            let need = stage[arc.from] + usize::from(arc.strict);
            if stage[arc.to] < need {
                stage[arc.to] = need;
                changed = true;
            }
        }
        if !changed {
            return Some(stage);
        }
    }
    unreachable!("no strict cycle, so the relaxation converges")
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

    #[test]
    fn ring_through_repeater_is_found() {
        // 0 → 1 (repeater) → 2 → 0
        let arcs = [arc(0, 1, true, 1), arc(1, 2, false, 2), arc(2, 0, false, 3), arc(2, 3, false, 4)];
        assert_eq!(strict_cycles(4, &arcs), vec![vec![1, 2, 3]]);
    }
}
