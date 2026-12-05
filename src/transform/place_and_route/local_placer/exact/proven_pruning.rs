//! Implied clauses whose solution preservation is proved in Lean
//! (`formal/RedstoneFormal/Candidates.lean`, `Lemmas.lean`, `Modes.lean`).
//!
//! Each clause is `Φₘ ⇒ L` for the Lean fragment `ElecPhi m` / `EagerPhi m cfg`,
//! so adding it keeps the set of models (`…_preserving` theorems). It is
//! emitted only in the model modes where Lean proved it; elsewhere it is
//! silently skipped. Measurements and the status table of the other
//! candidates: `docs/exact_proven_pruning_speed.md`.
use rsdsl::IValue;

use super::cnf::Lit;
use super::encode::{Encoding, SinkKind, TORCH_ATTACH};
use super::ExactPlacerConfig;

/// Which proven candidate clauses to add. All off by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProvenPruning {
    /// C12 (`Lemmas.lean` `C12_preserving`): a torch and a cell that feeds
    /// its support are never on in the same checked case.
    pub torch_support_overlap: bool,
    /// C17 (`Candidates.lean` `C17_preserving`): two rank-ordered
    /// contributions cannot form a 2-cycle.
    pub rank_two_cycles: bool,
    /// C18 (`Candidates.lean` `C18_preserving`): no stage cycle with a
    /// strict step, for simple cycles of at most this many steps (0: off).
    /// Steps are stage-ordered contributions and torch-after-support.
    pub stage_cycle_length: usize,
}

impl ProvenPruning {
    pub fn all() -> Self {
        Self {
            torch_support_overlap: true,
            rank_two_cycles: true,
            stage_cycle_length: 4,
        }
    }

    pub fn any(&self) -> bool {
        self.torch_support_overlap || self.rank_two_cycles || self.stage_cycle_length > 0
    }
}

/// Which Lean hypotheses the configured model satisfies.
#[derive(Debug, Clone, Copy)]
pub(super) struct Modes {
    /// Every soundness clause is unguarded and the forward implication into
    /// a solid sink is present (`Mode.formula`, `Mode.mergedDust`; not
    /// `graph_mask_power`, whose soundness drops solid sinks: `Modes.lean`
    /// `graphMask_L1_fails`, `graphMask_C12_fails`).
    pub forward_solid: bool,
    /// No warm-up case gates: `CheckCase` is constant true.
    pub unstaged: bool,
    /// No state cut: `Cut[s,t]` is constant false.
    pub no_cuts: bool,
    /// `RankOn`: `rank_levels > 0 ∧ ¬merged_dust()`.
    pub rank_on: bool,
    /// `StageOn`: `stage_levels > 0`.
    pub stage_on: bool,
}

impl Modes {
    pub(super) fn of(config: &ExactPlacerConfig, encoding: &Encoding, staged_cases: bool) -> Self {
        let param = |name: &str| config.model_params.get(name);
        let flag = |name: &str| param(name) == Some(&IValue::Bool(true));
        let merged_dust = param("case_rank_levels").is_some_and(|v| *v != IValue::Int(0))
            || flag("lazy_dust_merge");
        let builtin = config.model_file.is_none();
        Self {
            forward_solid: builtin
                && !flag("graph_mask_power")
                && !config.relax_soundness
                && config.tuning.physical_cut_rounds == 0,
            unstaged: !staged_cases,
            no_cuts: encoding.cuts.is_empty(),
            rank_on: builtin && config.rank_levels > 0 && !merged_dust,
            stage_on: builtin && config.stage_levels > 0,
        }
    }
}

/// Adds the clause unless a constant literal satisfies it.
fn add(program: &mut rsdsl::Program, lits: &[Lit], label: &str) -> usize {
    if lits.contains(&1) {
        return 0;
    }
    let lits = lits.iter().copied().filter(|&l| l != -1).collect::<Vec<_>>();
    program.add_clause(&lits, label);
    1
}

/// Emits the selected clauses; returns how many clauses each added.
pub(super) fn encode(
    pruning: ProvenPruning,
    modes: Modes,
    given: &[bool],
    contrib: &[Lit],
    encoding: &Encoding,
    program: &mut rsdsl::Program,
) -> [usize; 3] {
    let geometry = &encoding.geometry;
    let mut counts = [0; 3];
    // Feeds by source cell and by sink cell.
    let mut by_source = vec![Vec::new(); geometry.len()];
    let mut into = vec![Vec::new(); geometry.len()];
    for (i, e) in encoding.relations.iter().enumerate() {
        if e.lit == -1 {
            continue;
        }
        by_source[e.source].push(i);
        into[e.sink].push(i);
    }

    // C12: T(t,a) ∧ Feeds(u, support(t), f, SolidSink) ⇒ ∀q: ¬(P(q,t) ∧ P(q,u)).
    // Lean: `C12` (fw(f,solid) and TorchRule). Rows where the model checks
    // soundness and the torch rule are exactly the electrical, non-staged ones.
    if pruning.torch_support_overlap && modes.forward_solid && modes.unstaged {
        for (t, torches) in encoding.torch.iter().enumerate() {
            for (&torch, attach) in torches.iter().zip(TORCH_ATTACH) {
                if torch == -1 {
                    continue;
                }
                let Some(support) = geometry.step(t, attach) else { continue };
                for &i in &into[support] {
                    let e = &encoding.relations[i];
                    if e.sink_kind != SinkKind::Solid {
                        continue;
                    }
                    for q in 0..encoding.cases {
                        if encoding.electrical_rows & (1 << q) == 0 {
                            continue;
                        }
                        counts[0] += add(
                            program,
                            &[-torch, -e.lit, -encoding.values[t][q], -encoding.values[e.source][q]],
                            "C12 켜진 토치의 받침에 같은 경우 전원 금지",
                        );
                    }
                }
            }
        }
    }

    // C17: RankEdge(u,v) ∧ RankEdge(v,u) ⇒ false, RankEdge = Contrib, target
    // not given, sink not a repeater. Lean: `C17` under `RankOn`.
    if pruning.rank_two_cycles && modes.rank_on {
        let mut clauses = Vec::new();
        for (i, e1) in encoding.relations.iter().enumerate() {
            if e1.lit == -1 || e1.sink_kind == SinkKind::Repeater || given[e1.sink] {
                continue;
            }
            for &j in &by_source[e1.sink] {
                let e2 = &encoding.relations[j];
                // Each unordered pair once.
                if j <= i || e2.sink != e1.source || e2.sink_kind == SinkKind::Repeater || given[e2.sink] {
                    continue;
                }
                let (a, b) = (contrib[i], contrib[j]);
                if a != -1 && b != -1 {
                    clauses.push([-a, -b]);
                }
            }
        }
        for clause in clauses {
            counts[1] += add(program, &clause, "C17 순위 2-순환 금지");
        }
    }

    // C18: StageStep cycle with Σδ > 0 ⇒ false. Steps (`Candidates.lean`
    // `StageStep`): a contribution into a repeater (δ = 1) or into anything
    // else (δ = 0), target not given and not across a cut; a torch after its
    // support (δ = 1), torch not given. Lean: `C18` under `StageOn`. With
    // state cuts the ¬Cut side condition is a signal choice, so the family
    // is skipped there (C13's one-cell motif t → d → support(t) is
    // geometrically empty; these cycles are its general form).
    if pruning.stage_cycle_length > 0 && modes.stage_on && modes.no_cuts {
        let mut arcs: Vec<Vec<(usize, bool, Lit)>> = vec![Vec::new(); geometry.len()];
        for (i, e) in encoding.relations.iter().enumerate() {
            if contrib[i] != -1 && !given[e.sink] && e.source != e.sink {
                arcs[e.source].push((e.sink, e.sink_kind == SinkKind::Repeater, contrib[i]));
            }
        }
        for (t, torches) in encoding.torch.iter().enumerate() {
            for (&torch, attach) in torches.iter().zip(TORCH_ATTACH) {
                if torch == -1 || given[t] {
                    continue;
                }
                if let Some(support) = geometry.step(t, attach) {
                    arcs[support].push((t, true, torch));
                }
            }
        }
        // Simple cycles through their least cell, each found once per
        // rotation start; both directions are distinct arc sequences.
        let limit = pruning.stage_cycle_length;
        let mut clauses = Vec::new();
        let mut path: Vec<Lit> = Vec::new();
        let mut on_path = vec![false; geometry.len()];
        #[allow(clippy::too_many_arguments)]
        fn walk(
            start: usize, cell: usize, strict: bool, limit: usize, arcs: &[Vec<(usize, bool, Lit)>],
            path: &mut Vec<Lit>, on_path: &mut [bool], clauses: &mut Vec<Vec<Lit>>,
        ) {
            for &(next, step_strict, lit) in &arcs[cell] {
                let strict = strict || step_strict;
                if next == start {
                    if strict {
                        let mut clause = path.iter().map(|l| -l).collect::<Vec<_>>();
                        clause.push(-lit);
                        clauses.push(clause);
                    }
                    continue;
                }
                if next < start || on_path[next] || path.len() + 1 >= limit {
                    continue;
                }
                on_path[next] = true;
                path.push(lit);
                walk(start, next, strict, limit, arcs, path, on_path, clauses);
                path.pop();
                on_path[next] = false;
            }
        }
        for start in 0..geometry.len() {
            on_path[start] = true;
            walk(start, start, false, limit, &arcs, &mut path, &mut on_path, &mut clauses);
            on_path[start] = false;
        }
        for clause in clauses {
            counts[2] += add(program, &clause, "C18 엄격 간선이 있는 단계 순환 금지");
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    //! Clause-preservation checks: with each proven clause on, the set of
    //! layouts (models projected on `Kind`) and the optimal block count must
    //! be unchanged.
    use std::collections::BTreeSet;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use super::ProvenPruning;
    use crate::graph::logic::LogicGraph;
    use crate::transform::place_and_route::local_placer::exact::encode::Encoding;
    use crate::transform::place_and_route::local_placer::exact::solver::{
        SatSolver, SolveResult, StopSignal,
    };
    use crate::transform::place_and_route::local_placer::exact::verify::decode_kinds;
    use crate::transform::place_and_route::local_placer::exact::{
        ExactLocalPlacer, ExactOutcome, ExactPlacerConfig,
    };
    use crate::world::position::DimSize;

    fn placer(expr: &str) -> ExactLocalPlacer {
        let graph = LogicGraph::from_assignments([("out".to_owned(), expr.to_owned())])
            .unwrap()
            .prepare_place()
            .unwrap();
        ExactLocalPlacer::new(&graph).unwrap()
    }

    fn added(encoding: &Encoding) -> [usize; 3] {
        encoding.proven_clauses
    }

    /// Every layout (Kind projection) of the encoding, or `None` past `cap`.
    fn layouts(placer: &ExactLocalPlacer, config: &ExactPlacerConfig, cap: usize)
        -> (Option<BTreeSet<String>>, [usize; 3]) {
        let encoding = Encoding::build(placer.netlist(), config).unwrap();
        let counts = added(&encoding);
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&encoding.cnf);
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: Some(Instant::now() + Duration::from_secs(120)),
            restart: None,
        };
        let mut found = BTreeSet::new();
        loop {
            match solver.solve(&[], &signal) {
                SolveResult::Sat => {
                    let (kinds, lits) = decode_kinds(&encoding, &solver);
                    // Switch classes decode to one `CellKind`; the set is
                    // still a projection of the model set.
                    found.insert(format!("{kinds:?}"));
                    if found.len() > cap {
                        let _ = &lits;
                        return (None, counts);
                    }
                    solver.add_clause(&lits.iter().map(|l| -l).collect::<Vec<_>>());
                }
                SolveResult::Unsat => return (Some(found), counts),
                other => panic!("enumeration did not finish: {other:?}"),
            }
        }
    }

    fn singles() -> [(&'static str, ProvenPruning); 4] {
        let none = ProvenPruning::default();
        [
            ("C12", ProvenPruning { torch_support_overlap: true, ..none }),
            ("C17", ProvenPruning { rank_two_cycles: true, ..none }),
            ("C18", ProvenPruning { stage_cycle_length: 6, ..none }),
            ("all", ProvenPruning::all()),
        ]
    }

    fn assert_same_layouts(name: &str, placer: &ExactLocalPlacer, base: &ExactPlacerConfig, cap: usize) -> [usize; 3] {
        let (reference, none) = layouts(placer, base, cap);
        assert_eq!(none, [0; 3]);
        let reference = reference.unwrap_or_else(|| panic!("{name}: more than {cap} layouts"));
        let mut total = [0; 3];
        for (label, pruning) in singles() {
            let mut config = base.clone();
            config.tuning.proven_pruning = pruning;
            let (pruned, counts) = layouts(placer, &config, cap);
            println!("{name} {label}: {} layouts, clauses {counts:?}", reference.len());
            assert_eq!(pruned.as_ref(), Some(&reference), "{name} {label} changed the layouts");
            for i in 0..3 {
                total[i] = total[i].max(counts[i]);
            }
        }
        total
    }

    /// Formula mode on complete small instances, including an infeasible one.
    #[test]
    fn proven_pruning_keeps_every_layout() {
        let mut exercised = [0; 3];
        for (name, expr, dim) in [
            ("inverter", "~a", DimSize(1, 3, 2)),
            ("nor", "~(a|b)", DimSize(1, 4, 2)),
            ("inverter_2x3x2", "~a", DimSize(2, 3, 2)),
            ("or_1x4x2", "a|b", DimSize(1, 4, 2)),
            ("xor_infeasible", "a^b", DimSize(1, 4, 2)),
        ] {
            let placer = placer(expr);
            let config = ExactPlacerConfig::new(dim);
            let counts = assert_same_layouts(name, &placer, &config, 200_000);
            for i in 0..3 {
                exercised[i] += counts[i];
            }
        }
        assert!(exercised.iter().all(|&n| n > 0), "every clause family must be emitted: {exercised:?}");
    }

    /// Merged dust: C12 uses only forward soundness and C18 only `StageOn`;
    /// C17 needs `RankOn` and must be skipped.
    #[test]
    fn proven_pruning_keeps_merged_dust_layouts() {
        for (name, expr, dim) in [
            ("inverter", "~a", DimSize(2, 3, 2)),
            ("or", "a|b", DimSize(1, 4, 2)),
        ] {
            let placer = placer(expr);
            let mut config = ExactPlacerConfig::new(dim);
            config.model_params.insert("lazy_dust_merge".into(), true.into());
            let counts = assert_same_layouts(name, &placer, &config, 200_000);
            assert_eq!(counts[1], 0, "C17 is not proven for merged dust");
            assert!(counts[0] > 0 && counts[2] > 0, "{counts:?}");
        }
    }

    /// No clause where Lean has no basis: relax_soundness guards solid-sink
    /// soundness (C12; graph_mask_power drops it, same `forward_solid` gate).
    /// The order families do not read soundness.
    #[test]
    fn proven_pruning_skips_unproven_modes() {
        let placer = placer("~(a|b)");
        let mut config = ExactPlacerConfig::new(DimSize(1, 4, 2));
        config.tuning.proven_pruning = ProvenPruning::all();
        config.relax_soundness = true;
        let encoding = Encoding::build(placer.netlist(), &config).unwrap();
        let counts = added(&encoding);
        assert_eq!(counts[0], 0);
        assert!(counts[1] > 0 && counts[2] > 0, "{counts:?}");
    }

    /// The same optimum (fewest blocks) with and without the clauses.
    #[test]
    fn proven_pruning_keeps_the_optimum() {
        for (expr, dim) in [("a&b", DimSize(2, 4, 3)), ("a|b", DimSize(2, 4, 3))] {
            let placer = placer(expr);
            let mut blocks = Vec::new();
            for pruning in [ProvenPruning::default(), ProvenPruning::all()] {
                let mut config = ExactPlacerConfig::new(dim);
                config.optimize = true;
                config.workers = 1;
                config.tuning.proven_pruning = pruning;
                config.time_limit = Some(Duration::from_secs(120));
                let (outcome, _) = placer.place(&config).unwrap();
                let ExactOutcome::Placed(p) = outcome else { panic!("{expr}: {outcome:?}") };
                blocks.push(p.block_count);
            }
            assert_eq!(blocks[0], blocks[1], "{expr}");
        }
    }
}
