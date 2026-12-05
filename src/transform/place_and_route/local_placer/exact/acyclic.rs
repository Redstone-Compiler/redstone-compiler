//! Lazy acyclicity: nogoods for unfounded power and torch feedback.
//!
//! In lazy mode the CNF only requires every powered element to have *some*
//! powered source, so the solver may propose wires that power each other in a
//! loop with no driver, or torches whose output reaches their own support.
//! After each model this module computes what is actually reachable from the
//! drivers and returns clauses that exclude exactly the offending structures:
//!
//! * unfounded sets: cells claimed powered in a case but unreachable from any
//!   driver get a loop formula ("if any of them is powered, the set contains
//!   a driver or a relation from outside the set delivers power"), as in answer-set solving;
//! * feedback: a cycle of active relations through a torch's support and the
//!   torch itself is forbidden as a whole, unless it runs through a state
//!   net's cut (a latch, see `cut` in the model).
//!
//! The sink of an active cut is a driver too: past the cut, a cell carries
//! the stored state, which its source need not match outside the settled
//! cases.
//!
//! Both clauses hold in every acyclic, physically consistent layout, so they
//! never remove a valid solution.

use std::collections::{HashMap, HashSet, VecDeque};

use petgraph::algo::kosaraju_scc;
use petgraph::graph::DiGraph;

use super::cnf::Lit;
use super::encode::{Encoding, Relation, SinkKind, SourceKind, TORCH_ATTACH};
use super::solver::SatSolver;
use crate::world::position::Position;

pub(super) struct IncrementalCnf<'a> {
    pub(super) solver: &'a mut SatSolver,
    pub(super) aux: &'a mut AuxVars,
}
impl rsdsl::formula::ClauseSink for IncrementalCnf<'_> {
    fn fresh(&mut self) -> Lit {
        self.aux.fresh()
    }
    fn add(&mut self, clause: &[Lit]) {
        self.solver.add_clause(clause)
    }
}

/// Allocates auxiliary variables beyond the encoded formula.
pub(super) struct AuxVars {
    next: Lit,
    supports: HashMap<(usize, usize), Lit>,
    state_sources: HashMap<usize, Vec<Lit>>,
    translated: HashSet<(usize, Vec<(usize, usize, usize)>)>,
    pub(super) translate_small_regions: bool,
    pub(super) lazy_power_ranks: bool,
    /// Sets whose incoming-power cut is already present for every input.
    pub(super) all_row_islands: Option<HashSet<Vec<usize>>>,
    pub(super) learn_source_masks: usize,
    pub(super) learned_source_masks: HashSet<u64>,
    pub(super) ground_whole_cases: bool,
    grounded_cases: u64,
    pub(super) learn_feedback_order: bool,
    pub(super) explain_output_inputs: bool,
    pub(super) transition_paths: Option<super::port_paths::LazyPaths>,
    inversion_depths: HashMap<usize, Vec<Lit>>,
    inversion_arcs: HashSet<(usize, usize, bool)>,
    ranked_cells: HashSet<(usize, usize)>,
    distances: HashMap<(usize, usize), Vec<Lit>>,
    comparisons: HashMap<(usize, usize, usize), Lit>,
}

impl AuxVars {
    pub(super) fn new(encoding: &Encoding) -> Self {
        Self {
            next: encoding.cnf.num_vars() + 1,
            supports: HashMap::new(),
            state_sources: HashMap::new(),
            translated: HashSet::new(),
            translate_small_regions: false,
            lazy_power_ranks: false,
            all_row_islands: None,
            learn_source_masks: 0,
            learned_source_masks: Default::default(),
            ground_whole_cases: false,
            grounded_cases: 0,
            learn_feedback_order: false,
            explain_output_inputs: false,
            transition_paths: None,
            inversion_depths: HashMap::new(),
            inversion_arcs: HashSet::new(),
            ranked_cells: Default::default(),
            distances: Default::default(),
            comparisons: Default::default(),
        }
    }

    /// Literal implying "relation `index` delivers power in `case`".
    fn support(
        &mut self,
        encoding: &Encoding,
        solver: &mut SatSolver,
        edge: &PowerEdge,
        index: usize,
        case: usize,
    ) -> Lit {
        if let Some(&lit) = self.supports.get(&(index, case)) {
            return lit;
        }
        let lit = self.next;
        self.next += 1;
        for required in edge.literals(encoding) {
            solver.add_clause(&[-lit, required]);
        }
        solver.add_clause(&[-lit, encoding.values[edge.source][case]]);
        self.supports.insert((index, case), lit);
        lit
    }

    // A state cut can move in a future assignment, just as a torch can.
    // These witnesses occur only positively, so the forward implications suffice.
    fn state_sources(&mut self, enc: &Encoding, solver: &mut SatSolver, r: usize) -> &[Lit] {
        let relation = &enc.relations[r];
        if enc.cuts.is_empty() || relation.sink_kind == super::encode::SinkKind::Solid {
            return &[];
        }
        if !self.state_sources.contains_key(&r) {
            let mut witnesses = Vec::new();
            for &(next, stored) in &enc.cuts {
                let source = enc.class_lits[relation.source][next];
                let sink = enc.class_lits[relation.sink][stored];
                if enc.cnf.is_false(source) || enc.cnf.is_false(sink) {
                    continue;
                }
                let witness = self.fresh();
                for required in [relation.lit, source, sink] {
                    solver.add_clause(&[-witness, required]);
                }
                witnesses.push(witness);
            }
            self.state_sources.insert(r, witnesses);
        }
        &self.state_sources[&r]
    }

    fn distance(&mut self, case: usize, cell: usize, bits: u32) -> Vec<Lit> {
        if let Some(found) = self.distances.get(&(case, cell)) {
            return found.clone();
        }
        let distance = (0..bits).map(|_| self.fresh()).collect::<Vec<_>>();
        self.distances.insert((case, cell), distance.clone());
        distance
    }

    /// Positive witness for a strictly increasing binary distance. At equal
    /// high bits the comparison delegates to the lower bits.
    fn nearer(
        &mut self,
        solver: &mut SatSolver,
        case: usize,
        s: usize,
        t: usize,
        bits: u32,
    ) -> Lit {
        if let Some(&lit) = self.comparisons.get(&(case, s, t)) {
            return lit;
        }
        let left = self.distance(case, s, bits);
        let right = self.distance(case, t, bits);
        let lower = rsdsl::formula::unsigned_order_witness(
            &mut IncrementalCnf { solver, aux: self },
            &left,
            &right,
            -1,
        );
        self.comparisons.insert((case, s, t), lower);
        lower
    }
    /// All future physical realizations of this pair share its inversion
    /// order. Once a cycle has been seen, rearranging only its block kinds
    /// cannot create another cycle along the same ordered pairs.
    fn order_arc(
        &mut self,
        enc: &Encoding,
        index: &LazyIndex,
        solver: &mut SatSolver,
        from: usize,
        to: usize,
        torch: Option<Lit>,
    ) {
        if !self.learn_feedback_order || !self.inversion_arcs.insert((from, to, torch.is_some())) {
            return;
        }
        let bits = usize::BITS - enc.geometry.len().leading_zeros();
        for cell in [from, to] {
            if !self.inversion_depths.contains_key(&cell) {
                let depth = (0..bits).map(|_| self.fresh()).collect();
                self.inversion_depths.insert(cell, depth);
            }
        }
        let a = self.inversion_depths[&from].clone();
        let b = self.inversion_depths[&to].clone();
        let order = rsdsl::formula::unsigned_order_witness(
            &mut IncrementalCnf { solver, aux: self },
            &a,
            &b,
            if torch.is_some() { -1 } else { 1 },
        );
        if let Some(torch) = torch {
            solver.add_clause(&[-torch, order]);
        } else {
            for &r in &index.outgoing[from] {
                let edge = &index.edges[r];
                if edge.sink == to {
                    let mut clause = vec![order];
                    clause.extend(edge.literals(enc).map(|lit| -lit));
                    solver.add_clause(&clause);
                }
            }
        }
    }

    pub(super) fn fresh(&mut self) -> Lit {
        let lit = self.next;
        self.next += 1;
        lit
    }
}

/// A solid can relay a weak signal to a repeater, but only strong drivers
/// (torch, repeater or switch) reach adjacent dust through that solid.
pub(super) struct PowerEdge {
    pub(super) source: usize,
    pub(super) sink: usize,
    relation: usize,
    strong_driver: Option<usize>,
}

impl PowerEdge {
    pub(super) fn literals<'a>(&self, enc: &'a Encoding) -> impl Iterator<Item = Lit> + 'a {
        std::iter::once(self.relation)
            .chain(self.strong_driver)
            .map(|r| enc.relations[r].lit)
    }
}

pub(super) fn power_edges(
    relations: &[Relation],
    cells: usize,
    distinguish_strong: bool,
) -> Vec<PowerEdge> {
    let mut strong_drivers = vec![Vec::new(); cells];
    for (r, feed) in relations.iter().enumerate() {
        if feed.sink_kind == SinkKind::Solid
            && matches!(
                feed.source_kind,
                SourceKind::Switch | SourceKind::Torch | SourceKind::Repeater
            )
        {
            strong_drivers[feed.sink].push(r);
        }
    }
    let mut edges = Vec::new();
    for (r, feed) in relations.iter().enumerate() {
        if distinguish_strong
            && feed.source_kind == SourceKind::Solid
            && feed.sink_kind == SinkKind::Dust
        {
            for &driver in &strong_drivers[feed.source] {
                edges.push(PowerEdge {
                    source: relations[driver].source,
                    sink: feed.sink,
                    relation: r,
                    strong_driver: Some(driver),
                });
            }
        } else {
            edges.push(PowerEdge {
                source: feed.source,
                sink: feed.sink,
                relation: r,
                strong_driver: None,
            });
        }
    }
    edges
}

#[test]
fn weak_power_cannot_travel_through_a_solid_to_other_dust() {
    let feed = |source, sink, source_kind, sink_kind, lit| Relation {
        source,
        sink,
        source_kind,
        sink_kind,
        lit,
    };
    let feeds = [
        feed(0, 1, SourceKind::Dust, SinkKind::Solid, 2),
        feed(2, 1, SourceKind::Switch, SinkKind::Solid, 3),
        feed(1, 3, SourceKind::Solid, SinkKind::Dust, 4),
        feed(1, 4, SourceKind::Solid, SinkKind::Repeater, 5),
    ];
    let edges = power_edges(&feeds, 5, true);
    let into_dust = edges
        .iter()
        .filter(|e| e.sink == 3)
        .map(|e| (e.source, e.relation, e.strong_driver))
        .collect::<Vec<_>>();
    assert_eq!(into_dust, [(2, 2, Some(1))]);
    // A repeater is allowed to read the same solid's weak power.
    assert!(edges.iter().any(|e| e.source == 0 && e.sink == 1));
    assert!(edges.iter().any(|e| e.source == 1 && e.sink == 4));
}

pub(super) struct LazyIndex {
    pub(super) edges: Vec<PowerEdge>,
    pub(super) incoming: Vec<Vec<usize>>,
    outgoing: Vec<Vec<usize>>,
    drivers: Vec<Vec<Lit>>,
}

impl LazyIndex {
    pub(super) fn new(encoding: &Encoding) -> Self {
        let mut incoming = vec![Vec::new(); encoding.geometry.len()];
        let mut outgoing = vec![Vec::new(); encoding.geometry.len()];
        // A state cut belongs to a physical feed and can turn its endpoint
        // into an independent source. Leave these explicit in sequential mode.
        let edges = power_edges(
            &encoding.relations,
            encoding.geometry.len(),
            encoding.cuts.is_empty(),
        );
        for (index, relation) in edges.iter().enumerate() {
            incoming[relation.sink].push(index);
            outgoing[relation.source].push(index);
        }
        let mut drivers = encoding
            .torch
            .iter()
            .map(|sites| {
                sites
                    .iter()
                    .copied()
                    .filter(|&lit| !encoding.cnf.is_false(lit))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for switch in &encoding.switches {
            drivers[switch.cell].push(switch.lit);
        }
        Self {
            edges,
            incoming,
            outgoing,
            drivers,
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct LazyStats {
    pub(super) loop_formulas: usize,
    pub(super) feedback_cuts: usize,
    pub(super) input_path_cuts: usize,
    pub(super) gate_cycle_cuts: usize,
}

// Any set of powered cells must contain a driver or have a powered incoming
// edge from its complement. This clause is valid for *any* region, including
// a translation of a previously disconnected island in an asymmetric box.
fn region_cut(
    enc: &Encoding,
    index: &LazyIndex,
    solver: &mut SatSolver,
    aux: &mut AuxVars,
    case: usize,
    members: &[usize],
) {
    let large_set = (members.len() > 8).then(|| members.iter().copied().collect::<HashSet<_>>());
    let outside = |c: &usize| {
        large_set
            .as_ref()
            .map_or_else(|| !members.contains(c), |set| !set.contains(c))
    };
    let supported = aux.fresh();
    let mut witnesses = vec![-supported];
    for &cell in members {
        if !index.drivers[cell].is_empty() {
            let lit = aux.fresh();
            let mut root = vec![-lit];
            root.extend_from_slice(&index.drivers[cell]);
            solver.add_clause(&root);
            solver.add_clause(&[-lit, enc.values[cell][case]]);
            witnesses.push(lit);
        }
        for &r in &index.incoming[cell] {
            witnesses.extend_from_slice(aux.state_sources(enc, solver, index.edges[r].relation));
            if outside(&index.edges[r].source) {
                witnesses.push(aux.support(enc, solver, &index.edges[r], r, case));
            }
        }
    }
    solver.add_clause(&witnesses);
    for &cell in members {
        solver.add_clause(&[-enc.values[cell][case], supported]);
    }
}

// Lazily require a real source or a powered predecessor at a smaller distance.
// In a source-reachable layout shortest-path distance is at most cells-1.
// For a fixed case, each cell receives this rule at most once.
fn rank_region(
    enc: &Encoding,
    index: &LazyIndex,
    solver: &mut SatSolver,
    aux: &mut AuxVars,
    case: usize,
    members: &[usize],
) -> usize {
    let bits = usize::BITS - (enc.geometry.len() - 1).leading_zeros();
    let mut added = 0;
    for &cell in members {
        if !aux.ranked_cells.insert((case, cell)) {
            continue;
        }
        let mut why = vec![-enc.values[cell][case]];
        why.extend_from_slice(&index.drivers[cell]);
        for &r in &index.incoming[cell] {
            why.extend_from_slice(aux.state_sources(enc, solver, index.edges[r].relation));
            let edge = &index.edges[r];
            let witness = aux.fresh();
            let nearer = aux.nearer(solver, case, edge.source, cell, bits);
            for lit in edge
                .literals(enc)
                .chain([enc.values[edge.source][case], nearer])
            {
                solver.add_clause(&[-witness, lit]);
            }
            why.push(witness);
        }
        solver.add_clause(&why);
        added += 1;
    }
    added
}

fn learn_region(
    enc: &Encoding,
    index: &LazyIndex,
    solver: &mut SatSolver,
    aux: &mut AuxVars,
    case: usize,
    members: &[usize],
) -> usize {
    if let Some(learned) = &mut aux.all_row_islands {
        let mut key = members.to_vec();
        key.sort_unstable();
        if !learned.insert(key) {
            return 0;
        }
        // The boundary is a property of these cells, independent of which
        // truth row exposed it. Sources inside remain admissible.
        for row in (0..enc.cases).filter(|r| enc.electrical_rows & (1 << r) != 0) {
            region_cut(enc, index, solver, aux, row, members);
        }
        return (enc.electrical_rows & (u64::MAX >> (64 - enc.cases))).count_ones() as usize;
    }
    if aux.lazy_power_ranks {
        let added = rank_region(enc, index, solver, aux, case, members);
        if added > 0 {
            return added;
        }
    }
    if !aux.translate_small_regions || members.len() > 8 {
        region_cut(enc, index, solver, aux, case, members);
        return 1;
    }
    let cells = members
        .iter()
        .map(|&c| enc.geometry.position(c))
        .collect::<Vec<_>>();
    let x0 = cells.iter().map(|p| p.0).min().unwrap();
    let y0 = cells.iter().map(|p| p.1).min().unwrap();
    let z0 = cells.iter().map(|p| p.2).min().unwrap();
    let mut offsets = cells
        .iter()
        .map(|p| (p.0 - x0, p.1 - y0, p.2 - z0))
        .collect::<Vec<_>>();
    offsets.sort_unstable();
    if aux.translated.contains(&(case, offsets.clone())) {
        // This candidate violates the cut at these coordinates. Keep the
        // concrete refinement even when this shape was already expanded.
        region_cut(enc, index, solver, aux, case, members);
        return 1;
    }
    // Limit bulk additions; all other islands retain the normal exact cut.
    if aux.translated.len() >= 12 {
        region_cut(enc, index, solver, aux, case, members);
        return 1;
    }
    let dim = enc.geometry.dim;
    let mut count = 0;
    let mut region = Vec::with_capacity(offsets.len());
    let dx = offsets.iter().map(|d| d.0).max().unwrap();
    let dy = offsets.iter().map(|d| d.1).max().unwrap();
    let dz = offsets.iter().map(|d| d.2).max().unwrap();
    for z in 0..dim.2 - dz {
        for y in 0..dim.1 - dy {
            for x in 0..dim.0 - dx {
                region.clear();
                region.extend(
                    offsets
                        .iter()
                        .map(|&(i, j, k)| enc.geometry.index(Position(x + i, y + j, z + k))),
                );
                region_cut(enc, index, solver, aux, case, &region);
                count += 1;
            }
        }
    }
    aux.translated.insert((case, offsets));
    count
}

/// Return the unsupported source cycles and isolated cells. A driven or
/// repaired downstream wire cannot supply an upstream component.
pub(super) fn source_components(graph: &DiGraph<usize, ()>) -> Vec<Vec<usize>> {
    let components = kosaraju_scc(graph);
    let mut component_of = vec![0; graph.node_count()];
    for (id, group) in components.iter().enumerate() {
        for n in group {
            component_of[n.index()] = id;
        }
    }
    let mut has_incoming = vec![false; components.len()];
    for edge in graph.raw_edges() {
        let target = component_of[edge.target().index()];
        if component_of[edge.source().index()] != target {
            has_incoming[target] = true;
        }
    }
    components
        .into_iter()
        .enumerate()
        .filter(|(id, _)| !has_incoming[*id])
        .map(|(_, group)| group.into_iter().map(|n| graph[n]).collect())
        .collect()
}

#[test]
fn only_floating_sources_need_a_driver() {
    // Two floating cycles feed a shared downstream wire. Fixing either
    // cycle or powering the downstream wire leaves the other cycle unsolved.
    let mut graph = DiGraph::new();
    let nodes = (0..6).map(|i| graph.add_node(i)).collect::<Vec<_>>();
    for (from, to) in [(0, 1), (1, 0), (2, 3), (3, 2), (1, 4), (3, 4)] {
        graph.add_edge(nodes[from], nodes[to], ());
    }
    let mut roots = source_components(&graph);
    for root in &mut roots {
        root.sort_unstable();
    }
    roots.sort();
    assert_eq!(roots, [vec![0, 1], vec![2, 3], vec![5]]);
}

/// An observation that depends on an input must have that switch somewhere
/// in its physical fan-in. If it does not, every future realization at this
/// site must move the switch inside the cone or create a new edge into it.
/// All coordinates, including the observation and switch, remain choices.
fn missing_input_paths(
    enc: &Encoding,
    index: &LazyIndex,
    solver: &mut SatSolver,
    aux: &mut AuxVars,
    active: &[bool],
    torches: &[Option<(Lit, usize)>],
) -> usize {
    let inputs = enc
        .classes
        .iter()
        .filter_map(|k| {
            k.input
                .map(|net| (net, k.function.trailing_zeros() as usize))
        })
        .collect::<Vec<_>>();
    let selected = enc
        .switches
        .iter()
        .filter(|s| solver.value(s.lit))
        .map(|s| (s.net, s.cell))
        .collect::<HashMap<_, _>>();
    let observed = enc
        .output_sites
        .iter()
        .filter(|s| solver.value(s.lit))
        .filter_map(|s| {
            enc.class_lits[s.cell]
                .iter()
                .position(|&l| solver.value(l))
                .map(|k| (s.cell, s.lit, k))
        })
        .collect::<Vec<_>>();
    let mut count = 0;
    for (cell, observe, class) in observed {
        let mut visited = vec![false; torches.len()];
        let mut queue = vec![cell];
        visited[cell] = true;
        while let Some(c) = queue.pop() {
            let sources = index.incoming[c]
                .iter()
                .filter(|&&r| active[r])
                .map(|&r| index.edges[r].source)
                .chain(torches[c].map(|(_, base)| base));
            for source in sources {
                if !visited[source] {
                    visited[source] = true;
                    queue.push(source);
                }
            }
        }
        let function = enc.classes[class].function;
        let missing = inputs
            .iter()
            .filter(|(net, flip)| {
                selected.get(net).is_some_and(|&c| !visited[c])
                    && (0..enc.cases)
                        .any(|row| ((function >> row) ^ (function >> (row ^ flip))) & 1 != 0)
            })
            .map(|(net, _)| *net)
            .collect::<Vec<_>>();
        if missing.is_empty() {
            continue;
        }
        let mut boundary = vec![-observe, -enc.class_lits[cell][class]];
        for (c, &inside) in visited.iter().enumerate() {
            if !inside {
                continue;
            }
            for (&torch, direction) in enc.torch[c].iter().zip(TORCH_ATTACH) {
                if !enc.cnf.is_false(torch)
                    && enc
                        .geometry
                        .step(c, direction)
                        .is_some_and(|base| !visited[base])
                {
                    boundary.push(torch);
                }
            }
            for &r in &index.incoming[c] {
                let e = &index.edges[r];
                if visited[e.source] {
                    continue;
                }
                if let Some(driver) = e.strong_driver {
                    let incoming = aux.fresh();
                    solver.add_clause(&[-incoming, enc.relations[driver].lit]);
                    solver.add_clause(&[-incoming, enc.relations[e.relation].lit]);
                    boundary.push(incoming);
                } else {
                    boundary.push(enc.relations[e.relation].lit);
                }
            }
        }
        let len = boundary.len();
        for net in missing {
            boundary.truncate(len);
            boundary.extend(
                enc.switches
                    .iter()
                    .filter(|s| s.net == net && visited[s.cell])
                    .map(|s| s.lit),
            );
            solver.add_clause(&boundary);
            count += 1;
        }
    }
    count
}

/// Returns the number of clauses added; zero means the model is acyclic and
/// every powered cell is reachable from a driver in every case.
pub(super) fn refine(
    encoding: &Encoding,
    index: &LazyIndex,
    solver: &mut SatSolver,
    aux: &mut AuxVars,
    stats: &mut LazyStats,
) -> usize {
    refine_cases(encoding, index, solver, aux, stats, u64::MAX)
}

pub(super) fn refine_cases(
    encoding: &Encoding,
    index: &LazyIndex,
    solver: &mut SatSolver,
    aux: &mut AuxVars,
    stats: &mut LazyStats,
    case_mask: u64,
) -> usize {
    let case_mask = case_mask & encoding.electrical_rows;
    let cells = encoding.geometry.len();
    let feeds = encoding
        .relations
        .iter()
        .map(|relation| solver.value(relation.lit))
        .collect::<Vec<_>>();
    let active = index
        .edges
        .iter()
        .map(|e| feeds[e.relation] && e.strong_driver.is_none_or(|r| feeds[r]))
        .collect::<Vec<_>>();
    let torch_of = (0..cells)
        .map(|cell| {
            TORCH_ATTACH
                .into_iter()
                .enumerate()
                .find(|(slot, _)| {
                    let lit = encoding.torch[cell][*slot];
                    !encoding.cnf.is_false(lit) && solver.value(lit)
                })
                .map(|(slot, attach)| {
                    (
                        encoding.torch[cell][slot],
                        encoding.geometry.step(cell, attach).unwrap(),
                    )
                })
        })
        .collect::<Vec<_>>();
    // Active relations across a state net's cut (`cut` in the model).
    let carries = |cell: usize, class: usize| solver.value(encoding.class_lits[cell][class]);
    let cut_feeds = encoding
        .relations
        .iter()
        .zip(&feeds)
        .map(|(relation, &active)| {
            active
                && relation.sink_kind != super::encode::SinkKind::Solid
                && encoding.cuts.iter().any(|&(next, stored)| {
                    carries(relation.source, next) && carries(relation.sink, stored)
                })
        })
        .collect::<Vec<_>>();
    let mut cut_sink = vec![false; cells];
    for (relation, &cut) in encoding.relations.iter().zip(&cut_feeds) {
        if cut {
            cut_sink[relation.sink] = true;
        }
    }
    let is_cut = index
        .edges
        .iter()
        .map(|e| cut_feeds[e.relation])
        .collect::<Vec<_>>();
    let mut is_switch = vec![false; cells];
    for site in &encoding.switches {
        if solver.value(site.lit) {
            is_switch[site.cell] = true;
        }
    }
    // Read the whole model before adding clauses: adding invalidates it.
    let powered_by_case = (0..encoding.cases)
        .map(|case| {
            if case_mask & (1u64 << case) == 0 {
                return Vec::new();
            }
            (0..cells)
                .map(|cell| solver.value(encoding.values[cell][case]))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let mut transition_paths = aux.transition_paths.take();
    let transition_cuts = transition_paths
        .as_ref()
        .map(|paths| {
            let switches = encoding
                .switches
                .iter()
                .filter(|s| solver.value(s.lit))
                .map(|s| (s.net, s.cell))
                .collect();
            paths.violations(index, &active, &torch_of, &powered_by_case, &switches)
        })
        .unwrap_or_default();
    let mut path_cuts = if aux.explain_output_inputs && case_mask == u64::MAX {
        missing_input_paths(encoding, index, solver, aux, &active, &torch_of)
    } else {
        0
    };
    if let Some(paths) = transition_paths.as_mut() {
        paths.learn(encoding, index, solver, aux, &transition_cuts);
    }
    aux.transition_paths = transition_paths;
    path_cuts += transition_cuts.len();
    stats.input_path_cuts += path_cuts;
    let mut added = path_cuts;
    let waveforms = if case_mask == u64::MAX && aux.learned_source_masks.len() < aux.learn_source_masks {
        (0..cells).map(|c| powered_by_case.iter().enumerate().fold(0,|bits,(k,row)| {
            bits | (u64::from(row[c]) << k)
        })).collect::<Vec<_>>()
    } else { Vec::new() };
    let emitter_functions = waveforms.iter().enumerate().filter_map(|(c,&mask)| {
        (torch_of[c].is_some() || is_switch[c]).then_some(mask)
    }).collect::<Vec<_>>();
    let mut worst_row = None;
    for (case, powered) in powered_by_case.iter().enumerate() {
        if powered.is_empty() {
            continue;
        }
        // Least fixed point from drivers along active relations.
        let mut reached = vec![false; cells];
        let mut queue = VecDeque::new();
        for cell in 0..cells {
            if powered[cell] && (torch_of[cell].is_some() || is_switch[cell] || cut_sink[cell]) {
                reached[cell] = true;
                queue.push_back(cell);
            }
        }
        while let Some(cell) = queue.pop_front() {
            for &relation in &index.outgoing[cell] {
                if !active[relation] || is_cut[relation] {
                    continue;
                }
                let sink = index.edges[relation].sink;
                if powered[sink] && !reached[sink] {
                    reached[sink] = true;
                    queue.push_back(sink);
                }
            }
        }
        let unfounded = (0..cells)
            .filter(|&cell| powered[cell] && !reached[cell])
            .collect::<Vec<_>>();
        if unfounded.is_empty() {
            continue;
        }
        if aux.ground_whole_cases
            && case_mask == u64::MAX
            && aux.grounded_cases & (1u64 << case) == 0
            && worst_row.is_none_or(|(size, _)| size < unfounded.len())
        {
            worst_row = Some((unfounded.len(), case));
        }
        // Only the source SCCs lack an incoming powered edge in this model.
        // A weak/geometric component can include many downstream cells: a
        // fresh driver near any of those would satisfy its cut while leaving
        // the original source cycle unsupported.
        let mut graph = DiGraph::<usize, ()>::new();
        let mut node = vec![None; cells];
        for &cell in &unfounded {
            node[cell] = Some(graph.add_node(cell));
        }
        for &cell in &unfounded {
            for &r in &index.outgoing[cell] {
                if active[r] && !is_cut[r] {
                    if let Some(to) = node[index.edges[r].sink] {
                        graph.add_edge(node[cell].unwrap(), to, ());
                    }
                }
            }
        }
        for members in source_components(&graph) {
            if !waveforms.is_empty() && aux.learned_source_masks.len() < aux.learn_source_masks {
                let mask = waveforms[members[0]];
                let covered = emitter_functions.iter().filter(|&&f| f & !mask == 0)
                    .fold(0,|bits,&f| bits | f);
                if mask & !covered != 0 && aux.learned_source_masks.insert(mask) {
                    let rows = super::bus_power::learn_source_mask(encoding,solver,aux,&index.drivers,mask);
                    tracing::info!(mask, rows, "learned physical source support for a floating waveform at any location");
                    stats.loop_formulas += rows;
                }
            }
            stats.loop_formulas += learn_region(encoding, index, solver, aux, case, &members);
            added += 1;
        }
    }
    if let Some((size, case)) = worst_row {
        let all_cells = (0..cells).collect::<Vec<_>>();
        stats.loop_formulas += rank_region(encoding, index, solver, aux, case, &all_cells);
        aux.grounded_cases |= 1u64 << case;
        tracing::info!(
            case,
            unfounded_cells = size,
            certified_rows = aux.grounded_cases.count_ones(),
            "installed source-path proof for a whole truth row"
        );
    }
    // Feedback is independent of the truth rows. Learn it even when another
    // part of this model has a floating wire, using the snapshot read above.
    let mut attached = vec![Vec::new(); cells];
    for (cell, torch) in torch_of.iter().enumerate() {
        if let Some((_, base)) = torch {
            attached[*base].push(cell);
        }
    }
    // Feedback: a path of active relations from a torch back to its support.
    for (torch_cell, torch) in torch_of.iter().enumerate() {
        let Some((torch_lit, support)) = *torch else {
            continue;
        };
        let mut previous = vec![usize::MAX; cells];
        let mut via = vec![usize::MAX; cells];
        let mut queue = VecDeque::from([torch_cell]);
        previous[torch_cell] = torch_cell;
        let mut found = false;
        'search: while let Some(cell) = queue.pop_front() {
            let mut steps = index.outgoing[cell]
                .iter()
                .filter(|&&relation| active[relation] && !is_cut[relation])
                .map(|&relation| (index.edges[relation].sink, Some(relation)))
                .collect::<Vec<_>>();
            // Passing through another torch: its support powers it.
            steps.extend(attached[cell].iter().map(|&other| (other, None)));
            for (next, relation) in steps {
                if previous[next] != usize::MAX {
                    continue;
                }
                previous[next] = cell;
                via[next] = relation.unwrap_or(usize::MAX);
                if next == support {
                    found = true;
                    break 'search;
                }
                queue.push_back(next);
            }
        }
        if !found {
            continue;
        }
        aux.order_arc(
            encoding,
            index,
            solver,
            support,
            torch_cell,
            Some(torch_lit),
        );
        let mut clause = vec![-torch_lit];
        let mut cell = support;
        while cell != torch_cell {
            if via[cell] == usize::MAX {
                // Entered `cell` as a torch from its support.
                let (lit, _) = torch_of[cell].unwrap();
                aux.order_arc(encoding, index, solver, previous[cell], cell, Some(lit));
                clause.push(-lit);
            } else {
                aux.order_arc(encoding, index, solver, previous[cell], cell, None);
                let edge = &index.edges[via[cell]];
                clause.extend(edge.literals(encoding).map(|lit| -lit));
                clause.extend_from_slice(aux.state_sources(encoding, solver, edge.relation));
            }
            cell = previous[cell];
        }
        solver.add_clause(&clause);
        stats.feedback_cuts += 1;
        added += 1;
    }
    added
}
