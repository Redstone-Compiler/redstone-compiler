//! Class-level layer in the placement CNF (track N3,
//! `docs/fast_optimal_class_cnf.md`).
//!
//! The class-network bound (`class_bound.rs`) is a separate SAT problem over
//! abstract nodes: (torch, class), (dust, class), (repeater, class) and
//! (solid, class, strong mask). This module puts the same network into the
//! placement program and ties every node literal to the cells:
//!
//! ```text
//! N_x  <->  OR_c  [cell c realizes node x]
//! ```
//!
//! and ties the network's cost to the block objective: "network cost beyond
//! the levers >= j + 1" implies "blocks >= n + j + 1". The network's edge
//! and rank variables stay free (existential). Every Φ solution extends to
//! the new variables by the projection of `docs/fast_optimal_xor.md` 4.2
//! (node = what the cells realize, edges and ranks from a minimal-key
//! representative), so the layer removes no placement: it is implied, not a
//! dominance constraint. That extension is the same argument as the
//! class-network bound's soundness (argued, its local facts proved in
//! `ClassNetwork.lean`; the definitional link itself is proved there as
//! `node_link_sound`).
use super::class_bound::{encode_network, ClassProblem, Network, Node, Sink};
use super::cnf::Lit;
use super::encode::{Encoding, SinkKind, SourceKind};
use super::netlist::NorNetlist;
use super::ExactPlacerConfig;
use rsdsl::formula::ClauseSink;

/// What the layer added (for the harness).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ClassCnfStats {
    pub(crate) nodes: usize,
    pub(crate) clauses: usize,
    pub(crate) variables: usize,
    /// Rank levels of the embedded network.
    pub(crate) levels: usize,
}

struct ProgramSink<'p> {
    program: &'p mut rsdsl::Program,
    clauses: usize,
}

impl Sink for ProgramSink<'_> {
    fn fresh(&mut self) -> Lit {
        ClauseSink::fresh(self.program)
    }

    fn clause(&mut self, clause: &[Lit]) {
        self.clauses += 1;
        ClauseSink::add(self.program, clause);
    }
}

/// Conjunction of grounded literals, `None` when one is constant false
/// (`-1` in the encoding's tables). `1` is constant true.
fn conj(program: &mut rsdsl::Program, lits: &[Lit]) -> Option<Lit> {
    if lits.contains(&-1) {
        return None;
    }
    let lits: Vec<Lit> = lits.iter().copied().filter(|&l| l != 1).collect();
    match lits.len() {
        0 => Some(1),
        1 => Some(lits[0]),
        _ => Some(program.all_literal(&lits)),
    }
}

fn disj(program: &mut rsdsl::Program, lits: &[Lit]) -> Option<Lit> {
    if lits.contains(&1) {
        return Some(1);
    }
    let lits: Vec<Lit> = lits.iter().copied().filter(|&l| l != -1).collect();
    match lits.len() {
        0 => None,
        1 => Some(lits[0]),
        _ => Some(program.any_literal(&lits)),
    }
}

/// The tuning's `(kind, class, mask)` form of a node.
pub(super) fn node_of((kind, class, mask): (char, usize, u64)) -> Node {
    match kind {
        'T' => Node::T(class),
        'S' => Node::S(class, mask),
        'D' => Node::D(class),
        'R' => Node::R(class),
        other => panic!("unknown node kind {other}"),
    }
}

/// The inverse of `node_of`.
pub(super) fn node_key(x: Node) -> (char, usize, u64) {
    match x {
        Node::T(j) => ('T', j, 0),
        Node::S(j, h) => ('S', j, h),
        Node::D(j) => ('D', j, 0),
        Node::R(j) => ('R', j, 0),
    }
}

/// Adds the layer when `tuning.class_cnf` is on and the instance is inside
/// the projection argument's assumptions (`class_bound::network_mode`), the
/// encoding's vocabulary is the netlist's own and the objective (or the
/// budget) counts blocks with unit weight. Returns `None` when skipped.
pub(super) fn encode(
    netlist: &NorNetlist,
    config: &ExactPlacerConfig,
    encoding: &Encoding,
    program: &mut rsdsl::Program,
) -> Option<ClassCnfStats> {
    let merged = super::class_bound::network_mode(netlist, config)?;
    let problem = ClassProblem::of_netlist(netlist, merged)?;
    // The node literals index the encoding's classes by the problem's
    // indices: both come from `encode::vocabulary`.
    if encoding.classes.len() != problem.functions.len()
        || encoding.classes.iter().zip(&problem.functions).any(|(c, &f)| c.function != f)
    {
        return None;
    }
    let unit_blocks = super::block_bound::block_weight(config) == 1
        && ["repeater_cost", "torch_cost"].iter().all(|name| {
            matches!(config.model_params.get(*name), None | Some(rsdsl::IValue::Int(0)))
        });
    if !unit_blocks {
        return None;
    }
    let cells = encoding.geometry.len();
    let n = problem.inputs.len();
    // Present nodes need distinct cells besides the levers, so a network of
    // any Φ solution has at most `cells - n` nodes and orders in that many
    // rank levels; a budget lowers it.
    let mut levels = cells.saturating_sub(n).max(1);
    if let Some(budget) = config.max_blocks {
        levels = levels.min(budget.saturating_sub(n).max(1));
    }
    if config.tuning.class_cnf_levels > 0 {
        levels = levels.min(config.tuning.class_cnf_levels);
    }
    let vars_before = program.num_vars();
    let mut sink = ProgramSink { program, clauses: 0 };
    let Network { node, total, edges, .. } = encode_network(&problem, levels, &mut sink);
    let mut clauses = sink.clauses;
    let program = sink.program;
    let mut add = |program: &mut rsdsl::Program, clause: &[Lit]| {
        if clause.contains(&1) {
            return;
        }
        let clause: Vec<Lit> = clause.iter().copied().filter(|&l| l != -1).collect();
        clauses += 1;
        ClauseSink::add(program, &clause);
    };
    // Strong power of each solid per case: a present torch below, repeater
    // facing it or lever attached, powered in that case (rsdsl `Strong`).
    let mut strong_sources: Vec<Vec<usize>> = vec![Vec::new(); cells];
    for (i, e) in encoding.relations.iter().enumerate() {
        if e.sink_kind == SinkKind::Solid
            && matches!(e.source_kind, SourceKind::Torch | SourceKind::Repeater | SourceKind::Switch)
        {
            strong_sources[e.sink].push(i);
        }
    }
    let mut realized: std::collections::BTreeMap<Node, Vec<Lit>> = Default::default();
    // Per cell: the literal "cell c realizes node x" (absent: impossible).
    let mut cell_real: Vec<std::collections::BTreeMap<Node, Lit>> = vec![Default::default(); cells];
    for c in 0..cells {
        let class = &encoding.class_lits[c];
        let torch = disj(program, &encoding.torch[c]);
        let repeater = disj(program, &encoding.repeater[c]);
        let strong: Vec<Option<Lit>> = (0..problem.cases)
            .map(|k| {
                let terms: Vec<Lit> = strong_sources[c]
                    .iter()
                    .filter_map(|&i| {
                        let e = &encoding.relations[i];
                        conj(program, &[e.lit, encoding.values[e.source][k]])
                    })
                    .collect();
                disj(program, &terms)
            })
            .collect();
        for (&key, _) in &node {
            let lit = match key {
                Node::T(j) => torch.and_then(|t| conj(program, &[t, class[j]])),
                Node::D(j) => conj(program, &[encoding.dust[c], class[j]]),
                Node::R(j) => repeater.and_then(|r| conj(program, &[r, class[j]])),
                Node::S(j, h) => {
                    let mut lits = vec![encoding.solid[c], class[j]];
                    let mut possible = true;
                    for (k, s) in strong.iter().enumerate() {
                        match (h >> k & 1 == 1, s) {
                            (true, None) => possible = false,
                            (true, Some(s)) => lits.push(*s),
                            (false, Some(s)) => lits.push(-*s),
                            (false, None) => {}
                        }
                    }
                    if possible {
                        conj(program, &lits)
                    } else {
                        None
                    }
                }
            };
            if let Some(lit) = lit {
                realized.entry(key).or_default().push(lit);
                cell_real[c].insert(key, lit);
            }
        }
    }
    // N_x <-> OR of the cells realizing x.
    for (&key, &lit) in &node {
        let cells_of = realized.get(&key).cloned().unwrap_or_default();
        for &c in &cells_of {
            add(program, &[-c, lit]);
        }
        let mut back = vec![-lit];
        back.extend(cells_of);
        add(program, &back);
    }
    // Edge link (`tuning.class_cnf_edges`): a real feed from a cell
    // realizing source node X into a cell realizing solid node S forces the
    // network edge (X, S). Implied by the projection that sets each edge
    // exactly when such a feed exists (`docs/fast_optimal_edge_link.md`).
    if config.tuning.class_cnf_edges {
        // fed[(kind, class, sink cell)] = OR over relations into the cell
        // of (feed literal AND source cell realizes that node).
        let mut fed: std::collections::BTreeMap<(char, usize, usize), Vec<Lit>> = Default::default();
        for e in &encoding.relations {
            if e.sink_kind != SinkKind::Solid {
                continue;
            }
            let kind = match e.source_kind {
                SourceKind::Torch => 'T',
                SourceKind::Repeater => 'R',
                SourceKind::Dust => 'D',
                _ => continue,
            };
            for (&x, &real) in &cell_real[e.source] {
                let class = match (kind, x) {
                    ('T', Node::T(j)) | ('R', Node::R(j)) | ('D', Node::D(j)) => j,
                    _ => continue,
                };
                if let Some(both) = conj(program, &[e.lit, real]) {
                    fed.entry((kind, class, e.sink)).or_default().push(both);
                }
            }
        }
        let mut fed_lit: std::collections::BTreeMap<(char, usize, usize), Lit> = Default::default();
        for (key, lits) in fed {
            if let Some(l) = disj(program, &lits) {
                fed_lit.insert(key, l);
            }
        }
        for &(kind, x, (s, h), edge) in &edges {
            for c in 0..cells {
                let (Some(&f), Some(&real)) = (fed_lit.get(&(kind, x, c)), cell_real[c].get(&Node::S(s, h))) else {
                    continue;
                };
                add(program, &[-f, -real, edge]);
            }
        }
    }
    // A cube of node literals (a split of the search, not implied).
    if let Some(cube) = &config.tuning.class_cnf_cube {
        for &(kind, class, mask, present) in cube {
            match node.get(&node_of((kind, class, mask))) {
                Some(&lit) => add(program, &[if present { lit } else { -lit }]),
                None if present => add(program, &[]),
                None => {}
            }
        }
    }
    // Cost link: network cost (beyond the levers) >= j + 1 implies
    // blocks >= n + j + 1.
    if let Some(objective) = &encoding.objective {
        if objective.objective.offset == 0 {
            for (j, &t) in total.iter().enumerate() {
                if let Some(&b) = objective.at_least.get(n + j) {
                    add(program, &[-t, b]);
                }
            }
        }
    }
    if let Some(budget) = config.max_blocks {
        match budget.checked_sub(n) {
            Some(j) => {
                if let Some(&t) = total.get(j) {
                    add(program, &[-t]);
                }
            }
            None => add(program, &[]),
        }
    }
    Some(ClassCnfStats {
        nodes: node.len(),
        clauses,
        variables: (program.num_vars() - vars_before) as usize,
        levels,
    })
}
