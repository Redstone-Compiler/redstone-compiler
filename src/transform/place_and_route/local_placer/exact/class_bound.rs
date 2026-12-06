//! Class-network bound: a Φ-relative block lower bound without geometry
//! (`docs/fast_optimal_xor.md`).
//!
//! Every Φ solution projects onto an abstract network over the signal
//! vocabulary: which (kind, class) pairs occur, which present feeds join
//! them, and which of those feeds the coverage rule uses. Cells of
//! different (kind, class) pairs are different cells, a torch powers only
//! the one block above it, a repeater outputs into one cell and a lever is
//! attached to one block, so the cell count is at least
//!
//! ```text
//! n + Σ_t max(1[T_t], #solid classes above torches of class t)
//!   + Σ_s 1[S_s] + Σ_d 1[D_d] + Σ_r max(1[R_r], #targets of repeaters r).
//! ```
//!
//! The abstract network keeps only consequences of the default-mode rules:
//! a torch carries the complement of its support's class; a present feed
//! into a solid carries a subset of the solid's class and a cover of every
//! on-case uses at most one torch below one representative cell; dust and
//! repeaters carry exactly the class of their contributor (default mode)
//! and a hard block's strong class is the union of its strong sources;
//! dust sits on a solid whose class contains it; contributions of a
//! minimal-key representative are ordered by (Stage, Rank).
//! The minimum of this relaxation is a lower bound on the Φ optimum
//! (same vocabulary, same mode, any box and pins). The argument is in the
//! doc; it is not a Lean theorem.
use std::sync::atomic::AtomicBool;

use super::cnf::Lit;
use super::encode::SignalClass;
use super::solver::{SatSolver, SolveResult, StopSignal};

/// The abstract problem: class truth tables (index 0 is unpowered), each
/// class's complement, the input classes and the observed output classes.
#[derive(Debug, Clone)]
pub(super) struct ClassProblem {
    pub(super) functions: Vec<u64>,
    pub(super) complement: Vec<Option<usize>>,
    pub(super) inputs: Vec<usize>,
    pub(super) outputs: Vec<usize>,
    /// Number of input cases (bits of each function).
    pub(super) cases: usize,
    /// `merged_dust()`: dust is the OR of its sources instead of a copy.
    pub(super) merged: bool,
}

impl ClassProblem {
    pub(super) fn new(
        classes: &[SignalClass],
        inputs: &[usize],
        outputs: &[usize],
        cases: usize,
        merged: bool,
    ) -> Self {
        Self {
            functions: classes.iter().map(|c| c.function).collect(),
            complement: classes.iter().map(|c| c.complement).collect(),
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
            cases,
            merged,
        }
    }
}

/// Minimum of the class-network relaxation and a witness, searching costs
/// `0..=limit`. `None` when no network up to `limit` exists.
pub(super) fn class_bound(problem: &ClassProblem, limit: usize) -> Option<(usize, String)> {
    class_bound_from(problem, 0, limit)
}

/// Every distinct node set of a network with cost at most `k` (levers
/// included), up to `limit` sets; `None` when there are more or the solver
/// stops. Each Φ solution within `k` blocks projects to one of them
/// (`docs/fast_optimal_xor.md` 4.2), so they split the budget-`k` search
/// into cubes (`docs/fast_optimal_class_cnf.md`).
pub(super) fn node_sets(
    problem: &ClassProblem,
    k: usize,
    limit: usize,
) -> Option<Vec<std::collections::BTreeSet<Node>>> {
    let cubes = network_cubes(problem, k, limit, CubeKind::Full)?;
    Some(
        cubes
            .into_iter()
            .map(|c| c.into_iter().filter(|x| x.1).map(|x| x.0).collect())
            .collect(),
    )
}

/// How `network_cubes` splits a budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CubeKind {
    /// Every node literal fixed: one cube per distinct node set.
    Full,
    /// Only torch, dust and repeater node literals fixed (solids free).
    Wires,
    /// Positive literals of one subset-minimal node set; every network
    /// contains a minimal one, so the cubes cover (they may overlap).
    Minimal,
}

/// Cubes over the network node literals that together cover every network
/// of cost at most `k` (levers included). `None` above `limit` cubes.
pub(super) fn network_cubes(
    problem: &ClassProblem,
    k: usize,
    limit: usize,
    kind: CubeKind,
) -> Option<Vec<Vec<(Node, bool)>>> {
    network_cubes_under(problem, k, limit, kind, &[])
}

/// `network_cubes` restricted to networks that agree with `fixed` (a cube
/// to refine). The returned cubes include `fixed`, so they cover exactly
/// the networks of cost at most `k` inside it (track N4,
/// `docs/fast_optimal_xor_closed.md`).
pub(super) fn network_cubes_under(
    problem: &ClassProblem,
    k: usize,
    limit: usize,
    kind: CubeKind,
    fixed: &[(Node, bool)],
) -> Option<Vec<Vec<(Node, bool)>>> {
    let stop = AtomicBool::new(false);
    let signal = StopSignal { stop: &stop, deadline: None, restart: None };
    let n = problem.inputs.len();
    let budget = k.checked_sub(n)?;
    let mut model = Model { solver: SatSolver::new(1), next: 0 };
    let network = encode_network(problem, budget.max(1), &mut model);
    if let Some(&lit) = network.total.get(budget) {
        model.solver.add_clause(&[-lit]);
    }
    for &(x, present) in fixed {
        match network.node.get(&x) {
            Some(&l) => model.solver.add_clause(&[if present { l } else { -l }]),
            None if present => return Some(Vec::new()),
            None => {}
        }
    }
    let mut nodes: Vec<(Node, Lit)> = network
        .node
        .iter()
        .map(|(&x, &l)| (x, l))
        .filter(|(x, _)| kind != CubeKind::Wires || !matches!(x, Node::S(..)))
        .collect();
    nodes.sort();
    let mut cubes = Vec::new();
    loop {
        match model.solver.solve(&[], &signal) {
            SolveResult::Sat => {
                if cubes.len() == limit {
                    return None;
                }
                let mut present: Vec<bool> = nodes.iter().map(|(_, l)| model.solver.value(*l)).collect();
                if kind == CubeKind::Minimal {
                    // Shrink to a subset-minimal node set.
                    for i in 0..nodes.len() {
                        if !present[i] {
                            continue;
                        }
                        let assumptions: Vec<Lit> = nodes
                            .iter()
                            .enumerate()
                            .filter(|&(j, _)| j == i || !present[j])
                            .map(|(_, (_, l))| -*l)
                            .collect();
                        match model.solver.solve(&assumptions, &signal) {
                            SolveResult::Sat => {
                                present = nodes.iter().map(|(_, l)| model.solver.value(*l)).collect();
                            }
                            SolveResult::Unsat => {}
                            SolveResult::Interrupted => return None,
                        }
                    }
                    let block: Vec<Lit> =
                        nodes.iter().zip(&present).filter(|(_, &p)| p).map(|((_, l), _)| -*l).collect();
                    model.solver.add_clause(&block);
                    cubes.push(
                        nodes.iter().zip(&present).filter(|(_, &p)| p).map(|((x, _), _)| (*x, true)).collect(),
                    );
                } else {
                    let block: Vec<Lit> =
                        nodes.iter().zip(&present).map(|((_, l), &p)| if p { -*l } else { *l }).collect();
                    model.solver.add_clause(&block);
                    cubes.push(nodes.iter().zip(&present).map(|((x, _), &p)| (*x, p)).collect());
                }
            }
            SolveResult::Unsat => return Some(cubes),
            SolveResult::Interrupted => return None,
        }
    }
}

/// `max(from, class bound)`: the first cost `k >= from` with a network.
pub(super) fn class_bound_from(
    problem: &ClassProblem,
    from: usize,
    limit: usize,
) -> Option<(usize, String)> {
    let stop = AtomicBool::new(false);
    let signal = StopSignal { stop: &stop, deadline: None, restart: None };
    let n = problem.inputs.len();
    for k in from.max(n)..=limit {
        // A network of cost `k - n` beyond the levers has at most that many
        // nodes, so that many rank levels order it.
        let mut model = Model { solver: SatSolver::new(1), next: 0 };
        let network = encode_network(problem, (k - n).max(1), &mut model);
        let mut assumptions = Vec::new();
        if let Some(&lit) = network.total.get(k - n) {
            assumptions.push(-lit);
        }
        match model.solver.solve(&assumptions, &signal) {
            SolveResult::Sat => {
                let witness = network
                    .names
                    .iter()
                    .filter(|(l, _)| model.solver.value(*l))
                    .map(|(_, n)| n.clone())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Some((k, witness));
            }
            SolveResult::Unsat => continue,
            SolveResult::Interrupted => return None,
        }
    }
    None
}

/// The class-network bound for this solve, when `ExactTuning::class_network_bound`
/// is on and the instance is inside the argument's assumptions
/// (`docs/fast_optimal_xor.md` 4절): the built-in model on the netlist's own
/// vocabulary, every input a lever in the box, whole outputs on dust,
/// repeaters or torches, no dead wires, ordered contributions
/// (`rank_levels > 0` or merged dust, `stage_levels > 0`) and the gate-cycle
/// check. `None` otherwise.
pub(super) fn class_floor(
    netlist: &super::NorNetlist,
    config: &super::ExactPlacerConfig,
) -> Option<usize> {
    if !config.tuning.class_network_bound {
        return None;
    }
    let merged = network_mode(netlist, config)?;
    let problem = ClassProblem::of_netlist(netlist, merged)?;
    // Start at the physical bound (Lean `block_bound_sound`): below it the
    // maximum of the two bounds is the physical one anyway.
    let (n, outputs) = super::block_bound::netlist_outputs(netlist);
    let from = if (1..=6).contains(&n) && !outputs.is_empty() {
        super::block_bound::block_bound(n, &outputs, 8, config.tuning.torch_bound_max_states.max(1)).value
    } else {
        0
    };
    class_bound_from(&problem, from, 64).map(|(k, _)| k)
}

/// `Some(merged)` when the instance is inside the projection argument's
/// assumptions (listed at `class_floor`), whatever the tuning flags.
pub(super) fn network_mode(
    netlist: &super::NorNetlist,
    config: &super::ExactPlacerConfig,
) -> Option<bool> {
    use rsdsl::IValue;
    let param = |name: &str| config.model_params.get(name);
    let truthy = |name: &str| matches!(param(name), Some(IValue::Bool(true)));
    let positive = |name: &str| matches!(param(name), Some(IValue::Int(k)) if *k > 0);
    let merged = truthy("lazy_dust_merge") || positive("case_rank_levels");
    let applies = config.model_file.is_none()
        && netlist.state.is_empty()
        && config.carry.is_none()
        && config.absent_inputs.is_empty()
        && config.observations.is_none()
        && config.output_care.is_empty()
        && !config.project_cared_electrical_rows
        && config.solid_observations.is_empty()
        && config.given_signals.is_empty()
        && config.extra_signal_functions.is_empty()
        && config.signal_functions.is_none()
        && config.tuning.origin_subset_limit == 0
        && !config.allow_unpowered_wires
        && !config.relax_soundness
        && config.tuning.gate_cycle_check
        && config.stage_levels > 0
        && (config.rank_levels > 0 || merged)
        && !truthy("raw_truth_bits")
        && !truthy("graph_mask_power")
        && !truthy("bus_label_equality");
    applies.then_some(merged)
}

impl ClassProblem {
    /// The netlist's own vocabulary (`encode::vocabulary`); `None` when an
    /// output is constant (the encoder then adds a class this one lacks).
    pub(super) fn of_netlist(netlist: &super::NorNetlist, merged: bool) -> Option<Self> {
        let classes = super::encode::vocabulary(netlist);
        let inputs: Vec<usize> = (0..classes.len()).filter(|&i| classes[i].input.is_some()).collect();
        let values = netlist.net_values();
        let mut outputs = Vec::new();
        for (_, net) in &netlist.outputs {
            let f = values[*net]
                .iter()
                .enumerate()
                .fold(0u64, |m, (k, &on)| m | (u64::from(on) << k));
            outputs.push(classes.iter().position(|c| c.function == f && f != 0)?);
        }
        if inputs.is_empty() || outputs.is_empty() {
            return None;
        }
        Some(Self::new(&classes, &inputs, &outputs, 1 << netlist.case_bits(), merged))
    }
}

/// Where the network's clauses go: a stand-alone solver (`class_bound`) or
/// the placement program (`class_cnf`).
pub(super) trait Sink {
    fn fresh(&mut self) -> Lit;
    fn clause(&mut self, clause: &[Lit]);
}

/// The encoded network: node literals, the totalizer of the cost beyond the
/// levers (`total[i]` is implied by "more than `i` cost units").
pub(super) struct Network {
    pub(super) node: std::collections::BTreeMap<Node, Lit>,
    pub(super) total: Vec<Lit>,
    pub(super) names: Vec<(Lit, String)>,
    /// Feed edges into solid nodes: `(kind, source class, solid node,
    /// literal)`, kind `'T'` (torch below), `'R'` (repeater facing), `'D'`
    /// (dust into). None of them carries a rank constraint itself, so a
    /// projection may set each one exactly when some cell of that source
    /// feeds some cell of that solid node (track N5,
    /// `docs/fast_optimal_edge_link.md`).
    pub(super) edges: Vec<(char, usize, (usize, u64), Lit)>,
}

struct Net<'s, S: Sink> {
    sink: &'s mut S,
    names: Vec<(Lit, String)>,
}

impl<S: Sink> Net<'_, S> {
    fn var(&mut self) -> Lit {
        self.sink.fresh()
    }

    fn named(&mut self, name: String) -> Lit {
        let v = self.var();
        self.names.push((v, name));
        v
    }

    fn clause(&mut self, c: &[Lit]) {
        self.sink.clause(c);
    }

    /// Totalizer outputs `o[i]` with "at least i+1 of `lits` true" => `o[i]`.
    fn at_least(&mut self, lits: &[Lit]) -> Vec<Lit> {
        if lits.len() <= 1 {
            return lits.to_vec();
        }
        let (l, r) = lits.split_at(lits.len() / 2);
        let a = self.at_least(l);
        let b = self.at_least(r);
        let out: Vec<Lit> = (0..lits.len()).map(|_| self.var()).collect();
        for i in 0..=a.len() {
            for j in 0..=b.len() {
                if i + j == 0 {
                    continue;
                }
                let mut c = vec![out[i + j - 1]];
                if i > 0 {
                    c.push(-a[i - 1]);
                }
                if j > 0 {
                    c.push(-b[j - 1]);
                }
                self.clause(&c);
            }
        }
        out
    }
}

/// A stand-alone solver for the network alone.
struct Model {
    solver: SatSolver,
    next: Lit,
}

impl Sink for Model {
    fn fresh(&mut self) -> Lit {
        self.next += 1;
        self.next
    }

    fn clause(&mut self, c: &[Lit]) {
        self.solver.add_clause(c);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub(super) enum Node {
    T(usize),
    S(usize, u64),
    D(usize),
    R(usize),
}

pub(super) fn encode_network<S: Sink>(p: &ClassProblem, levels: usize, sink: &mut S) -> Network {
    let mut m = Net { sink, names: Vec::new() };
    let classes = p.functions.len();
    let f = |j: usize| p.functions[j];
    let sub = |x: u64, y: u64| x & !y == 0;
    let is_input = |j: usize| p.inputs.contains(&j);
    let on = |x: u64, k: usize| x >> k & 1 == 1;
    // Masks a solid's strong power can take: unions of classes.
    let mut unions = std::collections::BTreeSet::from([0u64]);
    loop {
        let mut grown = unions.clone();
        for &u in &unions {
            for j in 1..classes {
                grown.insert(u | f(j));
            }
        }
        if grown.len() == unions.len() {
            break;
        }
        unions = grown;
    }
    // Nodes. Solids are keyed by (class, strong mask).
    let mut node = std::collections::BTreeMap::new();
    let mut solids: Vec<(usize, u64)> = Vec::new();
    for j in 0..classes {
        let nonzero = f(j) != 0;
        if nonzero && p.complement[j].is_some() {
            node.insert(Node::T(j), m.named(format!("torch {j}")));
        }
        for &h in &unions {
            if sub(h, f(j)) {
                node.insert(Node::S(j, h), m.named(format!("solid {j} strong {h:b}")));
                solids.push((j, h));
            }
        }
        if nonzero {
            node.insert(Node::D(j), m.named(format!("dust {j}")));
            node.insert(Node::R(j), m.named(format!("repeater {j}")));
        }
    }
    let lit = |n: Node| node.get(&n).copied();
    // Ranks (order encoding): rank(n) >= l for l in 1..levels. A
    // network with at most `levels` nodes has a topological order in
    // `0..levels`.
    let mut rank = std::collections::BTreeMap::new();
    for &n in node.keys() {
        let r: Vec<Lit> = (0..levels).map(|_| m.var()).collect();
        for l in 1..levels {
            m.clause(&[-r[l], r[l - 1]]);
        }
        rank.insert(n, r);
    }
    // `e ⇒ rank(a) < rank(b)`; inputs (`a = None`) have rank 0.
    let before = |m: &mut Net<'_, S>, e: Lit, a: Option<Node>, b: Node| {
        let rb = &rank[&b];
        m.clause(&[-e, rb[0]]);
        if let Some(a) = a {
            let ra = &rank[&a];
            for l in 0..levels {
                if l + 1 < levels {
                    m.clause(&[-e, -ra[l], rb[l + 1]]);
                } else {
                    m.clause(&[-e, -ra[l]]);
                }
            }
        }
    };
    // Torches: a support of the complement class, ordered before.
    for t in 0..classes {
        if let Some(tl) = lit(Node::T(t)) {
            let c = p.complement[t].unwrap();
            let mut options = vec![-tl];
            for &(s, h) in solids.iter().filter(|(s, _)| *s == c) {
                let e = m.var();
                m.clause(&[-e, node[&Node::S(s, h)]]);
                before(&mut m, e, Some(Node::S(s, h)), Node::T(t));
                options.push(e);
            }
            m.clause(&options);
        }
    }
    // Present feeds into solids. Strong sources (torch below, lever
    // attached, repeater facing) are subsets of the strong mask; dust
    // only of the class.
    let mut below = std::collections::HashMap::new(); // (t, solid) -> lit
    let mut attach = std::collections::HashMap::new(); // (i, solid)
    let mut rep_in = std::collections::HashMap::new(); // (r, solid)
    let mut dust_in = std::collections::HashMap::new(); // (d, solid)
    for &(s, h) in &solids {
        let sl = node[&Node::S(s, h)];
        for x in 1..classes {
            if sub(f(x), h) {
                if let Some(tl) = lit(Node::T(x)) {
                    let e = m.named(format!("torch {x} below solid {s}/{h:b}"));
                    m.clause(&[-e, tl]);
                    m.clause(&[-e, sl]);
                    below.insert((x, (s, h)), e);
                }
                if is_input(x) {
                    let e = m.named(format!("lever {x} on solid {s}/{h:b}"));
                    m.clause(&[-e, sl]);
                    attach.insert((x, (s, h)), e);
                }
                let e = m.named(format!("repeater {x} into solid {s}/{h:b}"));
                m.clause(&[-e, node[&Node::R(x)]]);
                m.clause(&[-e, sl]);
                rep_in.insert((x, (s, h)), e);
            }
            if sub(f(x), f(s)) {
                let e = m.named(format!("dust {x} into solid {s}/{h:b}"));
                m.clause(&[-e, node[&Node::D(x)]]);
                m.clause(&[-e, sl]);
                dust_in.insert((x, (s, h)), e);
            }
        }
    }
    for &i in &p.inputs {
        let lits: Vec<Lit> = solids.iter().filter_map(|&sh| attach.get(&(i, sh)).copied()).collect();
        // A lever hangs on exactly one block, which it powers strongly.
        m.clause(&lits);
        for a in 0..lits.len() {
            for b in a + 1..lits.len() {
                m.clause(&[-lits[a], -lits[b]]);
            }
        }
    }
    // One representative cell per solid node: at most one torch below;
    // its strong mask is the union of its strong sources; its class is
    // covered by ordered contributors.
    for &(s, h) in &solids {
        let sl = node[&Node::S(s, h)];
        let mut under = Vec::new();
        let mut strong: Vec<(u64, Lit)> = Vec::new();
        let mut contributors: Vec<(u64, Lit)> = Vec::new();
        for x in 1..classes {
            // The representative's own torch below and repeaters facing
            // it are ordered before it in the gate order (see the doc).
            if let Some(&e) = below.get(&(x, (s, h))) {
                let u = m.var();
                m.clause(&[-u, e]);
                before(&mut m, u, Some(Node::T(x)), Node::S(s, h));
                under.push(u);
                strong.push((f(x), u));
                contributors.push((f(x), u));
            }
            if let Some(&e) = attach.get(&(x, (s, h))) {
                strong.push((f(x), e));
                contributors.push((f(x), e));
            }
            if let Some(&e) = rep_in.get(&(x, (s, h))) {
                let c = m.var();
                m.clause(&[-c, e]);
                before(&mut m, c, Some(Node::R(x)), Node::S(s, h));
                strong.push((f(x), c));
                contributors.push((f(x), c));
            }
            if let Some(&e) = dust_in.get(&(x, (s, h))) {
                let c = m.var();
                m.clause(&[-c, e]);
                before(&mut m, c, Some(Node::D(x)), Node::S(s, h));
                contributors.push((f(x), c));
            }
        }
        for a in 0..under.len() {
            for b in a + 1..under.len() {
                m.clause(&[-under[a], -under[b]]);
            }
        }
        for k in 0..p.cases {
            if on(h, k) {
                let mut c = vec![-sl];
                c.extend(strong.iter().filter(|(x, _)| on(*x, k)).map(|(_, e)| *e));
                m.clause(&c);
            }
            if on(f(s), k) {
                let mut c = vec![-sl];
                c.extend(contributors.iter().filter(|(x, _)| on(*x, k)).map(|(_, e)| *e));
                m.clause(&c);
            }
        }
    }
    let mut rep_dust = std::collections::HashMap::new(); // (r, d)
    for d in 1..classes {
        let dl = node[&Node::D(d)];
        // Supported by a solid whose class contains it.
        let mut supports = vec![-dl];
        supports.extend(
            solids.iter().filter(|(s, _)| sub(f(d), f(*s))).map(|&(s, h)| node[&Node::S(s, h)]),
        );
        m.clause(&supports);
        // Sources: (class mask, node or None for a lever, is a repeater).
        let mut sources: Vec<(u64, Option<Node>, Option<usize>)> = Vec::new();
        for x in 1..classes {
            let exact = x == d;
            if !(if p.merged { sub(f(x), f(d)) } else { exact }) {
                continue;
            }
            if is_input(x) {
                sources.push((f(x), None, None));
            }
            if lit(Node::T(x)).is_some() {
                sources.push((f(x), Some(Node::T(x)), None));
            }
            sources.push((f(x), Some(Node::R(x)), Some(x)));
            if p.merged && !exact {
                sources.push((f(x), Some(Node::D(x)), None));
            }
        }
        for &(s, h) in &solids {
            if h != 0 && (if p.merged { sub(h, f(d)) } else { h == f(d) }) {
                sources.push((h, Some(Node::S(s, h)), None));
            }
        }
        let mut per_case: Vec<Vec<Lit>> = vec![vec![-dl]; p.cases];
        for (mask, src, repeater) in sources {
            let e = m.var();
            if let Some(n) = src {
                m.clause(&[-e, node[&n]]);
            }
            if let Some(r) = repeater {
                rep_dust.insert((r, d), e);
            }
            before(&mut m, e, src, Node::D(d));
            for k in 0..p.cases {
                if on(mask, k) {
                    per_case[k].push(e);
                }
            }
        }
        if p.merged {
            for k in 0..p.cases {
                if on(f(d), k) {
                    m.clause(&per_case[k]);
                }
            }
        } else {
            // Default mode: one contributor of exactly this class.
            let k = (0..p.cases).find(|&k| on(f(d), k)).unwrap();
            m.clause(&per_case[k]);
        }
    }
    // Repeaters copy their input: a solid, dust, torch or lever of the
    // same class (the first of a chain of equal repeaters).
    for r in 1..classes {
        let rl = node[&Node::R(r)];
        let mut options = vec![-rl];
        let mut sources: Vec<Option<Node>> = Vec::new();
        if is_input(r) {
            sources.push(None);
        }
        sources.extend(solids.iter().filter(|(s, _)| *s == r).map(|&(s, h)| Some(Node::S(s, h))));
        sources.push(Some(Node::D(r)));
        if lit(Node::T(r)).is_some() {
            sources.push(Some(Node::T(r)));
        }
        for src in sources {
            let e = m.var();
            if let Some(n) = src {
                m.clause(&[-e, node[&n]]);
            }
            before(&mut m, e, src, Node::R(r));
            options.push(e);
        }
        m.clause(&options);
        let mut supports = vec![-rl];
        supports.extend(solids.iter().map(|&(s, h)| node[&Node::S(s, h)]));
        m.clause(&supports);
    }
    // Outputs on dust, a repeater or a torch.
    for &o in &p.outputs {
        let c: Vec<Lit> = [Node::T(o), Node::D(o), Node::R(o)].into_iter().filter_map(lit).collect();
        m.clause(&c);
    }
    // Cost: one per node; a torch class powering several solid nodes
    // from below needs that many torches; a repeater class with several
    // targets needs that many repeaters.
    let mut cost: Vec<Lit> = node.values().copied().collect();
    for t in 1..classes {
        let targets: Vec<Lit> = solids.iter().filter_map(|&sh| below.get(&(t, sh)).copied()).collect();
        if targets.len() > 1 {
            let counts = m.at_least(&targets);
            cost.extend(counts.into_iter().skip(1));
        }
    }
    for r in 1..classes {
        let mut targets: Vec<Lit> = solids.iter().filter_map(|&sh| rep_in.get(&(r, sh)).copied()).collect();
        targets.extend((1..classes).filter_map(|d| rep_dust.get(&(r, d)).copied()));
        if targets.len() > 1 {
            let counts = m.at_least(&targets);
            cost.extend(counts.into_iter().skip(1));
        }
    }
    let total = m.at_least(&cost);
    let names = m.names;
    let mut edges = Vec::new();
    for (kind, map) in [('T', &below), ('R', &rep_in), ('D', &dust_in)] {
        let mut list: Vec<_> = map.iter().map(|(&(x, sh), &e)| (kind, x, sh, e)).collect();
        list.sort();
        edges.extend(list);
    }
    Network { node, total, names, edges }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::logic::LogicGraph;
    use crate::transform::place_and_route::local_placer::exact::netlist::NorNetlist;

    pub(in super::super) fn problem(assignments: &[(&str, &str)], merged: bool) -> ClassProblem {
        let logic = LogicGraph::from_assignments(
            assignments.iter().map(|(n, e)| (n.to_string(), e.to_string())),
        )
        .unwrap()
        .prepare_place()
        .unwrap();
        let netlist = NorNetlist::from_logic_graph(&logic).unwrap();
        problem_of(&netlist, merged)
    }

    pub(in super::super) fn problem_of(netlist: &NorNetlist, merged: bool) -> ClassProblem {
        ClassProblem::of_netlist(netlist, merged).unwrap()
    }

    /// Values on the small instances whose Φ optima are known
    /// (`docs/block_lower_bound.md` 3절): the bound never exceeds them.
    #[test]
    fn class_bound_below_known_optima() {
        for (assignments, merged, optimum) in [
            (vec![("out", "~a")], false, 3),
            (vec![("out", "~(a|b)")], false, 4),
            (vec![("out", "a|b")], false, 4),
            (vec![("out", "a&b")], false, 9),
            (vec![("out", "~(a&b)")], false, 9),
            (vec![("out", "a&b")], true, 9),
            (vec![("out", "~(a&b)")], true, 8),
        ] {
            let p = problem(&assignments, merged);
            let (bound, witness) = class_bound(&p, 40).unwrap();
            println!("CLASSBOUND {assignments:?} merged={merged} bound={bound} optimum={optimum} [{witness}]");
            assert!(bound <= optimum, "{assignments:?} merged={merged}: {bound} > {optimum}");
        }
    }

    /// Bound values on the B-tier instances (no known optimum to compare).
    #[test]
    #[ignore = "measurement"]
    fn class_bound_values() {
        for (name, assignments) in [
            ("xor2", vec![("out", "a^b")]),
            ("xnor2", vec![("out", "~(a^b)")]),
            ("half_adder", vec![("s", "a^b"), ("c", "a&b")]),
            ("mux", vec![("out", "(a&~s)|(b&s)")]),
            ("and3", vec![("out", "a&b&c")]),
            ("maj3", vec![("out", "(a&b)|(a&c)|(b&c)")]),
        ] {
            for merged in [false, true] {
                let p = problem(&assignments, merged);
                let started = std::time::Instant::now();
                let found = class_bound(&p, 40);
                println!(
                    "CLASSBOUND {name} merged={merged} {:?} ({:.3}s)",
                    found,
                    started.elapsed().as_secs_f64()
                );
            }
        }
    }
}
