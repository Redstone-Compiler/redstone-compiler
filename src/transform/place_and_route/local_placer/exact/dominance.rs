//! Optimality-preserving (dominance) constraints: unlike `proven_pruning.rs`
//! they remove layouts, but every removed layout is dominated by a kept one
//! with no more blocks, so the fewest blocks and every "no layout within the
//! budget" proof stay the same.
//!
//! Lean: `formal/RedstoneFormal/Domain/Dominance.lean` (abstract descent and
//! lex-leader lemmas, translation invariance and isolated-solid removal on
//! the physical semantics S0). What is proved, assumed and measured for each
//! family: `docs/exact_dominance.md`.
use super::cnf::Lit;
use super::encode::{Encoding, CARDINALS, TORCH_ATTACH};
use super::netlist::{NetDriver, NetId, NorNetlist};
use super::ExactPlacerConfig;
use crate::world::block::Direction;
use crate::world::position::DimSize;

/// Which dominance families to add. All off by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dominance {
    /// D1: a solid block has a non-solid, non-air neighbour (a solid whose
    /// six neighbours are all air or solid can be removed;
    /// `isolated_solid_settled_iff`).
    pub isolated_solids: bool,
    /// D1′: a solid block is read: dust next to it, a torch or lever hanging
    /// on it, a repeater taking its input from it, or a block above that
    /// needs its support (`unread_solid_settled_iff`). Implies D1.
    pub unread_solids: bool,
    /// D2: the layout touches the floor, an x face and a y face
    /// (`z = 0`, `x ∈ {0, dx-1}`, `y ∈ {0, dy-1}`); otherwise it can be
    /// shifted (`settled_translate_iff`). Free instances only.
    pub anchor: bool,
    /// D3: for two inputs that a netlist automorphism swaps, the first cell
    /// holding a lever of either carries the first input (lex-leader of
    /// the swap; `lex_leader_preserving`). Free instances only.
    pub input_swap: bool,
}

impl Dominance {
    pub fn all() -> Self {
        Self { isolated_solids: false, unread_solids: true, anchor: true, input_swap: true }
    }

    pub fn any(&self) -> bool {
        self.isolated_solids || self.unread_solids || self.anchor || self.input_swap
    }
}

/// An instance whose rules do not depend on where in the box a layout sits,
/// beyond the default input sites (`encode::default_input_sites`): nothing
/// is fixed, given or blocked, sites are the defaults. The same condition
/// as the mirror rule's (`dsl::mirror_tuples`).
pub(super) fn free_instance(config: &ExactPlacerConfig) -> bool {
    config.model_params.get("graph_scope") != Some(&rsdsl::IValue::Bool(true))
        && config.input_sites.is_empty()
        && config.output_sites.is_empty()
        && config.observations.is_none()
        && config.fixed_cells.is_empty()
        && config.given_signals.is_empty()
        && config.blocked.is_empty()
        && config.carry.is_none()
        && config.driving_outputs.is_empty()
}

const SIX: [Direction; 6] = [
    Direction::East,
    Direction::West,
    Direction::South,
    Direction::North,
    Direction::Top,
    Direction::Bottom,
];

fn opposite(d: Direction) -> Direction {
    match d {
        Direction::East => Direction::West,
        Direction::West => Direction::East,
        Direction::North => Direction::South,
        Direction::South => Direction::North,
        Direction::Top => Direction::Bottom,
        Direction::Bottom => Direction::Top,
        other => other,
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

/// Literals that say "cell `c` holds a component" (dust, torch, repeater,
/// lever): the blocks that read or are read through a neighbouring solid.
fn component_lits(encoding: &Encoding, c: usize) -> Vec<Lit> {
    let mut lits = vec![encoding.dust[c]];
    lits.extend(encoding.torch[c].iter().copied());
    lits.extend(encoding.repeater[c].iter().copied());
    lits.extend(encoding.switches.iter().filter(|s| s.cell == c).map(|s| s.lit));
    lits.retain(|&l| l != -1);
    lits
}

/// Pairs of input nets `(a, b)` that some netlist automorphism swaps while
/// fixing every output, with `a` the earlier input (case bit).
pub(super) fn swappable_inputs(netlist: &NorNetlist) -> Vec<(NetId, NetId)> {
    if !netlist.state.is_empty() {
        return Vec::new();
    }
    let names = netlist.input_names();
    let values = netlist.net_values();
    let cases = values.first().map_or(0, |v| v.len());
    let mut pairs = Vec::new();
    for i in 0..names.len() {
        for j in i + 1..names.len() {
            let swap_case = |k: usize| {
                let (bi, bj) = ((k >> i) & 1, (k >> j) & 1);
                (k & !(1 << i) & !(1 << j)) | (bj << i) | (bi << j)
            };
            // Each net's image: the net of the same kind whose table is the
            // permuted table. Ambiguous or missing images: no automorphism.
            let permuted = |n: usize| (0..cases).map(|k| values[n][swap_case(k)]).collect::<Vec<_>>();
            let kind = |n: usize| match &netlist.nets[n].driver {
                NetDriver::Input(_) => 0,
                NetDriver::Gate => 1,
                NetDriver::Or => 2,
            };
            let mut image = vec![usize::MAX; netlist.nets.len()];
            let mut ok = true;
            for n in 0..netlist.nets.len() {
                let target = permuted(n);
                let found = (0..netlist.nets.len())
                    .filter(|&m| kind(m) == kind(n) && values[m] == target)
                    .collect::<Vec<_>>();
                if found.len() != 1 {
                    ok = false;
                    break;
                }
                image[n] = found[0];
            }
            if !ok {
                continue;
            }
            let a = netlist.input_net(&names[i]).unwrap();
            let b = netlist.input_net(&names[j]).unwrap();
            let mut seen = vec![false; image.len()];
            for &m in &image {
                ok &= !std::mem::replace(&mut seen[m], true);
            }
            ok &= image[a] == b && image[b] == a;
            ok &= netlist.outputs.iter().all(|&(_, o)| image[o] == o);
            for (n, net) in netlist.nets.iter().enumerate() {
                let mut mapped = net.gate_inputs.iter().map(|&g| image[g]).collect::<Vec<_>>();
                let mut target = netlist.nets[image[n]].gate_inputs.clone();
                mapped.sort_unstable();
                target.sort_unstable();
                ok &= mapped == target;
            }
            if ok {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// Emits the selected families; returns how many clauses each added.
pub(super) fn encode(
    dominance: Dominance,
    config: &ExactPlacerConfig,
    netlist: &NorNetlist,
    encoding: &Encoding,
    program: &mut rsdsl::Program,
) -> [usize; 4] {
    let geometry = &encoding.geometry;
    let mut counts = [0; 4];
    let free = free_instance(config);

    // D1: Solid(c) ⇒ ∨_{n ∈ N6(c)} Component(n). A solid with fixed or
    // given cells nearby is still removable; the clause is local, so it is
    // emitted in every instance whose solid cells are free to change.
    // An observation on a solid block (carry out, `solid_observations`) is
    // read by the contract, not by a neighbour: skip D1 there.
    if dominance.isolated_solids && config.solid_observations.is_empty() && config.carry.is_none() {
        for c in 0..geometry.len() {
            if encoding.solid[c] == -1 || config.fixed_cells.contains_key(&geometry.position(c)) {
                continue;
            }
            let mut clause = vec![-encoding.solid[c]];
            for d in SIX {
                if let Some(n) = geometry.step(c, d) {
                    clause.extend(component_lits(encoding, n));
                }
            }
            counts[0] += add(program, &clause, "D1 고립된 고체 금지");
        }
    }

    // D1′: Solid(c) ⇒ some reader of c: dust in N6(c); a torch or lever
    // attached to c; a repeater whose input cell is c; a repeater, floor
    // torch or floor lever on top of c (support). Dust on top is in N6(c).
    if dominance.unread_solids && config.solid_observations.is_empty() && config.carry.is_none() {
        for c in 0..geometry.len() {
            if encoding.solid[c] == -1 || config.fixed_cells.contains_key(&geometry.position(c)) {
                continue;
            }
            let mut clause = vec![-encoding.solid[c]];
            for d in SIX {
                if let Some(n) = geometry.step(c, d) {
                    clause.push(encoding.dust[n]);
                }
            }
            for (i, &a) in TORCH_ATTACH.iter().enumerate() {
                if let Some(t) = geometry.step(c, opposite(a)) {
                    clause.push(encoding.torch[t][i]);
                }
            }
            for (i, &d) in CARDINALS.iter().enumerate() {
                if let Some(r) = geometry.step(c, opposite(d)) {
                    clause.push(encoding.repeater[r][i]);
                }
            }
            clause.extend(
                encoding
                    .switches
                    .iter()
                    .filter(|s| geometry.step(s.cell, s.attach) == Some(c))
                    .map(|s| s.lit),
            );
            if let Some(up) = geometry.step(c, Direction::Top) {
                clause.extend(encoding.repeater[up].iter().copied());
            }
            clause.retain(|&l| l != -1);
            counts[1] += add(program, &clause, "D1′ 읽히지 않는 고체 금지");
        }
    }

    // D2: some non-air cell on the floor; on an x face or an x-axis
    // repeater next to one; likewise for y. Without a repeater whose input
    // or output cell lies on the low face, a layout off both faces shifts
    // one cell toward the low face and stays inside the box (the model
    // keeps a repeater's input and output cells in the box). Both repeater
    // columns are listed so the clause is mirror invariant.
    if dominance.anchor && free {
        let DimSize(dx, dy, dz) = config.dim;
        let mut clauses: Vec<Vec<Lit>> = Vec::new();
        if dz > 1 {
            clauses.push(
                (0..geometry.len())
                    .filter(|&c| geometry.position(c).2 == 0)
                    .map(|c| -encoding.air[c])
                    .collect(),
            );
        }
        // (axis, extent): the x faces read `position.0`, the y faces `.1`.
        for (axis, extent) in [(0, dx), (1, dy)] {
            if extent <= 2 {
                continue;
            }
            let coord = |c: usize| {
                let p = geometry.position(c);
                if axis == 0 { p.0 } else { p.1 }
            };
            let mut clause = (0..geometry.len())
                .filter(|&c| coord(c) == 0 || coord(c) + 1 == extent)
                .map(|c| -encoding.air[c])
                .collect::<Vec<_>>();
            // Repeater lits are ordered as `CARDINALS` (East, West, South, North).
            let along = if axis == 0 { [0, 1] } else { [2, 3] };
            for c in 0..geometry.len() {
                if coord(c) == 1 || coord(c) + 2 == extent {
                    clause.extend(along.iter().map(|&i| encoding.repeater[c][i]));
                }
            }
            clauses.push(clause);
        }
        for clause in clauses {
            counts[2] += add(program, &clause, "D2 평행 이동 앵커");
        }
    }

    // D3: for each swappable pair (a, b): a lever of b at cell c ⇒ a lever of
    // a at some cell before c.
    if dominance.input_swap && free {
        for (a, b) in swappable_inputs(netlist) {
            for sb in encoding.switches.iter().filter(|s| s.net == b && s.lit != -1) {
                let mut clause = vec![-sb.lit];
                clause.extend(
                    encoding
                        .switches
                        .iter()
                        .filter(|s| s.net == a && s.cell < sb.cell)
                        .map(|s| s.lit),
                );
                counts[3] += add(program, &clause, "D3 입력 교환 lex-leader");
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    //! Optimality checks: with each family on, every kept layout is a layout
    //! of the unconstrained model and the fewest blocks is unchanged; and the
    //! maps behind each family (remove an isolated solid, shift, swap two
    //! inputs) keep the unconstrained model's layout set closed, measured by
    //! exhaustive enumeration in small boxes.
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use super::{swappable_inputs, Dominance, SIX};
    use crate::graph::logic::LogicGraph;
    use crate::transform::place_and_route::local_placer::exact::encode::{CellKind, Encoding};
    use crate::transform::place_and_route::local_placer::exact::netlist::NetId;
    use crate::transform::place_and_route::local_placer::exact::solver::{
        SatSolver, SolveResult, StopSignal,
    };
    use crate::transform::place_and_route::local_placer::exact::verify::decode_kinds;
    use crate::transform::place_and_route::local_placer::exact::{
        ExactLocalPlacer, ExactOutcome, ExactPlacerConfig,
    };
    use crate::world::block::Direction;
    use crate::world::position::{DimSize, Position};

    /// A layout: every non-air cell with its kind and, for a lever, its input.
    type Layout = BTreeMap<(usize, usize, usize), (CellKind, Option<NetId>)>;

    fn placer(expr: &str) -> ExactLocalPlacer {
        let graph = LogicGraph::from_assignments([("out".to_owned(), expr.to_owned())])
            .unwrap()
            .prepare_place()
            .unwrap();
        ExactLocalPlacer::new(&graph).unwrap()
    }

    fn layouts(placer: &ExactLocalPlacer, config: &ExactPlacerConfig, cap: usize) -> (BTreeSet<Layout>, [usize; 4]) {
        let encoding = Encoding::build(placer.netlist(), config).unwrap();
        let mut solver = SatSolver::new(1);
        solver.add_cnf(&encoding.cnf);
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: Some(Instant::now() + Duration::from_secs(600)),
            restart: None,
        };
        let mut found = BTreeSet::new();
        loop {
            match solver.solve(&[], &signal) {
                SolveResult::Sat => {
                    let (kinds, mut lits) = decode_kinds(&encoding, &solver);
                    let mut layout = Layout::new();
                    for (c, kind) in kinds.into_iter().enumerate() {
                        if kind == CellKind::Air {
                            continue;
                        }
                        let net = encoding
                            .switches
                            .iter()
                            .find(|s| s.cell == c && solver.value(s.lit))
                            .map(|s| s.net);
                        if net.is_some() {
                            // Block the lever's input too, not only its kind.
                            let lit = encoding.switches.iter().find(|s| s.cell == c && solver.value(s.lit)).unwrap().lit;
                            lits.push(lit);
                        }
                        let p = encoding.geometry.position(c);
                        layout.insert((p.0, p.1, p.2), (kind, net));
                    }
                    found.insert(layout);
                    assert!(found.len() <= cap, "more than {cap} layouts");
                    lits.sort_unstable();
                    lits.dedup();
                    solver.add_clause(&lits.iter().map(|l| -l).collect::<Vec<_>>());
                }
                SolveResult::Unsat => return (found, encoding.dominance_clauses),
                other => panic!("enumeration did not finish: {other:?}"),
            }
        }
    }

    fn is_component(kind: CellKind) -> bool {
        !matches!(kind, CellKind::Air | CellKind::Solid)
    }

    fn neighbour(dim: DimSize, (x, y, z): (usize, usize, usize), d: Direction) -> Option<(usize, usize, usize)> {
        let p = Position(x, y, z).walk(d)?;
        dim.bound_on(p).then_some((p.0, p.1, p.2))
    }

    /// The layout without its isolated solids, if it has any.
    fn without_isolated_solids(dim: DimSize, layout: &Layout) -> Option<Layout> {
        let isolated = layout
            .iter()
            .filter(|(_, (k, _))| *k == CellKind::Solid)
            .map(|(&p, _)| p)
            .filter(|&p| {
                SIX.iter().all(|&d| {
                    neighbour(dim, p, d).and_then(|n| layout.get(&n)).is_none_or(|(k, _)| !is_component(*k))
                })
            })
            .collect::<Vec<_>>();
        if isolated.is_empty() {
            return None;
        }
        let mut out = layout.clone();
        for p in isolated {
            out.remove(&p);
        }
        Some(out)
    }

    /// The layout without its unread solids (dominance D1′), if it has any.
    fn without_unread_solids(dim: DimSize, layout: &Layout) -> Option<Layout> {
        let at = |p: (usize, usize, usize)| layout.get(&p).map(|(k, _)| *k);
        let unread = layout
            .iter()
            .filter(|(_, (k, _))| *k == CellKind::Solid)
            .map(|(&p, _)| p)
            .filter(|&p| {
                let reads = SIX.iter().any(|&d| {
                    let Some(n) = neighbour(dim, p, d) else { return false };
                    match at(n) {
                        Some(CellKind::Dust) => true,
                        // Hanging on p, or taking its input from p.
                        Some(CellKind::Torch(a) | CellKind::Switch(a) | CellKind::Repeater(a)) => {
                            neighbour(dim, n, a) == Some(p)
                        }
                        _ => false,
                    }
                });
                let supports = neighbour(dim, p, Direction::Top)
                    .is_some_and(|u| matches!(at(u), Some(CellKind::Repeater(_))));
                !reads && !supports
            })
            .collect::<Vec<_>>();
        if unread.is_empty() {
            return None;
        }
        let mut out = layout.clone();
        for p in unread {
            out.remove(&p);
        }
        Some(out)
    }

    /// The layout shifted one cell toward the origin along an axis whose
    /// anchor (dominance D2) it violates.
    fn shifted(dim: DimSize, layout: &Layout) -> Option<Layout> {
        let DimSize(dx, dy, dz) = dim;
        let touches = |f: &dyn Fn(&(usize, usize, usize)) -> bool| layout.keys().any(f);
        let edge_repeater = |axis: usize, extent: usize| {
            layout.iter().any(|(p, (k, _))| {
                let at = if axis == 0 { p.0 } else { p.1 };
                let along = match k {
                    CellKind::Repeater(Direction::East | Direction::West) => axis == 0,
                    CellKind::Repeater(Direction::South | Direction::North) => axis == 1,
                    _ => false,
                };
                along && (at == 1 || at + 2 == extent)
            })
        };
        let shift: (usize, usize, usize) = if dz > 1 && !touches(&|p| p.2 == 0) {
            (0, 0, 1)
        } else if dx > 2 && !touches(&|p| p.0 == 0 || p.0 + 1 == dx) && !edge_repeater(0, dx) {
            (1, 0, 0)
        } else if dy > 2 && !touches(&|p| p.1 == 0 || p.1 + 1 == dy) && !edge_repeater(1, dy) {
            (0, 1, 0)
        } else {
            return None;
        };
        Some(
            layout
                .iter()
                .map(|(&(x, y, z), &v)| ((x - shift.0, y - shift.1, z - shift.2), v))
                .collect(),
        )
    }

    fn swapped(layout: &Layout, a: NetId, b: NetId) -> Layout {
        layout
            .iter()
            .map(|(&p, &(k, n))| {
                let n = n.map(|n| if n == a { b } else if n == b { a } else { n });
                (p, (k, n))
            })
            .collect()
    }

    fn cost(layout: &Layout) -> usize {
        layout.len()
    }

    fn families() -> [(&'static str, Dominance); 5] {
        let none = Dominance::default();
        [
            ("D1", Dominance { isolated_solids: true, ..none }),
            ("D1b", Dominance { unread_solids: true, ..none }),
            ("D2", Dominance { anchor: true, ..none }),
            ("D3", Dominance { input_swap: true, ..none }),
            ("all", Dominance::all()),
        ]
    }

    /// Exhaustive check in small boxes, free pins. `S` is the model without
    /// the mirror rule; each family is checked with the mirror rule on (the
    /// default), so the composition with the existing lex-leader is covered.
    #[test]
    fn dominance_keeps_the_optimum_exhaustively() {
        let mut exercised = [0; 4];
        for (name, expr, dim) in [
            ("inverter", "~a", DimSize(1, 3, 2)),
            ("inverter", "~a", DimSize(2, 3, 2)),
            ("inverter", "~a", DimSize(1, 4, 3)),
            ("nor", "~(a|b)", DimSize(1, 4, 2)),
            ("or", "a|b", DimSize(1, 4, 2)),
            ("nor", "~(a|b)", DimSize(2, 3, 2)),
            ("or", "a|b", DimSize(1, 5, 2)),
            ("and", "a&b", DimSize(1, 6, 2)),
            ("nand", "~(a&b)", DimSize(1, 6, 2)),
            ("xor_infeasible", "a^b", DimSize(1, 4, 2)),
        ] {
            let placer = placer(expr);
            let mut base = ExactPlacerConfig::new(dim);
            base.box_symmetry = None;
            let started = Instant::now();
            let (all, _) = layouts(&placer, &base, 2_000_000);
            let min = all.iter().map(cost).min();
            // Closure of S under each family's map.
            let (mut d1, mut d1_out, mut d2, mut d2_out, mut d3, mut d3_out) = (0, 0, 0, 0, 0, 0);
            let (mut d1b, mut d1b_out) = (0, 0);
            let pairs = swappable_inputs(placer.netlist());
            for x in &all {
                if let Some(y) = without_isolated_solids(dim, x) {
                    d1 += 1;
                    d1_out += usize::from(!all.contains(&y));
                }
                if let Some(y) = without_unread_solids(dim, x) {
                    d1b += 1;
                    d1b_out += usize::from(!all.contains(&y));
                }
                if let Some(y) = shifted(dim, x) {
                    d2 += 1;
                    if !all.contains(&y) {
                        d2_out += 1;
                        println!("  shift leaves S: {x:?}\n    -> {y:?}");
                    }
                }
                for &(a, b) in &pairs {
                    d3 += 1;
                    d3_out += usize::from(!all.contains(&swapped(x, a, b)));
                }
            }
            println!(
                "{name} {dim:?}: |S|={} min={min:?} swap_pairs={} isolated {d1} (image outside S {d1_out}), unread {d1b} (outside {d1b_out}), \
                 unanchored {d2} (outside {d2_out}), swaps {d3} (outside {d3_out}) [{:.1}s]",
                all.len(),
                pairs.len(),
                started.elapsed().as_secs_f64()
            );
            assert_eq!(d2_out, 0, "{name}: a shifted layout left S");
            assert_eq!(d3_out, 0, "{name}: a swapped layout left S");
            let mut default = ExactPlacerConfig::new(dim);
            default.tuning.dominance = Dominance::default();
            let (mirrored, _) = layouts(&placer, &default, 2_000_000);
            for (label, dominance) in families() {
                let mut config = ExactPlacerConfig::new(dim);
                config.tuning.dominance = dominance;
                let (kept, counts) = layouts(&placer, &config, 2_000_000);
                let kept_min = kept.iter().map(cost).min();
                let optimal = kept.iter().filter(|l| Some(cost(l)) == min).count();
                println!(
                    "  {label}: kept {} of {} (mirror rule alone {}), optimal kept {optimal}, min {kept_min:?}, clauses {counts:?}",
                    kept.len(),
                    all.len(),
                    mirrored.len()
                );
                assert!(kept.is_subset(&all), "{name} {label}: a kept layout is not in S");
                assert_eq!(kept_min, min, "{name} {label} changed the optimum");
                for i in 0..4 {
                    exercised[i] += counts[i];
                }
            }
        }
        assert!(exercised.iter().all(|&n| n > 0), "every family must be emitted: {exercised:?}");
    }

    /// The same optimum (fewest blocks, proven) with and without the
    /// families on the shared benchmark instances.
    #[test]
    fn dominance_keeps_the_proven_optimum() {
        for (expr, dim) in [("a&b", DimSize(2, 4, 3)), ("a|b", DimSize(2, 4, 3)), ("~(a|b)", DimSize(2, 5, 3))] {
            let placer = placer(expr);
            let mut blocks = Vec::new();
            for dominance in [Dominance::default(), Dominance::all()] {
                let mut config = ExactPlacerConfig::new(dim);
                config.optimize = true;
                config.workers = 4;
                config.tuning.dominance = dominance;
                config.time_limit = Some(Duration::from_secs(300));
                let (outcome, stats) = placer.place(&config).unwrap();
                let ExactOutcome::Placed(p) = outcome else { panic!("{expr}: {outcome:?}") };
                assert!(stats.optimal, "{expr}: optimum not proven");
                blocks.push(p.block_count);
            }
            assert_eq!(blocks[0], blocks[1], "{expr}");
        }
    }
}
