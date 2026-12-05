//! Under Exact's settled Boolean electrical rules, a public truth-table
//! transition requires a physical explanation. On two
//! rows that differ at one switch, trace a changing wire backwards. A passive
//! OR that changes has a changing predecessor; an inverter has a changing
//! support. Strong power bypasses the weak signal on a solid. On a settled
//! acyclic circuit the trace ends at the changed switch. Contracting several
//! cells into one region weakens this necessary condition.

use std::collections::{BTreeMap, HashMap};

use petgraph::graph::DiGraph;
use rsdsl::formula::{unsigned_order_witness, ClauseSink};

use super::encode::{Encoding, TORCH_ATTACH};
use super::{acyclic, NorNetlist};
use crate::world::position::{DimSize, Position};

/// Hit every output pair-of-cofactors that differs. There are at most 8
/// candidate pairs per switch for the 4-input decoder, so the cover is exact.
fn witness_pairs(cases: usize, outputs: &[u64]) -> Vec<(usize, usize, usize)> {
    let mut pairs = Vec::new();
    for bit in 0..cases.ilog2() as usize {
        let flip = 1 << bit;
        let low = (0..cases).filter(|r| r & flip == 0).collect::<Vec<_>>();
        let all = u64::MAX >> (64 - low.len());
        let agreements = outputs.iter().map(|&f| {
            low.iter().enumerate().fold(all, |mask, (i, &r)| {
                let changes = ((f >> r) ^ (f >> (r | flip))) & 1;
                mask ^ (changes << i)
            })
        });
        let selected = super::port_functions::distinguishing_rows(low.len(), agreements, 0);
        for (i, r) in low.into_iter().enumerate() {
            if selected & (1 << i) != 0 {
                pairs.push((bit, r, r | flip));
            }
        }
    }
    pairs
}

pub(super) fn encode(enc: &Encoding, net: &NorNetlist, program: &mut rsdsl::Program, side: usize) {
    let DimSize(x, y, z) = enc.geometry.dim;
    let nx = x.div_ceil(side);
    let ny = y.div_ceil(side);
    let count = nx * ny * z.div_ceil(side);
    if count == 1 {
        return;
    }
    let region = (0..enc.geometry.len())
        .map(|c| {
            let Position(x, y, z) = enc.geometry.position(c);
            x / side + nx * (y / side + ny * (z / side))
        })
        .collect::<Vec<_>>();
    let mut arcs = BTreeMap::<(usize, usize), Vec<i32>>::new();
    for edge in acyclic::power_edges(&enc.relations, region.len(), true) {
        if region[edge.source] != region[edge.sink] {
            arcs.entry((edge.source, edge.sink))
                .or_default()
                .push(program.all_literal(&edge.literals(enc).collect::<Vec<_>>()));
        }
    }
    for (cell, kinds) in enc.torch.iter().enumerate() {
        for (&torch, attach) in kinds.iter().zip(TORCH_ATTACH) {
            if !enc.cnf.is_false(torch) {
                if let Some(base) = enc.geometry.step(cell, attach) {
                    if region[base] != region[cell] {
                        arcs.entry((base, cell)).or_default().push(torch);
                    }
                }
            }
        }
    }
    let arcs = arcs
        .into_iter()
        .map(|(ends, paths)| (ends, program.any_literal(&paths)))
        .collect::<Vec<_>>();
    let outputs = enc.observed.iter().map(|(_, f)| *f).collect::<Vec<_>>();
    let pairs = witness_pairs(enc.cases, &outputs);
    let inputs = net.input_names();
    for &(bit, lo, hi) in &pairs {
        let net_id = net.input_net(&inputs[bit]).expect("registered input");
        let delta = enc
            .values
            .iter()
            .map(|values| {
                let rise = program.all_literal(&[-values[lo], values[hi]]);
                let fall = program.all_literal(&[values[lo], -values[hi]]);
                program.any_literal(&[rise, fall])
            })
            .collect::<Vec<_>>();
        let mut boundaries = BTreeMap::<(usize, usize), Vec<i32>>::new();
        for &((s, t), wire) in &arcs {
            let crossing = program.all_literal(&[wire, delta[s], delta[t]]);
            if !enc.cnf.is_false(crossing) {
                boundaries
                    .entry((region[s], region[t]))
                    .or_default()
                    .push(crossing);
            }
        }
        let reached = (0..count).map(|_| program.fresh()).collect::<Vec<_>>();
        let width = usize::BITS - (count - 1).leading_zeros();
        let ranks = (0..count)
            .map(|_| (0..width).map(|_| program.fresh()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut parents = reached.iter().map(|&r| vec![-r]).collect::<Vec<_>>();
        for site in enc.switches.iter().filter(|s| s.net == net_id) {
            parents[region[site.cell]].push(site.lit);
        }
        for ((s, t), crossings) in boundaries {
            let connect = program.any_literal(&crossings);
            let earlier = unsigned_order_witness(program, &ranks[s], &ranks[t], -1);
            parents[t].push(program.all_literal(&[reached[s], connect, earlier]));
        }
        for incoming in parents {
            program.add_clause(
                &incoming,
                "입력 전환은 해당 스위치 또는 실제로 값이 바뀐 이전 구역에서 전달",
            );
        }
        for (c, changed) in delta.into_iter().enumerate() {
            program.add_clause(
                &[-changed, reached[region[c]]],
                "값이 바뀐 칸은 같은 입력 전환의 원천에 연결",
            );
        }
    }
    tracing::info!(
        ?pairs,
        regions = count,
        "physical paths for one-input transitions observed by public outputs"
    );
}

/// Learn a transition boundary only when the current model changes without
/// a path to the switch. Each cut remains valid if the switches and wires move.
pub(super) struct LazyPaths {
    cases: usize,
    inputs: Vec<usize>,
    complete_pairs: Vec<(usize, usize)>,
    // (source, sink, physical edge, row pair) -> possible changing entry
    entries: HashMap<(usize, usize, i32, usize), i32>,
}

impl LazyPaths {
    pub(super) fn new(enc: &Encoding, net: &NorNetlist) -> Self {
        let outputs = enc.observed.iter().map(|(_, f)| *f).collect::<Vec<_>>();
        let inputs = net
            .input_names()
            .iter()
            .map(|name| net.input_net(name).expect("registered switch"))
            .collect();
        let complete_pairs = witness_pairs(enc.cases, &outputs)
            .into_iter()
            .map(|(_, lo, hi)| (lo, hi))
            .collect();
        Self {
            cases: enc.cases,
            inputs,
            complete_pairs,
            entries: HashMap::new(),
        }
    }

    pub(super) fn violations(
        &self,
        index: &acyclic::LazyIndex,
        active: &[bool],
        torches: &[Option<(i32, usize)>],
        rows: &[Vec<bool>],
        switches: &HashMap<usize, usize>,
    ) -> Vec<(usize, Vec<usize>)> {
        let mut violations = Vec::new();
        let enabled = (0..rows.len())
            .filter(|&r| !rows[r].is_empty())
            .collect::<Vec<_>>();
        // Before all electrical rows are active, even two rows differing
        // at several switches give a boundary: at least one flipped switch
        // must reach the changing region. Pair every enabled row with the
        // closest earlier row to keep both the cut and this sweep small.
        let partial;
        let pairs = if enabled.len() == rows.len() {
            &self.complete_pairs
        } else {
            partial = enabled
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, &hi)| {
                    let &lo = enabled[..i]
                        .iter()
                        .min_by_key(|&&lo| (hi ^ lo).count_ones())
                        .unwrap();
                    (lo, hi)
                })
                .collect::<Vec<_>>();
            &partial
        };
        for &(lo, hi) in pairs {
            let pair = hi * self.cases + lo;
            let roots = self
                .inputs
                .iter()
                .enumerate()
                .filter(|(b, _)| (lo ^ hi) & (1 << b) != 0)
                .filter_map(|(_, net)| switches.get(net))
                .collect::<Vec<_>>();
            let mut graph = DiGraph::<usize, ()>::new();
            let nodes = rows[lo]
                .iter()
                .zip(&rows[hi])
                .enumerate()
                .map(|(cell, (a, b))| (a != b).then(|| graph.add_node(cell)))
                .collect::<Vec<_>>();
            for (cell, node) in nodes.iter().enumerate() {
                let Some(to) = node else { continue };
                let sources = index.incoming[cell]
                    .iter()
                    .filter(|&&r| active[r])
                    .map(|&r| index.edges[r].source)
                    .chain(torches[cell].map(|(_, s)| s));
                for from in sources.filter_map(|s| nodes[s]) {
                    graph.add_edge(from, *to, ());
                }
            }
            for cells in acyclic::source_components(&graph) {
                if !roots.iter().any(|s| cells.contains(s)) {
                    violations.push((pair, cells));
                }
            }
        }
        violations
    }

    pub(super) fn learn(
        &mut self,
        enc: &Encoding,
        index: &acyclic::LazyIndex,
        solver: &mut super::solver::SatSolver,
        aux: &mut acyclic::AuxVars,
        violations: &[(usize, Vec<usize>)],
    ) {
        let mut inside = vec![false; enc.geometry.len()];
        for (pair, cells) in violations {
            let (lo, hi) = (pair % self.cases, pair / self.cases);
            let sources = self
                .inputs
                .iter()
                .enumerate()
                .filter(|(b, _)| (lo ^ hi) & (1 << b) != 0)
                .map(|(_, &net)| net)
                .collect::<Vec<_>>();
            for &cell in cells {
                inside[cell] = true;
            }
            let why = aux.fresh();
            let mut options = vec![-why];
            options.extend(
                enc.switches
                    .iter()
                    .filter(|s| inside[s.cell] && sources.contains(&s.net))
                    .map(|s| s.lit),
            );
            for &target in cells {
                let arcs = index.incoming[target].iter().map(|&r| {
                    let edge = &index.edges[r];
                    (
                        edge.source,
                        r as i32,
                        edge.literals(enc).collect::<Vec<_>>(),
                    )
                });
                let supports = TORCH_ATTACH
                    .iter()
                    .enumerate()
                    .filter_map(|(side, &attach)| {
                        let torch = enc.torch[target][side];
                        if enc.cnf.is_false(torch) {
                            return None;
                        }
                        Some((
                            enc.geometry.step(target, attach)?,
                            -1 - side as i32,
                            vec![torch],
                        ))
                    });
                for (source, arc, guards) in arcs.chain(supports) {
                    if inside[source] {
                        continue;
                    }
                    let witness = self
                        .entries
                        .entry((source, target, arc, *pair))
                        .or_insert_with(|| {
                            let w = aux.fresh();
                            for g in guards {
                                solver.add_clause(&[-w, g]);
                            }
                            // A live wire into an unchanged boundary cell cannot
                            // explain a change farther inside the region.
                            for endpoint in [source, target] {
                                let [a, b] = [enc.values[endpoint][lo], enc.values[endpoint][hi]];
                                solver.add_clause(&[-w, a, b]);
                                solver.add_clause(&[-w, -a, -b]);
                            }
                            w
                        });
                    options.push(*witness);
                }
                let [a, b] = [enc.values[target][lo], enc.values[target][hi]];
                solver.add_clause(&[a, -b, why]);
                solver.add_clause(&[-a, b, why]);
            }
            solver.add_clause(&options);
            for &cell in cells {
                inside[cell] = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::witness_pairs;
    #[test]
    fn minimum_transition_cover_preserves_every_output_dependency() {
        let funcs = [0x03ed, 0x039f, 0x03fb, 0x036d, 0x0145, 0x0371, 0x037c];
        let pairs = witness_pairs(16, &funcs);
        for bit in 0..4 {
            for f in funcs {
                assert!(pairs.iter().any(|&(i, a, b)| i == bit
                    && (a ^ b) == 1 << bit
                    && ((f >> a) ^ (f >> b)) & 1 != 0));
            }
        }
        assert_eq!(witness_pairs(4, &[0, 15]), Vec::new());
        assert_eq!(witness_pairs(64, &[0xffff_ffff_0000_0000]).len(), 1);
    }
}
