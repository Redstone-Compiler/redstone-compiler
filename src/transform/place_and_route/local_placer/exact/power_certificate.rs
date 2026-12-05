//! Power reachability for all truth rows with two shared orderings.
//!
//! Contract the active passive graph into strongly connected components.
//! Within each component every vertex carries the same function: power on
//! an active edge implies power at its target. Choose a root, an in-tree to
//! gather the component's independent incoming sources, and an out-tree to
//! distribute their union. Between components the condensation is a DAG.
//! Ordering both trees in each component before the next component needs at
//! most 2 * cells ranks. This handles wires powered from opposite ends on
//! different rows. The SAT model chooses the edges and both orders freely.

use std::collections::BTreeMap;

use rsdsl::formula::{unsigned_order_witness, ClauseSink};

use super::acyclic;
use super::cnf::Lit;
use super::encode::Encoding;

pub(super) fn encode(enc: &Encoding, program: &mut rsdsl::Program) {
    let n = enc.geometry.len();
    let mut peers = BTreeMap::<(usize, usize), Vec<Lit>>::new();
    for edge in acyclic::power_edges(&enc.relations, n, true) {
        if edge.source != edge.sink {
            let lit = program.all_literal(&edge.literals(enc).collect::<Vec<_>>());
            peers.entry((edge.source, edge.sink)).or_default().push(lit);
        }
    }
    let mut drivers = enc.torch.iter().map(|v| v.to_vec()).collect::<Vec<_>>();
    for input in &enc.switches {
        drivers[input.cell].push(input.lit);
    }
    let drivers = drivers
        .iter()
        .map(|a| program.any_literal(a))
        .collect::<Vec<_>>();
    let arcs = peers
        .into_iter()
        .map(|((s, t), arcs)| (s, t, program.any_literal(&arcs)))
        .collect::<Vec<_>>();
    encode_graph(program, &enc.values, &drivers, &arcs);
}

fn encode_graph(
    program: &mut rsdsl::Program,
    physical_values: &[Vec<Lit>],
    drivers: &[Lit],
    edges: &[(usize, usize, Lit)],
) {
    let n = physical_values.len();
    let mut values = Vec::with_capacity(n * 2);
    for physical in physical_values {
        let mut gathered = Vec::with_capacity(physical.len());
        for &on in physical {
            let lit = program.fresh();
            program.add_clause(&[-lit, on], "모은 전력은 실제로 켜진 행에서만 사용");
            gathered.push(lit);
        }
        values.push(gathered);
    }
    values.extend(physical_values.iter().cloned());
    let bits = usize::BITS - (2 * n - 1).leading_zeros();
    let ranks = (0..2 * n)
        .map(|_| (0..bits).map(|_| program.fresh()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut incoming = vec![Vec::new(); 2 * n];
    let mut add_arc = |s: usize, t: usize, physical: Lit, program: &mut rsdsl::Program| {
        let earlier = unsigned_order_witness(program, &ranks[s], &ranks[t], -1);
        let arc = program.all_literal(&[earlier, physical]);
        incoming[t].push((s, arc));
    };
    for c in 0..n {
        add_arc(c, n + c, 1, program);
    }
    for &(s, t, wire) in edges {
        add_arc(s, t, wire, program);
        add_arc(n + s, t, wire, program);
        add_arc(n + s, n + t, wire, program);
    }
    for (t, arcs) in incoming.iter().enumerate() {
        for (case, &on) in values[t].iter().enumerate() {
            let mut why = vec![-on, drivers[t % n]];
            for &(s, arc) in arcs {
                why.push(program.all_literal(&[arc, values[s][case]]));
            }
            program.add_clause(&why, "모으고 나누는 실제 경로로 모든 입력 행의 전력을 증명");
        }
    }
}

#[test]
fn certificates_agree_with_reachability_on_all_three_vertex_graphs() {
    use std::sync::atomic::AtomicBool;

    use super::{SatSolver, SolveResult, StopSignal};
    let model = rsdsl::Model::parse("power", "rsdsl 2; model Power;").unwrap();
    let mut program = model
        .ground(&Default::default(), Default::default())
        .unwrap();
    // Two sources enter distinct passive vertices. Select any directed graph
    // on those three vertices, including cycles with several ingress points.
    let mut edges = vec![(0, 2, 1), (1, 3, 1)];
    for s in 2..5 {
        for t in 2..5 {
            if s != t {
                edges.push((s, t, program.fresh()));
            }
        }
    }
    let vals = (0..5)
        .map(|_| (0..2).map(|_| program.fresh()).collect())
        .collect::<Vec<Vec<_>>>();
    encode_graph(&mut program, &vals, &[1, 1, -1, -1, -1], &edges);
    let mut sat = SatSolver::new(1);
    sat.add_stream(program.literals());
    let stop = AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: None,
        restart: None,
    };
    for mask in 0..64 {
        let mut expected = [1u8, 2, 0, 0, 0];
        let use_edge = |i: usize| i < 2 || mask & (1 << (i - 2)) != 0;
        for _ in 0..5 {
            for (i, &(s, t, _)) in edges.iter().enumerate() {
                if use_edge(i) {
                    expected[t] |= expected[s];
                }
            }
        }
        let assumptions = |bits: &[u8; 5]| {
            let mut a = edges
                .iter()
                .enumerate()
                .skip(2)
                .map(|(i, &(_, _, l))| if use_edge(i) { l } else { -l })
                .collect::<Vec<_>>();
            for (cell, &v) in bits.iter().enumerate() {
                for k in 0..2 {
                    let l = vals[cell][k];
                    a.push(if v & (1 << k) != 0 { l } else { -l });
                }
            }
            a
        };
        assert_eq!(
            sat.solve(&assumptions(&expected), &signal),
            SolveResult::Sat,
            "mask={mask}"
        );
        for t in 2..5 {
            for bit in [1, 2] {
                if expected[t] & bit == 0 {
                    let mut ghost = expected;
                    ghost[t] |= bit;
                    assert_eq!(
                        sat.solve(&assumptions(&ghost), &signal),
                        SolveResult::Unsat,
                        "mask={mask} t={t}"
                    );
                }
            }
        }
    }
}
