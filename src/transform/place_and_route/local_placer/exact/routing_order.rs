//! First-solution preference for source-rooted passive routes. Each truth
//! function gets a movable center. For equal-function steps on a path, the
//! predecessor must be nearer its center in lexicographic axis distance.
//! A proper subfunction can enter from any side. The selector is released
//! on timeout/UNSAT because valid routes can detour around obstacles.

use std::collections::BTreeMap;

use rsdsl::formula::ClauseSink;

use super::acyclic::power_edges;
use super::cnf::Lit;
use super::encode::Encoding;

pub(super) fn preference(enc: &Encoding, program: &mut rsdsl::Program) -> Lit {
    let select = program.fresh();
    let cells = enc.geometry.len();
    let dim = enc.geometry.dim;
    let extent = [dim.0, dim.1, dim.2];
    // ge[k][axis][i] is true iff the center coordinate is >= i.
    let ge = enc
        .classes
        .iter()
        .map(|_| {
            extent.map(|length| {
                let thresholds = (0..length)
                    .map(|i| if i == 0 { 1 } else { program.fresh() })
                    .collect::<Vec<_>>();
                for pair in thresholds.windows(2) {
                    program.add_clause(&[-pair[1], pair[0]], "전선 중심 좌표의 순서");
                }
                thresholds
            })
        })
        .collect::<Vec<_>>();
    let coords = (0..cells)
        .map(|c| {
            let p = enc.geometry.position(c);
            [p.0, p.1, p.2]
        })
        .collect::<Vec<_>>();
    for site in &enc.switches {
        let k = enc
            .classes
            .iter()
            .position(|g| g.input == Some(site.net))
            .expect("switch class");
        for axis in 0..3 {
            let x = coords[site.cell][axis];
            program.add_clause(
                &[-select, -site.lit, ge[k][axis][x]],
                "입력 전선의 중심은 선택한 스위치",
            );
            if x + 1 < extent[axis] {
                program.add_clause(
                    &[-select, -site.lit, -ge[k][axis][x + 1]],
                    "입력 전선의 중심은 선택한 스위치",
                );
            }
        }
    }
    let size_bits = usize::BITS - enc.cases.leading_zeros();
    let weight = enc
        .class_lits
        .iter()
        .map(|classes| {
            (0..size_bits)
                .map(|bit| {
                    let have = enc
                        .classes
                        .iter()
                        .zip(classes)
                        .filter_map(|(g, &l)| {
                            ((g.function.count_ones() >> bit) & 1 != 0).then_some(l)
                        })
                        .collect::<Vec<_>>();
                    program.any_literal(&have)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut drivers = enc.torch.iter().map(|v| v.to_vec()).collect::<Vec<_>>();
    for site in &enc.switches {
        drivers[site.cell].push(site.lit);
    }
    let mut pairs = BTreeMap::<(usize, usize), Vec<Lit>>::new();
    for e in power_edges(&enc.relations, cells, true) {
        if e.source != e.sink {
            let physical = program.all_literal(&e.literals(enc).collect::<Vec<_>>());
            pairs.entry((e.source, e.sink)).or_default().push(physical);
        }
    }
    let mut towards = BTreeMap::new();
    let mut predecessors = vec![Vec::new(); cells];
    for ((s, t), arcs) in pairs {
        let axis = (0..3).find(|&d| coords[s][d] != coords[t][d]).unwrap();
        let (a, b) = (coords[s][axis], coords[t][axis]);
        // a < b: dist(a,center) < dist(b,center) iff center < (a+b)/2.
        let threshold = if a < b {
            (a + b).div_ceil(2)
        } else {
            (a + b) / 2 + 1
        };
        let inward = *towards
            .entry((t, axis, threshold, a < b))
            .or_insert_with(|| {
                let options = enc.class_lits[t]
                    .iter()
                    .zip(&ge)
                    .map(|(&signal, center)| {
                        let ge = center[axis][threshold];
                        program.all_literal(&[signal, if a < b { -ge } else { ge }])
                    })
                    .collect::<Vec<_>>();
                program.any_literal(&options)
            });
        let mut eligible = vec![inward];
        // A passive edge transmits a subset of its receiver's truth table.
        // Different popcounts therefore suffice to recognize strict subsets.
        for (&x, &y) in weight[s].iter().zip(&weight[t]) {
            eligible.push(program.all_literal(&[x, -y]));
            eligible.push(program.all_literal(&[-x, y]));
        }
        let direction = program.any_literal(&eligible);
        let physical = program.any_literal(&arcs);
        predecessors[t].push((s, program.all_literal(&[direction, physical])));
    }
    for (t, incoming) in predecessors.iter().enumerate() {
        let driver = program.any_literal(&drivers[t]);
        for k in 0..enc.cases {
            let mut options = vec![-select, -enc.values[t][k], driver];
            if let Some(row) = program.var_lit("CaseGate", &[k.into()]) {
                options.push(-row);
            }
            for &(s, wire) in incoming {
                options.push(program.all_literal(&[wire, enc.values[s][k]]));
            }
            program.add_clause(
                &options,
                "켜진 신호는 토치·스위치 또는 더 가까운 원천에서 받음",
            );
        }
    }
    select
}
