//! Connected dust carries one Boolean signature in the native model. Collect
//! power from the actual nondust inputs of each bus using a SAT-chosen tree.
//! The same tree gathers every truth row, including rows powered at opposite
//! ends. Lighter alternatives test cuts that enclose a bus, or require real
//! power within the simulator's 15-dust range on selected truth rows.
//! The model specifies no dust coordinates, components or roots beforehand.

use std::collections::BTreeMap;

use rsdsl::formula::{unsigned_order_witness, ClauseSink};
use rsdsl::Program;

use super::encode::{Encoding, SinkKind, SourceKind};

pub(super) fn encode(
    enc: &Encoding,
    program: &mut Program,
    trees: bool,
    partitions: usize,
    strength_rows: usize,
) {
    let n = enc.geometry.len();
    // All non-solid driver kinds at one location have the same value.
    // Combine their physical alternatives before expanding the truth rows.
    let mut hard = BTreeMap::<(usize, usize), Vec<i32>>::new();
    let mut sources = BTreeMap::<(usize, usize, bool), Vec<i32>>::new();
    let mut connections = Vec::new();
    for feed in &enc.relations {
        let (s, t) = (feed.source, feed.sink);
        match (feed.sink_kind, feed.source_kind) {
            (SinkKind::Solid, SourceKind::Switch | SourceKind::Torch | SourceKind::Repeater) => {
                hard.entry((s, t)).or_default().push(feed.lit);
            }
            (SinkKind::Dust, SourceKind::Dust) => connections.push((s, t, feed.lit)),
            (SinkKind::Dust, kind) => {
                sources
                    .entry((s, t, kind == SourceKind::Solid))
                    .or_default()
                    .push(feed.lit);
            }
            _ => {}
        }
    }
    let mut strong = vec![vec![Vec::new(); enc.cases]; n];
    for ((s, t), alternatives) in hard {
        let physical = program.any_literal(&alternatives);
        for (k, row) in strong[t].iter_mut().enumerate() {
            row.push(program.all_literal(&[physical, enc.values[s][k]]));
        }
    }
    let strong = strong
        .into_iter()
        .map(|rows| {
            rows.into_iter()
                .map(|drivers| program.any_literal(&drivers))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut inputs = vec![vec![Vec::new(); enc.cases]; n];
    for ((s, t, solid), alternatives) in sources {
        let physical = program.any_literal(&alternatives);
        let supply = if solid { &strong[s] } else { &enc.values[s] };
        for (row, &on) in inputs[t].iter_mut().zip(supply) {
            row.push(program.all_literal(&[physical, on]));
        }
    }
    let inputs = inputs
        .into_iter()
        .map(|rows| {
            rows.into_iter()
                .map(|drivers| program.any_literal(&drivers))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    if trees {
        certificate(program, &enc.dust, &enc.values, &inputs, &connections);
    }
    if strength_rows > 0 {
        signal_strength(enc, program, &inputs, &connections, strength_rows);
    }
    if partitions > 0 {
        signature_regions(enc, program, &inputs, &connections, partitions);
    }
}

fn spatial_regions(enc: &Encoding, depth: usize) -> Vec<Vec<usize>> {
    let n = enc.geometry.len();
    let mut regions = vec![(0..n).collect::<Vec<_>>()];
    let mut next_layer = 0..1;
    for _ in 1..depth {
        let first = regions.len();
        for rid in next_layer {
            let cells = &regions[rid];
            let mut bounds = [(usize::MAX, 0); 3];
            for &c in cells {
                let p = enc.geometry.position(c);
                for ((lo, hi), x) in bounds.iter_mut().zip([p.0, p.1, p.2]) {
                    *lo = (*lo).min(x);
                    *hi = (*hi).max(x);
                }
            }
            let axis = (0..3).max_by_key(|&i| bounds[i].1 - bounds[i].0).unwrap();
            if bounds[axis].1 == bounds[axis].0 {
                continue;
            }
            let mid = bounds[axis].0 + (bounds[axis].1 - bounds[axis].0) / 2;
            let (left, right) = cells.iter().copied().partition(|&c| {
                let p = enc.geometry.position(c);
                [p.0, p.1, p.2][axis] <= mid
            });
            regions.push(left);
            regions.push(right);
        }
        if first == regions.len() {
            break;
        }
        next_layer = first..regions.len();
    }
    regions
}

/// Between torches all power edges are positive. A signal upstream of an
/// observed output must therefore be off on every off-row of that output.
/// Trace back from a powered tap: either a switch/torch in this region
/// qualifies on this row or a qualifying physical edge enters the region.
pub(super) fn output_supply(
    enc: &Encoding,
    program: &mut Program,
    depth: usize,
    functions: &BTreeMap<&str, u64>,
) {
    let n = enc.geometry.len();
    let mut drivers = enc.torch.iter().map(|v| v.to_vec()).collect::<Vec<_>>();
    for switch in &enc.switches {
        drivers[switch.cell].push(switch.lit);
    }
    let mut edges = Vec::new();
    if depth > 1 {
        edges = super::acyclic::power_edges(&enc.relations, n, true)
            .into_iter()
            .map(|edge| {
                let active = program.all_literal(&edge.literals(enc).collect::<Vec<_>>());
                (edge.source, edge.sink, active)
            })
            .filter(|&(s, t, active)| s != t && active != -1)
            .collect();
    }
    for cells in spatial_regions(enc, depth) {
        let mut inside = vec![false; n];
        let mut supply = vec![Vec::new(); n];
        for &c in &cells {
            inside[c] = true;
            supply[c].extend_from_slice(&drivers[c]);
        }
        for &(s, t, active) in &edges {
            if !inside[s] && inside[t] {
                supply[s].push(active);
            }
        }
        let sources = supply
            .into_iter()
            .enumerate()
            .filter_map(|(cell, alternatives)| {
                let active = program.any_literal(&alternatives);
                (active != -1).then_some((cell, active))
            })
            .collect::<Vec<_>>();
        for (&name, &function) in functions {
            let taps = enc
                .output_sites
                .iter()
                .filter(|site| inside[site.cell] && site.name == name)
                .map(|site| site.lit)
                .collect::<Vec<_>>();
            let observed = program.any_literal(&taps);
            if observed == -1 {
                continue;
            }
            let eligible = sources
                .iter()
                .map(|&(c, active)| {
                    let mut terms = vec![active];
                    terms.extend(
                        (0..enc.cases)
                            .filter(|&k| function & (1 << k) == 0)
                            .map(|k| -enc.values[c][k]),
                    );
                    (c, program.all_literal(&terms))
                })
                .collect::<Vec<_>>();
            for row in (0..enc.cases).filter(|&r| function & (1 << r) != 0) {
                let mut clause = vec![-observed];
                clause.extend(
                    eligible
                        .iter()
                        .map(|&(c, supplier)| program.all_literal(&[supplier, enc.values[c][row]])),
                );
                program.add_clause(
                    &clause,
                    "출력이 켜질 때 꺼짐 행도 보존하는 실제 전원이나 유입 경로가 있음",
                );
            }
        }
    }
}

/// For an arbitrary full truth mask seen in a floating SAT candidate, forbid
/// every future location from counterfeiting an on-row without a real source
/// that stays off on all that mask's off-rows. This learns a necessary
/// condition on unfamiliar raw waveforms without restricting the vocabulary.
pub(super) fn learn_source_mask(
    enc: &Encoding,
    solver: &mut super::SatSolver,
    aux: &mut super::acyclic::AuxVars,
    drivers: &[Vec<i32>],
    mask: u64,
) -> usize {
    let primary = enc
        .classes
        .iter()
        .filter(|class| class.input.is_some() && class.function & !mask == 0)
        .fold(0, |bits, class| bits | class.function);
    let wanted = mask & !primary;
    let off = (0..enc.cases)
        .filter(|&k| mask & (1 << k) == 0)
        .collect::<Vec<_>>();
    let mut emitters = Vec::new();
    for (c, possible) in drivers.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
        let anywhere = aux.fresh();
        let mut actual = vec![-anywhere];
        actual.extend_from_slice(possible);
        solver.add_clause(&actual);
        for &k in &off {
            solver.add_clause(&[-anywhere, -enc.values[c][k]]);
        }
        emitters.push((c, anywhere));
    }
    for row in (0..enc.cases).filter(|&r| wanted & (1 << r) != 0) {
        let supplied = aux.fresh();
        let mut sources = vec![-supplied];
        for &(c, emitter) in &emitters {
            let source = aux.fresh();
            solver.add_clause(&[-source, emitter]);
            solver.add_clause(&[-source, enc.values[c][row]]);
            sources.push(source);
        }
        solver.add_clause(&sources);
        for values in &enc.values {
            let mut clause = vec![supplied, -values[row]];
            clause.extend(off.iter().map(|&k| values[k]));
            solver.add_clause(&clause);
        }
    }
    wanted.count_ones() as usize
}

/// If a dust bus has no dust connection across a cut, all of its power
/// must enter within the cut. Sharing this constraint by signal and region
/// avoids choosing a routing tree for each dust site. Distinct disconnected
/// buses with the same label may share witnesses in this relaxation.
fn signature_regions(
    enc: &Encoding,
    program: &mut Program,
    inputs: &[Vec<i32>],
    connections: &[(usize, usize, i32)],
    depth: usize,
) {
    let n = enc.geometry.len();
    let regions = spatial_regions(enc, depth);
    let mut escape = Vec::with_capacity(regions.len());
    for cells in &regions {
        let mut inside = vec![false; n];
        for &c in cells {
            inside[c] = true;
        }
        let mut cuts = vec![Vec::new(); n];
        for &(s, t, wire) in connections {
            if inside[s] && !inside[t] {
                cuts[s].push(wire);
            }
        }
        escape.push(
            cuts.into_iter()
                .enumerate()
                .filter(|(_, links)| !links.is_empty())
                .map(|(c, links)| (c, program.any_literal(&links)))
                .collect::<Vec<_>>(),
        );
    }
    for (k, class) in enc
        .classes
        .iter()
        .enumerate()
        .filter(|(_, v)| v.function != 0)
    {
        let present = enc
            .dust
            .iter()
            .enumerate()
            .map(|(c, &dust)| program.all_literal(&[dust, enc.class_lits[c][k]]))
            .collect::<Vec<_>>();
        let provider_rows = powered_rows_by_provider_count(enc, class.function);
        let mut minimal: Vec<(usize, Vec<usize>)> = Vec::new();
        for (r, sources) in provider_rows {
            if !minimal
                .iter()
                .any(|(_, m)| m.iter().all(|s| sources.contains(s)))
            {
                minimal.push((r, sources));
            }
        }
        let supplies = minimal
            .iter()
            .map(|(r, _)| {
                present
                    .iter()
                    .enumerate()
                    .map(|(c, &label)| program.all_literal(&[label, inputs[c][*r]]))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for (cells, exits) in regions.iter().zip(&escape) {
            let seen = program.any_literal(&cells.iter().map(|&c| present[c]).collect::<Vec<_>>());
            let exits = exits
                .iter()
                .map(|&(c, edge)| program.all_literal(&[present[c], edge]))
                .collect::<Vec<_>>();
            let escape = program.any_literal(&exits);
            for contributors in &supplies {
                let mut clause = vec![-seen, escape];
                clause.extend(cells.iter().map(|&c| contributors[c]));
                program.add_clause(
                    &clause,
                    "닫힌 더스트 영역은 필요한 신호를 내부에서 공급받음",
                );
            }
        }
    }
}

fn powered_rows_by_provider_count(enc: &Encoding, function: u64) -> Vec<(usize, Vec<usize>)> {
    let mut rows = (0..enc.cases)
        .filter(|&r| function & (1 << r) != 0)
        .map(|r| {
            let possible = enc
                .classes
                .iter()
                .enumerate()
                .filter_map(|(j, source)| {
                    (source.function & !function == 0 && source.function & (1 << r) != 0)
                        .then_some(j)
                })
                .collect::<Vec<_>>();
            (r, possible)
        })
        .collect::<Vec<_>>();
    rows.sort_by_key(|(_, candidates)| candidates.len());
    rows
}

/// Select a fixed on-row for each signal class per layer. Connected dust has
/// the same class, so that choice is constant throughout its bus. Starting
/// at any such dust, a powered case must reach an actual external source
/// in at most 14 dust-to-dust steps (simulator strength 15 down to 1).
fn signal_strength(
    enc: &Encoding,
    program: &mut Program,
    inputs: &[Vec<i32>],
    connections: &[(usize, usize, i32)],
    layers: usize,
) {
    let representatives = enc
        .classes
        .iter()
        .map(|label| {
            powered_rows_by_provider_count(enc, label.function)
                .into_iter()
                .map(|(r, _)| r)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for layer in 0..layers.min(enc.cases) {
        let mut wanted = Vec::with_capacity(enc.dust.len());
        let mut roots = Vec::with_capacity(enc.dust.len());
        for (c, labels) in enc.class_lits.iter().enumerate() {
            let mut uses = vec![Vec::new(); enc.cases];
            for (label, rows) in labels.iter().zip(&representatives) {
                if let Some(&k) = rows.get(layer) {
                    uses[k].push(*label);
                }
            }
            let mut selected = Vec::new();
            let mut local_sources = Vec::new();
            for (row, labels) in uses.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
                let on = program.any_literal(labels);
                selected.push(on);
                local_sources.push(program.all_literal(&[on, inputs[c][row]]));
            }
            let selected = program.any_literal(&selected);
            wanted.push(program.all_literal(&[enc.dust[c], selected]));
            roots.push(program.any_literal(&local_sources));
        }
        bounded_dust_distance(program, &wanted, &roots, connections);
    }
}

fn bounded_dust_distance(
    program: &mut Program,
    wanted: &[i32],
    roots: &[i32],
    connections: &[(usize, usize, i32)],
) {
    let ranks = wanted
        .iter()
        .map(|&active| {
            if active == -1 {
                return Vec::new();
            }
            let rank = (0..4).map(|_| program.fresh()).collect::<Vec<_>>();
            let nonmax = rank.iter().map(|l| -l).collect::<Vec<_>>();
            program.add_clause(&nonmax, "가루가 켜지는 거리는 전원에서 최대 14칸");
            rank
        })
        .collect::<Vec<_>>();
    let mut incoming = roots.iter().map(|&r| vec![r]).collect::<Vec<_>>();
    for &(s, t, physical) in connections {
        if physical == -1 || wanted[s] == -1 || wanted[t] == -1 {
            continue;
        }
        let shorter = unsigned_order_witness(program, &ranks[s], &ranks[t], -1);
        incoming[t].push(program.all_literal(&[physical, wanted[s], shorter]));
    }
    for (t, mut sources) in incoming.into_iter().enumerate() {
        if wanted[t] == -1 {
            continue;
        }
        sources.push(-wanted[t]);
        program.add_clause(
            &sources,
            "켜진 가루에는 같은 행에 켜지는 전원까지 감소하는 거리 경로가 있음",
        );
    }
}

fn certificate(
    program: &mut Program,
    dust: &[i32],
    values: &[Vec<i32>],
    external: &[Vec<i32>],
    connections: &[(usize, usize, i32)],
) {
    let n = dust.len();
    let rows = values[0].len();
    let possible = dust.iter().filter(|&&lit| lit != -1).count();
    if possible == 0 {
        return;
    }
    let width = (usize::BITS - (possible - 1).leading_zeros()) as usize;
    let mut variables = |size| {
        dust.iter()
            .map(|&site| {
                let count = if site == -1 { 0 } else { size };
                (0..count).map(|_| program.fresh()).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let rank = variables(width);
    let gathered = variables(rows);
    let mut parent = vec![Vec::new(); n];
    let mut child = vec![vec![Vec::new(); rows]; n];
    for &(s, t, wire) in connections {
        if wire == -1 || s == t || dust[s] == -1 || dust[t] == -1 {
            continue;
        }
        let earlier = unsigned_order_witness(program, &rank[s], &rank[t], -1);
        let step = program.all_literal(&[wire, earlier]);
        parent[s].push(step);
        for (k, sources) in child[t].iter_mut().enumerate() {
            sources.push(program.all_literal(&[step, gathered[s][k]]));
        }
    }
    for c in 0..n {
        if dust[c] == -1 {
            continue;
        }
        let forwarded = program.any_literal(&parent[c]);
        for k in 0..rows {
            let sources = &mut child[c][k];
            sources.push(external[c][k]);
            sources.push(-gathered[c][k]);
            program.add_clause(
                sources,
                "모은 가루 전원은 외부 입력이나 더 낮은 배선에서 옴",
            );
            program.add_clause(
                &[-dust[c], -values[c][k], forwarded, gathered[c][k]],
                "끝점이 있는 더스트 묶음은 해당 행의 실제 전원을 가짐",
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::transform::place_and_route::local_placer::exact::{
        SatSolver, SolveResult, StopSignal,
    };

    #[test]
    fn fifteenth_powered_dust_needs_another_driver_beyond_it() {
        let model = rsdsl::Model::parse("bus", "rsdsl 2; model Bus;").unwrap();
        let mut p = model
            .ground(&Default::default(), Default::default())
            .unwrap();
        let mut roots = vec![-1; 16];
        roots[0] = 1;
        let boost = p.fresh();
        roots[15] = boost;
        let arcs = (0..15)
            .flat_map(|c| [(c, c + 1, 1), (c + 1, c, 1)])
            .collect::<Vec<_>>();
        bounded_dust_distance(&mut p, &[1; 16], &roots, &arcs);
        let mut sat = SatSolver::new(1);
        sat.add_stream(p.literals());
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: None,
            restart: None,
        };
        assert_eq!(sat.solve(&[-boost], &signal), SolveResult::Unsat);
        assert_eq!(sat.solve(&[boost], &signal), SolveResult::Sat);
    }

    #[test]
    fn bus_with_opposite_drivers_cannot_create_a_third_bit() {
        let model = rsdsl::Model::parse("bus", "rsdsl 2; model Bus;").unwrap();
        let mut p = model
            .ground(&Default::default(), Default::default())
            .unwrap();
        let edges = [(0, 1), (1, 2), (2, 3), (3, 0)].map(|(s, t)| (s, t, p.fresh()));
        let arcs = edges
            .into_iter()
            .flat_map(|(s, t, l)| [(s, t, l), (t, s, l)])
            .collect::<Vec<_>>();
        let v = (0..4)
            .map(|_| (0..3).map(|_| p.fresh()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let external = vec![
            vec![1, -1, -1],
            vec![-1, -1, -1],
            vec![-1, 1, -1],
            vec![-1, -1, -1],
        ];
        for &(s, t, edge) in &arcs {
            for k in 0..3 {
                p.add_clause(
                    &[-edge, -v[s][k], v[t][k]],
                    "native dust propagates in both directions",
                );
            }
        }
        certificate(&mut p, &[1; 4], &v, &external, &arcs);
        let mut sat = SatSolver::new(1);
        sat.add_stream(p.literals());
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: None,
            restart: None,
        };
        for mask in 0..16 {
            let mut expected = [1, 0, 2, 0];
            let mut assumptions = Vec::new();
            for (i, &(_, _, l)) in edges.iter().enumerate() {
                assumptions.push(if mask & (1 << i) != 0 { l } else { -l });
            }
            for _ in 0..4 {
                for (i, &(s, t, _)) in edges.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        expected[s] |= expected[t];
                        expected[t] |= expected[s];
                    }
                }
            }
            for (c, row) in v.iter().enumerate() {
                for (k, &l) in row.iter().enumerate() {
                    assumptions.push(if expected[c] & (1 << k) != 0 { l } else { -l });
                }
            }
            assert_eq!(sat.solve(&assumptions, &signal), SolveResult::Sat);
            let mut ghost = assumptions[..4].to_vec();
            ghost.push(v[1][2]);
            assert_eq!(sat.solve(&ghost, &signal), SolveResult::Unsat);
        }
    }
}
