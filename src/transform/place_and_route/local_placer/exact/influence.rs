//! A signal which varies with a primary input has a physical path from that
//! switch. Contracting regions can introduce extra paths but cannot lose a
//! real path. All cells, their kinds, and all crossing edges remain SAT choices.
use std::collections::BTreeMap;

use rsdsl::formula::{unsigned_order_witness, ClauseSink};

use super::cnf::Lit;
use super::encode::{Encoding, SinkKind, SourceKind, TORCH_ATTACH};
use super::netlist::{NetId, NorNetlist};
use crate::world::position::{DimSize, Position};

pub(super) enum Forest {
    Inputs,
    IrreducibleSignals,
    AnyDriver,
}

#[derive(Clone, Copy)]
enum Origin {
    AnyDriver,
    Input { net: NetId, bit: usize },
    PassiveSignal(usize),
}

pub(super) fn encode(
    enc: &Encoding,
    netlist: &NorNetlist,
    program: &mut rsdsl::Program,
    side: usize,
    forest: Forest,
) {
    let DimSize(x, y, z) = enc.geometry.dim;
    let nx = x.div_ceil(side);
    let ny = y.div_ceil(side);
    let count = nx * ny * z.div_ceil(side);
    let regions = (0..enc.geometry.len())
        .map(|cell| {
            let Position(x, y, z) = enc.geometry.position(cell);
            x / side + nx * (y / side + ny * (z / side))
        })
        .collect::<Vec<_>>();
    let origins = match forest {
        Forest::AnyDriver => vec![Origin::AnyDriver],
        Forest::IrreducibleSignals => {
            enc.classes
                .iter()
                .enumerate()
                .filter_map(|(k, target)| {
                    // For at least one on-case, only the target class itself can
                    // supply that bit without also powering an off-case of the target.
                    let smaller = enc
                        .classes
                        .iter()
                        .filter(|s| {
                            s.function != target.function && s.function & !target.function == 0
                        })
                        .fold(0, |bits, s| bits | s.function);
                    (target.function & !smaller != 0).then_some(Origin::PassiveSignal(k))
                })
                .collect::<Vec<_>>()
        }
        Forest::Inputs => netlist
            .input_names()
            .iter()
            .enumerate()
            .map(|(bit, name)| Origin::Input {
                net: netlist.input_net(name).unwrap(),
                bit,
            })
            .collect(),
    };
    for origin in origins {
        let dependent = match origin {
            Origin::AnyDriver => Vec::new(),
            Origin::PassiveSignal(class) => vec![class],
            Origin::Input { bit, .. } => enc
                .classes
                .iter()
                .enumerate()
                .filter_map(|(index, c)| {
                    (0..enc.cases)
                        .any(|k| ((c.function >> k) ^ (c.function >> (k ^ (1 << bit)))) & 1 != 0)
                        .then_some(index)
                })
                .collect(),
        };
        let varies = enc
            .class_lits
            .iter()
            .enumerate()
            .map(|(c,cell)| {
                if enc.raw_truth_bits {
                    match origin {
                        Origin::Input { bit, .. } => {
                            let mut changes = Vec::new();
                            let flip = 1 << bit;
                            for low in (0..enc.cases).filter(|low| low & flip == 0) {
                                let a = enc.values[c][low];
                                let b = enc.values[c][low | flip];
                                changes.push(program.all_literal(&[a, -b]));
                                changes.push(program.all_literal(&[-a, b]));
                            }
                            return program.any_literal(&changes);
                        }
                        Origin::AnyDriver => return program.any_literal(&enc.values[c]),
                        Origin::PassiveSignal(_) => unreachable!("requires the finite vocabulary"),
                    }
                }
                if matches!(origin, Origin::AnyDriver) {
                    // The zero class also describes unpowered solid blocks; Air
                    // has no Carry value at all. Neither needs a path.
                    return program.any_literal(&cell[1..]);
                }
                let signals = dependent.iter().map(|&k| cell[k]).collect::<Vec<_>>();
                program.any_literal(&signals)
            })
            .collect::<Vec<_>>();
        let mut crossings = BTreeMap::<(usize, usize), Vec<Lit>>::new();
        let mut arc = |from: usize, to: usize, lit: Lit| {
            if regions[from] != regions[to] && !enc.cnf.is_false(lit) {
                crossings
                    .entry((regions[from], regions[to]))
                    .or_default()
                    .push(lit);
            }
        };
        for feed in &enc.relations {
            if regions[feed.source] == regions[feed.sink] {
                continue;
            }
            // Weak power can mask an independent strong component at a solid.
            // Keep its strong-to-dust edge even when the full class is invariant.
            let lit = if matches!(origin, Origin::AnyDriver)
                || (feed.source_kind == SourceKind::Solid && feed.sink_kind == SinkKind::Dust)
            {
                feed.lit
            } else {
                program.all_literal(&[feed.lit, varies[feed.source]])
            };
            arc(feed.source, feed.sink, lit);
        }
        let mut starts = vec![Vec::new(); count];
        for (cell, torches) in enc.torch.iter().enumerate() {
            match origin {
                Origin::AnyDriver => starts[regions[cell]].push(program.any_literal(torches)),
                Origin::PassiveSignal(_) => {
                    let torch = program.any_literal(torches);
                    starts[regions[cell]].push(program.all_literal(&[torch, varies[cell]]));
                }
                Origin::Input { .. } => {
                    for (lit, direction) in torches.iter().zip(TORCH_ATTACH) {
                        if let Some(base) = enc.geometry.step(cell, direction) {
                            if regions[base] != regions[cell] {
                                arc(base, cell, program.all_literal(&[*lit, varies[cell]]));
                            }
                        }
                    }
                }
            }
        }
        let mut incoming = vec![Vec::new(); count];
        for ((from, to), edges) in crossings {
            incoming[to].push((from, program.any_literal(&edges)));
        }
        let input = match origin {
            Origin::AnyDriver => None,
            Origin::Input { net, .. } => Some(net),
            Origin::PassiveSignal(k) => enc.classes[k].input,
        };
        for switch in &enc.switches {
            if matches!(origin, Origin::AnyDriver) || Some(switch.net) == input {
                starts[regions[switch.cell]].push(switch.lit);
            }
        }
        // A source-rooted spanning tree suffices; other physical edges may
        // still form cycles. No upper bound below the longest simple path.
        let bits = usize::BITS - (count - 1).leading_zeros();
        let reachable = (0..count).map(|_| program.fresh()).collect::<Vec<_>>();
        let ranks = (0..count)
            .map(|_| (0..bits).map(|_| program.fresh()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        for (to, sources) in incoming.iter().enumerate() {
            let mut predecessors = vec![-reachable[to], program.any_literal(&starts[to])];
            for &(from, edge) in sources {
                let lt = unsigned_order_witness(program, &ranks[from], &ranks[to], -1);
                predecessors.push(program.all_literal(&[reachable[from], edge, lt]));
            }
            program.add_clause(
                &predecessors,
                "원천까지의 경로는 각 경계에서 더 가까운 구역으로 이어짐",
            );
        }
        for (cell, &region) in regions.iter().enumerate() {
            program.add_clause(
                &[-varies[cell], reachable[region]],
                "신호를 공급하는 원천에서 이 구역까지 물리 경로가 필요",
            );
        }
    }
}

/// Feeds into a solid can produce two different signals. Dust only observes
/// the strong component; repeaters and attached torches observe total power.
fn inversion_arcs(enc: &Encoding) -> BTreeMap<(usize, usize, bool), Vec<Lit>> {
    let cells = enc.geometry.len();
    let mut pairs = BTreeMap::<(usize, usize, bool), Vec<Lit>>::new();
    for f in &enc.relations {
        let from = if f.source_kind == SourceKind::Solid && f.sink_kind == SinkKind::Dust {
            cells + f.source
        } else {
            f.source
        };
        let to = if f.sink_kind == SinkKind::Solid
            && matches!(
                f.source_kind,
                SourceKind::Torch | SourceKind::Switch | SourceKind::Repeater
            ) {
            cells + f.sink
        } else {
            f.sink
        };
        pairs.entry((from, to, false)).or_default().push(f.lit);
    }
    for c in 0..cells {
        pairs
            .entry((cells + c, c, false))
            .or_default()
            .push(enc.solid[c]);
        for (&torch, direction) in enc.torch[c].iter().zip(TORCH_ATTACH) {
            if !enc.cnf.is_false(torch) {
                if let Some(support) = enc.geometry.step(c, direction) {
                    pairs.entry((support, c, true)).or_default().push(torch);
                }
            }
        }
    }
    pairs
}

/// Assign an inversion depth to every signal. Passive edges never decrease
/// depth. Entering a torch from its support strictly increases it. These
/// difference constraints are feasible iff no directed cycle contains a
/// torch. A simple path crosses at most one torch per physical cell.
pub(super) fn feedback_order(enc: &Encoding, program: &mut rsdsl::Program) {
    let cells = enc.geometry.len();
    let bits = usize::BITS - cells.leading_zeros();
    // The second node per cell represents just its strong power. This
    // prevents a weak dust input to a solid from driving other dust.
    let depth = (0..2 * cells)
        .map(|_| (0..bits).map(|_| program.fresh()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    for ((from, to, strict), feeds) in inversion_arcs(enc) {
        let order = unsigned_order_witness(
            program,
            &depth[from],
            &depth[to],
            if strict { -1 } else { 1 },
        );
        for active in feeds {
            program.add_clause(
                &[-active, order],
                "배선의 반전 단계는 감소하지 않고 토치를 지나면 증가",
            );
        }
    }
}

/// A coordinate-free branching preference. Use the inversion levels of the
/// RTL fan-ins while looking for a first layout. Tying equal truth functions
/// at different sites to the same level is only a preference: all of the
/// ordering implications are disabled by setting the selector false.
pub(super) fn prefer_logical_order(
    enc: &Encoding,
    netlist: &NorNetlist,
    program: &mut rsdsl::Program,
) -> Option<Lit> {
    let rows = netlist.net_values();
    let mask = if enc.cases == 64 {
        u64::MAX
    } else {
        (1u64 << enc.cases) - 1
    };
    let functions = rows
        .iter()
        .map(|r| {
            r.iter()
                .enumerate()
                .fold(0, |f, (i, &on)| f | (u64::from(on) << i))
        })
        .collect::<Vec<_>>();
    let mut levels = BTreeMap::<u64, usize>::new();
    let mut edges = Vec::new();
    for (i, net) in netlist.nets.iter().enumerate() {
        let f = functions[i];
        levels.insert(f, 0);
        levels.insert(f ^ mask, 0);
        if !net.gate_inputs.is_empty() {
            if net.driver != super::netlist::NetDriver::Gate {
                return None;
            }
            for &source in &net.gate_inputs {
                edges.push((functions[source], f ^ mask, 0));
            }
            edges.push((f ^ mask, f, 1));
        }
    }
    for step in 0..levels.len() {
        let mut changed = false;
        for &(from, to, delta) in &edges {
            let d = levels[&from] + delta;
            if d > levels[&to] {
                levels.insert(to, d);
                changed = true;
            }
        }
        if !changed {
            break;
        }
        if step + 1 == levels.len() {
            return None;
        }
    }
    let max = *levels.values().max()?;
    if max == 0 {
        return None;
    }
    let cells = enc.geometry.len();
    let prefer = program.fresh();
    let mut depth = Vec::with_capacity(2 * cells);
    for classes in &enc.class_lits {
        let row = (1..=max)
            .map(|d| {
                let accepted = enc
                    .classes
                    .iter()
                    .enumerate()
                    .filter(|(_, k)| levels.get(&k.function).is_some_and(|n| *n >= d))
                    .map(|(k, _)| classes[k])
                    .collect::<Vec<_>>();
                program.any_literal(&accepted)
            })
            .collect::<Vec<_>>();
        depth.push(row);
    }
    for _ in 0..cells {
        depth.push((0..max).map(|_| program.fresh()).collect());
    }
    for ((from, to, strict), sources) in inversion_arcs(enc) {
        let active = program.any_literal(&sources);
        if strict {
            program.add_clause(&[-prefer, -active, depth[to][0]], "선호하는 논리 반전 깊이");
            program.add_clause(
                &[-prefer, -active, -depth[from][max - 1]],
                "선호하는 논리 반전 깊이",
            );
        }
        for (lo, hi) in depth[from]
            .iter()
            .zip(depth[to].iter().skip(usize::from(strict)))
        {
            program.add_clause(
                &[-prefer, -active, -lo, *hi],
                "선호하는 논리 단계 사이의 물리 연결",
            );
        }
    }
    tracing::info!(
        max,
        "whole-model search preference computed from NOR fan-ins"
    );
    Some(prefer)
}

/// In an acyclic circuit, look at the first torch producing each truth
/// function in causal order. Every on-row of its support must come from an
/// input or an earlier torch. Passive paths only OR their actual sources.
/// Repeated copies of the same function can have arbitrary physical depths.
pub(super) fn source_derivation(enc: &Encoding, program: &mut rsdsl::Program) {
    let funcs = &enc.classes;
    let bits = usize::BITS - funcs.len().leading_zeros();
    let rank: Vec<Vec<Lit>> = funcs
        .iter()
        .map(|_| (0..bits).map(|_| program.fresh()).collect())
        .collect();
    let is_torch: Vec<_> = enc.torch.iter().map(|k| program.any_literal(k)).collect();
    let mut sources = Vec::new();
    let mut used = Vec::new();
    for k in 0..funcs.len() {
        let sites = enc.class_lits.iter().map(|row| row[k]).collect::<Vec<_>>();
        let drivers = sites
            .iter()
            .zip(&is_torch)
            .map(|(&class, &torch)| program.all_literal(&[class, torch]))
            .collect::<Vec<_>>();
        sources.push(program.any_literal(&drivers));
        used.push(program.any_literal(&sites));
    }
    let full = u64::MAX >> (64 - enc.cases);
    for (k, f) in funcs.iter().enumerate() {
        for (target, condition, needs_earlier) in [
            (f.function, used[k], false),
            (full ^ f.function, sources[k], true),
        ] {
            let mut rows = target;
            let mut origins = Vec::new();
            for (j, g) in funcs.iter().enumerate() {
                if g.function == 0 || g.function & !target != 0 {
                    continue;
                }
                if g.input.is_some() {
                    rows &= !g.function;
                } else {
                    origins.push((j, g.function));
                }
            }
            if rows == 0 {
                continue;
            }
            let origins = origins
                .into_iter()
                .filter(|(_, mask)| mask & rows != 0)
                .map(|(j, mask)| {
                    let origin = if needs_earlier {
                        let earlier = unsigned_order_witness(program, &rank[j], &rank[k], -1);
                        program.all_literal(&[sources[j], earlier])
                    } else {
                        sources[j]
                    };
                    (origin, mask)
                })
                .collect::<Vec<_>>();
            let mut obligations = std::collections::BTreeSet::new();
            while rows != 0 {
                let bit = 1u64 << rows.trailing_zeros();
                rows ^= bit;
                obligations.insert(
                    origins
                        .iter()
                        .filter(|(_, m)| m & bit != 0)
                        .map(|(lit, _)| *lit)
                        .collect::<Vec<_>>(),
                );
            }
            for mut proof in obligations {
                proof.push(-condition);
                program.add_clause(&proof, "실제로 쓰인 신호는 스위치와 앞선 토치에서 유도");
            }
        }
    }
}

/// Pick the hardest on-row of each signal: the row that can come from the
/// fewest vocabulary functions. Along a passive edge the driver's function
/// is a subset of the receiver's (including strong-power bypasses). Strict
/// subsets cannot form a cycle. For equal functions the chosen row is the
/// same, so shortest distances from its real sources break all other cycles.
/// Thus a single shared forest witnesses these different rows simultaneously.
pub(super) fn signal_forest(enc: &Encoding, program: &mut rsdsl::Program) {
    let rows: Vec<_> = enc
        .classes
        .iter()
        .map(|f| {
            (0..enc.cases)
                .filter(|&k| f.function & (1 << k) != 0)
                .min_by_key(|&k| {
                    enc.classes
                        .iter()
                        .filter(|g| g.function & !f.function == 0 && g.function & (1 << k) != 0)
                        .count()
                })
        })
        .collect();
    ranked_signal_layer(enc, program, &rows);
}

pub(super) fn ranked_signal_layer(
    enc: &Encoding,
    program: &mut rsdsl::Program,
    rows: &[Option<usize>],
) {
    let selected: Vec<Vec<_>> = enc
        .class_lits
        .iter()
        .map(|at| {
            (0..enc.cases)
                .map(|k| {
                    let choices = rows
                        .iter()
                        .zip(at)
                        .filter_map(|(r, &l)| (*r == Some(k)).then_some(l))
                        .collect::<Vec<_>>();
                    program.any_literal(&choices)
                })
                .collect()
        })
        .collect();
    let cells = enc.geometry.len();
    let bits = usize::BITS - (cells - 1).leading_zeros();
    let rank: Vec<Vec<_>> = (0..cells)
        .map(|_| (0..bits).map(|_| program.fresh()).collect())
        .collect();
    let mut incoming: Vec<_> = enc.torch.iter().map(|k| k.to_vec()).collect();
    for switch in &enc.switches {
        incoming[switch.cell].push(switch.lit);
    }
    let mut peers = BTreeMap::<(usize, usize), Vec<Lit>>::new();
    for edge in super::acyclic::power_edges(&enc.relations, cells, true) {
        if edge.source == edge.sink {
            continue;
        }
        let physical = program.all_literal(&edge.literals(enc).collect::<Vec<_>>());
        peers
            .entry((edge.source, edge.sink))
            .or_default()
            .push(physical);
    }
    for ((s, t), options) in peers {
        let parent = program.fresh();
        let edge = program.any_literal(&options);
        let earlier = unsigned_order_witness(program, &rank[s], &rank[t], -1);
        program.add_clause(&[-parent, edge], "전원 경로는 실제 배선을 따름");
        program.add_clause(&[-parent, earlier], "원천까지 단계 감소");
        for (k, &chosen) in selected[t].iter().enumerate() {
            if !enc.cnf.is_false(chosen) {
                program.add_clause(
                    &[-parent, -chosen, enc.values[s][k]],
                    "신호별 대표 입력에서 원천이 켜짐",
                );
            }
        }
        incoming[t].push(parent);
    }
    for (c, mut parents) in incoming.into_iter().enumerate() {
        let needed = enc.class_lits[c]
            .iter()
            .zip(rows)
            .filter_map(|(&l, r)| r.is_some().then_some(l))
            .collect::<Vec<_>>();
        parents.push(-program.any_literal(&needed));
        program.add_clause(&parents, "켜지는 신호마다 스위치나 토치까지 경로가 존재");
    }
}
