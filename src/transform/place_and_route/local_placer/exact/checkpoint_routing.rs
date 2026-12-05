//! Geometric guidance from signals measured on an incomplete native design.
use std::collections::BTreeMap;

use rsdsl::Program;

use super::acyclic::power_edges;
use super::encode::{Encoding, TORCH_ATTACH};
use super::{CellKind, ExactTuning, NetDriver, NorNetlist};
use crate::world::position::Position;

/// A physical OR already present in the predecessor is a usable operand. A
/// flattened logic net may instead name several remote sources of that OR.
fn measured_cover(target: u64, care: u64, distances: &BTreeMap<u64, Vec<usize>>, compare_arities: bool) -> Option<Vec<u64>> {
    let target = target & care;
    let eligible: Vec<_> = distances
        .keys()
        .copied()
        .filter(|&f| f & care != 0 && f & care & !target == 0)
        .collect();
    if let Some(&signal) = eligible.iter().find(|&&f| f & care == target) {
        return Some(vec![signal]);
    }
    let cost = |recipe: &[u64]| -> usize {
        let cells = distances[&recipe[0]].len();
        (0..cells)
            .map(|c| recipe.iter().map(|f| distances[f][c]).sum())
            .min()
            .unwrap()
    };
    // Two- and three-way live buses cover the common increment. Larger
    // logical fan-ins keep the original operands and the unrestricted fallback.
    let mut best = None;
    for i in 0..eligible.len() {
        for j in i + 1..eligible.len() {
            let (a, b) = (eligible[i], eligible[j]);
            if (a | b) & care == target {
                let recipe = vec![a, b];
                let candidate = (cost(&recipe), recipe.len(), recipe);
                if best.as_ref().is_none_or(|v| candidate < *v) {
                    best = Some(candidate);
                }
            }
        }
    }
    if !compare_arities && best.is_some() {
        return best.map(|(_, _, recipe)| recipe);
    }
    for i in 0..eligible.len() {
        for j in i + 1..eligible.len() {
            for &c in &eligible[j + 1..] {
                let (a, b) = (eligible[i], eligible[j]);
                if (a | b | c) & care == target && (a|b)&care != target
                    && (a|c)&care != target && (b|c)&care != target {
                    let recipe = vec![a, b, c];
                    let candidate = (cost(&recipe), recipe.len(), recipe);
                    if best.as_ref().is_none_or(|v| candidate < *v) {
                        best = Some(candidate);
                    }
                }
            }
        }
    }
    best.map(|(_, _, recipe)| recipe)
}

/// Estimate whether the first new conductor has space at this measured tap.
/// The old cells may still move; this only scores competing operand covers.
fn open_tap(enc: &Encoding, tuning: &ExactTuning, p: Position) -> bool {
    let old = &tuning.starting_cells;
    let vacant = |q: Position| {
        enc.geometry.dim.bound_on(q) && old.get(&q).is_none_or(|k| *k == CellKind::Air)
    };
    let can_wire = |q: Position| vacant(q) && q.down().is_some_and(|floor|
        vacant(floor) || old.get(&floor) == Some(&CellKind::Solid));
    let kind = old.get(&p).copied();
    if matches!(kind, Some(CellKind::Torch(_))) && p.down().is_some_and(can_wire) {
        return true;
    }
    for d in super::encode::CARDINALS {
        if matches!(kind, Some(CellKind::Repeater(input)) if d!=input.inverse()) {
            continue;
        }
        let Some(side) = p.walk(d) else { continue; };
        if can_wire(side) { return true; }
        if kind == Some(CellKind::Dust) &&
            (side.down().is_some_and(can_wire) || can_wire(side.up())) { return true; }
    }
    false
}

#[test]
fn accessible_three_signal_cover_can_avoid_a_blocked_two_signal_cover() {
    let sources = BTreeMap::from([(3, vec![1]), (12, vec![1]), (15, vec![8]), (16, vec![1])]);
    assert_eq!(measured_cover(31, 31, &sources, false), Some(vec![15, 16]));
    assert_eq!(measured_cover(31, 31, &sources, true), Some(vec![3, 12, 16]));
}

fn reachable(
    program: &mut Program,
    enc: &Encoding,
    roots: &BTreeMap<u64, Vec<Position>>,
    needed: std::collections::BTreeSet<u64>,
    hops: usize,
    powered_paths: bool,
) -> BTreeMap<u64, Vec<i32>> {
    let mut result = BTreeMap::new();
    if hops == 0 {
        return result;
    }
    let cells = enc.geometry.len();
    let mut grouped = BTreeMap::<(usize, usize), Vec<i32>>::new();
    for edge in power_edges(&enc.relations, cells, true) {
        let feed = program.all_literal(&edge.literals(enc).collect::<Vec<_>>());
        grouped
            .entry((edge.source, edge.sink))
            .or_default()
            .push(feed);
    }
    let mut incoming = vec![Vec::new(); cells];
    for ((s, t), feeds) in grouped {
        incoming[t].push((s, program.any_literal(&feeds)));
    }
    for f in needed {
        let Some(k) = enc.classes.iter().position(|s| s.function == f) else {
            continue;
        };
        let Some(sites) = roots.get(&f) else { continue };
        let mut seen = vec![-1; cells];
        let mut carries_rows = vec![None; cells];
        for &site in sites {
            let c = enc.geometry.index(site);
            // A root is useful only if it still carries the measured signal in
            // this SAT assignment. The old positions are never set as facts.
            seen[c] = enc.class_lits[c][k];
        }
        for _ in 0..hops {
            seen = incoming
                .iter()
                .enumerate()
                .map(|(t, edges)| {
                    let mut next = vec![seen[t]];
                    for &(s, feed) in edges {
                        if seen[s] != -1 {
                            next.push(program.all_literal(&[seen[s], feed]));
                        }
                    }
                    let connected = program.any_literal(&next);
                    if !powered_paths || connected == -1 {
                        return connected;
                    }
                    let powered = *carries_rows[t].get_or_insert_with(|| {
                        let required: Vec<_> = enc.values[t].iter().enumerate()
                            .filter_map(|(row, &lit)| (f & (1 << row) != 0).then_some(lit))
                            .collect();
                        program.all_literal(&required)
                    });
                    program.all_literal(&[connected, powered])
                })
                .collect();
        }
        result.insert(f, seen);
    }
    result
}

pub(super) fn preferences(
    program: &mut Program,
    enc: &Encoding,
    net: &NorNetlist,
    tuning: &ExactTuning,
    slack: usize,
    solid_observations: &std::collections::BTreeSet<String>,
) -> Vec<i32> {
    let masks: Vec<u64> = net
        .net_values()
        .into_iter()
        .map(|rows| {
            rows.into_iter()
                .enumerate()
                .fold(0, |m, (r, b)| m | (u64::from(b) << r))
        })
        .collect();
    let mut known = BTreeMap::<u64, Vec<Position>>::new();
    let mut solids = BTreeMap::<u64, Vec<Position>>::new();
    let mut sources = BTreeMap::<u64, Vec<Position>>::new();
    for (&p, &f) in &tuning.starting_wire_functions {
        if tuning.checkpoint_solid_taps && tuning.starting_cells.get(&p) == Some(&CellKind::Solid) {
            solids.entry(f).or_default().push(p);
        } else {
            known.entry(f).or_default().push(p);
        }
        sources.entry(f).or_default().push(p);
    }
    for (name, &p) in &tuning.starting_inputs {
        if let Some(n) = net.input_net(name) {
            sources.entry(masks[n]).or_default().push(p);
        }
    }
    if tuning.prefer_device_path {
        // The extended tap is a possible root only when the native SAT
        // assignment actually powers it with its proposed waveform.
        for &(p, _, wave) in &tuning.device_phases {
            if let Some(f) = wave {
                sources.entry(f).or_default().push(p);
            }
        }
    }
    let crowded: BTreeMap<_, _> = sources.values().flatten().map(|&p| {
        let cost = if tuning.checkpoint_escape_penalty > 0 && !open_tap(enc, tuning, p) {
            tuning.checkpoint_escape_penalty
        } else { 0 };
        (p, cost)
    }).collect();
    let distance_to = |p: Position, q: Position| {
        p.0.abs_diff(q.0) + p.1.abs_diff(q.1) + p.2.abs_diff(q.2) + crowded[&q]
    };
    let distances: BTreeMap<_, Vec<_>> = sources
        .iter()
        .map(|(&f, sites)| {
            let distance = (0..enc.geometry.len())
                .map(|c| {
                    let at = enc.geometry.position(c);
                    sites
                        .iter()
                        .map(|&p| distance_to(at, p))
                        .min()
                        .unwrap()
                })
                .collect();
            (f, distance)
        })
        .collect();
    let full = u64::MAX >> (64 - enc.cases);
    let full_target = |n| enc.output_care.is_empty() || net.outputs.iter()
        .any(|(name, port)| *port == n && !enc.output_care.contains_key(name));
    let mut recipes = BTreeMap::new();
    for n in net.outputs.iter().map(|(_, n)| *n).chain(net.gates()).filter(|&n| full_target(n)) {
        if known.contains_key(&masks[n]) {
            continue;
        }
        let target = if net.nets[n].driver == NetDriver::Gate {
            full ^ masks[n]
        } else {
            masks[n]
        };
        let parents = measured_cover(target, full, &distances, tuning.checkpoint_escape_penalty > 0)
            .unwrap_or_else(|| net.nets[n].gate_inputs.iter().map(|&g| masks[g]).collect());
        if !parents.is_empty() && parents.iter().all(|f| sources.contains_key(f)) {
            if tuning.checkpoint_escape_penalty > 0 {
                tracing::info!(target, ?parents, "ranked measured operands by available routing space");
            }
            recipes.insert(n, parents);
        }
    }
    let mut partial_recipes = BTreeMap::new();
    for (name, n) in &net.outputs {
        let Some(&care) = enc.output_care.get(name) else { continue };
        for invert in [false, true] {
            let target = masks[*n] ^ if invert { full } else { 0 };
            if let Some(parents) = measured_cover(target, care, &distances, tuning.checkpoint_escape_penalty > 0) {
                if tuning.checkpoint_escape_penalty > 0 {
                    tracing::debug!(name, target, care, invert, ?parents, "ranked measured partial-output operands");
                }
                partial_recipes.insert((name.clone(), invert), parents);
            }
        }
    }
    let needed = recipes.values().chain(partial_recipes.values()).flatten().copied().collect();
    let paths = reachable(program, enc, &sources, needed, tuning.checkpoint_route_hops,
        tuning.checkpoint_powered_paths);
    let endpoints = |n: usize, at: usize| {
        recipes
            .get(&n)
            .into_iter()
            .flatten()
            .filter_map(|f| paths.get(f).map(|r| r[at]))
            .collect::<Vec<_>>()
    };
    let scores = |n: usize| -> Option<Vec<usize>> {
        let parents = recipes.get(&n)?;
        Some(
            (0..enc.geometry.len())
                .map(|c| parents.iter().map(|f| distances[f][c]).sum())
                .collect(),
        )
    };
    let mut hints = if tuning.checkpoint_junctions {
        super::checkpoint_junctions::preferences(program,enc,net,&recipes,&paths,&distances,slack,tuning.checkpoint_paired_junctions)
    } else { Vec::new() };
    if tuning.checkpoint_source_limits {
        hints.extend(super::checkpoint_junctions::source_limits(program,enc,net,tuning));
    }
    if let Some(halo) = tuning.checkpoint_route_window {
        let mut editable = vec![false; enc.geometry.len()];
        for (&n, parents) in &recipes {
            let distance = scores(n).unwrap();
            let best = *distance.iter().min().unwrap();
            for (c, _) in distance.iter().enumerate().filter(|(_, d)| **d == best) {
                let center = enc.geometry.position(c);
                for f in parents {
                    for p in sources[f].iter().filter(|p| {
                        distance_to(center, **p) == distances[f][c]
                    }) {
                        for (i, live) in editable.iter_mut().enumerate() {
                            let at = enc.geometry.position(i);
                            let outside = |v: usize, a: usize, b: usize| {
                                a.min(b).saturating_sub(v) + v.saturating_sub(a.max(b))
                            };
                            if outside(at.0, center.0, p.0)
                                + outside(at.1, center.1, p.1)
                                + outside(at.2, center.2, p.2)
                                <= halo
                            {
                                *live = true;
                            }
                        }
                    }
                }
            }
        }
        // A proposed incomplete relay can take a legal detour outside the
        // Manhattan envelope. Keep its devices and immediate contacts editable.
        for (p,_,_) in &tuning.device_phases {
            for q in std::iter::once(*p).chain(p.forwards()) {
                if enc.geometry.dim.bound_on(q) {editable[enc.geometry.index(q)]=true;}
            }
        }
        if editable.iter().any(|v| *v) {
            let mut kept = 0;
            let mut tiles = BTreeMap::<_, Vec<i32>>::new();
            for (c, _) in editable.iter().enumerate().filter(|(_, live)| !**live) {
                let p = enc.geometry.position(c);
                let previous = tuning
                    .starting_cells
                    .get(&p)
                    .copied()
                    .unwrap_or(CellKind::Air);
                let literal = if let CellKind::Switch(attach) = previous {
                    tuning
                        .starting_inputs
                        .iter()
                        .find(|(_, pos)| **pos == p)
                        .and_then(|(name, _)| net.input_net(name))
                        .and_then(|id| {
                            enc.switches
                                .iter()
                                .find(|s| s.cell == c && s.net == id && s.attach == attach)
                        })
                        .map(|s| s.lit)
                } else {
                    enc.kind_lit(c, previous)
                };
                tiles
                    .entry((p.0 / 2, p.1 / 2, p.2 / 2))
                    .or_default()
                    .push(literal.unwrap_or(-1));
                kept += 1;
            }
            hints.extend(tiles.into_values().map(|lits| program.all_literal(&lits)));
            tracing::info!(
                editable = editable.len() - kept,
                total = editable.len(),
                halo,
                "reversible route repair window"
            );
        }
    }
    for (name, n) in &net.outputs {
        let n = *n;
        let eligible: Vec<_> = enc
            .output_sites
            .iter()
            .filter(|p| &p.name == name)
            .collect();
        let mut picks = Vec::new();
        let solid_output = solid_observations.contains(name);
        let care = enc.output_care.get(name).copied().unwrap_or(full);
        for (_, found) in known.iter().filter(|(f,_)|!solid_output && (**f ^ masks[n]) & care == 0) {
            picks.extend(
                eligible
                    .iter()
                    .filter(|p| found.contains(&enc.geometry.position(p.cell)))
                    .map(|p| p.lit),
            );
        }
        for (&wave, blocks) in solids.iter().filter(|(f,_)| (**f ^ masks[n]) & care == 0) {
            if let Some(k) = enc.classes.iter().position(|label| label.function == wave) {
                for &p in blocks {
                    let source = enc.geometry.index(p);
                    if solid_output {
                        if let Some(port) = eligible.iter().find(|a| a.cell == source) {
                            picks.push(port.lit);
                        }
                        continue;
                    }
                    for (slot, dir) in super::encode::CARDINALS.iter().enumerate() {
                        let Some(cell) = enc.geometry.step(source, dir.inverse()) else { continue; };
                        if let Some(port) = eligible.iter().find(|a| a.cell == cell) {
                            // Repeaters read weak and strong solid power. Dust would
                            // additionally require a strong driver on the solid.
                            picks.push(program.all_literal(&[enc.solid[source], enc.class_lits[source][k],
                                enc.repeater[cell][slot], port.lit]));
                        }
                    }
                }
            }
        }
        if !solid_output {
            for (_, blocks) in solids.iter().filter(|(wave, _)| (**wave ^ !masks[n]) & care == 0) {
                for &position in blocks {
                    let support = enc.geometry.index(position);
                    for (slot, direction) in TORCH_ATTACH.iter().enumerate() {
                        let Some(cell) = enc.geometry.step(support, direction.inverse()) else { continue; };
                        if let Some(port) = eligible.iter().find(|site| site.cell == cell) {
                            // The requested output determines the polarity on
                            // its support, even when only some rows are cared.
                            picks.push(program.all_literal(&[
                                enc.solid[support], enc.torch[cell][slot], port.lit,
                            ]));
                        }
                    }
                }
            }
        }
        if picks.is_empty() && enc.output_care.contains_key(name) {
            for invert in [false, true] {
                let Some(operands) = partial_recipes.get(&(name.clone(), invert)) else { continue };
                let score = |at: usize| operands.iter().map(|f| distances[f][at]).sum::<usize>();
                let best = (0..enc.geometry.len()).map(score).min().unwrap();
                for site in &eligible {
                    let mut consider = |at, mut guards: Vec<i32>| {
                        if score(at) <= best + slack {
                            guards.extend(operands.iter().filter_map(|f| paths.get(f).map(|v| v[at])));
                            picks.push(program.all_literal(&guards));
                        }
                    };
                    if invert {
                        for (d, &attach) in TORCH_ATTACH.iter().enumerate() {
                            if let Some(base) = enc.geometry.step(site.cell, attach) {
                                consider(base, vec![site.lit, enc.torch[site.cell][d]]);
                            }
                        }
                    } else {
                        consider(site.cell, vec![site.lit]);
                    }
                }
            }
        }
        if picks.is_empty() {
            if let Some(distance) = scores(n) {
                if let Some(best) = eligible.iter().map(|s| distance[s.cell]).min() {
                    picks.extend(
                        eligible
                            .iter()
                            .filter(|s| distance[s.cell] <= best + slack)
                            .map(|p| {
                                if net.nets[n].driver != NetDriver::Or {
                                    return p.lit;
                                }
                                let mut arms = endpoints(n, p.cell);
                                arms.push(p.lit);
                                program.all_literal(&arms)
                            }),
                    );
                }
            }
        }
        if !picks.is_empty() {
            hints.push(program.any_literal(&picks));
        }
    }
    for n in net.gates().filter(|&n| !known.contains_key(&masks[n])) {
        let Some(distance) = scores(n) else { continue };
        let Some(k) = enc.classes.iter().position(|s| s.function == masks[n]) else {
            continue;
        };
        let best = *distance.iter().min().unwrap();
        let mut picks = Vec::new();
        for c in 0..distance.len() {
            let mut dirs = Vec::new();
            for (d, &attach) in TORCH_ATTACH.iter().enumerate() {
                let Some(base) = enc.geometry.step(c, attach) else { continue; };
                // Converging inputs drive the torch's support. Its head is
                // necessarily one block farther in a zero-slack unary repair.
                if distance[base] <= best + slack {
                    let mut arms = endpoints(n, base);
                    arms.push(enc.torch[c][d]);
                    dirs.push(program.all_literal(&arms));
                }
            }
            if !dirs.is_empty() {
                let torch = program.any_literal(&dirs);
                picks.push(program.all_literal(&[torch, enc.class_lits[c][k]]));
            }
        }
        hints.push(program.any_literal(&picks));
    }
    hints
}
