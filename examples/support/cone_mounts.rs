//! Probe a short physical feed into one prospective NOR support. Return only
//! SAT decision polarities. Native Exact still chooses every block and port.
use redstone_compiler::transform::place_and_route::placed_node::PlacedNode;
use redstone_compiler::world::World;
use redstone_compiler::world::block::{Block, BlockKind};

use super::*;

pub(crate) fn device(p: Position, kind: CellKind) -> Block {
    match kind {
        CellKind::Air => Block::default(),
        CellKind::Solid => PlacedNode::new_cobble(p).block,
        CellKind::Dust => PlacedNode::new_redstone(p).block,
        CellKind::Repeater(dir) => PlacedNode::new_repeater(p, dir).block,
        CellKind::Torch(direction) => Block {
            kind: BlockKind::Torch { is_on: true },
            direction,
        },
        CellKind::Switch(direction) => Block {
            kind: BlockKind::Switch { is_on: false },
            direction,
        },
    }
}

pub(super) fn suggest(
    cfg: &ExactPlacerConfig,
    target: u64,
    invert: bool,
    max_ms: u64,
) -> Vec<(Position, CellKind, Option<u64>)> {
    let until = Instant::now() + Duration::from_millis(max_ms);
    let t = &cfg.tuning;
    let dim = cfg.dim;
    let old = &t.starting_cells;
    let base_world = World {
        size: dim,
        blocks: old.iter().map(|(&p, &k)| (p, device(p, k))).collect(),
    };
    // Stable waveform checks on old torches discard guesses which drive a
    // neighbouring original gate. The simulation is only for heuristic choice.
    let watched = old
        .iter()
        .filter_map(|(p, k)| {
            matches!(k, CellKind::Torch(_))
                .then(|| t.starting_wire_functions.get(p).map(|&f| (*p, f)))
                .flatten()
        })
        .collect::<Vec<_>>();
    let pins = t.starting_inputs.values().copied().collect::<Vec<_>>();
    if pins.len() != 4 {
        return Vec::new();
    }
    let inspect = |changes: &[(Position, CellKind)], probe: Position, wanted: u64| {
        let mut world = base_world.clone();
        world
            .blocks
            .extend(changes.iter().map(|&(p, k)| (p, device(p, k))));
        let Ok(initial) = Simulator::from_settled_with_limits_and_trace(&world, 512, 50000, 0)
        else {
            return false;
        };
        let order = [0, 15, 3, 5, 6, 9, 10, 12, 1, 2, 4, 8, 7, 11, 13, 14];
        for row in order {
            let mut sim = initial.clone();
            if sim
                .drive_inputs_with_limits(
                    pins.iter()
                        .enumerate()
                        .map(|(i, &p)| (p, row & (1 << i) != 0))
                        .collect(),
                    512,
                    50000,
                )
                .is_err()
                || sim.world()[probe].kind.is_powered() != (wanted & (1 << row) != 0)
                || watched
                    .iter()
                    .any(|(p, f)| sim.world()[*p].kind.is_powered() != (*f & (1 << row) != 0))
            {
                return false;
            }
        }
        true
    };
    let taps = super::cone_room::sources(
        &t.starting_wire_functions,
        t.starting_inputs.iter().map(|(n, p)| (n.as_str(), *p)),
        target,
    );
    let mut bases = Vec::new();
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                let p = Position(x, y, z);
                if old.get(&p).is_some_and(|k| *k != CellKind::Solid) {
                    continue;
                }
                let mut cover = 0;
                let mut nearby = 0usize;
                for (&f, sites) in &taps {
                    for q in sites {
                        let d = x.abs_diff(q.0) + y.abs_diff(q.1) + z.abs_diff(q.2);
                        if d <= 3 {
                            cover |= f;
                            nearby += 4 - d;
                        }
                    }
                }
                if cover == target {
                    bases.push((std::cmp::Reverse(nearby), p));
                }
            }
        }
    }
    bases.sort();
    let directions = [
        Direction::East,
        Direction::West,
        Direction::South,
        Direction::North,
        Direction::Bottom,
    ];
    for (_, base) in bases {
        if Instant::now() >= until {
            break;
        }
        let new_base = old.get(&base) != Some(&CellKind::Solid);
        let initial = if new_base {
            vec![(base, CellKind::Solid)]
        } else {
            Vec::new()
        };
        let mut options = vec![initial.clone()];
        for &d in &directions {
            let Some(w) = base
                .walk(d.inverse())
                .filter(|p| dim.bound_on(*p) && !old.contains_key(p))
            else {
                continue;
            };
            let Some(floor) = w.down() else {
                continue;
            };
            if !dim.bound_on(floor) || old.get(&floor).is_some_and(|k| *k != CellKind::Solid) {
                continue;
            }
            let mut start = initial.clone();
            if floor != base && !old.contains_key(&floor) {
                start.push((floor, CellKind::Solid));
            }
            let mut dust = start.clone();
            dust.push((w, CellKind::Dust));
            options.push(dust);
            if d.is_cardinal() {
                start.push((w, CellKind::Repeater(d.inverse())));
                options.push(start);
            }
        }
        for mut changes in options {
            if Instant::now() >= until {
                return Vec::new();
            }
            if !invert {
                for (j, &(port, k)) in changes.iter().enumerate() {
                    if matches!(k, CellKind::Dust | CellKind::Repeater(_))
                        && inspect(&changes, port, target)
                    {
                        return changes
                            .into_iter()
                            .enumerate()
                            .map(|(i, (p, k))| (p, k, (i == j).then_some(target)))
                            .collect();
                    }
                }
            }
            if !inspect(&changes, base, target) {
                continue;
            }
            for &attach in &directions {
                let Some(port) = base.walk(attach.inverse()).filter(|p| {
                    dim.bound_on(*p) && !old.contains_key(p) && changes.iter().all(|(q, _)| p != q)
                }) else {
                    continue;
                };
                let wave = if invert { 0xffff ^ target } else { target };
                let size = changes.len();
                if invert {
                    changes.push((port, CellKind::Torch(attach)));
                } else {
                    let Some(floor) = port.down() else {
                        continue;
                    };
                    if attach.is_cardinal() && old.get(&floor).is_none_or(|k| *k == CellKind::Solid)
                    {
                        if !old.contains_key(&floor) && !changes.iter().any(|(p, _)| *p == floor) {
                            changes.push((floor, CellKind::Solid));
                        }
                        changes.push((port, CellKind::Repeater(attach)));
                    } else {
                        continue;
                    }
                }
                if inspect(&changes, port, wave) {
                    return changes
                        .into_iter()
                        .map(|(p, k)| {
                            (
                                p,
                                k,
                                if p == base {
                                    Some(target)
                                } else if p == port {
                                    Some(wave)
                                } else {
                                    None
                                },
                            )
                        })
                        .collect();
                }
                changes.truncate(size);
            }
        }
    }
    Vec::new()
}
