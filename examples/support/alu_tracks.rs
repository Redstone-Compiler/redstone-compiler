//! Route a NOR graph on reusable horizontal tracks and vertical OR columns.
use std::collections::BTreeMap;

use eyre::ensure;
use redstone_compiler::transform::place_and_route::local_placer::shared::{CellKind, ExactLayout};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};

use super::alu_slice::Circuit;

#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct Track {
    x: usize,
    y: usize,
    end: usize,
    output: bool,
}

fn schedule(c: &Circuit, rows: &[usize], height: usize) -> (usize, Vec<Track>) {
    // Track assignment already guarantees disjoint lifetimes. Intersecting
    // column spans must be separated, but disjoint spans may share x.
    let mut t = vec![Track::default(); rows.len()];
    for &i in c.outputs.values() {
        t[i].output = true;
    }
    let mut owner = vec![None::<usize>; height];
    let mut columns = vec![0u128; rows.len() * 4 + 1];
    let mut vertical = 0;
    let mut first_use = vec![usize::MAX; rows.len()];
    for (i, sources) in c.gates.iter().enumerate() {
        let y = rows[i];
        let mut lo = y;
        let mut hi = y;
        let mut x = 0;
        if let Some(old) = owner[y] {
            x = t[old].end + 1 + t[old].output as usize;
        }
        for &s in sources {
            lo = lo.min(t[s].y);
            hi = hi.max(t[s].y);
            x = x.max(t[s].x + 1);
        }
        if !sources.is_empty() {
            let span = (2u128 << hi) - (1u128 << lo);
            while columns[x] & span != 0 {
                x += 1;
            }
            columns[x] |= span;
            vertical += (hi - lo) * 4;
        }
        for &s in sources {
            t[s].end = t[s].end.max(x);
            first_use[s] = first_use[s].min(x);
        }
        t[i].x = x;
        t[i].y = y;
        t[i].end = x + 1;
        owner[y] = Some(i);
    }
    // Move local switches up to their first consumers.
    for &i in c.inputs.values() {
        t[i].x = first_use[i] - 1;
    }
    let width = t.iter().map(|p| p.end + p.output as usize).max().unwrap();
    let horizontal = t.iter().map(|p| (p.end - p.x) * 3).sum::<usize>();
    (horizontal + vertical + width * height / 2, t)
}

pub fn pack(c: &Circuit, mut seed: u32) -> Vec<Track> {
    let mut last = (0..c.gates.len()).collect::<Vec<_>>();
    for (i, sources) in c.gates.iter().enumerate() {
        for &s in sources {
            last[s] = i;
        }
    }
    // Color the interval from each signal's definition to its last use.
    // A named output ends at a fixed probe, leaving its row reusable.
    let mut active = vec![];
    let mut rows = vec![];
    for (i, &end) in last.iter().enumerate() {
        if let Some(j) = active.iter().position(|&x| x < i) {
            active[j] = end;
            rows.push(j);
        } else {
            rows.push(active.len());
            active.push(end);
        }
    }
    let h = active.len() + 1;
    assert!(h < 127);
    // Bounded, deterministic threshold accepting. Score wire length
    // with a footprint penalty, gradually reducing accepted regressions.
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize
    };
    let mut best = schedule(c, &rows, h);
    let mut cost = best.0;
    const STEPS: usize = 150_000;
    for step in 0..STEPS {
        let i = next() % rows.len();
        let old = rows[i];
        let new = next() % h;
        if old == new {
            continue;
        }
        let mut trial = rows.clone();
        if next() % 8 == 0 {
            for y in &mut trial {
                if *y == old {
                    *y = new;
                } else if *y == new {
                    *y = old;
                }
            }
        } else {
            // Exchange only the connected component of overlapping
            // lifetimes in these two rows. This keeps the coloring legal.
            let mut start = i;
            let mut end = last[i];
            for j in (0..i).rev() {
                if (rows[j] == old || rows[j] == new) && last[j] >= start {
                    start = j;
                    end = end.max(last[j]);
                }
            }
            let mut j = start;
            while j <= end {
                if rows[j] == old || rows[j] == new {
                    trial[j] = if rows[j] == old { new } else { old };
                    end = end.max(last[j]);
                }
                j += 1;
            }
        }
        let candidate = schedule(c, &trial, h);
        let tolerance = ((STEPS - step) / 10).pow(2) / 2_500_000;
        if candidate.0 <= cost + next() % (1 + tolerance) {
            rows = trial;
            cost = candidate.0;
            if cost < best.0 {
                best = candidate;
            }
        }
    }
    best.1
}

pub fn layout(
    c: &Circuit,
    t: &[Track],
    opcode_pitch: usize,
) -> eyre::Result<(ExactLayout, Vec<Position>)> {
    use CellKind::*;
    use Direction::*;
    let mut cells = BTreeMap::new();
    let mut put = |x, y, z, kind| -> eyre::Result<()> {
        if matches!(kind, Dust | Repeater(_)) {
            ensure!(
                cells.insert(Position(x, y, z - 1), Solid).is_none(),
                "support collision {x} {y} {z}"
            );
        }
        ensure!(
            cells.insert(Position(x, y, z), kind).is_none(),
            "collision {x} {y} {z}"
        );
        Ok(())
    };
    // The ripple path and the shared opcode decoder can deliver several
    // pulses to the overflow logic on a single simultaneous input change.
    // Delay the two low opcode bits in hardware. The simulator still drives
    // the complete input word in one operation.
    let prefix = 2 * opcode_pitch;
    let mut delay = vec![0; t.len()];
    delay[c.inputs["op_0"]] = prefix;
    delay[c.inputs["op_1"]] = opcode_pitch;
    let mut probes = vec![];
    for (i, p) in t.iter().enumerate() {
        // A tap takes three columns (repeater, side-mounted torch,
        // staircase) and needs four rows to clear the adjacent rail.
        let (x, y) = (prefix + p.x * 3, p.y * 4);
        let sources = &c.gates[i];
        if sources.is_empty() {
            let at = x - delay[i];
            put(at, y, 1, Switch(East))?;
            put(at + 1, y, 1, Solid)?;
            put(at + 2, y, 1, Torch(West))?;
            for xx in at + 3..x + 3 {
                put(xx, y, 1, Repeater(West))?;
            }
        } else {
            let mut lo = y;
            let mut hi = y;
            for &s in sources {
                let tap = t[s].y * 4 + 2;
                put(x, tap - 1, 1, Repeater(South))?;
                put(x, tap, 1, Solid)?;
                put(x + 1, tap, 1, Torch(West))?;
                lo = lo.min(tap);
                hi = hi.max(tap);
            }
            // Merge from either side toward the destination. Repeaters
            // on odd rows never occupy a torch tap or the exit.
            for yy in lo..=hi {
                let kind = if y.abs_diff(yy) % 12 == 1 {
                    Repeater(if yy < y { South } else { North })
                } else {
                    Dust
                };
                put(x + 1, yy, 3, kind)?;
            }
            put(x + 2, y, 2, Dust)?;
        }
        let end = prefix + p.end * 3;
        for xx in x + 3..=end {
            put(
                xx,
                y,
                1,
                if (xx - x) % 12 == 4 {
                    Repeater(West)
                } else {
                    Dust
                },
            )?;
        }
        probes.push(Position(x + 3, y, 1));
        if p.output {
            put(end + 1, y, 1, Repeater(West))?;
            put(end + 2, y, 1, Solid)?;
            put(end + 3, y, 1, Torch(West))?;
        }
    }
    let dim = DimSize(
        cells.keys().map(|p| p.0).max().unwrap() + 1,
        cells.keys().map(|p| p.1).max().unwrap() + 1,
        4,
    );
    let inputs = c
        .inputs
        .iter()
        .map(|(name, &i)| {
            (
                name.clone(),
                Position(prefix + t[i].x * 3 - delay[i], t[i].y * 4, 1),
                East,
            )
        })
        .collect();
    let outputs = c
        .outputs
        .iter()
        .map(|(name, &i)| {
            (
                name.clone(),
                Position(prefix + t[i].end * 3 + 3, t[i].y * 4, 1),
            )
        })
        .collect();
    Ok((
        ExactLayout {
            dim,
            cells,
            inputs,
            outputs,
            signals: BTreeMap::new(),
            delays: BTreeMap::new(),
        },
        probes,
    ))
}
