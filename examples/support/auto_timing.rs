//! Arrival times in simulator event batches. Each repeater in this geometry
//! takes its programmed delay plus two batches, and a torch tap costs one.
//! For every segment we solve min <= t[to] - t[from] <= max. A positive
//! cycle precludes that schedule. Replay remains the acceptance criterion.
use std::collections::BTreeMap;

use eyre::{ensure, ContextCompat};
use redstone_compiler::physical_cell::{CellGlyph, PhysicalCellDocument};
use redstone_compiler::world::position::Position;

use super::auto_place::Track;
use super::nor_plan::Plan;

type TimeId = usize;
#[derive(Default)]
struct Network {
    size: usize,
    arcs: Vec<(TimeId, TimeId, i32, i32)>,
    repeaters: Vec<(TimeId, TimeId, Vec<Position>)>,
}
impl Network {
    fn node(&mut self) -> TimeId {
        let n = self.size;
        self.size += 1;
        n
    }
    fn wire(&mut self, a: TimeId, b: TimeId, sites: Vec<Position>) {
        let len = sites.len() as i32;
        self.arcs.push((a, b, 3 * len, 6 * len));
        if len > 0 {
            self.repeaters.push((a, b, sites));
        }
    }
    fn solve(&self) -> Option<Vec<i32>> {
        let mut ts = vec![0; self.size];
        for _ in 0..self.size {
            let mut changed = false;
            for &(a, b, min, max) in &self.arcs {
                if ts[b] < ts[a] + min {
                    ts[b] = ts[a] + min;
                    changed = true;
                }
                if ts[a] < ts[b] - max {
                    ts[a] = ts[b] - max;
                    changed = true;
                }
            }
            if !changed {
                return Some(ts);
            }
        }
        None
    }
}

// The upper dust column is split into arms that merge at its center.
// Work outwards from there. Each repeater sits one site before the
// center or twelve sites before the preceding repeater. All taps
// within a dust segment must agree on its arrival time, up to skew.
pub fn schedule(plan: &Plan, tracks: &mut [Track], skew: i32) -> Option<BTreeMap<Position, usize>> {
    let mut net = Network::default();
    let epoch = net.node();
    let mut taps = vec![BTreeMap::new(); tracks.len()];
    for (i, t) in tracks.iter().enumerate() {
        let center = net.node();
        if i < plan.inputs.len() {
            let first = plan
                .rows
                .iter()
                .enumerate()
                .filter(|(_, r)| r.contains(&i))
                .map(|(j, _)| tracks[j].x)
                .min()
                .unwrap_or(3);
            net.arcs.push((epoch, center, 3, 6 * (first - 2) as i32));
            taps[i].insert(first, center);
        } else {
            let probe = net.node();
            net.wire(center, probe, vec![Position(2 * t.x + 3, 2 * t.y, 1)]);
            taps[i].insert(t.x + 3, probe);
            for below in [false, true] {
                let mut segs = vec![center];
                for &s in &plan.rows[i] {
                    let u = tracks[s];
                    if (u.y < t.y) != below {
                        continue;
                    }
                    let dist = t.y.abs_diff(u.y).div_ceil(6);
                    while segs.len() <= dist {
                        let offset = 1 + 12 * (segs.len() - 1);
                        let y = if below {
                            2 * t.y - offset
                        } else {
                            2 * t.y + offset
                        };
                        let v = net.node();
                        net.wire(v, *segs.last().unwrap(), vec![Position(2 * t.x - 2, y, 4)]);
                        segs.push(v);
                    }
                    let from = *taps[s].entry(t.x).or_insert_with(|| net.node());
                    net.arcs.push((from, segs[dist], 1 - skew, 1 + skew));
                }
            }
        }
    }
    for (i, row) in taps.iter().enumerate() {
        let mut prev = None;
        for (&x, &id) in row {
            if let Some((u, source)) = prev {
                net.wire(
                    source,
                    id,
                    (u + 1..=x)
                        .map(|k| Position(2 * k - 3, 2 * tracks[i].y, 1))
                        .collect(),
                );
            }
            prev = Some((x, id));
        }
    }
    let ts = net.solve()?;
    // Move each lever up to its first consumer, leaving just enough
    // repeater sites to realize the required delay from the common epoch.
    for (i, t) in tracks.iter_mut().take(plan.inputs.len()).enumerate() {
        let (&first, &id) = taps[i].first_key_value()?;
        let span = ((ts[id] - ts[epoch]) as usize).div_ceil(6);
        t.x = first - span - 2;
        net.wire(
            epoch,
            id,
            (first - span + 1..=first)
                .map(|k| Position(2 * k - 3, 2 * t.y, 1))
                .collect(),
        );
    }
    let mut delays = BTreeMap::new();
    for (a, b, sites) in net.repeaters {
        let n = sites.len();
        let delay = (ts[b] - ts[a]) as usize - 2 * n;
        for (j, p) in sites.into_iter().enumerate() {
            delays.insert(p, delay / n + usize::from(j < delay % n));
        }
    }
    Some(delays)
}

// Layout export shares one glyph per direction. Split it by delay so
// the editable RCELL and the NBT encode identical repeater settings.
pub fn apply(
    doc: &mut PhysicalCellDocument,
    delays: &BTreeMap<Position, usize>,
) -> eyre::Result<()> {
    let mut letters = ('A'..='Z')
        .filter(|k| !doc.glyphs.contains_key(k))
        .collect::<Vec<_>>();
    for (&Position(x, y, z), &delay) in delays {
        let plane = doc
            .planes
            .iter_mut()
            .find(|p| p.fixed == x)
            .context("no plane")?;
        let row = plane.rows.get_mut(&z).context("no row")?;
        let code = *row.as_bytes().get(y).context("missing repeater")? as char;
        let mut glyph = doc.glyphs.get(&code).cloned().context("not a glyph")?;
        if let CellGlyph::Repeater { delay: d, .. } = &mut glyph {
            *d = delay;
        } else {
            eyre::bail!("not a repeater");
        }
        ensure!((1..=4).contains(&delay), "bad delay");
        let key = if let Some((&letter, _)) = doc.glyphs.iter().find(|(_, v)| **v == glyph) {
            letter
        } else {
            let letter = letters.pop().context("glyph limit")?;
            doc.glyphs.insert(letter, glyph);
            letter
        };
        row.replace_range(y..y + 1, &key.to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn difference_constraints_and_infeasible_cycles() {
        let mut net = Network::default();
        let ids = [net.node(), net.node(), net.node()];
        net.arcs.extend([
            (ids[0], ids[1], 3, 6),
            (ids[1], ids[2], 3, 6),
            (ids[0], ids[2], 11, 11),
        ]);
        let ts = net.solve().unwrap();
        for &(a, b, min, max) in &net.arcs {
            assert!((min..=max).contains(&(ts[b] - ts[a])));
        }
        net.arcs.push((ids[0], ids[2], 13, 15));
        assert!(net.solve().is_none());
    }
}
