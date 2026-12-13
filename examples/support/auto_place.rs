//! Y is a reusable track number, X increases with gate dependencies.
//! A track holds the inverse of a node. Repeaters drive alternate solids.
//! At each consumer, standing torches on the solids feed a dust column
//! three levels above the track. Its OR is the inverse of the new NOR.
//! Descend to a free track, leaving the crossing wires isolated.
use std::collections::BTreeMap;

use eyre::ensure;
use redstone_compiler::transform::place_and_route::local_placer::shared::{CellKind, ExactLayout};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};

use super::nor_plan::Plan;

#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct Track {
    pub x: usize,
    pub y: usize,
    pub end: usize,
}

struct Schedule<'a> {
    plan: &'a Plan,
    last: Vec<usize>,
    named: Vec<bool>,
}

impl<'a> Schedule<'a> {
    fn new(plan: &'a Plan) -> Self {
        let mut last = vec![0; plan.rows.len()];
        last[..plan.inputs.len()].fill(plan.inputs.len() - 1);
        for (i, row) in plan.rows.iter().enumerate() {
            for &s in row {
                last[s] = i;
            }
        }
        let mut named = vec![false; plan.rows.len()];
        for &(_, s) in &plan.outputs {
            named[s] = true;
        }
        Self { plan, last, named }
    }
    fn cost(&self, ys: &[usize], t: &mut [Track], columns: &mut [u128]) -> usize {
        columns.fill(0);
        let mut next = [0usize; 128];
        let mut first = [usize::MAX; 20];
        let mut vertical = 0;
        let mut height = 0;
        for (i, &y) in ys.iter().enumerate() {
            height = height.max(y + 1);
            let mut x = next[y];
            let sources = &self.plan.rows[i];
            if !sources.is_empty() {
                let (mut lo, mut hi) = (y, y);
                for &s in sources {
                    lo = lo.min(t[s].y);
                    hi = hi.max(t[s].y);
                    x = x.max(t[s].x + 3);
                }
                let span = (u128::MAX << lo) & (u128::MAX >> (127 - hi));
                let exit = 1u128 << y;
                while columns[x] & span != 0 || columns[x + 1] & exit != 0 {
                    x += 1;
                }
                columns[x] |= span;
                columns[x + 1] |= exit;
                vertical += hi - lo;
                for &s in sources {
                    if s < self.plan.inputs.len() {
                        first[s] = first[s].min(x);
                    }
                    t[s].end = t[s].end.max(x);
                    next[t[s].y] = t[s].end + 1;
                }
            }
            t[i] = Track { x, y, end: x + 3 };
            next[y] = x + 4;
        }
        for (i, &use_x) in first.iter().enumerate().take(self.plan.inputs.len()) {
            if use_x != usize::MAX {
                t[i].x = use_x - 3;
            }
        }
        let mut wire = vertical * 4;
        let mut width = 0;
        for (i, p) in t.iter().enumerate() {
            wire += (p.end - p.x - 3) * 3;
            width = width.max(p.end + self.named[i] as usize);
        }
        wire + (height * width) / 10
    }
}

pub fn pack(plan: &Plan, mut seed: u32) -> eyre::Result<Vec<Track>> {
    let sched = Schedule::new(plan);
    let mut live = vec![];
    let mut ys = vec![];
    let mut last = vec![];
    for (k, &until) in sched.last.iter().enumerate() {
        let y = live.iter().position(|&end| end < k).unwrap_or(live.len());
        let end = until.max(k);
        if y == live.len() {
            live.push(end);
        } else {
            live[y] = end;
        }
        ys.push(y);
        last.push(end);
    }
    let h = live.len() + 1;
    ensure!(h <= 128, "more than 127 simultaneously live tracks");
    let n = ys.len();
    let mut columns = vec![0u128; 6 * n + 4];
    let mut trial = ys.clone();
    let mut t = vec![Track::default(); n];
    let mut cost = sched.cost(&ys, &mut t, &mut columns);
    let mut best = cost;
    let mut result = t.clone();
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize
    };
    let steps = (n * 400).clamp(2000, 100000);
    for k in 0..steps {
        let i = next() % n;
        let a = ys[i];
        let b = next() % h;
        if a == b {
            continue;
        }
        trial.copy_from_slice(&ys);
        // A two-color exchange on an entire connected component of
        // overlapping lifetimes keeps every live signal on its own track.
        let global = next() % 6 == 0;
        let mut start = if global { 0 } else { i };
        let mut end = if global { n - 1 } else { last[i] };
        for j in (0..start).rev() {
            if (ys[j] == a || ys[j] == b) && last[j] >= start {
                start = j;
                end = end.max(last[j]);
            }
        }
        let mut j = start;
        while j <= end {
            if ys[j] == a || ys[j] == b {
                trial[j] = if ys[j] == a { b } else { a };
                end = end.max(last[j]);
            }
            j += 1;
        }
        let value = sched.cost(&trial, &mut t, &mut columns);
        let slack = (100 * (steps - k) / steps).pow(2) / 100;
        if value <= cost + next() % (slack + 1) {
            std::mem::swap(&mut ys, &mut trial);
            cost = value;
            if value < best {
                best = value;
                result.clone_from(&t);
            }
        }
    }
    Ok(result)
}

pub fn layout(plan: &Plan, t: &[Track]) -> eyre::Result<(ExactLayout, Vec<Position>)> {
    use CellKind::*;
    use Direction::*;
    let mut cells = BTreeMap::new();
    let mut put = |x: usize, y, z, k| -> eyre::Result<()> {
        // The first two sites are empty on every track.
        let x = x - 2;
        if matches!(k, Dust | Repeater(_)) {
            ensure!(
                cells.insert(Position(x, y, z - 1), Solid).is_none(),
                "support collision {x} {y} {z}"
            );
        }
        ensure!(
            cells.insert(Position(x, y, z), k).is_none(),
            "collision {x} {y} {z}"
        );
        Ok(())
    };
    let mut inputs = vec![];
    let mut outputs = vec![];
    let mut probes = vec![];
    for (i, p) in t.iter().enumerate() {
        let (x, y) = (2 * p.x, 2 * p.y);
        if i < plan.inputs.len() {
            put(x + 2, y, 1, Switch(East))?;
            put(x + 3, y, 1, Solid)?;
            put(x + 4, y, 1, Torch(West))?;

            inputs.push((plan.inputs[i].clone(), Position(x, y, 1), East));
        } else {
            let mut lo = y;
            let mut hi = y;
            for &s in &plan.rows[i] {
                let tap = 2 * t[s].y;
                lo = lo.min(tap);
                hi = hi.max(tap);
                put(x, tap, 2, Torch(Bottom))?;
            }
            for row in lo..=hi {
                let k = if row.abs_diff(y) % 12 == 1 {
                    Repeater(if row < y { South } else { North })
                } else {
                    Dust
                };
                put(x, row, 4, k)?;
            }
            for d in 1..=3 {
                put(x + d, y, 4 - d, Dust)?;
            }
            put(x + 4, y, 1, Dust)?;
        }
        for xx in x + 5..=2 * p.end {
            put(xx, y, 1, if xx % 2 == 1 { Repeater(West) } else { Solid })?;
        }
        probes.push(Position(x + 4, y, 1));
        if plan.outputs.iter().any(|&(_, s)| i == s) {
            put(2 * p.end + 1, y, 1, Torch(West))?;
        }
    }
    for (name, id) in &plan.outputs {
        let p = t[*id];
        outputs.push((name.clone(), Position(2 * p.end - 1, 2 * p.y, 1)));
    }
    let dim = DimSize(
        cells.keys().map(|p| p.0).max().unwrap() + 1,
        cells.keys().map(|p| p.1).max().unwrap() + 1,
        5,
    );
    Ok((
        ExactLayout {
            cells,
            dim,
            inputs,
            outputs,
            signals: BTreeMap::new(),
            delays: BTreeMap::new(),
        },
        probes,
    ))
}
// Visit the smallest logic cones first so narrow outputs are available
// before wider ones consume the same intermediate values.
pub fn order(plan: &Plan) -> Plan {
    let n = plan.inputs.len();
    let mut supports = vec![0u32; plan.rows.len()];
    for (i, r) in plan.rows.iter().enumerate() {
        supports[i] = if i < n {
            1 << i
        } else {
            r.iter().fold(0, |m, &s| m | supports[s])
        };
    }
    let mut outputs = plan.outputs.clone();
    outputs.sort_by_key(|&(_, i)| supports[i].count_ones());
    let mut used = vec![false; plan.rows.len()];
    let mut rows = vec![vec![]; n];
    let mut remap = vec![0; plan.rows.len()];
    for i in 0..n {
        used[i] = true;
        remap[i] = i;
    }
    let mut dag = plan.rows.clone();
    for row in &mut dag {
        row.sort_by_key(|&s| std::cmp::Reverse(supports[s].count_ones()));
    }
    // Iterative postorder, marking a row when all its predecessors have ids.
    for (_, id) in &mut outputs {
        let mut stack = vec![(*id, false)];
        while let Some((i, post)) = stack.pop() {
            if used[i] {
                continue;
            }
            if post {
                let mut sources = dag[i].iter().map(|&s| remap[s]).collect::<Vec<_>>();
                sources.sort_unstable();
                remap[i] = rows.len();
                rows.push(sources);
                used[i] = true;
            } else {
                stack.push((i, true));
                stack.extend(dag[i].iter().rev().map(|&s| (s, false)));
            }
        }
        *id = remap[*id];
    }
    outputs.sort();
    Plan {
        inputs: plan.inputs.clone(),
        rows,
        outputs,
    }
}

// Build partial disjunctions near their producers when a wide NOR keeps
// many otherwise dead wires alive. Each partial OR uses two NORs.
pub fn cascade(plan: &Plan) -> Plan {
    let n = plan.inputs.len();
    let mut at = vec![vec![]; plan.rows.len()];
    let mut pending = vec![None; plan.rows.len()];
    for (i, r) in plan.rows.iter().enumerate() {
        if r.len() < 4 {
            continue;
        }
        let mut local = r.iter().copied().filter(|&x| x >= n).collect::<Vec<_>>();
        local.sort_unstable();
        if local.len() >= 4 && local.windows(2).filter(|w| w[1] - w[0] >= 8).count() >= 3 {
            for s in local.iter().take(local.len() - 1).skip(1) {
                at[*s].push(i);
            }
        }
    }
    let mut ids = vec![0; plan.rows.len()];
    let mut rows = Vec::new();
    for (i, r) in plan.rows.iter().enumerate() {
        let mut sources: Vec<usize> = r.iter().map(|&s| ids[s]).collect();
        if let Some((until, acc)) = pending[i] {
            sources.retain(|&s| s > until || s < n);
            sources.push(acc);
        }
        ids[i] = rows.len();
        rows.push(sources);
        for &g in &at[i] {
            let mut group = vec![];
            if let Some((_, acc)) = pending[g] {
                group.push(acc);
            }
            for &s in &plan.rows[g] {
                if s >= n && s <= i && pending[g].is_none_or(|(prev, _)| ids[s] > prev) {
                    group.push(ids[s]);
                }
            }
            rows.push(group);
            rows.push(vec![rows.len() - 1]);
            pending[g] = Some((ids[i], rows.len() - 1));
        }
    }
    Plan {
        inputs: plan.inputs.clone(),
        outputs: plan
            .outputs
            .iter()
            .map(|(k, i)| (k.clone(), ids[*i]))
            .collect(),
        rows,
    }
}
