//! Joint placement and negotiated routing for small NOR networks.
//! No stored placements, word boundaries or bit slices.
//! Candidates are untrusted until checked against the target function.
use std::collections::{BTreeMap, BinaryHeap};

use eyre::{ensure, Result};
use rayon::prelude::*;

use super::{CellKind, ExactLayout};
use crate::world::block::Direction;
use crate::world::position::{DimSize, Position};

/// Topological rows. Input rows are empty. A terminal OR exposes
/// the dust directly, all other rows drive a NOR torch.
pub struct Network {
    pub inputs: Vec<String>,
    pub rows: Vec<Vec<usize>>,
    pub outputs: Vec<(String, usize)>,
    pub or_probes: Vec<usize>,
}

impl Network {
    fn validate(&self) -> Result<()> {
        let n = self.rows.len();
        let inputs = self.inputs.len();
        ensure!(
            inputs > 0 && inputs < n && n <= 49,
            "expected inputs and gates on a 7 by 7 starting grid"
        );
        ensure!(!self.outputs.is_empty(), "no probes");
        for (i, row) in self.rows.iter().enumerate() {
            ensure!(row.is_empty() == (i < inputs), "invalid input row {i}");
            ensure!(
                row.iter().all(|&j| j < i && !self.or_probes.contains(&j)),
                "expected earlier drivers at {i}"
            );
        }
        ensure!(
            self.outputs.iter().all(|(_, i)| (inputs..n).contains(i)),
            "invalid probe"
        );
        ensure!(
            self.or_probes
                .iter()
                .all(|j| self.outputs.iter().any(|(_, i)| i == j)),
            "OR must be a terminal probe"
        );
        Ok(())
    }
}

pub struct Candidate {
    pub layout: ExactLayout,
    pub lane: usize,
    pub placements: usize,
    pub routing_rounds: usize,
    pub initial_blocks: usize,
}

// A padded 32 x 32 x 16 grid permits signed neighbour offsets.
// Zero is a sentinel. Mounts stay inside x,y = 3..=25 and z = 3..=11.
// Dust can extend one more step and needs two vertical clearance cells.
const FACE: i32 = 13;
const PITCH: i32 = 5;
const U: i32 = Y * Y;
const Y: i32 = 32;
const H: [i32; 4] = [1, -1, Y, -Y];
const DIR: [i32; 6] = [1, -1, Y, -Y, U, -U];
const N: usize = U as usize * 16;
const INF: i32 = 1_000_000;
fn pos(x: i32, y: i32, z: i32) -> i32 {
    x + y * Y + z * U
}

fn xyz(q: i32) -> [i32; 3] {
    [q % Y, q % U / Y, q / U]
}

#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn n(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x as u128 * n as u128) >> 64) as usize
    }

    fn uniform(&mut self) -> f64 {
        self.n(1 << 24) as f64 / ((1 << 24) as f64)
    }
}

#[derive(Clone, Debug, Copy)]
struct Gate {
    mount: i32,
    // Horizontal offset zero means a non-inverting dust probe.
    offset: i32,
    // Add a second torch on the opposite face for distant loads.
    dual: bool,
    lever: bool,
}

impl Gate {
    fn outputs(self) -> [i32; 2] {
        [
            self.mount + self.offset,
            if self.dual {
                self.mount - self.offset
            } else if self.lever {
                self.mount
            } else {
                0
            },
        ]
    }

    fn dist(self, sink: i32) -> i32 {
        self.outputs()
            .iter()
            .filter(|&&t| t != 0)
            .map(|&t| {
                let [x, y, z] = xyz(t);
                let [a, b, c] = xyz(sink + U);
                ((x - a).abs() + (y - b).abs()).max((z - c).abs())
            })
            .min()
            .unwrap()
    }
}

#[derive(Clone)]
struct Placement {
    rows: Vec<Vec<usize>>,
    consumers: Vec<Vec<usize>>,
    gates: Vec<Gate>,
    size: [i32; 3],
    opposite: bool,
}

impl Placement {
    fn new(network: &Network, r: &mut Rng, id: usize, opposite: bool) -> Option<Self> {
        let rows = network.rows.clone();
        let n = rows.len();
        let mut consumers = vec![vec![]; n];
        for (i, row) in rows.iter().enumerate() {
            for &j in row {
                consumers[j].push(i);
            }
        }
        let mut gates = Vec::with_capacity(n);
        let mut movable = Vec::new();
        let mut vacant = Vec::new();
        let size;
        if opposite {
            // Two ordered operand rows on x=2 (mounts on x=3).
            // One ordered row of terminal dust on the far face.
            size = [FACE, 25, 11];
            for y in (4..=24).step_by(3) {
                for x in [7, 10] {
                    for z in [4 + (id % 2) as i32, 9] {
                        vacant.push(pos(x, y, z));
                    }
                }
            }
            let input = |i: usize| pos(3, 5 + (i % 4) as i32 * PITCH, if i < 4 { 4 } else { 8 });
            for (i, row) in rows.iter().enumerate() {
                let lever = row.is_empty();
                let (mount, offset) = if lever {
                    (input(i), -1)
                } else if let Some(bit) = network.outputs.iter().position(|o| o.1 == i) {
                    (pos(FACE, 5 + PITCH * bit as i32, 5), 0)
                } else if row.len() == 1 && rows[row[0]].is_empty() {
                    // Start each input inverter with dust next to its lever
                    // support. It remains movable during routed refinement.
                    (input(row[0]) + 1 - U, 1)
                } else {
                    movable.push(i);
                    (vacant.pop()?, H[r.n(4)])
                };
                gates.push(Gate {
                    mount,
                    offset,
                    dual: !lever && consumers[i].len() >= 3,
                    lever,
                });
            }
        } else {
            let d = 9 + (id % 3) as i32;
            size = [25, 25, d];
            for i in 0..n {
                movable.push(i);
                gates.push(Gate {
                    mount: pos(5 + (i as i32 % 7) * 3, 5 + (i as i32 / 7) * 3, 2 + d / 2),
                    offset: H[r.n(4)],
                    lever: rows[i].is_empty(),
                    dual: consumers[i].len() >= 3 && !rows[i].is_empty(),
                });
            }
        }
        let mut p = Self {
            gates,
            rows,
            consumers,
            size,
            opposite,
        };
        let temperature = if opposite { 18. } else { 24. };
        if movable.is_empty() {
            return Some(p);
        }
        // Anneal across the whole graph. The regular starting grid only
        // spaces mounts far enough apart to make the first routing feasible.
        for k in 0..30_000 {
            let i = movable[r.n(movable.len())];
            let j = movable[r.n(movable.len())];
            let mut vacancy = None;
            let a = p.gates[i];
            let b = p.gates[j];
            let old = p.cost(i) + p.cost(j);
            if r.n(4) == 0 {
                p.gates[i].offset = H[r.n(4)];
            } else if !vacant.is_empty() && r.n(3) == 0 {
                let v = r.n(vacant.len());
                p.gates[i].mount = vacant[v];
                vacancy = Some(v);
            } else {
                p.gates[i].mount = b.mount;
                p.gates[j].mount = a.mount;
            }
            let delta = p.cost(i) + p.cost(j) - old;
            if delta > 0
                && (-(delta as f64) / (temperature * (1. - k as f64 / 30_000.) + 0.02)).exp()
                    < r.uniform()
            {
                p.gates[i] = a;
                p.gates[j] = b;
            } else if let Some(v) = vacancy {
                vacant[v] = a.mount;
            }
        }
        Some(p)
    }
    // A lever and its inverter may share a solid mount, removing one net.
    fn fused(&self, i: usize) -> bool {
        let r = &self.rows[i];
        self.gates[i].offset != 0
            && r.len() == 1
            && self.gates[r[0]].lever
            && self.gates[r[0]].mount == self.gates[i].mount
    }

    fn cost(&self, i: usize) -> i32 {
        let edge = |a: usize, b: usize| {
            let d = self.gates[a].dist(self.gates[b].mount);
            d * d / 3 + d
        };
        self.rows[i].iter().map(|&j| edge(j, i)).sum::<i32>()
            + self.consumers[i].iter().map(|&j| edge(i, j)).sum::<i32>()
    }
}

// Dust can climb one block per horizontal step. Reserve clearance both
// for adjacent nets and for dust supports and headroom in this column.
fn steps(p: i32) -> impl Iterator<Item = i32> {
    H.into_iter()
        .flat_map(move |d| [p + d, p + d - U, p + d + U])
}

fn nearby(p: i32) -> impl Iterator<Item = i32> {
    [p, p + U, p - U, p + U + U, p - U - U]
        .into_iter()
        .chain(steps(p))
}

#[derive(Clone, Default)]
struct Point {
    // Fixed obstacles, nearby sink bits and exposed driver bits.
    blocked: bool,
    sinks: u64,
    powered: u64,
    // Current foreign wire congestion and cumulative conflict cost.
    count: i32,
    history: i32,
}
struct Router<'a> {
    p: &'a Placement,
    cells: Vec<Point>,
    wires: Vec<Vec<i32>>,
    depth: Vec<i32>,
    labels: Vec<i32>,
    prev: Vec<i32>,
    queue: BinaryHeap<(i32, i32)>,
    touched: Vec<i32>,
}
impl<'a> Router<'a> {
    fn new(p: &'a Placement) -> Option<Self> {
        let mut cells = vec![Point::default(); N];
        let mut occ = vec![false; N];
        for (i, &g) in p.gates.iter().enumerate() {
            if p.fused(i) {
                for e in DIR {
                    cells[(g.mount + e) as usize].blocked = true;
                }
            }
            for a in [
                if p.fused(i) { 0 } else { g.mount },
                if g.offset == 0 { 0 } else { g.mount + g.offset },
                if g.dual { g.mount - g.offset } else { 0 },
            ] {
                if a == 0 {
                    continue;
                }
                if occ[a as usize] {
                    return None;
                }
                occ[a as usize] = true;
                if a != g.mount && p.gates.iter().any(|gg| gg.mount == a + U) {
                    return None;
                }
                if a == g.mount {
                    cells[(a - U) as usize].blocked = true;
                }
                for q in [a, a + U, a + U * 2] {
                    cells[q as usize].blocked = true;
                }
            }
            for t in g.outputs() {
                if t == 0 || g.offset == 0 {
                    continue;
                }
                for e in DIR {
                    cells[(t + e) as usize].powered |= 1 << i;
                }
            }
            if !g.lever && !p.fused(i) {
                let root = g.mount + U;
                for x in nearby(root) {
                    cells[x as usize].sinks |= 1 << i;
                }
            }
        }
        for (i, &g) in p.gates.iter().enumerate() {
            if g.lever || p.fused(i) {
                continue;
            }
            if occ[(g.mount + U) as usize]
                || p.gates
                    .iter()
                    .any(|gg| gg.mount == g.mount + 2 * U || gg.outputs().contains(&(g.mount - U)))
            {
                return None;
            }
            let need = p.rows[i].iter().fold(0u64, |x, j| x | 1 << j);
            let c = &mut cells[(g.mount + U) as usize];
            if c.sinks != 1 << i || c.powered & !need != 0 {
                return None;
            }
            c.blocked = false;
        }
        Some(Self {
            p,
            cells,
            wires: vec![vec![]; p.gates.len()],
            depth: vec![0; N],
            labels: vec![INF; N],
            prev: vec![0; N],
            queue: BinaryHeap::new(),
            touched: vec![],
        })
    }

    fn mark(&mut self, i: usize, v: i32) {
        for &x in &self.wires[i] {
            for j in nearby(x) {
                self.cells[j as usize].count += v;
            }
        }
    }

    // Grow a dust tree backwards from a sink. Each multi-source Dijkstra
    // pass attaches another driver or set of drivers. Depth counts dust
    // steps from the sink, even when the new path branches off an old one.
    // These conservative local rules are only a heuristic. Replay is mandatory.
    fn route(&mut self, i: usize, penalty: i32) -> bool {
        let g = self.p.gates[i];
        let need = self.p.rows[i].iter().fold(0u64, |x, j| x | 1 << j);
        let mut missing = need;
        let own = 1u64 << i;
        let w = &mut self.wires[i];
        w.clear();
        w.push(g.mount + U);
        self.depth[(g.mount + U) as usize] = 0;
        while missing != 0 {
            for x in self.touched.drain(..) {
                self.labels[x as usize] = INF;
            }
            self.queue.clear();
            for &x in w.iter() {
                self.labels[x as usize] = 0;
                self.touched.push(x);
                self.queue.push((0, x));
            }
            let mut hit = false;
            while let Some((negative, x)) = self.queue.pop() {
                let cost = -negative;
                if cost != self.labels[x as usize] {
                    continue;
                }
                let bits = self.cells[x as usize].powered & missing;
                if bits != 0 {
                    missing &= !bits;
                    let mut end = x;
                    while self.labels[end as usize] != 0 {
                        w.push(end);
                        end = self.prev[end as usize];
                    }
                    hit = true;
                    break;
                }
                let distance = self.depth[x as usize] + 1;
                if distance > 14 {
                    continue;
                }
                for j in steps(x) {
                    let y = j as usize;
                    if self.labels[y] <= cost + 10 {
                        continue;
                    }
                    // Check only visited positions. Scanning every grid cell
                    // to mark the border is unnecessary on small reroutes.
                    let [a, b, z] = xyz(j);
                    let [width, height, depth] = self.p.size;
                    // For fixed ports only the pre-placed roots may occupy
                    // the two faces. Grow every route strictly inside them.
                    if (self.p.opposite && (a <= 2 || a >= FACE))
                        || a < 2
                        || a >= 2 + width
                        || b < 2
                        || b >= 2 + height
                        || z < 3
                        || z >= 2 + depth
                    {
                        continue;
                    }
                    let c = &self.cells[y];
                    if c.blocked || c.sinks & !own != 0 || c.powered & !need != 0 {
                        continue;
                    }
                    let next_cost =
                        cost + 10 + c.history + penalty * c.count + (distance - 9).max(0) * 2;
                    if next_cost < self.labels[y] {
                        if [j - U, j + U, j - 2 * U, j + 2 * U]
                            .iter()
                            .any(|&p| self.labels[p as usize] == 0)
                        {
                            continue;
                        }
                        let mut q = x;
                        let mut ok = true;
                        while self.labels[q as usize] != 0 {
                            if [U, 2 * U].contains(&(q - j).abs()) {
                                ok = false;
                                break;
                            }
                            q = self.prev[q as usize];
                        }
                        if !ok {
                            continue;
                        }
                        self.depth[y] = distance;
                        self.labels[y] = next_cost;
                        self.touched.push(j);
                        self.prev[y] = x;
                        self.queue.push((-next_cost, j));
                    }
                }
            }
            if !hit {
                return false;
            }
        }
        true
    }

    // Temporarily permit conflicts. Rip up each tree before re-routing
    // it, then increase the price of crowded cells for subsequent rounds.
    fn solve(&mut self, r: &mut Rng, rounds: usize) -> Option<usize> {
        let n = self.p.gates.len();
        let mut todo: Vec<_> = (0..n).filter(|&i| !self.p.gates[i].lever).collect();

        for round in 0..rounds {
            let mut missed = 0;
            for i in 0..todo.len() {
                let j = i + r.n(todo.len() - i);
                todo.swap(i, j);
            }
            for &i in &todo {
                self.mark(i, -1);
                if !self.route(i, 6 + (round.min(18) as i32 * 3)) {
                    missed += 1;
                }
                self.mark(i, 1);
            }
            let mut conflicts = 0;
            for &i in &todo {
                self.mark(i, -1);
                for &x in &self.wires[i] {
                    let c = &mut self.cells[x as usize];
                    if c.count > 0 {
                        conflicts += 1;
                        c.history += 7;
                    }
                }
                self.mark(i, 1);
            }

            if conflicts == 0 && missed == 0 {
                return Some(round + 1);
            }
            if missed != 0 && round > 7 {
                return None;
            }
        }
        None
    }
}

// Charge two blocks per dust point (dust and support). Fused
// inverters use the existing lever mount. Also price empty box volume.
fn score(p: &Placement, w: &[Vec<i32>], volume_price: i32) -> (i32, i32) {
    let mut lo = [i32::MAX; 3];
    let mut hi = [0; 3];
    let mut measure = |x| {
        for (i, k) in xyz(x).into_iter().enumerate() {
            lo[i] = lo[i].min(k);
            hi[i] = hi[i].max(k);
        }
    };
    let mut count = 0;
    for (i, g) in p.gates.iter().enumerate() {
        measure(g.mount);
        measure(g.mount + g.offset);
        if g.dual {
            measure(g.mount - g.offset);
        }
        count += g.dual as i32 + g.lever as i32 + (g.offset != 0) as i32;
        for &q in &w[i] {
            measure(q);
            measure(q - U);
            count += 2;
        }
    }
    let span: [i32; 3] = std::array::from_fn(|i| hi[i] - lo[i] + 1);
    (
        count * 100 + span.iter().product::<i32>() * volume_price,
        count,
    )
}

// Move or rotate a gate, attach it directly to a driver or move it
// along a tree. Keep unaffected routes. Here congestion is forbidden,
// so an accepted move always leaves a complete routing.
fn refine(
    r: &mut Rng,
    mut p: Placement,
    mut w: Vec<Vec<i32>>,
    n: usize,
    volume_price: i32,
) -> (Placement, Vec<Vec<i32>>) {
    let mut cost = score(&p, &w, volume_price).0;
    let mut best = cost;
    let mut saved = (p.gates.clone(), w.clone());

    for turn in 0..n {
        let i = r.n(p.gates.len());
        let old = p.gates[i];
        if p.opposite && (old.lever || old.offset == 0) {
            continue;
        }
        let mut g = old;

        if g.offset != 0 && r.n(5) == 0 {
            g.offset = H[r.n(4)];
            if !g.lever && p.consumers[i].len() > 1 && r.n(4) == 0 {
                g.dual = !g.dual;
            }
        }
        let t = r.n(14);
        if !p.opposite
            && t > 9
            && g.offset != 0
            && p.rows[i].len() == 1
            && p.gates[p.rows[i][0]].lever
        {
            g.mount = p.gates[p.rows[i][0]].mount;
            g.offset = H[r.n(4)];
        } else if t == 0 && !w[i].is_empty() {
            g.mount = w[i][r.n(w[i].len())] - U;
        } else if t <= 2 {
            let f = p.consumers[i].len();
            if f > 0 {
                let out = p.consumers[i][r.n(f)];
                if w[out].is_empty() {
                    continue;
                }
                let v = w[out][r.n(w[out].len())];
                if g.dual && r.n(2) == 0 {
                    g.offset = -g.offset;
                }
                g.mount = v + DIR[r.n(6)] - g.offset;
            }
        } else if t > 9 && !g.lever {
            let sources = &p.rows[i];
            let a = p.gates[sources[r.n(sources.len())]];
            let from = a.outputs()[if r.n(2) == 0 && a.outputs()[1] != 0 {
                1
            } else {
                0
            }];
            g.mount = from - U + DIR[r.n(6)];
            if t == 10 {
                g.mount += DIR[r.n(6)];
            }
        } else if t < 9 || g.offset == 0 {
            g.mount += DIR[r.n(6)];
            if t < 6 {
                g.mount += DIR[r.n(6)];
                if t == 3 {
                    g.mount += DIR[r.n(6)];
                }
            }
        }
        if g.mount == old.mount && g.offset == old.offset && g.dual == old.dual && r.n(6) != 0 {
            continue;
        }
        if xyz(g.mount)
            .iter()
            .zip(p.size)
            .any(|(&x, e)| x < 3 || x > e)
        {
            continue;
        }
        if p.opposite {
            // Reserve the lever mounts for the input buses. Sharing them
            // with an inverter risks back-power from a second branch.
            let touches_face = [
                g.mount,
                g.mount + g.offset,
                if g.dual { g.mount - g.offset } else { g.mount },
            ]
            .iter()
            .any(|&v| !(3..FACE).contains(&xyz(v)[0]));
            if touches_face || p.gates.iter().any(|q| q.lever && q.mount == g.mount) {
                continue;
            }
        }
        p.gates[i] = g;
        let Some(mut router) = Router::new(&p) else {
            p.gates[i] = old;
            continue;
        };
        // A moved lever can also free or consume a shared mount.
        let mut reroute = Vec::new();
        for j in 0..p.gates.len() {
            if p.gates[j].lever || p.fused(j) {
                continue;
            }
            let need = p.rows[j].iter().fold(0u64, |v, h| v | 1 << h);
            if w[j].is_empty()
                || j == i
                || need >> i & 1 != 0
                || w[j].iter().any(|&k| {
                    let c = &router.cells[k as usize];
                    c.blocked || c.powered & !need != 0 || c.sinks & !(1 << j) != 0
                })
            {
                reroute.push(j);
            } else {
                router.wires[j].clone_from(&w[j]);
                router.mark(j, 1);
            }
        }
        for j in 1..reroute.len() {
            let k = r.n(j + 1);
            reroute.swap(k, j);
        }
        let ok = reroute.iter().all(|&j| {
            if router.cells[(p.gates[j].mount + U) as usize].count > 0 || !router.route(j, INF) {
                return false;
            }
            router.mark(j, 1);
            true
        });
        if !ok {
            p.gates[i] = old;
            continue;
        }
        let trial = score(&p, &router.wires, volume_price).0;
        let temp = (0.3 + 0.7 * (1. - turn as f64 / n as f64))
            * (if turn < n * 8 / 10 {
                185. * (1. - (turn % 4000) as f64 / 4_000.) + 40.
            } else {
                50.
            });
        if trial <= cost || r.uniform() < ((cost - trial) as f64 / temp).exp() {
            w = router.wires;
            cost = trial;
            if cost < best {
                best = cost;
                saved = (p.gates.clone(), w.clone());
            }
        } else {
            p.gates[i] = old;
        }
    }
    p.gates = saved.0;
    (p, saved.1)
}

fn render(logic: &Network, gates: &[Gate], wires: &[Vec<i32>]) -> Result<ExactLayout> {
    let mut blocks = BTreeMap::new();
    let mut pins = Vec::new();
    let mut add = |p: i32, c: CellKind| -> Result<()> {
        if let Some(old) = blocks.insert(p, c) {
            ensure!(c == CellKind::Solid && old == c, "overlap {p}");
        }
        Ok(())
    };
    for (i, g) in gates.iter().enumerate() {
        if g.lever {
            add(g.mount, CellKind::Solid)?;
        }
        for s in [g.offset, -g.offset].into_iter().take(if g.offset == 0 {
            0
        } else if g.dual {
            2
        } else {
            1
        }) {
            let d = match s {
                1 => Direction::West,
                -1 => Direction::East,
                Y => Direction::South,
                _ => Direction::North,
            };
            let k = if g.lever {
                pins.push((logic.inputs[i].clone(), g.mount + s, d));
                CellKind::Switch(d)
            } else {
                CellKind::Torch(d)
            };
            add(g.mount + s, k)?;
        }
        for &q in &wires[i] {
            add(q - U, CellKind::Solid)?;
            add(q, CellKind::Dust)?;
        }
    }
    let mut lo = [i32::MAX; 3];
    let mut hi = [0; 3];
    for &k in blocks.keys() {
        for (i, v) in xyz(k).into_iter().enumerate() {
            lo[i] = lo[i].min(v);
            hi[i] = hi[i].max(v);
        }
    }
    let point = |p| {
        let x = xyz(p);
        Position(
            (x[0] - lo[0]) as usize,
            (x[1] - lo[1]) as usize,
            (x[2] - lo[2]) as usize,
        )
    };
    let [x, y, z] = std::array::from_fn(|i| (hi[i] - lo[i] + 1) as usize);
    Ok(ExactLayout {
        dim: DimSize(x, y, z),
        cells: blocks.into_iter().map(|(q, k)| (point(q), k)).collect(),
        inputs: pins.into_iter().map(|(n, q, d)| (n, point(q), d)).collect(),
        outputs: logic
            .outputs
            .iter()
            .map(|(name, i)| {
                (
                    name.clone(),
                    point(
                        gates[*i].mount
                            + if gates[*i].offset == 0 {
                                U
                            } else {
                                gates[*i].offset
                            },
                    ),
                )
            })
            .collect(),
        signals: BTreeMap::new(),
        delays: BTreeMap::new(),
    })
}

fn lane(network: &Network, id: usize, opposite: bool) -> Option<Candidate> {
    let mut rng = Rng((id as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
    let attempts = if opposite { 60 } else { 48 };
    for placements in 1..=attempts {
        let mut p = Placement::new(network, &mut rng, id, opposite)?;
        for &i in &network.or_probes {
            p.gates[i].offset = 0;
        }
        let Some(mut router) = Router::new(&p) else {
            continue;
        };
        let Some(routing_rounds) = router.solve(&mut rng, 50) else {
            continue;
        };
        let initial_blocks = score(&p, &router.wires, 4).1 as usize;
        let mut wires = router.wires;
        // Keep the layout compact at first, then gradually relax the
        // volume penalty to allow shortcuts that need temporary space.
        for (steps, price) in [(68_000, 4), (82_000, 4), (90_000, 2), (50_000, 1)] {
            (p, wires) = refine(&mut rng, p, wires, steps, price);
        }
        if let Ok(layout) = render(network, &p.gates, &wires) {
            return Some(Candidate {
                layout,
                lane: id,
                placements,
                routing_rounds,
                initial_blocks,
            });
        }
    }
    None
}

/// Search independent starts in parallel. Return the smallest candidates
/// first, with deterministic tie breaks regardless of worker completion order.
pub fn search(network: &Network) -> Result<Vec<Candidate>> {
    search_lanes(network, false)
}

/// Opposing end faces for an ordered pair of four-bit buses. Inputs are
/// A then B in LSB-first order. All five outputs must be terminal ORs.
pub fn search_opposite(network: &Network) -> Result<Vec<Candidate>> {
    ensure!(
        network.inputs.len() == 8
            && network.outputs.len() == 5
            && network
                .outputs
                .iter()
                .all(|(_, i)| network.or_probes.contains(i)),
        "expected eight inputs and five terminal dust probes"
    );
    search_lanes(network, true)
}

fn search_lanes(network: &Network, opposite: bool) -> Result<Vec<Candidate>> {
    network.validate()?;
    let mut results: Vec<_> = (0..12usize)
        .into_par_iter()
        .filter_map(|id| lane(network, id, opposite))
        .collect();
    results.sort_by_key(|c| {
        let DimSize(x, y, z) = c.layout.dim;
        (c.layout.cells.len(), x * y * z, c.lane)
    });
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_sink_rows_can_expose_dust() {
        let mut network = Network {
            inputs: vec!["a".into()],
            rows: vec![vec![], vec![0], vec![1]],
            outputs: vec![("y".into(), 2)],
            or_probes: vec![2],
        };
        assert!(network.validate().is_ok());
        network.outputs.push(("bad".into(), 1));
        network.or_probes.push(1);
        assert!(network.validate().is_err());
        network.or_probes.clear();
        network.rows[1] = vec![2];
        assert!(network.validate().is_err());
    }
}
