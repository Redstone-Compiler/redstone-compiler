//! Provisional global routing on a 3D grid. Re-routing an entire net at a
//! time lets its sinks share a tree, while congestion prices discourage
//! neighboring trees from occupying the same corridor. Only a dilated
//! neighborhood of each tree is used by the optional regional subproblem.
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

use super::{DimSize, NorNetlist};
type Point = [usize; 3];

struct Grid(DimSize);

impl Grid {
    fn id(&self, [x, y, z]: Point) -> usize {
        x + self.0 .0 * (y + self.0 .1 * z)
    }
    fn point(&self, i: usize) -> Point {
        [
            i % self.0 .0,
            (i / self.0 .0) % self.0 .1,
            i / (self.0 .0 * self.0 .1),
        ]
    }
    fn length(&self) -> usize {
        self.0 .0 * self.0 .1 * self.0 .2
    }
    fn inside(&self, p: Point) -> bool {
        p[0] < self.0 .0 && p[1] < self.0 .1 && p[2] < self.0 .2
    }
    fn dilate(&self, p: Point, xy: usize, z_radius: usize, mut visit: impl FnMut(usize)) {
        for z in p[2].saturating_sub(z_radius)..=(p[2] + z_radius).min(self.0 .2 - 1) {
            for y in p[1].saturating_sub(xy)..=(p[1] + xy).min(self.0 .1 - 1) {
                for x in p[0].saturating_sub(xy)..=(p[0] + xy).min(self.0 .0 - 1) {
                    visit(self.id([x, y, z]));
                }
            }
        }
    }
    fn neighbors(&self, c: usize, mut visit: impl FnMut(usize, usize)) {
        let [x, y, z] = self.point(c);
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let a = x.wrapping_add_signed(dx);
            let b = y.wrapping_add_signed(dy);
            for dz in [-1, 0, 1] {
                let h = z.wrapping_add_signed(dz);
                if self.inside([a, b, h]) && (self.0 .2 == 1 || h > 0) {
                    visit(self.id([a, b, h]), if dz == 0 { 10 } else { 15 });
                }
            }
        }
    }
    /// Search backwards from a sink to any prior branch of the source tree.
    fn connect(&self, sink: usize, tree: &mut BTreeSet<usize>, occupied: &[u16], history: &[u16]) {
        if tree.contains(&sink) {
            return;
        }
        let mut queue = BinaryHeap::from([Reverse((0usize, sink))]);
        let mut dist = vec![usize::MAX; self.length()];
        let mut previous = vec![usize::MAX; self.length()];
        dist[sink] = 0;
        while let Some(Reverse((cost, c))) = queue.pop() {
            if cost != dist[c] {
                continue;
            }
            if tree.contains(&c) {
                let mut i = c;
                while i != sink {
                    i = previous[i];
                    tree.insert(i);
                }
                return;
            }
            self.neighbors(c, |next, step| {
                let congestion = usize::from(occupied[next]) * 10 + usize::from(history[next]) * 7;
                let next_cost = cost + step + congestion;
                if next_cost < dist[next] {
                    dist[next] = next_cost;
                    previous[next] = c;
                    queue.push(Reverse((next_cost, next)));
                }
            });
        }
        tree.insert(sink);
    }
}

pub(super) fn terminal_positions(
    net: &NorNetlist,
    centers: &[[usize; 2]],
    dim: DimSize,
    seed: u32,
) -> Vec<[usize; 3]> {
    let mut terminals = centers
        .iter()
        .enumerate()
        .map(|(n, &[x, y])| {
            let gate = !net.nets[n].gate_inputs.is_empty();
            let lower = if gate && dim.2 > 2 {
                2
            } else {
                usize::from(dim.2 > 1)
            };
            let z = lower + (seed as usize + n * 7) % (dim.2 - lower);
            let inset = |v: usize, size: usize| {
                if gate && size > 3 {
                    v.clamp(1, size - 2)
                } else {
                    v
                }
            };
            [inset(x, dim.0), inset(y, dim.1), z]
        })
        .collect::<Vec<_>>();
    for (n, gate) in net.nets.iter().enumerate() {
        let [parent] = gate.gate_inputs.as_slice() else {
            continue;
        };
        if dim.2 < 3 || !net.nets[*parent].gate_inputs.is_empty() {
            continue;
        }
        let [px, py, z] = terminals[*parent];
        let input_z = z.min(dim.2 - 2);
        terminals[*parent] = [px, py, input_z];
        let [x, y] = centers[n];
        terminals[n] = [x, y, input_z + 1];
    }
    terminals
}

pub(super) struct Corridors {
    grid: Grid,
    functions: Vec<BTreeSet<u64>>,
    usable: Vec<bool>,
    trees: Vec<BTreeSet<usize>>,
    terminals: Vec<usize>,
    bases: Vec<usize>,
}

impl Corridors {
    pub(super) fn new(
        net: &NorNetlist,
        centers: &[[usize; 2]],
        dim: DimSize,
        radius: usize,
        functions: &[u64],
        seed: u32,
    ) -> Self {
        let grid = Grid(dim);
        let terminals = terminal_positions(net, centers, dim, seed)
            .into_iter()
            .map(|p| grid.id(p))
            .collect::<Vec<_>>();
        let mut sinks = vec![Vec::new(); centers.len()];
        let mut bases = terminals.clone();
        for (n, gate) in net.nets.iter().enumerate() {
            if gate.gate_inputs.is_empty() {
                continue;
            }
            let [x, y, z] = grid.point(terminals[n]);
            // An incoming redstone wire powers the support block; it does
            // not feed the inverter's output torch. Keep prospective input
            // faces and output source distinct during coarse negotiation.
            let base = if z > 1 {
                [x, y, z - 1]
            } else {
                let horizontal = [
                    [x.wrapping_sub(1), y, z],
                    [x + 1, y, z],
                    [x, y.wrapping_sub(1), z],
                    [x, y + 1, z],
                ];
                horizontal
                    .into_iter()
                    .filter(|p| grid.inside(*p))
                    .min_by_key(|q| {
                        gate.gate_inputs
                            .iter()
                            .map(|&g| {
                                let p = grid.point(terminals[g]);
                                p[0].abs_diff(q[0]) + p[1].abs_diff(q[1])
                            })
                            .sum::<usize>()
                    })
                    .unwrap_or([x, y, z.saturating_sub(1)])
            };
            bases[n] = grid.id(base);
            let [a, b, h] = base;
            let mut faces = [
                [a.wrapping_sub(1), b, h],
                [a + 1, b, h],
                [a, b.wrapping_sub(1), h],
                [a, b + 1, h],
            ]
            .into_iter()
            .filter(|p| grid.inside(*p) && grid.id(*p) != terminals[n])
            .collect::<Vec<_>>();
            for &source in &gate.gate_inputs {
                let from = grid.point(terminals[source]);
                let nearest = faces
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, p)| from[0].abs_diff(p[0]) + from[1].abs_diff(p[1]))
                    .map(|(i, _)| i);
                let p = nearest.map_or(base, |i| faces.swap_remove(i));
                sinks[source].push(grid.id(p));
            }
        }
        let mut order = (0..sinks.len()).collect::<Vec<_>>();
        order.sort_by_key(|&n| Reverse(sinks[n].len()));
        let mut trees = vec![BTreeSet::new(); centers.len()];
        let mut history = vec![0u16; grid.length()];
        for pass in 0..6 {
            let mut occupied = vec![0u16; grid.length()];
            for &n in &order {
                let mut tree = BTreeSet::from([terminals[n]]);
                let mut targets = sinks[n].clone();
                while !targets.is_empty() {
                    let (_, index) = targets
                        .iter()
                        .enumerate()
                        .map(|(j, &t)| {
                            let tp = grid.point(t);
                            let d = tree
                                .iter()
                                .map(|&v| {
                                    let q = grid.point(v);
                                    (0..3).map(|d| tp[d].abs_diff(q[d])).sum::<usize>()
                                })
                                .min()
                                .unwrap();
                            (d, j)
                        })
                        .min()
                        .unwrap();
                    grid.connect(targets.swap_remove(index), &mut tree, &occupied, &history);
                }
                for &i in &tree {
                    occupied[i] += 3;
                    grid.neighbors(i, |j, _| occupied[j] += 1);
                }
                trees[n] = tree;
            }
            let mut counts = vec![0u16; grid.length()];
            for tree in &trees {
                for &c in tree {
                    counts[c] += 1;
                }
            }
            for (c, &count) in counts.iter().enumerate() {
                history[c] = history[c].saturating_add(count.saturating_sub(1));
            }
            let len = order.len();
            if len > 1 {
                order.rotate_left(1 + pass % (len - 1));
            }
        }
        let mut allowed = vec![BTreeSet::new(); grid.length()];
        for (source, tree) in trees.iter().enumerate() {
            for &c in tree {
                grid.dilate(grid.point(c), radius, 1, |i| {
                    allowed[i].insert(functions[source]);
                });
            }
        }
        for (n, node) in net.nets.iter().enumerate() {
            let mut terms = BTreeSet::from([0]);
            for &s in &node.gate_inputs {
                let next = terms.iter().map(|&k| k | functions[s]).collect::<Vec<_>>();
                terms.extend(next);
            }
            terms.insert(functions[n]);
            for c in [bases[n], terminals[n]] {
                grid.dilate(grid.point(c), radius, 1, |i| {
                    allowed[i].extend(&terms);
                });
            }
        }
        let mut usable = vec![false; grid.length()];
        for (c, fs) in allowed.iter().enumerate() {
            if !fs.is_empty() {
                grid.dilate(grid.point(c), 1, 1, |i| usable[i] = true);
            }
        }
        Self {
            grid,
            functions: allowed,
            usable,
            trees,
            terminals,
            bases,
        }
    }

    pub(super) fn phase_literals(
        &self,
        enc: &super::Encoding,
        net: &NorNetlist,
        functions: &[u64],
    ) -> Vec<i32> {
        use crate::world::block::Direction;
        let mut hints = BTreeSet::new();
        let mut occupied = vec![false; self.grid.length()];
        let mut mark = |cell: usize, kind: i32, signal: Option<u64>| {
            if kind == -1 || occupied[cell] {
                return;
            }
            occupied[cell] = true;
            hints.insert(kind);
            if let Some(f) = signal {
                if let Some(k) = enc.classes.iter().position(|c| c.function == f) {
                    hints.insert(enc.class_lits[cell][k]);
                }
                for (row, &lit) in enc.values[cell].iter().enumerate() {
                    hints.insert(if f & (1 << row) != 0 { lit } else { -lit });
                }
            }
        };
        let full = u64::MAX >> (64 - enc.cases);
        for (n, node) in net.nets.iter().enumerate() {
            let c = self.terminals[n];
            let p = self.grid.point(c);
            match node.driver {
                super::NetDriver::Input(_) => {
                    let best = enc
                        .switches
                        .iter()
                        .filter(|s| s.net == n && s.lit != -1)
                        .min_by_key(|s| {
                            let q = self.grid.point(s.cell);
                            (
                                (0..3).map(|i| p[i].abs_diff(q[i])).sum::<usize>(),
                                s.attach != Direction::Bottom,
                            )
                        });
                    if let Some(s) = best {
                        mark(s.cell, s.lit, Some(functions[n]));
                        if let Some(support) = enc.geometry.step(s.cell, s.attach) {
                            mark(support, enc.solid[support], Some(functions[n]));
                        }
                    }
                }
                super::NetDriver::Gate => {
                    let base = self.bases[n];
                    if let Some(i) = super::encode::TORCH_ATTACH
                        .iter()
                        .position(|&d| enc.geometry.step(c, d) == Some(base))
                    {
                        mark(c, enc.torch[c][i], Some(functions[n]));
                        mark(base, enc.solid[base], Some(!functions[n] & full));
                    }
                }
                super::NetDriver::Or => {}
            }
        }
        let mut owners = vec![Vec::new(); self.grid.length()];
        for (n, tree) in self.trees.iter().enumerate() {
            for &c in tree {
                owners[c].push(n);
            }
        }
        for (c, owner) in owners.iter().enumerate() {
            if let [n] = owner.as_slice() {
                if let Some(base) = enc.geometry.step(c, Direction::Bottom) {
                    // At a provisional crossing either net may change its
                    // layer; leave both kinds and support choices to SAT.
                    if owners[base].is_empty() {
                        mark(c, enc.dust[c], Some(functions[*n]));
                        mark(base, enc.solid[base], None);
                    }
                }
            }
        }
        hints.into_iter().filter(|&l| l > 1).collect()
    }

    pub(super) fn base(&self, n: usize) -> usize {
        self.bases[n]
    }
    pub(super) fn terminal(&self, n: usize) -> usize {
        self.terminals[n]
    }
    pub(super) fn follows(&self, n: usize, c: usize) -> bool {
        self.trees[n].contains(&c)
    }
    pub(super) fn allows(&self, p: Point, f: u64) -> bool {
        f == 0 || self.functions[self.grid.id(p)].contains(&f)
    }
    pub(super) fn share_polarities(&mut self, input: u64, inverted: u64) {
        for choices in &mut self.functions {
            if choices.contains(&inverted) {
                choices.insert(input);
            }
        }
    }

    pub(super) fn usable(&self, p: Point) -> bool {
        self.usable[self.grid.id(p)]
    }
}
