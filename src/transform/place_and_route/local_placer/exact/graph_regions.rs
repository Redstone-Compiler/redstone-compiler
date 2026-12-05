//! A reversible placement preference computed from the NOR dependency graph.
//! Regions cover all heights. They contain no block, orientation, route, or
//! external pin assignments. The unrestricted solve drops the one guard.
use std::collections::{BTreeMap, BTreeSet};

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rsdsl::formula::ClauseSink;

use super::{Encoding, NetDriver, NorNetlist};

type Point = [usize; 2];

#[derive(Clone, Copy)]
struct Region {
    lo: Point,
    hi: Point,
}
impl Region {
    fn between(a: Point, b: Point, radius: usize) -> Self {
        Self {
            lo: [
                a[0].min(b[0]).saturating_sub(radius),
                a[1].min(b[1]).saturating_sub(radius),
            ],
            hi: [
                a[0].max(b[0]).saturating_add(radius),
                a[1].max(b[1]).saturating_add(radius),
            ],
        }
    }
    fn contains(self, p: Point) -> bool {
        (0..2).all(|i| self.lo[i] <= p[i] && p[i] <= self.hi[i])
    }
}

fn distance(a: Point, b: Point) -> usize {
    a[0].abs_diff(b[0]) + a[1].abs_diff(b[1])
}

/// Quadratic wire length penalizes single long nets. Swaps keep the sites
/// distributed across the available area. Inputs prefer exterior slots,
/// since native switches must sit on a boundary of the box.
fn place_graph(net: &NorNetlist, extent: Point, seed: u32) -> Vec<Point> {
    let n = net.nets.len();
    if n == 0 {
        return Vec::new();
    }
    let cols = ((n as f64 * extent[0] as f64 / extent[1] as f64)
        .sqrt()
        .ceil() as usize)
        .clamp(1, n);
    let rows = n.div_ceil(cols);
    let coord = |index: usize, count: usize, side: usize| {
        if count == 1 {
            (side - 1) / 2
        } else {
            (index * (side - 1) + (count - 1) / 2) / (count - 1)
        }
    };
    let mut slots = (0..rows * cols)
        .map(|i| {
            [
                coord(i % cols, cols, extent[0]),
                coord(i / cols, rows, extent[1]),
            ]
        })
        .collect::<Vec<_>>();
    // Logic fed by several primary bits benefits from a compact pin group.
    // Count the common consumers through either polarity of each input.
    // Without this term low-cost gate locations can pull each switch to a
    // different face, leaving even a two-input detector an entire box apart.
    let primary = |source: usize| {
        if matches!(net.nets[source].driver, NetDriver::Input(_)) {
            Some(source)
        } else if let [raw] = net.nets[source].gate_inputs.as_slice() {
            matches!(net.nets[*raw].driver, NetDriver::Input(_)).then_some(*raw)
        } else {
            None
        }
    };
    let mut shared = BTreeMap::<(usize, usize), usize>::new();
    for node in &net.nets {
        let inputs = node
            .gate_inputs
            .iter()
            .filter_map(|&n| primary(n))
            .collect::<BTreeSet<_>>();
        for &p in &inputs {
            for &q in inputs.range(..p) {
                *shared.entry((q, p)).or_default() += 1;
            }
        }
    }
    let score = |places: &[Point]| {
        let mut cost = shared
            .iter()
            .map(|(&(p, q), &consumers)| {
                let d = distance(places[p], places[q]);
                consumers * d * d
            })
            .sum::<usize>();
        for (node, p) in net.nets.iter().zip(places) {
            if matches!(node.driver, NetDriver::Input(_)) {
                let boundary = p[0]
                    .min(extent[0] - 1 - p[0])
                    .min(p[1])
                    .min(extent[1] - 1 - p[1]);
                cost += 32 * boundary * boundary;
            }
            for &source in &node.gate_inputs {
                let d = distance(*p, places[source]);
                // Unary NORs can attach directly to their input source.
                // Keeping them together avoids spending long wires on inverters.
                let weight = if node.gate_inputs.len() == 1 { 12 } else { 1 };
                cost += weight * d * d;
            }
        }
        cost
    };
    let mut rng = StdRng::seed_from_u64(u64::from(seed));
    let mut best = slots.clone();
    let mut best_cost = score(&slots);
    let iterations = (40 * n * n).clamp(2000, 80000);
    for _ in 0..3 {
        slots.shuffle(&mut rng);
        let mut cost = score(&slots);
        for step in 0..iterations {
            let i = rng.gen_range(0..n);
            let j = rng.gen_range(0..slots.len());
            if i == j {
                continue;
            }
            slots.swap(i, j);
            let next = score(&slots);
            let t = (extent[0] + extent[1]) as f64 * (1. - step as f64 / iterations as f64).powi(2)
                + 0.05;
            if next <= cost || rng.gen::<f64>() < (-((next - cost) as f64) / t).exp() {
                cost = next;
                if next < best_cost {
                    best_cost = next;
                    best.clone_from(&slots);
                }
            } else {
                slots.swap(i, j);
            }
        }
    }
    best.truncate(n);
    // A high-fanout input may have an interior wire-length optimum. Start
    // its global routing tree on the nearest face so its signal corridor
    // always includes at least one possible physical switch.
    let perimeter = (0..extent[0])
        .flat_map(|x| {
            (0..extent[1])
                .filter(move |&y| x == 0 || y == 0 || x + 1 == extent[0] || y + 1 == extent[1])
                .map(move |y| [x, y])
        })
        .collect::<Vec<_>>();
    let mut contacts = Vec::new();
    for (node, p) in net.nets.iter().zip(&mut best) {
        if matches!(node.driver, NetDriver::Input(_)) {
            // Several interior optima can project to exactly the same face
            // cell. Separate the tentative primary contacts along that face
            // so their first route polarities do not short different inputs.
            let contact = perimeter
                .iter()
                .copied()
                .min_by_key(|&q| {
                    let d = distance(*p, q);
                    let overlap = contacts
                        .iter()
                        .map(|&other| match distance(q, other) {
                            0 => 40,
                            1 => 8,
                            _ => 0,
                        })
                        .sum::<usize>();
                    (d * d + overlap, d)
                })
                .expect("nonempty physical perimeter");
            *p = contact;
            contacts.push(contact);
        }
    }
    // An exterior switch can directly power the support of a neighboring
    // input inverter. Use that contact as the route center for the unary
    // node; every actual torch, base and switch is still selected by SAT.
    for (n, node) in net.nets.iter().enumerate() {
        let [parent] = node.gate_inputs.as_slice() else {
            continue;
        };
        if node.driver != NetDriver::Gate
            || !matches!(net.nets[*parent].driver, NetDriver::Input(_))
        {
            continue;
        }
        let [x, y] = best[*parent];
        let adjacent = [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ];
        if let Some(contact) = adjacent
            .into_iter()
            .filter(|&(x, y)| x < extent[0] && y < extent[1])
            .map(|(x, y)| [x, y])
            .min_by_key(|&q| {
                let occupied = best
                    .iter()
                    .enumerate()
                    .any(|(other, &p)| other != n && p == q);
                let boundary =
                    q[0] == 0 || q[1] == 0 || q[0] + 1 == extent[0] || q[1] + 1 == extent[1];
                (occupied, boundary, distance(q, best[n]))
            })
        {
            best[n] = contact;
        }
    }
    best
}

pub(super) struct GraphRegions {
    routed: Option<super::graph_corridors::Corridors>,
    centers: Vec<Point>,
    functions: Vec<u64>,
    wires: BTreeMap<u64, Vec<Region>>,
    gates: BTreeMap<u64, Vec<Region>>,
}

impl GraphRegions {
    pub(super) fn new(
        net: &NorNetlist,
        dim: super::DimSize,
        radius: usize,
        seed: u32,
        classes: &[u64],
    ) -> Self {
        let centers = place_graph(net, [dim.0, dim.1], seed);
        let functions = net
            .net_values()
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold(0u64, |f, (i, &on)| f | (u64::from(on) << i))
            })
            .collect::<Vec<_>>();
        let mut wires = BTreeMap::<u64, Vec<Region>>::new();
        let mut gates = BTreeMap::<u64, Vec<Region>>::new();
        for (n, node) in net.nets.iter().enumerate() {
            let center = centers[n];
            let near = Region::between(center, center, radius);
            wires.entry(functions[n]).or_default().push(near);
            if node.driver == NetDriver::Gate {
                gates.entry(functions[n]).or_default().push(near);
            }
            for &p in &node.gate_inputs {
                wires
                    .entry(functions[p])
                    .or_default()
                    .push(Region::between(centers[p], center, radius));
            }
            // Intermediate passive ORs may combine any subset of the input
            // wires before the gate. For wide fan-ins let these classes range
            // over the entire box rather than enumerating 2^fanin subsets.
            if node.gate_inputs.len() <= 8 {
                let mut partial = vec![0];
                for &p in &node.gate_inputs {
                    let prev = partial.len();
                    for j in 0..prev {
                        partial.push(partial[j] | functions[p]);
                    }
                }
                for f in partial {
                    wires.entry(f).or_default().push(near);
                }
            } else {
                let full = Region {
                    lo: [0, 0],
                    hi: [dim.0 - 1, dim.1 - 1],
                };
                for &f in classes {
                    wires.entry(f).or_default().push(full);
                }
            }
        }
        Self {
            routed: None,
            centers,
            functions,
            wires,
            gates,
        }
    }

    pub(super) fn add_guides(
        &mut self,
        net: &NorNetlist,
        dim: super::DimSize,
        radius: usize,
        seed: u32,
    ) {
        if net.nets.iter().all(|n| n.gate_inputs.len() <= 8) {
            self.routed = Some(super::graph_corridors::Corridors::new(
                net,
                &self.centers,
                dim,
                radius,
                &self.functions,
                seed,
            ));
        }
    }

    /// A heavily shared input inversion can be placed independently near
    /// several consumers. Its tree then carries the raw input up to each
    /// selected local inverter, chosen together with every other block.
    pub(super) fn distribute_input_inverters(&mut self, net: &NorNetlist) {
        for (g, gate) in net.nets.iter().enumerate() {
            let [parent] = gate.gate_inputs.as_slice() else {
                continue;
            };
            if gate.driver != NetDriver::Gate
                || !matches!(net.nets[*parent].driver, NetDriver::Input(_))
            {
                continue;
            }
            let raw = self.functions[*parent];
            let inverted = self.functions[g];
            let branches = self.wires.get(&inverted).cloned().unwrap_or_default();
            self.wires.entry(raw).or_default().extend(&branches);
            self.gates.entry(inverted).or_default().extend(branches);
            if let Some(routed) = &mut self.routed {
                routed.share_polarities(raw, inverted);
            }
        }
    }

    pub(super) fn function(&self, n: usize) -> u64 {
        self.functions[n]
    }
    pub(super) fn terminal(&self, enc: &Encoding, n: usize) -> usize {
        self.routed.as_ref().map_or_else(
            || {
                let [x, y] = self.centers[n];
                enc.geometry
                    .index(super::Position(x, y, enc.geometry.dim.2 / 2))
            },
            |r| r.terminal(n),
        )
    }
    pub(super) fn base(&self, enc: &Encoding, n: usize) -> usize {
        self.routed
            .as_ref()
            .map_or_else(|| self.terminal(enc, n), |r| r.base(n))
    }
    pub(super) fn follows(&self, n: usize, c: usize) -> bool {
        self.routed.as_ref().is_some_and(|r| r.follows(n, c))
    }

    pub(super) fn allows_wire(&self, xyz: [usize; 3], f: u64) -> bool {
        if let Some(routed) = &self.routed {
            return routed.usable(xyz) && routed.allows(xyz, f);
        }
        let pos = [xyz[0], xyz[1]];
        f == 0
            || self
                .wires
                .get(&f)
                .is_some_and(|places| places.iter().any(|r| r.contains(pos)))
    }

    pub(super) fn allows_switch(
        &self,
        point: Point,
        net: usize,
        dim: super::DimSize,
        radius: usize,
    ) -> bool {
        let center = self.centers[net];
        let boundary = center[0]
            .min(dim.0 - 1 - center[0])
            .min(center[1])
            .min(dim.1 - 1 - center[1]);
        Region::between(center, center, radius + boundary).contains(point)
    }

    pub(super) fn allows_any_gate(&self, pos: Point) -> bool {
        self.gates.values().flatten().any(|r| r.contains(pos))
    }
}

#[derive(Default)]
pub(super) struct Guidance {
    pub(super) selectors: Vec<i32>,
    pub(super) phases: Vec<i32>,
    pub(super) incoming: BTreeMap<String, Vec<i32>>,
}

pub(super) fn preference(
    enc: &Encoding,
    net: &NorNetlist,
    program: &mut rsdsl::Program,
    prepared: Option<&GraphRegions>,
    config: &super::ExactPlacerConfig,
) -> (i32, Guidance) {
    let radius = config.tuning.graph_region_radius;
    let guard = program.fresh();
    let dim = enc.geometry.dim;
    let fallback;
    let regions = match prepared {
        Some(scope) => scope,
        None => {
            let classes = enc.classes.iter().map(|c| c.function).collect::<Vec<_>>();
            fallback = GraphRegions::new(net, dim, radius, config.seed, &classes);
            &fallback
        }
    };
    let mut exclusions = 0usize;
    for c in 0..enc.geometry.len() {
        let pos = enc.geometry.position(c);
        let p = [pos.0, pos.1];
        let torch = program.any_literal(&enc.torch[c]);
        for (k, class) in enc.classes.iter().enumerate() {
            if class.function == 0 {
                continue;
            }
            let lit = enc.class_lits[c][k];
            if lit == -1 {
                continue;
            }
            if !regions.allows_wire([pos.0, pos.1, pos.2], class.function) {
                program.add_clause(&[-guard, -lit], "임시 배선 신호 영역");
                exclusions += 1;
            } else if !regions
                .gates
                .get(&class.function)
                .is_some_and(|regions| regions.iter().any(|r| r.contains(p)))
            {
                program.add_clause(&[-guard, -torch, -lit], "임시 논리 원천 영역");
                exclusions += 1;
            }
        }
    }
    for s in &enc.switches {
        let pos = enc.geometry.position(s.cell);
        if !regions.allows_switch([pos.0, pos.1], s.net, dim, radius) {
            program.add_clause(&[-guard, -s.lit], "임시 입력 탐색 영역");
        }
    }
    let guidance = if config.tuning.graph_source_tiles > 0 {
        match super::origin_sets::unique_positive_labels(net, 8) {
            Ok(labels) => prove_sources(enc, net, program, guard, regions, &labels, config),
            Err(error) => {
                tracing::debug!(%error, "no unambiguous original-source masks for regional routing");
                Guidance::default()
            }
        }
    } else {
        Guidance::default()
    };
    tracing::info!(
        radius,
        exclusions,
        centers=?regions.centers,
        "reversible dependency-graph regions; all voxel placements remain SAT choices"
    );
    (guard, guidance)
}

/// Each active tile must be reached from an original driver on an actual
/// power arc. At side one this is a per-origin voxel reachability proof.
/// Larger tiles forget intra-tile disconnections; the native checker still
/// validates those in every complete solution.
fn prove_sources(
    enc: &Encoding,
    net: &NorNetlist,
    program: &mut rsdsl::Program,
    guard: i32,
    regions: &GraphRegions,
    labels: &BTreeMap<u64, u64>,
    config: &super::ExactPlacerConfig,
) -> Guidance {
    let side = config.tuning.graph_source_tiles;
    let distance_band = config.tuning.graph_distance_band;
    let variants = config.tuning.graph_path_variants;
    let adaptive = config.tuning.graph_core_slice.is_some();
    use rsdsl::formula::unsigned_order_witness;
    let dim = enc.geometry.dim;
    let nx = dim.0.div_ceil(side);
    let ny = dim.1.div_ceil(side);
    let count = nx * ny * dim.2.div_ceil(side);
    let cells = enc.geometry.len();
    let places = (0..cells)
        .map(|c| enc.geometry.position(c))
        .collect::<Vec<_>>();
    let tile = places
        .iter()
        .map(|p| p.0 / side + nx * (p.1 / side + ny * (p.2 / side)))
        .collect::<Vec<_>>();
    let mut arcs = BTreeMap::<(usize, usize), Vec<i32>>::new();
    for edge in super::acyclic::power_edges(&enc.relations, cells, true) {
        if edge.source != edge.sink {
            let lit = program.all_literal(&edge.literals(enc).collect::<Vec<_>>());
            arcs.entry((edge.source, edge.sink)).or_default().push(lit);
        }
    }
    let arcs = arcs
        .into_iter()
        .map(|((s, t), v)| (s, t, program.any_literal(&v)))
        .collect::<Vec<_>>();
    let mut roots = enc.torch.iter().map(|t| t.to_vec()).collect::<Vec<_>>();
    for s in &enc.switches {
        roots[s.cell].push(s.lit);
    }
    let roots = roots
        .iter()
        .map(|v| program.any_literal(v))
        .collect::<Vec<_>>();
    let bits = usize::BITS - (count - 1).leading_zeros();
    let mut memberships = 0;
    let mut library = (variants > 0)
        .then(|| super::graph_paths::RouteLibrary::new(enc, net, regions, &config.tuning, program));
    let mut guidance = Guidance::default();
    let mut route_options = 0usize;
    let mut neighbors = vec![Vec::new(); cells];
    if distance_band > 0 {
        for &(s, t, lit) in &arcs {
            if lit != -1 {
                neighbors[s].push(t);
            }
        }
    }
    for (n, &f) in regions.functions.iter().enumerate() {
        let relevant = enc
            .classes
            .iter()
            .enumerate()
            .filter_map(|(k, v)| {
                labels
                    .get(&v.function)
                    .is_some_and(|&mask| mask & (1 << n) != 0)
                    .then_some((k, v.function))
            })
            .collect::<Vec<_>>();
        if relevant.is_empty() {
            continue;
        }
        let Some(root_class) = enc.classes.iter().position(|c| c.function == f) else {
            continue;
        };
        let mut marked = vec![Vec::new(); count];
        let mut generators = vec![Vec::new(); count];
        let mut incoming = vec![Vec::new(); cells];
        let mut membership = Vec::with_capacity(cells);
        for (c, p) in places.iter().enumerate() {
            let pos = [p.0, p.1, p.2];
            let possible = relevant
                .iter()
                .filter(|(k, f)| enc.class_lits[c][*k] != -1 && regions.allows_wire(pos, *f))
                .map(|(k, _)| enc.class_lits[c][*k])
                .collect::<Vec<_>>();
            let m = program.any_literal(&possible);
            membership.push(m);
            if m == -1 {
                continue;
            }
            memberships += 1;
            marked[tile[c]].push(m);
            if regions.allows_wire(pos, f) {
                let driver = program.all_literal(&[roots[c], enc.class_lits[c][root_class]]);
                generators[tile[c]].push(driver);
                incoming[c].push(driver);
            }
        }
        if let Some(paths) = &mut library {
            let mut certs = config.tuning.graph_path_cover.then(|| incoming.clone());
            let (selectors, count) = paths.require_paths(
                n,
                &membership,
                regions,
                program,
                guard,
                adaptive,
                certs.as_deref_mut(),
            );
            if let Some(certs) = certs {
                let select = if adaptive {
                    let s = program.fresh();
                    guidance.selectors.push(s);
                    guidance
                        .incoming
                        .entry(net.nets[n].name.clone())
                        .or_default()
                        .push(s);
                    s
                } else {
                    guard
                };
                rooted_cover(program, guard, select, &arcs, &membership, certs);
            }
            for (child, select) in selectors {
                guidance.selectors.push(select);
                guidance
                    .incoming
                    .entry(net.nets[child].name.clone())
                    .or_default()
                    .push(select);
            }
            route_options += count;
        }
        let local_only = library.is_some() && distance_band == 0;
        let metric = if distance_band > 0 {
            let approximate = regions.routed.as_ref().map_or_else(
                || {
                    let [x, y] = regions.centers[n];
                    enc.geometry.index(super::Position(x, y, dim.2 / 2))
                },
                |route| route.terminal(n),
            );
            let position = places[approximate];
            let root = (0..cells)
                .filter(|&c| membership[c] != -1)
                .min_by_key(|&c| {
                    let p = places[c];
                    position.0.abs_diff(p.0) + position.1.abs_diff(p.1) + position.2.abs_diff(p.2)
                });
            let mut distance = vec![usize::MAX; cells];
            if let Some(root) = root {
                use std::cmp::Reverse;
                let mut queue = std::collections::BinaryHeap::from([Reverse((0usize, root))]);
                distance[root] = 0;
                while let Some(Reverse((cost, c))) = queue.pop() {
                    if cost != distance[c] {
                        continue;
                    }
                    for &next in &neighbors[c] {
                        if membership[next] == -1 {
                            continue;
                        }
                        let step = if regions.routed.as_ref().is_some_and(|r| r.follows(n, next)) {
                            1
                        } else {
                            2
                        };
                        if cost + step < distance[next] {
                            distance[next] = cost + step;
                            queue.push(Reverse((distance[next], next)));
                        }
                    }
                }
            }
            let local_bits = if distance_band > 1 {
                usize::BITS - distance_band.saturating_mul(3).leading_zeros()
            } else {
                0
            };
            let ranks = membership
                .iter()
                .map(|&m| {
                    if m == -1 {
                        Vec::new()
                    } else {
                        (0..local_bits).map(|_| program.fresh()).collect()
                    }
                })
                .collect::<Vec<Vec<_>>>();
            let selector = if adaptive {
                let s = program.fresh();
                guidance.selectors.push(s);
                s
            } else {
                guard
            };
            Some((distance, ranks, selector))
        } else {
            None
        };
        let mut ordered = if metric.is_some() {
            incoming.clone()
        } else {
            Vec::new()
        };
        let mut crosses = BTreeMap::<(usize, usize), Vec<i32>>::new();
        for &(s, t, arc) in &arcs {
            if membership[s] == -1 {
                continue;
            }
            program.add_clause(
                &[-guard, -arc, -membership[s], membership[t]],
                "수동 연결이 원본 신호를 보존",
            );
            if membership[t] == -1 {
                continue;
            }
            let edge = program.all_literal(&[arc, membership[s]]);
            incoming[t].push(edge);
            if let Some((dist, ranks, _)) = &metric {
                let a = dist[s] / distance_band;
                let b = dist[t] / distance_band;
                let forward = if a < b {
                    1
                } else if a > b {
                    -1
                } else if distance_band == 1 {
                    if (dist[s], s) < (dist[t], t) {
                        1
                    } else {
                        -1
                    }
                } else {
                    unsigned_order_witness(program, &ranks[s], &ranks[t], -1)
                };
                if forward != -1 {
                    ordered[t].push(program.all_literal(&[forward, edge]));
                }
            } else if !local_only && tile[s] != tile[t] {
                crosses.entry((tile[s], tile[t])).or_default().push(edge);
            }
        }
        for (c, mut options) in incoming.into_iter().enumerate() {
            if membership[c] != -1
                && (local_only || (metric.is_none() && side > 1) || (metric.is_some() && adaptive))
            {
                options.extend([-guard, -membership[c]]);
                program.add_clause(&options, "배선의 각 원천은 이 칸에 직접 들어옴");
            }
        }
        if let Some((_, _, selector)) = metric {
            for (c, mut why) in ordered.into_iter().enumerate() {
                if membership[c] != -1 {
                    why.extend([-guard, -selector, -membership[c]]);
                    program.add_clause(&why, "원천까지 거리가 감소하는 실제 공급 경로");
                }
            }
            continue;
        }
        if local_only {
            continue;
        }
        let mut reasons = generators;
        let ranks = marked
            .iter()
            .map(|group| {
                if group.is_empty() {
                    Vec::new()
                } else {
                    (0..bits).map(|_| program.fresh()).collect()
                }
            })
            .collect::<Vec<Vec<_>>>();
        for ((s, t), v) in crosses {
            let earlier = unsigned_order_witness(program, &ranks[s], &ranks[t], -1);
            let active = program.any_literal(&v);
            reasons[t].push(program.all_literal(&[earlier, active]));
        }
        for (t, mut choices) in reasons.into_iter().enumerate() {
            if !marked[t].is_empty() {
                choices.push(-guard);
                choices.push(-program.any_literal(&marked[t]));
                program.add_clause(
                    &choices,
                    "원본 신호는 연결된 구역을 따라 실제 게이트에서 도달",
                );
            }
        }
    }
    tracing::info!(
        side,
        count,
        memberships,
        distance_band,
        route_options,
        "physical source proof in graph placement regions"
    );
    if let Some(lib) = library {
        guidance.phases = lib.phases(enc,net);
        if adaptive && config.tuning.graph_pack_ms > 0 && config.tuning.graph_pack_trial {
            // A path already expands to physical native Feeds literals. Try
            // compatible whole routes together and release a failed route
            // before relaxing broader domain constraints.
            let sites=lib.packed_site_pairs(&guidance.phases,program);
            guidance.selectors.splice(0..0,guidance.phases.iter().copied().chain(sites));
        }
        let (selectors, polarities) = lib.joint_terminals(net, program, guard, adaptive);
        for (n, s) in selectors {
            guidance.selectors.push(s);
            guidance
                .incoming
                .entry(net.nets[n].name.clone())
                .or_default()
                .push(s);
        }
        guidance.phases.extend(polarities);
    }
    guidance
}

/// Dust prefixes are rooted in actual switches and torches. Two final
/// physical arcs allow their repeater, base or adjacent weakly powered
/// support to carry the same bit without having to put dust in its cell.
fn rooted_cover(
    program: &mut rsdsl::Program,
    guard: i32,
    select: i32,
    arcs: &[(usize, usize, i32)],
    membership: &[i32],
    certificates: Vec<Vec<i32>>,
) {
    let mut reached = certificates
        .into_iter()
        .map(|mut paths| {
            paths.sort_unstable();
            paths.dedup();
            program.any_literal(&paths)
        })
        .collect::<Vec<_>>();
    for depth in 0..2 {
        let mut next = reached.iter().map(|&p| vec![p]).collect::<Vec<_>>();
        for &(s, t, edge) in arcs {
            if reached[s] != -1 && membership[t] != -1 {
                next[t].push(program.all_literal(&[reached[s], edge]));
            }
        }
        if depth == 1 {
            for (t, mut options) in next.into_iter().enumerate() {
                if membership[t] != -1 {
                    options.extend([-guard, -select, -membership[t]]);
                    program.add_clause(
                        &options,
                        "배선의 원천은 실제 스위치나 토치에서 유한 경로로 도달",
                    );
                }
            }
        } else {
            reached = next
                .into_iter()
                .zip(membership)
                .map(|(opts, &m)| {
                    let some = program.any_literal(&opts);
                    program.all_literal(&[some, m])
                })
                .collect();
        }
    }
}

/// Keep empty regions out of a preliminary dependency cone. No Air literal
/// is added to the final CNF, and previous gates can move at every step.
pub(super) struct StageAreas {
    terminals: Vec<[usize; 3]>,
    radius: usize,
    direct_inputs: bool,
}
impl StageAreas {
    pub(super) fn new(
        enc: &Encoding,
        net: &NorNetlist,
        radius: usize,
        seed: u32,
        direct_inputs: bool,
    ) -> Self {
        let dim = enc.geometry.dim;
        let centers = place_graph(net, [dim.0, dim.1], seed);
        Self {
            terminals: super::graph_corridors::terminal_positions(net, &centers, dim, seed),
            radius,
            direct_inputs,
        }
    }
    pub(super) fn restrict(
        &self,
        enc: &Encoding,
        net: &NorNetlist,
        retained: &[&str],
        current: &str,
        trial: &mut Vec<i32>,
    ) -> Vec<i32> {
        let mut active = BTreeSet::new();
        let mut queue = net
            .nets
            .iter()
            .enumerate()
            .filter(|(_, n)| n.name == current || retained.contains(&n.name.as_str()))
            .map(|(n, _)| n)
            .chain(
                net.outputs
                    .iter()
                    .filter(|(name, _)| name == current || retained.contains(&name.as_str()))
                    .map(|(_, n)| *n),
            )
            .collect::<Vec<_>>();
        if queue.is_empty() {
            return Vec::new();
        }
        if self.direct_inputs {
            queue.extend(net.nets.iter().enumerate().filter_map(|(n, gate)| {
                let [source] = gate.gate_inputs.as_slice() else {
                    return None;
                };
                (gate.driver == NetDriver::Gate
                    && matches!(net.nets[*source].driver, NetDriver::Input(_)))
                .then_some(n)
            }));
        }
        while let Some(n) = queue.pop() {
            if active.insert(n) {
                queue.extend(&net.nets[n].gate_inputs);
            }
        }
        let mut active_regions = Vec::new();
        let mut switch_regions = Vec::new();
        for (n, node) in net.nets.iter().enumerate() {
            let [x, y, z] = self.terminals[n];
            let p = [x, y];
            if matches!(node.driver, NetDriver::Input(_)) {
                switch_regions.push((Region::between(p, p, 1), z.saturating_sub(1)..=z + 1));
            }
            if active.contains(&n) || matches!(node.driver, NetDriver::Input(_)) {
                if let Some(paths) = enc.graph_stage_paths.get(&node.name) {
                    trial.extend(paths);
                }
            }
            if active.contains(&n) {
                for &other in &node.gate_inputs {
                    let [u, v, h] = self.terminals[other];
                    let radius = if node.gate_inputs.len() == 1 {
                        1
                    } else {
                        self.radius
                    };
                    active_regions.push((
                        Region::between(p, [u, v], radius),
                        z.min(h).saturating_sub(1)..=z.max(h) + 1,
                    ));
                }
            }
        }
        for (c, &air) in enc.air.iter().enumerate() {
            let p = enc.geometry.position(c);
            let point = [p.0, p.1];
            if active_regions
                .iter()
                .any(|(xy, z)| xy.contains(point) && z.contains(&p.2))
            {
                continue;
            }
            if switch_regions
                .iter()
                .any(|(xy, z)| xy.contains(point) && z.contains(&p.2))
            {
                // An input outside the present cone only needs a switch
                // and its attached block. Excluding dust here prevents
                // disconnected phantom bus islands during this stage.
                trial.extend(enc.torch[c].iter().chain(&enc.repeater[c]).map(|&l| -l));
                trial.push(-enc.dust[c]);
            } else {
                trial.push(air);
            }
        }
        // Isolated stages otherwise disable a prerequisite when an earlier
        // attempt to place it timed out. Every gate in the active cone
        // remains an available source while the solver reroutes the cone.
        let active_names = active
            .iter()
            .map(|&n| net.nets[n].name.as_str())
            .collect::<BTreeSet<_>>();
        enc.logical_stages
            .iter()
            .filter(|(name, _, _)| active_names.contains(name.as_str()))
            .map(|(_, source, _)| *source)
            .collect()
    }
}

/// The route is inferred from the netlist only. It may be inconsistent,
/// incomplete, or have crossings. No part of it is a feasibility condition.
pub(super) fn phase_guidance(
    enc: &Encoding,
    net: &NorNetlist,
    seed: u32,
    prepared: Option<&GraphRegions>,
) -> Vec<i32> {
    if !net.state.is_empty() || net.nets.iter().any(|node| node.gate_inputs.len() > 8) {
        return Vec::new();
    }
    let mut owned;
    let scope = if let Some(scope) = prepared.filter(|s| s.routed.is_some()) {
        scope
    } else {
        let fs = enc.classes.iter().map(|c| c.function).collect::<Vec<_>>();
        owned = GraphRegions::new(net, enc.geometry.dim, 1, seed, &fs);
        owned.add_guides(net, enc.geometry.dim, 1, seed);
        &owned
    };
    let hints = scope
        .routed
        .as_ref()
        .expect("eligible graph corridors")
        .phase_literals(enc, net, &scope.functions);
    tracing::info!(
        literals = hints.len(),
        "initial SAT polarities from coarse netlist routing"
    );
    hints
}

/// Group the narrow assumptions by original source or by the gate where a
/// partial OR is useful. Each selector can be dropped independently without
/// changing a neighbor's allowed sites or constraining a physical block.
pub(super) fn narrow_groups(
    enc: &Encoding,
    net: &NorNetlist,
    program: &mut rsdsl::Program,
    seed: u32,
    duplicates: bool,
) -> eyre::Result<Vec<i32>> {
    let masks = super::origin_sets::unique_positive_labels(net, 8)?;
    let functions = enc.classes.iter().map(|k| k.function).collect::<Vec<_>>();
    let mut narrow = GraphRegions::new(net, enc.geometry.dim, 1, seed, &functions);
    narrow.add_guides(net, enc.geometry.dim, 1, seed);
    if duplicates {
        narrow.distribute_input_inverters(net);
    }
    let inputs = net
        .nets
        .iter()
        .map(|g| g.gate_inputs.iter().fold(0u64, |m, &n| m | (1 << n)))
        .collect::<Vec<_>>();
    let mut groups = (0..net.nets.len())
        .map(|_| (0usize, program.fresh()))
        .collect::<Vec<_>>();
    for (k, &f) in functions.iter().enumerate() {
        let Some(&mask) = masks.get(&f) else {
            continue;
        };
        if mask == 0 {
            continue;
        }
        let owner = if mask.is_power_of_two() {
            mask.trailing_zeros() as usize
        } else {
            let Some(n) = inputs.iter().position(|parents| mask & !parents == 0) else {
                continue;
            };
            n
        };
        let (count, guard) = &mut groups[owner];
        for c in 0..enc.geometry.len() {
            let lit = enc.class_lits[c][k];
            if lit == -1 {
                continue;
            }
            let p = enc.geometry.position(c);
            if !narrow.allows_wire([p.0, p.1, p.2], f) {
                program.add_clause(&[-*guard, -lit], "해당 논리 신호의 좁은 1차 통로");
                *count += 1;
            } else if narrow
                .gates
                .get(&f)
                .is_some_and(|regions| !regions.iter().any(|r| r.contains([p.0, p.1])))
            {
                let torch = program.any_literal(&enc.torch[c]);
                if torch != -1 {
                    program.add_clause(
                        &[-*guard, -torch, -lit],
                        "좁은 도착 구역 안에서 논리 게이트 선택",
                    );
                    *count += 1;
                }
            }
        }
    }
    groups.retain(|(count, _)| *count > 0);
    groups.sort_by_key(|(count, _)| std::cmp::Reverse(*count));
    Ok(groups.into_iter().map(|(_, guard)| guard).collect())
}

pub(super) struct NarrowSearch {
    groups: Vec<i32>,
    slice: Option<std::time::Duration>,
}

impl NarrowSearch {
    pub(super) fn new(enc: &Encoding, slice: Option<std::time::Duration>) -> Self {
        Self {
            groups: enc.narrow_corridors.clone(),
            slice,
        }
    }
    pub(super) fn assume(
        &self,
        assumptions: &mut Vec<i32>,
        signal: &mut super::StopSignal<'_>,
    ) -> Option<std::time::Instant> {
        let slice = self.slice?;
        if self.groups.is_empty() {
            return None;
        }
        assumptions.extend(&self.groups);
        let end = std::time::Instant::now() + slice;
        signal.deadline = Some(signal.deadline.map_or(end, |d| d.min(end)));
        Some(end)
    }
    pub(super) fn retry(
        &mut self,
        result: super::SolveResult,
        solver: &super::SatSolver,
        global: Option<std::time::Instant>,
        local: Option<std::time::Instant>,
        stop: &std::sync::atomic::AtomicBool,
        worker: usize,
    ) -> bool {
        let Some(local) = local else {
            return false;
        };
        let now = std::time::Instant::now();
        if stop.load(std::sync::atomic::Ordering::Relaxed) || global.is_some_and(|d| now >= d) {
            return false;
        }
        let old = self.groups.len();
        match result {
            super::SolveResult::Unsat => {
                // Any satisfying assignment must leave at least one of the
                // core's narrow route domains. Prefer the member with the
                // most alternative sites.
                let Some(i) = self.groups.iter().position(|&g| solver.failed(g)) else {
                    return false;
                };
                self.groups.remove(i);
            }
            super::SolveResult::Interrupted if now >= local => {
                self.groups.drain(..old.div_ceil(4));
            }
            _ => return false,
        }
        tracing::info!(
            worker,
            widened = old - self.groups.len(),
            remaining = self.groups.len(),
            ?result,
            "expanded decoder routing corridors"
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::super::{
        DimSize, Encoding, ExactLocalPlacer, ExactOutcome, ExactPlacerConfig, NorNetlist,
    };

    #[test]
    fn grounded_graph_regions_reduce_choices_and_keep_a_verified_nor() -> eyre::Result<()> {
        let net = NorNetlist::from_text("out=NOR(a,b)")?;
        let placer = ExactLocalPlacer::from_netlist(net);
        let mut cfg = ExactPlacerConfig::new(DimSize(3, 5, 3));
        cfg.optimize = false;
        cfg.rank_levels = 0;
        cfg.stage_levels = 0;
        cfg.time_limit = Some(Duration::from_secs(20));
        cfg.tuning.graph_region_radius = 2;
        cfg.tuning.prefer_logical_order = Some(Duration::from_secs(10));
        let full = Encoding::build_dsl(placer.netlist(), &cfg)?;
        cfg.model_params.insert("graph_scope".into(), true.into());
        let scoped = Encoding::build_dsl(placer.netlist(), &cfg)?;
        let choices = |enc: &Encoding| {
            enc.class_lits
                .iter()
                .flatten()
                .filter(|lit| **lit != -1)
                .count()
        };
        assert!(choices(&scoped) < choices(&full));
        let (outcome, _) = placer.place(&cfg)?;
        assert!(matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
        cfg.tuning.graph_source_tiles = 2;
        cfg.tuning.graph_path_variants = 2;
        cfg.tuning.graph_routing_guides = true;
        cfg.model_params
            .insert("lazy_dust_merge".into(), true.into());
        cfg.model_params
            .insert("graph_mask_power".into(), true.into());
        let (outcome, _) = placer.place(&cfg)?;
        let ExactOutcome::Placed(witness) = outcome else {
            panic!("{outcome:?}");
        };

        // Independently ground the original full electrical CNF on precisely
        // the block kinds selected by the source-mask model.
        cfg.model_params.remove("graph_scope");
        cfg.model_params.remove("graph_mask_power");
        cfg.tuning.prefer_logical_order = None;
        cfg.fixed_cells.extend(
            (0..full.geometry.len())
                .map(|c| full.geometry.position(c))
                .map(|p| (p, super::super::CellKind::Air)),
        );
        cfg.fixed_cells.extend(witness.cells.iter().copied());
        for port in &witness.placed.inputs {
            let position = port.position();
            let super::super::CellKind::Switch(attach) = cfg.fixed_cells[&position] else {
                panic!("the source-mask input is not a switch");
            };
            cfg.input_sites
                .insert(port.name.clone(), vec![(position, attach)]);
        }
        for port in witness.placed.outputs {
            cfg.output_sites
                .insert(port.name.clone(), vec![port.position()]);
        }
        let (outcome, _) = placer.place(&cfg)?;
        assert!(matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
        Ok(())
    }
    #[test]
    fn distance_proofs_keep_an_inverter_without_fixed_cells() -> eyre::Result<()> {
        let net = NorNetlist::from_text("out=NOR(a)")?;
        let placer = ExactLocalPlacer::from_netlist(net);
        let mut cfg = ExactPlacerConfig::new(DimSize(3, 1, 2));
        cfg.rank_levels = 0;
        cfg.stage_levels = 0;
        cfg.time_limit = Some(Duration::from_secs(4));
        cfg.tuning.graph_region_radius = 2;
        cfg.tuning.graph_source_tiles = 1;
        cfg.tuning.graph_routing_guides = true;
        cfg.tuning.prefer_logical_order = Some(Duration::from_secs(2));
        for param in ["graph_scope", "graph_mask_power", "lazy_dust_merge"] {
            cfg.model_params.insert(param.into(), true.into());
        }
        for (band, paths, cover) in [(1, 0, false), (3, 0, false), (0, 2, false), (0, 2, true)] {
            cfg.tuning.graph_path_cover = cover;
            cfg.tuning.graph_distance_band = band;
            cfg.tuning.graph_path_variants = paths;
            let (outcome, _) = placer.place(&cfg)?;
            assert!(
                matches!(outcome, ExactOutcome::Placed(_)),
                "distance band={band}, route variants={paths}: {outcome:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn stage_requires_paths_only_for_its_transitive_inputs() -> eyre::Result<()> {
        let net = NorNetlist::from_text("inv=NOR(a); out=NOR(inv,b)")?;
        let mut cfg = ExactPlacerConfig::new(DimSize(4, 5, 3));
        cfg.tuning.graph_region_radius = 2;
        cfg.tuning.graph_source_tiles = 2;
        cfg.tuning.graph_path_variants = 2;
        cfg.tuning.graph_core_slice = Some(Duration::from_secs(1));
        cfg.tuning.graph_routing_guides = true;
        cfg.tuning.prefer_logical_order = Some(Duration::from_secs(2));
        cfg.model_params.insert("graph_scope".into(), true.into());
        let enc = Encoding::build_dsl(&net, &cfg)?;
        let stage = super::StageAreas::new(&enc, &net, 2, cfg.seed, false);
        let inv = &enc.graph_stage_paths["inv"];
        let output = &enc.graph_stage_paths["out"];
        assert_eq!((inv.len(), output.len()), (1, 2));
        let mut partial = Vec::new();
        let _ = stage.restrict(&enc, &net, &[], "inv", &mut partial);
        assert!(partial.contains(&inv[0]));
        assert!(output.iter().all(|l| !partial.contains(l)));
        let mut complete = Vec::new();
        let _ = stage.restrict(&enc, &net, &[], "out", &mut complete);
        assert!(inv.iter().chain(output).all(|l| complete.contains(l)));
        Ok(())
    }

    #[test]
    fn physical_paths_can_meet_at_a_passive_output_without_a_torch() -> eyre::Result<()> {
        let net = NorNetlist::from_text("out=OR(a,b)")?;
        let placer = ExactLocalPlacer::from_netlist(net);
        let mut cfg = ExactPlacerConfig::new(DimSize(5, 4, 3));
        cfg.rank_levels = 0;
        cfg.stage_levels = 0;
        cfg.time_limit = Some(Duration::from_secs(12));
        cfg.tuning.graph_region_radius = 2;
        cfg.tuning.graph_source_tiles = 1;
        cfg.tuning.graph_path_variants = 3;
        cfg.tuning.graph_path_cover = true;
        cfg.tuning.graph_joint_paths = true;
        cfg.tuning.graph_pack_ms = 200;
        cfg.tuning.graph_routing_guides = true;
        cfg.tuning.prefer_logical_order = Some(Duration::from_secs(10));
        for key in ["graph_scope", "graph_mask_power", "lazy_dust_merge"] {
            cfg.model_params.insert(key.into(), true.into());
        }
        let (outcome, _) = placer.place(&cfg)?;
        assert!(matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
        Ok(())
    }

    #[test]
    fn scoped_power_proof_survives_releasing_an_impossible_checkpoint() -> eyre::Result<()> {
        let net = NorNetlist::from_text("out=NOR(a)")?;
        let placer = ExactLocalPlacer::from_netlist(net);
        let mut cfg = ExactPlacerConfig::new(DimSize(3, 1, 2));
        cfg.rank_levels = 0;
        cfg.stage_levels = 0;
        cfg.tuning.graph_region_radius = 4;
        cfg.tuning.graph_source_tiles = 1;
        cfg.tuning.stage_edit_radius = Some(0);
        cfg.tuning.prefer_logical_order = Some(Duration::from_secs(2));
        cfg.time_limit = Some(Duration::from_secs(6));
        for x in 0..3 {
            for z in 0..2 {
                cfg.tuning.starting_cells.insert(
                    super::super::Position(x, 0, z),
                    super::super::CellKind::Solid,
                );
            }
        }
        for key in ["graph_scope", "graph_mask_power", "lazy_dust_merge"] {
            cfg.model_params.insert(key.into(), true.into());
        }
        let (outcome, _) = placer.place(&cfg)?;
        assert!(matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
        Ok(())
    }

    #[test]
    fn rooted_cover_rejects_a_powered_cycle_after_its_only_feed_is_removed() {
        use std::sync::atomic::AtomicBool;

        use rsdsl::formula::ClauseSink;

        use super::super::{SatSolver, SolveResult, StopSignal};
        let model = rsdsl::Model::parse("route", "rsdsl 2; model Route;").unwrap();
        let mut program = model
            .ground(&rsdsl::Instance::new("test"), Default::default())
            .unwrap();
        let feed = program.fresh();
        let branch = program.fresh();
        let cover = program.fresh();
        let bits = [1, 1, 1];
        let arcs = [(0, 1, feed), (1, 2, branch), (2, 1, branch)];
        super::rooted_cover(
            &mut program,
            1,
            cover,
            &arcs,
            &bits,
            vec![vec![1], vec![], vec![]],
        );
        let mut solver = SatSolver::new(1);
        solver.add_stream(program.literals());
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: None,
            restart: None,
        };
        assert_eq!(
            solver.solve(&[cover, feed, branch], &signal),
            SolveResult::Sat
        );
        assert_eq!(
            solver.solve(&[cover, -feed, branch], &signal),
            SolveResult::Unsat
        );
        assert_eq!(
            solver.solve(&[-cover, -feed, branch], &signal),
            SolveResult::Sat
        );
    }

    #[test]
    fn a_refuted_narrow_route_releases_only_a_core_member() {
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        use super::super::{SatSolver, SolveResult, StopSignal};
        let mut solver = SatSolver::new(4);
        solver.add_clause(&[-2, -3]);
        let stop = AtomicBool::new(false);
        let mut signal = StopSignal {
            stop: &stop,
            deadline: None,
            restart: None,
        };
        let mut search = super::NarrowSearch {
            groups: vec![2, 3, 4],
            slice: Some(Duration::from_secs(2)),
        };
        let mut initial = Vec::new();
        let cutoff = search.assume(&mut initial, &mut signal);
        assert_eq!(solver.solve(&initial, &signal), SolveResult::Unsat);
        assert!(search.retry(SolveResult::Unsat, &solver, None, cutoff, &stop, 0));
        assert_eq!(search.groups.len(), 2);
        assert!(search.groups.contains(&4));
        assert_eq!(solver.solve(&search.groups, &signal), SolveResult::Sat);
        assert!(cutoff.is_some_and(|d| d > Instant::now()));
    }
}
