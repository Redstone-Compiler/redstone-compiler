//! Whole-route decisions. A route literal entails the source switch/torch,
//! every actual electrical feed, and the consuming torch on the final base.
//! All incident paths share the native block and gate decisions.
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use rsdsl::formula::ClauseSink;

use super::encode::{SinkKind, SourceKind};
use super::graph_regions::GraphRegions;
use super::{Encoding, NetDriver, NorNetlist};

struct Candidate {
    lit: i32,
    cells: Vec<usize>,
    face: usize,
}
struct RouteGroup {
    source: usize,
    target: usize,
    paths: Vec<Candidate>,
}
pub(super) struct RouteLibrary {
    packing: Option<super::graph_pack::Packing>,
    pack_ms: usize,
    pack_merge_distance: usize,
    arrivals: Option<Vec<BTreeMap<usize, Vec<i32>>>>,
    representative: Vec<Option<usize>>,
    groups: Vec<RouteGroup>,
    prefer_paths: bool,
    from: Vec<Vec<(usize, i32)>>,
    bases: Vec<Vec<(usize, i32)>>,
    children: Vec<Vec<usize>>,
    primary: Vec<bool>,
    passive: Vec<bool>,
    monitor_direct: [BTreeMap<(usize, usize), i32>; 2],
    monitor_tails: Vec<Vec<(usize, usize, i32, usize)>>,
    starts: [Vec<Vec<(usize, i32, usize)>>; 2],
    direct: [BTreeMap<(usize, usize), i32>; 2],
    // (last dust, physical face feeding the base, suffix literal, cost)
    tails: Vec<Vec<(usize, usize, i32, usize)>>,
    arcs: Vec<Vec<(usize, i32, usize)>>,
    variants: usize,
}

impl RouteLibrary {
    pub(super) fn new(
        enc: &Encoding,
        net: &NorNetlist,
        regions: &GraphRegions,
        tuning: &super::ExactTuning,
        program: &mut rsdsl::Program,
    ) -> Self {
        let variants = tuning.graph_path_variants;
        let prefer_paths = tuning.graph_phase_guidance;
        let joint_paths = tuning.graph_joint_paths;
        let mut from = vec![Vec::new(); net.nets.len()];
        let mut bases = from.clone();
        let mut children = vec![Vec::new(); net.nets.len()];
        let geometry = enc.geometry;
        let full = u64::MAX >> (64 - enc.cases);
        let sites = variants.saturating_add(5).min(12);
        for (n, node) in net.nets.iter().enumerate() {
            for &p in &node.gate_inputs {
                children[p].push(n);
            }
            let f = regions.function(n);
            let Some(k) = enc.classes.iter().position(|cl| cl.function == f) else {
                continue;
            };
            let root = geometry.position(regions.terminal(enc, n));
            let base = geometry.position(regions.base(enc, n));
            let distance = |c, p: super::Position| {
                let q = geometry.position(c);
                p.0.abs_diff(q.0) + p.1.abs_diff(q.1) + p.2.abs_diff(q.2)
            };
            let mut roots = Vec::new();
            if matches!(node.driver, NetDriver::Input(_)) {
                let mut by_cell = BTreeMap::<_, Vec<i32>>::new();
                for sw in &enc.switches {
                    if sw.net == n && sw.lit != -1 {
                        by_cell.entry(sw.cell).or_default().push(sw.lit);
                    }
                }
                for (c, v) in by_cell {
                    roots.push((c, program.any_literal(&v)));
                }
            } else if node.driver == NetDriver::Gate {
                let mut cells = (0..geometry.len())
                    .filter(|&c| {
                        enc.class_lits[c][k] != -1 && enc.torch[c].iter().any(|&l| l != -1)
                    })
                    .collect::<Vec<_>>();
                cells.sort_by_key(|&c| (distance(c, root), c));
                cells.truncate(sites);
                let complement = enc.classes.iter().position(|cl| cl.function == (!f & full));
                let mut by_base = BTreeMap::<_, Vec<i32>>::new();
                for c in cells {
                    let mut options = Vec::new();
                    for (&torch, attach) in enc.torch[c].iter().zip(super::encode::TORCH_ATTACH) {
                        let Some(b) = geometry.step(c, attach) else {
                            continue;
                        };
                        if torch == -1 || !complement.is_some_and(|j| enc.class_lits[b][j] != -1) {
                            continue;
                        }
                        let placed = program.all_literal(&[torch, enc.class_lits[c][k]]);
                        options.push(placed);
                        by_base.entry(b).or_default().push(placed);
                    }
                    let any = program.any_literal(&options);
                    if any != -1 {
                        roots.push((c, any));
                    }
                }
                bases[n] = by_base
                    .into_iter()
                    .map(|(b, v)| (b, program.any_literal(&v)))
                    .collect();
                bases[n].sort_by_key(|&(b, _)| (distance(b, base), b));
                bases[n].truncate(sites * 2);
            } else if node.driver == NetDriver::Or {
                let mut monitors = BTreeMap::<usize, Vec<i32>>::new();
                for (name, id) in &net.outputs {
                    if *id != n {
                        continue;
                    }
                    for site in enc
                        .output_sites
                        .iter()
                        .filter(|s| s.name == *name && s.lit != -1)
                    {
                        if enc.dust[site.cell] != -1 && enc.class_lits[site.cell][k] != -1 {
                            monitors.entry(site.cell).or_default().push(site.lit);
                        }
                    }
                }
                bases[n] = monitors
                    .into_iter()
                    .map(|(c, observations)| {
                        let observed = program.any_literal(&observations);
                        (
                            c,
                            program.all_literal(&[observed, enc.dust[c], enc.class_lits[c][k]]),
                        )
                    })
                    .collect();
                bases[n].sort_by_key(|&(c, _)| (distance(c, base), c));
                bases[n].truncate(sites * 2);
            }
            roots.sort_by_key(|&(c, _)| (distance(c, root), c));
            roots.truncate(sites);
            from[n] = roots;
        }
        let representative = bases
            .iter()
            .enumerate()
            .map(|(n, options)| {
                if net.nets[n].driver == NetDriver::Or {
                    return options.first().map(|&(cell, _)| cell);
                }
                let &(out, _) = from[n].first()?;
                options.iter().find_map(|&(base, _)| {
                    super::encode::TORCH_ATTACH
                        .iter()
                        .enumerate()
                        .any(|(a, &dir)| {
                            geometry.step(out, dir) == Some(base) && enc.torch[out][a] != -1
                        })
                        .then_some(base)
                })
            })
            .collect();
        let cells = geometry.len();
        let mut arcs = vec![Vec::new(); cells];
        let mut starts: [Vec<Vec<(usize, i32, usize)>>; 2] =
            std::array::from_fn(|_| vec![Vec::new(); cells]);
        let mut direct_sets: [BTreeMap<(usize, usize), Vec<i32>>; 2] = Default::default();
        let mut tails = vec![Vec::new(); cells];
        let mut solid_dust = vec![Vec::new(); cells];
        let mut repeater_dust = vec![Vec::new(); cells];
        let mut repeater_solid = vec![Vec::new(); cells];
        for r in &enc.relations {
            if r.lit == -1 {
                continue;
            }
            let (s, t) = (r.source, r.sink);
            match (r.source_kind, r.sink_kind) {
                (SourceKind::Dust, SinkKind::Dust) => arcs[s].push((
                    t,
                    r.lit,
                    if geometry.position(s).2 == geometry.position(t).2 {
                        10
                    } else {
                        15
                    },
                )),
                (SourceKind::Dust, SinkKind::Solid) => tails[t].push((s, s, r.lit, 9)),
                (SourceKind::Solid, SinkKind::Dust) => solid_dust[s].push((t, r.lit)),
                (SourceKind::Repeater, SinkKind::Dust) => repeater_dust[s].push((t, r.lit)),
                (SourceKind::Repeater, SinkKind::Solid) => repeater_solid[s].push((t, r.lit)),
                (SourceKind::Torch | SourceKind::Switch, SinkKind::Dust) => {
                    starts[usize::from(r.source_kind == SourceKind::Switch)][s].push((t, r.lit, 10))
                }
                (SourceKind::Torch | SourceKind::Switch, SinkKind::Solid) => direct_sets
                    [usize::from(r.source_kind == SourceKind::Switch)]
                .entry((s, t))
                .or_default()
                .push(r.lit),
                _ => {}
            }
        }
        let straight = |a, b, c| {
            let a = geometry.position(a);
            let b = geometry.position(b);
            let c = geometry.position(c);
            a.2 == b.2 && c.2 == b.2 && a.0 + c.0 == 2 * b.0 && a.1 + c.1 == 2 * b.1
        };
        for r in &enc.relations {
            if r.lit == -1 {
                continue;
            }
            let (s, t) = (r.source, r.sink);
            let primary = usize::from(r.source_kind == SourceKind::Switch);
            match (r.source_kind, r.sink_kind) {
                (SourceKind::Torch | SourceKind::Switch, SinkKind::Solid) => {
                    for &(dest, feed) in &solid_dust[t] {
                        if dest != s {
                            starts[primary][s].push((
                                dest,
                                program.all_literal(&[r.lit, feed]),
                                18,
                            ));
                        }
                    }
                }
                (SourceKind::Dust | SourceKind::Torch | SourceKind::Switch, SinkKind::Repeater) => {
                    for &(dest, feed) in &repeater_dust[t] {
                        if straight(s, t, dest) {
                            let lit = program.all_literal(&[r.lit, feed]);
                            if r.source_kind == SourceKind::Dust {
                                arcs[s].push((dest, lit, 26));
                            } else {
                                starts[primary][s].push((dest, lit, 20));
                            }
                        }
                    }
                    for &(dest, feed) in &repeater_solid[t] {
                        if straight(s, t, dest) {
                            let lit = program.all_literal(&[r.lit, feed]);
                            if r.source_kind == SourceKind::Dust {
                                tails[dest].push((s, t, lit, 19));
                            } else {
                                direct_sets[primary].entry((s, dest)).or_default().push(lit);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let passive = net
            .nets
            .iter()
            .map(|node| node.driver == NetDriver::Or)
            .collect::<Vec<_>>();
        let (monitor_tails, monitor_direct) = if passive.iter().any(|&v| v) {
            let mut monitor_tails = vec![Vec::new(); cells];
            for (s, outgoing) in arcs.iter().enumerate() {
                for &(t, edge, cost) in outgoing {
                    let buffered = cost == 26;
                    let face = if buffered {
                        let p = geometry.position(s);
                        let q = geometry.position(t);
                        geometry.index(super::Position((p.0 + q.0) / 2, (p.1 + q.1) / 2, p.2))
                    } else {
                        s
                    };
                    monitor_tails[t].push((s, face, edge, if buffered { 8 } else { cost }));
                }
            }
            let monitor_direct = std::array::from_fn(|role| {
                let mut direct = BTreeMap::<_, Vec<i32>>::new();
                for (s, outgoing) in starts[role].iter().enumerate() {
                    for &(t, edge, _) in outgoing {
                        direct.entry((s, t)).or_default().push(edge);
                    }
                }
                direct
                    .into_iter()
                    .map(|(k, alternatives)| (k, program.any_literal(&alternatives)))
                    .collect()
            });
            (monitor_tails, monitor_direct)
        } else {
            (Vec::new(), Default::default())
        };
        let direct = direct_sets.map(|m| {
            m.into_iter()
                .map(|(k, v)| (k, program.any_literal(&v)))
                .collect()
        });
        let primary = net
            .nets
            .iter()
            .map(|n| matches!(n.driver, NetDriver::Input(_)))
            .collect();
        Self {
            packing: (tuning.graph_pack_ms > 0).then(Default::default),
            pack_ms: tuning.graph_pack_ms,
            pack_merge_distance: tuning.graph_pack_merge_distance,
            arrivals: joint_paths.then(|| vec![BTreeMap::new(); net.nets.len()]),
            representative,
            groups: Vec::new(),
            prefer_paths,
            from,
            bases,
            children,
            primary,
            passive,
            monitor_direct,
            monitor_tails,
            starts,
            tails,
            direct,
            arcs,
            variants,
        }
    }

    pub(super) fn require_paths(
        &mut self,
        n: usize,
        members: &[i32],
        regions: &GraphRegions,
        program: &mut rsdsl::Program,
        guard: i32,
        adaptive: bool,
        mut certificates: Option<&mut [Vec<i32>]>,
    ) -> (Vec<(usize, i32)>, usize) {
        let children = &self.children[n];
        if children.is_empty() && certificates.is_none() {
            return (Vec::new(), 0);
        }
        let role = usize::from(self.primary[n]);
        let mut options = vec![BTreeSet::new(); children.len()];
        let mut arrivals = self
            .arrivals
            .is_some()
            .then(|| vec![BTreeMap::<usize, BTreeSet<i32>>::new(); children.len()]);
        let mut proposed = (0..children.len())
            .map(|_| BTreeMap::new())
            .collect::<Vec<_>>();
        for &(source, root) in &self.from[n] {
            if members[source] == -1 {
                continue;
            }
            for variant in 0..self.variants {
                let mut queue = BinaryHeap::from([Reverse((0usize, source))]);
                let mut cost = vec![usize::MAX; members.len()];
                let mut prev = vec![None; members.len()];
                let mut settled = Vec::new();
                cost[source] = 0;
                while let Some(Reverse((d, c))) = queue.pop() {
                    if d != cost[c] {
                        continue;
                    }
                    if certificates.is_some() && c != source {
                        settled.push(c);
                    }
                    let outgoing = if c == source {
                        &self.starts[role][c]
                    } else {
                        &self.arcs[c]
                    };
                    for &(t, edge, length) in outgoing {
                        if members[t] == -1 {
                            continue;
                        }
                        let mut noise = (c as u64).wrapping_mul(11400714819323198485)
                            ^ (t as u64).wrapping_mul(7046029254386353131)
                            ^ (variant as u64).wrapping_mul(14029467366897019727);
                        noise ^= noise >> 27;
                        noise = noise.wrapping_mul(0x3c79ac492ba7b653);
                        let off = if regions.follows(n, t) { 0 } else { 4 };
                        let step = length
                            + off
                            + if variant == 0 {
                                0
                            } else {
                                (noise >> 59) as usize
                            };
                        if d + step < cost[t] {
                            cost[t] = d + step;
                            prev[t] = Some((c, edge));
                            queue.push(Reverse((cost[t], t)));
                        }
                    }
                }
                // The shortest-path tree shares actual feed prefixes across
                // all physical ingress faces and all consumers of this net.
                let mut reaches = vec![None; members.len()];
                reaches[source] = Some(root);
                if let Some(certs) = certificates.as_deref_mut() {
                    for &c in &settled {
                        let (p, edge) = prev[c].expect("a settled non-root has a predecessor");
                        let prefix = program.all_literal(&[
                            reaches[p].expect("positive arc costs settle the prefix first"),
                            edge,
                            members[c],
                        ]);
                        reaches[c] = Some(prefix);
                        certs[c].push(prefix);
                    }
                }
                for (i, &child) in children.iter().enumerate() {
                    for &(base_cell, base) in &self.bases[child] {
                        let prefer = self.prefer_paths
                            && self.from[n].first().is_some_and(|&(q, _)| q == source)
                            && self.representative[child] == Some(base_cell);
                        let (direct, tails) = if self.passive[child] {
                            (&self.monitor_direct, &self.monitor_tails)
                        } else {
                            (&self.direct, &self.tails)
                        };
                        if let Some(&edge) = direct[role].get(&(source, base_cell)) {
                            let lit = program.all_literal(&[root, edge, base]);
                            if let Some(pack) = &mut self.packing {
                                pack.add((n, child, source, base_cell), lit, source, 0, Vec::new);
                            }
                            options[i].insert(lit);
                            if let Some(by_cell) = &mut arrivals {
                                if lit != -1 {
                                    by_cell[i].entry(base_cell).or_default().insert(lit);
                                }
                            }
                            if prefer && lit != -1 {
                                proposed[i].entry(lit).or_insert(Candidate {
                                    lit,
                                    cells: Vec::new(),
                                    face: source,
                                });
                            }
                        }
                        let mut faces = BTreeMap::<(usize, bool), (usize, usize, i32)>::new();
                        for &(dust, face, last, delay) in &tails[base_cell] {
                            if dust == source || prev[dust].is_none() {
                                continue;
                            }
                            let score = cost[dust] + delay;
                            let old = faces
                                .entry((face, self.passive[child] && face != dust))
                                .or_insert((usize::MAX, dust, last));
                            if score < old.0 {
                                *old = (score, dust, last);
                            }
                        }
                        for ((face, _), (score, dust, last)) in faces {
                            let mut missing = Vec::new();
                            let mut c = dust;
                            while reaches[c].is_none() {
                                let (up, edge) = prev[c].unwrap();
                                missing.push((c, edge));
                                c = up;
                            }
                            let mut prefix = reaches[c].unwrap();
                            for &(next, edge) in missing.iter().rev() {
                                prefix = program.all_literal(&[prefix, edge, members[next]]);
                                reaches[next] = Some(prefix);
                            }
                            let lit = program.all_literal(&[prefix, last, base]);
                            let cells = || {
                                let mut cells = vec![face];
                                let mut c = dust;
                                while c != source {
                                    cells.push(c);
                                    c = prev[c].unwrap().0;
                                }
                                cells.sort_unstable();
                                cells.dedup();
                                cells
                            };
                            if let Some(pack) = &mut self.packing {
                                pack.add((n, child, source, base_cell), lit, face, score, cells);
                            }
                            options[i].insert(lit);
                            if let Some(by_cell) = &mut arrivals {
                                if lit != -1 {
                                    by_cell[i].entry(base_cell).or_default().insert(lit);
                                }
                            }
                            if prefer && lit != -1 {
                                proposed[i].entry(lit).or_insert_with(|| Candidate {
                                    lit,
                                    cells: cells(),
                                    face,
                                });
                            }
                        }
                    }
                }
            }
        }
        if let (Some(table), Some(arrivals)) = (&mut self.arrivals, arrivals) {
            for (&child, by_cell) in children.iter().zip(arrivals) {
                for (c, literals) in by_cell {
                    let feeder = program.any_literal(&literals.into_iter().collect::<Vec<_>>());
                    if feeder != -1 {
                        table[child].entry(c).or_default().push(feeder);
                    }
                }
            }
        }
        for (&target, paths) in children.iter().zip(proposed) {
            if !paths.is_empty() {
                self.groups.push(RouteGroup {
                    source: n,
                    target,
                    paths: paths.into_values().collect(),
                });
            }
        }
        let mut selectors = Vec::new();
        let mut count = 0;
        for (&child, paths) in children.iter().zip(options) {
            let select = if adaptive {
                let v = program.fresh();
                selectors.push((child, v));
                v
            } else {
                guard
            };
            let mut clause = vec![-guard, -select];
            count += paths.len();
            clause.extend(&paths);
            program.add_clause(&clause, "실제 게이트와 받침을 잇는 경로 후보 중 하나");
            tracing::debug!(
                source = n,
                target = child,
                paths = paths.len(),
                "native feed route choices"
            );
        }
        (selectors, count)
    }
    /// One terminal decision commits every fan-in to a compatible source
    /// path ending at the same support or observable dust junction.
    pub(super) fn joint_terminals(
        &self,
        net: &NorNetlist,
        program: &mut rsdsl::Program,
        guard: i32,
        adaptive: bool,
    ) -> (Vec<(usize, i32)>, Vec<i32>) {
        let Some(arrivals) = &self.arrivals else {
            return (Vec::new(), Vec::new());
        };
        let mut selectors = Vec::new();
        let mut polarities = Vec::new();
        let mut terminals = 0;
        for (n, options) in arrivals.iter().enumerate() {
            let count = net.nets[n].gate_inputs.len();
            if count < 2 {
                continue;
            }
            let select = if adaptive {
                let s = program.fresh();
                selectors.push((n, s));
                s
            } else {
                guard
            };
            let mut choices = vec![-guard, -select];
            for (&cell, feeders) in options {
                if feeders.len() != count {
                    continue;
                }
                let feasible = program.all_literal(feeders);
                if feasible == -1 {
                    continue;
                }
                choices.push(feasible);
                terminals += 1;
                if self.prefer_paths && self.representative[n] == Some(cell) {
                    polarities.push(feasible);
                }
            }
            program.add_clause(
                &choices,
                "모든 원천을 같은 게이트 받침 또는 관측 가루에서 수신",
            );
        }
        tracing::info!(terminals, "joint physical receiver locations");
        (selectors, polarities)
    }
    pub(super) fn packed_site_pairs(
        &self,
        chosen: &[i32],
        program: &mut rsdsl::Program,
    ) -> Vec<i32> {
        self.packing.as_ref().map_or_else(Vec::new, |p| {
            p.site_alternatives(chosen)
                .iter()
                .map(|v| program.any_literal(v))
                .collect()
        })
    }
    /// Negotiate a consistent first *polarity* for whole routes. The
    /// suggested paths share the same tentative gate sites. Rerouting
    /// avoids other nets, redstone adjacency, and reused input faces.
    pub(super) fn phases(&self, enc: &Encoding, net: &NorNetlist) -> Vec<i32> {
        if let Some(pack) = &self.packing {
            let phases = pack.phases(enc, net, self.pack_ms, self.pack_merge_distance);
            if !phases.is_empty() {
                return phases;
            }
        }
        if self.groups.is_empty() {
            return Vec::new();
        }
        let mut nearby = vec![Vec::new(); enc.geometry.len()];
        for (c, around) in nearby.iter_mut().enumerate() {
            let p = enc.geometry.position(c);
            for z in p.2.saturating_sub(1)..=(p.2 + 1).min(enc.geometry.dim.2 - 1) {
                for y in p.1.saturating_sub(1)..=(p.1 + 1).min(enc.geometry.dim.1 - 1) {
                    for x in p.0.saturating_sub(1)..=(p.0 + 1).min(enc.geometry.dim.0 - 1) {
                        if x.abs_diff(p.0) + y.abs_diff(p.1) <= 1 {
                            let v = enc.geometry.index(super::Position(x, y, z));
                            around.push((
                                v,
                                if v == c {
                                    90usize
                                } else if x == p.0 && y == p.1 {
                                    24
                                } else {
                                    16
                                },
                            ));
                        }
                    }
                }
            }
        }
        let mut occupancy = vec![vec![0i32; self.from.len()]; enc.geometry.len()];
        let mut ingress = BTreeMap::<(usize, usize), i32>::new();
        let mut selected = vec![None; self.groups.len()];
        for pass in 0..8 {
            for step in 0..self.groups.len() {
                let i = (step + pass * 5) % self.groups.len();
                let g = &self.groups[i];
                let adjust =
                    |idx: usize,
                     delta: i32,
                     counts: &mut Vec<Vec<i32>>,
                     faces: &mut BTreeMap<(usize, usize), i32>| {
                        let p = &g.paths[idx];
                        for &c in &p.cells {
                            counts[c][g.source] += delta;
                        }
                        *faces.entry((g.target, p.face)).or_default() += delta;
                    };
                if let Some(old) = selected[i] {
                    adjust(old, -1, &mut occupancy, &mut ingress);
                }
                let best = (0..g.paths.len())
                    .min_by_key(|&j| {
                        let p = &g.paths[j];
                        let mut overlap = 0usize;
                        for &c in &p.cells {
                            for &(other, penalty) in &nearby[c] {
                                if occupancy[other]
                                    .iter()
                                    .enumerate()
                                    .any(|(n, &used)| n != g.source && used > 0)
                                {
                                    overlap += penalty;
                                }
                            }
                        }
                        let shared_face = ingress.get(&(g.target, p.face)).copied().unwrap_or(0);
                        (500 * shared_face as usize + overlap + p.cells.len(), j)
                    })
                    .unwrap();
                selected[i] = Some(best);
                adjust(best, 1, &mut occupancy, &mut ingress);
            }
        }
        let hints = self
            .groups
            .iter()
            .zip(selected)
            .map(|(g, j)| g.paths[j.unwrap()].lit)
            .collect::<Vec<_>>();
        tracing::info!(
            routes = hints.len(),
            "initial whole-route phases from shared gate sites"
        );
        hints
    }
}
