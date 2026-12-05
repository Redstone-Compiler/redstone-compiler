//! Pick mutually compatible path polarities using a small, separate SAT
//! model of gate contacts and wire use. Its model is never a voxel solution.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::encode::TORCH_ATTACH;
use super::{Encoding, NetDriver, NorNetlist, SatSolver, SolveResult, StopSignal};

struct Path {
    physical: i32,
    face: usize,
    cost: usize,
    interior: Vec<usize>,
}

#[derive(Default)]
pub(super) struct Packing {
    // (source net, sink net, physical driver cell, physical receiver cell)
    routes: BTreeMap<(usize, usize, usize, usize), Vec<Path>>,
}
impl Packing {
    pub(super) fn add(
        &mut self,
        ends: (usize, usize, usize, usize),
        physical: i32,
        face: usize,
        cost: usize,
        interior: impl FnOnce() -> Vec<usize>,
    ) {
        if physical == -1 {
            return;
        }
        let group = self.routes.entry(ends).or_default();
        let same_face = group.iter().position(|p| p.face == face);
        if same_face.is_some_and(|i| group[i].cost <= cost) {
            return;
        }
        let old = same_face.or_else(|| {
            (group.len() >= 4).then(|| {
                group
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, p)| p.cost)
                    .unwrap()
                    .0
            })
        });
        if let Some(i) = old {
            if cost >= group[i].cost {
                return;
            }
            group.swap_remove(i);
        }
        group.push(Path {
            physical,
            face,
            cost,
            interior: interior(),
        });
    }

    pub(super) fn site_alternatives(&self, chosen: &[i32]) -> Vec<Vec<i32>> {
        let chosen = chosen.iter().copied().collect::<BTreeSet<_>>();
        self.routes
            .values()
            .filter(|paths| paths.len() > 1 && paths.iter().any(|p| chosen.contains(&p.physical)))
            .map(|paths| paths.iter().map(|p| p.physical).collect())
            .collect()
    }

    pub(super) fn phases(
        &self,
        enc: &Encoding,
        net: &NorNetlist,
        millis: usize,
        merge_distance: usize,
    ) -> Vec<i32> {
        let nodes = net.nets.len();
        let mut sat = Builder {
            solver: SatSolver::new(1),
            last: 1,
        };
        sat.solver.set_option("phase", 0);
        sat.solver.add_clause(&[1]);
        let mut roots = vec![BTreeMap::new(); nodes];
        let mut bases = roots.clone();
        let mut occupied = vec![BTreeMap::new(); enc.geometry.len()];
        let mut strands = vec![BTreeMap::new(); enc.geometry.len()];
        let solid = (0..enc.geometry.len())
            .map(|_| sat.fresh())
            .collect::<Vec<_>>();
        let mut branches = BTreeMap::<(usize, usize), Vec<(i32, i32)>>::new();
        for (&(src, dst, from, to), variants) in &self.routes {
            let r = *roots[src].entry(from).or_insert_with(|| sat.fresh());
            let b = *bases[dst].entry(to).or_insert_with(|| sat.fresh());
            let source = *occupied[from].entry(src).or_insert_with(|| sat.fresh());
            let target = *occupied[to]
                .entry(nodes + dst)
                .or_insert_with(|| sat.fresh());
            sat.solver.add_clause(&[-r, source]);
            sat.solver.add_clause(&[-b, target]);
            sat.solver.add_clause(&[-r, -solid[from]]);
            let passive = net.nets[dst].driver == NetDriver::Or;
            sat.solver
                .add_clause(&[-b, if passive { -solid[to] } else { solid[to] }]);
            if passive {
                if let Some(floor) = enc.geometry.position(to).down() {
                    sat.solver
                        .add_clause(&[-b, solid[enc.geometry.index(floor)]]);
                } else {
                    sat.solver.add_clause(&[-b]);
                }
            }
            let paths = branches.entry((src, dst)).or_default();
            for path in variants {
                if path.interior.contains(&to) {
                    continue;
                }
                let v = sat.fresh();
                paths.push((v, path.physical));
                sat.solver.add_clause(&[-v, r]);
                sat.solver.add_clause(&[-v, b]);
                for &c in &path.interior {
                    let strand = *strands[c].entry(src).or_insert_with(|| sat.fresh());
                    sat.solver.add_clause(&[-v, strand]);
                    if merge_distance > 0 {
                        let owner = *occupied[c].entry(src).or_insert_with(|| sat.fresh());
                        let p = enc.geometry.position(c);
                        let q = enc.geometry.position(to);
                        let distance = p.0.abs_diff(q.0) + p.1.abs_diff(q.1) + p.2.abs_diff(q.2);
                        if distance <= merge_distance {
                            // A single fanout net can use its own conductor or
                            // release it to a common OR of this sink's fanins.
                            let trunk = *occupied[c]
                                .entry(2 * nodes + dst)
                                .or_insert_with(|| sat.fresh());
                            sat.solver.add_clause(&[-v, owner, trunk]);
                        } else {
                            sat.solver.add_clause(&[-v, owner]);
                        }
                    }
                }
            }
        }
        let mut co_inputs = BTreeSet::new();
        for gate in &net.nets {
            for &a in &gate.gate_inputs {
                for &b in &gate.gate_inputs {
                    co_inputs.insert((a, b));
                }
            }
        }
        for (c, passes) in strands.iter().enumerate() {
            let p = enc.geometry.position(c);
            for (&src, &used) in passes {
                if merge_distance == 0 {
                    let owner = *occupied[c].entry(src).or_insert_with(|| sat.fresh());
                    sat.solver.add_clause(&[-used, owner]);
                }
                sat.solver.add_clause(&[-used, -solid[c]]);
                if let Some(floor) = p.down() {
                    sat.solver
                        .add_clause(&[-used, solid[enc.geometry.index(floor)]]);
                } else {
                    sat.solver.add_clause(&[-used]);
                }
                for near in p
                    .cardinal()
                    .into_iter()
                    .filter(|q| enc.geometry.dim.bound_on(*q))
                {
                    let d = enc.geometry.index(near);
                    if d <= c {
                        continue;
                    }
                    for (&other, &foreign) in &strands[d] {
                        if src != other && !co_inputs.contains(&(src, other)) {
                            sat.solver.add_clause(&[-used, -foreign]);
                        }
                    }
                }
            }
        }
        let mut cross_site = BTreeSet::new();
        for n in 0..nodes {
            sat.at_most_one(roots[n].values().copied());
            sat.at_most_one(bases[n].values().copied());
            for (&c, &r) in &roots[n] {
                for (&b, &v) in &bases[n] {
                    let compatible = TORCH_ATTACH.iter().enumerate().any(|(slot, &d)| {
                        enc.geometry.step(c, d) == Some(b) && enc.torch[c][slot] != -1
                    });
                    if !compatible {
                        cross_site.insert((-r, -v));
                    }
                }
            }
        }
        for (a, b) in cross_site {
            sat.solver.add_clause(&[a, b]);
        }
        for owners in &occupied {
            sat.at_most_one(owners.values().copied());
        }
        let mut groups = branches
            .into_values()
            .filter(|p| !p.is_empty())
            .map(|p| {
                let enable = sat.fresh();
                let mut clause = vec![-enable];
                clause.extend(p.iter().map(|&(v, _)| v));
                sat.solver.add_clause(&clause);
                (enable, p)
            })
            .collect::<Vec<_>>();
        // Harder paths first in the cold complete attempt. For partial
        // solutions, add small batches and keep the previous satisfiable set.
        groups.sort_by_key(|(_, options)| options.len());
        let deadline = Instant::now() + Duration::from_millis(millis as u64);
        let stop = AtomicBool::new(false);
        let mut best = Vec::new();
        let mut accepted = Vec::new();
        let solve = |solver: &mut SatSolver, selected: &[usize], until: Instant| {
            let assumptions = selected.iter().map(|&i| groups[i].0).collect::<Vec<_>>();
            let signal = StopSignal {
                stop: &stop,
                deadline: Some(until.min(deadline)),
                restart: None,
            };
            if solver.solve(&assumptions, &signal) != SolveResult::Sat {
                return None;
            }
            Some(
                selected
                    .iter()
                    .map(|&i| {
                        groups[i]
                            .1
                            .iter()
                            .find(|&&(v, _)| solver.value(v))
                            .unwrap()
                            .1
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let all = (0..groups.len()).collect::<Vec<_>>();
        if let Some(paths) = solve(
            &mut sat.solver,
            &all,
            Instant::now() + Duration::from_millis((millis / 4).max(1) as u64),
        ) {
            tracing::info!(
                selected = paths.len(),
                available = all.len(),
                "SAT-packed movable route phases"
            );
            return paths;
        }
        let mut batches = all
            .chunks(6)
            .map(<[usize]>::to_vec)
            .collect::<std::collections::VecDeque<_>>();
        while let Some(batch) = batches.pop_front() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let mut trial = accepted.clone();
            trial.extend(&batch);
            let slice = (deadline - now) / (batches.len() as u32 + 2);
            if let Some(paths) = solve(&mut sat.solver, &trial, now + slice) {
                accepted = trial;
                best = paths;
            } else if batch.len() > 1 {
                let half = batch.len().div_ceil(2);
                batches.push_back(batch[..half].to_vec());
                batches.push_back(batch[half..].to_vec());
            }
        }
        tracing::info!(
            selected = best.len(),
            available = all.len(),
            "SAT-packed movable route phases"
        );
        best
    }
}

struct Builder {
    solver: SatSolver,
    last: i32,
}
impl Builder {
    fn fresh(&mut self) -> i32 {
        self.last += 1;
        self.last
    }
    fn at_most_one(&mut self, choices: impl IntoIterator<Item = i32>) {
        let mut seen: Option<i32> = None;
        for v in choices {
            if let Some(old) = seen {
                self.solver.add_clause(&[-old, -v]);
                let prefix = self.fresh();
                self.solver.add_clause(&[-old, prefix]);
                self.solver.add_clause(&[-v, prefix]);
                seen = Some(prefix);
            } else {
                seen = Some(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{DimSize, Encoding, ExactPlacerConfig, NorNetlist};
    use super::Packing;
    #[test]
    fn sources_compete_for_route_interiors() -> eyre::Result<()> {
        let n = NorNetlist::from_text("out=OR(a,b)")?;
        let cfg = ExactPlacerConfig::new(DimSize(4, 3, 2));
        let enc = Encoding::build_dsl(&n, &cfg)?;
        let mut pack = Packing::default();
        pack.add((0, 2, 12, 20), 101, 16, 2, || vec![16]);
        pack.add((1, 2, 13, 20), 102, 16, 2, || vec![16]);
        pack.add((1, 2, 13, 20), 103, 18, 3, || vec![18]);
        let mut chosen = pack.phases(&enc, &n, 500, 0);
        chosen.sort();
        assert_eq!(chosen, vec![101, 103]);
        let mut same_receiver = Packing::default();
        same_receiver.add((0, 2, 12, 20), 101, 16, 2, || vec![16]);
        same_receiver.add((1, 2, 13, 20), 102, 16, 2, || vec![16]);
        let mut shared = same_receiver.phases(&enc, &n, 500, 2);
        shared.sort();
        assert_eq!(shared, vec![101, 102]);
        Ok(())
    }
}
