//! Original-netlist routing without per-net path variables. A useful wire
//! carries a subset of the inputs of some NOR, or one logical source.
//! When the OR truth function uniquely identifies each such subset, the
//! existing signal label already encodes the routing provenance.

use std::collections::{BTreeMap, BTreeSet};

use eyre::{ensure, eyre};

use super::encode::Encoding;
use super::{acyclic, NetDriver, NorNetlist};

/// Coarse regional proofs encode one source set per truth class. OR output
/// nets contribute no new identity. Preserve original net IDs so that
/// regional roots and per-gate membership use the same bit indices.
pub(super) fn unique_positive_labels(
    net: &NorNetlist,
    limit: usize,
) -> eyre::Result<BTreeMap<u64, u64>> {
    if net.nets.iter().all(|n| n.driver != NetDriver::Or) {
        return Ok(OriginSets::new(net, limit)?.labels);
    }
    super::bus_origins::PassiveOrigins::new(net, limit)?
        .by_function
        .into_iter()
        .map(|(f, masks)| {
            ensure!(
                masks.len() == 1,
                "ambiguous positive source union for function {f:x}"
            );
            Ok((f, masks[0]))
        })
        .collect()
}

pub(super) enum RoutingOrigins {
    Unique(OriginSets),
    Passive(super::bus_origins::PassiveOrigins),
}

impl RoutingOrigins {
    pub(super) fn new(net: &NorNetlist, limit: usize) -> eyre::Result<Self> {
        if net.nets.iter().any(|n| n.driver == NetDriver::Or) {
            Ok(Self::Passive(super::bus_origins::PassiveOrigins::new(
                net, limit,
            )?))
        } else {
            Ok(Self::Unique(OriginSets::new(net, limit)?))
        }
    }

    pub(super) fn functions(&self) -> BTreeSet<u64> {
        match self {
            Self::Unique(u) => u.labels.keys().copied().collect(),
            Self::Passive(p) => p.by_function.keys().copied().collect(),
        }
    }

    pub(super) fn encode(
        &self,
        enc: &Encoding,
        net: &NorNetlist,
        program: &mut rsdsl::Program,
        layers: usize,
        planes: bool,
        duplicates: bool,
    ) -> eyre::Result<()> {
        match self {
            Self::Unique(u) => u.encode(enc, net, program, layers, planes, duplicates),
            Self::Passive(p) => p.encode(enc, net, program, layers, planes, duplicates),
        }
    }
}

pub(super) struct OriginSets {
    /// Static truth table -> bit set of original logical sources.
    pub(super) labels: BTreeMap<u64, u64>,
    sources: Vec<u64>,
}

impl OriginSets {
    pub(super) fn new(netlist: &NorNetlist, limit: usize) -> eyre::Result<Self> {
        ensure!(
            netlist.state.is_empty() && netlist.nets.len() <= 64,
            "origin subsets require at most 64 combinational source nets"
        );
        let sources = netlist
            .net_values()
            .iter()
            .map(|v| {
                v.iter()
                    .enumerate()
                    .fold(0u64, |a, (i, &b)| a | (u64::from(b) << i))
            })
            .collect::<Vec<_>>();
        let mut all = BTreeMap::new();
        let mut used = BTreeSet::new();
        let mut insert = |mask: u64, allow: bool| -> eyre::Result<()> {
            let f = sources
                .iter()
                .enumerate()
                .filter(|(n, _)| mask & (1 << n) != 0)
                .fold(0u64, |a, (_, f)| a | f);
            ensure!(
                all.insert(f, mask).is_none_or(|old| old == mask),
                "ambiguous original source union for truth function {f:x}"
            );
            if allow {
                used.insert(f);
            }
            Ok(())
        };
        insert(0, true)?;
        for (n, net) in netlist.nets.iter().enumerate() {
            ensure!(
                net.driver != NetDriver::Or && net.gate_inputs.len() <= 8,
                "origin subsets require flattened gates of fan-in at most 8"
            );
            insert(1 << n, true)?;
            let count = 1usize << net.gate_inputs.len();
            for subset in 1..count {
                let mask = net
                    .gate_inputs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| subset & (1 << i) != 0)
                    .fold(0, |m, (_, &n)| m | 1u64 << n);
                insert(
                    mask,
                    subset.count_ones() as usize <= limit || subset + 1 == count,
                )?;
            }
        }
        all.retain(|f, _| used.contains(f));
        Ok(Self {
            labels: all,
            sources,
        })
    }

    pub(super) fn encode(
        &self,
        enc: &Encoding,
        netlist: &NorNetlist,
        program: &mut rsdsl::Program,
        layers: usize,
        planes: bool,
        allow_duplicates: bool,
    ) -> eyre::Result<()> {
        let masks = enc
            .classes
            .iter()
            .map(|k| {
                self.labels
                    .get(&k.function)
                    .copied()
                    .ok_or_else(|| eyre!("unmapped routing signal {}", k.name))
            })
            .collect::<eyre::Result<Vec<_>>>()?;
        let n = enc.geometry.len();
        let torch = enc
            .torch
            .iter()
            .map(|t| program.any_literal(t))
            .collect::<Vec<_>>();
        let mut allowed = vec![Vec::new(); n];
        for g in netlist.gates() {
            let k = enc
                .classes
                .iter()
                .position(|k| k.function == self.sources[g])
                .ok_or_else(|| eyre!("missing logical NOR function"))?;
            let sites = torch
                .iter()
                .enumerate()
                .map(|(c, &t)| {
                    allowed[c].push(enc.class_lits[c][k]);
                    program.all_literal(&[t, enc.class_lits[c][k]])
                })
                .collect::<Vec<_>>();
            if !allow_duplicates && sites.len() > 1 {
                let count = rsdsl::formula::totalizer(program, &sites, 1);
                program.add_clause(&[-count[1]], "같은 논리 원천의 토치는 한 개 이하");
            }
        }
        for (c, mut choices) in allowed.into_iter().enumerate() {
            choices.push(-torch[c]);
            program.add_clause(&choices, "토치는 원본 NOR의 신호를 생성");
        }
        let membership = enc
            .class_lits
            .iter()
            .map(|labels| {
                (0..self.sources.len())
                    .map(|j| {
                        let carrying = labels
                            .iter()
                            .zip(&masks)
                            .filter_map(|(&l, m)| (m & (1 << j) != 0).then_some(l))
                            .collect::<Vec<_>>();
                        program.any_literal(&carrying)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut pairs = BTreeMap::<(usize, usize), Vec<i32>>::new();
        for e in acyclic::power_edges(&enc.relations, n, true) {
            if e.source != e.sink {
                let arc = program.all_literal(&e.literals(enc).collect::<Vec<_>>());
                pairs.entry((e.source, e.sink)).or_default().push(arc);
            }
        }
        let edges = pairs
            .into_iter()
            .map(|((s, t), arcs)| (s, t, program.any_literal(&arcs)))
            .collect::<Vec<_>>();
        for &(s, t, arc) in &edges {
            for (&before, &after) in membership[s].iter().zip(&membership[t]) {
                program.add_clause(
                    &[-arc, -before, after],
                    "수동 경로에서는 원본 신호를 잃지 않음",
                );
            }
        }
        if planes {
            let mut drivers = enc.torch.iter().map(|v| v.to_vec()).collect::<Vec<_>>();
            for switch in &enc.switches {
                drivers[switch.cell].push(switch.lit);
            }
            let drivers = drivers
                .iter()
                .map(|v| program.any_literal(v))
                .collect::<Vec<_>>();
            Self::cut_planes(enc, program, &membership, &drivers, &edges);
        }
        let witnesses = masks
            .iter()
            .map(|&mask| {
                let mut rows = Vec::new();
                for (j, &origin) in self
                    .sources
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| mask & (1 << j) != 0)
                {
                    let rest = self
                        .sources
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| *k != j && mask & (1 << k) != 0)
                        .fold(0, |a, (_, f)| a | f);
                    let private = origin & !rest;
                    ensure!(private != 0, "source union lacks a distinguishing row");
                    let row = (0..enc.cases)
                        .filter(|k| private & (1 << k) != 0)
                        .min_by_key(|k| self.sources.iter().filter(|f| *f & (1 << k) != 0).count())
                        .unwrap();
                    rows.push(row);
                }
                Ok(rows)
            })
            .collect::<eyre::Result<Vec<_>>>()?;
        let arity = witnesses.iter().map(Vec::len).max().unwrap_or(0);
        for slot in 0..layers.min(arity) {
            let rows = witnesses
                .iter()
                .map(|r| r.get(slot).copied())
                .collect::<Vec<_>>();
            super::influence::ranked_signal_layer(enc, program, &rows);
        }
        tracing::info!(
            classes = masks.len(),
            max_fanin = arity,
            explicit_rank_layers = layers.min(arity),
            "original source subsets represented by native truth labels"
        );
        Ok(())
    }

    // A powered source that occurs on one side of a plane must originate
    // there or enter on a physical arc. Folding by slice shares the support
    // for nested half-spaces. A path is free to cross a plane several times.
    pub(super) fn cut_planes(
        enc: &Encoding,
        program: &mut rsdsl::Program,
        membership: &[Vec<i32>],
        drivers: &[i32],
        edges: &[(usize, usize, i32)],
    ) {
        let dim = enc.geometry.dim;
        for (axis, length) in [dim.0, dim.1, dim.2].into_iter().enumerate() {
            let coordinate = |c| {
                let p = enc.geometry.position(c);
                [p.0, p.1, p.2][axis]
            };
            for reverse in [false, true] {
                let slice = |c| {
                    if reverse {
                        length - 1 - coordinate(c)
                    } else {
                        coordinate(c)
                    }
                };
                let mut crossing = vec![BTreeMap::<usize, Vec<i32>>::new(); length];
                for &(s, t, arc) in edges {
                    for plane in slice(t)..slice(s) {
                        crossing[plane].entry(s).or_default().push(arc);
                    }
                }
                let crossing = crossing
                    .iter()
                    .map(|m| {
                        m.iter()
                            .map(|(&s, v)| (s, program.any_literal(v)))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let mut cells = vec![Vec::new(); length];
                for c in 0..membership.len() {
                    cells[slice(c)].push(c);
                }
                for j in 0..membership[0].len() {
                    let (mut seen, mut root) = (-1, -1);
                    for i in 0..length - 1 {
                        let mut marks = vec![seen];
                        let mut roots = vec![root];
                        for &c in &cells[i] {
                            marks.push(membership[c][j]);
                            roots.push(program.all_literal(&[drivers[c], membership[c][j]]));
                        }
                        seen = program.any_literal(&marks);
                        root = program.any_literal(&roots);
                        let mut reason = vec![-seen, root];
                        for &(s, arc) in &crossing[i] {
                            reason.push(program.all_literal(&[arc, membership[s][j]]));
                        }
                        program.add_clause(
                            &reason,
                            "경계 한쪽에 나타난 원본 신호는 그쪽에서 만들어지거나 경계를 통과",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn refuses_to_conflate_redundant_logical_operands() {
    let graph = NorNetlist::from_text("g=NOR(a,b); h=NOR(a); out=NOR(g,h,c)").unwrap();
    assert!(OriginSets::new(&graph, 3).is_err());
}

#[test]
fn region_masks_accept_only_unambiguous_positive_unions() {
    let graph = NorNetlist::from_text("h=NOR(a); g=NOR(a,b); out=OR(g,h)").unwrap();
    assert!(unique_positive_labels(&graph, 8).is_err());
    let graph = NorNetlist::from_text("out=OR(a,b)").unwrap();
    let mask = (1u64 << graph.input_net("a").unwrap()) | (1u64 << graph.input_net("b").unwrap());
    assert_eq!(
        unique_positive_labels(&graph, 8).unwrap().get(&0b1110),
        Some(&mask)
    );
}
