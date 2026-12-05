//! Named switches and inversion outputs are positive power origins. Passive
//! OR nets are unions of these origins. Equal Boolean functions can have
//! different sets of origins, so make that choice in SAT at each voxel.
use std::collections::{BTreeMap, BTreeSet};

use eyre::{ensure, eyre};
use rsdsl::formula::{unsigned_order_witness, ClauseSink};
use rsdsl::Program;

use super::encode::{Encoding, TORCH_ATTACH};
use super::{acyclic, NetDriver, NorNetlist};

pub(super) struct PassiveOrigins {
    pub(super) by_function: BTreeMap<u64, Vec<u64>>,
    outputs: Vec<u64>,
    mounts: Vec<u64>,
}

impl PassiveOrigins {
    pub(super) fn new(net: &NorNetlist, limit: usize) -> eyre::Result<Self> {
        ensure!(
            net.state.is_empty() && net.nets.len() <= 64 && net.case_bits() <= 6,
            "explicit source unions require <=64 combinational nets and <=64 rows"
        );
        let mut outputs = vec![0u64; net.nets.len()];
        let mut mounts = vec![0u64; net.nets.len()];
        let mut legal = BTreeSet::from([0]);
        for i in net.topological_order() {
            let n = &net.nets[i];
            let complete = n.gate_inputs.iter().fold(0u64, |u, &j| u | outputs[j]);
            let singleton = 1u64 << i;
            outputs[i] = if n.driver == NetDriver::Or {
                complete
            } else {
                singleton
            };
            mounts[i] = complete;
            legal.insert(outputs[i]);
            legal.insert(complete);
            ensure!(
                complete.count_ones() <= 10,
                "at most ten original positive inputs per union"
            );
            let mut subset = complete;
            while subset != 0 {
                if subset.count_ones() as usize <= limit {
                    legal.insert(subset);
                }
                subset = (subset - 1) & complete;
            }
        }
        let waveforms = net
            .net_values()
            .iter()
            .map(|rows| {
                rows.iter()
                    .enumerate()
                    .fold(0, |f, (i, &on)| f | (u64::from(on) << i))
            })
            .collect::<Vec<_>>();
        let mut checked_sources = BTreeSet::new();
        ensure!(
            net.nets
                .iter()
                .enumerate()
                .filter(|(_, n)| n.driver != NetDriver::Or)
                .all(|(n, _)| checked_sources.insert(waveforms[n])),
            "two active sources share a waveform; each requires its own mandatory final selector"
        );
        let mut by_function = BTreeMap::<_, Vec<_>>::new();
        for mask in legal {
            let f = waveforms
                .iter()
                .enumerate()
                .filter(|(n, _)| mask & (1 << n) != 0)
                .fold(0, |f, (_, value)| f | value);
            by_function.entry(f).or_default().push(mask);
        }
        Ok(Self {
            by_function,
            outputs,
            mounts,
        })
    }

    pub(super) fn encode(
        &self,
        enc: &Encoding,
        net: &NorNetlist,
        program: &mut Program,
        rank_layers: usize,
        planes: bool,
        duplicates: bool,
    ) -> eyre::Result<()> {
        ensure!(
            !enc.raw_truth_bits,
            "explicit passive origin routing requires a finite class vocabulary"
        );
        let mut at = Vec::with_capacity(enc.geometry.len());
        let mut membership = Vec::with_capacity(enc.geometry.len());
        for classes in &enc.class_lits {
            let mut choices = BTreeMap::new();
            for (&class, signal) in classes.iter().zip(&enc.classes) {
                let masks = self
                    .by_function
                    .get(&signal.function)
                    .ok_or_else(|| eyre!("unknown origin function"))?;
                if masks.len() == 1 {
                    choices.insert(masks[0], class);
                } else {
                    let mut choose = vec![-class];
                    let mut earlier = -1;
                    for &mask in masks {
                        let v = if class == -1 { -1 } else { program.fresh() };
                        program.add_clause(&[-v, class], "원천 조합이 해당 파형을 냄");
                        program.add_clause(&[-earlier, -v], "배선 한 칸의 실제 원천 집합은 한 개");
                        earlier = program.any_literal(&[earlier, v]);
                        choices.insert(mask, v);
                        choose.push(v);
                    }
                    program.add_clause(&choose, "같은 파형의 여러 원천 조합 중 하나를 선택");
                }
            }
            membership.push(
                (0..net.nets.len())
                    .map(|j| {
                        let carrying = choices
                            .iter()
                            .filter_map(|(&m, &v)| (m & (1 << j) != 0).then_some(v))
                            .collect::<Vec<_>>();
                        program.any_literal(&carrying)
                    })
                    .collect::<Vec<_>>(),
            );
            at.push(choices);
        }
        let get = |c: usize, m: u64| at[c].get(&m).copied().unwrap_or(-1);
        for sw in &enc.switches {
            program.add_clause(
                &[-sw.lit, get(sw.cell, self.outputs[sw.net])],
                "입력 스위치에서 자신의 원천이 시작",
            );
        }
        let public = net
            .outputs
            .iter()
            .map(|(name, n)| (name.as_str(), self.outputs[*n]))
            .collect::<BTreeMap<_, _>>();
        for site in &enc.output_sites {
            if let Some(&wanted) = public.get(site.name.as_str()) {
                program.add_clause(
                    &[-site.lit, get(site.cell, wanted)],
                    "출력 탭에 지정된 원천 조합이 도달",
                );
            }
        }
        let gates = net.gates().collect::<Vec<_>>();
        let mut sites = vec![Vec::new(); gates.len()];
        let torch = enc
            .torch
            .iter()
            .map(|v| program.any_literal(v))
            .collect::<Vec<_>>();
        for (c, ts) in enc.torch.iter().enumerate() {
            let mut options = vec![-torch[c]];
            for (k, &n) in gates.iter().enumerate() {
                let gate = get(c, self.outputs[n]);
                options.push(gate);
                sites[k].push(program.all_literal(&[torch[c], gate]));
                for (&device, dir) in ts.iter().zip(TORCH_ATTACH) {
                    if let Some(b) = enc.geometry.step(c, dir) {
                        program.add_clause(
                            &[-device, -gate, get(b, self.mounts[n])],
                            "토치 받침에서 모든 지정된 입력이 합쳐짐",
                        );
                    }
                }
            }
            program.add_clause(&options, "토치는 선언된 원천 한 개를 생성");
        }
        for group in sites {
            // Final source obligations remain in the mandatory CNF suffix.
            if !duplicates && group.len() > 1 {
                let count = rsdsl::formula::totalizer(program, &group, 1);
                program.add_clause(&[-count[1]], "논리 원천의 물리 토치가 유일");
            }
        }
        let mut arcs = BTreeMap::<(usize, usize), Vec<i32>>::new();
        for edge in acyclic::power_edges(&enc.relations, enc.geometry.len(), true) {
            if edge.source != edge.sink {
                let enabled = program.all_literal(&edge.literals(enc).collect::<Vec<_>>());
                if enabled != -1 {
                    arcs.entry((edge.source, edge.sink))
                        .or_default()
                        .push(enabled);
                }
            }
        }
        let edges = arcs
            .into_iter()
            .map(|((a, b), hits)| (a, b, program.any_literal(&hits)))
            .collect::<Vec<_>>();
        let mut devices = enc.torch.iter().map(|v| v.to_vec()).collect::<Vec<_>>();
        for sw in &enc.switches {
            devices[sw.cell].push(sw.lit);
        }
        let devices = devices
            .iter()
            .map(|v| program.any_literal(v))
            .collect::<Vec<_>>();
        let origins = net
            .nets
            .iter()
            .enumerate()
            .filter_map(|(j, n)| (n.driver != NetDriver::Or).then_some(j))
            .collect::<Vec<_>>();
        for &(a, b, link) in &edges {
            for &j in &origins {
                program.add_clause(
                    &[-link, -membership[a][j], membership[b][j]],
                    "유효한 전원 경로는 원천을 보존",
                );
            }
        }
        if planes {
            super::origin_sets::OriginSets::cut_planes(enc, program, &membership, &devices, &edges);
        }
        // Optional rooted certificates for distinct original power sources.
        let cells = enc.geometry.len();
        let bits = usize::BITS - (cells - 1).leading_zeros();
        for &j in origins.iter().take(rank_layers) {
            let ranks = (0..cells)
                .map(|_| (0..bits).map(|_| program.fresh()).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let mut predecessors = devices.iter().map(|&d| vec![d]).collect::<Vec<_>>();
            for &(a, b, link) in &edges {
                let order = unsigned_order_witness(program, &ranks[a], &ranks[b], -1);
                predecessors[b].push(program.all_literal(&[membership[a][j], link, order]));
            }
            for (b, mut choices) in predecessors.into_iter().enumerate() {
                choices.push(-membership[b][j]);
                program.add_clause(&choices, "배선의 지정된 원천에서 전원이 실제로 도달");
            }
        }
        tracing::info!(
            functions = self.by_function.len(),
            sets = self.by_function.values().map(Vec::len).sum::<usize>(),
            origins = origins.len(),
            rank_layers,
            "encoded distinct origin identities at passive ORs"
        );
        Ok(())
    }
}

#[test]
fn keeps_multiple_valid_source_sets_for_one_waveform() {
    let graph = NorNetlist::from_text("h=NOR(a); g=NOR(a,b); out=OR(g,h)").unwrap();
    let choices = PassiveOrigins::new(&graph, 8).unwrap();
    let h = graph.nets.iter().position(|n| n.name == "h").unwrap();
    let g = graph.nets.iter().position(|n| n.name == "g").unwrap();
    assert!(choices
        .by_function
        .values()
        .any(|m| m.contains(&(1u64 << h)) && m.contains(&((1u64 << h) | (1u64 << g)))));
    assert_eq!(
        choices.outputs[graph.outputs[0].1],
        (1u64 << h) | (1u64 << g)
    );
}

#[test]
fn passive_output_can_be_synthesized_and_checks_each_input() -> eyre::Result<()> {
    use std::time::Duration;

    use super::{DimSize, ExactLocalPlacer, ExactOutcome, ExactPlacerConfig, Position};

    let graph = NorNetlist::from_text("out(y,z); y=OR(a,b); z=OR(a)")?;
    let placer = ExactLocalPlacer::from_netlist(graph);
    let mut config = ExactPlacerConfig::new(DimSize(4, 3, 3));
    config.optimize = false;
    config.workers = 1;
    config.time_limit = Some(Duration::from_secs(20));
    config.tuning.origin_subset_limit = 4;
    config.tuning.origin_rank_layers = 2;
    config.tuning.origin_plane_cuts = true;
    assert!(matches!(placer.place(&config)?.0, ExactOutcome::Placed(_)));
    // The region proof consumes the same masks while omitting the
    // per-row electrical coverage from this scoped SAT model.
    let mut scoped = config.clone();
    scoped.tuning.graph_region_radius = 8;
    scoped.tuning.graph_source_tiles = 1;
    scoped.tuning.prefer_logical_order = Some(Duration::from_secs(2));
    scoped.rank_levels = 0;
    scoped.stage_levels = 0;
    for flag in ["graph_scope", "graph_mask_power", "lazy_dust_merge"] {
        scoped.model_params.insert(flag.into(), true.into());
    }
    assert!(matches!(placer.place(&scoped)?.0, ExactOutcome::Placed(_)));
    let shared = [Position(1, 1, 1)];
    let conflict = config
        .with_output_sites("y", shared)
        .with_output_sites("z", shared);
    assert!(matches!(
        placer.place(&conflict)?.0,
        ExactOutcome::Infeasible
    ));
    Ok(())
}
