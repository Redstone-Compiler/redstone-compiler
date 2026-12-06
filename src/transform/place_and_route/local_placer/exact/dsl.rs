//! Builds the exact placer's CNF by grounding `exact_placer.rsdsl`.
//!
//! Rust supplies geometry, the finite signal vocabulary and interfaces. It
//! also appends global source and path obligations to the grounded program.
//! Workers, DIMACS export and verification share one canonical full CNF.

use std::collections::HashSet;
use std::sync::OnceLock;

use eyre::{bail, ensure, eyre};
use rsdsl::formula::ClauseSink;
use rsdsl::{GroundOptions, IValue, Instance, Model};

use super::cnf::Cnf;
use super::encode::{
    default_input_sites, vocabulary, CellKind, Encoding, Geometry, ObjectiveBound, OutputSite,
    Relation, SignalClass, SinkKind, SourceKind, SwitchSite, CARDINALS, TORCH_ATTACH,
};
use super::netlist::{NetId, NorNetlist};
use super::{CarryTiling, ExactPlacerConfig};
use crate::world::block::Direction;
use crate::world::position::{DimSize, Position};

const SOURCE: &str = include_str!("exact_placer.rsdsl");

/// Labels in `exact_placer.rsdsl` whose `@guarded` selectors back
/// `relax_soundness`.
const SOUNDNESS_RULE: &str =
    "건전성: 원천이 켜지면 받는 쪽도 켜짐 (가루·리피터는 원천과 똑같은 신호)";
const COVERAGE_RULE: &str = "켜진 것은 켜진 원천이 있어야 함";

/// Signal functions are `u64` truth tables over input cases (2^6 = 64).
const MAX_INPUTS: usize = 6;
/// The torch lower-bound search tracks sets of classes as `u64` masks.
const MAX_BOUND_CLASSES: usize = 64;

#[cfg(test)]
mod vocabulary_tests {
    use super::*;
    use crate::graph::logic::LogicGraph;
    #[test]
    fn compact_codes_preserve_equality_and_complements() {
        for (mask, functions) in [
            (15, vec![0, 15, 3, 12, 2, 1, 0, 9]),
            (u64::MAX, vec![0, 1, u64::MAX, !1, 1 << 63, !(1 << 63), 31]),
        ] {
            let (bits, labels) = signal_labels(&functions, mask);
            let all = (1usize << bits) - 1;
            assert_eq!(labels[0], 0);
            for (i, &a) in functions.iter().enumerate() {
                for (j, &b) in functions.iter().enumerate() {
                    assert_eq!(a == b, labels[i] == labels[j]);
                    assert_eq!(a ^ mask == b, labels[i] ^ all == labels[j]);
                }
            }
        }
    }

    /// The code hypotheses of `formal/RedstoneFormal/Encoding.lean` (`CodeFaithful`,
    /// `CodeComplement`, `CodeZero`, `CodeFull`; `Empty` has code 0), for every
    /// vocabulary over two inputs and for sampled vocabularies over three.
    #[test]
    fn compact_codes_satisfy_the_lean_code_hypotheses() {
        let check = |functions: &[u64], mask: u64| {
            let (bits, labels) = signal_labels(functions, mask);
            let all = (1usize << bits) - 1;
            for (i, &a) in functions.iter().enumerate() {
                assert!(labels[i] <= all);
                assert_eq!(labels[i] == 0, a == 0, "zero code {functions:?}");
                assert_eq!(labels[i] == all, a == mask, "full code {functions:?}");
                for (j, &b) in functions.iter().enumerate() {
                    assert_eq!(a == b, labels[i] == labels[j], "faithful {functions:?}");
                    assert_eq!(a ^ mask == b, labels[i] ^ all == labels[j], "complement {functions:?}");
                }
            }
        };
        for subset in 0u32..1 << 16 {
            let functions = (0..16u64).filter(|f| subset & (1 << f) != 0).collect::<Vec<_>>();
            check(&functions, 15);
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..2000 {
            let mut functions = Vec::new();
            for f in 0..256u64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state % 8 == 0 {
                    functions.push(f);
                }
            }
            check(&functions, 255);
        }
    }

    #[test]
    fn every_or_decomposition_hits_each_sparse_cover() {
        let functions = [0, 1, 2, 3, 4, 5, 6, 7, 1 << 63];
        for &sink in &functions {
            let covers = sparse_covers(&functions, sink);
            for chosen in 0..1usize << functions.len() {
                let combined = functions
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| chosen & (1 << i) != 0)
                    .fold(0, |a, (_, b)| a | b);
                if combined == sink {
                    assert!(covers
                        .iter()
                        .all(|set| set.iter().any(|i| chosen & (1 << i) != 0)));
                }
            }
        }
    }

    #[test]
    fn restricted_vocabulary_remaps_complements_and_preserves_sources() {
        for expression in ["~(a|b|c)", "~(a|b|c|d|e|f)"] {
            let graph = LogicGraph::from_assignments([("out".into(), expression.into())])
                .unwrap()
                .prepare_place()
                .unwrap();
            let netlist = NorNetlist::from_logic_graph(&graph).unwrap();
            let target = net_function(&netlist.net_values(), netlist.outputs[0].1);
            let full = u64::MAX >> (64 - (1usize << netlist.case_bits()));
            let mut config = ExactPlacerConfig::new(DimSize(3, 4, 3));
            config.signal_functions = Some([target, !target & full].into_iter().collect());
            let prepared = Prepared::new(&netlist, &config).unwrap();
            assert_eq!(prepared.classes[0].function, 0);
            assert!(prepared.classes.len() < vocabulary(&netlist).len());
            assert_eq!(prepared.present_classes.len(), netlist.input_names().len());
            let index = prepared
                .classes
                .iter()
                .position(|c| c.function == target)
                .unwrap();
            let complement = prepared.classes[index].complement.unwrap();
            assert_eq!(prepared.classes[complement].function, !target & full);
            assert_eq!(prepared.classes[complement].complement, Some(index));
            let values = netlist.net_values();
            let auxiliary = net_function(&values, netlist.input_net("a").unwrap())
                | net_function(&values, netlist.input_net("b").unwrap());
            assert!(!vocabulary(&netlist).iter().any(|c| c.function == auxiliary));
            config.extra_signal_functions.insert(auxiliary);
            config
                .signal_functions
                .as_mut()
                .unwrap()
                .extend([auxiliary, !auxiliary & full]);
            let extended = Prepared::new(&netlist, &config).unwrap();
            let index = extended
                .classes
                .iter()
                .position(|c| c.function == auxiliary)
                .unwrap();
            assert_eq!(
                extended.classes[extended.classes[index].complement.unwrap()].function,
                !auxiliary & full
            );
            config.signal_functions = Some(Default::default());
            assert!(Prepared::new(&netlist, &config).is_err());
        }
    }
}

pub(super) fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        Model::parse("exact_placer.rsdsl", SOURCE).unwrap_or_else(|error| panic!("{error}"))
    })
}

fn attach_name(attach: Direction) -> &'static str {
    match attach {
        Direction::Bottom => "Floor",
        Direction::East => "East",
        Direction::West => "West",
        Direction::North => "North",
        Direction::South => "South",
        other => unreachable!("no attachment toward {other:?}"),
    }
}

fn direction_name(direction: Direction) -> &'static str {
    match direction {
        Direction::East => "East",
        Direction::West => "West",
        Direction::North => "North",
        Direction::South => "South",
        Direction::Top => "Up",
        Direction::Bottom => "Down",
        Direction::None => unreachable!("no direction"),
    }
}

fn cell_value(geometry: &Geometry, cell: usize) -> IValue {
    let Position(x, y, z) = geometry.position(cell);
    IValue::cell(x, y, z)
}

/// Distinct symbol names in order, keeping the originals where possible.
fn unique_names<'a>(names: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut seen = HashSet::new();
    names
        .enumerate()
        .map(|(index, name)| {
            let mut candidate = name.to_owned();
            if !seen.insert(candidate.clone()) {
                candidate = format!("{name}#{index}");
                seen.insert(candidate.clone());
            }
            candidate
        })
        .collect()
}

fn net_function(values: &[Vec<bool>], net: NetId) -> u64 {
    values[net]
        .iter()
        .enumerate()
        .fold(0u64, |mask, (case, &on)| mask | (u64::from(on) << case))
}

/// Assign the smaller truth table of each complement pair a distinct code
/// with its high bit clear. Reserve the zero code for the all-off function.
fn signal_labels(functions: &[u64], full: u64) -> (usize, Vec<usize>) {
    let mut representatives = vec![0];
    representatives.extend(functions.iter().map(|&f| f.min(f ^ full)));
    representatives.sort_unstable();
    representatives.dedup();
    let bits = 1 + representatives.len().next_power_of_two().trailing_zeros() as usize;
    let mask = (1usize << bits) - 1;
    let labels = functions
        .iter()
        .map(|&f| {
            let representative = f.min(f ^ full);
            let index = representatives.binary_search(&representative).unwrap();
            if representative == f {
                index
            } else {
                index ^ mask
            }
        })
        .collect();
    (bits, labels)
}

/// Inclusion-minimal small provider sets for one OR sink. If input case i
/// powers the sink, at least one contributing neighbor is on at i. Soundness
/// implies that its entire truth table is contained in the sink's function.
fn sparse_covers(functions: &[u64], sink: u64) -> Vec<Vec<usize>> {
    let mut sets = Vec::new();
    for bit in 0..64 {
        let case = 1u64 << bit;
        if sink & case == 0 {
            continue;
        }
        let providers = functions
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f & !sink == 0 && f & case != 0).then_some(i))
            .collect::<Vec<_>>();
        if providers.len() <= 3 {
            sets.push(providers);
        }
    }
    sets.sort_by_key(|v| v.len());
    let mut minimal: Vec<Vec<usize>> = Vec::new();
    for set in sets {
        if !minimal
            .iter()
            .any(|old| old.iter().all(|p| set.contains(p)))
        {
            minimal.push(set);
        }
    }
    minimal
}

/// A signal that must be observable somewhere.
struct Observation {
    name: String,
    /// Its symbol in the model's `Output` domain.
    symbol: String,
    function: u64,
    class: usize,
    /// Candidate observation cells.
    cells: Vec<usize>,
    /// Observed on a block: the carry out of a tile (`CarryTiling`), or a
    /// net in `ExactPlacerConfig::solid_observations`.
    solid: bool,
}

/// The compile-time world of one placement problem, computed and validated
/// in Rust before it becomes an rsdsl instance.
struct Prepared {
    graph_scope: Option<super::graph_regions::GraphRegions>,
    geometry: Geometry,
    classes: Vec<SignalClass>,
    class_names: Vec<String>,
    /// Cases: `1 << NorNetlist::case_bits`, the inputs and stored state.
    cases: usize,
    electrical_rows: u64,
    /// Each state net's next-value and stored-value classes (`cut`).
    cuts: Vec<(usize, usize)>,
    /// Switch candidates of the present inputs as `(cell, attach, net)`.
    sites: Vec<(usize, Direction, NetId)>,
    /// The carry input's net (`CarryTiling`).
    carry_net: Option<NetId>,
    /// Input names; bit `i` of a case is input `i`.
    input_names: Vec<String>,
    present_classes: Vec<usize>,
    observations: Vec<Observation>,
}

fn raw_truth_bits(config: &ExactPlacerConfig) -> bool {
    config.model_params.get("raw_truth_bits") == Some(&IValue::Bool(true))
}

impl Prepared {
    fn new(netlist: &NorNetlist, config: &ExactPlacerConfig) -> eyre::Result<Self> {
        if config.model_params.get("bus_label_equality") == Some(&IValue::Bool(true)) {
            ensure!(
                netlist.state.is_empty() && config.carry.is_none()
                    && (!config.tuning.stage_input_cases || config.tuning.project_port_rows),
                "direct dust label equality needs ordinary combinational truth rows"
            );
        }
        let geometry = Geometry { dim: config.dim };
        ensure!(geometry.len() > 0, "empty placement box");
        if let Some(carry) = &config.carry {
            ensure!(
                config.dim.0 >= CarryTiling::GHOST + 2,
                "a carry tile needs two ghost slices and at least two tile slices along X"
            );
            ensure!(
                netlist.input_net(&carry.input).is_some(),
                "carry input `{}` is not a netlist input",
                carry.input
            );
            ensure!(
                netlist
                    .outputs
                    .iter()
                    .any(|(name, _)| *name == carry.output),
                "carry output `{}` is not a netlist output",
                carry.output
            );
        }
        let input_count = netlist.input_names().len();
        ensure!(
            input_count <= MAX_INPUTS,
            "exact placer supports at most {MAX_INPUTS} inputs"
        );
        ensure!(
            netlist.case_bits() <= MAX_INPUTS,
            "exact placer supports at most {MAX_INPUTS} input and state bits"
        );
        ensure!(
            netlist.state.is_empty() || config.carry.is_none(),
            "a carry tile cannot hold state"
        );
        let mut classes = vocabulary(netlist);

        // A plain direct solve only queries input, output and all-off signals.
        // Other physical truth vectors remain free without a per-site equality
        // indicator. Schedules and custom topologies may also query RTL gates.
        if raw_truth_bits(config)
            && config.model_file.is_none()
            && config.observations.is_none()
            && config.required_torch_functions.is_empty()
            && config.tuning.logical_stage_budget.is_none()
            && config.tuning.prefer_logical_order.is_none()
            && config.tuning.bus_power_partitions == 0
            && config.tuning.bus_strength_rows == 0
            && config.given_signals.is_empty()
        {
            let values = netlist.net_values();
            let observed = netlist.outputs.iter().map(|(_, net)| net_function(&values,*net)).collect::<std::collections::BTreeSet<_>>();
            classes.retain(|c| c.function == 0 || c.input.is_some() || observed.contains(&c.function));
        }
        let full = u64::MAX >> (64 - (1usize << netlist.case_bits()));
        {
            let values = netlist.net_values();
            let needs_all_on = netlist.outputs.iter().any(|(_, n)| net_function(&values, *n) == full)
                || (raw_truth_bits(config) && (config.required_torch_functions.contains(&full)
                    || config.extra_signal_functions.contains(&full)));
            if needs_all_on {
                classes.push(SignalClass { name: "always_powered".into(), function: full,
                    complement: Some(0), input: None, stored: None });
            }
        }
        let origins = if config.tuning.origin_subset_limit > 0 {
            Some(super::origin_sets::RoutingOrigins::new(
                netlist,
                config.tuning.origin_subset_limit,
            )?.functions())
        } else {
            None
        };
        for &function in config
            .extra_signal_functions
            .iter()
            .chain(origins.iter().flat_map(|o| o.iter()))
        {
            ensure!(
                function & !full == 0,
                "extra signal exceeds the input truth table"
            );
            for function in [function, !function & full] {
                if function != 0
                    && function != full
                    && !classes.iter().any(|c| c.function == function)
                {
                    classes.push(SignalClass {
                        name: format!("aux_{function:x}"),
                        function,
                        complement: None,
                        input: None,
                        stored: None,
                    });
                }
            }
        }
        if let Some(o) = &origins {
            classes.retain(|k| o.contains(&k.function));
        }
        if let Some(functions) = &config.signal_functions {
            classes.retain(|class| {
                class.function == 0 || class.input.is_some() || functions.contains(&class.function)
            });
        }
        for index in 0..classes.len() {
            let complement = !classes[index].function & full;
            classes[index].complement = classes.iter().position(|c| c.function == complement);
        }
        let class_names = unique_names(classes.iter().map(|class| class.name.as_str()));
        let values = netlist.net_values();
        let cuts = netlist
            .state
            .iter()
            .map(|&net| {
                let function = net_function(&values, net);
                let next = classes.iter().position(|class| class.function == function);
                let stored = classes.iter().position(|class| class.stored == Some(net));
                match (next, stored) {
                    (Some(next), Some(stored)) if next != stored => Ok((next, stored)),
                    _ => bail!(
                        "state net `{}` needs a next value that differs from its stored one",
                        netlist.nets[net].name
                    ),
                }
            })
            .collect::<eyre::Result<Vec<_>>>()?;
        if config.model_params.get("graph_mask_power") == Some(&IValue::Bool(true)) {
            ensure!(config.model_params.get("graph_scope") == Some(&IValue::Bool(true))
                && config.tuning.graph_source_tiles > 0 && config.tuning.prefer_logical_order.is_some()
                && config.rank_levels == 0 && config.stage_levels == 0
                && config.model_params.get("case_rank_levels").is_none_or(|n| n == &IValue::Int(0))
                && config.model_params.get("lazy_dust_merge") == Some(&IValue::Bool(true))
                && !config.relax_soundness && config.given_signals.is_empty(),
                "source-mask power requires a scoped source proof and zero native order levels");
            super::origin_sets::unique_positive_labels(netlist, 8)?;
        }
        let graph_scope = if config.model_params.get("graph_scope") == Some(&IValue::Bool(true)) {
            ensure!(!raw_truth_bits(config) && netlist.state.is_empty() && config.carry.is_none()
                && config.tuning.graph_region_radius > 0 && !config.optimize,
                "graph subproblem requires a combinational class-based first-solution search");
            let functions = classes.iter().map(|c| c.function).collect::<Vec<_>>();
            let mut regions = super::graph_regions::GraphRegions::new(netlist, config.dim, config.tuning.graph_region_radius, config.seed, &functions);
            if config.tuning.graph_routing_guides {
                regions.add_guides(netlist, config.dim, config.tuning.graph_region_radius, config.seed);
            }
            if config.tuning.duplicate_origin_torches { regions.distribute_input_inverters(netlist); }
            Some(regions)
        } else { None };
        let mut prepared = Self {
            graph_scope,
            geometry,
            classes,
            class_names,
            cases: 1 << netlist.case_bits(),
            electrical_rows: u64::MAX,
            cuts,
            sites: Vec::new(),
            carry_net: config
                .carry
                .as_ref()
                .and_then(|carry| netlist.input_net(&carry.input)),
            input_names: netlist.input_names(),
            present_classes: Vec::new(),
            observations: Vec::new(),
        };
        prepared.collect_sites(netlist, config)?;
        prepared.collect_observations(netlist, config)?;
        if !config.output_care.is_empty() {
            ensure!(netlist.state.is_empty() && raw_truth_bits(config)
                && !config.tuning.project_port_rows, "masked observations need combinational raw bits without projected row stages");
            for (name, &mask) in &config.output_care {
                ensure!(prepared.observations.iter().any(|o| &o.name == name)
                    && mask != 0 && mask & !full == 0, "invalid observation mask for {name}");
            }
            if config.project_cared_electrical_rows {
                let rows = prepared.observations.iter().fold(0, |union, o|
                    union | config.output_care.get(&o.name).copied().unwrap_or(full));
                let preserves_internal_waveforms = !config.required_torch_functions.is_empty()
                    || !config.given_signals.is_empty()
                    || (config.tuning.retain_removable_signals && !config.removable_cells.is_empty());
                if rows != full && !preserves_internal_waveforms
                    && config.tuning.logical_stage_budget.is_none() {
                    let supported = match &config.model_file {
                        Some(path) => {
                            let source = std::fs::read_to_string(path)?;
                            Model::parse(&path.display().to_string(), &source)
                                .map_err(|e| eyre!("{e}"))?.accepts_fact("omitted_electrical")
                        }
                        None => true,
                    };
                    if supported {
                        prepared.electrical_rows = rows;
                    }
                }
            }
        }
        Ok(prepared)
    }

    fn class_of_net(&self, net: NetId) -> usize {
        self.classes
            .iter()
            .position(|class| class.input == Some(net))
            .expect("every input has a class")
    }

    /// Switch sites per present input, as the hand-written encoder chooses them.
    fn collect_sites(
        &mut self,
        netlist: &NorNetlist,
        config: &ExactPlacerConfig,
    ) -> eyre::Result<()> {
        let geometry = self.geometry;
        for name in netlist.input_names() {
            if config.absent_inputs.contains(&name) {
                continue;
            }
            let net = netlist.input_net(&name).unwrap();
            self.present_classes.push(self.class_of_net(net));
            let carry = config.carry.as_ref();
            let is_carry = carry.is_some_and(|carry| carry.input == name);
            let candidates = match config.input_sites.get(&name) {
                Some(sites) => sites.clone(),
                // The carry switch may sit in any column of the ghost slice.
                None if is_carry => (0..config.dim.2)
                    .flat_map(|z| (0..config.dim.1).map(move |y| Position(0, y, z)))
                    .map(|position| (position, Direction::East))
                    .collect(),
                None => default_input_sites(config.dim)
                    .into_iter()
                    .filter(|(position, _)| carry.is_none() || position.0 >= CarryTiling::GHOST)
                    .collect(),
            };
            let candidates: Vec<(Position, Direction)> = match &config.tuning.split_input_sites {
                Some((split, sites)) if *split == name => {
                    candidates.into_iter().filter(|site| sites.contains(site)).collect()
                }
                _ => candidates,
            };
            if let Some(carry) = carry {
                for (position, attach) in &candidates {
                    if is_carry {
                        ensure!(
                            position.0 == 0 && *attach == Direction::East,
                            "carry input `{}` must sit at x = 0, attached East",
                            carry.input
                        );
                    } else {
                        ensure!(
                            position.0 >= CarryTiling::GHOST,
                            "input `{name}` site {position:?} is in a ghost slice"
                        );
                    }
                }
            }
            ensure!(
                !candidates.is_empty(),
                "input `{name}` has no candidate site"
            );
            let mut legal = false;
            for (position, attach) in candidates {
                ensure!(
                    config.dim.bound_on(position),
                    "input `{name}` site {position:?} is outside the box"
                );
                let cell = geometry.index(position);
                if geometry.step(cell, attach).is_none() {
                    continue;
                }
                // Keep at least one legal switch site in the declared geometry.
                // A scoped domain may remove all sites, in which case the
                // required-switch constraint refutes only the subproblem.
                legal = true;
                if self.graph_scope.as_ref().is_some_and(|regions|
                    !regions.allows_switch([position.0, position.1], net, config.dim, config.tuning.graph_region_radius)
                ) { continue; }
                if !self.sites.contains(&(cell, attach, net)) {
                    self.sites.push((cell, attach, net));
                }
            }
            if !legal {
                bail!("input `{name}` has no legal switch site");
            }
        }
        Ok(())
    }

    /// Observed signals (the outputs, or `config.observations`) and where
    /// each may be observed.
    fn collect_observations(
        &mut self,
        netlist: &NorNetlist,
        config: &ExactPlacerConfig,
    ) -> eyre::Result<()> {
        let values = netlist.net_values();
        let requested = match &config.observations {
            Some(observations) => observations
                .iter()
                .map(|(net, sites)| (netlist.nets[*net].name.clone(), *net, Some(sites.clone())))
                .collect::<Vec<_>>(),
            None => netlist
                .outputs
                .iter()
                .map(|(name, net)| (name.clone(), *net, config.output_sites.get(name).cloned()))
                .collect(),
        };
        let symbols = unique_names(requested.iter().map(|(name, ..)| name.as_str()));
        let last = config.dim.0 - 1;
        for ((name, net, positions), symbol) in requested.into_iter().zip(symbols) {
            // The carry out sits on the tile's last X slice.
            let carry_out = config
                .carry
                .as_ref()
                .is_some_and(|carry| carry.output == name);
            let solid = carry_out || config.solid_observations.contains(&name);
            let positions = match positions {
                Some(positions) if carry_out => Some(
                    positions
                        .into_iter()
                        .filter(|position| position.0 == last)
                        .collect(),
                ),
                None if carry_out => Some(
                    (0..config.dim.2)
                        .flat_map(|z| (0..config.dim.1).map(move |y| Position(last, y, z)))
                        .collect(),
                ),
                positions => positions,
            };
            let function = net_function(&values, net);
            let Some(class) = self
                .classes
                .iter()
                .position(|class| class.function == function)
            else {
                bail!("output `{name}` has no signal class (constant or excluded by signal_functions)");
            };
            let cells = match positions {
                Some(positions) => positions
                    .iter()
                    .map(|position| {
                        ensure!(
                            config.dim.bound_on(*position),
                            "output `{name}` site {position:?} is outside the box"
                        );
                        Ok(self.geometry.index(*position))
                    })
                    .collect::<eyre::Result<Vec<_>>>()?,
                None => (0..self.geometry.len()).collect(),
            };
            self.observations.push(Observation {
                name,
                symbol,
                function,
                class,
                cells,
                solid,
            });
        }
        Ok(())
    }

    /// Every model param the placer sets. `config.model_params` are applied
    /// after these, so they override both these and the model's defaults.
    fn params(&self, config: &ExactPlacerConfig) -> Vec<(&'static str, IValue)> {
        // The implied torch bound speeds up optimality proofs (AND 2x4x3:
        // about 20% faster) but slowed finding a first layout in
        // measurements, so it is only set when optimizing.
        // The bound's search starts from the inputs only; a cut state also
        // starts from its stored value, so it is left out there.
        let min_torches = if config.optimize && self.cuts.is_empty() && !raw_truth_bits(config) {
            let targets = self
                .observations
                .iter()
                .map(|o| o.class)
                .collect::<Vec<_>>();
            min_torches(
                &self.classes,
                &self.present_classes,
                &targets,
                config.tuning.torch_bound_max_states,
            )
        } else {
            0
        };
        vec![
            ("rank_levels", config.rank_levels.into()),
            ("stage_levels", config.stage_levels.into()),
            (
                "max_blocks",
                config.max_blocks.map_or(IValue::None, IValue::from),
            ),
            ("allow_unpowered_wires", config.allow_unpowered_wires.into()),
            ("min_torches", min_torches.into()),
            ("timing", config.timing.into()),
            (
                "mirror_torches",
                config.box_symmetry.is_some_and(|s| s.torches).into(),
            ),
        ]
    }

    /// The rsdsl instance: grid, domains, facts, and params.
    fn instance(&self, config: &ExactPlacerConfig) -> eyre::Result<Instance> {
        let geometry = &self.geometry;
        let names = &self.class_names;
        let dim = config.dim;
        let mut instance = Instance::new("exact");
        instance.fact("omitted_electrical");
        for case in (0..self.cases).filter(|r| self.electrical_rows & (1 << r) == 0) {
            instance.row("omitted_electrical", vec![case.into()]);
        }
        instance
            .grid("Cell", (dim.0, dim.1, dim.2))
            .domain("Case", (0..self.cases).map(IValue::from))
            .domain("Class", names.iter().map(IValue::sym))
            .domain(
                "Output",
                self.observations.iter().map(|o| IValue::sym(&o.symbol)),
            )
            .domain("Tick", (0..=config.stage_levels).map(IValue::from));
        let raw = raw_truth_bits(config);
        instance.domain(
            "RawCase",
            (0..if raw { self.cases } else { 0 }).map(IValue::from),
        );
        if raw {
            ensure!(self.cuts.is_empty() && config.carry.is_none() && config.signal_functions.is_none()
                && config.tuning.origin_subset_limit == 0 && !config.tuning.refine_torch_functions
                && !config.tuning.source_derivation && !config.tuning.signal_forest && !config.tuning.prefer_wire_centers
                && config.tuning.source_neighborhood == 0 && config.tuning.source_region_side == 0
                && config.model_params.get("sparse_solid_covers") != Some(&IValue::Bool(true)),
                "direct truth bits require combinational electrical rules without finite-vocabulary closure");
        }
        ensure!(!config.tuning.raw_port_waveforms || (raw && config.tuning.project_port_rows),
            "public port waveforms need raw truth bits and projected public rows");
        ensure!(!config.tuning.share_partial_outputs || (config.tuning.raw_port_waveforms
            && !config.tuning.distinct_port_functions && !config.tuning.project_port_support
            && config.tuning.port_error_limit.is_none()),
            "temporary shared pins require raw public waveforms with only projected bit obligations");
        ensure!(!config.tuning.project_electrical_rows || (config.tuning.raw_port_waveforms && config.tuning.stage_input_cases),
            "independently staged electrical rows require projected raw public waveforms");
        let staged_cases = config.tuning.stage_input_cases
            && (!config.tuning.project_port_rows || config.tuning.project_electrical_rows);
        ensure!(
            config.tuning.starting_port_rows == 0
                || (config.tuning.project_port_rows
                    && config.tuning.starting_port_rows & !(u64::MAX >> (64 - self.cases)) == 0),
            "starting rows must be input cases of a projected port search"
        );
        ensure!(
            config.tuning.project_port_rows
                || (!config.tuning.distinct_port_functions
                    && !config.tuning.project_port_support
                    && config.tuning.port_error_limit.is_none()),
            "port function matching requires a projected output schedule"
        );
        if config.tuning.project_port_rows {
            ensure!(
                config.tuning.stage_input_cases
                    && config.tuning.stage_reachability
                    && config.tuning.logical_stage_budget.is_some()
                    && config.carry.is_none()
                    && self.cuts.is_empty()
                    && config.given_signals.is_empty(),
                "port truth milestones require a simulated combinational row schedule"
            );
        }
        ensure!(
            !staged_cases || config.tuning.logical_stage_budget.is_some(),
            "input-case stages need a stage budget"
        );
        ensure!(
            config.tuning.case_cegis.is_none()
                || (!config.tuning.stage_input_cases && !config.tuning.project_port_rows),
            "case-subset CEGIS gates cases itself; it excludes staged input cases"
        );
        ensure!(
            config.tuning.case_cegis.is_none_or(|mask| self.cases >= 64 || mask >> self.cases == 0),
            "case-subset CEGIS mask names a case outside the truth table"
        );
        let gated_cases = staged_cases || config.tuning.case_cegis.is_some();
        instance.domain(
            "WarmCase",
            (0..if gated_cases { self.cases } else { 0 }).map(IValue::from),
        );
        let functions = self
            .classes
            .iter()
            .map(|class| class.function)
            .collect::<Vec<_>>();
        let (bits, labels) = signal_labels(&functions, u64::MAX >> (64 - self.cases));
        instance.domain("LabelBit", (0..bits).map(IValue::from));
        instance.fact("graph_wire").fact("graph_torch").fact("retained_sig");
        if config.tuning.retain_removable_signals && !raw {
            for (&p, &kind) in &config.removable_cells {
                // A solid's aggregate simulator reading and its modeled
                // incoming power have distinct semantics in this encoding.
                if kind == CellKind::Solid { continue; }
                let Some(&wave) = config.tuning.starting_wire_functions.get(&p) else { continue };
                let Some(k) = functions.iter().position(|&f| f == wave) else { continue };
                ensure!(dim.bound_on(p), "measured removable cell outside box");
                instance.row("retained_sig", vec![cell_value(geometry, geometry.index(p)), IValue::sym(&names[k])]);
            }
        }
        if let Some(scope) = &self.graph_scope {
            for cell in 0..geometry.len() {
                let pos = geometry.position(cell);
                let point = [pos.0, pos.1];
                if scope.allows_any_gate(point) {
                    instance.row("graph_torch", vec![cell_value(geometry, cell)]);
                }
                for (k, &function) in functions.iter().enumerate() {
                    if scope.allows_wire([pos.0, pos.1, pos.2], function) {
                        instance.row("graph_wire", vec![cell_value(geometry, cell), IValue::sym(&names[k])]);
                    }
                }
            }
        }
        instance.fact("label_bit");
        for (name, label) in names.iter().zip(labels) {
            for bit in 0..bits {
                if label & (1 << bit) != 0 {
                    instance.row("label_bit", vec![IValue::sym(name), bit.into()]);
                }
            }
        }
        let mut covers = std::collections::BTreeMap::new();
        instance.fact("needs_cover").fact("covers");
        if config.model_params.get("sparse_solid_covers") == Some(&IValue::Bool(true)) {
            ensure!(
                !config.relax_soundness,
                "sparse covers require the full soundness rules"
            );
            for (k, &function) in functions.iter().enumerate() {
                for providers in sparse_covers(&functions, function) {
                    let next = covers.len();
                    let group = *covers.entry(providers).or_insert(next);
                    instance.row(
                        "needs_cover",
                        vec![IValue::sym(&names[k]), IValue::sym(format!("G{group}"))],
                    );
                }
            }
        }
        instance.domain(
            "Cover",
            (0..covers.len()).map(|i| IValue::sym(format!("G{i}"))),
        );
        for (providers, group) in covers {
            for provider in providers {
                instance.row(
                    "covers",
                    vec![
                        IValue::sym(format!("G{group}")),
                        IValue::sym(&names[provider]),
                    ],
                );
            }
        }
        // CaseRank is indexed through a dense integer domain rather than all
        // grid cells. Hard Air has no power; certified cells reset rank to zero.
        // Soft Air must remain eligible when proof-core assumptions are dropped.
        let case_ranks_enabled = matches!(
            config.model_params.get("case_rank_levels"),
            Some(IValue::Int(levels)) if *levels > 0
        );
        let case_limit = match config.model_params.get("case_rank_levels") {
            Some(IValue::Int(n)) if *n > 0 => *n as u64,
            _ => 0,
        };
        let digits = if config.model_params.get("binary_case_ranks") == Some(&IValue::Bool(true)) {
            (u64::BITS - case_limit.leading_zeros()) as usize
        } else {
            0
        };
        instance.domain("RankDigit", (0..digits).map(IValue::from));
        instance.fact("rank_limit_one");
        for bit in 0..digits {
            if case_limit & (1u64 << bit) != 0 {
                instance.row("rank_limit_one", vec![bit.into()]);
            }
        }
        let ranked_cells = (0..geometry.len())
            .filter(|&cell| {
                let position = geometry.position(cell);
                case_ranks_enabled
                    && !config.given_signals.contains_key(&position)
                    && !(config.fixed_cells.get(&position) == Some(&CellKind::Air)
                        && !config.soft_fixed_cells.contains(&position))
            })
            .collect::<Vec<_>>();
        instance.domain("RankedCell", (0..ranked_cells.len()).map(IValue::from));
        instance.fact("rank_cell");
        for (index, &cell) in ranked_cells.iter().enumerate() {
            instance.row(
                "rank_cell",
                vec![cell_value(geometry, cell), IValue::from(index)],
            );
        }
        let mirrors = mirror_tuples(config);
        let orders = mirrors.iter().map(|&(_, i, _, _)| i + 1).max().unwrap_or(0);
        instance
            .domain("Sym", (0..3usize).map(IValue::from))
            .domain("Order", (0..=orders).map(IValue::from));
        for fact in [
            "on",
            "unpowered",
            "input_class",
            "present",
            "switch_site",
            "output_site",
            "output_class",
            "partial_output",
            "cared_row",
            "driving",
            "fixed",
            "deletion_kind",
            "given_sig",
            "soft",
            "ghost",
            "seam",
            "carry_site",
            "solid_output",
            "increasing",
            "decreasing",
            "output_delay",
            "cut",
            "mirror",
        ] {
            instance.fact(fact);
        }
        for &(g, i, c, m) in &mirrors {
            instance.row(
                "mirror",
                vec![
                    g.into(),
                    i.into(),
                    cell_value(geometry, geometry.index(c)),
                    cell_value(geometry, geometry.index(m)),
                ],
            );
        }
        for &(next, stored) in &self.cuts {
            instance.row(
                "cut",
                vec![IValue::sym(&names[next]), IValue::sym(&names[stored])],
            );
        }
        if let Some(carry) = &config.carry {
            self.tiling_facts(&mut instance);
            self.monotone_facts(&mut instance, carry);
        }
        for (&position, &function) in &config.given_signals {
            ensure!(
                config.fixed_cells.contains_key(&position),
                "given signal at {position:?} needs a fixed cell"
            );
            let Some(class) = self
                .classes
                .iter()
                .position(|class| class.function == function)
            else {
                bail!("given signal at {position:?} is not in the vocabulary");
            };
            instance.row(
                "given_sig",
                vec![
                    cell_value(geometry, geometry.index(position)),
                    IValue::sym(&names[class]),
                ],
            );
        }
        for (class, name) in self.classes.iter().zip(names).skip(1) {
            for case in 0..self.cases {
                if class.value(case) {
                    instance.row("on", vec![IValue::sym(name), case.into()]);
                }
            }
        }
        instance.row("unpowered", vec![IValue::sym(&names[0])]);
        for (class, name) in self.classes.iter().zip(names) {
            if class.input.is_some() {
                instance.row("input_class", vec![IValue::sym(name)]);
            }
        }
        for &class in &self.present_classes {
            instance.row("present", vec![IValue::sym(&names[class])]);
        }
        for &(cell, attach, net) in &self.sites {
            instance.row(
                "switch_site",
                vec![
                    cell_value(geometry, cell),
                    IValue::sym(attach_name(attach)),
                    IValue::sym(&names[self.class_of_net(net)]),
                ],
            );
        }
        for observation in &self.observations {
            let symbol = IValue::sym(&observation.symbol);
            if let Some(&rows) = config.output_care.get(&observation.name) {
                instance.row("partial_output", vec![symbol.clone()]);
                for r in (0..self.cases).filter(|r| rows & (1 << r) != 0) {
                    instance.row("cared_row", vec![symbol.clone(), r.into()]);
                }
            }
            for &cell in &observation.cells {
                instance.row(
                    "output_site",
                    vec![symbol.clone(), cell_value(geometry, cell)],
                );
            }
            instance.row(
                "output_class",
                vec![symbol.clone(), IValue::sym(&names[observation.class])],
            );
            if config.driving_outputs.contains(&observation.name) {
                instance.row("driving", vec![symbol.clone()]);
            }
            if let Some(&delay) = config.output_delays.get(&observation.name) {
                ensure!(
                    delay <= config.stage_levels,
                    "output `{}` delay {delay} is above stage_levels ({})",
                    observation.name,
                    config.stage_levels
                );
                instance.row("output_delay", vec![symbol.clone(), delay.into()]);
            }
            if observation.solid {
                instance.row("solid_output", vec![symbol]);
            }
        }
        let held = config.fixed_cells.iter().map(|(p,k)| ("fixed",p,k));
        // Switch ownership can be ambiguous in a freely placed circuit.
        // Its existing post-grounding restriction handles that case.
        let removable = config.removable_cells.iter()
            .filter(|(p,k)| !config.fixed_cells.contains_key(p) && !matches!(k, CellKind::Switch(_)))
            .map(|(p,k)| ("deletion_kind",p,k));
        for (fact, &position, &kind) in held.chain(removable) {
            ensure!(
                dim.bound_on(position),
                "fixed cell {position:?} is outside the box"
            );
            let cell = geometry.index(position);
            let member = match kind {
                CellKind::Air => IValue::unit("Air"),
                CellKind::Solid => IValue::unit("Solid"),
                CellKind::Dust => IValue::unit("Dust"),
                CellKind::Torch(attach) => {
                    IValue::member("Torch", vec![IValue::sym(attach_name(attach))])
                }
                CellKind::Repeater(direction) => {
                    IValue::member("Repeater", vec![IValue::sym(direction_name(direction))])
                }
                CellKind::Switch(attach) => {
                    // The input whose switch this is: the one with a site
                    // here, and of several, the one with no other site (a
                    // placed switch kept fixed while another input is new).
                    let owners = self
                        .sites
                        .iter()
                        .filter(|&&(c, a, _)| c == cell && a == attach)
                        .map(|&(_, _, net)| net)
                        .collect::<Vec<_>>();
                    let only_here =
                        |net: NetId| self.sites.iter().filter(|site| site.2 == net).count() == 1;
                    let net = match owners[..] {
                        [] => bail!("fixed cell {position:?} cannot hold {kind:?}"),
                        [net] => net,
                        _ => match owners
                            .iter()
                            .filter(|&&net| only_here(net))
                            .collect::<Vec<_>>()[..]
                        {
                            [&net] => net,
                            _ => {
                                bail!("fixed switch at {position:?} could belong to several inputs")
                            }
                        },
                    };
                    IValue::member(
                        "Switch",
                        vec![
                            IValue::sym(attach_name(attach)),
                            IValue::sym(&names[self.class_of_net(net)]),
                        ],
                    )
                }
            };
            instance.row(fact, vec![cell_value(geometry, cell), member]);
        }
        for &position in &config.soft_fixed_cells {
            instance.row("soft", vec![cell_value(geometry, geometry.index(position))]);
        }
        for (name, value) in self.params(config) {
            instance.param(name, value);
        }
        for (name, value) in &config.model_params {
            instance.param(name, value.clone());
        }
        ensure!(
            !config.model_params.contains_key("stage_output_search"),
            "use logical_stage_budget to enable staged output obligations"
        );
        if config.tuning.logical_stage_budget.is_some() && (!staged_cases || config.tuning.project_port_rows) {
            instance.param("stage_output_search", IValue::Bool(true));
        }
        ensure!(
            !config.model_params.contains_key("grouped_torch_truth"),
            "use refine_torch_functions to emit all inverter equations"
        );
        if config.tuning.refine_torch_functions {
            ensure!(
                !config.tuning.stage_input_cases
                    && config.tuning.logical_stage_budget.is_none()
                    && config.tuning.physical_cut_rounds == 0
                    && self.cuts.is_empty()
                    && config.given_signals.is_empty(),
                "select one ordinary combinational warm-up"
            );
            instance.param("grouped_torch_truth", true);
        }
        if !config.required_torch_functions.is_empty() || config.tuning.origin_subset_limit > 0 {
            instance.param("source_observations", true);
        }
        Ok(instance)
    }

    /// Ghost cells, seam pairs, and the carry columns (one per candidate site
    /// of the carry switch) of a `CarryTiling` box.
    fn tiling_facts(&self, instance: &mut Instance) {
        let geometry = &self.geometry;
        let dim = geometry.dim;
        let at =
            |x: usize, y: usize, z: usize| cell_value(geometry, geometry.index(Position(x, y, z)));
        let (first, last) = (CarryTiling::GHOST, dim.0 - 1);
        for z in 0..dim.2 {
            for y in 0..dim.1 {
                for x in 0..first {
                    instance.row("ghost", vec![at(x, y, z)]);
                }
                instance.row(
                    "seam",
                    vec![at(last, y, z), IValue::sym("East"), at(first, y, z)],
                );
                instance.row(
                    "seam",
                    vec![at(first, y, z), IValue::sym("West"), at(last, y, z)],
                );
            }
        }
        let carry_cells = self
            .sites
            .iter()
            .filter(|&&(_, _, net)| Some(net) == self.carry_net)
            .map(|&(cell, _, _)| cell);
        for cell in carry_cells {
            let Position(_, y, z) = geometry.position(cell);
            instance.row(
                "carry_site",
                vec![at(0, y, z), at(1, y, z), at(first, y, z), at(last, y, z)],
            );
        }
    }

    /// The classes that only rise or only fall while every input moves its
    /// tile's way: the carry input falls (it is the carry's complement), the
    /// other inputs rise. Constant classes are both.
    fn monotone_facts(&self, instance: &mut Instance, carry: &CarryTiling) {
        let flip = self
            .input_names
            .iter()
            .position(|name| *name == carry.input)
            .map_or(0, |index| 1usize << index);
        // Case `x` comes before case `y` when, read in the rising direction,
        // every input that is on in `x` is on in `y`.
        let before = |x: usize, y: usize| (x ^ flip) & !(y ^ flip) == 0;
        for (class, name) in self.classes.iter().zip(&self.class_names) {
            let (mut rises, mut falls) = (true, true);
            for x in 0..self.cases {
                for y in 0..self.cases {
                    if before(x, y) && class.value(x) != class.value(y) {
                        rises &= class.value(y);
                        falls &= class.value(x);
                    }
                }
            }
            if rises {
                instance.row("increasing", vec![IValue::sym(name)]);
            }
            if falls {
                instance.row("decreasing", vec![IValue::sym(name)]);
            }
        }
    }

    /// Reads the grounded families back into the encoder's layout.
    fn read_back(
        &self,
        program: &rsdsl::Program,
        config: &ExactPlacerConfig,
    ) -> eyre::Result<Encoding> {
        let geometry = self.geometry;
        let kind = |cell: usize, member: &str, payload: &[IValue]| {
            program
                .option_lit("Kind", &[cell_value(&geometry, cell)], member, payload)
                .unwrap_or(-1)
        };
        let def = |name: &str, key: &[IValue]| {
            program
                .def_lit(name, key)
                .unwrap_or_else(|| panic!("model has no `{name}` at {key:?}"))
        };
        let mut encoding = Encoding {
            raw_truth_bits: raw_truth_bits(config),
            electrical_rows: self.electrical_rows,
            output_care: config.output_care.clone(),
            geometry,
            // Replaced by the grounded formula once the tables are read back.
            cnf: Cnf::from_literals(1, vec![1, 0], 1),
            mandatory_suffix: None,
            logical_stages: Vec::new(),
            torch_source_sites: Vec::new(),
            staged_joins: Default::default(),
            source_choices: Vec::new(),
            cone_sources: Default::default(),
            stage_ports: Default::default(),
            prefer_logical_order: None,
            narrow_corridors: Vec::new(),
            graph_stage_paths: Default::default(),
            graph_phase_hints: Vec::new(),
            inversion_groups: Vec::new(),
            classes: self.classes.clone(),
            cases: self.cases,
            cuts: self.cuts.clone(),
            air: Vec::new(),
            solid: Vec::new(),
            dust: Vec::new(),
            torch: Vec::new(),
            repeater: Vec::new(),
            switches: Vec::new(),
            class_lits: Vec::new(),
            values: Vec::new(),
            conn: Vec::new(),
            points: Vec::new(),
            hard: Vec::new(),
            relations: Vec::new(),
            ranks: Vec::new(),
            stages: Vec::new(),
            output_sites: Vec::new(),
            audit_pin_domains: if config.tuning.audit_public_pins {
                self.observations.iter().map(|o| (o.solid,o.cells.clone())).collect()
            } else { Vec::new() },
            port_milestones: Default::default(),
            distinguishing_rows: Vec::new(),
            port_row_bits: Vec::new(),
            projected_torches: Vec::new(),
            projected_ports: Vec::new(),
            port_waveforms: Vec::new(),
            projected_electrical_gates: Vec::new(),
            case_gates: Vec::new(),
            block_lits: Vec::new(),
            sections: Vec::new(),
            relaxations: Vec::new(),
            coverage_relaxations: Vec::new(),
            proven_clauses: [0; 3],
            dominance_clauses: [0; 4],
            class_cnf: None,
            observed: self
                .observations
                .iter()
                .map(|o| (o.name.clone(), o.function))
                .collect(),
            program: None,
            objective: None,
        };
        for cell in 0..geometry.len() {
            let at = cell_value(&geometry, cell);
            let here = std::slice::from_ref(&at);
            let air = kind(cell, "Air", &[]);
            encoding.air.push(air);
            encoding.block_lits.push(-air);
            encoding.solid.push(kind(cell, "Solid", &[]));
            encoding.dust.push(kind(cell, "Dust", &[]));
            encoding.torch.push(
                TORCH_ATTACH.map(|attach| kind(cell, "Torch", &[IValue::sym(attach_name(attach))])),
            );
            encoding.repeater.push(CARDINALS.map(|direction| {
                kind(cell, "Repeater", &[IValue::sym(direction_name(direction))])
            }));
            encoding.class_lits.push(
                self.class_names
                    .iter()
                    .map(|name| {
                        if encoding.raw_truth_bits {
                            def("RawClass", &[at.clone(), IValue::sym(name)])
                        } else {
                            program
                                .option_lit("Sig", here, "Carry", &[IValue::sym(name)])
                                .unwrap_or(-1)
                        }
                    })
                    .collect(),
            );
            encoding.values.push(
                (0..self.cases)
                    .map(|case| def("Powered", &[case.into(), at.clone()]))
                    .collect(),
            );
            let per_direction = |name: &str| {
                CARDINALS.map(|direction| {
                    def(name, &[at.clone(), IValue::sym(direction_name(direction))])
                })
            };
            encoding.conn.push(per_direction("Conn"));
            encoding.points.push(per_direction("Points"));
            encoding.hard.push(def("Hard", here));
            if config.rank_levels > 0 {
                encoding.ranks.push(program.int_lits("Rank", here).unwrap());
            }
            if config.stage_levels > 0 {
                encoding
                    .stages
                    .push(program.int_lits("Stage", here).unwrap());
            }
        }
        for &(cell, attach, net) in &self.sites {
            let class = &self.class_names[self.class_of_net(net)];
            let lit = kind(
                cell,
                "Switch",
                &[IValue::sym(attach_name(attach)), IValue::sym(class)],
            );
            encoding.switches.push(SwitchSite {
                cell,
                attach,
                net,
                lit,
            });
        }

        let cell_index = |value: &IValue| match *value {
            IValue::Cell(x, y, z) => geometry.index(Position(x as usize, y as usize, z as usize)),
            ref other => unreachable!("expected a cell, found {other:?}"),
        };
        for (tuple, lit) in program.relation("Feeds").expect("model declares Feeds") {
            let [source, sink, IValue::Sym(from), IValue::Sym(to)] = tuple.as_slice() else {
                unreachable!("Feeds(src, dst, from, to)");
            };
            let source_kind = match from.as_str() {
                "FromDust" => SourceKind::Dust,
                "FromTorch" => SourceKind::Torch,
                "FromRepeater" => SourceKind::Repeater,
                "FromSolid" => SourceKind::Solid,
                "FromSwitch" => SourceKind::Switch,
                other => unreachable!("unknown source kind {other}"),
            };
            let sink_kind = match to.as_str() {
                "DustSink" => SinkKind::Dust,
                "RepeaterSink" => SinkKind::Repeater,
                "SolidSink" => SinkKind::Solid,
                other => unreachable!("unknown sink kind {other}"),
            };
            encoding.relations.push(Relation {
                source: cell_index(source),
                sink: cell_index(sink),
                source_kind,
                sink_kind,
                lit,
            });
        }

        for observation in &self.observations {
            let before = encoding.output_sites.len();
            for &cell in &observation.cells {
                let lit = def(
                    "Observe",
                    &[
                        IValue::sym(&observation.symbol),
                        cell_value(&geometry, cell),
                    ],
                );
                if lit != -1 {
                    encoding.output_sites.push(OutputSite {
                        name: observation.name.clone(),
                        cell,
                        lit,
                    });
                }
            }
            ensure!(
                encoding.output_sites.len() > before,
                "output `{}` has no legal site",
                observation.name
            );
        }

        for guard in program.guards() {
            if guard.rule == SOUNDNESS_RULE {
                encoding.relaxations.push(guard.lit);
            } else if guard.rule == COVERAGE_RULE {
                encoding
                    .coverage_relaxations
                    .push((cell_index(&guard.key[0].1), guard.lit));
            }
        }
        if config.relax_soundness {
            ensure!(
                encoding.relaxations.len() == encoding.relations.len(),
                "one soundness guard per relation"
            );
        }
        Ok(encoding)
    }
}

/// The model's `mirror` facts: for the x, y, and xy mirrors of the box, each
/// cell that a mirror moves, numbered in one order (by height, then y, then
/// x). Empty unless `box_symmetry` is on and the instance is symmetric.
fn mirror_tuples(config: &ExactPlacerConfig) -> Vec<(usize, usize, Position, Position)> {
    let Some(symmetry) = config.box_symmetry else {
        return Vec::new();
    };
    // An instance with graph-derived local domains need not contain the
    // mirror image of a valid assignment even when all public pins are free.
    let symmetric = super::dominance::free_instance(config);
    if !symmetric {
        return Vec::new();
    }
    let DimSize(dx, dy, dz) = config.dim;
    let mirrors: &[(usize, bool, bool)] = if symmetry.x_only {
        &[(0, true, false)]
    } else {
        &[(0, true, false), (1, false, true), (2, true, true)]
    };
    // One order for every mirror, as the lex-leader constraint needs.
    let mut cells = Vec::new();
    for z in 0..dz {
        for y in 0..dy {
            for x in 0..dx {
                cells.push(Position(x, y, z));
            }
        }
    }
    if symmetry.length_first {
        cells.sort_by_key(|&Position(x, y, z)| (y, z, x));
    }
    let mut tuples = Vec::new();
    for &(g, flip_x, flip_y) in mirrors {
        if (flip_x && dx < 2) || (flip_y && dy < 2) {
            continue;
        }
        let mut order = 0;
        for &c in &cells {
            let Position(x, y, z) = c;
            let m = Position(
                if flip_x { dx - 1 - x } else { x },
                if flip_y { dy - 1 - y } else { y },
                z,
            );
            if c != m {
                tuples.push((g, order, c, m));
                order += 1;
            }
        }
    }
    tuples
}

/// The rsdsl instance `Encoding::build_dsl` grounds, for the CNF grounding
/// check (`cnf_grounding.rs`, `docs/cnf_grounding_check.md`).
#[cfg(test)]
pub(super) fn grounding_instance(
    netlist: &NorNetlist,
    config: &ExactPlacerConfig,
) -> eyre::Result<Instance> {
    Prepared::new(netlist, config)?.instance(config)
}

/// Grounds the configured model (the built-in one unless `model_file` is set).
fn ground(
    config: &ExactPlacerConfig,
    instance: &Instance,
    provenance: bool,
) -> eyre::Result<rsdsl::Program> {
    let options = GroundOptions {
        guards: config.relax_soundness || config.tuning.physical_cut_rounds > 0,
        provenance,
        positive_or_aux: false,
        no_fold: config.no_fold,
    };
    let custom;
    let model = match &config.model_file {
        Some(path) => {
            let source = std::fs::read_to_string(path)
                .map_err(|error| eyre!("cannot read model {}: {error}", path.display()))?;
            custom = Model::parse(&path.display().to_string(), &source)
                .map_err(|error| eyre!("{error}"))?;
            &custom
        }
        None => model(),
    };
    // Older standalone models do not declare the opt-in case-rank mapping.
    // Keep their instance and CNF unchanged unless they accept that feature.
    let mut compatible = None;
    if !model.accepts_fact("omitted_electrical") {
        ensure!(instance.facts.get("omitted_electrical").is_none_or(|rows| rows.is_empty()),
            "custom model does not support projected electrical rows");
        compatible.get_or_insert_with(|| instance.clone()).facts.remove("omitted_electrical");
    }
    for (fact, domain) in [
        ("rank_cell", "RankedCell"),
        ("rank_limit_one", "RankDigit"),
        ("label_bit", "LabelBit"),
        ("needs_cover", "Cover"),
        ("covers", "Cover"),
    ] {
        if !model.accepts_fact(fact) {
            compatible
                .get_or_insert_with(|| instance.clone())
                .facts
                .remove(fact);
        }
        if !model.accepts_domain(domain) {
            compatible
                .get_or_insert_with(|| instance.clone())
                .domains
                .remove(domain);
        }
    }
    for fact in ["partial_output", "cared_row"] {
        if !model.accepts_fact(fact) {
            ensure!(config.output_care.is_empty(), "custom model does not implement observation masks");
            compatible.get_or_insert_with(|| instance.clone()).facts.remove(fact);
        }
    }
    if !model.accepts_fact("retained_sig") {
        ensure!(!config.tuning.retain_removable_signals, "custom model does not support measured removable signals");
        compatible.get_or_insert_with(|| instance.clone()).facts.remove("retained_sig");
    }
    for fact in ["deletion_kind", "graph_wire", "graph_torch"] {
        if !model.accepts_fact(fact) {
            compatible.get_or_insert_with(|| instance.clone()).facts.remove(fact);
        }
    }
    if !model.accepts_domain("RawCase") {
        compatible
            .get_or_insert_with(|| instance.clone())
            .domains
            .remove("RawCase");
    }
    if !model.accepts_domain("WarmCase") {
        compatible
            .get_or_insert_with(|| instance.clone())
            .domains
            .remove("WarmCase");
    }
    model
        .ground(compatible.as_ref().unwrap_or(instance), options)
        .map_err(|error| eyre!("grounding {} failed:\n{error}", model.name()))
}

/// Prioritize complete output cones. Gates shared with an already considered
/// output have zero additional cost. No physical information enters this order.
fn ordered_output_cones(netlist: &NorNetlist, topological: &[usize]) -> Vec<(String, Vec<usize>)> {
    let mut cones = vec![std::collections::BTreeSet::new(); netlist.nets.len()];
    for &node in topological {
        for &input in &netlist.nets[node].gate_inputs {
            let inherited = cones[input].clone();
            cones[node].extend(inherited);
        }
        if netlist.nets[node].driver == super::netlist::NetDriver::Gate {
            cones[node].insert(node);
        }
    }
    let mut outputs = netlist.outputs.clone();
    let mut chosen = std::collections::BTreeSet::new();
    let mut order = Vec::new();
    while !outputs.is_empty() {
        let slot = (0..outputs.len())
            .min_by_key(|&i| {
                (
                    cones[outputs[i].1].difference(&chosen).count(),
                    &outputs[i].0,
                )
            })
            .unwrap();
        let (name, out) = outputs.remove(slot);
        chosen.extend(cones[out].iter().copied());
        // Keep each feeding branch contiguous so a shared gate is formed
        // before the warm-up spends its budget on unrelated leaf inverters.
        let mut visited = std::collections::BTreeSet::new();
        let mut branch = Vec::new();
        let mut todo = vec![(out, false)];
        while let Some((n, finish)) = todo.pop() {
            if finish {
                if cones[out].contains(&n) {
                    branch.push(n);
                }
            } else if visited.insert(n) {
                todo.push((n, true));
                let mut parents = netlist.nets[n].gate_inputs.clone();
                parents.sort_by_key(|p| cones[*p].len());
                todo.extend(parents.into_iter().map(|p| (p, false)));
            }
        }
        order.push((name, branch));
    }
    order
}

/// Require a nearby physical source for the operands of each chosen NOR.
/// Dilation shares every radius ball between adjacent gates. No coordinates
/// are supplied, and the entire preference is guarded by one assumption.
fn near_operands(
    enc: &Encoding,
    netlist: &NorNetlist,
    radius: usize,
    forward_slices: bool,
    program: &mut rsdsl::Program,
) -> i32 {
    let select = program.fresh();
    let count = enc.geometry.len();
    let values = netlist.net_values();
    let torch = enc
        .torch
        .iter()
        .map(|lits| program.any_literal(lits))
        .collect::<Vec<_>>();
    let mut sites = vec![vec![-1; count]; netlist.nets.len()];
    for (n, net) in netlist.nets.iter().enumerate() {
        match net.driver {
            super::NetDriver::Input(_) => {
                let mut switches = vec![Vec::new(); count];
                for site in enc.switches.iter().filter(|s| s.net == n) {
                    switches[site.cell].push(site.lit);
                }
                for (cell, at) in switches.iter().enumerate() {
                    sites[n][cell] = program.any_literal(at);
                }
            }
            super::NetDriver::Gate => {
                if let Some(k) = enc
                    .classes
                    .iter()
                    .position(|c| c.function == net_function(&values, n))
                {
                    for (cell, &t) in torch.iter().enumerate() {
                        sites[n][cell] = program.all_literal(&[t, enc.class_lits[cell][k]]);
                    }
                }
            }
            super::NetDriver::Or => {}
        }
    }
    let positions = (0..count)
        .map(|c| enc.geometry.position(c))
        .collect::<Vec<_>>();
    if forward_slices {
        // Selecting a coordinate slice leaves every cell on the plane free.
        // Give CDCL both directions of support between the two finite
        // coordinate domains. The order restricts only the first-solution
        // preference, so a valid backward/long route remains in the final CNF.
        let dim = enc.geometry.dim;
        let sizes = [dim.0, dim.1, dim.2];
        let mut slices = Vec::new();
        for source in &sites {
            let mut axes = Vec::new();
            for (axis, &size) in sizes.iter().enumerate() {
                let mut groups = vec![Vec::new(); size];
                for (c, p) in positions.iter().enumerate() {
                    groups[[p.0, p.1, p.2][axis]].push(source[c]);
                }
                let strip = groups
                    .iter()
                    .map(|g| program.any_literal(g))
                    .collect::<Vec<_>>();
                if strip.len() > 1 {
                    let count = rsdsl::formula::totalizer(program, &strip, 1);
                    program.add_clause(
                        &[-select, -count[1]],
                        "우선 배치에서는 논리 원천마다 축 좌표 한 개",
                    );
                }
                axes.push(strip);
            }
            slices.push(axes);
        }
        for n in netlist.gates() {
            let present = program.any_literal(&sites[n]);
            for &parent in &netlist.nets[n].gate_inputs {
                if netlist.nets[parent].driver == super::NetDriver::Or {
                    continue;
                }
                for axis in 0..3 {
                    let compatible =
                        |u: usize, v: usize| u.abs_diff(v) <= radius && (axis != 1 || u < v);
                    let a = &slices[parent][axis];
                    let b = &slices[n][axis];
                    for (v, &chosen) in b.iter().enumerate() {
                        let mut support = vec![-select, -chosen];
                        support.extend(
                            a.iter()
                                .enumerate()
                                .filter(|(u, _)| compatible(*u, v))
                                .map(|(_, l)| *l),
                        );
                        program.add_clause(&support, "게이트 좌표 범위에서 피연산자 원천을 찾음");
                    }
                    for (u, &chosen) in a.iter().enumerate() {
                        let mut support = vec![-select, -present, -chosen];
                        support.extend(
                            b.iter()
                                .enumerate()
                                .filter(|(v, _)| compatible(u, *v))
                                .map(|(_, l)| *l),
                        );
                        program.add_clause(&support, "피연산자 좌표 범위에서 게이트를 찾음");
                    }
                }
            }
        }
        return select;
    }
    let neighbors = positions
        .iter()
        .map(|p| {
            p.forwards()
                .into_iter()
                .filter(|q| enc.geometry.dim.bound_on(*q))
                .map(|q| enc.geometry.index(q))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut near = sites.clone();
    for _ in 0..radius {
        for region in &mut near {
            let old = region.clone();
            for (cell, adj) in neighbors.iter().enumerate() {
                let mut choices = vec![old[cell]];
                choices.extend(adj.iter().map(|&s| old[s]));
                region[cell] = program.any_literal(&choices);
            }
        }
    }
    for (n, g) in netlist
        .nets
        .iter()
        .enumerate()
        .filter(|(_, net)| net.driver == super::NetDriver::Gate)
    {
        for &parent in &g.gate_inputs {
            if netlist.nets[parent].driver == super::NetDriver::Or {
                continue;
            }
            for c in 0..count {
                program.add_clause(
                    &[-select, -sites[n][c], near[parent][c]],
                    "논리 입력의 실제 스위치나 토치를 가까운 위치에서 우선 탐색",
                );
            }
        }
    }
    select
}

impl Encoding {
    pub(super) fn build_dsl(
        netlist: &NorNetlist,
        config: &ExactPlacerConfig,
    ) -> eyre::Result<Self> {
        Self::build_dsl_with(netlist, config, false)
    }

    /// `provenance` records which rule instance emitted each clause, for
    /// explained DIMACS exports.
    pub(super) fn build_dsl_with(
        netlist: &NorNetlist,
        config: &ExactPlacerConfig,
        provenance: bool,
    ) -> eyre::Result<Self> {
        if config.model_params.get("lazy_dust_merge") == Some(&IValue::Bool(true)) {
            ensure!(
                netlist.state.is_empty()
                    && config.given_signals.is_empty()
                    && config.carry.is_none()
                    && !config.relax_soundness,
                "lazy merged dust requires ordinary combinational sources"
            );
        }
        let prepared = Prepared::new(netlist, config)?;
        let instance = prepared.instance(config)?;
        let mut program = ground(config, &instance, provenance)?;
        let mut encoding = prepared.read_back(&program, config)?;
        if !config.tuning.continuation_ports.is_empty() {
            super::checkpoint_junctions::require_open_ports(&mut program,&encoding,&config.tuning.continuation_ports);
        }
        if config.tuning.direct_input_inverters {
            ensure!(netlist.state.is_empty() && config.carry.is_none(), "input inverter normalization requires a combinational problem");
            let values=netlist.net_values();
            let full=u64::MAX >> (64-encoding.cases);
            let gates=netlist.gates().map(|g|net_function(&values,g)).collect::<std::collections::BTreeSet<_>>();
            for sw in &encoding.switches {
                let function=net_function(&values,sw.net);
                let complement = function ^ full;
                if !gates.contains(&complement) && !config.required_torch_functions.contains(&complement) {
                    continue;
                }
                let class=prepared.class_of_net(sw.net);
                let base=encoding.geometry.step(sw.cell,sw.attach).expect("legal switch attachment");
                program.add_clause(&[-sw.lit,encoding.class_lits[base][class]], "입력 반전 토치의 받침은 해당 스위치의 함수만 운반");
                let mut options=vec![-sw.lit];
                for (slot,attach) in TORCH_ATTACH.iter().enumerate() {
                    if let Some(c)=encoding.geometry.step(base,attach.inverse()) {
                        options.push(encoding.torch[c][slot]);
                    }
                }
                program.add_clause(&options,"입력 반전 토치는 좌표가 자유인 스위치의 받침에 붙음");
            }
        }
        if config.tuning.power_sweeps > 0 || config.tuning.output_cone_sweeps > 0 {
            ensure!(netlist.state.is_empty() && config.carry.is_none() && config.given_signals.is_empty()
                && !config.relax_soundness && (!config.tuning.stage_input_cases || config.tuning.project_port_rows),
                "power sweeps require complete combinational electrical rules");
            super::sweep_power::encode(&encoding, &mut program, config.tuning.power_sweeps, config.tuning.power_sweep_rows, config.tuning.output_cone_sweeps);
        }
        if config.tuning.port_path_region_side > 0 {
            ensure!(
                netlist.state.is_empty()
                    && config.carry.is_none()
                    && config.given_signals.is_empty()
                    && config.absent_inputs.is_empty()
                    && !config.relax_soundness,
                "transition paths require ordinary combinational sources"
            );
            super::port_paths::encode(
                &encoding,
                netlist,
                &mut program,
                config.tuning.port_path_region_side,
            );
        }
        if config.tuning.source_neighborhood > 0 {
            let torch = encoding
                .torch
                .iter()
                .map(|t| program.any_literal(t))
                .collect::<Vec<_>>();
            encoding.torch_source_sites = encoding
                .classes
                .iter()
                .enumerate()
                .map(|(k, _)| {
                    torch
                        .iter()
                        .enumerate()
                        .map(|(c, &t)| program.all_literal(&[t, encoding.class_lits[c][k]]))
                        .collect()
                })
                .collect();
        }
        if config.tuning.origin_subset_limit > 0 {
            ensure!(
                !config.relax_soundness
                    && config.carry.is_none()
                    && config.given_signals.is_empty()
                    && config.absent_inputs.is_empty(),
                "origin routing requires ordinary combinational physics"
            );
            let origins =
                super::origin_sets::RoutingOrigins::new(netlist, config.tuning.origin_subset_limit)?;
            origins.encode(
                &encoding,
                netlist,
                &mut program,
                config.tuning.origin_rank_layers,
                config.tuning.origin_plane_cuts,
                config.tuning.duplicate_origin_torches,
            )?;
        }
        if config.tuning.graph_phase_guidance {
            encoding.graph_phase_hints = super::graph_regions::phase_guidance(&encoding, netlist, config.seed, prepared.graph_scope.as_ref());
        }
        if config.tuning.prefer_logical_order.is_some() {
            ensure!(
                netlist.state.is_empty()
                    && !config.optimize
                    && config.carry.is_none()
                    && config.given_signals.is_empty(),
                "logical level preference requires a combinational first-solution search"
            );
            let checkpoint = !config.tuning.starting_cells.is_empty()
                && !config.tuning.stage_input_cases && config.tuning.stage_edit_radius.is_some();
            let graph_preference = if config.tuning.graph_region_radius > 0
                && (!checkpoint || prepared.graph_scope.is_some())
            {
                let (guard, guidance) = super::graph_regions::preference(
                    &encoding, netlist, &mut program, prepared.graph_scope.as_ref(), config,
                );
                encoding.graph_phase_hints.extend(guidance.phases);
                encoding.narrow_corridors = guidance.selectors;
                encoding.graph_stage_paths = guidance.incoming;
                if prepared.graph_scope.is_some() {
                    program.add_clause(&[guard], "그래프 영역 원천 증명");
                }
                Some(guard)
            } else {
                None
            };
            encoding.prefer_logical_order = if checkpoint {
                let radius = config.tuning.stage_edit_radius.unwrap();
                let mut edits = Vec::new();
                for (&pos,&kind) in &config.tuning.starting_cells {
                    if !config.dim.bound_on(pos) || kind == super::CellKind::Air { continue; }
                    let c = encoding.geometry.index(pos);
                    let same = if let super::CellKind::Switch(attach) = kind {
                        let id = config.tuning.starting_inputs.iter().find(|(_,p)| **p==pos).and_then(|(name,_)|netlist.input_net(name));
                        let matches = encoding.switches.iter().filter(|site|site.cell == c && site.attach==attach && Some(site.net)==id).map(|site|site.lit).collect::<Vec<_>>();
                        program.any_literal(&matches)
                    } else {
                        encoding.kind_lit(c,kind).unwrap_or(-1)
                    };
                    let same = if let Some(&f)=config.tuning.starting_wire_functions.get(&pos)
                        .filter(|_| !config.tuning.checkpoint_geometry_only) {
                        if let Some(k)=encoding.classes.iter().position(|signal|signal.function==f) {
                            program.all_literal(&[same,encoding.class_lits[c][k]])
                        } else if encoding.raw_truth_bits {
                            let mut bits = vec![same];
                            bits.extend(encoding.values[c].iter().enumerate().map(|(r,&b)| if f & (1<<r)!=0 { b } else { -b }));
                            program.all_literal(&bits)
                        } else { same }
                    } else { same };
                    edits.push(-same);
                }
                // Growth and repair budgets are separate, reversible assumptions.
                let mut hints = Vec::new();
                if !config.tuning.checkpoint_optional_kinds.is_empty() {
                    let mut neighborhoods = std::collections::BTreeMap::<(usize,usize,usize),Vec<i32>>::new();
                    let mut keep_outer = Vec::new();
                    for (&p, &kind) in &config.tuning.checkpoint_optional_kinds {
                        ensure!(encoding.geometry.dim.bound_on(p), "optional checkpoint site outside box");
                        let c = encoding.geometry.index(p);
                        let choices = match encoding.kind_lit(c,kind) {
                            Some(k) if kind != CellKind::Air => program.any_literal(&[encoding.air[c],k]),
                            _ => encoding.air[c],
                        };
                        neighborhoods.entry((p.0/4,p.1/4,p.2/4)).or_default().push(choices);
                        if config.tuning.checkpoint_keep_outer && kind != CellKind::Air
                            && config.tuning.starting_cells.get(&p) == Some(&kind)
                        {
                            keep_outer.extend(encoding.kind_lit(c,kind));
                        }
                    }
                    for region in neighborhoods.values() { hints.push(program.all_literal(region)); }
                    if !keep_outer.is_empty() { hints.push(program.all_literal(&keep_outer)); }
                }
                if config.tuning.prefer_device_path && !config.tuning.device_phases.is_empty() {
                    let mut path = Vec::new();
                    for &(pos, kind, function) in &config.tuning.device_phases {
                        let cell = encoding.geometry.index(pos);
                        path.push(encoding.kind_lit(cell, kind).unwrap_or(-1));
                        if let Some(f) = function {
                            path.extend(encoding.values[cell].iter().enumerate()
                                .map(|(r,&bit)| if f & (1<<r) == 0 { -bit } else { bit }));
                        }
                    }
                    hints.push(program.all_literal(&path));
                }
                if let Some(limit) = config.tuning.checkpoint_new_blocks {
                    let added = (0..encoding.geometry.len()).filter(|&c|
                        config.tuning.starting_cells.get(&encoding.geometry.position(c))
                            .is_none_or(|k| *k == CellKind::Air))
                        .map(|c| -encoding.air[c])
                        .collect::<Vec<_>>();
                    if limit < added.len() {
                        let count = rsdsl::formula::totalizer(&mut program, &added, limit);
                        hints.push(-count[limit]);
                    }
                }
                if radius < edits.len() {
                    let count=rsdsl::formula::totalizer(&mut program,&edits,radius);
                    hints.push(-count[radius]);
                }
                if let Some(slack) = config.tuning.checkpoint_route_slack {
                    hints.extend(super::checkpoint_routing::preferences(&mut program, &encoding, netlist, &config.tuning, slack, &config.solid_observations));
                }
                if config.tuning.graph_core_slice.is_some() && graph_preference.is_none() {
                    let mut seen = HashSet::new();
                    encoding.narrow_corridors.extend(hints.into_iter().filter(|&lit|lit!=1 && seen.insert(lit)));
                    None
                } else {
                    (!hints.is_empty()).then(|| program.all_literal(&hints))
                }
            } else if graph_preference.is_some() {
                graph_preference
            } else if config.tuning.prefer_fanin_distance > 0 {
                Some(near_operands(
                    &encoding,
                    netlist,
                    config.tuning.prefer_fanin_distance,
                    config.tuning.prefer_forward_slices,
                    &mut program,
                ))
            } else if config.tuning.prefer_wire_centers {
                Some(super::routing_order::preference(&encoding, &mut program))
            } else {
                super::influence::prefer_logical_order(&encoding, netlist, &mut program)
            };
        }
        if config.model_params.get("graph_scope") == Some(&IValue::Bool(true)) {
            if config.tuning.graph_core_slice.is_some() {
                ensure!(config.tuning.graph_region_radius >= 2 && config.tuning.graph_routing_guides,
                    "adaptive corridors need a guided radius of at least two");
                let mut narrow=super::graph_regions::narrow_groups(&encoding, netlist, &mut program, config.seed, config.tuning.duplicate_origin_torches)?;
                narrow.append(&mut encoding.narrow_corridors);
                encoding.narrow_corridors=narrow;
            }
        }
        if config.tuning.source_derivation
            || config.tuning.signal_forest
            || config.tuning.gather_power
            || config.tuning.bus_power
            || config.tuning.bus_power_partitions > 0
            || config.tuning.bus_strength_rows > 0
            || config.tuning.output_supply_partitions > 0
        {
            ensure!(
                netlist.state.is_empty()
                    && config.carry.is_none()
                    && config.given_signals.is_empty()
                    && config.absent_inputs.is_empty()
                    && !config.relax_soundness,
                "source derivation requires ordinary combinational sources"
            );
            if config.tuning.source_derivation {
                super::influence::source_derivation(&encoding, &mut program);
            }
            if config.tuning.gather_power {
                ensure!(
                    !config.tuning.stage_input_cases || config.tuning.project_port_rows,
                    "shared power paths require complete truth rows"
                );
                super::power_certificate::encode(&encoding, &mut program);
            }
            if config.tuning.bus_power
                || config.tuning.bus_power_partitions > 0
                || config.tuning.bus_strength_rows > 0
            {
                ensure!(
                    !config.tuning.stage_input_cases || config.tuning.project_port_rows,
                    "dust buses require complete truth rows"
                );
                super::bus_power::encode(
                    &encoding,
                    &mut program,
                    config.tuning.bus_power,
                    config.tuning.bus_power_partitions,
                    config.tuning.bus_strength_rows,
                );
            }
            if config.tuning.output_supply_partitions > 0 {
                ensure!(
                    !config.tuning.stage_input_cases || config.tuning.project_port_rows,
                    "regional output supply requires complete truth rows"
                );
                let functions = prepared.observations.iter()
                    .map(|observation| (observation.name.as_str(), observation.function))
                    .collect();
                super::bus_power::output_supply(
                    &encoding, &mut program, config.tuning.output_supply_partitions, &functions,
                );
            }
            if config.tuning.signal_forest {
                super::influence::signal_forest(&encoding, &mut program);
            }
        }
        if config.tuning.eager_feedback {
            ensure!(
                netlist.state.is_empty()
                    && config.carry.is_none()
                    && config.given_signals.is_empty()
                    && !config.relax_soundness,
                "inversion depth requires ordinary combinational sources"
            );
            super::influence::feedback_order(&encoding, &mut program);
        }
        use super::influence::Forest;
        for (side, forest) in [
            (config.tuning.influence_region_side, Forest::Inputs),
            (config.tuning.source_region_side, Forest::IrreducibleSignals),
            (config.tuning.driver_region_side, Forest::AnyDriver),
        ] {
            if side == 0 {
                continue;
            }
            ensure!(
                netlist.state.is_empty()
                    && config.carry.is_none()
                    && config.given_signals.is_empty()
                    && !config.relax_soundness,
                "regional reachability requires ordinary combinational sources"
            );
            super::influence::encode(&encoding, netlist, &mut program, side, forest);
        }

        if config.optimize {
            let objective = program
                .objective()
                .ok_or_else(|| eyre!("optimize needs a `minimize` objective in the model"))?;
            let total = objective.total_weight();
            ensure!(
                total <= config.tuning.max_objective_weight,
                "objective weights sum to {total}, above tuning.max_objective_weight ({})",
                config.tuning.max_objective_weight
            );
            let at_least = program.objective_counter(total);
            encoding.objective = Some(ObjectiveBound {
                objective,
                at_least,
            });
        }

        // The fixed-cell rule silently fails on impossible kinds; report them.
        let geometry = prepared.geometry;
        for (&position, &kind) in &config.fixed_cells {
            if encoding.kind_lit(geometry.index(position), kind).is_none() {
                bail!("fixed cell {position:?} cannot hold {kind:?}");
            }
        }
        for (&position, &kind) in &config.removable_cells {
            ensure!(
                config.dim.bound_on(position),
                "removable cell {position:?} is outside the box"
            );
            let cell = geometry.index(position);
            let air = encoding.air[cell];
            let keep = encoding.kind_lit(cell, kind).unwrap_or(-1);
            program.add_clause(&[air, keep], "existing cell: keep its kind or remove it");
            if config.tuning.retain_removable_signals && encoding.raw_truth_bits && kind != CellKind::Solid {
                if let Some(&signal) = config.tuning.starting_wire_functions.get(&position) {
                    for (row, &powered) in encoding.values[cell].iter().enumerate() {
                        let value = if signal & (1 << row) != 0 { powered } else { -powered };
                        program.add_clause(&[air, value], "외부 블록을 유지하면 이전 실측 파형도 재현");
                    }
                }
            }
            // Explicit exclusions expose the restriction to SAT propagation.
            for (_, lit) in program
                .choice_options("Kind", &[cell_value(&geometry, cell)])
                .expect("every cell has Kind options")
            {
                if lit != air && lit != keep {
                    program.add_clause(&[-lit], "existing cell: no replacement kind");
                }
            }
        }
        for layout in &config.blocked {
            let mut clause = Vec::new();
            let mut excluded = false;
            for &(position, kind) in layout {
                if !config.dim.bound_on(position) {
                    continue;
                }
                match encoding.kind_lit(geometry.index(position), kind) {
                    Some(lit) => clause.push(-lit),
                    // The cell cannot hold that kind here, so the layout is
                    // already excluded.
                    None => {
                        excluded = true;
                        break;
                    }
                }
            }
            if !excluded {
                program.add_clause(&clause, "이전에 거부된 배치는 다시 쓰지 않음");
            }
        }

        if config.tuning.physical_cut_rounds > 0 {
            ensure!(
                !config.relax_soundness,
                "working-set search needs soundness enabled"
            );
            ensure!(
                config.tuning.logical_stage_budget.is_none(),
                "select a single warm-up schedule"
            );
            // The canonical CNF and all export/proof paths retain every physical rule.
            let guards = program.guards().iter().map(|g| g.lit).collect::<Vec<_>>();
            for lit in guards {
                program.add_clause(&[lit], "필수 물리 제약 활성화");
            }
        }
        let require_sources = |program: &mut rsdsl::Program| -> eyre::Result<()> {
            let mut required = config.required_torch_functions.clone();
            if config.tuning.origin_subset_limit > 0 {
                let values = netlist.net_values();
                required.extend(netlist.gates().map(|g| net_function(&values, g)));
            }
            for function in &required {
                let class = prepared
                    .classes
                    .iter()
                    .position(|c| c.function == *function)
                    .ok_or_else(|| {
                        eyre!("required torch function {function:x} outside vocabulary")
                    })?;
                let lit = program
                    .def_lit("SearchSource", &[IValue::sym(&prepared.class_names[class])])
                    .ok_or_else(|| {
                        eyre!("required torch function needs SearchSource in the model")
                    })?;
                program.add_clause(&[lit], "필수 논리 토치 관측");
            }

            Ok(())
        };
        let stage_sources = config.tuning.logical_stage_budget.is_some()
            && (!config.tuning.stage_input_cases || config.tuning.project_port_rows);
        if !stage_sources {
            require_sources(&mut program)?;
        }
        if let Some(mask) = config.tuning.case_cegis {
            encoding.case_gates = (0..prepared.cases)
                .map(|r| program.var_lit("CaseGate", &[r.into()])
                    .ok_or_else(|| eyre!("model lacks a case gate for row {r}")))
                .collect::<eyre::Result<_>>()?;
            for (row, &gate) in encoding.case_gates.iter().enumerate() {
                if mask & (1 << row) != 0 {
                    program.add_clause(&[gate], "CEGIS 초기 입력 경우 활성화");
                }
            }
        }
        if config.tuning.stage_input_cases {
            // Greedily separate as many vocabulary pairs as possible at each step.
            // The final units cover every row, even rows with identical projections.
            let mut mask = config.tuning.starting_port_rows;
            let mut remaining = (0..prepared.cases).collect::<Vec<_>>();
            let mut port_rows = Vec::new();
            if config.tuning.project_port_rows {
                if config.tuning.stage_passive_closure && !config.tuning.raw_port_waveforms {
                    for name in &prepared.class_names {
                        encoding.projected_torches.push(
                            program
                                .def_lit("SearchSource", &[IValue::sym(name)])
                                .ok_or_else(|| eyre!("missing NOR source observation"))?,
                        );
                    }
                }
                port_rows = (0..prepared.cases).map(|_| program.fresh()).collect();
                if config.tuning.project_electrical_rows {
                    encoding.projected_electrical_gates = (0..prepared.cases)
                        .map(|r| program.var_lit("CaseGate", &[r.into()])
                            .ok_or_else(|| eyre!("model lacks an electrical gate for row {r}")))
                        .collect::<eyre::Result<_>>()?;
                }
                for (row, &gate) in port_rows.iter().enumerate() {
                    if mask & (1 << row) != 0 {
                        program
                            .add_clause(&[gate], "초기 입력 행의 출력 조건을 모든 단계에서 유지");
                    }
                }
                if config.tuning.incremental_port_bits {
                    encoding.port_row_bits = vec![Vec::new(); prepared.cases];
                }
                let mut previous_choices: Vec<(u64, Vec<i32>)> = Vec::new();
                let supports: Vec<_> = encoding
                    .classes
                    .iter()
                    .map(|c| super::port_functions::input_support(c.function, prepared.cases))
                    .collect();
                for o in &prepared.observations {
                    let required_support = if config.tuning.project_port_support {
                        supports[o.class]
                    } else {
                        0
                    };
                    let mut bits = port_rows.clone();
                    if config.tuning.incremental_port_bits {
                        for (r, &row) in port_rows.iter().enumerate() {
                            bits[r] = program.fresh();
                            encoding.port_row_bits[r].push(bits[r]);
                            program.add_clause(
                                &[-row, bits[r]],
                                "완전한 입력 행은 일곱 출력 비트를 모두 검사",
                            );
                        }
                    }
                    for (&bit, &electrical) in bits.iter().zip(&encoding.projected_electrical_gates) {
                        program.add_clause(&[-bit, electrical], "출력 비트에 필요한 모든 전기 연결을 해당 입력 행에서 검사");
                    }
                    let mut admissible = Vec::new();
                    for site in encoding
                        .output_sites
                        .iter()
                        .filter(|site| site.name == o.name)
                    {
                        let c = site.cell;
                        let mut kinds = encoding.torch[c].to_vec();
                        if config.driving_outputs.contains(&o.name) {
                            for (i, dir) in CARDINALS.iter().enumerate() {
                                if geometry.step(c, dir.inverse()).is_none() {
                                    kinds.push(encoding.repeater[c][i]);
                                }
                            }
                        } else if o.solid {
                            kinds = vec![encoding.solid[c]];
                        } else {
                            kinds.push(encoding.dust[c]);
                            kinds.extend_from_slice(&encoding.repeater[c]);
                        }
                        admissible.push((c, program.any_literal(&kinds)));
                    }
                    if config.tuning.raw_port_waveforms {
                        let wave = super::port_functions::encode_waveform(
                            &mut program, &encoding, &admissible, &bits, o.function,
                            required_support, &config.tuning,
                        );
                        encoding.port_waveforms.push(wave);
                        encoding.projected_ports.push((o.name.clone(), Vec::new()));
                        continue;
                    }
                    let mut options = Vec::new();
                    let mut any = Vec::new();
                    let full = u64::MAX >> (64 - prepared.cases);
                    for (k, class) in encoding.classes.iter().enumerate() {
                        let agreement = !(o.function ^ class.function) & full;
                        if required_support & !supports[k] != 0 {
                            // All final realizations satisfy this test. Keep the original
                            // indices for the source-recipe and distinct-port constraints.
                            options.push(super::encode::PortFunction {
                                eligible: -1,
                                agreement,
                                sites: Vec::new(),
                            });
                            any.push(-1);
                            continue;
                        }
                        let sites = admissible
                            .iter()
                            .map(|&(c, kind)| {
                                (c, program.all_literal(&[kind, encoding.class_lits[c][k]]))
                            })
                            .collect::<Vec<_>>();
                        let available = program
                            .any_literal(&sites.iter().map(|(_, lit)| *lit).collect::<Vec<_>>());
                        let mut compatible = vec![available];
                        compatible.extend(
                            bits.iter()
                                .enumerate()
                                .filter(|(i, _)| agreement & (1 << i) == 0)
                                .map(|(_, &row)| -row),
                        );
                        let matches = if config
                            .tuning
                            .port_error_limit
                            .is_some_and(|n| (full ^ agreement).count_ones() as usize > n)
                        {
                            -1
                        } else {
                            program.all_literal(&compatible)
                        };
                        let eligible = if config.tuning.distinct_port_functions && matches != -1 {
                            let selected = program.fresh();
                            program.add_clause(
                                &[-selected, matches],
                                "출력 함수는 선택한 실제 신호에서 관측",
                            );
                            for (target, ports) in &previous_choices {
                                if *target != o.function {
                                    program.add_clause(
                                        &[-selected, -ports[k]],
                                        "서로 다른 출력 함수에 독립적인 신호가 필요",
                                    );
                                }
                            }
                            selected
                        } else {
                            matches
                        };
                        any.push(eligible);
                        options.push(super::encode::PortFunction {
                            eligible,
                            agreement,
                            sites,
                        });
                    }
                    program
                        .add_clause(&any, "검사한 모든 행이 맞는 함수를 실제 출력 위치에서 관측");
                    if config.tuning.distinct_port_functions {
                        previous_choices.push((o.function, any));
                    }
                    encoding.projected_ports.push((o.name.clone(), options));
                }
                let alternatives = encoding
                    .projected_ports
                    .iter()
                    .flat_map(|(_, opts)| {
                        opts.iter()
                            .filter(|o| o.eligible != -1)
                            .map(|o| o.agreement)
                    })
                    .filter(|agreement| mask & !agreement == 0);
                let basis = if config.tuning.raw_port_waveforms {
                    // An omitted row can differ even when all named functions agree.
                    u64::MAX >> (64 - prepared.cases)
                } else {
                    super::port_functions::distinguishing_rows(prepared.cases, alternatives, config.seed)
                };
                remaining.retain(|&r| basis & !mask & (1 << r) != 0);
                encoding.distinguishing_rows = remaining.clone();
                if let Some(row) = config.tuning.next_port_row {
                    ensure!(
                        row < prepared.cases,
                        "next port row exceeds the truth table"
                    );
                    if mask & (1 << row) == 0 && !remaining.contains(&row) {
                        remaining.push(row);
                    }
                }
                tracing::info!(initial_mask=mask,additional_rows=?remaining, "public functions distinguished over the complete signal vocabulary");
            }
            encoding.mandatory_suffix = Some(program.literals().len());
            let row_cost = config.tuning.easy_port_rows.then(|| {
                super::port_functions::RowCost::new(
                    prepared.cases,
                    prepared.observations.iter().map(|o| o.function).collect(),
                )
            });
            while !remaining.is_empty() {
                let score = |case: usize| {
                    let mut counts = std::collections::BTreeMap::<u64, [usize; 2]>::new();
                    for class in &prepared.classes {
                        counts.entry(class.function & mask).or_default()
                            [((class.function >> case) & 1) as usize] += 1;
                    }
                    let vocab = counts
                        .values()
                        .map(|counts| counts[0] * counts[1])
                        .sum::<usize>();
                    if !config.tuning.stage_reachability {
                        return (0, vocab);
                    }
                    // First distinguish the public functions from one another
                    // and constant-off/-on. A blank display alone carries
                    // little information about where its seven wires go.
                    let mut ports = std::collections::BTreeMap::<u64, [usize; 2]>::new();
                    for f in prepared
                        .observations
                        .iter()
                        .map(|o| o.function)
                        .chain([0, u64::MAX])
                    {
                        ports.entry(f & mask).or_default()[((f >> case) & 1) as usize] += 1;
                    }
                    (
                        ports
                            .values()
                            .map(|counts| counts[0] * counts[1])
                            .sum::<usize>(),
                        vocab,
                    )
                };
                let index = (0..remaining.len())
                    .max_by_key(|&i| {
                        (
                            config.tuning.next_port_row == Some(remaining[i]),
                            row_cost.as_ref().map(|c| {
                                std::cmp::Reverse(c.estimate(mask | (1 << remaining[i])))
                            }),
                            score(remaining[i]),
                        )
                    })
                    .unwrap();
                let case = remaining.remove(index);
                mask |= 1u64 << case;
                let lit = if config.tuning.project_port_rows {
                    port_rows[case]
                } else {
                    program
                        .var_lit("CaseGate", &[case.into()])
                        .ok_or_else(|| eyre!("model lacks a case gate for row {case}"))?
                };
                encoding
                    .logical_stages
                    .push((format!("case_{case}"), lit, Some(case)));
                encoding.source_choices.push(lit);
                program.add_clause(&[lit], "필수 진리표 행");
            }
            if config.tuning.project_port_rows {
                for o in &prepared.observations {
                    let sites = encoding
                        .output_sites
                        .iter()
                        .filter(|s| s.name == o.name)
                        .map(|s| s.lit)
                        .collect::<Vec<_>>();
                    program.add_clause(&sites, "필수 출력 관측");
                }
            }
            if config.tuning.focus_port_functions {
                ensure!(
                    config.tuning.project_port_rows && config.tuning.incremental_port_bits,
                    "focus requires projected individual port bits"
                );
                encoding.logical_stages.clear();
                let cones = ordered_output_cones(netlist, &netlist.topological_order());
                for (name, _) in cones {
                    let o = encoding
                        .projected_ports
                        .iter()
                        .position(|(n, _)| n == &name)
                        .unwrap();
                    let options = &encoding.projected_ports[o].1;
                    let basis = super::port_functions::distinguishing_rows(
                        prepared.cases,
                        options
                            .iter()
                            .filter(|o| o.eligible != -1)
                            .map(|o| o.agreement),
                        config.seed,
                    );
                    let mut pending = if config.tuning.raw_port_waveforms {
                        (u64::MAX >> (64 - prepared.cases)) & !config.tuning.starting_port_rows
                    } else { basis };
                    let mut seen = 0u64;
                    while pending != 0 {
                        let row = (0..prepared.cases)
                            .filter(|&r| pending & (1 << r) != 0)
                            .max_by_key(|&r| {
                                options
                                    .iter()
                                    .filter(|o| {
                                        o.eligible != -1
                                            && seen & !o.agreement == 0
                                            && o.agreement & (1 << r) == 0
                                    })
                                    .count()
                            })
                            .unwrap();
                        seen |= 1 << row;
                        pending ^= 1 << row;
                        let lit = encoding.port_row_bits[row][o];
                        encoding.port_milestones.insert(lit, o);
                        encoding
                            .logical_stages
                            .push((format!("{name}[{row}]"), lit, Some(row)));
                    }
                }
            }
        } else if config.tuning.logical_stage_budget.is_some() {
            for name in &prepared.class_names {
                encoding.source_choices.push(
                    program
                        .def_lit("SearchSource", &[IValue::sym(name)])
                        .ok_or_else(|| eyre!("model lacks SearchSource for staged search"))?,
                );
            }
            let values = netlist.net_values();
            let mut depth = vec![0; netlist.nets.len()];
            let mut order = netlist.topological_order();
            for &n in &order {
                let parents = &netlist.nets[n].gate_inputs;
                depth[n] = parents.iter().map(|&p| depth[p] + 1).max().unwrap_or(0);
            }
            let cones = ordered_output_cones(netlist, &order);
            let mut port_goals = std::collections::BTreeMap::new();
            for (name, gates) in &cones {
                let sites = encoding
                    .output_sites
                    .iter()
                    .filter(|site| site.name == *name)
                    .map(|site| site.lit)
                    .collect::<Vec<_>>();
                let port = program.any_literal(&sites);
                port_goals.insert(name.clone(), port);
                if config.tuning.stage_output_cones {
                    let allowed = gates
                        .iter()
                        .filter_map(|&n| {
                            let f = net_function(&values, n);
                            prepared
                                .classes
                                .iter()
                                .position(|c| c.function == f)
                                .map(|k| encoding.source_choices[k])
                        })
                        .collect();
                    encoding.cone_sources.insert(port, allowed);
                    encoding.logical_stages.push((name.clone(), port, None));
                }
            }
            if config.tuning.stage_output_cones {
                ensure!(
                    netlist.state.is_empty() && config.tuning.stage_reachability,
                    "public port milestones require combinational physical verification"
                );
                order.clear();
            } else if config.tuning.stage_reachability {
                order = cones.into_iter().flat_map(|(name, mut gates)| {
                    if !encoding.graph_stage_paths.is_empty() {
                        if let Some((_, output)) = netlist.outputs.iter().find(|(key, _)| *key == name) {
                            if netlist.nets[*output].driver == super::NetDriver::Or {
                                gates.push(*output);
                            }
                        }
                    }
                    gates
                }).collect();
            } else {
                order.sort_by_key(|&n| (depth[n], netlist.nets[n].gate_inputs.len(), n));
            }
            let mut seen = std::collections::BTreeSet::new();
            for n in order {
                if netlist.nets[n].driver == super::NetDriver::Or && !encoding.graph_stage_paths.is_empty() {
                    for (name, _) in netlist.outputs.iter().filter(|(_, output)| *output == n) {
                        let goal = port_goals[name];
                        encoding.stage_ports.insert(goal, vec![goal]);
                        encoding.logical_stages.push((name.clone(), goal, None));
                    }
                    continue;
                }
                if netlist.nets[n].driver != super::NetDriver::Gate {
                    continue;
                }
                let function = net_function(&values, n);
                let Some(class) = prepared.classes.iter().position(|c| c.function == function)
                else {
                    continue;
                };
                if !seen.insert(class) {
                    continue;
                }
                let lit = encoding.source_choices[class];
                if config.tuning.stage_passive_joins && netlist.nets[n].gate_inputs.len() > 1 {
                    let mut parents = netlist.nets[n].gate_inputs.clone();
                    parents.sort_by_key(|&p| std::cmp::Reverse(depth[p]));
                    let mut union = 0u64;
                    let mut joins = Vec::new();
                    for (i, &parent) in parents.iter().enumerate() {
                        union |= net_function(&values, parent);
                        if i == 0 {
                            continue;
                        }
                        let Some(k) = encoding.classes.iter().position(|g| g.function == union)
                        else {
                            continue;
                        };
                        let sites = encoding
                            .class_lits
                            .iter()
                            .enumerate()
                            .map(|(c, ls)| {
                                let mut block = encoding.solid[c];
                                if i + 1 < parents.len() {
                                    let mut kinds = encoding.repeater[c].to_vec();
                                    kinds.extend([encoding.dust[c], block]);
                                    block = program.any_literal(&kinds);
                                }
                                program.all_literal(&[block, ls[k]])
                            })
                            .collect::<Vec<_>>();
                        joins.push(program.any_literal(&sites));
                    }
                    encoding.staged_joins.insert(lit, joins);
                }
                let ports = netlist
                    .outputs
                    .iter()
                    .filter(|(_, out)| net_function(&values, *out) == function)
                    .map(|(name, _)| port_goals[name])
                    .collect::<Vec<_>>();
                encoding.stage_ports.insert(lit, ports);
                encoding
                    .logical_stages
                    .push((netlist.nets[n].name.clone(), lit, None));
            }
            encoding.mandatory_suffix = Some(program.literals().len());
            for o in &prepared.observations {
                let sites = encoding
                    .output_sites
                    .iter()
                    .filter(|site| site.name == o.name)
                    .map(|site| site.lit)
                    .collect::<Vec<_>>();
                program.add_clause(&sites, "필수 출력 관측");
            }
        }

        if stage_sources {
            require_sources(&mut program)?;
        }
        if config.tuning.refine_torch_functions {
            for (k, function) in encoding.classes.iter().enumerate() {
                let start = program.literals().len();
                if function.function != 0 {
                    for (cell, torches) in encoding.torch.iter().enumerate() {
                        for (&torch, attach) in torches.iter().zip(TORCH_ATTACH) {
                            if torch == -1 {
                                continue;
                            }
                            if let Some(base) = geometry.step(cell, attach) {
                                let complement = function
                                    .complement
                                    .map_or(-1, |j| encoding.class_lits[base][j]);
                                program.add_clause(
                                    &[-torch, -encoding.class_lits[cell][k], complement],
                                    "토치 신호의 보수는 받침의 신호",
                                );
                            }
                        }
                    }
                }
                encoding
                    .inversion_groups
                    .push(start..program.literals().len());
            }
        }
        if config.tuning.proven_pruning.any() {
            // Lean-proven implied clauses (proven_pruning.rs); each is
            // emitted only in the modes where its `…_preserving` theorem holds.
            let staged_cases = config.tuning.stage_input_cases
                && (!config.tuning.project_port_rows || config.tuning.project_electrical_rows);
            let modes = super::proven_pruning::Modes::of(config, &encoding, staged_cases);
            let geometry = encoding.geometry;
            let given = (0..geometry.len())
                .map(|c| config.given_signals.contains_key(&geometry.position(c)))
                .collect::<Vec<_>>();
            let contrib = encoding
                .relations
                .iter()
                .map(|e| {
                    let from = match e.source_kind {
                        SourceKind::Dust => "FromDust",
                        SourceKind::Torch => "FromTorch",
                        SourceKind::Repeater => "FromRepeater",
                        SourceKind::Solid => "FromSolid",
                        SourceKind::Switch => "FromSwitch",
                    };
                    let to = match e.sink_kind {
                        SinkKind::Dust => "DustSink",
                        SinkKind::Repeater => "RepeaterSink",
                        SinkKind::Solid => "SolidSink",
                    };
                    let key = [
                        cell_value(&geometry, e.source),
                        cell_value(&geometry, e.sink),
                        IValue::sym(from),
                        IValue::sym(to),
                    ];
                    program.var_lit("Contrib", &key).unwrap_or(-1)
                })
                .collect::<Vec<_>>();
            encoding.proven_clauses = super::proven_pruning::encode(
                config.tuning.proven_pruning,
                modes,
                &given,
                &contrib,
                &encoding,
                &mut program,
            );
        }
        if config.tuning.dominance.any() {
            // Optimality-preserving constraints (dominance.rs): they remove
            // layouts, each dominated by a kept one with no more blocks.
            encoding.dominance_clauses = super::dominance::encode(
                config.tuning.dominance,
                config,
                netlist,
                &encoding,
                &mut program,
            );
        }
        if config.tuning.class_cnf {
            // Class-level layer (class_cnf.rs): implied node and cost links.
            encoding.class_cnf = super::class_cnf::encode(netlist, config, &encoding, &mut program);
        }
        let mut total = 0;
        encoding.sections = program
            .rule_clause_counts()
            .into_iter()
            .map(|(rule, clauses)| {
                total += clauses;
                (rule, program.num_vars(), total)
            })
            .collect();
        encoding.cnf = Cnf::from_literals(
            program.num_vars(),
            program.literals().to_vec(),
            program.clause_count(),
        );
        encoding.program = Some(Box::new(program));
        Ok(encoding)
    }
}

/// Add every vocabulary member expressible as a passive union of the sources.
fn passive_closure(classes: &[SignalClass], sources: u64) -> u64 {
    let mut available = sources;
    for (i, target) in classes.iter().enumerate() {
        if sources & (1 << i) != 0 {
            continue;
        }
        let union = classes
            .iter()
            .enumerate()
            .filter(|(j, src)| sources & (1 << j) != 0 && src.function & !target.function == 0)
            .fold(0, |bits, (_, src)| bits | src.function);
        if union == target.function {
            available |= 1 << i;
        }
    }
    // Unions of unions introduce no new bits beyond those of their operands.
    available
}

pub(super) fn necessary_torches(
    netlist: &NorNetlist,
    config: &ExactPlacerConfig,
) -> eyre::Result<std::collections::BTreeSet<u64>> {
    ensure!(
        netlist.state.is_empty()
            && config.carry.is_none()
            && config.given_signals.is_empty()
            && !config.relax_soundness,
        "source closure requires a combinational circuit with ordinary inputs and electrical rules"
    );
    let p = Prepared::new(netlist, config)?;
    ensure!(
        p.classes.len() <= MAX_BOUND_CLASSES,
        "source closure needs at most {MAX_BOUND_CLASSES} classes"
    );
    let targets = p
        .observations
        .iter()
        .fold(0u64, |set, o| set | 1 << o.class);
    let primary = p
        .present_classes
        .iter()
        .fold(1u64, |mask, &i| mask | 1 << i);
    let base = passive_closure(&p.classes, primary);
    let mut required = std::collections::BTreeSet::new();
    for (excluded, class) in p.classes.iter().enumerate() {
        if base & (1 << excluded) != 0 || class.complement.is_none() {
            continue;
        }
        let mut available = base;
        loop {
            let mut next = available;
            for (i, c) in p.classes.iter().enumerate() {
                if i != excluded && c.complement.is_some_and(|j| available & (1 << j) != 0) {
                    next |= 1 << i;
                }
            }
            next = passive_closure(&p.classes, next);
            if next & targets == targets {
                break;
            }
            if next == available {
                required.insert(class.function);
                break;
            }
            available = next;
        }
    }
    Ok(required)
}

/// A lower bound on the torches any layout needs to produce `targets` from
/// the `inputs` classes. Every cell carries a vocabulary class, so a solid
/// carries an OR of available classes only when that OR is itself a class,
/// and a torch carries the complement of its support's class: a torch is a
/// NOR gate over vocabulary functions. Breadth-first search over sets of
/// available classes finds the fewest torches; if it would visit more than
/// `max_states` sets, the depth reached so far is returned (still a bound).
pub(super) fn min_torches(
    classes: &[SignalClass],
    inputs: &[usize],
    targets: &[usize],
    max_states: usize,
) -> usize {
    if classes.len() > MAX_BOUND_CLASSES {
        return 0;
    }
    let goal = targets.iter().fold(0u64, |set, &class| set | 1 << class);
    let close = |set| passive_closure(classes, set);
    let start = close(inputs.iter().fold(1u64, |set, &class| set | 1 << class));
    if start & goal == goal {
        return 0;
    }
    let mut seen = std::collections::HashSet::from([start]);
    let mut layer = vec![start];
    for depth in 1.. {
        let mut next = Vec::new();
        for &set in &layer {
            for (index, class) in classes.iter().enumerate().skip(1) {
                let Some(complement) = class.complement else {
                    continue;
                };
                if set & 1 << index == 0 || set & 1 << complement != 0 {
                    continue;
                }
                let grown = close(set | 1 << complement);
                if grown & goal == goal {
                    return depth;
                }
                if seen.insert(grown) {
                    next.push(grown);
                }
            }
            if seen.len() > max_states {
                return depth;
            }
        }
        if next.is_empty() {
            return depth;
        }
        layer = next;
    }
    unreachable!()
}
