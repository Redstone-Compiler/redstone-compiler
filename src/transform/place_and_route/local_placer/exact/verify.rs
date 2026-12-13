//! Decode solver models and diagnose them using the shared physical verifier.

use std::collections::BTreeMap;

pub use super::super::shared::verify::ExactVerificationFailure;
pub(super) use super::super::shared::verify::{
    build_world, case_inputs, net_expression_with, rcell_document, settle_case,
    settled_sequential_world, settled_world, to_rcell, verify, verify_combinational_rows,
};
#[allow(unused_imports)]
pub(super) use super::super::shared::verify::{net_expression, SequentialPlan};
use super::super::shared::verify::{
    verify_rows, Decoded as PhysicalLayout, SimulationConfig, SimulationLimits,
};
use super::encode::{CellKind, Encoding, CARDINALS, TORCH_ATTACH};
use super::netlist::{NetDriver, NorNetlist};
use super::solver::SatSolver;
use super::ExactTuning;
use crate::world::position::{DimSize, Position};
use crate::world::{World, World3D};

/// The physical verifier never receives the literals used for blocking clauses.
#[derive(Clone, Debug)]
pub(super) struct Decoded {
    pub(super) physical: PhysicalLayout,
    pub(super) kind_lits: Vec<i32>,
}

impl std::ops::Deref for Decoded {
    type Target = PhysicalLayout;
    fn deref(&self) -> &PhysicalLayout {
        &self.physical
    }
}

impl std::ops::DerefMut for Decoded {
    fn deref_mut(&mut self) -> &mut PhysicalLayout {
        &mut self.physical
    }
}

impl SimulationConfig for ExactTuning {
    fn simulation_limits(&self) -> SimulationLimits {
        SimulationLimits {
            sim_max_cycles: self.sim_max_cycles,
            sim_max_events: self.sim_max_events,
        }
    }
}

/// Kind is exactly-one, so Air needs no further queries and a selected
/// non-Air option ends the scan. Avoid allocating a candidate list per cell.
pub(super) fn decode_kinds(encoding: &Encoding, solver: &SatSolver) -> (Vec<CellKind>, Vec<i32>) {
    let cells = encoding.geometry.len();
    let mut kinds = Vec::with_capacity(cells);
    let mut kind_lits = Vec::with_capacity(cells);
    for cell in 0..cells {
        let air = (CellKind::Air, encoding.air[cell]);
        let chosen =
            if solver.value(air.1) {
                air
            } else {
                [
                    (CellKind::Solid, encoding.solid[cell]),
                    (CellKind::Dust, encoding.dust[cell]),
                ]
                .into_iter()
                .chain(
                    TORCH_ATTACH
                        .into_iter()
                        .enumerate()
                        .map(|(i, attach)| (CellKind::Torch(attach), encoding.torch[cell][i])),
                )
                .chain(CARDINALS.into_iter().enumerate().map(|(i, direction)| {
                    (CellKind::Repeater(direction), encoding.repeater[cell][i])
                }))
                .chain(
                    encoding
                        .switches
                        .iter()
                        .filter(|site| site.cell == cell)
                        .map(|site| (CellKind::Switch(site.attach), site.lit)),
                )
                .find(|&(_, lit)| !encoding.cnf.is_false(lit) && solver.value(lit))
                .unwrap_or(air)
            };
        kinds.push(chosen.0);
        kind_lits.push(chosen.1);
    }
    (kinds, kind_lits)
}

pub(super) fn decode(encoding: &Encoding, solver: &SatSolver, netlist: &NorNetlist) -> Decoded {
    let geometry = encoding.geometry;
    let (kinds, kind_lits) = decode_kinds(encoding, solver);
    let classes = (0..geometry.len())
        .map(|cell| {
            encoding.class_lits[cell]
                .iter()
                .position(|&lit| solver.value(lit))
        })
        .collect::<Vec<_>>();
    let functions: Vec<Option<u64>> = classes
        .iter()
        .enumerate()
        .map(|(cell, class)| {
            if encoding.raw_truth_bits && kinds[cell] != CellKind::Air {
                Some(
                    encoding.values[cell]
                        .iter()
                        .enumerate()
                        .fold(0, |mask, (row, &lit)| {
                            mask | (u64::from(solver.value(lit)) << row)
                        }),
                )
            } else {
                class.map(|k| encoding.classes[k].function)
            }
        })
        .collect();
    let class_names = classes
        .iter()
        .map(|class| class.map(|class| encoding.classes[class].name.clone()))
        .collect();
    let inputs = encoding
        .switches
        .iter()
        .filter(|site| solver.value(site.lit))
        .map(|site| {
            let NetDriver::Input(name) = &netlist.nets[site.net].driver else {
                unreachable!("switches drive input nets")
            };
            (name.clone(), geometry.position(site.cell))
        })
        .collect();
    let mut outputs = BTreeMap::new();
    for site in &encoding.output_sites {
        if solver.value(site.lit) {
            outputs
                .entry(site.name.clone())
                .or_insert(geometry.position(site.cell));
        }
    }
    // Several sites can satisfy the original Observe predicate. In a raw
    // port model the SAT certificate identifies the one that was tested.
    for ((name, _), wave) in encoding
        .projected_ports
        .iter()
        .zip(&encoding.port_waveforms)
    {
        if let Some(&(cell, _)) = wave.sites.iter().find(|(_, lit)| solver.value(*lit)) {
            outputs.insert(name.clone(), geometry.position(cell));
        }
    }
    let mut observed = encoding.observed.clone();
    for (name, target) in &mut observed {
        if let Some(&care) = encoding.output_care.get(name) {
            if let Some(p) = outputs.get(name) {
                let physical = functions[geometry.index(*p)].unwrap_or(0);
                *target = (*target & care) | (physical & !care);
            }
        }
    }
    Decoded {
        physical: PhysicalLayout {
            kinds,
            functions,
            class_names,
            inputs,
            outputs: outputs.into_iter().collect(),
            observed,
        },
        kind_lits,
    }
}

/// Complete a partial raw model with the real circuit's settled behavior.
/// No unconstrained SAT value becomes an exported signal or expectation.
pub(super) fn verify_candidate(
    encoding: &Encoding,
    netlist: &NorNetlist,
    decoded: &mut Decoded,
    world: &World3D,
    tuning: &ExactTuning,
) -> Result<(), ExactVerificationFailure> {
    if encoding.electrical_rows == u64::MAX {
        return verify(netlist, decoded, world, tuning);
    }
    verify_rows(
        netlist,
        decoded,
        world,
        tuning,
        encoding.electrical_rows,
        Some(&encoding.output_care),
    )?;
    let physical = World::from(world);
    let decoded = &mut decoded.physical;
    for row in 0..encoding.cases {
        let bit = 1u64 << row;
        let simulation = settle_case(&physical, netlist, decoded, row, tuning)?;
        if encoding.electrical_rows & bit == 0 {
            for (cell, function) in decoded.functions.iter_mut().enumerate() {
                if let Some(mask) = function {
                    let position = encoding.geometry.position(cell);
                    let on = simulation.world()[position].kind.is_powered();
                    *mask = (*mask & !bit) | if on { bit } else { 0 };
                }
            }
        }
        for (name, mask) in &mut decoded.observed {
            let (_, position) = decoded
                .outputs
                .iter()
                .find(|(output, _)| output == name)
                .expect("every required output has a physical observation");
            let on = simulation.world()[*position].kind.is_powered();
            if encoding.output_care[name] & bit != 0 && on != (*mask & bit != 0) {
                return Err(ExactVerificationFailure {
                    message: format!("output {name} wrong on settled case {row}"),
                    position: Some(*position),
                });
            }
            *mask = (*mask & !bit) | if on { bit } else { 0 };
        }
    }
    Ok(())
}

/// Output-only measurements outside the SAT worker's active rows. Keep only
/// a set that passes every ordered transition, including torch burnout checks.
pub(super) fn matching_public_rows(
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &ExactTuning,
    verified: u64,
) -> u64 {
    let physical = World::from(world);
    let observed = decoded.observed.iter().cloned().collect::<BTreeMap<_, _>>();
    let mut extra = verified;
    for row in 0..(1usize << netlist.input_names().len()) {
        if verified & (1 << row) == 0
            && settle_case(&physical, netlist, decoded, row, tuning).is_ok_and(|sim| {
                decoded.outputs.iter().all(|(name, position)| {
                    sim.world()[*position].kind.is_powered() == (observed[name] & (1 << row) != 0)
                })
            })
        {
            extra |= 1 << row;
        }
    }
    if extra == verified {
        return verified;
    }
    let mut ports = decoded.clone();
    ports.functions.fill(None);
    if verify_combinational_rows(netlist, &ports, world, tuning, extra).is_ok() {
        return extra;
    }
    // Preserve transition-compatible additions even if one of the other
    // statically matching extras fails when reached from an earlier row.
    let mut kept = verified;
    for row in 0..(1usize << netlist.input_names().len()) {
        let bit = 1 << row;
        if extra & bit != 0
            && kept & bit == 0
            && verify_combinational_rows(netlist, &ports, world, tuning, kept | bit).is_ok()
        {
            kept |= bit;
        }
    }
    kept
}

/// Writes a simulator-rejected layout as an RCELL file whose header comments
/// give the reason and the signal the model assigned to every element
/// (diagnostics: `EXACT_DUMP_REJECTIONS=<dir>`).
pub(super) fn dump_rejection(
    directory: &str,
    netlist: &NorNetlist,
    dim: DimSize,
    decoded: &Decoded,
    failure: &ExactVerificationFailure,
    diagnosis: &str,
) {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let index = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut text = format!(
        "// rejected: {}\n// at: {:?}\n{diagnosis}// model signals (function bits by case):\n",
        failure.message, failure.position
    );
    for (cell, kind) in decoded.kinds.iter().enumerate() {
        if matches!(kind, CellKind::Air) {
            continue;
        }
        let position = Position(cell % dim.0, (cell / dim.0) % dim.1, cell / (dim.0 * dim.1));
        let name = decoded.class_names[cell].as_deref().unwrap_or("-");
        let function = decoded.functions[cell].map_or(String::from("-"), |f| format!("{f:b}"));
        text += &format!("//   {position:?} {kind:?} {name} {function}\n");
    }
    text += &to_rcell("rejected", dim, netlist, decoded).to_string();
    let path = std::path::Path::new(directory).join(format!("{index:04}.rcell"));
    let _ = std::fs::create_dir_all(directory);
    let _ = std::fs::write(path, text);
}

/// Localizes a model/simulator disagreement: per input case, the cells whose
/// simulated power differs from the model while every model source of the
/// cell (active relations, or a torch's support) agrees. Those are the places
/// where the model's local physics is wrong.
pub(super) fn diagnose(
    encoding: &Encoding,
    solver: &SatSolver,
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &ExactTuning,
) -> String {
    let geometry = encoding.geometry;
    let world = World::from(world);
    let active = encoding
        .relations
        .iter()
        .filter(|relation| solver.value(relation.lit))
        .collect::<Vec<_>>();
    let model = |cell: usize, case: usize| decoded.functions[cell].map(|f| f & (1 << case) != 0);
    let mut out = String::new();
    for case in 0..encoding.cases {
        let simulator = match settle_case(&world, netlist, decoded, case, tuning) {
            Ok(simulator) => simulator,
            Err(error) => {
                out += &format!("// diagnose case {case}: {}\n", error.message);
                continue;
            }
        };
        let actual = |cell: usize| simulator.world()[geometry.position(cell)].kind.is_powered();
        for cell in 0..geometry.len() {
            let Some(expected) = model(cell, case) else {
                continue;
            };
            if matches!(decoded.kinds[cell], CellKind::Switch(_)) || actual(cell) == expected {
                continue;
            }
            let mut sources = active
                .iter()
                .filter(|relation| relation.sink == cell)
                .map(|relation| {
                    (
                        relation.source,
                        format!("{:?}->{:?}", relation.source_kind, relation.sink_kind),
                    )
                })
                .collect::<Vec<_>>();
            if let CellKind::Torch(attach) = decoded.kinds[cell] {
                if let Some(support) = geometry.step(cell, attach) {
                    sources.push((support, "support".to_owned()));
                }
            }
            let agree = sources
                .iter()
                .all(|&(source, _)| model(source, case).is_none_or(|m| m == actual(source)));
            if !agree {
                continue;
            }
            let describe = sources
                .iter()
                .map(|(source, how)| {
                    format!(
                        "{:?} {:?} {how} model={:?} sim={}",
                        geometry.position(*source),
                        decoded.kinds[*source],
                        model(*source, case),
                        actual(*source)
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            out += &format!(
                "// ROOT case {case}: {:?} {:?} model={expected} sim={} <- [{describe}]\n",
                geometry.position(cell),
                decoded.kinds[cell],
                actual(cell)
            );
        }
    }
    out
}
