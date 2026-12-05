//! Decoding solver models into worlds and checking them with the simulator.

use std::collections::BTreeMap;

use super::encode::{CellKind, Encoding, CARDINALS, TORCH_ATTACH};
use super::netlist::{NetDriver, NorNetlist};
use super::solver::SatSolver;
use super::ExactTuning;
use crate::physical_cell::{
    AutoSupport, AxisDirection, CellExpectation, CellGlyph, CellInput, CellOutput, CellPlane,
    PhysicalCellDocument, PlaneAxes,
};
use crate::transform::place_and_route::placed_node::PlacedNode;
use crate::world::block::{Block, BlockKind, Direction};
use crate::world::position::{DimSize, Position};
use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use crate::world::{World, World3D};

#[derive(Debug, Clone)]
pub(super) struct Decoded {
    pub(super) kinds: Vec<CellKind>,
    /// Signal function (bit per input case) of every powered cell.
    pub(super) functions: Vec<Option<u64>>,
    pub(super) class_names: Vec<Option<String>>,
    pub(super) inputs: Vec<(String, Position)>,
    pub(super) outputs: Vec<(String, Position)>,
    /// Function (bit per case) required at each observation name.
    pub(super) observed: Vec<(String, u64)>,
    /// Literals that describe the block choice; their negation blocks this layout.
    pub(super) kind_lits: Vec<i32>,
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
    for ((name, _), wave) in encoding.projected_ports.iter().zip(&encoding.port_waveforms) {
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
        kinds,
        functions,
        class_names,
        inputs,
        outputs: outputs.into_iter().collect(),
        observed,
        kind_lits,
    }
}

pub(super) fn build_world(dim: DimSize, kinds: &[CellKind]) -> World3D {
    let mut world = World3D::new(dim);
    for (index, kind) in kinds.iter().enumerate() {
        let x = index % dim.0;
        let y = (index / dim.0) % dim.1;
        let z = index / (dim.0 * dim.1);
        let position = Position(x, y, z);
        world[position] = match *kind {
            CellKind::Air => continue,
            CellKind::Solid => PlacedNode::new_cobble(position).block,
            CellKind::Dust => PlacedNode::new_redstone(position).block,
            CellKind::Torch(attach) => Block {
                kind: BlockKind::Torch { is_on: true },
                direction: attach,
            },
            CellKind::Repeater(direction) => PlacedNode::new_repeater(position, direction).block,
            CellKind::Switch(attach) => Block {
                kind: BlockKind::Switch { is_on: false },
                direction: attach,
            },
        };
    }
    world.initialize_redstone_states();
    world
}

#[derive(Debug, Clone)]
pub struct ExactVerificationFailure {
    pub message: String,
    pub position: Option<Position>,
}

pub(super) fn case_inputs(
    netlist: &NorNetlist,
    inputs: &[(String, Position)],
    case: usize,
) -> Vec<(Position, bool)> {
    let names = netlist.input_names();
    inputs
        .iter()
        .map(|(name, position)| {
            let index = names.iter().position(|n| n == name).unwrap();
            (*position, case & (1 << index) != 0)
        })
        .collect()
}

/// Settles the circuit (start-up toggles do not burn torches out, as for a
/// cell exported with its settled torch states), then drives `case`.
pub(super) fn settle_case(
    world: &World,
    netlist: &NorNetlist,
    decoded: &Decoded,
    case: usize,
    tuning: &ExactTuning,
) -> Result<Simulator, ExactVerificationFailure> {
    let mut simulator = Simulator::from_settled_with_limits_and_trace(
        world,
        tuning.sim_max_cycles,
        tuning.sim_max_events,
        0,
    )
    .map_err(|error| ExactVerificationFailure {
        message: format!("initial simulation failed: {}", error.message()),
        position: None,
    })?;
    simulator
        .drive_inputs_with_limits(
            case_inputs(netlist, &decoded.inputs, case),
            tuning.sim_max_cycles,
            tuning.sim_max_events,
        )
        .map_err(|error| ExactVerificationFailure {
            message: format!("case {case} did not settle: {error}"),
            position: None,
        })?;
    Ok(simulator)
}

/// The settled world with every input off: what an exported cell should
/// store, so that pasting it starts stable.
pub(super) fn settled_world(world: &World3D, tuning: &ExactTuning) -> Option<World3D> {
    let simulator = Simulator::from_settled_with_limits_and_trace(
        &World::from(world),
        tuning.sim_max_cycles,
        tuning.sim_max_events,
        0,
    )
    .ok()?;
    Some(simulator.world().clone())
}

/// Checks every net-labelled element in every input case, then every settled
/// input transition for the public outputs and torch burnout.
pub(super) fn verify(
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &ExactTuning,
) -> Result<(), ExactVerificationFailure> {
    if !netlist.state.is_empty() {
        return verify_sequential(netlist, decoded, world, tuning);
    }
    verify_combinational_rows(netlist, decoded, world, tuning, u64::MAX)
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
    verify_rows(netlist, decoded, world, tuning, encoding.electrical_rows, Some(&encoding.output_care))?;
    let physical = World::from(world);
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
            let (_, position) = decoded.outputs.iter().find(|(output, _)| output == name)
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
        if extra & bit != 0 && kept & bit == 0
            && verify_combinational_rows(netlist, &ports, world, tuning, kept | bit).is_ok()
        {
            kept |= bit;
        }
    }
    kept
}

pub(super) fn verify_combinational_rows(
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &ExactTuning,
    selected: u64,
) -> Result<(), ExactVerificationFailure> {
    verify_rows(netlist, decoded, world, tuning, selected, None)
}

fn verify_rows(
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &ExactTuning,
    selected: u64,
    output_care: Option<&BTreeMap<String, u64>>,
) -> Result<(), ExactVerificationFailure> {
    let case_count = 1usize << netlist.input_names().len();
    let cases = (0..case_count)
        .filter(|k| selected & (1u64 << k) != 0)
        .collect::<Vec<_>>();
    let world = World::from(world);
    let dim = world.size;
    let observed = decoded.observed.iter().cloned().collect::<BTreeMap<_, _>>();

    for &case in &cases {
        let simulator = settle_case(&world, netlist, decoded, case, tuning)?;
        for (cell, function) in decoded.functions.iter().enumerate() {
            let Some(function) = function else {
                continue;
            };
            if !matches!(
                decoded.kinds[cell],
                CellKind::Dust | CellKind::Torch(_) | CellKind::Repeater(_)
            ) {
                continue;
            }
            let position = Position(cell % dim.0, (cell / dim.0) % dim.1, cell / (dim.0 * dim.1));
            let actual = simulator.world()[position].kind.is_powered();
            let expected = function & (1 << case) != 0;
            if actual != expected {
                return Err(ExactVerificationFailure {
                    message: format!(
                        "{:?} carrying {} is {} in case {case}, expected {}",
                        decoded.kinds[cell],
                        decoded.class_names[cell].as_deref().unwrap_or("?"),
                        actual,
                        expected
                    ),
                    position: Some(position),
                });
            }
        }
    }

    for &from in &cases {
        let mut settled = settle_case(&world, netlist, decoded, from, tuning)?;
        settled
            .advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)
            .map_err(|error| ExactVerificationFailure {
                message: format!("idle after case {from} failed: {error}"),
                position: None,
            })?;
        for &to in &cases {
            let mut simulator = settled.clone();
            simulator
                .drive_inputs_with_limits(
                    case_inputs(netlist, &decoded.inputs, to),
                    tuning.sim_max_cycles,
                    tuning.sim_max_events,
                )
                .map_err(|error| ExactVerificationFailure {
                    message: format!("transition {from}->{to} did not settle: {error}"),
                    position: None,
                })?;
            for (name, position) in &decoded.outputs {
                if output_care.and_then(|c| c.get(name)).is_some_and(|m| m & (1 << to) == 0) {
                    continue;
                }
                let actual = simulator.world()[*position].kind.is_powered();
                if actual != (observed[name] & (1 << to) != 0) {
                    return Err(ExactVerificationFailure {
                        message: format!("output {name} wrong after transition {from}->{to}"),
                        position: Some(*position),
                    });
                }
            }
            for (position, block) in simulator.world().iter_block() {
                if block.kind.is_torch() && simulator.is_torch_burned_out(position) {
                    return Err(ExactVerificationFailure {
                        message: format!("torch burned out after transition {from}->{to}"),
                        position: Some(position),
                    });
                }
            }
        }
    }
    Ok(())
}

/// How a sequential netlist moves between its settled cases: the next case
/// for every case and input assignment, and a homing sequence that settles
/// any state into one known case (for driving a cell whose state is not
/// known). Inputs change one at a time, as levers do: releasing both inputs
/// of a set-and-reset latch at once races its two torches.
pub(super) struct SequentialPlan {
    inputs: usize,
    valid: u64,
    /// `next[case][assignment]`: the case after applying `assignment`.
    next: Vec<Vec<Option<usize>>>,
    /// Input assignments that bring every state settled with all inputs off
    /// into one known case.
    pub(super) homing: Vec<usize>,
}

impl SequentialPlan {
    pub(super) fn new(netlist: &NorNetlist) -> Result<Self, String> {
        let inputs = netlist.input_names().len();
        let valid = netlist.valid_cases();
        let cases = 1usize << netlist.case_bits();
        let assignments = 1usize << inputs;
        let input_mask = assignments - 1;
        let next = (0..cases)
            .map(|case| {
                (0..assignments)
                    .map(|assignment| {
                        netlist
                            .next_state(assignment, case >> inputs)
                            .map(|state| assignment | state << inputs)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        // Breadth-first over the set of cases the cell may be in.
        let start = (0..cases)
            .filter(|&case| case & input_mask == 0 && valid & 1 << case != 0)
            .collect::<std::collections::BTreeSet<_>>();
        let mut seen = std::collections::BTreeSet::from([start.clone()]);
        let mut layer = vec![(start, Vec::new())];
        let homing = 'search: loop {
            let mut grown = Vec::new();
            for (set, path) in &layer {
                if set.len() == 1 {
                    break 'search path.clone();
                }
                let current = path.last().copied().unwrap_or(0);
                for assignment in (0..inputs).map(|bit| current ^ 1 << bit) {
                    let moved = set
                        .iter()
                        .map(|&case| next[case][assignment])
                        .collect::<Option<std::collections::BTreeSet<_>>>();
                    let Some(moved) = moved else { continue };
                    if seen.insert(moved.clone()) {
                        let mut path = path.clone();
                        path.push(assignment);
                        grown.push((moved, path));
                    }
                }
            }
            if grown.is_empty() {
                return Err("no input sequence brings the cell into a known state".to_owned());
            }
            layer = grown;
        };
        Ok(Self {
            inputs,
            valid,
            next,
            homing,
        })
    }

    pub(super) fn valid_cases(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.next.len()).filter(|&case| self.valid & 1 << case != 0)
    }

    /// The assignments one input change away from `case`'s.
    pub(super) fn changes(&self, case: usize) -> impl Iterator<Item = usize> {
        let current = case & ((1 << self.inputs) - 1);
        (0..self.inputs).map(move |bit| current ^ 1 << bit)
    }

    pub(super) fn next(&self, case: usize, assignment: usize) -> Option<usize> {
        self.next[case][assignment]
    }
}

/// The cell as it stands in settled `case`: its switches at the case's
/// inputs and every torch lit as the case's state has it. A latch started
/// with every torch lit races its two torches, so a sequential cell starts
/// from one of its settled states instead (as an exported cell stores it).
fn start_in_case(
    world: &World3D,
    netlist: &NorNetlist,
    decoded: &Decoded,
    case: usize,
    tuning: &ExactTuning,
) -> Result<Simulator, ExactVerificationFailure> {
    let mut world = world.clone();
    for (position, on) in case_inputs(netlist, &decoded.inputs, case) {
        world[position].kind = BlockKind::Switch { is_on: on };
    }
    for (cell, kind) in decoded.kinds.iter().enumerate() {
        if let CellKind::Torch(_) = kind {
            let position = Position(
                cell % world.size.0,
                (cell / world.size.0) % world.size.1,
                cell / (world.size.0 * world.size.1),
            );
            let lit = decoded.functions[cell].is_some_and(|function| function & 1 << case != 0);
            world[position].kind = BlockKind::Torch { is_on: lit };
        }
    }
    Simulator::from_preserving_torch_states_with_limits_and_trace(
        &World::from(&world),
        tuning.sim_max_cycles,
        tuning.sim_max_events,
        0,
    )
    .map_err(|error| ExactVerificationFailure {
        message: format!("case {case:b} did not settle: {}", error.message()),
        position: None,
    })
}

/// A sequential cell's world in its first settled case with every input off
/// (state zero where that settles): what an exported latch should store, as
/// settling from scratch would race its torches.
pub(super) fn settled_sequential_world(
    world: &World3D,
    netlist: &NorNetlist,
    decoded: &Decoded,
    tuning: &ExactTuning,
) -> Option<World3D> {
    let inputs = (1usize << netlist.input_names().len()) - 1;
    let valid = netlist.valid_cases();
    let case = (0..64).find(|&case| case & inputs == 0 && valid & 1 << case != 0)?;
    let simulator = start_in_case(world, netlist, decoded, case, tuning).ok()?;
    Some(simulator.world().clone())
}

/// Checks a sequential cell (`NorNetlist::state`). Each settled case is set
/// up as it should stand (`start_in_case`), left to settle, and every
/// net-labelled element checked. Then, from every settled case, each input
/// is flipped, and the outputs and torch burnout are checked against the
/// case the netlist settles in.
fn verify_sequential(
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &ExactTuning,
) -> Result<(), ExactVerificationFailure> {
    let plan = SequentialPlan::new(netlist).map_err(|message| ExactVerificationFailure {
        message,
        position: None,
    })?;
    let dim = world.size;
    let observed = decoded.observed.iter().cloned().collect::<BTreeMap<_, _>>();
    for case in plan.valid_cases() {
        let simulator = start_in_case(world, netlist, decoded, case, tuning)?;
        for (cell, function) in decoded.functions.iter().enumerate() {
            let Some(function) = function else {
                continue;
            };
            if !matches!(
                decoded.kinds[cell],
                CellKind::Dust | CellKind::Torch(_) | CellKind::Repeater(_)
            ) {
                continue;
            }
            let position = Position(cell % dim.0, (cell / dim.0) % dim.1, cell / (dim.0 * dim.1));
            let actual = simulator.world()[position].kind.is_powered();
            let expected = function & (1 << case) != 0;
            if actual != expected {
                return Err(ExactVerificationFailure {
                    message: format!(
                        "{:?} carrying {} is {} in case {case:b}, expected {}",
                        decoded.kinds[cell],
                        decoded.class_names[cell].as_deref().unwrap_or("?"),
                        actual,
                        expected
                    ),
                    position: Some(position),
                });
            }
        }
    }
    for from in plan.valid_cases() {
        for assignment in plan.changes(from) {
            let Some(to) = plan.next(from, assignment) else {
                return Err(ExactVerificationFailure {
                    message: format!("inputs {assignment:b} from case {from:b} never settle"),
                    position: None,
                });
            };
            let mut simulator = start_in_case(world, netlist, decoded, from, tuning)?;
            simulator
                .advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)
                .map_err(|error| ExactVerificationFailure {
                    message: format!("idle in case {from:b} failed: {error}"),
                    position: None,
                })?;
            simulator
                .drive_inputs_with_limits(
                    case_inputs(netlist, &decoded.inputs, assignment),
                    tuning.sim_max_cycles,
                    tuning.sim_max_events,
                )
                .map_err(|error| ExactVerificationFailure {
                    message: format!("{from:b} -> {to:b} did not settle: {error}"),
                    position: None,
                })?;
            for (name, position) in &decoded.outputs {
                let actual = simulator.world()[*position].kind.is_powered();
                if actual != (observed[name] & (1 << to) != 0) {
                    return Err(ExactVerificationFailure {
                        message: format!("output {name} wrong after {from:b} -> {to:b}"),
                        position: Some(*position),
                    });
                }
            }
            for (position, block) in simulator.world().iter_block() {
                if block.kind.is_torch() && simulator.is_torch_burned_out(position) {
                    return Err(ExactVerificationFailure {
                        message: format!("torch burned out after {from:b} -> {to:b}"),
                        position: Some(position),
                    });
                }
            }
        }
    }
    Ok(())
}

fn axis(direction: Direction) -> AxisDirection {
    match direction {
        Direction::East => AxisDirection::XPositive,
        Direction::West => AxisDirection::XNegative,
        Direction::North => AxisDirection::YPositive,
        Direction::South => AxisDirection::YNegative,
        Direction::Top => AxisDirection::ZPositive,
        Direction::Bottom | Direction::None => AxisDirection::ZNegative,
    }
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

/// Boolean expression of a net over the inputs, in RCELL `expect` syntax.
pub(super) fn net_expression(netlist: &NorNetlist, net: usize) -> String {
    net_expression_with(netlist, net, &|name| name.to_owned())
}

/// Like `net_expression`, with each input written as `input(name)`.
pub(super) fn net_expression_with(
    netlist: &NorNetlist,
    net: usize,
    input: &dyn Fn(&str) -> String,
) -> String {
    match &netlist.nets[net].driver {
        NetDriver::Input(name) => input(name),
        NetDriver::Gate => format!(
            "~({})",
            netlist.nets[net]
                .gate_inputs
                .iter()
                .map(|&gate_input| net_expression_with(netlist, gate_input, input))
                .collect::<Vec<_>>()
                .join("|")
        ),
        NetDriver::Or => format!(
            "({})",
            netlist.nets[net]
                .gate_inputs
                .iter()
                .map(|&gate_input| net_expression_with(netlist, gate_input, input))
                .collect::<Vec<_>>()
                .join("|")
        ),
    }
}

/// Renders the layout as an editable RCELL document (one `yz` plane per x).
pub(super) fn to_rcell(
    name: &str,
    dim: DimSize,
    netlist: &NorNetlist,
    decoded: &Decoded,
) -> PhysicalCellDocument {
    let cells = decoded
        .kinds
        .iter()
        .enumerate()
        .filter(|(_, kind)| **kind != CellKind::Air)
        .map(|(cell, kind)| {
            let position = Position(cell % dim.0, (cell / dim.0) % dim.1, cell / (dim.0 * dim.1));
            (position, *kind)
        })
        .collect::<BTreeMap<_, _>>();
    let inputs = decoded
        .inputs
        .iter()
        .map(|(input, position)| {
            let CellKind::Switch(attach) = cells[position] else {
                unreachable!("input sites hold switches")
            };
            (input.clone(), *position, attach)
        })
        .collect::<Vec<_>>();
    // RCELL expectations are combinational: a sequential cell has none.
    let expectations = if netlist.state.is_empty() {
        let values = netlist.net_values();
        let inputs = netlist.input_names();
        netlist
            .outputs
            .iter()
            .map(|(output, net)| {
                let expected = values[*net].iter().enumerate()
                    .fold(0u64, |m, (r, b)| m | (u64::from(*b) << r));
                let actual = decoded.observed.iter().find(|(name, _)| name == output)
                    .map_or(expected, |(_, f)| *f);
                let expression = if actual == expected {
                    net_expression(netlist, *net)
                } else if actual == 0 {
                    format!("({}&~{})", inputs[0], inputs[0])
                } else {
                    let rows = (0..values[*net].len()).filter(|r| actual & (1 << r) != 0);
                    let terms = rows.map(|r| {
                        let bits = inputs.iter().enumerate().map(|(i, name)| {
                            if r & (1 << i) == 0 { format!("~{name}") } else { name.clone() }
                        }).collect::<Vec<_>>();
                        format!("({})", bits.join("&"))
                    }).collect::<Vec<_>>();
                    format!("({})", terms.join("|"))
                };
                (output.clone(), expression)
            })
            .collect()
    } else {
        Vec::new()
    };
    rcell_document(name, dim, &cells, &inputs, &decoded.outputs, expectations)
}

/// An RCELL document (one `yz` plane per x) for the given non-air cells,
/// input switches, output cells, and `expect` expressions.
pub(super) fn rcell_document(
    name: &str,
    dim: DimSize,
    cells: &BTreeMap<Position, CellKind>,
    inputs: &[(String, Position, Direction)],
    outputs: &[(String, Position)],
    expectations: Vec<(String, String)>,
) -> PhysicalCellDocument {
    let mut glyphs = BTreeMap::new();
    let mut glyph_of = BTreeMap::new();
    let mut next = [
        'T', 'U', 'V', 'W', 'X', 'Y', 'P', 'Q', 'R', 'S', 'A', 'B', 'C', 'D',
    ]
    .into_iter();
    let mut planes = Vec::new();
    for x in 0..dim.0 {
        let mut rows = BTreeMap::new();
        for z in 0..dim.2 {
            let mut row = String::new();
            for y in 0..dim.1 {
                let kind = cells
                    .get(&Position(x, y, z))
                    .copied()
                    .unwrap_or(CellKind::Air);
                let glyph = match kind {
                    CellKind::Air | CellKind::Switch(_) => '.',
                    CellKind::Solid => '#',
                    CellKind::Dust => 'r',
                    kind @ (CellKind::Torch(_) | CellKind::Repeater(_)) => {
                        *glyph_of.entry(kind).or_insert_with(|| {
                            let glyph = next.next().expect("enough glyph letters");
                            let spec = match kind {
                                CellKind::Torch(attach) => CellGlyph::Torch {
                                    support: axis(attach),
                                },
                                CellKind::Repeater(direction) => CellGlyph::Repeater {
                                    toward: axis(direction),
                                    delay: 1,
                                },
                                _ => unreachable!(),
                            };
                            glyphs.insert(glyph, spec);
                            glyph
                        })
                    }
                };
                row.push(glyph);
            }
            if row.chars().any(|glyph| glyph != '.') {
                rows.insert(z, row);
            }
        }
        planes.push(CellPlane {
            axes: PlaneAxes::Yz,
            fixed: x,
            rows,
        });
    }
    PhysicalCellDocument {
        name: name.to_owned(),
        size: dim,
        auto_support: AutoSupport::default(),
        // Exported worlds store settled torch states (see `settled_world`).
        settled_start: true,
        glyphs,
        inputs: inputs
            .iter()
            .map(|(input, position, attach)| CellInput {
                name: input.clone(),
                position: *position,
                support: axis(*attach),
            })
            .collect(),
        probes: Vec::new(),
        outputs: outputs
            .iter()
            .map(|(output, position)| CellOutput {
                name: output.clone(),
                position: *position,
            })
            .collect(),
        planes,
        expectations: expectations
            .into_iter()
            .map(|(output, expression)| CellExpectation { output, expression })
            .collect(),
    }
}
