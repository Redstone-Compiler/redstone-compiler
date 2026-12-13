//! Build worlds, check all requested cases and transitions, and export RCELL.

use std::collections::BTreeMap;

use super::encode::CellKind;
use super::netlist::{NetDriver, NorNetlist};
use crate::physical_cell::{
    AutoSupport, AxisDirection, CellExpectation, CellGlyph, CellInput, CellOutput, CellPlane,
    PhysicalCellDocument, PlaneAxes,
};
use crate::transform::place_and_route::placed_node::PlacedNode;
use crate::world::block::{Block, BlockKind, Direction};
use crate::world::position::{DimSize, Position};
use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use crate::world::{World, World3D};

/// Resource limits for each settle or input drive.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SimulationLimits {
    pub(crate) sim_max_cycles: usize,
    pub(crate) sim_max_events: usize,
}

impl Default for SimulationLimits {
    fn default() -> Self {
        Self {
            sim_max_cycles: 256,
            sim_max_events: 50_000,
        }
    }
}

pub(crate) trait SimulationConfig {
    fn simulation_limits(&self) -> SimulationLimits;
}

impl SimulationConfig for SimulationLimits {
    fn simulation_limits(&self) -> SimulationLimits {
        *self
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Decoded {
    pub(crate) kinds: Vec<CellKind>,
    /// Signal function (bit per input case) of every powered cell.
    pub(crate) functions: Vec<Option<u64>>,
    pub(crate) class_names: Vec<Option<String>>,
    pub(crate) inputs: Vec<(String, Position)>,
    pub(crate) outputs: Vec<(String, Position)>,
    /// Function (bit per case) required at each observation name.
    pub(crate) observed: Vec<(String, u64)>,
}

pub(crate) fn build_world(dim: DimSize, kinds: &[CellKind]) -> World3D {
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

pub(crate) fn case_inputs(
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
pub(crate) fn settle_case(
    world: &World,
    netlist: &NorNetlist,
    decoded: &Decoded,
    case: usize,
    tuning: &impl SimulationConfig,
) -> Result<Simulator, ExactVerificationFailure> {
    let limits = tuning.simulation_limits();
    let mut simulator = Simulator::from_settled_with_limits_and_trace(
        world,
        limits.sim_max_cycles,
        limits.sim_max_events,
        0,
    )
    .map_err(|error| ExactVerificationFailure {
        message: format!("initial simulation failed: {}", error.message()),
        position: None,
    })?;
    simulator
        .drive_inputs_with_limits(
            case_inputs(netlist, &decoded.inputs, case),
            limits.sim_max_cycles,
            limits.sim_max_events,
        )
        .map_err(|error| ExactVerificationFailure {
            message: format!("case {case} did not settle: {error}"),
            position: None,
        })?;
    Ok(simulator)
}

/// The settled world with every input off: what an exported cell should
/// store, so that pasting it starts stable.
pub(crate) fn settled_world(world: &World3D, tuning: &impl SimulationConfig) -> Option<World3D> {
    let limits = tuning.simulation_limits();
    let simulator = Simulator::from_settled_with_limits_and_trace(
        &World::from(world),
        limits.sim_max_cycles,
        limits.sim_max_events,
        0,
    )
    .ok()?;
    Some(simulator.world().clone())
}

/// Checks every net-labelled element in every input case, then every settled
/// input transition for the public outputs and torch burnout.
pub(crate) fn verify(
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &impl SimulationConfig,
) -> Result<(), ExactVerificationFailure> {
    if !netlist.state.is_empty() {
        return verify_sequential(netlist, decoded, world, tuning);
    }
    verify_combinational_rows(netlist, decoded, world, tuning, u64::MAX)
}

pub(crate) fn verify_combinational_rows(
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &impl SimulationConfig,
    selected: u64,
) -> Result<(), ExactVerificationFailure> {
    verify_rows(netlist, decoded, world, tuning, selected, None)
}

pub(crate) fn verify_rows(
    netlist: &NorNetlist,
    decoded: &Decoded,
    world: &World3D,
    tuning: &impl SimulationConfig,
    selected: u64,
    output_care: Option<&BTreeMap<String, u64>>,
) -> Result<(), ExactVerificationFailure> {
    let limits = tuning.simulation_limits();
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
                    limits.sim_max_cycles,
                    limits.sim_max_events,
                )
                .map_err(|error| ExactVerificationFailure {
                    message: format!("transition {from}->{to} did not settle: {error}"),
                    position: None,
                })?;
            for (name, position) in &decoded.outputs {
                if output_care
                    .and_then(|c| c.get(name))
                    .is_some_and(|m| m & (1 << to) == 0)
                {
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
pub(crate) struct SequentialPlan {
    inputs: usize,
    valid: u64,
    /// `next[case][assignment]`: the case after applying `assignment`.
    next: Vec<Vec<Option<usize>>>,
    /// Input assignments that bring every state settled with all inputs off
    /// into one known case.
    pub(crate) homing: Vec<usize>,
}

impl SequentialPlan {
    pub(crate) fn new(netlist: &NorNetlist) -> Result<Self, String> {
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

    pub(crate) fn valid_cases(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.next.len()).filter(|&case| self.valid & 1 << case != 0)
    }

    /// The assignments one input change away from `case`'s.
    pub(crate) fn changes(&self, case: usize) -> impl Iterator<Item = usize> {
        let current = case & ((1 << self.inputs) - 1);
        (0..self.inputs).map(move |bit| current ^ 1 << bit)
    }

    pub(crate) fn next(&self, case: usize, assignment: usize) -> Option<usize> {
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
    tuning: &impl SimulationConfig,
) -> Result<Simulator, ExactVerificationFailure> {
    let limits = tuning.simulation_limits();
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
        limits.sim_max_cycles,
        limits.sim_max_events,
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
pub(crate) fn settled_sequential_world(
    world: &World3D,
    netlist: &NorNetlist,
    decoded: &Decoded,
    tuning: &impl SimulationConfig,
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
    tuning: &impl SimulationConfig,
) -> Result<(), ExactVerificationFailure> {
    let limits = tuning.simulation_limits();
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
                    limits.sim_max_cycles,
                    limits.sim_max_events,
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

/// Boolean expression of a net over the inputs, in RCELL `expect` syntax.
pub(crate) fn net_expression(netlist: &NorNetlist, net: usize) -> String {
    net_expression_with(netlist, net, &|name| name.to_owned())
}

/// Like `net_expression`, with each input written as `input(name)`.
pub(crate) fn net_expression_with(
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
pub(crate) fn to_rcell(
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
                let expected = values[*net]
                    .iter()
                    .enumerate()
                    .fold(0u64, |m, (r, b)| m | (u64::from(*b) << r));
                let actual = decoded
                    .observed
                    .iter()
                    .find(|(name, _)| name == output)
                    .map_or(expected, |(_, f)| *f);
                let expression = if actual == expected {
                    net_expression(netlist, *net)
                } else if actual == 0 {
                    format!("({}&~{})", inputs[0], inputs[0])
                } else {
                    let rows = (0..values[*net].len()).filter(|r| actual & (1 << r) != 0);
                    let terms = rows
                        .map(|r| {
                            let bits = inputs
                                .iter()
                                .enumerate()
                                .map(|(i, name)| {
                                    if r & (1 << i) == 0 {
                                        format!("~{name}")
                                    } else {
                                        name.clone()
                                    }
                                })
                                .collect::<Vec<_>>();
                            format!("({})", bits.join("&"))
                        })
                        .collect::<Vec<_>>();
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
pub(crate) fn rcell_document(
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
