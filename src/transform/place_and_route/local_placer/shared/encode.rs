//! Physical cell kinds and the Boolean signal vocabulary of a NOR netlist.

use super::netlist::{NetDriver, NetId, NorNetlist};
use crate::world::block::Direction;

pub(crate) const CARDINALS: [Direction; 4] = [
    Direction::East,
    Direction::West,
    Direction::North,
    Direction::South,
];
pub(crate) const TORCH_ATTACH: [Direction; 5] = [
    Direction::Bottom,
    Direction::East,
    Direction::West,
    Direction::North,
    Direction::South,
];
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CellKind {
    Air,
    Solid,
    Dust,
    /// Torch attached toward the given direction (`Bottom` stands on a block).
    Torch(Direction),
    /// Repeater whose input is at `walk(direction)`; output at the opposite side.
    Repeater(Direction),
    /// Input switch attached toward the given direction.
    Switch(Direction),
}

/// A signal class: one Boolean function of the inputs.
#[derive(Debug, Clone)]
pub(crate) struct SignalClass {
    pub(crate) name: String,
    /// Bit `k` is the value in input case `k`.
    pub(crate) function: u64,
    pub(crate) complement: Option<usize>,
    pub(crate) input: Option<NetId>,
    /// The stored value of this state net, read past its cut
    /// (`NorNetlist::state`).
    pub(crate) stored: Option<NetId>,
}

impl SignalClass {
    pub(crate) fn value(&self, case: usize) -> bool {
        self.function & (1 << case) != 0
    }
}

/// Unpowered, every net function, every state net's stored value, and every
/// complement, without duplicates. Cases cover the inputs and the stored
/// state (`NorNetlist::case_bits`), so a state net's own class is its next
/// value.
pub(crate) fn vocabulary(netlist: &NorNetlist) -> Vec<SignalClass> {
    let values = netlist.net_values();
    let cases = 1usize << netlist.case_bits();
    let full = if cases >= 64 {
        u64::MAX
    } else {
        (1u64 << cases) - 1
    };
    let mask = |vector: &[bool]| {
        vector
            .iter()
            .enumerate()
            .fold(0u64, |mask, (case, &on)| mask | (u64::from(on) << case))
    };
    let inputs = netlist.input_names().len();
    let stored = |index: usize| {
        (0..cases)
            .filter(|case| case >> (inputs + index) & 1 == 1)
            .fold(0u64, |mask, case| mask | 1 << case)
    };
    let mut classes = vec![SignalClass {
        name: "unpowered".to_owned(),
        function: 0,
        complement: None,
        input: None,
        stored: None,
    }];
    let add = |classes: &mut Vec<SignalClass>, name: String, function: u64| {
        if function == 0 || function == full {
            return;
        }
        if classes.iter().any(|class| class.function == function) {
            return;
        }
        classes.push(SignalClass {
            name,
            function,
            complement: None,
            input: None,
            stored: None,
        });
    };
    for (net, vector) in values.iter().enumerate() {
        add(&mut classes, netlist.nets[net].name.clone(), mask(vector));
    }
    for (index, &net) in netlist.state.iter().enumerate() {
        add(
            &mut classes,
            format!("{}_stored", netlist.nets[net].name),
            stored(index),
        );
    }
    for (net, vector) in values.iter().enumerate() {
        add(
            &mut classes,
            format!("~{}", netlist.nets[net].name),
            !mask(vector) & full,
        );
    }
    for index in 1..classes.len() {
        let complement = !classes[index].function & full;
        classes[index].complement = classes
            .iter()
            .position(|class| class.function == complement);
    }
    for (net, vector) in values.iter().enumerate() {
        if matches!(netlist.nets[net].driver, NetDriver::Input(_)) {
            let function = mask(vector);
            if let Some(class) = classes.iter_mut().find(|class| class.function == function) {
                class.input = Some(net);
            }
        }
    }
    for (index, &net) in netlist.state.iter().enumerate() {
        let function = stored(index);
        if let Some(class) = classes.iter_mut().find(|class| class.function == function) {
            class.stored = Some(net);
        }
    }
    classes
}
