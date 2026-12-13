//! Conversion from a solved placement to a reusable physical layout.

use std::collections::BTreeMap;

pub use super::super::shared::layout::{ExactLayout, InputPolicy, OutputPolicy};
use super::encode::CellKind;
use super::ExactPlacement;
use crate::world::position::DimSize;

impl ExactLayout {
    pub fn from_placement(dim: DimSize, placement: &ExactPlacement) -> Self {
        let cells = placement.cells.iter().copied().collect::<BTreeMap<_, _>>();
        let inputs = placement
            .placed
            .inputs
            .iter()
            .map(|input| {
                let position = input.position();
                let CellKind::Switch(attach) = cells[&position] else {
                    unreachable!("inputs are switches")
                };
                (input.name.clone(), position, attach)
            })
            .collect();
        let outputs = placement
            .placed
            .outputs
            .iter()
            .map(|output| (output.name.clone(), output.position()))
            .collect();
        Self {
            dim,
            cells,
            inputs,
            outputs,
            signals: placement.signals.iter().copied().collect(),
            delays: placement.delays.clone(),
        }
    }
}
