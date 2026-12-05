//! Share physical transition simulations across all candidate output pins of
//! one native geometry. Every pin reads exactly the same redstone trajectory.
use std::collections::BTreeMap;

use super::encode::{Encoding, Geometry};
use super::verify::{case_inputs, Decoded};
use super::{CellKind, ExactTuning, NorNetlist};
use crate::world::position::Position;
use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use crate::world::{World, World3D};

pub(super) struct PortReplay {
    pub valid: u64,
    pub measured: Vec<u64>,
    geometry: Geometry,
    idle: Vec<Option<Simulator>>,
    inputs: Vec<Vec<(Position, bool)>>,
    torches: Vec<Position>,
    transitions: BTreeMap<(usize, usize), Option<Vec<bool>>>,
    cycles: usize,
    events: usize,
}

impl PortReplay {
    pub fn new(
        enc: &Encoding,
        net: &NorNetlist,
        d: &Decoded,
        world: &World3D,
        tuning: &ExactTuning,
    ) -> Self {
        let initial = Simulator::from_settled_with_limits_and_trace(
            &World::from(world),
            tuning.sim_max_cycles,
            tuning.sim_max_events,
            0,
        )
        .ok();
        let inputs = (0..enc.cases)
            .map(|r| case_inputs(net, &d.inputs, r))
            .collect::<Vec<_>>();
        let mut measured = vec![0; enc.geometry.len()];
        let mut valid = 0;
        let idle = inputs
            .iter()
            .enumerate()
            .map(|(r, input)| {
                let mut sim = initial.clone()?;
                sim.drive_inputs_with_limits(
                    input.clone(),
                    tuning.sim_max_cycles,
                    tuning.sim_max_events,
                )
                .ok()?;
                valid |= 1u64 << r;
                for (c, value) in measured.iter_mut().enumerate() {
                    if sim.world()[enc.geometry.position(c)].kind.is_powered() {
                        *value |= 1u64 << r;
                    }
                }
                sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES).ok()?;
                Some(sim)
            })
            .collect();
        Self {
            valid,
            measured,
            geometry: enc.geometry,
            idle,
            inputs,
            torches: d
                .kinds
                .iter()
                .enumerate()
                .filter_map(|(c, k)| {
                    matches!(k, CellKind::Torch(_)).then(|| enc.geometry.position(c))
                })
                .collect(),
            transitions: BTreeMap::new(),
            cycles: tuning.sim_max_cycles,
            events: tuning.sim_max_events,
        }
    }

    pub fn accepts(&mut self, cell: usize, target: u64, mask: u64) -> bool {
        if self.valid & mask != mask || (self.measured[cell] ^ target) & mask != 0 {
            return false;
        }
        let rows = (0..self.idle.len())
            .filter(|r| mask & (1 << r) != 0)
            .collect::<Vec<_>>();
        for &from in &rows {
            for &to in &rows {
                let powered = self.transitions.entry((from, to)).or_insert_with(|| {
                    let mut sim = self.idle[from].clone()?;
                    sim.drive_inputs_with_limits(
                        self.inputs[to].clone(),
                        self.cycles,
                        self.events,
                    )
                    .ok()?;
                    if self.torches.iter().any(|&p| sim.is_torch_burned_out(p)) {
                        return None;
                    }
                    Some(
                        (0..self.geometry.len())
                            .map(|c| sim.world()[self.geometry.position(c)].kind.is_powered())
                            .collect(),
                    )
                });
                if !powered
                    .as_ref()
                    .is_some_and(|v| v[cell] == (target & (1 << to) != 0))
                {
                    return false;
                }
            }
        }
        true
    }
}
