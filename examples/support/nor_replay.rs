//! Replay a NOR plan and require each internal rail and named output to agree.
use std::collections::BTreeSet;

use eyre::{ensure, WrapErr};
use redstone_compiler::output::OutputEndpoint;
use redstone_compiler::world::position::Position;
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::World;

use super::nor_plan::Plan;

pub const CYCLES: usize = 10_000;
pub const EVENTS: usize = 5_000_000;

#[derive(serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct Interface {
    pub inputs: Vec<OutputEndpoint>,
    pub outputs: Vec<OutputEndpoint>,
}

pub fn replay(
    world: &World,
    mut sim: Simulator,
    interface: &Interface,
    plan: &Plan,
    probes: &[Position],
    walk: &[usize],
) -> eyre::Result<()> {
    let torches = world
        .blocks
        .iter()
        .filter_map(|(p, b)| b.kind.is_torch().then_some(*p))
        .collect::<Vec<_>>();
    ensure!(
        interface.inputs.len() == plan.inputs.len()
            && interface.outputs.len() == plan.outputs.len()
            && probes.len() == plan.rows.len(),
        "incomplete circuit interface"
    );
    let mut switches = world
        .blocks
        .iter()
        .filter_map(|(p, b)| b.kind.is_switch().then_some(*p))
        .collect::<BTreeSet<_>>();
    for (pin, name) in interface.inputs.iter().zip(&plan.inputs) {
        ensure!(
            &pin.name == name && switches.remove(&pin.position()),
            "invalid or duplicate input lever for {name}"
        );
    }
    ensure!(switches.is_empty(), "unmapped input lever");
    let mut values = vec![0; plan.rows.len()];
    for (step, &case) in walk.iter().enumerate() {
        sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        let switches = interface
            .inputs
            .iter()
            .enumerate()
            .map(|(bit, p)| {
                values[bit] = ((case >> bit) & 1) as u64;
                (p.position(), values[bit] != 0)
            })
            .collect();
        sim.change_state_with_limits(switches, CYCLES, EVENTS)
            .wrap_err_with(|| format!("drive {step}, input {case:#x}"))?;
        if let Some(pos) = torches.iter().find(|&&p| sim.is_torch_burned_out(p)) {
            eyre::bail!("burnout at {pos:?}, drive {step}, input {case:#x}");
        }
        plan.evaluate(&mut values);
        for (row, &pos) in probes.iter().enumerate() {
            ensure!(
                sim.world()[pos].kind.is_powered() == (values[row] & 1 == 0),
                "inverted rail {row} at {pos:?} mismatch, drive {step}, input {case:#x}"
            );
        }
        for ((name, row), port) in plan.outputs.iter().zip(&interface.outputs) {
            ensure!(
                *name == port.name
                    && sim.world()[port.position()].kind.is_powered() == (values[*row] & 1 != 0),
                "output {name} mismatch, drive {step}, input {case:#x}"
            );
        }
    }
    Ok(())
}
