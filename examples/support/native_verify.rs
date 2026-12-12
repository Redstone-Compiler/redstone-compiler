//! Independent simulation of exported small combinational cells.

use std::collections::{HashMap, HashSet};

use eyre::{ensure, WrapErr};
use redstone_compiler::nbt::NBTRoot;
use redstone_compiler::output::OutputEndpoint;
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use serde::Deserialize;
use serde_json::Value;

const MAX_CYCLES: usize = 4096;
const MAX_EVENTS: usize = 2_000_000;

#[derive(Deserialize)]
struct Interface {
    format: String,
    inputs: Vec<OutputEndpoint>,
    outputs: Vec<OutputEndpoint>,
}

/// Input i is bit i of the assignment q. Each output mask stores its value at bit q.
/// Verify the serialized NBT and pins independently of the placement's internal world.
pub fn verify_nbt(
    bytes: &[u8],
    pins: &Value,
    inputs: &[String],
    outputs: &[(String, u64)],
) -> eyre::Result<usize> {
    ensure!((1..=3).contains(&inputs.len()), "expected 1 to 3 inputs");
    ensure!(!outputs.is_empty(), "missing output truth tables");
    let interface = Interface::deserialize(pins).wrap_err("invalid NBT interface")?;
    ensure!(
        interface.format == "redstone-compiler.outputs.v1",
        "unexpected interface format"
    );
    ensure!(
        interface.inputs.len() == inputs.len() && interface.outputs.len() == outputs.len(),
        "wrong number of interface pins"
    );

    let world = NBTRoot::from_nbt_bytes(bytes)?.to_world();
    // The NBT reader pads the positive end of every axis by one cell.
    let DimSize(x, y, z) = world.size;
    ensure!(x > 1 && y > 1 && z > 1, "empty NBT dimensions");
    let size = DimSize(x - 1, y - 1, z - 1);
    let mut blocks = HashMap::new();
    let mut torches = Vec::new();
    for &(pos, block) in &world.blocks {
        ensure!(size.bound_on(pos), "block outside NBT at {pos:?}");
        ensure!(
            blocks.insert(pos, block.kind).is_none(),
            "duplicate block at {pos:?}"
        );
        if block.kind.is_torch() {
            torches.push(pos);
        }
    }

    let mut names = HashSet::new();
    let mut positions = HashSet::new();
    let mut resolve = |name: &str, endpoints: &[OutputEndpoint]| -> eyre::Result<Position> {
        ensure!(
            !name.is_empty() && names.insert(name.to_owned()),
            "empty or duplicate pin name {name:?}"
        );
        let pin = endpoints
            .iter()
            .find(|p| p.name == name)
            .ok_or_else(|| eyre::eyre!("missing pin {name}"))?;
        let pos = pin.position();
        ensure!(size.bound_on(pos), "pin {name} outside NBT at {pos:?}");
        ensure!(positions.insert(pos), "duplicate pin at {pos:?}");
        Ok(pos)
    };
    let mut levers = Vec::new();
    for name in inputs {
        let pos = resolve(name, &interface.inputs)?;
        // drive_inputs_with_limits also accepts dust. An exported input must
        // be a real lever, so the simulation cannot inject power into a wire.
        ensure!(
            blocks.get(&pos).is_some_and(|kind| kind.is_switch()),
            "input {name} at {pos:?} is not a lever"
        );
        levers.push(pos);
    }
    ensure!(
        blocks.values().filter(|kind| kind.is_switch()).count() == levers.len(),
        "unlisted lever in NBT"
    );
    let mut probes = Vec::new();
    for (name, mask) in outputs {
        let pos = resolve(name, &interface.outputs)?;
        ensure!(
            blocks.get(&pos).is_some_and(|kind| {
                kind.is_redstone() || kind.is_torch() || kind.is_repeater()
            }),
            "output {name} at {pos:?} is not a signal block"
        );
        probes.push((name, pos, *mask));
    }

    let drive = |sim: &mut Simulator, q: usize| -> eyre::Result<()> {
        let states = levers
            .iter()
            .enumerate()
            .map(|(i, &pos)| (pos, q & (1 << i) != 0))
            .collect();
        sim.drive_inputs_with_limits(states, MAX_CYCLES, MAX_EVENTS)?;
        for &pos in &torches {
            ensure!(!sim.is_torch_burned_out(pos), "torch burnout at {pos:?}");
        }
        for &(name, pos, mask) in &probes {
            let expected = mask & (1 << q) != 0;
            let actual = sim.world()[pos].kind.is_powered();
            ensure!(
                actual == expected,
                "output {name} at {pos:?}: expected {expected}, got {actual}"
            );
        }
        Ok(())
    };
    let cases = 1usize << inputs.len();
    for from in 0..cases {
        let mut settled =
            Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 0)?;
        drive(&mut settled, from).wrap_err_with(|| format!("static assignment {from}"))?;
        settled.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        // Every ordered pair, including self-transitions, starts from the
        // same freshly settled first assignment, never from a previous pair.
        for to in 0..cases {
            drive(&mut settled.clone(), to)
                .wrap_err_with(|| format!("transition {from} -> {to}"))?;
        }
    }
    Ok(blocks.len())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const NBT: &[u8] = include_bytes!("../../test/boundary-torch-compare.nbt");

    fn pins() -> Value {
        serde_json::from_str(include_str!(
            "../../test/boundary-torch-compare.outputs.json"
        ))
        .unwrap()
    }

    fn check(pins: &Value, mask_b: u64) -> eyre::Result<usize> {
        // Two independent inverters. Both arrays deliberately reverse the metadata order.
        verify_nbt(
            NBT,
            pins,
            &["a_B".into(), "a_A".into()],
            &[("out_B".into(), mask_b), ("out_A".into(), 0b0011)],
        )
    }

    #[test]
    fn name_order_and_truth_table_bits() {
        check(&pins(), 0b0101).unwrap();
        assert!(check(&pins(), 0b1101).is_err());
    }

    #[test]
    fn rejects_bad_pins() {
        for pos in [[0, 1, 0], [3, 2, 0], [4, 2, 0]] {
            let mut modified = pins();
            modified["inputs"][0]["position"] = json!(pos);
            assert!(check(&modified, 0b0101).is_err());
        }
        let mut modified = pins();
        modified["outputs"][0]["name"] = json!("out_B");
        assert!(check(&modified, 0b0101).is_err());
    }
}
