use std::path::Path;

use eyre::{ensure, ContextCompat};
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::PlacedWorld;
use redstone_compiler::world::simulator::Simulator;
pub const MASKS: [u8; 16] = [
    0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f, 0, 0, 0, 0, 0, 0,
];
pub fn index(name: &str, prefix: &str) -> eyre::Result<usize> {
    Ok(name
        .strip_prefix(prefix)
        .and_then(|s| s.strip_prefix('_'))
        .context("unexpected endpoint name")?
        .parse()?)
}
fn check(sim: &mut Simulator, placed: &PlacedWorld, value: usize) -> eyre::Result<()> {
    sim.advance_idle_cycles(61)?;
    let inputs = placed
        .inputs
        .iter()
        .map(|p| Ok((p.position(), value & (1 << index(&p.name, "digit")?) != 0)))
        .collect::<eyre::Result<Vec<_>>>()?;
    sim.drive_inputs_with_limits(inputs, 4096, 2_000_000)?;
    for output in &placed.outputs {
        let bit = index(&output.name, "seg")?;
        ensure!(
            sim.world()[output.position()].kind.is_powered() == (MASKS[value] & (1 << bit) != 0),
            "input {value}, output {} mismatch",
            output.name
        );
    }
    ensure!(
        !sim.world()
            .iter_block()
            .iter()
            .any(|(p, _)| sim.is_torch_burned_out(*p)),
        "torch burnout"
    );
    Ok(())
}

pub fn save_verify(directory: &Path, placed: &PlacedWorld) -> eyre::Result<serde_json::Value> {
    std::fs::create_dir_all(directory)?;
    placed.world.to_nbt().save(directory.join("decoder.nbt"));
    std::fs::write(
        directory.join("interface.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"inputs":placed.inputs,"outputs":placed.outputs}),
        )?,
    )?;
    let world = NBTRoot::from_nbt_bytes(&std::fs::read(directory.join("decoder.nbt"))?)?.to_world();
    verify_world(&world, placed)?;
    let size = placed.world.size;
    let result = serde_json::json!({"status":"verified","static_cases":16,"ordered_transitions":256,"transition_drives":512,"nbt_roundtrip":true,"blocks":placed.world.iter_block().len(),"dim":[size.0,size.1,size.2]});
    std::fs::write(
        directory.join("verification.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    Ok(result)
}

pub fn verify_world(
    world: &redstone_compiler::world::World,
    placed: &PlacedWorld,
) -> eyre::Result<()> {
    ensure!(
        placed.inputs.len() == 4 && placed.outputs.len() == 7,
        "unexpected physical interface"
    );
    ensure!(
        placed
            .inputs
            .iter()
            .map(|p| p.name.clone())
            .collect::<std::collections::BTreeSet<_>>()
            == (0..4).map(|i| format!("digit_{i}")).collect()
            && placed
                .outputs
                .iter()
                .map(|p| p.name.clone())
                .collect::<std::collections::BTreeSet<_>>()
                == (0..7).map(|i| format!("seg_{i}")).collect(),
        "physical endpoint names must cover every input and segment exactly once"
    );
    for value in 0..16 {
        let mut sim = Simulator::from_settled_with_limits_and_trace(world, 4096, 2_000_000, 0)?;
        check(&mut sim, placed, value)?;
    }
    let mut sim = Simulator::from_settled_with_limits_and_trace(world, 4096, 2_000_000, 0)?;
    for from in 0..16 {
        for to in 0..16 {
            check(&mut sim, placed, from)?;
            check(&mut sim, placed, to)?;
        }
    }
    Ok(())
}
