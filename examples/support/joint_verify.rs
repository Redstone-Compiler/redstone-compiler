//! Check the whole unsigned four-bit adder independently of search scores.
//! Every ordered transition starts from its own copy of a settled first row.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use eyre::{ensure, ContextCompat, Result, WrapErr};
use rayon::prelude::*;
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::physical_cell::PhysicalCellDocument;
use redstone_compiler::transform::place_and_route::local_placer::spec_search::{
    tiles, CellKind, ExactLayout,
};
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::World;
use serde_json::{json, Value};

use super::adder_walk::{sampled_walks, WALKS};

const STEPS: usize = 5_000;
const BITS: usize = 4;
const ROWS: usize = 1 << (2 * BITS);
const MAX_CYCLES: usize = 4096;
const MAX_EVENTS: usize = 2_000_000;

fn settled(world: &World) -> Result<Simulator> {
    Ok(Simulator::from_settled_with_limits_and_trace(
        world, MAX_CYCLES, MAX_EVENTS, 0,
    )?)
}

fn saved_world(doc: &PhysicalCellDocument) -> Result<NBTRoot> {
    ensure!(doc.settled_start, "expected a settled RCELL");
    let build = doc.build()?;
    ensure!(build.auto_supports.is_empty(), "unexpected extra supports");
    Ok(settled(&World::from(&build.world))?.world().to_nbt())
}

struct Pins {
    switches: Vec<Position>,
    probes: Vec<Position>,
    torches: Vec<Position>,
}

impl Pins {
    fn resolve(layout: &ExactLayout) -> Result<Self> {
        ensure!(
            layout.inputs.len() == 2 * BITS && layout.outputs.len() == BITS + 1,
            "expected eight input levers and five output probes"
        );
        let mut occupied = HashSet::new();
        let mut switches = Vec::new();
        let mut probes = Vec::new();
        for port in ["a", "b"] {
            for i in 0..BITS {
                let name = format!("{port}_{i}");
                let (_, p, d) = layout
                    .inputs
                    .iter()
                    .find(|t| t.0 == name)
                    .with_context(|| format!("missing lever {name}"))?;
                ensure!(
                    occupied.insert(*p) && layout.cells.get(p) == Some(&CellKind::Switch(*d)),
                    "invalid lever {name} at {p:?}"
                );
                switches.push(*p);
            }
        }
        ensure!(
            layout
                .cells
                .values()
                .filter(|k| matches!(k, CellKind::Switch(_)))
                .count()
                == switches.len(),
            "unlisted input lever"
        );
        for i in 0..=BITS {
            let name = format!("sum_{i}");
            let (_, p) = layout
                .outputs
                .iter()
                .find(|t| t.0 == name)
                .with_context(|| format!("missing probe {name}"))?;
            ensure!(
                occupied.insert(*p)
                    && matches!(
                        layout.cells.get(p),
                        Some(CellKind::Dust | CellKind::Torch(_) | CellKind::Repeater(_))
                    ),
                "invalid probe {name} at {p:?}"
            );
            probes.push(*p);
        }
        let torches = layout
            .cells
            .iter()
            .filter_map(|(&p, k)| matches!(k, CellKind::Torch(_)).then_some(p))
            .collect();
        Ok(Self {
            switches,
            probes,
            torches,
        })
    }

    fn drive(&self, sim: &mut Simulator, row: usize) -> Result<()> {
        let states = self
            .switches
            .iter()
            .enumerate()
            .map(|(bit, &p)| (p, (row >> bit) & 1 != 0))
            .collect();
        sim.drive_inputs_with_limits(states, MAX_CYCLES, MAX_EVENTS)?;
        for &p in &self.torches {
            ensure!(!sim.is_torch_burned_out(p), "torch burnout at {p:?}");
        }
        let actual = self.probes.iter().enumerate().fold(0, |word, (bit, &pos)| {
            word | (usize::from(sim.world()[pos].kind.is_powered()) << bit)
        });
        let (a, b) = (row & ((1 << BITS) - 1), row >> BITS);
        ensure!(actual == a + b, "{a} + {b} produced {actual}");
        Ok(())
    }
}

/// Reread the saved artifacts and run every case with the event simulator.
/// Row number equals a + 16*b, independent of the order of the metadata.
pub fn replay(dir: &Path) -> Result<Value> {
    let doc: PhysicalCellDocument = fs::read_to_string(dir.join("layout.rcell"))?.parse()?;
    let interface: Value = serde_json::from_slice(&fs::read(dir.join("layout.outputs.json"))?)?;
    ensure!(
        interface == doc.interface_json(),
        "pin metadata differs from RCELL"
    );
    let layout = ExactLayout::from_rcell(&doc)?;
    let stages = tiles::check_structure(&layout)?;
    let pins = Pins::resolve(&layout)?;
    let nbt = NBTRoot::from_nbt_bytes(&fs::read(dir.join("layout.nbt"))?)?;
    // Compare the full decoded palette, including orientations and power
    // states, before converting to a padded world for event simulation.
    ensure!(
        serde_json::to_value(&nbt)? == serde_json::to_value(saved_world(&doc)?)?,
        "saved NBT differs from the settled RCELL"
    );
    let world = nbt.to_world();
    ensure!(
        world.blocks.len() == layout.cells.len(),
        "NBT block count mismatch"
    );
    let initial = settled(&world)?;
    (0..ROWS)
        .into_par_iter()
        .try_for_each(|from| -> Result<()> {
            let mut source = initial.clone();
            pins.drive(&mut source, from)
                .wrap_err_with(|| format!("static row {from}"))?;
            source.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
            for to in 0..ROWS {
                pins.drive(&mut source.clone(), to)
                    .wrap_err_with(|| format!("transition {from} -> {to}"))?;
            }
            Ok(())
        })?;
    // A settled input reached through a long sequence may behave differently
    // from the same value reached directly from the initial world.
    sampled_walks(&initial, BITS, STEPS, |sim, a, b| {
        pins.drive(sim, a | (b << BITS))
    })?;
    let DimSize(x, y, z) = layout.dim;
    Ok(json!({
        "box": [x, y, z],
        "blocks_including_levers": world.blocks.len(),
        "stages": stages,
        "static_cases": ROWS,
        "nbt_transitions": ROWS * ROWS,
        "idle_cycles": MANUAL_INPUT_IDLE_CYCLES,
        "continuous_walks": WALKS,
        "steps_per_walk": STEPS,
        "continuous_drives": WALKS * STEPS,
    }))
}

/// Emit one complete placement, then validate the files actually written.
pub fn export(layout: &ExactLayout, dir: &Path) -> Result<Value> {
    tiles::check_structure(layout)?;
    Pins::resolve(layout)?;
    let doc = layout.to_rcell("joint_adder4");
    ensure!(
        ExactLayout::from_rcell(&doc)?.cells == layout.cells,
        "RCELL changed the placement"
    );
    let nbt = saved_world(&doc)?.to_gzip_bytes()?;
    fs::create_dir_all(dir)?;
    fs::write(dir.join("layout.rcell"), doc.to_string())?;
    fs::write(
        dir.join("layout.outputs.json"),
        serde_json::to_vec_pretty(&doc.interface_json())?,
    )?;
    fs::write(dir.join("layout.nbt"), nbt)?;
    replay(dir)
}

#[cfg(test)]
mod tests {
    use redstone_compiler::world::block::Direction;

    use super::*;

    // Synthetic wires expose the first five input bits, deliberately not
    // addition. Reverse both pin lists to exercise name-based addressing.
    #[test]
    fn pin_order_aliases_and_bad_carry() -> Result<()> {
        let mut layout = ExactLayout {
            dim: DimSize(15, 2, 2),
            cells: Default::default(),
            inputs: vec![],
            outputs: vec![],
            signals: Default::default(),
            delays: Default::default(),
        };
        for i in 0..8 {
            let x = 2 * i;
            let name = format!("{}_{}", if i < 4 { 'a' } else { 'b' }, i % 4);
            let p = Position(x, 0, 1);
            layout.cells.insert(Position(x, 0, 0), CellKind::Solid);
            layout.cells.insert(p, CellKind::Switch(Direction::Bottom));
            layout.inputs.insert(0, (name, p, Direction::Bottom));
            if i < 5 {
                let q = Position(x, 1, 1);
                layout.cells.insert(Position(x, 1, 0), CellKind::Solid);
                layout.cells.insert(q, CellKind::Dust);
                layout.outputs.insert(0, (format!("sum_{i}"), q));
            }
        }
        let pins = Pins::resolve(&layout)?;
        let world = saved_world(&layout.to_rcell("projection"))?.to_world();
        let mut sim = settled(&world)?;
        pins.drive(&mut sim, 15)?;
        assert!(pins
            .drive(&mut sim, 16)
            .unwrap_err()
            .to_string()
            .contains("0 + 1 produced 16"));
        layout.outputs[1].1 = layout.outputs[0].1;
        assert!(Pins::resolve(&layout).is_err());
        Ok(())
    }
}
