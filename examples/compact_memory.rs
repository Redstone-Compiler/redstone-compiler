//! Level-sensitive storage using repeater locks. See docs/compact_memory.md.
use std::fs;
use std::path::Path;

use eyre::{ensure, Result, WrapErr};
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::{OutputEndpoint, OutputMetadata};
use redstone_compiler::world::block::{Block, BlockKind, Direction};
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::{World, World3D};
use serde_json::{json, Value};

const STONE: BlockKind = BlockKind::Cobble {
    on_count: 0,
    on_base_count: 0,
};
const LEVER: BlockKind = BlockKind::Switch { is_on: false };
const REPEATER: BlockKind = BlockKind::Repeater {
    is_on: false,
    is_locked: false,
    delay: 1,
    lock_input1: None,
    lock_input2: None,
};
const DUST: BlockKind = BlockKind::Redstone {
    state: 0,
    on_count: 0,
    strength: 0,
};
const CYCLES: usize = 256;
const EVENTS: usize = 10_000;

fn put(w: &mut World3D, p: Position, kind: BlockKind, direction: Direction) {
    assert!(w[p].kind.is_air(), "overlap at {p:?}");
    w[p] = Block { kind, direction };
}

fn stand(w: &mut World3D, x: usize, y: usize, kind: BlockKind, direction: Direction) {
    put(w, Position(x, y, 0), STONE, Direction::None);
    put(w, Position(x, y, 1), kind, direction);
}

struct Memory {
    world: World3D,
    // Data ports in little-endian order, then the write enable.
    inputs: Vec<OutputEndpoint>,
    outputs: Vec<OutputEndpoint>,
    taps: Vec<Option<Position>>,
    torch: Position,
}

// A single bit drives out of the box. Fold the byte into two rows sharing
// the same inverted enable. Alternating the data direction lets end bits
// drive outwards and middle bits feed separate solid output pads.
fn make(bits: usize) -> Memory {
    use Direction::*;
    let (size, torch, en, facing) = match bits {
        1 => (DimSize(2, 3, 2), Position(1, 2, 1), Position(0, 2, 0), East),
        8 => (
            DimSize(10, 5, 2),
            Position(4, 2, 1),
            Position(4, 1, 0),
            North,
        ),
        _ => unreachable!("only one bit and one byte are supported"),
    };
    let mut world = World3D::new(size);
    let mut inputs = vec![];
    let mut outputs = vec![];
    let mut taps = vec![];
    stand(
        &mut world,
        torch.0,
        torch.1,
        BlockKind::Torch { is_on: true },
        Bottom,
    );
    put(&mut world, en, LEVER, facing);
    if bits == 8 {
        for x in 0..size.0 {
            if x != torch.0 {
                stand(&mut world, x, 2, DUST, None);
            }
        }
    }
    for i in 0..bits {
        let column = i % 4;
        let (y, lock_y, control) = if i < 4 { (0, 1, North) } else { (4, 3, South) };
        let x = if bits == 1 { 1 } else { column * 3 };
        // A repeater's direction points towards its input.
        let side = if bits == 1 || column % 2 == 1 {
            West
        } else {
            East
        };
        let q = Position(x, y, 1);
        let d = q.walk(side).unwrap();
        stand(&mut world, d.0, y, LEVER, Bottom);
        stand(&mut world, x, y, REPEATER, side);
        stand(&mut world, x, lock_y, REPEATER, control);
        let tap = q.walk(side.inverse()).filter(|p| size.bound_on(*p));
        if let Some(p) = tap {
            put(&mut world, p, STONE, None);
        }
        taps.push(tap);
        inputs.push(OutputEndpoint::new(format!("d_{i}"), d));
        outputs.push(OutputEndpoint::new(format!("q_{i}"), q));
    }
    inputs.push(OutputEndpoint::new("we".into(), en));
    Memory {
        world,
        inputs,
        outputs,
        taps,
        torch,
    }
}

fn start(world: &World) -> Result<Simulator> {
    Ok(Simulator::from_preserving_torch_states_with_limits_and_trace(world, CYCLES, EVENTS, 0)?)
}

impl Memory {
    fn check(&self, sim: &Simulator, we: bool, expected: usize) -> Result<()> {
        ensure!(
            !sim.is_torch_burned_out(self.torch),
            "write enable torch burned out"
        );
        for (i, q) in self.outputs.iter().enumerate() {
            let bit = expected >> i & 1 != 0;
            let kind = sim.world()[q.position()].kind;
            ensure!(
                matches!(kind, BlockKind::Repeater { is_on, is_locked, .. } if is_on == bit && is_locked != we),
                "q_{i} expected {bit}, we={we}, got {kind:?}"
            );
            if let Some(tap) = self.taps[i] {
                ensure!(
                    sim.world()[tap].kind.is_powered() == bit,
                    "output tap {i} expected {bit}"
                );
            }
        }
        Ok(())
    }

    fn drive(&self, sim: &mut Simulator, d: usize, we: bool, expected: usize) -> Result<()> {
        let state = d | ((we as usize) << self.outputs.len());
        let states = self
            .inputs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.position(), (state >> i) & 1 != 0))
            .collect();
        sim.change_state_with_limits(states, CYCLES, EVENTS)?;
        self.check(sim, we, expected)
            .wrap_err_with(|| format!("d={d}, we={we}, expected word {expected}"))
    }

    fn replay(&self, world: &World) -> Result<Value> {
        let mut sim = start(world)?;
        self.check(&sim, false, 0)?;
        sim.set_profiling_enabled(true);
        let mut peak = [[0; 2]; 2];
        let mut drives = 0;
        let mut previous_we = 0;
        let mut drive = |d, we, expected| -> Result<()> {
            sim.reset_profile();
            self.drive(&mut sim, d, we, expected)?;
            sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
            let entry = &mut peak[previous_we][we as usize];
            *entry = (*entry).max(sim.profile().unwrap().event_batches);
            previous_we = we as usize;
            drives += 1;
            Ok(())
        };
        let bits = self.outputs.len();
        let n = 1 << bits;
        // Keep data stable when switching WE. Exercise every ordered pair
        // without resetting the simulator or editing the stored state.
        let mut previous = 0;
        for stored in 0..n {
            drive(stored, false, previous)?;
            drive(stored, true, stored)?;
            drive(stored, false, stored)?;
            for incoming in 0..n {
                drive(incoming, false, stored)?;
                drive(incoming, true, incoming)?;
                drive(stored, true, stored)?;
                drive(stored, false, stored)?;
            }
            previous = stored;
        }
        // The NBT reader adds an air margin to the simulation grid.
        let DimSize(x, y, z) = self.world.size;
        Ok(json!({
            "bits":bits, "dim":[x,y,z], "volume":x*y*z, "footprint":x*y, "blocks":world.blocks.len(),
            "levers":world.blocks.iter().filter(|(_,b)| b.kind.is_switch()).count(),
            "repeaters":world.blocks.iter().filter(|(_,b)| b.kind.is_repeater()).count(),
            "dust":world.blocks.iter().filter(|(_,b)| b.kind.is_redstone()).count(),
            "output_pads":self.taps.iter().flatten().count(),
            "physical":{"ordered_pairs":n*n,"drives":drives,"idle_cycles":MANUAL_INPUT_IDLE_CYCLES,
                "peak_event_batches":{"hold":peak[0][0],"open":peak[0][1],"close":peak[1][0],"transparent":peak[1][1]}}
        }))
    }
}

fn run(dir: &Path, bits: usize, read_only: bool) -> Result<Value> {
    let design = make(bits);
    let sim = start(&World::from(&design.world))?;
    let nbt = sim.world().to_nbt();
    let path = dir.join(format!("compact-memory{bits}.nbt"));
    let pins = dir.join(format!("compact-memory{bits}.outputs.json"));
    let mut meta = json!(OutputMetadata::new(design.outputs.clone()));
    meta["inputs"] = json!(design.inputs);
    if !read_only {
        fs::write(&path, nbt.to_gzip_bytes()?)?;
        fs::write(&pins, serde_json::to_vec_pretty(&meta)?)?;
    }
    let saved = NBTRoot::from_nbt_bytes(&fs::read(&path)?)?;
    // Compare the full palette too. World import recomputes repeater locks.
    ensure!(
        serde_json::to_value(&saved)? == serde_json::to_value(&nbt)?,
        "memory{bits} NBT changed"
    );
    ensure!(
        serde_json::from_slice::<Value>(&fs::read(pins)?)? == meta,
        "memory{bits} pin map changed"
    );
    design.replay(&saved.to_world())
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (dir, read_only) = match args.as_slice() {
        [dir] if dir != "--replay" => (Path::new(dir), false),
        [flag, dir] if flag == "--replay" => (Path::new(dir), true),
        _ => eyre::bail!("usage: compact_memory [--replay] DIR"),
    };
    if !read_only {
        fs::create_dir(dir)
            .wrap_err("expected a fresh output directory with an existing parent")?;
    }
    let report = json!({"memory1":run(dir,1,read_only)?,"memory8":run(dir,8,read_only)?});
    if !read_only {
        fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_and_word_replay() -> Result<()> {
        for (bits, blocks, volume, pairs) in [(1, 9, 12, 4), (8, 73, 100, 65536)] {
            let design = make(bits);
            let sim = start(&World::from(&design.world))?;
            let bytes = sim.world().to_nbt().to_gzip_bytes()?;
            let report = design.replay(&NBTRoot::from_nbt_bytes(&bytes)?.to_world())?;
            assert_eq!(report["blocks"], blocks);
            assert_eq!(report["volume"], volume);
            assert_eq!(report["physical"]["ordered_pairs"], pairs);
        }
        Ok(())
    }

    #[test]
    fn broken_lock_is_detected_even_for_zero_data() -> Result<()> {
        let mut cell = make(1);
        cell.world[Position(1, 1, 1)] = Block::default();
        let sim = start(&World::from(&cell.world))?;
        assert!(cell.check(&sim, false, 0).is_err());
        Ok(())
    }

    // Connect a physical source and load to every bit. Only the test harness
    // lies outside the 10 by 5 footprint. Replace each data lever with a
    // solid pad driven by a repeater. Read each output via another repeater.
    #[test]
    fn word_drives_eight_independent_receivers() -> Result<()> {
        use Direction::*;
        let mut word = make(8);
        let mut w = World3D::new(DimSize(12, 9, 2));
        let shift = |Position(x, y, z)| Position(x + 1, y + 2, z);
        for (p, b) in word.world.iter_block() {
            w[shift(p)] = b;
        }
        word.torch = shift(word.torch);
        for pin in word.inputs.iter_mut().chain(&mut word.outputs) {
            *pin = OutputEndpoint::new(pin.name.clone(), shift(pin.position()));
        }
        for i in 0..8 {
            let d = word.inputs[i].position();
            let q = word.outputs[i].position();
            let (outer, driver, input) = if i < 4 { (0, 1, South) } else { (8, 7, North) };
            w[d] = Block {
                kind: STONE,
                direction: None,
            };
            stand(&mut w, d.0, outer, LEVER, Bottom);
            stand(&mut w, d.0, driver, REPEATER, input);
            word.inputs[i].position[1] = outer;
            let (target, direction) = match word.taps[i] {
                Some(p) => (shift(p), input.inverse()),
                Option::None => (q, w[q].direction),
            };
            let load = target.walk(direction.inverse()).unwrap();
            stand(&mut w, load.0, load.1, REPEATER, direction);
            word.taps[i] = Some(load);
        }
        let mut sim = start(&World::from(&w))?;
        // Let the circuit settle between drives without inserting idle cycles.
        for d in 0..256 {
            word.drive(&mut sim, d, true, d)?;
            word.drive(&mut sim, d, false, d)?;
            word.drive(&mut sim, d ^ 255, false, d)?;
        }
        Ok(())
    }
}
