//! Four 8-bit words with independent binary read and write addresses.
//! See docs/compact_registers.md for the level-sensitive write protocol.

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
const TORCH: BlockKind = BlockKind::Torch { is_on: true };
const CYCLES: usize = 256;
const EVENTS: usize = 60_000;

const BITS: usize = 8;
const WORDS: usize = 4;
const BIT_PITCH: usize = 4;
const WORD_PITCH: usize = 5;
const FIRST_X: usize = 11;
const FIRST_Y: usize = 4;
const LAST_X: usize = FIRST_X + BIT_PITCH * (BITS - 1);
const LAST_Y: usize = FIRST_Y + WORD_PITCH * (WORDS - 1);
const WIDTH: usize = LAST_X + 13;
const HEIGHT: usize = LAST_Y + 3;

fn put(w: &mut World3D, x: usize, y: usize, z: usize, kind: BlockKind, direction: Direction) {
    let p = Position(x, y, z);
    assert!(w[p].kind.is_air(), "overlap at {p:?}");
    w[p] = Block { kind, direction };
}

fn stand(w: &mut World3D, x: usize, y: usize, z: usize, kind: BlockKind, direction: Direction) {
    put(w, x, y, z - 1, STONE, Direction::None);
    put(w, x, y, z, kind, direction);
}

// Direction points towards the repeater's input. None lays plain dust.
fn wire(w: &mut World3D, x: usize, y: usize, z: usize, input: Direction) {
    let kind = if input == Direction::None {
        DUST
    } else {
        REPEATER
    };
    stand(w, x, y, z, kind, input);
}

struct Registers {
    world: World3D,
    // Little-endian D, WA, RA, then WE. Same order as the packed drive.
    inputs: Vec<OutputEndpoint>,
    outputs: Vec<OutputEndpoint>,
    cells: Vec<Position>,
}

fn column(w: &mut World3D, x: usize, cells: &mut Vec<Position>) {
    use Direction::*;
    // Each Q rail touches the next D rail. Interleave repeaters and dust
    // so adjacent dust never joins. Leave dust at every tap. The two
    // outside rails have no neighbour and need just one strength boost.
    stand(w, x, FIRST_Y - 3, 3, LEVER, Bottom);
    for y in FIRST_Y - 2..=LAST_Y {
        let boost = if x == FIRST_X {
            y == FIRST_Y + 7
        } else {
            matches!(y % WORD_PITCH, 1 | 3)
        };
        wire(w, x, y, 3, if boost { South } else { None });
    }
    for y in FIRST_Y - 1..=LAST_Y {
        let boost = if x == LAST_X {
            y == FIRST_Y + 7
        } else {
            matches!(y % WORD_PITCH, 0 | 2 | 4)
        };
        wire(w, x + 3, y, 3, if boost { South } else { None });
    }
    put(w, x + 3, LAST_Y + 1, 3, STONE, None);
    put(w, x + 3, LAST_Y + 2, 3, TORCH, South);

    for j in 0..WORDS {
        let y = FIRST_Y + WORD_PITCH * j;
        // Step D down to the storage repeater. Its side input receives
        // the row lock. The next solid block is powered by stored 1 OR
        // read mismatch, so only a selected zero lights the torch above
        // the read gate's negative-Y face. Its cap feeds the upper Q rail.
        wire(w, x + 1, y, 2, None);
        wire(w, x + 2, y, 1, West);
        wire(w, x + 2, y - 1, 1, South);
        put(w, x + 3, y, 1, STONE, None);
        wire(w, x + 3, y + 1, 1, North);
        put(w, x + 3, y - 1, 1, TORCH, North);
        cells.push(Position(x + 2, y, 1));
    }
}

fn controls(w: &mut World3D, inputs: &mut Vec<OutputEndpoint>) {
    use Direction::*;
    for (name, x, first, last) in [
        ("wa_0", 0, 2, LAST_Y - 1),
        ("wa_1", 3, 0, LAST_Y - 3),
        ("ra_0", WIDTH - 1, 4, LAST_Y + 1),
        ("ra_1", WIDTH - 5, 4, LAST_Y + 1),
        ("we", 6, 2, LAST_Y - 1),
    ] {
        stand(w, x, first, 1, LEVER, Bottom);
        inputs.push(OutputEndpoint::new(name.into(), Position(x, first, 1)));
        for y in first + 1..=last {
            // At pitch three, isolate the backs of adjacent decoder taps.
            let boost = match x {
                3 => matches!(y % WORD_PITCH, 2 | 3),
                6 => matches!(y % WORD_PITCH, 1 | 2),
                _ => y == 12,
            };
            wire(w, x, y, 1, if boost { South } else { None });
        }
    }
}

// Each row has two independent mismatch signals. WA != row or !WE locks
// all eight cells. RA != row suppresses all eight read taps.
fn row(w: &mut World3D, j: usize, read: bool) {
    use Direction::*;
    let center = FIRST_Y + WORD_PITCH * j;
    let y = if read { center + 2 } else { center - 2 };
    let source = if read { East } else { West };
    let pins: &[usize] = if read {
        &[WIDTH - 1, WIDTH - 5]
    } else {
        &[0, 3, 6]
    };
    for (i, &x) in pins.iter().enumerate() {
        let side = if read { x - 1 } else { x + 1 };
        let tap = if read { x - 2 } else { x + 2 };
        let ty = if x == 0 || x == 6 { y + 1 } else { y - 1 };
        wire(w, side, ty, 1, source);
        put(w, tap, ty, 1, STONE, None);
        // A required 1 contributes an inverted input via a side torch.
        // A required 0 contributes the input directly via dust on top.
        if i == 2 || j >> i & 1 != 0 {
            put(w, tap, y, 1, TORCH, if ty > y { North } else { South });
        } else {
            put(w, tap, ty, 2, DUST, None);
        }
    }
    // OR the taps on an overpass, then step down to the row bus.
    let bridge = if read { WIDTH - 7..=WIDTH - 3 } else { 2..=8 };
    for x in bridge {
        wire(w, x, y, 3, None);
    }
    wire(w, if read { WIDTH - 8 } else { 9 }, y, 2, None);

    let span = if read {
        FIRST_X + 3..=LAST_X + 4
    } else {
        FIRST_X - 1..=LAST_X + 2
    };
    for x in span {
        // Adjacent rows share an edge. Lock taps need dust at offset 2
        // and read taps need it at offset 3. The first and last buses
        // have no neighbour. Keep a repeater beside every read torch.
        let offset = (x + BIT_PITCH - FIRST_X) % BIT_PITCH;
        let boost = if read && j == WORDS - 1 {
            (x - FIRST_X) % 12 == 4
        } else if !read && j == 0 {
            offset == 3
        } else if read {
            matches!(offset, 1 | 2)
        } else {
            matches!(offset, 0 | 3)
        };
        wire(w, x, y, 1, if boost { source } else { None });
    }
}

fn make() -> Registers {
    let mut world = World3D::new(DimSize(WIDTH, HEIGHT, 4));
    let mut inputs = vec![];
    let mut outputs = vec![];
    let mut cells = vec![];
    for i in 0..BITS {
        let x = FIRST_X + BIT_PITCH * i;
        column(&mut world, x, &mut cells);
        inputs.push(OutputEndpoint::new(
            format!("d_{i}"),
            Position(x, FIRST_Y - 3, 3),
        ));
        outputs.push(OutputEndpoint::new(
            format!("q_{i}"),
            Position(x + 3, LAST_Y + 2, 3),
        ));
    }
    controls(&mut world, &mut inputs);
    for j in 0..WORDS {
        row(&mut world, j, false);
        row(&mut world, j, true);
    }
    Registers {
        world,
        inputs,
        outputs,
        cells,
    }
}

impl Registers {
    fn check(
        &self,
        sim: &Simulator,
        wa: usize,
        ra: usize,
        we: bool,
        words: &[usize; WORDS],
    ) -> Result<()> {
        for (idx, &p) in self.cells.iter().enumerate() {
            let (i, j) = (idx / WORDS, idx % WORDS);
            let bit = words[j] >> i & 1 != 0;
            let locked = !(we && wa == j);
            let kind = sim.world()[p].kind;
            ensure!(
                matches!(kind,BlockKind::Repeater{is_locked,is_on,..} if is_locked==locked && is_on==bit),
                "cell {i}, row {j} at {p:?} expected {bit}, lock={locked}, got {kind:?}"
            );
        }
        for (i, o) in self.outputs.iter().enumerate() {
            let bit = words[ra] >> i & 1 != 0;
            let kind = sim.world()[o.position()].kind;
            ensure!(
                kind.is_powered() == bit,
                "q_{i} reading row {ra} expected {bit}, got {kind:?}"
            );
        }
        Ok(())
    }

    fn export(&self) -> Result<NBTRoot> {
        let world = World::from(&self.world);
        let sim = Simulator::from_settled_with_limits_and_trace(&world, CYCLES, EVENTS, 0)?;
        self.check(&sim, 0, 0, false, &[0; WORDS])?;
        Ok(sim.world().to_nbt())
    }

    fn replay(&self, world: &World) -> Result<Value> {
        let mut sim = Simulator::from_preserving_torch_states_with_limits_and_trace(
            world, CYCLES, EVENTS, 0,
        )?;
        let torches = world
            .blocks
            .iter()
            .filter_map(|(p, b)| b.kind.is_torch().then_some(*p))
            .collect::<Vec<_>>();
        let mut words = [0; WORDS];
        self.check(&sim, 0, 0, false, &words)?;
        sim.set_profiling_enabled(true);
        let mut peak = [[0; 2]; 2];
        let mut previous_we = 0;
        let mut drives = 0;
        let mut seen = vec![false; 1 << self.inputs.len()];
        let mut step = |d: usize, wa: usize, ra: usize, we: bool| -> Result<()> {
            drives += 1;
            let state = d | (wa << 8) | (ra << 10) | ((we as usize) << 12);
            seen[state] = true;
            let switches = self
                .inputs
                .iter()
                .enumerate()
                .map(|(bit, p)| (p.position(), state >> bit & 1 != 0))
                .collect();
            sim.reset_profile();
            sim.change_state_with_limits(switches, CYCLES, EVENTS)?;
            if we {
                words[wa] = d;
            }
            self.check(&sim, wa, ra, we, &words).wrap_err_with(|| {
                format!("drive {drives} d={d} wa={wa} ra={ra} we={we} words {words:?}")
            })?;
            if let Some(p) = torches.iter().find(|&&p| sim.is_torch_burned_out(p)) {
                eyre::bail!("burnout at {p:?}");
            }
            sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
            let entry = &mut peak[previous_we][we as usize];
            *entry = (*entry).max(sim.profile().unwrap().event_batches);
            previous_we = we as usize;
            Ok(())
        };
        // Distinct values per row expose mux errors. Change data with WE
        // open, then read every row both while writing and while locked.
        for v in 0..256 {
            for (wa, mask) in [0, 0x55, 0xaa, 0xff].into_iter().enumerate() {
                let d = v ^ mask;
                step(d, wa, wa, false)?;
                step(d, wa, wa, true)?;
                step(d ^ 255, wa, wa, true)?;
                for ra in 0..WORDS {
                    step(d, wa, ra, true)?;
                }
                step(d, wa, wa, false)?;
                for ra in 0..WORDS {
                    step(d ^ 255, wa, ra, false)?;
                }
            }
        }
        // With four distinct bytes held, exercise every ordered pair of
        // (WA,RA) combinations in one uninterrupted session.
        for old in 0..16 {
            for new in 0..16 {
                for addr in [old, new] {
                    step(addr ^ 255, addr & 3, addr >> 2, false)?;
                }
            }
        }
        ensure!(seen.iter().all(|&s| s), "incomplete switch coverage");
        let DimSize(x, y, z) = self.world.size;
        Ok(json!({
            "words":WORDS,"bits_per_word":BITS,"dim":[x,y,z],"volume":x*y*z,"footprint":x*y,
            "blocks":world.blocks.len(),"torches":torches.len(),
            "levers":world.blocks.iter().filter(|(_,b)| b.kind.is_switch()).count(),
            "repeaters":world.blocks.iter().filter(|(_,b)| b.kind.is_repeater()).count(),
            "dust":world.blocks.iter().filter(|(_,b)| b.kind.is_redstone()).count(),
            "physical":{"switch_vectors":seen.len(),"drives":drives,"idle_cycles":MANUAL_INPUT_IDLE_CYCLES,
                "peak_event_batches":{"hold":peak[0][0],"open":peak[0][1],"close":peak[1][0],"transparent":peak[1][1]}}
        }))
    }
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (dir, read_only) = match args.as_slice() {
        [dir] if dir != "--replay" => (Path::new(dir), false),
        [flag, dir] if flag == "--replay" => (Path::new(dir), true),
        _ => eyre::bail!("usage: compact_registers [--replay] DIR"),
    };
    let design = make();
    let nbt = design.export()?;
    let path = dir.join("compact-registers.nbt");
    let pins = dir.join("compact-registers.outputs.json");
    let mut meta = json!(OutputMetadata::new(design.outputs.clone()));
    meta["inputs"] = json!(design.inputs);
    if !read_only {
        fs::create_dir(dir)
            .wrap_err("expected a fresh output directory with an existing parent")?;
        fs::write(&path, nbt.to_gzip_bytes()?)?;
        fs::write(&pins, serde_json::to_vec_pretty(&meta)?)?;
    }
    let saved = NBTRoot::from_nbt_bytes(&fs::read(path)?)?;
    ensure!(
        serde_json::to_value(&saved)? == serde_json::to_value(&nbt)?,
        "register NBT changed"
    );
    ensure!(
        serde_json::from_slice::<Value>(&fs::read(&pins)?)? == meta,
        "register pins changed"
    );
    let report = design.replay(&saved.to_world())?;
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
    fn saved_registers_cover_every_switch_vector() -> Result<()> {
        let design = make();
        let bytes = design.export()?.to_gzip_bytes()?;
        let report = design.replay(&NBTRoot::from_nbt_bytes(&bytes)?.to_world())?;
        assert_eq!(report["blocks"], 1770);
        assert_eq!(report["dim"], json!([52, 22, 4]));
        assert_eq!(report["physical"]["switch_vectors"], 8192);
        assert_eq!(report["physical"]["drives"], 12800);
        Ok(())
    }

    #[test]
    fn missing_lock_detected_even_when_all_cells_are_zero() {
        let mut design = make();
        design.world[Position(FIRST_X + 2, FIRST_Y - 1, 1)] = Block::default();
        assert!(design.export().is_err());
    }

    #[test]
    fn missing_read_gate_detected_when_words_diverge() -> Result<()> {
        let mut design = make();
        design.world[Position(FIRST_X + 3, FIRST_Y + WORD_PITCH + 1, 1)] = Block::default();
        let err = design.replay(&design.export()?.to_world()).unwrap_err();
        assert!(format!("{err:#}").contains("q_0 reading row 0"));
        Ok(())
    }

    #[test]
    fn external_drivers_and_loads() -> Result<()> {
        use Direction::*;
        let mut design = make();
        let mut w = World3D::new(DimSize(WIDTH, HEIGHT + 2, 4));
        let shift = |Position(x, y, z)| Position(x, y + 1, z);
        for (p, b) in design.world.iter_block() {
            w[shift(p)] = b;
        }
        for p in &mut design.cells {
            *p = shift(*p);
        }
        // Drive every port through a repeater in the lever's old place.
        // The test levers sit one block behind the repeaters.
        for input in &design.inputs {
            let p = input.position();
            w[shift(p)] = Block {
                kind: REPEATER,
                direction: South,
            };
            stand(&mut w, p.0, p.1, p.2, LEVER, Bottom);
        }
        // Check the receiving repeaters one step beyond the output torches.
        for q in &mut design.outputs {
            q.position[1] += 2;
            let p = q.position();
            stand(&mut w, p.0, p.1, p.2, REPEATER, South);
        }
        design.world = w;
        design.replay(&design.export()?.to_world())?;
        Ok(())
    }
}
