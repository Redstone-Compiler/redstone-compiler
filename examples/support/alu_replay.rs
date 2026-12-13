//! Specification and NBT replay shared by both physical ALU implementations.
use std::fs;
use std::path::Path;

use eyre::{ensure, WrapErr};
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::{OutputEndpoint, OutputMetadata};
use redstone_compiler::physical_cell::CellGlyph;
use redstone_compiler::transform::place_and_route::local_placer::shared::ExactLayout;
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::{World, World3D};
use serde_json::json;

// Interface bits, LSB first: a, b, op. Output order is c, n, v, y, z.
pub fn expected(width: usize, q: usize) -> usize {
    let mask = (1 << width) - 1;
    let sign = 1 << (width - 1);
    let (a, b, op) = (q & mask, (q >> width) & mask, q >> (2 * width));
    let (r, carry) = match op {
        0 => (a + b, a + b > mask),
        1 => (a.wrapping_sub(b), a >= b),
        2 => (a & b, false),
        3 => (a | b, false),
        4 => (a ^ b, false),
        5 => (a, false),
        6 => (a << 1, a & sign != 0),
        7 => (a >> 1, a & 1 != 0),
        _ => unreachable!(),
    };
    let y = r & mask;
    let v = op < 2 && (a ^ y) & sign != 0 && ((a ^ b) & sign != 0) == (op == 1);
    (carry as usize)
        | ((y & sign != 0) as usize) << 1
        | (v as usize) << 2
        | y << 3
        | ((y == 0) as usize) << (width + 3)
}

pub fn vectors(width: usize) -> Vec<usize> {
    if width == 1 {
        return (0..32)
            .flat_map(|a| (0..32).flat_map(move |b| [a, b]))
            .collect();
    }
    // First replay simultaneous transitions that burnt out a torch on
    // either the earlier matrix or discarded layouts of this ALU.
    let mut out = vec![
        0, 524287, 21930, 207118, 48742, 194498, 129511, 358813, 203978, 371608, 136955, 359555,
        226716, 187940, 299075, 507039, 47974,
    ];
    for (a, b) in [
        (0, 0),
        (255, 1),
        (127, 1),
        (128, 1),
        (128, 255),
        (255, 255),
        (85, 170),
        (170, 85),
        (1, 2),
        (0, 0),
    ] {
        for op in [0, 1, 3, 2, 6, 7, 5, 4, 0] {
            out.push(a | b << 8 | op << 16);
        }
    }
    for a in [0, 1, 127, 128, 170, 85, 254, 255] {
        for b in [0, 1, 127, 128, 170, 85, 254, 255] {
            for op in [0, 1, 3, 2, 6, 7, 5, 4] {
                out.extend([
                    a | (b << 8) | (op << 16),
                    (!a & 255) | ((!b & 255) << 8) | ((op % 2) << 16),
                ]);
            }
        }
    }
    // Cross every ordered opcode change with complementary operands,
    // including the PASS to ADD counterexample 392705 -> 511.
    for from in 0..8 {
        for to in 0..8 {
            for a in [0, 1, 7, 15, 31, 63, 127, 128, 254, 255, 170, 85] {
                for b in [1, 255, a ^ 255] {
                    out.extend([
                        a | (b << 8) | (from << 16),
                        (a ^ 255) | ((b ^ 255) << 8) | (to << 16),
                    ]);
                }
            }
        }
    }
    let mut seed = 9234u32;
    for _ in 0..512 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        out.push((seed as usize) & 524287);
    }
    out
}

pub fn replay(
    name: &str,
    width: usize,
    repeater_delay: usize,
    layout: &ExactLayout,
    dir: &Path,
    read_only: bool,
    mut check_probes: impl FnMut(usize, usize, &World3D) -> eyre::Result<()>,
) -> eyre::Result<serde_json::Value> {
    let d = layout.dim;
    let bus = |prefix: char| (0..width).map(move |i| format!("{prefix}_{i}"));
    let inputs = bus('a')
        .chain(bus('b'))
        .chain((0..3).map(|i| format!("op_{i}")));
    ensure!(
        layout.inputs.iter().map(|(n, _, _)| n.as_str()).eq(inputs),
        "input interface changed"
    );
    let outputs = ["c", "n", "v"]
        .map(String::from)
        .into_iter()
        .chain(bus('y'))
        .chain(["z".to_owned()]);
    ensure!(
        layout.outputs.iter().map(|(n, _)| n.as_str()).eq(outputs),
        "output interface changed"
    );
    let mut doc = layout.to_rcell(name);
    for glyph in doc.glyphs.values_mut() {
        if let CellGlyph::Repeater { delay, .. } = glyph {
            *delay = repeater_delay;
        }
    }
    let world = World::from(&doc.build()?.world);
    let path = dir.join(format!("{name}.nbt"));
    let pins = dir.join(format!("{name}.outputs.json"));
    let inputs = layout
        .inputs
        .iter()
        .map(|(n, p, _)| OutputEndpoint::new(n.clone(), *p))
        .collect::<Vec<_>>();
    let mut metadata = json!(OutputMetadata::new(
        layout
            .outputs
            .iter()
            .map(|(n, p)| OutputEndpoint::new(n.clone(), *p))
            .collect()
    ));
    metadata["inputs"] = json!(inputs);
    let settled = Simulator::from_settled_with_limits_and_trace(&world, 10000, 5000000, 0)?;
    let nbt = settled.world().to_nbt();
    if !read_only {
        fs::write(&pins, serde_json::to_vec_pretty(&metadata)?)?;
        fs::write(dir.join(format!("{name}.rcell")), doc.to_string())?;
        fs::write(&path, nbt.to_gzip_bytes()?)?;
    }
    let saved = NBTRoot::from_nbt_bytes(&fs::read(&path)?)?;
    ensure!(
        serde_json::to_value(&saved)? == serde_json::to_value(&nbt)?,
        "{name} NBT changed"
    );
    ensure!(
        serde_json::from_slice::<serde_json::Value>(&fs::read(pins)?)? == metadata,
        "{name} pins changed"
    );
    let world = saved.to_world();
    let mut sim =
        Simulator::from_preserving_torch_states_with_limits_and_trace(&world, 10000, 5000000, 0)?;
    let torches = world
        .blocks
        .iter()
        .filter_map(|(p, b)| b.kind.is_torch().then_some(*p))
        .collect::<Vec<_>>();
    let walk = vectors(width);
    let mut peak = 0;
    let mut peak_events = 0;
    sim.set_profiling_enabled(true);
    for (step, &q) in walk.iter().enumerate() {
        sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        sim.reset_profile();
        sim.change_state_with_limits(
            inputs
                .iter()
                .enumerate()
                .map(|(bit, input)| (input.position(), q >> bit & 1 != 0))
                .collect(),
            10000,
            5000000,
        )
        .wrap_err_with(|| format!("{step} {q}"))?;
        let profile = sim.profile().unwrap();
        peak = peak.max(profile.event_batches);
        peak_events = peak_events.max(profile.events_processed);
        if let Some(pos) = torches.iter().find(|&&p| sim.is_torch_burned_out(p)) {
            eyre::bail!("burnout {pos:?} at {step} {q}");
        }

        let want = expected(width, q);
        for (i, (n, p)) in layout.outputs.iter().enumerate() {
            ensure!(
                sim.world()[*p].kind.is_powered() == (want >> i & 1 != 0),
                "bad {n} at {step} {q}"
            );
        }
        check_probes(step, q, sim.world())?;
    }
    Ok(json!({
        "blocks": world.blocks.len(),
        "box": [d.0,d.1,d.2],
        "volume": d.0*d.1*d.2,
        "footprint": d.0*d.1,
        "torches": torches.len(),
        "repeaters": world.blocks.iter().filter(|(_,b)|b.kind.is_repeater()).count(),
        "idle_cycles": MANUAL_INPUT_IDLE_CYCLES,
        "peak_event_batches": peak,
        "peak_events": peak_events,
        "drives": walk.len(),
        "distinct_inputs": walk.iter().collect::<std::collections::BTreeSet<_>>().len()
    }))
}

pub fn run(
    program: &str,
    build: impl FnOnce(&Path, bool) -> eyre::Result<serde_json::Value>,
) -> eyre::Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (dir, read_only) = match args.as_slice() {
        [dir] if dir != "--replay" => (Path::new(dir), false),
        [flag, dir] if flag == "--replay" => (Path::new(dir), true),
        _ => eyre::bail!("usage: {program} [--replay] DIR"),
    };
    if !read_only {
        fs::create_dir(dir)
            .wrap_err("expected a fresh output directory with an existing parent")?;
    }
    let report = build(dir, read_only)?;
    if !read_only {
        fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    println!("{report}");
    Ok(())
}
