//! Common integer oracle and transition fixtures for unsigned adders.
use std::collections::HashSet;

use eyre::{ensure, ContextCompat};
use redstone_compiler::output::PlacedWorld;
use redstone_compiler::world::position::Position;
use redstone_compiler::world::simulator::Simulator;
use redstone_compiler::world::World;

pub(crate) const MAX_CYCLES: usize = 4096;
pub(crate) const MAX_EVENTS: usize = 2_000_000;
pub(crate) const SEED: u64 = 0xadd8_2026_1108_0001;
pub(crate) const ADDER8_REGRESSIONS: [((usize, usize), (usize, usize)); 4] = [
    ((63, 60), (93, 162)),
    ((187, 59), (75, 191)),
    ((244, 255), (222, 175)),
    ((252, 248), (139, 127)),
];

fn bit_index(name: &str, bus: &str, width: usize) -> Option<usize> {
    if width == 1 && name == bus {
        return Some(0);
    }
    name.strip_prefix(bus)?
        .trim_matches(|c| c == '_' || c == '[' || c == ']')
        .parse()
        .ok()
}

fn directed_cases(width: usize) -> Vec<(usize, usize)> {
    let mask = (1 << width) - 1;
    let mut cases = vec![
        (0, 0),
        (mask, 0),
        (0, mask),
        (mask, 1),
        (1, mask),
        (mask, mask),
        (mask >> 1, 1),
        (0x55 & mask, 0xaa & mask),
        (0xaa & mask, 0x55 & mask),
    ];
    for bit in 1..=width {
        let carry = (1 << bit) - 1;
        cases.extend([(carry, 1), (1, carry), (carry, mask ^ carry)]);
    }
    cases
}

pub(crate) fn static_cases(width: usize) -> Vec<(usize, usize)> {
    if width <= 4 {
        return (0..1 << width)
            .flat_map(|a| (0..1 << width).map(move |b| (a, b)))
            .collect();
    }
    let mut cases = directed_cases(width);
    let mut state = SEED;
    for _ in 0..256 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        cases.push(((state & 255) as usize, ((state >> 8) & 255) as usize));
    }
    cases
}

pub(crate) fn validate_interface(placed: &PlacedWorld, width: usize) -> eyre::Result<()> {
    ensure!(
        placed.inputs.len() == 2 * width && placed.outputs.len() == width + 1,
        "adder interface width mismatch"
    );
    let size = placed.world.size;
    let mut positions = HashSet::new();
    for pin in placed.inputs.iter().chain(&placed.outputs) {
        let [x, y, z] = pin.position;
        ensure!(
            x < size.0 && y < size.1 && z < size.2 && positions.insert(pin.position),
            "duplicate or out-of-bounds pin {} at {:?}",
            pin.name,
            pin.position
        );
    }
    let mut inputs = HashSet::new();
    for input in &placed.inputs {
        let endpoint = ["a", "b"]
            .into_iter()
            .find_map(|bus| bit_index(&input.name, bus, width).map(|bit| (bus, bit)))
            .context("unrecognized adder input")?;
        ensure!(
            endpoint.1 < width && inputs.insert(endpoint),
            "duplicate or out-of-range adder input {}",
            input.name
        );
    }
    let mut outputs = HashSet::new();
    for output in &placed.outputs {
        let bit = bit_index(&output.name, "sum", width + 1).context("unrecognized sum output")?;
        ensure!(
            bit <= width && outputs.insert(bit),
            "duplicate or out-of-range sum output {}",
            output.name
        );
    }
    Ok(())
}

pub(crate) fn drive_and_check(
    sim: &mut Simulator,
    placed: &PlacedWorld,
    torches: &[Position],
    width: usize,
    a: usize,
    b: usize,
) -> eyre::Result<()> {
    let inputs = placed
        .inputs
        .iter()
        .map(|input| {
            if let Some(bit) = bit_index(&input.name, "a", width) {
                Ok((input.position(), a & (1 << bit) != 0))
            } else {
                let bit = bit_index(&input.name, "b", width).context("unknown operand input")?;
                Ok((input.position(), b & (1 << bit) != 0))
            }
        })
        .collect::<eyre::Result<Vec<_>>>()?;
    sim.drive_inputs_with_limits(inputs, MAX_CYCLES, MAX_EVENTS)?;
    // The reference is integer arithmetic, independent of graph lowering.
    let expected = a + b;
    for output in &placed.outputs {
        let bit = bit_index(&output.name, "sum", width + 1).context("unknown sum output")?;
        ensure!(
            sim.world()[output.position()].kind.is_powered() == (expected & (1 << bit) != 0),
            "adder {width}-bit mismatch: {a}+{b}={expected}, output={}",
            output.name
        );
    }
    if let Some(pos) = torches.iter().find(|&&p| sim.is_torch_burned_out(p)) {
        eyre::bail!("adder {width}-bit torch burnout after {a}+{b} at {pos:?}");
    }
    Ok(())
}

// The circuit is stationary. Cache just the positions that can burn out instead
// of allocating and scanning the entire bounding box after every drive.
pub(crate) fn torch_positions(world: &World) -> Vec<Position> {
    world
        .blocks
        .iter()
        .filter_map(|(p, b)| b.kind.is_torch().then_some(*p))
        .collect()
}
