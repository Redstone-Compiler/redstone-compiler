//! Build a byte ALU with one vertical slice per bit and shared opcode towers.
#[path = "support/alu_replay.rs"]
mod alu_replay;
#[path = "support/alu_stack.rs"]
mod alu_stack;
use alu_stack::*;
use eyre::ensure;
use serde_json::json;

// One and two ticks burn out torches in the zero flag tower.
const DELAY: usize = 3;

#[derive(Clone, Copy, Default)]
struct Slice {
    ripple: bool,
    result: usize,
    left: usize,
    right: usize,
    carry: usize,
    overflow: usize,
}

// Evaluate the column descriptions without simulating dust or timing.
// Only the two flag towers terminate directly in positive SUB/ADD rails.
fn slice(op: usize, a: bool, b: bool, cin: bool) -> Slice {
    let selected = |x| {
        SELECT
            .iter()
            .find(|&&(t, _, _)| x == t)
            .is_some_and(|&(_, value, mask)| op & mask == value)
    };
    let rails = [cin, !cin, b, !b, a, !a, selected(43), selected(41)];
    let active = |terms: Terms| {
        terms.iter().any(|&(x, rows)| {
            let enabled = match x {
                2..=10 => RIPPLE_SELECT
                    .iter()
                    .all(|&(t, v)| (t - x).abs() != 1 || op & 1 == v),
                12..=38 => selected(x - 1) || selected(x + 1),
                _ => true,
            };
            enabled && rows.iter().all(|r| rails[(r / 2) as usize])
        })
    };
    Slice {
        ripple: active(RIPPLE),
        result: active(RESULT) as usize,
        left: active(LEFT) as usize,
        right: active(RIGHT) as usize,
        carry: active(CARRY) as usize,
        overflow: active(OVERFLOW) as usize,
    }
}

fn ripple_in(q: usize, bit: usize) -> bool {
    let mask = (1 << bit) - 1;
    let (a, b) = (q & mask, (q >> 8) & mask);
    if q >> 16 & 1 == 0 {
        a + b > mask
    } else {
        a < b
    }
}

fn check_logic() -> eyre::Result<usize> {
    let table: [Slice; 64] =
        std::array::from_fn(|i| slice(i >> 3, i & 4 != 0, i & 2 != 0, i & 1 != 0));
    let cases = 1 << 19;
    for q in 0..cases {
        let mut cin = false;
        let (mut local, mut left, mut right) = (0, 0, 0);
        let mut top = Slice::default();
        for bit in 0..8 {
            ensure!(cin == ripple_in(q, bit), "bad ripple at {q} bit {bit}");
            let a = q >> bit & 1;
            let b = q >> (bit + 8) & 1;
            top = table[(q >> 16) * 8 + 4 * a + 2 * b + cin as usize];
            cin = top.ripple;
            local |= top.result << bit;
            left |= top.left << bit;
            right |= top.right << bit;
        }
        let y = local | (left << 1 & 255) | (right >> 1);
        let carry = top.carry | (left >> 7) | (right & 1);
        let result = carry | (y >> 7) << 1 | top.overflow << 2 | y << 3 | ((y == 0) as usize) << 11;
        ensure!(
            result == alu_replay::expected(8, q),
            "incorrect product logic at {q}"
        );
    }
    Ok(cases)
}

fn main() -> eyre::Result<()> {
    alu_replay::run("stacked_alu", |dir, read_only| {
        let cases = check_logic()?;
        let (layout, probes) = stack();
        let d = layout.dim;
        ensure!(
            layout.cells.len() <= 8856 && d.0 * d.1 <= 2144 && d.2 <= 73,
            "stack size regression"
        );
        ensure!(probes.len() == 8, "missing carry taps");
        let mut report = alu_replay::replay(
            "stacked-alu8",
            8,
            DELAY,
            &layout,
            dir,
            read_only,
            |step, q, world| {
                for (bit, &p) in probes.iter().enumerate() {
                    ensure!(
                        world[p].kind.is_powered() == ripple_in(q, bit),
                        "bad ripple at bit {bit}, step {step}, input {q}"
                    );
                }
                Ok(())
            },
        )?;
        report["logic_cases"] = json!(cases);
        report["probes"] = json!(probes.len());
        Ok(report)
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn every_operation_and_operand_pair() -> eyre::Result<()> {
        assert_eq!(check_logic()?, 8 * 256 * 256);
        Ok(())
    }

    #[test]
    fn replay_rejects_swapped_bus_order() {
        let (mut layout, _) = stack();
        layout.inputs.swap(0, 1);
        let err = alu_replay::replay(
            "stacked-alu8",
            8,
            DELAY,
            &layout,
            Path::new("test/compact"),
            true,
            |_, _, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "input interface changed");
    }

    #[test]
    fn replay_rejects_aliased_probes() {
        let (mut layout, _) = stack();
        // N and Y7 share a tap by design. Connecting Y6 to that same tap
        // leaves every physical block intact but corrupts the pin map.
        let y7 = layout
            .outputs
            .iter()
            .find(|(name, _)| name == "y_7")
            .unwrap()
            .1;
        layout
            .outputs
            .iter_mut()
            .find(|(name, _)| name == "y_6")
            .unwrap()
            .1 = y7;
        let err = alu_replay::replay(
            "stacked-alu8",
            8,
            DELAY,
            &layout,
            Path::new("test/compact"),
            true,
            |_, _, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "stacked-alu8 pins changed");
    }
}
