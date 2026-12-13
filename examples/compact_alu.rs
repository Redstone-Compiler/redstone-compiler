//! Construct one- and eight-bit ALUs, check their truth tables and drive the saved NBTs.
#[path = "support/alu_replay.rs"]
mod alu_replay;
#[path = "support/alu_slice.rs"]
mod alu_slice;
#[path = "support/alu_tracks.rs"]
mod alu_tracks;
use std::fs;
use std::path::Path;

use alu_replay::expected;
#[cfg(test)]
use alu_replay::vectors;
use alu_slice::Circuit;
use eyre::ensure;
use serde_json::json;

fn check_logic(width: usize, c: &Circuit) -> eyre::Result<usize> {
    let cases = 1usize << (2 * width + 3);
    let bus = |prefix: &str| {
        (0..width)
            .map(|i| format!("{prefix}_{i}"))
            .collect::<Vec<_>>()
    };
    ensure!(
        c.inputs.keys().eq(bus("a")
            .iter()
            .chain(bus("b").iter())
            .chain(["op_0", "op_1", "op_2"].map(str::to_owned).iter())),
        "input interface changed"
    );
    let mut outputs = vec!["c".to_owned(), "n".to_owned(), "v".to_owned()];
    outputs.extend(bus("y"));
    outputs.push("z".into());
    ensure!(c.outputs.keys().eq(&outputs), "output interface changed");
    let mut values = vec![false; c.gates.len()];
    for q in 0..cases {
        c.eval(q, &mut values);
        let result = c
            .outputs
            .values()
            .enumerate()
            .map(|(b, &s)| (values[s] as usize) << b)
            .sum::<usize>();
        ensure!(result == expected(width, q), "logic {width} {q} {result}");
    }
    Ok(cases)
}

fn build(width: usize, dir: &Path, read_only: bool) -> eyre::Result<serde_json::Value> {
    let c = Circuit::alu(width);
    let cases = check_logic(width, &c)?;
    let mut values = vec![false; c.gates.len()];
    // Chosen by offline comparison of bounding volume, block count and
    // continuous switch replay. No saved layout is read by the placer.
    let seed = if width == 1 { 12 } else { 119 };
    let tracks = alu_tracks::pack(&c, seed);
    let opcode_pitch = if width == 1 { 0 } else { 12 };
    let (layout, probes) = alu_tracks::layout(&c, &tracks, opcode_pitch)?;
    let d = layout.dim;
    let (max_blocks, max_volume) = if width == 1 {
        (1941, 12_328)
    } else {
        (24_539, 164_696)
    };
    ensure!(
        layout.cells.len() <= max_blocks && d.0 * d.1 * d.2 <= max_volume,
        "ALU size regression at width {width}"
    );
    let name = format!("compact-alu{width}");

    let mut report = alu_replay::replay(
        &name,
        width,
        4,
        &layout,
        dir,
        read_only,
        |step, q, world| {
            c.eval(q, &mut values);
            for (i, &p) in probes.iter().enumerate() {
                ensure!(
                    world[p].kind.is_powered() != values[i],
                    "rail {i} {p:?} {:?} expected inverse of {} at {step} {q}",
                    c.gates[i],
                    values[i]
                );
            }

            Ok(())
        },
    )?;
    if !read_only {
        fs::write(
            dir.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&json!({"circuit":c,"tracks":tracks}))?,
        )?;
    }
    report["nor_gates"] = json!(c.gates.len() - c.inputs.len());
    report["layout_seed"] = json!(seed);
    report["opcode_prefix_repeaters"] = json!([2 * opcode_pitch, opcode_pitch, 0]);
    report["logic_cases"] = json!(cases);
    report["probes"] = json!(probes.len());
    Ok(report)
}

fn main() -> eyre::Result<()> {
    alu_replay::run("compact_alu", |dir, read_only| {
        let one = build(1, dir, read_only)?;
        let eight = build(8, dir, read_only)?;
        Ok(json!({"alu1":one,"alu8":eight}))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_and_flags() -> eyre::Result<()> {
        // Includes interior carry and both shift directions even at two bits.
        for width in [1, 2, 4, 8] {
            check_logic(width, &Circuit::alu(width))?;
        }
        Ok(())
    }

    #[test]
    fn detect_aliased_result_bits() {
        let mut c = Circuit::alu(4);
        let y = c.outputs["y_3"];
        c.outputs.insert("y_2".into(), y);
        assert!(check_logic(4, &c).is_err());
    }

    #[test]
    fn every_single_bit_transition() {
        let walk = vectors(1);
        let pairs = walk
            .chunks_exact(2)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(pairs.len(), 32 * 32);
        assert!(walk.iter().all(|&q| q < 32));
    }
}
