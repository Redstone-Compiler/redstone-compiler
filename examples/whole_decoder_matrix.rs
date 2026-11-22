//! Construct a shared two-level literal/term matrix from the lowered RTL graph.
//! Geometry is deterministic, NOT a free whole-box Exact solution.
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use eyre::{ensure, ContextCompat};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::output::{OutputEndpoint, PlacedWorld};
use redstone_compiler::transform::place_and_route::local_placer::exact::{
    CellKind, ExactLayout, ExactLocalPlacer,
};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::Simulator;
use redstone_compiler::world::World;
#[path = "support/decoder_verify.rs"]
mod decoder_verify;

fn put(c: &mut BTreeMap<Position, CellKind>, p: Position, k: CellKind) -> eyre::Result<()> {
    if let Some(old) = c.insert(p, k) {
        ensure!(old == k, "collision {p:?}: {old:?} / {k:?}");
    }
    Ok(())
}
fn wire(c: &mut BTreeMap<Position, CellKind>, p: Position, k: CellKind) -> eyre::Result<()> {
    put(c, Position(p.0, p.1, p.2 - 1), CellKind::Solid)?;
    put(c, p, k)
}
fn main() -> eyre::Result<()> {
    let started = Instant::now();
    let directory = PathBuf::from(
        std::env::args()
            .nth(1)
            .context("fresh output directory required")?,
    );
    ensure!(!directory.exists(), "fresh directory required");
    std::fs::create_dir_all(&directory)?;
    let source = format!(
        "{}\n{}",
        include_str!("../test/alu_display/bcd_to_7seg_minimized.v"),
        include_str!("../test/alu_display/bcd_digit_to_7seg.v")
    );
    let graph = LogicalDesign::from_verilog_source(&source)?.lower_flat_logic_graph()?;
    let original = ExactLocalPlacer::new(&graph)?;
    let netlist = original.netlist().flatten_positive_logic()?;
    let values = netlist.net_values();
    let functions = values
        .iter()
        .map(|v| {
            v.iter()
                .enumerate()
                .fold(0u64, |f, (i, &on)| f | (u64::from(on) << i))
        })
        .collect::<Vec<_>>();
    let terms = netlist
        .outputs
        .iter()
        .flat_map(|(_, n)| netlist.nets[*n].gate_inputs.iter().map(|&n| functions[n]))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    // Each final NOR argument must be a cube. Its complement is a clause:
    // a shared OR of primary literals, followed by the final AND/NOR plane.
    let mut literals = Vec::new();
    for &function in &terms {
        ensure!(
            function != 0 && function != 0xffff,
            "constant cube unsupported"
        );
        let fixed = (0..4)
            .filter_map(|bit| {
                let all_one = (0..16)
                    .filter(|c| function & (1 << c) != 0)
                    .all(|c| c & (1 << bit) != 0);
                let all_zero = (0..16)
                    .filter(|c| function & (1 << c) != 0)
                    .all(|c| c & (1 << bit) == 0);
                if all_one {
                    Some((bit, true))
                } else if all_zero {
                    Some((bit, false))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        let reconstructed = (0..16)
            .filter(|c| fixed.iter().all(|(b, v)| (c & (1 << b) != 0) == *v))
            .fold(0u64, |f, c| f | (1 << c));
        ensure!(
            reconstructed == function,
            "non-cube intermediate {function:04x}"
        );
        literals.push(fixed);
    }
    let consumers = netlist
        .outputs
        .iter()
        .map(|(name, n)| {
            let bit = name.strip_prefix("seg_").unwrap().parse::<usize>().unwrap();
            let selected = netlist.nets[*n]
                .gate_inputs
                .iter()
                .map(|&n| terms.iter().position(|&f| f == functions[n]).unwrap())
                .collect::<BTreeSet<_>>();
            for case in 0..16 {
                let actual = selected.iter().all(|&t| terms[t] & (1 << case) == 0);
                ensure!(
                    actual == values[*n][case]
                        && actual == (decoder_verify::MASKS[case] & (1 << bit) != 0),
                    "logical matrix mismatch"
                );
            }
            Ok((name.clone(), bit, selected))
        })
        .collect::<eyre::Result<Vec<_>>>()?;
    let mut cells = BTreeMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    // Eight horizontal literal rails; only four physical switches.
    for bit in 0..4 {
        let y = 8 * bit;
        let p = Position(0, y, 1);
        put(&mut cells, p, CellKind::Switch(Direction::East))?;
        put(&mut cells, Position(1, y, 1), CellKind::Solid)?;
        inputs.push((format!("digit_{bit}"), p, Direction::East));
        put(
            &mut cells,
            Position(1, y + 1, 1),
            CellKind::Torch(Direction::South),
        )?;
        for yy in y + 2..=y + 4 {
            wire(&mut cells, Position(1, yy, 1), CellKind::Dust)?;
        }
        for positive in [true, false] {
            let row = y + if positive { 0 } else { 4 };
            let last = literals
                .iter()
                .enumerate()
                .filter(|(_, ls)| ls.contains(&(bit, positive)))
                .map(|(t, _)| 4 + 4 * t)
                .max()
                .context("unused literal rail")?;
            for x in 2..=last {
                wire(
                    &mut cells,
                    Position(x, row, 1),
                    if x >= 6 && (x - 6) % 12 == 0 {
                        CellKind::Repeater(Direction::West)
                    } else {
                        CellKind::Dust
                    },
                )?;
            }
        }
    }
    let mut term_sites = Vec::new();
    for (t, ls) in literals.iter().enumerate() {
        let x = 4 + 4 * t;
        let first = ls
            .iter()
            .map(|&(bit, positive)| 8 * bit + if positive { 0 } else { 4 })
            .min()
            .unwrap()
            + 2;
        let last = consumers
            .iter()
            .filter(|(_, _, ts)| ts.contains(&t))
            .map(|(_, bit, _)| 36 + 4 * bit)
            .max()
            .unwrap();
        for y in first..=last {
            wire(
                &mut cells,
                Position(x + 1, y, 3),
                if y >= 7 && (y - 7) % 12 == 0 {
                    CellKind::Repeater(Direction::South)
                } else {
                    CellKind::Dust
                },
            )?;
        }
        for &(bit, positive) in ls {
            let y = 8 * bit + if positive { 0 } else { 4 };
            wire(
                &mut cells,
                Position(x, y + 1, 1),
                CellKind::Repeater(Direction::South),
            )?;
            put(&mut cells, Position(x, y + 2, 1), CellKind::Solid)?;
            put(
                &mut cells,
                Position(x + 1, y + 2, 1),
                CellKind::Torch(Direction::West),
            )?;
        }
        term_sites.push(Position(x + 1, 32, 3));
    }
    for (name, bit, selected) in &consumers {
        let y = 36 + 4 * bit;
        let first = 5 + 4 * selected.iter().next().unwrap() + 2;
        let last = 5 + 4 * selected.iter().next_back().unwrap() + 2;
        for x in first..=last {
            wire(
                &mut cells,
                Position(x, y + 1, 5),
                if x >= 9 && (x - 9) % 12 == 0 {
                    CellKind::Repeater(Direction::West)
                } else {
                    CellKind::Dust
                },
            )?;
        }
        for &t in selected {
            let x = 5 + 4 * t;
            wire(
                &mut cells,
                Position(x + 1, y, 3),
                CellKind::Repeater(Direction::West),
            )?;
            put(&mut cells, Position(x + 2, y, 3), CellKind::Solid)?;
            put(
                &mut cells,
                Position(x + 2, y + 1, 3),
                CellKind::Torch(Direction::South),
            )?;
        }
        let output = Position(last + 1, y + 1, 4);
        put(&mut cells, output, CellKind::Torch(Direction::West))?;
        outputs.push((name.clone(), output));
    }
    let dim = DimSize(
        cells.keys().map(|p| p.0).max().unwrap() + 1,
        cells.keys().map(|p| p.1).max().unwrap() + 1,
        6,
    );
    let layout = ExactLayout {
        dim,
        cells,
        inputs,
        outputs,
        signals: BTreeMap::new(),
        delays: BTreeMap::new(),
    };
    let document = layout.to_rcell("rtl-two-level-matrix");
    std::fs::write(directory.join("decoder.rcell"), document.to_string())?;
    std::fs::write(directory.join("source.v"), source)?;
    std::fs::write(directory.join("netlist.nor"), netlist.to_text())?;
    let build = document.build()?;
    let placed = PlacedWorld {
        world: build.world,
        inputs: layout
            .inputs
            .iter()
            .map(|(n, p, _)| OutputEndpoint::new(n.clone(), *p))
            .collect(),
        outputs: layout
            .outputs
            .iter()
            .map(|(n, p)| OutputEndpoint::new(n.clone(), *p))
            .collect(),
    };
    for value in 0..16 {
        let mut sim = Simulator::from_settled_with_limits_and_trace(
            &World::from(&placed.world),
            4096,
            2_000_000,
            0,
        )?;
        sim.drive_inputs_with_limits(
            placed
                .inputs
                .iter()
                .enumerate()
                .map(|(i, p)| (p.position(), value & (1 << i) != 0))
                .collect(),
            4096,
            2_000_000,
        )?;
        for (t, &p) in term_sites.iter().enumerate() {
            ensure!(
                sim.world()[p].kind.is_powered() == (terms[t] & (1 << value) == 0),
                "term {t} ({:04x}) at {p:?} input {value} mismatch",
                terms[t]
            );
        }
    }
    let verification = decoder_verify::save_verify(&directory.join("verified"), &placed)?;
    let timing = layout.timing()?;
    let mut report = serde_json::json!({"status":"verified","mode":"deterministic-two-level-matrix-not-free-exact","verification":verification,"term_functions":terms,"literals":literals,"outputs":consumers,"repeaters":layout.cells.values().filter(|k|matches!(k,CellKind::Repeater(_))).count(),"output_delays_ticks":timing.outputs,"seconds":started.elapsed().as_secs_f64()});
    if let Some(path) = std::env::var_os("MATRIX_COMPARE_CHECKPOINT") {
        let checkpoint: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let mut previous = ExactLayout::from_rcell(
            &checkpoint["rcell"]
                .as_str()
                .context("baseline RCELL")?
                .parse()?,
        )?;
        previous
            .outputs
            .retain(|(name, _)| name.starts_with("seg_"));
        report["baseline"] = serde_json::json!({"blocks":previous.cells.len(),"dim":[previous.dim.0,previous.dim.1,previous.dim.2],"repeaters":previous.cells.values().filter(|k|matches!(k,CellKind::Repeater(_))).count(),"output_delays_ticks":previous.timing()?.outputs});
    }
    std::fs::write(
        directory.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}
