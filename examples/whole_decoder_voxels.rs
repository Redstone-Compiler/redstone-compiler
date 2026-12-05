//! Whole-decoder physical SAT experiment. See docs/whole_decoder_voxels.md.
use std::collections::BTreeMap;
use std::path::PathBuf;

use eyre::{ensure, ContextCompat};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::output::{OutputEndpoint, PlacedWorld};
use redstone_compiler::transform::place_and_route::local_placer::exact::{CellKind, ExactLayout};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};
#[path = "support/decision_pipe.rs"]
mod decision_pipe;
#[path = "support/decoder_verify.rs"]
mod decoder_verify;
#[path = "support/voxel_sat.rs"]
mod voxel_sat;

const TRUE: i32 = 1;
const FALSE: i32 = -1;

struct Cnf {
    pipe: decision_pipe::DecisionPipe,
    vars: i32,
    clauses: usize,
}
impl Cnf {
    fn new() -> eyre::Result<Self> {
        let mut f = Self {
            pipe: decision_pipe::DecisionPipe::new()?,
            vars: 1,
            clauses: 0,
        };
        f.add([TRUE]);
        Ok(f)
    }
    fn var(&mut self) -> i32 {
        self.vars += 1;
        self.vars
    }
    fn add(&mut self, lits: impl IntoIterator<Item = i32>) {
        for lit in lits {
            self.pipe.int(lit);
        }
        self.pipe.int(0);
        self.clauses += 1;
    }
    fn or(&mut self, lits: impl IntoIterator<Item = i32>) -> i32 {
        let mut terms: Vec<_> = lits.into_iter().filter(|x| *x != FALSE).collect();
        terms.sort_unstable();
        terms.dedup();
        if terms.contains(&TRUE) {
            return TRUE;
        }
        match terms.len() {
            0 => FALSE,
            1 => terms[0],
            _ => {
                let v = self.var();
                for &t in &terms {
                    self.add([-t, v]);
                }
                terms.push(-v);
                self.add(terms);
                v
            }
        }
    }
    fn and(&mut self, a: i32, b: i32) -> i32 {
        -self.or([-a, -b])
    }
    fn on(&self, lit: i32) -> bool {
        self.pipe.on(lit)
    }
}

// An unprogrammed routing grid is a phase hint for the SAT search. It is
// identical for any four-input/seven-output truth table. Both planes of
// switching junctions and the output extensions are missing.
fn routing_guide(terms: usize) -> (ExactLayout, BTreeMap<Position, CellKind>) {
    let mut cells = BTreeMap::new();
    let mut holes = BTreeMap::new();
    let mut inputs = vec![];
    let mut outputs = vec![];
    fn wire(c: &mut BTreeMap<Position, CellKind>, p: Position, k: CellKind) {
        c.insert(p.down().unwrap(), CellKind::Solid);
        c.insert(p, k);
    }
    let last = 7 + 4 * (terms - 1);
    for bit in 0..4 {
        let y = 8 * bit;
        let p = Position(0, y, 1);
        inputs.push((format!("digit_{bit}"), p, Direction::East));
        cells.insert(p, CellKind::Switch(Direction::East));
        cells.insert(Position(1, y, 1), CellKind::Solid);
        cells.insert(Position(1, y + 1, 1), CellKind::Torch(Direction::South));
        for yy in y + 2..=y + 4 {
            wire(&mut cells, Position(1, yy, 1), CellKind::Dust);
        }
        for row in [y, y + 4] {
            for x in 2..=last - 3 {
                let kind = if x % 12 == 6 {
                    CellKind::Repeater(Direction::West)
                } else {
                    CellKind::Dust
                };
                wire(&mut cells, Position(x, row, 1), kind);
            }
        }
    }
    for t in 0..terms {
        let x = 4 + 4 * t;
        for y in 2..=60 {
            if y == 31 {
                cells.insert(Position(x + 1, y, 2), CellKind::Solid);
                continue;
            }
            let k = if y % 12 == 7 {
                CellKind::Repeater(Direction::South)
            } else {
                CellKind::Dust
            };
            wire(&mut cells, Position(x + 1, y, 3), k);
        }
        for row in 0..8 {
            let y = 4 * row;
            wire(
                &mut cells,
                Position(x, y + 1, 1),
                CellKind::Repeater(Direction::South),
            );
            cells.insert(Position(x, y + 2, 1), CellKind::Solid);
            holes.insert(Position(x + 1, y + 2, 1), CellKind::Torch(Direction::West));
        }
        for b in 0..7 {
            let y = 36 + 4 * b;
            wire(
                &mut cells,
                Position(x + 2, y, 3),
                CellKind::Repeater(Direction::West),
            );
            cells.insert(Position(x + 3, y, 3), CellKind::Solid);
            holes.insert(Position(x + 3, y + 1, 3), CellKind::Torch(Direction::South));
        }
    }
    for b in 0..7 {
        let y = 37 + 4 * b;
        for x in 7..=last {
            let k = if x % 12 == 9 {
                CellKind::Repeater(Direction::West)
            } else {
                CellKind::Dust
            };
            wire(&mut cells, Position(x, y, 5), k);
        }
        cells.insert(Position(last + 1, y, 4), CellKind::Torch(Direction::West));
        outputs.push((format!("seg_{b}"), Position(last + 3, y, 4)));
    }
    (
        ExactLayout {
            dim: DimSize(last + 4, 62, 6),
            cells,
            inputs,
            outputs,
            signals: BTreeMap::new(),
            delays: BTreeMap::new(),
        },
        holes,
    )
}

fn target(source: &str) -> eyre::Result<[[bool; 7]; 16]> {
    let graph = LogicalDesign::from_verilog_source(source)?.lower_flat_logic_graph()?;
    let truth = graph.truth_table()?;
    ensure!(
        truth.input_names.len() == 4 && truth.output_tables.len() == 7,
        "decoder interface"
    );
    let mut targets = [[false; 7]; 16];
    for case in 0..16 {
        let mut digit = 0;
        for (i, n) in truth.input_names.iter().enumerate() {
            if case >> i & 1 != 0 {
                digit |= 1 << decoder_verify::index(n, "digit")?;
            }
        }
        for (n, vs) in &truth.output_tables {
            targets[digit][decoder_verify::index(n, "seg")?] = vs[case];
        }
    }
    Ok(targets)
}

fn placed(layout: &ExactLayout) -> eyre::Result<PlacedWorld> {
    Ok(PlacedWorld {
        world: layout.to_rcell("whole-decoder").build()?.world,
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
    })
}
fn main() -> eyre::Result<()> {
    let start = std::time::Instant::now();
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .context("fresh output directory required")?,
    );
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::create_dir(&path)?;
    let src = format!(
        "{}\n{}",
        include_str!("../test/alu_display/bcd_to_7seg_minimized.v"),
        include_str!("../test/alu_display/bcd_digit_to_7seg.v")
    );
    let targets = target(&src)?;
    let (mut guide, holes) = routing_guide(16);
    let padding = std::env::args()
        .nth(2)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    guide.dim.1 = guide
        .dim
        .1
        .checked_add(padding)
        .context("padded dimension overflow")?;
    let layout = voxel_sat::solve(&guide, &holes, &targets, &path)?;
    std::fs::write(
        path.join("decoder.rcell"),
        layout.to_rcell("candidate").to_string(),
    )?;
    let verified = path.join("verified");
    let physical = placed(&layout)?;
    let mut report = decoder_verify::save_verify(&verified, &physical)?;
    let bytes = std::fs::read(verified.join("decoder.nbt"))?;
    let world = redstone_compiler::nbt::NBTRoot::from_nbt_bytes(&bytes)?.to_world();
    let blocks = world.blocks.iter().copied().collect::<BTreeMap<_, _>>();
    // nbt_to_world adds one air sentinel on each positive face when it
    // constructs the simulator domain. Block positions are unchanged.
    let DimSize(x, y, z) = layout.dim;
    ensure!(
        world.size == DimSize(x + 1, y + 1, z + 1) && blocks.len() == layout.cells.len(),
        "NBT geometry dimensions or count changed"
    );
    for (&p, &k) in &layout.cells {
        use redstone_compiler::world::block::BlockKind;
        let b = blocks.get(&p).context("SAT block missing in NBT")?;
        let matches = match (k, b.kind) {
            (CellKind::Solid, BlockKind::Cobble { .. })
            | (CellKind::Dust, BlockKind::Redstone { .. }) => true,
            (CellKind::Switch(d), BlockKind::Switch { .. })
            | (CellKind::Torch(d), BlockKind::Torch { .. })
            | (CellKind::Repeater(d), BlockKind::Repeater { delay: 1, .. }) => d == b.direction,
            _ => false,
        };
        ensure!(matches, "NBT kind or direction differs at {p:?}");
    }
    report["sat_geometry_roundtrip"] = true.into();
    report["rtl_to_verified_nbt_seconds"] = start.elapsed().as_secs_f64().into();
    std::fs::write(
        verified.join("verification.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    // The search never reads this test layout. Check the physical transfer
    // assumptions used by the conditional rail equations against the simulator.
    #[test]
    fn reference_routes_carry_each_digit_to_its_segment_ports() -> eyre::Result<()> {
        let (mut l, holes) = routing_guide(16);
        for (p, k) in holes {
            let present = if p.2 == 1 {
                let slot = (p.0 - 5) / 4;
                let row = (p.1 - 2) / 4;
                (slot >> (row / 2)) & 1 == usize::from(row % 2 == 0)
            } else {
                let slot = (p.0 - 7) / 4;
                let b = (p.1 - 37) / 4;
                decoder_verify::MASKS[slot] >> b & 1 == 0
            };
            if present {
                l.cells.insert(p, k);
            }
        }
        for t in 0..16 {
            l.cells.insert(
                Position(5 + 4 * t, 31, 3),
                CellKind::Repeater(Direction::South),
            );
        }
        for (_, p) in &l.outputs {
            let wire = p.walk(Direction::West).unwrap();
            l.cells.insert(wire, CellKind::Dust);
            l.cells.insert(wire.down().unwrap(), CellKind::Solid);
            l.cells.insert(*p, CellKind::Repeater(Direction::West));
            l.cells.insert(p.down().unwrap(), CellKind::Solid);
        }
        let circuit = placed(&l)?;
        decoder_verify::verify_world(
            &redstone_compiler::world::World::from(&circuit.world),
            &circuit,
        )
    }
}
