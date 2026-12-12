//! Specialize a carry tile for an unsigned adder with no external carry in.
//! Search over deletion subsets with physical pins fixed, then repeat the
//! full-adder solution. No global placement optimality is implied.

use std::collections::BTreeMap;
use std::time::Duration;

use eyre::{bail, ensure, ContextCompat};

use super::{
    CarryTiling, CellKind, ExactLayout, ExactLocalPlacer, ExactOutcome, ExactPlacerConfig,
    ExactPlacerStats,
};
use crate::graph::logic::LogicGraph;
use crate::ir::LogicalDesign;
use crate::physical_cell::PhysicalCellDocument;
use crate::world::block::Direction;
use crate::world::position::{DimSize, Position};

/// The full adder as a carry tile. The carry in arrives inverted (`ncin`,
/// read by the carry-in torch) and the carry out leaves inverted on a block
/// (`ncout`), whose torch is the next tile's carry-in torch.
///
/// The sum is `nor9`'s. The carry is not: `nor9`'s `cout = NOR(n1, n5)`
/// goes through the XNOR `n4`, which is not monotone, so when the operands
/// change the block glitches, the next tile's sum and carry turn the glitch
/// into several, and a 4-bit chain burned a torch out. `ncout = NOR(a, b) |
/// NOR(a, cin) | NOR(b, cin)` (every prime implicant) only falls while the
/// inputs only rise, and passes a glitch on as one glitch at most.
/// `xor_carry` restores `nor9`'s carry for comparison.
pub(super) fn carry_graph(xor_carry: bool) -> eyre::Result<LogicGraph> {
    let mut assignments = vec![
        ("cin", "~ncin"),
        ("n1", "~(a|b)"),
        ("n2", "~(a|n1)"),
        ("n3", "~(b|n1)"),
        ("n4", "~(n2|n3)"),
        ("n5", "~(n4|cin)"),
        ("n6", "~(n4|n5)"),
        ("n7", "~(cin|n5)"),
        ("s", "~(n6|n7)"),
    ];
    if xor_carry {
        assignments.push(("ncout", "n1|n5"));
    } else {
        assignments.push(("m1", "~(a|cin)"));
        assignments.push(("m2", "~(b|cin)"));
        // `m1 | m2` as a net of its own (an OR is a NOT over a NOR), so
        // construction ORs two terms at a time onto a block.
        assignments.push(("mm", "~(~(m1|m2))"));
        assignments.push(("ncout", "n1|mm"));
    }
    let mut logic = LogicGraph::from_assignments(
        assignments
            .into_iter()
            .map(|(name, expr)| (name.to_owned(), expr.to_owned())),
    )?
    .prepare_place()?;
    for name in [
        "cin", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "m1", "m2", "mm",
    ] {
        logic.graph.remove_output(name);
    }
    Ok(logic)
}

/// Two local search problems, independent of the length of the chain.
pub struct AdderTiles {
    low: ExactLayout,
    full: ExactLayout,
    pub low_stats: ExactPlacerStats,
    pub full_stats: ExactPlacerStats,
}

fn minimize(
    graph: LogicGraph,
    seed: &ExactLayout,
    carry: bool,
) -> eyre::Result<(ExactLayout, ExactPlacerStats)> {
    let mut cfg = ExactPlacerConfig::new(seed.dim);
    cfg.time_limit = Some(Duration::from_secs(30));
    cfg.driving_outputs.insert("s".into());
    if carry {
        cfg.carry = Some(CarryTiling {
            input: "ncin".into(),
            output: "ncout".into(),
        });
    } else {
        cfg.solid_observations.insert("ncout".into());
        // Any nonzero two-input function can occur inside the half adder.
        cfg.extra_signal_functions.extend(1..16);
    }
    let (result, stats) = ExactLocalPlacer::new(&graph)?.minimize_existing(seed, &cfg)?;
    let ExactOutcome::Placed(solution) = result else {
        bail!("carry={carry}: deletion search failed: {result:?} ({stats:?})");
    };
    Ok((ExactLayout::from_placement(seed.dim, &solution), stats))
}

impl AdderTiles {
    /// Re-solve both tiles from the repository's carry seed. Reuse the
    /// result across designs of different widths.
    pub fn solve() -> eyre::Result<Self> {
        let doc: PhysicalCellDocument =
            include_str!("../../../../../test/adder-carry-tile-2x16x10.rcell").parse()?;
        let seed = ExactLayout::from_rcell(&doc)?;
        let full_graph = carry_graph(false)?;
        // The first tile has cin=0. Its incoming torch is off, and
        // the two ghost slices have no physical driver in this design.
        let mut first = seed.clone();
        let Position(_, y, z) = first
            .inputs
            .iter()
            .find(|(n, ..)| n == "ncin")
            .context("missing carry input")?
            .1;
        first.inputs.retain(|(n, ..)| n != "ncin");
        first.cells.retain(|p, _| p.0 >= CarryTiling::GHOST);
        ensure!(
            first.cells.remove(&Position(CarryTiling::GHOST, y, z))
                == Some(CellKind::Torch(Direction::West)),
            "invalid carry input torch"
        );
        let graph = LogicGraph::from_assignments([
            ("s".into(), "a^b".into()),
            ("ncout".into(), "~(a&b)".into()),
        ])?
        .prepare_place()?;
        let (low, full) = rayon::join(
            || minimize(graph, &first, false),
            || minimize(full_graph, &seed, true),
        );
        let (low, low_stats) = low?;
        let (full, full_stats) = full?;
        Ok(Self {
            low,
            full,
            low_stats,
            full_stats,
        })
    }

    /// Map a recognized full-width sum. Tiles have been verified independently.
    /// Check the assembled NBT as well, especially for transition burnout.
    pub fn assemble(&self, design: &LogicalDesign) -> eyre::Result<ExactLayout> {
        let bits = design.unsigned_adder_width()?;
        let DimSize(x, y, z) = self.full.dim;
        let width = x - CarryTiling::GHOST;
        let mut cells = BTreeMap::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for bit in 0..bits {
            let tile = if bit == 0 { &self.low } else { &self.full };
            let shift =
                |Position(x, y, z): Position| Position(bit * width + x - CarryTiling::GHOST, y, z);
            for (&p, &k) in &tile.cells {
                if p.0 >= CarryTiling::GHOST {
                    cells.insert(shift(p), k);
                }
            }
            for (name, p, d) in &tile.inputs {
                if name != "ncin" {
                    inputs.push((format!("{name}_{bit}"), shift(*p), *d));
                }
            }
            let pin = |name: &str| {
                tile.outputs
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, p)| shift(*p))
                    .context("missing carry tile output")
            };
            outputs.push((format!("sum_{bit}"), pin("s")?));
            // ncout is active low. The next tile's first torch inverts
            // this solid across the seam. Only the high bit needs an
            // extra torch to expose the final positive carry.
            let carry = pin("ncout")?;
            let Position(cx, cy, cz) = carry;
            ensure!(
                cx + 1 == (bit + 1) * width && cells.get(&carry) == Some(&CellKind::Solid),
                "invalid carry seam"
            );
            if bit + 1 == bits {
                let end = Position(cx + 1, cy, cz);
                cells.insert(end, CellKind::Torch(Direction::West));
                outputs.push((format!("sum_{bits}"), end));
            } else {
                ensure!(
                    self.full.cells.get(&Position(CarryTiling::GHOST, cy, cz))
                        == Some(&CellKind::Torch(Direction::West)),
                    "unaligned carry seam"
                );
            }
        }
        Ok(ExactLayout {
            dim: DimSize(bits * width + 1, y, z),
            cells,
            inputs,
            outputs,
            signals: BTreeMap::new(),
            delays: BTreeMap::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nbt::{NBTRoot, ToNBT};
    use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};

    #[test]
    fn exact_chain_reuses_two_solves_and_carries_across_every_seam() -> eyre::Result<()> {
        let tiles = AdderTiles::solve()?;
        for bits in [2, 4, 8] {
            let source = format!(
                "module adder(a,b,sum); input [{}:0] a,b; output [{bits}:0] sum; \
                assign sum={{1'b0,a}}+{{1'b0,b}}; endmodule",
                bits - 1
            );
            let layout = tiles.assemble(&LogicalDesign::from_verilog_source(&source)?)?;
            assert_eq!(layout.inputs.len(), bits * 2);
            assert_eq!(layout.outputs.len(), bits + 1);
            assert!(layout.cells.len() <= 122 + 166 * (bits - 1) + 1);
            let doc = layout.to_rcell("chain");
            let build = doc.build()?;
            assert!(build.auto_supports.is_empty());
            let bytes = doc.export_world(&build).to_nbt().to_gzip_bytes()?;
            let world = NBTRoot::from_nbt_bytes(&bytes)?.to_world();
            assert_eq!(world.blocks.len(), layout.cells.len());
            let mut sim =
                Simulator::from_settled_with_limits_and_trace(&world, 4096, 2_000_000, 0)?;
            let max = (1usize << bits) - 1;
            for (a, b) in [(max, 1), (0, max), (max, max), (0, 0)] {
                let mut inputs = Vec::new();
                for i in 0..bits {
                    inputs.push((build.inputs[&format!("a_{i}")], a & (1 << i) != 0));
                    inputs.push((build.inputs[&format!("b_{i}")], b & (1 << i) != 0));
                }
                sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
                sim.drive_inputs_with_limits(inputs, 4096, 2_000_000)?;
                let mut observed = 0;
                for i in 0..=bits {
                    let p = build.outputs[&format!("sum_{i}")];
                    observed |= usize::from(sim.world()[p].kind.is_powered()) << i;
                }
                assert_eq!(observed, a + b);
                assert!(!world
                    .blocks
                    .iter()
                    .any(|(p, _)| sim.is_torch_burned_out(*p)));
            }
        }
        Ok(())
    }
}
