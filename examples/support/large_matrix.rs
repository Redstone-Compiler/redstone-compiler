//! Build a triangular matrix of shared NOR gates, one logical gate at a time.
//! Adapted from the two-plane crossings in whole_decoder_matrix.
use std::collections::BTreeMap;

use eyre::{ensure, ContextCompat};
use redstone_compiler::transform::place_and_route::local_placer::shared::{
    CellKind, ExactLayout, NetDriver, NorNetlist,
};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};

/// Each row after the primary inputs computes NOR over earlier rows.
#[derive(serde::Serialize)]
pub struct Plan {
    pub inputs: Vec<String>,
    pub rows: Vec<Vec<usize>>,
    pub outputs: Vec<(String, usize)>,
}

impl Plan {
    pub fn lower(netlist: &NorNetlist) -> eyre::Result<Self> {
        let mut by_bus = netlist.clone();
        by_bus.outputs.sort_by_key(|(name, _)| !name.contains('_'));
        let netlist = by_bus.flatten_positive_logic()?;
        let inputs = netlist.input_names();
        let mut rows = vec![Vec::new(); inputs.len()];
        let mut remap = Vec::new();
        for net in &netlist.nets {
            let id = if let NetDriver::Input(name) = &net.driver {
                inputs.binary_search(name).ok().context("unknown input")?
            } else {
                let sources = net
                    .gate_inputs
                    .iter()
                    .map(|&s| remap.get(s).copied().context("non-topological source"))
                    .collect::<eyre::Result<Vec<_>>>()?;
                ensure!(!sources.is_empty(), "empty gate");
                rows.push(sources);
                if net.driver == NetDriver::Or {
                    rows.push(vec![rows.len() - 1]);
                }
                rows.len() - 1
            };
            remap.push(id);
        }
        let mut outputs = netlist
            .outputs
            .into_iter()
            .map(|(name, id)| (name, remap[id]))
            .collect::<Vec<_>>();
        outputs.sort();
        Ok(Self {
            inputs,
            rows,
            outputs,
        })
    }

    /// Evaluate 64 independent input assignments in parallel.
    pub fn evaluate(&self, values: &mut [u64]) {
        for (i, sources) in self.rows.iter().enumerate().skip(self.inputs.len()) {
            values[i] = !sources.iter().fold(0, |mask, &s| mask | values[s]);
        }
    }

    pub fn place(&self, skew: usize) -> eyre::Result<(ExactLayout, Vec<Position>)> {
        let n = self.inputs.len();
        let mut cells = BTreeMap::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut taps = Vec::new();
        // A rail is live until its last consumer. A later gate may reuse
        // that y coordinate if it starts strictly beyond the old output.
        let mut last = vec![0; self.rows.len()];
        for (i, sources) in self.rows.iter().enumerate().skip(n) {
            for &s in sources {
                last[s] = i;
            }
        }
        // Route short edges first when choosing a free row. Columns can
        // carry several gates when their vertical spans are disjoint.
        let mut y = (0..n).map(|i| 4 * i).collect::<Vec<_>>();
        // A full pitch has one restoring repeater and eleven free sites.
        // Reserve equal prefix length on every rail, including the wire
        // from the input torch to the first repeater.
        let prefix = (n * skew).div_ceil(11) * 12;
        let mut column = vec![prefix; self.rows.len()];
        let mut ends = vec![prefix + 4; self.rows.len()];
        let mut owner = (0..n).collect::<Vec<_>>();
        let mut vertical = BTreeMap::<usize, Vec<(usize, usize)>>::new();
        for (i, sources) in self.rows.iter().enumerate().skip(n) {
            let first = sources.iter().map(|&s| y[s]).min().context("empty gate")?;
            let low = sources
                .iter()
                .map(|&s| y[s] / 4 + 1)
                .max()
                .context("empty gate")?;
            let left = sources
                .iter()
                .map(|&s| column[s] + 4)
                .max()
                .context("empty gate")?;
            let (_, x, slot) = (low..=owner.len())
                .filter_map(|slot| {
                    let mut x = left;
                    if let Some(&old) = owner.get(slot) {
                        if last[old] >= i {
                            return None;
                        }
                        x = x.max(ends[old] + 4);
                    }
                    while vertical.get(&x).is_some_and(|ranges| {
                        ranges.iter().any(|&(lo, hi)| lo <= 4 * slot && first <= hi)
                    }) {
                        x += 4;
                    }
                    Some((x + 4 * slot, x, slot))
                })
                .min()
                .context("no free track")?;
            if slot == owner.len() {
                owner.push(i);
            } else {
                owner[slot] = i;
            }
            y.push(4 * slot);
            vertical.entry(x).or_default().push((first, y[i]));
            column[i] = x;
            ends[i] = x + 4;
            for &s in sources {
                ends[s] = ends[s].max(x);
            }
        }
        // Each rail carries the complement of its logical node. A tap's
        // torch inverts that rail, so the upper dust column computes OR,
        // i.e. the complement of the new NOR node, ready for the next row.
        for (i, sources) in self.rows.iter().enumerate() {
            let x = if i < n {
                let lever = Position(0, y[i], 1);
                put(&mut cells, lever, CellKind::Switch(Direction::East))?;
                put(&mut cells, Position(1, y[i], 1), CellKind::Solid)?;
                put(
                    &mut cells,
                    Position(2, y[i], 1),
                    CellKind::Torch(Direction::West),
                )?;
                inputs.push((self.inputs[i].clone(), lever, Direction::East));
                // Stagger the physical arrival of simultaneous changes.
                // All lever states are still applied in one simulator drive.
                let mut extra = i * skew;
                for xx in 3..prefix + 3 {
                    let kind = if xx % 12 == 4 {
                        CellKind::Repeater(Direction::West)
                    } else if xx >= 4 && extra > 0 {
                        extra -= 1;
                        CellKind::Repeater(Direction::West)
                    } else {
                        CellKind::Dust
                    };
                    wire(&mut cells, Position(xx, y[i], 1), kind)?;
                }
                ensure!(extra == 0, "insufficient physical delay sites");
                prefix
            } else {
                let x = column[i];
                for &s in sources {
                    wire(
                        &mut cells,
                        Position(x, y[s] + 1, 1),
                        CellKind::Repeater(Direction::South),
                    )?;
                    put(&mut cells, Position(x, y[s] + 2, 1), CellKind::Solid)?;
                    put(
                        &mut cells,
                        Position(x + 1, y[s] + 2, 1),
                        CellKind::Torch(Direction::West),
                    )?;
                }
                let first = sources
                    .iter()
                    .map(|&s| y[s] + 2)
                    .min()
                    .context("empty gate")?;
                for yy in first..=y[i] {
                    let kind = if (y[i] - yy) % 12 == 1 {
                        CellKind::Repeater(Direction::South)
                    } else {
                        CellKind::Dust
                    };
                    wire(&mut cells, Position(x + 1, yy, 3), kind)?;
                }
                // Staircase down to the next horizontal track.
                wire(&mut cells, Position(x + 2, y[i], 2), CellKind::Dust)?;
                x
            };
            let end = ends[i];
            for xx in x + 3..=end {
                let kind = if (xx - x) % 12 == 6 {
                    CellKind::Repeater(Direction::West)
                } else {
                    CellKind::Dust
                };
                wire(&mut cells, Position(xx, y[i], 1), kind)?;
            }
            taps.push(Position(x + 3, y[i], 1));
            // Multiple names may refer to one observation, e.g. n = y[7].
            let names = self.outputs.iter().filter(|(_, id)| *id == i);
            if names.clone().next().is_some() {
                wire(
                    &mut cells,
                    Position(end + 1, y[i], 1),
                    CellKind::Repeater(Direction::West),
                )?;
                put(&mut cells, Position(end + 2, y[i], 1), CellKind::Solid)?;
                let out = Position(end + 3, y[i], 1);
                put(&mut cells, out, CellKind::Torch(Direction::West))?;
                outputs.extend(names.map(|(name, _)| (name.clone(), out)));
            }
        }
        let dim = DimSize(
            cells.keys().map(|p| p.0).max().context("empty circuit")? + 1,
            cells.keys().map(|p| p.1).max().context("empty circuit")? + 1,
            4,
        );
        outputs.sort();
        Ok((
            ExactLayout {
                dim,
                cells,
                inputs,
                outputs,
                signals: BTreeMap::new(),
                delays: BTreeMap::new(),
            },
            taps,
        ))
    }
}

type Cells = BTreeMap<Position, CellKind>;
fn put(cells: &mut Cells, p: Position, kind: CellKind) -> eyre::Result<()> {
    ensure!(cells.insert(p, kind).is_none(), "cell collision at {p:?}");
    Ok(())
}

fn wire(cells: &mut Cells, p: Position, kind: CellKind) -> eyre::Result<()> {
    put(cells, Position(p.0, p.1, p.2 - 1), CellKind::Solid)?;
    put(cells, p, kind)
}
