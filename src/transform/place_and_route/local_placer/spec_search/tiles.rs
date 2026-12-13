//! Reuse the Spec search domain and stage checks on fixed-pin tile edits.
//! A solid carry pin is allowed here. It is read by the next torch, not
//! exposed as a Spec output of a stand-alone circuit.
use eyre::{ensure, ContextCompat, Result};

use super::{anytime, s3_sem, CellKind, ExactLayout};
use crate::world::position::{DimSize, Position};

struct Grid {
    size: (usize, usize, usize),
    kinds: Vec<u8>,
}

impl Grid {
    fn index(&self, Position(x, y, z): Position) -> Option<usize> {
        let (sx, sy, sz) = self.size;
        (x < sx && y < sy && z < sz).then(|| (x * sy + y) * sz + z)
    }
    fn new(layout: &ExactLayout) -> Result<Self> {
        let DimSize(x, y, z) = layout.dim;
        let mut grid = Self {
            size: (x, y, z),
            kinds: vec![0; x * y * z],
        };
        for (&p, &k) in &layout.cells {
            let i = grid.index(p).context("tile cell outside box")?;
            grid.kinds[i] = (1..=16)
                .find(|&v| anytime::cell_kind(v) == k)
                .context("invalid physical kind")?;
        }
        Ok(grid)
    }

    fn propagate(&self, masks: &mut Vec<u32>) -> bool {
        let (x, y, z) = self.size;
        !exact_core::propagate(x, y, z, masks, exact_core::fix_fuel(self.kinds.len()))
    }
    fn stages(&self) -> Result<usize> {
        let mut masks = self.kinds.iter().map(|&k| 1 << k).collect();
        ensure!(self.propagate(&mut masks), "unsupported block");
        let stages = anytime::grid_of_kinds(self.size, &self.kinds)
            .stages()
            .context("cyclic stage graph")?;
        Ok(stages.into_iter().max().unwrap_or_default())
    }
}

/// Check the entire composed layout using the same kind numbering, support
/// propagation and Aeneas-backed stage relaxation as the anytime engine.
pub fn check_structure(layout: &ExactLayout) -> Result<usize> {
    Grid::new(layout)?.stages()
}

/// Remove a site. Propagate the deletion through the domains of dependents,
/// leaving the pins and all remaining non-forced sites in place.
pub fn delete(layout: &ExactLayout, p: Position) -> Option<ExactLayout> {
    let g = Grid::new(layout).ok()?;
    let mut m: Vec<u32> = g.kinds.iter().map(|&k| 1 << k | exact_core::AIR).collect();
    for pin in layout
        .inputs
        .iter()
        .map(|v| v.1)
        .chain(layout.outputs.iter().map(|v| v.1))
    {
        let i = g.index(pin)?;
        m[i] &= !exact_core::AIR;
    }
    let i = g.index(p)?;
    if m[i] == exact_core::AIR || m[i] & exact_core::AIR == 0 {
        return None;
    }
    m[i] = exact_core::AIR;
    if !g.propagate(&mut m) {
        return None;
    }
    let mut candidate = layout.clone();
    candidate
        .cells
        .retain(|p, _| m[g.index(*p).unwrap()] != exact_core::AIR);
    candidate.signals.clear();
    candidate.delays.clear();
    Some(candidate)
}

/// Measure all output masks with the Spec evaluator, preserving caller input
/// order (LSB first) rather than allowing output relocation or bit permutation.
pub fn masks(layout: &ExactLayout, inputs: &[&str], outputs: &[&str]) -> Result<Vec<u64>> {
    ensure!(
        (1..=3).contains(&inputs.len()) && inputs.len() == layout.inputs.len(),
        "bad tile arity"
    );
    let g = Grid::new(layout)?;
    let mut order = Vec::new();
    for (bit, name) in inputs.iter().enumerate() {
        let (_, p, d) = layout
            .inputs
            .iter()
            .find(|i| i.0 == *name)
            .context("unknown input")?;
        ensure!(
            layout.cells.get(p) == Some(&CellKind::Switch(*d))
                && !order.iter().any(|(q, _)| p == q),
            "invalid switch pin"
        );
        order.push((*p, bit));
    }
    order.sort();
    let rows = s3_sem::World {
        size: g.size,
        kinds: &g.kinds,
    }
    .powered_rows(inputs.len())
    .context("unsettled tile")?;
    let mut result = vec![];
    for name in outputs {
        let (_, p) = layout
            .outputs
            .iter()
            .find(|o| o.0 == *name)
            .context("unknown output")?;
        ensure!(layout.cells.contains_key(p), "missing output cell");
        let i = g.index(*p).context("output outside tile")?;
        let mut mask = 0;
        for (s, row) in rows.iter().enumerate() {
            let q = order
                .iter()
                .enumerate()
                .fold(0, |v, (j, (_, b))| v | (((s >> j) & 1) << b));
            mask |= (row[i] as u64) << q;
        }
        result.push(mask);
    }
    g.stages()?;
    Ok(result)
}
