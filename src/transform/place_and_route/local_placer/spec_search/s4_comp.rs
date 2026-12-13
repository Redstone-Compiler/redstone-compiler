//! Track S4 (`docs/search_driver.md` §8): the closed-component leaf.
//!
//! A Rust twin of Lean `Search.Core.compOk` (`formal/RedstoneFormal/SearchCheckS4.lean`).
//! In a partial assignment, a set `K` of cells (a bit mask over cell indices) is
//! **closed** when every cell of `K` is decided and not air, every face neighbour
//! of a `K` cell is in `K` or forced air, and every diagonal stair neighbour of a
//! dust cell of `K` is in `K` or cannot be dust. In every extension `K` is then a
//! union of components of the link graph, so what happens inside `K` does not
//! depend on the rest of the world (Lean `cellSettled_restrict`). The leaf closes
//! the assignment when
//!
//! * **cut**: some output function depends on more bits than the switches inside
//!   `K` and than the switches outside `K` can supply (its output cell lies on one
//!   side, and that side must hold a lever for every bit it depends on), or
//! * **sim**: `K` holds at least `n` switches (so every lever) and the world
//!   restricted to `K` is refuted by the S3 world refutation.
//!
//! Neither needs the budget. The driver only uses this to place leaves; the
//! Lean checker re-checks every one.

use super::s3_sem;

const AIR: u32 = 1;
const DUST: u32 = 1 << 2;
const SWITCH: u32 = 0x1F000;

/// What closes the component.
#[derive(Clone, Debug)]
pub(super) enum CompLeaf {
    /// The lever count on either side is too small.
    Cut,
    /// The restricted world (kinds, air outside `K`) is refuted.
    Sim(Vec<u8>),
}

pub(super) struct Geo {
    pub size: (usize, usize, usize),
    /// Face neighbours in the box, per cell.
    face: Vec<Vec<usize>>,
    /// Diagonal stair neighbours (one horizontal step and one vertical) in the box.
    diag: Vec<Vec<usize>>,
    /// Face neighbours outside the box (counted as forced air).
    pub cells: usize,
}

impl Geo {
    pub fn new(size: (usize, usize, usize)) -> Geo {
        let (sx, sy, sz) = size;
        let n = sx * sy * sz;
        let idx = |x: i32, y: i32, z: i32| -> Option<usize> {
            (x >= 0 && y >= 0 && z >= 0 && (x as usize) < sx && (y as usize) < sy && (z as usize) < sz)
                .then(|| (x as usize * sy + y as usize) * sz + z as usize)
        };
        let mut face = vec![Vec::new(); n];
        let mut diag = vec![Vec::new(); n];
        for i in 0..n {
            let (x, y, z) = ((i / (sy * sz)) as i32, (i / sz % sy) as i32, (i % sz) as i32);
            for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)] {
                if let Some(j) = idx(x + dx, y + dy, z + dz) {
                    face[i].push(j);
                }
            }
            for (dx, dy) in [(1, 0), (-1, 0), (0, -1), (0, 1)] {
                for dz in [1, -1] {
                    if let Some(j) = idx(x + dx, y + dy, z + dz) {
                        diag[i].push(j);
                    }
                }
            }
        }
        Geo { size, face, diag, cells: n }
    }

    pub fn face(&self, i: usize) -> &[usize] {
        &self.face[i]
    }
    pub fn diag(&self, i: usize) -> &[usize] {
        &self.diag[i]
    }
}

/// Decided and not air.
fn solid_decided(m: u32) -> Option<u8> {
    s3_sem::single(m).filter(|&k| k != 0)
}

/// Number of bits `k < n` the truth table `f` depends on.
pub(super) fn dep(n: usize, f: u64) -> usize {
    (0..n).filter(|&k| (0..1u64 << n).any(|x| (f >> x & 1) != (f >> (x ^ (1 << k)) & 1))).count()
}

/// The components (bit masks) of the decided non-air cells under the link
/// relation (face neighbours; dust–dust diagonal stairs).
pub(super) fn components(g: &Geo, m: &[u32]) -> Vec<u64> {
    let n = m.len();
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    for s in 0..n {
        if seen[s] || solid_decided(m[s]).is_none() {
            continue;
        }
        let mut km = 0u64;
        let mut stack = vec![s];
        seen[s] = true;
        while let Some(i) = stack.pop() {
            km |= 1 << i;
            let dust_i = m[i] == DUST;
            for &j in g.face(i) {
                if !seen[j] && solid_decided(m[j]).is_some() {
                    seen[j] = true;
                    stack.push(j);
                }
            }
            if dust_i {
                for &j in g.diag(i) {
                    if !seen[j] && m[j] == DUST {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        out.push(km);
    }
    out
}

/// Lean `closedOk`: every cell of `km` decided non-air, face neighbours in `km`
/// or forced air, dust diagonal neighbours in `km` or without dust.
pub(super) fn closed(g: &Geo, m: &[u32], km: u64) -> bool {
    (0..m.len()).filter(|&i| km >> i & 1 == 1).all(|i| {
        solid_decided(m[i]).is_some()
            && g.face(i).iter().all(|&j| km >> j & 1 == 1 || m[j] == AIR)
            && (m[i] != DUST || g.diag(i).iter().all(|&j| km >> j & 1 == 1 || m[j] & DUST == 0))
    })
}

/// The closed-component leaf for `m`, if some component closes it.
/// `sim`: whether to try the (expensive) restricted-world refutation.
pub(super) fn comp_leaf(g: &Geo, n: usize, outs: &[u64], m: &[u32], sim: bool) -> Option<(u64, CompLeaf)> {
    let deps: Vec<usize> = outs.iter().map(|&f| dep(n, f)).collect();
    for km in components(g, m) {
        if !closed(g, m, km) {
            continue;
        }
        let sw = (0..m.len()).filter(|&i| km >> i & 1 == 1 && m[i] & SWITCH != 0).count();
        if deps.iter().any(|&d| sw < d && n.saturating_sub(sw) < d) {
            return Some((km, CompLeaf::Cut));
        }
        if sim && sw >= n && deps.iter().all(|&d| d > 0) {
            let kinds = restricted(m, km);
            let w = s3_sem::World { size: g.size, kinds: &kinds };
            if w.refuted(n, outs) {
                return Some((km, CompLeaf::Sim(kinds)));
            }
        }
    }
    None
}

/// Track S5 (`xcomp`): a closed component whose restricted world has a settled
/// state, under some lever vector, that is not `DustExact` (Lean `xcompOk`).
pub(super) fn xcomp_leaf(g: &Geo, m: &[u32]) -> Option<u64> {
    components(g, m).into_iter().find(|&km| {
        closed(g, m, km) && {
            let kinds = restricted(m, km);
            kinds.contains(&2) && s3_sem::World { size: g.size, kinds: &kinds }.exact_refuted()
        }
    })
}

/// The world restricted to `km` (Lean `kWorld`): decided kinds inside, air outside.
pub(super) fn restricted(m: &[u32], km: u64) -> Vec<u8> {
    (0..m.len()).map(|i| if km >> i & 1 == 1 { solid_decided(m[i]).unwrap_or(0) } else { 0 }).collect()
}

/// Lean `reachPot`: the least number of not-forced cells on a link path from an
/// output-capable cell (inclusive), over cells that allow a non-air kind. Links:
/// face neighbours that both allow a non-air kind, diagonal stairs that both allow dust.
pub(super) fn reach_pot(g: &Geo, m: &[u32]) -> Vec<u32> {
    const OUT: u32 = 0xFFC;
    let n = m.len();
    let inf = u32::MAX / 2;
    let cost = |i: usize| u32::from(m[i] & AIR != 0);
    let mut d: Vec<u32> = (0..n).map(|i| if m[i] & OUT != 0 { cost(i) } else { inf }).collect();
    // Bellman-Ford sweeps to the fixpoint (the box is small).
    loop {
        let mut changed = false;
        for i in 0..n {
            if m[i] & !AIR == 0 || d[i] >= inf {
                continue;
            }
            for &j in g.face(i) {
                if m[j] & !AIR != 0 && d[i] + cost(j) < d[j] {
                    d[j] = d[i] + cost(j);
                    changed = true;
                }
            }
            if m[i] & DUST != 0 {
                for &j in g.diag(i) {
                    if m[j] & DUST != 0 && d[i] + cost(j) < d[j] {
                        d[j] = d[i] + cost(j);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return d;
        }
    }
}

/// The reach leaf: fewer switch-capable cells than some output needs levers lie
/// within the remaining budget of an output-capable cell.
pub(super) fn reach_leaf(g: &Geo, n: usize, outs: &[u64], m: &[u32], budget: usize) -> bool {
    let need = outs.iter().map(|&f| dep(n, f)).max().unwrap_or(0);
    if need == 0 {
        return false;
    }
    let forced = m.iter().filter(|&&x| x & AIR == 0).count();
    if forced > budget {
        return true;
    }
    let d = reach_pot(g, m);
    let room = (budget - forced) as u32;
    let near = (0..m.len()).filter(|&i| m[i] & SWITCH != 0 && d[i] <= room).count();
    near < need
}

/// Is some decided non-air cell still open (a face neighbour undecided)?
/// Cells to grow: undecided cells linked to a decided non-air cell, or forced
/// non-air but undecided.
pub(super) fn frontier(g: &Geo, m: &[u32], multi: &dyn Fn(u32) -> bool) -> Vec<usize> {
    let mut out = Vec::new();
    for i in 0..m.len() {
        if !multi(m[i]) {
            continue;
        }
        let forced = m[i] & AIR == 0;
        let near = g.face(i).iter().any(|&j| solid_decided(m[j]).is_some())
            || (m[i] & DUST != 0 && g.diag(i).iter().any(|&j| m[j] == DUST));
        if forced || near {
            out.push(i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s4_dep_counts() {
        assert_eq!(dep(2, 0b0110), 2);
        assert_eq!(dep(2, 0b1010), 1);
        assert_eq!(dep(2, 0b0000), 0);
        assert_eq!(dep(2, 0b1000), 2);
    }
}
