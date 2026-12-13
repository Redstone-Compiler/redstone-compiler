//! Track S5 (`docs/search_driver.md` §9): leaves for layouts that also satisfy
//! `DustExact` (Lean `Search.LibPhi.DustExact`, the physical reading of the
//! default-Φ dust reverse implication: in every settled state, every relation
//! into a lit dust delivers).
//!
//! A Rust twin of Lean `Search.Core.xdrvOk` (`formal/RedstoneFormal/SearchCheckS5.lean`).
//! The **drive leaf** works on partial assignments. A lever `L` sits next to a
//! decided dust `c0`; a walk of decided dust cells, each linked to the next by a
//! dust–dust relation that holds in every extension (flat neighbours, or a stair
//! whose lower cell has no solid above it), reaches a cell `c`. Turn `L` on (its bit
//! set): `c0` is lit, and `DustExact` lights every walk cell in turn. Then
//!
//! * **lever**: another lever next to `c` must deliver, so it is on too. When every
//!   input bit is relevant the two levers read different bits, so the case with
//!   only `L`'s bit set contradicts it;
//! * **torch**: a decided torch next to `c` (not below it) must be lit, but its
//!   support block is powered: a walk cell stands on it, or `L` hangs on it.
//!
//! The driver only uses this to place leaves; the Lean checker re-checks every one.

use super::s3_sem;
use super::s4_comp::Geo;

const DUST: u32 = 1 << 2;
const SOLID: u32 = 2;
const SWITCH: u32 = 0x1F000;

/// How the walk ends.
#[derive(Clone, Copy, Debug)]
pub(super) enum XEnd {
    /// Another lever next to the last cell.
    Lever(usize),
    /// A torch next to the last cell whose support block lies under a walk cell.
    TorchTop(usize),
    /// A torch next to the last cell whose support block the first lever hangs on.
    TorchLev(usize),
}

#[derive(Clone, Debug)]
pub(super) struct XDrv {
    pub lever: usize,
    /// Walks from a dust next to `lever`; the end sits next to the last cell of
    /// the first walk, a `TorchTop` support lies under a cell of some walk.
    pub walks: Vec<Vec<usize>>,
    pub end: XEnd,
}

fn lever_cell(m: u32) -> bool {
    m != 0 && m & !SWITCH == 0
}

/// Kind index -> attachment direction offset (dx, dy, dz) for torches (3..=7)
/// and switches (12..=16): floor down, walls east, west, south, north.
fn attach_off(k: u8) -> (i32, i32, i32) {
    let a = if (3..=7).contains(&k) { k - 3 } else { k - 12 };
    match a {
        0 => (0, 0, -1),
        1 => (1, 0, 0),
        2 => (-1, 0, 0),
        3 => (0, -1, 0),
        _ => (0, 1, 0),
    }
}

/// Every drive leaf of `m`, if one closes it. `all_rel`: every input bit is
/// relevant to some output (Lean `allRel`), needed by the lever end.
pub(super) fn xdrv(g: &Geo, m: &[u32], all_rel: bool) -> Option<XDrv> {
    let (_, sy, sz) = g.size;
    let pos = |i: usize| ((i / (sy * sz)) as i32, (i / sz % sy) as i32, (i % sz) as i32);
    let idx = |p: (i32, i32, i32)| -> Option<usize> {
        let (sx, sy, sz) = g.size;
        (p.0 >= 0 && p.1 >= 0 && p.2 >= 0 && (p.0 as usize) < sx && (p.1 as usize) < sy && (p.2 as usize) < sz)
            .then(|| (p.0 as usize * sy + p.1 as usize) * sz + p.2 as usize)
    };
    let up_free = |i: usize| {
        let (x, y, z) = pos(i);
        idx((x, y, z + 1)).is_none_or(|j| m[j] & SOLID == 0)
    };
    let n = m.len();
    for l in 0..n {
        if !lever_cell(m[l]) {
            continue;
        }
        // BFS over decided dust from the dust cells next to `l`.
        let mut par: Vec<Option<usize>> = vec![None; n];
        let mut seen = vec![false; n];
        let mut queue = Vec::new();
        for &c in g.face(l) {
            if m[c] == DUST && !seen[c] {
                seen[c] = true;
                par[c] = Some(usize::MAX);
                queue.push(c);
            }
        }
        let mut h = 0;
        while h < queue.len() {
            let i = queue[h];
            h += 1;
            let (x, y, z) = pos(i);
            for &j in g.face(i) {
                if !seen[j] && m[j] == DUST && pos(j).2 == z {
                    seen[j] = true;
                    par[j] = Some(i);
                    queue.push(j);
                }
            }
            for &j in g.diag(i) {
                if seen[j] || m[j] != DUST {
                    continue;
                }
                let lower = if pos(j).2 < z { j } else { i };
                let _ = (x, y);
                if up_free(lower) {
                    seen[j] = true;
                    par[j] = Some(i);
                    queue.push(j);
                }
            }
        }
        if queue.is_empty() {
            continue;
        }
        let walk_to = |c: usize| -> Vec<usize> {
            let mut w = vec![c];
            let mut k = c;
            while let Some(p) = par[k] {
                if p == usize::MAX {
                    break;
                }
                w.push(p);
                k = p;
            }
            w.reverse();
            w
        };
        let lk = s3_sem::single(m[l]);
        for &c in &queue {
            let (cx, cy, cz) = pos(c);
            for &e in g.face(c) {
                if e == l {
                    continue;
                }
                if all_rel && lever_cell(m[e]) {
                    return Some(XDrv { lever: l, walks: vec![walk_to(c)], end: XEnd::Lever(e) });
                }
                let Some(k) = s3_sem::single(m[e]) else { continue };
                if !(3..=7).contains(&k) {
                    continue;
                }
                let (tx, ty, tz) = pos(e);
                if (cx, cy, cz) == (tx, ty, tz + 1) {
                    continue; // dust above the torch: no relation
                }
                let (ax, ay, az) = attach_off(k);
                let s = (tx + ax, ty + ay, tz + az);
                let Some(si) = idx(s) else { continue };
                if let Some(top) = idx((s.0, s.1, s.2 + 1)) {
                    if seen[top] {
                        return Some(XDrv { lever: l, walks: vec![walk_to(c), walk_to(top)], end: XEnd::TorchTop(e) });
                    }
                }
                if let Some(lk) = lk {
                    let (lx, ly, lz) = pos(l);
                    let (bx, by, bz) = attach_off(lk);
                    if idx((lx + bx, ly + by, lz + bz)) == Some(si) {
                        return Some(XDrv { lever: l, walks: vec![walk_to(c)], end: XEnd::TorchLev(e) });
                    }
                }
            }
        }
    }
    None
}

/// Lean `allRel`: every bit `k < n` changes some output.
pub(super) fn all_rel(n: usize, outs: &[u64]) -> bool {
    (0..n).all(|k| outs.iter().any(|&f| (0..1u64 << n).any(|x| (f >> x & 1) != (f >> (x ^ (1 << k)) & 1))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lean `or132_xdrv`: two floor levers next to one dust (1x3x2).
    #[test]
    fn s5_or132_drive() {
        let m = [2u32, 1 << 12, 2, 4, 2, 1 << 12];
        let g = Geo::new((1, 3, 2));
        assert!(all_rel(2, &[0b1110]));
        let x = xdrv(&g, &m, true).expect("drive leaf");
        assert_eq!(x.lever, 1);
        assert_eq!(x.walks, vec![vec![3]]);
        assert!(matches!(x.end, XEnd::Lever(5)));
        assert!(xdrv(&g, &m, false).is_none(), "the lever end needs every bit relevant");
    }

    /// Lean `nand8_not_exact`: the physical 8-block NAND has a settled, non-exact state.
    #[test]
    fn s5_nand8_not_exact() {
        let (sy, sz) = (4, 3);
        let idx = |x: usize, y: usize, z: usize| (x * sy + y) * sz + z;
        let mut k = vec![0u8; 24];
        for (p, v) in [
            ((0, 0, 0), 13),
            ((0, 2, 0), 13),
            ((1, 0, 0), 1),
            ((1, 0, 1), 3),
            ((1, 1, 0), 1),
            ((1, 1, 1), 2),
            ((1, 2, 0), 1),
            ((1, 2, 1), 3),
        ] {
            k[idx(p.0, p.1, p.2)] = v;
        }
        let w = s3_sem::World { size: (2, 4, 3), kinds: &k };
        assert!(w.exact_refuted());
        assert!(!w.refuted(2, &[0b0111]), "it is a physical NAND");
    }
}
