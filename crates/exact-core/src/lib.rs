//! Search core of track S1 (`docs/exact_core_aeneas.md`).
//!
//! The performance-critical, proof-relevant pieces of the domain search of
//! `docs/search_proof_trees.md`, written once in the Rust subset that
//! Charon/Aeneas translate (no iterators, closures, traits, `HashMap`,
//! concurrency or early returns from nested loops). The Lean translation lives
//! in `formal-aeneas/ExactCore.lean` (regenerate with `formal-aeneas/extract.sh`)
//! and `formal-aeneas/AeneasBridge/ExactCore*.lean` proves it equal to the Lean
//! functions of `formal/RedstoneFormal/SearchCore.lean`, which the proof-tree
//! checker runs and whose soundness is proved there.
//!
//! **Partial assignments.** A box `sx × sy × sz` has `sx·sy·sz` cells, cell
//! `(x, y, z)` at index `(x·sy + y)·sz + z` (`x` outermost, as Lean
//! `Box.cells`). Each cell holds a mask of the 17 block kinds still allowed
//! (Lean `kindIdx`): bit 0 air, 1 solid, 2 dust, 3–7 torch (floor, wall east,
//! west, south, north), 8–11 repeater (east, west, south, north), 12–16 switch
//! (floor, wall east, west, south, north). Cells outside the box are air.
//!
//! **Propagators.**
//! * support (`prune_support`, forcing below): dust, floor torches, repeaters and
//!   floor switches need a solid block below;
//! * attachment (`prune_attach`, forcing toward a wall): wall torches and wall
//!   switches need the solid block they hang on.
//!
//! `sweep` applies both to every cell once; `propagate` repeats sweeps to a
//! fixpoint (or `fuel` sweeps). They never remove a kind that a realizing
//! layout extending the assignment uses (Lean `SearchCore.propagate_sound`).
//!
//! **Bound.** `block_bound_supp` is Lean `Domain.blockBoundSupp` for `n ≤ 2`
//! inputs (sets of truth-table masks as `u32` bitsets); it returns 0 for
//! `n > 2` or masks `≥ 2^2^n`. Its Aeneas translation is proved to never fail
//! and to return exactly that (`boundTotal`, `boundAgreesLe2`, `n = 0` included;
//! `formal-aeneas/AeneasBridge/ExactCoreBound.lean`), so it is ≤ the Lean bound.

/// Number of block kinds.
pub const NUM_KINDS: u32 = 17;
/// Every kind.
pub const ALL: u32 = (1 << NUM_KINDS) - 1;
/// Air only.
pub const AIR: u32 = 1;
/// Solid only.
pub const SOLID: u32 = 2;
/// Kinds that need a solid block below: dust, floor torch, repeaters, floor switch.
pub const NEED_DOWN: u32 = 0x1F0C;

/// Status flag of `sweep`: some mask shrank.
pub const CHANGED: u32 = 1;
/// Status flag of `sweep`: the assignment has no extension.
pub const DEAD: u32 = 2;

/// Direction codes, in Lean `Dir6.all` order.
pub const EAST: u32 = 0;
pub const WEST: u32 = 1;
pub const SOUTH: u32 = 2;
pub const NORTH: u32 = 3;
pub const UP: u32 = 4;
pub const DOWN: u32 = 5;

/// Kinds hanging on the wall toward horizontal direction `d < 4`: wall torch and wall switch.
pub fn need_wall(d: u32) -> u32 {
    (1 << (4 + d)) | (1 << (13 + d))
}

/// The neighbor of cell `i` toward `dir`, if it is in the box.
pub fn neighbor(sx: usize, sy: usize, sz: usize, i: usize, dir: u32) -> Option<usize> {
    let plane = sy * sz;
    let x = i / plane;
    let y = (i / sz) % sy;
    let z = i % sz;
    if dir == EAST {
        if x + 1 < sx {
            Some(i + plane)
        } else {
            None
        }
    } else if dir == WEST {
        if x > 0 {
            Some(i - plane)
        } else {
            None
        }
    } else if dir == SOUTH {
        if y > 0 {
            Some(i - sz)
        } else {
            None
        }
    } else if dir == NORTH {
        if y + 1 < sy {
            Some(i + sz)
        } else {
            None
        }
    } else if dir == UP {
        if z + 1 < sz {
            Some(i + 1)
        } else {
            None
        }
    } else if z > 0 {
        Some(i - 1)
    } else {
        None
    }
}

/// The cell toward `dir` may be solid (false outside the box: air there).
pub fn allows_solid(sx: usize, sy: usize, sz: usize, masks: &[u32], i: usize, dir: u32) -> bool {
    match neighbor(sx, sy, sz, i, dir) {
        None => false,
        Some(j) => masks[j] & SOLID != 0,
    }
}

/// **Support pruning.** Cell `i` without the kinds that stand on the block
/// below, when that block cannot be solid.
pub fn prune_support(sx: usize, sy: usize, sz: usize, masks: &[u32], i: usize) -> u32 {
    let m = masks[i];
    if allows_solid(sx, sy, sz, masks, i, DOWN) {
        m
    } else {
        m & (ALL ^ NEED_DOWN)
    }
}

/// **Attachment pruning.** Cell `i` without the wall torches and wall switches
/// whose wall block cannot be solid.
pub fn prune_attach(sx: usize, sy: usize, sz: usize, masks: &[u32], i: usize) -> u32 {
    let mut m = masks[i];
    if !allows_solid(sx, sy, sz, masks, i, EAST) {
        m &= ALL ^ need_wall(EAST);
    }
    if !allows_solid(sx, sy, sz, masks, i, WEST) {
        m &= ALL ^ need_wall(WEST);
    }
    if !allows_solid(sx, sy, sz, masks, i, SOUTH) {
        m &= ALL ^ need_wall(SOUTH);
    }
    if !allows_solid(sx, sy, sz, masks, i, NORTH) {
        m &= ALL ^ need_wall(NORTH);
    }
    m
}

/// Every kind of `m` is in `need` (then the block they need is solid).
pub fn only(m: u32, need: u32) -> bool {
    m & (ALL ^ need) == 0
}

/// Make the neighbor of `i` toward `dir` solid: `DEAD` outside the box,
/// `CHANGED` when its mask shrank.
pub fn force_toward(sx: usize, sy: usize, sz: usize, masks: &mut Vec<u32>, i: usize, dir: u32) -> u32 {
    match neighbor(sx, sy, sz, i, dir) {
        None => DEAD,
        Some(j) => {
            let mj = masks[j];
            if mj & SOLID != mj {
                masks[j] = mj & SOLID;
                CHANGED
            } else {
                0
            }
        }
    }
}

/// Both propagators at cell `i`: prune `i`, then force the block that every
/// remaining kind of `i` needs.
pub fn sweep_cell(sx: usize, sy: usize, sz: usize, masks: &mut Vec<u32>, i: usize) -> u32 {
    let m0 = masks[i];
    let m1 = prune_support(sx, sy, sz, masks, i) & prune_attach(sx, sy, sz, masks, i);
    let mut st = 0;
    if m1 != m0 {
        masks[i] = m1;
        st = CHANGED;
    }
    if m1 == 0 {
        st |= DEAD;
    }
    if only(m1, NEED_DOWN) {
        st |= force_toward(sx, sy, sz, masks, i, DOWN);
    }
    if only(m1, need_wall(EAST)) {
        st |= force_toward(sx, sy, sz, masks, i, EAST);
    }
    if only(m1, need_wall(WEST)) {
        st |= force_toward(sx, sy, sz, masks, i, WEST);
    }
    if only(m1, need_wall(SOUTH)) {
        st |= force_toward(sx, sy, sz, masks, i, SOUTH);
    }
    if only(m1, need_wall(NORTH)) {
        st |= force_toward(sx, sy, sz, masks, i, NORTH);
    }
    st
}

/// One pass of `sweep_cell` over every cell; the union of the status flags.
pub fn sweep(sx: usize, sy: usize, sz: usize, masks: &mut Vec<u32>) -> u32 {
    let mut st = 0;
    let mut i = 0;
    while i < masks.len() {
        st |= sweep_cell(sx, sy, sz, masks, i);
        i += 1;
    }
    st
}

/// Sweeps until nothing changes, the assignment dies, or `fuel` sweeps ran.
/// Returns whether it died (then no layout extends the input assignment).
pub fn propagate(sx: usize, sy: usize, sz: usize, masks: &mut Vec<u32>, fuel: usize) -> bool {
    let mut dead = false;
    let mut go = true;
    let mut r = 0;
    while go && r < fuel {
        let st = sweep(sx, sy, sz, masks);
        if st & DEAD != 0 {
            dead = true;
            go = false;
        } else if st == 0 {
            go = false;
        }
        r += 1;
    }
    dead
}

/// The fuel the checker gives `propagate`: every changing sweep removes a kind.
pub fn fix_fuel(cells: usize) -> usize {
    cells * 17 + 1
}

// ---------------------------------------------------------------------------
// The static block bound `blockBoundSupp` (Lean `Domain/BlockSearch.lean`,
// `Domain/BlockBound.lean`, `Domain/SupportBound.lean`) for n ≤ 2 inputs.
// A truth-table mask has 2^n ≤ 4 bits; a set of masks is a bitset over the
// 2^2^n ≤ 16 masks.
// ---------------------------------------------------------------------------

/// `numMasks n = 2^2^n`.
pub fn num_masks(n: u32) -> u32 {
    let cases: u32 = 1 << n;
    1 << cases
}

/// `inMask n k`: the mask of input `k`.
pub fn in_mask(n: u32, k: u32) -> u32 {
    let cases: u32 = 1 << n;
    let mut m = 0;
    let mut x: u32 = 0;
    while x < cases {
        if (x >> k) & 1 == 1 {
            m |= 1 << x;
        }
        x += 1;
    }
    m
}

/// `addOr n c g`: the set `c` together with `x | g` for every member `x`.
pub fn add_or(n: u32, c: u32, g: u32) -> u32 {
    let nm = num_masks(n);
    let mut acc = c;
    let mut x = 0;
    while x < nm {
        if (c >> x) & 1 == 1 {
            acc |= 1 << (x | g);
        }
        x += 1;
    }
    acc
}

/// `cloOf n (inputMasks n)`: every OR of inputs.
pub fn input_clo(n: u32) -> u32 {
    let mut c = 1;
    let mut k = 0;
    while k < n {
        c = add_or(n, c, in_mask(n, k));
        k += 1;
    }
    c
}

/// `closure n s`: every OR of inputs and members of `s`.
pub fn closure(n: u32, s: u32) -> u32 {
    let nm = num_masks(n);
    let mut c = input_clo(n);
    let mut g = 0;
    while g < nm {
        if (s >> g) & 1 == 1 {
            c = add_or(n, c, g);
        }
        g += 1;
    }
    c
}

/// `(0 :: members n s).any (fun h => (cloOf n (inputMasks n ++ [h])).testBit t)`.
pub fn any_one(n: u32, s: u32, ic: u32, t: u32) -> bool {
    let nm = num_masks(n);
    let mut ok = (add_or(n, ic, 0) >> t) & 1 == 1;
    let mut h = 0;
    while h < nm {
        if (s >> h) & 1 == 1 && (add_or(n, ic, h) >> t) & 1 == 1 {
            ok = true;
        }
        h += 1;
    }
    ok
}

/// Append `x` to `out` unless it is there.
pub fn push_unique(out: &mut Vec<u32>, x: u32) {
    let mut found = false;
    let mut j = 0;
    while j < out.len() {
        if out[j] == x {
            found = true;
        }
        j += 1;
    }
    if !found {
        out.push(x);
    }
}

/// The complement `t` of a new function is reachable from `s`: an OR of
/// inputs and at most one member (`wf`), or of inputs and members (`cl` is
/// `closure n s`, `ic` is `input_clo n`).
pub fn step_ok(n: u32, s: u32, wf: bool, ic: u32, cl: u32, t: u32) -> bool {
    if wf {
        any_one(n, s, ic, t)
    } else {
        (cl >> t) & 1 == 1
    }
}

/// The successors of set `s` (`expand`, or `expandWF` when `wf`), appended to `out`.
pub fn expand_into(n: u32, s: u32, wf: bool, out: &mut Vec<u32>) {
    let nm = num_masks(n);
    let full = nm - 1;
    let ic = input_clo(n);
    let cl = closure(n, s);
    let mut g = 0;
    while g < nm {
        if (s >> g) & 1 == 0 && step_ok(n, s, wf, ic, cl, full ^ g) {
            push_unique(out, s | (1 << g));
        }
        g += 1;
    }
}

/// One level up: every successor of every set of `prev`, without duplicates.
pub fn next_level(n: u32, prev: &[u32], wf: bool) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < prev.len() {
        expand_into(n, prev[i], wf, &mut out);
        i += 1;
    }
    out
}

/// `lvl n d` (or `lvlWF n d` when `wf`), up to order.
pub fn level(n: u32, d: u32, wf: bool) -> Vec<u32> {
    let mut cur = Vec::new();
    cur.push(0);
    let mut r = 0;
    while r < d {
        let nxt = next_level(n, &cur, wf);
        cur = nxt;
        r += 1;
    }
    cur
}

/// Every mask of `fs` is a member of the bitset `c`.
pub fn all_in(fs: &[u32], c: u32) -> bool {
    let mut ok = true;
    let mut i = 0;
    while i < fs.len() {
        if (c >> fs[i]) & 1 == 0 {
            ok = false;
        }
        i += 1;
    }
    ok
}

/// `coversAt n fs d`.
pub fn covers_at(n: u32, fs: &[u32], d: u32) -> bool {
    let lv = level(n, d, false);
    let mut ok = false;
    let mut i = 0;
    while i < lv.len() {
        if all_in(fs, closure(n, lv[i])) {
            ok = true;
        }
        i += 1;
    }
    ok
}

/// `minGatesUpTo n fs 0 fuel`.
pub fn min_gates(n: u32, fs: &[u32], fuel: u32) -> u32 {
    let mut d = 0;
    let mut r = fuel;
    let mut res = 0;
    let mut done = false;
    while !done {
        if covers_at(n, fs, d) {
            res = d;
            done = true;
        } else if r == 0 {
            res = d + 1;
            done = true;
        } else {
            d += 1;
            r -= 1;
        }
    }
    res
}

/// `wireForced n fs d`.
pub fn wire_forced(n: u32, fs: &[u32], d: u32) -> bool {
    let lv = level(n, d, true);
    let mut any = false;
    let mut i = 0;
    while i < lv.len() {
        if all_in(fs, lv[i]) {
            any = true;
        }
        i += 1;
    }
    !any
}

/// `members n s` all meet `f`.
pub fn meets_all(n: u32, s: u32, f: u32) -> bool {
    let nm = num_masks(n);
    let mut ok = true;
    let mut m = 0;
    while m < nm {
        if (s >> m) & 1 == 1 && f & m == 0 {
            ok = false;
        }
        m += 1;
    }
    ok
}

/// `suppOk n s f`.
pub fn supp_ok(n: u32, s: u32, f: u32) -> bool {
    (s >> f) & 1 == 0 && meets_all(n, s, f) && !any_one(n, s, input_clo(n), f)
}

/// `fs.any (suppOk n s)`.
pub fn any_supp(n: u32, s: u32, fs: &[u32]) -> bool {
    let mut ok = false;
    let mut i = 0;
    while i < fs.len() {
        if supp_ok(n, s, fs[i]) {
            ok = true;
        }
        i += 1;
    }
    ok
}

/// `supportForced n fs big_n`.
pub fn support_forced(n: u32, fs: &[u32], big_n: u32) -> bool {
    if big_n == 0 {
        false
    } else {
        let lv = level(n, big_n, false);
        let mut ok = true;
        let mut i = 0;
        while i < lv.len() {
            let s = lv[i];
            if all_in(fs, closure(n, s)) && !any_supp(n, s, fs) {
                ok = false;
            }
            i += 1;
        }
        ok
    }
}

/// `blockBound n fs fuel`.
pub fn block_bound(n: u32, fs: &[u32], fuel: u32) -> u32 {
    let big_n = min_gates(n, fs, fuel);
    let blocks = if big_n == 0 { 1 } else { big_n };
    let wire = if covers_at(n, fs, big_n) && wire_forced(n, fs, big_n) { 1 } else { 0 };
    n + big_n + blocks + wire
}

/// **`blockBoundSupp n fs fuel`** for `n ≤ 2` and masks `fs < 2^2^n`; 0 otherwise.
pub fn block_bound_supp(n: u32, fs: &[u32], fuel: u32) -> u32 {
    if n > 2 || !masks_ok(n, fs) {
        0
    } else {
        let big_n = min_gates(n, fs, fuel);
        let supp = if support_forced(n, fs, big_n) { 1 } else { 0 };
        block_bound(n, fs, fuel) + supp
    }
}

/// Every mask of `fs` is below `2^2^n`.
pub fn masks_ok(n: u32, fs: &[u32]) -> bool {
    let nm = num_masks(n);
    let mut ok = true;
    let mut i = 0;
    while i < fs.len() {
        if fs[i] >= nm {
            ok = false;
        }
        i += 1;
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbors_in_a_box() {
        // 2x3x4: cell (1, 2, 3) = (1*3+2)*4+3 = 23.
        let (sx, sy, sz) = (2, 3, 4);
        assert_eq!(neighbor(sx, sy, sz, 23, EAST), None);
        assert_eq!(neighbor(sx, sy, sz, 23, WEST), Some(11));
        assert_eq!(neighbor(sx, sy, sz, 23, SOUTH), Some(19));
        assert_eq!(neighbor(sx, sy, sz, 23, NORTH), None);
        assert_eq!(neighbor(sx, sy, sz, 23, UP), None);
        assert_eq!(neighbor(sx, sy, sz, 23, DOWN), Some(22));
        assert_eq!(neighbor(sx, sy, sz, 0, DOWN), None);
        assert_eq!(neighbor(sx, sy, sz, 0, EAST), Some(12));
    }

    #[test]
    fn bottom_row_loses_standing_kinds() {
        let mut masks = vec![ALL; 2]; // 1x1x2
        let dead = propagate(1, 1, 2, &mut masks, fix_fuel(2));
        assert!(!dead);
        // z = 0: nothing below, no walls: air or solid only.
        assert_eq!(masks[0], AIR | SOLID);
        // z = 1: may stand on z = 0, no walls.
        assert_eq!(masks[1], ALL & !(0xF0 | 0x1E000));
    }

    #[test]
    fn forced_support_outside_dies() {
        let mut masks = vec![1 << 2]; // dust in a one-cell box
        assert!(propagate(1, 1, 1, &mut masks, fix_fuel(1)));
    }

    #[test]
    fn bound_matches_known_values() {
        // Lean `blockBoundSupp_table2` (kernel-checked there).
        let table = [4, 4, 6, 4, 6, 4, 9, 8, 9, 11, 4, 5, 4, 5, 4, 4];
        for f in 0..16u32 {
            assert_eq!(block_bound_supp(2, &[f], 6), table[f as usize], "f = {f}");
        }
        // `blockBoundSupp_half_adder`: XOR (6) and AND (8), fuel 5.
        assert_eq!(block_bound_supp(2, &[6, 8], 5), 11);
        // `blockBoundSupp_table1`: every one-input function needs 3.
        for f in 0..4u32 {
            assert_eq!(block_bound_supp(1, &[f], 6), 3, "n = 1, f = {f}");
        }
        assert_eq!(block_bound_supp(3, &[1], 6), 0);
    }
}
