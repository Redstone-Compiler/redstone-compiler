//! Track S3 (`docs/search_driver.md` §7): a Rust twin of the Lean semantic leaf
//! (`formal/RedstoneFormal/SearchCheckS3.lean`, `worldRefuted`/`semOk`).
//!
//! The settled-state rules are transcribed from `formal/RedstoneFormal/Physics.lean`
//! (`conn`, `points`, `dustNeighbors`, `strongPowered`, `dustPowered`, `drivesDust`,
//! `dustTarget`, `repeaterInput`, `cellSettled`) and the candidate-state computation
//! from `simulate` (gate rounds of Jacobi dust relaxation from zero). The driver uses
//! it only to decide where to put `sem` leaves; the Lean checker re-evaluates every
//! leaf, so a transcription error makes a certificate fail, never a false proof.

/// Kind indices of `Search.kindIdx`.
const AIR: u8 = 0;
const SOLID: u8 = 1;
const DUST: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum D6 {
    E,
    W,
    S,
    N,
    U,
    D,
}

const D4: [D6; 4] = [D6::E, D6::W, D6::S, D6::N];
const D6ALL: [D6; 6] = [D6::E, D6::W, D6::S, D6::N, D6::U, D6::D];

fn opp(d: D6) -> D6 {
    match d {
        D6::E => D6::W,
        D6::W => D6::E,
        D6::S => D6::N,
        D6::N => D6::S,
        D6::U => D6::D,
        D6::D => D6::U,
    }
}

fn perp(d: D6) -> [D6; 2] {
    match d {
        D6::E | D6::W => [D6::S, D6::N],
        _ => [D6::E, D6::W],
    }
}

fn step(p: (i32, i32, i32), d: D6) -> (i32, i32, i32) {
    let (x, y, z) = p;
    match d {
        D6::E => (x + 1, y, z),
        D6::W => (x - 1, y, z),
        D6::N => (x, y + 1, z),
        D6::S => (x, y - 1, z),
        D6::U => (x, y, z + 1),
        D6::D => (x, y, z - 1),
    }
}

/// The horizontal direction of wall index `k` (0 east, 1 west, 2 south, 3 north).
fn wall(k: u8) -> D6 {
    D4[k as usize]
}

fn is_torch(k: u8) -> bool {
    (3..=7).contains(&k)
}
fn is_rep(k: u8) -> bool {
    (8..=11).contains(&k)
}
fn is_switch(k: u8) -> bool {
    (12..=16).contains(&k)
}
/// The attachment direction of a torch or switch kind.
fn attach_dir(k: u8) -> D6 {
    let a = if is_torch(k) { k - 3 } else { k - 12 };
    if a == 0 { D6::D } else { wall(a - 1) }
}
/// The direction a repeater kind reads from (`Repeater(d)` reads side `d`).
fn rep_dir(k: u8) -> D6 {
    wall(k - 8)
}
fn sticks(k: u8) -> bool {
    k == DUST || is_torch(k) || is_switch(k)
}

/// A determined world in a box with a candidate state.
pub(in super::super) struct World<'a> {
    pub size: (usize, usize, usize),
    pub kinds: &'a [u8],
}

/// A state hint: lit mask over the cells and the levels of the dust cells in cell order.
pub(super) type HintBin = (u128, Vec<u8>);

/// A state hint as the JSON fragment `[litMask, [levels]]`.
pub(super) fn hint_json(h: &HintBin) -> String {
    let lv: Vec<String> = h.1.iter().map(|l| l.to_string()).collect();
    format!("[{},[{}]]", h.0, lv.join(","))
}

struct St {
    lit: Vec<bool>,
    level: Vec<u8>,
}

impl World<'_> {
    fn idx(&self, p: (i32, i32, i32)) -> Option<usize> {
        let (sx, sy, sz) = self.size;
        let (x, y, z) = p;
        if x < 0 || y < 0 || z < 0 || x as usize >= sx || y as usize >= sy || z as usize >= sz {
            return None;
        }
        Some((x as usize * sy + y as usize) * sz + z as usize)
    }
    fn pos(&self, i: usize) -> (i32, i32, i32) {
        let (_, sy, sz) = self.size;
        ((i / (sy * sz)) as i32, (i / sz % sy) as i32, (i % sz) as i32)
    }
    fn k(&self, p: (i32, i32, i32)) -> u8 {
        self.idx(p).map_or(AIR, |i| self.kinds[i])
    }
    fn lit(&self, st: &St, p: (i32, i32, i32)) -> bool {
        self.idx(p).is_some_and(|i| st.lit[i])
    }
    fn level(&self, st: &St, p: (i32, i32, i32)) -> u8 {
        self.idx(p).map_or(0, |i| st.level[i])
    }

    fn conn(&self, c: (i32, i32, i32), d: D6) -> bool {
        let n = step(c, d);
        let kn = self.k(n);
        self.k(c) == DUST
            && (sticks(kn)
                || (is_rep(kn) && (rep_dir(kn) == d || rep_dir(kn) == opp(d)))
                || (self.k(step(c, D6::U)) != SOLID && self.k(step(n, D6::U)) == DUST)
                || (kn != SOLID && self.k(step(n, D6::D)) == DUST))
    }

    fn points(&self, c: (i32, i32, i32), d: D6) -> bool {
        self.k(c) == DUST && (self.conn(c, d) || perp(d).iter().all(|&p| !self.conn(c, p)))
    }

    fn dust_neighbors(&self, c: (i32, i32, i32)) -> Vec<(i32, i32, i32)> {
        let mut out = Vec::new();
        for d in D4 {
            let n = step(c, d);
            out.push(n);
            if self.k(n) == SOLID {
                if self.k(step(c, D6::U)) != SOLID {
                    out.push(step(n, D6::U));
                }
            } else {
                out.push(step(n, D6::D));
            }
        }
        out.retain(|&p| self.k(p) == DUST);
        out
    }

    fn strong_powered(&self, st: &St, b: (i32, i32, i32)) -> bool {
        if self.k(b) != SOLID {
            return false;
        }
        let below = step(b, D6::D);
        if is_torch(self.k(below)) && self.lit(st, below) {
            return true;
        }
        for d in D4 {
            let n = step(b, d);
            let kn = self.k(n);
            if is_rep(kn) && rep_dir(kn) == d && self.lit(st, n) {
                return true;
            }
        }
        // Attach.all: floor, wall east, west, south, north; switch `a` at `b.step a.dir.opposite`.
        for a in 0u8..5 {
            let dir = if a == 0 { D6::D } else { wall(a - 1) };
            let n = step(b, opp(dir));
            if self.k(n) == 12 + a && self.lit(st, n) {
                return true;
            }
        }
        false
    }

    fn dust_powered(&self, st: &St, b: (i32, i32, i32)) -> bool {
        if self.k(b) != SOLID {
            return false;
        }
        let up = step(b, D6::U);
        if self.k(up) == DUST && self.level(st, up) > 0 {
            return true;
        }
        D4.iter().any(|&d| {
            let n = step(b, d);
            self.points(n, opp(d)) && self.level(st, n) > 0
        })
    }

    fn block_powered(&self, st: &St, b: (i32, i32, i32)) -> bool {
        self.strong_powered(st, b) || self.dust_powered(st, b)
    }

    fn drives_dust(&self, st: &St, c: (i32, i32, i32), e: D6) -> bool {
        let n = step(c, e);
        let kn = self.k(n);
        if is_torch(kn) {
            self.lit(st, n) && opp(e) != attach_dir(kn)
        } else if is_switch(kn) {
            self.lit(st, n)
        } else if is_rep(kn) {
            self.lit(st, n) && e == rep_dir(kn)
        } else if kn == SOLID {
            self.strong_powered(st, n)
        } else {
            false
        }
    }

    fn dust_target(&self, st: &St, c: (i32, i32, i32)) -> u8 {
        if D6ALL.iter().any(|&e| self.drives_dust(st, c, e)) {
            return 15;
        }
        self.dust_neighbors(c).iter().fold(0, |m, &n| m.max(self.level(st, n).saturating_sub(1)))
    }

    fn repeater_input(&self, st: &St, r: (i32, i32, i32), d: D6) -> bool {
        let n = step(r, d);
        let kn = self.k(n);
        if kn == DUST {
            self.level(st, n) > 0
        } else if is_torch(kn) || is_switch(kn) {
            self.lit(st, n)
        } else if is_rep(kn) {
            self.lit(st, n) && rep_dir(kn) == d
        } else if kn == SOLID {
            self.block_powered(st, n)
        } else {
            false
        }
    }

    fn gate_target(&self, st: &St, inp: &dyn Fn(usize) -> bool, i: usize) -> bool {
        let p = self.pos(i);
        let k = self.kinds[i];
        if is_switch(k) {
            inp(i)
        } else if is_torch(k) {
            !self.block_powered(st, step(p, attach_dir(k)))
        } else if is_rep(k) {
            self.repeater_input(st, p, rep_dir(k))
        } else {
            false
        }
    }

    fn cell_settled(&self, st: &St, inp: &dyn Fn(usize) -> bool, i: usize) -> bool {
        let k = self.kinds[i];
        if is_switch(k) || is_torch(k) || is_rep(k) {
            st.lit[i] == self.gate_target(st, inp, i)
        } else if k == DUST {
            st.level[i] == self.dust_target(st, self.pos(i))
        } else {
            true
        }
    }

    fn dust_fix(&self, lit: &[bool]) -> Vec<u8> {
        let n = self.kinds.len();
        let mut st = St { lit: lit.to_vec(), level: vec![0; n] };
        for _ in 0..(16 * n + 1) {
            let next: Vec<u8> = (0..n)
                .map(|i| if self.kinds[i] == DUST { self.dust_target(&st, self.pos(i)) } else { 0 })
                .collect();
            if next == st.level {
                break;
            }
            st.level = next;
        }
        st.level
    }

    /// `simulate`: the candidate state, then whether it is settled.
    fn simulate(&self, inp: &dyn Fn(usize) -> bool) -> (St, bool) {
        let n = self.kinds.len();
        let mut lit = vec![false; n];
        let mut fuel = n + 2;
        let st = loop {
            let level = self.dust_fix(&lit);
            if fuel == 0 {
                break St { lit, level };
            }
            let st = St { lit, level };
            let next: Vec<bool> = (0..n).map(|i| self.gate_target(&st, inp, i)).collect();
            if next == st.lit {
                break st;
            }
            lit = next;
            fuel -= 1;
        };
        let ok = (0..n).all(|i| self.cell_settled(&st, inp, i));
        (st, ok)
    }

    /// `noSettled`: no gate assignment, with the dust relaxed from zero, is a
    /// settled state (and every relaxation reaches a dust-settled state).
    fn no_settled(&self, inp: &dyn Fn(usize) -> bool) -> bool {
        let n = self.kinds.len();
        let gates: Vec<usize> = (0..n)
            .filter(|&i| { let k = self.kinds[i]; is_switch(k) || is_torch(k) || is_rep(k) })
            .collect();
        if gates.len() > 18 {
            return false;
        }
        (0..1usize << gates.len()).all(|g| {
            let mut lit = vec![false; n];
            for (b, &i) in gates.iter().enumerate() {
                lit[i] = g >> b & 1 == 1;
            }
            let level = self.dust_fix(&lit);
            let st = St { lit, level };
            let dust_ok = (0..n)
                .all(|i| self.kinds[i] != DUST || st.level[i] == self.dust_target(&st, self.pos(i)));
            dust_ok && !gates.iter().all(|&i| st.lit[i] == self.gate_target(&st, inp, i))
        })
    }

    fn obs(&self, st: &St, o: usize) -> bool {
        if self.kinds[o] == DUST { st.level[o] > 0 } else { st.lit[o] }
    }

    /// Per lever vector `j` (switch `k`, in cell-index order, reads bit `k` of `j`),
    /// the simulated state's power per cell (gates lit, dust level > 0, solid
    /// strongly or weakly powered). `None` for a
    /// wrong switch count or when some simulated state is not settled (the anytime
    /// driver's layout check; with `GateAcyclic` the settled state is unique).
    pub(super) fn powered_rows(&self, n: usize) -> Option<Vec<Vec<bool>>> {
        let sw: Vec<usize> = (0..self.kinds.len()).filter(|&i| is_switch(self.kinds[i])).collect();
        if sw.len() != n {
            return None;
        }
        (0..1usize << n)
            .map(|j| {
                let inp = |i: usize| sw.iter().position(|&s| s == i).is_some_and(|k| j >> k & 1 == 1);
                let (st, ok) = self.simulate(&inp);
                ok.then(|| {
                    (0..self.kinds.len())
                        .map(|i| match self.kinds[i] {
                            DUST => st.level[i] > 0,
                            SOLID => self.block_powered(&st, self.pos(i)),
                            _ => st.lit[i],
                        })
                        .collect()
                })
            })
            .collect()
    }

    /// `worldRefuted`: wrong lever count, or under every bit map some output
    /// function is shown on no output-kind cell.
    pub fn refuted(&self, n: usize, outs: &[u64]) -> bool {
        self.refute(n, outs).is_some()
    }

    /// `refuted`, with the state hints of the certificate as a JSON array: one
    /// `[litMask, [dust levels]]` per lever vector, in Lean `boolVecs` order
    /// (switch `k`, in cell-index order, is bit `k` of the vector's index).
    pub fn hints_json(&self, n: usize, outs: &[u64]) -> Option<String> {
        let parts: Vec<String> = self.hints_bin(n, outs)?.iter().map(hint_json).collect();
        Some(format!("[{}]", parts.join(",")))
    }

    /// `hints_json` as data: one `(litMask, dust levels)` per lever vector.
    pub fn hints_bin(&self, n: usize, outs: &[u64]) -> Option<Vec<HintBin>> {
        let res = self.refute(n, outs)?;
        Some(res.iter().map(|(st, _)| self.state_bin(st)).collect())
    }

    /// A diagnostic dump: non-air cells and, per lever vector, settledness and outputs.
    pub fn debug(&self, n: usize) -> String {
        let mut s = String::new();
        for i in 0..self.kinds.len() {
            if self.kinds[i] != AIR {
                s += &format!("{:?}={} ", self.pos(i), self.kinds[i]);
            }
        }
        let sw: Vec<usize> = (0..self.kinds.len()).filter(|&i| is_switch(self.kinds[i])).collect();
        for j in 0..1usize << n.min(sw.len()) {
            let inp = |i: usize| sw.iter().position(|&s| s == i).is_some_and(|k| j >> k & 1 == 1);
            let (st, ok) = self.simulate(&inp);
            let outs: Vec<String> = (0..self.kinds.len())
                .filter(|&i| { let k = self.kinds[i]; k == DUST || is_torch(k) || is_rep(k) })
                .map(|o| format!("{:?}:{}", self.pos(o), self.obs(&st, o) as u8))
                .collect();
            s += &format!("\n  v={j:b} settled={ok} {}", outs.join(" "));
        }
        s
    }

    /// rsdsl `Hard` (Lean `Geo.hard`): a block with a strong driver next to it.
    fn hard(&self, c: (i32, i32, i32)) -> bool {
        if self.k(c) != SOLID {
            return false;
        }
        if is_torch(self.k(step(c, D6::D))) {
            return true;
        }
        if D4.iter().any(|&d| { let kn = self.k(step(c, d)); is_rep(kn) && rep_dir(kn) == d }) {
            return true;
        }
        (0u8..5).any(|a| {
            let dir = if a == 0 { D6::D } else { wall(a - 1) };
            self.k(step(c, opp(dir))) == 12 + a
        })
    }

    /// Lean `Geo.feeds w s t f .dust` with `f` the source kind of `s`.
    fn feeds_dust(&self, s: (i32, i32, i32), t: (i32, i32, i32)) -> bool {
        let (ks, kt) = (self.k(s), self.k(t));
        if kt != DUST {
            return false;
        }
        if ks == DUST {
            D4.iter().any(|&d| {
                let n = step(s, d);
                t == n
                    || (t == step(n, D6::U) && self.k(step(s, D6::U)) != SOLID)
                    || (s == step(step(t, d), D6::U) && self.k(step(t, D6::U)) != SOLID)
            })
        } else if is_torch(ks) {
            D6ALL.iter().any(|&d| d != D6::U && t == step(s, d))
        } else if is_rep(ks) {
            t == step(s, opp(rep_dir(ks)))
        } else if ks == SOLID {
            self.hard(s) && D6ALL.iter().any(|&d| t == step(s, d))
        } else if is_switch(ks) {
            D6ALL.iter().any(|&d| d != attach_dir(ks) && t == step(s, d))
        } else {
            false
        }
    }

    /// Lean `physDelivers` of the source at `s` into dust.
    fn delivers(&self, st: &St, s: (i32, i32, i32)) -> bool {
        let ks = self.k(s);
        if ks == DUST {
            self.level(st, s) > 0
        } else if ks == SOLID {
            self.strong_powered(st, s)
        } else {
            self.lit(st, s)
        }
    }

    /// Track S5: a lit dust with a feeder that does not deliver (`DustExact` fails).
    fn exact_viol(&self, st: &St) -> bool {
        (0..self.kinds.len()).any(|i| {
            if self.kinds[i] != DUST || st.level[i] == 0 {
                return false;
            }
            let t = self.pos(i);
            let mut cands: Vec<(i32, i32, i32)> = D6ALL.iter().map(|&d| step(t, d)).collect();
            for d in D4 {
                cands.push(step(step(t, d), D6::U));
                cands.push(step(step(t, d), D6::D));
            }
            cands.into_iter().any(|s| self.feeds_dust(s, t) && !self.delivers(st, s))
        })
    }

    /// Track S5: a lever vector (switch `k` in cell order reads bit `k`) whose
    /// simulated state is settled and not exact.
    fn exact_refute(&self) -> Option<(usize, St)> {
        let sw: Vec<usize> = (0..self.kinds.len()).filter(|&i| is_switch(self.kinds[i])).collect();
        if sw.len() > 8 {
            return None;
        }
        (0..1usize << sw.len()).find_map(|j| {
            let inp = |i: usize| sw.iter().position(|&s| s == i).is_some_and(|k| j >> k & 1 == 1);
            let (st, ok) = self.simulate(&inp);
            (ok && self.exact_viol(&st)).then_some((j, st))
        })
    }

    /// `exact_refute` as a certificate hint `[vector, [litMask, [dust levels]]]`.
    pub fn exact_hint_json(&self) -> Option<String> {
        let (j, h) = self.exact_hint_bin()?;
        Some(format!("[{j},{}]", hint_json(&h)))
    }

    /// `exact_hint_json` as data: the lever vector and its state.
    pub fn exact_hint_bin(&self) -> Option<(usize, HintBin)> {
        let (j, st) = self.exact_refute()?;
        Some((j, self.state_bin(&st)))
    }

    pub fn exact_refuted(&self) -> bool {
        self.exact_refute().is_some()
    }

    fn state_bin(&self, st: &St) -> HintBin {
        let mut mask: u128 = 0;
        for (i, &l) in st.lit.iter().enumerate() {
            if l {
                mask |= 1 << i;
            }
        }
        let lv: Vec<u8> = (0..self.kinds.len()).filter(|&i| self.kinds[i] == DUST).map(|i| st.level[i]).collect();
        (mask, lv)
    }

    /// The per-lever-vector states (empty for a wrong lever count) when refuted.
    fn refute(&self, n: usize, outs: &[u64]) -> Option<Vec<(St, bool)>> {
        let sw: Vec<usize> = (0..self.kinds.len()).filter(|&i| is_switch(self.kinds[i])).collect();
        if sw.len() != n {
            return Some(Vec::new());
        }
        let cases = 1usize << n;
        let outc: Vec<usize> =
            (0..self.kinds.len()).filter(|&i| { let k = self.kinds[i]; k == DUST || is_torch(k) || is_rep(k) }).collect();
        // One simulation per lever vector `j` (switch `k` reads bit `k` of `j`).
        let res: Vec<(St, bool)> = (0..1usize << n)
            .map(|j| {
                let inp = |i: usize| match sw.iter().position(|&s| s == i) {
                    Some(k) => j >> k & 1 == 1,
                    None => false,
                };
                self.simulate(&inp)
            })
            .collect();
        // Lever vectors with no settled state at all (computed on demand).
        let mut ns: Vec<Option<bool>> = vec![None; 1usize << n];
        let mut sigma = vec![0usize; n];
        loop {
            let vec_of = |x: usize| (0..n).map(|k| (x >> sigma[k] & 1) << k).sum::<usize>();
            let ok = outs.iter().any(|&f| {
                outc.iter().all(|&o| {
                    (0..cases).any(|x| {
                        let (st, ok) = &res[vec_of(x)];
                        *ok && self.obs(st, o) != (f >> x & 1 == 1)
                    })
                })
            });
            let ok = ok
                || (0..cases).any(|x| {
                    let j = vec_of(x);
                    if res[j].1 {
                        return false;
                    }
                    *ns[j].get_or_insert_with(|| {
                        let inp = |i: usize| match sw.iter().position(|&s| s == i) {
                            Some(k) => j >> k & 1 == 1,
                            None => false,
                        };
                        self.no_settled(&inp)
                    })
                });
            if !ok {
                return None;
            }
            // Next tuple (first entry fastest; order does not matter).
            let mut j = 0;
            loop {
                if j == n {
                    return Some(res);
                }
                sigma[j] += 1;
                if sigma[j] < n {
                    break;
                }
                sigma[j] = 0;
                j += 1;
            }
        }
    }
}

/// The kind index of a one-bit mask.
pub(super) fn single(m: u32) -> Option<u8> {
    (m.count_ones() == 1 && m.trailing_zeros() < 17).then(|| m.trailing_zeros() as u8)
}

/// `detOk` + `detWorld`: the world a propagated assignment determines within
/// `budget`, if any.
pub(super) fn det_world(m: &[u32], budget: usize) -> Option<Vec<u8>> {
    let forced = m.iter().filter(|&&x| x & 1 == 0).count();
    let tight = budget <= forced;
    m.iter()
        .map(|&x| match single(x) {
            Some(k) => Some(k),
            None if x & 1 == 1 && tight => Some(AIR),
            None => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel example `copy132_sem` and an inverter that is not refuted.
    #[test]
    fn s3_sem_inverter_examples() {
        let w = World { size: (1, 3, 2), kinds: &[1, 12, 1, 2, 0, 0] };
        assert!(w.refuted(1, &[0b01]));
        let w = World { size: (1, 3, 2), kinds: &[1, 12, 6, 0, 0, 0] };
        assert!(!w.refuted(1, &[0b01]));
        assert!(w.refuted(1, &[0b10]));
    }
}
