//! Track T4 of the fast-optimal effort: minimum blocks by a frontier
//! (transfer-matrix) dynamic program instead of SAT
//! (`docs/frontier_dp_optimal.md`).
//!
//! The DP does not solve Φ. It solves the relaxation **R** of the physical
//! semantics (`formal/RedstoneFormal/Physics.lean`, S0):
//!
//! * a world over the placer's block alphabet that is admissible (Domain,
//!   Support, NoLock, SwitchGap; one lever per input on the model's default
//!   lever sites, one observed output cell that is dust, a torch or a
//!   repeater);
//! * for every input case, *some* Boolean state: lit bits of torches and
//!   repeaters, an `on` bit per dust, `pw`/`strong` bits per solid, such that
//!   - every torch is lit iff its support is not powered, every repeater is
//!     lit iff its back side delivers power (the `cellSettled` rules),
//!   - `pw`/`strong` are exactly `blockPowered`/`strongPowered` computed from
//!     the state,
//!   - driven dust is on, and every on dust lies in a component of on dust
//!     (along `dustNeighbors`) that contains a driven dust (founded power),
//!   - the output cell's value is the truth table.
//!
//! Every Φ solution decodes to a settled physical state per case (S-a, Lean
//! `SettledA.lean`), and a settled state satisfies these Boolean conditions
//! with `on = level > 0` (`Domain/Frontier.lean`, `settled_relaxed`). So
//! `min R ≤ min Φ` for the same box and free pins. Uniqueness of the settled
//! state, timing and transitions are *not* part of R; when the DP's witness
//! also passes the simulator and Φ, the bound is attained.
//!
//! Cells are swept in a linear order (longest horizontal axis outermost,
//! height innermost). Every constraint above reads cells within index distance
//! `D = slice + 2`, so the DP state is the last `D + 1` cells (kind, output
//! flag, per-case bits, a guessed dust connection shape that is checked once
//! its cells are known, per-case witness accumulators) plus, per case, the
//! partition of on dust in the window into components with a "driven" flag.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Fx(u64);

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(i as u64)
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64)
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

pub(super) type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

// Directions: east +x, west -x, north +y, south -y, up +z, down -z.
pub(super) const EAST: u8 = 0;
pub(super) const WEST: u8 = 1;
pub(super) const NORTH: u8 = 2;
pub(super) const SOUTH: u8 = 3;
pub(super) const UP: u8 = 4;
pub(super) const DOWN: u8 = 5;
const DV: [[i64; 3]; 6] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
/// Torch and lever attachments (the direction of the supporting block).
pub(super) const ATTACH: [u8; 5] = [DOWN, EAST, WEST, NORTH, SOUTH];

pub(super) fn opp(d: u8) -> u8 {
    d ^ 1
}

fn perp_mask(d: u8) -> u8 {
    if d < 2 {
        0b1100
    } else {
        0b0011
    }
}

// Kind codes.
pub(super) const AIR: u8 = 0;
pub(super) const SOLID: u8 = 1;
pub(super) const DUST: u8 = 2;
pub(super) fn torch(a: u8) -> u8 {
    3 + a
}
pub(super) fn rep(d: u8) -> u8 {
    9 + d
}
pub(super) fn switch(a: u8, input: u8) -> u8 {
    13 + 6 * input + a
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kd {
    Air,
    Solid,
    Dust,
    Torch(u8),
    Rep(u8),
    Switch(u8, u8),
}

pub(super) fn kd(k: u8) -> Kd {
    match k {
        AIR => Kd::Air,
        SOLID => Kd::Solid,
        DUST => Kd::Dust,
        3..=8 => Kd::Torch(k - 3),
        9..=12 => Kd::Rep(k - 9),
        _ => Kd::Switch((k - 13) % 6, (k - 13) / 6),
    }
}

/// Geometry in DP order: outer = longer horizontal axis, then the other
/// horizontal axis, height innermost.
#[derive(Clone, Debug)]
pub(super) struct Geo {
    pub dim: [usize; 3],
    pub n: usize,
    pub pos: Vec<[i64; 3]>,
    pub nb: Vec<[Option<usize>; 6]>,
    /// Largest index distance between two cells one constraint reads.
    pub span: usize,
    /// The last cell (in DP order) among a cell and its six neighbours.
    pub maxnb: Vec<usize>,
}

impl Geo {
    pub fn new(dim: [usize; 3]) -> Self {
        let (outer, mid) = if dim[1] >= dim[0] { (1, 0) } else { (0, 1) };
        Self::with_axes(dim, outer, mid)
    }

    pub fn with_axes(dim: [usize; 3], outer: usize, mid: usize) -> Self {
        let n = dim[0] * dim[1] * dim[2];
        let (zn, mn) = (dim[2], dim[mid]);
        let mut pos = Vec::with_capacity(n);
        for i in 0..n {
            let mut p = [0i64; 3];
            p[2] = (i % zn) as i64;
            p[mid] = ((i / zn) % mn) as i64;
            p[outer] = (i / (zn * mn)) as i64;
            pos.push(p);
        }
        let index = |p: [i64; 3]| -> Option<usize> {
            for a in 0..3 {
                if p[a] < 0 || p[a] >= dim[a] as i64 {
                    return None;
                }
            }
            Some(p[2] as usize + zn * (p[mid] as usize + mn * p[outer] as usize))
        };
        let nb: Vec<[Option<usize>; 6]> = pos
            .iter()
            .map(|p| {
                let mut out = [None; 6];
                for d in 0..6 {
                    out[d] = index([p[0] + DV[d][0], p[1] + DV[d][1], p[2] + DV[d][2]]);
                }
                out
            })
            .collect();
        let maxnb = (0..n).map(|i| nb[i].iter().flatten().copied().fold(i, usize::max)).collect();
        Self { dim, n, pos, nb, span: zn * mn + 2, maxnb }
    }

    pub fn step(&self, i: usize, d: u8) -> Option<usize> {
        self.nb[i][d as usize]
    }

    pub fn has(&self, i: usize, d: u8) -> bool {
        self.nb[i][d as usize].is_some()
    }

    /// The model's default lever sites: horizontal boundary cells.
    pub fn boundary(&self, i: usize) -> bool {
        let p = self.pos[i];
        p[0] == 0 || p[1] == 0 || p[0] + 1 == self.dim[0] as i64 || p[1] + 1 == self.dim[1] as i64
    }

    /// Row-major index `x + X*(y + Y*z)` of `verify::build_world`.
    pub fn world_index(&self, i: usize) -> usize {
        let p = self.pos[i];
        p[0] as usize + self.dim[0] * (p[1] as usize + self.dim[1] * p[2] as usize)
    }
}

/// Kinds a cell may take (Domain), without levers.
pub(super) fn domain(geo: &Geo, i: usize) -> Vec<u8> {
    let mut kinds = vec![AIR, SOLID];
    if geo.has(i, DOWN) {
        kinds.push(DUST);
    }
    for a in ATTACH {
        if geo.has(i, a) {
            kinds.push(torch(a));
        }
    }
    for d in 0..4 {
        if geo.has(i, DOWN) && geo.has(i, d) && geo.has(i, opp(d)) {
            kinds.push(rep(d));
        }
    }
    kinds
}

pub(super) fn lever_kinds(geo: &Geo, i: usize, inputs: usize) -> Vec<u8> {
    let mut kinds = Vec::new();
    if geo.boundary(i) {
        for input in 0..inputs as u8 {
            for a in ATTACH {
                if geo.has(i, a) {
                    kinds.push(switch(a, input));
                }
            }
        }
    }
    kinds
}

/// `points(c, d)` from a dust connection shape (bit `d` = `conn(c, d)`).
fn points(shape: u8, d: u8) -> bool {
    shape & (1 << d) != 0 || shape & perp_mask(d) == 0
}

/// One cell of the frontier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Slot {
    pub kind: u8,
    pub out: bool,
    /// Per case: lit (torch, repeater, lever), on (dust); solid: the claimed
    /// value of `blockPowered`.
    pub a: u8,
    /// Solid: the claimed value of `strongPowered`.
    pub b: u8,
    /// Solid: the cases in which `a` / `b` were claimed by a reader.
    pub qa: u8,
    pub qb: u8,
    /// Dust: guessed `conn` bits, checked once the cells they read are placed.
    pub shape: u8,
    /// Per case: a powering source was seen (solid), a driver was seen (dust).
    pub acc1: u8,
    /// Per case: a strong source was seen (solid).
    pub acc2: u8,
    /// SwitchGap: bit 0 a torch hangs on / a repeater reads this block,
    /// bit 1 a lever (not attached here) is beside it.
    pub gap: u8,
    /// Per case: component label of on dust (0 when off or not dust).
    pub comp: [u8; 8],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct State {
    pub win: Vec<Slot>,
    /// Per case: driven component labels.
    pub driven: [u16; 8],
    pub inputs: u8,
    pub out: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Problem {
    pub geo: Geo,
    pub inputs: usize,
    /// Truth table: bit `k` is the output in case `k` (input `i` = bit `i` of `k`).
    pub table: u8,
    /// Optional forced (kind, output flag) per cell in DP order.
    pub fixed: Option<Vec<(u8, bool)>>,
    /// Discard partial layouts with more blocks than this.
    pub upper: Option<usize>,
    /// Give up when a layer holds more states than this.
    pub max_states: Option<usize>,
    /// Φ's signal vocabulary (class functions, bit `k` = case `k`): when set,
    /// every dust, torch and repeater carries one of these and every solid
    /// one of these or nothing (rules "차 있는 칸만 신호를 실음", "'꺼짐' 신호는
    /// 블록만"). A Φ restriction, not physics: the bound is then relative to Φ's
    /// representation, and this restriction is not in the Lean transcription.
    /// Also turns on Φ's default-mode wire rule (connected dust, and dust fed
    /// by a torch, lever or repeater, carry the same signal), which follows
    /// from `PhiSA.sound` with `Mode.formula` (reverse implication for dust).
    pub vocab: Option<Vec<u8>>,
    /// Check only these input cases (a weaker relaxation: still a lower bound).
    pub case_list: Option<Vec<usize>>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Outcome {
    pub min: Option<usize>,
    /// (kind, output flag) per cell in DP order.
    pub witness: Option<Vec<(u8, bool)>>,
    pub layer_states: Vec<usize>,
    pub peak: usize,
    pub values_tried: u64,
    pub elapsed: Duration,
    /// The layer at which `max_states` stopped the search.
    pub aborted_at: Option<usize>,
}

struct Ctx<'a> {
    p: &'a Problem,
    /// The input cases the DP checks (all of them unless `Problem::case_list`).
    case_of: Vec<usize>,
    cases: usize,
    full: u8,
    /// The truth table on the checked cases.
    table: u8,
    /// Φ mode: signals wires and torches may carry / solids may carry (projected).
    wire_ok: Option<Vec<u8>>,
    solid_ok: Option<Vec<u8>>,
}

/// Restrict a function over all cases to the cases in `case_of`.
fn project(f: u8, case_of: &[usize]) -> u8 {
    case_of.iter().enumerate().fold(0, |m, (k, &c)| m | (((f >> c) & 1) << k))
}

fn acc_ok(s: &Slot) -> bool {
    s.qa & !s.a & s.acc1 == 0 && s.qb & !s.b & s.acc2 == 0
}

fn claim_pw(s: &mut Slot, val: u8, mask: u8) -> bool {
    if s.qa & mask & (s.a ^ val) != 0 {
        return false;
    }
    s.qa |= mask;
    s.a = (s.a & !mask) | (val & mask);
    acc_ok(s)
}

fn claim_strong(s: &mut Slot, val: u8, mask: u8) -> bool {
    if s.qb & mask & (s.b ^ val) != 0 {
        return false;
    }
    s.qb |= mask;
    s.b = (s.b & !mask) | (val & mask);
    acc_ok(s)
}

impl<'a> Ctx<'a> {
    fn lever_mask(&self, input: u8) -> u8 {
        let mut m = 0;
        for k in 0..self.cases {
            if self.case_of[k] & (1 << input) != 0 {
                m |= 1 << k;
            }
        }
        m
    }

    /// The effect of the block at `s` on its neighbour `t = s + e`. A solid
    /// `s` beside a dust `t` is left to `pending` (its strong power may not be
    /// known yet).
    fn relate(&self, sv: &mut Slot, tv: &mut Slot, e: u8, pending: &mut u8) -> bool {
        let (ks, kt) = (kd(sv.kind), kd(tv.kind));
        let full = self.full;
        // Support.
        if e == UP && matches!(kt, Kd::Dust | Kd::Rep(_) | Kd::Torch(DOWN) | Kd::Switch(DOWN, _)) && ks != Kd::Solid {
            return false;
        }
        match kt {
            Kd::Torch(a) | Kd::Switch(a, _) if a == opp(e) => {
                if ks != Kd::Solid {
                    return false;
                }
                // A torch is lit iff its support is not powered.
                if let Kd::Torch(_) = kt {
                    if !claim_pw(sv, !tv.a & full, full) {
                        return false;
                    }
                }
            }
            _ => {}
        }
        // A repeater is lit iff its back side delivers power.
        if let Kd::Rep(d) = kt {
            if d == opp(e) {
                if ks == Kd::Solid {
                    if !claim_pw(sv, tv.a, full) {
                        return false;
                    }
                } else {
                    let input = match ks {
                        Kd::Dust | Kd::Torch(_) | Kd::Switch(..) => sv.a,
                        Kd::Rep(e2) if e2 == d => sv.a,
                        _ => 0,
                    };
                    if tv.a != input {
                        return false;
                    }
                }
            }
        }
        // Power into a solid block.
        if kt == Kd::Solid {
            let mut strong = 0u8;
            let mut weak = 0u8;
            match ks {
                Kd::Torch(_) if e == UP => strong |= sv.a,
                Kd::Rep(d) if e == opp(d) => strong |= sv.a,
                Kd::Switch(a, _) if e == a => strong |= sv.a,
                Kd::Dust if e == DOWN => weak |= sv.a,
                // Weak power from dust beside: needs its shape (resolved by `place`).
                Kd::Dust if e < 4 && sv.a != 0 => *pending |= 2,
                _ => {}
            }
            tv.acc1 |= strong | weak;
            tv.acc2 |= strong;
            if !acc_ok(tv) {
                return false;
            }
        }
        // Φ (default mode): dust carries exactly the signal of each torch,
        // lever or repeater that feeds it.
        if kt == Kd::Dust && self.wire_ok.is_some() {
            let feeds = match ks {
                Kd::Torch(a) => e != a,
                Kd::Switch(..) => true,
                Kd::Rep(d) => opp(e) == d,
                _ => false,
            };
            if feeds && tv.a != sv.a {
                return false;
            }
        }
        // Full-strength drive into dust.
        if kt == Kd::Dust {
            let dm = match ks {
                Kd::Torch(a) if e != a => sv.a,
                Kd::Switch(..) => sv.a,
                Kd::Rep(d) if opp(e) == d => sv.a,
                Kd::Solid => {
                    *pending |= 1;
                    0
                }
                _ => 0,
            };
            if dm & !tv.a != 0 {
                return false;
            }
            tv.acc1 |= dm;
        }
        // NoLock: a repeater's output into another repeater's side.
        if let (Kd::Rep(d), Kd::Rep(q)) = (ks, kt) {
            if e == opp(d) && (q < 2) != (d < 2) {
                return false;
            }
        }
        // SwitchGap.
        match ks {
            Kd::Switch(a, _) if e != a => tv.gap |= 2,
            Kd::Torch(a) if e == a => tv.gap |= 1,
            Kd::Rep(d) if e == d && kt == Kd::Solid => tv.gap |= 1,
            _ => {}
        }
        tv.gap != 3
    }

    /// Drop the oldest cell of the window.
    fn finalize(&self, st: &mut State) -> bool {
        let q = st.win[0];
        if q.kind == DUST {
            for k in 0..self.cases {
                let l = q.comp[k];
                if l == 0 || st.driven[k] & (1 << l) != 0 {
                    continue;
                }
                if !st.win[1..].iter().any(|s| s.comp[k] == l) {
                    return false;
                }
            }
        }
        st.win.remove(0);
        self.canonical(st);
        true
    }

    fn canonical(&self, st: &mut State) {
        for k in 0..self.cases {
            let mut map = [0u8; 16];
            let mut next = 1u8;
            for s in st.win.iter_mut() {
                let l = s.comp[k] as usize;
                if l != 0 {
                    if map[l] == 0 {
                        map[l] = next;
                        next += 1;
                    }
                    s.comp[k] = map[l];
                }
            }
            let mut d = 0u16;
            for l in 1..16 {
                if st.driven[k] & (1 << l) != 0 && map[l] != 0 {
                    d |= 1 << map[l];
                }
            }
            st.driven[k] = d;
        }
    }

    /// Place cell `p` with value `v` after the window `[lo, p)`; pushes the
    /// resulting states (several when a solid's strong power must be guessed).
    fn place(&self, st: &State, p: usize, mut v: Slot, out: &mut Vec<State>) {
        let geo = &self.p.geo;
        let mut ns = st.clone();
        let lo = p - ns.win.len();
        if v.kind == DUST {
            for k in 0..self.cases {
                if v.a & (1 << k) != 0 {
                    let max = ns.win.iter().map(|s| s.comp[k]).max().unwrap_or(0);
                    v.comp[k] = max + 1;
                }
            }
        }
        if v.out {
            if ns.out || v.a != self.table {
                return;
            }
            ns.out = true;
        }
        if let Kd::Switch(_, input) = kd(v.kind) {
            if ns.inputs & (1 << input) != 0 {
                return;
            }
            ns.inputs |= 1 << input;
        }
        ns.win.push(v);
        let at = |i: usize| i - lo;
        // Solid beside dust: (solid, dust).
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        // Dust beside a solid: (dust, solid, direction from dust to solid).
        let mut wpairs: Vec<(usize, usize, u8)> = Vec::new();
        for e in 0..6u8 {
            let Some(q) = geo.step(p, e) else { continue };
            if q > p {
                continue;
            }
            let (qi, pi) = (at(q), at(p));
            let (mut qv, mut pv) = (ns.win[qi], ns.win[pi]);
            let (mut pend1, mut pend2) = (0u8, 0u8);
            if !self.relate(&mut qv, &mut pv, opp(e), &mut pend1) || !self.relate(&mut pv, &mut qv, e, &mut pend2) {
                return;
            }
            ns.win[qi] = qv;
            ns.win[pi] = pv;
            if pend1 & 1 != 0 {
                pairs.push((q, p));
            }
            if pend2 & 1 != 0 {
                pairs.push((p, q));
            }
            if pend1 & 2 != 0 {
                wpairs.push((q, p, opp(e)));
            }
            if pend2 & 2 != 0 {
                wpairs.push((p, q, e));
            }
        }
        // Dust connection shape and dust-dust edges, at the last cell they read.
        let kind_of = |w: &Vec<Slot>, i: Option<usize>| i.map_or(AIR, |i| w[i - lo].kind);
        for c in lo..=p {
            if ns.win[at(c)].kind != DUST {
                continue;
            }
            let up = geo.step(c, UP);
            for d in 0..4u8 {
                let n = geo.step(c, d);
                let nu = n.and_then(|n| geo.step(n, UP));
                let nd = n.and_then(|n| geo.step(n, DOWN));
                let last = [Some(c), n, up, nu, nd].iter().flatten().copied().max().unwrap();
                if last != p {
                    continue;
                }
                let (kn, kup, knu, knd) =
                    (kind_of(&ns.win, n), kind_of(&ns.win, up), kind_of(&ns.win, nu), kind_of(&ns.win, nd));
                let sticks = matches!(kd(kn), Kd::Dust | Kd::Torch(_) | Kd::Switch(..));
                let axis = matches!(kd(kn), Kd::Rep(e) if e == d || e == opp(d));
                let conn = sticks || axis || (kup != SOLID && knu == DUST) || (kn != SOLID && knd == DUST);
                // The shape bit is known from now on (`qb` marks known bits of a dust).
                let cs = &mut ns.win[at(c)];
                if cs.qb & (1 << d) != 0 {
                    if (cs.shape >> d) & 1 != conn as u8 {
                        return;
                    }
                } else {
                    cs.qb |= 1 << d;
                    cs.shape |= (conn as u8) << d;
                }
                // dustNeighbors(c) through direction d.
                let m = if kn == DUST {
                    n
                } else if kn == SOLID {
                    if kup == SOLID {
                        None
                    } else {
                        nu
                    }
                } else {
                    nd
                };
                let Some(m) = m else { continue };
                if kind_of(&ns.win, Some(m)) != DUST {
                    continue;
                }
                // Φ (default mode): connected dust carries one signal.
                if self.wire_ok.is_some() && ns.win[at(c)].a != ns.win[at(m)].a {
                    return;
                }
                for k in 0..self.cases {
                    let (lc, lm) = (ns.win[at(c)].comp[k], ns.win[at(m)].comp[k]);
                    if lc == 0 || lm == 0 || lc == lm {
                        continue;
                    }
                    for s in ns.win.iter_mut() {
                        if s.comp[k] == lm {
                            s.comp[k] = lc;
                        }
                    }
                    if ns.driven[k] & (1 << lm) != 0 {
                        ns.driven[k] |= 1 << lc;
                    }
                    ns.driven[k] &= !(1 << lm);
                }
            }
        }
        // Strong power of solids beside dust: known, claimed, or guessed now.
        let mut vars: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for &(s, c) in &pairs {
            let (si, ci) = (at(s), at(c));
            let on = ns.win[ci].a;
            if !claim_strong(&mut ns.win[si], 0, self.full & !on) {
                return;
            }
            let sv = ns.win[si];
            let known = if geo.maxnb[s] == p { self.full } else { sv.qb };
            let val = if geo.maxnb[s] == p { sv.acc2 } else { sv.b };
            ns.win[ci].acc1 |= on & known & val;
            for k in 0..self.cases {
                if on & !known & (1 << k) != 0 {
                    match vars.iter_mut().find(|x| x.0 == s && x.1 == k) {
                        Some(x) => x.2.push(c),
                        None => vars.push((s, k, vec![c])),
                    }
                }
            }
        }
        // Shape bits that weak power reads before they are known: guessed now.
        let mut dvars: Vec<(usize, u8)> = Vec::new();
        for &(c, _, e) in &wpairs {
            let unknown = ((1 << e) | perp_mask(e)) & !ns.win[at(c)].qb;
            for d in 0..4u8 {
                if unknown & (1 << d) != 0 && !dvars.contains(&(c, d)) {
                    dvars.push((c, d));
                }
            }
        }
        let nv = vars.len() + dvars.len();
        for bits in 0u32..(1 << nv) {
            let mut bs = if bits + 1 == (1 << nv) { std::mem::replace(&mut ns, st.clone()) } else { ns.clone() };
            let mut ok = true;
            for (j, &(c, d)) in dvars.iter().enumerate() {
                let v = ((bits >> (vars.len() + j)) & 1) as u8;
                let cs = &mut bs.win[at(c)];
                cs.qb |= 1 << d;
                cs.shape |= v << d;
            }
            for &(c, t, e) in &wpairs {
                let weak = if points(bs.win[at(c)].shape, e) { bs.win[at(c)].a } else { 0 };
                let tv = &mut bs.win[at(t)];
                tv.acc1 |= weak;
                if !acc_ok(tv) {
                    ok = false;
                }
            }
            for (j, (s, k, cs)) in vars.iter().enumerate() {
                if !ok {
                    break;
                }
                let v = ((bits >> j) & 1) as u8;
                if !claim_strong(&mut bs.win[at(*s)], v << k, 1 << k) {
                    ok = false;
                    break;
                }
                if v == 1 {
                    for &c in cs {
                        bs.win[at(c)].acc1 |= 1 << k;
                    }
                }
            }
            if ok && self.complete(&mut bs, p, lo) {
                out.push(bs);
            }
        }
    }

    /// Cells whose last neighbour is `p`: check claims and forget what no
    /// later cell reads; mark driven components; canonical labels.
    fn complete(&self, st: &mut State, p: usize, lo: usize) -> bool {
        let geo = &self.p.geo;
        for k in 0..self.cases {
            for s in st.win.iter() {
                if s.kind == DUST && s.acc1 & (1 << k) != 0 && s.comp[k] != 0 {
                    st.driven[k] |= 1 << s.comp[k];
                }
            }
        }
        for i in lo..=p {
            if geo.maxnb[i] != p {
                continue;
            }
            let s = &mut st.win[i - lo];
            match kd(s.kind) {
                Kd::Solid => {
                    if s.qa & (s.a ^ s.acc1) != 0 || s.qb & (s.b ^ s.acc2) != 0 {
                        return false;
                    }
                    if let Some(v) = &self.solid_ok {
                        if !v.contains(&s.acc1) {
                            return false;
                        }
                    }
                    s.a = 0;
                    s.b = 0;
                    s.qa = 0;
                    s.qb = 0;
                    s.acc1 = 0;
                    s.acc2 = 0;
                }
                Kd::Dust => s.acc1 = 0,
                Kd::Torch(_) | Kd::Rep(_) | Kd::Switch(..) => s.a = 0,
                Kd::Air => {}
            }
            s.gap = 0;
        }
        self.canonical(st);
        true
    }

    fn values(&self, p: usize) -> Vec<Slot> {
        let geo = &self.p.geo;
        let mut kinds = domain(geo, p);
        kinds.extend(lever_kinds(geo, p, self.p.inputs));
        let forced = self.p.fixed.as_ref().map(|f| f[p]);
        if let Some((k, _)) = forced {
            kinds.retain(|&x| x == k);
        }
        let mut out = Vec::new();
        let full = self.full as usize;
        // With Φ's vocabulary, wires and torches are never constant off.
        let carries = |a: usize| self.wire_ok.as_ref().map_or(true, |v| v.contains(&(a as u8)));
        for kind in kinds {
            let base = Slot { kind, ..Default::default() };
            let outs: &[bool] = match forced {
                Some((_, true)) => &[true],
                Some((_, false)) => &[false],
                None => &[false, true],
            };
            match kd(kind) {
                Kd::Air | Kd::Solid => out.push(base),
                Kd::Dust => {
                    let mut allowed = 0u8;
                    for d in 0..4 {
                        if geo.has(p, d) {
                            allowed |= 1 << d;
                        }
                    }
                    for &o in outs {
                        for a in 0..=full {
                            if (o && a as u8 != self.table) || !carries(a) {
                                continue;
                            }
                            let _ = allowed;
                            out.push(Slot { a: a as u8, out: o, ..base });
                        }
                    }
                }
                Kd::Torch(_) | Kd::Rep(_) => {
                    for &o in outs {
                        for a in 0..=full {
                            if (o && a as u8 != self.table) || !carries(a) {
                                continue;
                            }
                            out.push(Slot { a: a as u8, out: o, ..base });
                        }
                    }
                }
                Kd::Switch(_, input) => {
                    if forced.map_or(true, |(_, o)| !o) {
                        out.push(Slot { a: self.lever_mask(input), ..base });
                    }
                }
            }
        }
        out
    }
}

/// Minimum number of non-air blocks of R, with the frontier state counts.
pub(super) fn solve(problem: &Problem) -> Outcome {
    let start = Instant::now();
    let case_of: Vec<usize> = problem.case_list.clone().unwrap_or_else(|| (0..1usize << problem.inputs).collect());
    let cases = case_of.len();
    let wire_ok = problem.vocab.as_ref().map(|v| {
        let mut w: Vec<u8> = v.iter().filter(|&&f| f != 0).map(|&f| project(f, &case_of)).collect();
        w.sort();
        w.dedup();
        w
    });
    let solid_ok = problem.vocab.as_ref().map(|v| {
        let mut w: Vec<u8> = v.iter().map(|&f| project(f, &case_of)).chain([0]).collect();
        w.sort();
        w.dedup();
        w
    });
    let ctx = Ctx {
        p: problem,
        table: project(problem.table, &case_of),
        case_of,
        cases,
        full: ((1u16 << cases) - 1) as u8,
        wire_ok,
        solid_ok,
    };
    let geo = &problem.geo;
    let d = geo.span;
    let mut outcome = Outcome::default();
    let mut cur: FxMap<State, u32> = FxMap::default();
    cur.insert(State { win: Vec::new(), driven: [0; 8], inputs: 0, out: false }, 0);
    let mut cur_info: Vec<(u16, u32, u8, bool)> = vec![(0, 0, 0, false)];
    let mut history: Vec<Vec<(u32, u8, bool)>> = Vec::new();
    let mut produced = Vec::new();
    for p in 0..geo.n {
        let vals = ctx.values(p);
        let mut next: FxMap<State, u32> = FxMap::default();
        let mut info: Vec<(u16, u32, u8, bool)> = Vec::new();
        for (st, &idx) in cur.iter() {
            let cost = cur_info[idx as usize].0;
            let mut st = st.clone();
            if p > d && !ctx.finalize(&mut st) {
                continue;
            }
            for &v in &vals {
                outcome.values_tried += 1;
                let c = cost + (v.kind != AIR) as u16;
                if problem.upper.is_some_and(|u| c as usize > u) {
                    continue;
                }
                produced.clear();
                ctx.place(&st, p, v, &mut produced);
                for ns in produced.drain(..) {
                    // Levers still missing and the output, if not placed yet, cost a block each.
                    if let Some(u) = problem.upper {
                        let missing = problem.inputs as u32 - ns.inputs.count_ones() + (!ns.out) as u32;
                        if c as usize + missing as usize > u {
                            continue;
                        }
                    }
                    match next.get(&ns) {
                        Some(&j) => {
                            if info[j as usize].0 > c {
                                info[j as usize] = (c, idx, v.kind, v.out);
                            }
                        }
                        None => {
                            next.insert(ns, info.len() as u32);
                            info.push((c, idx, v.kind, v.out));
                        }
                    }
                }
            }
        }
        outcome.layer_states.push(next.len());
        outcome.peak = outcome.peak.max(next.len());
        if problem.max_states.is_some_and(|m| next.len() > m) {
            if std::env::var("T4_PROFILE").is_ok() {
                // How much of the frontier is distinct block layouts, and how much is state.
                let mut kinds: FxMap<Vec<(u8, bool)>, usize> = FxMap::default();
                let mut solids_claimed = 0usize;
                let mut dust_cells = 0usize;
                for st in next.keys() {
                    *kinds.entry(st.win.iter().map(|s| (s.kind, s.out)).collect()).or_default() += 1;
                    solids_claimed += st.win.iter().filter(|s| s.kind == SOLID && (s.qa | s.qb) != 0).count();
                    dust_cells += st.win.iter().filter(|s| s.kind == DUST).count();
                }
                let mut v: Vec<usize> = kinds.values().copied().collect();
                v.sort_unstable_by(|a, b| b.cmp(a));
                let nonair: f64 = kinds.keys().map(|k| k.iter().filter(|c| c.0 != AIR).count() as f64).sum::<f64>() / kinds.len() as f64;
                eprintln!(
                    "profile layer {p}: states {} distinct layouts {} (mean non-air {nonair:.2}) states/layout max {:?} claimed-solid slots/state {:.2} dust/state {:.2}",
                    next.len(), kinds.len(), &v[..v.len().min(5)],
                    solids_claimed as f64 / next.len() as f64, dust_cells as f64 / next.len() as f64
                );
            }
            outcome.aborted_at = Some(p);
            outcome.elapsed = start.elapsed();
            return outcome;
        }
        history.push(info.iter().map(|&(_, parent, k, o)| (parent, k, o)).collect());
        cur = next;
        cur_info = info;
    }
    let full_inputs = ((1u16 << problem.inputs) - 1) as u8;
    let mut best: Option<(u16, u32)> = None;
    for (st, &idx) in cur.iter() {
        let mut st = st.clone();
        let mut ok = st.out && st.inputs == full_inputs;
        while ok && !st.win.is_empty() {
            ok = ctx.finalize(&mut st);
        }
        if ok {
            let c = cur_info[idx as usize].0;
            if best.map_or(true, |(b, _)| c < b) {
                best = Some((c, idx));
            }
        }
    }
    if let Some((c, mut idx)) = best {
        outcome.min = Some(c as usize);
        let mut w = vec![(AIR, false); geo.n];
        for p in (0..geo.n).rev() {
            let (parent, k, o) = history[p][idx as usize];
            w[p] = (k, o);
            idx = parent;
        }
        outcome.witness = Some(w);
    }
    outcome.elapsed = start.elapsed();
    outcome
}

// ===== independent global checker of R (for tests) =========================

/// Domain, Support, NoLock, SwitchGap, one lever per input on the default
/// sites and (with `with_output`) exactly one observed dust, torch or repeater.
pub(super) fn admissible(geo: &Geo, inputs: usize, w: &[(u8, bool)], with_output: bool) -> bool {
    let n = geo.n;
    let kind = |i: Option<usize>| i.map_or(AIR, |i| w[i].0);
    // Admissibility.
    let mut used = 0u8;
    let mut outs = 0;
    for i in 0..n {
        let (k, o) = w[i];
        if o {
            outs += 1;
            if !matches!(kd(k), Kd::Dust | Kd::Torch(_) | Kd::Rep(_)) {
                return false;
            }
        }
        let below = kind(geo.step(i, DOWN));
        match kd(k) {
            Kd::Dust => {
                if below != SOLID {
                    return false;
                }
            }
            Kd::Rep(d) => {
                if below != SOLID || !geo.has(i, d) || !geo.has(i, opp(d)) {
                    return false;
                }
                if let Kd::Rep(q) = kd(kind(geo.step(i, opp(d)))) {
                    if (q < 2) != (d < 2) {
                        return false;
                    }
                }
            }
            Kd::Torch(a) => {
                if kind(geo.step(i, a)) != SOLID {
                    return false;
                }
            }
            Kd::Switch(a, input) => {
                if !geo.boundary(i) || kind(geo.step(i, a)) != SOLID || used & (1 << input) != 0 {
                    return false;
                }
                used |= 1 << input;
                for d in 0..6u8 {
                    if d == a {
                        continue;
                    }
                    let Some(t) = geo.step(i, d) else { continue };
                    for b in ATTACH {
                        if kind(geo.step(t, opp(b))) == torch(b) {
                            return false;
                        }
                    }
                    if w[t].0 == SOLID {
                        for e in 0..4u8 {
                            if kind(geo.step(t, e)) == rep(opp(e)) {
                                return false;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if (with_output && outs != 1) || used as usize != (1 << inputs) - 1 {
        return false;
    }
    true
}

/// Whether a whole world is in R, checked globally: per case, every Boolean
/// assignment of lit/on bits is tried, and `pw`/`strong`, `points` and the
/// dust graph are computed from the definitions (not from the DP's guessed
/// shapes and accumulators).
pub(super) fn relaxed_accepts(geo: &Geo, inputs: usize, table: u8, w: &[(u8, bool)]) -> bool {
    let n = geo.n;
    let kind = |i: Option<usize>| i.map_or(AIR, |i| w[i].0);
    let cases = 1usize << inputs;
    if !admissible(geo, inputs, w, true) {
        return false;
    }
    // World-derived dust structure (Physics.lean `conn`, `points`, `dustNeighbors`).
    let conn = |c: usize, d: u8| -> bool {
        let n = geo.step(c, d);
        let kn = kind(n);
        let sticks = matches!(kd(kn), Kd::Dust | Kd::Torch(_) | Kd::Switch(..));
        let axis = matches!(kd(kn), Kd::Rep(e) if e == d || e == opp(d));
        sticks
            || axis
            || (kind(geo.step(c, UP)) != SOLID && kind(n.and_then(|n| geo.step(n, UP))) == DUST)
            || (kn != SOLID && kind(n.and_then(|n| geo.step(n, DOWN))) == DUST)
    };
    let pointsg = |c: usize, d: u8| -> bool {
        conn(c, d) || (0..4u8).filter(|p| perp_mask(d) & (1 << p) != 0).all(|p| !conn(c, p))
    };
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for c in 0..n {
        if w[c].0 != DUST {
            continue;
        }
        for d in 0..4u8 {
            let Some(nn) = geo.step(c, d) else { continue };
            let kn = w[nn].0;
            if kn == DUST {
                nbrs[c].push(nn);
            }
            let m = if kn == SOLID {
                if kind(geo.step(c, UP)) == SOLID {
                    None
                } else {
                    geo.step(nn, UP)
                }
            } else {
                geo.step(nn, DOWN)
            };
            if let Some(m) = m {
                if w[m].0 == DUST {
                    nbrs[c].push(m);
                }
            }
        }
    }
    let gates: Vec<usize> = (0..n).filter(|&i| matches!(kd(w[i].0), Kd::Torch(_) | Kd::Rep(_) | Kd::Dust)).collect();
    if gates.len() > 22 {
        panic!("too many state bits for the global checker");
    }
    'case: for k in 0..cases {
        let want = table & (1 << k) != 0;
        'assign: for bits in 0u32..(1 << gates.len()) {
            let mut lit = vec![false; n];
            for (j, &g) in gates.iter().enumerate() {
                lit[g] = bits & (1 << j) != 0;
            }
            for i in 0..n {
                if let Kd::Switch(_, input) = kd(w[i].0) {
                    lit[i] = k & (1 << input) != 0;
                }
            }
            let strong = |b: usize| -> bool {
                if w[b].0 != SOLID {
                    return false;
                }
                if let Some(t) = geo.step(b, DOWN) {
                    if matches!(kd(w[t].0), Kd::Torch(_)) && lit[t] {
                        return true;
                    }
                }
                for d in 0..4u8 {
                    if let Some(r) = geo.step(b, d) {
                        if w[r].0 == rep(d) && lit[r] {
                            return true;
                        }
                    }
                }
                for a in ATTACH {
                    if let Some(s) = geo.step(b, opp(a)) {
                        if matches!(kd(w[s].0), Kd::Switch(x, _) if x == a) && lit[s] {
                            return true;
                        }
                    }
                }
                false
            };
            let powered = |b: usize| -> bool {
                if w[b].0 != SOLID {
                    return false;
                }
                if strong(b) {
                    return true;
                }
                if let Some(u) = geo.step(b, UP) {
                    if w[u].0 == DUST && lit[u] {
                        return true;
                    }
                }
                (0..4u8).any(|d| {
                    geo.step(b, d).is_some_and(|c| w[c].0 == DUST && lit[c] && pointsg(c, opp(d)))
                })
            };
            let driven = |c: usize| -> bool {
                (0..6u8).any(|e| {
                    let Some(s) = geo.step(c, e) else { return false };
                    match kd(w[s].0) {
                        Kd::Torch(a) => lit[s] && opp(e) != a,
                        Kd::Switch(..) => lit[s],
                        Kd::Rep(d) => lit[s] && e == d,
                        Kd::Solid => strong(s),
                        _ => false,
                    }
                })
            };
            for i in 0..n {
                match kd(w[i].0) {
                    Kd::Torch(a) => {
                        if lit[i] == powered(geo.step(i, a).unwrap()) {
                            continue 'assign;
                        }
                    }
                    Kd::Rep(d) => {
                        let s = geo.step(i, d).unwrap();
                        let input = match kd(w[s].0) {
                            Kd::Dust | Kd::Torch(_) | Kd::Switch(..) => lit[s],
                            Kd::Rep(e) => lit[s] && e == d,
                            Kd::Solid => powered(s),
                            Kd::Air => false,
                        };
                        if lit[i] != input {
                            continue 'assign;
                        }
                    }
                    Kd::Dust => {
                        if driven(i) && !lit[i] {
                            continue 'assign;
                        }
                    }
                    _ => {}
                }
                if w[i].1 && lit[i] != want {
                    continue 'assign;
                }
            }
            // Founded dust: every on dust reaches a driven on dust through on dust.
            let mut seen = vec![false; n];
            let mut stack: Vec<usize> = (0..n).filter(|&c| w[c].0 == DUST && lit[c] && driven(c)).collect();
            for &c in &stack {
                seen[c] = true;
            }
            while let Some(c) = stack.pop() {
                for &m in &nbrs[c] {
                    if lit[m] && !seen[m] {
                        seen[m] = true;
                        stack.push(m);
                    }
                }
            }
            if (0..n).any(|c| w[c].0 == DUST && lit[c] && !seen[c]) {
                continue 'assign;
            }
            continue 'case;
        }
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::place_and_route::local_placer::exact::encode::CellKind;
    use crate::transform::place_and_route::local_placer::exact::verify;
    use crate::transform::place_and_route::local_placer::exact::{ExactLocalPlacer, ExactOutcome, ExactPlacerConfig};
    use crate::world::block::Direction;
    use crate::world::position::{DimSize, Position};
    use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
    use crate::world::World;
    use rand::{Rng, SeedableRng};

    fn dir_of(d: u8) -> Direction {
        [Direction::East, Direction::West, Direction::North, Direction::South, Direction::Top, Direction::Bottom][d as usize]
    }

    /// World in `verify::build_world` order, and the lever cells per input.
    pub(super) fn to_cells(geo: &Geo, w: &[(u8, bool)], inputs: usize) -> (Vec<CellKind>, Vec<usize>, usize) {
        let mut cells = vec![CellKind::Air; geo.n];
        let mut levers = vec![usize::MAX; inputs];
        let mut out = usize::MAX;
        for i in 0..geo.n {
            let j = geo.world_index(i);
            cells[j] = match kd(w[i].0) {
                Kd::Air => CellKind::Air,
                Kd::Solid => CellKind::Solid,
                Kd::Dust => CellKind::Dust,
                Kd::Torch(a) => CellKind::Torch(dir_of(a)),
                Kd::Rep(d) => CellKind::Repeater(dir_of(d)),
                Kd::Switch(a, input) => {
                    levers[input as usize] = j;
                    CellKind::Switch(dir_of(a))
                }
            };
            if w[i].1 {
                out = j;
            }
        }
        (cells, levers, out)
    }

    /// The Exact verifier's check (`verify_rows`): every transition `j -> k`
    /// shows the truth table at the output, no limit hit, no burnout.
    pub(super) fn physical_ok(geo: &Geo, w: &[(u8, bool)], inputs: usize, table: u8) -> bool {
        const MAX_CYCLES: usize = 256;
        const MAX_EVENTS: usize = 50_000;
        let dim = DimSize(geo.dim[0], geo.dim[1], geo.dim[2]);
        let (cells, levers, out) = to_cells(geo, w, inputs);
        let pos = |j: usize| Position(j % dim.0, (j / dim.0) % dim.1, j / (dim.0 * dim.1));
        let inputs_of = |case: usize| -> Vec<(Position, bool)> {
            levers.iter().enumerate().map(|(b, &j)| (pos(j), case & (1 << b) != 0)).collect()
        };
        let world = World::from(&verify::build_world(dim, &cells));
        let Ok(base) = Simulator::from_settled_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 0) else {
            return false;
        };
        let cases = 1 << inputs;
        for from in 0..cases {
            let mut sim = base.clone();
            if sim.drive_inputs_with_limits(inputs_of(from), MAX_CYCLES, MAX_EVENTS).is_err() {
                return false;
            }
            if sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES).is_err() {
                return false;
            }
            for to in 0..cases {
                let mut s = sim.clone();
                if s.drive_inputs_with_limits(inputs_of(to), MAX_CYCLES, MAX_EVENTS).is_err() {
                    return false;
                }
                for (position, block) in s.world().iter_block() {
                    if block.kind.is_torch() && s.is_torch_burned_out(position) {
                        return false;
                    }
                }
                let on = s.world()[pos(out)].kind.is_powered();
                if on != (table & (1 << to) != 0) {
                    return false;
                }
            }
        }
        true
    }

    /// Every admissible world of a tiny box (levers on the default sites, one
    /// per input), without an output flag.
    fn worlds(geo: &Geo, inputs: usize) -> Vec<Vec<(u8, bool)>> {
        // Cells by height so support below is known.
        let mut order: Vec<usize> = (0..geo.n).collect();
        order.sort_by_key(|&i| (geo.pos[i][2], i));
        let doms: Vec<Vec<u8>> = (0..geo.n)
            .map(|i| {
                let mut d = domain(geo, i);
                d.extend(lever_kinds(geo, i, inputs));
                d
            })
            .collect();
        let mut out = Vec::new();
        let mut w = vec![(AIR, false); geo.n];
        fn go(geo: &Geo, doms: &[Vec<u8>], order: &[usize], j: usize, used: u8, inputs: usize, w: &mut Vec<(u8, bool)>, out: &mut Vec<Vec<(u8, bool)>>) {
            if j == order.len() {
                if used as usize == (1 << inputs) - 1 && admissible(geo, inputs, w, false) {
                    out.push(w.clone());
                }
                return;
            }
            let i = order[j];
            for &k in &doms[i] {
                let below = geo.step(i, DOWN).map_or(AIR, |b| w[b].0);
                let mut used = used;
                match kd(k) {
                    Kd::Dust | Kd::Rep(_) | Kd::Torch(DOWN) | Kd::Switch(DOWN, _) if below != SOLID => continue,
                    Kd::Switch(_, input) => {
                        if used & (1 << input) != 0 {
                            continue;
                        }
                        used |= 1 << input;
                    }
                    _ => {}
                }
                w[i] = (k, false);
                go(geo, doms, order, j + 1, used, inputs, w, out);
            }
            w[i] = (AIR, false);
        }
        go(geo, &doms, &order, 0, 0, inputs, &mut w, &mut out);
        out
    }

    fn with_output(w: &[(u8, bool)], o: usize) -> Vec<(u8, bool)> {
        let mut v = w.to_vec();
        v[o].1 = true;
        v
    }

    const FUNCS1: [(&str, u8); 2] = [("buffer", 0b10), ("inverter", 0b01)];
    const FUNCS2: [(&str, u8); 4] = [("or", 0b1110), ("nor", 0b0001), ("and", 0b1000), ("nand", 0b0111)];

    /// The DP and the global checker of R agree on the minimum of every tiny
    /// box, on acceptance of sampled whole worlds, and every simulator-verified
    /// layout (V) is in R.
    ///
    /// Worlds are checked in parallel (rayon) with one seeded RNG per world, so
    /// the sample is reproducible and independent of the thread count. Run
    /// sequentially this test alone took 190 s and set the wall time of the whole
    /// `local_placer::exact` filter (`docs/dev_loop.md`); about 164 s of it were
    /// the four unforced DPs of the 2x2x2 two-input box (about 41 s each).
    #[test]
    fn frontier_dp_matches_global_checker() {
        use rayon::prelude::*;
        let boxes: [([usize; 3], usize, &[(&str, u8)]); 4] = [
            ([1, 3, 2], 1, &FUNCS1),
            ([2, 2, 2], 1, &FUNCS1),
            ([1, 4, 2], 2, &FUNCS2),
            ([2, 2, 2], 2, &FUNCS2),
        ];
        for (bi, (dim, inputs, funcs)) in boxes.into_iter().enumerate() {
            let geo = Geo::new(dim);
            let all = worlds(&geo, inputs);
            // The unforced DP on the 2x2x2 two-input box takes about 40 s per
            // function, so the functions of a box run in parallel too.
            funcs.par_iter().enumerate().for_each(|(fi, &(name, table))| {
                let combo = (bi * 8 + fi) as u64;
                let per_world: Vec<(Option<usize>, usize, usize, usize)> = all
                    .par_iter()
                    .enumerate()
                    .map(|(wi, w)| {
                        let mut rng = rand::rngs::StdRng::seed_from_u64(7 ^ (combo << 40) ^ wi as u64);
                        let mut brute: Option<usize> = None;
                        let (mut accepted, mut physical, mut sampled) = (0, 0, 0);
                        let blocks = w.iter().filter(|c| c.0 != AIR).count();
                        for o in 0..geo.n {
                            if !matches!(kd(w[o].0), Kd::Dust | Kd::Torch(_) | Kd::Rep(_)) {
                                continue;
                            }
                            let wo = with_output(w, o);
                            let r = relaxed_accepts(&geo, inputs, table, &wo);
                            if r {
                                accepted += 1;
                                brute = Some(brute.map_or(blocks, |b: usize| b.min(blocks)));
                            }
                            // V ⊆ R on worlds passing the simulator.
                            if blocks <= 6 || rng.gen_bool(0.05) {
                                if physical_ok(&geo, &wo, inputs, table) {
                                    physical += 1;
                                    assert!(r, "{name} {dim:?}: physical layout outside R: {wo:?}");
                                }
                            }
                            // DP on the forced world agrees with the global checker.
                            if r || rng.gen_bool(0.02) {
                                sampled += 1;
                                let dp = solve(&Problem { geo: geo.clone(), inputs, table, fixed: Some(wo.clone()), upper: None, max_states: None, vocab: None, case_list: None });
                                assert_eq!(dp.min.is_some(), r, "{name} {dim:?}: DP and checker disagree on {wo:?}");
                            }
                        }
                        (brute, accepted, physical, sampled)
                    })
                    .collect();
                let brute = per_world.iter().filter_map(|p| p.0).min();
                let accepted: usize = per_world.iter().map(|p| p.1).sum();
                let physical: usize = per_world.iter().map(|p| p.2).sum();
                let sampled: usize = per_world.iter().map(|p| p.3).sum();
                let dp = solve(&Problem { geo: geo.clone(), inputs, table, fixed: None, upper: None, max_states: None, vocab: None, case_list: None });
                eprintln!(
                    "{dim:?} {name}: worlds {} R-accepted {accepted} physical {physical} sampled {sampled} brute min {brute:?} dp min {:?} peak {} {:?}",
                    all.len(), dp.min, dp.peak, dp.elapsed
                );
                assert_eq!(dp.min, brute, "{name} {dim:?}");
                if let Some(w) = &dp.witness {
                    assert!(relaxed_accepts(&geo, inputs, table, w));
                }
            });
        }
    }

    fn table_of(expr: &str) -> (usize, u8) {
        match expr {
            "~a" => (1, 0b01),
            "a" => (1, 0b10),
            "~(a|b)" => (2, 0b0001),
            "a|b" => (2, 0b1110),
            "a&b" => (2, 0b1000),
            "~(a&b)" => (2, 0b0111),
            "a^b" => (2, 0b0110),
            _ => panic!("{expr}"),
        }
    }

    fn render(geo: &Geo, w: &[(u8, bool)]) -> String {
        let mut s = String::new();
        for z in (0..geo.dim[2] as i64).rev() {
            s += &format!("z={z}\n");
            for y in (0..geo.dim[1] as i64).rev() {
                for x in 0..geo.dim[0] as i64 {
                    let i = (0..geo.n).find(|&i| geo.pos[i] == [x, y, z]).unwrap();
                    let (k, o) = w[i];
                    let name = match kd(k) {
                        Kd::Air => ".".to_string(),
                        Kd::Solid => "#".to_string(),
                        Kd::Dust => "*".to_string(),
                        Kd::Torch(a) => format!("T{}", "EWNSUD".as_bytes()[a as usize] as char),
                        Kd::Rep(d) => format!("R{}", "EWNSUD".as_bytes()[d as usize] as char),
                        Kd::Switch(a, i) => format!("L{}{}", "EWNSUD".as_bytes()[a as usize] as char, i),
                    };
                    s += &format!("{:>4}{}", name, if o { "!" } else { " " });
                }
                s += "\n";
            }
        }
        s
    }


    fn parse_dim(s: &str) -> [usize; 3] {
        let v: Vec<usize> = s.split('x').map(|t| t.parse().unwrap()).collect();
        [v[0], v[1], v[2]]
    }

    /// Grade-A instances: DP minimum of R, frontier sizes and time, the
    /// witness's simulator verdict. `T4_INSTANCES="expr@dim;..."`.
    #[test]
    #[ignore]
    fn frontier_dp_measure() {
        let spec = std::env::var("T4_INSTANCES").unwrap_or_else(|_| {
            "~a@1x3x2;~(a|b)@1x4x2;~(a|b)@2x5x3;a|b@2x4x3;a&b@2x4x3;~(a&b)@2x4x3".into()
        });
        let max_states: Option<usize> = std::env::var("T4_MAX_STATES").ok().map(|s| s.parse().unwrap());
        for item in spec.split(';') {
            // `expr@dim` or `expr@dim@upper`.
            let mut parts = item.split('@');
            let (expr, dim) = (parts.next().unwrap(), parts.next().unwrap());
            let upper: Option<usize> = parts.next().map(|s| s.parse().unwrap());
            let dim = parse_dim(dim);
            let (inputs, table) = table_of(expr);
            let geo = Geo::new(dim);
            let vocab = if std::env::var("T4_VOCAB").is_ok() { Some(phi_vocabulary(expr, dim)) } else { None };
            if let Some(v) = &vocab {
                eprintln!("vocabulary {v:?}");
            }
            let case_list: Option<Vec<usize>> = std::env::var("T4_CASES").ok().map(|s| s.split(',').map(|t| t.parse().unwrap()).collect());
            let dp = solve(&Problem { geo: geo.clone(), inputs, table, fixed: None, upper, max_states, vocab, case_list: case_list.clone() });
            let physical = dp.witness.as_ref().map(|w| physical_ok(&geo, w, inputs, table));
            eprintln!("cases {case_list:?}");
            eprintln!(
                "T4 {expr} {}x{}x{} upper {upper:?}: min {:?} aborted {:?} time {:.3}s peak {} total {} tried {} span {} physical {:?}\n  layers {:?}",
                dim[0], dim[1], dim[2], dp.min, dp.aborted_at, dp.elapsed.as_secs_f64(), dp.peak,
                dp.layer_states.iter().sum::<usize>(), dp.values_tried, geo.span, physical, dp.layer_states
            );
            if let Some(w) = &dp.witness {
                eprintln!("{}", render(&geo, w));
            }
        }
    }

    /// Class functions of Φ's encoding for `expr` with free pins.
    fn phi_vocabulary(expr: &str, d: [usize; 3]) -> Vec<u8> {
        let graph = crate::graph::logic::LogicGraph::from_assignments([("out".to_string(), expr.to_string())])
            .unwrap()
            .prepare_place()
            .unwrap();
        let placer = ExactLocalPlacer::new(&graph).unwrap();
        let config = ExactPlacerConfig::new(DimSize(d[0], d[1], d[2]));
        let encoding = super::super::encode::Encoding::build(placer.netlist(), &config).unwrap();
        encoding.classes.iter().map(|c| c.function as u8).collect()
    }

    fn code_of(kind: CellKind, input: u8) -> u8 {
        let d = |x: Direction| -> u8 {
            match x {
                Direction::East => EAST,
                Direction::West => WEST,
                Direction::North => NORTH,
                Direction::South => SOUTH,
                Direction::Top => UP,
                _ => DOWN,
            }
        };
        match kind {
            CellKind::Air => AIR,
            CellKind::Solid => SOLID,
            CellKind::Dust => DUST,
            CellKind::Torch(a) => torch(d(a)),
            CellKind::Repeater(r) => rep(d(r)),
            CellKind::Switch(a) => switch(d(a), input),
        }
    }

    /// Φ mode (vocabulary + default-mode wire rule) against the placer in tiny
    /// boxes: the placer's optimal layout is accepted by the forced DP, and the
    /// DP minimum is at most the placer's optimum.
    #[test]
    fn frontier_dp_phi_mode_bounds_placer() -> eyre::Result<()> {
        let cases: [(&str, [usize; 3]); 9] = [
            ("~a", [1, 3, 2]),
            ("a", [1, 3, 2]),
            ("~a", [2, 2, 2]),
            ("~(a|b)", [1, 4, 2]),
            ("a|b", [1, 4, 2]),
            ("a|b", [2, 2, 2]),
            ("~(a|b)", [2, 2, 2]),
            ("~(a|b)", [1, 5, 2]),
            ("a|b", [2, 3, 2]),
        ];
        for (expr, d) in cases {
            let (inputs, table) = table_of(expr);
            let geo = Geo::new(d);
            let vocab = phi_vocabulary(expr, d);
            let graph = crate::graph::logic::LogicGraph::from_assignments([("out".to_string(), expr.to_string())])?.prepare_place()?;
            let placer = ExactLocalPlacer::new(&graph)?;
            let mut config = ExactPlacerConfig::new(DimSize(d[0], d[1], d[2]));
            config.optimize = true;
            config.time_limit = Some(Duration::from_secs(60));
            let (outcome, stats) = placer.place(&config)?;
            let ExactOutcome::Placed(p) = outcome else { panic!("{expr} {d:?}: no layout") };
            assert!(stats.optimal, "{expr} {d:?}: optimum not proven");
            // The placer's layout in DP order, levers labelled in netlist input order.
            let mut base = vec![(AIR, false); geo.n];
            let mut levers = Vec::new();
            for &(pos, kind) in &p.cells {
                let i = (0..geo.n).find(|&i| geo.pos[i] == [pos.0 as i64, pos.1 as i64, pos.2 as i64]).unwrap();
                if let CellKind::Switch(_) = kind {
                    levers.push((i, kind));
                }
                base[i] = (code_of(kind, 0), false);
            }
            let perms: Vec<Vec<u8>> = if inputs == 1 { vec![vec![0]] } else { vec![vec![0, 1], vec![1, 0]] };
            let mut accepted = false;
            for perm in &perms {
                let mut w = base.clone();
                for (j, &(i, kind)) in levers.iter().enumerate() {
                    w[i] = (code_of(kind, perm[j]), false);
                }
                for o in 0..geo.n {
                    if !matches!(kd(w[o].0), Kd::Dust | Kd::Torch(_) | Kd::Rep(_)) {
                        continue;
                    }
                    let wo = with_output(&w, o);
                    let dp = solve(&Problem { geo: geo.clone(), inputs, table, fixed: Some(wo), upper: None, max_states: None, vocab: Some(vocab.clone()), case_list: None });
                    accepted |= dp.min.is_some();
                }
            }
            // `block_count` leaves out the levers; the model's cost counts them.
            let cost = p.block_count + inputs;
            let dp = solve(&Problem { geo: geo.clone(), inputs, table, fixed: None, upper: Some(cost), max_states: None, vocab: Some(vocab.clone()), case_list: None });
            eprintln!("{expr} {d:?}: placer {cost} (proven) dp-phi min {:?} placer layout accepted {accepted}", dp.min);
            assert!(accepted, "{expr} {d:?}: the placer's layout is outside the DP's Φ relaxation");
            assert!(dp.min.is_some_and(|m| m <= cost));
        }
        Ok(())
    }

    /// Φ optimum with the default free pins, for comparison.
    #[test]
    #[ignore]
    fn frontier_dp_phi_baseline() -> eyre::Result<()> {
        let spec = std::env::var("T4_INSTANCES").unwrap_or_else(|_| {
            "~a@1x3x2;~(a|b)@1x4x2;~(a|b)@2x5x3;a|b@2x4x3;a&b@2x4x3;~(a&b)@2x4x3".into()
        });
        let seconds: u64 = std::env::var("T4_SECONDS").ok().map_or(120, |s| s.parse().unwrap());
        let workers: usize = std::env::var("T4_WORKERS").ok().map_or(1, |s| s.parse().unwrap());
        for item in spec.split(';') {
            let (expr, dim) = item.split_once('@').unwrap();
            let d = parse_dim(dim);
            let graph = crate::graph::logic::LogicGraph::from_assignments([("out".to_string(), expr.to_string())])?.prepare_place()?;
            let placer = ExactLocalPlacer::new(&graph)?;
            let mut config = ExactPlacerConfig::new(DimSize(d[0], d[1], d[2]));
            config.optimize = true;
            config.workers = workers;
            config.time_limit = Some(Duration::from_secs(seconds));
            let start = Instant::now();
            let (outcome, stats) = placer.place(&config)?;
            let blocks = match &outcome {
                // Levers included, as the model's cost counts them.
                ExactOutcome::Placed(p) => Some(p.block_count + placer.netlist().input_names().len()),
                _ => None,
            };
            eprintln!(
                "PHI {expr} {dim}: blocks {blocks:?} optimal {} time {:.2}s workers {workers}",
                stats.optimal,
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }
}
