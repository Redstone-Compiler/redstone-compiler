//! Cold upper-bound search for joint three-input functions. Starts only
//! with switches and their supports. Mutations operate directly in the
//! exact-core domain. Every hit goes back through the full Spec validator.
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::anytime::{self, Layout, Prob};
const N: usize = 128;
const OUT: usize = N; // An extra permanently empty cell for out-of-box reads.
const DOWN: usize = exact_core::DOWN as usize;
const UP: usize = exact_core::UP as usize;
type Kinds = [u8; N + 1];
type Masks = [u8; N + 1];
const INPUTS: [u8; 3] = [0xaa, 0xcc, 0xf0];

struct Space {
    len: usize,
    nb: [[usize; 6]; N + 1],
}

fn mount(k: u8) -> usize {
    match k {
        3 | 12 | 2 | 8..=11 => DOWN,
        4..=7 => (k - 4) as usize,
        13..=16 => (k - 13) as usize,
        _ => unreachable!(),
    }
}

fn pop(b: &mut u128) -> usize {
    let i = b.trailing_zeros();
    *b &= *b - 1;
    i as usize
}
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn next(&mut self, n: usize) -> usize {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x as u128 * n as u128) >> 64) as usize
    }
}

impl Space {
    fn new((sx, sy, sz): (usize, usize, usize)) -> Self {
        let len = sx * sy * sz;
        let mut nb = [[OUT; 6]; N + 1];
        for (i, row) in nb.iter_mut().take(len).enumerate() {
            for (d, cell) in row.iter_mut().enumerate() {
                *cell = exact_core::neighbor(sx, sy, sz, i, d as u32).unwrap_or(OUT);
            }
        }
        Self { len, nb }
    }

    // Topological evaluation of all eight assignments at once. Each bit
    // of a u128 is a cell. Each bit of a u8 is a truth-table row.
    // This deliberately models a dust component as a lossless OR. It can
    // miss attenuation and stage cycles. Never use this as a proof rule.
    fn evaluate(&self, k: &Kinds) -> Option<Masks> {
        let mut strong = [0u128; N + 1];
        let mut weak = [0u128; N + 1];
        let mut deps = [0u128; N + 1];
        let mut src = [0u8; N + 1];
        let mut dust = 0u128;
        let mut gates = 0u128;
        let mut levers = 0;
        let nb = &self.nb;
        for i in 0..self.len {
            let b = 1u128 << i;
            let t = k[i];
            if t <= 1 {
                continue;
            }
            if k[nb[i][mount(t)]] != 1 {
                return None;
            }
            match t {
                2 => dust |= b,
                3..=7 => {
                    gates |= b;
                    strong[nb[i][UP]] |= b;
                }
                8..=11 => {
                    gates |= b;
                    strong[nb[i][(t as usize - 8) ^ 1]] |= b;
                }
                _ => {
                    strong[nb[i][mount(t)]] |= b;
                    src[i] = *INPUTS.get(levers)?;
                    levers += 1;
                }
            }
        }
        if levers != INPUTS.len() {
            return None;
        }
        // Collect dust edges, direct drivers, and weak power to solids.
        let mut pending = dust;
        let mut adj = [0u128; N + 1];
        while pending != 0 {
            let i = pop(&mut pending);
            let mut conn = 0u8;
            let exposed = k[nb[i][UP]] != 1;
            for (d, &j) in nb[i].iter().enumerate() {
                let t = k[j];
                match t {
                    1 => deps[i] |= strong[j],
                    3..=7 if mount(t) != (d ^ 1) => deps[i] |= 1 << j,
                    8..=11 if t - 8 == d as u8 => deps[i] |= 1 << j,
                    12..=16 => deps[i] |= 1 << j,
                    _ => (),
                }
                if d >= 4 {
                    continue;
                }
                let up = nb[j][UP];
                let down = nb[j][DOWN];
                if (2..=7).contains(&t)
                    || t >= 12
                    || t >= 8 && (t - 8) / 2 == d as u8 / 2
                    || exposed && k[up] == 2
                    || t != 1 && k[down] == 2
                {
                    conn |= 1 << d;
                }
                if t == 2 {
                    adj[i] |= 1 << j;
                }
                if t == 1 && exposed && k[up] == 2 {
                    adj[i] |= 1 << up;
                }
                if t != 1 && k[down] == 2 {
                    adj[i] |= 1 << down;
                }
            }
            weak[nb[i][DOWN]] |= 1 << i;
            for d in 0..4 {
                if conn & (1 << d) != 0 || conn & (if d < 2 { 12 } else { 3 }) == 0 {
                    weak[nb[i][d]] |= 1 << i;
                }
            }
        }
        // Flood each connected component once and share its drivers.
        pending = dust;
        while pending != 0 {
            let mut todo = 1u128 << pending.trailing_zeros();
            let mut comp = 0;
            let mut drivers = 0;
            while todo != 0 {
                let i = pop(&mut todo);
                comp |= 1 << i;
                drivers |= deps[i];
                todo |= adj[i] & !comp;
            }
            pending &= !comp;
            while comp != 0 {
                deps[pop(&mut comp)] = drivers;
            }
        }
        // Torches read the attached solid. Repeaters read their rear.
        pending = gates;
        while pending != 0 {
            let i = pop(&mut pending);
            let t = k[i];
            let d = if t < 8 { mount(t) } else { (t - 8) as usize };
            let j = nb[i][d];
            deps[i] = match k[j] {
                1 => strong[j] | weak[j],
                0 => 0,
                8..=11 if k[j] != t => 0,
                _ => 1 << j,
            };
        }
        // Evaluate sources first, discarding unresolved feedback.
        pending = gates | dust;
        while pending != 0 {
            let mut r = pending;
            let before = pending;
            while r != 0 {
                let i = pop(&mut r);
                let mut deps = deps[i];
                if deps & pending != 0 {
                    continue;
                }
                let mut f = 0;
                while deps != 0 {
                    f |= src[pop(&mut deps)];
                }
                src[i] = if (3..8).contains(&k[i]) { !f } else { f };
                pending ^= 1 << i;
            }
            if pending == before {
                return None;
            }
        }
        Some(src)
    }

    // Grow near active cells, reuse existing supports or move a switch.
    // The switch count is invariant. Unsupported proposals fail evaluate.
    fn mutate(&self, k: &mut Kinds, r: &mut Rng) {
        let mut i = r.next(self.len);
        if r.next(3) != 0 {
            for _ in 0..6 {
                if k[i] > 1 {
                    break;
                }
                i = r.next(self.len);
            }
            for _ in 0..r.next(4) {
                let j = self.nb[i][r.next(6)];
                if j != OUT {
                    i = j;
                }
            }
        }
        let t = k[i];
        if t == 1 && r.next(3) != 0 {
            let d = r.next(5);
            let j = self.nb[i][if d == 4 { UP } else { d }];
            if j < N && k[j] < 12 {
                k[j] = if d == 4 { 3 } else { 4 + (d ^ 1) as u8 };
            }
            return;
        }
        if t >= 12 || r.next(15) == 0 {
            if t < 12 {
                let a = r.next(3);
                i = (0..self.len).filter(|&i| k[i] >= 12).nth(a).unwrap();
            }
            let j = if r.next(4) == 0 {
                r.next(self.len)
            } else {
                self.nb[i][r.next(6)]
            };
            if j < N && k[j] < 12 {
                let a = 12 + r.next(5) as u8;
                let q = self.nb[j][mount(a)];
                if q != OUT && k[q] <= 1 {
                    k[i] = 0;
                    k[j] = a;
                    k[q] = 1;
                }
            }
            return;
        }
        if t != 0 && r.next(3) == 0 {
            k[i] = 0;
            return;
        }
        let a = match r.next(12) {
            0 => 1,
            1..=5 => 2,
            6..=10 => 3 + r.next(5) as u8,
            _ => 8 + r.next(4) as u8,
        };
        if a > 1 {
            let j = self.nb[i][mount(a)];
            if j == OUT || k[j] > 1 {
                return;
            }
            k[j] = 1;
        }
        k[i] = a;
    }

    // Bound retries even for thin boxes with no usable attachment sites.
    fn start(&self, r: &mut Rng) -> Option<Kinds> {
        let mut k = [0; N + 1];
        let center = r.next(self.len);
        for _ in 0..3 {
            let mut placed = false;
            for _ in 0..128 {
                let mut i = center;
                for _ in 0..6 {
                    let j = self.nb[i][r.next(6)];
                    if j != OUT {
                        i = j
                    }
                }
                let a = 12 + r.next(5) as u8;
                let j = self.nb[i][mount(a)];
                if k[i] == 0 && j != OUT && k[j] <= 1 {
                    k[i] = a;
                    k[j] = 1;
                    placed = true;
                    break;
                }
            }
            if !placed {
                return None;
            }
        }
        Some(k)
    }
}

// Hamming error dominates. Prefer building blocks whose OR can cover
// the remaining rows, including in the opposite polarity before a torch.
// Reward diversity so that deleting all intermediate logic is unattractive.
fn score(k: &Kinds, src: &Masks, n: usize, targets: &[u8], guide: &[u8]) -> (usize, usize, usize) {
    let mut signals = [0u8; N + 1];
    let mut size = 0;
    let mut seen = [false; 256];
    let mut count = 0;
    let mut nontrivial = 0;
    for i in 0..n {
        if k[i] == 0 {
            continue;
        }
        count += 1;
        let f = src[i];
        if (2..12).contains(&k[i])
            && !seen[f as usize]
            && ((f != 0 && f != 255) || targets.contains(&f))
        {
            seen[f as usize] = true;
            signals[size] = f;
            size += 1;
            if !INPUTS.contains(&f) && !INPUTS.contains(&!f) {
                nontrivial += 1;
            }
        }
    }
    let mut cost = 0;
    let mut errors = 0;
    let mut residual = 0;
    for &t in targets {
        let mut e = 8;
        let mut good = 0;
        let mut opp = 0;
        let mut inverted = 8;
        for &f in &signals[..size] {
            e = e.min((t ^ f).count_ones() as usize);
            inverted = inverted.min((t ^ !f).count_ones() as usize);
            if f & !t == 0 {
                good |= f
            }
            if f & t == 0 {
                opp |= f
            }
        }
        errors += e;
        residual += (t ^ good).count_ones() + (!t ^ opp).count_ones();
        cost += e * 300 + inverted * 40;
    }
    for &g in guide {
        if seen[g as usize] {
            cost = cost.saturating_sub(65);
        }
    }
    (
        cost + 1000 + (residual as usize) * 32 - nontrivial.min(24) * 14 - size * 3,
        errors,
        count,
    )
}

// A second walk deletes sites and their dependents. Allow neutral moves
// and occasional insertions to escape a local minimum. Keep the smallest
// candidate separately, since an insertion can increase the size again.
fn trim(
    s: &Space,
    r: &mut Rng,
    mut k: Kinds,
    targets: &[u8],
    start: Instant,
    limit: Duration,
) -> Kinds {
    let works = |l: &Kinds| {
        s.evaluate(l).is_some_and(|src| {
            targets.iter().all(|x| {
                src[..s.len]
                    .iter()
                    .enumerate()
                    .any(|(i, f)| x == f && (2..=11).contains(&l[i]))
            })
        })
    };
    let mut count = k.iter().filter(|&&v| v > 0).count();
    let mut best = k;
    let mut small = count;
    for j in 0..350000 {
        if j % 4096 == 0 && start.elapsed() >= limit {
            break;
        }
        if j % 10000 == 0 {
            k = best;
            count = small;
        }
        let mut l = k;
        let i = r.next(s.len);
        if l[i] > 0 && l[i] < 12 && r.next(3) != 0 {
            l[i] = 0;
        } else {
            s.mutate(&mut l, r);
        }
        if r.next(4) == 0 {
            s.mutate(&mut l, r);
        }
        if l == k {
            continue;
        }
        for a in 0..s.len {
            if (2..12).contains(&l[a]) && l[s.nb[a][mount(l[a])]] != 1 {
                l[a] = 0;
            }
        }
        let n = l.iter().filter(|&&v| v > 0).count();
        if n <= count + usize::from(r.next(80) == 0) && works(&l) {
            k = l;
            count = n;
            if n < small {
                small = n;
                best = l;
            }
        }
    }
    best
}

// Cofactors with the last input low, plus uncovered rows when that
// cofactor is an implicant. These are soft hints, never required signals.
fn hints(targets: &[u8]) -> Vec<u8> {
    let mut masks = Vec::new();
    for &t in targets {
        let low = (t & 0x0f) | (t << 4);
        for f in [low, if low & !t == 0 { t ^ low } else { 0 }] {
            if f != 0 && f != 255 && !masks.contains(&f) {
                masks.extend([f, !f]);
            }
        }
    }
    masks
}

struct Walk<'a> {
    p: &'a Prob,
    space: Space,
    targets: Vec<u8>,
    guide: Vec<u8>,
    start: Instant,
    limit: Duration,
}

#[derive(Default)]
struct Trial {
    evaluated: u64,
    hit: bool,
    best: Option<Layout>,
}

impl Walk<'_> {
    fn trial(&self, restart: usize) -> Trial {
        let mut trial = Trial::default();
        // Independent deterministic xorshift streams, ordered by restart.
        let mut rng = Rng(((restart + 1) as u64).wrapping_mul(0x9e3779b97f4a7c15));
        let Some(mut k) = self.space.start(&mut rng) else {
            return trial;
        };
        let mut cost = usize::MAX / 2;
        let mut tries = 0;
        let mut optimum = usize::MAX;
        let mut saved = k;
        let mut stuck = 0;
        // Alternate between making room for new logic and keeping it compact.
        let penalty = [4, 6, 9][restart % 3];
        for step in 0..500_000 {
            if step % 4096 == 0 && self.start.elapsed() >= self.limit {
                break;
            }
            let mut l = k;
            let reps = if rng.next(3) == 0 { 2 + rng.next(5) } else { 1 };
            for _ in 0..reps {
                self.space.mutate(&mut l, &mut rng);
            }
            if l == k {
                continue;
            }
            let Some(a) = self.space.evaluate(&l) else {
                continue;
            };
            trial.evaluated += 1;
            let (v, err, count) = score(&l, &a, self.space.len, &self.targets, &self.guide);
            let val = v + count * penalty;
            if err == 0 {
                trial.hit = true;
                let small = trim(
                    &self.space,
                    &mut Rng(123),
                    l,
                    &self.targets,
                    self.start,
                    self.limit,
                );
                trial.best = anytime::validate(self.p, &small[..self.space.len])
                    .or_else(|| anytime::validate(self.p, &l[..self.space.len]));
                break;
            }
            if val < optimum {
                optimum = val;
                saved = l;
                stuck = 0;
            }
            stuck += 1;
            if stuck % 2000 == 0 {
                k = saved;
                cost = optimum;
            }
            if stuck > 18000 {
                break;
            }
            // Reheat periodically and allow neutral changes on plateaus.
            if val <= cost + rng.next(if tries % 10000 < 500 { 25 } else { 7 }) {
                cost = val;
                k = l;
            }
            tries += 1;
        }
        trial
    }
}

pub(super) fn eligible(p: &Prob) -> bool {
    p.n == 3 && p.outs.len() > 1 && (6..=N).contains(&p.cells())
}

pub(super) fn run(
    p: &Prob,
    start: Instant,
    limit: Duration,
    serial: bool,
) -> (Option<Layout>, Option<serde_json::Value>) {
    let targets: Vec<_> = p.outs.iter().map(|&f| f as u8).collect();
    let walk = Walk {
        p,
        space: Space::new(p.size),
        guide: hints(&targets),
        targets,
        start,
        limit,
    };
    let mut best: Option<Layout> = None;
    let mut evaluated = 0u64;
    let (mut hits, mut accepted, mut attempts) = (0, 0, 0);
    let mut winner = None;
    const RESTARTS: usize = 256;
    let batch = if serial {
        1
    } else {
        rayon::current_num_threads().min(16)
    };
    while attempts < RESTARTS && start.elapsed() < limit {
        let ids = attempts..(attempts + batch).min(RESTARTS);
        let trials: Vec<_> = if serial {
            ids.map(|i| walk.trial(i)).collect()
        } else {
            ids.into_par_iter().map(|i| walk.trial(i)).collect()
        };
        for trial in trials {
            evaluated += trial.evaluated;
            hits += usize::from(trial.hit);
            if let Some(layout) = trial.best {
                accepted += 1;
                if best.as_ref().is_none_or(|b| layout.blocks < b.blocks) {
                    best = Some(layout);
                    winner = Some(attempts);
                }
            }
            attempts += 1;
        }
    }
    let report = serde_json::json!({
        "attempts": attempts, "evaluated": evaluated, "hits": hits, "accepted": accepted,
        "best_restart": winner, "blocks": best.as_ref().map(|l| l.blocks), "batch": batch,
    });
    (best, Some(report))
}

#[cfg(test)]
mod tests {
    use super::super::s3_sem::World;
    use super::*;

    // Differential check against settled physics. At most 15 dust sites
    // means the lossless-OR approximation is exact even on a single path.
    #[test]
    fn packed_rows_match_short_wires_and_preserve_inputs() {
        let mut rng = Rng(42);
        let mut kinds_seen = 0u32;
        for size in [(3, 4, 4), (4, 8, 4), (5, 5, 5)] {
            let s = Space::new(size);
            let mut compared = 0;
            for _ in 0..24 {
                let mut k = s.start(&mut rng).unwrap();
                assert_eq!(k[OUT], 0);
                assert!(k.iter().all(|&v| v <= 1 || v >= 12));
                for _ in 0..120 {
                    let mut proposal = k;
                    s.mutate(&mut proposal, &mut rng);
                    assert_eq!(proposal[OUT], 0);
                    assert_eq!(proposal.iter().filter(|&&v| v >= 12).count(), 3);
                    if k == proposal {
                        continue;
                    }
                    let Some(masks) = s.evaluate(&proposal) else {
                        continue;
                    };
                    k = proposal;
                    if k.iter().filter(|&&v| v == 2).count() > 15 {
                        continue;
                    }
                    let rows = World {
                        size,
                        kinds: &k[..s.len],
                    }
                    .powered_rows(3)
                    .unwrap();
                    for i in 0..s.len {
                        kinds_seen |= 1 << k[i];
                        if k[i] < 2 {
                            continue;
                        }
                        let mask = rows
                            .iter()
                            .enumerate()
                            .fold(0u8, |a, (row, b)| a | (u8::from(b[i]) << row));
                        assert_eq!(masks[i], mask, "size {size:?} cell {i} kind {}", k[i]);
                    }
                    compared += 1;
                }
            }
            assert!(compared > 100);
        }
        assert_eq!(kinds_seen, (1 << 17) - 1);
    }

    #[test]
    fn impossible_box_terminates() {
        assert!(Space::new((1, 1, 1)).start(&mut Rng(1)).is_none());
    }
}
