//! Counterexample-guided physical SAT. Kind is a one-hot at every voxel.
//! Settled electrical constraints are necessary conditions. The NBT simulator
//! decides the remaining dust attenuation, timing and burnout obligations.
use std::collections::BTreeMap;

use eyre::ensure;
use redstone_compiler::transform::place_and_route::local_placer::exact::{CellKind, ExactLayout};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};

use super::{Cnf, FALSE, TRUE};

const DIRS: [Direction; 6] = [
    Direction::East,
    Direction::West,
    Direction::North,
    Direction::South,
    Direction::Bottom,
    Direction::Top,
];
const AIR: usize = 0;
const SOLID: usize = 1;
const DUST: usize = 2;
const TORCH: usize = 3; // 5 attachments, then 4 repeater input directions
const REP: usize = 8;
const SWITCH: usize = 12; // named external input only
const N: usize = 13;
fn encode(k: CellKind) -> usize {
    match k {
        CellKind::Air => AIR,
        CellKind::Solid => SOLID,
        CellKind::Dust => DUST,
        CellKind::Switch(_) => SWITCH,
        CellKind::Torch(d) => TORCH + DIRS.iter().position(|&v| v == d).unwrap(),
        CellKind::Repeater(d) => REP + DIRS.iter().position(|&v| v == d).unwrap(),
    }
}
fn decode(k: usize) -> CellKind {
    match k {
        AIR => CellKind::Air,
        SOLID => CellKind::Solid,
        DUST => CellKind::Dust,
        TORCH..=7 => CellKind::Torch(DIRS[k - TORCH]),
        REP..=11 => CellKind::Repeater(DIRS[k - REP]),
        _ => unreachable!(),
    }
}
fn iff_if(f: &mut Cnf, g: i32, a: i32, b: i32) {
    f.add([-g, -a, b]);
    f.add([-g, a, -b]);
}
struct Grid {
    pos: Vec<Position>,
    nb: Vec<[usize; 6]>,
    kind: Vec<[i32; N]>,
    inputs: BTreeMap<usize, (usize, Direction)>,
}
impl Grid {
    fn new(f: &mut Cnf, layout: &ExactLayout, unknown: &BTreeMap<Position, CellKind>) -> Self {
        let DimSize(w, h, z) = layout.dim;
        let positions = (0..z)
            .flat_map(|k| (0..h).flat_map(move |j| (0..w).map(move |i| Position(i, j, k))))
            .collect::<Vec<_>>();
        let id = |p: Position| 1 + p.index(&layout.dim).0;
        let inputs = layout
            .inputs
            .iter()
            .map(|(n, p, d)| {
                (
                    id(*p),
                    (super::decoder_verify::index(n, "digit").unwrap(), *d),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let mut nb = vec![[0; 6]];
        let mut kind = vec![[FALSE; N]; positions.len() + 1];
        kind[0][AIR] = TRUE;
        for &p in &positions {
            let i = id(p);
            nb.push(DIRS.map(|d| {
                p.walk(d)
                    .filter(|q| layout.dim.bound_on(*q))
                    .map(&id)
                    .unwrap_or(0)
            }));
            if inputs.contains_key(&i) {
                kind[i][SWITCH] = TRUE;
                continue;
            }
            let preferred = encode(*layout.cells.get(&p).unwrap_or(&CellKind::Air));
            for k in 0..SWITCH {
                // Defer the two choices at missing active sites. The solver's
                // first phase can then decide the surrounding geometry first.
                if unknown.get(&p).is_some_and(|&v| k == AIR || k == encode(v)) {
                    continue;
                }
                let v = f.var();
                kind[i][k] = if k == preferred { v } else { -v };
            }
        }
        for (&p, &k) in unknown {
            let i = id(p);
            let phase_on = p.2 == 1 && {
                let slot = (p.0 - 5) / 4;
                let row = (p.1 - 2) / 4;
                (slot >> (row / 2)) & 1 == usize::from(row % 2 == 0)
            };
            let air = f.var();
            let active = f.var();
            kind[i][AIR] = if phase_on { -air } else { air };
            kind[i][encode(k)] = if phase_on { active } else { -active };
        }
        for (i, ks) in kind.iter().enumerate().skip(1) {
            if inputs.contains_key(&i) {
                continue;
            }
            f.add(ks[..SWITCH].iter().copied());
            for a in 0..SWITCH {
                for b in 0..a {
                    f.add([-ks[a], -ks[b]]);
                }
            }
        }
        let mut pos = vec![Position(0, 0, 0)];
        pos.extend(positions);
        Self {
            pos,
            nb,
            kind,
            inputs,
        }
    }
    fn structure(&self, f: &mut Cnf) {
        for i in 1..self.pos.len() {
            let k = self.kind[i];
            for d in 0..5 {
                f.add([-k[TORCH + d], self.kind[self.nb[i][d]][SOLID]]);
            }
            let support = self.kind[self.nb[i][4]][SOLID];
            f.add([-k[DUST], support]);
            for d in 0..4 {
                f.add([-k[REP + d], support]);
                let ahead = self.nb[i][d ^ 1];
                for side in [d ^ 2, d ^ 3] {
                    f.add([-k[REP + d], -self.kind[ahead][REP + side]]);
                }
            }
            if let Some(&(_, d)) = self.inputs.get(&i) {
                let n = self.nb[i][DIRS.iter().position(|&e| e == d).unwrap()];
                f.add([self.kind[n][SOLID]]);
            }
        }
    }
    fn read(&self, f: &Cnf, guide: &ExactLayout) -> eyre::Result<ExactLayout> {
        let mut l = guide.clone();
        l.cells.clear();
        for i in 1..self.pos.len() {
            let k = if let Some((_, d)) = self.inputs.get(&i) {
                CellKind::Switch(*d)
            } else {
                decode(
                    (0..SWITCH)
                        .find(|&k| f.on(self.kind[i][k]))
                        .ok_or_else(|| eyre::eyre!("missing SAT kind"))?,
                )
            };
            if k != CellKind::Air {
                l.cells.insert(self.pos[i], k);
            }
        }
        Ok(l)
    }
}

// A lazy grounding of the static equations. Each clause is guarded by the
// geometry it actually uses. Expanding a site never removes Kind alternatives.
// Voltage on a chain of ordinary dust is grounded by following the chain up to
// 15 dust blocks to a real source. There is no self-powered dust fixed point.
#[derive(Clone)]
struct Signal {
    lit: [i32; 16],
}
impl Signal {
    fn zero() -> Self {
        Self { lit: [FALSE; 16] }
    }
}

/// A pass through a partially specified physical grid where each unknown is
/// an optional wall torch. All other voxel choices remain in the SAT problem.
/// These equations are conditional on the explicitly reported search region.
fn propagate_region(
    f: &mut Cnf,
    g: &Grid,
    guide: &ExactLayout,
    holes: &BTreeMap<Position, CellKind>,
    sig: &[Signal],
) -> eyre::Result<()> {
    use std::collections::{BTreeSet, VecDeque};

    use redstone_compiler::world::World3D;
    let mut kind = vec![CellKind::Air; g.pos.len()];
    let mut changed = vec![FALSE; g.pos.len()];
    let mut torch = vec![FALSE; g.pos.len()];
    let mut kmap = guide.clone();
    kmap.outputs.clear();
    for (&p, &t) in holes {
        kmap.cells.insert(p, t);
    }
    let world: World3D = kmap.to_rcell("shape").build()?.world;
    for i in 1..g.pos.len() {
        let p = g.pos[i];
        kind[i] = *kmap.cells.get(&p).unwrap_or(&CellKind::Air);
        let k = encode(kind[i]);
        if holes.contains_key(&p) {
            torch[i] = g.kind[i][k];
            changed[i] = f.or((0..SWITCH)
                .filter(|&other| other != AIR && other != k)
                .map(|other| g.kind[i][other]));
        } else {
            changed[i] = -g.kind[i][k];
            if matches!(kind[i], CellKind::Torch(_)) {
                torch[i] = TRUE;
            }
        }
    }
    // Two coordinate steps cover dust shape, stair clearance, switch attachment
    // and strong-source tests at a neighbor. Build factored 5x5x5 guards.
    let mut local = changed;
    for axis in [0, 2, 4] {
        let previous = local.clone();
        for i in 1..g.pos.len() {
            let a = g.nb[i][axis];
            let b = g.nb[i][axis + 1];
            local[i] = f.or([
                previous[i],
                previous[a],
                previous[b],
                previous[g.nb[a][axis]],
                previous[g.nb[b][axis + 1]],
            ]);
        }
    }
    // Absent optional torches must not change the shape of nearby dust.
    // Physically isolated pickups (a block directly above) satisfy this.
    for &p in holes.keys() {
        for q in p.cardinal() {
            ensure!(
                !guide.dim.bound_on(q) || !matches!(kmap.cells.get(&q), Some(CellKind::Dust)),
                "optional torch can change dust shape at {q:?}"
            );
        }
    }
    let mut strong = vec![Vec::new(); g.pos.len()];
    let mut weak = strong.clone();
    let mut source = strong.clone();
    let mut dust = strong.clone();
    let mut repeater = strong.clone();
    for i in 1..kind.len() {
        let p = g.pos[i];
        match kind[i] {
            CellKind::Air => {}
            CellKind::Dust => {
                let shape = world.redstone_shape(p, true);
                let mut solids = p.cardinal_redstone(shape);
                if let Some(q) = p.down() {
                    solids.push(q);
                }
                for q in solids.into_iter().filter(|p| guide.dim.bound_on(*p)) {
                    let n = 1 + q.index(&guide.dim).0;
                    if kind[n] == CellKind::Solid {
                        weak[n].push(i);
                    }
                }
                for d in 0..4 {
                    let n = g.nb[i][d];
                    if kind[n] == CellKind::Dust {
                        dust[i].push(n);
                    }
                    let up = g.nb[n][5];
                    if n != 0 && kind[up] == CellKind::Dust && kind[g.nb[i][5]] != CellKind::Solid {
                        dust[i].push(up);
                        dust[up].push(i);
                    }
                }
            }
            CellKind::Switch(d) => {
                for (dn, &dir) in DIRS.iter().enumerate() {
                    let n = g.nb[i][dn];
                    if dir == d {
                        strong[n].push(i);
                    } else if kind[n] == CellKind::Dust {
                        source[n].push(i);
                    }
                }
            }
            CellKind::Torch(_) => {
                for d in 0..6 {
                    let n = g.nb[i][d];
                    if d == 5 && kind[n] == CellKind::Solid {
                        strong[n].push(i);
                    }
                    if d != 5 && kind[n] == CellKind::Dust {
                        source[n].push(i);
                    }
                }
            }
            CellKind::Repeater(d) => {
                let di = DIRS.iter().position(|&e| e == d).unwrap();
                let n = g.nb[i][di ^ 1];
                if kind[n] == CellKind::Solid {
                    strong[n].push(i);
                }
                if kind[n] == CellKind::Dust {
                    source[n].push(i);
                }
                let back = g.nb[i][di];
                if !matches!(kind[back], CellKind::Air | CellKind::Repeater(_))
                    || kind[back] == CellKind::Repeater(d)
                {
                    repeater[i].push(back);
                }
            }
            CellKind::Solid => {}
        }
    }
    for i in 1..kind.len() {
        if kind[i] == CellKind::Dust {
            for n in g.nb[i] {
                if kind[n] == CellKind::Solid {
                    source[i].extend(strong[n].iter().copied());
                }
            }
        }
    }
    for i in 1..kind.len() {
        let mut guard = local[i];
        let src = match kind[i] {
            CellKind::Dust => {
                let mut seen = BTreeSet::from([i]);
                let mut todo = VecDeque::from([(i, 0)]);
                let mut sources = BTreeSet::new();
                while let Some((n, dist)) = todo.pop_front() {
                    sources.extend(source[n].iter().copied());
                    if dist < 14 {
                        for &q in &dust[n] {
                            if seen.insert(q) {
                                todo.push_back((q, dist + 1));
                            }
                        }
                    }
                }
                guard = f.or(seen.iter().map(|&n| local[n]));
                sources.into_iter().collect::<Vec<_>>()
            }
            CellKind::Solid => strong[i].iter().chain(&weak[i]).copied().collect(),
            CellKind::Repeater(_) => repeater[i].clone(),
            CellKind::Torch(d) => {
                let n = g.nb[i][DIRS.iter().position(|&v| v == d).unwrap()];
                for c in 0..16 {
                    let on = f.and(torch[i], -sig[n].lit[c]);
                    iff_if(f, -guard, sig[i].lit[c], on);
                }
                continue;
            }
            _ => continue,
        };
        for c in 0..16 {
            let on = f.or(src.iter().map(|&q| sig[q].lit[c]));
            iff_if(f, -guard, sig[i].lit[c], on);
        }
    }
    Ok(())
}

pub fn solve(
    guide: &ExactLayout,
    holes: &BTreeMap<Position, CellKind>,
    targets: &[[bool; 7]; 16],
    out: &std::path::Path,
) -> eyre::Result<ExactLayout> {
    use std::time::Instant;
    let mut f = Cnf::new()?;
    let start = Instant::now();
    let g = Grid::new(&mut f, guide, holes);
    let last_geometry_var = f.vars;

    g.structure(&mut f);
    for (_, p) in &guide.outputs {
        let cell = 1 + p.index(&guide.dim).0;
        f.add([g.kind[cell][encode(CellKind::Repeater(Direction::West))]]);
    }
    let mut signals = vec![Signal::zero(); g.pos.len()];
    for (i, s) in signals.iter_mut().enumerate().skip(1) {
        s.lit = std::array::from_fn(|c| {
            g.inputs.get(&i).map_or_else(
                || f.var(),
                |(bit, _)| if c >> bit & 1 != 0 { TRUE } else { FALSE },
            )
        });
    }
    // Compile local transfer equations for both ordinary ways a straight
    // connection can carry a signal. Each equation is conditional on the
    // actual voxel variables. No route or block is fixed by either pass.
    let mut transport = Vec::new();
    for (i, &p) in g.pos.iter().enumerate().skip(1) {
        let outward = guide
            .outputs
            .iter()
            .any(|(_, pin)| p.0 + 1 == pin.0 && p.1 == pin.1 && p.2 == pin.2);
        let middle = p.2 == 3 && p.1 == 31 && p.0 >= 5 && (p.0 - 5) % 4 == 0 && p.0 <= 65;
        if outward || middle {
            transport.push((
                i,
                p,
                if middle {
                    Direction::South
                } else {
                    Direction::West
                },
            ));
        }
    }
    for use_repeater in [true, false] {
        let mut surrounding = guide.clone();
        for (_, p) in &guide.outputs {
            surrounding
                .cells
                .insert(*p, CellKind::Repeater(Direction::West));
            surrounding.cells.insert(p.down().unwrap(), CellKind::Solid);
        }
        for &(_, p, d) in &transport {
            surrounding.cells.insert(
                p,
                if use_repeater {
                    CellKind::Repeater(d)
                } else {
                    CellKind::Dust
                },
            );
            surrounding.cells.insert(p.down().unwrap(), CellKind::Solid);
        }
        propagate_region(&mut f, &g, &surrounding, holes, &signals)?;
    }
    whole_physics(&mut f, &g, guide, targets, &signals);
    // Ordinary CDCL decisions. A conflict can backtrack past any suggestion.
    let preferred_direction = transport
        .iter()
        .map(|&(i, _, d)| (i, d))
        .collect::<BTreeMap<_, _>>();
    let mut hints = vec![];
    let mut lower = vec![];
    for i in 1..g.pos.len() {
        if g.inputs.contains_key(&i) {
            continue;
        }
        let p = g.pos[i];
        if let Some(&kind) = holes.get(&p) {
            let k = encode(kind);
            hints.extend(
                (0..SWITCH)
                    .filter(|&v| v != AIR && v != k)
                    .map(|v| -g.kind[i][v]),
            );
            if p.2 == 1 {
                let slot = (p.0 - 5) / 4;
                let row = (p.1 - 2) / 4;
                let present = (slot >> (row / 2)) & 1 == usize::from(row % 2 == 0);
                lower.push(g.kind[i][if present { k } else { AIR }]);
            }
        } else {
            if let Some(&direction) = preferred_direction.get(&i) {
                let along = DIRS.iter().position(|&d| d == direction).unwrap();
                for k in 0..SWITCH {
                    if k != AIR && k != DUST && k != REP + along && k != REP + (along ^ 1) {
                        hints.push(-g.kind[i][k]);
                    }
                }
            } else if guide
                .outputs
                .iter()
                .any(|(_, pin)| p.1 == pin.1 && p.2 + 1 == pin.2 && p.0 + 1 == pin.0)
            {
                hints.push(g.kind[i][SOLID]);
            } else {
                hints.push(g.kind[i][encode(*guide.cells.get(&p).unwrap_or(&CellKind::Air))]);
            }
        }
    }
    for &(i, _, dir) in &transport {
        let conducting = f.or([g.kind[i][DUST], g.kind[i][encode(CellKind::Repeater(dir))]]);
        hints.push(conducting);
    }
    hints.extend(lower);
    for &(i, p, dir) in &transport {
        // Prefer signal regeneration on long runs and passive short stubs.
        hints.push(
            g.kind[i][if p.2 == 3 {
                encode(CellKind::Repeater(dir))
            } else {
                DUST
            }],
        );
    }
    let encoded = start.elapsed();
    f.pipe.configure(last_geometry_var, &hints);
    let mut solve_seconds = 0.0;
    let mut rejected = vec![];
    loop {
        let sat_start = Instant::now();
        ensure!(f.pipe.solve()?, "physical CNF infeasible");
        solve_seconds += sat_start.elapsed().as_secs_f64();
        let candidate = g.read(&f, guide)?;
        let check = super::placed(&candidate).and_then(|placed| {
            super::decoder_verify::verify_world(
                &redstone_compiler::world::World::from(&placed.world),
                &placed,
            )
        });
        let outside = g
            .pos
            .iter()
            .skip(1)
            .filter(|p| !holes.contains_key(p) && candidate.cells.get(p) != guide.cells.get(p))
            .count();
        if let Err(reason) = check {
            eprintln!(
                "rejected candidate {} ({outside} changes outside pickups): {reason}",
                rejected.len() + 1
            );
            if rejected.is_empty() {
                std::fs::write(
                    out.join("first-rejected.rcell"),
                    candidate.to_rcell("unverified").to_string(),
                )?;
            }
            rejected.push(
                serde_json::json!({"mismatch":reason.to_string(),"changed_outside_taps":outside}),
            );
            // This complete geometry failed the specified simulator protocol.
            // Exclude it, then ground its actual dust-path equations to rule
            // out other assignments with the same local cause.
            f.add(
                (1..g.pos.len())
                    .filter(|i| !g.inputs.contains_key(i))
                    .map(|i| {
                        let k = encode(*candidate.cells.get(&g.pos[i]).unwrap_or(&CellKind::Air));
                        -g.kind[i][k]
                    }),
            );
            propagate_region(&mut f, &g, &candidate, &BTreeMap::new(), &signals)?;
            f.pipe.int(i32::MIN);
            continue;
        }
        let meta = serde_json::json!({"voxels":g.pos.len()-1,"variables":f.vars,"sat_seconds":solve_seconds,"returned_model_guided_decisions":f.pipe.decisions,"clauses":f.clauses,"unknown_torch_sites":holes.len(),"encoding_seconds":encoded.as_secs_f64(),"elapsed_seconds":start.elapsed().as_secs_f64(),"internal_fixed_cells":0,"sat_assumptions":0,"suggested_decisions":hints.len(),"changed_outside_taps":outside,"rejected_candidates":rejected,
            "retained_guide_blocks":guide.cells.iter().filter(|(p,k)|candidate.cells.get(p)==Some(*k)).count(),"selected_lower_pickups":holes.keys().filter(|p|p.2==1 && candidate.cells.contains_key(p)).count(),"selected_upper_pickups":holes.keys().filter(|p|p.2==3 && candidate.cells.contains_key(p)).count(),"guide_blocks":guide.cells.len(),"placed_pickups":holes.keys().filter(|p|candidate.cells.contains_key(p)).count(),"repeaters":candidate.cells.values().filter(|k|matches!(k,CellKind::Repeater(_))).count(),"verified_blocks":candidate.cells.len()});
        std::fs::write(out.join("physical.json"), serde_json::to_vec_pretty(&meta)?)?;
        return Ok(candidate);
    }
}

/// Unconditional physical CNF. A voltage bit belongs to a voxel, independent
/// of the fabric and of the logical identity of gates. Dust strength and
/// transient behavior are checked on the concrete SAT geometry by the simulator.
fn whole_physics(
    f: &mut Cnf,
    g: &Grid,
    guide: &ExactLayout,
    targets: &[[bool; 7]; 16],
    signals: &[Signal],
) {
    let len = g.pos.len();
    let mut torch = vec![FALSE; len];
    let mut read = vec![FALSE; len];
    let mut points = vec![[FALSE; 4]; len];
    let mut stairs = vec![[FALSE; 4]; len];
    for i in 1..len {
        let k = g.kind[i];
        torch[i] = f.or((0..5).map(|d| k[TORCH + d]));
        read[i] = f.or([torch[i], k[SOLID], k[DUST], k[SWITCH]]);
    }
    for i in 1..len {
        let mut conn = [FALSE; 4];
        for (d, v) in conn.iter_mut().enumerate() {
            let n = g.nb[i][d];
            let k = g.kind[n];
            let up = f.and(-g.kind[g.nb[i][5]][SOLID], g.kind[g.nb[n][5]][DUST]);
            let down = f.and(-k[SOLID], g.kind[g.nb[n][4]][DUST]);
            stairs[i][d] = up;
            *v = f.or([
                k[DUST],
                torch[n],
                k[SWITCH],
                k[REP + d],
                k[REP + (d ^ 1)],
                up,
                down,
            ]);
        }
        for d in 0..4 {
            let cross = f.and(-conn[d ^ 2], -conn[d ^ 3]);
            points[i][d] = f.or([conn[d], cross]);
        }
    }
    let endpoints = guide
        .outputs
        .iter()
        .map(|(name, p)| {
            (
                1 + p.index(&guide.dim).0,
                super::decoder_verify::index(name, "seg").unwrap(),
            )
        })
        .collect::<Vec<_>>();
    for case in 0..16 {
        let mut on = vec![FALSE; len];
        let mut lit_torch = on.clone();
        let mut dust = on.clone();
        let mut solid = on.clone();
        let mut behind = on.clone();
        let mut rep = vec![[FALSE; 4]; len];
        let mut weak = rep.clone();
        for i in 1..len {
            let k = g.kind[i];
            on[i] = signals[i].lit[case];
            f.add([-k[AIR], -on[i]]);
            lit_torch[i] = f.and(torch[i], on[i]);
            dust[i] = f.and(k[DUST], on[i]);
            behind[i] = f.and(read[i], on[i]);
            for d in 0..4 {
                rep[i][d] = f.and(k[REP + d], on[i]);
                weak[i][d] = f.and(dust[i], points[i][d]);
            }
        }
        for i in 1..len {
            let mut sources = vec![lit_torch[g.nb[i][4]]];
            for d in 0..4 {
                sources.push(rep[g.nb[i][d]][d]);
            }
            for d in 0..6 {
                let n = g.nb[i][d];
                if g.inputs.get(&n).is_some_and(|(_, dir)| *dir == DIRS[d ^ 1]) {
                    sources.push(on[n]);
                }
            }
            let strong = f.or(sources);
            solid[i] = f.and(g.kind[i][SOLID], strong);
            let mut drives = vec![solid[i], dust[g.nb[i][5]]];
            for d in 0..4 {
                drives.push(weak[g.nb[i][d]][d ^ 1]);
            }
            // The simulator also weakly powers non-attached switch neighbors.
            // An adjacent switch relaxes this equation. NBT simulation resolves it.
            let adjacent_switch = g.nb[i].iter().any(|n| g.inputs.contains_key(n));
            let pow = f.or(drives);
            if adjacent_switch {
                f.add([-g.kind[i][SOLID], -pow, on[i]]);
            } else {
                iff_if(f, g.kind[i][SOLID], on[i], pow);
            }
        }
        let mut sources = vec![FALSE; len];
        for i in 1..len {
            let k = g.kind[i];
            let nb = g.nb[i];
            for d in 0..5 {
                iff_if(f, k[TORCH + d], on[i], -on[nb[d]]);
            }
            let mut full = Vec::with_capacity(16);
            for d in 0..6 {
                let n = nb[d];
                full.push(solid[n]);
                if d != 4 {
                    full.push(lit_torch[n]);
                }
                if let Some((_, dir)) = g.inputs.get(&n) {
                    if *dir != DIRS[d ^ 1] {
                        full.push(on[n]);
                    }
                }
            }
            for d in 0..4 {
                let n = nb[d];
                let r = f.or([behind[n], rep[n][d]]);
                iff_if(f, k[REP + d], on[i], r);
                full.push(rep[n][d]);
            }
            let source = f.or(full);
            sources[i] = source;
            f.add([-k[DUST], -source, on[i]]);
            let mut feeds = vec![source];
            for d in 0..4 {
                let n = nb[d];
                feeds.push(dust[n]);
                let up = g.nb[n][5];
                feeds.push(f.and(stairs[i][d], dust[up]));
                let below = g.nb[n][4];
                feeds.push(f.and(-g.kind[n][SOLID], dust[below]));
            }
            let any = f.or(feeds);
            f.add([-k[DUST], -on[i], any]);
        }
        // Eliminate self-supporting dust and model attenuation near the new
        // output ports. A level-k cell needs a source or level k+1 next door.
        let in_strip = |p: Position| {
            (p.0 + 18 >= guide.dim.0 && p.1 >= 32 && p.2 >= 2)
                || (p.1.abs_diff(31) <= 7 && p.2 == 3)
        };
        let in_halo = |p: Position| {
            (p.0 + 19 >= guide.dim.0 && p.1 >= 31 && p.2 >= 1)
                || (p.1.abs_diff(31) <= 8 && p.2.abs_diff(3) <= 1)
        };
        let mut levels = vec![[FALSE; 15]; len];
        for i in 1..len {
            if !in_halo(g.pos[i]) {
                continue;
            }
            levels[i][0] = dust[i];
            for j in 1..15 {
                levels[i][j] = f.var();
                f.add([-levels[i][j], levels[i][j - 1]]);
            }
        }
        for i in 1..len {
            if !in_strip(g.pos[i]) {
                continue;
            }
            for j in 0..15 {
                let mut drivers = vec![sources[i]];
                if j < 14 {
                    for d in 0..4 {
                        let n = g.nb[i][d];
                        drivers.push(levels[n][j + 1]);
                        drivers.push(f.and(-g.kind[g.nb[i][5]][SOLID], levels[g.nb[n][5]][j + 1]));
                        drivers.push(f.and(-g.kind[n][SOLID], levels[g.nb[n][4]][j + 1]));
                    }
                }
                let sufficient = f.or(drivers);
                iff_if(f, g.kind[i][DUST], levels[i][j], sufficient);
            }
        }
        for &(i, b) in &endpoints {
            f.add([if targets[case][b] { on[i] } else { -on[i] }]);
        }
        if case == 15 {
            eprintln!(
                "Grounded 16 inputs together: {} variables, {} clauses",
                f.vars, f.clauses
            );
        }
    }
}
