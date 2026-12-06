//! Closure of the Exact model Φ under the box mirrors x, y and xy, measured
//! by exhaustive enumeration in small boxes (`docs/mirror_yxy.md`).
//!
//! The mirror lex-leader rule (`dsl::mirror_tuples`, `box_symmetry`) keeps
//! one layout per mirror orbit. That keeps the optimum when (1) the physics
//! is mirror invariant — proved for S0 in Lean (`Mirror`, `MirrorY`,
//! `MirrorXY`) — and (2) the layout set `S` of the model without the rule
//! is closed under each mirror, so the cheapest layout's orbit lies in `S`.
//! (2) is not a Lean theorem; this test checks it, and that the rule keeps
//! at least one layout of every orbit, in boxes small enough to list `S`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::graph::logic::LogicGraph;
use crate::transform::place_and_route::local_placer::exact::encode::{CellKind, Encoding};
use crate::transform::place_and_route::local_placer::exact::netlist::NetId;
use crate::transform::place_and_route::local_placer::exact::solver::{
    SatSolver, SolveResult, StopSignal,
};
use crate::transform::place_and_route::local_placer::exact::verify::decode_kinds;
use crate::transform::place_and_route::local_placer::exact::{ExactLocalPlacer, ExactPlacerConfig};
use crate::world::block::Direction;
use crate::world::position::DimSize;

/// Every non-air cell with its kind and, for a lever, its input.
type Layout = BTreeMap<(usize, usize, usize), (CellKind, Option<NetId>)>;

fn placer(expr: &str) -> ExactLocalPlacer {
    let graph = LogicGraph::from_assignments([("out".to_owned(), expr.to_owned())])
        .unwrap()
        .prepare_place()
        .unwrap();
    ExactLocalPlacer::new(&graph).unwrap()
}

/// All layouts of the configured CNF (kinds and lever inputs), by blocking.
fn layouts(placer: &ExactLocalPlacer, config: &ExactPlacerConfig, cap: usize) -> BTreeSet<Layout> {
    let encoding = Encoding::build(placer.netlist(), config).unwrap();
    let mut solver = SatSolver::new(1);
    solver.add_cnf(&encoding.cnf);
    let stop = AtomicBool::new(false);
    let signal = StopSignal {
        stop: &stop,
        deadline: Some(Instant::now() + Duration::from_secs(1200)),
        restart: None,
    };
    let mut found = BTreeSet::new();
    loop {
        match solver.solve(&[], &signal) {
            SolveResult::Sat => {
                let (kinds, mut lits) = decode_kinds(&encoding, &solver);
                let mut layout = Layout::new();
                for (c, kind) in kinds.into_iter().enumerate() {
                    if kind == CellKind::Air {
                        continue;
                    }
                    let switch = encoding.switches.iter().find(|s| s.cell == c && solver.value(s.lit));
                    if let Some(s) = switch {
                        lits.push(s.lit);
                    }
                    let p = encoding.geometry.position(c);
                    layout.insert((p.0, p.1, p.2), (kind, switch.map(|s| s.net)));
                }
                found.insert(layout);
                assert!(found.len() <= cap, "more than {cap} layouts");
                lits.sort_unstable();
                lits.dedup();
                solver.add_clause(&lits.iter().map(|l| -l).collect::<Vec<_>>());
            }
            SolveResult::Unsat => return found,
            other => panic!("enumeration did not finish: {other:?}"),
        }
    }
}

/// The three box mirrors of `mirror_tuples`: (name, flip x, flip y).
const MIRRORS: [(&str, bool, bool); 3] = [("x", true, false), ("y", false, true), ("xy", true, true)];

fn flip(d: Direction, flip_x: bool, flip_y: bool) -> Direction {
    match d {
        Direction::East if flip_x => Direction::West,
        Direction::West if flip_x => Direction::East,
        Direction::South if flip_y => Direction::North,
        Direction::North if flip_y => Direction::South,
        d => d,
    }
}

/// The layout seen in a box mirror: cells moved, every direction turned.
fn mirrored(dim: DimSize, layout: &Layout, flip_x: bool, flip_y: bool) -> Layout {
    let DimSize(dx, dy, _) = dim;
    layout
        .iter()
        .map(|(&(x, y, z), &(kind, net))| {
            let p = (if flip_x { dx - 1 - x } else { x }, if flip_y { dy - 1 - y } else { y }, z);
            let kind = match kind {
                CellKind::Torch(a) => CellKind::Torch(flip(a, flip_x, flip_y)),
                CellKind::Repeater(a) => CellKind::Repeater(flip(a, flip_x, flip_y)),
                CellKind::Switch(a) => CellKind::Switch(flip(a, flip_x, flip_y)),
                k => k,
            };
            (p, (kind, net))
        })
        .collect()
}

/// `S` (model without the mirror rule) is closed under every applicable box
/// mirror, and the default mirror rule keeps a subset of `S` that meets every
/// orbit, so the fewest blocks is unchanged. Default Φ, free pins.
#[test]
fn box_mirrors_keep_phi_closed_exhaustively() {
    let mut images = [0usize; 3];
    for (name, expr, dim) in [
        ("inverter", "~a", DimSize(1, 3, 2)),
        ("inverter", "~a", DimSize(2, 2, 2)),
        ("inverter", "~a", DimSize(2, 3, 2)),
        ("inverter", "~a", DimSize(1, 4, 3)),
        ("buffer", "a", DimSize(2, 3, 2)),
        ("nor", "~(a|b)", DimSize(1, 4, 2)),
        ("or", "a|b", DimSize(1, 4, 2)),
        ("nor", "~(a|b)", DimSize(2, 3, 2)),
        ("or", "a|b", DimSize(2, 3, 2)),
        ("or", "a|b", DimSize(1, 5, 2)),
        ("and", "a&b", DimSize(1, 6, 2)),
        ("nand", "~(a&b)", DimSize(1, 6, 2)),
    ] {
        let placer = placer(expr);
        let started = Instant::now();
        let mut base = ExactPlacerConfig::new(dim);
        base.box_symmetry = None;
        let all = layouts(&placer, &base, 3_000_000);
        let mut outside = BTreeMap::new();
        let mut counts = BTreeMap::new();
        for (i, &(label, fx, fy)) in MIRRORS.iter().enumerate() {
            if (fx && dim.0 < 2) || (fy && dim.1 < 2) {
                continue;
            }
            let mut out = 0usize;
            for x in &all {
                let y = mirrored(dim, x, fx, fy);
                if !all.contains(&y) {
                    if out < 3 {
                        println!("  {label} mirror leaves S: {x:?}\n    -> {y:?}");
                    }
                    out += 1;
                }
            }
            images[i] += all.len();
            counts.insert(label, all.len());
            outside.insert(label, out);
        }
        // The rule as configured by default.
        let kept = layouts(&placer, &ExactPlacerConfig::new(dim), 3_000_000);
        let orbit_missed = all
            .iter()
            .filter(|x| {
                !MIRRORS
                    .iter()
                    .filter(|&&(_, fx, fy)| !((fx && dim.0 < 2) || (fy && dim.1 < 2)))
                    .map(|&(_, fx, fy)| mirrored(dim, x, fx, fy))
                    .chain(std::iter::once((*x).clone()))
                    .any(|y| kept.contains(&y))
            })
            .count();
        let min = all.iter().map(Layout::len).min();
        let kept_min = kept.iter().map(Layout::len).min();
        println!(
            "{name} {dim:?}: |S|={} min={min:?} images {counts:?} outside S {outside:?}; rule keeps {} (min {kept_min:?}), orbits without a kept layout {orbit_missed} [{:.1}s]",
            all.len(),
            kept.len(),
            started.elapsed().as_secs_f64()
        );
        assert!(outside.values().all(|&n| n == 0), "{name} {dim:?}: a mirror image left S");
        assert!(kept.is_subset(&all), "{name} {dim:?}: the rule kept a layout outside S");
        assert_eq!(orbit_missed, 0, "{name} {dim:?}: an orbit lost every layout");
        assert_eq!(kept_min, min, "{name} {dim:?}: the rule changed the optimum");
    }
    assert!(images.iter().all(|&n| n > 0), "every mirror must be exercised: {images:?}");
}

/// `docs/exact_dominance.md` 4.3: a 1×4×3 NOR layout whose y-mirror image the
/// verifier's transition check used to reject. Prints the output torch after
/// every transition `j -> k` (idle in between) for the layout and its mirror,
/// with both lever orders. Before the stale-repeater fix (99b75e9) the result
/// depended on the order the two lever edges were driven; see
/// `docs/mirror_yxy.md`.
#[test]
#[ignore = "diagnostic for docs/mirror_yxy.md"]
fn mirror_asymmetry_nor_1x4x3() {
    use crate::transform::place_and_route::local_placer::exact::verify::build_world;
    use crate::world::position::Position;
    use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
    use crate::world::World;
    use CellKind::*;
    let dim = DimSize(1, 4, 3);
    // Index = y + 4 z (dx = 1).
    let original = [
        Air, Solid, Solid, Solid, //
        Solid, Repeater(Direction::North), Dust, Dust, //
        Torch(Direction::Bottom), Switch(Direction::North), Solid, Switch(Direction::South),
    ];
    let mirror: Vec<CellKind> = (0..12)
        .map(|i| {
            let (y, z) = (i % 4, i / 4);
            match original[(3 - y) + 4 * z] {
                Torch(a) => Torch(flip(a, false, true)),
                Repeater(a) => Repeater(flip(a, false, true)),
                Switch(a) => Switch(flip(a, false, true)),
                k => k,
            }
        })
        .collect();
    let run = |label: &str, kinds: &[CellKind], levers: [Position; 2], out: Position| {
        let world = World::from(&build_world(dim, kinds));
        let base = Simulator::from_settled_with_limits_and_trace(&world, 256, 50_000, 0).unwrap();
        let drive = |sim: &mut Simulator, case: usize| {
            let inputs = levers.iter().enumerate().map(|(b, &p)| (p, case & (1 << b) != 0)).collect();
            sim.drive_inputs_with_limits(inputs, 256, 50_000).unwrap();
        };
        let lit = |sim: &Simulator| sim.world()[out].kind.is_powered();
        println!("{label}: out after j -> k (rows j, columns k = 0..3)");
        for from in 0..4 {
            let mut start = base.clone();
            drive(&mut start, from);
            start.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES).unwrap();
            let row: Vec<u8> = (0..4)
                .map(|to| {
                    let mut sim = start.clone();
                    drive(&mut sim, to);
                    u8::from(lit(&sim))
                })
                .collect();
            println!("  j={from} (settle {}): {row:?}", u8::from(lit(&start)));
        }
    };
    let p = |y, z| Position(0, y, z);
    // Levers are driven in list order. The census lists them by cell index,
    // so the mirror drives its levers in the other order; both orders shown.
    run("original, levers (y1, y3)", &original, [p(1, 2), p(3, 2)], p(0, 2));
    run("original, levers (y3, y1)", &original, [p(3, 2), p(1, 2)], p(0, 2));
    run("y-mirror, levers (y2, y0)", &mirror, [p(2, 2), p(0, 2)], p(3, 2));
    run("y-mirror, levers (y0, y2)", &mirror, [p(0, 2), p(2, 2)], p(3, 2));
}
