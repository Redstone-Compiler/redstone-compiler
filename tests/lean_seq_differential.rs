//! Sequential G1 differential test: the Exact set-reset latch fixture
//! (`test/rs-latch-exact-2x3x3.nbt`) against its Lean model
//! (`formal/RedstoneFormal/SeqExamples.lean`, namespace `SR`).
//!
//! * The NBT's blocks are exactly the Lean world `SR.blocks`.
//! * From every settled case `(a, q)` of the latch, each lever is flipped alone
//!   with the Rust simulator. The settled gate outputs must be Lean's
//!   `SR.state b q'` with `q' = SR.spec.next b q = ¬r ∧ (s ∨ q)`, which
//!   `SR.follows_spec` proves for every Lean run.
//! * The recorded cycle-by-cycle runs are written to
//!   `target/lean-tick-seq/rs-latch.jsonl` in the format of
//!   `tests/lean_tick_differential.rs`, so `lake exe tick-check
//!   ../target/lean-tick-seq` replays them tick by tick in Lean.
//!
//! Plan and results: `docs/lean_g1_sequential.md`.

use std::fs;
use std::io::Write as _;
use std::path::PathBuf;

use redstone_compiler::nbt::NBTRoot;
use redstone_compiler::world::block::{BlockKind, Direction};
use redstone_compiler::world::position::Position;
use redstone_compiler::world::simulator::Simulator;
use redstone_compiler::world::World3D;
use serde_json::{json, Value};

const MAX_CYCLES: usize = 256;
const MAX_EVENTS: usize = 50_000;

// Lean `SR` positions.
const S: (usize, usize, usize) = (0, 0, 2);
const R: (usize, usize, usize) = (1, 2, 2);
const V: (usize, usize, usize) = (1, 0, 1);
const T: (usize, usize, usize) = (0, 1, 1);
const W: (usize, usize, usize) = (1, 1, 1);
const U: (usize, usize, usize) = (0, 2, 1);

/// Gate order of the frames (bit `i` is gate `i`).
const GATES: [(usize, usize, usize); 6] = [S, R, V, T, W, U];

fn pos(p: (usize, usize, usize)) -> Position {
    Position(p.0, p.1, p.2)
}

fn key(p: (usize, usize, usize)) -> String {
    format!("{},{},{}", p.0, p.1, p.2)
}

fn dir(d: Direction) -> &'static str {
    match d {
        Direction::East => "east",
        Direction::West => "west",
        Direction::North => "north",
        Direction::South => "south",
        Direction::Bottom => "floor",
        other => panic!("unexpected direction {other:?}"),
    }
}

/// Blocks as Lean's tick-check reads them, and as `(pos, Lean constructor)` text.
fn blocks(world: &World3D) -> (Vec<Value>, Vec<String>) {
    let mut json_blocks = Vec::new();
    let mut lean = Vec::new();
    for (p, block) in world.iter_block() {
        let at = json!([p.0, p.1, p.2]);
        let (entry, text) = match block.kind {
            BlockKind::Air => continue,
            BlockKind::Cobble { .. } => (json!({"pos": at, "kind": "solid"}), "solid".to_owned()),
            BlockKind::Torch { .. } => {
                let a = dir(block.direction);
                (
                    json!({"pos": at, "kind": "torch", "attach": a}),
                    format!("torch {a}"),
                )
            }
            BlockKind::Switch { .. } => {
                let a = dir(block.direction);
                (
                    json!({"pos": at, "kind": "switch", "attach": a}),
                    format!("switch {a}"),
                )
            }
            BlockKind::Repeater { delay, .. } => {
                assert_eq!(delay, 1, "the Lean fixture assumes delay-1 repeaters");
                let d = dir(block.direction);
                (
                    json!({"pos": at, "kind": "repeater", "dir": d}),
                    format!("repeater {d}"),
                )
            }
            other => panic!("block outside the Lean fragment: {other:?}"),
        };
        json_blocks.push(entry);
        lean.push(format!("({},{},{}) {text}", p.0, p.1, p.2));
    }
    lean.sort();
    (json_blocks, lean)
}

fn lit(world: &World3D, p: (usize, usize, usize)) -> bool {
    match world[pos(p)].kind {
        BlockKind::Torch { is_on } | BlockKind::Switch { is_on } => is_on,
        BlockKind::Repeater { is_on, .. } => is_on,
        _ => false,
    }
}

fn frame(world: &World3D) -> u64 {
    GATES
        .iter()
        .enumerate()
        .filter(|(_, &g)| lit(world, g))
        .map(|(i, _)| 1 << i)
        .sum()
}

/// Lean `SR.spec.next`.
fn next(s: bool, r: bool, q: bool) -> bool {
    !r && (s || q)
}

/// Lean `SR.state (s, r) q` as a frame.
fn state_frame(s: bool, r: bool, q: bool) -> u64 {
    let nq = !(q || s);
    let bits = [s, r, nq, q, nq, !r && (s || q)];
    bits.iter()
        .enumerate()
        .filter(|(_, &b)| b)
        .map(|(i, _)| 1 << i)
        .sum()
}

fn input_index(s: bool, r: bool) -> usize {
    usize::from(s) | (usize::from(r) << 1)
}

fn drive(sim: &mut Simulator, s: bool, r: bool) {
    sim.drive_inputs_with_limits(vec![(pos(S), s), (pos(R), r)], MAX_CYCLES, MAX_EVENTS)
        .unwrap();
}

#[test]
fn sr_latch_follows_lean_model() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let world = NBTRoot::from_nbt_bytes(&fs::read(root.join("test/rs-latch-exact-2x3x3.nbt")).unwrap())
        .unwrap()
        .to_world();
    let world3d = World3D::from(&world);

    // The NBT is Lean's `SR.blocks`.
    let (json_blocks, lean) = blocks(&world3d);
    let mut expected = vec![
        "(0,1,0) solid",
        "(1,1,0) solid",
        "(0,0,1) solid",
        "(1,0,1) torch west",
        "(0,1,1) repeater north",
        "(1,1,1) repeater south",
        "(0,2,1) torch east",
        "(1,2,1) solid",
        "(0,0,2) switch floor",
        "(1,2,2) switch floor",
    ];
    expected.sort();
    assert_eq!(lean, expected);

    let stored =
        Simulator::from_preserving_torch_states_with_limits_and_trace(&world, MAX_CYCLES, MAX_EVENTS, 1)
            .unwrap();
    assert_eq!(frame(stored.world()), state_frame(false, false, false));

    // Settled cases (s, r, q) and the lever steps that reach them from the stored state.
    let cases: [((bool, bool, bool), &[(bool, bool)]); 5] = [
        ((false, false, false), &[]),
        ((false, false, true), &[(true, false), (false, false)]),
        ((true, false, true), &[(true, false)]),
        ((false, true, false), &[(false, true)]),
        ((true, true, false), &[(true, false), (true, true)]),
    ];
    let mut runs = Vec::new();
    let mut checked = 0;
    for ((s, r, q), path) in cases {
        assert_eq!(next(s, r, q), q, "({s},{r},{q}) is a fixed point");
        let mut sim = stored.clone();
        for &(ps, pr) in path {
            drive(&mut sim, ps, pr);
        }
        let start = frame(sim.world());
        assert_eq!(start, state_frame(s, r, q), "settled case ({s},{r},{q})");
        for (bs, br) in [(!s, r), (s, !r)] {
            let mut run = sim.clone();
            run.clear_trace();
            drive(&mut run, bs, br);
            let q2 = next(bs, br, q);
            let end = frame(run.world());
            assert_eq!(
                end,
                state_frame(bs, br, q2),
                "({s},{r},{q}) -> ({bs},{br}): Rust {end:06b}"
            );
            assert_eq!(lit(run.world(), U), q2);
            assert!(
                GATES.iter().all(|&g| !run.is_torch_burned_out(pos(g))),
                "no burnout"
            );
            checked += 1;
            let frames = run
                .snapshots()
                .iter()
                .map(|snap| frame(&snap.world))
                .collect::<Vec<_>>();
            runs.push(json!({
                "from": input_index(s, r),
                "start": start,
                "to": input_index(bs, br),
                "status": "ok",
                "frames": frames,
                "burned_out": Vec::<String>::new(),
            }));
        }
    }
    assert_eq!(checked, 10);

    let line = json!({
        "id": "rs-latch-exact-2x3x3",
        "dim": [2, 3, 3],
        "blocks": json_blocks,
        "gates": GATES.iter().map(|&g| key(g)).collect::<Vec<_>>(),
        "switches": [key(S), key(R)],
        "repeater_delay": 1,
        "runs": runs,
    });
    let dir = root.join("target").join("lean-tick-seq");
    fs::create_dir_all(&dir).unwrap();
    let mut file = fs::File::create(dir.join("rs-latch.jsonl")).unwrap();
    serde_json::to_writer(&mut file, &line).unwrap();
    file.write_all(b"\n").unwrap();
}
