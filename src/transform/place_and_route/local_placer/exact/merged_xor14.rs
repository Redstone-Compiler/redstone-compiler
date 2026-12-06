//! Track G-merged (`docs/geometric_network_bound.md` 10절): a 14-block XOR2 layout that uses
//! merged dust (each of its three dust cells is the OR of two sources). It meets the
//! Lean-backed merged-mode lower bound 14 (`MergedNet.phi_interference_bound_merged` +
//! `geo_bound`), so no sound geometric argument can raise that bound for physical layouts.
//! The check is the simulator only (every case, every transition, torch burnout); no SAT.
use super::encode::CellKind;
use super::netlist::NorNetlist;
use super::verify::{build_world, verify, Decoded};
use super::ExactTuning;
use crate::graph::logic::LogicGraph;
use crate::world::block::Direction;
use crate::world::position::{DimSize, Position};

/// The layout: `(x, y, z, kind, class)` with `a = 0xa`, `b = 0xc` (bit `k` = case `k`,
/// case bit 0 is `a`).
pub(super) fn layout() -> Vec<(usize, usize, usize, CellKind, u64)> {
    use CellKind::*;
    use Direction::*;
    vec![
        (0, 0, 0, Solid, 0x6),            // S(6): under the output dust
        (0, 0, 1, Dust, 0x6),             // D(6) = T2 | T4: the output
        (0, 0, 2, Torch(East), 0x2),      // T2 = ~S13, drives D6 below it
        (1, 0, 2, Solid, 0xd),            // S13, weakly powered by D13
        (1, 0, 3, Dust, 0xd),             // D13 = lb | T5
        (0, 1, 1, Torch(North), 0x4),     // T4 = ~S11, drives D6 beside it
        (0, 2, 1, Solid, 0xb),            // S11, weakly powered by D11
        (0, 2, 2, Dust, 0xb),             // D11 = la | T3
        (1, 1, 2, Solid, 0xa),            // S10, strongly powered by lever a
        (1, 1, 3, Torch(Bottom), 0x5),    // T5 = ~S10, drives D13 beside it
        (1, 2, 2, Switch(South), 0xa),    // lever a on S10, drives D11
        (0, 1, 3, Solid, 0xc),            // S12, strongly powered by lever b
        (0, 2, 3, Torch(South), 0x3),     // T3 = ~S12, drives D11 below it
        (0, 0, 3, Switch(North), 0xc),    // lever b on S12, drives D13
    ]
}

fn check(dim: DimSize) {
    let graph = LogicGraph::from_assignments([("out".to_owned(), "a^b".to_owned())])
        .unwrap()
        .prepare_place()
        .unwrap();
    let netlist = NorNetlist::from_logic_graph(&graph).unwrap();
    assert_eq!(netlist.input_names(), vec!["a".to_owned(), "b".to_owned()]);
    let cells = dim.0 * dim.1 * dim.2;
    let index = |x: usize, y: usize, z: usize| x + dim.0 * (y + dim.1 * z);
    let mut kinds = vec![CellKind::Air; cells];
    let mut functions = vec![None; cells];
    let mut inputs = Vec::new();
    for (x, y, z, kind, class) in layout() {
        kinds[index(x, y, z)] = kind;
        functions[index(x, y, z)] = Some(class);
        if let CellKind::Switch(_) = kind {
            inputs.push((if class == 0xa { "a" } else { "b" }.to_owned(), Position(x, y, z)));
        }
    }
    let decoded = Decoded {
        kinds: kinds.clone(),
        functions,
        class_names: vec![None; cells],
        inputs,
        outputs: vec![("out".to_owned(), Position(0, 0, 1))],
        observed: vec![("out".to_owned(), 0x6)],
        kind_lits: Vec::new(),
    };
    let blocks = kinds.iter().filter(|k| **k != CellKind::Air).count();
    assert_eq!(blocks, 14);
    let world = build_world(dim, &kinds);
    verify(&netlist, &decoded, &world, &ExactTuning::default())
        .unwrap_or_else(|e| panic!("{dim:?}: {} at {:?}", e.message, e.position));
}

/// Every cell shows its class in every case, the output is XOR after every transition and
/// no torch burns out, in the tight 2x3x4 box and in the XOR2 benchmark box 2x6x4.
#[test]
fn merged_xor2_14_blocks_simulates() {
    check(DimSize(2, 3, 4));
    check(DimSize(2, 6, 4));
}
