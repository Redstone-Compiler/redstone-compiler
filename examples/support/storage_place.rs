//! Assign shared nets to tracks. Private data levers reuse vacant columns.
use redstone_compiler::output::{OutputEndpoint, PlacedWorld};
use redstone_compiler::world::block::{Block, BlockKind, Direction};
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::World3D;

use super::storage_rtl::Netlist;

const STONE: BlockKind = BlockKind::Cobble {
    on_count: 0,
    on_base_count: 0,
};
const TORCH: BlockKind = BlockKind::Torch { is_on: true };
const LEVER: BlockKind = BlockKind::Switch { is_on: false };
const DUST: BlockKind = BlockKind::Redstone {
    state: 0,
    on_count: 0,
    strength: 0,
};
const REPEATER: BlockKind = BlockKind::Repeater {
    is_on: false,
    is_locked: false,
    delay: 1,
    lock_input1: None,
    lock_input2: None,
};

fn put(w: &mut World3D, p: Position, kind: BlockKind, direction: Direction) {
    assert!(w[p].kind.is_air(), "overlap at {p:?}");
    w[p] = Block { kind, direction };
}
fn stand(w: &mut World3D, p: Position, kind: BlockKind, direction: Direction) {
    put(w, p.down().unwrap(), STONE, Direction::None);
    put(w, p, kind, direction);
}

#[derive(Clone, Copy)]
struct Track {
    d: usize,
    first: usize,
    last: usize,
    column: usize,
}

// Allocate one row per enable. Sort data spans by their first tap so
// disjoint spans can reuse a column. A private input can occupy any
// unused slot, including under a wire that merely passes through.
fn tracks(net: &Netlist) -> (Vec<Track>, Vec<Vec<Option<usize>>>) {
    let mut uses = vec![vec![]; net.inputs.len()];
    for (row, &en) in net.enables.iter().enumerate() {
        for c in net.cells.iter().filter(|c| c.enable == en) {
            uses[c.d].push(row);
        }
    }
    let mut shared = vec![];
    for &d in &net.data {
        if uses[d].len() > 1 {
            shared.push(Track {
                d,
                first: uses[d][0],
                last: *uses[d].last().unwrap(),
                column: 0,
            });
        }
    }
    shared.sort_by_key(|t| t.first);
    let mut ends = vec![];
    for t in &mut shared {
        t.column = ends
            .iter()
            .position(|&end| end < t.first)
            .unwrap_or(ends.len());
        if t.column == ends.len() {
            ends.push(t.last);
        } else {
            ends[t.column] = t.last;
        }
    }
    let mut rows = vec![];
    for &enable in &net.enables {
        let mut row = vec![None; ends.len()];
        let mut private = vec![];
        for (id, c) in net
            .cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.enable == enable)
        {
            if let Some(track) = shared.iter().find(|t| t.d == c.d) {
                row[track.column] = Some(id);
            } else {
                private.push(id);
            }
        }
        let mut remaining = private.into_iter();
        for slot in &mut row {
            if slot.is_none() {
                *slot = remaining.next();
            }
        }
        row.extend(remaining.map(Some));
        row.truncate(row.iter().rposition(Option::is_some).unwrap() + 1);
        rows.push(row);
    }
    (shared, rows)
}

pub fn place(net: &Netlist) -> PlacedWorld {
    use Direction::*;
    let (shared, rows) = tracks(net);
    // With private data, cells can use both sides of a lock rail. Choose
    // the smaller footprint for the inferred widths and number of enables.
    // Shared data needs aligned taps and clearance from the enable torches.
    let widest = rows.iter().map(Vec::len).max().unwrap();
    let fold = shared.is_empty()
        && (3 * widest.div_ceil(2) + 1) * (6 * rows.len() - 1)
            < (3 * widest + 1) * (4 * rows.len() - 1);
    let span = |bits: usize| if fold { bits.div_ceil(2) } else { bits };
    let margin = usize::from(!shared.is_empty());
    let pitch = if fold { 6 } else { 4 };
    let mut world = World3D::new(DimSize(
        3 * span(widest) + 1 + margin,
        pitch * rows.len() - 1,
        if shared.is_empty() { 2 } else { 4 },
    ));
    let mut inputs = vec![Position(0, 0, 0); net.inputs.len()];
    let mut outputs = vec![Position(0, 0, 0); net.cells.len()];
    for &Track {
        d,
        first,
        last,
        column,
    } in &shared
    {
        let x = 1 + 3 * column;
        inputs[d] = Position(x, 4 * first + 1, 3);
        stand(&mut world, inputs[d], LEVER, Bottom);
        // Repeaters restore strength away from the data taps (Y = 4r + 2).
        for y in 4 * first + 2..=4 * last + 2 {
            let (kind, input) = if y % 12 == 9 {
                (REPEATER, South)
            } else {
                (DUST, None)
            };
            stand(&mut world, Position(x, y, 3), kind, input);
        }
    }
    for (r, row) in rows.iter().enumerate() {
        let y = pitch * r + if fold { 2 } else { 0 };
        let columns = span(row.len());
        let en = net.enables[r];
        inputs[en] = Position(0, y + 1, 0);
        stand(&mut world, Position(0, y, 1), TORCH, Bottom);
        put(&mut world, inputs[en], LEVER, South);
        // Broadcast !enable. The booster at X = 1 mod 12 misses every tap.
        for x in 1..3 * columns + margin {
            let (kind, input) = if x % 12 == 1 {
                (REPEATER, West)
            } else {
                (DUST, None)
            };
            stand(&mut world, Position(x, y, 1), kind, input);
        }
        for (i, slot) in row.iter().enumerate() {
            let Some(id) = *slot else {
                continue;
            };
            let d = net.cells[id].d;
            let col = i % columns;
            let x = margin + 3 * col;
            let (cell_y, lock_y, lock_input) = if i < columns {
                (y + 2, y + 1, South)
            } else {
                (y - 2, y - 1, North)
            };
            if shared.iter().any(|t| t.d == d) {
                stand(&mut world, Position(x + 1, cell_y, 2), DUST, None);
            } else {
                // Feed the pad from below. A lever next to the previous
                // output pad would power it even while storage is locked.
                inputs[d] = Position(x + 1, cell_y, 0);
                put(&mut world, inputs[d].up(), STONE, None);
                put(&mut world, inputs[d], LEVER, Top);
            }
            // Side-lock the storage repeater and expose a solid output pad.
            stand(&mut world, Position(x + 2, lock_y, 1), REPEATER, lock_input);
            outputs[id] = Position(x + 2, cell_y, 1);
            stand(&mut world, outputs[id], REPEATER, West);
            put(&mut world, Position(x + 3, cell_y, 1), STONE, None);
        }
    }
    let inputs = net
        .inputs
        .iter()
        .zip(inputs)
        .map(|(name, p)| OutputEndpoint::new(name.clone(), p))
        .collect();
    let outputs = net
        .cells
        .iter()
        .zip(outputs)
        .map(|(c, p)| OutputEndpoint::new(c.q.clone(), p))
        .collect();
    PlacedWorld {
        world,
        inputs,
        outputs,
    }
}
