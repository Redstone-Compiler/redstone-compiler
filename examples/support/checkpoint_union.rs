//! Three-way merge of native search preferences. The merged candidate is
//! never published. A fresh native SAT solve and simulation decide its value.
use std::collections::BTreeMap;
use std::path::Path;

use eyre::{ensure, ContextCompat};
use redstone_compiler::transform::place_and_route::local_placer::exact::{CellKind, ExactLayout};
use redstone_compiler::world::position::Position;

#[derive(Clone, Copy, serde::Serialize)]
struct Alignment {
    translation: [usize; 3],
    named_inputs: usize,
    common_blocks: usize,
    common_devices: usize,
    matching_waveforms: usize,
}

fn offset(
    base: &ExactLayout,
    child: &ExactLayout,
    base_wires: &BTreeMap<Position, u64>,
    child_wires: &BTreeMap<Position, u64>,
    align_waveforms: bool,
) -> eyre::Result<(Position, serde_json::Value)> {
    ensure!(
        base.dim.0 <= child.dim.0 && base.dim.1 <= child.dim.1 && base.dim.2 <= child.dim.2,
        "common predecessor does not fit the child"
    );
    let mut candidates = Vec::new();
    for x in 0..=child.dim.0 - base.dim.0 {
        for y in 0..=child.dim.1 - base.dim.1 {
            for z in 0..=child.dim.2 - base.dim.2 {
                let shift = |p: Position| Position(p.0 + x, p.1 + y, p.2 + z);
                let named_inputs = base.inputs.iter().filter(|(name, p, d)| {
                    child.inputs.iter().any(|(other, q, e)| name == other && shift(*p) == *q && d == e)
                }).count();
                let mut candidate = Alignment {
                    translation: [x, y, z], named_inputs, common_blocks: 0, common_devices: 0,
                    matching_waveforms: 0,
                };
                for (p, kind) in &base.cells {
                    let q = shift(*p);
                    if child.cells.get(&q) != Some(kind) {
                        continue;
                    }
                    candidate.common_blocks += 1;
                    if matches!(kind, CellKind::Torch(_) | CellKind::Repeater(_)) {
                        candidate.common_devices += 1;
                    }
                    if base_wires.get(p).is_some_and(|f| *f != 0 && *f != 0xffff && child_wires.get(&q) == Some(f)) {
                        candidate.matching_waveforms += 1;
                    }
                }
                candidates.push(candidate);
            }
        }
    }
    candidates.sort_by_key(|c| std::cmp::Reverse((c.named_inputs, c.common_blocks)));
    let first = candidates.first().context("no valid predecessor translation")?;
    let mode = if first.named_inputs >= 2 {
        "named_inputs"
    } else {
        ensure!(align_waveforms, "at least two named common input anchors are needed for this merge");
        let score = |c: &Alignment| (c.matching_waveforms, c.common_devices, c.common_blocks, c.named_inputs);
        candidates.sort_by_key(|c| std::cmp::Reverse(score(c)));
        let winner = &candidates[0];
        ensure!(winner.matching_waveforms > 0 && winner.common_devices > 0,
                "no shared measured waveform and active device to align");
        ensure!(candidates.get(1).is_none_or(|next| score(next) != score(winner)),
                "ambiguous measured-waveform alignment");
        "measured_waveforms"
    };
    let [x, y, z] = candidates[0].translation;
    Ok((Position(x, y, z), serde_json::json!({
        "method":mode, "selected":candidates[0], "runner_up":candidates.get(1),
    })))
}

pub(super) fn apply(
    primary: &mut ExactLayout,
    wires: &mut BTreeMap<Position, u64>,
    base_file: &Path,
    sibling_file: &Path,
) -> eyre::Result<serde_json::Value> {
    let base = ExactLayout::from_rcell(&std::fs::read_to_string(base_file)?.parse()?)?;
    let sibling = ExactLayout::from_rcell(&std::fs::read_to_string(sibling_file)?.parse()?)?;
    let (_, other_wires) = super::super::replay_partial_wires(sibling_file, 0)?;
    let align_waveforms = std::env::var_os("WHOLE_WARM_UNION_WAVEFORMS").is_some();
    let base_wires = if align_waveforms {
        super::super::replay_partial_wires(base_file, 0)?.1
    } else {
        BTreeMap::new()
    };
    let (a, primary_alignment) = offset(&base, primary, &base_wires, wires, align_waveforms)?;
    let (b, sibling_alignment) = offset(&base, &sibling, &base_wires, &other_wires, align_waveforms)?;
    let mut copied = 0;
    let mut conflicts = 0;
    let keep_shared_wiring = std::env::var_os("WHOLE_WARM_UNION_KEEP").is_some();
    let air = CellKind::Air;
    for x in 0..primary.dim.0 {
        for y in 0..primary.dim.1 {
            for z in 0..primary.dim.2 {
                let here = Position(x, y, z);
                let translate = |value: usize, from: usize, to: usize| {
                    if value >= from {
                        to.checked_add(value - from)
                    } else {
                        to.checked_sub(from - value)
                    }
                };
                let coord = |shift: Position| -> Option<Position> {
                    Some(Position(
                        translate(x, a.0, shift.0)?,
                        translate(y, a.1, shift.1)?,
                        translate(z, a.2, shift.2)?,
                    ))
                };
                // A smaller sibling supplies no information outside its
                // box. In particular those positions are not deletion edits.
                let Some(other) = coord(b).filter(|&p| sibling.dim.bound_on(p)) else {
                    continue;
                };
                let original = coord(Position(0, 0, 0))
                    .and_then(|p| base.cells.get(&p))
                    .copied()
                    .unwrap_or(air);
                let left = primary.cells.get(&here).copied().unwrap_or(air);
                let right = sibling.cells.get(&other).copied().unwrap_or(air);
                // An old wire discarded by one subgoal can still supply the
                // other branch. Its presence is a solver preference only.
                let restore = keep_shared_wiring && left == air && right == original && right != air;
                if (right == original && !restore) || left == right || (keep_shared_wiring && right == air) {
                    continue;
                }
                if (left != original && !restore)
                    || matches!(left, CellKind::Switch(_))
                    || matches!(right, CellKind::Switch(_))
                {
                    conflicts += 1;
                    continue;
                }
                if right == air {
                    primary.cells.remove(&here);
                } else {
                    primary.cells.insert(here, right);
                }
                wires.remove(&here);
                if let Some(&f) = other_wires.get(&other) {
                    wires.insert(here, f);
                }
                copied += 1;
            }
        }
    }
    Ok(
        serde_json::json!({"common":base_file,"sibling":sibling_file,
        "primary_box":[primary.dim.0,primary.dim.1,primary.dim.2],
        "primary_alignment":primary_alignment,"sibling_alignment":sibling_alignment,
        "sibling_box":[sibling.dim.0,sibling.dim.1,sibling.dim.2],
        "preferred_sibling_edits":copied,"conflicts_left_to_solver":conflicts,
        "retain_shared_wiring":keep_shared_wiring}),
    )
}

#[test]
fn unique_measured_alignment_can_follow_moved_switches() -> eyre::Result<()> {
    use redstone_compiler::world::block::Direction;
    use redstone_compiler::world::position::DimSize;

    let origin = Position(0, 0, 0);
    let shifted = Position(1, 0, 0);
    let torch = CellKind::Torch(Direction::Bottom);
    let base = ExactLayout {
        dim: DimSize(1, 1, 1),
        cells: BTreeMap::from([(origin, torch)]),
        inputs: Vec::new(), outputs: Vec::new(), signals: BTreeMap::new(),
        delays: Default::default(),
    };
    let mut child = base.clone();
    child.dim = DimSize(2, 1, 1);
    child.cells.insert(shifted, torch);
    let original_wires = BTreeMap::from([(origin, 0x5555)]);
    let mut measured = BTreeMap::from([(origin, 0x00ff), (shifted, 0x5555)]);

    assert!(offset(&base, &child, &original_wires, &measured, false).is_err());
    let (translation, record) = offset(&base, &child, &original_wires, &measured, true)?;
    assert_eq!(translation, shifted);
    assert_eq!(record["method"], "measured_waveforms");
    measured.insert(origin, 0x5555);
    assert!(offset(&base, &child, &original_wires, &measured, true).is_err());
    Ok(())
}
