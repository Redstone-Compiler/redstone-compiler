//! Open an interior slice in the movable checkpoint preferences.
use std::collections::BTreeMap;

use eyre::{ContextCompat, ensure};
use redstone_compiler::transform::place_and_route::local_placer::exact::{CellKind, ExactLayout};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};

pub(super) type Device = (Position, CellKind, Option<u64>);

pub(super) fn insert(
    layout: &mut ExactLayout,
    wires: &mut BTreeMap<Position, u64>,
    limit: DimSize,
    request: &str,
) -> eyre::Result<Vec<Device>> {
    let (axis, cut) = request.split_once(',').context("expected gap axis,cut")?;
    let cut = cut.parse::<usize>()?;
    let (axis, before, available, step) = match axis {
        "x" => (0, layout.dim.0, limit.0, Direction::East),
        "y" => (1, layout.dim.1, limit.1, Direction::North),
        "z" => (2, layout.dim.2, limit.2, Direction::Top),
        _ => eyre::bail!("gap axis must be x, y or z"),
    };
    ensure!(
        0 < cut && cut < before && before < available,
        "gap must be interior and fit the target box"
    );
    let coordinate = |p: Position| [p.0, p.1, p.2][axis];
    let shift = |p: Position| {
        if coordinate(p) < cut {
            p
        } else {
            p.walk(step).unwrap()
        }
    };
    let mut suggested = BTreeMap::new();
    for (&lower, &left) in &layout.cells {
        if coordinate(lower) + 1 != cut {
            continue;
        }
        let upper = lower.walk(step).unwrap();
        let Some(&right) = layout.cells.get(&upper) else {
            continue;
        };
        let left_wave = wires.get(&lower).copied();
        let right_wave = wires.get(&upper).copied();
        let mounted =
            |kind, toward| matches!(kind, CellKind::Torch(d) | CellKind::Switch(d) if d == toward);
        let bridge = if matches!((left, right), (CellKind::Solid, CellKind::Solid))
            || mounted(left, step)
            || mounted(right, step.inverse())
        {
            Some((CellKind::Solid, None))
        } else if axis != 2 && left_wave == right_wave && left_wave.is_some_and(|f| f != 0) {
            // Prefer a continuous wire or a repeater along the cut only where
            // both old ends actually carried the same waveform.
            let inline = [left, right]
                .into_iter()
                .find(|k| matches!(k, CellKind::Repeater(d) if *d == step || *d == step.inverse()));
            inline
                .or_else(|| {
                    [left, right]
                        .contains(&CellKind::Dust)
                        .then_some(CellKind::Dust)
                })
                .map(|kind| (kind, left_wave))
        } else {
            None
        };
        if let Some(value) = bridge {
            suggested.insert(upper, value);
        }
    }
    layout.cells = std::mem::take(&mut layout.cells)
        .into_iter()
        .map(|(p, k)| (shift(p), k))
        .collect();
    layout.signals = std::mem::take(&mut layout.signals)
        .into_iter()
        .map(|(p, f)| (shift(p), f))
        .collect();
    for (_, p, _) in &mut layout.inputs {
        *p = shift(*p);
    }
    for (_, p) in &mut layout.outputs {
        *p = shift(*p);
    }
    *wires = std::mem::take(wires)
        .into_iter()
        .map(|(p, f)| (shift(p), f))
        .collect();
    layout.dim = match axis {
        0 => DimSize(before + 1, layout.dim.1, layout.dim.2),
        1 => DimSize(layout.dim.0, before + 1, layout.dim.2),
        _ => DimSize(layout.dim.0, layout.dim.1, before + 1),
    };
    let floors: Vec<_> = suggested
        .iter()
        .filter_map(|(p, (k, _))| {
            matches!(k, CellKind::Dust | CellKind::Repeater(_))
                .then(|| p.down())
                .flatten()
        })
        .filter(|p| !layout.cells.contains_key(p))
        .collect();
    for floor in floors {
        suggested.entry(floor).or_insert((CellKind::Solid, None));
    }
    Ok(suggested.into_iter().map(|(p, (k, f))| (p, k, f)).collect())
}

#[test]
fn inserted_slice_moves_the_pin_and_preserves_an_optional_straight_bridge() -> eyre::Result<()> {
    let source = Position(0, 0, 1);
    let old_tap = Position(1, 0, 1);
    let shifted = Position(2, 0, 1);
    let repeater = CellKind::Repeater(Direction::West);
    let mut wires = BTreeMap::from([(source, 2), (old_tap, 2)]);
    let mut layout = ExactLayout {
        dim: DimSize(2, 1, 2),
        cells: BTreeMap::from([(source, repeater), (old_tap, CellKind::Dust)]),
        inputs: vec![],
        outputs: vec![("out".into(), old_tap)],
        signals: wires.clone(),
        delays: Default::default(),
    };
    let suggestions = insert(&mut layout, &mut wires, DimSize(3, 1, 2), "x,1")?;
    assert_eq!(layout.outputs[0].1, shifted);
    assert_eq!(wires, layout.signals);
    assert_eq!(wires.get(&shifted), Some(&2));
    assert!(!layout.cells.contains_key(&old_tap));
    assert!(suggestions.contains(&(old_tap, repeater, Some(2))));
    assert!(suggestions.contains(&(Position(1, 0, 0), CellKind::Solid, None)));
    Ok(())
}
