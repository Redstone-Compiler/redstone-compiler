//! Local decision polarities from a second independently remeasured partial circuit.
use super::*;

pub(super) fn suggest(
    cfg: &ExactPlacerConfig,
    donor: &ExactLayout,
    target: u64,
    parents: &[u64],
    radius: usize,
) -> Vec<(Position, CellKind, Option<u64>)> {
    let old = &cfg.tuning;
    let shift = |p: Position, o: [isize; 3]| -> Option<Position> {
        let q = Position(
            p.0.checked_add_signed(o[0])?,
            p.1.checked_add_signed(o[1])?,
            p.2.checked_add_signed(o[2])?,
        );
        cfg.dim.bound_on(q).then_some(q)
    };
    let mut offsets = BTreeMap::from([([0isize; 3], 0usize)]);
    let mut vote = |p: Position, q: Position, weight| {
        *offsets
            .entry([
                q.0 as isize - p.0 as isize,
                q.1 as isize - p.1 as isize,
                q.2 as isize - p.2 as isize,
            ])
            .or_default() += weight;
    };
    for (name, p, _) in &donor.inputs {
        if let Some(&q) = old.starting_inputs.get(name) {
            vote(*p, q, 6);
        }
    }
    for (&p, k) in &donor.cells {
        if !matches!(k, CellKind::Torch(_)) {
            continue;
        }
        if let Some(&f) = donor.signals.get(&p) {
            for (&q, &wave) in &old.starting_wire_functions {
                if f == wave && old.starting_cells.get(&q) == Some(k) {
                    vote(p, q, 1);
                }
            }
        }
    }
    let Some((offset, _)) = offsets.into_iter().max_by_key(|(d, v)| {
        (
            *v,
            std::cmp::Reverse(d.iter().map(|x| x.unsigned_abs()).sum::<usize>()),
        )
    }) else {
        return Vec::new();
    };
    let distance =
        |p: Position, q: Position| p.0.abs_diff(q.0) + p.1.abs_diff(q.1) + p.2.abs_diff(q.2);
    let Some((&center, _)) = donor
        .signals
        .iter()
        .filter(|(p, v)| **v == target && shift(**p, offset).is_some())
        .min_by_key(|(p, _)| donor.cells.get(p) != Some(&CellKind::Solid))
    else {
        return Vec::new();
    };
    let mut select = BTreeSet::new();
    for (&p, &f) in &donor.signals {
        if distance(p, center) > radius || f != target && !parents.contains(&f) {
            continue;
        }
        select.insert(p);
        let support = match donor.cells.get(&p) {
            Some(CellKind::Dust | CellKind::Repeater(_)) => p.down(),
            Some(CellKind::Torch(dir)) => p.walk(*dir),
            _ => None,
        };
        if let Some(q) = support {
            select.insert(q);
        }
    }
    select
        .into_iter()
        .filter_map(|p| {
            let q = shift(p, offset)?;
            let k = *donor.cells.get(&p)?;
            if matches!(k, CellKind::Switch(_))
                || matches!(
                    old.starting_cells.get(&q),
                    Some(CellKind::Switch(_) | CellKind::Torch(_))
                )
            {
                return None;
            }
            let f = donor
                .signals
                .get(&p)
                .copied()
                .filter(|_| !matches!(k, CellKind::Solid));
            (old.starting_cells.get(&q) != Some(&k)
                || f.is_some_and(|v| old.starting_wire_functions.get(&q) != Some(&v)))
            .then_some((q, k, f))
        })
        .collect()
}
