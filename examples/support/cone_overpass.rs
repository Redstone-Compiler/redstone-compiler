//! Expand a temporary operand repair region above congested horizontal routes.
use super::*;

fn xy(a: Position, b: Position) -> usize {
    a.0.abs_diff(b.0) + a.1.abs_diff(b.1)
}

pub(super) fn open(cfg: &mut ExactPlacerConfig, parents: &[u64], height: usize) {
    if parents.len() != 2 || height == 0 {
        return;
    }
    let mut wires = cfg.tuning.starting_wire_functions.clone();
    for (wave, sites) in cone_room::sources(
        &wires,
        cfg.tuning
            .starting_inputs
            .iter()
            .map(|(n, p)| (n.as_str(), *p)),
        u64::MAX,
    ) {
        for p in sites {
            wires.insert(p, wave);
        }
    }
    let taps = |wave| {
        wires
            .iter()
            .filter_map(|(&p, &f)| {
                (wave == f && cfg.tuning.starting_cells.contains_key(&p)).then_some(p)
            })
            .collect::<Vec<_>>()
    };
    let left = taps(parents[0]);
    let right = taps(parents[1]);
    let mut pairs = Vec::new();
    for &a in &left {
        for &b in &right {
            let solids = usize::from(cfg.tuning.starting_cells[&a] == CellKind::Solid)
                + usize::from(cfg.tuning.starting_cells[&b] == CellKind::Solid);
            pairs.push((xy(a, b) + a.2.abs_diff(b.2) + 2 * solids, a, b));
        }
    }
    pairs.sort();
    let mut rooms = BTreeSet::new();
    for (_, a, b) in pairs.into_iter().take(3) {
        let top = a.2.max(b.2).saturating_add(height).min(cfg.dim.2 - 1);
        for z in a.2.min(b.2).saturating_sub(1)..=top {
            for x in
                a.0.min(b.0).saturating_sub(1)..=a.0.max(b.0).saturating_add(1).min(cfg.dim.0 - 1)
            {
                for y in a.1.min(b.1).saturating_sub(1)
                    ..=a.1.max(b.1).saturating_add(1).min(cfg.dim.1 - 1)
                {
                    let p = Position(x, y, z);
                    // A supported high-layer path with a short staircase at either endpoint.
                    if z + 1 >= top || xy(a, p) <= height + 1 || xy(b, p) <= height + 1 {
                        rooms.insert(p);
                    }
                }
            }
        }
    }
    let mut air = 0;
    let mut devices = 0;
    for p in rooms {
        if cfg.fixed_cells.get(&p) == Some(&CellKind::Air) {
            cfg.fixed_cells.remove(&p);
            air += 1;
        }
        devices += usize::from(cfg.removable_cells.remove(&p).is_some());
    }
    tracing::info!(air, devices, height, "opened optional upper routing cells");
}
