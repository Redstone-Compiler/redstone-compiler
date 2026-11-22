//! Keep empty routing space near a measured native cone and its new operands.
//! Old switches, gates, passives and supports remain native SAT choices.
use super::*;

fn distance(a: Position, b: Position) -> usize {
    a.0.abs_diff(b.0) + a.1.abs_diff(b.1) + a.2.abs_diff(b.2)
}

// This runner's reference decoder always has the four named RTL digit ports.
// A native checkpoint may record no passive wire carrying the raw switch.
pub(super) fn sources<'a>(
    wires: &BTreeMap<Position, u64>,
    switches: impl IntoIterator<Item = (&'a str, Position)>,
    target: u64,
) -> BTreeMap<u64, Vec<Position>> {
    let mut values = wires.clone();
    for (name, p) in switches {
        if let Some(bit) = name
            .strip_prefix("digit_")
            .and_then(|b| b.parse::<usize>().ok())
            .filter(|&i| i < 4)
        {
            let signal = (0..16).fold(0, |f, r| f | (((r >> bit) & 1) as u64) << r);
            values.insert(p, signal);
        }
    }
    let mut taps = BTreeMap::<u64, Vec<Position>>::new();
    for (p, f) in values {
        if f != 0 && f & !target == 0 {
            taps.entry(f).or_default().push(p);
        }
    }
    taps
}

pub(super) fn effort(layout: &ExactLayout, target: u64, parents: &[u64]) -> usize {
    let taps = sources(
        &layout.signals,
        layout.inputs.iter().map(|(n, p, _)| (n.as_str(), *p)),
        target,
    );
    let mut covers = Vec::new();
    if taps.contains_key(&target) {
        covers.push(vec![target]);
    }
    let values = taps.keys().copied().collect::<Vec<_>>();
    for (i, &a) in values.iter().enumerate() {
        for (j, &b) in values.iter().enumerate().skip(i + 1) {
            if a | b == target {
                covers.push(vec![a, b]);
                continue;
            }
            for &c in &values[j + 1..] {
                if a | b | c == target {
                    covers.push(vec![a, b, c]);
                }
            }
        }
    }
    if parents.iter().all(|f| taps.contains_key(f)) {
        covers.push(parents.to_vec());
    }
    let dim = layout.dim;
    let mut best = usize::MAX;
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                let p = Position(x, y, z);
                let d = taps
                    .iter()
                    .map(|(&f, sites)| (f, sites.iter().map(|&q| distance(q, p)).min().unwrap()))
                    .collect::<BTreeMap<_, _>>();
                for arms in &covers {
                    let cost = 3 * arms.len() + arms.iter().map(|f| d[f]).sum::<usize>();
                    best = best.min(cost);
                }
            }
        }
    }
    best
}

pub(super) fn scope(cfg: &mut ExactPlacerConfig, target: u64, parents: &[u64], halo: usize) {
    scope_with_deletions(cfg, target, parents, halo, false);
}

pub(crate) fn scope_with_deletions(cfg: &mut ExactPlacerConfig, target: u64, parents: &[u64], halo: usize, deletion_only: bool) {
    let occupied = &cfg.tuning.starting_cells;
    let taps = sources(
        &cfg.tuning.starting_wire_functions,
        cfg.tuning
            .starting_inputs
            .iter()
            .map(|(n, p)| (n.as_str(), *p)),
        target,
    );
    let mut groups = Vec::new();
    if taps.contains_key(&target) {
        groups.push(vec![target]);
    }
    if groups.is_empty() {
        let choices = taps.keys().copied().collect::<Vec<_>>();
        for (i, &a) in choices.iter().enumerate() {
            for &b in &choices[i + 1..] {
                if a | b == target {
                    groups.push(vec![a, b]);
                }
            }
        }
    }
    if parents.iter().all(|v| taps.contains_key(v)) {
        groups.push(parents.to_vec());
    }
    if groups.is_empty() {
        return;
    }
    let dim = cfg.dim;
    let cells = (0..dim.0)
        .flat_map(|x| (0..dim.1).flat_map(move |y| (0..dim.2).map(move |z| Position(x, y, z))))
        .collect::<Vec<_>>();
    let mut centers = Vec::new();
    for (i, parents) in groups.iter().enumerate() {
        let mut sites = cells
            .iter()
            .copied()
            .filter(|p| occupied.get(p).is_none_or(|k| *k == CellKind::Solid))
            .map(|p| {
                let span = parents
                    .iter()
                    .map(|f| taps[f].iter().map(|&q| distance(p, q)).min().unwrap())
                    .sum::<usize>();
                let neighbors = p
                    .forwards()
                    .into_iter()
                    .filter(|q| occupied.contains_key(q))
                    .count();
                (2 * span + neighbors, p)
            })
            .collect::<Vec<_>>();
        sites.sort();
        let mut chosen = Vec::new();
        for (score, p) in sites {
            if chosen.iter().all(|&q| distance(q, p) >= 3) {
                chosen.push(p);
                centers.push((score, i, p));
                if chosen.len() == 4 {
                    break;
                }
            }
        }
    }
    centers.sort();
    let mut spans = Vec::new();
    for (_, group, center) in centers.into_iter().take(6) {
        for key in &groups[group] {
            let mut roots = taps[key].clone();
            roots.sort_by_key(|p| distance(*p, center));
            for root in roots.into_iter().take(2) {
                spans.push((center, root));
            }
        }
    }
    let outside =
        |v: usize, a: usize, b: usize| a.min(b).saturating_sub(v) + v.saturating_sub(a.max(b));
    for p in cells {
        // Every prior block stays movable. Include its adjoining empty cells
        // to permit changes in orientation and support without rerouting.
        if !deletion_only && (occupied.contains_key(&p) || p.forwards().iter().any(|q| occupied.contains_key(q))) {
            continue;
        }
        if cfg.tuning.device_phases.iter().any(|&(q,_,_)| distance(p,q) <= 1) {
            continue;
        }
        if !spans.iter().any(|&(a, b)| {
            outside(p.0, a.0, b.0) + outside(p.1, a.1, b.1) + outside(p.2, a.2, b.2) <= halo
        }) {
            match occupied.get(&p) {
                Some(CellKind::Switch(_)) => {},
                Some(&kind) => { cfg.removable_cells.insert(p, kind); },
                None => { cfg.fixed_cells.insert(p, CellKind::Air); },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_inputs_still_scope_a_room_without_measured_wire_taps() {
        let mut cfg = ExactPlacerConfig::new(DimSize(9, 9, 3));
        for (name, p) in [
            ("digit_0", Position(1, 1, 1)),
            ("digit_2", Position(3, 1, 1)),
        ] {
            cfg.tuning.starting_inputs.insert(name.into(), p);
            cfg.tuning
                .starting_cells
                .insert(p, CellKind::Switch(Direction::Bottom));
        }
        scope(&mut cfg, 0xfafa, &[0xaaaa, 0xf0f0], 0);
        assert!(!cfg.fixed_cells.is_empty());
        assert!(
            cfg.fixed_cells
                .iter()
                .all(|(p, k)| *k == CellKind::Air && !cfg.tuning.starting_cells.contains_key(p))
        );
    }
}
