//! Select a pair of measured signals whose physical OR is the new truth table.
use super::*;

pub(super) fn requests(
    cfg: &ExactPlacerConfig,
    target: u64,
    epoch: usize,
    limits: &str,
) -> eyre::Result<Vec<String>> {
    let (hops, millis) = limits
        .split_once(',')
        .ok_or_else(|| eyre::eyre!("automatic relay expects hops,budget-ms"))?;
    let hops = hops.parse::<usize>()?;
    let millis = millis.parse::<u64>()?;
    let taps = cone_room::sources(
        &cfg.tuning.starting_wire_functions,
        cfg.tuning
            .starting_inputs
            .iter()
            .map(|(name, p)| (name.as_str(), *p)),
        target,
    );
    let exits = |p: Position| {
        p.cardinal()
            .into_iter()
            .filter(|q| cfg.dim.bound_on(*q) && !cfg.tuning.starting_cells.contains_key(q))
            .count()
    };
    let mut pairs = Vec::new();
    for (&a, left) in &taps {
        for (&b, right) in taps.range(..a) {
            if a == target || b == target || a | b != target {
                continue;
            }
            let mut best = (usize::MAX, 0, 0);
            for &p in left {
                for &q in right {
                    let dx = p.0.abs_diff(q.0) + p.1.abs_diff(q.1) + p.2.abs_diff(q.2);
                    let e = exits(p);
                    let f = exits(q);
                    let penalty = usize::from(e == 0) * 3
                        + usize::from(f == 0) * 3
                        + usize::from(cfg.tuning.starting_cells.get(&p) == Some(&CellKind::Solid))
                        + usize::from(cfg.tuning.starting_cells.get(&q) == Some(&CellKind::Solid));
                    let candidate = (dx + penalty, 4 - e, 4 - f);
                    best = best.min(candidate);
                }
            }
            let (source, sink) = if best.1 <= best.2 { (a, b) } else { (b, a) };
            pairs.push((best.0, best.1 + best.2, source, sink));
        }
    }
    pairs.sort_unstable();
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let (_, _, a, b) = pairs[epoch % pairs.len().min(3)];
    Ok(vec![
        format!("{a:x},{b:x},{hops},{millis}"),
        format!("{b:x},{a:x},{hops},{millis}"),
    ])
}
