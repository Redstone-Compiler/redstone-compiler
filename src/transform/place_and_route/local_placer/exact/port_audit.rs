//! Find an exact maximum set of fully simulated rows for one physical layout.
//! On a fixed Minecraft world, output pins only observe. For each output and
//! candidate pin, incompatible pairs of rows form a graph. A possible row
//! set is an independent set for at least one pin of *each* output.

use std::collections::{BTreeMap, BTreeSet};

use super::encode::CellKind;
use super::{verify, Encoding, ExactPlacerConfig, NorNetlist, SatSolver, WorkerShared};
use crate::nbt::{NBTRoot, ToNBT};
use crate::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};

#[derive(Default)]
pub(super) struct Best {
    pub(super) checked: usize,
    pub(super) rows: u64,
    distinct: usize,
    pub(super) rcell: Option<String>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Pin {
    static_ok: usize,
    incompatible: Vec<usize>,
}

impl Pin {
    fn new(target: u64, steady: u64, arrivals: &[u64], valid: &[u64], rows: usize) -> Self {
        let mut static_ok = ((!(steady ^ target)) & ((1 << rows) - 1)) as usize;
        let mut incompatible = vec![0; rows];
        for from in 0..rows {
            let wrong = (!(valid[from]) | (arrivals[from] ^ target)) as usize;
            if wrong & (1 << from) != 0 {
                static_ok &= !(1 << from);
            }
            for to in 0..rows {
                if wrong & (1 << to) != 0 {
                    incompatible[from] |= 1 << to;
                    incompatible[to] |= 1 << from;
                }
            }
        }
        Self {
            static_ok,
            incompatible,
        }
    }

    fn mark(&self, cell: usize, witness: &mut [usize], feasible: &mut [bool]) {
        // Ascending submask enumeration means the remaining subset without
        // its lowest row has already been checked for this particular pin.
        feasible[0] = true;
        let mut m = 0usize;
        while m != self.static_ok {
            m = m.wrapping_sub(self.static_ok) & self.static_ok;
            let row = m.trailing_zeros() as usize;
            let rest = m & (m - 1);
            feasible[m] = feasible[rest] && self.incompatible[row] & rest == 0;
            if feasible[m] {
                witness[m] = witness[m].min(cell);
            }
        }
    }
}

fn peek(
    sim: &mut Simulator,
    net: &NorNetlist,
    d: &verify::Decoded,
    enc: &Encoding,
    cfg: &ExactPlacerConfig,
    row: usize,
    torches: &[usize],
) -> bool {
    sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES).is_ok()
        && sim
            .drive_inputs_with_limits(
                verify::case_inputs(net, &d.inputs, row),
                cfg.tuning.sim_max_cycles,
                cfg.tuning.sim_max_events,
            )
            .is_ok()
        && torches
            .iter()
            .all(|&c| !sim.is_torch_burned_out(enc.geometry.position(c)))
}

pub(super) fn audit(
    enc: &Encoding,
    net: &NorNetlist,
    cfg: &ExactPlacerConfig,
    solver: &SatSolver,
    shared: &WorkerShared,
    worker: usize,
) {
    if !cfg.tuning.audit_public_pins
        || enc.cases > 16
        || !net.state.is_empty()
        || cfg.carry.is_some()
        || !cfg.given_signals.is_empty()
        || enc.observed.is_empty()
        || enc.observed.len() > 64
    {
        return;
    }
    let mut d = verify::decode(enc, solver, net);
    let sites = enc
        .observed
        .iter()
        .zip(&enc.audit_pin_domains)
        .map(|((name, _), (solid, cells))| {
            cells
                .iter()
                .filter_map(|&cell| {
                    let k = d.kinds[cell];
                    let allowed = if cfg.driving_outputs.contains(name) {
                        let repeater_only = cfg.model_params.get("repeater_driving_outputs")
                            == Some(&rsdsl::IValue::Bool(true));
                        match k {
                            CellKind::Torch(_) => !repeater_only,
                            CellKind::Repeater(dir) => {
                                enc.geometry.step(cell, dir.inverse()).is_none()
                            }
                            _ => false,
                        }
                    } else if *solid {
                        k == CellKind::Solid
                    } else {
                        matches!(
                            k,
                            CellKind::Torch(_) | CellKind::Repeater(_) | CellKind::Dust
                        )
                    };
                    allowed.then_some(cell)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    if sites.iter().any(Vec::is_empty) {
        return;
    }
    let unique = sites
        .iter()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let native = verify::build_world(cfg.dim, &d.kinds);
    let Some(settled) = verify::settled_world(&native, &cfg.tuning) else {
        return;
    };
    // Only a reloaded NBT world is measured. No signal label or SAT observation
    // value is trusted by the maximum-subset calculation.
    let Some(world) = settled
        .to_nbt()
        .to_gzip_bytes()
        .ok()
        .and_then(|b| NBTRoot::from_nbt_bytes(&b).ok())
        .map(|n| n.to_world())
    else {
        return;
    };
    let Ok(initial) = Simulator::from_settled_with_limits_and_trace(
        &world,
        cfg.tuning.sim_max_cycles,
        cfg.tuning.sim_max_events,
        0,
    ) else {
        return;
    };
    let n = enc.cases;
    let mut steady = vec![0; enc.geometry.len()];
    let mut arrivals = vec![vec![0; n]; enc.geometry.len()];
    let mut valid = vec![0; n];
    let torches = d
        .kinds
        .iter()
        .enumerate()
        .filter_map(|(c, k)| matches!(k, CellKind::Torch(_)).then_some(c))
        .collect::<Vec<_>>();
    for from in 0..n {
        let mut a = initial.clone();
        if !peek(&mut a, net, &d, enc, cfg, from, &torches) {
            continue;
        }
        for &c in &unique {
            steady[c] |= u64::from(a.world()[enc.geometry.position(c)].kind.is_powered()) << from;
        }
        for to in 0..n {
            let mut b = a.clone();
            if !peek(&mut b, net, &d, enc, cfg, to, &torches) {
                continue;
            }
            valid[from] |= 1 << to;
            for &c in &unique {
                arrivals[c][from] |=
                    u64::from(b.world()[enc.geometry.position(c)].kind.is_powered()) << to;
            }
        }
    }
    let len = 1usize << n;
    let mut feasible = vec![false; len];
    let mut all = Vec::new();
    for ((_, target), cells) in enc.observed.iter().zip(&sites) {
        let mut w = vec![usize::MAX; len];
        let mut profiles = BTreeMap::new();
        for &c in cells {
            let profile = Pin::new(*target, steady[c], &arrivals[c], &valid, n);
            profiles.entry(profile).or_insert(c);
        }
        for (p, c) in profiles {
            p.mark(c, &mut w, &mut feasible);
        }
        all.push(w);
    }
    let patterns = (0..n)
        .map(|r| {
            enc.observed
                .iter()
                .enumerate()
                .fold(0u64, |p, (i, (_, f))| p | (((f >> r) & 1) << i))
        })
        .collect::<Vec<_>>();
    let mut largest = (0, 0, 0);
    let mut diverse = (0, 0, 0);
    for m in 1..len {
        if !all.iter().all(|w| w[m] != usize::MAX) {
            continue;
        }
        let count = m.count_ones();
        let diversity = (0..n)
            .filter(|r| m & (1 << r) != 0)
            .map(|r| patterns[r])
            .collect::<BTreeSet<_>>()
            .len();
        largest = largest.max((count, diversity, m));
        diverse = diverse.max((diversity, count, m));
    }
    let mut best = shared.audited.lock().unwrap();
    best.checked += 1;
    if largest.0 == 0 {
        return;
    }
    let improve = (largest.0, largest.1) > (best.rows.count_ones(), best.distinct);
    let outputs = |m: usize| {
        enc.observed
            .iter()
            .zip(&all)
            .map(|((name, _), w)| (name.clone(), enc.geometry.position(w[m])))
            .collect()
    };
    if improve {
        d.outputs = outputs(largest.2);
        let mut cell = verify::to_rcell("candidate_maximum_rows", cfg.dim, net, &d);
        cell.expectations.clear();
        best.rows = largest.2 as u64;
        best.distinct = largest.1;
        best.rcell = Some(cell.to_string());
        tracing::info!(
            worker,
            rows = largest.0,
            distinct = largest.1,
            mask = largest.2,
            "maximum joint physical row set across movable observations on NBT replay"
        );
    }
    drop(best);
    d.outputs = outputs(diverse.2);
    d.functions.fill(None);
    super::port_functions::record_rows(net, &d, &settled, cfg, shared, worker, diverse.2 as u64);
}

#[cfg(test)]
mod tests {
    use super::Pin;
    #[test]
    fn observation_requires_one_pin_across_every_transition() {
        // One physical pin matches all three static bits. The transition from
        // row 0 to 2 makes it unsuitable for a set containing both.
        let p = Pin::new(7, 7, &[3, 7, 7], &[7, 7, 7], 3);
        let mut w = vec![usize::MAX; 8];
        let mut f = vec![false; 8];
        p.mark(9, &mut w, &mut f);
        assert_eq!(w[3], 9);
        assert_eq!(w[6], 9);
        assert_eq!(w[5], usize::MAX);
        assert_eq!(w[7], usize::MAX);
        let alternate = Pin::new(7, 5, &[5, 0, 5], &[7, 7, 7], 3);
        alternate.mark(13, &mut w, &mut f);
        assert_eq!(w[5], 13);
        assert_eq!(w[7], usize::MAX);
    }
}
