//! Reuse native deletion minimization to free space in an already proved prefix.
use super::*;

pub(super) fn compact(
    net: &NorNetlist,
    active: &BTreeSet<usize>,
    old: &ExactLayout,
    dir: &Path,
    millis: u64,
) -> eyre::Result<(Option<ExactLayout>, serde_json::Value)> {
    let work = subset(net, active);
    let mut cfg = budgeted_model(&work, old.dim, 1, Duration::from_millis(millis));
    cfg.tuning.direct_input_inverters = false;
    cfg.tuning.retain_removable_signals = true;
    cfg.tuning.checkpoint_phases = true;
    cfg.max_refinements = 2048;
    for (name, p) in &old.outputs {
        if old.cells.get(p) == Some(&CellKind::Solid) {
            cfg.solid_observations.insert(name.clone());
        }
    }
    seed_from_cone(&mut cfg, old.clone());
    let (result, stats) = ExactLocalPlacer::from_netlist(work).minimize_existing(old, &cfg)?;
    let mut report = serde_json::json!({"before":old.cells.len(),"vars":stats.variables,
        "clauses":stats.clauses,"solve_ms":stats.solve_time.as_millis(),"optimal_with_retained_signals_and_pins":stats.optimal});
    let ExactOutcome::Placed(w) = result else {
        report["status"] = "no_deletion_witness".into();
        return Ok((None, report));
    };
    let layout = ExactLayout::from_placement(old.dim, &w);
    if layout.cells.len() >= old.cells.len() {
        report["status"] = "no_reduction".into();
        return Ok((None, report));
    }
    let path = dir.join("deletion-candidate.rcell");
    std::fs::write(&path, layout.to_rcell("trimmed_native_cone").to_string())?;
    let (measured, confirmed) = match replay(net, &path) {
        Ok(value) => value,
        Err(error) => {
            report["status"] = "replay_rejected".into();
            report["reason"] = error.to_string().into();
            return Ok((None, report));
        }
    };
    if !active.is_subset(&confirmed) {
        report["status"] = "prior_signals_lost".into();
        return Ok((None, report));
    }
    std::fs::copy(&path, dir.join("trimmed-native-cone.rcell"))?;
    report["status"] = "verified_deletion".into();
    report["after"] = measured.cells.len().into();
    Ok((Some(measured), report))
}
