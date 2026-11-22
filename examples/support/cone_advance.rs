//! Certify one incomplete operand extension before solving its junction.
use serde_json::{Value, json};

use super::*;

fn distance(a: Position, b: Position) -> usize {
    a.0.abs_diff(b.0) + a.1.abs_diff(b.1) + a.2.abs_diff(b.2)
}

fn readable(
    cells: &BTreeMap<Position, CellKind>,
    signals: &BTreeMap<Position, u64>,
    f: u64,
) -> Vec<Position> {
    signals
        .iter()
        .filter_map(|(&p, &wave)| {
            (f == wave
                && matches!(
                    cells.get(&p),
                    Some(
                        CellKind::Torch(_)
                            | CellKind::Switch(_)
                            | CellKind::Repeater(_)
                            | CellKind::Dust
                    )
                ))
            .then_some(p)
        })
        .collect()
}

/// An observed solid can have the desired powered state but no readable
/// outgoing copy. Let the native model try to create its first genuine buffer.
fn operand_sites(
    cells: &BTreeMap<Position, CellKind>,
    signals: &BTreeMap<Position, u64>,
    wave: u64,
) -> (Vec<Position>, usize) {
    let active = readable(cells, signals, wave);
    if !active.is_empty() {
        return (active, 0);
    }
    let mounts = signals
        .iter()
        .filter_map(|(&p, &f)| (f == wave && cells.get(&p) == Some(&CellKind::Solid)).then_some(p))
        .collect();
    (mounts, 2)
}

pub(super) fn try_advance(
    net: &NorNetlist,
    live: &BTreeSet<usize>,
    functions: &[u64],
    goal: usize,
    cfg: &ExactPlacerConfig,
    report: &Value,
    dir: &Path,
    millis: u64,
    tried: &mut BTreeSet<(usize, u64, u64, usize)>,
) -> eyre::Result<Option<(ExactLayout, BTreeSet<usize>, Value)>> {
    if millis == 0 || live.contains(&goal) {
        return Ok(None);
    }
    let t = &cfg.tuning;
    let mut steps = report.as_array().cloned().unwrap_or_default();
    if std::env::var_os("WHOLE_GATE_CONE_BUFFER_MOUNTS").is_some() {
        for &i in &net.nets[goal].gate_inputs {
            let a = functions[i];
            let (sites, extra) = operand_sites(&t.starting_cells, &t.starting_wire_functions, a);
            if extra == 0 {
                continue;
            }
            for &j in &net.nets[goal].gate_inputs {
                if j == i {
                    continue;
                }
                for p in &sites {
                    steps.push(json!({"source":a,"target":functions[j],"end":[p.0,p.1,p.2],"solid_buffer":true}));
                }
            }
        }
    }
    let mut choices = Vec::new();
    for r in steps.iter().flat_map(|r| [r, &r["second_branch"]]) {
        let (Some(a), Some(b), Some(end)) = (
            r["source"].as_u64(),
            r["target"].as_u64(),
            serde_json::from_value::<[usize; 3]>(r["end"].clone()).ok(),
        ) else {
            continue;
        };
        let end = Position(end[0], end[1], end[2]);
        let (from, src_cost) = operand_sites(&t.starting_cells, &t.starting_wire_functions, a);
        let (to, dst_cost) = operand_sites(&t.starting_cells, &t.starting_wire_functions, b);
        let Some(old) = from
            .iter()
            .flat_map(|p| to.iter().map(move |q| distance(*p, *q)))
            .min()
        else {
            continue;
        };
        let approach = to.iter().map(|q| distance(end, *q)).min().unwrap();
        let old_cost = old + src_cost + dst_cost;
        if old + src_cost <= approach || tried.contains(&(goal, a, b, old_cost)) {
            continue;
        }
        if let Some(&id) = live.iter().find(|&&id| functions[id] == a) {
            choices.push((
                std::cmp::Reverse(old + src_cost - approach),
                a,
                b,
                old,
                old_cost,
                dst_cost,
                end,
                id,
                r["solid_buffer"].as_bool() == Some(true),
                to,
            ));
        }
    }
    let Some((_, a, b, old, old_cost, dst_cost, end, id, buffer, to)) = choices.into_iter().min()
    else {
        return Ok(None);
    };
    tried.insert((goal, a, b, old_cost));
    let mut stage = subset(net, live);
    if std::env::var_os("WHOLE_GATE_CONE_PUBLIC_ONLY").is_some() {
        stage
            .outputs
            .retain(|(name, _)| net.outputs.iter().any(|(port, _)| port == name));
    }
    let src = stage
        .nets
        .iter()
        .position(|n| n.name == net.nets[id].name)
        .unwrap();
    let mut observed = stage.nets[src].clone();
    let name = format!("continuation_of_{}", observed.name);
    observed.name = name.clone();
    observed.driver = NetDriver::Or;
    observed.gate_inputs = vec![src];
    stage.outputs.push((name.clone(), stage.nets.len()));
    stage.nets.push(observed);
    let mut branch = cfg.clone();
    if buffer {
        branch.fixed_cells.clear();
        branch.removable_cells.clear();
        branch.tuning.checkpoint_optional_kinds.clear();
        branch.tuning.device_phases.clear();
        branch.tuning.prefer_device_path = false;
        super::super::whole_cofactor::relay_path::scope_ends(
            &mut branch,
            &json!({"end":[end.0,end.1,end.2]}),
            2,
        );
        if branch.tuning.checkpoint_keep_outer {
            branch.tuning.checkpoint_optional_kinds = branch.removable_cells.clone();
        }
    }
    let sites = (0..cfg.dim.0)
        .flat_map(|x| {
            (0..cfg.dim.1).flat_map(move |y| (0..cfg.dim.2).map(move |z| Position(x, y, z)))
        })
        .filter(|p| {
            distance(*p, end) <= 2
                && to.iter().any(|q| distance(*p, *q) + dst_cost < old_cost)
                && branch.fixed_cells.get(p) != Some(&CellKind::Air)
                && branch.removable_cells.get(p) != Some(&CellKind::Solid)
        })
        .collect::<Vec<_>>();
    if sites.len() < 2 {
        return Ok(None);
    }
    branch
        .output_sites
        .retain(|name, _| stage.outputs.iter().any(|(n, _)| n == name));
    branch
        .solid_observations
        .retain(|name| stage.outputs.iter().any(|(n, _)| n == name));
    branch.required_torch_functions.retain(|f| {
        live.iter()
            .any(|&n| net.nets[n].driver == NetDriver::Gate && functions[n] == *f)
    });
    branch.output_sites.insert(name.clone(), sites.clone());
    let budget = Duration::from_millis(millis).min(cfg.time_limit.unwrap_or(Duration::MAX) / 2);
    branch.time_limit = Some(budget);
    branch.tuning.prefer_logical_order = Some(budget / 2);
    branch.tuning.audit_public_pins = false;
    branch.tuning.continuation_ports.clear();
    let (outcome, stats) = ExactLocalPlacer::from_netlist(stage).place(&branch)?;
    let ExactOutcome::Placed(witness) = outcome else {
        tracing::info!(
            source = a,
            target = b,
            old,
            sites = sites.len(),
            candidates = stats.full_sat_candidates,
            "incomplete operand advance found no verified model"
        );
        return Ok(None);
    };
    let layout = ExactLayout::from_placement(cfg.dim, &witness);
    let geometry = dir.join("native-operand-candidate.rcell");
    std::fs::write(
        &geometry,
        layout.to_rcell("native_operand_candidate").to_string(),
    )?;
    let (actual, active) = match replay_sources(net, &geometry, true) {
        Ok(value) => value,
        Err(error) => {
            tracing::info!(%error, "discarding an unstable operand advance");
            return Ok(None);
        }
    };
    let from = readable(&actual.cells, &actual.signals, a);
    let (to, remaining_tap_cost) = operand_sites(&actual.cells, &actual.signals, b);
    let after = from
        .iter()
        .flat_map(|p| to.iter().map(move |q| distance(*p, *q)))
        .min();
    if !live.is_subset(&active) || after.is_none_or(|d| d + remaining_tap_cost >= old_cost) {
        return Ok(None);
    }
    let path = dir.join("measured-operand-candidate.rcell");
    std::fs::write(
        &path,
        actual.to_rcell("verified_operand_advance").to_string(),
    )?;
    let (verified, stable) = match replay(net, &path) {
        Ok(value) if active == value.1 => value,
        _ => return Ok(None),
    };
    std::fs::copy(&path, dir.join("verified-operand-advance.rcell"))?;
    let entry = json!({"source":net.nets[goal].name,"status":"verified_native_operand_advance",
        "operand_function":a,"toward_function":b,"prior_distance":old,"measured_distance":after,
        "prior_tap_cost":old_cost - old,"remaining_tap_cost":remaining_tap_cost,"solid_buffer":buffer,
        "candidate_sites":sites.len(),"vars":stats.variables,"clauses":stats.clauses,"candidates":stats.full_sat_candidates,
        "solve_ms":stats.solve_time.as_millis(),"blocks":actual.cells.len(),
        "given_signals":cfg.given_signals.len(),"fixed_nonempty_cells":cfg.fixed_cells.values().filter(|&&k|k!=CellKind::Air).count()});
    Ok(Some((verified, stable, entry)))
}
