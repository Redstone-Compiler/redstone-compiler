//! Reversible starting assumptions for the normal whole-decoder solve.
use serde_json::{Value, json};

use super::*;

pub(super) fn guide(
    net: &NorNetlist,
    live: &BTreeSet<usize>,
    functions: &[u64],
    cfg: &mut ExactPlacerConfig,
    limits: &str,
) -> eyre::Result<Value> {
    let missing = net
        .outputs
        .iter()
        .filter(|(_, n)| !live.contains(n))
        .collect::<Vec<_>>();
    if missing.len() > 2 {
        return Ok(json!({"missing_outputs":missing.len()}));
    }
    let mut best = None;
    let phases = &cfg.tuning.starting_wire_functions;
    let watched = net
        .outputs
        .iter()
        .filter(|(_, n)| live.contains(n))
        .filter_map(|(_, n)| {
            let wave = functions[*n];
            phases.iter().find_map(|(&p, &f)| {
                (f == wave
                    && matches!(
                        cfg.tuning.starting_cells.get(&p),
                        Some(CellKind::Dust | CellKind::Torch(_) | CellKind::Repeater(_))
                    ))
                .then_some((p, f, 0xffff))
            })
        })
        .collect::<Vec<_>>();
    for (name, n) in &missing {
        let wave = functions[*n];
        let mounted = if net.nets[*n].driver == NetDriver::Gate {
            wave ^ 0xffff
        } else {
            wave
        };
        for request in cone_operands::requests(cfg, mounted, 0, limits)? {
            let mut trial = cfg.clone();
            let evidence = super::super::whole_cofactor::relay_path::propose_preserving(
                &mut trial, &request, &watched,
            )?;
            if trial.tuning.device_phases.is_empty() {
                continue;
            }
            let score = (
                !evidence["contact"].is_null() || !evidence["second_branch"]["contact"].is_null(),
                std::cmp::Reverse(evidence["end_distance"].as_u64().unwrap_or(u64::MAX)),
            );
            if best
                .as_ref()
                .is_none_or(|(stored, _, _, _)| score > *stored)
            {
                best = Some((score, name.to_string(), trial, evidence));
            }
        }
    }
    if let Some((_, name, mut trial, evidence)) = best {
        cfg.tuning.device_phases = trial.tuning.device_phases.clone();
        cfg.tuning.prefer_device_path = trial.tuning.prefer_device_path;
        let centers =
            super::super::whole_cofactor::relay_path::scope_ends(&mut trial, &evidence, 2);
        cfg.tuning
            .checkpoint_optional_kinds
            .extend(trial.fixed_cells);
        cfg.tuning
            .checkpoint_optional_kinds
            .extend(trial.removable_cells);
        return Ok(
            json!({"missing_outputs":missing.len(),"first_output":name,"endpoint_centers":centers,
            "optional_cells":cfg.tuning.checkpoint_optional_kinds.len(),"incomplete_operand":evidence}),
        );
    }
    // A fully computed function can still need a readable public endpoint.
    // Try editable neighborhoods around its genuine, remeasured physical taps.
    let anchors = missing
        .iter()
        .flat_map(|(_, n)| {
            cfg.tuning
                .starting_wire_functions
                .iter()
                .filter_map(|(&p, &wave)| (wave == functions[*n]).then_some(p))
        })
        .collect::<Vec<_>>();
    if missing.is_empty() || !anchors.is_empty() {
        for z in 0..cfg.dim.2 {
            for y in 0..cfg.dim.1 {
                for x in 0..cfg.dim.0 {
                    let p = Position(x, y, z);
                    if anchors
                        .iter()
                        .any(|q| p.0.abs_diff(q.0) + p.1.abs_diff(q.1) + p.2.abs_diff(q.2) <= 2)
                    {
                        continue;
                    }
                    let k = cfg
                        .tuning
                        .starting_cells
                        .get(&p)
                        .copied()
                        .unwrap_or(CellKind::Air);
                    if !matches!(k, CellKind::Switch(_)) {
                        cfg.tuning.checkpoint_optional_kinds.insert(p, k);
                    }
                }
            }
        }
    }
    Ok(
        json!({"missing_outputs":missing.len(),"measured_taps":anchors.len(),"optional_cells":cfg.tuning.checkpoint_optional_kinds.len()}),
    )
}
