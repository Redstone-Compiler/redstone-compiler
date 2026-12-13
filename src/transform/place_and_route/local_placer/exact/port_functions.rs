//! Existential output choices for partially specified truth tables.
use super::encode::Encoding;
use super::{NetDriver, NorNetlist, SatSolver};

/// Primary inputs whose two cofactors differ. Rows use the same bit order
/// as the placer. Includes the highest input bit of a 64-row table.
pub(super) fn input_support(function: u64, cases: usize) -> u64 {
    debug_assert!(cases.is_power_of_two() && cases <= 64);
    (0..cases.ilog2()).fold(0, |bits, input| {
        let flip = 1usize << input;
        let differs =
            (0..cases).any(|row| ((function >> row) ^ (function >> (row ^ flip))) & 1 != 0);
        bits | (u64::from(differs) << input)
    })
}

/// Approximate the logic needed for a partially specified display, using
/// implicants on the public input bits. This only orders SAT assumptions.
pub(super) struct RowCost {
    cubes: Vec<(u64, usize)>,
    outputs: Vec<u64>,
}

impl RowCost {
    pub(super) fn new(cases: usize, outputs: Vec<u64>) -> Self {
        let full = u64::MAX >> (64 - cases);
        let mut cubes = vec![(full, 1)];
        for b in 0..cases.ilog2() {
            let on = (0..cases)
                .filter(|r| r & (1 << b) != 0)
                .fold(0, |f, r| f | 1 << r);
            let children = cubes
                .iter()
                .flat_map(|&(c, cost)| [(c & on, cost + 1), (c & !on, cost + 1)])
                .collect::<Vec<_>>();
            cubes.extend(children);
        }
        Self { cubes, outputs }
    }

    pub(super) fn estimate(&self, rows: u64) -> usize {
        let signatures = self
            .outputs
            .iter()
            .map(|f| f & rows)
            .filter(|&f| f != 0 && f != rows)
            .collect::<std::collections::BTreeSet<_>>();
        let mut total = 0;
        for target in signatures {
            // A term can cover any subset of the selected one's rows, provided
            // that it is false on every selected zero. Other rows are don't-care.
            let zeros = rows & !target;
            let mut uncovered = target;
            while uncovered != 0 {
                let &(term, cost) = self
                    .cubes
                    .iter()
                    .filter(|(term, _)| term & zeros == 0 && term & uncovered != 0)
                    .max_by_key(|(term, cost)| {
                        (
                            (term & uncovered).count_ones() as usize * 256 / cost,
                            std::cmp::Reverse(*cost),
                        )
                    })
                    .expect("the minterm of any uncovered row is admissible");
                uncovered &= !term;
                total += cost;
            }
        }
        total
    }
}

#[test]
fn projected_cube_estimate_recognizes_single_wire_before_xor() {
    let wire = RowCost::new(4, vec![0b1010]);
    let xor = RowCost::new(4, vec![0b0110]);
    assert_eq!(wire.estimate(0b1111), 2);
    assert_eq!(xor.estimate(0b1111), 6);
    assert_eq!(xor.estimate(0b0011), 2);
    assert_eq!(xor.estimate(0b0110), 0);
}

/// Compile temporary equalities of named output sites. When both ports read
/// the same required bits in the same physical domain, replacing the second
/// selector with the first preserves every required observation. A later row
/// that distinguishes the targets uses neither the equality nor its guard.
#[derive(Default)]
pub(super) struct PortSharing {
    guards: std::collections::BTreeMap<(usize, usize), i32>,
}

impl PortSharing {
    pub(super) fn equivalent(enc: &Encoding, a: usize, b: usize, mask: u64) -> bool {
        let pa = &enc.port_waveforms[a];
        let pb = &enc.port_waveforms[b];
        (pa.target ^ pb.target) & mask == 0 && pa.admissible == pb.admissible
    }

    pub(super) fn stage(
        &mut self,
        enc: &Encoding,
        solver: &mut SatSolver,
        aux: &mut super::acyclic::AuxVars,
        wanted: &[u64],
    ) -> Vec<i32> {
        let mut guards = Vec::new();
        for (b, &rows) in wanted.iter().enumerate() {
            if let Some(a) =
                (0..b).find(|&a| wanted[a] == rows && Self::equivalent(enc, a, b, rows))
            {
                let guard = *self.guards.entry((a, b)).or_insert_with(|| {
                    let guard = aux.fresh();
                    // Both selectors already choose exactly one site in this domain.
                    for ((i, left), (j, right)) in enc.port_waveforms[a]
                        .sites
                        .iter()
                        .zip(&enc.port_waveforms[b].sites)
                    {
                        debug_assert_eq!(i, j);
                        solver.add_clause(&[-guard, -*left, *right]);
                    }
                    guard
                });
                guards.push(guard);
            }
        }
        guards
    }
}

/// Select one physical observation, then read all of its native truth bits.
/// Only activated row/port tests require agreement with the public target.
pub(super) fn encode_waveform(
    p: &mut rsdsl::Program,
    enc: &Encoding,
    admissible: &[(usize, i32)],
    gates: &[i32],
    target: u64,
    support: u64,
    tuning: &super::ExactTuning,
) -> super::encode::PortWaveform {
    use rsdsl::formula::ClauseSink;
    let values = (0..enc.cases).map(|_| p.fresh()).collect::<Vec<_>>();
    let mut sites = Vec::new();
    for &(cell, kind) in admissible {
        if kind == -1 {
            continue;
        }
        let choice = p.fresh();
        p.add_clause(&[-choice, kind], "선택한 출력 지점은 관측할 수 있는 블록");
        for (&bit, &physical) in values.iter().zip(&enc.values[cell]) {
            p.add_clause(
                &[-choice, -bit, physical],
                "출력 파형의 켜진 비트는 선택 위치에서 읽음",
            );
            p.add_clause(
                &[-choice, bit, -physical],
                "출력 파형의 꺼진 비트는 선택 위치에서 읽음",
            );
        }
        sites.push((cell, choice));
    }
    let choices = sites.iter().map(|&(_, s)| s).collect::<Vec<_>>();
    p.add_clause(&choices, "출력마다 하나의 물리적 위치를 선택");
    if let Some(&two) = rsdsl::formula::totalizer(p, &choices, 1).get(1) {
        p.add_clause(&[-two], "한 출력은 하나의 위치만 읽음");
    }
    let mut errors = Vec::new();
    for (row, (&gate, &bit)) in gates.iter().zip(&values).enumerate() {
        let expected = if target & (1 << row) != 0 { bit } else { -bit };
        p.add_clause(&[-gate, expected], "활성화된 출력 비트가 목표와 일치");
        errors.push(-expected);
    }
    if let Some(n) = tuning.port_error_limit.filter(|&n| n < errors.len()) {
        let count = rsdsl::formula::totalizer(p, &errors, n);
        p.add_clause(&[-count[n]], "허용 오차 이내의 출력 파형");
    }
    let different = |p: &mut rsdsl::Program, a: i32, b: i32| {
        let rise = p.all_literal(&[-a, b]);
        let fall = p.all_literal(&[a, -b]);
        p.any_literal(&[rise, fall])
    };
    for input in 0..enc.cases.ilog2() {
        if support & (1 << input) != 0 {
            let flip = 1 << input;
            let pairs = (0..enc.cases)
                .filter(|r| r & flip == 0)
                .map(|r| different(p, values[r], values[r | flip]))
                .collect::<Vec<_>>();
            p.add_clause(&pairs, "필요한 입력에 대해 적어도 한 전환에서 출력이 바뀜");
        }
    }
    if tuning.distinct_port_functions {
        for prior in enc.port_waveforms.iter().filter(|o| o.target != target) {
            let difference = values
                .iter()
                .zip(&prior.values)
                .map(|(&a, &b)| different(p, a, b))
                .collect::<Vec<_>>();
            p.add_clause(&difference, "서로 다른 목표 출력에는 서로 다른 파형이 필요");
        }
    }
    super::encode::PortWaveform {
        target,
        values,
        sites,
        gates: gates.to_vec(),
        admissible: admissible.to_vec(),
    }
}

/// Eliminate output-site choices on this particular SAT geometry. Two sites
/// with the same signal are interchangeable for the static row constraints.
/// Prefer a joint mask of agreeing rows; the simulator checks the actual sites.
pub(super) fn projected_outputs(
    enc: &Encoding,
    solver: &SatSolver,
    active: u64,
) -> Vec<(String, crate::world::position::Position)> {
    if !enc.port_waveforms.is_empty() {
        return enc
            .projected_ports
            .iter()
            .zip(&enc.port_waveforms)
            .map(|((name, _), wave)| {
                let &(cell, _) = wave
                    .sites
                    .iter()
                    .find(|(_, l)| solver.value(*l))
                    .expect("selected physical port");
                (name.clone(), enc.geometry.position(cell))
            })
            .collect();
    }
    let mut masks = vec![u64::MAX >> (64 - enc.cases)];
    for (_, options) in &enc.projected_ports {
        let mut next = std::collections::BTreeSet::new();
        for option in options.iter().filter(|o| solver.value(o.eligible)) {
            for m in &masks {
                next.insert(*m & option.agreement);
            }
        }
        let mut ordered = next.into_iter().collect::<Vec<_>>();
        ordered.sort_unstable_by_key(|m| std::cmp::Reverse(m.count_ones()));
        masks.clear();
        for m in ordered {
            if !masks.iter().any(|&s| m & !s == 0) {
                masks.push(m);
            }
            // This cap affects only which partial observation is simulated.
            // All choices remain in the SAT formula.
            if masks.len() >= 256 {
                break;
            }
        }
    }
    let best = masks
        .into_iter()
        .max_by_key(|m| m.count_ones())
        .expect("port obligations satisfied");
    debug_assert_eq!(best & active, active);
    enc.projected_ports
        .iter()
        .map(|(name, options)| {
            let o = options
                .iter()
                .filter(|o| solver.value(o.eligible) && best & !o.agreement == 0)
                .max_by_key(|o| o.agreement.count_ones())
                .unwrap();
            let &(c, _) = o.sites.iter().find(|(_, l)| solver.value(*l)).unwrap();
            (name.clone(), enc.geometry.position(c))
        })
        .collect()
}

/// Before electrical refinement two physically different wires can claim
/// one SAT label. Choose among all SAT-admissible points using real settled
/// values; the caller checks all ordered transitions at the chosen points.
pub(super) fn choose_simulated_sites(
    enc: &Encoding,
    solver: &SatSolver,
    netlist: &NorNetlist,
    decoded: &mut super::verify::Decoded,
    world: &crate::world::World3D,
    tuning: &super::ExactTuning,
    rows: &[u64],
) -> super::port_replay::PortReplay {
    let mut replay = super::port_replay::PortReplay::new(enc, netlist, decoded, world, tuning);
    let valid = replay.valid;
    let decoded = &mut decoded.physical;
    if !enc.port_waveforms.is_empty() {
        let constrained = tuning.distinct_port_functions
            || tuning.project_port_support
            || tuning.port_error_limit.is_some();
        for (((name, _), wave), &required) in enc
            .projected_ports
            .iter()
            .zip(&enc.port_waveforms)
            .zip(rows)
        {
            let Some(port) = decoded.outputs.iter_mut().find(|(n, _)| n == name) else {
                continue;
            };
            let original = enc.geometry.index(port.1);
            let active = wave
                .gates
                .iter()
                .enumerate()
                .fold(required, |mask, (r, &lit)| {
                    mask | (u64::from(solver.value(lit)) << r)
                });
            let selected_value = decoded.functions[original];
            // With a whole-waveform policy, retain exactly the SAT-assigned
            // waveform. Otherwise only bits actually gated in SAT matter.
            let mut candidates = wave
                .admissible
                .iter()
                .filter_map(|&(cell, kind)| {
                    if !solver.value(kind) {
                        return None;
                    }
                    let signal = decoded.functions[cell]?;
                    if (signal ^ wave.target) & active != 0
                        || (constrained && Some(signal) != selected_value)
                    {
                        return None;
                    }
                    let errors = (replay.measured[cell] ^ wave.target) & valid;
                    (required & !valid == 0 && errors & required == 0).then_some((
                        errors.count_ones(),
                        cell != original,
                        cell,
                    ))
                })
                .collect::<Vec<_>>();
            candidates.sort_unstable();
            for (_, _, cell) in candidates {
                if cell == original {
                    break;
                }
                let pos = enc.geometry.position(cell);
                if replay.accepts(cell, wave.target, required) {
                    port.1 = pos;
                    break;
                }
            }
        }
        return replay;
    }
    for ((name, options), &required) in enc.projected_ports.iter().zip(rows) {
        let target = decoded.observed.iter().find(|(n, _)| n == name).unwrap().1;
        let candidates = options
            .iter()
            .filter(|o| solver.value(o.eligible))
            .flat_map(|o| &o.sites);
        if let Some(&(c, _)) =
            candidates
                .filter(|(_, lit)| solver.value(*lit))
                .min_by_key(|(c, _)| {
                    let diff = (target ^ replay.measured[*c]) & valid;
                    ((diff & required).count_ones(), diff.count_ones())
                })
        {
            decoded
                .outputs
                .iter_mut()
                .find(|(n, _)| n == name)
                .unwrap()
                .1 = enc.geometry.position(c);
        }
    }
    replay
}

/// A rejected tentative port labeling can still contain better physical taps.
/// Keep a checkpoint only after every old and newly claimed transition passes.
pub(super) fn record_measured_extension(
    enc: &Encoding,
    solver: &SatSolver,
    net: &NorNetlist,
    d: &super::verify::Decoded,
    world: &crate::world::World3D,
    cfg: &super::ExactPlacerConfig,
    shared: &super::WorkerShared,
    worker: usize,
    old: u64,
    row: usize,
    measurements: &mut super::port_replay::PortReplay,
) -> Option<(super::verify::Decoded, u64)> {
    let extended = old | (1 << row);
    if !cfg.tuning.audit_public_pins
        || cfg.tuning.next_port_row != Some(row)
        || measurements.valid & extended != extended
        || enc.port_waveforms.is_empty()
        || cfg.tuning.distinct_port_functions
        || cfg.tuning.project_port_support
        || cfg.tuning.port_error_limit.is_some()
        || !cfg.driving_outputs.is_empty()
    {
        return None;
    }
    let candidates = enc
        .port_waveforms
        .iter()
        .map(|wave| {
            let mut sites = wave
                .admissible
                .iter()
                .filter_map(|&(cell, kind)| {
                    let errors = measurements.measured[cell] ^ wave.target;
                    (solver.value(kind) && errors & old == 0).then_some((
                        errors & (1 << row) != 0,
                        (errors & measurements.valid).count_ones(),
                        cell,
                    ))
                })
                .collect::<Vec<_>>();
            sites.sort_unstable();
            sites
        })
        .collect::<Vec<_>>();
    let threshold = cfg
        .tuning
        .next_row_matching_ports
        .len()
        .max(shared.simulated_cases.lock().unwrap().2);
    let potential = candidates
        .iter()
        .filter(|s| s.first().is_some_and(|v| !v.0))
        .count();
    if potential <= threshold || candidates.iter().any(Vec::is_empty) {
        return None;
    }
    let mut certified = Vec::new();
    let mut enlarged = 0;
    for (((name, _), wave), sites) in enc
        .projected_ports
        .iter()
        .zip(&enc.port_waveforms)
        .zip(candidates)
    {
        let mut selected = None;
        for (try_new, check) in [(true, extended), (false, old)] {
            for &(missing, _, cell) in &sites {
                if try_new && missing {
                    continue;
                }
                let pos = enc.geometry.position(cell);
                if measurements.accepts(cell, wave.target, check) {
                    selected = Some(pos);
                    enlarged += usize::from(try_new);
                    break;
                }
            }
            if selected.is_some() {
                break;
            }
        }
        let Some(pos) = selected else {
            return None;
        };
        certified.push((name.clone(), pos));
    }
    if enlarged > threshold {
        let mut physical = d.clone();
        physical.outputs = certified;
        let matched = record_rows(net, &physical, world, cfg, shared, worker, old);
        if matched & (1 << row) != 0 {
            return Some((physical, matched));
        }
    }
    None
}

/// Original logical cones can supply many different approximate public
/// functions. For a NOR its complement is already on the support, so it
/// needs the operands' torches but no extra inverter.
pub(super) fn source_recipes(netlist: &NorNetlist, enc: &Encoding) -> Vec<Option<u128>> {
    if enc.classes.len() > 128 {
        return Vec::new();
    }
    let full = u64::MAX >> (64 - enc.cases);
    let values = netlist.net_values();
    let mut costs = vec![None; enc.classes.len()];
    let mut gates = vec![None; netlist.nets.len()];
    for n in netlist.topological_order() {
        let f = values[n]
            .iter()
            .enumerate()
            .fold(0u64, |a, (i, &v)| a | (u64::from(v) << i));
        let Some(k) = enc.classes.iter().position(|c| c.function == f) else {
            continue;
        };
        let Some(parents) = netlist.nets[n]
            .gate_inputs
            .iter()
            .try_fold(0u128, |s, &i| gates[i].map(|g| s | g))
        else {
            continue;
        };
        let inverted = netlist.nets[n].driver == NetDriver::Gate;
        let complete = if inverted {
            parents | (1u128 << k)
        } else {
            parents
        };
        gates[n] = Some(complete);
        let mut insert = |k: usize, v: u128| {
            if costs[k].is_none_or(|old: u128| v.count_ones() < old.count_ones()) {
                costs[k] = Some(v);
            }
        };
        insert(k, complete);
        if let Some(j) = enc.classes.iter().position(|c| c.function == full ^ f) {
            insert(
                j,
                if inverted {
                    parents
                } else {
                    parents | (1u128 << j)
                },
            );
        }
    }
    costs
}

/// A small joint set of logical source gates for all ports on the active
/// rows. Only a temporary assumption uses this heuristic; the exact problem
/// includes every possible source after it is released.
pub(super) fn preferred_sources(
    enc: &Encoding,
    recipes: &[Option<u128>],
    rows: &[u64],
    distinct: bool,
) -> Option<u128> {
    if recipes.is_empty() {
        return None;
    }
    if distinct {
        // The cheapest recipe for each port independently can reuse the
        // same function seven times. Keep the used classes in the beam so
        // this temporary preference is compatible with distinct matching.
        let mut beam = vec![(0u128, 0u128)];
        for ((_, options), &rows) in enc.projected_ports.iter().zip(rows) {
            let mut next = std::collections::BTreeSet::new();
            for (k, (o, recipe)) in options.iter().zip(recipes).enumerate() {
                if o.eligible == -1 || rows & !o.agreement != 0 {
                    continue;
                }
                if let Some(recipe) = recipe {
                    for &(gates, used) in &beam {
                        let bit = 1u128 << k;
                        if used & bit == 0 {
                            next.insert((gates | recipe, used | bit));
                        }
                    }
                }
            }
            beam = next.into_iter().collect();
            beam.sort_unstable_by_key(|&(gates, used)| (gates.count_ones(), gates, used));
            beam.truncate(256);
        }
        return beam.first().map(|x| x.0);
    }
    let mut frontier = vec![0];
    for ((_, options), &rows) in enc.projected_ports.iter().zip(rows) {
        let mut candidates = std::collections::BTreeSet::new();
        for (o, r) in options.iter().zip(recipes) {
            if o.eligible == -1 || rows & !o.agreement != 0 {
                continue;
            }
            if let Some(gates) = r {
                candidates.extend(frontier.iter().map(|s| s | gates));
            }
        }
        let mut ordered = candidates.into_iter().collect::<Vec<u128>>();
        ordered.sort_unstable_by_key(|n| n.count_ones());
        frontier.clear();
        for mask in ordered {
            if !frontier.iter().any(|s| s & !mask == 0) {
                frontier.push(mask);
            }
            if frontier.len() == 256 {
                break;
            }
        }
    }
    frontier.into_iter().min_by_key(|m| m.count_ones())
}

pub(super) fn record_rows(
    netlist: &NorNetlist,
    decoded: &super::verify::Decoded,
    world: &crate::world::World3D,
    config: &super::ExactPlacerConfig,
    shared: &super::WorkerShared,
    worker: usize,
    verified: u64,
) -> u64 {
    let matched =
        super::verify::matching_public_rows(netlist, decoded, world, &config.tuning, verified);
    let exact = decoded
        .outputs
        .iter()
        .filter(|(name, p)| {
            let actual = decoded.functions[p.index(&config.dim).0];
            decoded
                .observed
                .iter()
                .any(|(n, f)| n == name && actual == Some(*f))
        })
        .cloned()
        .collect::<Vec<_>>();
    if exact.len() > shared.complete_segments.lock().unwrap().0.len() {
        let mut probe = decoded.clone();
        probe.outputs = exact;
        if super::verify::verify_combinational_rows(
            netlist,
            &probe,
            world,
            &config.tuning,
            u64::MAX,
        )
        .is_ok()
        {
            let mut best = shared.complete_segments.lock().unwrap();
            if probe.outputs.len() > best.0.len() {
                let mut witness =
                    super::verify::to_rcell("partial_segments", config.dim, netlist, decoded);
                witness.expectations.clear();
                *best = (
                    probe.outputs.iter().map(|(n, _)| n.clone()).collect(),
                    Some(witness.to_string()),
                );
                tracing::info!(worker,ports=?best.0,"simulated complete segment functions on all inputs and transitions");
            }
        }
    }
    // When two circuits pass the same number of display rows, preserve a
    // verified repair of one more segment as a checkpoint for the next run.
    let next_bits = config
        .tuning
        .next_port_row
        .filter(|_| matched != 0)
        .map_or(0, |row| {
            let physical = crate::world::World::from(world);
            let Ok(sim) =
                super::verify::settle_case(&physical, netlist, decoded, row, &config.tuning)
            else {
                return 0;
            };
            let mut probe = decoded.clone();
            probe.functions.fill(None);
            probe.outputs.retain(|(name, pos)| {
                decoded.observed.iter().any(|(n, f)| {
                    n == name && sim.world()[*pos].kind.is_powered() == (f & (1 << row) != 0)
                })
            });
            let checked = matched | (1 << row);
            if super::verify::verify_combinational_rows(
                netlist,
                &probe,
                world,
                &config.tuning,
                checked,
            )
            .is_ok()
            {
                probe.outputs.len()
            } else {
                let candidates = std::mem::take(&mut probe.outputs);
                candidates
                    .into_iter()
                    .filter(|(name, pos)| {
                        probe.outputs = vec![(name.clone(), *pos)];
                        super::verify::verify_combinational_rows(
                            netlist,
                            &probe,
                            world,
                            &config.tuning,
                            checked,
                        )
                        .is_ok()
                    })
                    .count()
            }
        });
    let mut best = shared.simulated_cases.lock().unwrap();
    let score = |mask: u64| {
        let signatures = (0..64)
            .filter(|k| mask & (1 << k) != 0)
            .map(|k| {
                decoded
                    .observed
                    .iter()
                    .map(|(_, f)| f & (1 << k) != 0)
                    .collect::<Vec<_>>()
            })
            .collect::<std::collections::BTreeSet<_>>();
        // Repeated blank display rows do not exercise a new output pattern.
        // Prefer witnesses that preserve a wider variety of behavior.
        (signatures.len(), mask.count_ones())
    };
    if (score(matched), next_bits) > (score(best.0), best.2) {
        let mut witness =
            super::verify::to_rcell("partial_truth_rows", config.dim, netlist, decoded);
        witness.expectations.clear();
        *best = (matched, Some(witness.to_string()), next_bits);
        tracing::info!(
            worker,
            matched,
            rows = matched.count_ones(),
            next_bits,
            "verified public outputs and transitions on additional simulator rows"
        );
    }
    matched
}

/// A hitting set of differences between targets and rival signal classes.
/// On a fully modeled truth function, matching these rows forces equality
/// on *all* rows. For up to 16 rows enumerate all masks and minimize size;
/// the seed only chooses between equally short sufficient sets.
pub(super) fn distinguishing_rows(
    cases: usize,
    agreements: impl Iterator<Item = u64>,
    seed: u32,
) -> u64 {
    let full = u64::MAX >> (64 - cases);
    let mut diff = agreements
        .map(|a| full & !a)
        .filter(|&m| m != 0)
        .collect::<Vec<_>>();
    diff.sort_unstable_by_key(|m| m.count_ones());
    let mut minimal = Vec::new();
    for d in diff {
        if !minimal.iter().any(|&s| s & !d == 0) {
            minimal.push(d);
        }
    }
    if cases <= 16 {
        let mut best = vec![full];
        let mut size = cases as u32;
        for m in 0..=full {
            if m.count_ones() > size || !minimal.iter().all(|d| m & d != 0) {
                continue;
            }
            if m.count_ones() < size {
                best.clear();
                size = m.count_ones();
            }
            if best.last() != Some(&m) {
                best.push(m);
            }
        }
        return best[seed as usize % best.len()];
    }
    let mut mask = 0u64;
    while !minimal.is_empty() {
        let r = (0..cases)
            .max_by_key(|&i| minimal.iter().filter(|d| *d & (1 << i) != 0).count())
            .unwrap();
        mask |= 1 << r;
        minimal.retain(|d| d & mask == 0);
    }
    mask
}

#[test]
fn basis_rows_distinguish_every_rival_and_have_minimum_size() {
    for seed in 0..4 {
        let candidates = [0b1111, 0b1100, 0b0011, 0b1010];
        let mask = distinguishing_rows(4, candidates.iter().copied(), seed);
        assert_eq!(mask.count_ones(), 2);
        assert!(candidates
            .iter()
            .filter(|&&m| m != 15)
            .all(|m| mask & !m != 0));
    }
    assert_eq!(
        distinguishing_rows(64, [u64::MAX ^ (1 << 63), u64::MAX].into_iter(), 0),
        1 << 63
    );
}

#[test]
fn input_support_distinguishes_placeholders_from_full_decoder_signals() {
    assert_eq!(input_support(0, 1), 0);
    assert_eq!(input_support(0xaaaa, 16), 1);
    assert_eq!(input_support(0x5555, 16), 1);
    assert_eq!(input_support(0x7777, 16), 3);
    assert_eq!(input_support(0x03fb, 16), 15);
    assert_eq!(input_support(0xffff_ffff_0000_0000, 64), 32);
}
