//! Incremental exact placement in one shared 3D box. Existing signal sites are
//! retained in the interior; no transport to a moving frontier or NOR templates.
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use eyre::{ensure, ContextCompat};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::nbt::ToNBT;
use redstone_compiler::transform::place_and_route::local_placer::exact::{
    CellKind, ExactLayout, ExactLocalPlacer, ExactOutcome, ExactPlacement, ExactPlacerConfig,
    NetDriver,
};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};

#[path = "support/decoder_verify.rs"]
mod decoder_verify;

const CONTINUATION_RULES: &str = r#"
@internal
def OpenRay[c: Cell, d: Dir4] :=
    has(step(c,d)) and has(step(step(c,d),d))
    and Kind[step(c,d)] is Air
    and Kind[step(step(c,d),d)] is Air
    and Kind[step(step(c,d),Down)] is Solid
    and Kind[step(step(step(c,d),d),Down)] is Solid
    and all(Kind[step(step(c,d),p)] is Air
            and Kind[step(step(step(c,d),d),p)] is Air
            for p: Dir4 where p != d and p != opposite(d));
rule "리피터 한 칸을 안전하게 잇는 여유 공간" {
    forall o: Output, c: Cell where output_site(o,c) {
        if any(output_class(o,k) and future_signal(k) for k: Class) {
            require Observe[o,c] -> any(OpenRay[c,d]
                and (Kind[c] is Torch(_) or Kind[c] is Repeater(opposite(d))) for d: Dir4);
        }
    }
}
"#;

fn main() -> eyre::Result<()> {
    tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::INFO)
        .try_init()
        .ok();
    let directory = PathBuf::from(
        std::env::args()
            .nth(1)
            .context("fresh output directory required")?,
    );
    std::fs::create_dir_all(&directory)?;
    ensure!(
        !directory.join("report.json").exists(),
        "use a fresh directory"
    );
    let number = |name: &str, default: usize| -> eyre::Result<usize> {
        Ok(std::env::var(name)
            .ok()
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let dim = DimSize(
        number("SHARED_WIDTH", 10)?,
        number("SHARED_LENGTH", 10)?,
        number("SHARED_HEIGHT", 6)?,
    );
    ensure!(
        dim.0 >= 9 && dim.1 >= 3 && dim.2 >= 3,
        "box too small for input bank"
    );
    let seconds = number("SHARED_SECONDS", 20)?;
    let workers = number("SHARED_WORKERS", 8)?;
    let delete_seconds = number("SHARED_DELETE_SECONDS", 2)?;
    let margin = number("SHARED_MARGIN", 2)?;
    let case_ranks = number("SHARED_CASE_RANKS", 8)?;
    let rewrite = std::env::var("SHARED_REWRITE").as_deref() == Ok("1");
    let one_torch = std::env::var("SHARED_ONE_TORCH").as_deref() == Ok("1");
    let ports = std::env::var("SHARED_PORTS").as_deref() == Ok("1");
    let spines = std::env::var("SHARED_SPINES").as_deref() == Ok("1");
    ensure!(
        !spines || dim.0 >= 12,
        "four spaced input spines need width >= 12"
    );
    ensure!(
        !one_torch || !rewrite,
        "one-torch steps require retaining old torches"
    );
    let anchor = std::env::var("SHARED_ANCHOR")
        .ok()
        .map(|value| -> eyre::Result<Position> {
            let coordinates = value
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<usize>, _>>()?;
            ensure!(coordinates.len() == 3, "anchor must be x,y,z");
            let p = Position(coordinates[0], coordinates[1], coordinates[2]);
            ensure!(
                dim.bound_on(p) && p.1 > 0,
                "anchor must have a support toward y-"
            );
            Ok(p)
        })
        .transpose()?;
    let budgets = std::env::var("SHARED_BUDGETS")
        .unwrap_or("4,8,16,32".into())
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    let source = format!(
        "{}\n{}",
        include_str!("../test/alu_display/bcd_to_7seg_minimized.v"),
        include_str!("../test/alu_display/bcd_digit_to_7seg.v")
    );
    let logical = LogicalDesign::from_verilog_source(&source)?;
    let graph = logical.lower_flat_logic_graph()?;
    let original = ExactLocalPlacer::new(&graph)?;
    let mut netlist = original.netlist().flatten_positive_logic()?;
    let fanin = number("SHARED_MAX_FANIN", 0)?;
    if fanin > 0 {
        netlist = netlist.chain_wide_gates(fanin)?;
    }
    let placer = ExactLocalPlacer::from_netlist(netlist);
    let netlist = placer.netlist();
    let values = netlist.net_values();
    let functions = values
        .iter()
        .map(|v| {
            v.iter()
                .enumerate()
                .fold(0u64, |f, (c, &on)| f | (u64::from(on) << c))
        })
        .collect::<Vec<_>>();
    for (name, net) in &netlist.outputs {
        let bit: usize = name.strip_prefix("seg_").context("segment name")?.parse()?;
        for case in 0..16 {
            ensure!(
                values[*net][case] == (decoder_verify::MASKS[case] & (1 << bit) != 0),
                "RTL oracle mismatch"
            );
        }
    }
    std::fs::write(directory.join("source.v"), source)?;
    std::fs::write(directory.join("netlist.nor"), netlist.to_text())?;
    let order = netlist
        .topological_order()
        .into_iter()
        .filter(|&n| matches!(netlist.nets[n].driver, NetDriver::Gate | NetDriver::Or))
        .collect::<Vec<_>>();
    let everywhere = (0..dim.0)
        .flat_map(|x| (0..dim.1).flat_map(move |y| (0..dim.2).map(move |z| Position(x, y, z))))
        .collect::<Vec<_>>();
    let mut cells = BTreeMap::new();
    let mut signals = BTreeMap::new();
    let mut built = Vec::new();
    let mut inputs = Vec::new();
    for (i, name) in netlist.input_names().iter().enumerate() {
        let p = Position(1 + if spines { 3 * i } else { 2 * i }, 0, 1);
        cells.insert(p, CellKind::Switch(Direction::North));
        cells.insert(Position(p.0, 1, 1), CellKind::Solid);
        if spines {
            for y in 2..dim.1 {
                if y % 2 == 0 {
                    cells.insert(Position(p.0, y, 1), CellKind::Repeater(Direction::South));
                    cells.insert(Position(p.0, y, 0), CellKind::Solid);
                } else {
                    cells.insert(Position(p.0, y, 1), CellKind::Solid);
                }
            }
        }
        inputs.push((name.clone(), p, Direction::North));
    }
    let mut protected = cells.keys().copied().collect::<BTreeSet<_>>();
    let mut observations = Vec::new();
    let resume = std::env::var_os("SHARED_RESUME").map(PathBuf::from);
    if let Some(path) = &resume {
        let checkpoint: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(
            checkpoint["netlist"].as_str() == Some(netlist.to_text().as_str()),
            "checkpoint netlist mismatch"
        );
        let document = checkpoint["rcell"]
            .as_str()
            .context("checkpoint RCELL")?
            .parse()?;
        let layout = ExactLayout::from_rcell(&document)?;
        ensure!(
            layout.dim.0 <= dim.0 && layout.dim.1 <= dim.1 && layout.dim.2 <= dim.2,
            "cannot shrink resumed box"
        );
        cells = layout.cells;
        inputs = layout.inputs;
        built = serde_json::from_value(checkpoint["built"].clone())?;
        ensure!(
            built.len() < order.len() && order[..built.len()] == built,
            "checkpoint order mismatch"
        );
        let restored: Vec<([usize; 3], u64)> =
            serde_json::from_value(checkpoint["signals"].clone())?;
        signals = restored
            .into_iter()
            .map(|([x, y, z], f)| (Position(x, y, z), f))
            .collect();
        let restored: Vec<(usize, Vec<[usize; 3]>)> =
            serde_json::from_value(checkpoint["observations"].clone())?;
        observations = restored
            .into_iter()
            .map(|(n, sites)| {
                (
                    n,
                    sites
                        .into_iter()
                        .map(|[x, y, z]| Position(x, y, z))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        if let Some(saved) = checkpoint.get("protected") {
            let sites: Vec<[usize; 3]> = serde_json::from_value(saved.clone())?;
            protected = sites
                .into_iter()
                .map(|[x, y, z]| Position(x, y, z))
                .collect();
        }
    } else if spines {
        let mut config = ExactPlacerConfig::new(dim);
        config.time_limit = Some(Duration::from_secs(seconds as u64));
        config.workers = workers;
        config.stage_levels = 64;
        config.fixed_cells = cells.clone();
        for &p in &everywhere {
            config.fixed_cells.entry(p).or_insert(CellKind::Air);
        }
        let mut required = Vec::new();
        for (name, p, d) in &inputs {
            config = config.with_input_site(name.clone(), *p, *d);
            let tip = if (dim.1 - 1) % 2 == 0 {
                dim.1 - 1
            } else {
                dim.1 - 2
            };
            required.push((
                netlist.input_net(name).unwrap(),
                vec![Position(p.0, tip, p.2)],
            ));
        }
        config.observations = Some(required.clone());
        let (ExactOutcome::Placed(bank), _) = placer.place(&config)? else {
            eyre::bail!("input distribution verification failed");
        };
        signals = bank.signals.iter().copied().collect();
        observations = required;
        std::fs::write(directory.join("input-bank.rcell"), bank.rcell.to_string())?;
    }
    let mut final_placement = None::<Box<ExactPlacement>>;
    let mut attempts = Vec::new();
    let started = Instant::now();
    let mut report = serde_json::json!({"status":"constructing","mode":"shared-box-incremental-exact","dim":[dim.0,dim.1,dim.2],"gates":order.len(),"workers":workers,"seconds_per_attempt":seconds,"additional_block_budgets":budgets,"step_delete_seconds":delete_seconds});
    std::fs::write(
        directory.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    let first_step = built.len();
    report["resume"] = serde_json::to_value(&resume)?;
    report["rewrite_local_geometry"] = rewrite.into();
    report["one_new_torch"] = one_torch.into();
    report["continuation_ports"] = ports.into();
    report["shared_input_spines"] = spines.into();
    report["margin"] = margin.into();
    report["case_rank_levels"] = case_ranks.into();
    report["first_gate_anchor"] = serde_json::to_value(anchor.map(|p| [p.0, p.1, p.2]))?;
    for (step, &gate) in order.iter().enumerate().skip(first_step) {
        let future = order[step + 1..]
            .iter()
            .flat_map(|&n| netlist.nets[n].gate_inputs.iter().copied())
            .collect::<BTreeSet<_>>();
        let model_file = if one_torch || ports {
            let cases = (0..16)
                .filter(|c| functions[gate] & (1 << c) != 0)
                .map(|c| format!("c == {c}"))
                .collect::<Vec<_>>()
                .join(" or ");
            let mut source = include_str!(
                "../src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl"
            )
            .to_owned();
            if one_torch {
                source.push_str(&format!("\nfact next_gate(k: Class) := all(on(k,c) == ({cases}) for c: Case);\nrule \"새 NOR 토치 하나, 위치와 배선은 SAT가 선택\" {{\n  require at_most_one(Kind[c] is Torch(_) for c: Cell where not hard_fixed(c));\n  forall c: Cell where not hard_fixed(c) {{\n    require Kind[c] is Torch(_) -> any(Sig[c] is Carry(k) for k: Class where next_gate(k));\n  }}\n}}\n"));
            }
            if std::env::var("SHARED_LOCAL_SIGNALS").as_deref() == Ok("1") {
                let arguments = &netlist.nets[gate].gate_inputs;
                let mut allowed = BTreeSet::from([0, functions[gate]]);
                for mask in 1..1usize << arguments.len() {
                    allowed.insert(
                        arguments
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| mask & (1 << i) != 0)
                            .fold(0, |f, (_, n)| f | functions[*n]),
                    );
                }
                allowed.extend(observations.iter().map(|(n, _)| functions[*n]));
                let predicates = allowed
                    .iter()
                    .map(|&f| {
                        let cases = (0..16)
                            .filter(|c| f & (1 << c) != 0)
                            .map(|c| format!("c == {c}"))
                            .collect::<Vec<_>>();
                        format!(
                            "all(on(k,c) == ({}) for c: Case)",
                            if cases.is_empty() {
                                "false".into()
                            } else {
                                cases.join(" or ")
                            }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" or ");
                source.push_str(&format!("\nfact local_signal(k: Class) := {predicates};\nrule \"새 배선은 현재 단계의 신호만 운반\" {{ forall c: Cell where not hard_fixed(c) {{ require Sig[c] is Empty or any(Sig[c] is Carry(k) for k: Class where local_signal(k)); }} }}\n"));
            }
            if ports {
                let predicates = future
                    .iter()
                    .filter(|&&n| !matches!(netlist.nets[n].driver, NetDriver::Input(_)))
                    .map(|&n| {
                        let cases = (0..16)
                            .filter(|c| functions[n] & (1 << c) != 0)
                            .map(|c| format!("c == {c}"))
                            .collect::<Vec<_>>()
                            .join(" or ");
                        format!("all(on(k,c) == ({cases}) for c: Case)")
                    })
                    .collect::<Vec<_>>();
                source.push_str(&format!(
                    "\nfact future_signal(k: Class) := {};\n",
                    if predicates.is_empty() {
                        "false".into()
                    } else {
                        predicates.join(" or ")
                    }
                ));
                source.push_str(CONTINUATION_RULES);
            }
            let path = directory.join(format!("step-{step:02}.rsdsl"));
            std::fs::write(&path, source)?;
            Some(path)
        } else {
            None
        };
        let mut accepted = None;
        for &budget in &budgets {
            let mut config = ExactPlacerConfig::new(dim);
            config.model_file = model_file.clone();
            config.workers = workers;
            config.time_limit = Some(Duration::from_secs(seconds as u64));
            config.rank_levels = 24;
            config.stage_levels = 24;
            config.max_blocks = Some(cells.len() + budget);
            config.fixed_cells = cells.clone();
            // A new wire may harmlessly power a previously dark support.
            // Keep its geometry, but let the physical model infer its power.
            config.given_signals = signals
                .iter()
                .filter(|(p, f)| **f != 0 || cells.get(p) != Some(&CellKind::Solid))
                .map(|(p, f)| (*p, *f))
                .collect();
            // Try the input sites' neighborhood before opening the whole box.
            // Existing non-air cells remain fixed everywhere, not just here.
            let candidates = netlist.nets[gate]
                .gate_inputs
                .iter()
                .map(|&n| {
                    let mut sites = signals
                        .iter()
                        .filter(|(_, f)| {
                            **f == functions[n]
                                || (spines && !one_torch && **f == (!functions[n] & 0xffff))
                        })
                        .map(|(p, _)| *p)
                        .collect::<Vec<_>>();
                    if ports && !matches!(netlist.nets[n].driver, NetDriver::Input(_)) {
                        // Center the window on the certified extension ports,
                        // not buried cells that happen to carry the same value.
                        sites = observations
                            .iter()
                            .filter(|(observed, _)| functions[*observed] == functions[n])
                            .flat_map(|(_, positions)| positions.iter().copied())
                            .collect();
                    }
                    if let NetDriver::Input(name) = &netlist.nets[n].driver {
                        if let Some((_, p, _)) = inputs.iter().find(|(input, _, _)| input == name) {
                            sites.push(Position(p.0, p.1 + 1, p.2));
                        }
                    }
                    sites.sort();
                    sites.dedup();
                    sites
                })
                .collect::<Vec<_>>();
            if margin > 0 && candidates.iter().all(|sites| !sites.is_empty()) {
                let distance = |a: Position, b: Position| {
                    a.0.abs_diff(b.0) + a.1.abs_diff(b.1) + a.2.abs_diff(b.2)
                };
                let points = candidates[0]
                    .iter()
                    .map(|&anchor| {
                        let selected = candidates
                            .iter()
                            .map(|sites| {
                                *sites.iter().min_by_key(|&&p| distance(anchor, p)).unwrap()
                            })
                            .collect::<Vec<_>>();
                        let lo = Position(
                            selected
                                .iter()
                                .map(|p| p.0)
                                .min()
                                .unwrap()
                                .saturating_sub(margin),
                            selected
                                .iter()
                                .map(|p| p.1)
                                .min()
                                .unwrap()
                                .saturating_sub(margin),
                            selected
                                .iter()
                                .map(|p| p.2)
                                .min()
                                .unwrap()
                                .saturating_sub(margin),
                        );
                        let hi = Position(
                            selected.iter().map(|p| p.0).max().unwrap() + margin,
                            selected.iter().map(|p| p.1).max().unwrap() + margin,
                            selected.iter().map(|p| p.2).max().unwrap() + margin,
                        );
                        let congestion = cells
                            .keys()
                            .filter(|p| {
                                !protected.contains(p)
                                    && p.0 >= lo.0
                                    && p.1 >= lo.1
                                    && p.2 >= lo.2
                                    && p.0 <= hi.0
                                    && p.1 <= hi.1
                                    && p.2 <= hi.2
                            })
                            .count();
                        (
                            selected.iter().map(|&p| distance(anchor, p)).sum::<usize>()
                                + if spines { congestion * 3 } else { 0 },
                            selected,
                        )
                    })
                    .min_by_key(|(score, _)| *score)
                    .unwrap()
                    .1;
                let padding = margin + budgets.iter().position(|&b| b == budget).unwrap();
                let lo = Position(
                    points
                        .iter()
                        .map(|p| p.0)
                        .min()
                        .unwrap()
                        .saturating_sub(padding),
                    points
                        .iter()
                        .map(|p| p.1)
                        .min()
                        .unwrap()
                        .saturating_sub(padding),
                    points
                        .iter()
                        .map(|p| p.2)
                        .min()
                        .unwrap()
                        .saturating_sub(padding),
                );
                let hi = Position(
                    points.iter().map(|p| p.0).max().unwrap() + padding,
                    points.iter().map(|p| p.1).max().unwrap() + padding,
                    points.iter().map(|p| p.2).max().unwrap() + padding,
                );
                for &p in &everywhere {
                    let inside = p.0 >= lo.0
                        && p.1 >= lo.1
                        && p.2 >= lo.2
                        && p.0 <= hi.0
                        && p.1 <= hi.1
                        && p.2 <= hi.2;
                    let input_bank = protected.contains(&p);
                    if inside && rewrite && !input_bank {
                        config.fixed_cells.remove(&p);
                        config.given_signals.remove(&p);
                    } else if !inside && budget < *budgets.last().unwrap() {
                        config.fixed_cells.entry(p).or_insert(CellKind::Air);
                    }
                }
            }
            config.tuning.sim_max_cycles = 4096;
            config.tuning.sim_max_events = 2_000_000;
            config.model_params.insert(
                "case_rank_levels".into(),
                rsdsl::IValue::Int(case_ranks as i64),
            );
            config
                .model_params
                .insert("canonical_source_ranks".into(), rsdsl::IValue::Bool(true));
            for (name, p, d) in &inputs {
                config = config.with_input_site(name.clone(), *p, *d);
            }
            let mut vocabulary = signals.values().copied().collect::<BTreeSet<_>>();
            for (n, net) in netlist.nets.iter().enumerate() {
                if matches!(net.driver, NetDriver::Input(_)) {
                    vocabulary.insert(functions[n]);
                }
            }
            vocabulary.insert(functions[gate]);
            let arguments = &netlist.nets[gate].gate_inputs;
            ensure!(arguments.len() <= 8, "fan-in too wide");
            for mask in 1..1usize << arguments.len() {
                vocabulary.insert(
                    arguments
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| mask & (1 << i) != 0)
                        .fold(0, |f, (_, n)| f | functions[*n]),
                );
            }
            vocabulary.extend(vocabulary.clone().into_iter().map(|f| !f & 0xffff));
            config.extra_signal_functions = vocabulary.clone();
            config.signal_functions = Some(vocabulary);
            let live = order[step + 1..]
                .iter()
                .flat_map(|&n| netlist.nets[n].gate_inputs.iter().copied())
                .chain(netlist.outputs.iter().map(|(_, n)| *n))
                .collect::<BTreeSet<_>>();
            let mut required = observations
                .iter()
                .filter(|(n, _)| (!rewrite && !ports) || live.contains(n))
                .map(|(n, sites)| {
                    (
                        *n,
                        if rewrite || (ports && future.contains(n)) {
                            everywhere.clone()
                        } else {
                            sites.clone()
                        },
                    )
                })
                .collect::<Vec<_>>();
            let sites = if step == first_step {
                if let Some(p) = anchor {
                    config
                        .fixed_cells
                        .insert(p, CellKind::Torch(Direction::South));
                    config.fixed_cells.remove(&Position(p.0, p.1 - 1, p.2));
                    config.given_signals.remove(&p);
                    config.given_signals.remove(&Position(p.0, p.1 - 1, p.2));
                    vec![p]
                } else {
                    everywhere.clone()
                }
            } else {
                everywhere.clone()
            };
            required.push((gate, sites));
            config.observations = Some(required);
            let t = Instant::now();
            let (outcome, stats) = placer.place(&config)?;
            let status = match &outcome {
                ExactOutcome::Placed(_) => "placed",
                ExactOutcome::Infeasible => "infeasible",
                ExactOutcome::Unknown { .. } => "unknown",
            };
            println!(
                "SHARED step={step} gate={} budget={budget} outcome={status} seconds={:.3}",
                netlist.nets[gate].name,
                t.elapsed().as_secs_f64()
            );
            attempts.push(serde_json::json!({"step":step,"gate":netlist.nets[gate].name,"budget":budget,"outcome":status,"seconds":t.elapsed().as_secs_f64(),"encode_seconds":stats.encode_time.as_secs_f64(),"solve_seconds":stats.solve_time.as_secs_f64(),"variables":stats.variables,"clauses":stats.clauses,"refinements":stats.refinements}));
            if let ExactOutcome::Placed(mut placement) = outcome {
                if delete_seconds > 0 {
                    let layout = ExactLayout::from_placement(dim, &placement);
                    let mut deleting = config.clone();
                    deleting.given_signals.clear();
                    deleting.time_limit = Some(Duration::from_secs(delete_seconds as u64));
                    if let Ok((ExactOutcome::Placed(better), _)) =
                        placer.minimize_existing(&layout, &deleting)
                    {
                        if better.cells.len() < placement.cells.len() {
                            placement = better;
                        }
                    }
                }
                accepted = Some(placement);
                break;
            }
        }
        report["attempts"] = serde_json::to_value(&attempts)?;
        report["wall_seconds"] = started.elapsed().as_secs_f64().into();
        let Some(placement) = accepted else {
            report["status"] = "construction-failed".into();
            report["failed_gate"] = netlist.nets[gate].name.clone().into();
            std::fs::write(
                directory.join("report.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            return Ok(());
        };
        observations = placement
            .placed
            .outputs
            .iter()
            .map(|output| {
                let net = netlist
                    .nets
                    .iter()
                    .position(|n| n.name == output.name)
                    .context("unknown observation")?;
                Ok((net, vec![output.position()]))
            })
            .collect::<eyre::Result<Vec<_>>>()?;
        cells = placement.cells.iter().copied().collect();
        signals = placement.signals.iter().copied().collect();
        built.push(gate);
        std::fs::write(
            directory.join(format!("step-{step:02}.rcell")),
            placement.rcell.to_string(),
        )?;
        placement
            .placed
            .world
            .to_nbt()
            .save(directory.join(format!("step-{step:02}.nbt")));
        std::fs::write(
            directory.join("checkpoint.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"netlist":netlist.to_text(),"built":built,"protected":protected.iter().map(|p|[p.0,p.1,p.2]).collect::<Vec<_>>(),"observations":observations.iter().map(|(n,p)|(*n,p.iter().map(|p|[p.0,p.1,p.2]).collect::<Vec<_>>())).collect::<Vec<_>>(),"rcell":placement.rcell.to_string(),"signals":signals.iter().map(|(p,f)|([p.0,p.1,p.2],f)).collect::<Vec<_>>()}),
            )?,
        )?;
        report["completed_gates"] = built.len().into();
        report["partial_blocks"] = cells.len().into();
        std::fs::write(
            directory.join("report.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        println!("SHARED accepted step={step} blocks={}", cells.len());
        final_placement = Some(placement);
    }
    let mut placement = final_placement.context("no gates")?;
    let ports = placement.placed.outputs.clone();
    placement.placed.outputs = netlist
        .outputs
        .iter()
        .map(|(name, n)| {
            let mut p = ports
                .iter()
                .find(|p| p.name == netlist.nets[*n].name)
                .context("missing final output")?
                .clone();
            p.name = name.clone();
            Ok(p)
        })
        .collect::<eyre::Result<Vec<_>>>()?;
    report["verification"] =
        decoder_verify::save_verify(&directory.join("verified"), &placement.placed)?;
    report["status"] = "verified".into();
    report["wall_seconds"] = started.elapsed().as_secs_f64().into();
    report["output_delays"] = serde_json::to_value(&placement.delays)?;
    report["repeaters"] = placement
        .cells
        .iter()
        .filter(|(_, k)| matches!(k, CellKind::Repeater(_)))
        .count()
        .into();
    std::fs::write(
        directory.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("VERIFIED {report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use redstone_compiler::transform::place_and_route::local_placer::exact::NorNetlist;
    use redstone_compiler::world::simulator::Simulator;
    use redstone_compiler::world::World;

    use super::*;

    #[test]
    fn continuation_port_accepts_a_repeater_without_changing_existing_cells() -> eyre::Result<()> {
        let placer = ExactLocalPlacer::from_netlist(NorNetlist::from_text("out=NOR(a)")?);
        let dim = DimSize(3, 5, 3);
        let input = Position(0, 0, 1);
        let output = Position(1, 1, 1);
        let extension = Position(1, 2, 1);
        let mut config = ExactPlacerConfig::new(dim)
            .with_input_site("a", input, Direction::North)
            .with_output_sites("out", [output]);
        config.time_limit = Some(Duration::from_secs(5));
        for x in 0..dim.0 {
            for y in 0..dim.1 {
                for z in 0..dim.2 {
                    config.fixed_cells.insert(Position(x, y, z), CellKind::Air);
                }
            }
        }
        config.fixed_cells.extend([
            (input, CellKind::Switch(Direction::North)),
            (Position(0, 1, 1), CellKind::Solid),
            (output, CellKind::Torch(Direction::West)),
            (Position(1, 2, 0), CellKind::Solid),
            (Position(1, 3, 0), CellKind::Solid),
        ]);
        let path = std::env::temp_dir().join(format!(
            "decoder-continuation-port-{}.rsdsl",
            std::process::id()
        ));
        std::fs::write(
            &path,
            format!(
                "{}\nfact future_signal(k: Class) := all(on(k,c) == (c == 0) for c: Case);\n{}",
                include_str!(
                    "../src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl"
                ),
                CONTINUATION_RULES
            ),
        )?;
        config.model_file = Some(path.clone());
        let (ExactOutcome::Placed(before), _) = placer.place(&config)? else {
            panic!("valid port rejected");
        };
        let mut missing_support = config.clone();
        missing_support
            .fixed_cells
            .insert(Position(1, 2, 0), CellKind::Air);
        assert!(matches!(
            placer.place(&missing_support)?.0,
            ExactOutcome::Infeasible
        ));
        // Consume the first empty cell. Its output still faces the second
        // empty cell; extending a second repeater is not claimed safe here.
        config.model_file = None;
        config
            .fixed_cells
            .insert(extension, CellKind::Repeater(Direction::South));
        config = config.with_output_sites("out", [extension]);
        let (ExactOutcome::Placed(after), _) = placer.place(&config)? else {
            panic!("valid extension rejected");
        };
        for on in [false, true] {
            let mut a = Simulator::from_settled_with_limits_and_trace(
                &World::from(&before.placed.world),
                256,
                50_000,
                0,
            )?;
            let mut b = Simulator::from_settled_with_limits_and_trace(
                &World::from(&after.placed.world),
                256,
                50_000,
                0,
            )?;
            a.drive_inputs_with_limits(vec![(input, on)], 256, 50_000)?;
            b.drive_inputs_with_limits(vec![(input, on)], 256, 50_000)?;
            assert_eq!(b.world()[extension].kind.is_powered(), !on);
            for (p, _) in &before.cells {
                assert_eq!(a.world()[*p], b.world()[*p], "existing cell {p:?} changed");
            }
        }
        std::fs::remove_file(path)?;
        Ok(())
    }
}
