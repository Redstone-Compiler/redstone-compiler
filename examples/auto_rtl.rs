//! Synthesize combinational Verilog without invoking SAT. Recognized unsigned
//! sums can reuse carry tiles. Other graphs use the general NOR mapper.
#[path = "support/adder_oracle.rs"]
mod adder_oracle;
#[path = "support/carry_map.rs"]
mod carry_map;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use eyre::{ensure, WrapErr};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::{OutputEndpoint, OutputMetadata};
use redstone_compiler::physical_cell::PhysicalCellDocument;
use redstone_compiler::transform::place_and_route::local_placer::shared::{CellKind, NorNetlist};
use redstone_compiler::world::position::Position;
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::World;
use serde_json::{json, Value};

#[path = "support/auto_logic.rs"]
mod auto_logic;
#[path = "support/auto_place.rs"]
mod auto_place;
#[path = "support/auto_timing.rs"]
mod auto_timing;
#[path = "support/nor_plan.rs"]
mod nor_plan;
#[path = "support/nor_replay.rs"]
mod nor_replay;
use nor_plan::Plan;
use nor_replay::{Interface, CYCLES, EVENTS};

fn lower(logical: &LogicalDesign) -> eyre::Result<Plan> {
    let graph = logical.lower_flat_logic_graph()?;
    let plan = Plan::from_netlist(&NorNetlist::from_logic_graph(&graph)?)?;
    ensure!(
        (1..=20).contains(&plan.inputs.len()) && !plan.outputs.is_empty(),
        "expected 1..20 inputs and at least one output"
    );
    let mut names = BTreeSet::new();
    for name in plan.inputs.iter().chain(plan.outputs.iter().map(|o| &o.0)) {
        ensure!(names.insert(name), "ambiguous bit name {name}");
    }
    Ok(plan)
}

// Independent of the optimizer's truth bank. A rewrite bug must fail
// synthesis, not silently bias physical selection toward another route.
fn equivalent(a: &Plan, b: &Plan) -> eyre::Result<()> {
    ensure!(
        a.inputs == b.inputs
            && a.outputs
                .iter()
                .map(|o| &o.0)
                .eq(b.outputs.iter().map(|o| &o.0)),
        "port mismatch"
    );
    let n = a.inputs.len();
    let mut left = vec![0u64; a.rows.len()];
    let mut right = vec![0u64; b.rows.len()];
    for base in (0..1usize << n).step_by(64) {
        for i in 0..n {
            let value = (0..64).fold(0, |m, lane| m | ((((base + lane) >> i) & 1) as u64) << lane);
            left[i] = value;
            right[i] = value;
        }
        a.evaluate(&mut left);
        b.evaluate(&mut right);
        for ((name, x), (_, y)) in a.outputs.iter().zip(&b.outputs) {
            let diff = left[*x] ^ right[*y];
            ensure!(
                diff == 0,
                "logic mismatch {name} on input {}",
                base + diff.trailing_zeros() as usize
            );
        }
    }
    Ok(())
}

fn walk(n: usize) -> Vec<usize> {
    let limit = 1 << n;
    if n <= 4 {
        return (0..limit)
            .flat_map(|a| (0..limit).flat_map(move |b| [a, b]))
            .collect();
    }
    let mask = limit - 1;
    let mut out = vec![0, mask, 0, mask & 0xaaaaa, mask & 0x55555, 0];
    for i in 0..n {
        let bit = 1 << i;
        out.extend([bit, 0, bit - 1, bit, mask ^ bit, mask]);
    }
    let mut seed = 1u32;
    for _ in 0..128 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let word = seed as usize & mask;
        out.extend([word, word ^ mask]);
    }
    out
}

struct Candidate {
    plan: usize,
    tracks: Vec<auto_place::Track>,
    skew: i32,
    delays: BTreeMap<Position, usize>,
    blocks: usize,
    volume: usize,
    seed: u32,
}

struct Product {
    nbt: NBTRoot,
    pins: Interface,
    document: String,
}

fn build(top: &str, p: &Plan, c: &Candidate, walk: &[usize]) -> eyre::Result<Product> {
    let (l, taps) = auto_place::layout(p, &c.tracks)?;
    let mut doc = l.to_rcell(top);
    ensure!(
        l.cells
            .values()
            .filter(|k| matches!(k, CellKind::Repeater(_)))
            .count()
            == c.delays.len(),
        "incomplete repeater schedule"
    );
    auto_timing::apply(&mut doc, &c.delays)?;
    let pins = Interface {
        inputs: l
            .inputs
            .iter()
            .map(|(n, p, _)| OutputEndpoint::new(n.clone(), *p))
            .collect(),
        outputs: l
            .outputs
            .iter()
            .map(|(n, p)| OutputEndpoint::new(n.clone(), *p))
            .collect(),
    };
    let document = doc.to_string();
    let parsed = document.parse::<PhysicalCellDocument>()?;
    let w = World::from(&parsed.build()?.world);
    ensure!(w.blocks.len() == c.blocks, "RCELL block count mismatch");
    let settled = Simulator::from_settled_with_limits_and_trace(&w, CYCLES, EVENTS, 0)?;
    let bytes = settled.world().to_nbt().to_gzip_bytes()?;
    let nbt = NBTRoot::from_nbt_bytes(&bytes)?;
    verify(&nbt, &pins, p, &taps, walk)?;
    Ok(Product {
        nbt,
        pins,
        document,
    })
}

fn verify(
    nbt: &NBTRoot,
    pins: &Interface,
    plan: &Plan,
    taps: &[Position],
    walk: &[usize],
) -> eyre::Result<()> {
    let w = nbt.to_world();
    let sim = Simulator::from_preserving_torch_states_with_limits_and_trace(&w, CYCLES, EVENTS, 0)?;
    nor_replay::replay(&w, sim, pins, plan, taps, walk)
}

fn add_plan(plans: &mut Vec<Plan>, p: Plan) -> eyre::Result<()> {
    if !plans.contains(&p) {
        equivalent(&plans[0], &p)?;
        plans.push(p);
    }
    Ok(())
}

fn plans(logical: &LogicalDesign) -> eyre::Result<Vec<Plan>> {
    let mut plans = vec![lower(logical)?];
    let graph = logical.lower_flat_logic_graph_with_carry()?;
    let carry = Plan::from_netlist(&NorNetlist::from_logic_graph(&graph)?)?;
    if carry != plans[0] {
        equivalent(&plans[0], &carry)?;
        let mapped = auto_logic::optimize(&auto_place::order(&carry))?;
        add_plan(&mut plans, auto_place::order(&mapped))?;
        add_plan(&mut plans, mapped)?;
    }
    let reference = auto_place::order(&plans[0]);
    let mapped = auto_logic::optimize(&reference)?;
    let ordered = auto_place::order(&mapped);
    add_plan(&mut plans, reference)?;
    add_plan(&mut plans, mapped)?;
    add_plan(&mut plans, ordered)?;
    if plans[0].inputs.len() <= 6 {
        for positive in [false, true] {
            let cover = auto_logic::cover(&plans[0], positive);
            add_plan(&mut plans, auto_place::order(&cover))?;
            add_plan(&mut plans, cover)?;
        }
    }
    for i in 0..plans.len() {
        if plans[i].rows.len() <= plans[0].rows.len() {
            let new = auto_place::cascade(&plans[i]);
            add_plan(&mut plans, new)?;
        }
    }
    Ok(plans)
}

fn choose(
    top: &str,
    plans: &[Plan],
    walk: &[usize],
) -> eyre::Result<(Candidate, Product, Vec<Value>)> {
    // Rank feasible schedules by the permitted timing mismatch, then
    // by actual non-air blocks and bounding volume. Stop at the first
    // saved structure that passes the same drive sequence.
    let mut options = vec![];
    let mut rejected = vec![];
    for (i, p) in plans.iter().enumerate() {
        for seed in 1..=3 {
            let tracks = match auto_place::pack(p, seed) {
                Ok(t) => t,
                Err(e) => {
                    rejected.push(json!({"plan":i,"reason":e.to_string()}));
                    break;
                }
            };
            for skew in 0..=2 {
                let mut tracks = tracks.clone();
                if let Some(delays) = auto_timing::schedule(p, &mut tracks, skew) {
                    let layout = match auto_place::layout(p, &tracks) {
                        Ok((layout, _)) => layout,
                        Err(e) => {
                            rejected.push(json!({"plan":i,"seed":seed,"reason":e.to_string()}));
                            break;
                        }
                    };
                    let d = layout.dim;
                    let blocks = layout.cells.len();
                    let volume = d.0 * d.1 * d.2;
                    options.push(Candidate {
                        plan: i,
                        tracks,
                        delays,
                        skew,
                        blocks,
                        volume,
                        seed,
                    });
                    break;
                }
            }
        }
    }
    ensure!(!options.is_empty(), "no legal track and delay schedule");
    options.sort_by_key(|c| (c.skew, c.blocks, c.volume));
    for c in options {
        let p = &plans[c.plan];
        eprintln!(
            "checking {} gates, {} blocks, seed {}, skew allowance {}",
            p.rows.len() - p.inputs.len(),
            c.blocks,
            c.seed,
            c.skew
        );
        match build(top, p, &c, walk) {
            Ok(result) => return Ok((c, result, rejected)),
            Err(e) => {
                eprintln!("rejected {e:#}");
                rejected.push(json!({"blocks":c.blocks,"reason":format!("{e:#}")}));
            }
        }
    }
    eyre::bail!(
        "no layout passed physical verification ({} rejected)",
        rejected.len()
    )
}

fn run(source: &str, dir: &Path, replay: bool, custom: Option<&Path>) -> eyre::Result<()> {
    ensure!(replay || !dir.exists(), "expected a fresh output directory");
    let design = LogicalDesign::from_verilog_source(source)?;
    // Keep old NOR bundles replayable, even for newly recognized designs.
    if let Ok(width) = design.unsigned_adder_width() {
        if !replay || !dir.join("mapped.json").exists() || dir.join("carry.json").exists() {
            return carry_map::run(source, &design.top, width, dir, replay, custom);
        }
    }
    let plans = plans(&design)?;
    let reference = &plans[0];
    let n = reference.inputs.len();
    let walk = walk(n);
    let (c, result, rejected) = choose(&design.top, &plans, &walk)?;
    let p = &plans[c.plan];
    let mut pins = json!(OutputMetadata::new(result.pins.outputs.clone()));
    pins["inputs"] = json!(result.pins.inputs);
    let files = [
        ("source.v", source.as_bytes().to_vec()),
        ("reference.json", serde_json::to_vec_pretty(reference)?),
        ("mapped.json", serde_json::to_vec_pretty(p)?),
        ("circuit.outputs.json", serde_json::to_vec_pretty(&pins)?),
        ("circuit.rcell", result.document.into_bytes()),
    ];
    let path = dir.join("circuit.nbt");
    if !replay {
        fs::create_dir(dir).wrap_err("expected a fresh output directory")?;
        for (name, data) in &files {
            fs::write(dir.join(name), data)?;
        }
        fs::write(&path, result.nbt.to_gzip_bytes()?)?;
    }
    for (name, data) in files {
        ensure!(fs::read(dir.join(name))? == data, "changed file {name}");
    }
    let nbt = NBTRoot::from_nbt_bytes(&fs::read(path)?)?;
    ensure!(json!(&nbt) == json!(&result.nbt), "changed NBT");
    let (layout, taps) = auto_place::layout(p, &c.tracks)?;
    let d = layout.dim;
    let custom = custom
        .map(|path| -> eyre::Result<Vec<usize>> {
            let v: Vec<usize> = serde_json::from_slice(&fs::read(path)?)?;
            ensure!(
                !v.is_empty() && v.iter().all(|&q| q < 1 << n),
                "invalid replay sequence"
            );
            verify(&nbt, &result.pins, p, &taps, &v)?;
            Ok(v)
        })
        .transpose()?;
    let report = json!({
        "top":design.top,"inputs":n,"outputs":p.outputs.len(),"logic_cases":1<<n,
        "original_gates":reference.rows.len()-n,"gates":p.rows.len()-n,
        "original_edges":reference.rows.iter().map(Vec::len).sum::<usize>(),
        "edges":p.rows.iter().map(Vec::len).sum::<usize>(),
        "blocks":c.blocks,"box":[d.0,d.1,d.2],"volume":c.volume,
        "tracks":c.tracks,"plan_index":c.plan,"seed":c.seed,"skew_allowance":c.skew,
        "repeaters":c.delays.len(),"failed_candidates":rejected,
        "drives":walk.len(),"distinct_inputs":walk.iter().collect::<BTreeSet<_>>().len(),
        "idle_cycles":MANUAL_INPUT_IDLE_CYCLES,"additional_drives":custom.as_ref().map_or(0,Vec::len)
    });
    if !replay {
        fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    println!("{report}");
    Ok(())
}

fn main() -> eyre::Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 2 || ((3..=4).contains(&args.len()) && args[2] == "--replay"),
        "usage: auto_rtl INPUT.v DIR [--replay [walk.json]]"
    );
    run(
        &fs::read_to_string(&args[0])?,
        Path::new(&args[1]),
        args.len() > 2,
        args.get(3).map(Path::new),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variable_width_and_renamed_arithmetic() -> eyre::Result<()> {
        for width in [2usize, 3, 5] {
            let last = width - 1;
            let src=format!("module transform(left,right,flag,total); input [{last}:0] left,right; input flag; output [{width}:0] total; assign total={{1'b0,left}}+{{1'b0,right}}+flag; endmodule");
            let design = LogicalDesign::from_verilog_source(&src)?;
            let alternatives = plans(&design)?;
            let p = &alternatives[0];
            let mask = (1 << width) - 1;
            for q in 0usize..1 << p.inputs.len() {
                let mut values = vec![0; p.rows.len()];
                for (i, bit) in values.iter_mut().take(p.inputs.len()).enumerate() {
                    *bit = (q >> i & 1) as u64;
                }
                p.evaluate(&mut values);
                let result = p
                    .outputs
                    .iter()
                    .enumerate()
                    .fold(0, |v, (i, (_, s))| v | ((values[*s] & 1) as usize) << i);
                assert_eq!(result, (q & 1) + ((q >> 1) & mask) + (q >> (width + 1)));
            }
            let (route, _, _) = choose(&design.top, &alternatives, &walk(p.inputs.len()))?;
            assert!(!route.delays.is_empty());
        }
        Ok(())
    }

    #[test]
    fn unused_inputs_and_aliased_outputs_survive_routing() -> eyre::Result<()> {
        let p = Plan {
            inputs: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            rows: vec![vec![], vec![], vec![], vec![], vec![2]],
            outputs: vec![("s".into(), 4), ("t".into(), 4)],
        };
        let (_, product, _) = choose("unused", &[p], &walk(4))?;
        assert_eq!(product.pins.inputs.len(), 4);
        assert_eq!(
            product.pins.outputs[0].position(),
            product.pins.outputs[1].position()
        );
        Ok(())
    }

    #[test]
    fn mapping_rejects_incorrect_pin_values_and_names() -> eyre::Result<()> {
        let design = LogicalDesign::from_verilog_source(
            "module sample(x,y,t); input x,y; output t; assign t=x ^ y; endmodule",
        )?;
        let reference = lower(&design)?;
        let mut changed = reference.clone();
        changed.outputs[0].1 = 0;
        assert!(equivalent(&reference, &changed).is_err());
        changed = reference.clone();
        changed.outputs[0].0.push('x');
        assert!(equivalent(&reference, &changed).is_err());
        Ok(())
    }

    #[test]
    fn small_cover_handles_both_output_polarities() -> eyre::Result<()> {
        let design=LogicalDesign::from_verilog_source("module sample(u,v,c,result); input u,v,c; output result; assign result=c ? u : v; endmodule")?;
        let p = lower(&design)?;
        for positive in [true, false] {
            equivalent(&p, &auto_logic::cover(&p, positive))?;
        }
        Ok(())
    }
}
