//! Cold, whole-network placement for the unsigned four-bit addition contract.
//! Run cargo spec-adder4 examples/support/rtl/adder4.v DIR [--opposite] [--replay].
use std::fs;
use std::path::Path;
use std::process::Command;

use eyre::{bail, ensure, Result, WrapErr};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::transform::place_and_route::local_placer::spec_search::{word, NorNetlist};
use serde_json::{json, Value};

#[path = "support/adder_walk.rs"]
mod adder_walk;
#[path = "support/joint_verify.rs"]
mod joint_verify;
#[path = "support/nor_plan.rs"]
mod nor_plan;
use nor_plan::Plan;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

fn verify_contract(plan: &Plan) -> Result<()> {
    let inputs: Vec<_> = ["a", "b"]
        .iter()
        .flat_map(|p| (0..4).map(move |i| format!("{p}_{i}")))
        .collect();
    ensure!(
        plan.inputs == inputs
            && plan
                .outputs
                .iter()
                .map(|o| &o.0)
                .cloned()
                .eq((0..5).map(|i| format!("sum_{i}"))),
        "expected a[3:0], b[3:0] and sum[4:0]"
    );
    let mut values = vec![0; plan.rows.len()];
    for base in (0..256).step_by(64) {
        for (i, v) in values[..8].iter_mut().enumerate() {
            *v = (0..64).fold(0, |x, j| x | ((((base + j) >> i) & 1) as u64) << j);
        }
        plan.evaluate(&mut values);
        for j in 0..64 {
            let q = base + j;
            let sum = plan
                .outputs
                .iter()
                .enumerate()
                .fold(0, |x, (i, (_, id))| x | (((values[*id] >> j) & 1) << i));
            ensure!(
                sum == ((q & 15) + (q >> 4)) as u64,
                "not unsigned addition at input {q}"
            );
        }
    }
    Ok(())
}

// Specialize only after checking the entire RTL truth table. The arithmetic
// rewrite shares carry terms with the sum. It supplies no geometry or timing.
fn lower(source: &str, opposite: bool) -> Result<(Plan, word::Network, Plan)> {
    let design = LogicalDesign::from_verilog_source_named(source, "adder4")?;
    let reference = Plan::from_netlist(&NorNetlist::from_logic_graph(
        &design.lower_flat_logic_graph()?,
    )?)?;
    verify_contract(&reference)?;
    let mut rows = vec![vec![]; reference.inputs.len()];
    let mut nor = |parents: &[usize]| {
        let i = rows.len();
        rows.push(parents.to_vec());
        i
    };
    let mut sums = Vec::new();
    let mut carry_bar = None;
    for a in 0..4 {
        let b = a + 4;
        let na = nor(&[a]);
        let nb = nor(&[b]);
        let generate = nor(&[na, nb]);
        let kill = nor(&[a, b]);
        let propagate = nor(&[generate, kill]);
        if let Some(nc) = carry_bar {
            // d = (a | b) & carry. The sum is (propagate & !carry)
            // | (!propagate & carry), with the final OR read off dust.
            let d = nor(&[kill, nc]);
            let x = nor(&[generate, kill, d]);
            let y = nor(&[propagate, nc]);
            sums.push(nor(&[x, y]));
            carry_bar = Some(nor(&[generate, d]));
        } else {
            sums.push(propagate);
            carry_bar = Some(nor(&[generate]));
        }
    }
    sums.push(carry_bar.unwrap());
    // Export sum_0 through its own dust terminal so all five outputs
    // can have identical mounting and drive an external repeater.
    if opposite {
        sums[0] = nor(&[sums[0]]);
    }
    let network = word::Network {
        inputs: reference.inputs.clone(),
        rows,
        outputs: reference
            .outputs
            .iter()
            .zip(&sums)
            .map(|((name, _), &i)| (name.clone(), i))
            .collect(),
        or_probes: if opposite { sums } else { sums[1..].to_vec() },
    };
    // Encode a terminal OR as NOT(NOR) for the independent Lean checker.
    let mut mapped = Plan {
        inputs: network.inputs.clone(),
        rows: network.rows.clone(),
        outputs: network.outputs.clone(),
    };
    for (_, i) in &mut mapped.outputs {
        if network.or_probes.contains(i) {
            mapped.rows.push(vec![*i]);
            *i = mapped.rows.len() - 1;
        }
    }
    verify_contract(&mapped)?;
    Ok((reference, network, mapped))
}

fn check(cmd: &mut Command, expected: &str) -> Result<String> {
    let out = cmd.output().wrap_err_with(|| {
        format!("could not run {cmd:?}, build nor-check and spec-at-check in formal/")
    })?;
    let stdout = String::from_utf8(out.stdout)?;
    ensure!(
        out.status.success() && stdout.trim_end().ends_with(expected),
        "{cmd:?} failed\n{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(stdout)
}

fn physical(dir: &Path, candidate: Option<&word::Candidate>, opposite: bool) -> Result<Value> {
    let mut report = match candidate {
        Some(c) => joint_verify::export(&c.layout, dir)?,
        None => joint_verify::replay(dir)?,
    };
    if opposite {
        report["opposite_faces"] = joint_verify::check_opposite(dir)?;
    }
    let log = check(
        Command::new("python3")
            .arg("-B")
            .arg(Path::new(ROOT).join("tools/carry/at.py"))
            .arg(dir.join("layout.nbt")),
        "PASS cases=256",
    )?;
    let field = |key: &str| -> Result<usize> {
        let value = log
            .lines()
            .find(|line| line.starts_with("hist="))
            .and_then(|line| line.split_whitespace().find_map(|s| s.strip_prefix(key)))
            .ok_or_else(|| eyre::eyre!("missing {key} in pinned check"))?;
        Ok(value.parse()?)
    };
    ensure!(
        report["blocks_including_levers"] == field("blocks=")?,
        "different NBT sizes"
    );
    report["pinned_wire_lower"] = json!(field("wire=")?);
    report["lean_pinned_cases"] = json!(256);
    Ok(report)
}

fn run(input: &Path, dir: &Path, opposite: bool, replay: bool) -> Result<Value> {
    let (reference, network, mapped) = lower(&fs::read_to_string(input)?, opposite)?;
    if !replay {
        if let Some(parent) = dir.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(dir).wrap_err("expected a fresh output directory")?;
    }
    for (name, plan) in [("reference.json", &reference), ("mapped.json", &mapped)] {
        let file = dir.join(name);
        let bytes = serde_json::to_vec_pretty(plan)?;
        if replay {
            ensure!(fs::read(file)? == bytes, "changed {name}");
        } else {
            fs::write(file, bytes)?;
        }
    }
    let nor = check(
        Command::new(Path::new(ROOT).join("formal/.lake/build/bin/nor-check"))
            .arg(dir.join("reference.json"))
            .arg(dir.join("mapped.json")),
        "ACCEPTED 256 assignments, equal named NOR outputs",
    )?;
    if replay {
        return physical(dir, None, opposite);
    }
    let candidates = if opposite {
        word::search_opposite(&network)?
    } else {
        word::search(&network)?
    };
    let mut rejected = vec![];
    for c in &candidates {
        let staging = dir.join(format!("lane-{}", c.lane));
        match physical(&staging, Some(c), opposite) {
            Ok(verified) => {
                for name in ["layout.rcell", "layout.outputs.json", "layout.nbt"] {
                    fs::rename(staging.join(name), dir.join(name))?;
                }
                fs::remove_dir(staging)?;
                let report = json!({
                    "mode":"cold joint placement", "opposite":opposite, "physical_rows":network.rows.len(),
                    "lean_nor":nor.trim(), "routed_candidates":candidates.len(),
                    "lane":c.lane,"placements_in_lane":c.placements,
                    "routing_rounds":c.routing_rounds,"initial_blocks":c.initial_blocks,
                    "rejected":rejected,"verified":verified
                });
                fs::write(dir.join("result.json"), serde_json::to_vec_pretty(&report)?)?;
                return Ok(report);
            }
            Err(e) => rejected.push(format!("lane {} {e:#}", c.lane)),
        }
    }
    bail!("no verified candidate {rejected:?}")
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut opposite = false;
    let mut replay = false;
    let usage = "usage: cargo spec-adder4 INPUT.v DIR [--opposite] [--replay]";
    ensure!(args.len() >= 2, "{usage}");
    for arg in &args[2..] {
        match arg.as_str() {
            "--opposite" if !opposite => opposite = true,
            "--replay" if !replay => replay = true,
            _ => bail!("{usage}"),
        }
    }
    let report = run(Path::new(&args[0]), Path::new(&args[1]), opposite, replay)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn specialization_checks_function_and_carry() -> Result<()> {
        let src = include_str!("support/rtl/adder4.v");
        let (_, _, mut plan) = lower(src, false)?;
        plan.outputs[4].1 = plan.outputs[0].1;
        assert!(verify_contract(&plan).is_err());
        assert!(lower(&src.replace("a + b", "a + a"), true).is_err());
        Ok(())
    }
}
