//! cargo spec-search xor2 target/xor --check
//! Or supply a combinational .v file, with e.g. --box 3x4x4.
#[path = "support/native_verify.rs"]
mod native_verify;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(test)]
use std::time::Duration;

use eyre::{ensure, eyre, Result, WrapErr};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::nbt::ToNBT;
use redstone_compiler::transform::place_and_route::local_placer::spec_search::{
    self, ExactLayout, NorNetlist, Profile, SearchConfig,
};
use redstone_compiler::world::position::DimSize;
use redstone_compiler::world::simulator::Simulator;
use redstone_compiler::world::World;
use serde_json::json;

fn source(arg: &str) -> Result<(String, DimSize)> {
    let gate = |args: &str, expr: &str| {
        format!("module cell_top({args}, y); input {args}; output y; assign y = {expr}; endmodule")
    };
    let two = "a,b";
    let default = DimSize(2, 4, 3);
    Ok(match arg {
        "inverter" => (gate("a", "~a"), DimSize(1, 3, 2)),
        "and2" => (gate(two, "a & b"), default),
        "nand2" => (gate(two, "~(a & b)"), default),
        "nor2" => (gate(two, "~(a | b)"), default),
        "or2" => (include_str!("support/rtl/or2.v").into(), default),
        "xor2" => (gate(two, "a ^ b"), DimSize(2, 6, 4)),
        "full_adder" => (
            include_str!("support/rtl/full_adder.v").into(),
            DimSize(5, 5, 5),
        ),
        "half_adder" => (
            include_str!("support/rtl/half_adder.v").into(),
            DimSize(3, 6, 4),
        ),
        "mux" => (gate("a,b,s", "(a & ~s) | (b & s)"), DimSize(3, 6, 4)),
        path => (
            fs::read_to_string(path).wrap_err("expected a built-in example or a Verilog file")?,
            DimSize(3, 4, 4),
        ),
    })
}

fn lower(source: &str, name: &str) -> Result<NorNetlist> {
    let graph = LogicalDesign::from_verilog_source_named(source, name)?
        .lower_flat_logic_graph()?
        .prepare_place()?;
    NorNetlist::from_logic_graph(&graph)
}

fn bounds(stdout: &str, blocks: Option<usize>) -> Result<String> {
    let field = |key: &str| {
        stdout
            .lines()
            .filter_map(|s| s.strip_prefix(key))
            .collect::<Vec<_>>()
    };
    let (l, u) = (field("L="), field("U="));
    ensure!(
        l.len() == 1
            && stdout
                .lines()
                .any(|s| s.starts_with("anytime-check ") && s.contains(": ACCEPTED,")),
        "missing checker verdict"
    );
    if let Some(b) = blocks {
        ensure!(
            u == [b.to_string()] && l[0].parse::<usize>()? <= b,
            "checker witness mismatch"
        );
    } else {
        ensure!(
            u.is_empty() && (l[0] == "inf" || l[0].parse::<usize>().is_ok()),
            "unexpected checker bounds"
        );
    }
    Ok(l[0].to_owned())
}

fn export(
    layout: &ExactLayout,
    inputs: &[String],
    outputs: &[(String, u64)],
) -> Result<(Vec<u8>, serde_json::Value, String)> {
    let doc = layout.to_rcell("native");
    let build = doc.build()?;
    ensure!(build.auto_supports.is_empty(), "unexpected supports");
    let sim = Simulator::from_settled_with_limits_and_trace(
        &World::from(&build.world),
        4096,
        2_000_000,
        0,
    )?;
    let bytes = sim.world().to_nbt().to_gzip_bytes()?;
    let pins = doc.interface_json();
    let count = native_verify::verify_nbt(&bytes, &pins, inputs, outputs)?;
    ensure!(
        count == layout.cells.len(),
        "NBT block count changed on export"
    );
    Ok((bytes, pins, doc.to_string()))
}

fn time_ms(value: &str) -> Result<u64> {
    if let Some(ms) = value.strip_suffix("ms") {
        return Ok(ms.parse()?);
    }
    let seconds: u64 = value
        .strip_suffix('s')
        .ok_or_else(|| eyre!("use --time 500ms or --time 60s"))?
        .parse()?;
    seconds
        .checked_mul(1000)
        .ok_or_else(|| eyre!("time overflow"))
}

const USAGE: &str = "cargo spec-search EXAMPLE_OR_FILE [NEW_DIR] [--profile default|fast|prove|benchmark] [--box XxYxZ] [--time 60s | --ms N] [--nodes N] [--check] [--geo-certificate FILE]";

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    let name = args.next().ok_or_else(|| eyre!("usage: {USAGE}"))?;
    if name == "--help" || name == "-h" {
        println!(
            "{USAGE}\nprove and benchmark enable Lean replay. Checker time is outside --time."
        );
        return Ok(());
    }
    let dir = args
        .next_if(|arg| !arg.starts_with("--"))
        .map(PathBuf::from);
    let (rtl, mut dim) = source(&name)?;
    let mut profile = Profile::Default;
    let (mut ms, mut nodes, mut check, mut geo) = (None, None, false, None);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| eyre!("missing value for {arg}"));
        match arg.as_str() {
            "--profile" => profile = value()?.parse()?,
            "--geo-certificate" => geo = Some(PathBuf::from(value()?)),
            "--check" => check = true,
            "--nodes" => nodes = Some(value()?.parse()?),
            "--time" | "--ms" => {
                ensure!(ms.is_none(), "choose one time limit");
                ms = Some(if arg == "--ms" {
                    value()?.parse()?
                } else {
                    time_ms(&value()?)?
                });
            }
            "--box" => {
                let fields = value()?
                    .split('x')
                    .map(str::parse::<usize>)
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(fields.len() == 3, "expected XxYxZ");
                dim = DimSize(fields[0], fields[1], fields[2]);
            }
            _ => eyre::bail!("unknown argument {arg}"),
        }
    }
    let mut config = SearchConfig::new(profile);
    if let Some(ms) = ms {
        config.time_ms = ms;
    }
    if let Some(nodes) = nodes {
        config.max_nodes = nodes;
    }
    config.geo_certificate = geo;
    check |=
        matches!(profile, Profile::Prove | Profile::Benchmark) || config.geo_certificate.is_some();
    let netlist = lower(&rtl, &name)?;
    let dir = if let Some(dir) = dir {
        dir
    } else {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let dir = PathBuf::from(format!("target/spec-search/{stamp}-{}", std::process::id()));
        eprintln!("output directory {}", dir.display());
        dir
    };
    let inputs = netlist.input_names();
    fs::create_dir_all(&dir)?;
    ensure!(
        fs::read_dir(&dir)?.next().is_none(),
        "use an empty output directory"
    );
    let cert = dir.canonicalize()?.join("certificate.json");
    let r = spec_search::search_with_config(&netlist, dim, &config, &cert)?;
    if let Some(layout) = &r.layout {
        let (bytes, pins, rcell) = export(layout, &inputs, &r.outputs)?;
        fs::write(dir.join("layout.nbt"), bytes)?;
        fs::write(
            dir.join("layout.outputs.json"),
            serde_json::to_vec_pretty(&pins)?,
        )?;
        fs::write(dir.join("layout.rcell"), rcell)?;
    }
    let geo = if let Some((bound, log)) = &r.geo_replay {
        fs::write(dir.join("geo-checker.log"), log)?;
        ensure!(
            r.blocks.is_none_or(|b| *bound as usize <= b),
            "geometric bound exceeds witness"
        );
        Some(*bound)
    } else {
        None
    };
    let tree_lower = if check {
        let out = Command::new(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("formal/.lake/build/bin/anytime-check"),
        )
        .arg(&cert)
        .output()
        .wrap_err("build formal/anytime-check with lake first")?;
        let stdout = String::from_utf8(out.stdout)?;
        fs::write(dir.join("checker.log"), &stdout)?;
        ensure!(
            out.status.success(),
            "Lean rejected certificate: {stdout} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(bounds(&stdout, r.blocks)?)
    } else {
        None
    };
    let lower = match (tree_lower.as_deref(), geo) {
        (Some(l), Some(g)) if l != "inf" => Some(l.parse::<u32>()?.max(g).to_string()),
        _ => tree_lower.clone(),
    };
    let status = match (lower.as_deref(), r.blocks) {
        (Some("inf"), None) => "infeasible",
        (Some(l), Some(b)) if l.parse::<usize>()? == b => "optimal",
        (_, Some(_)) => "feasible",
        _ => "unknown",
    };
    let report = json!({
        "engine": "spec_search",
        "settings": r.settings,
        "check": check,
        "tree_lower": tree_lower,
        "geo_lower": geo,
        "model": "Spec",
        "seeded": false,
        "status": status,
        "box": [dim.0, dim.1, dim.2],
        "inputs": inputs,
        "outputs": r.outputs,
        "checked_lower": lower,
        "blocks_including_levers": r.blocks,
        "nodes": r.nodes,
        "expanded": r.expanded,
        "cover_visits": r.cover_visits,
        "cover_blocks": r.cover_blocks,
        "nbt_transitions": if r.layout.is_some() { 1usize << (inputs.len()*2) } else { 0 },
    });
    fs::write(dir.join("result.json"), serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_limits_and_unsupported_floor() -> Result<()> {
        assert_eq!(time_ms("60s")?, 60_000);
        assert_eq!(time_ms("31ms")?, 31);
        for bad in ["2", "0.1s", "-1ms", "18446744073709551615s"] {
            assert!(time_ms(bad).is_err());
        }
        assert!("proof".parse::<Profile>().is_err());
        let mut cfg = SearchConfig::new(Profile::Benchmark);
        assert_eq!((cfg.time_ms, cfg.max_nodes), (10000, 1000));
        let (rtl, dim) = source("half_adder")?;
        cfg.geo_certificate = Some("irrelevant.txt".into());
        let err = spec_search::search_with_config(&lower(&rtl, "half_adder")?, dim, &cfg, Path::new(""))
            .err().expect("reject non-XOR instance");
        assert!(err.to_string().contains("requires exactly XOR2"));
        Ok(())
    }

    #[test]
    fn reject_partial_or_inconsistent_checks() {
        let verdict = "anytime-check c: ACCEPTED, instance";
        let accepted = |s: &str, b| bounds(&format!("{s}\n{verdict}"), b);
        assert_eq!(accepted("L=11\nU=15", Some(15)).unwrap(), "11");
        assert_eq!(accepted("L=inf", None).unwrap(), "inf");
        for invalid in [
            "L=11",
            "L=16\nU=15",
            "L=11\nU=rejected",
            "L=11\nU=18",
            "L=11\nL=15\nU=15",
            "L=inf\nU=15",
        ] {
            assert!(accepted(invalid, Some(15)).is_err());
        }
        assert!(bounds("L=11\nU=15", Some(15)).is_err());
    }

    #[test]
    fn rejects_unsupported_instances() -> Result<()> {
        let oversized = lower(
            "module g(a,b,c,d,y); input a,b,c,d; output y; assign y=a&b&c&d; endmodule",
            "wide.v",
        )?;
        let (text, dim) = source("and2")?;
        let small = lower(&text, "small.v")?;
        for (net, size) in [
            (&oversized, dim),
            (&small, DimSize(0, 1, 1)),
            (&small, DimSize(1, 1, 129)),
        ] {
            assert!(spec_search::search(net, size, Duration::ZERO, 1, Path::new("")).is_err());
        }
        Ok(())
    }

    #[test]
    fn cold_rtl_to_verified_half_adder() -> Result<()> {
        let (text, dim) = source("half_adder")?;
        let net = lower(&text, "test.v")?;
        let path = std::env::temp_dir().join(format!("native-ha-{}.json", std::process::id()));
        let result = spec_search::search(&net, dim, Duration::from_secs(30), 1000, &path)?;
        let cert: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        fs::remove_file(path)?;
        assert_eq!(result.cover_blocks, Some(15));
        assert_eq!(result.blocks, Some(15));
        assert!(result.expanded > 0 && result.nodes <= 1000);
        assert_eq!(cert["outputs"], json!([8, 6]));
        assert_eq!(cert["witness"]["pins"], "phi");
        assert_eq!(cert["witness"]["blocks"], 15);
        export(
            &result.layout.unwrap(),
            &["a".into(), "b".into()],
            &[("carry".into(), 8), ("sum".into(), 6)],
        )?;
        Ok(())
    }
}
