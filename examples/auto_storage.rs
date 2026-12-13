//! Automatic mapping for flat level-sensitive Verilog storage arrays.
//! See docs/auto_storage.md for the supported subset and drive protocol.

#[path = "support/storage_place.rs"]
mod storage_place;
#[path = "support/storage_rtl.rs"]
mod storage_rtl;

use std::fs;
use std::path::Path;

use eyre::{ensure, Result, WrapErr};
use redstone_compiler::nbt::{NBTRoot, ToNBT};
use redstone_compiler::output::PlacedWorld;
use redstone_compiler::world::block::BlockKind;
use redstone_compiler::world::position::{DimSize, Position};
use redstone_compiler::world::simulator::{Simulator, MANUAL_INPUT_IDLE_CYCLES};
use redstone_compiler::world::World;
use serde_json::{json, Value};
use storage_place::place;
use storage_rtl::{infer, Netlist};

// Match the viewer's interactive simulation limits.
fn limits(world: &World) -> (usize, usize) {
    let n = world.blocks.len();
    (
        (n / 8).clamp(256, 10_000),
        (n * 48).clamp(10_000, 5_000_000),
    )
}

fn export(layout: &PlacedWorld) -> Result<NBTRoot> {
    let world = World::from(&layout.world);
    let (cycles, events) = limits(&world);
    let sim = Simulator::from_settled_with_limits_and_trace(&world, cycles, events, 0)?;
    Ok(sim.world().to_nbt())
}

// Exercise each vector with data stable through both enable transitions.
// Include transparent changes and hold the complement after closing.
fn exercise(net: &Netlist, mut drive: impl FnMut(&[bool]) -> Result<()>) -> Result<()> {
    let mut state = vec![false; net.inputs.len()];
    let mut cycle = |target: &[bool]| -> Result<()> {
        for &d in &net.data {
            state[d] = target[d];
        }
        drive(&state)?;
        state.copy_from_slice(target);
        drive(&state)?;
        for &d in &net.data {
            state[d] = !state[d];
        }
        drive(&state)?;
        for &en in &net.enables {
            state[en] = false;
        }
        drive(&state)?;
        Ok(())
    };
    let n = net.inputs.len();
    if n <= 12 {
        for value in 0..1usize << n {
            let vector = (0..n).map(|i| value >> i & 1 != 0).collect::<Vec<_>>();
            cycle(&vector)?;
        }
    } else {
        // Use walking bits on wide buses and isolate each enable in turn.
        for &d in &net.data {
            let mut vector = vec![true; n];
            for &other in &net.data {
                vector[other] = other == d;
            }
            cycle(&vector)?;
        }
        for (i, &en) in net.enables.iter().enumerate() {
            let mut vector = vec![false; n];
            vector[en] = true;
            for (j, &d) in net.data.iter().enumerate() {
                vector[d] = (i + j) % 2 == 0;
            }
            cycle(&vector)?;
        }
    }
    Ok(())
}

fn replay(net: &Netlist, layout: &PlacedWorld, world: &World) -> Result<Value> {
    let (cycles, events) = limits(world);
    let mut sim =
        Simulator::from_preserving_torch_states_with_limits_and_trace(world, cycles, events, 0)?;
    let torches = world
        .blocks
        .iter()
        .filter_map(|(p, b)| b.kind.is_torch().then_some(*p))
        .collect::<Vec<_>>();
    let mut expected = vec![false; net.cells.len()];
    let mut drives = 0;
    let mut check = |sim: &Simulator, inputs: &[bool], step: usize| -> Result<()> {
        for (i, c) in net.cells.iter().enumerate() {
            if inputs[c.enable] {
                expected[i] = inputs[c.d];
            }
            let q = layout.outputs[i].position();
            let kind = sim.world()[q].kind;
            let Position(x, y, z) = q;
            ensure!(
                matches!(kind, BlockKind::Repeater {is_on,is_locked,..} if is_on==expected[i] && is_locked!=inputs[c.enable]),
                "drive {step}, {} expected {}, enable {}, got {kind:?}",
                c.q,
                expected[i],
                inputs[c.enable]
            );
            ensure!(
                sim.world()[Position(x + 1, y, z)].kind.is_powered() == expected[i],
                "drive {step}, wrong output pad for {}",
                c.q
            );
        }
        ensure!(
            !torches.iter().any(|&p| sim.is_torch_burned_out(p)),
            "drive {step}, enable torch burnout"
        );
        Ok(())
    };
    check(&sim, &vec![false; net.inputs.len()], 0)?;
    exercise(net, |inputs| {
        drives += 1;
        let states = layout
            .inputs
            .iter()
            .zip(inputs)
            .map(|(p, &v)| (p.position(), v))
            .collect();
        sim.change_state_with_limits(states, cycles, events)?;
        check(&sim, inputs, drives)?;
        sim.advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)?;
        Ok(())
    })?;
    let DimSize(x, y, z) = layout.world.size;
    Ok(json!({
        "module":net.module,"storage_bits":net.cells.len(),"data_bits":net.data.len(),"enables":net.enables.len(),
        "dim":[x,y,z],"volume":x*y*z,"blocks":world.blocks.len(),
        "physical":{"drives":drives,"idle_cycles":MANUAL_INPUT_IDLE_CYCLES,"all_switch_vectors":net.inputs.len()<=12}
    }))
}

fn run(source: &str, dir: &Path, read_only: bool) -> Result<Value> {
    let net = infer(source)?;
    let layout = place(&net);
    let nbt = export(&layout)?;
    let path = dir.join("circuit.nbt");
    let pins = dir.join("circuit.outputs.json");
    let mut meta = json!(layout.metadata());
    meta["inputs"] = json!(layout.inputs);
    if !read_only {
        fs::create_dir(dir).wrap_err("expected a fresh directory with an existing parent")?;
        fs::write(&path, nbt.to_gzip_bytes()?)?;
        fs::write(&pins, serde_json::to_vec_pretty(&meta)?)?;
    }
    let saved = NBTRoot::from_nbt_bytes(&fs::read(path)?)?;
    ensure!(
        json!(saved) == json!(nbt),
        "NBT differs from current RTL mapping"
    );
    ensure!(
        serde_json::from_slice::<Value>(&fs::read(pins)?)? == meta,
        "pin map differs from current RTL mapping"
    );
    let report = replay(&net, &layout, &saved.to_world())?;
    if !read_only {
        fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(report)
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (input, dir, replay) = match args.as_slice() {
        [input, dir] => (input, dir, false),
        [input, dir, flag] if flag == "--replay" => (input, dir, true),
        _ => eyre::bail!("usage: auto_storage INPUT.v DIR [--replay]"),
    };
    let report = run(&fs::read_to_string(input)?, Path::new(dir), replay)?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify(source: &str) -> Result<(PlacedWorld, Value)> {
        let net = infer(source)?;
        let layout = place(&net);
        let nbt = export(&layout)?.to_gzip_bytes()?;
        let report = replay(&net, &layout, &NBTRoot::from_nbt_bytes(&nbt)?.to_world())?;
        Ok((layout, report))
    }

    #[test]
    fn two_outputs_share_the_same_data_levers() -> Result<()> {
        let source = include_str!("support/rtl/storage.v");
        let (layout, report) = verify(source)?;
        assert_eq!(layout.inputs.len(), 10);
        assert_eq!(layout.outputs.len(), 16);
        assert_eq!(report["physical"]["drives"], 4096);
        assert_eq!(report["physical"]["all_switch_vectors"], true);
        Ok(())
    }

    #[test]
    fn renaming_and_reordering_preserve_bindings() -> Result<()> {
        let source = "module renamed(result, gate, payload);
            input [4:0] payload; output reg [4:0] result; input gate;
            always @(*) begin if (gate) begin result <= payload; end end endmodule";
        let (layout, report) = verify(source)?;
        assert_eq!(layout.inputs[0].name, "gate");
        assert_eq!(layout.inputs[5].name, "payload_4");
        assert_eq!(layout.outputs[4].name, "result_4");
        assert_eq!(report["dim"][2], 2);
        assert_eq!(report["storage_bits"], 5);
        Ok(())
    }

    #[test]
    fn sparse_crossings_and_mixed_widths() -> Result<()> {
        let source = "module arbitrary(x, v, more, sel, y, side, a, b, c, d);
            input [1:0] v; input [2:0] more; input x,y,sel,side;
            output reg [1:0] a,b; output reg [2:0] c; output reg d;
            always @(*) begin if (y) begin d <= side; end end
            always @(*) begin if (sel) begin c <= more; end end
            always @(*) begin if (x) begin b <= v; end end
            always @(*) begin if (y) begin a <= v; end end endmodule";
        let (layout, report) = verify(source)?;
        assert_eq!(layout.outputs[0].name, "a_0");
        assert_eq!(layout.outputs.last().unwrap().name, "d");
        assert_eq!(report["data_bits"], 6);
        assert_eq!(report["storage_bits"], 8);
        assert_eq!(report["enables"], 3);
        Ok(())
    }

    #[test]
    fn disjoint_buses_reuse_columns() -> Result<()> {
        let source = "module bank(a,b,c,d,v,w,one,two,three,four);
            input a,b,c,d; input [1:0] v,w; output reg [1:0] one,two,three,four;
            always @(*) begin if (a) begin one <= v; end end
            always @(*) begin if (b) begin two <= v; end end
            always @(*) begin if (c) begin three <= w; end end
            always @(*) begin if (d) begin four <= w; end end endmodule";
        let (layout, report) = verify(source)?;
        assert_eq!(layout.inputs[4].position[0], layout.inputs[6].position[0]);
        assert_ne!(layout.inputs[4].position[1], layout.inputs[6].position[1]);
        assert_eq!(report["dim"], json!([8, 15, 4]));
        Ok(())
    }

    #[test]
    fn private_arrays_fold_when_smaller() -> Result<()> {
        let source = "module p(load,x,z); input load; input [7:0] x; output reg [7:0] z;
            always @(*) begin if (load) begin z <= x; end end endmodule";
        let (_, report) = verify(source)?;
        assert_eq!(report["dim"], json!([13, 5, 2]));
        assert_eq!(report["blocks"], 81);
        Ok(())
    }

    #[test]
    fn long_shared_tracks_and_lock_rails() -> Result<()> {
        let mut ports = vec!["payload".to_owned()];
        let mut body = "input [16:0] payload;".to_owned();
        for n in 0..7 {
            ports.push(format!("load{n}, saved{n}"));
            body += &format!(
                " input load{n}; output reg [16:0] saved{n};
                always @(*) begin if (load{n}) begin saved{n} <= payload; end end"
            );
        }
        let (_, report) = verify(&format!(
            "module bank({}); {body} endmodule",
            ports.join(",")
        ))?;
        assert_eq!(report["storage_bits"], 119);
        assert_eq!(report["physical"]["all_switch_vectors"], false);
        Ok(())
    }

    const SINGLE: &str = "module m(i,g,o); input i,g; output reg o;
        always @(*) begin if (g) begin o <= i; end end endmodule";

    #[test]
    fn broken_lock_is_detected_in_saved_world() -> Result<()> {
        let net = infer(SINGLE)?;
        let layout = place(&net);
        let mut world = export(&layout)?.to_world();
        let Position(x, y, z) = layout.outputs[0].position();
        world.blocks.retain(|(p, _)| *p != Position(x, y - 1, z));
        assert!(replay(&net, &layout, &world).is_err());
        Ok(())
    }

    #[test]
    fn reject_edge_triggered_and_unsupported_logic() {
        for source in [
            "module m(i,g,o); input i,g; output reg o; always @(posedge g) begin o <= i; end endmodule",
            "module m(i,g,o); input [2:0] i; input g; output reg [2:0] o; always @(posedge g) begin o <= i; end endmodule",
            "module m(i,o); input i; output o; assign o=i; endmodule",
            &SINGLE.replace("o <= i","o <= ~i"),
            &SINGLE.replace("o <= i","o <= o"),
            &SINGLE.replace("input i,g;","input [1:0] i; input g;"),
            &SINGLE.replace("input i,g;","input i; input [1:0] g;"),
            &SINGLE.replace("endmodule","always @(*) begin if (g) begin o <= i; end end endmodule"),
            &SINGLE.replace("endmodule","another instance(.i(i),.o(o)); endmodule"),
            &SINGLE.replace("endmodule","assign o=i; endmodule"),
            "module m(v,v_0,o); input [1:0] v; input v_0; output reg [1:0] o;
             always @(*) begin if (v_0) begin o <= v; end end endmodule",
        ] {
            assert!(infer(source).is_err(),"accepted {source}");
        }
    }
}
