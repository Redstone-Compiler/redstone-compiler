//! Infer the complete storage netlist from the compiler's typed RTL.
use std::collections::{HashMap, HashSet};

use eyre::{ensure, Result};
use redstone_compiler::verilog::parser::parse_module;
use redstone_compiler::verilog::rtl::{lower_rtl_module, RtlSignalKind};
use redstone_compiler::verilog::synth::{synthesize_module, SynthCell};

pub struct Latch {
    pub d: usize,
    pub enable: usize,
    pub q: String,
}

pub struct Netlist {
    pub module: String,
    pub inputs: Vec<String>,
    pub data: Vec<usize>,
    pub enables: Vec<usize>,
    pub cells: Vec<Latch>,
}

fn pin(name: &str, width: usize, bit: usize) -> String {
    if width == 1 {
        name.to_owned()
    } else {
        format!("{name}_{bit}")
    }
}

pub fn infer(source: &str) -> Result<Netlist> {
    let ast = parse_module(source)?;
    ensure!(
        ast.instances.is_empty() && ast.assignments.is_empty(),
        "expected a flat module containing only latch processes"
    );
    let rtl = lower_rtl_module(&ast)?;
    let synth = synthesize_module(&rtl)?;
    ensure!(!synth.cells.is_empty(), "no latch processes found");

    // Every signal must appear exactly once in the port list. Keep indices
    // in port order, independent of declaration and process order.
    let mut ports = HashSet::new();
    let mut names = HashSet::new();
    let mut inputs = vec![];
    let mut offsets = HashMap::new();
    for p in &rtl.ports {
        ensure!(ports.insert(p.signal), "duplicate port {}", p.name);
        let s = &rtl.signals[p.signal.signal.0];
        ensure!(
            matches!(s.kind, RtlSignalKind::Input | RtlSignalKind::RegOutput),
            "expected input or output reg for {}",
            p.name
        );
        if s.kind == RtlSignalKind::Input {
            offsets.insert(p.signal, inputs.len());
        }
        for i in 0..s.width {
            let bit = pin(&s.name, s.width, i);
            ensure!(names.insert(bit.clone()), "ambiguous flattened pin {bit}");
            if s.kind == RtlSignalKind::Input {
                inputs.push(bit);
            }
        }
    }
    ensure!(
        ports.len() == rtl.signals.len(),
        "all declarations must be ports"
    );

    let mut drivers = HashMap::new();
    let mut data = HashSet::new();
    let mut enables = HashSet::new();
    for cell in synth.cells {
        let SynthCell::DLatch {
            output,
            data: d,
            enable,
        } = cell
        else {
            eyre::bail!("edge-triggered storage requires a different mapping");
        };
        ensure!(
            rtl.signals[output.signal.0].kind == RtlSignalKind::RegOutput,
            "latch destination must be output reg"
        );
        ensure!(
            offsets.contains_key(&d) && offsets.contains_key(&enable),
            "data and enable must be input ports"
        );
        ensure!(
            rtl.signal_width(enable)? == 1 && rtl.signal_width(d)? == rtl.signal_width(output)?,
            "expected scalar enable and equal data/output widths"
        );
        ensure!(
            drivers.insert(output, (d, enable)).is_none(),
            "multiple drivers for {}",
            rtl.signal_name(output)?
        );
        data.insert(d);
        enables.insert(enable);
    }

    let mut result = Netlist {
        module: rtl.name.clone(),
        inputs,
        data: vec![],
        enables: vec![],
        cells: vec![],
    };
    let mut taps = HashSet::new();
    for p in &rtl.ports {
        let width = rtl.signal_width(p.signal)?;
        if let Some(&start) = offsets.get(&p.signal) {
            match (data.contains(&p.signal), enables.contains(&p.signal)) {
                (true, false) => result.data.extend(start..start + width),
                (false, true) => result.enables.push(start),
                _ => eyre::bail!(
                    "input {} must serve exactly one role, data or enable",
                    p.name
                ),
            }
        } else {
            let &(d, enable) = drivers
                .get(&p.signal)
                .ok_or_else(|| eyre::eyre!("undriven output {}", p.name))?;
            ensure!(
                taps.insert((d, enable)),
                "duplicate data and enable pair for {}",
                p.name
            );
            for i in 0..width {
                result.cells.push(Latch {
                    d: offsets[&d] + i,
                    enable: offsets[&enable],
                    q: pin(&p.name, width, i),
                });
            }
        }
    }
    ensure!(
        result.cells.len() <= 256,
        "at most 256 storage bits per layout"
    );
    Ok(result)
}
