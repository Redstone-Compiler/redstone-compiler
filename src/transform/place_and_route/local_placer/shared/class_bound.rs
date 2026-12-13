//! Truth tables and signal indices for the class-network relaxation.

use super::encode::SignalClass;
use super::netlist::NorNetlist;

/// The abstract problem: class truth tables (index 0 is unpowered), each
/// class's complement, the input classes and the observed output classes.
#[derive(Debug, Clone)]
pub(crate) struct ClassProblem {
    pub(crate) functions: Vec<u64>,
    pub(crate) complement: Vec<Option<usize>>,
    pub(crate) inputs: Vec<usize>,
    pub(crate) outputs: Vec<usize>,
    /// Number of input cases (bits of each function).
    pub(crate) cases: usize,
    /// `merged_dust()`: dust is the OR of its sources instead of a copy.
    pub(crate) merged: bool,
}

impl ClassProblem {
    pub(crate) fn new(
        classes: &[SignalClass],
        inputs: &[usize],
        outputs: &[usize],
        cases: usize,
        merged: bool,
    ) -> Self {
        Self {
            functions: classes.iter().map(|c| c.function).collect(),
            complement: classes.iter().map(|c| c.complement).collect(),
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
            cases,
            merged,
        }
    }

    /// The netlist's own vocabulary (`encode::vocabulary`); `None` when an
    /// output is constant (the encoder then adds a class this one lacks).
    pub(crate) fn of_netlist(netlist: &NorNetlist, merged: bool) -> Option<Self> {
        let classes = super::encode::vocabulary(netlist);
        let inputs: Vec<usize> = (0..classes.len()).filter(|&i| classes[i].input.is_some()).collect();
        let values = netlist.net_values();
        let mut outputs = Vec::new();
        for (_, net) in &netlist.outputs {
            let f = values[*net]
                .iter()
                .enumerate()
                .fold(0u64, |m, (k, &on)| m | (u64::from(on) << k));
            outputs.push(classes.iter().position(|c| c.function == f && f != 0)?);
        }
        if inputs.is_empty() || outputs.is_empty() {
            return None;
        }
        Some(Self::new(&classes, &inputs, &outputs, 1 << netlist.case_bits(), merged))
    }
}
