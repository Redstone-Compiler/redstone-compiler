//! Topologically ordered combinational NOR operations with named ports.
use eyre::{ensure, ContextCompat};
use redstone_compiler::transform::place_and_route::local_placer::shared::{NetDriver, NorNetlist};

/// Each row after the primary inputs computes NOR over earlier rows.
#[derive(Clone, PartialEq, Eq, serde::Serialize)]
pub struct Plan {
    pub inputs: Vec<String>,
    pub rows: Vec<Vec<usize>>,
    pub outputs: Vec<(String, usize)>,
}

impl Plan {
    pub fn from_netlist(netlist: &NorNetlist) -> eyre::Result<Self> {
        let netlist = netlist.flatten_positive_logic()?;
        let inputs = netlist.input_names();
        let mut rows = vec![Vec::new(); inputs.len()];
        let mut remap = Vec::new();
        for net in &netlist.nets {
            let id = if let NetDriver::Input(name) = &net.driver {
                inputs.binary_search(name).ok().context("unknown input")?
            } else {
                let sources = net
                    .gate_inputs
                    .iter()
                    .map(|&s| remap.get(s).copied().context("non-topological source"))
                    .collect::<eyre::Result<Vec<_>>>()?;
                ensure!(!sources.is_empty(), "empty gate");
                rows.push(sources);
                if net.driver == NetDriver::Or {
                    rows.push(vec![rows.len() - 1]);
                }
                rows.len() - 1
            };
            remap.push(id);
        }
        let mut outputs = netlist
            .outputs
            .into_iter()
            .map(|(name, id)| (name, remap[id]))
            .collect::<Vec<_>>();
        outputs.sort();
        Ok(Self {
            inputs,
            rows,
            outputs,
        })
    }

    /// Evaluate 64 independent input assignments in parallel.
    pub fn evaluate(&self, values: &mut [u64]) {
        for (i, sources) in self.rows.iter().enumerate().skip(self.inputs.len()) {
            values[i] = !sources.iter().fold(0, |mask, &s| mask | values[s]);
        }
    }
}
