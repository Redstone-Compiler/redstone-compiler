//! Apply the static bound when the solver configuration meets its hypotheses.

pub(super) use super::super::shared::block_bound::netlist_outputs;
pub use super::super::shared::block_bound::{block_bound, BlockBound};

/// The static block bound for this solve, when `ExactTuning::static_block_bound`
/// is on and the instance matches the theorem's hypotheses: a combinational
/// netlist whose every input has its lever in the box and whose every output
/// is the whole function observed on dust, a repeater or a torch, with the
/// built-in model. `None` otherwise. The support term also needs dust on a
/// solid block (Lean `DustOnSolid`), which the built-in model requires (rule
/// "가루·리피터·바닥 토치는 아래 칸이 블록이어야 함").
pub(super) fn static_floor(
    netlist: &super::NorNetlist,
    config: &super::ExactPlacerConfig,
) -> Option<usize> {
    let raw = config.model_params.get("raw_truth_bits") == Some(&rsdsl::IValue::Bool(true));
    let applies = config.tuning.static_block_bound
        && config.model_file.is_none()
        && netlist.state.is_empty()
        && config.carry.is_none()
        && config.absent_inputs.is_empty()
        && config.observations.is_none()
        && config.output_care.is_empty()
        && !config.project_cared_electrical_rows
        && config.solid_observations.is_empty()
        && !raw;
    if !applies {
        return None;
    }
    let (n, outputs) = netlist_outputs(netlist);
    if n == 0 || n > 6 || outputs.is_empty() {
        return None;
    }
    let bound = block_bound(n, &outputs, 8, config.tuning.torch_bound_max_states.max(1));
    Some(bound.value)
}

/// Weight of one block in the objective (`block_cost`, default 1).
pub(super) fn block_weight(config: &super::ExactPlacerConfig) -> i64 {
    match config.model_params.get("block_cost") {
        Some(rsdsl::IValue::Int(k)) => *k,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u64 = 0b1010;
    const B: u64 = 0b1100;

    #[test]
    fn two_input_bounds() {
        let b = |f: u64| block_bound(2, &[f], 8, 1_000_000);
        assert_eq!(b(A | B).value, 4); // OR: 2 levers, block, dust
        assert_eq!(b(!(A | B) & 15).value, 4); // NOR: 2 levers, block, torch
        assert_eq!(b(A & B).value, 9); // AND
        assert_eq!(b(!(A & B) & 15).value, 8); // NAND: 7 + the output dust's block
        assert_eq!(b(A ^ B).value, 9); // XOR
        assert_eq!(block_bound(1, &[0b01], 8, 1000).value, 3); // NOT
    }

    /// The same table as Lean `blockBoundSupp_table1` / `blockBoundSupp_table2`
    /// (`Domain/SupportBound.lean`; `blockBound_table2` without the support term
    /// has 7 for NAND, mask 7).
    #[test]
    fn matches_lean_tables() {
        let one: Vec<usize> = (0..4).map(|f| block_bound(1, &[f], 6, 1_000_000).value).collect();
        assert_eq!(one, [3, 3, 3, 3]);
        let two: Vec<usize> = (0..16).map(|f| block_bound(2, &[f], 6, 1_000_000).value).collect();
        assert_eq!(two, [4, 4, 6, 4, 6, 4, 9, 8, 9, 11, 4, 5, 4, 5, 4, 4]);
        let support: Vec<bool> = (0..16).map(|f| block_bound(2, &[f], 6, 1_000_000).support).collect();
        assert_eq!(support.iter().filter(|&&s| s).count(), 1);
        assert!(support[7]);
        // Half adder (sum, carry).
        assert_eq!(block_bound(2, &[0b0110, 0b1000], 6, 1_000_000).value, 11);
    }
}
