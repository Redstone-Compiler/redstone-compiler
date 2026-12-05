//! Static lower bound on the number of non-air blocks of any S0 layout
//! (levers, torches, blocks, dust, repeaters) that implements a combinational
//! function, independent of the box and of the solver model Φ.
//!
//! This mirrors `blockBoundSupp` of `formal/RedstoneFormal/Domain/SupportBound.lean`
//! (`blockBound` of `Domain/BlockBound.lean` plus the support term), where the
//! bound is proved sound on the physical semantics; see
//! `docs/block_lower_bound.md` for the theorem, its assumptions and the
//! measured gaps. In short, with `n` inputs:
//!
//! * every torch is the NOR of a fixed set of levers and earlier torches and
//!   every observed signal is an OR of levers and torches (OR-closure, proved);
//! * `D` distinct torch functions need `D` torches on `D` distinct blocks, and
//!   every lever needs a block, so at least `max(1, D)` blocks;
//! * a dust or repeater is needed when an output is not a torch function or
//!   some torch reads two torches (only one can stand under its block).
//!
//! The bound is `n + N + max(1, N) + w + s` where `N` is the fewest distinct torch
//! functions that make every output an OR of levers and torches, `w = 1`
//! unless some set of `N` functions builds every output as a torch, each torch
//! reading at most one earlier torch, and `s = 1` when every covering set of `N`
//! functions has an output that forces the output wire's support block or a
//! second wire (`supportForced`, Lean `Domain/SupportBound.lean`: dust stands on
//! a block, and dust on a torch's block turns that torch off whenever the output
//! is on). Of the one- and two-input functions only NAND rises (7 → 8).

use std::collections::HashSet;

/// The bound and how it was reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockBound {
    /// Lower bound on non-air blocks (levers included).
    pub value: usize,
    /// Fewest distinct torch functions `N` (or the depth searched, if not complete).
    pub gates: usize,
    /// Whether a dust or repeater is forced at `N` torch functions.
    pub wire: bool,
    /// Whether the output wire's support block (or a second wire) is forced
    /// (`supportForced` of Lean `Domain/SupportBound.lean`).
    pub support: bool,
    /// False when a state or depth cap stopped the search; `value` is then
    /// the weaker bound for "more than `gates - 1` torch functions".
    pub complete: bool,
}

fn input_masks(n: usize) -> Vec<u64> {
    (0..n)
        .map(|i| {
            (0..1usize << n)
                .filter(|c| c >> i & 1 == 1)
                .fold(0u64, |m, c| m | 1 << c)
        })
        .collect()
}

/// Every OR of a subset of `gens` (the empty OR is 0).
fn or_closure(gens: impl IntoIterator<Item = u64>) -> HashSet<u64> {
    let mut set = HashSet::from([0u64]);
    for g in gens {
        let grown: Vec<u64> = set.iter().map(|&x| x | g).collect();
        set.extend(grown);
    }
    set
}

/// The bound for `n` inputs (`n <= 6`) and outputs given as truth-table masks
/// (bit `c` = value in input case `c`, input `i` = bit `i` of `c`).
pub fn block_bound(n: usize, outputs: &[u64], max_gates: usize, max_states: usize) -> BlockBound {
    assert!(n <= 6);
    let cases = 1usize << n;
    let full = if cases >= 64 { u64::MAX } else { (1u64 << cases) - 1 };
    let inputs = input_masks(n);
    let base = or_closure(inputs.iter().copied());
    let covers = |set: &[u64]| {
        let closure = or_closure(inputs.iter().chain(set).copied());
        (outputs.iter().all(|f| closure.contains(f)), closure)
    };
    let value = |gates: usize, wire: bool| n + gates + gates.max(1) + usize::from(wire);
    let incomplete = |gates: usize| BlockBound {
        value: value(gates, false),
        gates,
        wire: false,
        support: false,
        complete: false,
    };

    // N: breadth-first over sets of distinct torch functions.
    let mut layer: Vec<Vec<u64>> = vec![Vec::new()];
    let mut seen: HashSet<Vec<u64>> = HashSet::from([Vec::new()]);
    let mut found = None;
    for depth in 0..=max_gates {
        if layer.iter().any(|set| covers(set).0) {
            found = Some(depth);
            break;
        }
        let mut next = Vec::new();
        for set in &layer {
            let (_, closure) = covers(set);
            if depth == max_gates {
                continue;
            }
            for &c in &closure {
                let g = !c & full;
                if set.contains(&g) {
                    continue;
                }
                let mut grown = set.clone();
                grown.push(g);
                grown.sort_unstable();
                if seen.insert(grown.clone()) {
                    next.push(grown);
                }
            }
            if seen.len() > max_states {
                return incomplete(depth + 1);
            }
        }
        if depth == max_gates {
            return incomplete(depth + 1);
        }
        layer = next;
    }
    let gates = found.unwrap();

    // s: every covering set of `gates` functions has an output that is not a
    // member, meets every member, and is not an OR of inputs and one member.
    let support = gates >= 1
        && layer.iter().filter(|set| covers(set).0).all(|set| {
            outputs.iter().any(|&f| {
                !set.contains(&f)
                    && set.iter().all(|&m| f & m != 0)
                    && !std::iter::once(0)
                        .chain(set.iter().copied())
                        .any(|h| or_closure(inputs.iter().copied().chain([h])).contains(&f))
            })
        });

    // w: is there a set of `gates` functions, each the NOR of an OR of levers
    // and at most one earlier torch, containing every output?
    let mut layer: Vec<Vec<u64>> = vec![Vec::new()];
    let mut seen: HashSet<Vec<u64>> = HashSet::from([Vec::new()]);
    for _ in 0..gates {
        let mut next = Vec::new();
        for set in &layer {
            for &u in &base {
                for h in std::iter::once(0).chain(set.iter().copied()) {
                    let g = !(u | h) & full;
                    if set.contains(&g) {
                        continue;
                    }
                    let mut grown = set.clone();
                    grown.push(g);
                    grown.sort_unstable();
                    if seen.insert(grown.clone()) {
                        next.push(grown);
                    }
                }
            }
            if seen.len() > max_states {
                // Unknown: claim no wire (the weaker bound).
                return BlockBound { value: value(gates, false), gates, wire: false, support: false, complete: false };
            }
        }
        layer = next;
    }
    let wire_free = layer.iter().any(|set| outputs.iter().all(|f| set.contains(f)));
    BlockBound {
        value: value(gates, !wire_free) + usize::from(support),
        gates,
        wire: !wire_free,
        support,
        complete: true,
    }
}

/// Truth-table masks of a netlist's outputs, in the netlist's input order.
pub(super) fn netlist_outputs(netlist: &super::NorNetlist) -> (usize, Vec<u64>) {
    let values = netlist.net_values();
    let mask = |net: super::NetId| {
        values[net]
            .iter()
            .enumerate()
            .fold(0u64, |m, (case, &on)| m | u64::from(on) << case)
    };
    let n = netlist.input_names().len();
    (n, netlist.outputs.iter().map(|(_, net)| mask(*net)).collect())
}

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
