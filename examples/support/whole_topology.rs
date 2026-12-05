//! Optional netlist-topology restrictions, with no physical coordinates fixed.
use std::collections::BTreeSet;

use eyre::ensure;
use redstone_compiler::transform::place_and_route::local_placer::exact::{NetDriver, NorNetlist};

fn predicate(function: u64, cases: usize) -> String {
    let cases = (0..cases)
        .filter(|c| function & (1 << c) != 0)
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
}

pub fn partial_or_functions(
    netlist: &NorNetlist,
    functions: &[u64],
) -> eyre::Result<BTreeSet<u64>> {
    let mut extra = BTreeSet::new();
    for net in &netlist.nets {
        ensure!(
            net.gate_inputs.len() <= 8,
            "partial-OR enumeration limited to fanin 8"
        );
        for subset in 1..1usize << net.gate_inputs.len() {
            extra.insert(
                net.gate_inputs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| subset & (1 << i) != 0)
                    .fold(0, |f, (_, n)| f | functions[*n]),
            );
        }
    }
    Ok(extra)
}

pub fn model(
    netlist: &NorNetlist,
    mode: &str,
    trace_levels: usize,
) -> eyre::Result<(String, BTreeSet<u64>)> {
    ensure!(
        matches!(mode, "direct" | "factored" | "merged"),
        "connectivity must be direct, factored or merged"
    );
    ensure!(netlist.state.is_empty(), "combinational topology only");
    let cases = netlist.net_values();
    let count = cases[0].len();
    ensure!(count <= 64, "truth table too large");
    let functions = cases
        .iter()
        .map(|v| {
            v.iter()
                .enumerate()
                .fold(0u64, |f, (c, &on)| f | (u64::from(on) << c))
        })
        .collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    for (n, net) in netlist.nets.iter().enumerate() {
        ensure!(
            matches!(net.driver, NetDriver::Input(_) | NetDriver::Gate),
            "flatten OR nodes before topology generation"
        );
        ensure!(
            seen.insert(functions[n]),
            "duplicate logical function requires distinct source identities: {}",
            net.name
        );
        ensure!(
            !matches!(net.driver, NetDriver::Gate) || !net.gate_inputs.is_empty(),
            "constant gates unsupported"
        );
    }
    let mut source =
        include_str!("../../src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl")
            .to_owned();
    source.push_str(&format!(
        "\nenum LogicalNet {{ {} }}\n",
        (0..netlist.nets.len())
            .map(|n| format!("N{n}"))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    let gates = netlist
        .nets
        .iter()
        .enumerate()
        .filter(|(_, net)| net.driver == NetDriver::Gate)
        .map(|(n, _)| format!("n == N{n}"))
        .collect::<Vec<_>>();
    source.push_str(&format!(
        "fact logical_gate(n: LogicalNet) := {};\n",
        gates.join(" or ")
    ));
    source.push_str(&format!(
        "fact logical_class(n: LogicalNet,k: Class) := {};\n",
        functions
            .iter()
            .enumerate()
            .map(|(n, &f)| format!("(n == N{n} and {})", predicate(f, count)))
            .collect::<Vec<_>>()
            .join(" or ")
    ));
    source.push_str(&format!(
        "fact logical_on(n: LogicalNet,c: Case) := {};\n",
        functions
            .iter()
            .enumerate()
            .map(|(n, &f)| {
                let on = (0..count)
                    .filter(|c| f & (1 << c) != 0)
                    .map(|c| format!("c == {c}"))
                    .collect::<Vec<_>>()
                    .join(" or ");
                format!(
                    "(n == N{n} and ({}))",
                    if on.is_empty() { "false" } else { &on }
                )
            })
            .collect::<Vec<_>>()
            .join(" or ")
    ));
    let edges = netlist
        .nets
        .iter()
        .enumerate()
        .flat_map(|(n, net)| {
            net.gate_inputs
                .iter()
                .map(move |p| format!("(g == N{n} and n == N{p})"))
        })
        .collect::<Vec<_>>();
    source.push_str(&format!(
        "fact logical_operand(g: LogicalNet,n: LogicalNet) := {};\n",
        edges.join(" or ")
    ));
    if mode == "factored" {
        // The runner supplies required_torch_functions for the at-least-one
        // half. This preserves all 24 obligations in the final native CNF.
        source.push_str(r#"
fact support_class(n: LogicalNet,k: Class) := all(on(k,b) != logical_on(n,b) for b: Case);
@internal
def HasTorchBase[t: Cell] := any(Kind[step(t,opposite(dir(a)))] is Torch(a) for a: Attach);
@internal
def CarriesNet[s: Cell,n: LogicalNet] := any(Carries[s,k] for k: Class where logical_class(n,k));
@internal
def HasOperand[t: Cell,n: LogicalNet] :=
    any(Contrib(s,x,f,to) and CarriesNet[s,n] for (s,x,f,to) in Feeds where x==t and to==SolidSink);
rule "NOR마다 토치 한 개 이하, 지정된 함수만 반전" {
    forall n: LogicalNet where logical_gate(n) {
        require at_most_one(Kind[c] is Torch(_) and CarriesNet[c,n] for c: Cell);
    }
    forall c: Cell {
        require Kind[c] is Torch(_) -> any(CarriesNet[c,n] for n: LogicalNet where logical_gate(n));
    }
}
rule "토치 방향을 공유하는 받침에서 fan-in을 한 번만 검사" {
    forall n: LogicalNet,k: Class where logical_gate(n) and support_class(n,k) {
        forall t: Cell {
            let base = HasTorchBase[t] and Carries[t,k];
            forall arg: LogicalNet where logical_operand(n,arg) {
                require base -> HasOperand[t,arg];
            }
            forall (s,x,f,to) in Feeds where x==t and to==SolidSink {
                require base and Contrib(s,x,f,to)
                    -> any(CarriesNet[s,arg] for arg: LogicalNet where logical_operand(n,arg));
            }
        }
    }
}
"#);
        source.push_str(
            r#"
@internal
def BaseFace[t: Cell,d: Dir6] := has(step(t,d)) and any(
    Contrib(step(t,d),t,f,SolidSink) for f: Source);
"#,
        );
        // Distinct direct operands cannot share the final incoming face:
        // each physical neighbor carries only one vocabulary class.
        for arity in 2..=6 {
            let gates = netlist
                .gates()
                .filter(|&g| {
                    netlist.nets[g]
                        .gate_inputs
                        .iter()
                        .copied()
                        .collect::<BTreeSet<_>>()
                        .len()
                        == arity
                })
                .map(|g| format!("n == N{g}"))
                .collect::<Vec<_>>();
            if gates.is_empty() {
                continue;
            }
            let below = if arity >= 5 {
                // An attached torch consumes a face without powering its own
                // base. Its base can receive power from below only by a torch.
                "require base -> Kind[step(t,Down)] is Torch(_);"
            } else {
                ""
            };
            source.push_str(&format!(
                r#"
rule "직접 피연산자 {arity}개는 서로 다른 받침 면에서 들어옴" {{
    forall n: LogicalNet,k: Class where ({}) and support_class(n,k) {{
        forall t: Cell {{
            let base=HasTorchBase[t] and Carries[t,k];
            require base -> count(BaseFace[t,d] for d: Dir6) >= {arity};
            {below}
        }}
    }}
}}
"#,
                gates.join(" or ")
            ));
        }
        rsdsl::Model::parse("whole-topology.rsdsl", &source).map_err(|e| eyre::eyre!("{e}"))?;
        return Ok((source, BTreeSet::new()));
    }
    source.push_str(
        r#"
@internal
def SourceAt[n: LogicalNet,c: Cell] :=
    any(Carries[c,k] for k: Class where logical_class(n,k))
    and (if logical_gate(n) { Kind[c] is Torch(_) } else { Kind[c] is Switch(_,_) });
rule "논리 게이트마다 토치 하나, 좌표와 방향은 전체 탐색" {
    forall n: LogicalNet where logical_gate(n) {
        require exactly_one(SourceAt[n,c] for c: Cell);
    }
    forall c: Cell {
        require Kind[c] is Torch(_) -> any(SourceAt[n,c] for n: LogicalNet where logical_gate(n));
    }
}
fact topology_complement(k: Class,j: Class) := all(on(j,b) != on(k,b) for b: Case);
rule "토치와 받침의 보수 함수를 직접 연결" {
    forall c: Cell,a: Attach,k: Class {
        require Kind[c] is Torch(a) and Carries[c,k]
            -> any(Carries[step(c,dir(a)),j] for j: Class where topology_complement(k,j));
    }
}
rule "단일 신호 배선의 함수 일치를 직접 전파" {
    forall (s,t,f,to) in Feeds where to == RepeaterSink or
        (to == DustSink and case_rank_levels == 0 and f != FromSolid) {
        forall k: Class {
            require Feeds(s,t,f,to) and not Cut[s,t] and Carries[s,k] -> Carries[t,k];
        }
    }
}
"#,
    );
    let mut extra = BTreeSet::new();
    if mode == "direct" {
        source.push_str(r#"
rule "DFF 방식: 원래 피연산자가 받침에 직접 기여" {
    forall g: LogicalNet where logical_gate(g) {
        forall c: Cell,a: Attach where has(step(c,dir(a))) {
            let support = step(c,dir(a));
            let gate = SourceAt[g,c] and Kind[c] is Torch(a);
            forall n: LogicalNet where logical_operand(g,n) {
                require gate -> any(Contrib(s,t,f,to) and any(Carries[s,k] for k: Class where logical_class(n,k))
                    for (s,t,f,to) in Feeds where t == support and to == SolidSink);
            }
            forall (s,t,f,to) in Feeds where t == support and to == SolidSink {
                require gate and Contrib(s,t,f,to) -> any(Carries[s,k]
                    for n: LogicalNet,k: Class where logical_operand(g,n) and logical_class(n,k));
            }
        }
    }
}
"#);
    } else {
        ensure!(trace_levels > 0, "positive trace bound required");
        extra = partial_or_functions(netlist, &functions)?;
        source.push_str(&format!(
            "\nparam topology_rank_levels: int = {trace_levels};\n"
        ));
        source.push_str(r#"
// Every source has its own path order: opposite input flows through one OR
// bus must not be forced into the same global order.
var Origin[n: LogicalNet,c: Cell];
@encoding(order)
int OriginRank[n: LogicalNet,c: Cell] in 0..=topology_rank_levels;
@internal
def StrongOrigin[n: LogicalNet,c: Cell] := Kind[c] is Solid and (
    (Kind[step(c,Down)] is Torch(_) and Origin[n,step(c,Down)])
    or any(Kind[step(c,d)] is Repeater(d) and Origin[n,step(c,d)] for d: Dir4)
    or any(Kind[step(c,opposite(dir(a)))] is Switch(a,_) and Origin[n,step(c,opposite(dir(a)))] for a: Attach));
rule "기여 경로의 원천 표식은 실제 입력이나 게이트에서 시작" {
    forall n: LogicalNet,c: Cell {
        require SourceAt[n,c] -> Origin[n,c] and OriginRank[n,c] == 0;
        require not Origin[n,c] -> OriginRank[n,c] == 0;
        require Origin[n,c] -> SourceAt[n,c] or
            (Kind[c] is Solid | Dust | Repeater(_) and any(
                Contrib(s,t,f,to) and not (to != SolidSink and Cut[s,t])
                and (if f == FromSolid and to == DustSink { StrongOrigin[n,s] } else { Origin[n,s] })
                and OriginRank[n,s] < OriginRank[n,c]
                for (s,t,f,to) in Feeds where t == c));
    }
    forall (s,t,f,to) in Feeds,n: LogicalNet {
        require Contrib(s,t,f,to) and not (to != SolidSink and Cut[s,t])
            and (if f == FromSolid and to == DustSink { StrongOrigin[n,s] } else { Origin[n,s] })
            -> Origin[n,t];
    }
}
rule "운반 신호는 증명된 원천들의 OR" {
    forall c: Cell,b: Case {
        require Powered[b,c] <-> any(Origin[n,c] for n: LogicalNet where logical_on(n,b));
    }
}
rule "각 NOR 받침에는 해당 게이트의 피연산자만 도달" {
    forall g: LogicalNet where logical_gate(g) {
        forall c: Cell,a: Attach,n: LogicalNet where has(step(c,dir(a))) {
            require SourceAt[g,c] and Kind[c] is Torch(a)
                -> (Origin[n,step(c,dir(a))] <-> logical_operand(g,n));
        }
    }
}
"#);
    }
    // Parse immediately; generation errors must not be reported as SAT UNKNOWN.
    rsdsl::Model::parse("whole-topology.rsdsl", &source).map_err(|e| eyre::eyre!("{e}"))?;
    Ok((source, extra))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use redstone_compiler::transform::place_and_route::local_placer::exact::{
        CellKind, ExactLocalPlacer, ExactOutcome, ExactPlacerConfig,
    };
    use redstone_compiler::world::block::Direction;
    use redstone_compiler::world::position::{DimSize, Position};

    use super::*;
    fn run(merged_bus: bool, mode: &str, wrong: bool) -> eyre::Result<ExactOutcome> {
        let netlist = NorNetlist::from_text("out=NOR(a,b)")?;
        let (mut source, extra) = if mode == "origin" {
            (
                include_str!(
                    "../../src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl"
                )
                .to_string(),
                BTreeSet::new(),
            )
        } else {
            model(&netlist, mode, 12)?
        };
        if wrong {
            let a = netlist.input_net("a").unwrap();
            let g = netlist.outputs[0].1;
            let start = source.find("fact logical_operand").unwrap();
            let end = start + source[start..].find(';').unwrap() + 1;
            source.replace_range(
                start..end,
                &format!(
                    "fact logical_operand(g: LogicalNet,n: LogicalNet) := g == N{g} and n == N{a};"
                ),
            );
        }
        let file = std::env::temp_dir().join(format!(
            "whole-topology-{}-{mode}-{merged_bus}-{wrong}.rsdsl",
            std::process::id()
        ));
        std::fs::write(&file, source)?;
        let dim = if merged_bus {
            DimSize(5, 4, 2)
        } else {
            DimSize(3, 3, 2)
        };
        let mut config = ExactPlacerConfig::new(dim);
        config.time_limit = Some(Duration::from_secs(10));
        config.model_file = Some(file.clone());
        if mode == "origin" {
            config.tuning.origin_subset_limit = 1;
            config.tuning.origin_rank_layers = 2;
            config.tuning.origin_plane_cuts = true;
        }
        config.extra_signal_functions = extra;
        if mode == "factored" {
            config.required_torch_functions.insert(
                netlist.net_values()[netlist.outputs[0].1]
                    .iter()
                    .enumerate()
                    .fold(0, |a, (b, &v)| a | (u64::from(v) << b)),
            );
        }
        config
            .model_params
            .insert("case_rank_levels".into(), rsdsl::IValue::Int(8));
        for x in 0..dim.0 {
            for y in 0..dim.1 {
                for z in 0..dim.2 {
                    config.fixed_cells.insert(Position(x, y, z), CellKind::Air);
                }
            }
        }
        let entries = if merged_bus {
            config = config
                .with_input_site("a", Position(0, 1, 1), Direction::East)
                .with_input_site("b", Position(4, 1, 1), Direction::West)
                .with_output_sites("out", [Position(2, 2, 0)]);
            vec![
                (Position(0, 1, 1), CellKind::Switch(Direction::East)),
                (Position(1, 1, 1), CellKind::Solid),
                (Position(2, 1, 1), CellKind::Dust),
                (Position(2, 1, 0), CellKind::Solid),
                (Position(3, 1, 1), CellKind::Solid),
                (Position(4, 1, 1), CellKind::Switch(Direction::West)),
                (Position(2, 2, 0), CellKind::Torch(Direction::South)),
            ]
        } else {
            config = config
                .with_input_site("a", Position(0, 1, 1), Direction::East)
                .with_input_site("b", Position(1, 0, 1), Direction::North)
                .with_output_sites("out", [Position(2, 1, 1)]);
            vec![
                (Position(0, 1, 1), CellKind::Switch(Direction::East)),
                (Position(1, 0, 1), CellKind::Switch(Direction::North)),
                (Position(1, 1, 1), CellKind::Solid),
                (Position(2, 1, 1), CellKind::Torch(Direction::West)),
            ]
        };
        config.fixed_cells.extend(entries);
        let outcome = ExactLocalPlacer::from_netlist(netlist).place(&config)?.0;
        std::fs::remove_file(file)?;
        Ok(outcome)
    }
    #[test]
    fn direct_topology_accepts_both_inputs_and_rejects_missing_one() -> eyre::Result<()> {
        for mode in ["direct", "factored"] {
            assert!(matches!(run(false, mode, false)?, ExactOutcome::Placed(_)));
            assert!(matches!(run(false, mode, true)?, ExactOutcome::Infeasible));
        }
        Ok(())
    }
    #[test]
    fn merged_topology_traces_both_inputs_through_strong_and_weak_or() -> eyre::Result<()> {
        let origin = run(true, "origin", false)?;
        assert!(matches!(origin, ExactOutcome::Placed(_)), "{origin:?}");
        let outcome = run(true, "merged", false)?;
        assert!(matches!(outcome, ExactOutcome::Placed(_)), "{outcome:?}");
        assert!(matches!(
            run(true, "merged", true)?,
            ExactOutcome::Infeasible
        ));
        assert!(matches!(
            run(true, "direct", false)?,
            ExactOutcome::Infeasible
        ));
        Ok(())
    }

    #[test]
    fn missing_redundant_edge_is_rejected_even_when_truth_table_matches() -> eyre::Result<()> {
        // g implies h. Omitting g from NOR(g,h,c) preserves every output
        // value, but violates the requested physical topology.
        let original = NorNetlist::from_text("g=NOR(a,b); h=NOR(a); out=NOR(g,h,c)")?;
        let reduced = NorNetlist::from_text("g=NOR(a,b); h=NOR(a); out=NOR(h,c)")?;
        assert_eq!(original.net_values(), reduced.net_values());
        let dim = DimSize(3, 7, 3);
        let mut config = ExactPlacerConfig::new(dim)
            .with_input_site("a", Position(0, 1, 2), Direction::East)
            .with_input_site("b", Position(1, 0, 2), Direction::North)
            .with_input_site("c", Position(0, 6, 1), Direction::South)
            .with_output_sites("out", [Position(1, 5, 1)]);
        config.time_limit = Some(Duration::from_secs(5));
        config
            .model_params
            .insert("case_rank_levels".into(), rsdsl::IValue::Int(8));
        for x in 0..dim.0 {
            for y in 0..dim.1 {
                for z in 0..dim.2 {
                    config.fixed_cells.insert(Position(x, y, z), CellKind::Air);
                }
            }
        }
        config.fixed_cells.extend([
            (Position(0, 1, 2), CellKind::Switch(Direction::East)),
            (Position(1, 0, 2), CellKind::Switch(Direction::North)),
            (Position(1, 1, 2), CellKind::Solid),
            (Position(2, 1, 2), CellKind::Torch(Direction::West)), // g
            (Position(0, 2, 2), CellKind::Dust),
            (Position(0, 2, 1), CellKind::Solid),
            (Position(0, 3, 1), CellKind::Torch(Direction::South)), // h
            (Position(0, 4, 1), CellKind::Repeater(Direction::South)),
            (Position(0, 4, 0), CellKind::Solid),
            (Position(0, 5, 1), CellKind::Solid),
            (Position(0, 6, 1), CellKind::Switch(Direction::South)),
            (Position(1, 5, 1), CellKind::Torch(Direction::West)), // out, no g connection
        ]);
        let outcome = ExactLocalPlacer::from_netlist(original.clone())
            .place(&config)?
            .0;
        assert!(
            matches!(outcome, ExactOutcome::Placed(_)),
            "function-only control: {outcome:?}"
        );
        for mode in ["direct", "merged"] {
            for (netlist, accept) in [(&reduced, true), (&original, false)] {
                let (source, extra) = model(netlist, mode, 16)?;
                let path = std::env::temp_dir().join(format!(
                    "whole-topology-redundant-{}-{mode}-{accept}.rsdsl",
                    std::process::id()
                ));
                std::fs::write(&path, source)?;
                config.model_file = Some(path.clone());
                config.extra_signal_functions = extra;
                let outcome = ExactLocalPlacer::from_netlist(netlist.clone())
                    .place(&config)?
                    .0;
                if accept {
                    assert!(
                        matches!(outcome, ExactOutcome::Placed(_)),
                        "{mode}: {outcome:?}"
                    );
                } else {
                    assert!(
                        matches!(outcome, ExactOutcome::Infeasible),
                        "{mode}: {outcome:?}"
                    );
                }
                std::fs::remove_file(path)?;
            }
        }
        Ok(())
    }
}
