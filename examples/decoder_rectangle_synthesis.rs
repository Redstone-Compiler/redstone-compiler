//! Minimize an exact two-level cube network for six shared 7-segment emitters.
use std::collections::BTreeSet;

use eyre::{ensure, ContextCompat};
use rsdsl::formula::{totalizer, ClauseSink};
use rsdsl::Program;

#[path = "../test/alu_display/oracle.rs"]
mod oracle;

const ROUTES: [&[usize]; 6] = [
    &[1, 2],
    &[0, 2, 3, 4, 5],
    &[0, 3, 4, 6],
    &[2, 5, 6],
    &[0, 1],
    &[0, 3, 6],
];

struct Cube {
    care: usize,
    high: usize,
    rows: u16,
    available: i32,
}

impl Cube {
    fn inputs(&self) -> impl Iterator<Item = usize> + '_ {
        (0..4).filter(|i| self.care & (1 << i) != 0)
    }

    fn name(&self) -> String {
        if self.care.count_ones() == 1 {
            let i = self.care.trailing_zeros();
            return if self.high == 0 {
                format!("not_{i}")
            } else {
                format!("digit_{i}")
            };
        }
        self.inputs()
            .map(|i| {
                let prefix = if self.high & (1 << i) != 0 { 'd' } else { 'n' };
                format!("{prefix}{i}")
            })
            .collect::<Vec<_>>()
            .join("_")
    }
}

fn cubes(program: &mut Program, inverted: &[i32; 4]) -> Vec<Cube> {
    let mut cubes = Vec::new();
    for care in 1usize..16 {
        for high in 0usize..16 {
            if high & !care != 0 {
                continue;
            }
            let available = if care.count_ones() == 1 {
                if high == 0 {
                    inverted[care.trailing_zeros() as usize]
                } else {
                    1
                }
            } else {
                let lit = program.fresh();
                // NOR of the input mismatches implements this product.
                for (i, &negated) in inverted.iter().enumerate() {
                    if high & (1 << i) != 0 {
                        program.add(&[-lit, negated]);
                    }
                }
                lit
            };
            let rows = (0..16)
                .filter(|&r| r & care == high)
                .fold(0, |m, r| m | (1 << r));
            cubes.push(Cube {
                care,
                high,
                rows,
                available,
            });
        }
    }
    cubes
}

struct Network {
    torches: usize,
    pins: usize,
    text: String,
}

fn netlist(cubes: &[Cube], selected: &[Vec<i32>], solver: &cadical::Solver) -> Network {
    let fanins = selected
        .iter()
        .map(|options| {
            options
                .iter()
                .enumerate()
                .filter_map(|(i, &lit)| (solver.value(lit) == Some(true)).then_some(i))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let used: BTreeSet<_> = fanins.iter().flatten().copied().collect();
    let mut inverted = BTreeSet::new();
    let mut terms = Vec::new();
    for &i in &used {
        let cube = &cubes[i];
        if cube.care.count_ones() == 1 {
            if cube.high == 0 {
                inverted.extend(cube.inputs());
            }
            continue;
        }
        let inputs = cube
            .inputs()
            .map(|bit| {
                if cube.high & (1 << bit) != 0 {
                    inverted.insert(bit);
                    format!("not_{bit}")
                } else {
                    format!("digit_{bit}")
                }
            })
            .collect::<Vec<_>>();
        terms.push(format!("{}=NOR({})", cube.name(), inputs.join(",")));
    }
    let torches = inverted.len() + terms.len() + ROUTES.len();
    let pins = inverted.len()
        + fanins.iter().map(Vec::len).sum::<usize>()
        + used
            .iter()
            .map(|&i| cubes[i].care.count_ones() as usize)
            .filter(|&arity| arity > 1)
            .sum::<usize>();
    let mut gates = vec!["out(seg_0,seg_1,seg_2,seg_3,seg_4,seg_5,seg_6)".to_owned()];
    gates.extend(
        inverted
            .into_iter()
            .map(|i| format!("not_{i}=NOR(digit_{i})")),
    );
    gates.extend(terms);
    for (j, fanin) in fanins.iter().enumerate() {
        let names = fanin.iter().map(|&i| cubes[i].name()).collect::<Vec<_>>();
        gates.push(format!("emitter_{j}=NOR({})", names.join(",")));
    }
    for s in 0..7 {
        let emitters = ROUTES
            .iter()
            .enumerate()
            .filter(|(_, ports)| ports.contains(&s))
            .map(|(j, _)| format!("emitter_{j}"))
            .collect::<Vec<_>>();
        gates.push(format!("seg_{s}=OR({})", emitters.join(",")));
    }
    Network {
        torches,
        pins,
        text: gates.join(";\n") + ";\n",
    }
}

fn add_grounded(solver: &mut cadical::Solver, stream: &[i32]) -> eyre::Result<()> {
    if !stream.is_empty() {
        for clause in stream
            .strip_suffix(&[0])
            .context("unterminated CNF")?
            .split(|&lit| lit == 0)
        {
            solver.add_clause(clause.iter().copied());
        }
    }
    Ok(())
}

fn main() -> eyre::Result<()> {
    let mut model = rsdsl::Model::parse("cube synthesis", "rsdsl 2; model Cubes;")?
        .ground(&Default::default(), Default::default())?;
    let inverted = std::array::from_fn(|_| model.fresh());
    let cubes = cubes(&mut model, &inverted);
    let mut selected = Vec::new();
    let mut signals = Vec::new();
    for _ in ROUTES {
        let fanin = cubes
            .iter()
            .map(|cube| {
                let use_cube = model.fresh();
                model.add(&[-use_cube, cube.available]);
                use_cube
            })
            .collect::<Vec<_>>();
        let rows = (0..16)
            .map(|r| {
                let inputs = cubes
                    .iter()
                    .zip(&fanin)
                    .filter(|(cube, _)| cube.rows & (1 << r) != 0)
                    .map(|(_, &choice)| choice)
                    .collect::<Vec<_>>();
                -model.any_literal(&inputs)
            })
            .collect::<Vec<_>>();
        signals.push(rows);
        selected.push(fanin);
    }
    for row in 0..16 {
        for port in 0..7 {
            let terms = ROUTES
                .iter()
                .enumerate()
                .filter(|(_, ports)| ports.contains(&port))
                .map(|(j, _)| signals[j][row])
                .collect::<Vec<_>>();
            let out = model.any_literal(&terms);
            model.add(&[if oracle::segment_mask(row, false) & (1 << port) != 0 {
                out
            } else {
                -out
            }]);
        }
    }
    let mut cost_literals = inverted.to_vec();
    cost_literals.extend(
        cubes
            .iter()
            .filter(|c| c.care.count_ones() > 1)
            .map(|c| c.available),
    );
    let gates = totalizer(&mut model, &cost_literals, cost_literals.len());
    let mut solver: cadical::Solver = Default::default();
    add_grounded(&mut solver, model.literals())?;
    let mut best: Option<Network> = None;
    let mut fixed = Vec::new();
    for objective in ["logical torches", "NOR input pins"] {
        let (thresholds, floor) = if let Some(incumbent) = &best {
            // Count the input pins of each shared gate only once. A repeated
            // literal in the totalizer gives its gate the corresponding arity.
            let mut pins = inverted.to_vec();
            for cube in cubes.iter().filter(|c| c.care.count_ones() > 1) {
                pins.extend(
                    std::iter::repeat(cube.available).take(cube.care.count_ones() as usize),
                );
            }
            pins.extend(selected.iter().flatten().copied());
            let offset = model.literals().len();
            let limits = totalizer(&mut model, &pins, incumbent.pins);
            add_grounded(&mut solver, &model.literals()[offset..])?;
            (limits, 0)
        } else {
            (gates.clone(), ROUTES.len())
        };
        let count = |network: &Network| {
            if floor == 0 {
                network.pins
            } else {
                network.torches
            }
        };
        let mut limit = best.as_ref().map(&count);
        loop {
            let assumptions = fixed
                .iter()
                .copied()
                .chain(limit.map(|maximum| -thresholds[maximum - floor]));
            match solver.solve_with(assumptions) {
                Some(true) => {
                    let candidate = netlist(&cubes, &selected, &solver);
                    let cost = count(&candidate);
                    eprintln!("SAT with {cost} {objective}");
                    best = Some(candidate);
                    if cost == floor {
                        break;
                    }
                    limit = Some(cost - 1);
                }
                Some(false) => {
                    let maximum = limit.context("no network in this family")?;
                    eprintln!("UNSAT with at most {maximum} {objective} in this family");
                    break;
                }
                None => eyre::bail!("SAT solve interrupted"),
            }
        }
        if floor != 0 {
            let min = best.as_ref().context("no minimum")?.torches - floor;
            fixed.push(-thresholds[min]);
        }
    }
    let best = best.context("no synthesized network")?;
    let parsed =
        redstone_compiler::transform::place_and_route::local_placer::exact::NorNetlist::from_text(
            &best.text,
        )?;
    let tables = parsed.net_values();
    ensure!(
        parsed.gates().count() == best.torches,
        "incorrect emitted gate count"
    );
    ensure!(
        parsed
            .gates()
            .map(|i| parsed.nets[i].gate_inputs.len())
            .sum::<usize>()
            == best.pins,
        "incorrect emitted NOR input count"
    );
    for (j, (_, net)) in parsed.outputs.iter().enumerate() {
        ensure!(
            (0..16).all(|r| tables[*net][r] == (oracle::segment_mask(r, false) & (1 << j) != 0)),
            "incorrect emitted truth table"
        );
    }
    let result = best.text;
    if let Some(path) = std::env::args_os().nth(1) {
        std::fs::write(path, result)?;
    } else {
        print!("{result}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use redstone_compiler::ir::LogicalDesign;
    use redstone_compiler::transform::place_and_route::local_placer::exact::{
        ExactLocalPlacer, NetDriver, NorNetlist,
    };

    use super::*;

    #[test]
    fn shared_emitter_decoders_match_all_rtl_outputs() -> eyre::Result<()> {
        let verilog = concat!(
            include_str!("../test/alu_display/bcd_to_7seg_minimized.v"),
            "\n",
            include_str!("../test/alu_display/bcd_digit_to_7seg.v")
        );
        let graph = LogicalDesign::from_verilog_source(verilog)?.lower_flat_logic_graph()?;
        let placer = ExactLocalPlacer::new(&graph)?;
        let tables = |net: &NorNetlist| {
            let values = net.net_values();
            net.outputs
                .iter()
                .map(|(name, id)| (name.clone(), values[*id].clone()))
                .collect::<BTreeMap<_, _>>()
        };
        let expected = tables(placer.netlist());
        assert_eq!(expected.len(), 7);
        assert!(expected.values().all(|v| v.len() == 16));
        for (text, nor, nor_pins, or_gates, or_pins) in [
            (
                include_str!("../test/alu_display/decoder_18_torch.nor"),
                18,
                45,
                7,
                19,
            ),
            (
                include_str!("../test/alu_display/decoder_13_torch.nor"),
                13,
                31,
                7,
                28,
            ),
            (
                include_str!("../test/alu_display/decoder_13_incremental.nor"),
                13,
                29,
                12,
                35,
            ),
            (
                include_str!("../test/alu_display/decoder_13_from_seven.nor"),
                13,
                28,
                9,
                33,
            ),
        ] {
            let reduced = NorNetlist::from_text(text)?;
            assert_eq!(reduced.input_names(), placer.netlist().input_names());
            assert_eq!(reduced.gates().count(), nor);
            assert_eq!(
                reduced
                    .gates()
                    .map(|i| reduced.nets[i].gate_inputs.len())
                    .sum::<usize>(),
                nor_pins
            );
            let passive = reduced
                .nets
                .iter()
                .filter(|n| n.driver == NetDriver::Or)
                .collect::<Vec<_>>();
            assert_eq!(passive.len(), or_gates);
            assert_eq!(
                passive.iter().map(|n| n.gate_inputs.len()).sum::<usize>(),
                or_pins
            );
            assert_eq!(tables(&reduced), expected);
        }
        // Read each network from the generator. Rust independently parses its
        // NOR/OR gates and compares every stage against the lowered Verilog.
        let generated = std::process::Command::new("python3")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/alu_display"))
            .args([
                "-c",
                concat!(
                    "import decoder_repair_ladder as ladder, json\n",
                    "defs = ladder.read_definitions()\n",
                    "print(json.dumps([ladder.make_stage(defs, n)[0] for n in range(10, 17)]))"
                ),
            ])
            .output()?;
        ensure!(
            generated.status.success(),
            "ladder generator: {}",
            String::from_utf8_lossy(&generated.stderr)
        );
        let stages: Vec<String> = serde_json::from_slice(&generated.stdout)?;
        assert_eq!(stages.len(), 7);
        let mut previous = BTreeSet::new();
        for (i, text) in stages.iter().enumerate() {
            let reduced = NorNetlist::from_text(text)?;
            assert_eq!(reduced.input_names(), placer.netlist().input_names());
            let measured = tables(&reduced);
            assert!(measured.keys().eq(expected.keys()));
            let mut correct_bits = 0;
            let mut rows = BTreeSet::new();
            for row in 0..16 {
                let matching = measured
                    .iter()
                    .filter(|(name, r)| r[row] == expected[*name][row])
                    .count();
                correct_bits += matching;
                if matching == 7 {
                    rows.insert(row);
                }
            }
            assert_eq!(rows.len(), 10 + i);
            assert!(previous.is_subset(&rows));
            assert_eq!(correct_bits, [84, 94, 98, 100, 104, 107, 112][i]);
            assert_eq!(reduced.gates().count(), [4, 5, 6, 8, 10, 11, 13][i]);
            previous = rows;
        }
        Ok(())
    }

    #[test]
    fn six_observations_need_distinct_positive_sources() {
        let witnesses = [(0, 5), (1, 1), (2, 4), (3, 3), (4, 6), (7, 0)];
        let on = |row: usize, port: usize| oracle::segment_mask(row, false) & (1usize << port) != 0;
        for (i, &(r, s)) in witnesses.iter().enumerate() {
            assert!(on(r, s));
            for &(z, t) in &witnesses[..i] {
                assert!(!on(r, t) || !on(z, s));
            }
        }
    }
}
