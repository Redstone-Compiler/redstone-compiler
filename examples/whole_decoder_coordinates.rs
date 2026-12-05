//! Global channel placement of the flattened decoder. Coordinates are encoded
//! in binary. No SAT variable is allocated for an empty physical cell.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use cadical::{Solver, Timeout};
use eyre::{ensure, ContextCompat};
use redstone_compiler::ir::LogicalDesign;
use redstone_compiler::output::{OutputEndpoint, PlacedWorld};
use redstone_compiler::transform::place_and_route::local_placer::exact::{
    nor_template, CellKind, ExactLayout, ExactLocalPlacer, NetDriver,
};
use redstone_compiler::world::block::Direction;
use redstone_compiler::world::position::{DimSize, Position};
#[path = "support/decoder_verify.rs"]
mod decoder_verify;

type Word = [i32; 6];
struct Formula {
    solver: Solver<Timeout>,
    vars: i32,
    clauses: usize,
    less: BTreeMap<(Word, Word), i32>,
}
impl Formula {
    fn new() -> Self {
        let mut f = Self {
            solver: Solver::new(),
            vars: 1,
            clauses: 0,
            less: BTreeMap::new(),
        };
        f.clause([1]);
        f
    }
    fn clause(&mut self, c: impl IntoIterator<Item = i32>) {
        self.solver.add_clause(c);
        self.clauses += 1;
    }
    fn var(&mut self) -> i32 {
        self.vars += 1;
        self.vars
    }
    fn word(&mut self) -> Word {
        std::array::from_fn(|_| self.var())
    }
    fn constant(v: usize) -> Word {
        std::array::from_fn(|i| if v & (1 << i) != 0 { 1 } else { -1 })
    }
    fn and(&mut self, a: i32, b: i32) -> i32 {
        if a == 1 || a == b {
            return b;
        }
        if b == 1 {
            return a;
        }
        if a == -1 || b == -1 || a == -b {
            return -1;
        }
        let v = self.var();
        self.clause([-v, a]);
        self.clause([-v, b]);
        self.clause([v, -a, -b]);
        v
    }
    fn lt(&mut self, a: Word, b: Word) -> i32 {
        if a == b {
            return -1;
        }
        if let Some(&v) = self.less.get(&(a, b)) {
            return v;
        }
        let mut lower = -1;
        for (x, y) in a.into_iter().zip(b) {
            // x < y, or (x <= y and the less significant bits were smaller).
            let smaller = self.and(-x, y);
            let le = -self.and(x, -y);
            let carry = self.and(le, lower);
            lower = -self.and(-smaller, -carry);
        }
        self.less.insert((a, b), lower);
        lower
    }
    fn bound(&mut self, a: Word, max: Word) {
        let over = self.lt(max, a);
        self.clause([-over]);
    }
    fn read(&self, w: Word) -> usize {
        w.iter()
            .enumerate()
            .map(|(i, &lit)| usize::from(self.solver.value(lit) == Some(true)) << i)
            .sum()
    }
}
fn main() -> eyre::Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 5,
        "OUTPUT_DIR LANES ROWS ORDER_SEED SOLVE_SECONDS"
    );
    let dir = PathBuf::from(&args[0]);
    std::fs::create_dir(&dir)?;
    let lanes = args[1].parse::<usize>()?;
    let rows = args[2].parse::<usize>()?;
    let mut seed = args[3].parse::<u64>()?;
    let seconds = args[4].parse::<f32>()?;
    ensure!(
        (1..=64).contains(&lanes) && (1..=63).contains(&rows) && seconds > 0.0,
        "invalid bounds"
    );
    let source = format!(
        "{}\n{}",
        include_str!("../test/alu_display/bcd_to_7seg_minimized.v"),
        include_str!("../test/alu_display/bcd_digit_to_7seg.v")
    );
    let graph = LogicalDesign::from_verilog_source(&source)?.lower_flat_logic_graph()?;
    let netlist = ExactLocalPlacer::new(&graph)?
        .netlist()
        .flatten_positive_logic()?;
    let n = netlist.nets.len();
    let gates = (0..n)
        .filter(|&i| netlist.nets[i].driver == NetDriver::Gate)
        .collect::<Vec<_>>();
    ensure!(gates.len() == 24 && n == 28, "unexpected decoder topology");
    let mut order = (0..n).collect::<Vec<_>>();
    for i in (1..n).rev() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        order.swap(i, (seed >> 32) as usize % (i + 1));
    }
    let start = Instant::now();
    let mut f = Formula::new();
    let zero = Formula::constant(0);
    // Fix only these two words through assumptions. Paired runs then have
    // identical base clauses even if their physical space bounds differ.
    let lane_limit = f.word();
    let row_limit = f.word();
    let mut x = vec![zero; n];
    let mut y = vec![zero; n];
    let mut end = vec![zero; n];
    let mut left = vec![zero; n];
    let mut right = vec![zero; n];
    for &i in &order {
        x[i] = f.word();
        end[i] = f.word();
        f.bound(x[i], lane_limit);
        if gates.contains(&i) {
            y[i] = f.word();
            f.bound(y[i], row_limit);
            let positive = f.lt(zero, y[i]);
            f.clause([positive]);
            left[i] = f.word();
            right[i] = f.word();
        }
        let inverted = f.lt(end[i], y[i]);
        f.clause([-inverted]);
    }
    for &g in &gates {
        for &p in &netlist.nets[g].gate_inputs {
            let earlier = f.lt(y[p], y[g]);
            f.clause([earlier]);
            let expires = f.lt(end[p], y[g]);
            f.clause([-expires]);
        }
        for &p in netlist.nets[g]
            .gate_inputs
            .iter()
            .chain(std::iter::once(&g))
        {
            let a = f.lt(x[p], left[g]);
            let b = f.lt(right[g], x[p]);
            f.clause([-a]);
            f.clause([-b]);
        }
    }
    for i in 0..n {
        for j in 0..i {
            // Overlapping signal lifetimes need distinct longitudinal tracks.
            let a = f.lt(x[i], x[j]);
            let b = f.lt(x[j], x[i]);
            let c = f.lt(end[i], y[j]);
            let d = f.lt(end[j], y[i]);
            f.clause([a, b, c, d]);
            if gates.contains(&i) && gates.contains(&j) {
                let a = f.lt(y[i], y[j]);
                let b = f.lt(y[j], y[i]);
                let c = f.lt(right[i], left[j]);
                let d = f.lt(right[j], left[i]);
                f.clause([a, b, c, d]);
            }
        }
    }
    let encode = start.elapsed().as_secs_f64();
    let solve = Instant::now();
    f.solver.set_callbacks(Some(Timeout::new(seconds)));
    let assumptions = [(lane_limit, lanes - 1), (row_limit, rows)]
        .into_iter()
        .flat_map(|(word, limit)| {
            word.into_iter()
                .enumerate()
                .map(move |(bit, lit)| if limit & (1 << bit) == 0 { -lit } else { lit })
        });
    let status = f.solver.solve_with(assumptions);
    let elapsed = solve.elapsed().as_secs_f64();
    let mut report = serde_json::json!({"lanes":lanes,"rows":rows,"order_seed":args[3],"seconds_limit":seconds,"gates":gates.len(),"variables":f.vars,"clauses":f.clauses,"encode_seconds":encode,"solve_seconds":elapsed,"status":match status {Some(true)=>"sat",Some(false)=>"unsat",None=>"unknown"}});
    let report_file = dir.join("report.json");
    std::fs::write(&report_file, serde_json::to_vec_pretty(&report)?)?;
    if status != Some(true) {
        return Ok(());
    }
    let xs = x.iter().map(|w| 1 + 4 * f.read(*w)).collect::<Vec<_>>();
    let stages = y.iter().map(|w| f.read(*w)).collect::<Vec<_>>();
    let starts = stages
        .iter()
        .map(|s| if *s == 0 { 0 } else { 1 + 10 * (s - 1) })
        .collect::<Vec<_>>();
    let mut cells = BTreeMap::new();
    let mut put = |p, k| -> eyre::Result<()> {
        if let Some(old) = cells.insert(p, k) {
            ensure!(old == k, "materialization collision at {p:?}");
        }
        Ok(())
    };
    let mut inputs = Vec::new();
    let width = xs.iter().max().unwrap() + 2;
    for i in 0..n {
        let xx = xs[i];
        let start = starts[i];
        let first = match &netlist.nets[i].driver {
            NetDriver::Input(name) => {
                let p = Position(xx, 0, 1);
                put(p, CellKind::Switch(Direction::North))?;
                inputs.push((name.clone(), p, Direction::North));
                1
            }
            NetDriver::Gate => {
                let taps = netlist.nets[i]
                    .gate_inputs
                    .iter()
                    .map(|&p| (Position(xs[p], start, 1), false))
                    .collect::<Vec<_>>();
                for (p, k) in nor_template(&taps, xx, start, DimSize(width, start + 9, 7))? {
                    put(p, k)?;
                }
                start + 9
            }
            _ => eyre::bail!("unexpected net"),
        };
        let last = gates
            .iter()
            .filter(|&&g| netlist.nets[g].gate_inputs.contains(&i))
            .map(|&g| starts[g])
            .max()
            .unwrap_or(0);
        for yy in first..=last {
            if yy % 2 == 1 {
                put(Position(xx, yy, 1), CellKind::Solid)?;
            } else {
                put(Position(xx, yy, 0), CellKind::Solid)?;
                put(Position(xx, yy, 1), CellKind::Repeater(Direction::South))?;
            }
        }
    }
    let dim = DimSize(
        width,
        cells.keys().map(|p| p.1).max().context("empty")? + 1,
        6,
    );
    let outputs = netlist
        .outputs
        .iter()
        .map(|(name, i)| (name.clone(), Position(xs[*i], starts[*i] + 8, 1)))
        .collect();
    let layout = ExactLayout {
        dim,
        cells,
        inputs,
        outputs,
        signals: BTreeMap::new(),
        delays: BTreeMap::new(),
    };
    let doc = layout.to_rcell("whole-decoder-coordinates");
    let world = PlacedWorld {
        world: doc.build()?.world,
        inputs: layout
            .inputs
            .iter()
            .map(|(n, p, _)| OutputEndpoint::new(n.clone(), *p))
            .collect(),
        outputs: layout
            .outputs
            .iter()
            .map(|(n, p)| OutputEndpoint::new(n.clone(), *p))
            .collect(),
    };
    let verified = decoder_verify::save_verify(&dir.join("verified"), &world)?;
    report["status"] = "verified".into();
    report["verification"] = verified;
    report["repeaters"] = layout
        .cells
        .values()
        .filter(|k| matches!(k, CellKind::Repeater(_)))
        .count()
        .into();
    report["output_delays_ticks"] = serde_json::to_value(layout.timing()?.outputs)?;
    report["net_placement"] = serde_json::to_value(
        (0..n)
            .map(|i| (&netlist.nets[i].name, xs[i], starts[i]))
            .collect::<Vec<_>>(),
    )?;
    report["total_seconds"] = start.elapsed().as_secs_f64().into();
    std::fs::write(report_file, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
