//! Independent reference functions and deterministic physical replay vectors.
use std::fmt::Write;

use eyre::ensure;

use super::large_matrix::Plan;
#[path = "../../test/alu_display/oracle.rs"]
mod oracle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Design {
    Adder,
    Decoder,
    Alu,
}

fn adder_source() -> String {
    // Compile the very same RTL cells exercised by cargo spec-search.
    let mut rtl = String::from(concat!(
        include_str!("rtl/half_adder.v"),
        "\n",
        include_str!("rtl/or2.v"),
        "\nmodule slice1(a,b,cin,s,cout);
  input a,b,cin;
  output s,cout;
  wire p,g,h;
  half_adder left(.a(a),.b(b),.sum(p),.carry(g));
  half_adder right(.a(p),.b(cin),.sum(s),.carry(h));
  or2 combine(.a(g),.b(h),.y(cout));
endmodule
module adder8(a,b,sum);
  input [7:0] a,b;
  output [8:0] sum;
  wire c0;
  assign c0 = 1'b0;
",
    ));
    for bit in 0..8 {
        writeln!(rtl, "  wire s{bit},c{};", bit + 1).unwrap();
    }
    for bit in 0..8 {
        writeln!(
            rtl,
            "  slice1 u{bit}(.a(a[{bit}]),.b(b[{bit}]),.cin(c{bit}),.s(s{bit}),.cout(c{}));",
            bit + 1
        )
        .unwrap();
    }
    rtl.push_str("  assign sum = {c8,s7,s6,s5,s4,s3,s2,s1,s0};\nendmodule\n");
    rtl
}

fn bus(name: &str, width: usize) -> impl Iterator<Item = String> + '_ {
    (0..width).map(move |i| format!("{name}_{i}"))
}

impl Design {
    pub fn source(self) -> String {
        match self {
            Self::Adder => adder_source(),
            Self::Decoder => concat!(
                include_str!("../../test/alu_display/bcd_to_7seg_minimized.v"),
                "\n",
                include_str!("../../test/alu_display/bcd_digit_to_7seg.v")
            )
            .to_owned(),
            Self::Alu => concat!(
                include_str!("../../test/alu_display/add_sub8.v"),
                "\n",
                include_str!("rtl/alu8_shared.v")
            )
            .to_owned(),
        }
    }

    /// Inputs and result are packed LSB-first in lexicographic port order.
    fn oracle(self, case: usize) -> usize {
        let a = case & 255;
        let b = (case >> 8) & 255;
        let op = case >> 16;
        match self {
            Self::Decoder => oracle::segment_mask(case, false),
            Self::Adder => a + b,
            Self::Alu => {
                let (y, c, v) = match op {
                    0 => (
                        (a + b) & 255,
                        a + b > 255,
                        (a as i8).overflowing_add(b as i8).1,
                    ),
                    1 => (
                        a.wrapping_sub(b) & 255,
                        a >= b,
                        (a as i8).overflowing_sub(b as i8).1,
                    ),
                    2 => (a & b, false, false),
                    3 => (a | b, false, false),
                    4 => (a ^ b, false, false),
                    5 => (a, false, false),
                    6 => ((a * 2) & 255, a >= 128, false),
                    7 => (a / 2, a % 2 != 0, false),
                    _ => unreachable!(),
                };
                // c, n, v, y[0..7], z
                usize::from(c)
                    | ((y >> 7) << 1)
                    | (usize::from(v) << 2)
                    | (y << 3)
                    | (usize::from(y == 0) << 11)
            }
        }
    }

    pub fn check_logic(self, plan: &Plan) -> eyre::Result<usize> {
        let mut inputs = bus("a", 8).chain(bus("b", 8)).collect::<Vec<_>>();
        let outputs = match self {
            Self::Decoder => {
                inputs = bus("digit", 4).collect();
                bus("seg", 7).collect::<Vec<_>>()
            }
            Self::Adder => bus("sum", 9).collect(),
            Self::Alu => {
                inputs.extend(bus("op", 3));
                ["c", "n", "v"]
                    .map(str::to_owned)
                    .into_iter()
                    .chain(bus("y", 8))
                    .chain(["z".to_owned()])
                    .collect()
            }
        };
        ensure!(
            plan.inputs == inputs && plan.outputs.iter().map(|(n, _)| n).eq(&outputs),
            "incorrect RTL interface"
        );
        let cases = 1usize << inputs.len();
        let mut values = vec![0u64; plan.rows.len()];
        for base in (0..cases).step_by(64) {
            let lanes = (cases - base).min(64);
            for (bit, lane) in values.iter_mut().take(inputs.len()).enumerate() {
                *lane =
                    (0..lanes).fold(0, |mask, k| mask | ((((base + k) >> bit) & 1) as u64) << k);
            }
            plan.evaluate(&mut values);
            for k in 0..lanes {
                let actual = plan
                    .outputs
                    .iter()
                    .enumerate()
                    .fold(0usize, |mask, (bit, (_, s))| {
                        mask | ((((values[*s] >> k) & 1) as usize) << bit)
                    });
                ensure!(
                    actual == self.oracle(base + k),
                    "logical mismatch at case {:#x}",
                    base + k
                );
            }
        }
        Ok(cases)
    }

    /// The decoder exercises every ordered pair. The larger designs visit
    /// carry, borrow, overflow, alternating patterns and shift boundaries.
    pub fn walk(self) -> Vec<usize> {
        if self == Self::Decoder {
            return (0..16)
                .flat_map(|from| (0..16).flat_map(move |to| [from, to]))
                .collect();
        }
        let mut path = vec![0];
        let mut current = 0usize;
        for (a, b) in [
            (0, 0),
            (255, 1),
            (127, 1),
            (128, 1),
            (128, 255),
            (255, 255),
            (85, 170),
            (170, 85),
            (1, 2),
            (0, 0),
        ] {
            let ops: &[usize] = if self == Self::Adder {
                &[0]
            } else {
                &[0, 1, 3, 2, 6, 7, 5, 4, 0]
            };
            for &op in ops {
                let target: usize = a | (b << 8) | (op << 16);
                while current != target {
                    current ^= 1 << (current ^ target).trailing_zeros();
                    path.push(current);
                }
            }
        }
        path
    }
}
