//! A stacked sum-of-products array. X distributes data, Y computes
//! products, Z distributes opcode masks and links neighboring bits.
use std::collections::BTreeMap;

use redstone_compiler::transform::place_and_route::local_placer::shared::CellKind::{self, *};
use redstone_compiler::transform::place_and_route::local_placer::shared::ExactLayout;
use redstone_compiler::world::block::Direction::{self, *};
use redstone_compiler::world::position::{DimSize, Position};

// Each (X, rows) column requires every listed rail to be powered.
// Rails 0, 4, 8 carry Cin, B, A. The next even row carries their inverse.
// On the sign slice rows 12 and 14 carry SUB and ADD.
pub type Terms = &'static [(i32, &'static [i32])];
pub const RIPPLE: Terms = &[
    (2, &[8, 4]),
    (4, &[8, 0]),
    (6, &[10, 4]),
    (8, &[10, 0]),
    (10, &[4, 0]),
];
pub const RESULT: Terms = &[
    (12, &[8, 6, 2]),
    (14, &[10, 4, 2]),
    (16, &[10, 6, 0]),
    (18, &[8, 4, 0]),
    (20, &[8, 6]),
    (22, &[10, 4]),
    (24, &[8]),
    (26, &[4]),
    (28, &[8, 4]),
    (32, &[8]),
];
pub const LEFT: Terms = &[(34, &[8])];
pub const RIGHT: Terms = &[(38, &[8])];
pub const CARRY: Terms = &[
    (46, &[14, 8, 4]),
    (48, &[14, 8, 0]),
    (50, &[14, 4, 0]),
    (52, &[12, 8, 6]),
    (54, &[12, 8, 2]),
    (56, &[12, 6, 2]),
];
pub const OVERFLOW: Terms = &[
    (58, &[14, 8, 4, 2]),
    (60, &[14, 10, 6, 0]),
    (62, &[12, 8, 6, 0]),
    (64, &[12, 10, 4, 2]),
];

// (tower X, opcode value, significant opcode bits). Each mask inhibits
// adjacent columns. The last two towers feed the sign slice directly.
pub const SELECT: [(i32, usize, usize); 10] = [
    (13, 0, 6),
    (17, 0, 6),
    (21, 4, 7),
    (25, 3, 7),
    (29, 2, 7),
    (31, 5, 7),
    (35, 6, 7),
    (39, 7, 7),
    (41, 0, 7),
    (43, 1, 7),
];
pub const RIPPLE_SELECT: [(i32, usize); 2] = [(3, 0), (7, 1)];

type P = (i32, i32, i32);
#[derive(Default)]
struct Array {
    cells: BTreeMap<P, CellKind>,
    inputs: BTreeMap<String, (P, Direction)>,
    outputs: BTreeMap<String, P>,
    probes: Vec<P>,
}

impl Array {
    #[track_caller]
    fn put(&mut self, x: i32, y: i32, z: i32, k: CellKind) {
        if matches!(k, Repeater(_) | Dust) {
            self.put(x, y, z - 1, Solid);
        }
        if let Some(prev) = self.cells.insert((x, y, z), k) {
            panic!("clash at {x} {y} {z} {k:?} vs {prev:?}");
        }
    }

    fn drive(&mut self, name: String, x: i32, y: i32, z: i32) {
        self.put(x - 1, y, z, Switch(East));
        self.inputs.insert(name, ((x - 1, y, z), East));
    }

    fn dual(&mut self, x: i32, y: i32, z: i32, end: i32, end_inv: i32) {
        self.put(x, y, z, Solid);
        self.put(x, y + 1, z, Torch(South));
        self.put(x, y + 2, z, Dust);
        for (row, last) in [(y, end), (y + 2, end_inv)] {
            for i in x + 1..=last {
                self.put(
                    i,
                    row,
                    z,
                    if (i - x) % 2 == 0 {
                        Solid
                    } else {
                        Repeater(West)
                    },
                );
            }
        }
    }

    // A lit torch marks a failed literal. Long flag columns need a
    // repeater before the dust signal from row zero decays.
    fn column(&mut self, x: i32, z: i32, rows: &[i32], end: i32) {
        let mut lo = end;
        let mut hi = end;
        for &r in rows {
            lo = lo.min(r);
            hi = hi.max(r);
            self.put(x, r, z - 2, Torch(Bottom));
        }
        for y in lo..=hi {
            self.put(
                x,
                y,
                z,
                if end == 15 && y == 7 {
                    Repeater(South)
                } else {
                    Dust
                },
            );
        }
    }

    fn product(&mut self, x: i32, z: i32, rows: &[i32], end: i32, dy: i32) {
        self.column(x, z, rows, end);
        let dir = if dy == 1 { South } else { North };
        self.put(x, end + dy, z, Repeater(dir));
        self.put(x, end + dy * 2, z, Solid);
        self.put(x, end + dy * 3, z, Torch(dir));
    }

    fn shaft(&mut self, x: i32, y: i32, base: i32, top: i32) {
        for h in base + 1..=top {
            self.put(
                x,
                y,
                h,
                if (h - base) % 2 == 1 {
                    Torch(Bottom)
                } else {
                    Solid
                },
            );
        }
    }

    fn controls(&mut self) {
        let z = -10;
        for bit in 0..3 {
            let y = 4 * bit;
            self.drive(format!("op_{bit}"), -1, y, z);
            self.dual(-1, y, z, 43, 43);
        }
        // One tower inhibits a pair of product columns. The two
        // arithmetic masks ignore bit 0 (add vs subtract).
        for (x, op, mask) in SELECT {
            let rows = (0..3)
                .filter(|&i| mask >> i & 1 == 1)
                .map(|i| 4 * i + if op >> i & 1 == 1 { 0 } else { 2 })
                .collect::<Vec<_>>();
            self.column(x, z + 3, &rows, 10);
            self.put(x, 11, z + 3, Repeater(South));
            self.put(x, 12, z + 3, Solid);
            self.shaft(x, 12, z + 3, if x > 39 { 56 } else { 60 });
        }
        for (x, mode) in RIPPLE_SELECT {
            let r = if mode == 0 { 2 } else { 0 };
            self.column(x, z + 3, &[r], 0);
            self.put(x, -1, z + 3, Repeater(North));
            self.put(x, -2, z + 3, Solid);
            self.shaft(x, -2, z + 3, 52);
        }
    }

    fn slice(&mut self, bit: i32) {
        let z = 8 * bit;
        let last = bit == 7;
        let end = if last { 64 } else { 0 };
        self.drive(format!("a_{bit}"), 0, 8, z + 1);
        self.dual(0, 8, z + 1, end.max(38), end.max(22));
        self.drive(format!("b_{bit}"), 0, 4, z + 1);
        self.dual(0, 4, z + 1, end.max(28), end.max(22));
        self.dual(0, 0, z + 1, end.max(18), end.max(18));
        self.probes.push((0, 0, z + 1));
        let h = z + 4;
        if !last {
            // Addition ripples majority(A,B,Cin). Subtraction uses
            // majority(!A,B,borrow). The B & Cin term is common.
            for &(x, rows) in RIPPLE {
                self.product(x, h, rows, -3, -1);
            }
            for x in 2..=10 {
                self.put(x, -7, h, Dust);
            }
            self.put(1, -7, h, Repeater(East));
            self.put(0, -7, h, Solid);
            self.shaft(0, -7, h, h + 3);
            for x in -2..=0 {
                self.put(x, -7, h + 5, Dust);
            }
            for y in -6..=0 {
                self.put(-2, y, h + 5, Dust);
            }
            self.put(-1, 0, h + 5, Repeater(West));
        }
        // Sum or difference is A XOR B XOR incoming carry/borrow.
        for &(x, r) in RESULT.iter().chain(LEFT).chain(RIGHT) {
            self.product(x, h, r, 13, 1);
        }
        // OR the local result and both incoming shifts. Fold previous
        // nonzero bits up the tower and invert once at the top for Z.
        for x in 12..=32 {
            self.put(x, 17, h, Dust);
        }
        self.put(22, 18, h, Repeater(South));
        self.put(22, 19, h, Solid);
        self.shaft(22, 19, h, if last { h + 1 } else { h + 7 });
        self.outputs.insert(format!("y_{bit}"), (22, 17, h));
        if last {
            self.outputs.insert("n".into(), (22, 17, h));
            self.outputs.insert("z".into(), (22, 19, h + 1));
        }
        // The two shift paths terminate at the adjacent bit combs.
        // The descending path detours around the final flag wires.
        self.put(34, 17, h, Dust);
        self.put(38, 17, h, Dust);
        if !last {
            for i in 1..=4 {
                self.put(34, 17 + i, h + i, Dust);
            }
            self.put(33, 21, h + 4, Repeater(East));
            self.put(32, 21, h + 4, Dust);
            for i in 1..4 {
                self.put(32, 21 - i, h + 4 + i, Dust);
            }
        }
        if bit > 0 {
            for i in 1..=7 {
                self.put(38, 17 + i, h - i, Dust);
            }
            for x in 30..38 {
                self.put(x, 24, h - 7, if x == 34 { Repeater(East) } else { Dust });
            }
            for y in 18..24 {
                self.put(30, y, h - 8, if y == 19 { Repeater(North) } else { Dust });
            }
        }
    }

    fn flags(&mut self) {
        let z = 57;
        let h = 60;
        for x in [41, 43] {
            self.put(x, 12, z, Solid);
        }
        self.put(44, 12, z, Torch(West));
        self.put(41, 13, z, Torch(South));
        self.put(41, 14, z, Dust);
        self.put(42, 14, z, Dust);
        for (row, x0) in [(12, 45), (14, 43)] {
            for x in x0..=64 {
                self.put(x, row, z, if x % 2 == 1 { Repeater(West) } else { Solid });
            }
        }
        for &(x, t) in CARRY.iter().chain(OVERFLOW) {
            self.product(x, h, t, 15, 1);
        }
        for x in 58..=64 {
            self.put(x, 19, h, Dust);
        }
        self.outputs.insert("v".into(), (61, 19, h));
        // Bring A[0] >> 1 up the tower and merge both shifted-out
        // bits with the final carry or inverted borrow.
        self.put(39, 17, 4, Repeater(West));
        self.put(40, 17, 4, Solid);
        self.shaft(40, 17, 4, 60);
        self.put(41, 17, h, Repeater(West));
        self.put(42, 17, h, Dust);
        self.put(42, 18, h, Dust);
        self.put(34, 18, h, Dust);
        for x in (34..=36).chain(40..=56) {
            self.put(x, 19, h, Dust);
        }
        for x in [36, 40] {
            self.put(x, 20, h, Dust);
        }
        for x in 36..=40 {
            self.put(x, 21, h, if x == 38 { Repeater(West) } else { Dust });
        }
        self.outputs.insert("c".into(), (47, 19, h));
    }

    fn finish(self) -> (ExactLayout, Vec<Position>) {
        let xmin = self.cells.keys().map(|p| p.0).min().unwrap();
        let ymin = self.cells.keys().map(|p| p.1).min().unwrap();
        let zmin = self.cells.keys().map(|p| p.2).min().unwrap();
        let shift = |(x, y, z): P| {
            Position(
                (x - xmin) as usize,
                (y - ymin) as usize,
                (z - zmin) as usize,
            )
        };
        let size = DimSize(
            self.cells.keys().map(|p| shift(*p).0 + 1).max().unwrap(),
            self.cells.keys().map(|p| shift(*p).1 + 1).max().unwrap(),
            self.cells.keys().map(|p| shift(*p).2 + 1).max().unwrap(),
        );
        let cells = self.cells.into_iter().map(|(p, k)| (shift(p), k)).collect();
        let inputs = self
            .inputs
            .into_iter()
            .map(|(s, (p, d))| (s, shift(p), d))
            .collect();
        let outputs = self
            .outputs
            .into_iter()
            .map(|(s, p)| (s, shift(p)))
            .collect();
        let probes = self.probes.into_iter().map(shift).collect();
        (
            ExactLayout {
                dim: size,
                cells,
                inputs,
                outputs,
                signals: BTreeMap::new(),
                delays: BTreeMap::new(),
            },
            probes,
        )
    }
}

pub fn stack() -> (ExactLayout, Vec<Position>) {
    let mut a = Array::default();
    a.controls();
    for i in 0..8 {
        a.slice(i);
    }
    a.flags();
    a.finish()
}
