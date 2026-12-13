//! Bit-sliced ALU. Logical ids stand for positive signals. The physical
//! tracks carry their complements, so a bank of torch taps realizes NOR.
use std::collections::BTreeMap;

#[derive(serde::Serialize, Default)]
pub struct Circuit {
    pub gates: Vec<Vec<usize>>,
    pub inputs: BTreeMap<String, usize>,
    pub outputs: BTreeMap<String, usize>,
}

impl Circuit {
    fn input(&mut self, name: String) -> usize {
        let id = self.gates.len();
        self.gates.push(vec![]);
        self.inputs.insert(name, id);
        id
    }

    fn nor(&mut self, signals: &[usize]) -> usize {
        let id = self.gates.len();
        self.gates.push(signals.to_vec());
        id
    }

    fn not(&mut self, a: usize) -> usize {
        self.nor(&[a])
    }

    // Collapse the one-bit word. ADD, SUB and XOR all have the same
    // low bit here. Shifting clears Y and shifts A into carry.
    fn single() -> Self {
        let mut c = Self::default();
        let a = c.input("a_0".into());
        let b = c.input("b_0".into());
        let [i, j, k] = [0, 1, 2].map(|n| c.input(format!("op_{n}")));
        let [na, nb, ni, nj, nk] = [a, b, i, j, k].map(|x| c.not(x));
        let terms = [
            c.nor(&[a, nb, i, j]),
            c.nor(&[a, nb, ni, k]),
            c.nor(&[na, b, ni, k]),
            c.nor(&[na, b, j]),
            c.nor(&[na, nb, nj, k]),
            c.nor(&[na, ni, j, nk]),
        ];
        let z = c.nor(&terms);
        let y = c.not(z);
        let add = c.nor(&[na, nb, j, k]);
        let shift = c.nor(&[na, nj, nk]);
        let sub = c.nor(&[b, ni, j, k]);
        let nc = c.nor(&[add, shift, sub]);
        let carry = c.not(nc);
        let low = c.nor(&[a, i]);
        let high = c.nor(&[na, ni]);
        let v = c.nor(&[low, high, nb, j, k]);
        for (name, id) in [("c", carry), ("n", y), ("v", v), ("y_0", y), ("z", z)] {
            c.outputs.insert(name.into(), id);
        }
        c
    }

    pub fn alu(width: usize) -> Self {
        if width == 1 {
            return Self::single();
        }
        let mut c = Self::default();
        let op = [0, 1, 2].map(|i| c.input(format!("op_{i}")));
        let neg = op.map(|a| c.not(a));
        // Decode the shared opcode only once. The arithmetic selector
        // intentionally ignores op[0], which chooses addition vs subtraction.
        let arith = c.nor(&op[1..]);
        let no_arith = c.not(arith);
        let mut mask = [0; 8];
        let mut sub = 0;
        for (i, m) in mask.iter_mut().enumerate().skip(1) {
            let select = c.nor(&[0, 1, 2].map(|j| if (i >> j) & 1 == 0 { op[j] } else { neg[j] }));
            if i == 1 {
                sub = select;
            }
            *m = c.not(select);
        }
        let mut carry = sub;
        let mut nc = mask[1];
        let mut right = None;
        let mut left = None;
        let mut ys = vec![];

        let mut shifted_out = vec![];
        for i in 0..width {
            let (a, na) = right.take().unwrap_or_else(|| {
                let a = c.input(format!("a_{i}"));
                (a, c.not(a))
            });
            let b = c.input(format!("b_{i}"));
            let nb = c.not(b);
            // r = b XOR sub. For all logic and shift operations r = b.
            let both = c.nor(&[nb, mask[1]]);
            let neither = c.nor(&[b, sub]);
            let r = c.nor(&[both, neither]);
            let nr = c.not(r);
            let kill = c.nor(&[a, r]);
            let generate = c.nor(&[na, nr]);
            let prop = c.nor(&[kill, generate]);

            // cout = generate OR (cin AND !kill). This bypasses the
            // propagate XOR on the ripple path.
            let through = c.nor(&[nc, kill]);
            let next_nc = c.nor(&[generate, through]);
            let next = c.not(next_nc);
            let mut terms = vec![
                c.nor(&[no_arith, kill, generate, carry]),
                c.nor(&[no_arith, prop, nc]),
                c.nor(&[mask[2], na, nr]),
                c.nor(&[mask[3], kill]),
                c.nor(&[mask[4], kill, generate]),
                c.nor(&[mask[5], na]),
            ];
            if let Some(prev) = left {
                terms.push(c.nor(&[mask[6], prev]));
            }
            if i + 1 < width {
                let a = c.input(format!("a_{}", i + 1));
                let na = c.not(a);
                terms.push(c.nor(&[mask[7], na]));
                right = Some((a, na));
            }
            left = Some(na);
            let ny = c.nor(&terms);
            let y = c.not(ny);
            ys.push(y);

            c.outputs.insert(format!("y_{i}"), y);
            if i == 0 {
                shifted_out.push(c.nor(&[mask[7], na]));
            } else if i + 1 == width {
                shifted_out.push(c.nor(&[mask[6], na]));
            }
            if i + 1 == width {
                c.outputs.insert("n".into(), y);
                let neither = c.nor(&[carry, next]);
                let both = c.nor(&[nc, next_nc]);
                let overflow = c.nor(&[no_arith, neither, both]);
                c.outputs.insert("v".into(), overflow);
                shifted_out.push(c.nor(&[no_arith, next_nc]));
            }
            carry = next;
            nc = next_nc;
        }
        let no_carry = c.nor(&shifted_out);
        let flag = c.not(no_carry);
        c.outputs.insert("c".into(), flag);
        let zero = c.nor(&ys);
        c.outputs.insert("z".into(), zero);
        c
    }

    pub fn eval(&self, q: usize, values: &mut [bool]) {
        for (bit, &row) in self.inputs.values().enumerate() {
            values[row] = q >> bit & 1 != 0;
        }
        for (row, sources) in self.gates.iter().enumerate() {
            if !sources.is_empty() {
                values[row] = !sources.iter().any(|&s| values[s]);
            }
        }
    }
}
