//! Functional hashing and bounded NOR resynthesis for small combinational graphs.
//!
//! The mapper treats signal names as metadata. It keeps both polarities of
//! each primary input available, identifies equal signals by all input
//! assignments, and scores competing cones by unshared gates and taps.
//! A final structural pass extracts repeated ORs before routing.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use eyre::ensure;

use super::nor_plan::Plan;

type Truth = Arc<[u64]>;

/// Node numbers are topological. Only the complete truth table is used as
/// an equivalence key, so correlated inputs to a cone need no special rules.
struct Bank {
    n: usize,
    rows: Vec<Vec<usize>>,
    truth: Vec<Truth>,
    id: HashMap<Truth, usize>,
    shared: Vec<bool>,
}

impl Bank {
    fn new(n: usize) -> Self {
        let mut bank = Self {
            n,
            rows: vec![],
            truth: vec![],
            id: HashMap::new(),
            shared: vec![],
        };
        // For fewer than six inputs the one word repeats the truth table.
        let words = (1usize << n).div_ceil(64);
        for bit in 0..n {
            let mask = if bit < 6 {
                (0..64).fold(0, |a, b| a | (((b as u64 >> bit) & 1) << b))
            } else {
                0
            };
            let value = (0..words)
                .map(|j| {
                    if bit < 6 {
                        mask
                    } else {
                        0u64.wrapping_sub(((j >> (bit - 6)) & 1) as u64)
                    }
                })
                .collect();
            bank.insert(Vec::new(), value);
        }
        // An expansion through a primary input may need its other polarity.
        // Pruning at the end drops unneeded inversions.
        for i in 0..n {
            bank.insert(vec![i], bank.truth[i].iter().map(|x| !x).collect());
        }
        bank
    }

    fn insert(&mut self, row: Vec<usize>, value: Truth) -> usize {
        let i = self.rows.len();
        self.id.insert(value.clone(), i);
        self.truth.push(value);
        self.rows.push(row);
        self.shared.push(false);
        i
    }

    fn nor(&self, row: &[usize]) -> Truth {
        let mut out = vec![!0u64; self.truth[0].len()];
        for &s in row {
            for (word, x) in out.iter_mut().zip(self.truth[s].iter()) {
                *word &= !*x;
            }
        }
        out.into()
    }

    fn simplify(&self, row: &mut Vec<usize>) {
        row.sort_unstable();
        row.dedup();
        self.prune(row, 0);
    }

    fn prune(&self, row: &mut Vec<usize>, start: usize) {
        for i in (start..row.len()).rev() {
            if row.len() == 1 {
                break;
            }
            // Remove s only when every assignment making it true also
            // makes one of the other sources true.
            let redundant = self.truth[row[i]].iter().enumerate().all(|(word, &v)| {
                v == 0
                    || row.iter().enumerate().fold(v, |mask, (j, &s)| {
                        if j == i {
                            mask
                        } else {
                            mask & !self.truth[s][word]
                        }
                    }) == 0
            });
            if redundant {
                row.remove(i);
            }
        }
    }

    // Dropping the differing literals enlarges each product. Accept that
    // enlargement only when it remains entirely inside the target OFF-set.
    fn merge(&mut self, row: &mut Vec<usize>, target: &[u64]) {
        'again: loop {
            for k in 1..row.len() {
                for j in 0..k {
                    let b = &self.rows[row[k]];
                    let a = &self.rows[row[j]];
                    let common = a
                        .iter()
                        .filter(|s| b.contains(s))
                        .copied()
                        .collect::<Vec<_>>();
                    if !common.is_empty()
                        && self
                            .nor(&common)
                            .iter()
                            .zip(target)
                            .all(|(x, y)| x & y == 0)
                    {
                        row[j] = self.gate(common);
                        row.remove(k);
                        continue 'again;
                    }
                }
            }
            break;
        }
        self.simplify(row);
    }

    fn gate(&mut self, mut row: Vec<usize>) -> usize {
        let value = self.nor(&row);
        if let Some(&s) = self.id.get(&value) {
            return s;
        }
        self.simplify(&mut row);
        self.insert(row, value)
    }

    // Charge one per tap and three for the base of a gate. A shared
    // subgraph has already been paid for by another consumer.
    fn cost(&self, sources: &[usize]) -> usize {
        let mut seen = vec![false; self.rows.len()];
        let mut todo = sources.to_vec();
        let mut cost = sources.len();
        while let Some(i) = todo.pop() {
            if i < self.n || self.shared[i] || seen[i] {
                continue;
            }
            seen[i] = true;
            cost += 3 + self.rows[i].len();
            todo.extend(&self.rows[i]);
        }
        cost
    }

    // Append literals whose OR is the complement of signal i.
    fn extend_negative(&self, row: &mut Vec<usize>, i: usize) {
        if i < self.n {
            row.push(self.n + i);
        } else {
            row.extend_from_slice(&self.rows[i]);
        }
    }

    fn opposite(&mut self, row: &[usize]) -> Option<Vec<usize>> {
        // ~(~(A | S) | ~(B | S)) = S | (A & B). Factor the common OR,
        // then give the complement a chance to be shared by other gates.
        if row.len() != 2 || row.iter().any(|&i| self.shared[i] || i < self.n) {
            return None;
        }
        let a = &self.rows[row[0]];
        let b = &self.rows[row[1]];
        let mut products = a
            .iter()
            .copied()
            .filter(|s| b.contains(s))
            .collect::<Vec<_>>();
        if products.is_empty() || (a.len() - products.len()) * (b.len() - products.len()) > 3 {
            return None;
        }
        let left = a
            .iter()
            .copied()
            .filter(|s| !products.contains(s))
            .collect::<Vec<_>>();
        let right = b
            .iter()
            .copied()
            .filter(|s| !products.contains(s))
            .collect::<Vec<_>>();
        for &x in &left {
            for &y in &right {
                let mut term = vec![];
                for i in [x, y] {
                    self.extend_negative(&mut term, i);
                }
                products.push(self.gate(term));
            }
        }
        self.simplify(&mut products);
        Some(products)
    }

    // An earlier shared signal may replace several masked terms even
    // when none of them equals that signal outside this cone.
    fn substitute(&self, mut row: Vec<usize>, value: &[u64]) -> (Vec<usize>, usize) {
        let mut cost = self.cost(&row);
        if row.len() > 1 {
            for i in 0..self.rows.len() {
                if i >= self.n && !self.shared[i]
                    || row.contains(&i)
                    || self.truth[i]
                        .iter()
                        .zip(value.iter())
                        .any(|(x, y)| x & y != 0)
                {
                    continue;
                }
                let mut trial = vec![i];
                trial.extend_from_slice(&row);
                self.prune(&mut trial, 1);
                if trial.len() > row.len() {
                    continue;
                }
                let score = self.cost(&trial);
                if score < cost {
                    cost = score;
                    row = trial;
                }
            }
            row.sort_unstable();
        }

        (row, cost)
    }

    fn expand(&mut self, mut row: Vec<usize>, mut cost: usize, value: &[u64]) -> Vec<usize> {
        let original = self.rows.len();
        for _ in 0..12 {
            let mut best = None;
            for (k, &term) in row.iter().enumerate() {
                if term < self.n || self.shared[term] || term >= original {
                    continue;
                }
                for j in 0..self.rows[term].len() {
                    let branch = self.rows[term][j];
                    if branch < self.n || self.rows[branch].len() > 12 {
                        continue;
                    }
                    // !S & !branch = OR over b in branch of (!S & b).
                    // Each product is one NOR, built by splicing in b's
                    // own sources and removing redundant literals.
                    let mut trial = row.clone();
                    trial.remove(k);
                    for b in self.rows[branch].clone() {
                        let mut product = self.rows[term].clone();
                        product.remove(j);
                        self.extend_negative(&mut product, b);
                        trial.push(self.gate(product));
                    }
                    self.merge(&mut trial, value);
                    let score = self.cost(&trial);
                    if score < cost {
                        cost = score;
                        best = Some(trial);
                    }
                }
            }
            let Some(better) = best else { break };
            row = better;
        }
        // Newly generated products only depend on pre-existing rows.
        // Re-intern just the winners to bound temporary table storage.
        let records = row
            .iter()
            .map(|&r| self.rows[r].clone())
            .collect::<Vec<_>>();
        while self.rows.len() > original {
            self.rows.pop();
            self.shared.pop();
            self.id.remove(&self.truth.pop().unwrap());
        }
        for (r, srcs) in row.iter_mut().zip(records) {
            if *r >= original {
                *r = self.gate(srcs);
            }
        }
        row
    }

    fn improve(&mut self, mut row: Vec<usize>) -> usize {
        let value = self.nor(&row);
        if let Some(&s) = self.id.get(&value) {
            return s;
        }
        self.simplify(&mut row);
        // Reuse explicit ORs before searching wider rewrites.
        for i in self.n..self.rows.len() {
            if self.rows[i].len() == 1 {
                let inner = self.rows[i][0];
                let set = &self.rows[inner];
                if set.len() > 1 && set.iter().all(|s| row.contains(s)) {
                    row.retain(|s| !set.contains(s));
                    row.push(i);
                }
            }
        }
        self.merge(&mut row, &value);
        let (row, cost) = self.substitute(row, &value);
        let mut row = self.expand(row, cost, &value);
        if let Some(&s) = self.id.get(&value) {
            return s;
        }
        if let Some(alt) = self.opposite(&row) {
            if self.cost(&alt) + 4 <= self.cost(&row) {
                let id = self.gate(alt);
                row = vec![id];
            }
        }
        if let Some(&s) = self.id.get(&value) {
            return s;
        }
        self.insert(row, value)
    }

    fn finish(self, plan: &Plan, mut outputs: Vec<(String, usize)>) -> Plan {
        let mut chosen = vec![false; self.rows.len()];
        chosen[..self.n].fill(true);
        for &(_, node) in &outputs {
            chosen[node] = true;
        }
        for i in (self.n..self.rows.len()).rev() {
            if chosen[i] {
                for &s in &self.rows[i] {
                    chosen[s] = true;
                }
            }
        }
        let mut rows = vec![];
        let mut remap = vec![0; self.rows.len()];
        for (i, sources) in self.rows.into_iter().enumerate() {
            if chosen[i] {
                remap[i] = rows.len();
                rows.push(sources.into_iter().map(|s| remap[s]).collect());
            }
        }
        for (_, s) in &mut outputs {
            *s = remap[*s];
        }
        Plan {
            inputs: plan.inputs.clone(),
            rows,
            outputs,
        }
    }
}

fn optimize_once(plan: &Plan) -> Plan {
    let n = plan.inputs.len();
    let mut bank = Bank::new(n);
    let mut remap = (0..n).collect::<Vec<_>>();
    let mut uses = vec![0; plan.rows.len()];
    for &s in plan.rows.iter().flatten() {
        uses[s] += 1;
    }
    // The output tap must remain live even without an internal consumer.
    for (_, s) in &plan.outputs {
        uses[*s] += 2;
    }
    for (i, sources) in plan.rows.iter().enumerate().skip(n) {
        let id = bank.improve(sources.iter().map(|&s| remap[s]).collect());
        if uses[i] > 1 {
            let mut todo = vec![id];
            while let Some(s) = todo.pop() {
                if !bank.shared[s] {
                    bank.shared[s] = true;
                    todo.extend_from_slice(&bank.rows[s]);
                }
            }
        }
        remap.push(id);
    }
    let outputs = plan
        .outputs
        .iter()
        .map(|(name, i)| (name.clone(), remap[*i]))
        .collect();
    bank.finish(plan, outputs)
}

fn factor(mut plan: Plan) -> Plan {
    let n = plan.inputs.len();
    let rows = &mut plan.rows;
    for row in &mut *rows {
        row.sort_unstable();
    }
    let mut map = rows
        .iter()
        .enumerate()
        .skip(n)
        .map(|(i, r)| (r.clone(), i))
        .collect::<HashMap<_, _>>();
    loop {
        // Common subexpressions are intersections of fan-in sets. Favor
        // savings in taps, charging for both stages of the positive OR.
        let mut patterns = BTreeSet::new();
        for (i, a) in rows.iter().enumerate() {
            if a.len() < 3 {
                continue;
            }
            for b in &rows[..i] {
                if b.len() < 2 {
                    continue;
                }
                let common = a
                    .iter()
                    .copied()
                    .filter(|s| b.contains(s))
                    .collect::<Vec<_>>();
                if common.len() > 1 {
                    patterns.insert(common);
                }
            }
        }
        let best = patterns
            .into_iter()
            .filter_map(|sub| {
                let uses = rows
                    .iter()
                    .filter(|r| r.len() > sub.len() && sub.iter().all(|s| r.contains(s)))
                    .count();
                let savings = uses * (sub.len() - 1);
                let cost = match map.get(&sub) {
                    Some(&inv) if map.contains_key(&vec![inv]) => 0,
                    Some(_) => 3,
                    None => sub.len() + 5,
                };
                (savings > cost).then(|| (savings - cost, sub))
            })
            .max();
        let Some((_, pattern)) = best else { break };
        let inv = *map.entry(pattern.clone()).or_insert_with(|| {
            rows.push(pattern.clone());
            rows.len() - 1
        });
        let node = *map.entry(vec![inv]).or_insert_with(|| {
            rows.push(vec![inv]);
            rows.len() - 1
        });
        for r in &mut *rows {
            if r.len() > pattern.len() && pattern.iter().all(|s| r.contains(s)) {
                r.retain(|s| !pattern.contains(s));
                r.push(node);
                r.sort_unstable();
            }
        }
    }

    // Factoring may have introduced forward references. Emit the live
    // cones in postorder and preserve the declared primary input order.
    let mut ids = vec![usize::MAX; rows.len()];
    let mut new = vec![Vec::new(); n];
    for (i, id) in ids[..n].iter_mut().enumerate() {
        *id = i;
    }
    let mut roots = plan.outputs.iter().map(|&(_, s)| s).collect::<Vec<_>>();
    roots.sort_unstable();
    for root in roots {
        let mut todo = vec![(root, false)];
        while let Some((i, ready)) = todo.pop() {
            if ids[i] != usize::MAX {
                continue;
            }
            if ready {
                let mut inputs = rows[i].iter().map(|&s| ids[s]).collect::<Vec<_>>();
                inputs.sort_unstable();
                inputs.dedup();
                ids[i] = new.len();
                new.push(inputs);
            } else {
                todo.push((i, true));
                todo.extend(rows[i].iter().rev().map(|&s| (s, false)));
            }
        }
    }
    for (_, id) in &mut plan.outputs {
        *id = ids[*id];
    }
    plan.rows = new;
    plan
}

pub fn optimize(plan: &Plan) -> eyre::Result<Plan> {
    let n = plan.inputs.len();
    ensure!((1..=20).contains(&n), "expected 1..20 primary inputs");
    ensure!(
        plan.rows.len() >= n && plan.rows[..n].iter().all(Vec::is_empty),
        "invalid primary inputs"
    );
    for (i, sources) in plan.rows.iter().enumerate().skip(n) {
        ensure!(
            !sources.is_empty() && sources.iter().all(|&s| s < i),
            "invalid NOR input at row {i}"
        );
    }
    ensure!(
        plan.outputs.iter().all(|(_, s)| *s < plan.rows.len()),
        "invalid NOR output"
    );
    let score = |p: &Plan| (p.rows.len(), p.rows.iter().map(Vec::len).sum::<usize>());
    let mut current = optimize_once(plan);
    for _ in 1..4 {
        let next = optimize_once(&current);
        if score(&next) >= score(&current) {
            break;
        }
        current = next;
    }
    Ok(factor(current))
}

/// For truth tables that fit one word, enumerate ternary cubes (0, 1,
/// don't care). Select terms across all outputs at once. A term covering
/// several outputs costs a single column plus one tap per output.
pub fn cover(plan: &Plan, positive: bool) -> Plan {
    let n = plan.inputs.len();
    assert!(n <= 6);
    let mut bank = Bank::new(n);
    let mut values = vec![0; plan.rows.len()];
    for (v, t) in values.iter_mut().zip(&bank.truth[..n]) {
        *v = t[0];
    }
    plan.evaluate(&mut values);
    let mut uncovered = plan
        .outputs
        .iter()
        .map(|&(_, i)| if positive { values[i] } else { !values[i] })
        .collect::<Vec<_>>();
    let initial = uncovered.clone();
    let mut sums = vec![Vec::new(); initial.len()];
    let mut cubes = Vec::new();
    for mut code in 1..3usize.pow(n as u32) {
        let mut row = vec![];
        for j in 0..n {
            match code % 3 {
                1 => row.push(j),
                2 => row.push(n + j),
                _ => {}
            }
            code /= 3;
        }
        let mask = bank.nor(&row)[0];
        let legal = initial
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (mask & !v == 0).then_some(i))
            .collect::<Vec<_>>();
        if !legal.is_empty() {
            cubes.push((mask, row, legal));
        }
    }
    while uncovered.iter().any(|&v| v != 0) {
        let (mask, row, legal) = cubes
            .iter()
            .max_by_key(|(mask, row, legal)| {
                let gain = legal
                    .iter()
                    .map(|&i| (mask & uncovered[i]).count_ones() as usize)
                    .sum::<usize>();
                let cost = if row.len() == 1 { 1 } else { 3 + row.len() };
                (gain * 1024 / cost, std::cmp::Reverse(row.len()))
            })
            .unwrap();
        for &i in legal {
            if uncovered[i] & mask != 0 {
                uncovered[i] &= !mask;
                sums[i].push(bank.gate(row.clone()));
            }
        }
    }
    let outputs = plan
        .outputs
        .iter()
        .zip(sums)
        .map(|((name, _), terms)| {
            // A constant zero can be formed from any input and its complement.
            let id = if terms.is_empty() {
                let zero = bank.gate(vec![0, n]);
                bank.gate(vec![zero])
            } else {
                bank.gate(terms)
            };
            (
                name.clone(),
                if positive { bank.gate(vec![id]) } else { id },
            )
        })
        .collect();
    factor(bank.finish(plan, outputs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_unused_inputs_and_collapses_disguised_aliases() -> eyre::Result<()> {
        let mut plan = Plan {
            inputs: vec!["alpha".into(), "beta".into(), "spare".into()],
            rows: vec![
                vec![],
                vec![],
                vec![],
                vec![0, 1],
                vec![3],
                vec![4, 0],
                vec![0, 1, 0],
            ],
            outputs: vec![("p".into(), 5), ("q".into(), 6)],
        };
        let reduced = optimize(&plan)?;
        assert_eq!(plan.inputs, reduced.inputs);
        assert_eq!(reduced.rows.len(), 4);
        assert_eq!(reduced.outputs[0].1, reduced.outputs[1].1);
        plan.rows[4] = vec![5];
        assert!(optimize(&plan).is_err());
        Ok(())
    }

    #[test]
    fn generated_networks_preserve_each_truth_table() -> eyre::Result<()> {
        let mut seed = 101u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize
        };
        for n in 1..=8 {
            for _ in 0..16 {
                let mut rows = vec![vec![]; n];
                for i in n..n + 30 {
                    rows.push((0..1 + next() % 5).map(|_| next() % i).collect());
                }
                let plan = Plan {
                    inputs: (0..n).map(|i| format!("i{i}")).collect(),
                    outputs: (0..6)
                        .map(|i| (format!("o{i}"), rows.len() - 1 - i))
                        .collect(),
                    rows,
                };
                let mapped = optimize(&plan)?;
                let mut used = vec![false; mapped.rows.len()];
                for (i, row) in mapped.rows.iter().enumerate() {
                    assert_eq!(row.is_empty(), i < n);
                    for &s in row {
                        assert!(s < i);
                        used[s] = true;
                    }
                }
                for &(_, s) in &mapped.outputs {
                    used[s] = true;
                }
                assert!(used[n..].iter().all(|&x| x));
                for q in 0..1usize << n {
                    let eval = |p: &Plan| {
                        let mut values = vec![0; p.rows.len()];
                        for (i, x) in values[..n].iter_mut().enumerate() {
                            *x = (q >> i & 1) as u64;
                        }
                        p.evaluate(&mut values);
                        p.outputs
                            .iter()
                            .map(|(k, s)| (k.clone(), values[*s] & 1))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(eval(&mapped), eval(&plan));
                }
            }
        }
        Ok(())
    }
}
