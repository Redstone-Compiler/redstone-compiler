//! Bounded-search alternative to guessing a separate path rank for every
//! powered cell. A path can take any number of steps in each pass through
//! the box. Reversing the sweep allows paths to turn back. Switches, torches,
//! taps, bus merges and the edges used by each row are physical SAT choices.
use std::collections::BTreeMap;

use rsdsl::Program;

use super::acyclic;
use super::encode::{Encoding, TORCH_ATTACH};

pub(super) fn encode(
    enc: &Encoding,
    program: &mut Program,
    passes: usize,
    rows: u64,
    reverse_passes: usize,
) {
    let count = enc.geometry.len();
    let mut order: Vec<_> = (0..count).collect();
    order.sort_unstable_by_key(|&c| {
        let p = enc.geometry.position(c);
        (p.0 + p.1 + p.2, p.2, p.1, p.0)
    });
    let mut position = vec![0; count];
    for (i, &c) in order.iter().enumerate() {
        position[c] = i;
    }
    let mut edges = BTreeMap::<(usize, usize), Vec<i32>>::new();
    for e in acyclic::power_edges(&enc.relations, count, true) {
        if e.source != e.sink {
            let active = program.all_literal(&e.literals(enc).collect::<Vec<_>>());
            edges.entry((e.source, e.sink)).or_default().push(active);
        }
    }
    let mut ingress = vec![Vec::new(); count];
    for ((s, t), choices) in edges {
        let active = program.any_literal(&choices);
        if active != -1 {
            ingress[t].push((s, active));
        }
    }
    let mut drivers = enc.torch.iter().map(|v| v.to_vec()).collect::<Vec<_>>();
    for sw in &enc.switches {
        drivers[sw.cell].push(sw.lit);
    }
    let drivers = drivers
        .iter()
        .map(|v| program.any_literal(v))
        .collect::<Vec<_>>();
    for row in (0..enc.cases).filter(|r| passes > 0 && rows & (1 << r) != 0) {
        let mut reached = drivers
            .iter()
            .enumerate()
            .map(|(c, &root)| program.all_literal(&[root, enc.values[c][row]]))
            .collect::<Vec<_>>();
        propagate(program, &mut reached, &order, &position, &ingress, passes);
        for (c, proof) in reached.into_iter().enumerate() {
            program.add_clause(
                &[-enc.values[c][row], proof],
                "켜진 칸까지 스위치·토치에서 실제 전원 경로가 이어짐",
            );
        }
    }

    // This optional search branch excludes unused active devices. Positions of
    // all seven demanded ports are literals from the same complete SAT problem.
    if reverse_passes > 0 {
        let mut reverse = vec![Vec::new(); count];
        for (sink, neighbors) in ingress.iter().enumerate() {
            for &(source, wire) in neighbors {
                reverse[source].push((sink, wire));
            }
        }
        for (c, orientations) in enc.torch.iter().enumerate() {
            for (&torch, attach) in orientations.iter().zip(TORCH_ATTACH) {
                if let Some(base) = enc.geometry.step(c, attach) {
                    reverse[base].push((c, torch));
                }
            }
        }
        let mut terminals = vec![Vec::new(); count];
        for o in &enc.output_sites {
            terminals[o.cell].push(o.lit);
        }
        let mut used = terminals
            .iter()
            .map(|ends| program.any_literal(ends))
            .collect::<Vec<_>>();
        propagate(
            program,
            &mut used,
            &order,
            &position,
            &reverse,
            reverse_passes,
        );
        for (c, route) in used.into_iter().enumerate() {
            for device in enc.torch[c]
                .iter()
                .chain(&enc.repeater[c])
                .copied()
                .chain([enc.dust[c]])
            {
                program.add_clause(
                    &[-device, route],
                    "능동 배선과 토치는 실제 출력의 입력 쪽에 존재",
                );
            }
        }
    }
}

fn propagate(
    program: &mut Program,
    reached: &mut [i32],
    order: &[usize],
    position: &[usize],
    ingress: &[Vec<(usize, i32)>],
    passes: usize,
) {
    for sweep in 0..passes {
        let ascending = sweep % 2 == 0;
        for step in 0..order.len() {
            let c = order[if ascending {
                step
            } else {
                order.len() - step - 1
            }];
            let mut ways = vec![reached[c]];
            for &(s, active) in &ingress[c] {
                if (position[s] < position[c]) == ascending {
                    ways.push(program.all_literal(&[active, reached[s]]));
                }
            }
            reached[c] = program.any_literal(&ways);
        }
    }
}
