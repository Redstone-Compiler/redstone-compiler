//! Direct block-domain search for a minimum-size combinational circuit in a fixed box.
//! No SAT solver, saved layouts or gate library. The truth-table cover is only an
//! upper-bound heuristic. It never restricts the tree accepted by anytime-check.
use std::collections::BTreeSet;
use std::path::Path;
use std::time::{Duration, Instant};

use eyre::{ensure, Result};

use super::anytime::{self, Layout, Opts, Prob};
use super::geo_bound::{Kind, Nd};
use super::survivor_embed::Embedder;
use super::{ExactLayout, NorNetlist};
use crate::world::position::DimSize;

pub struct SearchResult {
    pub layout: Option<ExactLayout>,
    /// All non-air cells, including the input levers.
    pub blocks: Option<usize>,
    pub outputs: Vec<(String, u64)>,
    pub nodes: usize,
    pub expanded: usize,
    pub cover_visits: u64,
    pub cover_blocks: Option<usize>,
}

// Cover the selected rows by cubes, preferring those that cover the most
// remaining cases with the fewest literals. Each cube is a NOR of the
// literals it excludes. Positive literals need an inverter on that input.
fn cover(p: &Prob, mask: u64, nodes: &mut BTreeSet<Nd>, direct: bool) {
    let full = p.sw.full;
    let mut cubes = vec![(full, 0usize, 0usize)];
    for (i, &x) in p.sw.inputs.iter().enumerate() {
        for j in 0..cubes.len() {
            let (c, pos, neg) = cubes[j];
            cubes.push((c & x, pos | (1 << i), neg));
            cubes.push((c & !x, pos, neg | (1 << i)));
        }
    }
    let mut left = mask;
    let mut count = 0;
    let mut levers_only = true;
    while left != 0 {
        let &(c, pos, neg) = cubes
            .iter()
            .filter(|&&(c, _, _)| c != full && c & !mask == 0)
            .max_by_key(|&&(c, pos, neg)| {
                (
                    (c & left).count_ones(),
                    std::cmp::Reverse((pos | neg).count_ones()),
                )
            })
            .expect("every minterm is a cube");
        left &= !c;
        count += 1;
        if pos.is_power_of_two() && neg == 0 {
            continue;
        }
        levers_only = false;
        for (i, &x) in p.sw.inputs.iter().enumerate() {
            if pos & (1 << i) != 0 {
                nodes.insert(Nd {
                    kind: Kind::T,
                    c: full ^ x,
                    h: 0,
                });
                nodes.insert(Nd {
                    kind: Kind::S,
                    c: x,
                    h: x,
                });
            }
        }
        nodes.insert(Nd {
            kind: Kind::T,
            c,
            h: 0,
        });
        let drive = full ^ c;
        let strong = pos == 0 && (direct || neg.is_power_of_two());
        nodes.insert(Nd {
            kind: Kind::S,
            c: drive,
            h: if strong { drive } else { 0 },
        });
        if !strong {
            nodes.insert(Nd {
                kind: Kind::D,
                c: drive,
                h: 0,
            });
        }
    }
    if count > 1 || p.sw.inputs.contains(&mask) {
        nodes.insert(Nd {
            kind: Kind::D,
            c: mask,
            h: 0,
        });
        nodes.insert(Nd {
            kind: Kind::S,
            c: mask,
            h: if direct && levers_only { mask } else { 0 },
        });
    }
}

fn cold_start(p: &Prob, start: Instant, limit: Duration) -> (Option<Layout>, u64) {
    let (x, y, z) = p.size;
    let mut profiles = Vec::new();
    for inverted in [false, true] {
        for direct in [true, false] {
            let mut nodes = BTreeSet::new();
            for &out in &p.outs {
                let target = if inverted { p.sw.full ^ out } else { out };
                cover(p, target, &mut nodes, direct);
                if inverted {
                    nodes.insert(Nd {
                        kind: Kind::S,
                        c: target,
                        h: 0,
                    });
                    nodes.insert(Nd {
                        kind: Kind::D,
                        c: target,
                        h: 0,
                    });
                    nodes.insert(Nd {
                        kind: Kind::T,
                        c: out,
                        h: 0,
                    });
                }
            }
            // An input can attach to the support under merged dust while
            // the dust adds other cases to its weak power. A lever already
            // needed by an inverter cannot power another support directly.
            let profile: Vec<_> = nodes.into_iter().collect();
            let mut mixed = profile.clone();
            for &x in &p.sw.inputs {
                if mixed.iter().any(|n| n.h & x == x) {
                    continue;
                }
                if let Some(s) = mixed.iter_mut().find(|n| n.kind == Kind::S && n.c & x == x) {
                    s.h |= x;
                }
            }
            for candidate in [mixed, profile] {
                if !profiles.contains(&candidate) {
                    profiles.push(candidate);
                }
            }
        }
    }
    profiles.sort_by_key(Vec::len);
    let mut visits = 0;
    // A shared function can require multiple physical copies. Vary the
    // anchor as well: the rarer output can constrain the geometry much sooner.
    // Probe each alternative briefly before spending the larger budget.
    for max_visits in [1024, 100_000] {
        for slack in 0..=1 {
            for nodes in &profiles {
                let budget = p.n + nodes.len() + slack;
                if budget > p.cells() {
                    continue;
                }
                for first in 0..p.outs.len() {
                    if start.elapsed() >= limit {
                        return (None, visits);
                    }
                    let r = Embedder::new(
                        &p.sw,
                        true,
                        nodes,
                        [x as i32, y as i32, z as i32],
                        budget,
                        max_visits,
                    )
                    .with_first_output(first)
                    .run();
                    visits += r.visits;
                    if let Some(g) = r.witness {
                        if let Some(l) = anytime::validate(p, &anytime::kinds_of_grid(p.size, &g)) {
                            return (Some(l), visits);
                        }
                    }
                }
            }
        }
    }
    (None, visits)
}

/// Search with a soft time budget and a hard limit on stored tree nodes.
/// Always emit a replayable certificate, even when the frontier is open.
/// Only a successful independent Lean replay establishes a lower bound.
pub fn search(
    netlist: &NorNetlist,
    dim: DimSize,
    limit: Duration,
    max_nodes: usize,
    certificate: &Path,
) -> Result<SearchResult> {
    ensure!(
        (1..=3).contains(&netlist.case_bits()),
        "expected 1..=3 input bits"
    );
    ensure!(max_nodes > 0, "node limit must include the root");
    let p = Prob::from_netlist(netlist, dim)?;
    ensure!(
        p.outs.iter().copied().collect::<BTreeSet<_>>().len() == p.outs.len(),
        "expected distinct output functions for independent probes"
    );
    let start = Instant::now();
    let (initial, cover_visits) = cold_start(&p, start, limit / 2);
    let cover_blocks = initial.as_ref().map(|l| l.blocks);
    let opts = Opts {
        limit: limit.saturating_sub(start.elapsed()),
        embed: initial.is_none(),
        max_cached: max_nodes.min(50_000),
        ..Opts::default()
    };
    let r = anytime::run_bounded(&p, &opts, &mut std::io::sink(), initial, max_nodes);
    let layout = r.best.as_ref().map(|b| b.to_exact_layout(&p)).transpose()?;
    // Keep larger proofs cheap to replay. Truncated leaves are open,
    // so the checker can never mistake an unexplored region for a refutation.
    let depth = if p.n == 3 {
        0
    } else if r.nodes > 50000 {
        8
    } else {
        p.cells()
    };
    anytime::try_emit(&p, &r, certificate, depth)?;
    Ok(SearchResult {
        layout,
        blocks: r.u,
        outputs: p.sw.outputs,
        nodes: r.nodes,
        expanded: r.expanded,
        cover_visits,
        cover_blocks,
    })
}
