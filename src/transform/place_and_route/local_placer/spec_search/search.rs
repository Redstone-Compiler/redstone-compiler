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
use super::{ExactLayout, NorNetlist, Profile, SearchConfig};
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
    pub settings: serde_json::Value,
    pub geo_replay: Option<(u32, String)>,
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
        // One inverter can power the solid above it while negative
        // literals attach directly. No dust is needed for that product.
        let strong = (pos == 0 && (direct || neg.is_power_of_two()))
            || (direct && p.outs.len() == 1 && pos.is_power_of_two() && c == mask && neg != 0);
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

// The embedder tries x first. Searching the other horizontal orientation
// can change the cost of finding shared signals without changing the box.
fn transpose_cover(grid: super::survivor_embed::Grid) -> super::survivor_embed::Grid {
    let [x, y, z] = grid.dim;
    let mut out = super::survivor_embed::Grid::new([y, x, z]);
    let (x, y) = (x as usize, y as usize);
    for (i, mut cell) in grid.cells.into_iter().enumerate() {
        if let Some(c) = &mut cell {
            // Embedder directions 0..3 are east, west, north, south.
            if c.dir < 4 {
                c.dir ^= 2;
            }
        }
        let (u, v, w) = (i % x, i / x % y, i / (x * y));
        out.cells[v + y * (u + x * w)] = cell;
    }
    out
}

enum CoverPass {
    All,
    Quick,
    Deep,
}

fn cold_start(p: &Prob, start: Instant, limit: Duration, pass: CoverPass) -> (Option<Layout>, u64) {
    let (x, y, z) = p.size;
    // A declared input that is absent from every output still needs a
    // physical lever. Group such levers on a separate support.
    let unused = p.sw.inputs.iter().enumerate().fold(0u64, |acc, (i, &bit)| {
        if p.outs
            .iter()
            .all(|&o| (o & bit) == ((o & !bit) << (1 << i)))
        {
            acc | bit
        } else {
            acc
        }
    });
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
            if unused != 0 {
                nodes.insert(Nd {
                    kind: Kind::S,
                    c: unused,
                    h: unused,
                });
            }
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
    // A torch can give strong power only to the single block above it.
    // These covers have no repeaters, so every strong support without a
    // matching torch class needs its own lever, even with extra copies.
    profiles.retain(|nodes| {
        let needs_lever = |s: &&Nd| {
            s.kind == Kind::S && s.h != 0 && !nodes.iter().any(|t| t.kind == Kind::T && t.c == s.h)
        };
        nodes.iter().filter(needs_lever).count() <= p.n
    });
    profiles.sort_by_key(Vec::len);
    // Anchor the output that best splits the truth table. Break ties by
    // preferring more required positive literals (more inverter sites).
    let mut anchors: Vec<_> = (0..p.outs.len()).collect();
    anchors.sort_by_key(|&i| {
        let f = p.outs[i];
        let balanced = f.count_ones().min((p.sw.full ^ f).count_ones());
        let positive = p.sw.inputs.iter().filter(|&&x| f & x == f).count();
        std::cmp::Reverse((balanced, positive))
    });
    let mut visits = 0;
    let dim = [x as i32, y as i32, z as i32];
    // With multiple outputs, try sparse sources and both horizontal
    // traversal orders before returning to the original, deeper search.
    let multi = p.outs.len() > 1;
    let mut sparse;
    let quick = if multi {
        sparse = profiles.clone();
        for nodes in &mut sparse {
            nodes.sort_by_key(|n| (n.kind, n.c.count_ones(), std::cmp::Reverse(n.c)));
        }
        (256, false, &sparse)
    } else {
        (1024, false, &profiles)
    };
    let passes = [quick, (2048, true, &profiles), (100_000, false, &profiles)];
    let selected = match pass {
        CoverPass::All => &passes[..],
        CoverPass::Quick => &passes[..2],
        CoverPass::Deep => &passes[2..],
    };
    for &(max_visits, transpose, candidates) in selected {
        if transpose && (!multi || x == y) {
            continue;
        }
        let mut shape = dim;
        if transpose {
            shape.swap(0, 1);
        }
        for slack in 0..=1 {
            for nodes in candidates {
                let budget = p.n + nodes.len() + slack;
                if budget > p.cells() {
                    continue;
                }
                for &first in &anchors {
                    if start.elapsed() >= limit {
                        return (None, visits);
                    }
                    let r = Embedder::new(&p.sw, true, nodes, shape, budget, max_visits)
                        .with_detached_inputs(unused)
                        .with_phi(unused != 0)
                        .with_first_output(first)
                        .run();
                    visits += r.visits;
                    if let Some(g) = r.witness {
                        let g = if transpose { transpose_cover(g) } else { g };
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
    let config = SearchConfig {
        time_ms: limit.as_millis().try_into()?,
        max_nodes,
        ..SearchConfig::default()
    };
    search_with_config(netlist, dim, &config, certificate)
}

/// Synthesize a cold layout. Checker runtime is outside the search budget.
/// For a geometric floor keep both proofs: the tree alone may certify less.
pub fn search_with_config(
    netlist: &NorNetlist,
    dim: DimSize,
    config: &SearchConfig,
    certificate: &Path,
) -> Result<SearchResult> {
    let (result, proof) = search_certified(netlist, dim, config)?;
    std::fs::write(certificate, proof)?;
    Ok(result)
}

/// Return the same search tree in memory so a composing mapper can check
/// or publish its witnesses without writing a temporary certificate.
pub fn search_certified(
    netlist: &NorNetlist,
    dim: DimSize,
    config: &SearchConfig,
) -> Result<(SearchResult, String)> {
    let limit = Duration::from_millis(config.time_ms);
    let max_nodes = config.max_nodes;
    ensure!(
        max_nodes <= u32::MAX as usize,
        "too many nodes for u32 tree indices"
    );
    ensure!(
        (1..=3).contains(&netlist.case_bits()),
        "expected 1..=3 input bits"
    );
    ensure!(max_nodes > 0, "node limit must include the root");
    let mut p = Prob::from_netlist(netlist, dim)?;
    ensure!(
        p.outs.iter().copied().collect::<BTreeSet<_>>().len() == p.outs.len(),
        "expected distinct output functions for independent probes"
    );
    if config.profile != Profile::Fast {
        p.three_input_fuel = 3;
    }
    let geo_replay = config
        .geo_certificate
        .as_deref()
        .map(|path| super::geo_floor::replay(&p, path))
        .transpose()?;
    let original = p.static_lb;
    // Spec requires distinct input bits. This bound applies to the whole
    // Spec instance, never to an individual Realizes leaf in the exported tree.
    if p.n == 2 && p.outs.iter().any(|&m| ((m >> 1) ^ (m >> 2)) & 1 != 0) {
        p.static_lb = p.static_lb.max(5);
    }
    if let Some((bound, _)) = &geo_replay {
        p.static_lb = p.static_lb.max(*bound);
    }
    let start = Instant::now();
    // Keep both quick cover orders. On multi-output three-input problems
    // try joint placement before committing to a deep embedding of one cover.
    let joint_enabled = super::joint::eligible(&p);
    let (initial, mut cover_visits) = cold_start(
        &p,
        start,
        limit / 2,
        if joint_enabled {
            CoverPass::Quick
        } else {
            CoverPass::All
        },
    );
    let mut cover_blocks = initial.as_ref().map(|l| l.blocks);
    let (mut initial, joint) = if initial.is_none() && joint_enabled {
        super::joint::run(
            &p,
            start,
            limit.mul_f64(0.90),
            config.profile == Profile::Benchmark,
        )
    } else {
        (initial, None)
    };
    if initial.is_none() && joint_enabled && start.elapsed() < limit / 2 {
        let (deep, visits) = cold_start(&p, start, limit / 2, CoverPass::Deep);
        cover_blocks = deep.as_ref().map(|l| l.blocks);
        cover_visits += visits;
        initial = deep;
    }
    let mut opts = Opts {
        limit: limit.saturating_sub(start.elapsed()),
        embed: initial.is_none(),
        max_cached: max_nodes.min(50_000),
        ..Opts::default()
    };
    // Benchmark work is limited by nodes, with a time safety limit.
    // Competing incumbent threads can otherwise give different witnesses.
    if config.profile == Profile::Benchmark {
        opts.threads = 1;
        opts.lns = false;
        opts.embed = false;
    }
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
    // Restore the bound available to the tree itself. Spec requirements
    // and the optional geometry proof apply only at the root.
    p.static_lb = original;
    let (proof, _) = anytime::certificate(&p, &r, depth);
    let settings = serde_json::json!({
        "config": config, "tree": opts, "depth": depth, "joint": joint,
        "fuel": anytime::emit_fuel(&p), "cover_ms": (limit / 2).as_millis(),
    });
    let result = SearchResult {
        layout,
        blocks: r.u,
        outputs: p.sw.outputs,
        nodes: r.nodes,
        expanded: r.expanded,
        cover_visits,
        cover_blocks,
        settings,
        geo_replay,
    };
    Ok((result, proof))
}
