//! Certified-optimum library (`docs/certified_optimum_library.md`).
//!
//! An entry answers one canonical instance: the netlist up to input
//! renaming, the box, the pins up to the east–west box mirror, and the model
//! (Φ mode, model source). It stores the optimal layout and a certificate for
//! one block fewer: an LRAT refutation of the builder CNF (`certify.rs`), or
//! (track L2) a SAT-free search-tree certificate with the witness
//! (`redstone-compiler.opt-cert.v1`, checked by `lake exe opt-check`, Lean
//! `Search.Lib.treeEntry3_sound`, about the physical specification of the
//! canonical truth tables).
//!
//! A lookup (`ExactTuning::library`, with `optimize`) computes the key, maps
//! the stored cells back through the symmetry, re-solves the query with every
//! cell fixed (so the hit is decoded and simulator-verified like any layout,
//! for the query's own Φ), and with `library_lean` re-checks the refutation
//! against a freshly encoded CNF (`lrat-check`) and the decoded world
//! (`cert-check`). Anything else falls back to the search.
//!
//! What is assumed (not proved): Φ is closed under the normalising maps
//! (Lean proves it for the physical problem, `OptCert.keySym`), and the CNF
//! is faithful to Φ (`OptCert.BudgetFaithful`).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use eyre::{bail, eyre, ContextCompat};
use serde_json::{json, Value};

use super::certify::{lean_lrat_check, literal_hash};
use super::encode::{CellKind, Encoding};
use super::netlist::{Net, NetDriver, NetId, NorNetlist};
use super::{ExactLocalPlacer, ExactOutcome, ExactPlacement, ExactPlacerConfig, ExactPlacerStats};
use crate::world::block::{BlockKind, Direction};
use crate::world::position::{DimSize, Position};

const FORMAT: &str = "redstone-compiler.exact-library.v1";
const MODEL_SOURCE: &str = include_str!("exact_placer.rsdsl");
/// Inputs up to this many are normalised over every renaming.
const MAX_PERMUTED_INPUTS: usize = 6;

fn mix(parts: &[u64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for part in parts {
        for byte in part.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn text_hash(text: &str) -> u64 {
    mix(&text.bytes().map(u64::from).collect::<Vec<_>>())
}

/// A canonical key and the symmetry that maps the query onto it.
#[derive(Debug, Clone)]
pub struct KeyInfo {
    pub key: String,
    /// The stored cells are the query's mirrored along x (`x ↦ W − 1 − x`).
    pub mirror: bool,
    /// `perm[i]`: canonical index of the query's `i`-th input (sorted names).
    pub perm: Vec<usize>,
}

/// The Φ mode when everything but the whitelisted fields is the default;
/// `None` (no lookup) otherwise.
fn phi_mode(config: &ExactPlacerConfig) -> Option<String> {
    let base = ExactPlacerConfig::new(config.dim);
    let mut c = config.clone();
    c.workers = base.workers;
    c.seed = base.seed;
    c.time_limit = base.time_limit;
    c.optimize = base.optimize;
    c.solution_progress = None;
    c.model_params = base.model_params.clone();
    c.input_sites = base.input_sites.clone();
    c.output_sites = base.output_sites.clone();
    c.tuning.library = None;
    c.tuning.library_lean = None;
    (format!("{c:?}") == format!("{base:?}")).then(|| format!("{:?}", config.model_params))
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n > MAX_PERMUTED_INPUTS {
        return vec![(0..n).collect()];
    }
    let mut out = Vec::new();
    let mut p: Vec<usize> = (0..n).collect();
    fn go(k: usize, p: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if k == p.len() {
            out.push(p.clone());
            return;
        }
        for i in k..p.len() {
            p.swap(k, i);
            go(k + 1, p, out);
            p.swap(k, i);
        }
    }
    go(0, &mut p, &mut out);
    out
}

/// Structural hash of every net with the inputs named by canonical index.
fn term_hashes(netlist: &NorNetlist, leaf: &HashMap<NetId, usize>) -> Vec<u64> {
    fn term(n: NetId, nl: &NorNetlist, leaf: &HashMap<NetId, usize>, memo: &mut Vec<Option<u64>>) -> u64 {
        if let Some(h) = memo[n] {
            return h;
        }
        let net = &nl.nets[n];
        let h = match &net.driver {
            NetDriver::Input(_) => mix(&[1, leaf[&n] as u64]),
            NetDriver::Gate | NetDriver::Or => {
                let mut children = net
                    .gate_inputs
                    .iter()
                    .map(|&c| term(c, nl, leaf, memo))
                    .collect::<Vec<_>>();
                children.sort_unstable();
                children.insert(0, if net.driver == NetDriver::Gate { 2 } else { 3 });
                mix(&children)
            }
        };
        memo[n] = Some(h);
        h
    }
    let mut memo = vec![None; netlist.nets.len()];
    (0..netlist.nets.len())
        .map(|n| term(n, netlist, leaf, &mut memo))
        .collect()
}

/// Output values of every canonical case (bit `j` of the case is canonical input `j`).
fn truth_tables(netlist: &NorNetlist, leaf: &HashMap<NetId, usize>) -> Vec<u64> {
    let n = leaf.len();
    let mut tables = vec![0u64; netlist.outputs.len()];
    for case in 0..1u64 << n {
        fn value(id: NetId, nl: &NorNetlist, leaf: &HashMap<NetId, usize>, case: u64, memo: &mut Vec<Option<bool>>) -> bool {
            if let Some(v) = memo[id] {
                return v;
            }
            let net = &nl.nets[id];
            let v = match net.driver {
                NetDriver::Input(_) => case >> leaf[&id] & 1 == 1,
                NetDriver::Gate => !net.gate_inputs.iter().any(|&c| value(c, nl, leaf, case, memo)),
                NetDriver::Or => net.gate_inputs.iter().any(|&c| value(c, nl, leaf, case, memo)),
            };
            memo[id] = Some(v);
            v
        }
        let mut memo = vec![None; netlist.nets.len()];
        for (o, (_, net)) in netlist.outputs.iter().enumerate() {
            if value(*net, netlist, leaf, case, &mut memo) {
                tables[o] |= 1 << case;
            }
        }
    }
    tables
}

fn mirror_direction(d: Direction) -> Direction {
    match d {
        Direction::East => Direction::West,
        Direction::West => Direction::East,
        d => d,
    }
}

fn mirror_position(dim: DimSize, p: Position) -> Position {
    Position(dim.0 - 1 - p.0, p.1, p.2)
}

/// A layout seen in the box mirror.
pub fn mirror_cells(dim: DimSize, cells: &[(Position, CellKind)]) -> Vec<(Position, CellKind)> {
    let mut out = cells
        .iter()
        .map(|&(p, kind)| {
            let kind = match kind {
                CellKind::Torch(d) => CellKind::Torch(mirror_direction(d)),
                CellKind::Repeater(d) => CellKind::Repeater(mirror_direction(d)),
                CellKind::Switch(d) => CellKind::Switch(mirror_direction(d)),
                k => k,
            };
            (mirror_position(dim, p), kind)
        })
        .collect::<Vec<_>>();
    out.sort();
    out
}

/// Output order and truth tables under the input numbering `perm` (`perm[i]`:
/// index of the `i`-th sorted input): by term hash and table, then position.
/// Tables are listed in that order.
pub fn canonical_outputs(netlist: &NorNetlist, perm: &[usize]) -> Option<(Vec<usize>, Vec<u64>)> {
    let names = netlist.input_names();
    let nets = names
        .iter()
        .map(|name| netlist.input_net(name))
        .collect::<Option<Vec<_>>>()?;
    let leaf = nets.iter().zip(perm).map(|(&n, &j)| (n, j)).collect::<HashMap<_, _>>();
    let terms = term_hashes(netlist, &leaf);
    let tables = truth_tables(netlist, &leaf);
    let mut order = (0..netlist.outputs.len()).collect::<Vec<_>>();
    order.sort_by_key(|&o| (terms[netlist.outputs[o].1], tables[o], o));
    let sorted = order.iter().map(|&o| tables[o]).collect();
    Some((order, sorted))
}

/// The canonical key of `config` for `placer`, or `None` when the instance
/// is not one the library answers (non-default fields, sequential logic).
pub fn canonical_key(placer: &ExactLocalPlacer, config: &ExactPlacerConfig) -> Option<KeyInfo> {
    let phi = phi_mode(config)?;
    let netlist = &placer.netlist;
    if !netlist.state.is_empty() {
        return None;
    }
    let names = netlist.input_names();
    let nets = names
        .iter()
        .map(|name| netlist.input_net(name))
        .collect::<Option<Vec<_>>>()?;
    let free = config.input_sites.is_empty() && config.output_sites.is_empty();
    let dim = config.dim;
    let mut best: Option<KeyInfo> = None;
    for perm in permutations(names.len()) {
        let leaf = nets.iter().zip(&perm).map(|(&n, &j)| (n, j)).collect::<HashMap<_, _>>();
        let terms = term_hashes(netlist, &leaf);
        let tables = truth_tables(netlist, &leaf);
        // Outputs in canonical order: by term and table, then position.
        let mut order = (0..netlist.outputs.len()).collect::<Vec<_>>();
        order.sort_by_key(|&o| (terms[netlist.outputs[o].1], tables[o], o));
        let outputs = order
            .iter()
            .map(|&o| format!("{:016x}:{:x}", terms[netlist.outputs[o].1], tables[o]))
            .collect::<Vec<_>>();
        let mut all = terms.clone();
        all.sort_unstable();
        for mirror in [false, true] {
            if mirror && free {
                continue;
            }
            let pins = if free {
                "free".to_owned()
            } else {
                let site = |p: Position| if mirror { mirror_position(dim, p) } else { p };
                let mut inputs = Vec::new();
                for (i, name) in names.iter().enumerate() {
                    let mut sites = config
                        .input_sites
                        .get(name)
                        .map(|s| {
                            s.iter()
                                .map(|&(p, d)| {
                                    let d = if mirror { mirror_direction(d) } else { d };
                                    format!("{:?}{:?}", site(p), d)
                                })
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    sites.sort();
                    inputs.push((perm[i], sites));
                }
                inputs.sort();
                let outs = order
                    .iter()
                    .map(|&o| {
                        let mut sites = config
                            .output_sites
                            .get(&netlist.outputs[o].0)
                            .map(|s| s.iter().map(|&p| format!("{:?}", site(p))).collect::<Vec<_>>())
                            .unwrap_or_default();
                        sites.sort();
                        sites
                    })
                    .collect::<Vec<_>>();
                format!("in{inputs:?}out{outs:?}")
            };
            let key = format!(
                "v1|model={:016x}|phi={}|dim={}x{}x{}|n={}|outs={}|nets={:016x}|pins={}",
                text_hash(MODEL_SOURCE),
                phi,
                dim.0,
                dim.1,
                dim.2,
                names.len(),
                outputs.join(","),
                mix(&all),
                pins
            );
            if best.as_ref().is_none_or(|b| key < b.key) {
                best = Some(KeyInfo {
                    key,
                    mirror,
                    perm: perm.clone(),
                });
            }
        }
    }
    best
}

/// One library entry, as stored in `index.json`.
#[derive(Debug, Clone)]
pub struct Entry {
    pub key: String,
    pub cost: i64,
    /// Canonical cells (the builder's cells, mirrored when its key did).
    pub cells: Vec<(Position, CellKind)>,
    /// Which canonical input each lever is (canonical coordinates).
    pub switches: Vec<(usize, Position)>,
    pub budget: usize,
    /// The builder instance (what the refutation is about).
    pub netlist: NorNetlist,
    pub dim: DimSize,
    pub input_sites: BTreeMap<String, Vec<(Position, Direction)>>,
    pub output_sites: BTreeMap<String, Vec<Position>>,
    pub model_params: BTreeMap<String, rsdsl::IValue>,
    pub certificate: Certificate,
}

/// What proves that the entry's cost is optimal.
#[derive(Debug, Clone)]
pub enum Certificate {
    /// An LRAT refutation of `budget` for the builder CNF, re-encoded on every
    /// check (`base_hash`) plus the stored lazy clauses. Relative to Φ
    /// (assumption `OptCert.BudgetFaithful`).
    Lrat { base_hash: u64, lazy: PathBuf, lrat: PathBuf },
    /// Track L2: a search-tree certificate file (`redstone-compiler.opt-cert.v1`)
    /// holding the canonical truth tables, the witness and an S2/S3 proof tree
    /// for `budget`, generated without SAT. `hash` is the FNV-1a of the file.
    /// Relative to the physical specification `Search.Realizes`, not to Φ.
    SearchTree { file: PathBuf, hash: u64, inputs: usize, tables: Vec<u64> },
}

/// FNV-1a of a file's bytes.
pub fn file_hash(path: &Path) -> eyre::Result<u64> {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in std::fs::read(path)? {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok(hash)
}

/// Lean `Search.kindIdx` of a cell kind.
pub fn lean_kind(kind: CellKind) -> u8 {
    let dir = |d: Direction| match d {
        Direction::East => 1,
        Direction::West => 2,
        Direction::South => 3,
        Direction::North => 4,
        _ => 0,
    };
    match kind {
        CellKind::Air => 0,
        CellKind::Solid => 1,
        CellKind::Dust => 2,
        CellKind::Torch(d) => 3 + dir(d),
        CellKind::Repeater(d) => 7 + dir(d),
        CellKind::Switch(d) => 12 + dir(d),
    }
}

fn kind_json(kind: CellKind) -> Value {
    match kind {
        CellKind::Air => json!("air"),
        CellKind::Solid => json!("solid"),
        CellKind::Dust => json!("dust"),
        CellKind::Torch(d) => json!(format!("torch:{d:?}")),
        CellKind::Repeater(d) => json!(format!("repeater:{d:?}")),
        CellKind::Switch(d) => json!(format!("switch:{d:?}")),
    }
}

fn parse_direction(s: &str) -> eyre::Result<Direction> {
    Ok(match s {
        "None" => Direction::None,
        "Bottom" => Direction::Bottom,
        "Top" => Direction::Top,
        "East" => Direction::East,
        "West" => Direction::West,
        "South" => Direction::South,
        "North" => Direction::North,
        _ => bail!("bad direction {s}"),
    })
}

fn parse_kind(s: &str) -> eyre::Result<CellKind> {
    Ok(match s.split_once(':') {
        None => match s {
            "air" => CellKind::Air,
            "solid" => CellKind::Solid,
            "dust" => CellKind::Dust,
            _ => bail!("bad kind {s}"),
        },
        Some(("torch", d)) => CellKind::Torch(parse_direction(d)?),
        Some(("repeater", d)) => CellKind::Repeater(parse_direction(d)?),
        Some(("switch", d)) => CellKind::Switch(parse_direction(d)?),
        _ => bail!("bad kind {s}"),
    })
}

fn pos_json(p: Position) -> Value {
    json!([p.0, p.1, p.2])
}

fn parse_pos(v: &Value) -> eyre::Result<Position> {
    let a = v.as_array().context("position")?;
    let n = |i: usize| a.get(i).and_then(Value::as_u64).map(|x| x as usize).context("coordinate");
    Ok(Position(n(0)?, n(1)?, n(2)?))
}

fn netlist_json(netlist: &NorNetlist) -> Value {
    json!({
        "nets": netlist.nets.iter().map(|net| {
            let driver = match &net.driver {
                NetDriver::Input(name) => json!({"input": name}),
                NetDriver::Gate => json!("gate"),
                NetDriver::Or => json!("or"),
            };
            json!({"name": net.name, "driver": driver, "inputs": net.gate_inputs})
        }).collect::<Vec<_>>(),
        "outputs": netlist.outputs.iter().map(|(n, id)| json!([n, id])).collect::<Vec<_>>(),
    })
}

fn parse_netlist(v: &Value) -> eyre::Result<NorNetlist> {
    let mut nets = Vec::new();
    for net in v["nets"].as_array().context("nets")? {
        let driver = match &net["driver"] {
            Value::String(s) if s == "gate" => NetDriver::Gate,
            Value::String(s) if s == "or" => NetDriver::Or,
            d => NetDriver::Input(d["input"].as_str().context("input name")?.to_owned()),
        };
        nets.push(Net {
            name: net["name"].as_str().context("net name")?.to_owned(),
            node_id: 0,
            driver,
            gate_inputs: net["inputs"]
                .as_array()
                .context("net inputs")?
                .iter()
                .map(|i| i.as_u64().map(|i| i as usize).context("net id"))
                .collect::<eyre::Result<_>>()?,
        });
    }
    let outputs = v["outputs"]
        .as_array()
        .context("outputs")?
        .iter()
        .map(|o| {
            Ok((
                o[0].as_str().context("output name")?.to_owned(),
                o[1].as_u64().context("output net")? as usize,
            ))
        })
        .collect::<eyre::Result<_>>()?;
    Ok(NorNetlist {
        nets,
        outputs,
        state: Vec::new(),
    })
}

fn params_json(params: &BTreeMap<String, rsdsl::IValue>) -> eyre::Result<Value> {
    let mut out = serde_json::Map::new();
    for (name, value) in params {
        let v = match value {
            rsdsl::IValue::Bool(b) => json!(b),
            rsdsl::IValue::Int(i) => json!(i),
            other => bail!("model param {name} = {other:?} is not storable"),
        };
        out.insert(name.clone(), v);
    }
    Ok(Value::Object(out))
}

fn parse_params(v: &Value) -> eyre::Result<BTreeMap<String, rsdsl::IValue>> {
    let mut out = BTreeMap::new();
    for (name, value) in v.as_object().context("model params")? {
        let v = match value {
            Value::Bool(b) => rsdsl::IValue::Bool(*b),
            Value::Number(n) => rsdsl::IValue::Int(n.as_i64().context("param")?),
            _ => bail!("bad model param {name}"),
        };
        out.insert(name.clone(), v);
    }
    Ok(out)
}

impl Entry {
    fn to_json(&self) -> eyre::Result<Value> {
        Ok(json!({
            "key": self.key,
            "cost": self.cost,
            "cells": self.cells.iter().map(|&(p, k)| json!([p.0, p.1, p.2, kind_json(k)])).collect::<Vec<_>>(),
            "switches": self.switches.iter().map(|&(i, p)| json!([i, p.0, p.1, p.2])).collect::<Vec<_>>(),
            "certificate": match &self.certificate {
                Certificate::Lrat { base_hash, lazy, lrat } => json!({
                    "kind": "lrat",
                    "budget": self.budget,
                    "base_hash": format!("{base_hash:016x}"),
                    "lazy": lazy.file_name().map(|f| f.to_string_lossy().into_owned()),
                    "lrat": lrat.file_name().map(|f| f.to_string_lossy().into_owned()),
                }),
                Certificate::SearchTree { file, hash, inputs, tables } => json!({
                    "kind": "search-tree",
                    "budget": self.budget,
                    "file": file.file_name().map(|f| f.to_string_lossy().into_owned()),
                    "hash": format!("{hash:016x}"),
                    "inputs": inputs,
                    "tables": tables,
                }),
            },
            "builder": {
                "netlist": netlist_json(&self.netlist),
                "dim": [self.dim.0, self.dim.1, self.dim.2],
                "input_sites": self.input_sites.iter().map(|(n, s)| (n.clone(), s.iter().map(|&(p, d)| json!([p.0, p.1, p.2, format!("{d:?}")])).collect::<Vec<_>>())).collect::<BTreeMap<_, _>>(),
                "output_sites": self.output_sites.iter().map(|(n, s)| (n.clone(), s.iter().map(|&p| pos_json(p)).collect::<Vec<_>>())).collect::<BTreeMap<_, _>>(),
                "model_params": params_json(&self.model_params)?,
            },
        }))
    }

    fn from_json(dir: &Path, v: &Value) -> eyre::Result<Self> {
        let cells = v["cells"]
            .as_array()
            .context("cells")?
            .iter()
            .map(|c| {
                Ok((
                    parse_pos(c)?,
                    parse_kind(c[3].as_str().context("cell kind")?)?,
                ))
            })
            .collect::<eyre::Result<_>>()?;
        let switches = v["switches"]
            .as_array()
            .context("switches")?
            .iter()
            .map(|s| {
                let n = |i: usize| s.get(i).and_then(Value::as_u64).map(|x| x as usize).context("switch");
                Ok((n(0)?, Position(n(1)?, n(2)?, n(3)?)))
            })
            .collect::<eyre::Result<_>>()?;
        let cert = &v["certificate"];
        let builder = &v["builder"];
        let d = parse_pos(&builder["dim"])?;
        let mut input_sites = BTreeMap::new();
        for (name, sites) in builder["input_sites"].as_object().context("input sites")? {
            let mut list = Vec::new();
            for s in sites.as_array().context("sites")? {
                list.push((parse_pos(s)?, parse_direction(s[3].as_str().context("dir")?)?));
            }
            input_sites.insert(name.clone(), list);
        }
        let mut output_sites = BTreeMap::new();
        for (name, sites) in builder["output_sites"].as_object().context("output sites")? {
            let list = sites
                .as_array()
                .context("sites")?
                .iter()
                .map(parse_pos)
                .collect::<eyre::Result<_>>()?;
            output_sites.insert(name.clone(), list);
        }
        Ok(Self {
            key: v["key"].as_str().context("key")?.to_owned(),
            cost: v["cost"].as_i64().context("cost")?,
            cells,
            switches,
            budget: cert["budget"].as_u64().context("budget")? as usize,
            netlist: parse_netlist(&builder["netlist"])?,
            dim: DimSize(d.0, d.1, d.2),
            input_sites,
            output_sites,
            model_params: parse_params(&builder["model_params"])?,
            certificate: match cert["kind"].as_str().unwrap_or("lrat") {
                "lrat" => Certificate::Lrat {
                    base_hash: u64::from_str_radix(cert["base_hash"].as_str().context("hash")?, 16)?,
                    lazy: dir.join(cert["lazy"].as_str().context("lazy file")?),
                    lrat: dir.join(cert["lrat"].as_str().context("lrat file")?),
                },
                "search-tree" => Certificate::SearchTree {
                    file: dir.join(cert["file"].as_str().context("certificate file")?),
                    hash: u64::from_str_radix(cert["hash"].as_str().context("hash")?, 16)?,
                    inputs: cert["inputs"].as_u64().context("inputs")? as usize,
                    tables: cert["tables"]
                        .as_array()
                        .context("tables")?
                        .iter()
                        .map(|t| t.as_u64().context("table"))
                        .collect::<eyre::Result<_>>()?,
                },
                k => bail!("unknown certificate kind {k}"),
            },
        })
    }

    /// The builder instance's config with the refuted budget.
    fn builder_config(&self) -> ExactPlacerConfig {
        let mut config = ExactPlacerConfig::new(self.dim);
        config.input_sites = self.input_sites.clone();
        config.output_sites = self.output_sites.clone();
        config.model_params = self.model_params.clone();
        config.max_blocks = Some(self.budget);
        config
    }

    /// The refuted CNF, freshly encoded (base) plus the stored lazy clauses.
    /// Fails when the base encoding no longer hashes as stored.
    pub fn write_cnf(&self, path: &Path) -> eyre::Result<()> {
        let Certificate::Lrat { base_hash, lazy, .. } = &self.certificate else {
            bail!("a search-tree entry has no CNF");
        };
        let config = self.builder_config();
        let encoding = Encoding::build(&self.netlist, &config)?;
        let base = encoding.cnf.literals();
        eyre::ensure!(
            literal_hash(base) == *base_hash,
            "the encoding of the builder instance changed since the entry was written"
        );
        let mut clauses = base.to_vec();
        for line in std::fs::read_to_string(lazy)?.lines() {
            for word in line.split_ascii_whitespace() {
                clauses.push(word.parse()?);
            }
        }
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        super::frat::write_dimacs(&clauses, &mut out)?;
        std::io::Write::flush(&mut out)?;
        Ok(())
    }
}

/// A loaded library: entries by key.
#[derive(Debug, Default)]
pub struct Library {
    pub dir: PathBuf,
    pub entries: HashMap<String, Entry>,
}

impl Library {
    pub fn load(dir: &Path) -> eyre::Result<Self> {
        let index = dir.join("index.json");
        let mut library = Library {
            dir: dir.to_owned(),
            entries: HashMap::new(),
        };
        if !index.exists() {
            return Ok(library);
        }
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
        eyre::ensure!(v["format"] == FORMAT, "{} is not a {FORMAT} index", index.display());
        for entry in v["entries"].as_array().context("entries")? {
            let entry = Entry::from_json(dir, entry)?;
            library.entries.insert(entry.key.clone(), entry);
        }
        Ok(library)
    }

    pub fn save(&self) -> eyre::Result<()> {
        let mut entries = self.entries.values().collect::<Vec<_>>();
        entries.sort_by(|a, b| a.key.cmp(&b.key));
        let v = json!({
            "format": FORMAT,
            "entries": entries.iter().map(|e| e.to_json()).collect::<eyre::Result<Vec<_>>>()?,
        });
        std::fs::write(self.dir.join("index.json"), serde_json::to_string_pretty(&v)?)?;
        Ok(())
    }
}

fn cache() -> &'static Mutex<HashMap<PathBuf, Arc<Library>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Library>>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Libraries are read once per process (a lookup should not parse the index).
fn cached(dir: &Path) -> eyre::Result<Arc<Library>> {
    let mut cache = cache().lock().unwrap();
    if let Some(library) = cache.get(dir) {
        return Ok(library.clone());
    }
    let library = Arc::new(Library::load(dir)?);
    cache.insert(dir.to_owned(), library.clone());
    Ok(library)
}

/// Drops the cached copy of `dir`, so the next lookup reads the index again.
pub fn forget(dir: &Path) {
    cache().lock().unwrap().remove(dir);
}

/// `EXACT_LIBRARY_CENSUS=<file>`: one line per `place` call, to estimate the
/// key space the placer really receives. Columns: whether the call is a
/// library instance (`plain`) or not (`window`), a hash of the whole
/// instance (config minus workers/seed/limits, plus the netlist) that an
/// exact-match cache would key on, the canonical key's hash or `-`, and sizes.
pub(super) fn census(placer: &ExactLocalPlacer, config: &ExactPlacerConfig) {
    let Ok(path) = std::env::var("EXACT_LIBRARY_CENSUS") else {
        return;
    };
    let key = canonical_key(placer, config);
    let mut whole = config.clone();
    whole.workers = 0;
    whole.seed = 0;
    whole.time_limit = None;
    whole.solution_progress = None;
    let wide = text_hash(&format!("{whole:?}{:?}", placer.netlist));
    let line = format!(
        "{} {:016x} {} dim={}x{}x{} inputs={} outputs={} gates={} fixed={} given={} optimize={} max_blocks={:?}\n",
        if key.is_some() { "plain" } else { "window" },
        wide,
        key.as_ref().map_or("-".to_owned(), |k| format!("{:016x}", text_hash(&k.key))),
        config.dim.0,
        config.dim.1,
        config.dim.2,
        placer.netlist.input_names().len(),
        placer.netlist.outputs.len(),
        placer.netlist.gates().count(),
        config.fixed_cells.len(),
        config.given_signals.len(),
        config.optimize,
        config.max_blocks,
    );
    use std::io::Write as _;
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}

/// Times of one lookup.
#[derive(Debug, Clone, Default)]
pub struct LookupTimes {
    pub key: Duration,
    pub fetch: Duration,
    pub resolve: Duration,
    pub lean_lrat: Duration,
    pub lean_cert: Duration,
    /// Track L2: `opt-check` on a search-tree entry (tree + witness + renaming).
    pub lean_opt: Duration,
    /// Why the last lookup fell back to the search, if it did after a hit.
    pub failure: Option<String>,
}

fn last_times() -> &'static Mutex<LookupTimes> {
    static TIMES: OnceLock<Mutex<LookupTimes>> = OnceLock::new();
    TIMES.get_or_init(Default::default)
}

/// The phase times of this process's last library hit (measurement).
pub fn last_lookup_times() -> LookupTimes {
    last_times().lock().unwrap().clone()
}

/// `ExactTuning::library`: an optimal layout from the library, verified, or
/// `None` to search.
pub(super) fn lookup(
    placer: &ExactLocalPlacer,
    config: &ExactPlacerConfig,
) -> eyre::Result<Option<(ExactOutcome, ExactPlacerStats)>> {
    let dir = config.tuning.library.as_ref().expect("library lookup without a library");
    let mut times = LookupTimes::default();
    let started = Instant::now();
    let Some(info) = canonical_key(placer, config) else {
        tracing::debug!("library: instance not normalisable");
        return Ok(None);
    };
    times.key = started.elapsed();
    let started = Instant::now();
    let library = cached(dir)?;
    let Some(entry) = library.entries.get(&info.key) else {
        tracing::info!(key = info.key, "library miss");
        return Ok(None);
    };
    times.fetch = started.elapsed();
    let started = Instant::now();
    let cells = if info.mirror {
        mirror_cells(config.dim, &entry.cells)
    } else {
        entry.cells.clone()
    };
    let mut fixed = config.clone();
    fixed.tuning.library = None;
    fixed.tuning.library_lean = None;
    fixed.optimize = false;
    fixed.workers = 1;
    let dim = config.dim;
    for x in 0..dim.0 {
        for y in 0..dim.1 {
            for z in 0..dim.2 {
                fixed.fixed_cells.insert(Position(x, y, z), CellKind::Air);
            }
        }
    }
    // Levers go in as pins of the right input (a fixed lever alone does not
    // say which input it is).
    let names = placer.netlist.input_names();
    fixed.input_sites.clear();
    for &(canonical, p) in &entry.switches {
        let p = if info.mirror { mirror_position(dim, p) } else { p };
        let Some(i) = info.perm.iter().position(|&j| j == canonical) else {
            return Ok(None);
        };
        let Some(&(_, CellKind::Switch(d))) = cells.iter().find(|(q, _)| *q == p) else {
            return Ok(None);
        };
        fixed.input_sites.entry(names[i].clone()).or_default().push((p, d));
    }
    for &(p, kind) in &cells {
        if matches!(kind, CellKind::Switch(_)) {
            fixed.fixed_cells.remove(&p);
        } else {
            fixed.fixed_cells.insert(p, kind);
        }
    }
    let (outcome, mut stats) = placer.place(&fixed)?;
    times.resolve = started.elapsed();
    let ExactOutcome::Placed(placement) = outcome else {
        tracing::warn!(key = info.key, ?outcome, "library layout rejected for this instance; searching");
        return Ok(None);
    };
    if placement.cells.len() as i64 != entry.cost {
        tracing::warn!(key = info.key, "library layout has a different cost; searching");
        return Ok(None);
    }
    if let Certificate::SearchTree { file, hash, .. } = &entry.certificate {
        // The returned world must be the stored witness (which `opt-check`
        // judges), and the certificate file must be the one indexed.
        let mut got = placement.cells.clone();
        got.sort();
        let mut want = cells.clone();
        want.sort();
        if got != want || file_hash(file).ok() != Some(*hash) {
            tracing::warn!(key = info.key, "library witness or certificate file changed; searching");
            times.failure = Some("witness or certificate file changed".into());
            *last_times().lock().unwrap() = times;
            return Ok(None);
        }
    }
    if let (Some(formal), Certificate::SearchTree { .. }) = (&config.tuning.library_lean, &entry.certificate) {
        let started = Instant::now();
        let query = query_relabel(placer, &info);
        match lean_opt_check(formal, entry, query.as_ref()) {
            Ok((true, _)) => {}
            other => {
                tracing::warn!(key = info.key, ?other, "library certificate not accepted; searching");
                times.failure = Some(format!("opt-check: {other:?}"));
                *last_times().lock().unwrap() = times;
                return Ok(None);
            }
        }
        times.lean_opt = started.elapsed();
    } else if let Some(formal) = &config.tuning.library_lean {
        let started = Instant::now();
        match lean_lrat_entry(formal, entry) {
            Ok(true) => {}
            other => {
                tracing::warn!(key = info.key, ?other, "library certificate not accepted; searching");
                times.failure = Some(format!("lrat-check: {other:?}"));
                *last_times().lock().unwrap() = times;
                return Ok(None);
            }
        }
        times.lean_lrat = started.elapsed();
        let started = Instant::now();
        match lean_cert_check(formal, &placement, &info.key) {
            Ok(true) => {}
            other => {
                tracing::warn!(key = info.key, ?other, "library layout failed cert-check; searching");
                times.failure = Some(format!("cert-check: {other:?}"));
                *last_times().lock().unwrap() = times;
                return Ok(None);
            }
        }
        times.lean_cert = started.elapsed();
    }
    stats.cost = Some(entry.cost);
    stats.lower_bound = Some(entry.cost);
    stats.optimal = true;
    stats.library_hit = Some(info.key.clone());
    *last_times().lock().unwrap() = times;
    Ok(Some((ExactOutcome::Placed(placement), stats)))
}

fn scratch(name: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    std::env::temp_dir().join(format!(
        "exact-library-{}-{}-{name}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

/// Re-encodes the entry's CNF and runs `lrat-check` on it and the stored proof.
pub fn lean_lrat_entry(formal: &Path, entry: &Entry) -> eyre::Result<bool> {
    let cnf = scratch("entry.cnf");
    entry.write_cnf(&cnf)?;
    let Certificate::Lrat { lrat, .. } = &entry.certificate else {
        bail!("not an LRAT entry");
    };
    let result = lean_lrat_check(formal, &cnf, lrat);
    let _ = std::fs::remove_file(&cnf);
    let (ok, text) = result?;
    tracing::debug!(text, "lrat-check");
    Ok(ok)
}

/// The query's view of a search-tree entry: its masks (in canonical output
/// order, bits in the query's sorted input order), `σ` (`σ[j]`: query input
/// read as canonical input `j`) and its inverse `τ` (= `perm`), the arguments
/// of Lean `ttQueryOk3`.
pub fn query_relabel(placer: &ExactLocalPlacer, info: &KeyInfo) -> Option<(Vec<u64>, Vec<usize>, Vec<usize>)> {
    let n = info.perm.len();
    let (order, _) = canonical_outputs(&placer.netlist, &info.perm)?;
    let identity = (0..n).collect::<Vec<_>>();
    let (query_order, query_tables) = canonical_outputs(&placer.netlist, &identity)?;
    let masks = order
        .iter()
        .map(|o| query_tables[query_order.iter().position(|q| q == o).unwrap()])
        .collect();
    let mut sigma = vec![0; n];
    for (i, &j) in info.perm.iter().enumerate() {
        sigma[j] = i;
    }
    Some((masks, sigma, info.perm.clone()))
}

fn comma<T: ToString>(v: &[T]) -> String {
    v.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
}

/// Runs `opt-check` on a search-tree entry, optionally for a renamed query
/// (`query_relabel`). Returns the verdict and the checker's line.
pub fn lean_opt_check(
    formal: &Path,
    entry: &Entry,
    query: Option<&(Vec<u64>, Vec<usize>, Vec<usize>)>,
) -> eyre::Result<(bool, String)> {
    let Certificate::SearchTree { file, .. } = &entry.certificate else {
        bail!("not a search-tree entry");
    };
    let exe = formal.join(".lake/build/bin/opt-check");
    let mut command = std::process::Command::new(&exe);
    if let Some((masks, sigma, tau)) = query {
        command
            .arg("--query")
            .arg(comma(masks))
            .arg("--sigma")
            .arg(comma(sigma))
            .arg("--tau")
            .arg(comma(tau));
    }
    let output = command
        .arg(file)
        .output()
        .map_err(|error| eyre!("cannot run {}: {error}", exe.display()))?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    Ok((output.status.success() && text.starts_with("VERIFIED"), text))
}

/// Checks an entry of either kind with Lean: `lrat-check` on the re-encoded
/// CNF, or `opt-check` on the search-tree certificate (canonical instance).
pub fn verify_entry(formal: &Path, entry: &Entry) -> eyre::Result<(bool, String)> {
    match &entry.certificate {
        Certificate::Lrat { lrat, .. } => {
            let cnf = scratch("entry.cnf");
            entry.write_cnf(&cnf)?;
            let result = lean_lrat_check(formal, &cnf, lrat);
            let _ = std::fs::remove_file(&cnf);
            result
        }
        Certificate::SearchTree { file, hash, .. } => {
            if file_hash(file)? != *hash {
                return Ok((false, format!("{} does not hash as indexed", file.display())));
            }
            lean_opt_check(formal, entry, None)
        }
    }
}

/// Track L2: adds a search-tree entry for `config` (free pins only). The
/// caller supplies the witness layout (`cells`, `levers` in the order of
/// `netlist.input_names()`) and an S2/S3 tree object for budget
/// `cells.len() − 1` about the canonical truth tables
/// (`canonical_tables`); no search or SAT call is made here. Writes
/// `<stem>.opt.json` and the index entry. Returns the key, or `None` when the
/// instance has no free-pin key.
pub fn add_tree_entry(
    placer: &ExactLocalPlacer,
    config: &ExactPlacerConfig,
    dir: &Path,
    cells: &[(Position, CellKind)],
    levers: &[Position],
    tree: &Value,
    regenerate: &str,
) -> eyre::Result<Option<String>> {
    let Some((info, tables)) = canonical_tables(placer, config) else {
        return Ok(None);
    };
    eyre::ensure!(levers.len() == info.perm.len(), "one lever per input");
    let mut cells = cells.iter().copied().filter(|(_, k)| *k != CellKind::Air).collect::<Vec<_>>();
    cells.sort();
    let cost = cells.len();
    eyre::ensure!(cost >= 1, "an empty witness");
    let budget = cost - 1;
    eyre::ensure!(tree["budget"].as_u64() == Some(budget as u64), "the tree refutes another budget");
    std::fs::create_dir_all(dir)?;
    let dim = config.dim;
    let cert = json!({
        "format": "redstone-compiler.opt-cert.v1",
        "kind": "search-tree",
        "key": info.key,
        "box": [dim.0, dim.1, dim.2],
        "inputs": info.perm.len(),
        "outputs": tables,
        "cost": cost,
        "witness": cells.iter().map(|&(p, k)| json!([p.0, p.1, p.2, lean_kind(k)])).collect::<Vec<_>>(),
        "regenerate": regenerate,
        "tree": tree,
    });
    let stem = format!("{:016x}", text_hash(&info.key));
    let file = dir.join(format!("{stem}.opt.json"));
    std::fs::write(&file, serde_json::to_string(&cert)?)?;
    let mut switches = levers
        .iter()
        .enumerate()
        .map(|(i, &p)| (info.perm[i], p))
        .collect::<Vec<_>>();
    switches.sort();
    let entry = Entry {
        key: info.key.clone(),
        cost: cost as i64,
        cells,
        switches,
        budget,
        netlist: placer.netlist.clone(),
        dim,
        input_sites: BTreeMap::new(),
        output_sites: BTreeMap::new(),
        model_params: config.model_params.clone(),
        certificate: Certificate::SearchTree {
            hash: file_hash(&file)?,
            file,
            inputs: info.perm.len(),
            tables,
        },
    };
    let mut library = Library::load(dir)?;
    library.entries.insert(entry.key.clone(), entry);
    library.save()?;
    forget(dir);
    Ok(Some(info.key))
}

/// The free-pin key of `config` and its canonical truth tables (bit `x` of a
/// table is the output in canonical input case `x`), or `None` when the
/// instance has no key, fixed pins, or more than 6 inputs.
pub fn canonical_tables(placer: &ExactLocalPlacer, config: &ExactPlacerConfig) -> Option<(KeyInfo, Vec<u64>)> {
    if !config.input_sites.is_empty() || !config.output_sites.is_empty() {
        return None;
    }
    let info = canonical_key(placer, config)?;
    if info.mirror || info.perm.len() > MAX_PERMUTED_INPUTS {
        return None;
    }
    let (_, tables) = canonical_outputs(&placer.netlist, &info.perm)?;
    Some((info, tables))
}

/// The `cert-check` certificate (format of `docs/lean_certificate_checker.md`)
/// of a placement: its world and every input row as the simulator settles it.
pub fn certificate_json(placement: &ExactPlacement, id: &str) -> eyre::Result<Value> {
    let document = &placement.rcell;
    let build = document.build()?;
    let world = &build.world;
    let mut blocks = Vec::new();
    for (p, block) in world.iter_block() {
        let dir = |d: Direction| match d {
            Direction::East => Some("east"),
            Direction::West => Some("west"),
            Direction::North => Some("north"),
            Direction::South => Some("south"),
            _ => None,
        };
        let attach = |d: Direction| if d == Direction::Bottom { Some("floor") } else { dir(d) };
        let entry = match block.kind {
            BlockKind::Cobble { .. } => json!({"pos": pos_json(p), "kind": "solid"}),
            BlockKind::Redstone { .. } => json!({"pos": pos_json(p), "kind": "dust"}),
            BlockKind::Torch { .. } => json!({"pos": pos_json(p), "kind": "torch", "attach": attach(block.direction).context("torch attach")?}),
            BlockKind::Switch { .. } => json!({"pos": pos_json(p), "kind": "switch", "attach": attach(block.direction).context("switch attach")?}),
            BlockKind::Repeater { .. } => json!({"pos": pos_json(p), "kind": "repeater", "dir": dir(block.direction).context("repeater dir")?}),
            _ => bail!("block {:?} outside the Lean fragment", block.kind),
        };
        blocks.push(entry);
    }
    let names = build.inputs.keys().cloned().collect::<Vec<_>>();
    let mut rows = Vec::new();
    for mask in 0..1usize << names.len() {
        let inputs = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), mask & (1 << i) != 0))
            .collect::<BTreeMap<_, _>>();
        let case = document.simulate_case(&build, inputs.clone(), 0)?;
        let sim_world = case.simulator.world();
        let mut lit = Vec::new();
        let mut level = Vec::new();
        let (mut burned_out, mut locked, mut slow) = (0usize, 0usize, 0usize);
        for (p, block) in sim_world.iter_block() {
            match block.kind {
                BlockKind::Torch { .. } if case.simulator.is_torch_burned_out(p) => burned_out += 1,
                BlockKind::Repeater { is_locked, delay, .. } => {
                    locked += usize::from(is_locked);
                    slow += usize::from(delay > 1);
                }
                _ => {}
            }
            match block.kind {
                BlockKind::Torch { is_on } | BlockKind::Switch { is_on } if is_on => lit.push(pos_json(p)),
                BlockKind::Repeater { is_on, .. } if is_on => lit.push(pos_json(p)),
                BlockKind::Redstone { strength, .. } if strength > 0 => {
                    level.push(json!([p.0, p.1, p.2, strength]))
                }
                _ => {}
            }
        }
        rows.push(json!({
            "label": format!("row {mask}"),
            "inputs": inputs,
            "expect": case.expected,
            "lit": lit,
            "level": level,
            "rust": {"burned_out": burned_out, "locked": locked, "slow_repeaters": slow},
        }));
    }
    let inputs = build
        .input_contacts
        .iter()
        .flat_map(|(name, contacts)| contacts.iter().map(move |&p| json!({"name": name, "pos": pos_json(p), "role": "input"})))
        .collect::<Vec<_>>();
    let outputs = build
        .probes
        .iter()
        .map(|(n, &p)| json!({"name": n, "pos": pos_json(p), "role": "probe"}))
        .chain(build.outputs.iter().map(|(n, &p)| json!({"name": n, "pos": pos_json(p), "role": "output"})))
        .collect::<Vec<_>>();
    let size = world.size;
    Ok(json!({
        "format": "redstone-compiler.lean-cert.v1",
        "id": id,
        "source": {"nbt": null, "rcell": null, "truth": "rcell-expect"},
        "dim": [size.0, size.1, size.2],
        "blocks": blocks,
        "unsupported": [],
        "inputs": inputs,
        "outputs": outputs,
        "rows": rows,
    }))
}

/// Runs `cert-check` on a placement's certificate.
pub fn lean_cert_check(formal: &Path, placement: &ExactPlacement, id: &str) -> eyre::Result<bool> {
    let path = scratch("cert.json");
    let id = format!("library-{:016x}", text_hash(id));
    std::fs::write(&path, serde_json::to_string(&certificate_json(placement, &id)?)?)?;
    let exe = formal.join(".lake/build/bin/cert-check");
    let output = std::process::Command::new(&exe)
        .arg(&path)
        .output()
        .map_err(|error| eyre!("cannot run {}: {error}", exe.display()))?;
    if std::env::var("EXACT_LIBRARY_KEEP_CERT").is_err() {
        let _ = std::fs::remove_file(&path);
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let pass = output.status.success() && text.lines().any(|l| l.starts_with(&format!("pass {id} ")));
    if !pass {
        tracing::warn!(%text, "cert-check");
        if let Ok(keep) = std::env::var("EXACT_LIBRARY_KEEP_CERT") {
            std::fs::write(keep, text.as_bytes())?;
        }
    }
    Ok(pass)
}

/// Builds an entry for `config` (optimum by search, then a refutation of
/// one block fewer) and adds it to the library in `dir`. Returns the key, or
/// `None` when the instance is not normalisable, the search does not prove
/// an optimum, or the refutation does not finish within `limit`.
pub fn add_entry(
    placer: &ExactLocalPlacer,
    config: &ExactPlacerConfig,
    dir: &Path,
    limit: Duration,
) -> eyre::Result<Option<String>> {
    let Some(info) = canonical_key(placer, config) else {
        return Ok(None);
    };
    std::fs::create_dir_all(dir)?;
    let mut search = config.clone();
    search.optimize = true;
    search.tuning.library = None;
    search.time_limit = Some(limit);
    let (outcome, stats) = placer.place(&search)?;
    let ExactOutcome::Placed(best) = outcome else {
        return Ok(None);
    };
    let Some(cost) = stats.cost else {
        return Ok(None);
    };
    eyre::ensure!(cost == best.cells.len() as i64, "the library assumes cost = non-air cells");
    let stem = format!("{:016x}", text_hash(&info.key));
    let mut builder = config.clone();
    builder.optimize = false;
    builder.tuning.library = None;
    builder.tuning.library_lean = None;
    let Some(refutation) =
        placer.refute_budget(&builder, cost as usize - 1, dir, &stem, limit)?
    else {
        return Ok(None);
    };
    // Keep only the lazy clauses; the base is re-encoded on every check.
    let cnf = std::fs::read_to_string(&refutation.cnf)?;
    let mut lazy = String::new();
    for (i, line) in cnf.lines().skip(1).enumerate() {
        if i >= refutation.base_clauses {
            lazy.push_str(line);
            lazy.push('\n');
        }
    }
    let lazy_path = dir.join(format!("{stem}.lazy"));
    std::fs::write(&lazy_path, lazy)?;
    std::fs::remove_file(&refutation.cnf)?;
    let cells = if info.mirror {
        mirror_cells(config.dim, &best.cells)
    } else {
        let mut c = best.cells.clone();
        c.sort();
        c
    };
    let names = placer.netlist.input_names();
    let mut switches = Vec::new();
    for input in &best.placed.inputs {
        let i = names
            .iter()
            .position(|n| *n == input.name)
            .context("placed input not in the netlist")?;
        let p = Position(input.position[0], input.position[1], input.position[2]);
        let p = if info.mirror { mirror_position(config.dim, p) } else { p };
        switches.push((info.perm[i], p));
    }
    switches.sort();
    let entry = Entry {
        key: info.key.clone(),
        cost,
        cells,
        switches,
        budget: refutation.budget,
        netlist: placer.netlist.clone(),
        dim: config.dim,
        input_sites: config.input_sites.clone(),
        output_sites: config.output_sites.clone(),
        model_params: config.model_params.clone(),
        certificate: Certificate::Lrat {
            base_hash: refutation.base_hash,
            lazy: lazy_path,
            lrat: refutation.lrat.clone(),
        },
    };
    let mut library = Library::load(dir)?;
    library.entries.insert(entry.key.clone(), entry);
    library.save()?;
    forget(dir);
    Ok(Some(info.key))
}
