//! Exact local placement. See [`native`] for direct block search without SAT.
//!
//! The original CaDiCaL backend works as follows.
//!
//! The beam-search placer commits one route at a time, so early routes can
//! seal off later fan-out branches. This placer instead encodes every block,
//! every net label, and the simulator's power-propagation rules for the whole
//! box as one CNF formula (see `encode`). Placement and routing are solved
//! simultaneously, so a satisfying assignment is a complete layout.
//!
//! Each solution is rebuilt as a world and checked with the simulator in all
//! input cases and settled transitions. A layout that fails is excluded with a
//! blocking clause and the search resumes incrementally. Several solver
//! instances with different seeds run in parallel; the first verified layout
//! wins. An `Unsat` answer proves that no layout exists in the box under the
//! encoded rules and limits (`rank_levels`, `max_blocks`, pin sites).
//!
//! Design notes: `docs/exact_local_placer.md`.

mod acyclic;
pub mod adder;
#[cfg(test)] mod block_census;
pub mod block_bound;
mod bus_origins;
mod bus_power;
pub mod certify;
mod cnf;
pub mod library;
mod compact;
mod checkpoint_routing;
mod checkpoint_junctions;
mod construct;
mod dimacs;
mod dsl;
mod encode;
mod frat;
mod gate_cycles;
mod graph_corridors;
mod graph_paths;
mod graph_pack;
mod graph_regions;
mod influence;
mod layout;
mod netlist;
mod nor_scaffold;
mod origin_sets;
mod port_audit;
mod port_functions;
mod port_paths;
mod port_replay;
mod power_certificate;
mod progress;
mod proven_pruning;
pub use proven_pruning::ProvenPruning;
mod class_bound;
mod class_cnf;
mod dominance;
pub use dominance::Dominance;
#[cfg(test)]
mod fast_opt_dominance;
mod routing_order;
#[cfg(test)]
mod search_benchmark;
mod solver;
mod sweep_power;
mod synthesis;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod default_mode_ring;
#[cfg(test)]
mod representation_loss;
#[cfg(test)]
mod fast_opt_cases;
#[cfg(test)]
mod fast_opt_dp;
#[cfg(test)]
mod fast_opt_lower_bound;
#[cfg(test)]
mod fast_opt_n1;
#[cfg(test)]
mod fast_opt_xor;
#[cfg(test)]
mod fast_opt_n3;
#[cfg(test)]
mod fast_opt_n4;
#[cfg(test)]
mod fast_opt_library;
#[cfg(test)]
mod fast_opt_l0;
#[cfg(test)]
mod fast_opt_s0;
mod geo_bound;
#[cfg(test)]
mod geo_cert;
#[cfg(test)]
mod mirror_closure;
#[cfg(test)]
mod merged_xor14;
mod survivor_embed;
mod anytime;
pub mod native;
#[cfg(test)]
mod fast_opt_s1;
#[cfg(test)]
mod fast_opt_s2;
mod s3_sem;
mod s4_comp;
#[cfg(test)]
mod s5_exact;
#[cfg(test)]
mod real_lns;
#[cfg(test)]
mod s5_bin;
#[cfg(test)]
mod cnf_grounding;
mod s3_bin;
#[cfg(test)]
mod fast_opt_status;
#[cfg(test)]
mod fast_opt_l2;
mod tiling;
mod timing;
mod verify;
mod working_set;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub use compact::{AttemptTime, CompactionConfig, CompactionReport};
pub use construct::{ConstructionConfig, ConstructionReport, GateOrder};
pub use dimacs::DimacsComments;
pub use encode::CellKind;
pub use layout::{ExactLayout, InputPolicy, OutputPolicy};
pub use netlist::{Net, NetDriver, NetId, NorNetlist};
pub use nor_scaffold::nor_template;
pub use synthesis::{synthesize, Synthesis, SynthesisOptions, SynthesisOutcome};
pub use tiling::assemble_chain;
pub use timing::{
    analyze as analyze_timing, analyze_from as analyze_timing_from, depth_bounds, Timing,
};
pub use verify::ExactVerificationFailure;

use self::cnf::Lit;
use self::encode::Encoding;
use self::solver::{SatSolver, SolveResult, StopSignal};
use crate::graph::logic::LogicGraph;
use crate::output::{OutputEndpoint, PlacedWorld};
use crate::physical_cell::PhysicalCellDocument;
use crate::world::block::Direction;
use crate::world::position::{DimSize, Position};

#[derive(Debug, Clone)]
pub struct ExactPlacerConfig {
    pub dim: DimSize,
    /// Candidate `(switch position, attach direction)` per input. Inputs not
    /// listed may use any boundary cell.
    pub input_sites: BTreeMap<String, Vec<(Position, Direction)>>,
    /// Optional logical contract. Each of these truth functions must be
    /// produced by a torch somewhere in the box.
    pub required_torch_functions: std::collections::BTreeSet<u64>,
    /// Candidate observation cells per output. Outputs not listed may use any cell.
    pub output_sites: BTreeMap<String, Vec<Position>>,
    /// Rows on which each combinational observation must agree with its net.
    /// Absent entries require the entire table. Unspecified bits still obey
    /// the physical model and are checked against the simulator.
    pub output_care: BTreeMap<String, u64>,
    /// In a partial raw combinational search, ground electrical propagation
    /// only for the union of the observed rows. Inactive rows are simulated
    /// before returning any placement.
    pub project_cared_electrical_rows: bool,
    /// Outputs that must drive the cell beyond the box: a torch, or a repeater
    /// whose output side is outside, on one of the output's sites.
    pub driving_outputs: std::collections::BTreeSet<String>,
    /// Replaces the netlist outputs with these nets, each observable on one of
    /// its candidate cells (used for partial layouts and interfaces).
    pub observations: Option<Vec<(NetId, Vec<Position>)>>,
    /// Inputs that have no switch in this layout (not placed yet).
    pub absent_inputs: std::collections::BTreeSet<String>,
    /// Cells whose block kind is fixed.
    pub fixed_cells: BTreeMap<Position, CellKind>,
    /// Each cell may keep this kind or become Air. Used to minimize an
    /// existing layout globally over all deletion subsets, without relocating it.
    pub removable_cells: BTreeMap<Position, CellKind>,
    /// Signal functions (bit per input case) of fixed cells taken from an
    /// earlier verified layout. Their class is fixed and they need no
    /// justification (rank, stage, contributing source) in this solve; the
    /// simulator still checks the whole layout (rsdsl model only).
    pub given_signals: BTreeMap<Position, u64>,
    /// Optional restricted signal vocabulary. Zero and primary input classes
    /// remain available. This is a synthesis restriction, not a complete
    /// pruning rule; UNSAT is relative to these functions when supplied.
    pub signal_functions: Option<std::collections::BTreeSet<u64>>,
    /// Additional Boolean functions allowed on physical wires/supports.
    /// They enlarge the synthesis vocabulary; all simulator checks remain.
    pub extra_signal_functions: std::collections::BTreeSet<u64>,
    /// Partial layouts to exclude: at least one listed cell must differ.
    pub blocked: Vec<Vec<(Position, CellKind)>>,
    /// Upper bound on a power chain between two torch stages (local rank).
    /// Zero enforces acyclic power lazily with loop formulas instead; that is
    /// complete but converged far slower in measurements.
    pub rank_levels: usize,
    /// Upper bound on torches plus repeaters in series.
    /// Zero forbids torch feedback lazily instead.
    pub stage_levels: usize,
    /// Optional upper bound on non-air blocks.
    pub max_blocks: Option<usize>,
    /// Parallel solver instances with distinct seeds.
    pub workers: usize,
    pub seed: u32,
    pub time_limit: Option<Duration>,
    /// Maximum simulator rejections per worker before giving up.
    pub max_refinements: usize,
    /// Allow dust and repeaters that are never powered. They are harmless but
    /// useless, so synthesis leaves them out; checking hand-made cells may not.
    pub allow_unpowered_wires: bool,
    /// Diagnostic only: guard each relation's soundness clauses with a
    /// literal that tests can assume false to locate model/simulator mismatches.
    #[doc(hidden)]
    pub relax_soundness: bool,
    /// Fixed or given cells whose units are not folded into the formula, so
    /// a refutation that needs them names them
    /// (`ExactLocalPlacer::proof_core`).
    #[doc(hidden)]
    pub soft_fixed_cells: std::collections::BTreeSet<Position>,
    /// Diagnostic only: ground in the original rule order without folding
    /// required units (fixed and given cells) into later formulas. Same
    /// models, larger CNF; for comparisons and for checking the folding.
    #[doc(hidden)]
    pub no_fold: bool,
    /// After the first verified layout, keep asking for a cheaper one (the
    /// model's `minimize` cost, by default the number of non-air blocks)
    /// until a cheaper one is proven impossible or time runs out. The bound
    /// is an assumption on one incremental solver per worker, and workers
    /// share the best layout found so far.
    pub optimize: bool,
    /// Save every improving whole-model solution, without fixing any cells.
    /// These frames have passed the placer verifier; callers may require
    /// stronger application-specific transition checks before publishing them.
    pub solution_progress: Option<std::path::PathBuf>,
    /// With `optimize`, the last worker raises a proven lower bound with
    /// core-guided search (OLL) instead of lowering the best cost; optimality
    /// is proven once the two meet. With one worker the search is pure OLL.
    /// Off by default: on the cells measured so far the bound rose one unit
    /// per core with each core slower than the last, and the direct proof
    /// finished first (see docs/exact_local_placer.md).
    pub core_guided: bool,
    /// A model file to ground instead of the built-in `exact_placer.rsdsl`.
    /// It must declare the families the placer reads back (`Kind`, `Sig`,
    /// `Powered`, `Conn`, `Points`, `Hard`, `Feeds`, `Contrib`, `Rank`,
    /// `Stage`, `Observe`) and the instance facts and params it fills.
    pub model_file: Option<std::path::PathBuf>,
    /// Extra model params, for example `max_repeaters`; they override the
    /// model's defaults and the params the placer derives from this config.
    pub model_params: BTreeMap<String, rsdsl::IValue>,
    /// Lay the cell out as a tile that repeats along X with a ripple carry.
    pub carry: Option<CarryTiling>,
    /// Bound output delays (`output_delays`): the model's `Stage` becomes an
    /// arrival time in redstone ticks over every power relation, including
    /// the fixed cells' (see `timing.rs`). Raise `stage_levels` to the
    /// longest path in the box.
    /// Keep one of each family of layouts that mirror each other along x
    /// or y (the model's mirror rule). Only applied when the instance is
    /// symmetric: default input and output sites, nothing fixed or given,
    /// no carry, no driving outputs.
    pub box_symmetry: Option<BoxSymmetry>,
    pub timing: bool,
    /// With `timing`: the most redstone ticks each named output may settle
    /// after the inputs change (at most `stage_levels`).
    pub output_delays: BTreeMap<String, usize>,
    /// Observations (by name) that must sit on a block, not dust or a torch:
    /// the support block of a NOR being built in stages (`construct.rs`).
    pub solid_observations: std::collections::BTreeSet<String>,
    /// Search and verification constants.
    pub tuning: ExactTuning,
}

/// A cell that tiles along X, each copy passing a carry to the next (a
/// ripple-carry adder bit, say).
///
/// The carry crosses the seam as a torch: the next tile's carry-in torch,
/// at its first X slice, is attached across the seam to this tile's
/// carry-out block, at its last X slice in the same `(y, z)` column. A torch
/// inverts, so the carry-out block carries the complement of the carry, and
/// the input the tile is solved with is the complement of the carry in.
///
/// The box holds the tile at `x >= 2` behind two ghost slices that stand for
/// the previous tile: the `input` switch at `x = 0`, attached East, drives
/// the ghost block at `x = 1`, which the carry-in torch at `x = 2` reads.
/// The `output` is observed on the carry-out block at `x = dim.0 - 1` in the
/// switch's column. Nothing else may interact across the seam, where the
/// neighbor holds another bit's signals; the simulator still checks only
/// the box, so check an assembled chain too.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CarryTiling {
    /// The complement of the carry in, driven by the switch in the ghost slice.
    pub input: String,
    /// The complement of the carry out, observed on a block.
    pub output: String,
}

impl CarryTiling {
    /// Width of the ghost slices in front of the tile.
    pub const GHOST: usize = 2;
}

/// Search and verification constants. The defaults are the values the placer
/// was measured with; they are fields so experiments need no code edits.
#[derive(Debug, Clone)]
pub struct ExactTuning {
    /// Seed spacing between portfolio workers (`seed + worker * stride`).
    pub worker_seed_stride: u32,
    /// Try progressively more logical functions on the same incremental solver.
    /// Preliminary calls have no physical assumptions and cannot return a placement.
    pub logical_stage_budget: Option<Duration>,
    /// During preliminary calls, try synthesizing just the active functions.
    pub isolate_logical_stages: bool,
    /// Stage electrical truth-table rows while requiring every output from the start.
    pub stage_input_cases: bool,
    /// Case-subset CEGIS (`docs/case_subset_cegis.md`): the per-case electrical
    /// rules are grounded behind one gate per input case, and only the cases
    /// in the working set start (and stay) enabled, from this initial mask.
    /// A model of the relaxed formula is checked against every case with its
    /// blocks fixed; the cases that refute it join the working set. Dropping
    /// cases only removes constraints, so an Unsat under the working set (with
    /// or without a cost bound) is an Unsat of the full model (Lean
    /// `CaseRelax.lean`). Every layout that reaches the simulator has a
    /// full-case model. Incompatible with `stage_input_cases`.
    pub case_cegis: Option<u64>,
    /// Keep the complete electrical model while adding truth rows only at ports.
    pub project_port_rows: bool,
    /// Enable electrical truth rows when their first public bit is requested.
    pub project_electrical_rows: bool,
    /// Choose a public site and its arbitrary truth bits in native raw mode.
    pub raw_port_waveforms: bool,
    /// An approximate public port must still depend on each input its final function reads.
    pub project_port_support: bool,
    /// Region side length for same-transition paths rooted at the one changing switch.
    pub port_path_region_side: usize,
    /// Learn a switch-transition boundary when the selected wires cannot explain it.
    pub lazy_port_paths: bool,
    /// Prefer row prefixes whose public functions have small implicant covers.
    pub easy_port_rows: bool,
    /// Match different target functions to different physical signal classes
    /// from the first row, optionally limiting each tentative class's errors.
    pub distinct_port_functions: bool,
    pub simulate_ports_first: bool,
    /// Public truth rows already required during every projected milestone.
    pub starting_port_rows: u64,
    pub next_port_row: Option<usize>,
    pub next_row_matching_ports: Vec<String>,
    /// A previously simulated partial world's non-air kinds, used only in
    /// the first reversible local branch. The base CNF never fixes these.
    pub starting_cells: BTreeMap<Position, CellKind>,
    pub starting_inputs: BTreeMap<String, Position>,
    /// Measured signals used only to prefer an earlier movable layout.
    pub starting_wire_functions: BTreeMap<Position, u64>,
    /// Prefer the measured signal bits of a partial layout before the first SAT solve.
    pub checkpoint_phases: bool,
    /// Additional block and waveform polarities only. These do not enter edit
    /// counts, candidate domains or other feasibility constraints.
    pub device_phases: Vec<(Position,CellKind,Option<u64>)>,
    /// Try the incomplete operand path as one removable search assumption.
    pub prefer_device_path: bool,
    /// An initial SAT neighborhood. Outside a proposed join each site may
    /// be air or the suggested kind. Releasing the guard restores every kind.
    pub checkpoint_optional_kinds: BTreeMap<Position, CellKind>,
    /// Try retaining existing outer devices before relaxing to keep-or-delete.
    pub checkpoint_keep_outer: bool,
    /// Try optional checkpoint domains as root clauses in a private SAT solver.
    /// On failure, discard that solver and search the original CNF.
    pub checkpoint_root_slice: Option<Duration>,
    /// In a temporary neighborhood, look for new endpoints close to their
    /// previously simulated operands. No constraint survives that assumption.
    pub checkpoint_route_slack: Option<usize>,
    /// Let a physical repeater read a measured powered solid in routing preferences.
    pub checkpoint_solid_taps: bool,
    /// Try independently driven ingress faces on each new passive OR output.
    pub checkpoint_junctions: bool,
    /// Also let two connected dust cells gather near parallel source faces.
    pub checkpoint_paired_junctions: bool,
    /// In a temporary cone, reserve a free, supported next cell for these outputs.
    pub continuation_ports: std::collections::BTreeSet<String>,
    /// Preserve measured wire, repeater and torch waveforms on surviving
    /// removable devices in a repair box.
    pub retain_removable_signals: bool,
    /// Initially retain only the available logical torch functions and copy counts.
    pub checkpoint_source_limits: bool,
    /// Within that reversible branch, trace passive routes from measured operands.
    pub checkpoint_route_hops: usize,
    /// Require every intermediate on a suggested route to carry all high
    /// rows of the operand. Applies only to reversible checkpoint hints.
    pub checkpoint_powered_paths: bool,
    /// Extra routing distance assigned to a measured tap without room for a
    /// first wire or repeater. Zero retains the original shortest-cover policy.
    pub checkpoint_escape_penalty: usize,
    /// Independently bound additions in the first reversible repair attempt.
    pub checkpoint_new_blocks: Option<usize>,
    /// Keep cells beyond the proposed routes at their old kinds during a repair branch.
    pub checkpoint_route_window: Option<usize>,
    /// Count changes to device geometry alone on the initial edit-radius branch.
    pub checkpoint_geometry_only: bool,
    /// Try repairs for individual public bits near the previous native layout.
    pub repair_port_bits: bool,
    /// Share an observation only while both projected truth columns agree.
    pub share_partial_outputs: bool,
    /// Find the largest transition-safe subset after freely choosing physical output sites.
    pub audit_public_pins: bool,
    pub port_error_limit: Option<usize>,
    /// Refine individual output bits when a complete next input row is difficult.
    pub incremental_port_bits: bool,
    /// Target the distinguishing input bits of each output cone in succession.
    pub focus_port_functions: bool,
    /// Learn reachability cuts during input-case stages and translate small islands.
    pub stage_reachability: bool,
    /// Give cells in an unfounded island per-case shortest-path certificates.
    pub lazy_power_ranks: bool,
    /// Side of each region used to propagate necessary input-to-signal paths.
    /// Zero skips this additional combinational reachability encoding.
    pub influence_region_side: usize,
    /// Require paths from a source of each OR-irreducible passive signal.
    pub source_region_side: usize,
    /// Share a single driver-rooted spanning forest across all nonzero signals.
    pub driver_region_side: usize,
    /// Encode the absence of torch feedback eagerly via inversion depth.
    pub eager_feedback: bool,
    /// Require the physically present torch functions to suffice for the observed signals.
    pub source_derivation: bool,
    /// Prefer a topology with a tap for an inverted primary directly on its lever support.
    pub direct_input_inverters: bool,
    /// Prove a representative on-row per signal with shared path ranks.
    pub signal_forest: bool,
    /// Original topology, with singletons, bounded partial fan-in unions and full supports.
    pub origin_subset_limit: usize,
    /// Allow several physical torches to implement the same original logical gate.
    pub duplicate_origin_torches: bool,
    pub origin_rank_layers: usize,
    /// Prove that original sources traverse each separating grid plane they need.
    pub origin_plane_cuts: bool,
    /// Share two acyclic path orders across every static input combination.
    pub gather_power: bool,
    /// Number of alternating monotone passes allowed along a passive power path.
    pub power_sweeps: usize,
    pub power_sweep_rows: u64,
    /// Limit active devices to routes leading to a selected output.
    pub output_cone_sweeps: usize,
    /// Collect power from actual non-dust drivers throughout each connected dust bus.
    pub bus_power: bool,
    /// Require locally closed dust buses to have a source, over this many partition levels.
    pub bus_power_partitions: usize,
    /// Bound dust propagation to its physical strength on selected truth rows.
    pub bus_strength_rows: usize,
    /// Prove each observed on-row can enter its region without powering any off-row.
    pub output_supply_partitions: usize,
    /// Try routing equal truth functions toward solver-selected centers.
    pub prefer_wire_centers: bool,
    /// Temporary maximum Manhattan distance from a logical parent to its gate.
    pub prefer_fanin_distance: usize,
    /// Radius of temporary source and wire regions derived from graph wire length.
    pub graph_region_radius: usize,
    /// Negotiate three-dimensional routing corridors for a regional presolve.
    pub graph_routing_guides: bool,
    /// Reversible SAT decision polarities from a graph-only coarse route.
    pub graph_phase_guidance: bool,
    /// Use provisional route-distance bands for per-source predecessor proofs.
    pub graph_distance_band: usize,
    /// Alternative whole native Feeds paths per movable pair of endpoints.
    pub graph_path_variants: usize,
    /// Require every carried original signal to have a rooted physical path prefix.
    pub graph_path_cover: bool,
    /// Select a common physical terminal for all routes entering each receiver.
    pub graph_joint_paths: bool,
    /// Budget for picking compatible whole-route phases in a packing relaxation.
    pub graph_pack_ms: usize,
    /// Inside this distance, paths feeding one sink may share its OR trunk in coarse packing.
    pub graph_pack_merge_distance: usize,
    /// Temporarily try all jointly packed routes; failed cores release them individually.
    pub graph_pack_trial: bool,
    /// Time before expanding additional narrow routes in a regional presolve.
    pub graph_core_slice: Option<Duration>,
    /// Optional size of tiles for original-source path proofs during that preference.
    pub graph_source_tiles: usize,
    /// Search short forward routes using movable source-coordinate slices.
    pub prefer_forward_slices: bool,
    /// Install a complete source-distance proof for a failed input row.
    pub ground_whole_cases: bool,
    /// Generalize a floating component’s boundary to all static input rows.
    pub all_row_islands: bool,
    /// Learn missing raw source waveforms globally after a floating model.
    pub learn_source_masks: usize,
    /// Temporary additional live blocks per logical source during warm-up.
    pub stage_block_allowance: usize,
    /// Grow the warm-up search volume with each temporary source goal.
    pub stage_volume_per_source: usize,
    /// First try changing a few blocks of the last simulated partial assignment.
    pub stage_local_branch: bool,
    /// Number of checkpoint blocks that can change in the temporary repair branch.
    pub stage_edit_radius: Option<usize>,
    /// Count changed occupied voxels while allowing new routes through all previous air.
    pub stage_free_new_blocks: bool,
    /// Keep some simulated logical sources near their last positions; rebuild all wires.
    pub source_neighborhood: usize,
    /// Warm a NOR by routing passive unions of its operands to a movable base.
    pub stage_passive_joins: bool,
    /// Grow the set of observed public ports in a single movable world.
    pub stage_output_cones: bool,
    /// Exclude passive truth functions that the current isolated sources cannot generate.
    pub stage_passive_closure: bool,
    /// Incrementally apply the violated torch truth functions in one whole circuit.
    pub refine_torch_functions: bool,
    /// Lean-proven implied clauses (C12, C17, C18); see `proven_pruning.rs`.
    pub proven_pruning: ProvenPruning,
    /// With `optimize`: seed the proven lower bound with the static block
    /// bound (`block_bound.rs`, Lean `Domain/BlockBound.lean`), so a first
    /// layout that meets it ends the search without an UNSAT proof, and add
    /// the bound as a redundant floor on the cost (see `static_block_floor`).
    pub static_block_bound: bool,
    /// With `static_block_bound`: also give the model the bound as the
    /// cardinality floor `min_blocks` (rsdsl rule "물리 하한: 비공기 블록 수").
    /// Off, the bound only seeds the incumbent's proven lower bound and
    /// rejects budgets below it; the early stop is the same, and tiny
    /// instances skip the cardinality encoding (`docs/fast_optimal_a_tier.md`).
    pub static_block_floor: bool,
    /// With `optimize`: also seed the proven lower bound with the
    /// class-network bound (`class_bound.rs`), a Φ-relative bound over the
    /// netlist's vocabulary; the larger of the two floors is used. The
    /// argument is in `docs/fast_optimal_xor.md`; it is not a Lean theorem.
    pub class_network_bound: bool,
    /// Put the class network into the placement CNF (`class_cnf.rs`,
    /// `docs/fast_optimal_class_cnf.md`): node literals tied to the cells and
    /// the network cost tied to the block objective. Implied (removes no
    /// placement) by the projection argument of `docs/fast_optimal_xor.md`.
    pub class_cnf: bool,
    /// Cap on the embedded network's rank levels (0: `cells - inputs`).
    /// A cap below the node count of some solution's network is not implied.
    pub class_cnf_levels: usize,
    /// With `class_cnf`: a cube of network node literals
    /// `(kind, class, strong mask, present)`, kind `T`, `S`, `D` or `R`; the
    /// mask is 0 except for solids. Unlisted nodes stay free. A family of
    /// cubes that covers every network within a budget
    /// (`class_bound::node_sets`) splits that budget (`fast_opt_n3_cubes`).
    pub class_cnf_cube: Option<Vec<(char, usize, u64, bool)>>,
    /// With `class_cnf`: tie the network's feed edges into solid nodes to
    /// the real feed relations (track N5, `docs/fast_optimal_edge_link.md`).
    pub class_cnf_edges: bool,
    /// Restrict input `.0`'s switch to the sites `.1` *after* the instance's
    /// symmetry was decided (a search split, track N4,
    /// `docs/fast_optimal_xor_closed.md`). Unlike `input_sites` it keeps
    /// the mirror rule on, so a partition of the candidate sites splits the
    /// same symmetry-reduced problem.
    pub split_input_sites: Option<(String, Vec<(Position, Direction)>)>,
    /// With `optimize`: answer from a certified-optimum library directory
    /// (`library.rs`) before searching. A hit is re-solved with every cell
    /// fixed (so it is decoded and simulator-verified like any layout) and
    /// reported optimal on the strength of the entry's LRAT certificate; a
    /// miss or a failed check falls back to the search. Off by default.
    pub library: Option<std::path::PathBuf>,
    /// With `library`: the Lean project (`formal/`) whose `lrat-check` and
    /// `cert-check` executables re-check every hit (the refutation against a
    /// freshly encoded CNF, and the decoded world's settled rows).
    pub library_lean: Option<std::path::PathBuf>,
    /// Optimality-preserving dominance constraints (D1–D3); see `dominance.rs`.
    pub dominance: Dominance,
    /// Reject combinational layouts whose present relations (`Feeds`, not
    /// only `Contrib`) close a cycle through a repeater or a torch support
    /// (`gate_cycles.rs`). A restriction, not an implied clause, but it only
    /// loses layouts with a structural gate cycle (Lean `timing_iff_gateAcyclic`)
    /// and is what makes default-mode G1 hold (`g1_default`); on by default.
    /// Only applies to combinational netlists.
    pub gate_cycle_check: bool,
    /// Budget for preferring the NOR graph’s inversion levels before freeing them.
    pub prefer_logical_order: Option<Duration>,
    /// Maximum rounds of electrical clause generation before loading the full CNF.
    pub physical_cut_rounds: usize,
    /// CaDiCaL heuristic overrides; do not change the encoded constraints.
    pub solver_options: BTreeMap<String, i32>,
    /// Simulator cycle limit for each settle during verification.
    pub sim_max_cycles: usize,
    /// Simulator event limit for each settle during verification.
    pub sim_max_events: usize,
    /// Sets of signal classes the torch lower-bound search may visit; past
    /// this it returns the depth reached, a weaker but valid bound.
    pub torch_bound_max_states: usize,
    /// Largest total objective weight; the cost counter takes one input per
    /// unit of weight.
    pub max_objective_weight: u64,
}

impl Default for ExactTuning {
    fn default() -> Self {
        Self {
            worker_seed_stride: 7919,
            logical_stage_budget: None,
            isolate_logical_stages: false,
            stage_input_cases: false,
            case_cegis: None,
            project_port_rows: false,
            raw_port_waveforms: false,
            project_electrical_rows: false,
            project_port_support: false,
            port_path_region_side: 0,
            lazy_port_paths: false,
            easy_port_rows: false,
            distinct_port_functions: false,
            simulate_ports_first: false,
            starting_port_rows: 0,
            next_port_row: None,
            next_row_matching_ports: Vec::new(),
            starting_cells: BTreeMap::new(),
            starting_inputs: BTreeMap::new(),
            starting_wire_functions: BTreeMap::new(),
            checkpoint_phases: false,
            device_phases: Vec::new(),
            prefer_device_path: false,
            checkpoint_optional_kinds: BTreeMap::new(),
            checkpoint_keep_outer: false,
            checkpoint_root_slice: None,
            checkpoint_route_slack: None,
            checkpoint_solid_taps: false,
            checkpoint_junctions: false,
            checkpoint_paired_junctions: false,
            continuation_ports: Default::default(),
            retain_removable_signals: false,
            checkpoint_source_limits: false,
            checkpoint_route_hops: 0,
            checkpoint_powered_paths: false,
            checkpoint_escape_penalty: 0,
            checkpoint_new_blocks: None,
            checkpoint_route_window: None,
            checkpoint_geometry_only: false,
            repair_port_bits: false,
            share_partial_outputs: false,
            audit_public_pins: false,
            port_error_limit: None,
            incremental_port_bits: false,
            focus_port_functions: false,
            stage_reachability: false,
            lazy_power_ranks: false,
            influence_region_side: 0,
            source_region_side: 0,
            driver_region_side: 0,
            eager_feedback: false,
            source_derivation: false,
            direct_input_inverters: false,
            signal_forest: false,
            origin_subset_limit: 0,
            duplicate_origin_torches: false,
            origin_rank_layers: 0,
            origin_plane_cuts: false,
            gather_power: false,
            power_sweeps: 0,
            power_sweep_rows: u64::MAX,
            output_cone_sweeps: 0,
            bus_power: false,
            bus_power_partitions: 0,
            bus_strength_rows: 0,
            output_supply_partitions: 0,
            prefer_wire_centers: false,
            prefer_fanin_distance: 0,
            graph_region_radius: 0,
            graph_routing_guides: false,
            graph_phase_guidance: false,
            graph_distance_band: 0,
            graph_path_variants: 0,
            graph_path_cover: false,
            graph_joint_paths: false,
            graph_pack_ms: 0,
            graph_pack_merge_distance: 0,
            graph_pack_trial: false,
            graph_core_slice: None,
            graph_source_tiles: 0,
            prefer_forward_slices: false,
            ground_whole_cases: false,
            all_row_islands: false,
            learn_source_masks: 0,
            stage_block_allowance: 0,
            stage_volume_per_source: 0,
            stage_local_branch: false,
            stage_edit_radius: None,
            stage_free_new_blocks: false,
            source_neighborhood: 0,
            stage_passive_joins: false,
            stage_output_cones: false,
            stage_passive_closure: false,
            refine_torch_functions: false,
            proven_pruning: ProvenPruning::default(),
            static_block_bound: false,
            static_block_floor: true,
            class_network_bound: false,
            class_cnf: false,
            class_cnf_levels: 0,
            class_cnf_cube: None,
            class_cnf_edges: false,
            split_input_sites: None,
            library: None,
            library_lean: None,
            dominance: Dominance::default(),
            gate_cycle_check: true,
            prefer_logical_order: None,
            physical_cut_rounds: 0,
            solver_options: BTreeMap::new(),
            sim_max_cycles: 256,
            sim_max_events: 50_000,
            torch_bound_max_states: 200_000,
            max_objective_weight: 100_000,
        }
    }
}

impl ExactPlacerConfig {
    /// The fast-optimal preset (`docs/fast_optimal_a_tier.md`): merged-dust
    /// mode (`lazy_dust_merge`), the static block bound seeding the proven
    /// lower bound without the cardinality floor, and the Lean-proven implied
    /// clauses (`ProvenPruning::all`, which gates C17 off in merged mode).
    /// `gate_cycle_check` stays on; merged-mode G1 needs it together with the
    /// lazy loop clauses (`docs/lean_merged_dust_mode.md`, `g1_merged`).
    /// A cost equal to the static bound is optimal over every staged S0
    /// layout in any box (Lean `block_bound_support`); otherwise optimality
    /// rests on the solver's UNSAT and is relative to the box, pins and merged Φ.
    pub fn apply_fast_optimal(&mut self) {
        self.model_params
            .insert("lazy_dust_merge".into(), rsdsl::IValue::Bool(true));
        self.tuning.static_block_bound = true;
        self.tuning.static_block_floor = false;
        self.tuning.proven_pruning = ProvenPruning::all();
        self.tuning.gate_cycle_check = true;
    }

    pub fn new(dim: DimSize) -> Self {
        Self {
            dim,
            input_sites: BTreeMap::new(),
            required_torch_functions: Default::default(),
            output_sites: BTreeMap::new(),
            output_care: BTreeMap::new(),
            project_cared_electrical_rows: false,
            driving_outputs: Default::default(),
            observations: None,
            absent_inputs: Default::default(),
            fixed_cells: BTreeMap::new(),
            removable_cells: BTreeMap::new(),
            given_signals: BTreeMap::new(),
            signal_functions: None,
            extra_signal_functions: Default::default(),
            blocked: Vec::new(),
            rank_levels: 24,
            stage_levels: 24,
            max_blocks: None,
            workers: 1,
            seed: 1,
            time_limit: None,
            max_refinements: 64,
            allow_unpowered_wires: false,
            relax_soundness: false,
            soft_fixed_cells: Default::default(),
            no_fold: false,
            optimize: false,
            solution_progress: None,
            core_guided: false,
            model_file: None,
            model_params: BTreeMap::new(),
            carry: None,
            // Torch positions decided fastest over three seeds of five
            // instances (`exact_local_placer.md`, box-mirror symmetry).
            box_symmetry: Some(BoxSymmetry {
                torches: true,
                ..Default::default()
            }),
            timing: false,
            output_delays: BTreeMap::new(),
            solid_observations: Default::default(),
            tuning: ExactTuning::default(),
        }
    }

    pub fn with_input_site(
        mut self,
        name: impl Into<String>,
        position: Position,
        attach: Direction,
    ) -> Self {
        self.input_sites
            .entry(name.into())
            .or_default()
            .push((position, attach));
        self
    }

    pub fn with_output_sites(
        mut self,
        name: impl Into<String>,
        positions: impl IntoIterator<Item = Position>,
    ) -> Self {
        self.output_sites
            .entry(name.into())
            .or_default()
            .extend(positions);
        self
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExactPlacerStats {
    /// The certified-optimum library key that answered (`tuning.library`).
    pub library_hit: Option<String>,
    pub variables: i32,
    pub clauses: usize,
    /// Rows for which the grounded raw model includes electrical propagation.
    pub electrical_case_mask: u64,
    /// With `tuning.case_cegis`: the working case set when the search ended,
    /// and how many relaxed models a full-case check refuted.
    pub cegis_cases: u64,
    pub cegis_refutations: usize,
    pub encode_time: Duration,
    pub solve_time: Duration,
    /// SAT models of the full CNF, before loop and simulator checks.
    pub full_sat_candidates: usize,
    /// Wall time from the start of the worker portfolio, including warm-up.
    pub first_full_sat: Option<Duration>,
    /// Simulator rejections across all workers.
    pub refinements: usize,
    /// Lazy loop formulas and feedback cuts added across all workers.
    pub loop_formulas: usize,
    pub feedback_cuts: usize,
    pub input_path_cuts: usize,
    /// Structural gate-cycle clauses (`ExactTuning::gate_cycle_check`).
    pub gate_cycle_cuts: usize,
    pub verified_source_prefix: Vec<String>,
    /// One independently simulated set of jointly correct public truth rows.
    pub simulated_case_mask: u64,
    pub verified_next_port_bits: usize,
    pub audited_layouts: usize,
    pub audited_case_mask: u64,
    pub audited_case_rcell: Option<String>,
    pub distinguishing_rows: Vec<usize>,
    /// Physical witness for those rows, with explicit input and output ports.
    pub simulated_case_rcell: Option<String>,
    pub verified_segment_functions: Vec<String>,
    pub segment_witness: Option<String>,
    pub verified_prefix_outputs: Vec<String>,
    pub winning_seed: Option<u32>,
    pub relations: usize,
    /// Cumulative `(section, variables, clauses)` after each encoding step.
    pub sections: Vec<(String, i32, usize)>,
    /// With `optimize`: cost of the returned layout, whether no cheaper one
    /// exists, and how many times a cheaper layout was found.
    pub cost: Option<i64>,
    pub optimal: bool,
    pub improvements: usize,
    /// The best proven lower bound on the cost (core-guided search).
    pub lower_bound: Option<i64>,
    /// With `optimize`: each accepted cheaper layout as (cost, wall time since
    /// the worker portfolio started), in order.
    pub improvement_trace: Vec<(i64, Duration)>,
}

#[derive(Debug, Clone)]
pub struct ExactPlacement {
    pub placed: PlacedWorld,
    pub cells: Vec<(Position, CellKind)>,
    /// Signal function (bit per input case) of every non-air cell, as the
    /// solver assigned it; see `ExactPlacerConfig::given_signals`.
    pub signals: Vec<(Position, u64)>,
    pub block_count: usize,
    /// Redstone ticks from the inputs to each output (`timing.rs`), when
    /// the layout has no feedback.
    pub delays: BTreeMap<String, usize>,
    pub rcell: PhysicalCellDocument,
}

/// How the mirror rule compares a layout with its mirror images
/// (`ExactPlacerConfig::box_symmetry`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoxSymmetry {
    /// Compare where the torches are rather than which cells are filled.
    pub torches: bool,
    /// Compare along the box's length first (y, then height, then x)
    /// rather than height first.
    pub length_first: bool,
    /// Only the x mirror, not y and xy.
    pub x_only: bool,
}

#[derive(Debug, Clone)]
pub enum ExactOutcome {
    Placed(Box<ExactPlacement>),
    /// The solver proved that no layout satisfies the encoded constraints.
    Infeasible,
    /// Time limit reached, or every worker exhausted its refinement budget.
    Unknown {
        last_rejection: Option<String>,
    },
}

pub struct ExactLocalPlacer {
    netlist: NorNetlist,
    name: String,
}

enum WorkerResult {
    Placed(Box<ExactPlacement>, u32),
    Infeasible,
    Unknown(Option<String>),
    /// With `optimize`: the shared best layout is proven optimal.
    Optimal,
}

fn worker_seed(config: &ExactPlacerConfig, worker: usize) -> u32 {
    config
        .seed
        .wrapping_add(worker as u32 * config.tuning.worker_seed_stride)
}

/// State the portfolio workers share.
struct WorkerShared<'a> {
    stop: &'a AtomicBool,
    deadline: Option<Instant>,
    refinements: &'a Mutex<usize>,
    lazy: &'a Mutex<acyclic::LazyStats>,
    solve_started: Instant,
    candidates: &'a Mutex<(usize, Option<Duration>)>,
    verified_prefix: Mutex<(Vec<String>, Vec<String>)>,
    simulated_cases: Mutex<(u64, Option<String>, usize)>,
    audited: Mutex<port_audit::Best>,
    complete_segments: Mutex<(Vec<String>, Option<String>)>,
    incumbent: Option<&'a Incumbent>,
    /// `tuning.case_cegis`: enabled cases (shared by workers) and refutations.
    cegis: Mutex<(u64, usize)>,
}

impl WorkerShared<'_> {
    fn record_full_candidate(&self) -> bool {
        let mut counts = self.candidates.lock().unwrap();
        counts.0 += 1;
        counts.1.get_or_insert_with(|| self.solve_started.elapsed());
        counts.0 == 1
    }
}

/// The best verified layout found by any worker (with `optimize`).
struct Incumbent {
    progress: Option<std::path::PathBuf>,
    best: Mutex<Option<(i64, Box<ExactPlacement>, u32)>>,
    cost: std::sync::atomic::AtomicI64,
    proven: AtomicBool,
    improvements: std::sync::atomic::AtomicUsize,
    /// Proven lower bound on the cost (`i64::MIN` until one is known).
    lower: std::sync::atomic::AtomicI64,
    started: Instant,
    trace: Mutex<Vec<(i64, Duration)>>,
}

impl Incumbent {
    fn new(progress: Option<std::path::PathBuf>) -> Self {
        Self {
            started: Instant::now(),
            trace: Mutex::new(Vec::new()),
            progress,
            best: Mutex::new(None),
            cost: std::sync::atomic::AtomicI64::new(i64::MAX),
            proven: AtomicBool::new(false),
            improvements: std::sync::atomic::AtomicUsize::new(0),
            lower: std::sync::atomic::AtomicI64::new(i64::MIN),
        }
    }

    /// Whether the best layout meets the lower bound (and is thus optimal).
    fn closed(&self) -> bool {
        let best = self.cost.load(Ordering::Relaxed);
        let closed = best != i64::MAX && self.lower.load(Ordering::Relaxed) >= best;
        if closed {
            self.proven.store(true, Ordering::Relaxed);
        }
        closed
    }

    fn offer(&self, cost: i64, placement: ExactPlacement, seed: u32) {
        let mut best = self.best.lock().unwrap();
        if best
            .as_ref()
            .is_some_and(|(current, _, _)| *current <= cost)
        {
            return;
        }
        tracing::info!(cost, seed, "exact placer found a cheaper layout");
        if self.progress.is_some() {
            progress::record_frame(
                self.progress.as_deref(),
                "whole-exact",
                &format!("cost-{cost}"),
                &placement,
            );
        }
        *best = Some((cost, Box::new(placement), seed));
        self.trace.lock().unwrap().push((cost, self.started.elapsed()));
        self.cost.store(cost, Ordering::Relaxed);
        self.improvements.fetch_add(1, Ordering::Relaxed);
    }
}

impl ExactLocalPlacer {
    pub fn new(graph: &LogicGraph) -> eyre::Result<Self> {
        Ok(Self {
            netlist: NorNetlist::from_logic_graph(graph)?,
            name: "exact-local-cell".to_owned(),
        })
    }

    /// Torch functions without which even ideal, unlimited OR wiring cannot
    /// produce the requested outputs using this combinational vocabulary.
    pub fn necessary_torch_functions(
        &self,
        config: &ExactPlacerConfig,
    ) -> eyre::Result<std::collections::BTreeSet<u64>> {
        dsl::necessary_torches(&self.netlist, config)
    }

    /// A placer for a netlist built elsewhere (an e-graph extraction, say).
    pub fn from_netlist(netlist: NorNetlist) -> Self {
        Self {
            netlist,
            name: "exact-local-cell".to_owned(),
        }
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub fn netlist(&self) -> &NorNetlist {
        &self.netlist
    }

    /// Which of `config.soft_fixed_cells` an infeasible instance needs, read
    /// from its refutation. The soft cells' units are left unfolded; the
    /// instance is solved once with the proof traced
    /// (`SatSolver::trace_frat`, acyclicity added lazily as in
    /// `run_worker`); the soft cells whose unit clauses the proof uses are
    /// the core. With the other soft cells free, the instance is still
    /// infeasible, so an empty core means it is infeasible whatever the soft
    /// cells are. `None` when an acyclic layout exists (simulator rejections
    /// aside) or the solve is undecided within `limit`.
    pub(super) fn proof_core(
        &self,
        config: &ExactPlacerConfig,
        limit: Duration,
    ) -> eyre::Result<Option<std::collections::BTreeSet<Position>>> {
        static PROOFS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        eyre::ensure!(
            !config.soft_fixed_cells.is_empty(),
            "a proof core needs soft fixed cells"
        );
        let encoding = Encoding::build(&self.netlist, config)?;
        // The variables a soft cell's units can name: its kinds and classes.
        let mut owner = std::collections::HashMap::new();
        for &position in &config.soft_fixed_cells {
            let cell = encoding.geometry.index(position);
            let kinds = [
                encoding.air[cell],
                encoding.solid[cell],
                encoding.dust[cell],
            ]
            .into_iter()
            .chain(encoding.torch[cell])
            .chain(encoding.repeater[cell])
            .chain(
                encoding
                    .switches
                    .iter()
                    .filter(|site| site.cell == cell)
                    .map(|site| site.lit),
            )
            .chain(encoding.class_lits[cell].iter().copied());
            for lit in kinds {
                owner.insert(lit.abs(), position);
            }
        }
        let path = std::env::temp_dir().join(format!(
            "exact-core-{}-{}.frat",
            std::process::id(),
            PROOFS.fetch_add(1, Ordering::Relaxed)
        ));
        let mut solver = SatSolver::new(config.seed);
        solver.trace_frat(&path)?;
        solver.add_cnf(&encoding.cnf);
        let stop = AtomicBool::new(false);
        let signal = StopSignal {
            stop: &stop,
            deadline: Some(Instant::now() + limit),
            restart: None,
        };
        let index = acyclic::LazyIndex::new(&encoding);
        let mut aux = acyclic::AuxVars::new(&encoding);
        let mut lazy = acyclic::LazyStats::default();
        let refuted = loop {
            match solver.solve(&[], &signal) {
                SolveResult::Unsat => break true,
                SolveResult::Sat
                    if acyclic::refine(&encoding, &index, &mut solver, &mut aux, &mut lazy) > 0 => {
                }
                _ => break false,
            }
        };
        solver.close_proof();
        drop(solver);
        let used = if refuted {
            Some(frat::refutation_originals(&path))
        } else {
            None
        };
        let _ = std::fs::remove_file(&path);
        let Some(used) = used.transpose()? else {
            return Ok(None);
        };
        let mut core = std::collections::BTreeSet::new();
        for clause in &used {
            if let [lit] = clause.as_slice() {
                if let Some(&position) = owner.get(&lit.abs()) {
                    core.insert(position);
                }
            }
        }
        if config.timing {
            // The timing rule orders a given torch after its support: a
            // clause that only exists because the cell is given.
            for clause in &used {
                for lit in clause {
                    if let Some(&position) = owner.get(&lit.abs()) {
                        if config.given_signals.contains_key(&position) {
                            core.insert(position);
                        }
                    }
                }
            }
        }
        Ok(Some(core))
    }

    pub fn place(
        &self,
        config: &ExactPlacerConfig,
    ) -> eyre::Result<(ExactOutcome, ExactPlacerStats)> {
        self.place_with_worker_dispatch(config, true)
    }

    fn place_with_worker_dispatch(
        &self,
        config: &ExactPlacerConfig,
        inline_single_worker: bool,
    ) -> eyre::Result<(ExactOutcome, ExactPlacerStats)> {
        eyre::ensure!(
            config.tuning.checkpoint_optional_kinds.keys().all(|p| config.dim.bound_on(*p)),
            "optional checkpoint site outside the search box"
        );
        eyre::ensure!(
            config.tuning.case_cegis.is_none() || !config.core_guided,
            "case-subset CEGIS checks cases only in the direct search"
        );
        // Static block bound (`block_bound.rs`, Lean `Domain/BlockBound.lean`):
        // a cheaper layout cannot exist, so a budget below it is infeasible, the
        // model gets it as a floor on the block count, and with `optimize` a
        // layout that meets it is optimal without an UNSAT proof.
        library::census(self, config);
        if config.optimize && config.tuning.library.is_some() {
            if let Some(hit) = library::lookup(self, config)? {
                return Ok(hit);
            }
        }
        let floor = match (
            block_bound::static_floor(&self.netlist, config),
            class_bound::class_floor(&self.netlist, config),
        ) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        if let (Some(floor), Some(max_blocks)) = (floor, config.max_blocks) {
            if max_blocks < floor {
                tracing::info!(floor, max_blocks, "block budget below the static block bound");
                return Ok((ExactOutcome::Infeasible, ExactPlacerStats::default()));
            }
        }
        let floored;
        let config = match floor {
            Some(floor)
                if config.tuning.static_block_floor
                    && !config.model_params.contains_key("min_blocks") =>
            {
                let mut copy = config.clone();
                copy.model_params
                    .insert("min_blocks".to_owned(), rsdsl::IValue::from(floor));
                floored = copy;
                &floored
            }
            _ => config,
        };
        let encode_started = Instant::now();
        let encoding = Encoding::build(&self.netlist, config)?;
        let mut stats = ExactPlacerStats {
            variables: encoding.cnf.num_vars(),
            clauses: encoding.cnf.clause_count(),
            electrical_case_mask: encoding.electrical_rows & (u64::MAX >> (64 - encoding.cases)),
            encode_time: encode_started.elapsed(),
            relations: encoding.relations.len(),
            sections: encoding.sections.clone(),
            distinguishing_rows: encoding.distinguishing_rows.clone(),
            ..Default::default()
        };
        let solve_started = Instant::now();
        let deadline = config.time_limit.map(|limit| solve_started + limit);
        let stop = AtomicBool::new(false);
        let refinements = Mutex::new(0usize);
        let lazy = Mutex::new(acyclic::LazyStats::default());
        let incumbent = encoding
            .objective
            .as_ref()
            .map(|_| Incumbent::new(config.solution_progress.clone()));
        if let (Some(incumbent), Some(floor)) = (&incumbent, floor) {
            let weight = block_bound::block_weight(config);
            if weight > 0 {
                incumbent
                    .lower
                    .store(weight * floor as i64, Ordering::Relaxed);
                stats.lower_bound = Some(weight * floor as i64);
            }
        }
        let candidates = Mutex::new((0, None));
        let shared = WorkerShared {
            candidates: &candidates,
            verified_prefix: Mutex::new(Default::default()),
            simulated_cases: Mutex::new((0, None, 0)),
            audited: Mutex::new(Default::default()),
            complete_segments: Mutex::new(Default::default()),
            solve_started,
            stop: &stop,
            deadline,
            refinements: &refinements,
            lazy: &lazy,
            incumbent: incumbent.as_ref(),
            cegis: Mutex::new((config.tuning.case_cegis.unwrap_or(0), 0)),
        };
        let workers = config.workers.max(1);
        let results = if workers == 1 && inline_single_worker {
            // A single worker has no portfolio to race; avoid spawning and
            // joining a thread for each small construction/compaction attempt.
            let result = self.run_worker(&encoding, config, 0, &shared);
            if !matches!(result, WorkerResult::Unknown(_)) {
                shared.stop.store(true, Ordering::Relaxed);
            }
            vec![result]
        } else {
            std::thread::scope(|scope| {
                let handles = (0..workers)
                    .map(|worker| {
                        let encoding = &encoding;
                        let shared = &shared;
                        scope.spawn(move || {
                            let result = self.run_worker(encoding, config, worker, shared);
                            if !matches!(result, WorkerResult::Unknown(_)) {
                                shared.stop.store(true, Ordering::Relaxed);
                            }
                            result
                        })
                    })
                    .collect::<Vec<_>>();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("exact placer worker panicked"))
                    .collect::<Vec<_>>()
            })
        };
        stats.solve_time = solve_started.elapsed();
        (stats.full_sat_candidates, stats.first_full_sat) = *candidates.lock().unwrap();
        stats.refinements = *refinements.lock().unwrap();
        let lazy = *lazy.lock().unwrap();
        stats.loop_formulas = lazy.loop_formulas;
        stats.feedback_cuts = lazy.feedback_cuts;
        stats.input_path_cuts = lazy.input_path_cuts;
        stats.gate_cycle_cuts = lazy.gate_cycle_cuts;
        (stats.verified_segment_functions, stats.segment_witness) =
            shared.complete_segments.into_inner().unwrap();
        (stats.simulated_case_mask, stats.simulated_case_rcell, stats.verified_next_port_bits) =
            shared.simulated_cases.into_inner().unwrap();
        (stats.cegis_cases, stats.cegis_refutations) = shared.cegis.into_inner().unwrap();
        let audit = shared.audited.into_inner().unwrap();
        stats.audited_layouts = audit.checked;
        stats.audited_case_mask = audit.rows;
        stats.audited_case_rcell = audit.rcell;
        (stats.verified_source_prefix, stats.verified_prefix_outputs) =
            shared.verified_prefix.into_inner().unwrap();

        if let Some(incumbent) = incumbent {
            stats.optimal = incumbent.proven.load(Ordering::Relaxed);
            stats.improvements = incumbent.improvements.load(Ordering::Relaxed);
            stats.improvement_trace = std::mem::take(&mut *incumbent.trace.lock().unwrap());
            let lower = incumbent.lower.load(Ordering::Relaxed);
            stats.lower_bound = (lower != i64::MIN).then_some(lower);
            if let Some((cost, placement, seed)) = incumbent.best.into_inner().unwrap() {
                stats.cost = Some(cost);
                stats.winning_seed = Some(seed);
                return Ok((ExactOutcome::Placed(placement), stats));
            }
        }
        let mut last_rejection = None;
        let mut infeasible = false;
        for result in results {
            match result {
                WorkerResult::Placed(placement, seed) => {
                    stats.winning_seed = Some(seed);
                    return Ok((ExactOutcome::Placed(placement), stats));
                }
                WorkerResult::Infeasible => infeasible = true,
                WorkerResult::Unknown(rejection) => {
                    last_rejection = last_rejection.or(rejection);
                }
                WorkerResult::Optimal => {}
            }
        }
        let outcome = if infeasible {
            ExactOutcome::Infeasible
        } else {
            ExactOutcome::Unknown { last_rejection }
        };
        Ok((outcome, stats))
    }

    fn run_worker(
        &self,
        encoding: &Encoding,
        config: &ExactPlacerConfig,
        worker: usize,
        shared: &WorkerShared,
    ) -> WorkerResult {
        if config.core_guided && worker + 1 == config.workers.max(1) && shared.incumbent.is_some() {
            return self.run_core_guided(encoding, config, worker, shared);
        }
        if shared.incumbent.is_none() && !config.tuning.checkpoint_optional_kinds.is_empty() {
            if let Some(slice) = config.tuning.checkpoint_root_slice {
                let until = Instant::now() + slice;
                let deadline = shared.deadline.map_or(until, |end| end.min(until));
                let result = self.search_branch(encoding, config, worker, shared, Some(deadline));
                if matches!(result, WorkerResult::Placed(_, _)) {
                    return result;
                }
                tracing::info!(worker, "released private checkpoint domain clauses");
            }
        }
        self.search_branch(encoding, config, worker, shared, None)
    }

    fn search_branch(
        &self,
        encoding: &Encoding,
        config: &ExactPlacerConfig,
        worker: usize,
        shared: &WorkerShared,
        root_until: Option<Instant>,
    ) -> WorkerResult {
        let deadline = root_until.or(shared.deadline);
        let seed = worker_seed(config, worker);
        let mut profile = SearchProfile::new(worker, seed);
        let mut solver = SatSolver::new(seed);
        // Diversify the portfolio: sparse-first (phase 0) and stable-mode variants.
        solver.set_option("phase", i32::from(worker % 2 == 1));
        if worker % 2 == 0 && !encoding.graph_phase_hints.is_empty() {
            solver.prefer_true(&encoding.graph_phase_hints);
        }
        if config.tuning.checkpoint_phases
            && config.tuning.solver_options.get("phase").copied().unwrap_or((worker % 2) as i32) == 0
            && !config.tuning.starting_cells.is_empty()
        {
            let hints = working_set::checkpoint_phases(encoding, &self.netlist, &config.tuning);
            solver.prefer_true(&hints);
            tracing::info!(worker, preferred=hints.len(), "preferred measured checkpoint signal bits and movable blocks");
        }
        solver.set_option("stabilizeonly", i32::from(worker % 4 >= 2));
        for (name, &value) in &config.tuning.solver_options {
            solver.set_option(name, value);
        }
        let index = acyclic::LazyIndex::new(encoding);
        // Combinational layouts only: a state net's cut is an intended cycle.
        let gate_cycle_check = config.tuning.gate_cycle_check && self.netlist.state.is_empty();
        let mut aux = acyclic::AuxVars::new(encoding);
        aux.explain_output_inputs = self.netlist.state.is_empty()
            && config.given_signals.is_empty()
            && config.carry.is_none()
            && !config.relax_soundness
            && config.absent_inputs.is_empty();
        if config.tuning.lazy_port_paths && aux.explain_output_inputs {
            aux.transition_paths = Some(port_paths::LazyPaths::new(encoding, &self.netlist));
        }
        aux.translate_small_regions = config.tuning.stage_reachability;
        if aux.explain_output_inputs && (!config.tuning.stage_input_cases || config.tuning.project_port_rows) {
            aux.learn_source_masks = config.tuning.learn_source_masks;
        }
        if config.tuning.all_row_islands && aux.explain_output_inputs
            && (!config.tuning.stage_input_cases || config.tuning.project_port_rows)
        {
            aux.all_row_islands = Some(Default::default());
        }
        aux.lazy_power_ranks = config.tuning.lazy_power_ranks;
        aux.ground_whole_cases = config.tuning.ground_whole_cases && aux.explain_output_inputs;
        // Without eager stages, feedback counterexamples introduce inversion
        // depths only on arcs that participated in an actual candidate cycle.
        aux.learn_feedback_order =
            config.stage_levels == 0 && encoding.cuts.is_empty() && !config.tuning.eager_feedback;
        let candidate_suffix = if root_until.is_some() {
            working_set::add_checkpoint_root_clauses(&mut solver, encoding, &self.netlist, config);
            solver.add_stream(encoding.cnf.literals());
            tracing::info!(worker, domains=config.tuning.checkpoint_optional_kinds.len(),
                "searched the original CNF under private root clauses");
            None
        } else {
            working_set::prepare(&mut solver, encoding, &self.netlist, config, worker, shared, &index, &mut aux)
        };
        let mut pending_candidate = candidate_suffix.is_some();
        let mut remaining_suffix = candidate_suffix;
        let mut corridor_search = graph_regions::NarrowSearch::new(encoding, config.tuning.graph_core_slice);
        let mut preference = encoding
            .prefer_logical_order
            .zip(config.tuning.prefer_logical_order)
            .map(|(lit, budget)| (lit, Instant::now() + budget));
        let mut signal = StopSignal {
            stop: shared.stop,
            deadline: deadline,
            restart: None,
        };
        let mut last_rejection = None;
        let mut rejections = 0;
        // Cases whose gate this worker has fixed true (the initial mask is a
        // unit clause of the CNF already).
        let mut cegis_local = config.tuning.case_cegis.unwrap_or(0);
        while rejections <= config.max_refinements {
            if config.tuning.case_cegis.is_some() {
                let shared_cases = shared.cegis.lock().unwrap().0;
                for row in 0..encoding.case_gates.len() {
                    if (shared_cases & !cegis_local) >> row & 1 == 1 {
                        solver.add_clause(&[encoding.case_gates[row]]);
                    }
                }
                cegis_local |= shared_cases;
            }
            // With an objective, ask for a layout cheaper than the best so far.
            let mut assumptions = Vec::new();
            if let (Some(bound), Some(incumbent)) = (&encoding.objective, shared.incumbent) {
                if incumbent.closed() {
                    return WorkerResult::Optimal;
                }
                // Restart this solve as soon as another worker improves the bound.
                signal.restart = Some((
                    &incumbent.improvements,
                    incumbent.improvements.load(Ordering::Relaxed),
                ));
                let best = incumbent.cost.load(Ordering::Relaxed);
                if best != i64::MAX {
                    match bound.below(best) {
                        Some(lits) => assumptions = lits,
                        None => {
                            // Nothing can be cheaper than the best layout.
                            incumbent.proven.store(true, Ordering::Relaxed);
                            return WorkerResult::Optimal;
                        }
                    }
                }
            }
            signal.deadline = deadline;
            if let Some((lit, until)) = preference {
                if Instant::now() < until {
                    assumptions.push(lit);
                    signal.deadline = Some(deadline.map_or(until, |end| end.min(until)));
                } else {
                    preference = None;
                    tracing::info!(worker, "released logical-level preference");
                }
            }
            let local_until = if pending_candidate || root_until.is_some() { None } else {
                corridor_search.assume(&mut assumptions, &mut signal)
            };
            let phase_started = profile.enabled.then(Instant::now);
            let result = if pending_candidate {
                pending_candidate = false;
                SolveResult::Sat
            } else {
                if let Some(offset) = remaining_suffix.take() {
                    solver.add_stream(&encoding.cnf.literals()[offset..]);
                }
                solver.solve(&assumptions, &signal)
            };
            if let Some(started) = phase_started {
                profile.sat += started.elapsed();
            }
            profile.calls += 1;
            if profile.enabled && result == SolveResult::Sat && profile.calls == 1 {
                eprintln!(
                    "SEARCH_FIRST_SAT worker={worker} seed={seed} elapsed={:?} final_solve_time={:?}",
                    shared.solve_started.elapsed(),profile.sat
                );
            }
            if corridor_search.retry(result, &solver, deadline, local_until, &shared.stop, worker) {
                continue;
            }
            match result {
                SolveResult::Unsat if preference.is_some() => {
                    preference = None;
                    tracing::info!(
                        worker,
                        "logical-level preference exhausted; all orders free"
                    );
                    continue;
                }
                SolveResult::Interrupted
                    if preference.is_some_and(|(_, until)| Instant::now() >= until)
                        && !shared.stop.load(Ordering::Relaxed)
                        && deadline.is_none_or(|end| Instant::now() < end) =>
                {
                    preference = None;
                    tracing::info!(worker, "released logical-level preference");
                    continue;
                }
                SolveResult::Unsat => {
                    if let Some(incumbent) = shared.incumbent {
                        if incumbent.cost.load(Ordering::Relaxed) != i64::MAX {
                            // Blocking clauses only remove simulator-rejected
                            // layouts, so this proves no valid layout is cheaper.
                            incumbent.proven.store(true, Ordering::Relaxed);
                            return WorkerResult::Optimal;
                        }
                    }
                    // Blocking clauses only remove simulator-rejected layouts,
                    // so Unsat after a rejection is not an infeasibility proof.
                    return if last_rejection.is_none() {
                        WorkerResult::Infeasible
                    } else {
                        WorkerResult::Unknown(last_rejection)
                    };
                }
                SolveResult::Interrupted => {
                    if signal.restart.is_some() && !signal.finished() {
                        continue;
                    }
                    return WorkerResult::Unknown(last_rejection);
                }
                SolveResult::Sat => {
                    let first = shared.record_full_candidate();
                    port_audit::audit(encoding, &self.netlist, config, &solver, shared, worker);
                    if first && profile.enabled {
                        let (kinds, _) = verify::decode_kinds(encoding, &solver);
                        let torches = kinds
                            .iter()
                            .filter(|k| matches!(k, CellKind::Torch(_)))
                            .count();
                        let repeaters = kinds
                            .iter()
                            .filter(|k| matches!(k, CellKind::Repeater(_)))
                            .count();
                        let dust = kinds.iter().filter(|k| **k == CellKind::Dust).count();
                        tracing::info!(
                            worker,
                            torches,
                            repeaters,
                            dust,
                            "first full CNF model before physical verification"
                        );
                    }
                }
            }
            if config.tuning.case_cegis.is_some() {
                match cegis_check(encoding, &mut solver, cegis_local, &signal) {
                    CegisCheck::Full => {}
                    CegisCheck::Refuted(rows) => {
                        let mut cegis = shared.cegis.lock().unwrap();
                        cegis.0 |= rows;
                        cegis.1 += 1;
                        tracing::debug!(worker, rows, cases = cegis.0, "case CEGIS refuted a relaxed model");
                        continue;
                    }
                    CegisCheck::Interrupted => {
                        if signal.restart.is_some() && !signal.finished() {
                            continue;
                        }
                        return WorkerResult::Unknown(last_rejection);
                    }
                }
            }
            let mut worker_lazy = acyclic::LazyStats::default();
            let added = acyclic::refine(encoding, &index, &mut solver, &mut aux, &mut worker_lazy);
            if added > 0 {
                if profile.enabled && profile.calls <= 3 {
                    tracing::info!(
                        worker,
                        calls = profile.calls,
                        loops = worker_lazy.loop_formulas,
                        feedback = worker_lazy.feedback_cuts,
                        missing_input_paths = worker_lazy.input_path_cuts,
                        "full CNF candidate rejected by physical reachability"
                    );
                }
                let mut total = shared.lazy.lock().unwrap();
                total.loop_formulas += worker_lazy.loop_formulas;
                total.feedback_cuts += worker_lazy.feedback_cuts;
                total.input_path_cuts += worker_lazy.input_path_cuts;
                continue;
            }
            if gate_cycle_check {
                let cuts = gate_cycles::refine(encoding, &mut solver);
                if cuts > 0 {
                    shared.lazy.lock().unwrap().gate_cycle_cuts += cuts;
                    continue;
                }
            }
            let phase_started = profile.enabled.then(Instant::now);
            let mut decoded = verify::decode(encoding, &solver, &self.netlist);
            let world = verify::build_world(config.dim, &decoded.kinds);
            if let Some(started) = phase_started {
                profile.decode += started.elapsed();
            }
            let phase_started = profile.enabled.then(Instant::now);
            let verified = verify::verify_candidate(encoding, &self.netlist, &mut decoded, &world, &config.tuning);
            if let Some(started) = phase_started {
                profile.verify += started.elapsed();
            }
            match verified {
                Ok(()) => {
                    let cost = encoding
                        .objective
                        .as_ref()
                        .map(|bound| bound.objective.cost(|lit| solver.value(lit)));
                    let placement = self.placement(config, &decoded, world);
                    match (cost, shared.incumbent) {
                        (Some(cost), Some(incumbent)) => incumbent.offer(cost, placement, seed),
                        _ => return WorkerResult::Placed(Box::new(placement), seed),
                    }
                }
                Err(failure) => {
                    if profile.enabled {
                        *profile.failures.entry(failure.message.clone()).or_default() += 1;
                    }
                    tracing::debug!(?failure, "exact placer layout rejected by simulator");
                    if let Ok(directory) = std::env::var("EXACT_DUMP_REJECTIONS") {
                        let diagnosis = verify::diagnose(
                            encoding,
                            &solver,
                            &self.netlist,
                            &decoded,
                            &world,
                            &config.tuning,
                        );
                        verify::dump_rejection(
                            &directory,
                            &self.netlist,
                            config.dim,
                            &decoded,
                            &failure,
                            &diagnosis,
                        );
                    }
                    last_rejection = Some(format!("{} at {:?}", failure.message, failure.position));
                    *shared.refinements.lock().unwrap() += 1;
                    rejections += 1;
                    let blocking = decoded
                        .kind_lits
                        .iter()
                        .map(|&lit| -lit)
                        .collect::<Vec<_>>();
                    solver.add_clause(&blocking);
                }
            }
        }
        WorkerResult::Unknown(last_rejection)
    }

    /// Core-guided lower bounding (OLL; Andres et al. 2012, as in RC2).
    /// Every cost literal is assumed false; an unsatisfiable core says at
    /// least one of its literals must hold, so the bound rises by the core's
    /// smallest weight and the core is relaxed through a totalizer (assuming
    /// "fewer than two of them", then three, ...). The first verified model
    /// that satisfies every assumption is optimal.
    fn run_core_guided(
        &self,
        encoding: &Encoding,
        config: &ExactPlacerConfig,
        worker: usize,
        shared: &WorkerShared,
    ) -> WorkerResult {
        struct Soft {
            assumption: Lit,
            weight: u64,
            /// The totalizer and output index this soft bounds, if any.
            sum: Option<(usize, usize)>,
        }
        let bound = encoding
            .objective
            .as_ref()
            .expect("optimize has an objective");
        let incumbent = shared.incumbent.expect("optimize shares an incumbent");
        let seed = worker_seed(config, worker);
        let mut solver = SatSolver::new(seed);
        for (name, &value) in &config.tuning.solver_options {
            solver.set_option(name, value);
        }
        solver.add_cnf(&encoding.cnf);
        let signal = StopSignal {
            stop: shared.stop,
            deadline: shared.deadline,
            restart: None,
        };
        let index = acyclic::LazyIndex::new(encoding);
        // Combinational layouts only: a state net's cut is an intended cycle.
        let gate_cycle_check = config.tuning.gate_cycle_check && self.netlist.state.is_empty();
        let mut aux = acyclic::AuxVars::new(encoding);
        let mut softs = bound
            .objective
            .terms
            .iter()
            .map(|&(weight, lit)| Soft {
                assumption: -lit,
                weight,
                sum: None,
            })
            .collect::<Vec<_>>();
        let mut sums: Vec<(Vec<Lit>, u64)> = Vec::new();
        let mut extended = std::collections::HashSet::new();
        let mut lower = bound.objective.offset;
        let mut last_rejection = None;
        let mut rejections = 0;
        while rejections <= config.max_refinements {
            if incumbent.closed() {
                return WorkerResult::Optimal;
            }
            let assumptions = softs
                .iter()
                .filter(|soft| soft.weight > 0)
                .map(|soft| soft.assumption)
                .collect::<Vec<_>>();
            match solver.solve(&assumptions, &signal) {
                SolveResult::Interrupted => return WorkerResult::Unknown(last_rejection),
                SolveResult::Unsat => {
                    let core = (0..softs.len())
                        .filter(|&i| softs[i].weight > 0 && solver.failed(softs[i].assumption))
                        .collect::<Vec<_>>();
                    if core.is_empty() {
                        // Unsatisfiable without assumptions.
                        return if last_rejection.is_none()
                            && incumbent.cost.load(Ordering::Relaxed) == i64::MAX
                        {
                            WorkerResult::Infeasible
                        } else {
                            WorkerResult::Unknown(last_rejection)
                        };
                    }
                    let weight = core.iter().map(|&i| softs[i].weight).min().unwrap();
                    lower += weight as i64;
                    incumbent.lower.fetch_max(lower, Ordering::Relaxed);
                    tracing::info!(lower, core = core.len(), "core-guided lower bound");
                    for &i in &core {
                        softs[i].weight -= weight;
                    }
                    // A relaxed sum whose bound is in the core may now admit
                    // one more violation, at the sum's weight.
                    for &i in &core {
                        if let Some((sum, j)) = softs[i].sum {
                            let (outputs, sum_weight) = &sums[sum];
                            if j + 1 < outputs.len() && extended.insert((sum, j)) {
                                softs.push(Soft {
                                    assumption: -outputs[j + 1],
                                    weight: *sum_weight,
                                    sum: Some((sum, j + 1)),
                                });
                            }
                        }
                    }
                    if core.len() > 1 {
                        let violated = core
                            .iter()
                            .map(|&i| -softs[i].assumption)
                            .collect::<Vec<_>>();
                        let mut sink = acyclic::IncrementalCnf {
                            solver: &mut solver,
                            aux: &mut aux,
                        };
                        let outputs =
                            rsdsl::formula::totalizer(&mut sink, &violated, violated.len() - 1);
                        // One violation is already paid for; allow it, charge the second.
                        softs.push(Soft {
                            assumption: -outputs[1],
                            weight,
                            sum: Some((sums.len(), 1)),
                        });
                        sums.push((outputs, weight));
                    }
                }
                SolveResult::Sat => {
                    shared.record_full_candidate();
                    port_audit::audit(encoding, &self.netlist, config, &solver, shared, worker);
                    let mut worker_lazy = acyclic::LazyStats::default();
                    let added =
                        acyclic::refine(encoding, &index, &mut solver, &mut aux, &mut worker_lazy);
                    if added > 0 {
                        let mut total = shared.lazy.lock().unwrap();
                        total.loop_formulas += worker_lazy.loop_formulas;
                        total.feedback_cuts += worker_lazy.feedback_cuts;
                        total.input_path_cuts += worker_lazy.input_path_cuts;
                        continue;
                    }
                    if gate_cycle_check {
                        let cuts = gate_cycles::refine(encoding, &mut solver);
                        if cuts > 0 {
                            shared.lazy.lock().unwrap().gate_cycle_cuts += cuts;
                            continue;
                        }
                    }
                    let mut decoded = verify::decode(encoding, &solver, &self.netlist);
                    let world = verify::build_world(config.dim, &decoded.kinds);
                    match verify::verify_candidate(encoding, &self.netlist, &mut decoded, &world, &config.tuning) {
                        Ok(()) => {
                            let cost = bound.objective.cost(|lit| solver.value(lit));
                            let placement = self.placement(config, &decoded, world);
                            incumbent.offer(cost, placement, seed);
                            // Every assumption holds, so nothing is cheaper.
                            incumbent.lower.fetch_max(cost, Ordering::Relaxed);
                            if incumbent.closed() {
                                return WorkerResult::Optimal;
                            }
                        }
                        Err(failure) => {
                            last_rejection =
                                Some(format!("{} at {:?}", failure.message, failure.position));
                            *shared.refinements.lock().unwrap() += 1;
                            rejections += 1;
                            let blocking = decoded
                                .kind_lits
                                .iter()
                                .map(|&lit| -lit)
                                .collect::<Vec<_>>();
                            solver.add_clause(&blocking);
                        }
                    }
                }
            }
        }
        WorkerResult::Unknown(last_rejection)
    }

    fn placement(
        &self,
        config: &ExactPlacerConfig,
        decoded: &verify::Decoded,
        world: crate::world::World3D,
    ) -> ExactPlacement {
        let dim = config.dim;
        let cells = decoded
            .kinds
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind != CellKind::Air)
            .map(|(cell, kind)| {
                (
                    Position(cell % dim.0, (cell / dim.0) % dim.1, cell / (dim.0 * dim.1)),
                    *kind,
                )
            })
            .collect::<Vec<_>>();
        let block_count = cells
            .iter()
            .filter(|(_, kind)| !matches!(kind, CellKind::Switch(_)))
            .count();
        let signals = decoded
            .functions
            .iter()
            .enumerate()
            .filter(|(cell, _)| decoded.kinds[*cell] != CellKind::Air)
            .filter_map(|(cell, function)| {
                function.map(|function| {
                    (
                        Position(cell % dim.0, (cell / dim.0) % dim.1, cell / (dim.0 * dim.1)),
                        function,
                    )
                })
            })
            .collect();
        let delays = timing::analyze(dim, &cells.iter().copied().collect(), &decoded.outputs)
            .map(|timing| timing.outputs.into_iter().collect())
            .unwrap_or_default();
        let rcell = verify::to_rcell(&self.name, dim, &self.netlist, decoded);
        // Store settled torch states, so pasting the cell starts stable.
        let settled = if self.netlist.state.is_empty() {
            verify::settled_world(&world, &config.tuning)
        } else {
            verify::settled_sequential_world(&world, &self.netlist, decoded, &config.tuning)
        };
        let world = settled.unwrap_or(world);
        ExactPlacement {
            placed: PlacedWorld {
                world,
                inputs: decoded
                    .inputs
                    .iter()
                    .map(|(name, position)| OutputEndpoint::new(name.clone(), *position))
                    .collect(),
                outputs: decoded
                    .outputs
                    .iter()
                    .map(|(name, position)| OutputEndpoint::new(name.clone(), *position))
                    .collect(),
            },
            cells,
            signals,
            block_count,
            delays,
            rcell,
        }
    }

    /// Finds a verified layout, then repeatedly asks for the slowest output
    /// a tick sooner (no output later than that) until the solver proves it
    /// impossible or `time_limit` runs out, so the result's critical path is
    /// as short as the box allows. Returns the layout and whether that is
    /// proven. Each tick is a new solve, so this is for cells one solve can
    /// place; constructed layouts shorten their paths in compaction
    /// (`CompactionConfig::timing`).
    pub fn place_minimizing_delay(
        &self,
        config: &ExactPlacerConfig,
    ) -> eyre::Result<(Option<ExactPlacement>, bool)> {
        let deadline = config.time_limit.map(|limit| Instant::now() + limit);
        let mut attempt = config.clone();
        let (outcome, _) = self.place(&attempt)?;
        let ExactOutcome::Placed(mut best) = outcome else {
            return Ok((None, false));
        };
        let bound = timing::depth_bounds(&self.netlist)
            .into_values()
            .max()
            .unwrap_or(0);
        loop {
            let Some(slowest) = best.delays.values().copied().max() else {
                // Feedback: no timing to improve on.
                return Ok((Some(*best), false));
            };
            if slowest <= bound {
                return Ok((Some(*best), true));
            }
            let remaining =
                deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
            if remaining.is_some_and(|remaining| remaining.is_zero()) {
                return Ok((Some(*best), false));
            }
            attempt.time_limit = remaining;
            // `Stage` only has to hold arrival times, and fewer levels solve
            // faster (see `CompactionConfig::timing`).
            attempt.timing = true;
            attempt.stage_levels = slowest + 1;
            attempt.output_delays = best
                .delays
                .keys()
                .map(|name| (name.clone(), slowest - 1))
                .collect();
            match self.place(&attempt)?.0 {
                ExactOutcome::Placed(placement) => best = placement,
                ExactOutcome::Infeasible => return Ok((Some(*best), true)),
                ExactOutcome::Unknown { .. } => return Ok((Some(*best), false)),
            }
        }
    }

    /// Finds a verified layout, then repeatedly asks for one with fewer blocks
    /// until the solver proves no smaller layout exists or time runs out.
    pub fn place_minimizing_blocks(
        &self,
        config: &ExactPlacerConfig,
    ) -> eyre::Result<(Option<ExactPlacement>, bool, ExactPlacerStats)> {
        // One incremental solve per worker with the block count as cost.
        let mut attempt = config.clone();
        attempt.optimize = true;
        for (name, weight) in [("block_cost", 1), ("repeater_cost", 0), ("torch_cost", 0)] {
            attempt
                .model_params
                .insert(name.to_owned(), rsdsl::IValue::Int(weight));
        }
        let (outcome, stats) = self.place(&attempt)?;
        let optimal = stats.optimal;
        Ok(match outcome {
            ExactOutcome::Placed(placement) => (Some(*placement), optimal, stats),
            _ => (None, false, stats),
        })
    }
}

// Per-worker elapsed phase totals: concurrent workers must not be summed as wall time.
#[derive(Default)]
struct SearchProfile {
    enabled: bool,
    worker: usize,
    seed: u32,
    sat: Duration,
    decode: Duration,
    verify: Duration,
    calls: usize,
    failures: std::collections::BTreeMap<String, usize>,
}
impl SearchProfile {
    fn new(worker: usize, seed: u32) -> Self {
        let mut profile = Self::default();
        profile.enabled = std::env::var_os("EXACT_PROFILE").is_some();
        profile.worker = worker;
        profile.seed = seed;
        profile
    }
}
impl Drop for SearchProfile {
    fn drop(&mut self) {
        if self.enabled {
            eprintln!("SEARCH_PROFILE worker={} seed={} sat={:?} decode={:?} verify={:?} calls={} failures={:?}",
                self.worker, self.seed, self.sat, self.decode, self.verify, self.calls, self.failures);
        }
    }
}

/// Result of checking a relaxed model against every input case.
enum CegisCheck {
    /// The solver now holds a model of the full formula with the same blocks.
    Full,
    /// No full-case model has these blocks; these disabled cases refute it.
    Refuted(u64),
    Interrupted,
}

/// Fix the blocks of the solver's current model and enable every case
/// outside `enabled`. Sat leaves a full-case model in the solver (the Lean
/// side: `CaseRelax.eagerPhi_of_cases`, all cases on is Φ itself). Unsat
/// names, through the failed gate assumptions, the cases that the blocks
/// cannot satisfy; with no failed gate the blocks are infeasible already
/// under the enabled cases, which a fresh relaxed solve then rediscovers,
/// so all disabled cases are returned to guarantee progress.
fn cegis_check(
    encoding: &Encoding,
    solver: &mut SatSolver,
    enabled: u64,
    signal: &StopSignal,
) -> CegisCheck {
    let all = if encoding.case_gates.len() >= 64 {
        u64::MAX
    } else {
        (1u64 << encoding.case_gates.len()) - 1
    };
    if enabled & all == all {
        return CegisCheck::Full;
    }
    let (_, kind_lits) = verify::decode_kinds(encoding, solver);
    let gates = (0..encoding.case_gates.len())
        .filter(|&row| enabled >> row & 1 == 0)
        .map(|row| (row, encoding.case_gates[row]))
        .collect::<Vec<_>>();
    let mut assumptions = kind_lits;
    assumptions.extend(gates.iter().map(|&(_, lit)| lit));
    let check_signal = StopSignal {
        stop: signal.stop,
        deadline: signal.deadline,
        restart: None,
    };
    match solver.solve(&assumptions, &check_signal) {
        SolveResult::Sat => CegisCheck::Full,
        SolveResult::Interrupted => CegisCheck::Interrupted,
        SolveResult::Unsat => {
            let failed = gates
                .iter()
                .filter(|&&(_, lit)| solver.failed(lit))
                .fold(0u64, |mask, &(row, _)| mask | 1 << row);
            CegisCheck::Refuted(if failed == 0 { all & !enabled } else { failed })
        }
    }
}
