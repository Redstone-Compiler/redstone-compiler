# Agent Notes

## Documentation

- Native Exact public waveform and partial truth-row experiments, including independent NBT transition replay: `docs/whole_decoder_public_rows.md`

- Whole-box block-level decoder SAT, reversible routing hints and verified NBT: `docs/whole_decoder_voxels.md`

- Whole-decoder simultaneous channel-coordinate placement and paired space-bound experiment: `docs/whole_decoder_coordinates.md`

- Whole-decoder SAT with explicit logical fan-ins, direct DFF-style and merged-OR provenance constraints: `docs/whole_decoder_topology.md`

- Decoder construction stalls, continuation-port experiments, and verified two-level matrix fallback (not unrestricted Exact): `docs/decoder_recovery.md`

- 8-bit ALU and binary/BCD/7-segment compiler roadmap, module contracts, verification, and parallel ownership: `docs/alu_display_compiler_plan.md`
- ALU/display implementation, physical-port regressions and row-COW profiling: `docs/alu_display_compiler_progress.md`
- SAT Exact candidates in Global PnR, verified external interfaces, provenance and controlled whole-decoder compaction measurements: `docs/exact_global_candidates.md`
- Verified native Exact BCD decoder (112 bits, 256 transitions), reproducible warm search, flattened RTL graph and earlier bounded attempts: `docs/whole_decoder_exact.md`
- Whole-decoder window construction/compaction runner, live-frontier measurements, interface contracts and failed construction checkpoints: `docs/whole_decoder_construct.md`
- Verilog RTL interface design notes: `docs/verilog_rtl_interface_design.md`
- RCIR language and lowering design: `docs/intermediate_representation_design.md`
- Physical design intent and local-cell recipes: `docs/physical_design_intent.md`
- Physical design intent and local cell recipes: `docs/physical_design_intent.md`
- PnR logging and observability: `docs/pnr_logging.md`
- Compilation snapshot artifacts: `docs/compilation_snapshots.md`
- Text-editable physical cell laboratory: `docs/physical_cell_lab.md`
- Bounded local-only full-adder diagnostic: `docs/local_full_adder_diagnostic.md`
- Manual RCELL full-adder carry diagnosis: `docs/rcell_full_adder_diagnostic.md`
- Readable, verified RCELL full-adder baseline: `docs/rcell_full_adder_baseline.md`
- Verified compact full adder and transferable placement rules: `docs/compact_full_adder_rules.md`
- Height-10 full adder and low XNOR composition rules: `docs/height10_full_adder.md`
- Further 2x13x9 compaction and carry bridge clearance: `docs/compact_full_adder_shrink.md`
- Full adder with operand switches on the same boundary: `docs/full_adder_input_boundary.md`
- Exact SAT-based local placer, survey, and construct/compact pipeline: `docs/exact_local_placer.md`
- Lean 4 formal verification track for the Exact placer (semantics scope, trusted base, theorem statements, Rust connection choice, differential test plan; proofs of L1/L2/C04/C12 and region cuts, including the merged-dust counterexample to L2): `docs/lean_exact_placer_verification.md`; Lean project: `formal/` (build with `cd formal && ~/.elan/bin/lake build`).
- `/formal` GitHub Pages visualization of the Lean track (whole theorem/definition dependency graph, `lake exe site-export` → `formal.json`, `formal/site/catalog.json`, Vite multi-page entry `tools/nbt-viewer/formal/`, `formal-data` CI job, layout measurements in section 7 "구현 결과"): `docs/formal_site_design.md`
- G1 for combinational circuits in Lean (M4): S1 tick semantics, S-b uniqueness and S-c convergence under `Staged`/`FiniteWorld`, latch/clock counterexamples, remaining G1 pieces: `docs/lean_g1_combinational.md`; Lean `formal/RedstoneFormal/{Tick,Uniqueness,Convergence,TickExamples}.lean`.
- G1 S-a and Φ ⇒ `Staged` in Lean (M4b): geometric Φ (`Feeds` from the rsdsl power-relation rules), decode, geometry agreement lemmas, S-a, `Staged` under the timing rules, G1 for Exact solutions, the repeater-ring counterexample for default mode, finite checkers: `docs/lean_g1_sa.md`; Lean `formal/RedstoneFormal/{GeoPhi,GeoAgree,SettledA,PhiStaged,PhiBridge,PhiCheck,PhiExamples}.lean`.
- Default-mode (no `timing`) combinational G1: the repeater-ring latch is placed by the real Exact placer and passes simulation when unobserved; `ExactTuning::gate_cycle_check` (off by default) rejects structural gate cycles; Lean `g1_default` under `GateAcyclic`, `timing_iff_gateAcyclic` (timing loses exactly gate-cyclic layouts), Φ census and A/B measurements: `docs/lean_g1_default_mode.md`; Lean `formal/RedstoneFormal/DefaultMode.lean`, Rust `exact/{gate_cycles,default_mode_ring}.rs`.
- Differential test P1 (Lean `settledOn` vs the Rust simulator on every admissible world in small boxes): measured agreement, classified divergences (Rust fresh-start bug, burnout, oscillation), fixture format and reproduction: `docs/lean_differential_p1.md`; Rust `tests/lean_differential.rs`, Lean `formal/DiffCheck.lean` (`lake exe diff-check ../target/lean-diff`).
- Lean certificate checker M3 (stored NBTs + truth tables as JSON certificates, `lake exe cert-check`, soundness theorem `Certificate.check_sound`, trusted base, measured pass/outside-fragment counts; existence of a settled state only, uniqueness/convergence are M4): `docs/lean_certificate_checker.md`; writer `tests/lean_certificates.rs`.
- G1 for sequential circuits (state cut with stored bits as inputs, per-stored-value S-b/S-c, `SeqSpec`/`Realizes` fixed points, hold/set/reset for every run, the Exact SR latch fixture and its Rust/tick-check comparison): `docs/lean_g1_sequential.md`; Lean `formal/RedstoneFormal/{StateCut,SeqObservation,SeqExamples}.lean`, Rust `tests/lean_seq_differential.rs`.
- G1 run existence (dust relaxation terminates, every update order has a run, unconditional S-c, settled-state existence), S2 observation with arrival-time bounds, executable `runFast = runDet`, and tick-level differential test P5 against Rust cycle traces (`lake exe tick-check`): `docs/lean_g1_run_observation.md`; Lean `formal/RedstoneFormal/{Run,Observation,TickExec}.lean`, `formal/TickCheck.lean`; Rust `tests/lean_tick_differential.rs`.
- Differential tests P2–P4 (seeded 4×4×3 sampling, the repository's NBT outputs, PR #69 regressions and simulator mutants) and the fix for P1's fresh-start torch bug: `docs/lean_differential_p2_p4.md`; mutants `tools/lean_diff/simulator_mutants.py`.
- Representation loss of Φ (step 0): exhaustive physical answer set V vs Exact Φ solutions S in boxes up to 12 cells, every pin placement; S∖V = 0, losses (91% merged-dust OR, constant-1/dead-wire/dead-torch junk, out-of-vocabulary intermediates), NAND min blocks 8 vs 10 under default Φ, settings comparison, Lean uniqueness check, reproduction: `docs/representation_loss.md`; Rust `exact/representation_loss.rs`, `tools/repr_loss/summarize.py`.
- Merged-dust mode (`lazy_dust_merge`) in Lean: G1 holds as in the default mode (`g1_merged`), the CNF alone is unsound without the lazy loop clauses (two self-powering dust, `merged_eager_not_physical`), founded merged power reaches a driver (`reach_of_founded`), and the physical assignment of a gate-acyclic layout satisfies the eager merged Φ, its per-case dust clause and every region cut (`physical_merged`); Rust differential `representation_loss_merged_lean`; the 18 simulator-rejected layouts were a Rust repeater bug (stale repeater after out-of-order input edges, fixed in `Simulator::run_inner`, P5 fixture `p5-merged-dust-1x4x3.jsonl`): `docs/lean_merged_dust_mode.md`; Lean `formal/RedstoneFormal/MergedDust.lean`.
- Formalization layers (physical semantics → domain theory → solver model): dependency analysis, three-layer classification, proof-obligation table (what "minimum blocks" means), incremental plan, and the first Phi-independent domain theorems (torch-free monotonicity / torch lower bound, read radius 4 and non-interference at separation 5): `docs/formal_layers_plan.md`; Lean `formal/RedstoneFormal/Domain/{Monotone,Locality}.lean`.
- Markov-type torch lower bound on S0 (`drops < 2^k` for staged worlds under `ImplementsAll`, torch cut + binary code argument), kernel-computed decreases of small functions, comparison with the vocabulary BFS `min_torches` and an OR-closure NOR minimum, composition caveats: `docs/torch_lower_bound.md`; Lean `formal/RedstoneFormal/Domain/TorchBound.lean`, Rust measurement `compare_torch_lower_bounds`.
- Static physical block lower bound (T2): OR-closure of the torch-pinned cut semantics, `blockBound n fs = n + N + max 1 N + w` proved on S0 for staged layouts (`block_bound_sound`), kernel-computed values, Rust `exact/block_bound.rs` behind `ExactTuning::static_block_bound` (incumbent lower bound and `min_blocks` floor), gap table vs Exact optima (NAND gap from Φ merged-dust loss) and next candidates: `docs/block_lower_bound.md`; Lean `formal/RedstoneFormal/Domain/{OrClosure,BlockSearch,BlockBound}.lean`.
- Symbolic constraint specification of the current exact placer (Φₘ by configuration flag, physical relations, representation restrictions, optional policies, native clauses classified as implied/restricting/assumed, and unproved preservation obligations): `docs/exact_placer_constraint_formula.md`. Changing rule "건전성", the torch rule or the definitions they read fails `tests/lean_rule_drift.rs` until the Lean transcription is re-checked.
- Optimality-preserving (dominance) rules for the Exact placer, track T3: unread/isolated solids (D1/D1′, Lean `unread_solid_settled_iff`), translation anchor (D2, Lean `settled_comp_iff`), symmetric input swap lex-leader (D3), S0 east–west mirror invariance (`Mirror.settled_mirror_iff`), abstract `OptPreserving`/lex-leader/`dominance_pipeline`, exhaustive S and V checks, speed A/B (no 1 s gain), the PR #89 V-census lever bug and the simulator's mirror asymmetry: `docs/exact_dominance.md`; Lean `formal/RedstoneFormal/Domain/Dominance.lean`, Rust `exact/{dominance,fast_opt_dominance}.rs`.
- Lean-proven pruning clauses in the Rust placer (C12, C17, C18 behind `ExactTuning::proven_pruning`), C01–C32 implementation status, mode-safety check and A/B speed measurements: `docs/exact_proven_pruning_speed.md`.
- Case-subset relaxation and CEGIS over truth-table cases (`ExactTuning::case_cegis`, fast-optimality track T1): Lean soundness of the lower bound (`PhiOn C` ⊇ Φ, `lower_bound_of_phiOn`), full-case check before G1 (`g1_of_phiOn_univ`, strictness `phiOn_strict`), measurements showing subsets certify bounds (AND/NAND need 3 of 4 cases, OR/NOR none) without making the proof faster: `docs/case_subset_cegis.md`; Lean `formal/RedstoneFormal/CaseRelax.lean`, harness `exact/fast_opt_cases.rs`.
- Track T4 frontier DP instead of SAT (Lean exact strip summary `summary_exact`, Boolean relaxation R ⊇ Φ via `phi_relaxed`, DP prototype validated against a global checker, state-count explosion on AND/NAND and why): `docs/frontier_dp_optimal.md`; Lean `formal/RedstoneFormal/Domain/Frontier.lean`, Rust `exact/fast_opt_dp.rs`.
- Derived pruning lemmas, counterexamples, preservation checks, and Python/Z3 iteration lab: `docs/exact_placer_derived_lemmas.md`; runner: `tools/pruning_lab/run.py`.
- Exact boundary continuation experiments, unsafe summaries, and lossless MDD compression on tiny circuits: `docs/exact_boundary_representation.md`; runner: `tools/pruning_lab/boundary.py`.
- Exact Python search iteration, fixed-pin fixtures, and measured native QF_FD AllSAT improvements: `docs/exact_search_iteration.md`; benchmark: `tools/pruning_lab/benchmark_search.py`.
- Production Rust Kind decoding and single-worker dispatch optimization, A/B measurements and CNF parity: `docs/rust_placer_optimization.md`.
- Full-adder tiles that chain into n-bit ripple-carry adders (`CarryTiling`): `docs/carry_tiles.md`
- Critical paths in redstone ticks: static timing, delay bounds, and timing-first construction and compaction: `docs/timing_driven_placement.md`
- Equivalent NOR netlists from an e-graph (egg) with exact SAT extraction, an experiment record (the code was removed for exact synthesis) that also explains why wide-NOR construction steps time out: `docs/egraph_netlists.md`
- Exact synthesis of NOR netlists that windowed construction can build (`exact::synthesize`, `nor_synthesis.rsdsl`): `docs/nor_synthesis.md`
- Sequential cells (latches, flip-flops) with the exact placer: state nets, the loop cut, sequential verification, and compact latch fixtures: `docs/sequential_exact_cells.md`
- Multi-seed combinational OFF/ON measurements of source-rank normalization: docs/combinational_source_rank_benchmark.md
- DFF cold-search profiling, canonical source-rank optimization and preservation checks: docs/dff_search_optimization.md
- Cold global DFF placement without a fixed latch, six-gate topology constraints, reproducible solver model and independent NBT stress verification: `docs/global_dff_search.md`
- Aeneas (Rust → Lean 4 via Charon) evaluation: supported subset, candidate pieces, the gate-cycle acceptance function `crates/stage-relax` translated and proved to give `GateAcyclic` (`formal-aeneas/`, separate Lake project with Mathlib), install and the adopt/adopt-later/reject decision: `docs/aeneas_evaluation.md`
- A-tier optimum proven in ≤ 1 s: output-wire support block bound (Lean `Domain/SupportBound.lean`, NAND 7 → 8), `static_block_floor` split, the `ExactPlacerConfig::apply_fast_optimal` preset (merged dust + static bound + proven pruning) and its timing table: `docs/fast_optimal_a_tier.md`; harness `exact/fast_opt_n1.rs`.
- XOR2/half adder/MUX fast-optimality track (N2): profile, Φ-relative class-network block bound (closes default-Φ NAND2, XOR2 2x6x4 ∈ [15, 20]), vocabulary-restricted upper bounds, and why lower-bound UNSATs stall: `docs/fast_optimal_xor.md`; harness `exact/fast_opt_xor.rs`, bound `exact/class_bound.rs`, Lean `formal/RedstoneFormal/ClassNetwork.lean`.
- Class-level CNF layer (N3): class-network node literals tied to the cells and the cost tied to the block objective (`ExactTuning::class_cnf`, off by default), cube-and-conquer over minimal network node sets, XOR2 2x6x4 default Φ raised to [19, 20] (budget 19: 10 of 7288 cubes open), MUX 3x6x4 default Φ closed at 18, A-tier regression, and why 1 s is still out of reach: `docs/fast_optimal_class_cnf.md`; code `exact/class_cnf.rs`, harness `exact/fast_opt_n3.rs`, Lean `formal/RedstoneFormal/ClassCnf.lean`.
- XOR2 2x6x4 default Φ optimum closed at 20 (N4): the 10 open budget-19 cubes split by the switch site of input `a` (`ExactTuning::split_input_sites`, keeps the mirror rule on), the full chain of evidence (cover, projection, partition, mirror assumption, CaDiCaL), timings and why Full sub-cubes explode: `docs/fast_optimal_xor_closed.md`; harness `exact/fast_opt_n4.rs`.
- Edge link (N5, negative): network feed edges tied to the real `Feeds` relations (`ExactTuning::class_cnf_edges`, off), soundness argument and XOR budget 15–17 timings with no gain: `docs/fast_optimal_edge_link.md`.
- Next plan for B-tier optima in 1 s: Lean geometric lower bounds (G0–G3), certified-library extension with split-proof certificates (L0–L3), and a self-built search that emits proof trees for a Lean-proven checker with an Aeneas-verified Rust core (S0–S4): `docs/fast_optimal_roadmap.md`.
- Checkable optimality certificates (CaDiCaL FRAT → LRAT, checked by Lean's verified `LRAT.check` via `lake exe lrat-check`), normalised library keys with the physical mirror/relabel invariance proof (`formal/RedstoneFormal/OptCertificate.lean`), the certified-optimum library behind `ExactTuning::library`, measurements and the trusted base: `docs/certified_optimum_library.md`
- Solver modeling DSL (rsdsl v2, crate `crates/rsdsl`): design and parity measurements `docs/solver_dsl_design.md`; grammar and language spec `docs/solver_dsl_grammar.md`; the exact placer's model is `src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl` (grounded by `exact/dsl.rs`)

When asked to create or preserve project documentation, add an appropriate file under `docs/` and link it from this file when it is useful for future agents.

## Git

When committing changes, include the intent behind the change in the commit message body.

## Building, Testing, and Running

Always use release mode for all builds, unit tests, and executions: `cargo build --release`, `cargo test --release`, and `cargo run --release`. Do not use debug builds for this project. This applies to all targets, not only local placer and place-and-route tests; the search-heavy tests are especially slow in debug mode.
- Track L0, LRAT certificates for the split refutation of XOR2 2x6x4 default-Φ budget 19 (cover over N3's 7,288 minimal cubes VERIFIED, (y, z) switch-site partition by `decide`, 7,401 of 7,518 leaf certificates VERIFIED and 117 heavy leaves left uncertified when the track was stopped, Lean `budget_refuted_of_split`/`optimal_of_split` with the remaining assumptions as hypotheses, timings, sizes, hashes): `docs/xor_split_certificate.md`; Lean `formal/RedstoneFormal/XorSplit.lean`, harness `exact/fast_opt_l0.rs`, summary `tools/fast_opt_l0/summarize.py`.
