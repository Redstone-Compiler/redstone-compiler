import RedstoneFormal.IR.Phi
import RedstoneFormal.IR.Cnf
import RedstoneFormal.IR.Realizes
import RedstoneFormal.IR.Witness
import RedstoneFormal.IR.SearchTree
import RedstoneFormal.IR.ExactLayout
import RedstoneFormal.IR.StaticBound
import RedstoneFormal.IR.ClassNetMerged
import RedstoneFormal.IR.ClassNetDefault
import RedstoneFormal.Domain.GeoPhiBridge
import RedstoneFormal.Domain.GeoCertBound
import RedstoneFormal.Domain.GeoCert2
import RedstoneFormal.Domain.Frontier
import RedstoneFormal.CaseRelax

/-!
# The IR spine as data (`docs/ir_hierarchy.md`)

`irs` lists every IR, `bridges` every bridge between an IR and `World`, `laterals` the proved
links that do not go through `World` (rule 2: they are not bridges, and no number may be
reported through them). Names are written with double backticks, so a misspelt or removed
declaration fails this file. `lake exe site-export` reads these lists and computes each
bridge's status from the environment:

* `proved`: the conclusion of `thm` (after its `∀`/`→` telescope) is the `statement` constant;
* `false`: the conclusion of `neg` is `¬ statement …`;
* `open`: neither is given.

Both theorems must be guarded in `Audit.lean`. Every other `Prop` binder of the theorem is a
residual hypothesis: its head constant must be in `hypDecls`, or its binder name in
`conditional` (with the claims-catalog assumption it stands for). A bridge with a non-empty
`conditional` list is exported with that list; its status is still `proved`/`false`.

Levels and kinds must agree: `above` has `sound` (down) and `complete`/`optComplete` (up);
`world` has `contains`/`containsUpTo` (up); `below` has `projects`/`transfers`/`transfersUpTo`
(up). An IR without a bridge must be marked `experimental` (the hub `spec` excepted).
-/

namespace RedstoneFormal.IR

/-- One IR. `module` is the file of its bridges; `sets` the Lean names of its objects;
`formats` proof formats folded into it (search trees of a world-level set, …). -/
structure IRInfo where
  id : String
  name : String
  level : Level
  sets : List Lean.Name
  module : Lean.Name
  note : String
  formats : List Lean.Name := []
  experimental : Bool := false

/-- One bridge between an IR and `World`. `dir` is `"down"` (IR → World: solutions decode into
`Spec`) or `"up"` (World → IR). `variants` are theorems about a neighbouring set, kept and
labelled (e.g. over `PhiAdm` instead of the solver's set). `counterexample` names the shared
witness of a refutation. `parametric` says which free parameters the status is about. -/
structure BridgeInfo where
  id : String
  ir : String
  dir : String
  kind : String
  statement : Lean.Name
  args : String := ""
  thm : Option Lean.Name := none
  neg : Option Lean.Name := none
  alsoBy : List Lean.Name := []
  variants : List (Lean.Name × String) := []
  hypDecls : List Lean.Name := []
  hypClaims : List String := []
  conditional : List (String × String) := []
  counterexample : String := ""
  parametric : String := ""
  affects : List String := []
  note : String := ""

/-- A proved link between two sets that does not go through `World`. -/
structure LateralInfo where
  id : String
  src : String
  dst : String
  theorems : List Lean.Name
  note : String := ""

def irs : List IRInfo := [
  { id := "phi", name := "Φ kind assignment", level := .above,
    sets := [``PhiSolver, ``Search.LibPhi.PhiAdm, ``Search.LibPhi.PhiAdmL, ``Domain.PhiMirror.PhiSol,
      ``Geo.decode, ``Search.LibPhi.phiBlocks],
    module := `RedstoneFormal.IR.Phi,
    note := "PhiSolver is the solver's set (PhiSol + Observe, no given cells); PhiAdm adds the G1 hypotheses Reach15 and PhiAcyclic. Mode m ∈ {formula (default), mergedDust}." },
  { id := "cnf", name := "CNF valuation", level := .above,
    sets := [``CnfGround.Dump, ``CnfGround.PhiInst, ``CnfRefutes, ``dumpInstance],
    module := `RedstoneFormal.IR.Cnf,
    note := "Rust final CNF of a dump; meaning PhiInst (default mode). Used only through LRAT refutations; no Lean decoder from models to worlds." },
  { id := "witness", name := "Witness cell list", level := .above,
    sets := [``Spec.specWitOk, ``Search.Lib.witWorld],
    module := `RedstoneFormal.IR.Witness,
    note := "A cell list decodes to a world (witWorld). How SAT models and survivor embeddings become Spec upper bounds." },
  { id := "spec", name := "World / Spec (hub)", level := .world,
    sets := [``Spec.Spec, ``Spec.SpecOpt, ``Spec.PinRule],
    module := `RedstoneFormal.Spec,
    note := "The reference problem. Final numbers are reported here only. Combinational circuits only." },
  { id := "realizes", name := "S0 search specification", level := .world,
    sets := [``Search.Realizes, ``Search.NoLayoutWithin],
    module := `RedstoneFormal.IR.Realizes,
    formats := [``Search.Dom, ``Search.check, ``Search.Core.checkS3, ``Search.Fast.checkFast,
      ``Search.Anytime.checkMin],
    note := "Spec without pin rules, GateAcyclic and LeverInj. Search trees S0–S4 (partial assignments) are proof formats of NoLayoutWithin; budget-free anytime trees (checkMin) give a lower bound L of Realizes directly." },
  { id := "exact-layout", name := "Exact layout (DustExact)", level := .world,
    sets := [``Search.Core.ExactLayout, ``Search.LibPhi.DustExact, ``Search.LibPhi.NoExactLayoutWithin],
    module := `RedstoneFormal.IR.ExactLayout,
    formats := [``Search.Core.checkS5, ``Search.FastS5.checkFastS5],
    note := "Physical reading of default Φ. S5 trees are proof formats of NoExactLayoutWithin." },
  { id := "static-bound", name := "Count summary (static bound)", level := .below,
    sets := [``Domain.blockBoundSupp],
    module := `RedstoneFormal.IR.StaticBound,
    note := "A number computed from the truth table. TorchBound (torch count, S0-proved) is a count summary too but not a block bound." },
  { id := "classnet-merged", name := "Merged class network ClassNetM (full vocabulary)", level := .below,
    sets := [``Domain.MergedNet.ClassNetM, ``MergedValid, ``mergedCost],
    module := `RedstoneFormal.IR.ClassNetMerged,
    note := "Values from the Rust enumerator geo_bound run with the full vocabulary." },
  { id := "classnet-default", name := "Default class network ClassNet", level := .below,
    sets := [``Domain.Net.ClassNet, ``defaultProblem],
    module := `RedstoneFormal.IR.ClassNetDefault,
    note := "Needs WireRanked; GeoTight*/GeoCert* bounds rest on it." },
  { id := "classnet-merged-netlist", name := "Merged class network, netlist vocabulary", level := .below,
    sets := [``Domain.MergedNet.ClassNetM, ``ClassNetMTransfers], module := `RedstoneFormal.IR.ClassNetMerged,
    experimental := true,
    note := "Unbridged: the netlist vocabulary (Rust encode::vocabulary) is not in Lean. Its values (XOR2 14, XNOR2 15, GeoCert2 merged) are not proved to be Spec bounds." },
  { id := "phi-on", name := "Case-subset relaxation PhiOn", level := .above,
    sets := [``RedstoneFormal.PhiOn], module := `RedstoneFormal.CaseRelax, experimental := true,
    note := "Relaxation of Φ (lower_bound_of_phiOn); linked only to Φ." },
  { id := "frontier", name := "Frontier strip summary", level := .below,
    sets := [``Domain.StripAgree, ``Domain.Relaxed], module := `RedstoneFormal.Domain.Frontier,
    experimental := true, note := "Track T4 prototype; relaxation of Φ (phi_relaxed)." },
  { id := "survivor-wit", name := "Survivor witness Wit", level := .above,
    sets := [``Domain.SurvivorWitness.Wit], module := `RedstoneFormal.Domain.SurvivorWitness,
    experimental := true,
    note := "Certified S0 layouts with eager merged Φ; reach Spec through the witness IR (specWitOk on witCells)." },
  { id := "geo-cert", name := "Class-network certificate trees", level := .below,
    sets := [``Domain.GeoCert.Tree, ``Domain.GeoCert2.Tree2], module := `RedstoneFormal.Domain.GeoCert2,
    experimental := true,
    note := "Proof formats of class-network bounds; inherit the status of classnet-default / classnet-merged-netlist." }]

def bridges : List BridgeInfo := [
  { id := "phi.sound", ir := "phi", dir := "down", kind := "sound", statement := ``PhiSound,
    args := "PhiAdm, both modes (ModeOK), phiPins", thm := some ``phi_sound,
    alsoBy := [``Spec.spec_of_phiAdm, ``Spec.spec_of_phiAdmL],
    hypDecls := [``Geo.ModeOK, ``Geo.Reach15, ``Search.LibPhi.PhiAcyclic],
    hypClaims := ["A-reach15", "A-gate-acyclic"],
    note := "Reach15 and PhiAcyclic are fields of PhiAdm. spec_of_phiAdmL drops Reach15 for ≤ 15 blocks under ReachConfig (A-reach15-le15)." },
  { id := "phi.default.complete", ir := "phi", dir := "up", kind := "complete",
    statement := ``PhiSolverDefaultComplete, args := "PhiSolver, default mode, phiPins",
    neg := some ``phiSolver_default_complete_false, counterexample := "nand8",
    alsoBy := [``Search.LibPhi.nand8_not_default_phi, ``Spec.nand8_spec],
    variants := [(``phi_default_complete_false, "same over PhiAdm")],
    affects := ["the general principle 'every Spec member is a default-Φ solution' is false (NAND2 2x4x3)"],
    note := "Refuted at cfgDefault for every flag set: the NAND's world is gate-acyclic with 8 ≤ 15 blocks, so a solver solution would be a PhiAdm solution." },
  { id := "phi.default.optcomplete", ir := "phi", dir := "up", kind := "optComplete",
    statement := ``PhiSolverDefaultOptComplete, args := "PhiSolver, default mode, phiPins",
    neg := some ``phiSolver_default_optComplete_false, counterexample := "nand8",
    conditional := [("hchk", "A-compiled-checker")],
    alsoBy := [``Search.FastS5.nand9_phiOpt_default],
    variants := [(``phi_default_optComplete_false, "same over PhiAdm")],
    affects := ["the general principle 'default-Φ optima are Spec optima' is false (NAND2 2x4x3, given the compiled run)",
      "default-Φ values (NAND2 9, XOR2 2x6x4 20) are not proved to be Spec bounds"],
    note := "Refuted at cfgDefault with the timing rules on (every solver solution is then acyclic)." },
  { id := "phi.merged.optcomplete", ir := "phi", dir := "up", kind := "optComplete",
    statement := ``PhiSolverMergedOptComplete, args := "PhiSolver, merged mode, phiPins",
    variants := [(``PhiMergedOptComplete, "open statement over PhiAdm")],
    affects := ["merged-Φ lower bounds are not proved to be Spec bounds"],
    note := "Open. Representation loss measured (docs/representation_loss.md), no Lean counterexample." },
  { id := "phi.anypins.complete", ir := "phi", dir := "up", kind := "complete",
    statement := ``PhiSolverAnyPinsComplete, args := "PhiSolver, anyPins, every mode",
    neg := some ``phiSolver_anyPins_complete_false, counterexample := "mux17",
    alsoBy := [``Spec.mux17_spec_any], variants := [(``phi_anyPins_complete_false, "same over PhiAdm")],
    affects := ["anyPins upper bounds (MUX 17, half adder 18) are not Φ upper bounds"],
    note := "Φ levers sit on the horizontal boundary; the 17-block MUX has an interior lever." },
  { id := "cnf.optcomplete", ir := "cnf", dir := "up", kind := "optComplete",
    statement := ``CnfDumpOptComplete, args := "per dump d, instance dumpInstance d.inst",
    parametric := "d (open for every dump: none is settled)",
    alsoBy := [``spec_none_of_cnf_dump, ``cnf_refutes_phiInst],
    affects := ["LRAT refutations (e.g. the L0 split for XOR2 2x6x4 default 20) are not proved to refute Spec"],
    note := "Open; spec_none_of_cnf_dump shows it is what an LRAT refutation needs. Expected false in default mode." },
  { id := "witness.sound", ir := "witness", dir := "down", kind := "sound",
    statement := ``WitnessSound, thm := some ``witness_sound, alsoBy := [``Spec.specWitOk_sound],
    hypDecls := [``Search.Lib.Periodic] },
  { id := "realizes.contains", ir := "realizes", dir := "up", kind := "contains",
    statement := ``RealizesContains, thm := some ``realizes_contains,
    alsoBy := [``Spec.Spec.realizes, ``Spec.spec_none_of_noLayout, ``searchTree_transfer, ``checkS3_spec,
      ``checkFast_spec, ``checkMin_spec_lower, ``Spec.spec_lower_of_checkMin],
    note := "Search trees S0–S4 refute Realizes, hence Spec (Contains.none); anytime trees bound Realizes from below, hence Spec. Running a tree: kernel decide or the compiled checker (A-compiled-checker)." },
  { id := "exact-layout.contains", ir := "exact-layout", dir := "up", kind := "contains",
    statement := ``ExactLayoutContains, neg := some ``exactLayout_contains_false, counterexample := "nand8",
    alsoBy := [``Search.LibPhi.nand8_not_exact] },
  { id := "exact-layout.containsUpTo", ir := "exact-layout", dir := "up", kind := "containsUpTo",
    statement := ``ExactLayoutContainsUpTo, neg := some ``exactLayout_containsUpTo_false,
    counterexample := "nand8", conditional := [("hchk", "A-compiled-checker")],
    variants := [(``s5Tree_transfer_false, "same fact as a refutation transfer (S5TreeTransfer)")],
    affects := ["S5 refutations (nand9_phiOpt_default) are not proved to refute Spec; the general transfer is false (NAND2 2x4x3, given the compiled run)"] },
  { id := "static-bound.projects", ir := "static-bound", dir := "up", kind := "projects",
    statement := ``StaticBoundProjects, thm := some ``staticBound_projects,
    alsoBy := [``Spec.spec_static_bound], note := "Hypothesis 1 ≤ I.n is part of the statement." },
  { id := "classnet-merged.full", ir := "classnet-merged", dir := "up", kind := "transfersUpTo",
    statement := ``ClassNetMFullTransfers, args := "full vocabulary, L ≤ 30",
    thm := some ``classNetM_full_transfers, alsoBy := [``Spec.spec_merged_interference_bound],
    hypClaims := ["A-enum-complete", "A-evaluator-classnet"],
    note := "Non-zero outputs are part of the statement. The claims concern the Rust values fed in, not the theorem." },
  { id := "classnet-default.nand2-netlist", ir := "classnet-default", dir := "up", kind := "transfersUpTo",
    statement := ``ClassNetDefaultNand2Transfers, args := "NAND2 2x4x3, vocabulary [0,10,12,5,3,8,7], inputs [10,12]",
    neg := some ``classNetDefault_nand2_false, counterexample := "nand8",
    alsoBy := [``Domain.GeoCert.Examples.nand2_default_b9_bound, ``Spec.nand8_spec, ``classNet_default_transfers_false],
    affects := ["the general principle 'the default class bound with the netlist vocabulary is a Spec bound' is false (NAND2 2x4x3)",
      "default class bounds (GeoTight*, GeoCert*, XOR2 2x6x4 default ≥ 16) are not proved to be Spec bounds"],
    note := "classNet_default_transfers_false states the same for every vocabulary inside the NAND2 netlist vocabulary." },
  { id := "classnet-default.full", ir := "classnet-default", dir := "up", kind := "transfersUpTo",
    statement := ``ClassNetDefaultFullTransfers, args := "full vocabulary, every instance",
    note := "Open." }]

def laterals : List LateralInfo := [
  { id := "cnf→phiinst", src := "cnf", dst := "PhiInst (default-mode PhiSol of the dump with VocabCore)",
    theorems := [``cnf_refutes_phiInst, ``CnfGround.no_phiInst_of_lrat],
    note := "V-CNF: an accepted LRAT refutation refutes the dump's Φ, not Spec." },
  { id := "phi→realizes", src := "phi", dst := "realizes", theorems := [``Search.LibPhi.realizes_of_phiAdm] },
  { id := "phi-default→exact-layout", src := "phi", dst := "exact-layout",
    theorems := [``Search.LibPhi.phi_default_exact] },
  { id := "phi-default→classnet-default", src := "phi", dst := "classnet-default",
    theorems := [``Domain.PhiNet.phi_class_network_bound_default, ``Domain.Interf.phi_interference_bound_default] },
  { id := "phi-default→geo-cert", src := "phi", dst := "geo-cert",
    theorems := [``Domain.GeoCert.phi_cert_bound_default, ``Domain.GeoCert2.phi_cert_bound_default'] },
  { id := "phi-merged→classnet-merged-netlist", src := "phi", dst := "classnet-merged-netlist",
    theorems := [``Domain.MergedNet.phi_class_network_bound_merged, ``Domain.MergedNet.phi_interference_bound_merged,
      ``Domain.GeoCert2.phi_cert2_bound_merged] },
  { id := "phi-on→phi", src := "phi-on", dst := "phi", theorems := [``RedstoneFormal.lower_bound_of_phiOn] },
  { id := "frontier→phi", src := "frontier", dst := "phi", theorems := [``Domain.phi_relaxed] }]

end RedstoneFormal.IR
