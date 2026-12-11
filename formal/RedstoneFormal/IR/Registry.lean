import RedstoneFormal.IR.Phi
import RedstoneFormal.IR.Cnf
import RedstoneFormal.IR.Realizes
import RedstoneFormal.IR.Witness
import RedstoneFormal.IR.SearchTree
import RedstoneFormal.IR.ExactLayout
import RedstoneFormal.IR.StaticBound
import RedstoneFormal.IR.ClassNetMerged
import RedstoneFormal.IR.ClassNetDefault

/-!
# The IR spine as data (`docs/ir_hierarchy.md`)

`irs` and `bridges` list every IR and every bridge to `World`. Names are written with double
backticks, so a misspelt or removed declaration fails this file. `lake exe site-export`
reads these lists and computes each bridge's status from the environment:

* `proved`: `thm` exists, is guarded in `Audit.lean`, and its statement mentions `statement`;
* `false`: the same for `neg`;
* `open`: neither is given.

Hypotheses are either declarations (`hypDecls`) or assumption ids of
`formal/site/claims.json` (`hypClaims`).
-/

namespace RedstoneFormal.IR

/-- One IR. `module` is the file of its bridge; `sets` the Lean names of its objects. -/
structure IRInfo where
  id : String
  name : String
  level : Level
  sets : List Lean.Name
  module : Lean.Name
  note : String

/-- One bridge between an IR and `World`. `dir` is `"down"` (IR → World: solutions decode
into `Spec`) or `"up"` (World → IR: `Spec` members land in the IR, or refutations and
bounds of the IR transfer to `Spec`). `spine = false` marks a link that does not touch `World`. -/
structure BridgeInfo where
  id : String
  ir : String
  dir : String
  /-- The other end: `"spec"` for spine bridges, another IR id otherwise. -/
  target : String := "spec"
  kind : String
  statement : Lean.Name
  args : String := ""
  thm : Option Lean.Name := none
  neg : Option Lean.Name := none
  alsoBy : List Lean.Name := []
  hypDecls : List Lean.Name := []
  hypClaims : List String := []
  spine : Bool := true
  affects : List String := []
  note : String := ""

def irs : List IRInfo := [
  { id := "phi", name := "Φ kind assignment", level := .above,
    sets := [``Search.LibPhi.PhiAdm, ``Search.LibPhi.PhiAdmL, ``Domain.PhiMirror.PhiSol,
      ``Geo.decode, ``Search.LibPhi.phiBlocks],
    module := `RedstoneFormal.IR.Phi,
    note := "Free-pin Φ solutions with the G1 hypotheses; mode m ∈ {formula (default), mergedDust}." },
  { id := "cnf", name := "CNF valuation", level := .above,
    sets := [``CnfGround.Dump, ``CnfGround.PhiInst, ``CnfRefutes],
    module := `RedstoneFormal.IR.Cnf,
    note := "Rust final CNF of a dump; meaning PhiInst (default mode). Used only through LRAT refutations." },
  { id := "spec", name := "World / Spec (hub)", level := .world,
    sets := [``Spec.Spec, ``Spec.SpecOpt, ``Spec.PinRule],
    module := `RedstoneFormal.Spec,
    note := "The reference problem. Final numbers are reported here only." },
  { id := "realizes", name := "S0 search specification", level := .world,
    sets := [``Search.Realizes, ``Search.NoLayoutWithin],
    module := `RedstoneFormal.IR.Realizes,
    note := "Spec without pin rules, GateAcyclic and LeverInj." },
  { id := "witness", name := "Witness cell list", level := .world,
    sets := [``Spec.specWitOk, ``Search.Lib.witWorld],
    module := `RedstoneFormal.IR.Witness,
    note := "How SAT models and survivor embeddings become Spec upper bounds." },
  { id := "search-tree", name := "Search proof tree S0–S4", level := .world,
    sets := [``Search.Dom, ``Search.Ext, ``Search.Core.checkS3, ``Search.Fast.checkFast],
    module := `RedstoneFormal.IR.SearchTree,
    note := "Partial assignments; checkers conclude NoLayoutWithin." },
  { id := "exact-layout", name := "Exact layout (DustExact)", level := .world,
    sets := [``Search.Core.ExactLayout, ``Search.LibPhi.DustExact, ``Search.LibPhi.NoExactLayoutWithin],
    module := `RedstoneFormal.IR.ExactLayout,
    note := "Physical reading of default Φ." },
  { id := "s5-tree", name := "Search proof tree S5", level := .world,
    sets := [``Search.Core.checkS5, ``Search.FastS5.checkFastS5],
    module := `RedstoneFormal.IR.ExactLayout,
    note := "Checkers conclude NoExactLayoutWithin." },
  { id := "static-bound", name := "Count summary (static bound)", level := .below,
    sets := [``Domain.blockBoundSupp],
    module := `RedstoneFormal.IR.StaticBound,
    note := "A number computed from the truth table." },
  { id := "classnet-merged", name := "Merged class network ClassNetM", level := .below,
    sets := [``Domain.MergedNet.ClassNetM, ``MergedValid, ``mergedCost],
    module := `RedstoneFormal.IR.ClassNetMerged,
    note := "Values from the Rust enumerator geo_bound." },
  { id := "classnet-default", name := "Default class network ClassNet", level := .below,
    sets := [``Domain.Net.ClassNet, ``defaultProblem],
    module := `RedstoneFormal.IR.ClassNetDefault,
    note := "Needs WireRanked; carries GeoTight*/GeoCert* bounds." }]

def bridges : List BridgeInfo := [
  { id := "phi.sound", ir := "phi", dir := "down", kind := "sound", statement := ``PhiSound,
    args := "both modes (ModeOK), phiPins", thm := some ``phi_sound,
    alsoBy := [``Spec.spec_of_phiAdm, ``Spec.spec_of_phiAdmL],
    hypDecls := [``Geo.ModeOK, ``Geo.Reach15, ``Search.LibPhi.PhiAcyclic],
    hypClaims := ["A-reach15", "A-gate-acyclic"],
    note := "Reach15 and PhiAcyclic are fields of PhiAdm. spec_of_phiAdmL drops Reach15 for ≤ 15 blocks (A-reach15-le15)." },
  { id := "phi.default.complete", ir := "phi", dir := "up", kind := "complete",
    statement := ``PhiDefaultComplete, args := "default mode, phiPins",
    neg := some ``phi_default_complete_false,
    alsoBy := [``Search.LibPhi.nand8_not_default_phi, ``Spec.nand8_spec],
    affects := ["NAND2 2x4x3: default Φ 9 vs Spec 8"],
    note := "The 8-block NAND is a Spec member and no default-Φ decoding." },
  { id := "phi.default.optcomplete", ir := "phi", dir := "up", kind := "optComplete",
    statement := ``PhiDefaultOptComplete, args := "default mode, phiPins",
    neg := some ``phi_default_optComplete_false, alsoBy := [``Search.FastS5.nand9_phiOpt_default],
    hypClaims := ["A-compiled-checker"],
    affects := ["NAND2 2x4x3 default Φ 9", "XOR2 2x6x4 default Φ 20", "every default-Φ optimum"],
    note := "Default-Φ lower bounds and optima are model-only." },
  { id := "phi.merged.optcomplete", ir := "phi", dir := "up", kind := "optComplete",
    statement := ``PhiMergedOptComplete, args := "merged mode, phiPins",
    affects := ["merged-Φ lower bounds (e.g. netlist-vocabulary XOR2 14, XNOR2 15)"],
    note := "Open. Representation loss measured (docs/representation_loss.md), no Lean counterexample." },
  { id := "phi.anypins.complete", ir := "phi", dir := "up", kind := "complete",
    statement := ``PhiAnyPinsComplete, args := "anyPins, every mode",
    neg := some ``phi_anyPins_complete_false, alsoBy := [``Spec.mux17_spec_any],
    affects := ["MUX 3x6x4 anyPins 17", "half adder 3x6x4 anyPins 18"],
    note := "Φ levers sit on the horizontal boundary; the 17-block MUX has an interior lever." },
  { id := "cnf.optcomplete", ir := "cnf", dir := "up", kind := "optComplete",
    statement := ``CnfOptComplete, args := "a dump d of the instance",
    alsoBy := [``spec_none_of_cnf],
    affects := ["LRAT lower bounds (XOR2 2x6x4 default 20 by CaDiCaL / L0)"],
    note := "Open; spec_none_of_cnf shows it is what an LRAT refutation needs. Expected false in default mode." },
  { id := "cnf.phi", ir := "cnf", dir := "down", target := "phi", kind := "refutes",
    statement := ``CnfRefutes,
    args := "CNF → Φ (not through World)", thm := some ``cnf_refutes_phiInst,
    alsoBy := [``CnfGround.no_phiInst_of_lrat], spine := false,
    note := "V-CNF: an accepted LRAT refutation refutes the dump's Φ, not Spec." },
  { id := "realizes.contains", ir := "realizes", dir := "up", kind := "contains",
    statement := ``RealizesContains, thm := some ``realizes_contains,
    alsoBy := [``Spec.Spec.realizes] },
  { id := "witness.sound", ir := "witness", dir := "down", kind := "sound",
    statement := ``WitnessSound, thm := some ``witness_sound, alsoBy := [``Spec.specWitOk_sound],
    hypDecls := [``Search.Lib.Periodic] },
  { id := "search-tree.transfer", ir := "search-tree", dir := "up", kind := "refutes",
    statement := ``SearchTreeTransfer, thm := some ``searchTree_transfer,
    alsoBy := [``Spec.spec_none_of_noLayout, ``checkS3_spec, ``checkFast_spec],
    note := "Kernel decide or the compiled checker (A-compiled-checker) runs the tree." },
  { id := "exact-layout.contains", ir := "exact-layout", dir := "up", kind := "contains",
    statement := ``ExactLayoutContains, neg := some ``exactLayout_contains_false,
    alsoBy := [``Search.LibPhi.nand8_not_exact],
    affects := ["NAND2 2x4x3 default Φ 9 (S5 certificate)"] },
  { id := "s5-tree.transfer", ir := "s5-tree", dir := "up", kind := "refutes",
    statement := ``S5TreeTransfer, neg := some ``s5Tree_transfer_false,
    hypClaims := ["A-compiled-checker"],
    affects := ["NAND2 2x4x3 default Φ 9 (S5 certificate)"] },
  { id := "static-bound.projects", ir := "static-bound", dir := "up", kind := "projects",
    statement := ``StaticBoundProjects, thm := some ``staticBound_projects,
    alsoBy := [``Spec.spec_static_bound], note := "Hypothesis 1 ≤ I.n." },
  { id := "classnet-merged.full", ir := "classnet-merged", dir := "up", kind := "transfers",
    statement := ``ClassNetMFullTransfers, args := "full vocabulary, L ≤ 30",
    thm := some ``classNetM_full_transfers, alsoBy := [``Spec.spec_merged_interference_bound],
    hypClaims := ["A-enum-complete", "A-evaluator-classnet"],
    note := "Non-zero outputs. The claims are about the Rust values fed in, not the theorem." },
  { id := "classnet-merged.netlist", ir := "classnet-merged", dir := "up", kind := "transfers",
    statement := ``ClassNetMTransfers, args := "vocab = Rust encode::vocabulary (not in Lean)",
    affects := ["XOR2 2x6x4 merged 14 (full vocabulary gives 12)", "XNOR2 2x6x4 merged 15 (full 13)",
      "GeoCert2 merged bounds"],
    note := "Open." },
  { id := "classnet-default.netlist", ir := "classnet-default", dir := "up", kind := "transfers",
    statement := ``ClassNetDefaultTransfers, args := "vocab inside the netlist vocabulary",
    neg := some ``classNet_default_transfers_false,
    alsoBy := [``Domain.GeoCert.Examples.nand2_default_b9_bound, ``Spec.nand8_spec],
    affects := ["default class bounds: GeoTight*, GeoCert*, XOR2 2x6x4 default ≥ 16"],
    note := "NAND2 2x4x3: class bound 9, Spec member with 8 blocks." },
  { id := "classnet-default.full", ir := "classnet-default", dir := "up", kind := "transfers",
    statement := ``ClassNetDefaultFullTransfers, args := "full vocabulary",
    note := "Open." }]

end RedstoneFormal.IR
