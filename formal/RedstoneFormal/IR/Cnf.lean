import RedstoneFormal.IR.Basic
import RedstoneFormal.CnfVocab

/-!
# IR: CNF valuations of a dumped instance (level `above`)

The set: valuations of the final CNF of a Rust dump `d` (`CnfCheckLib.lean`). Its meaning in
Lean is `CnfGround.PhiInst d.inst fl` (default-mode `PhiSol` with the signal vocabulary,
`CnfVocab.lean`); the CNF is used only through LRAT refutations.

* Down (model → `Spec` member): no Lean decoder from valuations to worlds. A SAT model reaches
  `Spec` only after it is re-checked as a witness (`IR.Witness`).
* From `World` (an LRAT refutation is a `Spec` refutation): **open**. The missing piece is
  `CnfOptComplete P I d`; `spec_none_of_cnf` shows it suffices. In the default mode it is
  expected false (World → default Φ is false, `IR.phi_default_complete_false`).
* Not a spine bridge (CNF → Φ, inside the upper levels): `cnf_refutes_phiInst`, a wrapper of
  `CnfGround.no_phiInst_of_lrat` (V-CNF).
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Spec

/-- `cnf-check` accepts the dump, the instance is well formed and mirror-checked, and Lean's
verified LRAT checker accepts a refutation of the final CNF. -/
def CnfRefutes (d : CnfGround.Dump) : Prop :=
  ∃ (finalCnf : Array (List CnfGround.Lit)) (numVars : Nat) (r : CnfGround.Report)
    (proof : Array Std.Tactic.BVDecide.LRAT.IntAction),
    CnfGround.check d finalCnf numVars = .ok r ∧ r.ok = true ∧ d.inst.wf = true ∧
      d.inst.mirrorOk = true ∧
      Std.Tactic.BVDecide.LRAT.check proof (CnfGround.dimacsCnf finalCnf.toList) = true

/-- **World → CNF** (open): every `Spec P I` member is matched by a Kind assignment of the
dump's Φ (`PhiInst`, no optional rule groups) that costs no more. -/
def CnfOptComplete (P : PinRule) (I : Instance) (d : CnfGround.Dump) : Prop :=
  ∀ w, Spec P I w → ∃ κ, CnfGround.PhiInst d.inst CnfGround.flags0 κ ∧
    CnfGround.cost d.inst κ ≤ blocks w I.box.cells

/-- **CNF → Φ** (V-CNF, `CnfGround.no_phiInst_of_lrat`): an accepted refutation leaves no
Kind assignment of the dump's Φ within `max_blocks`. -/
theorem cnf_refutes_phiInst {d : CnfGround.Dump} (h : CnfRefutes d) (fl : PhiMirror.Flags) :
    ¬ ∃ κ, CnfGround.PhiInst d.inst fl κ ∧ CnfGround.Within d.inst κ := by
  obtain ⟨_, _, _, proof, hc, hok, hwf, hm, hl⟩ := h
  exact CnfGround.no_phiInst_of_lrat hc hok hwf hm proof hl fl

/-- **What an LRAT refutation would need to be a `Spec` refutation**: `CnfOptComplete`. -/
theorem spec_none_of_cnf {P : PinRule} {I : Instance} {d : CnfGround.Dump}
    (hc : CnfOptComplete P I d) (h : CnfRefutes d) {b : Nat} (hb : d.inst.maxBlocks = some b) :
    SpecNoneWithin P I b := by
  rintro ⟨w, hw, hwb⟩
  obtain ⟨κ, hκ, hcost⟩ := hc w hw
  exact cnf_refutes_phiInst h CnfGround.flags0
    ⟨κ, hκ, fun b' hb' => by rw [hb] at hb'; cases hb'; omega⟩

end RedstoneFormal.IR
