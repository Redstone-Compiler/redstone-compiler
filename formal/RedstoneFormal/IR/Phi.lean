import RedstoneFormal.IR.Basic
import RedstoneFormal.SpecWitness
import RedstoneFormal.SearchCheckFastS5

/-!
# IR: Φ kind assignments (level `above`)

The set: `PhiAdm m cfg fl bx n masks κ` (`TreeLibraryPhi.lean`), a free-pin `PhiSol` with the
G1 hypotheses `Reach15` and `PhiAcyclic` as fields; decoding `decode κ`, cost `phiBlocks bx κ`.

* Bridge (down, proved): `phi_sound`, a wrapper of `Spec.spec_of_phiAdm`. Hypothesis `ModeOK m`;
  `Reach15` and `PhiAcyclic` are inside `PhiAdm` (claims `A-reach15`, `A-gate-acyclic`).
  Variant without `Reach15` for at most 15 blocks: `Spec.spec_of_phiAdmL`.
* The reverse bridges are stated for the solver's set `PhiSolver` (`PhiSol` with `PhiObs` and no
  given cells, without the G1 proof hypotheses `Reach15` and `PhiAcyclic`):
  `phiSolver_default_complete_false` (kernel), `phiSolver_default_optComplete_false` (needs the
  compiled `search-check-fast` run, `cfgDefault` with the timing rules on),
  `phiSolver_anyPins_complete_false`; merged mode up to cost is open (`PhiSolverMergedOptComplete`).
  The `PhiAdm` versions below are kept and labelled as such.
* Reverse over `PhiAdm`, default mode: false. `phi_default_complete_false` (the 8-block NAND is a `Spec`
  member and no default-Φ decoding, kernel) and `phi_default_optComplete_false` (no default-Φ
  solution of NAND2 2x4x3 has 8 blocks; needs the compiled `search-check-fast` run).
* Reverse, merged mode with `phiPins`: open (`PhiMergedOptComplete`).
* Reverse with `anyPins`, either mode: false (`phi_anyPins_complete_false`, the 17-block MUX
  has an interior lever).
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Lib RedstoneFormal.Search.LibPhi RedstoneFormal.Spec
open RedstoneFormal.Domain.SurvivorWitness

/-- **Φ → World.** Every free-pin Φ solution (mode with `ModeOK`) decodes to a `Spec phiPins`
member with the same block count. -/
def PhiSound : Prop :=
  ∀ m, ModeOK m → ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    Sound phiPins (ttInst bx n masks) (PhiAdm m cfg fl bx n masks) decode (phiBlocks bx)

/-- **World → default Φ** (decoding). -/
def PhiDefaultComplete : Prop :=
  ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    Complete phiPins (ttInst bx n masks) (PhiAdm Mode.formula cfg fl bx n masks) decode

/-- **World → default Φ** up to cost: what makes a default-Φ optimum a `Spec` optimum. -/
def PhiDefaultOptComplete : Prop :=
  ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    OptComplete phiPins (ttInst bx n masks) (PhiAdm Mode.formula cfg fl bx n masks) (phiBlocks bx)

/-- **World → merged Φ** up to cost (open). -/
def PhiMergedOptComplete : Prop :=
  ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    OptComplete phiPins (ttInst bx n masks) (PhiAdm Mode.mergedDust cfg fl bx n masks) (phiBlocks bx)

/-- **World (`anyPins`) → Φ** in a given mode (decoding). -/
def PhiAnyPinsComplete (m : Mode) : Prop :=
  ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    Complete anyPins (ttInst bx n masks) (PhiAdm m cfg fl bx n masks) decode

/-- **Bridge Φ → World** (`Spec.spec_of_phiAdm`). -/
theorem phi_sound : PhiSound :=
  fun _ hm _ _ _ _ _ _ h => spec_of_phiAdm hm h

/-- **World → default Φ is false**: the 8-block NAND is a `Spec` member that no default-Φ
solution decodes to (`nand8_not_default_phi`). -/
theorem phi_default_complete_false : ¬ PhiDefaultComplete := by
  intro h
  obtain ⟨κ, hκ, hd⟩ := h cfgDefault ⟨false, false, false⟩ nand8Box 2 [7] _ nand8_spec.1
  exact nand8_not_default_phi hd hκ

/-- **World → default Φ is false up to cost too**, given the compiled `search-check-fast`
run that refutes exact layouts of NAND2 2x4x3 within 8 blocks (`nand9_phiOpt_default`):
every default-Φ solution has at least 9 blocks, the 8-block NAND is a `Spec` member. -/
theorem phi_default_optComplete_false {bs : ByteArray} {offs : Array Nat} {root threads par : Nat}
    (hchk : Search.FastS5.checkFastS5 ⟨nand8Box, 2, [7].map (SearchTreeFormat.maskFn 2)⟩ 8 bs offs
      root threads par = true) : ¬ PhiDefaultOptComplete := by
  intro h
  let fl : PhiMirror.Flags := ⟨false, false, false⟩
  have hopt := Search.FastS5.nand9_phiOpt_default hchk fl
  obtain ⟨κ, hκ, hc⟩ := h cfgDefault fl nand8Box 2 [7] _ nand8_spec.1
  have h9 := hopt.2 κ hκ
  change _ ≤ blocks nand8World nand8Box.cells at hc
  have h8 := nand8_spec.2
  omega

/-- **World (`anyPins`) → Φ is false in every mode**: the 17-block MUX is an `anyPins`
member whose lever `(1, 3, 1)` is off the horizontal boundary (`interior_lever_not_phi`). -/
theorem phi_anyPins_complete_false (m : Mode) : ¬ PhiAnyPinsComplete m := by
  intro h
  obtain ⟨κ, ⟨pw, J, hs, -⟩, hd⟩ := h cfgDefault ⟨false, false, false⟩ box364 3 [202] _ mux17_spec_any.1
  have hp : decode κ ⟨1, 3, 1⟩ = .switch (.wall .west) := by rw [hd]; decide +kernel
  have hb : hBoundary box364 ⟨1, 3, 1⟩ = false := by decide
  exact interior_lever_not_phi hp (fun hb' => by
    rw [← hBoundary_iff] at hb'; simp only [box364] at hb hb'; rw [hb] at hb'; cases hb') hs

/-! ## The reverse bridges over the solver's set -/

/-- **The solver's Φ set**: a free-pin `PhiSol` with the `Observe` clause and no given cells.
Unlike `PhiAdm` it does not contain the G1 proof hypotheses `Reach15` and `PhiAcyclic`. -/
def PhiSolver (m : Mode) (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat)
    (masks : List Nat) (κ : Pos → Kind Nat) : Prop :=
  ∃ pw J, PhiMirror.PhiSol m cfg fl (ttPins bx n masks) κ pw J ∧ PhiObs (ttPins bx n masks) κ pw ∧
    ∀ c, ¬ J.given c

/-- **World → solver Φ, default mode** (decoding). -/
def PhiSolverDefaultComplete : Prop :=
  ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    Complete phiPins (ttInst bx n masks) (PhiSolver Mode.formula cfg fl bx n masks) decode

/-- **World → solver Φ, default mode, up to cost.** -/
def PhiSolverDefaultOptComplete : Prop :=
  ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    OptComplete phiPins (ttInst bx n masks) (PhiSolver Mode.formula cfg fl bx n masks) (phiBlocks bx)

/-- **World → solver Φ, merged mode, up to cost** (open). -/
def PhiSolverMergedOptComplete : Prop :=
  ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    OptComplete phiPins (ttInst bx n masks) (PhiSolver Mode.mergedDust cfg fl bx n masks) (phiBlocks bx)

/-- **World (`anyPins`) → solver Φ** in a given mode (decoding). -/
def PhiSolverAnyPinsComplete (m : Mode) : Prop :=
  ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (bx : Box) (n : Nat) (masks : List Nat),
    Complete anyPins (ttInst bx n masks) (PhiSolver m cfg fl bx n masks) decode

/-- No optional rule groups. -/
def flags0' : PhiMirror.Flags := ⟨false, false, false⟩

/-- Rust's default flags with the timing rules on. -/
def flagsTiming : PhiMirror.Flags := ⟨true, false, false⟩

theorem reachConfig_default (fl : PhiMirror.Flags) : ReachConfig Mode.formula cfgDefault fl :=
  Or.inr ⟨rfl, by show 0 < 24 ∧ false = false; decide⟩

/-- A solver solution with an acyclicity witness and at most 15 blocks in a ranked default
configuration is a `PhiAdm` solution (`phiAdm_of_L`). -/
theorem phiAdm_of_solver {fl : PhiMirror.Flags} {bx : Box} {n : Nat} {masks : List Nat}
    {κ : Pos → Kind Nat} (h : PhiSolver Mode.formula cfgDefault fl bx n masks κ)
    (hac : PhiAcyclic cfgDefault fl (decode κ)) (hb : phiBlocks bx κ ≤ 15) :
    PhiAdm Mode.formula cfgDefault fl bx n masks κ := by
  obtain ⟨pw, J, hs, hobs, hg⟩ := h
  exact phiAdm_of_L (reachConfig_default fl) ⟨pw, J, hs, hobs, hg, hac⟩ hb

/-- **World → solver Φ (default mode) is false**: no solver solution (default order
configuration, any flags) decodes to the 8-block NAND. Its world is gate-acyclic and has 8 ≤ 15
blocks, so such a solution would be a `PhiAdm` solution (`nand8_not_default_phi`). -/
theorem phiSolver_default_complete_false : ¬ PhiSolverDefaultComplete := by
  intro h
  obtain ⟨κ, hκ, hd⟩ := h cfgDefault flags0' nand8Box 2 [7] _ nand8_spec.1
  have hb : phiBlocks nand8Box κ ≤ 15 := by
    have h8 := nand8_spec.2
    rw [← blocks_eq_phiBlocks, hd]
    change blocks nand8World nand8Box.cells ≤ 15
    omega
  have hac : PhiAcyclic cfgDefault flags0' (decode κ) := Or.inr (by rw [hd]; exact nand8_spec.1.acyclic)
  exact nand8_not_default_phi hd (phiAdm_of_solver hκ hac hb)

/-- **World → solver Φ (default mode) is false up to cost**, given the compiled
`search-check-fast` run for NAND2 2x4x3 at budget 8: with the timing rules on (`flagsTiming`,
stages on in `cfgDefault`) every solver solution is acyclic, so one with at most 8 blocks would
be a `PhiAdm` solution below the default-Φ optimum 9 (`nand9_phiOpt_default`). -/
theorem phiSolver_default_optComplete_false {bs : ByteArray} {offs : Array Nat} {root threads par : Nat}
    (hchk : Search.FastS5.checkFastS5 ⟨nand8Box, 2, [7].map (SearchTreeFormat.maskFn 2)⟩ 8 bs offs
      root threads par = true) : ¬ PhiSolverDefaultOptComplete := by
  intro h
  have hopt := Search.FastS5.nand9_phiOpt_default hchk flagsTiming
  obtain ⟨κ, hκ, hc⟩ := h cfgDefault flagsTiming nand8Box 2 [7] _ nand8_spec.1
  change _ ≤ blocks nand8World nand8Box.cells at hc
  have h8 := nand8_spec.2
  have hac : PhiAcyclic cfgDefault flagsTiming (decode κ) :=
    Or.inl ⟨rfl, by show 0 < 24; decide⟩
  have h9 := hopt.2 κ (phiAdm_of_solver hκ hac (by omega))
  omega

/-- **World (`anyPins`) → solver Φ is false in every mode** (the 17-block MUX). -/
theorem phiSolver_anyPins_complete_false (m : Mode) : ¬ PhiSolverAnyPinsComplete m := by
  intro h
  obtain ⟨κ, ⟨pw, J, hs, -⟩, hd⟩ := h cfgDefault flags0' box364 3 [202] _ mux17_spec_any.1
  have hp : decode κ ⟨1, 3, 1⟩ = .switch (.wall .west) := by rw [hd]; decide +kernel
  have hb : hBoundary box364 ⟨1, 3, 1⟩ = false := by decide
  exact interior_lever_not_phi hp (fun hb' => by
    rw [← hBoundary_iff] at hb'; simp only [box364] at hb hb'; rw [hb] at hb'; cases hb') hs

end RedstoneFormal.IR
