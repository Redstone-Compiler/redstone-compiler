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
* Reverse, default mode: false. `phi_default_complete_false` (the 8-block NAND is a `Spec`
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

end RedstoneFormal.IR
