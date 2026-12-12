import RedstoneFormal.IR.Basic
import RedstoneFormal.SpecWitness
import RedstoneFormal.SearchCheckFastS5

/-!
# IR: exact layouts and S5 search trees (level `world`)

The set: `ExactLayout I w = Realizes I w ∧ DustExact w` (`SearchCheckS5.lean`), the physical
reading of default-mode Φ. S5 trees (`checkS5`, `checkFastS5`) refute it within a budget
(`NoExactLayoutWithin`).

* Bridge `ExactLayout ⊇ Spec`: false (`exactLayout_contains_false`, kernel): the 8-block NAND
  is a `Spec` member and not `DustExact` (`nand8_not_exact`).
* Bridge up to cost (`ContainsUpTo`, what an S5 refutation needs to refute `Spec`): false given
  the compiled `search-check-fast` run of NAND2 2x4x3 at budget 8
  (`exactLayout_containsUpTo_false`; the same fact as a refutation transfer: `s5Tree_transfer_false`).
  S5 trees are a proof format of this set, not a separate IR.
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Search.Lib
open RedstoneFormal.Search.LibPhi RedstoneFormal.Spec

/-- **World → `ExactLayout`.** -/
def ExactLayoutContains : Prop :=
  ∀ (P : PinRule) (I : Instance), Contains P I (Core.ExactLayout I)

/-- **S5 refutation → `Spec` refutation.** -/
def S5TreeTransfer : Prop :=
  ∀ (P : PinRule) (I : Instance) (b : Nat), NoExactLayoutWithin I b → SpecNoneWithin P I b

/-- **`ExactLayout ⊉ Spec`**: the 8-block NAND. -/
theorem exactLayout_contains_false : ¬ ExactLayoutContains :=
  fun h => nand8_not_exact (h phiPins (ttInst nand8Box 2 [7]) _ nand8_spec.1).2

/-- **S5 refutations are no `Spec` refutations**, given the compiled check that refutes exact
NAND2 2x4x3 layouts within 8 blocks (`checkFastS5_sound`): the 8-block NAND is a `Spec` member. -/
theorem s5Tree_transfer_false {bs : ByteArray} {offs : Array Nat} {root threads par : Nat}
    (hchk : FastS5.checkFastS5 ⟨nand8Box, 2, [7].map (SearchTreeFormat.maskFn 2)⟩ 8 bs offs
      root threads par = true) : ¬ S5TreeTransfer := by
  intro h
  have hno := FastS5.checkFastS5_sound hchk
  rw [FastS5.binInst_eq] at hno
  exact h phiPins _ 8 hno ⟨_, nand8_spec.1, Nat.le_of_eq nand8_spec.2⟩

/-- **World → `ExactLayout` up to cost.** -/
def ExactLayoutContainsUpTo : Prop :=
  ∀ (P : PinRule) (I : Instance), ContainsUpTo P I (Core.ExactLayout I)

/-- **`ExactLayout` does not contain `Spec` up to cost**, given the compiled check that
refutes exact NAND2 2x4x3 layouts within 8 blocks: the 8-block NAND has no exact layout of at
most its size. -/
theorem exactLayout_containsUpTo_false {bs : ByteArray} {offs : Array Nat} {root threads par : Nat}
    (hchk : FastS5.checkFastS5 ⟨nand8Box, 2, [7].map (SearchTreeFormat.maskFn 2)⟩ 8 bs offs
      root threads par = true) : ¬ ExactLayoutContainsUpTo := by
  intro h
  have hno := FastS5.checkFastS5_sound hchk
  rw [FastS5.binInst_eq] at hno
  exact (h phiPins _).none (fun ⟨w, ⟨hr, hd⟩, hb⟩ => hno ⟨w, hr, hd, hb⟩)
    ⟨_, nand8_spec.1, Nat.le_of_eq nand8_spec.2⟩

end RedstoneFormal.IR
