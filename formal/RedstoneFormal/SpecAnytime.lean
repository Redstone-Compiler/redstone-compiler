import RedstoneFormal.SearchAnytime
import RedstoneFormal.SpecWitness
import RedstoneFormal.SearchTreeFormat

/-!
# Anytime `Spec` intervals (`docs/anytime_bounds.md`)

`SearchAnytime.lean` turns a budget-free search tree into a lower bound `L` on every layout
realizing the S0 instance (`checkMin_sound`). Through `Spec.realizes` (`Spec ⊆ Realizes`)
the same `L` bounds every `Spec P` member, for every pin rule `P`
(`spec_lower_of_checkMin`). A witness accepted by `specWitOk` (`SpecWitness.lean`) is a
`Spec P` member with `U` blocks, so the `Spec` optimum exists and lies in `[L, U]`
(`anytime_interval`).

Examples (kernel `decide`): NAND2 2x4x3 at `L = 8` from the root bound and from a one-split
tree with a refuted and an open leaf, a lemma cited by `ref`, a fully decided `sem` lemma on
the inverter, and the interval `[8, 8]` with the 8-block NAND.
-/

namespace RedstoneFormal.Spec

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain
open RedstoneFormal.Search RedstoneFormal.Search.Core RedstoneFormal.Search.Lib RedstoneFormal.Search.LibPhi
open RedstoneFormal.Search.Anytime

/-! ## `Spec` lower bounds from anytime trees -/

/-- **An anytime value is a `Spec` lower bound** (every pin rule). -/
theorem spec_lower_of_checkMin {I : Instance} {cert : Cert} {L : Nat}
    (h : checkMin I cert = some (.val L)) :
    ∀ (P : PinRule) (w : World), Spec P I w → L ≤ blocks w I.box.cells :=
  fun _ w hw => checkMin_sound h w hw.realizes

/-- The parallel checker (as run by `lake exe anytime-check`). -/
theorem spec_lower_of_checkMinPar {I : Instance} {cert : Cert} {threads par L : Nat}
    (h : checkMinPar I cert threads par = some (.val L)) :
    ∀ (P : PinRule) (w : World), Spec P I w → L ≤ blocks w I.box.cells :=
  fun _ w hw => checkMinPar_sound h w hw.realizes

/-- **Value `∞`**: no `Spec` member exists. -/
theorem spec_none_of_checkMin_top {I : Instance} {cert : Cert}
    (h : checkMin I cert = some .top) : ∀ (P : PinRule) (w : World), ¬ Spec P I w :=
  fun _ w hw => checkMin_top_sound h w hw.realizes

/-! ## The optimum exists below any member -/

/-- **Some member within `U` blocks gives a `Spec` optimum `≤ U`.** -/
theorem specOpt_exists {P : PinRule} {I : Instance} :
    ∀ U, (∃ w, Spec P I w ∧ blocks w I.box.cells ≤ U) → ∃ c, SpecOpt P I c ∧ c ≤ U := by
  intro U
  induction U with
  | zero =>
    intro ⟨w, hw, hb⟩
    exact ⟨0, ⟨⟨w, hw, by omega⟩, fun _ _ => Nat.zero_le _⟩, Nat.le_refl _⟩
  | succ k ih =>
    intro ⟨w, hw, hb⟩
    by_cases hk : ∃ w, Spec P I w ∧ blocks w I.box.cells ≤ k
    · obtain ⟨c, hc, hck⟩ := ih hk
      exact ⟨c, hc, by omega⟩
    · have hlow : ∀ w', Spec P I w' → k + 1 ≤ blocks w' I.box.cells :=
        fun w' hw' => Nat.not_le.1 fun hle => hk ⟨w', hw', hle⟩
      have := hlow w hw
      exact ⟨k + 1, ⟨⟨w, hw, by omega⟩, hlow⟩, Nat.le_refl _⟩

/-! ## The interval -/

/--
**Anytime interval.** An accepted witness with `U` blocks and an accepted anytime tree with
value `L` put the `Spec P` optimum in `[L, U]`: it exists, every member has at least `L`
blocks, and some member has exactly `U`.
-/
theorem anytime_interval {P : PinRule} {I : Instance} {U : Nat} {cells : List (Pos × Nat)}
    {σ : List Nat} {cert : Cert} {L : Nat} (hp : Periodic I)
    (hw : specWitOk P I U cells σ = true) (hc : checkMin I cert = some (.val L)) :
    (∀ w, Spec P I w → L ≤ blocks w I.box.cells) ∧
      (∃ w, Spec P I w ∧ blocks w I.box.cells = U) ∧
      ∃ c, SpecOpt P I c ∧ L ≤ c ∧ c ≤ U := by
  have hlow := spec_lower_of_checkMin hc P
  obtain ⟨hs, hb⟩ := specWitOk_sound hp hw
  obtain ⟨c, hopt, hcU⟩ := specOpt_exists U ⟨_, hs, Nat.le_of_eq hb⟩
  refine ⟨hlow, ⟨_, hs, hb⟩, c, hopt, ?_, hcU⟩
  obtain ⟨⟨w, hwc, hwb⟩, -⟩ := hopt
  rw [← hwb]; exact hlow w hwc

/-- `anytime_interval` for the parallel checker. -/
theorem anytime_interval_par {P : PinRule} {I : Instance} {U : Nat} {cells : List (Pos × Nat)}
    {σ : List Nat} {cert : Cert} {threads par L : Nat} (hp : Periodic I)
    (hw : specWitOk P I U cells σ = true) (hc : checkMinPar I cert threads par = some (.val L)) :
    (∀ w, Spec P I w → L ≤ blocks w I.box.cells) ∧
      (∃ w, Spec P I w ∧ blocks w I.box.cells = U) ∧
      ∃ c, SpecOpt P I c ∧ L ≤ c ∧ c ≤ U := by
  have hlow := spec_lower_of_checkMinPar hc P
  obtain ⟨hs, hb⟩ := specWitOk_sound hp hw
  obtain ⟨c, hopt, hcU⟩ := specOpt_exists U ⟨_, hs, Nat.le_of_eq hb⟩
  refine ⟨hlow, ⟨_, hs, hb⟩, c, hopt, ?_, hcU⟩
  obtain ⟨⟨w, hwc, hwb⟩, -⟩ := hopt
  rw [← hwb]; exact hlow w hwc

/-- **`L = U` closes the optimum.** -/
theorem anytime_specOpt {P : PinRule} {I : Instance} {U : Nat} {cells : List (Pos × Nat)}
    {σ : List Nat} {cert : Cert} (hp : Periodic I)
    (hw : specWitOk P I U cells σ = true) (hc : checkMin I cert = some (.val U)) :
    SpecOpt P I U := by
  obtain ⟨hlow, ⟨w, hs, hb⟩, -⟩ := anytime_interval hp hw hc
  exact specOpt_of_bound hlow hs hb

/-- A witness contradicts the value `∞`. -/
theorem anytime_top_witness_absurd {P : PinRule} {I : Instance} {U : Nat}
    {cells : List (Pos × Nat)} {σ : List Nat} {cert : Cert} (hp : Periodic I)
    (hw : specWitOk P I U cells σ = true) (hc : checkMin I cert = some .top) : False :=
  spec_none_of_checkMin_top hc P _ (specWitOk_sound hp hw).1

/-! ## The instance read by `anytime-check`

The checker parses outputs with `SearchTreeFormat.maskFn` (literal moduli for small `n`); the
instance is `ttInst`, so `Periodic` holds. -/

theorem maskFn_eq_ttFn (n m : Nat) : SearchTreeFormat.maskFn n m = ttFn n m := by
  funext x
  match n with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | 3 => rfl
  | 4 => rfl
  | _ + 5 => rfl

theorem maskInst_eq (bx : Box) (n : Nat) (masks : List Nat) :
    (⟨bx, n, masks.map (SearchTreeFormat.maskFn n)⟩ : Instance) = ttInst bx n masks := by
  simp only [ttInst, Instance.mk.injEq, true_and]
  congr 1
  funext m
  exact maskFn_eq_ttFn n m

/-- **What `lake exe anytime-check` establishes** when it prints `L` and `U`: the interval
for the parsed instance (`ttInst` of the file's box, inputs and output masks). -/
theorem anytime_check_interval {P : PinRule} {bx : Box} {n : Nat} {masks : List Nat} {U : Nat}
    {cells : List (Pos × Nat)} {σ : List Nat} {cert : Cert} {threads par L : Nat}
    (hw : specWitOk P ⟨bx, n, masks.map (SearchTreeFormat.maskFn n)⟩ U cells σ = true)
    (hc : checkMinPar ⟨bx, n, masks.map (SearchTreeFormat.maskFn n)⟩ cert threads par =
      some (.val L)) :
    ∃ c, SpecOpt P (ttInst bx n masks) c ∧ L ≤ c ∧ c ≤ U := by
  rw [maskInst_eq] at hw hc
  exact (anytime_interval_par (ttInst_periodic _ _ _) hw hc).2.2

/-! ## Examples (kernel evaluation) -/

/-- NAND2 in the 2x4x3 box. -/
def nandI : Instance := ttInst nand8Box 2 [7]

/-- The root as one open leaf: `lb` of the empty assignment is 8 (the static bound). -/
theorem nand_anytime_root : checkMin nandI ⟨6, #[], .lb⟩ = some (.val 8) := by decide +kernel

/-- One split: dust at the floor corner `(0, 0, 0)` has nothing to stand on (`dead`, value
`∞`); the rest is an open leaf with claimed value 8. The root value is 8. -/
def nandSplit : AT := .split ⟨0, 0, 0⟩ 4 .dead (.bound 8)

theorem nand_anytime_split : checkMin nandI ⟨6, #[], nandSplit⟩ = some (.val 8) := by
  decide +kernel

/-- A lemma (the root assignment, value 8) cited by the root. -/
theorem nand_anytime_ref :
    checkMin nandI ⟨6, #[((baseList nand8Box), .val 8, .lb)], .split ⟨1, 1, 1⟩ 2 (.ref 0) (.mref 0)⟩ =
      some (.val 8) := by
  decide +kernel

/-- A claim above the bound is rejected. -/
theorem nand_anytime_reject : checkMin nandI ⟨6, #[], .bound 9⟩ = none := by decide +kernel

/-- With fuel 0 the quota and static parts are weak: the root bound is 5. -/
theorem nand_anytime_fuel0 : checkMin nandI ⟨0, #[], .lb⟩ = some (.val 5) := by decide +kernel

/-- A `cap` keeps an expanded node at its parent's bound: the root `lb` 8 over a split. -/
theorem nand_anytime_cap : checkMin nandI ⟨6, #[], .cap 8 [] nandSplit⟩ = some (.val 8) := by
  decide +kernel

/-- A `cap` above the current `lb` is rejected (fuel 0: `lb` is 5). -/
theorem nand_anytime_cap_reject : checkMin nandI ⟨0, #[], .cap 6 [] .lb⟩ = none := by
  decide +kernel

/-- **NAND2 2x4x3: every `Spec` member has at least 8 blocks** (from the one-split tree). -/
theorem nand_anytime_lower (P : PinRule) (w : World) (h : Spec P nandI w) :
    8 ≤ blocks w nand8Box.cells :=
  spec_lower_of_checkMin nand_anytime_split P w h

/-- **NAND2 2x4x3: the anytime interval `[8, 8]`** with the 8-block NAND. -/
theorem nand_anytime_interval :
    ∃ c, SpecOpt phiPins nandI c ∧ 8 ≤ c ∧ c ≤ 8 :=
  (anytime_interval (ttInst_periodic _ _ _) nand8_specWit nand_anytime_split).2.2

theorem nand_anytime_specOpt : SpecOpt phiPins nandI 8 :=
  anytime_specOpt (ttInst_periodic _ _ _) nand8_specWit nand_anytime_split

/-- The inverter: the complete torch-free assignment `copy132` (S3) is a lemma of value `∞`
(fully decided `sem` leaf); the root is the open bound 3. -/
theorem inverter_anytime_sem :
    checkMin inverter132 ⟨6, #[(copy132, .top, .sem [])], .lb⟩ = some (.val 3) := by
  decide +kernel

end RedstoneFormal.Spec
