import RedstoneFormal.Spec

/-!
# The IR spine: vocabulary (`docs/ir_hierarchy.md`)

Every representation (IR) of a layout sits at one of three levels around the hub `World`
(`Spec P I`, the reference problem of `Spec.lean`):

* `above`: finer than a world (Φ kind assignments, CNF valuations). Used for upper bounds.
  The bridge goes **down**: a solution decodes to a `Spec` member with the same block count
  (`Sound`). The reverse (`Complete`, `OptComplete`) is what a lower bound proved on the IR
  would need to become a `Spec` bound.
* `world`: sets of worlds (search trees are proof formats of these sets). The bridge is
  containment (`Contains`), or containment up to cost (`ContainsUpTo`): every `Spec` member is
  matched by a member of the set that is no larger, so refuting the set refutes `Spec`.
* `below`: coarser than a world (class networks, count summaries). Used for lower bounds.
  The bridge comes **from** `World`: a bound valid on every object of the IR is a `Spec`
  lower bound (`Transfers`, `TransfersUpTo`, `LowerBound`); the projection form `Projects`
  implies it.

Bridges only connect an IR with `World`; there are no lateral bridges. The statements here
are plain `Prop`s parametrised by the IR's set, so a bridge can be proved, refuted, or left
open by name. No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Spec

/-- Where an IR sits relative to `World`. -/
inductive Level where
  | above
  | world
  | below
  deriving Repr, DecidableEq, Inhabited

def Level.toString : Level → String
  | .above => "above"
  | .world => "world"
  | .below => "below"

section Statements

variable {X Y : Type} (P : PinRule) (I : Instance)

/-- **Upper IR, downward bridge.** Every solution decodes to a `Spec` member with the same
block count. -/
def Sound (sol : X → Prop) (dec : X → World) (cost : X → Nat) : Prop :=
  ∀ x, sol x → Spec P I (dec x) ∧ blocks (dec x) I.box.cells = cost x

/-- **Upper IR, reverse direction.** Every `Spec` member is the decoding of a solution. -/
def Complete (sol : X → Prop) (dec : X → World) : Prop :=
  ∀ w, Spec P I w → ∃ x, sol x ∧ dec x = w

/-- **Upper IR, reverse direction up to cost.** Every `Spec` member is matched by a solution
that is no more expensive. This is what a lower bound proved on the IR needs. -/
def OptComplete (sol : X → Prop) (cost : X → Nat) : Prop :=
  ∀ w, Spec P I w → ∃ x, sol x ∧ cost x ≤ blocks w I.box.cells

/-- **World-level set, bridge.** The set contains every `Spec` member. -/
def Contains (S : World → Prop) : Prop :=
  ∀ w, Spec P I w → S w

/-- **World-level set, bridge up to cost.** Every `Spec` member is matched by a member of the
set with at most as many blocks. This is what a refutation of the set within a budget needs. -/
def ContainsUpTo (S : World → Prop) : Prop :=
  ∀ w, Spec P I w → ∃ w', S w' ∧ blocks w' I.box.cells ≤ blocks w I.box.cells

/-- `L` is a `Spec` lower bound. -/
def LowerBound (L : Nat) : Prop :=
  ∀ w, Spec P I w → L ≤ blocks w I.box.cells

/-- **Lower IR, projection form.** Every `Spec` member projects to a valid object of cost at
most its block count. -/
def Projects (valid : Y → Prop) (cost : Y → Nat) : Prop :=
  ∀ w, Spec P I w → ∃ y, valid y ∧ cost y ≤ blocks w I.box.cells

/-- **Lower IR, transfer form.** A bound valid on every valid object is a `Spec` lower bound. -/
def Transfers (valid : Y → Prop) (cost : Y → Nat) : Prop :=
  ∀ L, (∀ y, valid y → L ≤ cost y) → LowerBound P I L

/-- `Transfers` for bounds up to `cap`. -/
def TransfersUpTo (valid : Y → Prop) (cost : Y → Nat) (cap : Nat) : Prop :=
  ∀ L, L ≤ cap → (∀ y, valid y → L ≤ cost y) → LowerBound P I L

end Statements

section Facts

variable {X Y : Type} {P : PinRule} {I : Instance}

/-- A sound solution is a `Spec` upper bound. -/
theorem Sound.upper {sol : X → Prop} {dec : X → World} {cost : X → Nat}
    (h : Sound P I sol dec cost) {x : X} (hx : sol x) :
    ∃ w, Spec P I w ∧ blocks w I.box.cells = cost x :=
  ⟨dec x, h x hx⟩

/-- Soundness and completeness give completeness up to cost (with equal cost). -/
theorem Sound.optComplete {sol : X → Prop} {dec : X → World} {cost : X → Nat}
    (hs : Sound P I sol dec cost) (hc : Complete P I sol dec) : OptComplete P I sol cost := by
  intro w hw
  obtain ⟨x, hx, rfl⟩ := hc w hw
  exact ⟨x, hx, Nat.le_of_eq (hs x hx).2.symm⟩

/-- **A lower bound on an upper IR is a `Spec` lower bound only through `OptComplete`.** -/
theorem OptComplete.lower {sol : X → Prop} {cost : X → Nat} (h : OptComplete P I sol cost)
    {L : Nat} (hL : ∀ x, sol x → L ≤ cost x) : LowerBound P I L := by
  intro w hw
  obtain ⟨x, hx, hc⟩ := h w hw
  exact Nat.le_trans (hL x hx) hc

/-- Refuting a set that contains `Spec` refutes `Spec`. -/
theorem Contains.none {S : World → Prop} (h : Contains P I S) {b : Nat}
    (hno : ¬ ∃ w, S w ∧ blocks w I.box.cells ≤ b) : SpecNoneWithin P I b :=
  fun ⟨w, hw, hb⟩ => hno ⟨w, h w hw, hb⟩

/-- Containment gives containment up to cost. -/
theorem Contains.upTo {S : World → Prop} (h : Contains P I S) : ContainsUpTo P I S :=
  fun w hw => ⟨w, h w hw, Nat.le_refl _⟩

/-- Refuting a set that contains `Spec` up to cost refutes `Spec`. -/
theorem ContainsUpTo.none {S : World → Prop} (h : ContainsUpTo P I S) {b : Nat}
    (hno : ¬ ∃ w, S w ∧ blocks w I.box.cells ≤ b) : SpecNoneWithin P I b := by
  rintro ⟨w, hw, hb⟩
  obtain ⟨w', hs, hle⟩ := h w hw
  exact hno ⟨w', hs, Nat.le_trans hle hb⟩

/-- The projection form implies the transfer form. -/
theorem Projects.transfers {valid : Y → Prop} {cost : Y → Nat} (h : Projects P I valid cost) :
    Transfers P I valid cost := by
  intro L hL w hw
  obtain ⟨y, hy, hc⟩ := h w hw
  exact Nat.le_trans (hL y hy) hc

theorem Transfers.upTo {valid : Y → Prop} {cost : Y → Nat} (h : Transfers P I valid cost)
    (cap : Nat) : TransfersUpTo P I valid cost cap :=
  fun L _ hL => h L hL

/-- A `Spec` member below `L` refutes `LowerBound L`. -/
theorem not_lowerBound {w : World} (hw : Spec P I w) {L : Nat} (hlt : blocks w I.box.cells < L) :
    ¬ LowerBound P I L :=
  fun h => Nat.lt_irrefl _ (Nat.lt_of_lt_of_le hlt (h w hw))

end Facts

end RedstoneFormal.IR
