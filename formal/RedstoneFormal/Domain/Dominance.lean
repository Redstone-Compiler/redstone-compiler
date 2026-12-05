import RedstoneFormal.Domain.Locality
import RedstoneFormal.Domain.Monotone

/-!
# Domain theory: optimality-preserving (dominance) constraints

Track T3 of the fast-optimum work, recorded in `docs/exact_dominance.md`.

The solution-preserving clauses proved so far (C12, C17, C18, region cuts)
keep *every* layout. A dominance constraint may drop layouts, as long as every
dropped layout is matched by a kept one that costs no more. Then the fewest
blocks and every "no layout within `k` blocks" proof stay the same
(`OptPreserving.budget`), which is all an optimality proof needs.

**Layer (A), abstract.** No physics; `S` is any set of layouts, `cost` any
`Nat` cost.

* `OptPreserving S R cost`: every `x ∈ S` is dominated by some `y ∈ S ∩ R`.
* `OptPreserving.of_descent`: a measure that strictly decreases along a
  cost-non-increasing map out of every violation is enough.
* `OptPreserving.trans`: constraints compose when the second is
  optimality-preserving *on the layouts the first keeps*.
* `lex_leader_preserving`: for any finite family of maps that keep `S` and do
  not raise the cost (mirrors, input swaps, a group or not), keeping only the
  layouts whose key is ≤ the key of each image preserves the optimum. With an
  invariant side constraint `A` (`lex_leader_on`) the same holds on `S ∩ A`.
* `lexLe_iff_code_le`: the solver's chained lex comparison of two bit lists
  (the mirror rule's `Same[g,i]` chain) is `≤` on their binary values
  (`code`, the torch-bound encoding), which makes the key a `Nat`.

**Layer (B), physical semantics S0.**

* `settled_comp_iff`: a step-preserving relabelling of positions
  (`StepHom`, e.g. a translation `translate v`) maps settled states to
  settled states and back: S0 has no preferred origin.
* `Mirror.settled_mirror_iff`: the east–west mirror image of a world (every
  torch, lever and repeater turned accordingly) has exactly the mirrored settled
  states; `Mirror.implementsAll_mirror` carries an implemented function across.
* `isolated_solid_settled_iff`: a cell `c` whose six neighbours are all air or
  solid can be switched between air and solid without changing any settled
  state. So a layout with an isolated solid has a cheaper layout with the same
  behaviour (`implementsAll_remove_isolated_solid`).

What is *not* proved here is that the Exact model Φ (the set `S` the solver
searches) is closed under these maps; that is checked by exhaustive
enumeration in small boxes (`dominance.rs` tests) and stated as an assumption
in the document.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

/-! ## Layer (A): dominance in the abstract -/

section Abstract

variable {α : Type}

/-- `R` keeps the optimum of `S`: every layout of `S` is dominated (no higher cost)
by a layout of `S` that satisfies `R`. -/
def OptPreserving (S R : α → Prop) (cost : α → Nat) : Prop :=
  ∀ x, S x → ∃ y, S y ∧ R y ∧ cost y ≤ cost x

/-- What an optimality proof needs: a budget is feasible with `R` iff it is without. -/
theorem OptPreserving.budget {S R : α → Prop} {cost : α → Nat} (h : OptPreserving S R cost)
    (k : Nat) : (∃ x, S x ∧ cost x ≤ k) ↔ (∃ x, (S x ∧ R x) ∧ cost x ≤ k) := by
  constructor
  · rintro ⟨x, hx, hk⟩
    obtain ⟨y, hy, hr, hc⟩ := h x hx
    exact ⟨y, ⟨hy, hr⟩, Nat.le_trans hc hk⟩
  · rintro ⟨x, ⟨hx, _⟩, hk⟩
    exact ⟨x, hx, hk⟩

/-- The minimum is the same: a layout of least cost in `S ∩ R` is least in `S`. -/
theorem OptPreserving.min_eq {S R : α → Prop} {cost : α → Nat} (h : OptPreserving S R cost)
    {x : α} (_hx : S x ∧ R x) (hmin : ∀ y, S y ∧ R y → cost x ≤ cost y) :
    ∀ y, S y → cost x ≤ cost y := by
  intro y hy
  obtain ⟨z, hz, hr, hc⟩ := h y hy
  exact Nat.le_trans (hmin z ⟨hz, hr⟩) hc

theorem OptPreserving.refl (S : α → Prop) (cost : α → Nat) :
    OptPreserving S (fun _ => True) cost :=
  fun x hx => ⟨x, hx, trivial, Nat.le_refl _⟩

/-- **Descent.** If every violation of `R` in `S` maps to a layout of `S` with no
higher cost and a smaller measure, `R` keeps the optimum. -/
theorem OptPreserving.of_descent {S R : α → Prop} {cost : α → Nat} (μ : α → Nat)
    (h : ∀ x, S x → ¬ R x → ∃ y, S y ∧ cost y ≤ cost x ∧ μ y < μ x) :
    OptPreserving S R cost := by
  suffices H : ∀ n x, μ x < n → S x → ∃ y, S y ∧ R y ∧ cost y ≤ cost x from
    fun x hx => H (μ x + 1) x (Nat.lt_succ_self _) hx
  intro n
  induction n with
  | zero => intro x hlt; exact absurd hlt (Nat.not_lt_zero _)
  | succ n ih =>
    intro x hlt hx
    by_cases hr : R x
    · exact ⟨x, hx, hr, Nat.le_refl _⟩
    · obtain ⟨y, hy, hc, hμ⟩ := h x hx hr
      obtain ⟨z, hz, hrz, hcz⟩ := ih y (by omega) hy
      exact ⟨z, hz, hrz, Nat.le_trans hcz hc⟩

/-- **Strict improvement.** A violation that always has a strictly cheaper layout in
`S` is never optimal; the cost itself is the measure. -/
theorem OptPreserving.of_strict {S R : α → Prop} {cost : α → Nat}
    (h : ∀ x, S x → ¬ R x → ∃ y, S y ∧ cost y < cost x) : OptPreserving S R cost :=
  OptPreserving.of_descent cost fun x hx hr =>
    let ⟨y, hy, hc⟩ := h x hx hr
    ⟨y, hy, Nat.le_of_lt hc, hc⟩

/-- **Composition.** `R₁` then `R₂`, where `R₂` need only keep the optimum among the
layouts `R₁` keeps. -/
theorem OptPreserving.trans {S R₁ R₂ : α → Prop} {cost : α → Nat}
    (h₁ : OptPreserving S R₁ cost) (h₂ : OptPreserving (fun x => S x ∧ R₁ x) R₂ cost) :
    OptPreserving S (fun x => R₁ x ∧ R₂ x) cost := by
  intro x hx
  obtain ⟨y, hy, hr₁, hc⟩ := h₁ x hx
  obtain ⟨z, ⟨hz, hz₁⟩, hz₂, hcz⟩ := h₂ y ⟨hy, hr₁⟩
  exact ⟨z, hz, ⟨hz₁, hz₂⟩, Nat.le_trans hcz hc⟩

/-- A weaker constraint keeps the optimum when a stronger one does. -/
theorem OptPreserving.weaken {S R R' : α → Prop} {cost : α → Nat}
    (h : OptPreserving S R cost) (hw : ∀ x, S x → R x → R' x) : OptPreserving S R' cost :=
  fun x hx =>
    let ⟨y, hy, hr, hc⟩ := h x hx
    ⟨y, hy, hw y hy hr, hc⟩

/-- **Lex-leader.** Maps `gs` that keep `S` and do not raise the cost; keep only the
layouts whose key `K` is at most the key of every image. No group structure is
needed: a violation has an image with a smaller key, and keys are `Nat`. -/
theorem lex_leader_preserving {S : α → Prop} {cost : α → Nat} (K : α → Nat)
    (gs : List (α → α)) (hS : ∀ g ∈ gs, ∀ x, S x → S (g x))
    (hc : ∀ g ∈ gs, ∀ x, cost (g x) ≤ cost x) :
    OptPreserving S (fun x => ∀ g ∈ gs, K x ≤ K (g x)) cost := by
  apply OptPreserving.of_descent K
  intro x hx hr
  have : ∃ g ∈ gs, ¬ K x ≤ K (g x) := by
    apply Classical.byContradiction
    intro hno
    exact hr fun g hg => Classical.byContradiction fun hk => hno ⟨g, hg, hk⟩
  obtain ⟨g, hg, hk⟩ := this
  exact ⟨g x, hS g hg x hx, hc g hg x, Nat.lt_of_not_le hk⟩

/-- Lex-leader on top of a side constraint `A` that the maps keep (an anchor that is
mirror invariant, say): it composes with `A` by `OptPreserving.trans`. -/
theorem lex_leader_on {S A : α → Prop} {cost : α → Nat} (K : α → Nat)
    (gs : List (α → α)) (hS : ∀ g ∈ gs, ∀ x, S x → A x → S (g x) ∧ A (g x))
    (hc : ∀ g ∈ gs, ∀ x, cost (g x) ≤ cost x) :
    OptPreserving (fun x => S x ∧ A x) (fun x => ∀ g ∈ gs, K x ≤ K (g x)) cost :=
  lex_leader_preserving K gs (fun g hg x hx => hS g hg x hx.1 hx.2) hc

/-- Only part of the lex-leader conditions (a sub-list of maps, or a weaker
comparison per map) is again optimality-preserving: e.g. the mirror rule
compares only torch positions, and the input-swap rule only lever positions. -/
theorem lex_leader_partial {S : α → Prop} {cost : α → Nat} (K : α → Nat)
    (gs : List (α → α)) (hS : ∀ g ∈ gs, ∀ x, S x → S (g x))
    (hc : ∀ g ∈ gs, ∀ x, cost (g x) ≤ cost x) (R : α → Prop)
    (hw : ∀ x, (∀ g ∈ gs, K x ≤ K (g x)) → R x) : OptPreserving S R cost :=
  (lex_leader_preserving K gs hS hc).weaken fun x _ h => hw x h

/-- **The placer's composition** (D1, then D2, then the lex-leader rules). Assumptions,
each about the searched set `S` (for Φ they are measured, not proved):
* removing what violates `D1` gives a strictly cheaper layout of `S` (isolated solids);
* a layout satisfying `D1` but violating `D2` shifts to a layout of `S` with the same
  cost, a smaller position measure `μ`, still satisfying `D1`;
* every map in `gs` (mirrors, input swaps) keeps `S`, `D1`, `D2` and the cost.
Then `D1 ∧ D2 ∧ lex-leader` keeps the optimum, so the three families and any
weakening of the lex-leader (`lex_leader_partial`) may be added together. -/
theorem dominance_pipeline {S D1 D2 : α → Prop} {cost : α → Nat}
    (rem : α → α) (hrem : ∀ x, S x → ¬ D1 x → S (rem x) ∧ cost (rem x) < cost x)
    (sh : α → α) (μ : α → Nat)
    (hsh : ∀ x, S x → D1 x → ¬ D2 x → S (sh x) ∧ D1 (sh x) ∧ cost (sh x) ≤ cost x ∧ μ (sh x) < μ x)
    (K : α → Nat) (gs : List (α → α))
    (hg : ∀ g ∈ gs, ∀ x, S x → D1 x → D2 x → S (g x) ∧ D1 (g x) ∧ D2 (g x))
    (hc : ∀ g ∈ gs, ∀ x, cost (g x) ≤ cost x) :
    OptPreserving S (fun x => D1 x ∧ D2 x ∧ ∀ g ∈ gs, K x ≤ K (g x)) cost := by
  have h1 : OptPreserving S D1 cost :=
    OptPreserving.of_strict fun x hx hr => ⟨rem x, (hrem x hx hr).1, (hrem x hx hr).2⟩
  have h2 : OptPreserving (fun x => S x ∧ D1 x) D2 cost :=
    OptPreserving.of_descent μ fun x hx hr =>
      let ⟨a, b, c, d⟩ := hsh x hx.1 hx.2 hr
      ⟨sh x, ⟨a, b⟩, c, d⟩
  have h3 : OptPreserving (fun x => (S x ∧ D1 x) ∧ D2 x) (fun x => ∀ g ∈ gs, K x ≤ K (g x)) cost :=
    lex_leader_preserving K gs
      (fun g hgs x hx => let ⟨a, b, c⟩ := hg g hgs x hx.1.1 hx.1.2 hx.2; ⟨⟨a, b⟩, c⟩) hc
  have h12 := h1.trans h2
  have h123 : OptPreserving S (fun x => (D1 x ∧ D2 x) ∧ ∀ g ∈ gs, K x ≤ K (g x)) cost :=
    h12.trans (fun x hx =>
      let ⟨y, ⟨⟨hy, hy1⟩, hy2⟩, hk, hc⟩ := h3 x ⟨⟨hx.1, hx.2.1⟩, hx.2.2⟩
      ⟨y, ⟨hy, hy1, hy2⟩, hk, hc⟩)
  exact h123.weaken fun x _ h => ⟨h.1.1, h.1.2, h.2⟩

end Abstract

/-! ### Lexicographic comparison as the solver encodes it -/

section Lex

/-- The mirror rule's chain: `Same₀`, `Same ∧ x → y`, `Same ∧ (x ↔ y) → Same'`. The
first differing position must have `x = 0`, `y = 1`. -/
def lexLe : List Bool → List Bool → Bool
  | x :: xs, y :: ys => (!x || y) && ((x != y) || lexLe xs ys)
  | _, _ => true

/-- Binary value, the first bit the most significant (as `code` in `TorchBound.lean`). -/
def bin : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 2 ^ bs.length else 0) + bin bs

theorem bin_lt : ∀ bs : List Bool, bin bs < 2 ^ bs.length
  | [] => by simp [bin]
  | b :: bs => by
    have := bin_lt bs
    simp only [bin, List.length_cons, Nat.pow_succ]
    split <;> omega

/-- The chained comparison is `≤` on binary values (lists of equal length). -/
theorem lexLe_iff_bin_le : ∀ xs ys : List Bool, xs.length = ys.length →
    (lexLe xs ys = true ↔ bin xs ≤ bin ys)
  | [], [], _ => by simp [lexLe, bin]
  | x :: xs, y :: ys, h => by
    have hl : xs.length = ys.length := by simpa using h
    have ih := lexLe_iff_bin_le xs ys hl
    have hx := bin_lt xs
    have hy := bin_lt ys
    rw [hl] at hx
    cases x <;> cases y <;> simp [lexLe, bin, ih, hl] <;> omega

end Lex

/-! ## Layer (B): the physical semantics S0 -/

/-! ### Relabelling positions: translations -/

/-- A map of positions that commutes with every step: a translation. -/
def StepHom (τ : Pos → Pos) : Prop :=
  ∀ p e, τ (p.step e) = (τ p).step e

/-- Translation by `v`. -/
def translate (v : Pos) (p : Pos) : Pos := ⟨p.x + v.x, p.y + v.y, p.z + v.z⟩

theorem translate_stepHom (v : Pos) : StepHom (translate v) := by
  intro p e
  cases p
  cases e <;> simp [translate, Pos.step] <;> omega

theorem translate_neg (v p : Pos) : translate ⟨-v.x, -v.y, -v.z⟩ (translate v p) = p := by
  simp only [translate]
  cases p
  simp only [Pos.mk.injEq]
  omega

/-- The state seen through `τ` (the world is `w ∘ τ`). -/
def stComp (st : State) (τ : Pos → Pos) : State := ⟨fun p => st.lit (τ p), fun p => st.level (τ p)⟩

theorem stComp_lit (st : State) (τ : Pos → Pos) (p : Pos) : (stComp st τ).lit p = st.lit (τ p) := rfl
theorem stComp_level (st : State) (τ : Pos → Pos) (p : Pos) :
    (stComp st τ).level p = st.level (τ p) := rfl

section Relabel

variable {τ : Pos → Pos} (hτ : StepHom τ) (w : World) (st : State)
include hτ

theorem StepHom.step4 (p : Pos) (d : Dir4) : τ (p.step4 d) = (τ p).step4 d := hτ p d.toDir6

theorem conn_comp (c : Pos) (d : Dir4) : conn (w ∘ τ) c d = conn w (τ c) d := by
  simp only [conn, Function.comp_apply, hτ.step4, hτ _ .up, hτ _ .down]

theorem points_comp (c : Pos) (d : Dir4) : points (w ∘ τ) c d = points w (τ c) d := by
  simp only [points, conn_comp hτ, Function.comp_apply]

theorem dustNeighbors_comp (c : Pos) :
    (dustNeighbors (w ∘ τ) c).map τ = dustNeighbors w (τ c) := by
  unfold dustNeighbors
  have hL : (Dir4.all.flatMap fun d =>
      let n := (τ c).step4 d
      n :: (if (w n).isSolid then (if (w ((τ c).step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])) =
      (Dir4.all.flatMap fun d =>
      let n := c.step4 d
      n :: (if ((w ∘ τ) n).isSolid then (if ((w ∘ τ) (c.step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])).map τ := by
    rw [List.map_flatMap]
    congr 1; funext d
    simp only [Function.comp_apply, List.map_cons, hτ.step4, hτ _ .up]
    cases h1 : (w ((τ c).step4 d)).isSolid <;> cases h2 : (w ((τ c).step .up)).isSolid <;>
      simp [hτ.step4, hτ _ .up, hτ _ .down]
  rw [hL, List.filter_map]
  rfl

theorem strongPowered_comp (b : Pos) :
    strongPowered (w ∘ τ) (stComp st τ) b = strongPowered w st (τ b) := by
  simp only [strongPowered, Function.comp_apply, stComp_lit, hτ.step4, hτ _ .down, hτ _]

theorem dustPowered_comp (b : Pos) :
    dustPowered (w ∘ τ) (stComp st τ) b = dustPowered w st (τ b) := by
  have h3 : Dir4.all.any (fun d => points (w ∘ τ) (b.step4 d) d.opposite &&
        decide ((stComp st τ).level (b.step4 d) > 0)) =
      Dir4.all.any (fun d => points w ((τ b).step4 d) d.opposite &&
        decide (st.level ((τ b).step4 d) > 0)) :=
    any_congr' (fun d _ => by rw [points_comp hτ, stComp_level, hτ.step4])
  simp only [dustPowered]
  rw [h3]
  simp only [Function.comp_apply, stComp_level, hτ _ .up]

theorem blockPowered_comp (b : Pos) :
    blockPowered (w ∘ τ) (stComp st τ) b = blockPowered w st (τ b) := by
  simp only [blockPowered, strongPowered_comp hτ, dustPowered_comp hτ]

theorem drivesDust_comp (c : Pos) (e : Dir6) :
    drivesDust (w ∘ τ) (stComp st τ) c e = drivesDust w st (τ c) e := by
  unfold drivesDust
  simp only [Function.comp_apply, stComp_lit, hτ c e]
  split
  · rfl
  · rfl
  · rfl
  · rw [← hτ c e]; exact strongPowered_comp hτ w st (c.step e)
  · rfl

theorem dustTarget_comp (c : Pos) :
    dustTarget (w ∘ τ) (stComp st τ) c = dustTarget w st (τ c) := by
  have hd : Dir6.all.any (drivesDust (w ∘ τ) (stComp st τ) c) = Dir6.all.any (drivesDust w st (τ c)) :=
    any_congr' (fun e _ => drivesDust_comp hτ w st c e)
  simp only [dustTarget, hd]
  rw [← dustNeighbors_comp hτ, List.foldl_map]
  rfl

theorem repeaterInput_comp (r : Pos) (d : Dir4) :
    repeaterInput (w ∘ τ) (stComp st τ) r d = repeaterInput w st (τ r) d := by
  unfold repeaterInput
  simp only [Function.comp_apply, stComp_lit, stComp_level, hτ.step4]
  split
  · rfl
  · rfl
  · rfl
  · rfl
  · rw [← hτ.step4]; exact blockPowered_comp hτ w st (r.step4 d)
  · rfl

theorem cellSettled_comp (input : Pos → Bool) (p : Pos) :
    cellSettled (w ∘ τ) (stComp st τ) (fun q => input (τ q)) p = cellSettled w st input (τ p) := by
  unfold cellSettled
  simp only [Function.comp_apply, stComp_lit, stComp_level]
  split
  · rfl
  · next a _ => rw [blockPowered_comp hτ, hτ]
  · next d _ => rw [repeaterInput_comp hτ]
  · rw [dustTarget_comp hτ]
  · rfl

/-- **Translation invariance.** For a surjective step-preserving relabelling (any
translation), the relabelled world's settled states are the relabelled settled
states. -/
theorem settled_comp_iff (hs : Function.Surjective τ) (input : Pos → Bool) :
    Settled (w ∘ τ) (stComp st τ) (fun q => input (τ q)) ↔ Settled w st input := by
  constructor
  · intro h p
    obtain ⟨q, rfl⟩ := hs p
    rw [← cellSettled_comp hτ]
    exact h q
  · intro h p
    rw [cellSettled_comp hτ]
    exact h (τ p)

end Relabel

theorem translate_surjective (v : Pos) : Function.Surjective (translate v) :=
  fun p => ⟨translate ⟨-v.x, -v.y, -v.z⟩ p, by
    simp only [translate]; cases p; simp only [Pos.mk.injEq]; omega⟩

/-- A translated world implements the same function, read through the translation. -/
theorem implementsAll_translate {X : Type} (v : Pos) {w : World} {enc : X → Pos → Bool}
    {obs : State → Bool} {f : X → Bool} (h : ImplementsAll w enc obs f) :
    ImplementsAll (w ∘ translate v) (fun x q => enc x (translate v q))
      (fun st => obs (stComp st (translate ⟨-v.x, -v.y, -v.z⟩))) f := by
  have hτ := translate_stepHom v
  have hs := translate_surjective v
  have back : ∀ st : State, stComp (stComp st (translate ⟨-v.x, -v.y, -v.z⟩)) (translate v) = st := by
    intro st
    cases st
    simp only [stComp, translate_neg]
  have fwd : ∀ st : State, stComp (stComp st (translate v)) (translate ⟨-v.x, -v.y, -v.z⟩) = st := by
    intro st
    have hneg : ∀ p, translate v (translate ⟨-v.x, -v.y, -v.z⟩ p) = p := by
      intro p; simp only [translate]; cases p; simp only [Pos.mk.injEq]; omega
    cases st
    simp only [stComp, hneg]
  intro x
  obtain ⟨⟨s, hs0⟩, hall⟩ := h x
  refine ⟨⟨stComp s (translate v), (settled_comp_iff hτ w s hs (enc x)).2 hs0⟩, ?_⟩
  intro st hst
  have hst' : Settled w (stComp st (translate ⟨-v.x, -v.y, -v.z⟩)) (enc x) := by
    rw [← settled_comp_iff hτ w _ hs (enc x), back]
    exact hst
  exact hall _ hst'

/-! ### The east–west mirror

`Mirror.mw w` is `w` seen in the mirror `x ↦ -x`: every torch, lever and repeater
has east and west swapped. The placer's mirror lex-leader rule keeps one of each
mirror pair; with `lex_leader_preserving` this shows the S0 side of that rule. -/

namespace Mirror

/-- East and west swapped. -/
def f4 : Dir4 → Dir4
  | .east => .west
  | .west => .east
  | d => d

def f6 : Dir6 → Dir6
  | .east => .west
  | .west => .east
  | e => e

def fA : Attach → Attach
  | .floor => .floor
  | .wall d => .wall (f4 d)

def fB : Block → Block
  | .torch a => .torch (fA a)
  | .repeater d => .repeater (f4 d)
  | .switch a => .switch (fA a)
  | b => b

/-- The mirror `x ↦ -x`. -/
def refl (p : Pos) : Pos := ⟨-p.x, p.y, p.z⟩

/-- The mirrored world. -/
def mw (w : World) : World := fun p => fB (w (refl p))

theorem refl_refl (p : Pos) : refl (refl p) = p := by
  cases p; simp [refl]

theorem refl_step (p : Pos) (e : Dir6) : refl (p.step e) = (refl p).step (f6 e) := by
  cases p; cases e <;> simp [refl, Pos.step, f6] <;> omega

theorem f4_toDir6 (d : Dir4) : (f4 d).toDir6 = f6 d.toDir6 := by cases d <;> rfl

theorem refl_step4 (p : Pos) (d : Dir4) : refl (p.step4 d) = (refl p).step4 (f4 d) := by
  simp only [Pos.step4, refl_step, f4_toDir6]

theorem f4_f4 (d : Dir4) : f4 (f4 d) = d := by cases d <;> rfl
theorem f6_f6 (e : Dir6) : f6 (f6 e) = e := by cases e <;> rfl
theorem fA_fA (a : Attach) : fA (fA a) = a := by
  cases a with
  | floor => rfl
  | wall d => cases d <;> rfl
theorem f4_opposite (d : Dir4) : f4 d.opposite = (f4 d).opposite := by cases d <;> rfl
theorem f6_opposite (e : Dir6) : f6 e.opposite = (f6 e).opposite := by cases e <;> rfl
theorem fA_dir (a : Attach) : (fA a).dir = f6 a.dir := by
  cases a with
  | floor => rfl
  | wall d => cases d <;> rfl

theorem isDust_fB (b : Block) : (fB b).isDust = b.isDust := by cases b <;> rfl
theorem isSolid_fB (b : Block) : (fB b).isSolid = b.isSolid := by cases b <;> rfl
theorem isTorch_fB (b : Block) : (fB b).isTorch = b.isTorch := by cases b <;> rfl
theorem sticks_fB (b : Block) : (fB b).sticks = b.sticks := by cases b <;> rfl
theorem repeaterOnAxis_fB (d : Dir4) (b : Block) :
    (fB b).repeaterOnAxis d = b.repeaterOnAxis (f4 d) := by
  rcases b with _|_|_|(_|e)|e|(_|e) <;> (try cases e) <;> cases d <;> decide
theorem fB_beq_repeater (b : Block) (d : Dir4) :
    (fB b == .repeater d) = (b == .repeater (f4 d)) := by
  rcases b with _|_|_|(_|e)|e|(_|e) <;> (try cases e) <;> cases d <;> decide
theorem fB_beq_switch (b : Block) (a : Attach) :
    (fB b == .switch a) = (b == .switch (fA a)) := by
  rcases b with _|_|_|(_|e)|e|(_|e) <;> rcases a with _|d <;> (try cases e) <;> (try cases d) <;>
    decide

theorem any4 (g : Dir4 → Bool) : Dir4.all.any (fun d => g (f4 d)) = Dir4.all.any g := by
  simp only [Dir4.all, List.any_cons, List.any_nil, f4, Bool.or_false]
  cases g .east <;> cases g .west <;> simp

theorem any6 (g : Dir6 → Bool) : Dir6.all.any (fun e => g (f6 e)) = Dir6.all.any g := by
  simp only [Dir6.all, List.any_cons, List.any_nil, f6, Bool.or_false]
  cases g .east <;> cases g .west <;> simp

theorem anyA (g : Attach → Bool) : Attach.all.any (fun a => g (fA a)) = Attach.all.any g := by
  simp only [Attach.all, Dir4.all, List.map_cons, List.map_nil, List.any_cons, List.any_nil, fA, f4,
    Bool.or_false]
  cases g (.wall .east) <;> cases g (.wall .west) <;> simp


section Physics

variable (w : World) (st : State)

theorem mw_apply (p : Pos) : mw w p = fB (w (refl p)) := rfl

theorem f6_up : f6 .up = .up := rfl
theorem f6_down : f6 .down = .down := rfl

theorem conn_mirror (c : Pos) (d : Dir4) : conn (mw w) c d = conn w (refl c) (f4 d) := by
  simp only [conn, mw_apply, refl_step4, refl_step, f6_up, f6_down, isDust_fB, sticks_fB,
    repeaterOnAxis_fB, isSolid_fB]

theorem points_mirror (c : Pos) (d : Dir4) : points (mw w) c d = points w (refl c) (f4 d) := by
  simp only [points, conn_mirror, mw_apply, isDust_fB]
  cases d <;> simp [Dir4.perp, f4, Bool.and_comm]

theorem strongPowered_mirror (b : Pos) :
    strongPowered (mw w) (stComp st refl) b = strongPowered w st (refl b) := by
  have h1 : Dir4.all.any (fun d => mw w (b.step4 d) == .repeater d && (stComp st refl).lit (b.step4 d)) =
      Dir4.all.any (fun d => w ((refl b).step4 d) == .repeater d && st.lit ((refl b).step4 d)) := by
    rw [← any4]
    refine any_congr' (fun d _ => ?_)
    rw [mw_apply, stComp_lit, refl_step4, fB_beq_repeater, f4_f4]
  have h2 : Attach.all.any (fun a => mw w (b.step a.dir.opposite) == .switch a &&
        (stComp st refl).lit (b.step a.dir.opposite)) =
      Attach.all.any (fun a => w ((refl b).step a.dir.opposite) == .switch a &&
        st.lit ((refl b).step a.dir.opposite)) := by
    rw [← anyA]
    refine any_congr' (fun a _ => ?_)
    rw [mw_apply, stComp_lit, refl_step, fB_beq_switch, fA_dir, f6_opposite, f6_f6, fA_fA]
  simp only [strongPowered]
  rw [h1, h2]
  simp only [mw_apply, stComp_lit, refl_step, f6_down, isSolid_fB, isTorch_fB]

theorem dustPowered_mirror (b : Pos) :
    dustPowered (mw w) (stComp st refl) b = dustPowered w st (refl b) := by
  have h3 : Dir4.all.any (fun d => points (mw w) (b.step4 d) d.opposite &&
        decide ((stComp st refl).level (b.step4 d) > 0)) =
      Dir4.all.any (fun d => points w ((refl b).step4 d) d.opposite &&
        decide (st.level ((refl b).step4 d) > 0)) := by
    rw [← any4]
    refine any_congr' (fun d _ => ?_)
    rw [points_mirror, stComp_level, refl_step4, f4_opposite, f4_f4]
  simp only [dustPowered]
  rw [h3]
  simp only [mw_apply, stComp_level, refl_step, f6_up, isSolid_fB, isDust_fB]

theorem blockPowered_mirror (b : Pos) :
    blockPowered (mw w) (stComp st refl) b = blockPowered w st (refl b) := by
  simp only [blockPowered, strongPowered_mirror, dustPowered_mirror]

theorem drivesDust_mirror (c : Pos) (e : Dir6) :
    drivesDust (mw w) (stComp st refl) c e = drivesDust w st (refl c) (f6 e) := by
  unfold drivesDust
  simp only [mw_apply, stComp_lit, refl_step]
  cases h : w ((refl c).step (f6 e)) with
  | air => rfl
  | solid => simp only [fB]; rw [← refl_step]; exact strongPowered_mirror w st (c.step e)
  | dust => rfl
  | torch a =>
    simp only [fB, fA_dir]
    rcases a with _|d <;> (try cases d) <;> cases e <;> rfl
  | repeater d => simp only [fB]; cases d <;> cases e <;> rfl
  | switch a => rfl

theorem all4_perm : (Dir4.all.map f4).Perm Dir4.all := by
  simp only [Dir4.all, List.map_cons, List.map_nil, f4]
  exact List.Perm.swap _ _ _

theorem dustNeighbors_mirror (c : Pos) :
    ((dustNeighbors (mw w) c).map refl).Perm (dustNeighbors w (refl c)) := by
  unfold dustNeighbors
  let F : Dir4 → List Pos := fun d =>
      let n := (refl c).step4 d
      n :: (if (w n).isSolid then (if (w ((refl c).step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])
  have hL : (Dir4.all.flatMap fun d =>
      let n := c.step4 d
      n :: (if ((mw w) n).isSolid then (if ((mw w) (c.step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])).map refl = (Dir4.all.map f4).flatMap F := by
    rw [List.map_flatMap, List.flatMap_map]
    congr 1; funext d
    simp only [F, mw_apply, List.map_cons, refl_step4, refl_step, f6_up, isSolid_fB]
    cases h1 : (w ((refl c).step4 (f4 d))).isSolid <;> cases h2 : (w ((refl c).step .up)).isSolid <;>
      simp [refl_step4, refl_step, f6_up, f6_down]
  have hf : ∀ l : List Pos, (l.filter (fun p => (mw w p).isDust)).map refl =
      (l.map refl).filter (fun p => (w p).isDust) := by
    intro l
    rw [List.filter_map]
    congr 1
    apply List.filter_congr
    intro p _
    simp only [Function.comp_apply, mw_apply, isDust_fB]
  rw [hf, hL]
  exact ((all4_perm).flatMap_right F).filter _

theorem foldl_max_perm {l₁ l₂ : List Pos} (g : Pos → Nat) (h : l₁.Perm l₂) :
    l₁.foldl (fun m n => max m (g n)) 0 = l₂.foldl (fun m n => max m (g n)) 0 :=
  h.foldl_eq' (fun x _ y _ z => by
    show max (max z (g x)) (g y) = max (max z (g y)) (g x)
    omega) 0

theorem dustTarget_mirror (c : Pos) :
    dustTarget (mw w) (stComp st refl) c = dustTarget w st (refl c) := by
  have hd : Dir6.all.any (drivesDust (mw w) (stComp st refl) c) =
      Dir6.all.any (drivesDust w st (refl c)) := by
    rw [← any6 (drivesDust w st (refl c))]
    exact any_congr' (fun e _ => drivesDust_mirror w st c e)
  simp only [dustTarget, hd]
  have hfold : (dustNeighbors (mw w) c).foldl (fun m n => max m ((stComp st refl).level n - 1)) 0 =
      ((dustNeighbors (mw w) c).map refl).foldl (fun m n => max m (st.level n - 1)) 0 := by
    rw [List.foldl_map]; rfl
  rw [hfold, foldl_max_perm (fun n => st.level n - 1) (dustNeighbors_mirror w c)]

theorem repeaterInput_mirror (r : Pos) (d : Dir4) :
    repeaterInput (mw w) (stComp st refl) r d = repeaterInput w st (refl r) (f4 d) := by
  unfold repeaterInput
  simp only [mw_apply, stComp_lit, stComp_level, refl_step4]
  cases h : w ((refl r).step4 (f4 d)) with
  | air => rfl
  | solid => simp only [fB]; rw [← refl_step4]; exact blockPowered_mirror w st (r.step4 d)
  | dust => rfl
  | torch a => rfl
  | repeater e => simp only [fB]; cases e <;> cases d <;> rfl
  | switch a => rfl

theorem cellSettled_mirror (input : Pos → Bool) (p : Pos) :
    cellSettled (mw w) (stComp st refl) (fun q => input (refl q)) p =
      cellSettled w st input (refl p) := by
  unfold cellSettled
  simp only [mw_apply, stComp_lit, stComp_level]
  cases h : w (refl p) with
  | air => rfl
  | solid => rfl
  | dust => simp only [fB]; rw [dustTarget_mirror]
  | torch a =>
    simp only [fB]
    rw [blockPowered_mirror, refl_step, fA_dir, f6_f6]
  | repeater d =>
    simp only [fB]
    rw [repeaterInput_mirror, f4_f4]
  | switch a => rfl

/-- **Mirror invariance of S0.** The `x ↦ -x` mirror image of a world (east and west
swapped in every torch, lever and repeater) has exactly the mirrored settled states. -/
theorem settled_mirror_iff (input : Pos → Bool) :
    Settled (mw w) (stComp st refl) (fun q => input (refl q)) ↔ Settled w st input := by
  constructor
  · intro h p
    rw [← refl_refl p, ← cellSettled_mirror]
    exact h (refl p)
  · intro h p
    rw [cellSettled_mirror]
    exact h (refl p)

end Physics

theorem stComp_refl_refl (st : State) : stComp (stComp st refl) refl = st := by
  cases st
  simp only [stComp, refl_refl]

/-- A mirrored world implements the same function, levers and reading mirrored. -/
theorem implementsAll_mirror {X : Type} {w : World} {enc : X → Pos → Bool}
    {obs : State → Bool} {f : X → Bool} (h : ImplementsAll w enc obs f) :
    ImplementsAll (mw w) (fun x q => enc x (refl q)) (fun st => obs (stComp st refl)) f := by
  intro x
  obtain ⟨⟨s, hs0⟩, hall⟩ := h x
  refine ⟨⟨stComp s refl, (settled_mirror_iff w s (enc x)).2 hs0⟩, ?_⟩
  intro st hst
  have hst' : Settled w (stComp st refl) (enc x) := by
    rw [← settled_mirror_iff w _ (enc x), stComp_refl_refl]
    exact hst
  exact hall _ hst'

end Mirror

/-! ### Swapping inputs -/

/-- **Input relabelling.** Relabelling the input cases by `π` (swapping which lever is
`a` and which is `b`) leaves a world implementing `f ∘ π`; for a function invariant
under `π` (a symmetric function and an input swap) that is `f` itself. Rule D3 needs
the Φ side as well (a netlist automorphism, checked in Rust), which is not here. -/
theorem implementsAll_relabel {X : Type} {w : World} {enc : X → Pos → Bool}
    {obs : State → Bool} {f : X → Bool} (π : X → X) (h : ImplementsAll w enc obs f) :
    ImplementsAll w (fun x => enc (π x)) obs (fun x => f (π x)) :=
  fun x => h (π x)

theorem implementsAll_swap_symmetric {X : Type} {w : World} {enc : X → Pos → Bool}
    {obs : State → Bool} {f : X → Bool} (π : X → X) (hf : ∀ x, f (π x) = f x)
    (h : ImplementsAll w enc obs f) : ImplementsAll w (fun x => enc (π x)) obs f := by
  have := implementsAll_relabel π h
  simpa only [hf] using this

/-! ### Unread and isolated solid blocks -/

section Unread

/-- `w` and `w'` differ at most at `c`, which is air or solid in both, and nothing
reads `c`: no dust next to it, no torch hangs on it, no repeater takes its input
from it. Other components may sit next to `c` (a torch beside or below it, a
repeater facing into it, a lever anywhere). -/
structure UnreadSwap (c : Pos) (w w' : World) : Prop where
  off : ∀ q, q ≠ c → w q = w' q
  here : (w c = .air ∨ w c = .solid) ∧ (w' c = .air ∨ w' c = .solid)
  noDust : ∀ e, (w (c.step e)).isDust = false
  noTorch : ∀ p a, w p = .torch a → p.step a.dir ≠ c
  noRepeater : ∀ r d, w r = .repeater d → r.step4 d ≠ c

theorem Pos.step_opposite (p : Pos) (e : Dir6) : (p.step e).step e.opposite = p := by
  cases p; cases e <;> simp [Pos.step, Dir6.opposite]

variable {c : Pos} {w w' : World} (h : UnreadSwap c w w') (st : State)
include h

/-- Air and solid look the same to every test except `isSolid`. -/
theorem UnreadSwap.kind (P : Block → Bool) (hP : P .air = P .solid) (q : Pos) :
    P (w q) = P (w' q) := by
  by_cases hq : q = c
  · subst hq
    rcases h.here with ⟨h1 | h1, h2 | h2⟩ <;> simp [h1, h2, hP]
  · rw [h.off q hq]

/-- Dust is never next to `c`. -/
theorem UnreadSwap.far {q : Pos} (hq : (w q).isDust = true) (e : Dir6) : q.step e ≠ c := by
  intro hqe
  have := h.noDust e.opposite
  rw [← hqe, Pos.step_opposite, hq] at this
  exact Bool.noConfusion this

theorem UnreadSwap.ne {q : Pos} (hq : w q ≠ .air ∧ w q ≠ .solid) : q ≠ c := by
  intro hqc
  rcases h.here.1 with h1 | h1
  · exact hq.1 (hqc ▸ h1)
  · exact hq.2 (hqc ▸ h1)

theorem conn_iso (q : Pos) (d : Dir4) : conn w q d = conn w' q d := by
  have hd := h.kind Block.isDust rfl
  by_cases hq : (w q).isDust = true
  · have h1 := h.off _ (h.far hq d.toDir6)
    have h2 := h.off _ (h.far hq .up)
    simp only [conn, Pos.step4, h1, h2, hd]
  · simp only [conn, hd q] at hq ⊢
    simp [hq]

theorem points_iso (q : Pos) (d : Dir4) : points w q d = points w' q d := by
  simp only [points, conn_iso h, h.kind Block.isDust rfl]

theorem strongPowered_iso {b : Pos} (hb : b ≠ c) :
    strongPowered w st b = strongPowered w' st b := by
  have h3 : Dir4.all.any (fun d => w (b.step4 d) == .repeater d && st.lit (b.step4 d)) =
      Dir4.all.any (fun d => w' (b.step4 d) == .repeater d && st.lit (b.step4 d)) :=
    any_congr' (fun d _ => by rw [h.kind (· == .repeater d) rfl])
  have h4 : Attach.all.any (fun a =>
        w (b.step a.dir.opposite) == .switch a && st.lit (b.step a.dir.opposite)) =
      Attach.all.any (fun a =>
        w' (b.step a.dir.opposite) == .switch a && st.lit (b.step a.dir.opposite)) :=
    any_congr' (fun a _ => by rw [h.kind (· == .switch a) rfl])
  simp only [strongPowered, h.off b hb, h.kind Block.isTorch rfl, h3, h4]

theorem dustPowered_iso {b : Pos} (hb : b ≠ c) :
    dustPowered w st b = dustPowered w' st b := by
  have h3 : Dir4.all.any (fun d => points w (b.step4 d) d.opposite &&
        decide (st.level (b.step4 d) > 0)) =
      Dir4.all.any (fun d => points w' (b.step4 d) d.opposite &&
        decide (st.level (b.step4 d) > 0)) :=
    any_congr' (fun d _ => by rw [points_iso h])
  simp only [dustPowered, h.off b hb, h.kind Block.isDust rfl, h3]

theorem blockPowered_iso {b : Pos} (hb : b ≠ c) :
    blockPowered w st b = blockPowered w' st b := by
  simp only [blockPowered, strongPowered_iso h st hb, dustPowered_iso h st hb]

theorem dustNeighbors_iso {q : Pos} (hq : (w q).isDust = true) :
    dustNeighbors w q = dustNeighbors w' q := by
  unfold dustNeighbors
  have hf : (Dir4.all.flatMap fun d =>
      let n := q.step4 d
      n :: (if (w n).isSolid then (if (w (q.step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])) =
      (Dir4.all.flatMap fun d =>
      let n := q.step4 d
      n :: (if (w' n).isSolid then (if (w' (q.step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])) := by
    congr 1; funext d
    have e1 : w (q.step4 d) = w' (q.step4 d) := h.off _ (h.far hq d.toDir6)
    have e2 : w (q.step .up) = w' (q.step .up) := h.off _ (h.far hq .up)
    simp only [e1, e2]
  rw [hf]
  apply List.filter_congr
  intro p _
  exact h.kind Block.isDust rfl p

theorem drivesDust_iso {q : Pos} (hq : (w q).isDust = true) (e : Dir6) :
    drivesDust w st q e = drivesDust w' st q e := by
  have hn := h.far hq e
  unfold drivesDust
  simp only
  rw [h.off _ hn]
  split
  · rfl
  · rfl
  · rfl
  · exact strongPowered_iso h st hn
  · rfl

theorem dustTarget_iso {q : Pos} (hq : (w q).isDust = true) :
    dustTarget w st q = dustTarget w' st q := by
  have hd : Dir6.all.any (drivesDust w st q) = Dir6.all.any (drivesDust w' st q) :=
    any_congr' (fun e _ => drivesDust_iso h st hq e)
  simp only [dustTarget, hd, dustNeighbors_iso h hq]

theorem repeaterInput_iso {r : Pos} {d : Dir4} (hr : w r = .repeater d) :
    repeaterInput w st r d = repeaterInput w' st r d := by
  have hn := h.noRepeater r d hr
  unfold repeaterInput
  simp only
  rw [h.off _ hn]
  split
  · rfl
  · rfl
  · rfl
  · rfl
  · exact blockPowered_iso h st hn
  · rfl

theorem cellSettled_iso (input : Pos → Bool) (p : Pos) :
    cellSettled w st input p = cellSettled w' st input p := by
  by_cases hp : w p = .air ∨ w p = .solid
  · have hp' : w' p = .air ∨ w' p = .solid := by
      by_cases hpc : p = c
      · subst hpc; exact h.here.2
      · rw [← h.off p hpc]; exact hp
    rcases hp with h1 | h1 <;> rcases hp' with h2 | h2 <;> simp [cellSettled, h1, h2]
  · have hc : w p ≠ .air ∧ w p ≠ .solid := ⟨fun e => hp (Or.inl e), fun e => hp (Or.inr e)⟩
    have hpc := h.ne hc
    unfold cellSettled
    rw [← h.off p hpc]
    split
    · rfl
    · next a ht => rw [blockPowered_iso h st (h.noTorch p a ht)]
    · next d hr => rw [repeaterInput_iso h st hr]
    · next hd => rw [dustTarget_iso h st (by rw [hd]; rfl)]
    · rfl

/-- **Unread solids are inert.** Switching an unread cell between air and solid
changes no settled state. -/
theorem unread_solid_settled_iff (input : Pos → Bool) :
    Settled w st input ↔ Settled w' st input := by
  constructor
  · intro hs p; rw [← cellSettled_iso h]; exact hs p
  · intro hs p; rw [cellSettled_iso h]; exact hs p

end Unread

/-- `w` and `w'` differ at most at `c`, which is air or solid in both, and every
neighbour of `c` is air or solid (rule D1). -/
structure IsolatedSwap (c : Pos) (w w' : World) : Prop where
  off : ∀ q, q ≠ c → w q = w' q
  here : (w c = .air ∨ w c = .solid) ∧ (w' c = .air ∨ w' c = .solid)
  around : ∀ e, w (c.step e) = .air ∨ w (c.step e) = .solid

/-- An isolated cell is unread: every reader of a cell is next to it. -/
theorem IsolatedSwap.unread {c : Pos} {w w' : World} (h : IsolatedSwap c w w') :
    UnreadSwap c w w' where
  off := h.off
  here := h.here
  noDust e := by rcases h.around e with h1 | h1 <;> rw [h1] <;> rfl
  noTorch p a hp hpc := by
    have := h.around a.dir.opposite
    rw [← hpc, Pos.step_opposite, hp] at this
    rcases this with h1 | h1 <;> exact Block.noConfusion h1
  noRepeater r d hr hrc := by
    have := h.around d.toDir6.opposite
    rw [← hrc, Pos.step4, Pos.step_opposite, hr] at this
    rcases this with h1 | h1 <;> exact Block.noConfusion h1

/-- **Isolated solids are inert** (rule D1). -/
theorem isolated_solid_settled_iff {c : Pos} {w w' : World} (h : IsolatedSwap c w w')
    (st : State) (input : Pos → Bool) : Settled w st input ↔ Settled w' st input :=
  unread_solid_settled_iff h.unread st input

/-- A world implements the same function with an unread solid removed (or added). -/
theorem implementsAll_remove_unread_solid {X : Type} {c : Pos} {w w' : World}
    (h : UnreadSwap c w w') {enc : X → Pos → Bool} {obs : State → Bool} {f : X → Bool} :
    ImplementsAll w enc obs f ↔ ImplementsAll w' enc obs f := by
  unfold ImplementsAll
  simp only [unread_solid_settled_iff h]

theorem implementsAll_remove_isolated_solid {X : Type} {c : Pos} {w w' : World}
    (h : IsolatedSwap c w w') {enc : X → Pos → Bool} {obs : State → Bool} {f : X → Bool} :
    ImplementsAll w enc obs f ↔ ImplementsAll w' enc obs f :=
  implementsAll_remove_unread_solid h.unread

/-- The swap with `w' = w` updated to air at `c`. -/
def removeAt (w : World) (c : Pos) : World := fun q => if q = c then .air else w q

theorem isolatedSwap_removeAt {c : Pos} {w : World} (hc : w c = .solid)
    (around : ∀ e, w (c.step e) = .air ∨ w (c.step e) = .solid) :
    IsolatedSwap c w (removeAt w c) where
  off q hq := by simp [removeAt, hq]
  here := ⟨Or.inr hc, Or.inl (by simp [removeAt])⟩
  around := around

/-! ## Physical counterexamples: what the isolated-solid rule must not claim -/

namespace DominanceExamples

/-- A solid *next to* dust is not inert: under dust it is the dust's support, and
above dust it cuts a stair. Here dust `d` sits on block `b`; the solid `s` above
dust `e` (beside `b`) cuts the stair from `e` up to `d`, so `e` at level 0 is
settled; with `s` removed `e` reads `d` and must be at 14. So the
neighbourhood condition of `IsolatedSwap` cannot drop dust neighbours. -/
def d : Pos := ⟨0, 0, 1⟩
def b : Pos := ⟨0, 0, 0⟩
def s : Pos := ⟨1, 0, 1⟩
def e : Pos := ⟨1, 0, 0⟩

def w : World := fun q =>
  if q = d then .dust else if q = b then .solid else if q = s then .solid
  else if q = e then .dust else .air

def st : State := ⟨fun _ => false, fun q => if q = d then 15 else 0⟩

/-- With the solid, `e` at 0 is settled (no connection to `d`). -/
theorem e_settled_with_solid : cellSettled w st (fun _ => true) e = true := by decide

/-- Without it, the same state is not settled at `e`: `e` now reads `d`. -/
theorem e_unsettled_without_solid : cellSettled (removeAt w s) st (fun _ => true) e = false := by
  decide

end DominanceExamples

end RedstoneFormal.Domain
