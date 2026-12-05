import Std.Tactic.BVDecide.LRAT.Checker
import RedstoneFormal.Domain.Dominance

/-!
# Checkable optimality certificates and normalised library keys

Track T5 of the fast-optimum work, recorded in `docs/certified_optimum_library.md`.

**Part 1, UNSAT certificates.** "No layout within `b` blocks" was an UNSAT
answer of CaDiCaL that nobody checked. The placer now writes the CNF it
refutes and an LRAT proof (`exact/certify.rs`); `lake exe lrat-check` runs
Lean's own LRAT checker `Std.Tactic.BVDecide.LRAT.check`, whose soundness
`LRAT.check_sound` is a kernel-checked theorem of the Lean distribution.

* `cnf_unsat_of_check`: an accepted proof means the CNF has no model.
* `no_layout_within_budget`: if every layout of a set `S` within `b` blocks
  gives a model of the CNF (`BudgetFaithful`, **an assumption** about the
  rsdsl grounding, the lazy cuts and the cardinality encoding), an accepted
  proof means every layout of `S` costs more than `b`.
* `optimal_of_certificate`: with a layout of cost `b + 1`, that layout is optimal.

**Part 2, normalisation.** A library keyed by a canonical form of the instance
answers an instance through a symmetry. `SymEquiv S T cost` is a pair of
cost-preserving maps between the layouts of two instances; `optimal_transport`
and `lookup_sound` move an optimum and its certificate across it.

**Part 3, physical instances.** For the box semantics (`PhysSol`: a world that
is air outside a `W × L × H` box and `ImplementsAll` a function), the
east–west mirror inside the box (`mirrorSym`, from `Mirror.implementsAll_mirror`
and `implementsAll_translate`) and an input relabelling (`relabelSym`) are
`SymEquiv`s for every block weight that ignores direction (`boxCost`). So the
*physical* optimum of a box instance is invariant under both normalisations
(`phys_budget_mirror`, `phys_budget_relabel`).

Not proved: that the Exact model Φ (the set the solver searches) is closed
under these maps. `lookup_sound` takes that closure as a hypothesis (`SymEquiv`
on Φ's layout sets); `docs/exact_dominance.md` measures it.
-/

namespace RedstoneFormal.OptCert

open Std.Sat Std.Tactic.BVDecide

/-! ## Part 1: LRAT certificates -/

/-- An accepted LRAT proof means the CNF has no model (Lean's verified checker). -/
theorem cnf_unsat_of_check (proof : Array LRAT.IntAction) (cnf : CNF Nat)
    (h : LRAT.check proof cnf = true) : cnf.Unsat :=
  LRAT.check_sound proof cnf h

section Budget

variable {α : Type}

/-- The encoding assumption: every layout of `S` within `b` gives a model of `cnf`.
This is what the rsdsl grounding, the lazy cuts and the block-count encoding are
trusted to satisfy; it is not proved. -/
def BudgetFaithful (S : α → Prop) (cost : α → Nat) (b : Nat) (cnf : CNF Nat) : Prop :=
  ∀ x, S x → cost x ≤ b → ∃ a : Nat → Bool, cnf.eval a = true

/-- **No layout within the budget.** An accepted proof of a faithful CNF. -/
theorem no_layout_within_budget {S : α → Prop} {cost : α → Nat} {b : Nat} {cnf : CNF Nat}
    (hf : BudgetFaithful S cost b cnf) (proof : Array LRAT.IntAction)
    (h : LRAT.check proof cnf = true) : ∀ x, S x → b < cost x := by
  intro x hx
  refine Nat.lt_of_not_le fun hle => ?_
  obtain ⟨a, ha⟩ := hf x hx hle
  have := cnf_unsat_of_check proof cnf h a
  rw [this] at ha
  exact Bool.false_ne_true ha

/-- A layout of least cost. -/
def IsOptimal (S : α → Prop) (cost : α → Nat) (x : α) : Prop :=
  S x ∧ ∀ y, S y → cost x ≤ cost y

/-- **Certified optimum.** A layout within `b + 1` and a refutation of `b`. -/
theorem optimal_of_certificate {S : α → Prop} {cost : α → Nat} {b : Nat} {cnf : CNF Nat}
    (hf : BudgetFaithful S cost b cnf) (proof : Array LRAT.IntAction)
    (h : LRAT.check proof cnf = true) {w : α} (hw : S w) (hc : cost w ≤ b + 1) :
    IsOptimal S cost w :=
  ⟨hw, fun y hy => Nat.le_trans hc (no_layout_within_budget hf proof h y hy)⟩

end Budget

/-! ## Part 2: symmetries between instances -/

section Symmetry

variable {α : Type}

/-- Cost-preserving maps both ways between the layouts of two instances. -/
structure SymEquiv (S T : α → Prop) (cost : α → Nat) where
  fwd : α → α
  bwd : α → α
  fwd_mem : ∀ x, S x → T (fwd x)
  bwd_mem : ∀ y, T y → S (bwd y)
  fwd_cost : ∀ x, cost (fwd x) = cost x
  bwd_cost : ∀ y, cost (bwd y) = cost y

namespace SymEquiv

variable {S T U : α → Prop} {cost : α → Nat}

def refl (S : α → Prop) (cost : α → Nat) : SymEquiv S S cost :=
  ⟨id, id, fun _ h => h, fun _ h => h, fun _ => rfl, fun _ => rfl⟩

def symm (e : SymEquiv S T cost) : SymEquiv T S cost :=
  ⟨e.bwd, e.fwd, e.bwd_mem, e.fwd_mem, e.bwd_cost, e.fwd_cost⟩

/-- Normalisations compose (an input relabelling, then a mirror). -/
def trans (e : SymEquiv S T cost) (e' : SymEquiv T U cost) : SymEquiv S U cost :=
  ⟨e'.fwd ∘ e.fwd, e.bwd ∘ e'.bwd,
    fun x h => e'.fwd_mem _ (e.fwd_mem x h), fun y h => e.bwd_mem _ (e'.bwd_mem y h),
    fun x => by simp only [Function.comp, e'.fwd_cost, e.fwd_cost],
    fun y => by simp only [Function.comp, e.bwd_cost, e'.bwd_cost]⟩

/-- **Budgets agree.** A layout within `k` exists for one instance iff for the other. -/
theorem budget_iff (e : SymEquiv S T cost) (k : Nat) :
    (∃ x, S x ∧ cost x ≤ k) ↔ (∃ y, T y ∧ cost y ≤ k) :=
  ⟨fun ⟨x, hx, hk⟩ => ⟨e.fwd x, e.fwd_mem x hx, by rw [e.fwd_cost]; exact hk⟩,
   fun ⟨y, hy, hk⟩ => ⟨e.bwd y, e.bwd_mem y hy, by rw [e.bwd_cost]; exact hk⟩⟩

/-- **Optima transport.** The image of an optimum is an optimum. -/
theorem optimal_transport (e : SymEquiv S T cost) {x : α} (h : IsOptimal S cost x) :
    IsOptimal T cost (e.fwd x) := by
  refine ⟨e.fwd_mem x h.1, fun y hy => ?_⟩
  rw [e.fwd_cost, ← e.bwd_cost y]
  exact h.2 _ (e.bwd_mem y hy)

/-- Lower bounds transport. -/
theorem bound_transport (e : SymEquiv S T cost) {b : Nat} (h : ∀ x, S x → b < cost x) :
    ∀ y, T y → b < cost y := fun y hy => by
  rw [← e.bwd_cost y]; exact h _ (e.bwd_mem y hy)

end SymEquiv

/-- **Library lookup.** The library stores, for the canonical instance `K`, a layout
`w` of cost at most `b + 1` and a checked refutation of `b` for a CNF faithful to `K`.
An instance `S` with a symmetry to `K` gets `e.bwd w`, and it is optimal for `S`. -/
theorem lookup_sound {S K : α → Prop} {cost : α → Nat} (e : SymEquiv S K cost)
    {b : Nat} {cnf : CNF Nat} (hf : BudgetFaithful K cost b cnf)
    (proof : Array LRAT.IntAction) (h : LRAT.check proof cnf = true)
    {w : α} (hw : K w) (hc : cost w ≤ b + 1) : IsOptimal S cost (e.bwd w) :=
  e.symm.optimal_transport (optimal_of_certificate hf proof h hw hc)

end Symmetry

/-! ## Part 3: physical box instances -/

section Physical

open RedstoneFormal.Physics RedstoneFormal.Domain

/-- A sum over `0, …, n - 1`. -/
def rsum : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, g => rsum n g + g n

theorem rsum_congr {n : Nat} {g h : Nat → Nat} (hgh : ∀ i, i < n → g i = h i) :
    rsum n g = rsum n h := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [rsum]
    rw [ih (fun i hi => hgh i (by omega)), hgh n (by omega)]

theorem rsum_succ' (n : Nat) (g : Nat → Nat) : rsum (n + 1) g = g 0 + rsum n (fun i => g (i + 1)) := by
  induction n with
  | zero => simp [rsum]
  | succ n ih =>
    rw [rsum, ih, rsum]
    omega

/-- Summing in reverse order. -/
theorem rsum_reflect : ∀ (n : Nat) (g : Nat → Nat), rsum n (fun i => g (n - 1 - i)) = rsum n g
  | 0, _ => rfl
  | n + 1, g => by
    rw [rsum, rsum_succ']
    have : rsum n (fun i => g (n + 1 - 1 - i)) = rsum n (fun i => g (n - 1 - i + 1)) :=
      rsum_congr (fun i hi => by congr 1; omega)
    rw [this, rsum_reflect n (fun i => g (i + 1))]
    simp only [Nat.add_sub_cancel, Nat.sub_self]
    omega

/-- A box instance: the box `[0, W) × [0, L) × [0, H)`, how each input case sets
the levers, how the output is read, and the function. -/
structure PhysInstance (X : Type) where
  W : Nat
  L : Nat
  H : Nat
  enc : X → Pos → Bool
  obs : State → Bool
  f : X → Bool

namespace PhysInstance

variable {X : Type}

def InBox (I : PhysInstance X) (p : Pos) : Prop :=
  0 ≤ p.x ∧ p.x < I.W ∧ 0 ≤ p.y ∧ p.y < I.L ∧ 0 ≤ p.z ∧ p.z < I.H

/-- The physical layouts of an instance: air outside the box, implementing `f` in
every settled state (no Φ, no vocabulary, no Boolean dust). -/
def Sol (I : PhysInstance X) (w : World) : Prop :=
  (∀ p, ¬ I.InBox p → w p = .air) ∧ ImplementsAll w I.enc I.obs I.f

end PhysInstance

/-- The cost of a world in a `W × L × H` box, block by block with weight `c`
(`c .air = 0`, `c _ = 1` counts non-air blocks). -/
def boxCost (c : Block → Nat) (W L H : Nat) (w : World) : Nat :=
  rsum W fun x => rsum L fun y => rsum H fun z => c (w ⟨x, y, z⟩)

/-- A weight that ignores which way a torch, lever or repeater faces. -/
def MirrorBlind (c : Block → Nat) : Prop := ∀ b, c (Mirror.fB b) = c b

/-- The mirror inside the box: `x ↦ W - 1 - x`. -/
def mbox (W : Nat) (p : Pos) : Pos := ⟨(W : Int) - 1 - p.x, p.y, p.z⟩

theorem mbox_mbox (W : Nat) (p : Pos) : mbox W (mbox W p) = p := by
  cases p with
  | mk x y z =>
    simp only [mbox]
    congr 1
    omega

/-- The world mirrored inside the box. -/
def mirrorWorld (W : Nat) (w : World) : World := fun p => Mirror.fB (w (mbox W p))

theorem fB_fB (b : Block) : Mirror.fB (Mirror.fB b) = b := by
  cases b <;> simp only [Mirror.fB, Mirror.fA_fA, Mirror.f4_f4]

theorem mirrorWorld_mirrorWorld (W : Nat) (w : World) : mirrorWorld W (mirrorWorld W w) = w := by
  funext p; simp only [mirrorWorld, mbox_mbox, fB_fB]

/-- The instance seen in the mirror: levers and reading mirrored. -/
def mirrorInst {X : Type} (I : PhysInstance X) : PhysInstance X :=
  { I with enc := fun x q => I.enc x (mbox I.W q), obs := fun st => I.obs (stComp st (mbox I.W)) }

theorem mirrorInst_mirrorInst {X : Type} (I : PhysInstance X) : mirrorInst (mirrorInst I) = I := by
  cases I with
  | mk W L H enc obs f =>
    simp only [mirrorInst, PhysInstance.mk.injEq, true_and, and_true]
    constructor
    · funext x q; simp only [mbox_mbox]
    · funext st; cases st; simp only [stComp, mbox_mbox]

theorem stComp_stComp (st : State) (a b : Pos → Pos) :
    stComp (stComp st a) b = stComp st (fun p => a (b p)) := by
  cases st; rfl

/-- The box mirror is the mirror `x ↦ -x` followed by a translation. -/
theorem mirrorWorld_eq (W : Nat) (w : World) :
    mirrorWorld W w = Mirror.mw w ∘ translate ⟨-((W : Int) - 1), 0, 0⟩ := by
  funext p
  simp only [mirrorWorld, Mirror.mw, Function.comp, translate, Mirror.refl, mbox]
  congr 2
  simp only [Pos.mk.injEq]; omega

theorem implementsAll_mirrorBox {X : Type} (I : PhysInstance X) {w : World}
    (h : ImplementsAll w I.enc I.obs I.f) :
    ImplementsAll (mirrorWorld I.W w) (mirrorInst I).enc (mirrorInst I).obs I.f := by
  have h1 := Mirror.implementsAll_mirror h
  have h2 := implementsAll_translate ⟨-((I.W : Int) - 1), 0, 0⟩ h1
  rw [mirrorWorld_eq]
  have henc : (fun x q => I.enc x (Mirror.refl (translate ⟨-((I.W : Int) - 1), 0, 0⟩ q))) =
      (mirrorInst I).enc := by
    funext x q
    simp only [mirrorInst, Mirror.refl, translate, mbox]
    congr 1; simp only [Pos.mk.injEq]; omega
  have hobs : (fun st => I.obs (stComp (stComp st (translate ⟨-(-((I.W : Int) - 1)), -0, -0⟩))
      Mirror.refl)) = (mirrorInst I).obs := by
    funext st
    simp only [mirrorInst, stComp_stComp]
    congr 2
    funext p
    simp only [translate, Mirror.refl, mbox, Pos.mk.injEq]; omega
  rw [← henc, ← hobs]
  exact h2

theorem boxCost_mirror {c : Block → Nat} (hc : MirrorBlind c) (W L H : Nat) (w : World) :
    boxCost c W L H (mirrorWorld W w) = boxCost c W L H w := by
  unfold boxCost
  rw [← rsum_reflect W (fun x => rsum L fun y => rsum H fun z => c (w ⟨x, y, z⟩))]
  apply rsum_congr
  intro x hx
  have hc' : ∀ b, c (Mirror.fB b) = c b := hc
  simp only [mirrorWorld, hc', mbox]
  have hx' : ((W : Int) - 1 - (x : Int)) = ((W - 1 - x : Nat) : Int) := by omega
  rw [hx']

theorem sol_mirror {X : Type} (I : PhysInstance X) {w : World} (h : I.Sol w) :
    (mirrorInst I).Sol (mirrorWorld I.W w) := by
  refine ⟨fun p hp => ?_, implementsAll_mirrorBox I h.2⟩
  have hout : ¬ I.InBox (mbox I.W p) := by
    intro hin
    apply hp
    simp only [PhysInstance.InBox, mirrorInst, mbox] at hin ⊢
    omega
  simp only [mirrorWorld, h.1 _ hout]
  rfl

/-- **The box mirror is a symmetry of the physical problem**, for any weight that
ignores facing (`MirrorBlind`, e.g. counting non-air blocks). -/
def mirrorSym {X : Type} (I : PhysInstance X) {c : Block → Nat} (hc : MirrorBlind c) :
    SymEquiv I.Sol (mirrorInst I).Sol (boxCost c I.W I.L I.H) where
  fwd := mirrorWorld I.W
  bwd := mirrorWorld I.W
  fwd_mem := fun _ h => sol_mirror I h
  bwd_mem := fun w h => by
    have := sol_mirror (mirrorInst I) h
    rw [mirrorInst_mirrorInst] at this
    exact this
  fwd_cost := boxCost_mirror hc _ _ _
  bwd_cost := boxCost_mirror hc _ _ _

/-- The instance with its input cases relabelled by `π` (which lever is `a`). -/
def relabelInst {X : Type} (I : PhysInstance X) (π : X → X) : PhysInstance X :=
  { I with enc := fun x => I.enc (π x), f := fun x => I.f (π x) }

/-- **Input relabelling is a symmetry** (`π` with a right inverse `σ`); the world
does not change. -/
def relabelSym {X : Type} (I : PhysInstance X) (π σ : X → X) (hπσ : ∀ x, π (σ x) = x)
    (c : Block → Nat) : SymEquiv I.Sol (relabelInst I π).Sol (boxCost c I.W I.L I.H) where
  fwd := id
  bwd := id
  fwd_mem := fun _ h => ⟨h.1, implementsAll_relabel π h.2⟩
  bwd_mem := fun _ h => ⟨h.1, by
    have := implementsAll_relabel σ h.2
    simp only [relabelInst, hπσ] at this
    exact this⟩
  fwd_cost := fun _ => rfl
  bwd_cost := fun _ => rfl

/-- **Physical optimum is mirror invariant**: every budget is feasible for an instance
iff it is for its box mirror image. -/
theorem phys_budget_mirror {X : Type} (I : PhysInstance X) {c : Block → Nat}
    (hc : MirrorBlind c) (k : Nat) :
    (∃ w, I.Sol w ∧ boxCost c I.W I.L I.H w ≤ k) ↔
      (∃ w, (mirrorInst I).Sol w ∧ boxCost c I.W I.L I.H w ≤ k) :=
  (mirrorSym I hc).budget_iff k

/-- **Physical optimum is invariant under input relabelling.** -/
theorem phys_budget_relabel {X : Type} (I : PhysInstance X) (π σ : X → X)
    (hπσ : ∀ x, π (σ x) = x) (c : Block → Nat) (k : Nat) :
    (∃ w, I.Sol w ∧ boxCost c I.W I.L I.H w ≤ k) ↔
      (∃ w, (relabelInst I π).Sol w ∧ boxCost c I.W I.L I.H w ≤ k) :=
  (relabelSym I π σ hπσ c).budget_iff k

/-- Counting non-air blocks ignores facing. -/
def nonAir : Block → Nat
  | .air => 0
  | _ => 1

theorem nonAir_mirrorBlind : MirrorBlind nonAir := by
  intro b; cases b <;> rfl

/-- The canonical key's normalisation (relabel, then mirror) keeps the physical
optimum: a composite symmetry. -/
def keySym {X : Type} (I : PhysInstance X) (π σ : X → X) (hπσ : ∀ x, π (σ x) = x) :
    SymEquiv I.Sol (mirrorInst (relabelInst I π)).Sol (boxCost nonAir I.W I.L I.H) :=
  (relabelSym I π σ hπσ nonAir).trans (mirrorSym (relabelInst I π) nonAir_mirrorBlind)

end Physical

end RedstoneFormal.OptCert
