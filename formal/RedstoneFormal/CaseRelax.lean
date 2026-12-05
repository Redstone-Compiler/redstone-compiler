import RedstoneFormal.Order
import RedstoneFormal.PhiBridge

/-!
# Case-subset relaxation of Φ (track T1, `ExactTuning::case_cegis`)

The Exact placer grounds the electrical rules of Φ once per input case `k`:
soundness, the torch rule, strong-power explanation, block coverage, the
constant-off class and "a powered cell is filled". With `case_cegis` each
of these per-case groups sits behind a gate `CaseGate[k]` (rsdsl `CheckCase`),
and only the cases of a working set `C` are switched on. This file states
what that buys and what it does not.

* `EagerPhi.comap`: every per-case rule of `EagerPhi` quantifies over the
  cases, and nothing else reads them, so a solution stays a solution when its
  cases are reindexed along any map. Restricting to `C` is reindexing along
  `Subtype.val`.
* `PhiOn C`: Φ with only the cases of `C` (the gated formula with the gates of
  `C` on and the others free). `phiOn_of_eagerPhi`: every Φ solution is a
  `PhiOn C` solution; `phiOn_mono`: shrinking `C` only adds solutions.
* `lower_bound_of_phiOn`: hence a cost bound proved for `PhiOn C` together with
  *any* other constraints (output observation, kind rules, lazy loop clauses,
  blocking clauses of simulator-rejected layouts, symmetry breaking) holds for
  Φ with the same other constraints. This is the soundness of reporting an
  `Unsat` of the gated formula under a cost bound as a lower bound of the full
  model: `min_C ≤ min`.
* `eagerPhi_of_phiOn_univ`, `eagerPhi_iff_cases`: with every case on, or with
  every case checked on its own, the relaxed formula is Φ. This is the full
  check the CEGIS loop runs on each relaxed model before the simulator.
* `g1_of_phiOn_univ`: so G1 (`g1_of_eager`) applies to the layouts the loop
  returns.
* `phiOn_strict`: the relaxation is strict. A `PhiOn ∅` solution may violate the
  torch rule in a case outside the working set, so G1 does **not** follow from
  `PhiOn C` alone; the full check is required.

The vocabulary view (`Labelled`, `Sig[c] is Carry(j)`) is case-wise as well
(`labelled_comap`); the Rust model keeps it, and the output observation, for
every case, which is one of the "other constraints" above.
-/

namespace RedstoneFormal

variable {Cell Case Case' Case'' : Type}

/-- The same electrical solution with its cases reindexed along `f`. -/
def Electrical.comap (E : Electrical Cell Case) (f : Case' → Case) : Electrical Cell Case' where
  feeds := E.feeds
  powered q := E.powered (f q)
  strong q := E.strong (f q)
  cut := E.cut

theorem Electrical.comap_comap (E : Electrical Cell Case) (f : Case' → Case)
    (g : Case'' → Case') : (E.comap f).comap g = E.comap (f ∘ g) := rfl

/-- Every rule of the eager Φ survives reindexing the cases. -/
theorem EagerPhi.comap {m : Mode} {cfg : OrderConfig} {K : Kinds Cell} {T : Torches Cell}
    {E : Electrical Cell Case} {J : Justification Cell}
    (h : EagerPhi m cfg K T E J) (f : Case' → Case) : EagerPhi m cfg K T (E.comap f) J where
  sound e q := h.sound e (f q)
  torch t q := h.torch t (f q)
  strong q b := h.strong (f q) b
  order := h.order
  torchStage := h.torchStage
  bounded := h.bounded
  coverage c hc := ⟨(h.coverage c hc).1, fun q => (h.coverage c hc).2 (f q)⟩
  unpowered c q := h.unpowered c (f q)
  kinds q c := h.kinds (f q) c

/-- The vocabulary view is case-wise too. -/
theorem labelled_comap {E : Electrical Cell Case} {Class : Type} {on : Class → Case → Prop}
    {sig : Cell → Class} (h : Labelled E on sig) (f : Case' → Case) :
    Labelled (E.comap f) (fun j q => on j (f q)) sig :=
  fun q c => h (f q) c

/--
Φ with the per-case rules of the cases in `C` only: the gated CNF of
`case_cegis` with `CaseGate[k]` on for `k ∈ C` and free otherwise.
-/
def PhiOn (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell) (C : Case → Prop)
    (E : Electrical Cell Case) (J : Justification Cell) : Prop :=
  EagerPhi m cfg K T (E.comap (Subtype.val : {q // C q} → Case)) J

variable {m : Mode} {cfg : OrderConfig} {K : Kinds Cell} {T : Torches Cell}
  {E : Electrical Cell Case} {J : Justification Cell}

/-- (a) Every Φ solution solves the relaxation. -/
theorem phiOn_of_eagerPhi (C : Case → Prop) (h : EagerPhi m cfg K T E J) :
    PhiOn m cfg K T C E J :=
  h.comap _

/-- Adding cases to the working set only removes solutions. -/
theorem phiOn_mono {C D : Case → Prop} (hCD : ∀ q, C q → D q) (h : PhiOn m cfg K T D E J) :
    PhiOn m cfg K T C E J :=
  h.comap (fun q : {q // C q} => ⟨q.1, hCD q.1 q.2⟩)

/-- (b) With every case on, the relaxation is Φ. -/
theorem eagerPhi_of_phiOn_univ (h : PhiOn m cfg K T (fun _ => True) E J) :
    EagerPhi m cfg K T E J :=
  h.comap (fun q : Case => (⟨q, trivial⟩ : {_q : Case // True}))

/-- Checking every case on its own is checking Φ (CEGIS may add cases one by one). -/
theorem eagerPhi_iff_cases [Nonempty Case] :
    EagerPhi m cfg K T E J ↔ ∀ q, PhiOn m cfg K T (· = q) E J := by
  constructor
  · intro h q
    exact phiOn_of_eagerPhi _ h
  · intro h
    obtain ⟨q₀⟩ := (inferInstance : Nonempty Case)
    have h₀ := h q₀
    exact {
      sound := fun e q => (h q).sound e ⟨q, rfl⟩
      torch := fun t q => (h q).torch t ⟨q, rfl⟩
      strong := fun q b => (h q).strong ⟨q, rfl⟩ b
      order := h₀.order
      torchStage := h₀.torchStage
      bounded := h₀.bounded
      coverage := fun c hc => ⟨(h₀.coverage c hc).1, fun q => (h q).coverage c hc |>.2 ⟨q, rfl⟩⟩
      unpowered := fun c q => (h q).unpowered c ⟨q, rfl⟩
      kinds := fun q c => (h q).kinds ⟨q, rfl⟩ c }

/--
(a) The lower bound. Layouts are indexed by `x`; `Rest x` is everything else
the solver holds (kinds, outputs, lazy clauses, blocking clauses, symmetry
breaking, the vocabulary view). A bound `B ≤ cost` proved for the relaxation
with `Rest` holds for Φ with `Rest`. Read contrapositively: an `Unsat` of
"relaxation ∧ Rest ∧ cost < B" is an `Unsat` of "Φ ∧ Rest ∧ cost < B".
-/
theorem lower_bound_of_phiOn {X : Type} (C : Case → Prop)
    (Kx : X → Kinds Cell) (Tx : X → Torches Cell) (Ex : X → Electrical Cell Case)
    (Jx : X → Justification Cell) (Rest : X → Prop) (cost : X → Nat) (B : Nat)
    (hB : ∀ x, Rest x → PhiOn m cfg (Kx x) (Tx x) C (Ex x) (Jx x) → B ≤ cost x) :
    ∀ x, Rest x → EagerPhi m cfg (Kx x) (Tx x) (Ex x) (Jx x) → B ≤ cost x :=
  fun x hr h => hB x hr (phiOn_of_eagerPhi C h)

/-- The infeasibility form: no relaxed solution, no Φ solution. -/
theorem infeasible_of_phiOn {X : Type} (C : Case → Prop)
    (Kx : X → Kinds Cell) (Tx : X → Torches Cell) (Ex : X → Electrical Cell Case)
    (Jx : X → Justification Cell) (Rest : X → Prop)
    (h : ∀ x, Rest x → ¬ PhiOn m cfg (Kx x) (Tx x) C (Ex x) (Jx x)) :
    ∀ x, Rest x → ¬ EagerPhi m cfg (Kx x) (Tx x) (Ex x) (Jx x) :=
  fun x hr hp => h x hr (phiOn_of_eagerPhi C hp)

/--
The relaxation is strict, and G1 needs the full check: one torch on its own
support, lit in the only case, with that case outside the working set,
solves `PhiOn ∅` but not Φ (the torch rule fails).
-/
theorem phiOn_strict :
    ∃ (K : Kinds Unit) (T : Torches Unit) (E : Electrical Unit Unit) (J : Justification Unit),
      PhiOn Mode.formula ⟨0, 0, false⟩ K T (fun _ => False) E J ∧
      ¬ EagerPhi Mode.formula ⟨0, 0, false⟩ K T E J := by
  refine ⟨⟨fun _ => False, fun _ => False, fun _ => False⟩, ⟨fun _ => True, id⟩,
    ⟨fun _ => False, fun _ _ => True, fun _ _ => False, fun _ _ => False⟩,
    ⟨fun _ => False, fun _ => 0, fun _ => 0, fun _ => False, fun _ => False⟩, ?_, ?_⟩
  · exact {
      sound := fun _ q => q.2.elim
      torch := fun _ q => q.2.elim
      strong := fun q => q.2.elim
      order := fun _ _ h => h.elim
      torchStage := fun _ _ h => absurd h (Nat.lt_irrefl 0)
      bounded := fun _ => ⟨Nat.le_refl 0, Nat.le_refl 0⟩
      coverage := fun _ _ => ⟨fun h => h.elim, fun q => q.2.elim⟩
      unpowered := fun _ _ h => h.elim
      kinds := fun q => q.2.elim }
  · intro h
    have := h.torch () () trivial
    exact (this.1 trivial) trivial

end RedstoneFormal

namespace RedstoneFormal.Geo

open Physics

/--
(b) G1 for the layouts the CEGIS loop returns: the full check found powers
`pw` for every case (all gates on), so `g1_of_eager` applies.
-/
theorem g1_of_phiOn_univ {Case : Type} {w : World} {pw : Case → Pos → Bool}
    {m : Mode} {cfg : OrderConfig} {J : Justification Pos} {cells : List Pos}
    (hfin : FiniteWorld w cells) (hS : Support w) (hm : ModeOK m)
    (h : PhiOn m cfg (kindsOf w) (torchesOf w) (fun _ => True) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hon : cfg.StageOn)
    (htime : TimingRules (toElectrical w pw) (torchesOf w) J) (h15 : Reach15 w pw) (q : Case) :
    Settled w (decodeState w (pw q)) (pw q) ∧
    (∀ st, Settled w st (pw q) →
      GateAgree w st (decodeState w (pw q)) ∧ DustAgree w st (decodeState w (pw q))) :=
  let g := g1_of_eager hfin hS hm (eagerPhi_of_phiOn_univ h) hgiven hon htime h15 q
  ⟨g.1, g.2.1⟩

end RedstoneFormal.Geo
