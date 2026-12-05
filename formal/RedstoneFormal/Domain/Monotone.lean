import RedstoneFormal.Run

/-!
# Domain theory: monotonicity of torch-free worlds

Layer (B) of `docs/formal_layers_plan.md`: a property of the physical semantics
(`Physics.lean`, S0), stated without Φ, an encoding or a solver.

Every rule of S0 except the torch rule is monotone: more lit gates and higher
dust levels never turn a block, a repeater or a dust cell *off*. So in a world
without torches the settled-state equations form a monotone system, and:

* a finite torch-free world has a **least** settled state for every lever input,
  reached by Kleene iteration from the all-off state (`lfp_settled`, `lfp_le`);
* that least settled state lies below every settled state of every larger
  input (`lfp_le`), so it is monotone in the input (`lfp_mono`);
* hence a torch-free world can only implement **monotone** Boolean functions,
  for any monotone way of reading an output (`monotone_of_implementsAll`), and a
  non-monotone function such as NOT needs at least one torch
  (`torch_of_not_monotone`, `not_needs_torch`).

## Assumptions, explicitly

* **Component set**: exactly the blocks of S0 (solid, dust, torch, repeater,
  lever). Comparators, observers, pistons and other inverting parts are absent
  from the semantics, so "torch-free" here means "free of the only inverting
  part S0 knows". Repeater locking, burnout and quasi-connectivity are not in S0.
* **Which settled state**: S0 may have several settled states (a repeater ring is
  on or off). `ImplementsAll` asks that *every* settled state shows the output and
  that one exists; `ImplementsLeast` reads the least settled state. With
  "*some* settled state shows the output" the claim is false: a bistable ring
  observed as the output gives either value for every input, so it would
  "implement" NOT without a torch. The design document records this choice.
* **Observation**: the output must be read monotonically (`MonoObs`): a gate
  output, or "dust level > 0". An observation such as "dust level = 0" is
  itself an inversion and is excluded.
* **Finite world**: only `lfp_settled` (existence) needs `FiniteWorld`; the
  ordering facts hold in every world.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

/-! ## Orders on states and inputs -/

/-- No torch anywhere. -/
def TorchFree (w : World) : Prop :=
  ∀ p, (w p).isTorch = false

/-- `a ≤ b` on the components: every lit gate of `a` is lit in `b`, and every dust
level of `a` is at most that of `b`. Other cells are ignored. -/
structure SLE (w : World) (a b : State) : Prop where
  lit : ∀ p, isGate w p = true → a.lit p = true → b.lit p = true
  level : ∀ p, (w p).isDust = true → a.level p ≤ b.level p

/-- Lever input `i` is at most `j` on the levers of `w`. -/
def InputLE (w : World) (i j : Pos → Bool) : Prop :=
  ∀ p a, w p = .switch a → i p = true → j p = true

/-- Dust levels are at most 15. -/
def Bounded (w : World) (a : State) : Prop :=
  ∀ q, (w q).isDust = true → a.level q ≤ 15

variable {w : World}

theorem SLE.refl (a : State) : SLE w a a :=
  ⟨fun _ _ h => h, fun _ _ => Nat.le_refl _⟩

theorem SLE.trans {a b c : State} (h₁ : SLE w a b) (h₂ : SLE w b c) : SLE w a c :=
  ⟨fun p hp h => h₂.lit p hp (h₁.lit p hp h),
   fun p hp => Nat.le_trans (h₁.level p hp) (h₂.level p hp)⟩

theorem InputLE.refl (i : Pos → Bool) : InputLE w i i := fun _ _ _ h => h

/-! ## Every rule except the torch rule is monotone -/

section Mono

variable {a b : State}

theorem any_mono {α : Type} {l : List α} {f g : α → Bool}
    (h : ∀ x ∈ l, f x = true → g x = true) : l.any f = true → l.any g = true := by
  simp only [List.any_eq_true]
  rintro ⟨x, hx, hf⟩
  exact ⟨x, hx, h x hx hf⟩

theorem and_lit_mono (h : SLE w a b) {c : Bool} {q : Pos}
    (hc : c = true → isGate w q = true) : (c && a.lit q) = true → (c && b.lit q) = true := by
  simp only [Bool.and_eq_true]
  rintro ⟨h1, h2⟩
  exact ⟨h1, h.lit q (hc h1) h2⟩

theorem and_level_mono (h : SLE w a b) {c : Bool} {q : Pos}
    (hc : c = true → (w q).isDust = true) :
    (c && decide (a.level q > 0)) = true → (c && decide (b.level q > 0)) = true := by
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  rintro ⟨h1, h2⟩
  exact ⟨h1, Nat.lt_of_lt_of_le h2 (h.level q (hc h1))⟩

theorem strongPowered_mono (h : SLE w a b) (x : Pos) :
    strongPowered w a x = true → strongPowered w b x = true := by
  have h1 := and_lit_mono (c := (w (x.step .down)).isTorch) (q := x.step .down) h (fun hc => by
      cases hq : w (x.step .down) <;> simp_all [Block.isTorch, isGate])
  have h2 := any_mono (l := Dir4.all)
    (f := fun d => w (x.step4 d) == .repeater d && a.lit (x.step4 d))
    (g := fun d => w (x.step4 d) == .repeater d && b.lit (x.step4 d))
    (fun d _ => and_lit_mono h (fun hc => by
      simp only [beq_iff_eq] at hc
      simp [isGate, hc]))
  have h3 := any_mono (l := Attach.all)
    (f := fun e => w (x.step e.dir.opposite) == .switch e && a.lit (x.step e.dir.opposite))
    (g := fun e => w (x.step e.dir.opposite) == .switch e && b.lit (x.step e.dir.opposite))
    (fun e _ => and_lit_mono h (fun hc => by
      simp only [beq_iff_eq] at hc
      simp [isGate, hc]))
  simp only [strongPowered, Bool.and_eq_true, Bool.or_eq_true]
  rintro ⟨hs, (k | k) | k⟩
  · exact ⟨hs, Or.inl (Or.inl (by simpa using h1 (by simpa using k)))⟩
  · exact ⟨hs, Or.inl (Or.inr (h2 k))⟩
  · exact ⟨hs, Or.inr (h3 k)⟩

theorem dustPowered_mono (h : SLE w a b) (x : Pos) :
    dustPowered w a x = true → dustPowered w b x = true := by
  have h1 := and_level_mono (c := (w (x.step .up)).isDust) (q := x.step .up) h id
  have h2 := any_mono (l := Dir4.all)
    (f := fun d => points w (x.step4 d) d.opposite && decide (a.level (x.step4 d) > 0))
    (g := fun d => points w (x.step4 d) d.opposite && decide (b.level (x.step4 d) > 0))
    (fun d _ => and_level_mono h (fun hc => by
      simp only [points, Bool.and_eq_true] at hc
      exact hc.1))
  simp only [dustPowered, Bool.and_eq_true, Bool.or_eq_true]
  rintro ⟨hs, k | k⟩
  · exact ⟨hs, Or.inl (by simpa using h1 (by simpa using k))⟩
  · exact ⟨hs, Or.inr (h2 k)⟩

theorem blockPowered_mono (h : SLE w a b) (x : Pos) :
    blockPowered w a x = true → blockPowered w b x = true := by
  simp only [blockPowered, Bool.or_eq_true]
  rintro (k | k)
  · exact Or.inl (strongPowered_mono h x k)
  · exact Or.inr (dustPowered_mono h x k)

theorem drivesDust_mono (h : SLE w a b) (c : Pos) (e : Dir6) :
    drivesDust w a c e = true → drivesDust w b c e = true := by
  simp only [drivesDust]
  split
  next t heq =>
    simp only [Bool.and_eq_true]
    exact fun ⟨k1, k2⟩ => ⟨h.lit _ (by simp [isGate, heq]) k1, k2⟩
  next t heq => exact h.lit _ (by simp [isGate, heq])
  next t heq =>
    simp only [Bool.and_eq_true]
    exact fun ⟨k1, k2⟩ => ⟨h.lit _ (by simp [isGate, heq]) k1, k2⟩
  next heq => exact strongPowered_mono h _
  next => exact id

theorem driven_mono (h : SLE w a b) (c : Pos) :
    Dir6.all.any (drivesDust w a c) = true → Dir6.all.any (drivesDust w b c) = true :=
  any_mono (fun e _ => drivesDust_mono h c e)

/-- Dust targets are monotone; `a` must be bounded since a driven cell caps at 15. -/
theorem dustTarget_mono' (ha : Bounded w a) (h : SLE w a b) (p : Pos) :
    dustTarget w a p ≤ dustTarget w b p := by
  unfold dustTarget
  cases hda : Dir6.all.any (drivesDust w a p) with
  | true =>
    simp only [driven_mono h p hda, ite_true]
    exact Nat.le_refl _
  | false =>
    cases hdb : Dir6.all.any (drivesDust w b p) with
    | true =>
      simp only [Bool.false_eq_true, ite_false, ite_true]
      apply foldl_max_le (Nat.zero_le _)
      intro n hn
      have := ha n (mem_dustNeighbors_isDust hn)
      omega
    | false =>
      simp only [Bool.false_eq_true, ite_false]
      apply foldl_max_mono _ (Nat.le_refl _)
      intro n hn
      have := h.level n (mem_dustNeighbors_isDust hn)
      omega

theorem repeaterInput_mono (h : SLE w a b) (r : Pos) (d : Dir4) :
    repeaterInput w a r d = true → repeaterInput w b r d = true := by
  simp only [repeaterInput]
  split
  next heq =>
    simp only [decide_eq_true_eq]
    intro k
    exact Nat.lt_of_lt_of_le k (h.level _ (by simp [heq, Block.isDust]))
  next t heq => exact h.lit _ (by simp [isGate, heq])
  next t heq => exact h.lit _ (by simp [isGate, heq])
  next t heq =>
    simp only [Bool.and_eq_true]
    exact fun ⟨k1, k2⟩ => ⟨h.lit _ (by simp [isGate, heq]) k1, k2⟩
  next heq => exact blockPowered_mono h _
  next => exact id

/-- The gate rule is monotone at every gate that is not a torch. -/
theorem gateTarget_mono {i j : Pos → Bool} (hi : InputLE w i j) (h : SLE w a b) {p : Pos}
    (hp : isGate w p = true) (ht : (w p).isTorch = false) :
    gateTarget w i a p = true → gateTarget w j b p = true := by
  unfold gateTarget
  unfold isGate at hp
  split
  next t heq => exact hi p t heq
  next t heq => simp [heq, Block.isTorch] at ht
  next d heq => exact repeaterInput_mono h p d
  next => split at hp <;> simp_all

end Mono

/-! ## Kleene iteration from the all-off state -/

section Kleene

variable (w : World)

/-- One synchronous pass: every gate takes its target, every dust cell its target level. -/
def jstep (i : Pos → Bool) (st : State) : State :=
  ⟨gateTarget w i st, fun p => if (w p).isDust then dustTarget w st p else st.level p⟩

/-- All gates off, all levels 0. -/
def bot : State := ⟨fun _ => false, fun _ => 0⟩

/-- `n` synchronous passes from `bot`. -/
def kiter (i : Pos → Bool) : Nat → State
  | 0 => bot
  | n + 1 => jstep w i (kiter i n)

/-- The candidate least settled state: `16 · |cells|` passes. -/
def lfp (cells : List Pos) (i : Pos → Bool) : State :=
  kiter w i (16 * cells.length)

/-- Potential: lit gates count 1, dust cells their level. -/
def pot (a : State) : List Pos → Nat
  | [] => 0
  | p :: ps => (if isGate w p && a.lit p then 1 else 0) +
      (if (w p).isDust then a.level p else 0) + pot a ps

end Kleene

theorem bot_le (a : State) : SLE w bot a :=
  ⟨fun _ _ h => by simp [bot] at h, fun _ _ => Nat.zero_le _⟩

theorem jstep_bounded {i : Pos → Bool} {a : State} (ha : Bounded w a) :
    Bounded w (jstep w i a) := by
  intro q hq
  simp only [jstep, hq, ite_true]
  exact dustTarget_le ha q

theorem kiter_bounded (i : Pos → Bool) (n : Nat) : Bounded w (kiter w i n) := by
  induction n with
  | zero => intro q _; exact Nat.zero_le _
  | succ n ih => exact jstep_bounded ih

/-- In a torch-free world one pass is monotone in the input and the state. -/
theorem jstep_mono (htf : TorchFree w) {i j : Pos → Bool} (hi : InputLE w i j) {a b : State}
    (ha : Bounded w a) (h : SLE w a b) : SLE w (jstep w i a) (jstep w j b) := by
  refine ⟨fun p hp k => gateTarget_mono hi h hp (htf p) k, fun p hp => ?_⟩
  simp only [jstep, hp, ite_true]
  exact dustTarget_mono' ha h p

/-- A settled state is a fixed point of the pass. -/
theorem jstep_settled {i : Pos → Bool} {s : State} (hs : Settled w s i) : jstep w i s = s := by
  obtain ⟨hg, hd⟩ := settled_iff.1 hs
  cases s with
  | mk lit level =>
    simp only [jstep, State.mk.injEq]
    refine ⟨funext fun p => (hg p).symm, funext fun p => ?_⟩
    split
    · next hp => exact (hd p hp).symm
    · rfl

/-- **Kleene bound.** Every iterate under `i` is below every settled state of every
input `j ≥ i`. No finiteness is needed. -/
theorem kiter_le (htf : TorchFree w) {i j : Pos → Bool} (hi : InputLE w i j) {s : State}
    (hs : Settled w s j) (n : Nat) : SLE w (kiter w i n) s := by
  induction n with
  | zero => exact bot_le s
  | succ n ih =>
    have := jstep_mono htf hi (kiter_bounded i n) ih
    rw [jstep_settled hs] at this
    exact this

theorem kiter_chain (htf : TorchFree w) (i : Pos → Bool) (n : Nat) :
    SLE w (kiter w i n) (kiter w i (n + 1)) := by
  induction n with
  | zero => exact bot_le _
  | succ n ih => exact jstep_mono htf (InputLE.refl i) (kiter_bounded i n) ih

/-! ## The iteration stops within `16 · |cells|` passes -/

theorem gate_ind_le {a b : State} (h : SLE w a b) (p : Pos) :
    (if isGate w p && a.lit p then 1 else 0) ≤ (if isGate w p && b.lit p then 1 else 0) := by
  cases hgp : isGate w p with
  | false => simp
  | true =>
    cases hl : a.lit p with
    | false => simp only [Bool.and_false, Bool.false_eq_true, ite_false]; exact Nat.zero_le _
    | true => simp [h.lit p hgp hl]

theorem pot_le {a b : State} (h : SLE w a b) (l : List Pos) : pot w a l ≤ pot w b l := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons p ps ih =>
    simp only [pot]
    have hg := gate_ind_le h p
    have hd : (if (w p).isDust then a.level p else 0) ≤
        (if (w p).isDust then b.level p else 0) := by
      cases hdp : (w p).isDust <;> simp [h.level p, hdp]
    omega

theorem pot_lt {a b : State} (h : SLE w a b) {l : List Pos} {p : Pos} (hp : p ∈ l)
    (hstrict : (isGate w p = true ∧ a.lit p = false ∧ b.lit p = true) ∨
      ((w p).isDust = true ∧ a.level p < b.level p)) : pot w a l < pot w b l := by
  induction l with
  | nil => simp at hp
  | cons q qs ih =>
    simp only [pot]
    have hg := gate_ind_le h q
    have hd : (if (w q).isDust then a.level q else 0) ≤
        (if (w q).isDust then b.level q else 0) := by
      cases hdp : (w q).isDust <;> simp [h.level q, hdp]
    rcases List.mem_cons.1 hp with rfl | hq
    · have := pot_le h qs
      rcases hstrict with ⟨h1, h2, h3⟩ | ⟨h1, h2⟩
      · simp only [h1, h2, h3, Bool.and_false, Bool.and_true, Bool.false_eq_true, ite_false,
          ite_true] at hg ⊢
        omega
      · simp only [h1, ite_true] at hd ⊢
        omega
    · have := ih hq
      omega

theorem pot_bound {a : State} (ha : Bounded w a) (l : List Pos) : pot w a l ≤ 16 * l.length := by
  induction l with
  | nil => simp [pot]
  | cons p ps ih =>
    simp only [pot, List.length_cons]
    have hg : (if isGate w p && a.lit p then 1 else 0) ≤ 1 := by split <;> omega
    have hd : (if (w p).isDust then a.level p else 0) ≤ 15 := by
      cases hdp : (w p).isDust
      · simp
      · simpa using ha p hdp
    omega

/-- If a monotone pass does not raise the potential over `cells`, the state is settled. -/
theorem settled_of_pot {cells : List Pos} (hfin : FiniteWorld w cells) {i : Pos → Bool}
    {a : State} (hle : SLE w a (jstep w i a)) (hsum : pot w (jstep w i a) cells ≤ pot w a cells) :
    Settled w a i := by
  apply settled_iff.2
  refine ⟨fun p => ?_, fun p hp => ?_⟩
  · cases hg : isGate w p with
    | false => exact (gateTarget_of_not_gate hg).symm
    | true =>
      have hc := mem_of_isGate hfin hg
      cases hl : a.lit p with
      | true => exact (hle.lit p hg hl).symm
      | false =>
        cases ht : gateTarget w i a p with
        | false => rfl
        | true =>
          exfalso
          have := pot_lt hle hc (Or.inl ⟨hg, hl, by simpa [jstep] using ht⟩)
          omega
  · have hc : p ∈ cells := by
      by_cases hc : p ∈ cells
      · exact hc
      · simp [hfin p hc, Block.isDust] at hp
    have h1 := hle.level p hp
    simp only [jstep, hp, ite_true] at h1
    rcases Nat.eq_or_lt_of_le h1 with heq | hlt
    · exact heq
    · exfalso
      have := pot_lt hle hc (Or.inr ⟨hp, by simpa [jstep, hp] using hlt⟩)
      omega

theorem kiter_stays {i : Pos → Bool} {n : Nat} (h : Settled w (kiter w i n) i) :
    ∀ m, n ≤ m → kiter w i m = kiter w i n := by
  intro m hm
  induction m with
  | zero =>
    have : n = 0 := by omega
    subst this; rfl
  | succ m ih =>
    rcases Nat.eq_or_lt_of_le hm with heq | hlt
    · rw [heq]
    · show jstep w i (kiter w i m) = _
      rw [ih (by omega), jstep_settled h]

/-- **Existence.** In a finite torch-free world `lfp` is settled. -/
theorem lfp_settled {cells : List Pos} (hfin : FiniteWorld w cells) (htf : TorchFree w)
    (i : Pos → Bool) : Settled w (lfp w cells i) i := by
  unfold lfp
  generalize hN : 16 * cells.length = N
  by_cases h : Settled w (kiter w i N) i
  · exact h
  · exfalso
    have hnot : ∀ m, m ≤ N → ¬ Settled w (kiter w i m) i := by
      intro m hm hs
      exact h (by rw [kiter_stays hs N hm]; exact hs)
    have grow : ∀ m, m ≤ N + 1 → m ≤ pot w (kiter w i m) cells := by
      intro m
      induction m with
      | zero => intro _; exact Nat.zero_le _
      | succ m ih =>
        intro hm
        have := ih (by omega)
        have hstep : pot w (kiter w i m) cells < pot w (kiter w i (m + 1)) cells := by
          apply Nat.lt_of_not_le
          intro hle
          exact hnot m (by omega) (settled_of_pot hfin (kiter_chain htf i m) hle)
        omega
    have h1 := grow (N + 1) (Nat.le_refl _)
    have h2 := pot_bound (w := w) (kiter_bounded (w := w) i (N + 1)) cells
    omega

/-- **Leastness and monotonicity.** `lfp` under `i` is below every settled state of
every input `j ≥ i` (in particular below every settled state of `i`). -/
theorem lfp_le {cells : List Pos} (htf : TorchFree w) {i j : Pos → Bool} (hi : InputLE w i j)
    {s : State} (hs : Settled w s j) : SLE w (lfp w cells i) s :=
  kiter_le htf hi hs _

/-- The least settled state is monotone in the lever input. -/
theorem lfp_mono {cells : List Pos} (hfin : FiniteWorld w cells) (htf : TorchFree w)
    {i j : Pos → Bool} (hi : InputLE w i j) : SLE w (lfp w cells i) (lfp w cells j) :=
  lfp_le htf hi (lfp_settled hfin htf j)

/-- A finite torch-free world has, for each input, a settled state below every settled
state of every larger input. -/
theorem least_settled_exists {cells : List Pos} (hfin : FiniteWorld w cells)
    (htf : TorchFree w) (i : Pos → Bool) :
    ∃ s, Settled w s i ∧ ∀ j s', InputLE w i j → Settled w s' j → SLE w s s' :=
  ⟨lfp w cells i, lfp_settled hfin htf i, fun _ _ hi hs => lfp_le htf hi hs⟩

/-! ## Torch-free worlds implement only monotone functions -/

/-- An output read monotonically from a state. -/
def MonoObs (w : World) (obs : State → Bool) : Prop :=
  ∀ a b, SLE w a b → obs a = true → obs b = true

theorem monoObs_lit {o : Pos} (ho : isGate w o = true) : MonoObs w (fun st => st.lit o) :=
  fun _ _ h k => h.lit o ho k

theorem monoObs_dust {o : Pos} (ho : (w o).isDust = true) :
    MonoObs w (fun st => decide (st.level o > 0)) := by
  intro a b h k
  simp only [decide_eq_true_eq] at k ⊢
  exact Nat.lt_of_lt_of_le k (h.level o ho)

/-- `w` implements `f` robustly: under the encoded input a settled state exists and
*every* settled state shows `f x`. -/
def ImplementsAll {X : Type} (w : World) (enc : X → Pos → Bool) (obs : State → Bool)
    (f : X → Bool) : Prop :=
  ∀ x, (∃ s, Settled w s (enc x)) ∧ ∀ s, Settled w s (enc x) → obs s = f x

/-- `w` implements `f` when read at the least settled state. -/
def ImplementsLeast {X : Type} (w : World) (cells : List Pos) (enc : X → Pos → Bool)
    (obs : State → Bool) (f : X → Bool) : Prop :=
  ∀ x, obs (lfp w cells (enc x)) = f x

/-- **Monotonicity.** A finite torch-free world read monotonically implements only
monotone functions (with respect to the order its levers see). -/
theorem monotone_of_implementsAll {X : Type} {cells : List Pos} (hfin : FiniteWorld w cells)
    (htf : TorchFree w) {enc : X → Pos → Bool} {obs : State → Bool} {f : X → Bool}
    (hobs : MonoObs w obs) (himp : ImplementsAll w enc obs f) {x y : X}
    (hxy : InputLE w (enc x) (enc y)) (hfx : f x = true) : f y = true := by
  obtain ⟨s', hs'⟩ := (himp y).1
  have hlx : obs (lfp w cells (enc x)) = true := by
    rw [(himp x).2 _ (lfp_settled hfin htf _)]; exact hfx
  rw [← (himp y).2 s' hs']
  exact hobs _ _ (lfp_le htf hxy hs') hlx

theorem monotone_of_implementsLeast {X : Type} {cells : List Pos} (hfin : FiniteWorld w cells)
    (htf : TorchFree w) {enc : X → Pos → Bool} {obs : State → Bool} {f : X → Bool}
    (hobs : MonoObs w obs) (himp : ImplementsLeast w cells enc obs f) {x y : X}
    (hxy : InputLE w (enc x) (enc y)) (hfx : f x = true) : f y = true := by
  rw [← himp y]
  exact hobs _ _ (lfp_mono hfin htf hxy) (by rw [himp x]; exact hfx)

/-- **Torch lower bound.** A finite world that implements a function that is not
monotone on its levers contains at least one torch. -/
theorem torch_of_not_monotone {X : Type} {cells : List Pos} (hfin : FiniteWorld w cells)
    {enc : X → Pos → Bool} {obs : State → Bool} {f : X → Bool}
    (hobs : MonoObs w obs) (himp : ImplementsAll w enc obs f) {x y : X}
    (hxy : InputLE w (enc x) (enc y)) (hfx : f x = true) (hfy : f y = false) :
    ∃ p a, w p = .torch a := by
  apply Classical.byContradiction
  intro hno
  have htf : TorchFree w := by
    intro p
    cases hp : w p with
    | torch a => exact absurd ⟨p, a, hp⟩ hno
    | _ => rfl
  have := monotone_of_implementsAll hfin htf hobs himp hxy hfx
  rw [hfy] at this
  exact Bool.false_ne_true this

/-- An inverter (all levers carry the same bit, output = NOT input) needs a torch. -/
theorem not_needs_torch {cells : List Pos} (hfin : FiniteWorld w cells) {obs : State → Bool}
    (hobs : MonoObs w obs) (himp : ImplementsAll w (fun b _ => b) obs (fun b => !b)) :
    ∃ p a, w p = .torch a :=
  torch_of_not_monotone hfin hobs himp (x := false) (y := true)
    (fun _ _ _ h => by simp at h) rfl rfl

end RedstoneFormal.Domain
