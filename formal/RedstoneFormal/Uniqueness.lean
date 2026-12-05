import RedstoneFormal.Tick

/-!
# S-b: uniqueness of the settled state of a combinational circuit

Two hypotheses, both explicit:

* `FiniteWorld w cells`: finitely many non-air cells. It gives
  `dust_unique`: once the gate outputs are fixed, dust has exactly one settled
  level assignment. On an infinite line of dust this fails (levels can grow
  without bound), so the hypothesis is not decoration.
* `Staged w input stage`: a stage number per gate such that, in dust-settled
  states, a gate's target depends only on the outputs of gates of strictly
  lower stage. This is the semantic form of "the torch/repeater stage order is
  acyclic". Levers have constant targets (the input), so any stage works for
  them; the inputs are levers only.

`settled_unique`: under both, two settled states agree on every gate output and
every dust level. The counterexamples in `TickExamples.lean` show what
happens without `Staged`: a two-torch latch has two settled states and a
self-inverting torch has none.
-/

namespace RedstoneFormal.Physics

/-- The two states agree on every gate output. -/
def GateAgree (w : World) (a b : State) : Prop :=
  ∀ p, isGate w p = true → a.lit p = b.lit p

/-- The two states agree on every dust level. -/
def DustAgree (w : World) (a b : State) : Prop :=
  ∀ p, (w p).isDust = true → a.level p = b.level p

/-- Finitely many non-air cells. -/
def FiniteWorld (w : World) (cells : List Pos) : Prop :=
  ∀ p, p ∉ cells → w p = .air

theorem GateAgree.symm {w : World} {a b : State} (h : GateAgree w a b) : GateAgree w b a :=
  fun p hp => (h p hp).symm

theorem GateAgree.trans {w : World} {a b c : State} (h₁ : GateAgree w a b)
    (h₂ : GateAgree w b c) : GateAgree w a c :=
  fun p hp => (h₁ p hp).trans (h₂ p hp)

/-! ## Congruence: what the rules read -/

section Congr

variable {w : World} {a b : State}

theorem any_congr' {α : Type} {l : List α} {f g : α → Bool} (h : ∀ x ∈ l, f x = g x) :
    l.any f = l.any g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.any_cons]
    rw [h x (by simp), ih (fun y hy => h y (by simp [hy]))]

theorem foldl_congr' {α : Type} {l : List α} {f g : Nat → α → Nat} (init : Nat)
    (h : ∀ m, ∀ x ∈ l, f m x = g m x) : l.foldl f init = l.foldl g init := by
  induction l generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [h init x (by simp)]
    exact ih _ (fun m y hy => h m y (by simp [hy]))

theorem and_lit_congr (h : GateAgree w a b) {c : Bool} {q : Pos}
    (hc : c = true → isGate w q = true) : (c && a.lit q) = (c && b.lit q) := by
  cases c with
  | false => rfl
  | true => simp [h q (hc rfl)]

theorem and_level_congr (h : DustAgree w a b) {c : Bool} {q : Pos}
    (hc : c = true → (w q).isDust = true) :
    (c && decide (a.level q > 0)) = (c && decide (b.level q > 0)) := by
  cases c with
  | false => rfl
  | true => simp [h q (hc rfl)]

theorem strongPowered_congr (h : GateAgree w a b) (x : Pos) :
    strongPowered w a x = strongPowered w b x := by
  have h1 : ((w (x.step .down)).isTorch && a.lit (x.step .down)) =
      ((w (x.step .down)).isTorch && b.lit (x.step .down)) :=
    and_lit_congr h (fun hc => by
      cases hq : w (x.step .down) <;> simp_all [Block.isTorch, isGate])
  have h2 : Dir4.all.any (fun d => w (x.step4 d) == .repeater d && a.lit (x.step4 d)) =
      Dir4.all.any (fun d => w (x.step4 d) == .repeater d && b.lit (x.step4 d)) :=
    any_congr' (fun d _ => and_lit_congr h (fun hc => by
      simp only [beq_iff_eq] at hc
      simp [isGate, hc]))
  have h3 : Attach.all.any (fun e =>
        w (x.step e.dir.opposite) == .switch e && a.lit (x.step e.dir.opposite)) =
      Attach.all.any (fun e =>
        w (x.step e.dir.opposite) == .switch e && b.lit (x.step e.dir.opposite)) :=
    any_congr' (fun e _ => and_lit_congr h (fun hc => by
      simp only [beq_iff_eq] at hc
      simp [isGate, hc]))
  simp only [strongPowered, h1, h2, h3]

theorem dustPowered_congr (h : DustAgree w a b) (x : Pos) :
    dustPowered w a x = dustPowered w b x := by
  have h1 : ((w (x.step .up)).isDust && decide (a.level (x.step .up) > 0)) =
      ((w (x.step .up)).isDust && decide (b.level (x.step .up) > 0)) :=
    and_level_congr h id
  have h2 : Dir4.all.any (fun d => points w (x.step4 d) d.opposite &&
        decide (a.level (x.step4 d) > 0)) =
      Dir4.all.any (fun d => points w (x.step4 d) d.opposite &&
        decide (b.level (x.step4 d) > 0)) :=
    any_congr' (fun d _ => and_level_congr h (fun hc => by
      simp only [points, Bool.and_eq_true] at hc
      exact hc.1))
  simp only [dustPowered, h1, h2]

theorem blockPowered_congr (hg : GateAgree w a b) (hd : DustAgree w a b) (x : Pos) :
    blockPowered w a x = blockPowered w b x := by
  simp only [blockPowered, strongPowered_congr hg, dustPowered_congr hd]

theorem drivesDust_congr (h : GateAgree w a b) (c : Pos) (e : Dir6) :
    drivesDust w a c e = drivesDust w b c e := by
  simp only [drivesDust]
  split
  next t heq => rw [h _ (by simp [isGate, heq])]
  next t heq => rw [h _ (by simp [isGate, heq])]
  next t heq => rw [h _ (by simp [isGate, heq])]
  next heq => exact strongPowered_congr h _
  next => rfl

theorem driven_congr (h : GateAgree w a b) (c : Pos) :
    Dir6.all.any (drivesDust w a c) = Dir6.all.any (drivesDust w b c) :=
  any_congr' (fun e _ => drivesDust_congr h c e)

theorem mem_dustNeighbors_isDust {c n : Pos} (hn : n ∈ dustNeighbors w c) :
    (w n).isDust = true := by
  unfold dustNeighbors at hn
  exact (List.mem_filter.1 hn).2

theorem dustTarget_congr (hg : GateAgree w a b) (hd : DustAgree w a b) (c : Pos) :
    dustTarget w a c = dustTarget w b c := by
  have hf : (dustNeighbors w c).foldl (fun m n => max m (a.level n - 1)) 0 =
      (dustNeighbors w c).foldl (fun m n => max m (b.level n - 1)) 0 :=
    foldl_congr' 0 (fun m n hn => by rw [hd n (mem_dustNeighbors_isDust hn)])
  simp only [dustTarget, driven_congr hg c, hf]

theorem repeaterInput_congr (hg : GateAgree w a b) (hd : DustAgree w a b) (r : Pos) (d : Dir4) :
    repeaterInput w a r d = repeaterInput w b r d := by
  simp only [repeaterInput]
  split
  next heq => rw [hd _ (by simp [heq, Block.isDust])]
  next t heq => rw [hg _ (by simp [isGate, heq])]
  next t heq => rw [hg _ (by simp [isGate, heq])]
  next t heq => rw [hg _ (by simp [isGate, heq])]
  next heq => exact blockPowered_congr hg hd _
  next => rfl

theorem gateTarget_congr {input : Pos → Bool} (hg : GateAgree w a b) (hd : DustAgree w a b)
    {p : Pos} (hp : isGate w p = true) :
    gateTarget w input a p = gateTarget w input b p := by
  unfold gateTarget
  unfold isGate at hp
  split
  · rfl
  · rw [blockPowered_congr hg hd]
  · exact repeaterInput_congr hg hd _ _
  · split at hp <;> simp_all

end Congr

/-! ## Dust levels are determined by the gate outputs (finite worlds) -/

section DustUnique

variable {w : World}

theorem foldl_max_ge {α : Type} (f : α → Nat) (l : List α) (init : Nat) :
    init ≤ l.foldl (fun m y => max m (f y)) init := by
  induction l generalizing init with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left _ _) (ih _)

theorem le_foldl_max {α : Type} (f : α → Nat) {l : List α} {x : α} (hx : x ∈ l) (init : Nat) :
    f x ≤ l.foldl (fun m y => max m (f y)) init := by
  induction l generalizing init with
  | nil => simp at hx
  | cons y ys ih =>
    simp only [List.foldl_cons]
    rcases List.mem_cons.1 hx with rfl | hx
    · exact Nat.le_trans (Nat.le_max_right _ _) (foldl_max_ge f ys _)
    · exact ih hx _

theorem foldl_max_witness {α : Type} (f : α → Nat) (l : List α) (init : Nat) :
    l.foldl (fun m y => max m (f y)) init = init ∨
      ∃ y ∈ l, f y = l.foldl (fun m y => max m (f y)) init := by
  induction l generalizing init with
  | nil => exact Or.inl rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rcases ih (max init (f x)) with h | ⟨y, hy, hfy⟩
    · rw [h]
      by_cases hle : f x ≤ init
      · left; exact Nat.max_eq_left hle
      · right; exact ⟨x, by simp, (Nat.max_eq_right (Nat.le_of_not_le hle)).symm⟩
    · right; exact ⟨y, by simp [hy], hfy⟩

theorem list_bound (f : Pos → Nat) (l : List Pos) : ∃ B, ∀ p ∈ l, f p ≤ B := by
  induction l with
  | nil => exact ⟨0, by simp⟩
  | cons x xs ih =>
    obtain ⟨B, hB⟩ := ih
    refine ⟨max B (f x), fun p hp => ?_⟩
    rcases List.mem_cons.1 hp with rfl | hp
    · exact Nat.le_max_right _ _
    · exact Nat.le_trans (hB p hp) (Nat.le_max_left _ _)

/-- One step of the maximum argument, with the roles of the two states fixed. -/
theorem dust_step {a b : State} (hg : GateAgree w a b) (ha : DustSettled w a)
    (hb : DustSettled w b) {p : Pos} (hp : (w p).isDust = true)
    (hlt : b.level p < a.level p)
    (ih : ∀ n, (w n).isDust = true → a.level p < a.level n → a.level n = b.level n) : False := by
  have hap := ha p hp
  have hbp := hb p hp
  unfold dustTarget at hap hbp
  rw [← driven_congr hg p] at hbp
  by_cases hdrv : Dir6.all.any (drivesDust w a p) = true
  · simp only [hdrv, ite_true] at hap hbp
    omega
  · simp only [hdrv] at hap hbp
    simp only [Bool.false_eq_true, ite_false] at hap hbp
    rcases foldl_max_witness (fun n => a.level n - 1) (dustNeighbors w p) 0 with h0 | ⟨n, hn, hfn⟩
    · omega
    · have hnd := mem_dustNeighbors_isDust hn
      have hle := le_foldl_max (fun n => b.level n - 1) hn 0
      try dsimp only at hfn hle
      have := ih n hnd (by omega)
      omega

/--
**Dust uniqueness.** In a finite world, two dust-settled states with the same
gate outputs have the same dust levels.
-/
theorem dust_unique {cells : List Pos} (hfin : FiniteWorld w cells) {a b : State}
    (hg : GateAgree w a b) (ha : DustSettled w a) (hb : DustSettled w b) :
    DustAgree w a b := by
  obtain ⟨B, hB⟩ := list_bound (fun p => max (a.level p) (b.level p)) cells
  have hcell : ∀ p, (w p).isDust = true → p ∈ cells := by
    intro p hp
    by_cases hc : p ∈ cells
    · exact hc
    · simp [hfin p hc, Block.isDust] at hp
  have key : ∀ k, ∀ p, (w p).isDust = true →
      B < max (a.level p) (b.level p) + k → a.level p = b.level p := by
    intro k
    induction k with
    | zero =>
      intro p hp hlt
      have := hB p (hcell p hp)
      omega
    | succ k ih =>
      intro p hp hlt
      rcases Nat.lt_trichotomy (a.level p) (b.level p) with hab | hab | hab
      · exfalso
        exact dust_step hg.symm hb ha hp hab (fun n hn hlt' =>
          (ih n hn (by omega)).symm)
      · exact hab
      · exfalso
        exact dust_step hg ha hb hp hab (fun n hn hlt' => ih n hn (by omega))
  intro p hp
  exact key (B + 1) p hp (by omega)

end DustUnique

/-! ## Stages and uniqueness -/

/--
The gate outputs are layered: in dust-settled states a gate's target depends
only on the outputs of gates of strictly lower stage (no torch/repeater cycle).
-/
def Staged (w : World) (input : Pos → Bool) (stage : Pos → Nat) : Prop :=
  ∀ g, isGate w g = true → ∀ a b : State, DustSettled w a → DustSettled w b →
    (∀ h, isGate w h = true → stage h < stage g → a.lit h = b.lit h) →
    gateTarget w input a g = gateTarget w input b g

/-- Under `Staged`, settled states agree on every gate output. No finiteness needed. -/
theorem settled_gates_unique {w : World} {input : Pos → Bool} {stage : Pos → Nat}
    (hst : Staged w input stage) {a b : State} (ha : Settled w a input)
    (hb : Settled w b input) : GateAgree w a b := by
  obtain ⟨hga, hda⟩ := settled_iff.1 ha
  obtain ⟨hgb, hdb⟩ := settled_iff.1 hb
  have key : ∀ n, ∀ g, isGate w g = true → stage g < n → a.lit g = b.lit g := by
    intro n
    induction n with
    | zero => intro g _ h; omega
    | succ n ih =>
      intro g hg hlt
      rw [hga g, hgb g]
      exact hst g hg a b hda hdb (fun h hh hlt' => ih h hh (by omega))
  exact fun g hg => key (stage g + 1) g hg (by omega)

/--
**S-b (uniqueness).** In a finite staged world, two settled states for the same
lever inputs agree on every gate output and every dust level.
-/
theorem settled_unique {w : World} {input : Pos → Bool} {stage : Pos → Nat} {cells : List Pos}
    (hfin : FiniteWorld w cells) (hst : Staged w input stage) {a b : State}
    (ha : Settled w a input) (hb : Settled w b input) :
    GateAgree w a b ∧ DustAgree w a b := by
  have hg := settled_gates_unique hst ha hb
  exact ⟨hg, dust_unique hfin hg (settled_iff.1 ha).2 (settled_iff.1 hb).2⟩

/-- Two settled states with different gate outputs rule out every stage function. -/
theorem not_staged_of_two_settled {w : World} {input : Pos → Bool} {a b : State} {g : Pos}
    (ha : Settled w a input) (hb : Settled w b input) (hg : isGate w g = true)
    (hne : a.lit g ≠ b.lit g) : ∀ stage, ¬ Staged w input stage :=
  fun _ hst => hne (settled_gates_unique hst ha hb g hg)

end RedstoneFormal.Physics
