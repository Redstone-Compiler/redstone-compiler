import RedstoneFormal.Convergence

/-!
# Progress: tick runs exist in finite worlds

`Convergence.lean` proves that *every* run of a staged world settles, but a run
is a hypothesis there: a tick needs a dust-settled state after each firing and a
finite list of due updates. This file proves both in a `FiniteWorld` and builds
the runs.

* **Dust relaxation terminates.** `dustIter` starts every dust cell at 0 and
  applies `dustTarget` to all of them at once (Jacobi, Bellman–Ford style). The
  levels rise monotonically and stay `≤ 15`, so the sum over the cells rises
  strictly until a fixed point; after `15 · |cells|` passes the state is
  `DustSettled` (`settleDust_dustSettled`). By `dust_unique` it is the only
  dust-settled state with these gate outputs.
* **Firing is total.** `fireOne` fires one gate and relaxes the dust:
  `fireStep_fireOne` shows it is a `FireStep`; `fireSeq_fireAll` does the same for
  any list of gates.
* **Due sets are finite.** Pending updates live on gates (`PendGates`, kept by
  every tick), gates are among the world's cells, so the due set is a duplicate-
  free list (`dueList`, `due_finite`).
* **Runs exist for every firing order.** `runWith ord` fires the due updates of
  tick `t` in the order `ord t s due`, for any permutation `ord` chooses; it is an
  `IsRun` (`runWith_isRun`). `runDet` keeps the cell order and is what
  `lake exe tick-check` executes.
* **Unconditional S-c.** `converges_runWith` / `run_exists_settles` drop the run
  hypothesis of `converges`, and `settled_exists` gives a settled state of every
  finite staged world (no separate stage bound needed).
-/

namespace RedstoneFormal.Physics

/-! ## Dust relaxation -/

section Relax

variable (w : World)

/-- One Jacobi pass: every dust cell takes its target; outputs and other levels are kept. -/
def dustStep (st : State) : State :=
  ⟨st.lit, fun p => if (w p).isDust then dustTarget w st p else st.level p⟩

/-- Every dust cell starts at 0, then `n` passes. -/
def dustIter (st : State) : Nat → State
  | 0 => ⟨st.lit, fun p => if (w p).isDust then 0 else st.level p⟩
  | n + 1 => dustStep w (dustIter st n)

/-- Dust relaxation with the pass bound `15 · |cells|`. -/
def settleDust (cells : List Pos) (st : State) : State :=
  dustIter w st (15 * cells.length)

/-- Sum of the dust levels over a list of cells. -/
def dsum (a : State) : List Pos → Nat
  | [] => 0
  | p :: ps => (if (w p).isDust then a.level p else 0) + dsum a ps

/-- `a`'s dust levels are pointwise at most `b`'s. -/
def LevLE (a b : State) : Prop :=
  ∀ p, (w p).isDust = true → a.level p ≤ b.level p

end Relax

variable {w : World}

theorem dustIter_lit (st : State) (n : Nat) : (dustIter w st n).lit = st.lit := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih

theorem dustIter_nondust (st : State) (n : Nat) {p : Pos} (hp : (w p).isDust = false) :
    (dustIter w st n).level p = st.level p := by
  induction n with
  | zero => simp [dustIter, hp]
  | succ n ih => simp [dustIter, dustStep, hp, ih]

theorem foldl_max_mono {α : Type} {f g : α → Nat} {l : List α} (h : ∀ x ∈ l, f x ≤ g x)
    {i j : Nat} (hij : i ≤ j) :
    l.foldl (fun m y => max m (f y)) i ≤ l.foldl (fun m y => max m (g y)) j := by
  induction l generalizing i j with
  | nil => exact hij
  | cons x xs ih =>
    simp only [List.foldl_cons]
    apply ih (fun y hy => h y (by simp [hy]))
    have := h x (by simp)
    omega

theorem foldl_max_le {α : Type} {f : α → Nat} {l : List α} {B i : Nat} (hi : i ≤ B)
    (h : ∀ x ∈ l, f x ≤ B) : l.foldl (fun m y => max m (f y)) i ≤ B := by
  induction l generalizing i with
  | nil => exact hi
  | cons x xs ih =>
    simp only [List.foldl_cons]
    apply ih _ (fun y hy => h y (by simp [hy]))
    have := h x (by simp)
    omega

theorem dustTarget_mono {a b : State} (hlit : a.lit = b.lit) (hle : LevLE w a b) (p : Pos) :
    dustTarget w a p ≤ dustTarget w b p := by
  have hg : GateAgree w a b := fun q _ => by rw [hlit]
  unfold dustTarget
  rw [driven_congr hg p]
  split
  · exact Nat.le_refl _
  · apply foldl_max_mono _ (Nat.le_refl _)
    intro n hn
    have := hle n (mem_dustNeighbors_isDust hn)
    omega

theorem dustTarget_le {a : State} (h : ∀ q, (w q).isDust = true → a.level q ≤ 15) (p : Pos) :
    dustTarget w a p ≤ 15 := by
  unfold dustTarget
  split
  · exact Nat.le_refl _
  · apply foldl_max_le (Nat.zero_le _)
    intro n hn
    have := h n (mem_dustNeighbors_isDust hn)
    omega

theorem dustIter_le (st : State) (n : Nat) :
    ∀ q, (w q).isDust = true → (dustIter w st n).level q ≤ 15 := by
  induction n with
  | zero => intro q hq; simp [dustIter, hq]
  | succ n ih => intro q hq; simpa [dustIter, dustStep, hq] using dustTarget_le ih q

theorem dustIter_mono (st : State) (n : Nat) :
    LevLE w (dustIter w st n) (dustIter w st (n + 1)) := by
  induction n with
  | zero => intro q hq; simp [dustIter, hq]
  | succ n ih =>
    intro q hq
    simp only [dustIter, dustStep, hq, ite_true]
    exact dustTarget_mono (by rw [dustIter_lit, dustIter_lit]) ih q

theorem dustStep_fixed {a : State} (h : DustSettled w a) : dustStep w a = a := by
  cases a with
  | mk lit level =>
    simp only [dustStep, State.mk.injEq, true_and]
    funext p
    split
    · next hp => exact (h p hp).symm
    · rfl

theorem dustIter_stays (st : State) {n : Nat} (h : DustSettled w (dustIter w st n)) :
    ∀ m, n ≤ m → dustIter w st m = dustIter w st n := by
  intro m hm
  induction m with
  | zero =>
    have : n = 0 := by omega
    subst this; rfl
  | succ m ih =>
    rcases Nat.eq_or_lt_of_le hm with heq | hlt
    · rw [heq]
    · show dustStep w (dustIter w st m) = _
      rw [ih (by omega), dustStep_fixed h]

theorem dsum_le {a b : State} (h : LevLE w a b) (l : List Pos) : dsum w a l ≤ dsum w b l := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons p ps ih =>
    simp only [dsum]
    by_cases hp : (w p).isDust = true
    · have := h p hp
      simp only [hp, ite_true]
      omega
    · simp only [hp]
      simp only [Bool.false_eq_true, ite_false]
      omega

theorem dsum_lt {a b : State} (h : LevLE w a b) {l : List Pos} {p : Pos} (hp : p ∈ l)
    (hd : (w p).isDust = true) (hlt : a.level p < b.level p) : dsum w a l < dsum w b l := by
  induction l with
  | nil => simp at hp
  | cons q qs ih =>
    simp only [dsum]
    rcases List.mem_cons.1 hp with rfl | hq
    · have := dsum_le h qs
      simp only [hd, ite_true]
      omega
    · have := ih hq
      by_cases hqd : (w q).isDust = true
      · have := h q hqd
        simp only [hqd, ite_true]
        omega
      · simp only [hqd, Bool.false_eq_true, ite_false]
        omega

theorem dsum_bound {a : State} (h : ∀ q, (w q).isDust = true → a.level q ≤ 15) (l : List Pos) :
    dsum w a l ≤ 15 * l.length := by
  induction l with
  | nil => simp [dsum]
  | cons p ps ih =>
    simp only [dsum, List.length_cons]
    by_cases hp : (w p).isDust = true
    · have := h p hp
      simp only [hp, ite_true]
      omega
    · simp only [hp, Bool.false_eq_true, ite_false]
      omega

/-- If a pass does not raise the sum over `cells`, the state was already dust-settled. -/
theorem dustSettled_of_dsum {cells : List Pos} (hfin : FiniteWorld w cells) {a : State}
    (hle : LevLE w a (dustStep w a)) (hsum : dsum w (dustStep w a) cells ≤ dsum w a cells) :
    DustSettled w a := by
  intro p hp
  have hc : p ∈ cells := by
    by_cases hc : p ∈ cells
    · exact hc
    · simp [hfin p hc, Block.isDust] at hp
  have h1 := hle p hp
  simp only [dustStep, hp, ite_true] at h1
  rcases Nat.eq_or_lt_of_le h1 with heq | hlt
  · exact heq
  · exfalso
    have := dsum_lt hle hc hp (by simpa [dustStep, hp] using hlt)
    omega

/-- **Dust relaxation terminates** within `15 · |cells|` passes. -/
theorem settleDust_dustSettled {cells : List Pos} (hfin : FiniteWorld w cells) (st : State) :
    DustSettled w (settleDust w cells st) := by
  unfold settleDust
  generalize hN : 15 * cells.length = N
  by_cases h : DustSettled w (dustIter w st N)
  · exact h
  · exfalso
    -- no earlier iterate is settled either
    have hnot : ∀ m, m ≤ N → ¬ DustSettled w (dustIter w st m) := by
      intro m hm hs
      exact h (by rw [dustIter_stays st hs N hm]; exact hs)
    -- so every pass up to `N` raises the sum by at least one
    have grow : ∀ m, m ≤ N + 1 → m ≤ dsum w (dustIter w st m) cells := by
      intro m
      induction m with
      | zero => intro _; exact Nat.zero_le _
      | succ m ih =>
        intro hm
        have := ih (by omega)
        have hstep : dsum w (dustIter w st m) cells < dsum w (dustIter w st (m + 1)) cells := by
          apply Nat.lt_of_not_le
          intro hle
          exact hnot m (by omega) (dustSettled_of_dsum hfin (dustIter_mono st m) hle)
        omega
    have h1 := grow (N + 1) (Nat.le_refl _)
    have h2 := dsum_bound (w := w) (dustIter_le (w := w) st (N + 1)) cells
    omega

theorem settleDust_lit (cells : List Pos) (st : State) : (settleDust w cells st).lit = st.lit :=
  dustIter_lit st _

theorem settleDust_nondust (cells : List Pos) (st : State) {p : Pos}
    (hp : (w p).isDust = false) : (settleDust w cells st).level p = st.level p :=
  dustIter_nondust st _ hp

/-! ## Firing -/

section Fire

variable (w : World) (input : Pos → Bool) (rep : Pos → Nat) (cells : List Pos)

/-- Gate `p` takes its target, then the dust relaxes. -/
def fireOne (p : Pos) (a : State) : State :=
  settleDust w cells ⟨fun q => if q = p then gateTarget w input a p else a.lit q, a.level⟩

/-- Fire a list of gates one after another. -/
def fireAll : List Pos → State → State
  | [], a => a
  | p :: ps, a => fireAll ps (fireOne w input cells p a)

end Fire

variable {input : Pos → Bool} {rep : Pos → Nat} {cells : List Pos}

theorem fireStep_fireOne (hfin : FiniteWorld w cells) (p : Pos) (a : State) :
    FireStep w input p a (fireOne w input cells p a) := by
  refine ⟨fun q => ?_, settleDust_dustSettled hfin _, fun q hq => ?_⟩
  · simp [fireOne, settleDust_lit]
  · simp [fireOne, settleDust_nondust _ _ hq]

theorem fireSeq_fireAll (hfin : FiniteWorld w cells) (order : List Pos) (a : State) :
    FireSeq w input order a (fireAll w input cells order a) := by
  induction order generalizing a with
  | nil => exact FireSeq.nil a
  | cons p ps ih => exact FireSeq.cons (fireStep_fireOne hfin p a) (ih _)

/-- Every order of firings can be carried out: the intermediate states exist. -/
theorem fireSeq_exists (hfin : FiniteWorld w cells) (order : List Pos) (a : State) :
    ∃ b, FireSeq w input order a b :=
  ⟨_, fireSeq_fireAll hfin order a⟩

/-! ## Due sets -/

/-- Pending updates are only on gates. -/
def PendGates (w : World) (pend : Pos → Option Nat) : Prop :=
  ∀ p k, pend p = some k → isGate w p = true

theorem tick_pendGates {s s' : TState} (h : Tick w input rep s s') (hp : PendGates w s.pend) :
    PendGates w s'.pend := by
  obtain ⟨_, _, _, _, hpend⟩ := h
  intro p k hk
  rw [hpend p] at hk
  unfold nextPend at hk
  split at hk
  next j heq => exact hp p (j + 2) heq
  next =>
    cases hg : isGate w p with
    | true => rfl
    | false =>
      rw [gateTarget_of_not_gate hg] at hk
      simp at hk

theorem mem_of_isGate (hfin : FiniteWorld w cells) {p : Pos} (h : isGate w p = true) :
    p ∈ cells := by
  by_cases hc : p ∈ cells
  · exact hc
  · simp [isGate, hfin p hc] at h

/-- Remove repeated entries (keeps the last copy). -/
def dedup : List Pos → List Pos
  | [] => []
  | x :: xs => if x ∈ xs then dedup xs else x :: dedup xs

theorem mem_dedup {p : Pos} {l : List Pos} : p ∈ dedup l ↔ p ∈ l := by
  induction l with
  | nil => simp [dedup]
  | cons x xs ih =>
    unfold dedup
    split
    · next hx =>
      rw [ih]
      constructor
      · intro h; exact List.mem_cons_of_mem _ h
      · intro h
        rcases List.mem_cons.1 h with rfl | h
        · exact hx
        · exact h
    · simp [ih]

theorem nodup_dedup (l : List Pos) : (dedup l).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
    unfold dedup
    split
    · exact ih
    · next hx => exact List.nodup_cons.2 ⟨fun h => hx (mem_dedup.1 h), ih⟩

/-- The due updates of a tick, in cell order. -/
def dueList (cells : List Pos) (pend : Pos → Option Nat) : List Pos :=
  (dedup cells).filter (fun p => isDue (pend p))

theorem dueList_nodup (cells : List Pos) (pend : Pos → Option Nat) :
    (dueList cells pend).Nodup :=
  List.Pairwise.filter _ (nodup_dedup cells)

theorem mem_dueList (hfin : FiniteWorld w cells) {pend : Pos → Option Nat}
    (hp : PendGates w pend) (p : Pos) : p ∈ dueList cells pend ↔ isDue (pend p) = true := by
  unfold dueList
  rw [List.mem_filter, mem_dedup]
  constructor
  · exact fun h => h.2
  · intro h
    refine ⟨?_, h⟩
    cases hq : pend p with
    | none => simp [hq, isDue] at h
    | some k => exact mem_of_isGate hfin (hp p k hq)

/-- **The due set is finite**: a duplicate-free list of exactly the due updates. -/
theorem due_finite (hfin : FiniteWorld w cells) {pend : Pos → Option Nat} (hp : PendGates w pend) :
    ∃ order : List Pos, order.Nodup ∧ ∀ p, p ∈ order ↔ isDue (pend p) = true :=
  ⟨_, dueList_nodup cells pend, mem_dueList hfin hp⟩

/-! ## Ticks and runs -/

section Step

variable (w : World) (input : Pos → Bool) (rep : Pos → Nat) (cells : List Pos)

/-- One tick that fires `order`, then advances the pending counters. -/
def stepWith (order : List Pos) (s : TState) : TState :=
  let mid := fireAll w input cells order s.st
  ⟨mid, nextPend w input rep s.pend mid⟩

/--
The run that fires the due updates of tick `t` in the order `ord t s due`
(`s` the state at tick `t`, `due` the due list in cell order).
-/
def runWith (ord : Nat → TState → List Pos → List Pos) (s0 : TState) : Nat → TState
  | 0 => s0
  | t + 1 =>
    let s := runWith ord s0 t
    stepWith w input rep cells (ord t s (dueList cells s.pend)) s

/-- The deterministic run: due updates fire in cell order. -/
def runDet (s0 : TState) : Nat → TState :=
  runWith w input rep cells (fun _ _ l => l) s0

end Step

/-- Firing any duplicate-free list of exactly the due updates is a tick. -/
theorem tick_stepWith (hfin : FiniteWorld w cells) {order : List Pos} {s : TState}
    (hnd : order.Nodup) (hmem : ∀ p, p ∈ order ↔ isDue (s.pend p) = true) :
    Tick w input rep s (stepWith w input rep cells order s) :=
  ⟨order, hnd, hmem, fireSeq_fireAll hfin order s.st, fun _ => rfl⟩

/-- **Progress, any order.** Every valid firing order of a tick can be carried out. -/
theorem tick_exists_order (hfin : FiniteWorld w cells) {order : List Pos} {s : TState}
    (hnd : order.Nodup) (hmem : ∀ p, p ∈ order ↔ isDue (s.pend p) = true) :
    ∃ s', FireSeq w input order s.st s'.st ∧ Tick w input rep s s' :=
  ⟨_, fireSeq_fireAll hfin order s.st, tick_stepWith hfin hnd hmem⟩

/-- **Progress.** In a finite world every tick-boundary state has a successor. -/
theorem tick_exists (hfin : FiniteWorld w cells) {s : TState} (hp : PendGates w s.pend) :
    ∃ s', Tick w input rep s s' :=
  ⟨_, tick_stepWith (cells := cells) hfin (dueList_nodup cells s.pend) (mem_dueList hfin hp)⟩

/-- `runWith` is a run whenever `ord` permutes the due list. -/
theorem runWith_isRun (hfin : FiniteWorld w cells) {ord : Nat → TState → List Pos → List Pos}
    (hord : ∀ t s l, (ord t s l).Perm l) {s0 : TState} (h0 : PendGates w s0.pend) :
    IsRun w input rep (runWith w input rep cells ord s0) := by
  have key : ∀ t, PendGates w (runWith w input rep cells ord s0 t).pend ∧
      Tick w input rep (runWith w input rep cells ord s0 t)
        (runWith w input rep cells ord s0 (t + 1)) := by
    intro t
    induction t with
    | zero =>
      refine ⟨h0, ?_⟩
      have hperm := hord 0 s0 (dueList cells s0.pend)
      exact tick_stepWith hfin (hperm.nodup_iff.2 (dueList_nodup _ _))
        (fun p => hperm.mem_iff.trans (mem_dueList hfin h0 p))
    | succ t ih =>
      have hpg := tick_pendGates ih.2 ih.1
      refine ⟨hpg, ?_⟩
      have hperm := hord (t + 1) (runWith w input rep cells ord s0 (t + 1))
        (dueList cells (runWith w input rep cells ord s0 (t + 1)).pend)
      exact tick_stepWith hfin (hperm.nodup_iff.2 (dueList_nodup _ _))
        (fun p => hperm.mem_iff.trans (mem_dueList hfin hpg p))
  exact fun t => (key t).2

theorem runDet_isRun (hfin : FiniteWorld w cells) {s0 : TState} (h0 : PendGates w s0.pend) :
    IsRun w input rep (runDet w input rep cells s0) :=
  runWith_isRun hfin (fun _ _ l => List.Perm.refl l) h0

/-! ## S-c without the run hypothesis -/

variable {stage : Pos → Nat}

/-- **S-c, unconditional.** Every scheduler's run of a finite staged world settles. -/
theorem converges_runWith (hfin : FiniteWorld w cells) (hst : Staged w input stage) {S : Nat}
    (hS : ∀ g, isGate w g = true → stage g ≤ S) {cost : Nat → Nat}
    (hcost : ∀ g, isGate w g = true → gateDelay w rep g + 1 ≤ cost (stage g))
    {ord : Nat → TState → List Pos → List Pos} (hord : ∀ t s l, (ord t s l).Perm l)
    {s0 : TState} (hd0 : DustSettled w s0.st) (hp0 : PendOK w rep s0.pend)
    (hg0 : PendGates w s0.pend) :
    ∀ t, costSum cost (S + 1) ≤ t → Settled w (runWith w input rep cells ord s0 t).st input :=
  converges hst hS hcost (runWith_isRun hfin hord hg0) hd0 hp0

/-- A run from `s0` exists and settles from tick `costSum cost (S + 1)` on. -/
theorem run_exists_settles (hfin : FiniteWorld w cells) (hst : Staged w input stage) {S : Nat}
    (hS : ∀ g, isGate w g = true → stage g ≤ S) {cost : Nat → Nat}
    (hcost : ∀ g, isGate w g = true → gateDelay w rep g + 1 ≤ cost (stage g))
    {s0 : TState} (hd0 : DustSettled w s0.st) (hp0 : PendOK w rep s0.pend)
    (hg0 : PendGates w s0.pend) :
    ∃ r : Nat → TState, r 0 = s0 ∧ IsRun w input rep r ∧
      ∀ t, costSum cost (S + 1) ≤ t → Settled w (r t).st input :=
  ⟨runDet w input rep cells s0, rfl, runDet_isRun hfin hg0,
    converges_runWith hfin hst hS hcost (fun _ _ l => List.Perm.refl l) hd0 hp0 hg0⟩

theorem quiet_pendOK (st : State) : PendOK w rep (quiet st).pend := by
  intro p k h; simp [quiet] at h

theorem quiet_pendGates (st : State) : PendGates w (quiet st).pend := by
  intro p k h; simp [quiet] at h

/-- Stages and delays of a finite world are bounded. -/
theorem gate_bounds (hfin : FiniteWorld w cells) (f : Pos → Nat) :
    ∃ B, ∀ g, isGate w g = true → f g ≤ B := by
  obtain ⟨B, hB⟩ := list_bound f cells
  exact ⟨B, fun g hg => hB g (mem_of_isGate hfin hg)⟩

/--
**Existence of the settled state.** A finite staged world has a settled state for
every lever input; with `settled_unique` it is unique on gates and dust.
-/
theorem settled_exists (hfin : FiniteWorld w cells) (hst : Staged w input stage) :
    ∃ st, Settled w st input := by
  let rep : Pos → Nat := fun _ => 1
  obtain ⟨S, hS⟩ := gate_bounds hfin stage
  obtain ⟨D, hD⟩ := gate_bounds hfin (gateDelay w rep)
  let s0 := quiet (settleDust w cells ⟨fun _ => false, fun _ => 0⟩)
  refine ⟨(runDet w input rep cells s0 ((S + 1) * (D + 1))).st, ?_⟩
  exact converges_uniform hst hS hD (runDet_isRun hfin (quiet_pendGates _))
    (settleDust_dustSettled hfin _) (quiet_pendOK _) _ (Nat.le_refl _)

end RedstoneFormal.Physics
