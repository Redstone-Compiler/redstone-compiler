import RedstoneFormal.Observation

/-!
# S2 for sequential circuits: hold, set and reset after a lever change

`StateCut.lean` says which states a latch can rest in. This file says where a
run goes when a lever changes, for **every** run (every firing order in every
tick). The setting is the S2 one of `Observation.lean`: the world rests in a
settled state `sa` for the old input `a`, the levers are switched to `b` at tick
0, nothing is pending. A latch is not `Staged`, so `converges`/`arrives` do not
apply; two sufficient conditions replace them.

* **Start (`s2_tick2`).** Tick 0 fires nothing and schedules exactly the changed
  levers (every other gate of a settled state stays stable under any input);
  tick 1 fires them. So at tick 2 the levers show `b` and every other gate still
  shows its value in `sa`. This needs no hypothesis on the world.
* **Forced change (`seq_forced`).** `TimedUnder w b rep F arr` is `Timed` (arrival
  times) restricted to states satisfying an invariant `F`. With
  `F = LeversShow w b` it says: *once the levers show `b`*, every gate reads only
  gates with earlier arrival times, i.e. the new input breaks the loop (set or
  reset of an SR latch). Then every run is at the settled state for `b` from
  tick `2 + A` on (`A` bounds the arrival times). The general form is
  `arrives_under`: `F` closed under firing and true from tick `T0 ≥ 1` on.
* **Hold (`seq_hold`).** If a settled state for `b` agrees with `sa` on every gate
  that is not a lever, the change disturbs nothing: every run is at that state
  from tick 2 on (`run_stays`: a run that reaches a settled state on its gates
  stays there).

The conditions are hypotheses about the world and the input change, checked per
change in the examples (`SeqExamples.lean`); a change that is neither (releasing
both inputs of a set-reset latch at once) is the race the Rust verification also
excludes by changing one input at a time.
-/

namespace RedstoneFormal.Physics

variable {w : World} {input : Pos → Bool} {rep : Pos → Nat}

/-! ## Levers -/

/-- Levers: the input gates. -/
def isLever (w : World) (p : Pos) : Bool :=
  match w p with
  | .switch _ => true
  | _ => false

/-- Every lever shows its input. -/
def LeversShow (w : World) (b : Pos → Bool) (a : State) : Prop :=
  ∀ p, isLever w p = true → a.lit p = b p

theorem gateTarget_lever {i : Pos → Bool} {st : State} {p : Pos} (h : isLever w p = true) :
    gateTarget w i st p = i p := by
  unfold isLever at h
  unfold gateTarget
  split <;> simp_all

theorem isGate_of_isLever {p : Pos} (h : isLever w p = true) : isGate w p = true := by
  unfold isLever at h
  unfold isGate
  split <;> simp_all

theorem leversShow_closed : FireClosed (LeversShow w input) w input := by
  intro p a b hfire _ hf q hq
  rw [hfire.1 q]
  by_cases hqp : q = p
  · subst hqp
    simp only [ite_true]
    exact gateTarget_lever hq
  · simp only [hqp, ite_false]
    exact hf q hq

/-- A settled state shows its input on the levers. -/
theorem leversShow_of_settled {st : State} (h : Settled w st input) : LeversShow w input st :=
  fun p hp => ((settled_iff.1 h).1 p).trans (gateTarget_lever hp)

/-! ## Invariants along a run -/

theorem run_closed {F : State → Prop} (hF : FireClosed F w input) {r : Nat → TState}
    (hrun : IsRun w input rep r) (hd : ∀ t, DustSettled w (r t).st) {T : Nat}
    (hT : F (r T).st) : ∀ t, T ≤ t → F (r t).st := by
  intro t ht
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le ht
  induction n with
  | zero => exact hT
  | succ n ih =>
    obtain ⟨_, _, _, hseq, _⟩ := hrun (T + n)
    exact fireSeq_closed hF hseq (hd _) (ih (by omega))

/-- In a finite world, agreeing on the gates with a settled state is kept by firing. -/
theorem gateAgree_closed {cells : List Pos} (hfin : FiniteWorld w cells) {ref : State}
    (href : Settled w ref input) : FireClosed (fun a => GateAgree w a ref) w input := by
  obtain ⟨hgs, hds⟩ := settled_iff.1 href
  intro p a b hfire ha hf q hq
  rw [hfire.1 q]
  by_cases hqp : q = p
  · subst hqp
    simp only [ite_true]
    rw [gateTarget_congr hf (dust_unique hfin hf ha hds) hq, ← hgs q]
  · simp only [hqp, ite_false]
    exact hf q hq

/-- **A run that reaches a settled state on its gates stays there.** -/
theorem run_stays {cells : List Pos} (hfin : FiniteWorld w cells) {r : Nat → TState}
    (hrun : IsRun w input rep r) (hd : ∀ t, DustSettled w (r t).st) {ref : State}
    (href : Settled w ref input) {T : Nat} (hT : GateAgree w (r T).st ref) :
    ∀ t, T ≤ t → GateAgree w (r t).st ref ∧ DustAgree w (r t).st ref := by
  intro t ht
  have hg := run_closed (gateAgree_closed hfin href) hrun hd hT t ht
  exact ⟨hg, dust_unique hfin hg (hd t) (settled_iff.1 href).2⟩

/-! ## Arrival times under an invariant -/

/-- `Timed`, but only for states satisfying `F`. -/
def TimedUnder (w : World) (input : Pos → Bool) (rep : Pos → Nat) (F : State → Prop)
    (arr : Pos → Nat) : Prop :=
  ∀ g, isGate w g = true → gateDelay w rep g ≤ arr g ∧
    ∀ a b : State, DustSettled w a → DustSettled w b → F a → F b →
      (∀ h, isGate w h = true → arr h + gateDelay w rep g ≤ arr g → a.lit h = b.lit h) →
      gateTarget w input a g = gateTarget w input b g

theorem frozenUnder_closed {F : State → Prop} {arr : Pos → Nat} (hF : FireClosed F w input)
    (htm : TimedUnder w input rep F arr) {ref : State} (href : Settled w ref input) (hfr : F ref)
    (T : Nat) : FireClosed (fun a => F a ∧ ArrFrozen w arr ref T a) w input := by
  obtain ⟨hgs, hds⟩ := settled_iff.1 href
  rintro p a b hfire ha ⟨hf, hfz⟩
  refine ⟨hF p a b hfire ha hf, fun q hq hle => ?_⟩
  rw [hfire.1 q]
  by_cases hqp : q = p
  · subst hqp
    simp only [ite_true]
    rw [(htm q hq).2 a ref ha hds hf hfr (fun h hh hle' => hfz h hh (by omega)), ← hgs q]
  · simp only [hqp, ite_false]
    exact hfz q hq hle

/--
**Arrival under an invariant.** If `F` is closed under firing and holds from tick
`T0 ≥ 1` on, and the world is timed by `arr` on `F`-states, then every gate shows
its value in the settled state `ref` (with `F ref`) from tick `T0 + arr g` on.
-/
theorem arrives_under {F : State → Prop} {arr : Pos → Nat} (hF : FireClosed F w input)
    (htm : TimedUnder w input rep F arr) {r : Nat → TState} (hrun : IsRun w input rep r)
    (hd : ∀ t, DustSettled w (r t).st) (hpend : ∀ t, PendOK w rep (r t).pend)
    {T0 : Nat} (hT0 : 1 ≤ T0) (hfT : ∀ t, T0 ≤ t → F (r t).st)
    {ref : State} (href : Settled w ref input) (hfr : F ref) :
    ∀ T t, T0 + T ≤ t → ArrFrozen w arr ref T (r t).st := by
  have hgs := (settled_iff.1 href).1
  have hds := (settled_iff.1 href).2
  have key : ∀ N T, T < N → ∀ t, T0 + T ≤ t → ArrFrozen w arr ref T (r t).st := by
    intro N
    induction N with
    | zero => intro T hT; omega
    | succ N ih =>
      intro T hT t ht g hg hle
      obtain ⟨hdel, hdep⟩ := htm g hg
      have hpos := gateDelay_pos (w := w) (rep := rep) g
      let Tg := arr g - gateDelay w rep g
      have hTg : Tg < N := by omega
      have hfT' : ∀ t, T0 + Tg ≤ t → F (r t).st ∧ ArrFrozen w arr ref Tg (r t).st :=
        fun t ht => ⟨hfT t (by omega), ih Tg hTg t ht⟩
      have hv : ∀ a, DustSettled w a → (F a ∧ ArrFrozen w arr ref Tg a) →
          gateTarget w input a g = ref.lit g := by
        rintro a ha ⟨hf, hfz⟩
        rw [hdep a ref ha hds hf hfr (fun h hh hle' => hfz h hh (by omega)), ← hgs g]
      exact run_gate_sched (frozenUnder_closed hF htm href hfr Tg) hrun hd hpend
        (T := T0 + Tg) (by omega) hfT' hv t (by omega)
  exact fun T => key (T + 1) T (by omega)

/-- With all arrival times `≤ A`, the run is at `ref` from tick `T0 + A` on. -/
theorem converges_under {cells : List Pos} (hfin : FiniteWorld w cells) {F : State → Prop}
    {arr : Pos → Nat} (hF : FireClosed F w input) (htm : TimedUnder w input rep F arr)
    {A : Nat} (hA : ∀ g, isGate w g = true → arr g ≤ A) {r : Nat → TState}
    (hrun : IsRun w input rep r) (hd : ∀ t, DustSettled w (r t).st)
    (hpend : ∀ t, PendOK w rep (r t).pend) {T0 : Nat} (hT0 : 1 ≤ T0)
    (hfT : ∀ t, T0 ≤ t → F (r t).st) {ref : State} (href : Settled w ref input) (hfr : F ref) :
    ∀ t, T0 + A ≤ t → GateAgree w (r t).st ref ∧ DustAgree w (r t).st ref := by
  intro t ht
  have hg : GateAgree w (r t).st ref :=
    fun g hg => arrives_under hF htm hrun hd hpend hT0 hfT href hfr A t ht g hg (hA g hg)
  exact ⟨hg, dust_unique hfin hg (hd t) (settled_iff.1 href).2⟩

/-! ## The first two ticks after a lever change -/

/-- In a settled state every gate but the levers is stable under any input. -/
theorem stable_of_settled {a b : Pos → Bool} {sa : State} (hsa : Settled w sa a) {p : Pos}
    (hp : isLever w p = false) : sa.lit p = gateTarget w b sa p := by
  have h := (settled_iff.1 hsa).1 p
  unfold gateTarget at h ⊢
  unfold isLever at hp
  cases hw : w p <;> simp_all

/-- Firing levers only: each takes its input, nothing else changes. -/
theorem fireSeq_levers {b : Pos → Bool} {order : List Pos} {x y : State}
    (hseq : FireSeq w b order x y) (hl : ∀ p ∈ order, isLever w p = true) :
    ∀ q, y.lit q = if q ∈ order then b q else x.lit q := by
  induction hseq with
  | nil => intro q; simp
  | @cons p ps x' y' z' hstep _ ih =>
    intro q
    have hp := hl p (by simp)
    rw [ih (fun p' hp' => hl p' (by simp [hp']))]
    rw [hstep.1 q]
    by_cases hqp : q = p
    · subst hqp
      simp [gateTarget_lever hp]
    · by_cases hq : q ∈ ps <;> simp [hqp, hq]

/--
**Ticks 0 and 1.** From `quiet sa` with `sa` settled for `a`, under input `b`, in
every run: at tick 2 the levers show `b` and every other gate shows its value in
`sa`.
-/
theorem s2_tick2 {a b : Pos → Bool} {sa : State} (hsa : Settled w sa a) {r : Nat → TState}
    (h0 : r 0 = quiet sa) (hrun : IsRun w b rep r) :
    ∀ q, (r 2).st.lit q = if isLever w q then b q else sa.lit q := by
  -- tick 0: nothing is due
  obtain ⟨o0, -, hmem0, hseq0, hpend0⟩ := hrun 0
  rw [h0] at hmem0 hseq0 hpend0
  have ho0 : o0 = [] := by
    cases o0 with
    | nil => rfl
    | cons p ps => simpa [quiet, isDue] using (hmem0 p).1 (by simp)
  subst ho0
  have hst1 : (r 1).st = sa := fireSeq_nil_eq hseq0
  have hp1 : ∀ p, (r 1).pend p =
      if sa.lit p = gateTarget w b sa p then none else some (gateDelay w rep p) := by
    intro p
    rw [hpend0 p, hst1]
    rfl
  -- tick 1: exactly the changed levers fire
  obtain ⟨o1, -, hmem1, hseq1, -⟩ := hrun 1
  rw [hst1] at hseq1
  have hlev : ∀ p ∈ o1, isLever w p = true := by
    intro p hp
    have hdue := (hmem1 p).1 hp
    rw [hp1 p] at hdue
    cases hl : isLever w p with
    | true => rfl
    | false =>
      rw [← stable_of_settled hsa hl] at hdue
      simp [isDue] at hdue
  intro q
  rw [fireSeq_levers hseq1 hlev q]
  cases hl : isLever w q with
  | true =>
    by_cases hq : q ∈ o1
    · simp [hq]
    · simp only [hq, ite_false, ite_true]
      have hnd : ¬ isDue ((r 1).pend q) = true := fun h => hq ((hmem1 q).2 h)
      rw [hp1 q] at hnd
      by_cases hs : sa.lit q = gateTarget w b sa q
      · rw [hs, gateTarget_lever hl]
      · exfalso
        apply hnd
        simp only [hs, ite_false, isDue]
        have : gateDelay w rep q = 1 := by
          unfold isLever at hl
          unfold gateDelay
          split <;> simp_all
        rw [this]
        decide
  | false =>
    have hq : q ∉ o1 := fun h => by simp [hlev q h] at hl
    simp [hq]

/-- From tick 2 on the levers show `b`. -/
theorem s2_levers {a b : Pos → Bool} {sa : State} (hsa : Settled w sa a) {r : Nat → TState}
    (h0 : r 0 = quiet sa) (hrun : IsRun w b rep r) :
    ∀ t, 2 ≤ t → LeversShow w b (r t).st := by
  have hd : ∀ t, DustSettled w (r t).st :=
    run_dustSettled hrun (by rw [h0]; exact (settled_iff.1 hsa).2)
  refine run_closed leversShow_closed hrun hd (T := 2) ?_
  intro p hp
  rw [s2_tick2 hsa h0 hrun p, hp]
  rfl

/-! ## Forced changes and holds -/

/--
**Forced change (set / reset).** The world rests in `sa`, settled for `a`; the
levers switch to `b`. If, once the levers show `b`, the world is timed by `arr`
(arrival times `≤ A`), then every run is at the settled state `ref` for `b` from
tick `2 + A` on, on every gate and dust level.
-/
theorem seq_forced {cells : List Pos} (hfin : FiniteWorld w cells) {a b : Pos → Bool}
    {sa : State} (hsa : Settled w sa a) {arr : Pos → Nat}
    (htm : TimedUnder w b rep (LeversShow w b) arr) {A : Nat}
    (hA : ∀ g, isGate w g = true → arr g ≤ A) {r : Nat → TState} (h0 : r 0 = quiet sa)
    (hrun : IsRun w b rep r) {ref : State} (href : Settled w ref b) :
    ∀ t, 2 + A ≤ t → GateAgree w (r t).st ref ∧ DustAgree w (r t).st ref := by
  have hd : ∀ t, DustSettled w (r t).st :=
    run_dustSettled hrun (by rw [h0]; exact (settled_iff.1 hsa).2)
  have hp : ∀ t, PendOK w rep (r t).pend := run_pendOK hrun (by rw [h0]; exact quiet_pendOK sa)
  exact converges_under hfin leversShow_closed htm hA hrun hd hp (by decide)
    (s2_levers hsa h0 hrun) href (leversShow_of_settled href)

/--
**Hold.** If a settled state `ref` for `b` agrees with `sa` on every gate that is
not a lever, every run is at `ref` from tick 2 on.
-/
theorem seq_hold {cells : List Pos} (hfin : FiniteWorld w cells) {a b : Pos → Bool}
    {sa : State} (hsa : Settled w sa a) {r : Nat → TState} (h0 : r 0 = quiet sa)
    (hrun : IsRun w b rep r) {ref : State} (href : Settled w ref b)
    (hagree : ∀ p, isGate w p = true → isLever w p = false → ref.lit p = sa.lit p) :
    ∀ t, 2 ≤ t → GateAgree w (r t).st ref ∧ DustAgree w (r t).st ref := by
  have hd : ∀ t, DustSettled w (r t).st :=
    run_dustSettled hrun (by rw [h0]; exact (settled_iff.1 hsa).2)
  refine run_stays hfin hrun hd href (T := 2) (fun p hp => ?_)
  rw [s2_tick2 hsa h0 hrun p]
  cases hl : isLever w p with
  | true => exact (leversShow_of_settled href p hl).symm
  | false => exact (hagree p hp hl).symm

end RedstoneFormal.Physics
