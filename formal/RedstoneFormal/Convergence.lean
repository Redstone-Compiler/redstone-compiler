import RedstoneFormal.Uniqueness

/-!
# S-c: every tick run of a staged world reaches the settled state and stays

A *run* is a sequence of tick-boundary states `r 0, r 1, …` with
`Tick (r t) (r (t+1))` for every `t`; each tick may fire its due updates in a
different order. The run starts from any dust-settled state whose pending
counters are at most the gate delays (`PendOK`); gate outputs, dust levels and
pending updates are otherwise arbitrary.

`converges`: if the world is `Staged` with stages at most `S`, and `cost j`
bounds `gateDelay g + 1` for the gates of stage `j`, then from tick
`costSum cost (S + 1) = cost 0 + … + cost S` on, every state of the run is
settled. With torches and levers only every `gateDelay` is 1, so
`2 * (S + 1)` ticks suffice. `converges_unique` adds `FiniteWorld` and concludes
that from that tick on the run agrees with *every* settled state on all gate
outputs and dust levels, i.e. it sits in the unique one (S-b).

The proof is the stage induction of the design document: once the gates below
stage `k` are frozen at stable values, every stage-`k` gate has a constant target
in every intermediate state of every later tick, so after at most
`gateDelay + 1` ticks it shows that target and never changes again.

The run's existence (progress of `Tick`) is not proved here: a tick needs a
dust-settled state after each firing and a finite list of due updates.
-/

namespace RedstoneFormal.Physics

section Invariants

variable (w : World) (input : Pos → Bool) (rep : Pos → Nat) (stage : Pos → Nat)

/-- Gates below stage `k` show the values `v`. -/
def Frozen (k : Nat) (v : Pos → Bool) (a : State) : Prop :=
  ∀ h, isGate w h = true → stage h < k → a.lit h = v h

/-- A dust-settled reference state whose gates below stage `k` are stable. -/
def RefOK (k : Nat) (R : State) : Prop :=
  DustSettled w R ∧ ∀ h, isGate w h = true → stage h < k → gateTarget w input R h = R.lit h

/-- Pending counters never exceed the delay that scheduled them. -/
def PendOK (pend : Pos → Option Nat) : Prop :=
  ∀ p k, pend p = some k → k ≤ gateDelay w rep p

/-- `cost 0 + … + cost (k-1)`. -/
def costSum (cost : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => costSum cost k + cost k

end Invariants

theorem costSum_mono (cost : Nat → Nat) {j k : Nat} (h : j ≤ k) : costSum cost j ≤ costSum cost k := by
  induction k with
  | zero => simp_all
  | succ k ih =>
    rcases Nat.eq_or_lt_of_le h with rfl | hlt
    · exact Nat.le_refl _
    · simp only [costSum]
      exact Nat.le_trans (ih (by omega)) (Nat.le_add_right _ _)

theorem costSum_const (c : Nat) (k : Nat) : costSum (fun _ => c) k = k * c := by
  induction k with
  | zero => simp [costSum]
  | succ k ih => simp [costSum, ih, Nat.succ_mul]

variable {w : World} {input : Pos → Bool} {rep : Pos → Nat} {stage : Pos → Nat}

/-! ## Basic facts about firings and ticks -/

theorem fireSeq_dustSettled {order : List Pos} {a b : State}
    (h : FireSeq w input order a b) (ha : DustSettled w a) : DustSettled w b := by
  induction h with
  | nil => exact ha
  | cons hs _ ih => exact ih hs.2.1

theorem tick_dustSettled {s s' : TState} (h : Tick w input rep s s')
    (hd : DustSettled w s.st) : DustSettled w s'.st := by
  obtain ⟨_, _, _, hseq, _⟩ := h
  exact fireSeq_dustSettled hseq hd

theorem gateDelay_pos (p : Pos) : 1 ≤ gateDelay w rep p := by
  unfold gateDelay
  split
  · exact Nat.le_max_left _ _
  · exact Nat.le_refl _

theorem tick_pendOK {s s' : TState} (h : Tick w input rep s s')
    (hp : PendOK w rep s.pend) : PendOK w rep s'.pend := by
  obtain ⟨_, _, _, _, hpend⟩ := h
  intro p k hk
  rw [hpend p] at hk
  unfold nextPend at hk
  split at hk
  next j heq =>
    have := hp p (j + 2) heq
    simp only [Option.some.injEq] at hk
    omega
  next =>
    split at hk
    · simp at hk
    · simp only [Option.some.injEq] at hk
      omega

/-! ## Frozen lower stages -/

section Frozen

variable {k : Nat} {R : State}

/-- With the gates below stage `k` frozen, a gate of stage `≤ k` has the same target as in `R`. -/
theorem target_frozen (hst : Staged w input stage) (hR : RefOK w input stage k R) {a : State}
    (ha : DustSettled w a) (hf : Frozen w stage k R.lit a) {g : Pos} (hg : isGate w g = true)
    (hk : stage g ≤ k) : gateTarget w input a g = gateTarget w input R g :=
  hst g hg a R ha hR.1 (fun h hh hlt => hf h hh (by omega))

theorem fireStep_frozen (hst : Staged w input stage) (hR : RefOK w input stage k R)
    {p : Pos} {a b : State} (hfire : FireStep w input p a b) (ha : DustSettled w a)
    (hf : Frozen w stage k R.lit a) : Frozen w stage k R.lit b := by
  intro h hh hlt
  rw [hfire.1 h]
  by_cases hhp : h = p
  · subst hhp
    simp only [ite_true]
    rw [target_frozen hst hR ha hf hh (Nat.le_of_lt hlt), hR.2 h hh hlt]
  · simp only [hhp, ite_false]
    exact hf h hh hlt

theorem fireSeq_frozen (hst : Staged w input stage) (hR : RefOK w input stage k R)
    {order : List Pos} {a b : State} (hseq : FireSeq w input order a b)
    (ha : DustSettled w a) (hf : Frozen w stage k R.lit a) : Frozen w stage k R.lit b := by
  induction hseq with
  | nil => exact hf
  | cons hs _ ih => exact ih hs.2.1 (fireStep_frozen hst hR hs ha hf)

theorem tick_frozen (hst : Staged w input stage) (hR : RefOK w input stage k R)
    {s s' : TState} (h : Tick w input rep s s') (hd : DustSettled w s.st)
    (hf : Frozen w stage k R.lit s.st) : Frozen w stage k R.lit s'.st := by
  obtain ⟨_, _, _, hseq, _⟩ := h
  exact fireSeq_frozen hst hR hseq hd hf

/--
A gate `g` whose target is `v` in every dust-settled frozen state: firing it gives
`v`, `v` is kept, and a gate that does not fire keeps its output.
-/
theorem fireSeq_gate (hst : Staged w input stage) (hR : RefOK w input stage k R)
    {g : Pos} {v : Bool}
    (hv : ∀ a, DustSettled w a → Frozen w stage k R.lit a → gateTarget w input a g = v)
    {order : List Pos} {a b : State} (hseq : FireSeq w input order a b)
    (ha : DustSettled w a) (hf : Frozen w stage k R.lit a) :
    (g ∈ order → b.lit g = v) ∧ (a.lit g = v → b.lit g = v) ∧ (g ∉ order → b.lit g = a.lit g) := by
  induction hseq with
  | nil a => exact ⟨fun h => by simp at h, id, fun _ => rfl⟩
  | @cons p ps a b c hs _ ih =>
    have hb := hs.2.1
    have hfb := fireStep_frozen hst hR hs ha hf
    obtain ⟨ih1, ih2, ih3⟩ := ih hb hfb
    have hbg : b.lit g = if g = p then gateTarget w input a p else a.lit g := hs.1 g
    refine ⟨fun hmem => ?_, fun hag => ?_, fun hnot => ?_⟩
    · by_cases hgp : g = p
      · subst hgp
        apply ih2
        rw [hbg]
        simpa using hv a ha hf
      · exact ih1 (by simpa [hgp] using hmem)
    · apply ih2
      rw [hbg]
      by_cases hgp : g = p
      · subst hgp; simpa using hv a ha hf
      · simpa [hgp] using hag
    · have hgp : g ≠ p := fun h => hnot (by simp [h])
      rw [ih3 (fun h => hnot (by simp [h])), hbg]
      simp [hgp]

/-- One tick, seen from a gate whose target is fixed at `v`. -/
theorem tick_gate (hst : Staged w input stage) (hR : RefOK w input stage k R)
    {g : Pos} {v : Bool}
    (hv : ∀ a, DustSettled w a → Frozen w stage k R.lit a → gateTarget w input a g = v)
    {s s' : TState} (h : Tick w input rep s s') (hd : DustSettled w s.st)
    (hf : Frozen w stage k R.lit s.st) :
    (s.st.lit g = v → s'.st.lit g = v) ∧
      (s.st.lit g ≠ v → s'.st.lit g = v ∨
        (∃ j, s.pend g = some (j + 2) ∧ s'.pend g = some (j + 1)) ∨
        (s.pend g = none ∧ s'.pend g = some (gateDelay w rep g))) := by
  obtain ⟨order, _, hmem, hseq, hpend⟩ := h
  obtain ⟨h1, h2, h3⟩ := fireSeq_gate hst hR hv hseq hd hf
  refine ⟨h2, fun hne => ?_⟩
  by_cases hdue : isDue (s.pend g) = true
  · exact Or.inl (h1 ((hmem g).2 hdue))
  · right
    have hnot : g ∉ order := fun hm => hdue ((hmem g).1 hm)
    have hlit : s'.st.lit g = s.st.lit g := h3 hnot
    have hd' := fireSeq_dustSettled hseq hd
    have hf' := fireSeq_frozen hst hR hseq hd hf
    have htarget := hv s'.st hd' hf'
    have hp := hpend g
    unfold nextPend at hp
    cases hpg : s.pend g with
    | none =>
      right
      refine ⟨rfl, ?_⟩
      rw [hp, hpg]
      simp only
      rw [htarget, hlit]
      simp [hne]
    | some j =>
      rw [hpg] at hp hdue
      match j, hp, hdue with
      | 0, _, hdue => simp [isDue] at hdue
      | 1, _, hdue => simp [isDue] at hdue
      | j + 2, hp, _ => exact Or.inl ⟨j, rfl, hp⟩

end Frozen

/-! ## Runs -/

/-- A run: consecutive states are related by `Tick` (each with its own firing order). -/
def IsRun (w : World) (input : Pos → Bool) (rep : Pos → Nat) (r : Nat → TState) : Prop :=
  ∀ t, Tick w input rep (r t) (r (t + 1))

section Run

variable {r : Nat → TState}

theorem run_dustSettled (hrun : IsRun w input rep r) (hd0 : DustSettled w (r 0).st) :
    ∀ t, DustSettled w (r t).st := by
  intro t
  induction t with
  | zero => exact hd0
  | succ t ih => exact tick_dustSettled (hrun t) ih

theorem run_pendOK (hrun : IsRun w input rep r) (hp0 : PendOK w rep (r 0).pend) :
    ∀ t, PendOK w rep (r t).pend := by
  intro t
  induction t with
  | zero => exact hp0
  | succ t ih => exact tick_pendOK (hrun t) ih

variable {k : Nat} {R : State}

theorem run_frozen (hst : Staged w input stage) (hR : RefOK w input stage k R)
    (hrun : IsRun w input rep r) (hd : ∀ t, DustSettled w (r t).st) {T : Nat}
    (hT : Frozen w stage k R.lit (r T).st) : ∀ t, T ≤ t → Frozen w stage k R.lit (r t).st := by
  intro t ht
  induction t with
  | zero =>
    have : T = 0 := by omega
    subst this; exact hT
  | succ t ih =>
    rcases Nat.eq_or_lt_of_le ht with h | h
    · rw [← h]; exact hT
    · exact tick_frozen hst hR (hrun t) (hd t) (ih (by omega))

/--
How many ticks gate `g` may still need: 0 if it shows `v`, otherwise its pending
counter (at least 1), or `gateDelay + 1` if nothing is pending.
-/
def wait (rep : Pos → Nat) (g : Pos) (v : Bool) (s : TState) : Nat :=
  if s.st.lit g = v then 0
  else match s.pend g with
    | some j => max j 1
    | none => gateDelay w rep g + 1

/-- After `T`, a gate of stage `k` reaches its frozen target within `gateDelay + 1` ticks. -/
theorem run_gate (hst : Staged w input stage) (hR : RefOK w input stage k R)
    (hrun : IsRun w input rep r) (hd : ∀ t, DustSettled w (r t).st)
    (hpend : ∀ t, PendOK w rep (r t).pend) {T : Nat}
    (hfT : ∀ t, T ≤ t → Frozen w stage k R.lit (r t).st)
    {g : Pos} {v : Bool}
    (hv : ∀ a, DustSettled w a → Frozen w stage k R.lit a → gateTarget w input a g = v) :
    ∀ t, T + gateDelay w rep g + 1 ≤ t → (r t).st.lit g = v := by
  -- once right, right forever
  have stay : ∀ t, T ≤ t → (r t).st.lit g = v → ∀ n, (r (t + n)).st.lit g = v := by
    intro t ht hv0 n
    induction n with
    | zero => exact hv0
    | succ n ih =>
      exact (tick_gate hst hR hv (hrun (t + n)) (hd _) (hfT _ (by omega))).1 ih
  -- the waiting measure bounds the time to get there
  have reach : ∀ m, ∀ t, T ≤ t → wait (w := w) rep g v (r t) ≤ m → (r (t + m)).st.lit g = v := by
    intro m
    induction m with
    | zero =>
      intro t _ hw
      unfold wait at hw
      split at hw
      · assumption
      · split at hw <;> omega
    | succ m ih =>
      intro t ht hw
      by_cases hright : (r t).st.lit g = v
      · exact stay t ht hright (m + 1)
      · have step := (tick_gate hst hR hv (hrun t) (hd t) (hfT t ht)).2 hright
        have hshift : t + (m + 1) = (t + 1) + m := by omega
        rw [hshift]
        rcases step with h1 | ⟨j, hj, hj'⟩ | ⟨hn, hn'⟩
        · exact stay (t + 1) (by omega) h1 m
        · apply ih (t + 1) (by omega)
          unfold wait at hw ⊢
          simp only [hright, ite_false, hj] at hw
          split
          · omega
          · rw [hj']; simp only; omega
        · apply ih (t + 1) (by omega)
          unfold wait at hw ⊢
          simp only [hright, ite_false, hn] at hw
          split
          · omega
          · rw [hn']
            have := gateDelay_pos (w := w) (rep := rep) g
            simp only
            omega
  intro t ht
  have hw : wait (w := w) rep g v (r (t - gateDelay w rep g - 1)) ≤ gateDelay w rep g + 1 := by
    unfold wait
    split
    · omega
    · split
      next j hj =>
        have := hpend (t - gateDelay w rep g - 1) g j hj
        omega
      next => omega
  have := reach (gateDelay w rep g + 1) (t - gateDelay w rep g - 1) (by omega) hw
  have heq : t - gateDelay w rep g - 1 + (gateDelay w rep g + 1) = t := by omega
  rwa [heq] at this

/-- The stage induction: after `costSum cost k` ticks the gates below stage `k` are frozen. -/
theorem run_stage (hst : Staged w input stage) (hrun : IsRun w input rep r)
    (hd0 : DustSettled w (r 0).st) (hp0 : PendOK w rep (r 0).pend) {cost : Nat → Nat}
    (hcost : ∀ g, isGate w g = true → gateDelay w rep g + 1 ≤ cost (stage g)) :
    ∀ k, RefOK w input stage k (r (costSum cost k)).st ∧
      ∀ t, costSum cost k ≤ t → Frozen w stage k (r (costSum cost k)).st.lit (r t).st := by
  have hd := run_dustSettled hrun hd0
  have hpend := run_pendOK hrun hp0
  intro k
  induction k with
  | zero =>
    exact ⟨⟨hd _, fun _ _ h => absurd h (Nat.not_lt_zero _)⟩,
      fun _ _ _ _ h => absurd h (Nat.not_lt_zero _)⟩
  | succ k ih =>
    obtain ⟨hR, hfT⟩ := ih
    -- names
    have hT' : costSum cost (k + 1) = costSum cost k + cost k := rfl
    -- every gate of stage k is right from costSum cost (k+1) on
    have hgate : ∀ g, isGate w g = true → stage g = k → ∀ t, costSum cost (k + 1) ≤ t →
        (r t).st.lit g = gateTarget w input (r (costSum cost k)).st g := by
      intro g hg hsg t ht
      have hv : ∀ a, DustSettled w a →
          Frozen w stage k (r (costSum cost k)).st.lit a →
          gateTarget w input a g = gateTarget w input (r (costSum cost k)).st g :=
        fun a ha hf => target_frozen hst hR ha hf hg (by omega)
      have hc := hcost g hg
      rw [hsg] at hc
      exact run_gate hst hR hrun hd hpend hfT hv t (by omega)
    have hle : costSum cost k ≤ costSum cost (k + 1) := by omega
    -- the frozen values at the new reference point
    have hnew : ∀ h, isGate w h = true → stage h < k + 1 → ∀ t, costSum cost (k + 1) ≤ t →
        (r t).st.lit h = (r (costSum cost (k + 1))).st.lit h := by
      intro h hh hlt t ht
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hlt) with hlt' | heq
      · rw [hfT t (by omega) h hh hlt', hfT _ hle h hh hlt']
      · rw [hgate h hh heq t ht, hgate h hh heq _ (Nat.le_refl _)]
    refine ⟨⟨hd _, fun h hh hlt => ?_⟩, fun t ht h hh hlt => hnew h hh hlt t ht⟩
    rw [target_frozen hst hR (hd _) (hfT _ hle) hh (by omega)]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hlt) with hlt' | heq
    · rw [hR.2 h hh hlt', hfT _ hle h hh hlt']
    · exact (hgate h hh heq _ (Nat.le_refl _)).symm

/--
**S-c (convergence).** In a staged world with stages `≤ S`, every run from a
dust-settled state with sane pending counters is settled from tick
`costSum cost (S + 1)` on, for every firing order in every tick.
-/
theorem converges (hst : Staged w input stage) {S : Nat}
    (hS : ∀ g, isGate w g = true → stage g ≤ S) {cost : Nat → Nat}
    (hcost : ∀ g, isGate w g = true → gateDelay w rep g + 1 ≤ cost (stage g))
    (hrun : IsRun w input rep r) (hd0 : DustSettled w (r 0).st) (hp0 : PendOK w rep (r 0).pend) :
    ∀ t, costSum cost (S + 1) ≤ t → Settled w (r t).st input := by
  intro t ht
  obtain ⟨hR, hfT⟩ := run_stage hst hrun hd0 hp0 hcost (S + 1)
  have hd := run_dustSettled hrun hd0
  refine settled_iff.2 ⟨fun g => ?_, hd t⟩
  cases hg : isGate w g with
  | false => exact (gateTarget_of_not_gate hg).symm
  | true =>
    have hlt : stage g < S + 1 := by have := hS g hg; omega
    rw [target_frozen hst hR (hd t) (hfT t ht) hg (Nat.le_of_lt hlt), hR.2 g hg hlt,
      hfT t ht g hg hlt]

/-- With every gate delay at most `D` the bound is `(S + 1) * (D + 1)` ticks. -/
theorem converges_uniform (hst : Staged w input stage) {S D : Nat}
    (hS : ∀ g, isGate w g = true → stage g ≤ S)
    (hD : ∀ g, isGate w g = true → gateDelay w rep g ≤ D)
    (hrun : IsRun w input rep r) (hd0 : DustSettled w (r 0).st) (hp0 : PendOK w rep (r 0).pend) :
    ∀ t, (S + 1) * (D + 1) ≤ t → Settled w (r t).st input := by
  intro t ht
  apply converges hst hS (cost := fun _ => D + 1) (fun g hg => by have := hD g hg; omega)
    hrun hd0 hp0
  rwa [costSum_const]

/--
**S-b + S-c.** In a finite staged world the run reaches the unique settled state
and stays there: from tick `costSum cost (S + 1)` on it agrees with every settled
state on all gate outputs and dust levels.
-/
theorem converges_unique {cells : List Pos} (hfin : FiniteWorld w cells)
    (hst : Staged w input stage) {S : Nat}
    (hS : ∀ g, isGate w g = true → stage g ≤ S) {cost : Nat → Nat}
    (hcost : ∀ g, isGate w g = true → gateDelay w rep g + 1 ≤ cost (stage g))
    (hrun : IsRun w input rep r) (hd0 : DustSettled w (r 0).st) (hp0 : PendOK w rep (r 0).pend)
    {st : State} (hst' : Settled w st input) :
    ∀ t, costSum cost (S + 1) ≤ t → GateAgree w (r t).st st ∧ DustAgree w (r t).st st :=
  fun t ht => settled_unique hfin hst (converges hst hS hcost hrun hd0 hp0 t ht) hst'

end Run

end RedstoneFormal.Physics
