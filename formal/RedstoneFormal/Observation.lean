import RedstoneFormal.Run
import RedstoneFormal.TickExamples

/-!
# S2: observing a combinational circuit after an input change

The circuit sits in a settled state `sa` for lever input `a`. At tick 0 the
levers are switched to `b`; nothing is pending (`quiet sa`). The levers are 1-rt
gates, so tick 0 schedules the levers that changed and tick 1 fires them. An
observer reads output `o` with `readOut`: a gate's output, or whether dust is
powered.

* `s2_observe`: in a finite staged world (for input `b`), from tick
  `costSum cost (S + 1)` on, every run reads at every output what *every*
  settled state for `b` shows. `s2_run_exists` gives such a run.
* **Arrival times.** `Timed arr` says: gate `g` reads (in dust-settled states)
  only gates `h` with `arr h + gateDelay g ≤ arr g`, and `1 + gateDelay g ≤ arr g`.
  The least such `arr` is the longest path to `g`, each gate weighted by its
  delay, plus one. `arrives` proves that from tick `arr g` on, gate `g` shows its
  settled value in every run from any dust-settled start with sane counters, for
  every firing order. Dust outputs arrive once the gates they read have
  (`DustTimed`, `arrives_dust`).
* `s2_by_delay` is the same bound in the units of static timing
  (`shared/timing.rs`): levers at 0, each torch or repeater adds its delay. If
  output `o` arrives by `d` there, the S2 run reads the settled value from tick
  `d + 2` on (one tick to schedule the changed lever, one for the lever).
* On the inverter the bound is exact: the torch arrives at tick 3 and is still
  wrong at tick 2 (`invRun_torch_arrives`, `invRun_torch_late_2`).

Compared with `converges`, the bound no longer pays `+1` per stage: after tick 0
every unstable gate is scheduled (`tick_sched`), so only the first tick is lost.
-/

namespace RedstoneFormal.Physics

variable {w : World} {input : Pos → Bool} {rep : Pos → Nat}

/-! ## Gates whose inputs are fixed, for any invariant `F` -/

section Generic

variable (F : State → Prop)

/-- `F` survives every firing from a dust-settled state. -/
def FireClosed (w : World) (input : Pos → Bool) : Prop :=
  ∀ p a b, FireStep w input p a b → DustSettled w a → F a → F b

variable {F}

theorem fireSeq_closed (hF : FireClosed F w input) {order : List Pos} {a b : State}
    (hseq : FireSeq w input order a b) (ha : DustSettled w a) (hf : F a) : F b := by
  induction hseq with
  | nil => exact hf
  | cons hs _ ih => exact ih hs.2.1 (hF _ _ _ hs ha hf)

theorem fireSeq_gate' (hF : FireClosed F w input) {g : Pos} {v : Bool}
    (hv : ∀ a, DustSettled w a → F a → gateTarget w input a g = v)
    {order : List Pos} {a b : State} (hseq : FireSeq w input order a b)
    (ha : DustSettled w a) (hf : F a) :
    (g ∈ order → b.lit g = v) ∧ (a.lit g = v → b.lit g = v) ∧ (g ∉ order → b.lit g = a.lit g) := by
  induction hseq with
  | nil a => exact ⟨fun h => by simp at h, id, fun _ => rfl⟩
  | @cons p ps a b c hs _ ih =>
    have hb := hs.2.1
    have hfb := hF _ _ _ hs ha hf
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

theorem tick_gate' (hF : FireClosed F w input) {g : Pos} {v : Bool}
    (hv : ∀ a, DustSettled w a → F a → gateTarget w input a g = v)
    {s s' : TState} (h : Tick w input rep s s') (hd : DustSettled w s.st) (hf : F s.st) :
    (s.st.lit g = v → s'.st.lit g = v) ∧
      (s.st.lit g ≠ v → s'.st.lit g = v ∨
        (∃ j, s.pend g = some (j + 2) ∧ s'.pend g = some (j + 1)) ∨
        (s.pend g = none ∧ s'.pend g = some (gateDelay w rep g))) := by
  obtain ⟨order, _, hmem, hseq, hpend⟩ := h
  obtain ⟨h1, h2, h3⟩ := fireSeq_gate' hF hv hseq hd hf
  refine ⟨h2, fun hne => ?_⟩
  by_cases hdue : isDue (s.pend g) = true
  · exact Or.inl (h1 ((hmem g).2 hdue))
  · right
    have hnot : g ∉ order := fun hm => hdue ((hmem g).1 hm)
    have hlit : s'.st.lit g = s.st.lit g := h3 hnot
    have hd' := fireSeq_dustSettled hseq hd
    have hf' := fireSeq_closed hF hseq hd hf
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

end Generic

/-- After any tick every unstable gate has an update pending. -/
theorem tick_sched {s s' : TState} (h : Tick w input rep s s') {p : Pos}
    (hun : s'.st.lit p ≠ gateTarget w input s'.st p) : ∃ k, s'.pend p = some k := by
  obtain ⟨_, _, _, _, hpend⟩ := h
  rw [hpend p]
  unfold nextPend
  split
  next k _ => exact ⟨k + 1, rfl⟩
  next => exact ⟨gateDelay w rep p, by simp [hun]⟩

section Run

variable {r : Nat → TState} {F : State → Prop}

/--
A gate whose target is `v` in every state satisfying `F` (kept from tick `T ≥ 1`
on) shows `v` from tick `T + gateDelay g` on.
-/
theorem run_gate_sched (hF : FireClosed F w input) (hrun : IsRun w input rep r)
    (hd : ∀ t, DustSettled w (r t).st) (hpend : ∀ t, PendOK w rep (r t).pend)
    {T : Nat} (hT : 1 ≤ T) (hfT : ∀ t, T ≤ t → F (r t).st) {g : Pos} {v : Bool}
    (hv : ∀ a, DustSettled w a → F a → gateTarget w input a g = v) :
    ∀ t, T + gateDelay w rep g ≤ t → (r t).st.lit g = v := by
  have stay : ∀ t, T ≤ t → (r t).st.lit g = v → ∀ n, (r (t + n)).st.lit g = v := by
    intro t ht hv0 n
    induction n with
    | zero => exact hv0
    | succ n ih =>
      exact (tick_gate' hF hv (hrun (t + n)) (hd _) (hfT _ (by omega))).1 ih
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
      · have step := (tick_gate' hF hv (hrun t) (hd t) (hfT t ht)).2 hright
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
  -- from tick 1 on, a wrong gate is scheduled, so it waits at most its delay
  have hw : ∀ t, T ≤ t → wait (w := w) rep g v (r t) ≤ gateDelay w rep g := by
    intro t ht
    unfold wait
    split
    · exact Nat.zero_le _
    · next hne =>
      have htv : gateTarget w input (r t).st g = v := hv _ (hd t) (hfT t ht)
      obtain ⟨k, hk⟩ : ∃ k, (r t).pend g = some k := by
        cases t with
        | zero => omega
        | succ t' => exact tick_sched (hrun t') (by rw [htv]; exact hne)
      rw [hk]
      simp only
      have := hpend t g k hk
      have := gateDelay_pos (w := w) (rep := rep) g
      omega
  intro t ht
  have := reach (gateDelay w rep g) (t - gateDelay w rep g) (by omega) (hw _ (by omega))
  rwa [show t - gateDelay w rep g + gateDelay w rep g = t by omega] at this

end Run

/-! ## Arrival times -/

/--
`arr g` bounds when gate `g` can settle: `g` reads only gates `h` with
`arr h + gateDelay g ≤ arr g` (in dust-settled states), and `1 + gateDelay g ≤ arr g`.
-/
def Timed (w : World) (input : Pos → Bool) (rep : Pos → Nat) (arr : Pos → Nat) : Prop :=
  ∀ g, isGate w g = true → 1 + gateDelay w rep g ≤ arr g ∧
    ∀ a b : State, DustSettled w a → DustSettled w b →
      (∀ h, isGate w h = true → arr h + gateDelay w rep g ≤ arr g → a.lit h = b.lit h) →
      gateTarget w input a g = gateTarget w input b g

/-- Arrival times are a stage function. -/
theorem timed_staged {arr : Pos → Nat} (htm : Timed w input rep arr) : Staged w input arr := by
  intro g hg a b ha hb hlow
  refine (htm g hg).2 a b ha hb (fun h hh hle => hlow h hh ?_)
  have := gateDelay_pos (w := w) (rep := rep) g
  omega

/-- The gates with `arr ≤ T` show their values in `ref`. -/
def ArrFrozen (w : World) (arr : Pos → Nat) (ref : State) (T : Nat) (a : State) : Prop :=
  ∀ h, isGate w h = true → arr h ≤ T → a.lit h = ref.lit h

theorem arrFrozen_closed {arr : Pos → Nat} (htm : Timed w input rep arr) {ref : State}
    (href : Settled w ref input) (T : Nat) : FireClosed (ArrFrozen w arr ref T) w input := by
  obtain ⟨hgs, hds⟩ := settled_iff.1 href
  intro p a b hfire ha hf q hq hle
  rw [hfire.1 q]
  by_cases hqp : q = p
  · subst hqp
    simp only [ite_true]
    rw [(htm q hq).2 a ref ha hds (fun h hh hle' => hf h hh (by omega)), ← hgs q]
  · simp only [hqp, ite_false]
    exact hf q hq hle

/--
**Arrival.** In every run from a dust-settled state with sane counters, for every
firing order, a gate with arrival time `arr g` shows its value in the settled
state `ref` from tick `arr g` on.
-/
theorem arrives {arr : Pos → Nat} (htm : Timed w input rep arr) {r : Nat → TState}
    (hrun : IsRun w input rep r) (hd0 : DustSettled w (r 0).st) (hp0 : PendOK w rep (r 0).pend)
    {ref : State} (href : Settled w ref input) :
    ∀ T t, T ≤ t → ArrFrozen w arr ref T (r t).st := by
  have hd := run_dustSettled hrun hd0
  have hpend := run_pendOK hrun hp0
  have hgs := (settled_iff.1 href).1
  have hds := (settled_iff.1 href).2
  have key : ∀ N T, T < N → ∀ t, T ≤ t → ArrFrozen w arr ref T (r t).st := by
    intro N
    induction N with
    | zero => intro T hT; omega
    | succ N ih =>
      intro T hT t ht g hg hle
      obtain ⟨hdel, hdep⟩ := htm g hg
      have hpos := gateDelay_pos (w := w) (rep := rep) g
      -- the gates `g` reads are frozen from `Tg` on
      let Tg := arr g - gateDelay w rep g
      have hTg : Tg < N := by omega
      have hfT := ih Tg hTg
      have hv : ∀ a, DustSettled w a → ArrFrozen w arr ref Tg a →
          gateTarget w input a g = ref.lit g := by
        intro a ha hf
        rw [hdep a ref ha hds (fun h hh hle' => hf h hh (by omega)), ← hgs g]
      exact run_gate_sched (arrFrozen_closed htm href Tg) hrun hd hpend (T := Tg) (by omega)
        hfT hv t (by omega)
  exact fun T => key (T + 1) T (by omega)

theorem arrives_gate {arr : Pos → Nat} (htm : Timed w input rep arr) {r : Nat → TState}
    (hrun : IsRun w input rep r) (hd0 : DustSettled w (r 0).st) (hp0 : PendOK w rep (r 0).pend)
    {ref : State} (href : Settled w ref input) {g : Pos} (hg : isGate w g = true) :
    ∀ t, arr g ≤ t → (r t).st.lit g = ref.lit g :=
  fun t ht => arrives htm hrun hd0 hp0 href (arr g) t ht g hg (Nat.le_refl _)

/-- Dust cell `o` reads only gates with `arr ≤ T` (in dust-settled states). -/
def DustTimed (w : World) (arr : Pos → Nat) (o : Pos) (T : Nat) : Prop :=
  ∀ a b : State, DustSettled w a → DustSettled w b →
    (∀ h, isGate w h = true → arr h ≤ T → a.lit h = b.lit h) → a.level o = b.level o

theorem arrives_dust {arr : Pos → Nat} (htm : Timed w input rep arr) {r : Nat → TState}
    (hrun : IsRun w input rep r) (hd0 : DustSettled w (r 0).st) (hp0 : PendOK w rep (r 0).pend)
    {ref : State} (href : Settled w ref input) {o : Pos} {T : Nat} (hdt : DustTimed w arr o T) :
    ∀ t, T ≤ t → (r t).st.level o = ref.level o :=
  fun t ht => hdt _ _ (run_dustSettled hrun hd0 t) (settled_iff.1 href).2
    (arrives htm hrun hd0 hp0 href T t ht)

/--
**S-c with arrival times.** In a finite world with arrival times all `≤ A`, every
run is settled from tick `A` on; the settled state exists (`settled_exists`).
-/
theorem converges_timed {cells : List Pos} (hfin : FiniteWorld w cells) {arr : Pos → Nat}
    (htm : Timed w input rep arr) {A : Nat} (hA : ∀ g, isGate w g = true → arr g ≤ A)
    {r : Nat → TState} (hrun : IsRun w input rep r) (hd0 : DustSettled w (r 0).st)
    (hp0 : PendOK w rep (r 0).pend) : ∀ t, A ≤ t → Settled w (r t).st input := by
  obtain ⟨ref, href⟩ := settled_exists hfin (timed_staged htm)
  intro t ht
  have hd := run_dustSettled hrun hd0 t
  have hga : GateAgree w (r t).st ref :=
    fun g hg => arrives htm hrun hd0 hp0 href A t ht g hg (hA g hg)
  have hda : DustAgree w (r t).st ref := dust_unique hfin hga hd (settled_iff.1 href).2
  refine settled_iff.2 ⟨fun g => ?_, hd⟩
  cases hg : isGate w g with
  | false => exact (gateTarget_of_not_gate hg).symm
  | true =>
    rw [gateTarget_congr hga hda hg, ← (settled_iff.1 href).1 g, hga g hg]

/-! ## S2 -/

/-- What an observer reads at `o`: a gate's output, or whether dust is powered. -/
def readOut (w : World) (st : State) (o : Pos) : Bool :=
  if (w o).isDust then decide (st.level o > 0) else st.lit o

/--
The S2 run in cell order: settled in `sa` (for some earlier input), levers switched
to `b` at tick 0, nothing pending.
-/
def s2Run (w : World) (b : Pos → Bool) (rep : Pos → Nat) (cells : List Pos) (sa : State) :
    Nat → TState :=
  runDet w b rep cells (quiet sa)

theorem s2Run_isRun {cells : List Pos} (hfin : FiniteWorld w cells) {b : Pos → Bool}
    (sa : State) : IsRun w b rep (s2Run w b rep cells sa) :=
  runDet_isRun hfin (quiet_pendGates sa)

/-- The S2 run exists (from any start, in particular a settled state for `a`). -/
theorem s2_run_exists {cells : List Pos} (hfin : FiniteWorld w cells) (b : Pos → Bool)
    (sa : State) : ∃ r : Nat → TState, r 0 = quiet sa ∧ IsRun w b rep r :=
  ⟨_, rfl, s2Run_isRun hfin sa⟩

/-- An output is a gate or a dust cell (other cells carry no signal). -/
def IsOutput (w : World) (o : Pos) : Prop := isGate w o = true ∨ (w o).isDust = true

/--
**S2 observation.** Start in a dust-settled state `sa` (e.g. settled for input `a`),
switch the levers to `b`. In a finite world staged for `b`, every run reads at
every output, from tick `costSum cost (S + 1)` on, what every settled state for `b`
shows.
-/
theorem s2_observe {cells : List Pos} (hfin : FiniteWorld w cells) {b : Pos → Bool}
    {stage : Pos → Nat} (hst : Staged w b stage) {S : Nat}
    (hS : ∀ g, isGate w g = true → stage g ≤ S) {cost : Nat → Nat}
    (hcost : ∀ g, isGate w g = true → gateDelay w rep g + 1 ≤ cost (stage g))
    {sa : State} (hsa : DustSettled w sa) {r : Nat → TState} (h0 : r 0 = quiet sa)
    (hrun : IsRun w b rep r) {sb : State} (hsb : Settled w sb b) :
    ∀ t, costSum cost (S + 1) ≤ t → ∀ o, IsOutput w o → readOut w (r t).st o = readOut w sb o := by
  intro t ht o ho
  have hd0 : DustSettled w (r 0).st := by rw [h0]; exact hsa
  have hp0 : PendOK w rep (r 0).pend := by rw [h0]; exact quiet_pendOK sa
  obtain ⟨hg, hd⟩ := converges_unique hfin hst hS hcost hrun hd0 hp0 hsb t ht
  unfold readOut
  split
  · next hdust => rw [hd o hdust]
  · next hdust =>
    rcases ho with hgo | hdo
    · exact hg o hgo
    · exact absurd hdo hdust

/--
**S2 with arrival times.** With arrival times for input `b`, every run from `quiet sa`
reads a gate output `o` correctly from tick `arr o` on, and a dust output that reads
only gates with `arr ≤ T` from tick `T` on.
-/
theorem s2_arrives {b : Pos → Bool} {arr : Pos → Nat} (htm : Timed w b rep arr)
    {sa : State} (hsa : DustSettled w sa) {r : Nat → TState} (h0 : r 0 = quiet sa)
    (hrun : IsRun w b rep r) {sb : State} (hsb : Settled w sb b) :
    (∀ o, isGate w o = true → ∀ t, arr o ≤ t → readOut w (r t).st o = readOut w sb o) ∧
    (∀ o T, (w o).isDust = true → DustTimed w arr o T → ∀ t, T ≤ t →
      readOut w (r t).st o = readOut w sb o) := by
  have hd0 : DustSettled w (r 0).st := by rw [h0]; exact hsa
  have hp0 : PendOK w rep (r 0).pend := by rw [h0]; exact quiet_pendOK sa
  refine ⟨fun o hgo t ht => ?_, fun o T hdo hdt t ht => ?_⟩
  · have hnd : (w o).isDust = false := by
      unfold isGate at hgo
      cases hw : w o <;> simp_all [Block.isDust]
    simp only [readOut, hnd, Bool.false_eq_true, ite_false]
    exact arrives_gate htm hrun hd0 hp0 hsb hgo t ht
  · simp only [readOut, hdo, ite_true]
    rw [arrives_dust htm hrun hd0 hp0 hsb hdt t ht]

/--
Static-timing form (`shared/timing.rs` units: levers at tick 0, a torch or repeater
adds its delay, dust and blocks add nothing). If `tarr` satisfies those
constraints and gate output `o` arrives by `d`, the S2 run reads it correctly from
tick `d + 2` on: one tick schedules the changed lever, one fires it.
-/
theorem s2_by_delay {b : Pos → Bool} {tarr : Pos → Nat}
    (htm : ∀ g, isGate w g = true → gateDelay w rep g ≤ tarr g + 1 ∧
      ∀ a c : State, DustSettled w a → DustSettled w c →
        (∀ h, isGate w h = true → tarr h + gateDelay w rep g ≤ tarr g → a.lit h = c.lit h) →
        gateTarget w b a g = gateTarget w b c g)
    {sa : State} (hsa : DustSettled w sa) {r : Nat → TState} (h0 : r 0 = quiet sa)
    (hrun : IsRun w b rep r) {sb : State} (hsb : Settled w sb b)
    {o : Pos} (ho : isGate w o = true) {d : Nat} (hd : tarr o ≤ d) :
    ∀ t, d + 2 ≤ t → readOut w (r t).st o = readOut w sb o := by
  have htm' : Timed w b rep (fun p => tarr p + 2) := by
    intro g hg
    obtain ⟨h1, h2⟩ := htm g hg
    refine ⟨by dsimp only; omega, fun a c ha hc hagree =>
      h2 a c ha hc (fun h hh hle => hagree h hh (by show tarr h + 2 + gateDelay w rep g ≤ tarr g + 2; omega))⟩
  intro t ht
  exact (s2_arrives htm' hsa h0 hrun hsb).1 o ho t (by show tarr o + 2 ≤ t; omega)

/-! ## The inverter: the arrival bound is exact -/

/-- Lever at tick 2, torch at tick 3. -/
def invArr (p : Pos) : Nat := if p = torch then 3 else 2

theorem inverter_timed (b : Bool) (rep : Pos → Nat) :
    Timed inverter (fun _ => b) rep invArr := by
  intro g hg
  rcases inverter_gates hg with rfl | rfl
  · have : gateDelay inverter rep lever = 1 := rfl
    exact ⟨by rw [this]; decide, fun _ _ _ _ _ => rfl⟩
  · have hdt : gateDelay inverter rep torch = 1 := rfl
    refine ⟨by rw [hdt]; decide, fun a c _ _ hagree => ?_⟩
    rw [inverter_torch_target, inverter_torch_target,
      hagree lever (by decide) (by rw [hdt]; decide)]

/-- In `invRun` (lever switched on at tick 0) the torch is right from tick 3 on… -/
theorem invRun_torch_arrives :
    ∀ t, 3 ≤ t → (invRun t).st.lit torch = (inverterState true).lit torch := by
  intro t ht
  exact arrives_gate (inverter_timed true (fun _ => 1)) invRun_isRun
    (settled_iff.1 (inverter_settled false)).2 (quiet_pendOK _) (inverter_settled true)
    (by decide) t (by simpa [invArr] using ht)

/-- …and still wrong at tick 2: the arrival bound is attained. -/
theorem invRun_torch_late_2 : (invRun 2).st.lit torch ≠ (inverterState true).lit torch := by
  decide

end RedstoneFormal.Physics
