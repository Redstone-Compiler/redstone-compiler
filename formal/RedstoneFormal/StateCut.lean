import RedstoneFormal.Run

/-!
# G1 for sequential circuits: the state cut

A latch has several settled states for the same lever input (its memory), so
S-b cannot hold for it and `Staged` fails (`latch_not_staged`). This file splits
such a world at a list `C` of **cut gates** (the state net of
`docs/sequential_exact_cells.md`): the stored bits `s` are read *from* the cut
gates as if they were inputs, and the value the rest of the circuit computes
*for* them is the next state. The full account is in `docs/lean_g1_sequential.md`.

* `CutSettled w C i s st`: the cut gates show `s`, every other gate shows its
  target for input `i`, and dust is settled. No condition at the cut gates.
* `CutFixed w C i st`: each cut gate also shows its own target (the next value
  equals the stored one).
* `settled_iff_cut`: `Settled w st i ↔ CutSettled w C i st.lit st ∧ CutFixed w C i st`
  (no hypothesis).
* `CutOf w w' C`: `w'` is `w` with every cut gate replaced by a lever, and every
  rule outside the cut reads the same in both worlds. Then
  `CutSettled w C i s st ↔ Settled w' st (cutInput C i s)` (`cutSettled_iff`):
  with the stored bits as lever inputs, the opened world is an ordinary
  combinational world, and S-b, S-c and settled-state existence of the
  combinational G1 apply to it (`cut_unique`, `cut_exists`, `cut_converges`).
* Real settled states are classified by their stored bits: two with the same
  bits agree on every gate and dust level (`settled_store_unique`); stored bits
  `s` occur in a settled state iff the cut-settled state for `s` is fixed
  (`store_occurs_iff`).
* `SeqSpec` / `Realizes`: a next-state function and an output function, and the
  statement that the cut-settled state of `(i, s)` computes them at the cut and
  at the outputs. `realizes_classify`: the settled states for `i` are exactly the
  fixed points `next i s = s`, one per fixed point.

Nothing here assumes anything about time; the tick-level behaviour (hold, set,
reset after a lever change) is in `SeqObservation.lean`.
-/

namespace RedstoneFormal.Physics

/-! ## Definitions -/

section Defs

variable (w : World) (C : List Pos)

/-- Levers read `i`; positions in the cut read the stored bits `s`. -/
def cutInput (i s : Pos → Bool) : Pos → Bool := fun p => if p ∈ C then s p else i p

/--
The world cut open at `C`, settled for input `i` and stored bits `s`: cut gates
show `s`, every other gate its target, dust is settled.
-/
def CutSettled (i s : Pos → Bool) (st : State) : Prop :=
  (∀ c ∈ C, st.lit c = s c) ∧ (∀ p, p ∉ C → st.lit p = gateTarget w i st p) ∧ DustSettled w st

/-- The loop closes: every cut gate shows its own target (next = stored). -/
def CutFixed (i : Pos → Bool) (st : State) : Prop :=
  ∀ c ∈ C, gateTarget w i st c = st.lit c

end Defs

/--
`w'` is `w` cut open at `C`: the cut gates of `w` are levers in `w'`, nothing else
changes, and every gate outside the cut and every dust cell reads the same in both
worlds. This is a semantic side condition; for a concrete fixture it is checked
cell by cell (`SeqExamples.lean`).
-/
structure CutOf (w w' : World) (C : List Pos) : Prop where
  gate : ∀ c ∈ C, isGate w c = true
  lever : ∀ c ∈ C, ∃ a, w' c = .switch a
  same : ∀ p, p ∉ C → w' p = w p
  target : ∀ (i : Pos → Bool) (st : State) (p : Pos), p ∉ C →
    gateTarget w' i st p = gateTarget w i st p
  dust : ∀ (st : State) (p : Pos), (w p).isDust = true → dustTarget w' st p = dustTarget w st p

/-! ## Basic facts -/

section Basic

variable {w w' : World} {C : List Pos}

/-- A gate's target reads the input only at the gate itself. -/
theorem gateTarget_input {i i' : Pos → Bool} {st : State} {p : Pos} (h : i p = i' p) :
    gateTarget w i st p = gateTarget w i' st p := by
  unfold gateTarget
  split <;> simp_all

theorem isDust_of_isGate {p : Pos} (h : isGate w p = true) : (w p).isDust = false := by
  unfold isGate at h
  cases hw : w p <;> simp_all [Block.isDust]

theorem CutOf.isGate_eq (hc : CutOf w w' C) (p : Pos) : isGate w' p = isGate w p := by
  by_cases hp : p ∈ C
  · obtain ⟨a, ha⟩ := hc.lever p hp
    rw [hc.gate p hp]
    simp [isGate, ha]
  · simp [isGate, hc.same p hp]

theorem CutOf.isDust_eq (hc : CutOf w w' C) (p : Pos) : (w' p).isDust = (w p).isDust := by
  by_cases hp : p ∈ C
  · obtain ⟨a, ha⟩ := hc.lever p hp
    rw [isDust_of_isGate (hc.gate p hp), ha]
    rfl
  · rw [hc.same p hp]

theorem CutOf.dustSettled_iff (hc : CutOf w w' C) {st : State} :
    DustSettled w' st ↔ DustSettled w st := by
  constructor
  · intro h p hp
    rw [h p (by rw [hc.isDust_eq]; exact hp), hc.dust st p hp]
  · intro h p hp
    rw [hc.isDust_eq] at hp
    rw [h p hp, hc.dust st p hp]

theorem CutOf.gateAgree_iff (hc : CutOf w w' C) {a b : State} :
    GateAgree w' a b ↔ GateAgree w a b := by
  simp only [GateAgree, hc.isGate_eq]

theorem CutOf.dustAgree_iff (hc : CutOf w w' C) {a b : State} :
    DustAgree w' a b ↔ DustAgree w a b := by
  simp only [DustAgree, hc.isDust_eq]

/-- **The cut world is the opened circuit.** -/
theorem cutSettled_iff (hc : CutOf w w' C) {i s : Pos → Bool} {st : State} :
    CutSettled w C i s st ↔ Settled w' st (cutInput C i s) := by
  rw [settled_iff, hc.dustSettled_iff]
  constructor
  · rintro ⟨hcut, hrest, hd⟩
    refine ⟨fun p => ?_, hd⟩
    by_cases hp : p ∈ C
    · obtain ⟨a, ha⟩ := hc.lever p hp
      simp [gateTarget, ha, cutInput, hp, hcut p hp]
    · rw [hc.target _ _ p hp, hrest p hp]
      exact gateTarget_input (by simp [cutInput, hp])
  · rintro ⟨hg, hd⟩
    refine ⟨fun c hcm => ?_, fun p hp => ?_, hd⟩
    · obtain ⟨a, ha⟩ := hc.lever c hcm
      have := hg c
      simpa [gateTarget, ha, cutInput, hcm] using this
    · rw [hg p, hc.target _ _ p hp]
      exact gateTarget_input (by simp [cutInput, hp])

/-- **Decomposition.** A settled state is a cut-settled state whose loop closes. -/
theorem settled_iff_cut {i : Pos → Bool} {st : State} :
    Settled w st i ↔ CutSettled w C i st.lit st ∧ CutFixed w C i st := by
  rw [settled_iff]
  constructor
  · rintro ⟨hg, hd⟩
    exact ⟨⟨fun _ _ => rfl, fun p _ => hg p, hd⟩, fun c _ => (hg c).symm⟩
  · rintro ⟨⟨-, hrest, hd⟩, hfix⟩
    refine ⟨fun p => ?_, hd⟩
    by_cases hp : p ∈ C
    · exact (hfix p hp).symm
    · exact hrest p hp

/-- Only the stored bits on `C` matter. -/
theorem cutSettled_congr {i s s' : Pos → Bool} {st : State} (h : ∀ c ∈ C, s c = s' c)
    (hs : CutSettled w C i s st) : CutSettled w C i s' st :=
  ⟨fun c hc => (hs.1 c hc).trans (h c hc), hs.2.1, hs.2.2⟩

/-- `Staged` does not depend on the input: lever targets are constant anyway. -/
theorem staged_input {w : World} {i i' : Pos → Bool} {stage : Pos → Nat}
    (hst : Staged w i stage) : Staged w i' stage := by
  intro g hg a b ha hb hlow
  have h := hst g hg a b ha hb hlow
  unfold gateTarget at h ⊢
  cases hw : w g <;> simp_all

end Basic

/-! ## Combinational G1 for every stored value -/

section Cut

variable {w w' : World} {C : List Pos} {cells : List Pos} {stage : Pos → Nat}

/--
**S-b per stored value.** If the opened world is finite and staged, two
cut-settled states for the same input and stored bits agree on every gate output
and every dust level.
-/
theorem cut_unique (hc : CutOf w w' C) (hfin : FiniteWorld w' cells) {i0 : Pos → Bool}
    (hst : Staged w' i0 stage) {i s : Pos → Bool} {a b : State}
    (ha : CutSettled w C i s a) (hb : CutSettled w C i s b) :
    GateAgree w a b ∧ DustAgree w a b := by
  obtain ⟨hg, hd⟩ := settled_unique hfin (staged_input (i' := cutInput C i s) hst)
    ((cutSettled_iff hc).1 ha) ((cutSettled_iff hc).1 hb)
  exact ⟨hc.gateAgree_iff.1 hg, hc.dustAgree_iff.1 hd⟩

/-- **Existence per stored value.** -/
theorem cut_exists (hc : CutOf w w' C) (hfin : FiniteWorld w' cells) {i0 : Pos → Bool}
    (hst : Staged w' i0 stage) (i s : Pos → Bool) : ∃ st, CutSettled w C i s st := by
  obtain ⟨st, h⟩ := settled_exists hfin (staged_input (i' := cutInput C i s) hst)
  exact ⟨st, (cutSettled_iff hc).2 h⟩

/--
**S-c per stored value.** Every run of the opened world with the stored bits `s`
as levers is cut-settled from tick `costSum cost (S + 1)` on.
-/
theorem cut_converges (hc : CutOf w w' C) {i0 : Pos → Bool} (hst : Staged w' i0 stage)
    {S : Nat} (hS : ∀ g, isGate w' g = true → stage g ≤ S) {cost : Nat → Nat} {rep : Pos → Nat}
    (hcost : ∀ g, isGate w' g = true → gateDelay w' rep g + 1 ≤ cost (stage g))
    {i s : Pos → Bool} {r : Nat → TState} (hrun : IsRun w' (cutInput C i s) rep r)
    (hd0 : DustSettled w (r 0).st) (hp0 : PendOK w' rep (r 0).pend) :
    ∀ t, costSum cost (S + 1) ≤ t → CutSettled w C i s (r t).st :=
  fun t ht => (cutSettled_iff hc).2
    (converges (staged_input hst) hS hcost hrun (hc.dustSettled_iff.2 hd0) hp0 t ht)

/-- Two settled states of the closed world with the same stored bits agree. -/
theorem settled_store_unique (hc : CutOf w w' C) (hfin : FiniteWorld w' cells)
    {i0 : Pos → Bool} (hst : Staged w' i0 stage) {i : Pos → Bool} {a b : State}
    (ha : Settled w a i) (hb : Settled w b i) (hab : ∀ c ∈ C, a.lit c = b.lit c) :
    GateAgree w a b ∧ DustAgree w a b :=
  cut_unique hc hfin hst (settled_iff_cut.1 ha).1
    (cutSettled_congr (fun c hcm => (hab c hcm).symm) (settled_iff_cut.1 hb).1)

/-- Two settled states with different gate outputs differ at the cut. -/
theorem settled_differ_at_cut (hc : CutOf w w' C) (hfin : FiniteWorld w' cells)
    {i0 : Pos → Bool} (hst : Staged w' i0 stage) {i : Pos → Bool} {a b : State}
    (ha : Settled w a i) (hb : Settled w b i) {g : Pos} (hg : isGate w g = true)
    (hne : a.lit g ≠ b.lit g) : ∃ c ∈ C, a.lit c ≠ b.lit c := by
  apply Classical.byContradiction
  intro hno
  apply hne
  refine (settled_store_unique hc hfin hst ha hb (fun c hcm => ?_)).1 g hg
  apply Classical.byContradiction
  intro hcne
  exact hno ⟨c, hcm, hcne⟩

/--
**Which stored values occur.** Stored bits `s` are those of a settled state of the
closed world iff the cut-settled state for `s` closes the loop (any one of them:
they all agree).
-/
theorem store_occurs_iff (hc : CutOf w w' C) (hfin : FiniteWorld w' cells)
    {i0 : Pos → Bool} (hst : Staged w' i0 stage) {i s : Pos → Bool} :
    (∃ st, Settled w st i ∧ ∀ c ∈ C, st.lit c = s c) ↔
      ∀ st, CutSettled w C i s st → CutFixed w C i st := by
  constructor
  · rintro ⟨a, ha, has⟩ st hst'
    have hacut : CutSettled w C i s a := cutSettled_congr has (settled_iff_cut.1 ha).1
    obtain ⟨hg, hd⟩ := cut_unique hc hfin hst hacut hst'
    intro c hcm
    have hgc := hc.gate c hcm
    rw [← gateTarget_congr hg hd hgc, ← hg c hgc]
    exact (settled_iff_cut.1 ha).2 c hcm
  · intro h
    obtain ⟨st, hst'⟩ := cut_exists hc hfin hst i s
    refine ⟨st, settled_iff_cut.2 ⟨cutSettled_congr (fun c hcm => (hst'.1 c hcm).symm) hst',
      h st hst'⟩, hst'.1⟩

end Cut

/-! ## Sequential specifications -/

/-- Expected behaviour of a cell: next stored value and output, per input and stored value. -/
structure SeqSpec (I S O : Type) where
  next : I → S → S
  out : I → S → O

/-- How a cell's inputs, stored values and outputs sit in a world. -/
structure SeqIface (I S O : Type) where
  /-- Lever input for `i`. -/
  inp : I → Pos → Bool
  /-- Bits shown at the cut gates for stored value `s`. -/
  store : S → Pos → Bool
  /-- Stored value shown by cut bits (an inverse of `store` on the cut). -/
  decode : (Pos → Bool) → S
  /-- What the outputs read in a state. -/
  read : State → O

variable {I S O : Type}

/--
`decode` reads only the cut, inverts `store`, and `store` reproduces every cut
pattern (every bit pattern on the cut is some stored value).
-/
def SeqIface.Coded (ι : SeqIface I S O) (C : List Pos) : Prop :=
  (∀ b b' : Pos → Bool, (∀ c ∈ C, b c = b' c) → ι.decode b = ι.decode b') ∧
    (∀ s, ι.decode (ι.store s) = s) ∧ ∀ b : Pos → Bool, ∀ c ∈ C, ι.store (ι.decode b) c = b c

/--
**The cell realizes the specification**: in the opened world, the cut-settled
state for every input `i` and stored value `s` computes `next i s` at the cut
gates and `out i s` at the outputs.
-/
def Realizes (w : World) (C : List Pos) (ι : SeqIface I S O) (spec : SeqSpec I S O) : Prop :=
  ∀ i s st, CutSettled w C (ι.inp i) (ι.store s) st →
    (∀ c ∈ C, gateTarget w (ι.inp i) st c = ι.store (spec.next i s) c) ∧ ι.read st = spec.out i s

section Spec

variable {w w' : World} {C : List Pos} {ι : SeqIface I S O} {spec : SeqSpec I S O}

theorem store_inj (hcode : ι.Coded C) {s s' : S} (h : ∀ c ∈ C, ι.store s c = ι.store s' c) :
    s = s' := by
  rw [← hcode.2.1 s, ← hcode.2.1 s']
  exact hcode.1 _ _ h

/--
**Fixed-point condition.** A cut-settled state for `(i, s)` is a settled state of
the closed world iff `s` is a fixed point of the specification's next-state
function.
-/
theorem realizes_settled (hR : Realizes w C ι spec) (hcode : ι.Coded C) {i : I} {s : S}
    {st : State} (hs : CutSettled w C (ι.inp i) (ι.store s) st) :
    Settled w st (ι.inp i) ↔ spec.next i s = s := by
  have hnext := (hR i s st hs).1
  constructor
  · intro h
    have hfix := (settled_iff_cut (C := C)).1 h |>.2
    exact store_inj hcode (fun c hc => by rw [← hnext c hc, hfix c hc, hs.1 c hc])
  · intro h
    refine settled_iff_cut.2 ⟨cutSettled_congr (fun c hc => (hs.1 c hc).symm) hs, ?_⟩
    intro c hc
    rw [hnext c hc, h, hs.1 c hc]

/--
**Classification of the settled states.** For a realization of `spec` whose opened
world is finite and staged, the settled states of the closed world for input `i`
are exactly the fixed points of `spec.next i`:

1. every settled state stores a fixed point `s` and reads `out i s`;
2. every fixed point `s` is stored by a settled state, which reads `out i s`;
3. two settled states storing the same value agree on every gate and dust level.

So the memory of a latch is told apart exactly by the stored value.
-/
theorem realizes_classify (hc : CutOf w w' C) {cells : List Pos} (hfin : FiniteWorld w' cells)
    {i0 : Pos → Bool} {stage : Pos → Nat} (hst : Staged w' i0 stage)
    (hR : Realizes w C ι spec) (hcode : ι.Coded C) (i : I) :
    (∀ st, Settled w st (ι.inp i) →
      spec.next i (ι.decode st.lit) = ι.decode st.lit ∧
        (∀ c ∈ C, st.lit c = ι.store (ι.decode st.lit) c) ∧
        ι.read st = spec.out i (ι.decode st.lit)) ∧
    (∀ s, spec.next i s = s → ∃ st, Settled w st (ι.inp i) ∧
        (∀ c ∈ C, st.lit c = ι.store s c) ∧ ι.read st = spec.out i s) ∧
    (∀ a b, Settled w a (ι.inp i) → Settled w b (ι.inp i) →
        ι.decode a.lit = ι.decode b.lit → GateAgree w a b ∧ DustAgree w a b) := by
  have hcut : ∀ st, Settled w st (ι.inp i) →
      CutSettled w C (ι.inp i) (ι.store (ι.decode st.lit)) st := fun st h =>
    cutSettled_congr (fun c hcm => (hcode.2.2 st.lit c hcm).symm) (settled_iff_cut.1 h).1
  refine ⟨fun st h => ?_, fun s hs => ?_, fun a b ha hb hab => ?_⟩
  · have hcs := hcut st h
    exact ⟨(realizes_settled hR hcode hcs).1 h, fun c hcm => (hcode.2.2 st.lit c hcm).symm,
      (hR i _ st hcs).2⟩
  · obtain ⟨st, hst'⟩ := cut_exists hc hfin hst (ι.inp i) (ι.store s)
    exact ⟨st, (realizes_settled hR hcode hst').2 hs, hst'.1, (hR i s st hst').2⟩
  · refine settled_store_unique hc hfin hst ha hb (fun c hcm => ?_)
    rw [← hcode.2.2 a.lit c hcm, ← hcode.2.2 b.lit c hcm, hab]

end Spec

end RedstoneFormal.Physics
