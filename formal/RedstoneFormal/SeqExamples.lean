import RedstoneFormal.StateCut
import RedstoneFormal.SeqObservation

/-!
# The Exact set-reset latch fixture under the state cut

`test/rs-latch-exact-2x3x3.{rcell,nbt}` (`docs/sequential_exact_cells.md`): two
torches on two blocks, a lever on each block, and two repeaters crossing over.
The block list below is the NBT's (checked against it by
`tests/lean_seq_differential.rs`):

```
z=2:  S = lever(floor) at (0,0,2)          R = lever(floor) at (1,2,2)
z=1:  x=0:  A solid   T repeater(north)  U torch(wall east)     y = 0 1 2
      x=1:  V torch(wall west)  W repeater(south)  B solid
z=0:  solid under both repeaters
```

`U` (on `B`) is `q = NOR(r, W)`, `V` (on `A`) is `nq = NOR(s, T)`, `T` carries `U`
back to `A` and `W` carries `V` to `B`. The cut is `[T]`: the stored bit is what
`T` shows. In the cut world `T` is a lever on `A` (`wall south`), which powers `A`
exactly as the repeater does.

* `cutOf`: the cut world is a cut of the latch (checked cell by cell, for every
  state, by evaluating the rules symbolically).
* `staged_cut`, `finite_cut`: the opened latch is a finite staged world, so the
  combinational G1 applies per stored bit.
* `realizes`: it realizes `spec`, `next (s, r) q = ¬r ∧ (s ∨ q)`, read at `U`.
* `cut_table`, `settled_table`: kernel `decide` over all 4 inputs × 2 stored bits:
  each `state i q` is cut-settled, and it is settled in the closed latch exactly
  when `next i q = q`.
* `memory`, `classify`: for `s = r = 0` the latch has two settled states, told
  apart by the stored bit and by nothing else.
* `follows_spec`: from **any** settled state, after any single lever change (any
  change except releasing both levers at once), **every** run is at
  `state b q'` with `q' = next b q` from tick `4 + delay W + delay T` on.
-/

namespace RedstoneFormal.Physics

namespace SR

def S : Pos := ⟨0, 0, 2⟩
def R : Pos := ⟨1, 2, 2⟩
def A : Pos := ⟨0, 0, 1⟩
def V : Pos := ⟨1, 0, 1⟩
def T : Pos := ⟨0, 1, 1⟩
def W : Pos := ⟨1, 1, 1⟩
def U : Pos := ⟨0, 2, 1⟩
def B : Pos := ⟨1, 2, 1⟩

def blocks : List (Pos × Block) :=
  [(⟨0, 1, 0⟩, .solid), (⟨1, 1, 0⟩, .solid), (A, .solid), (V, .torch (.wall .west)),
    (T, .repeater .north), (W, .repeater .south), (U, .torch (.wall .east)), (B, .solid),
    (S, .switch .floor), (R, .switch .floor)]

def cells : List Pos := blocks.map (·.1)

/-- The latch. -/
def world : World := World.ofList blocks

/-- The latch cut open at `T`: the repeater becomes a lever on `A`. -/
def cutWorld : World := fun p => if p = T then .switch (.wall .south) else world p

def C : List Pos := [T]

/-! ## The rules, evaluated symbolically -/

macro "sr_simp" : tactic => `(tactic|
  simp (config := {decide := true}) [gateTarget, blockPowered, strongPowered,
    dustPowered, points, conn, repeaterInput, Dir4.all, Dir6.all,
    Attach.all, Dir6.opposite, Attach.dir, Dir4.toDir6, Pos.step4, Pos.step, world, cutWorld,
    World.ofList, blocks, S, R, A, V, T, W, U, B, Block.isSolid, Block.isDust, Block.isTorch,
    Block.sticks, Block.repeaterOnAxis, Dir4.perp, Dir4.opposite, Block.beq_def])

section Targets

variable (i : Pos → Bool) (st : State)

theorem tS : gateTarget world i st S = i S := by sr_simp
theorem tR : gateTarget world i st R = i R := by sr_simp
theorem tV : gateTarget world i st V = !(st.lit T || st.lit S) := by sr_simp
theorem tU : gateTarget world i st U = !(st.lit W || st.lit R) := by sr_simp
theorem tT : gateTarget world i st T = st.lit U := by sr_simp
theorem tW : gateTarget world i st W = st.lit V := by sr_simp

theorem cS : gateTarget cutWorld i st S = i S := by sr_simp
theorem cR : gateTarget cutWorld i st R = i R := by sr_simp
theorem cV : gateTarget cutWorld i st V = !(st.lit S || st.lit T) := by sr_simp
theorem cU : gateTarget cutWorld i st U = !(st.lit W || st.lit R) := by sr_simp
theorem cT : gateTarget cutWorld i st T = i T := by sr_simp
theorem cW : gateTarget cutWorld i st W = st.lit V := by sr_simp

end Targets

theorem dV (rep : Pos → Nat) : gateDelay world rep V = 1 := rfl
theorem dU (rep : Pos → Nat) : gateDelay world rep U = 1 := rfl
theorem dS (rep : Pos → Nat) : gateDelay world rep S = 1 := rfl
theorem dR (rep : Pos → Nat) : gateDelay world rep R = 1 := rfl

/-! ## Cells -/

theorem finite : FiniteWorld world cells := fun _ hp => World.ofList_air hp

theorem T_mem : T ∈ cells := by decide

theorem finite_cut : FiniteWorld cutWorld cells := by
  intro p hp
  have hpT : p ≠ T := fun h => hp (h ▸ T_mem)
  simp only [cutWorld, hpT, ite_false]
  exact finite p hp

theorem mem_cells {p : Pos} (hp : p ∈ cells) :
    p = ⟨0, 1, 0⟩ ∨ p = ⟨1, 1, 0⟩ ∨ p = A ∨ p = V ∨ p = T ∨ p = W ∨ p = U ∨ p = B ∨
      p = S ∨ p = R := by
  simpa [cells, blocks] using hp

theorem gates {p : Pos} (h : isGate world p = true) :
    p = S ∨ p = R ∨ p = V ∨ p = T ∨ p = W ∨ p = U := by
  by_cases hp : p ∈ cells
  · rcases mem_cells hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      revert h <;> decide
  · simp [isGate, finite p hp] at h

theorem cut_isGate {p : Pos} (hp : p ≠ T) : isGate cutWorld p = isGate world p := by
  simp only [isGate, cutWorld, hp, ite_false]

theorem cut_gates {p : Pos} (h : isGate cutWorld p = true) :
    p = S ∨ p = R ∨ p = V ∨ p = T ∨ p = W ∨ p = U := by
  by_cases hp : p = T
  · exact Or.inr (Or.inr (Or.inr (Or.inl hp)))
  · rw [cut_isGate hp] at h
    exact gates h

theorem noDust (p : Pos) : (world p).isDust = false := by
  by_cases hp : p ∈ cells
  · rcases mem_cells hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  · simp [finite p hp, Block.isDust]

/-! ## The cut -/

/-- The repeater `T` cut into a lever: every other rule reads the same, for every state. -/
theorem cutOf : CutOf world cutWorld C where
  gate c hc := by
    simp only [C, List.mem_singleton] at hc
    subst hc
    decide
  lever c hc := by
    simp only [C, List.mem_singleton] at hc
    subst hc
    exact ⟨.wall .south, by simp [cutWorld]⟩
  same p hp := by
    simp only [C, List.mem_singleton] at hp
    simp [cutWorld, hp]
  target i st p hp := by
    simp only [C, List.mem_singleton] at hp
    by_cases hg : isGate world p = true
    · rcases gates hg with rfl | rfl | rfl | rfl | rfl | rfl
      · rw [cS, tS]
      · rw [cR, tR]
      · rw [cV, tV, Bool.or_comm]
      · exact absurd rfl hp
      · rw [cW, tW]
      · rw [cU, tU]
    · have hg' : isGate cutWorld p = false := by rw [cut_isGate hp]; simpa using hg
      rw [gateTarget_of_not_gate hg', gateTarget_of_not_gate (by simpa using hg)]
  dust st p hp := by
    rw [noDust p] at hp
    exact absurd hp (by decide)

/-- Stages of the opened latch: levers (with the cut lever `T`) 0, `V` 1, `W` 2, `U` 3. -/
def stage (p : Pos) : Nat := if p = V then 1 else if p = W then 2 else if p = U then 3 else 0

theorem staged_cut (i0 : Pos → Bool) : Staged cutWorld i0 stage := by
  intro g hg a b _ _ hlow
  rcases cut_gates hg with rfl | rfl | rfl | rfl | rfl | rfl
  · rw [cS, cS]
  · rw [cR, cR]
  · rw [cV, cV, hlow S (by decide) (by decide), hlow T (by decide) (by decide)]
  · rw [cT, cT]
  · rw [cW, cW, hlow V (by decide) (by decide)]
  · rw [cU, cU, hlow W (by decide) (by decide), hlow R (by decide) (by decide)]

/-! ## The specification -/

/-- Lever input for `(s, r)`. -/
def inp (i : Bool × Bool) : Pos → Bool := fun p => if p = S then i.1 else if p = R then i.2 else false

def iface : SeqIface (Bool × Bool) Bool Bool where
  inp := inp
  store q := fun _ => q
  decode b := b T
  read st := st.lit U

/-- Set-reset latch, `q = NOR(r, NOR(s, q))`: reset wins. -/
def spec : SeqSpec (Bool × Bool) Bool Bool where
  next i q := !i.2 && (i.1 || q)
  out i q := !i.2 && (i.1 || q)

theorem coded : iface.Coded C := by
  refine ⟨fun b b' h => h T (by simp [C]), fun _ => rfl, fun b c hc => ?_⟩
  simp only [C, List.mem_singleton] at hc
  subst hc
  rfl

/-- **The opened latch computes the specification** for every input and stored bit. -/
theorem realizes : Realizes world C iface spec := by
  rintro ⟨s, r⟩ q st ⟨hc, hrest, -⟩
  have hT : st.lit T = q := hc T (by simp [C])
  have hS : st.lit S = s := by rw [hrest S (by decide), tS]; simp [iface, inp]
  have hR : st.lit R = r := by rw [hrest R (by decide), tR]; simp [iface, inp, R, S]
  have hV := hrest V (by decide)
  have hW := hrest W (by decide)
  have hU := hrest U (by decide)
  rw [tV] at hV
  rw [tW] at hW
  rw [tU] at hU
  have hq : st.lit U = (!r && (s || q)) := by
    rw [hU, hW, hV, hR, hS, hT]
    cases s <;> cases r <;> cases q <;> rfl
  refine ⟨fun c hcm => ?_, hq⟩
  simp only [C, List.mem_singleton] at hcm
  subst hcm
  rw [tT, hq]
  rfl

/-! ## Kernel tables over all inputs and stored bits -/

/-- The cut-settled state for input `i` and stored bit `q`. -/
def state (i : Bool × Bool) (q : Bool) : State where
  lit p := if p = S then i.1 else if p = R then i.2 else if p = T then q
    else if p = V then !(q || i.1) else if p = W then !(q || i.1)
    else if p = U then (!i.2 && (i.1 || q)) else false
  level _ := 0

/-- In the opened latch, `state i q` is settled for every `(i, q)` (8 cases, kernel `decide`). -/
theorem cut_table : ∀ s r q : Bool,
    settledOn cutWorld (state (s, r) q) (cutInput C (inp (s, r)) (iface.store q)) cells = true := by
  decide

theorem state_cut (i : Bool × Bool) (q : Bool) :
    CutSettled world C (inp i) (iface.store q) (state i q) :=
  (cutSettled_iff cutOf).2 (settled_of_settledOn finite_cut (cut_table i.1 i.2 q))

/-- In the closed latch, `state i q` is settled exactly when `next i q = q` (kernel `decide`). -/
theorem settled_table : ∀ s r q : Bool,
    settledOn world (state (s, r) q) (inp (s, r)) cells = (spec.next (s, r) q == q) := by
  decide

/-- The same, from the general fixed-point theorem. -/
theorem state_settled_iff (i : Bool × Bool) (q : Bool) :
    Settled world (state i q) (inp i) ↔ spec.next i q = q :=
  realizes_settled realizes coded (state_cut i q)

/-- The fixed points: two for `s = r = 0` (memory), one otherwise. -/
theorem fixed_points : ∀ s r q : Bool,
    spec.next (s, r) q = q ↔ ((s, r) = (false, false) ∨ q = spec.next (s, r) false) := by
  decide

/-- **Memory.** With both levers off the latch has two settled states, which differ at the cut. -/
theorem memory :
    Settled world (state (false, false) false) (inp (false, false)) ∧
      Settled world (state (false, false) true) (inp (false, false)) ∧
      (state (false, false) false).lit T ≠ (state (false, false) true).lit T :=
  ⟨(state_settled_iff _ _).2 rfl, (state_settled_iff _ _).2 rfl, by decide⟩

/-- So the closed latch has no stage function (S-b fails without the cut). -/
theorem not_staged : ∀ stage, ¬ Staged world (inp (false, false)) stage :=
  not_staged_of_two_settled memory.1 memory.2.1 (g := T) (by decide) memory.2.2

/--
**Classification.** For every input, the settled states of the latch are exactly the
fixed points of `spec.next`, each reading `spec.out` at `U`, one per stored bit.
-/
theorem classify (i : Bool × Bool) :
    (∀ st, Settled world st (inp i) →
      spec.next i (st.lit T) = st.lit T ∧ st.lit U = spec.out i (st.lit T)) ∧
    (∀ q, spec.next i q = q →
      ∃ st, Settled world st (inp i) ∧ st.lit T = q ∧ st.lit U = spec.out i q) ∧
    (∀ a b, Settled world a (inp i) → Settled world b (inp i) → a.lit T = b.lit T →
      GateAgree world a b ∧ DustAgree world a b) := by
  obtain ⟨h1, h2, h3⟩ :=
    realizes_classify cutOf finite_cut (staged_cut (fun _ => false)) realizes coded i
  refine ⟨fun st h => ⟨(h1 st h).1, (h1 st h).2.2⟩, fun q hq => ?_, h3⟩
  obtain ⟨st, hs, hc, hr⟩ := h2 q hq
  exact ⟨st, hs, hc T (by simp [C]), hr⟩

/-- Every settled state for `i` agrees with `state i q`, `q` its stored bit, which is fixed. -/
theorem settled_eq_state {i : Bool × Bool} {st : State} (h : Settled world st (inp i)) :
    spec.next i (st.lit T) = st.lit T ∧ GateAgree world st (state i (st.lit T)) := by
  have hfix := ((classify i).1 st h).1
  refine ⟨hfix, ((classify i).2.2 st _ h ((state_settled_iff _ _).2 hfix) ?_).1⟩
  simp [state, T, S, R]

/-! ## Every run after a lever change -/

section Runs

variable (rep : Pos → Nat)

/-- Arrival times once the levers show `b`, for the three inputs that break the loop. -/
def arr (b : Bool × Bool) : Pos → Nat :=
  let dW := gateDelay world rep W
  let dT := gateDelay world rep T
  match b with
  | (true, false) => fun p =>
      if p = W then 1 + dW else if p = U then 2 + dW else if p = T then 2 + dW + dT else 1
  | (false, true) => fun p =>
      if p = T then 1 + dT else if p = V then 2 + dT else if p = W then 2 + dT + dW else 1
  | _ => fun p => if p = W then 1 + dW else if p = T then 1 + dT else 1

theorem lS : isLever world S = true := by decide
theorem lR : isLever world R = true := by decide

/-- Once the levers show `b ≠ (0,0)`, the latch is timed: the input breaks the loop. -/
theorem timed (b : Bool × Bool) (hb : b ≠ (false, false)) :
    TimedUnder world (inp b) rep (LeversShow world (inp b)) (arr rep b) := by
  have hdT : 1 ≤ gateDelay world rep T := gateDelay_pos T
  have hdW : 1 ≤ gateDelay world rep W := gateDelay_pos W
  intro g hg
  obtain ⟨s, r⟩ := b
  rcases gates hg with rfl | rfl | rfl | rfl | rfl | rfl <;>
  refine ⟨?_, fun x y _ _ hx hy hag => ?_⟩ <;>
  first
    | (rw [tS, tS])
    | (rw [tR, tR])
    | (rw [tV, tV, hx S lS, hy S lS]
       cases s <;> cases r <;> simp [inp] at hb ⊢ <;>
       rw [hag T (by decide) (by simp (config := {decide := true}) [arr, dV]; omega)])
    | (rw [tU, tU, hx R lR, hy R lR]
       cases s <;> cases r <;> simp [inp, R, S] at hb ⊢ <;>
       rw [hag W (by decide) (by simp (config := {decide := true}) [arr, dU]; omega)])
    | (rw [tW, tW, hag V (by decide) (by
        cases s <;> cases r <;> simp (config := {decide := true}) [arr] at hb ⊢ <;> omega)])
    | (rw [tT, tT, hag U (by decide) (by
        cases s <;> cases r <;> simp (config := {decide := true}) [arr] at hb ⊢ <;> omega)])
    | (cases s <;> cases r <;> simp (config := {decide := true}) [arr, dS, dR, dV, dU] <;> omega)

theorem arr_le (b : Bool × Bool) (g : Pos) (hg : isGate world g = true) :
    arr rep b g ≤ 2 + gateDelay world rep W + gateDelay world rep T := by
  obtain ⟨s, r⟩ := b
  rcases gates hg with rfl | rfl | rfl | rfl | rfl | rfl <;>
  cases s <;> cases r <;>
  simp (config := {decide := true}) [arr] <;> omega

theorem next_idem' : ∀ s r q : Bool, spec.next (s, r) (spec.next (s, r) q) = spec.next (s, r) q := by
  decide

theorem next_idem (b : Bool × Bool) (q : Bool) : spec.next b (spec.next b q) = spec.next b q :=
  next_idem' b.1 b.2 q

/--
**Set and reset.** From any settled state, after the levers switch to `b ≠ (0,0)`,
every run is at `state b (next b q)` from tick `4 + delay W + delay T` on
(`next b q` does not depend on `q` here).
-/
theorem forced {a b : Bool × Bool} (hb : b ≠ (false, false)) {sa : State}
    (hsa : Settled world sa (inp a)) {r : Nat → TState} (h0 : r 0 = quiet sa)
    (hrun : IsRun world (inp b) rep r) :
    ∀ t, 4 + gateDelay world rep W + gateDelay world rep T ≤ t →
      GateAgree world (r t).st (state b (spec.next b (sa.lit T))) := by
  intro t ht
  have href : Settled world (state b (spec.next b (sa.lit T))) (inp b) :=
    (state_settled_iff _ _).2 (next_idem _ _)
  exact (seq_forced finite hsa (timed rep b hb) (arr_le rep b) h0 hrun href t (by omega)).1

/-- **Hold.** Releasing one lever (or none) keeps the stored bit: every run is at the new
settled state from tick 2 on. Releasing both levers at once is excluded (a race). -/
theorem hold {a : Bool × Bool} (ha : a ≠ (true, true)) {sa : State}
    (hsa : Settled world sa (inp a)) {r : Nat → TState} (h0 : r 0 = quiet sa)
    (hrun : IsRun world (inp (false, false)) rep r) :
    ∀ t, 2 ≤ t → GateAgree world (r t).st (state (false, false) (sa.lit T)) := by
  obtain ⟨hfix, hag⟩ := settled_eq_state hsa
  have href : Settled world (state (false, false) (sa.lit T)) (inp (false, false)) :=
    (state_settled_iff _ _).2 rfl
  intro t ht
  refine (seq_hold finite hsa h0 hrun href (fun p hp hl => ?_) t ht).1
  rw [hag p hp]
  revert hfix ha
  obtain ⟨s, r'⟩ := a
  generalize sa.lit T = q
  rcases gates hp with rfl | rfl | rfl | rfl | rfl | rfl
  · exact absurd hl (by decide)
  · exact absurd hl (by decide)
  all_goals cases s <;> cases r' <;> cases q <;> decide

/--
**The latch follows its specification.** From any settled state for input `a`, switch
the levers to `b` (any change except releasing both at once). Every run, for every
firing order, is at `state b q'` with `q' = next b q` (`q` the stored bit) from tick
`4 + delay W + delay T` on: `T` stores `q'`, `U` reads `out b q'`, and `q'` is a fixed
point.
-/
theorem follows_spec {a b : Bool × Bool} (hrace : ¬ (a = (true, true) ∧ b = (false, false)))
    {sa : State} (hsa : Settled world sa (inp a)) {r : Nat → TState} (h0 : r 0 = quiet sa)
    (hrun : IsRun world (inp b) rep r) :
    spec.next b (spec.next b (sa.lit T)) = spec.next b (sa.lit T) ∧
    ∀ t, 4 + gateDelay world rep W + gateDelay world rep T ≤ t →
      GateAgree world (r t).st (state b (spec.next b (sa.lit T))) ∧
      (r t).st.lit T = spec.next b (sa.lit T) ∧
      (r t).st.lit U = spec.out b (spec.next b (sa.lit T)) := by
  refine ⟨next_idem _ _, fun t ht => ?_⟩
  have hag : GateAgree world (r t).st (state b (spec.next b (sa.lit T))) := by
    by_cases hb : b = (false, false)
    · subst hb
      have ha : a ≠ (true, true) := fun h => hrace ⟨h, rfl⟩
      have := hold rep ha hsa h0 hrun t (by omega)
      have hq : spec.next (false, false) (sa.lit T) = sa.lit T := by
        cases sa.lit T <;> rfl
      rw [hq]
      exact this
    · exact forced rep hb hsa h0 hrun t ht
  refine ⟨hag, ?_, ?_⟩
  · rw [hag T (by decide)]
    simp [state, T, S, R]
  · rw [hag U (by decide)]
    obtain ⟨s, r'⟩ := b
    generalize sa.lit T = q
    cases s <;> cases r' <;> cases q <;> decide

end Runs

/-- Both levers released at once from `s = r = 1`: the hold condition fails (`V` flips). -/
theorem race_not_hold : (state (false, false) false).lit V ≠ (state (true, true) false).lit V := by
  decide

end SR

/-! ## Specifications of the other cells (not realized in Lean yet) -/

/-- D latch, `(d, en)`: transparent while `en`. -/
def dLatchSpec : SeqSpec (Bool × Bool) Bool Bool where
  next i q := if i.2 then i.1 else q
  out i q := if i.2 then i.1 else q

/--
Falling-edge master-slave flip-flop, input `(d, clk)`, stored `(m, q)`: the master
follows `d` while `clk`, the slave follows the master while `¬clk`.
-/
def dffSpec : SeqSpec (Bool × Bool) (Bool × Bool) Bool where
  next i s := let m := if i.2 then i.1 else s.1
    (m, if i.2 then s.2 else m)
  out i s := if i.2 then s.2 else (if i.2 then i.1 else s.1)

/-- One application of `next` reaches a fixed point (no input change needs two rounds). -/
theorem dffSpec_settles : ∀ d c m q : Bool,
    dffSpec.next (d, c) (dffSpec.next (d, c) (m, q)) = dffSpec.next (d, c) (m, q) := by decide

/-- The flip-flop samples `d` on the falling edge of `clk`… -/
theorem dffSpec_falling_edge : ∀ d m q, dffSpec.next (d, true) (m, q) = (m, q) →
    (dffSpec.next (d, false) (m, q)).2 = d := by decide

/-- …and its output does not move on the rising edge or while `d` changes. -/
theorem dffSpec_holds : ∀ d d' m q, dffSpec.next (d, false) (m, q) = (m, q) →
    (dffSpec.next (d, true) (m, q)).2 = q ∧ (dffSpec.next (d', false) (m, q)).2 = q := by decide

theorem dLatchSpec_follows : ∀ d q, dLatchSpec.next (d, true) q = d ∧ dLatchSpec.next (d, false) q = q := by
  decide

end RedstoneFormal.Physics
