import RedstoneFormal.Physics

/-!
# S1: tick transitions over the settled-state semantics

`Physics.lean` (S0) says which states are *settled*. This file adds the tick
layer S1 of `docs/lean_exact_placer_verification.md` §2.2 and connects the two.
The full account (definitions, hypotheses, what is proved and what is not) is in
`docs/lean_g1_combinational.md`.

* **Gates** are the components with a Boolean output: torches, repeaters and
  levers. `gateTarget` is the value a gate would take now; it is exactly the
  right-hand side of `cellSettled`.
* **Dust and blocks take 0 rt.** Every tick-boundary state, and every state
  between two gate firings, is `DustSettled`: each dust cell is at its
  `dustTarget`. A firing is followed by *some* dust-settled state with the new
  gate outputs (`FireStep`); the relation does not assume that this state is
  unique.
* **Gates take time.** `pend p = some k` is an update of gate `p` scheduled
  `k` ticks ahead. A gate that is unstable at the end of a tick and has no
  pending update is scheduled `gateDelay p` ticks ahead: 1 for torches and
  levers, `max 1 (rep p)` for a repeater whose delay setting is `rep p`.
* **Order within a tick is free.** The updates due in a tick fire one at a
  time in *any* order (`Tick` quantifies over the order); each firing reads the
  state left by the previous ones, as Minecraft's scheduled ticks re-read their
  inputs when they run. Theorems about `Tick` hold for every order.

Not modelled (they are excluded from the semantics, see the design document
§2.3): torch burnout, repeater locking, and repeater pulse extension (a
Minecraft repeater that has started to turn on finishes the pulse even if its
input dropped; here a firing repeater re-reads its input like a torch).
Scheduling is decided at tick boundaries, from the state after all firings.
-/

namespace RedstoneFormal.Physics

section Gates

variable (w : World) (input : Pos → Bool)

/-- Torches, repeaters and levers: the components with a Boolean output. -/
def isGate (p : Pos) : Bool :=
  match w p with
  | .torch _ | .repeater _ | .switch _ => true
  | _ => false

/-- The output gate `p` would take in state `st`; other cells keep their bit. -/
def gateTarget (st : State) (p : Pos) : Bool :=
  match w p with
  | .switch _ => input p
  | .torch a => !blockPowered w st (p.step a.dir)
  | .repeater d => repeaterInput w st p d
  | _ => st.lit p

/-- Every dust cell is at the level its neighbours give it (dust takes 0 rt). -/
def DustSettled (st : State) : Prop :=
  ∀ p, (w p).isDust = true → st.level p = dustTarget w st p

/-- Every gate shows its target. -/
def GatesStable (st : State) : Prop :=
  ∀ p, st.lit p = gateTarget w input st p

end Gates

theorem gateTarget_of_not_gate {w : World} {input : Pos → Bool} {st : State} {p : Pos}
    (h : isGate w p = false) :
    gateTarget w input st p = st.lit p := by
  unfold isGate at h
  unfold gateTarget
  split <;> simp_all

/-- S0 splits into the gate part and the dust part. -/
theorem settled_iff {w : World} {st : State} {input : Pos → Bool} :
    Settled w st input ↔ GatesStable w input st ∧ DustSettled w st := by
  constructor
  · intro h
    refine ⟨fun p => ?_, fun p hp => ?_⟩
    · have hp := h p
      unfold cellSettled at hp
      unfold gateTarget
      cases hw : w p <;> simp_all
    · have hp' := h p
      unfold cellSettled at hp'
      cases hw : w p <;> simp_all [Block.isDust]
  · rintro ⟨hg, hd⟩ p
    have hgp := hg p
    unfold cellSettled
    unfold gateTarget at hgp
    cases hw : w p <;> simp_all
    exact hd p (by simp [hw, Block.isDust])

/-! ## Tick states and the tick relation -/

/-- A tick-boundary state: outputs and dust levels, and the pending gate updates. -/
structure TState where
  st : State
  pend : Pos → Option Nat

section Tick

variable (w : World) (input : Pos → Bool) (rep : Pos → Nat)

/-- Ticks until a scheduled update runs: torches and levers 1 rt, repeaters `rep p`. -/
def gateDelay (p : Pos) : Nat :=
  match w p with
  | .repeater _ => max 1 (rep p)
  | _ => 1

/--
Gate `p` fires in state `a`: it takes its current target, every other output is
kept, then dust settles again (any dust-settled outcome; non-dust levels kept).
-/
def FireStep (p : Pos) (a b : State) : Prop :=
  (∀ q, b.lit q = if q = p then gateTarget w input a p else a.lit q) ∧
    DustSettled w b ∧
    ∀ q, (w q).isDust = false → b.level q = a.level q

/-- Firing a list of gates one after another. -/
inductive FireSeq : List Pos → State → State → Prop
  | nil (a : State) : FireSeq [] a a
  | cons {p : Pos} {ps : List Pos} {a b c : State} :
      FireStep w input p a b → FireSeq ps b c → FireSeq (p :: ps) a c

/-- A pending update runs in this tick when its counter is at most 1. -/
def isDue : Option Nat → Bool
  | some k => decide (k ≤ 1)
  | none => false

/--
Pending updates after a tick: counters above 1 count down; a gate whose update
ran (or had none) is scheduled again iff it is unstable after all firings.
-/
def nextPend (pend : Pos → Option Nat) (mid : State) (p : Pos) : Option Nat :=
  match pend p with
  | some (k + 2) => some (k + 1)
  | _ => if mid.lit p = gateTarget w input mid p then none else some (gateDelay w rep p)

/--
One redstone tick. The due updates fire in an arbitrary order (`order` lists
each due gate once), then pending counters advance.
-/
def Tick (s s' : TState) : Prop :=
  ∃ order : List Pos, order.Nodup ∧ (∀ p, p ∈ order ↔ isDue (s.pend p) = true) ∧
    FireSeq w input order s.st s'.st ∧ ∀ p, s'.pend p = nextPend w input rep s.pend s'.st p

end Tick

/-- No update is pending. -/
def quiet (st : State) : TState := ⟨st, fun _ => none⟩

/-! ## S0 ↔ S1: settled states are the quiet fixed points of `Tick` -/

theorem fireSeq_nil_eq {w : World} {input : Pos → Bool} {a b : State}
    (h : FireSeq w input [] a b) : b = a := by
  cases h
  rfl

/-- A settled state with nothing pending ticks to itself. -/
theorem tick_of_settled {w : World} {input : Pos → Bool} {rep : Pos → Nat} {st : State}
    (hs : Settled w st input) : Tick w input rep (quiet st) (quiet st) := by
  have hg := (settled_iff.1 hs).1
  refine ⟨[], List.nodup_nil, ?_, FireSeq.nil _, ?_⟩
  · intro p
    simp [quiet, isDue]
  · intro p
    simp [quiet, nextPend, ← hg p]

/-- …and to nothing else: whatever the order, a settled quiet state stays put. -/
theorem tick_from_settled {w : World} {input : Pos → Bool} {rep : Pos → Nat} {st : State}
    {s' : TState} (hs : Settled w st input) (h : Tick w input rep (quiet st) s') :
    s' = quiet st := by
  have hg := (settled_iff.1 hs).1
  obtain ⟨order, -, hmem, hseq, hpend⟩ := h
  have horder : order = [] := by
    cases order with
    | nil => rfl
    | cons p ps => simpa [quiet, isDue] using (hmem p).1 (by simp)
  subst horder
  have hst := fireSeq_nil_eq hseq
  cases s' with
  | mk st' pend' =>
    simp only at hst
    subst hst
    have : pend' = fun _ => none := by
      funext p
      simpa [quiet, nextPend, ← hg p] using hpend p
    simp [quiet, this]

/-- A dust-settled quiet state that ticks to itself is settled. -/
theorem settled_of_tick_self {w : World} {input : Pos → Bool} {rep : Pos → Nat} {st : State}
    (hd : DustSettled w st) (h : Tick w input rep (quiet st) (quiet st)) :
    Settled w st input := by
  obtain ⟨order, -, -, -, hpend⟩ := h
  refine settled_iff.2 ⟨fun p => ?_, hd⟩
  have hp := hpend p
  simp only [quiet, nextPend] at hp
  by_cases hstab : st.lit p = gateTarget w input st p
  · exact hstab
  · simp [hstab] at hp

/--
S0 ↔ S1. For a dust-settled state (dust takes 0 rt, so every tick-boundary state
is one), being settled is the same as being a fixed point of the tick relation
with nothing pending.
-/
theorem settled_iff_tick_fixed {w : World} {input : Pos → Bool} {rep : Pos → Nat} {st : State}
    (hd : DustSettled w st) :
    Settled w st input ↔
      Tick w input rep (quiet st) (quiet st) ∧
        ∀ s', Tick w input rep (quiet st) s' → s' = quiet st :=
  ⟨fun hs => ⟨tick_of_settled hs, fun _ h => tick_from_settled hs h⟩,
    fun h => settled_of_tick_self hd h.1⟩

end RedstoneFormal.Physics
