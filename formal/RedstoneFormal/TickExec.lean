import RedstoneFormal.Run

/-!
# Executing S1 ticks

`runDet` (`Run.lean`) is a run of the tick relation, but evaluating it directly
is hopeless: states are functions, every dust pass wraps the previous state in a
closure, and the pass bound `15 · |cells|` is always used in full. This file
gives a fast version and proves it *equal* to `runDet`, so `lake exe tick-check`
executes the verified run itself:

* `tabulate cells st` stores `st` on `cells` in a list and falls back to `st`
  elsewhere; it is `st` (`tabulate_eq`), but evaluating it once fixes the
  values, so later passes look them up instead of recomputing them.
* `relax` stops as soon as the dust is settled on `cells`; by `dustIter_stays`
  the result is the same as running all `15 · |cells|` passes
  (`settleFast_eq`).
* `runFast = runDet` (`runFast_eq`) in every finite world.

`syncStep` is a *diagnostic* only: all due gates take the targets they have at
the start of the tick (as the Rust simulator does within a cycle). It is not a
`Tick` in general, and no theorem is stated about it.
-/

namespace RedstoneFormal.Physics

/-! ## Tables -/

/-- Look `p` up; the fallback is a thunk, so it is only evaluated off the table. -/
def lookupT {α : Type} : List (Pos × α) → Pos → (Unit → α) → α
  | [], _, d => d ()
  | (q, v) :: l, p, d => if q = p then v else lookupT l p d

theorem lookupT_map {α : Type} (f : Pos → α) (l : List Pos) (p : Pos) :
    lookupT (l.map fun q => (q, f q)) p (fun _ => f p) = f p := by
  induction l with
  | nil => rfl
  | cons q l ih =>
    simp only [List.map_cons, lookupT]
    split
    · next h => rw [h]
    · exact ih

/--
Fallbacks as partial applications of `noinline` functions: written as
`fun _ => fb.lit p`, the compiler hoists `fb.lit p` out of the thunk and
evaluates it on every lookup, which makes a run exponential in its length.
-/
@[noinline] def fbLit (fb : State) (p : Pos) (_ : Unit) : Bool := fb.lit p
@[noinline] def fbLevel (fb : State) (p : Pos) (_ : Unit) : Nat := fb.level p
@[noinline] def fbPend (fb : Pos → Option Nat) (p : Pos) (_ : Unit) : Option Nat := fb p

/-- A state read from tables, falling back to `fb` off them. -/
@[noinline] def ofTables (lt : List (Pos × Bool)) (lv : List (Pos × Nat)) (fb : State) : State :=
  ⟨fun p => lookupT lt p (fbLit fb p), fun p => lookupT lv p (fbLevel fb p)⟩

/--
A tick state whose pending counters are read from a table. It returns a structure:
a `def` that returns a function is compiled with the function's argument as an
extra parameter, so a partial application would rebuild the table at every lookup.
-/
@[noinline] def withPend (st : State) (lp : List (Pos × Option Nat)) (fb : Pos → Option Nat) :
    TState :=
  ⟨st, fun p => lookupT lp p (fbPend fb p)⟩

/-- `st` stored on `cells`. -/
def tabulate (cells : List Pos) (st : State) : State :=
  ofTables (cells.map fun q => (q, st.lit q)) (cells.map fun q => (q, st.level q)) st

theorem tabulate_eq (cells : List Pos) (st : State) : tabulate cells st = st := by
  cases st with
  | mk lit level =>
    simp only [tabulate, ofTables, State.mk.injEq]
    exact ⟨funext fun p => lookupT_map lit cells p, funext fun p => lookupT_map level cells p⟩

/-- `s` with its pending counters stored on `cells`. -/
def tabulateT (cells : List Pos) (st : State) (pend : Pos → Option Nat) : TState :=
  withPend st (cells.map fun q => (q, pend q)) pend

theorem tabulateT_eq (cells : List Pos) (st : State) (pend : Pos → Option Nat) :
    tabulateT cells st pend = ⟨st, pend⟩ := by
  simp only [tabulateT, withPend, TState.mk.injEq, true_and]
  exact funext fun p => lookupT_map pend cells p

/-! ## Fast dust relaxation -/

section Fast

variable (w : World) (input : Pos → Bool) (rep : Pos → Nat) (cells : List Pos)

/-- The dust is settled on `cells`. -/
def dustOK (st : State) : Bool :=
  cells.all fun p => !(w p).isDust || st.level p == dustTarget w st p

/-- Dust passes until settled, at most `fuel` of them. -/
def relax : Nat → State → State
  | 0, cur => cur
  | fuel + 1, cur => if dustOK w cells cur then cur else relax fuel (tabulate cells (dustStep w cur))

def settleFast (st : State) : State :=
  relax w cells (15 * cells.length) (tabulate cells (dustIter w st 0))

def fireOneFast (p : Pos) (a : State) : State :=
  settleFast w cells
    (tabulate cells ⟨fun q => if q = p then gateTarget w input a p else a.lit q, a.level⟩)

def fireAllFast : List Pos → State → State
  | [], a => a
  | p :: ps, a => fireAllFast ps (fireOneFast w input cells p a)

def stepFast (s : TState) : TState :=
  let mid := fireAllFast w input cells (dueList cells s.pend) s.st
  tabulateT cells mid (nextPend w input rep s.pend mid)

def runFast (s0 : TState) : Nat → TState
  | 0 => s0
  | t + 1 => stepFast w input rep cells (runFast s0 t)

/-- Diagnostic: every due gate takes the target it has at the start of the tick. -/
def syncStep (s : TState) : TState :=
  let due := dueList cells s.pend
  let a := s.st
  let lit := tabulate cells ⟨fun q => if due.contains q then gateTarget w input a q else a.lit q,
    a.level⟩
  let mid := settleFast w cells lit
  tabulateT cells mid (nextPend w input rep s.pend mid)

end Fast

variable {w : World} {input : Pos → Bool} {rep : Pos → Nat} {cells : List Pos}

theorem relax_eq (hfin : FiniteWorld w cells) (st : State) :
    ∀ fuel n, relax w cells fuel (dustIter w st n) = dustIter w st (n + fuel) := by
  intro fuel
  induction fuel with
  | zero => intro n; rfl
  | succ fuel ih =>
    intro n
    simp only [relax]
    split
    · next hok =>
      have hs : DustSettled w (dustIter w st n) := by
        intro p hp
        by_cases hc : p ∈ cells
        · have := List.all_eq_true.1 hok p hc
          simpa [hp] using this
        · simp [hfin p hc, Block.isDust] at hp
      exact (dustIter_stays st hs (n + (fuel + 1)) (by omega)).symm
    · rw [tabulate_eq, show dustStep w (dustIter w st n) = dustIter w st (n + 1) from rfl, ih]
      congr 1
      omega

theorem settleFast_eq (hfin : FiniteWorld w cells) (st : State) :
    settleFast w cells st = settleDust w cells st := by
  unfold settleFast settleDust
  rw [tabulate_eq, relax_eq hfin st, Nat.zero_add]

theorem fireOneFast_eq (hfin : FiniteWorld w cells) (p : Pos) (a : State) :
    fireOneFast w input cells p a = fireOne w input cells p a := by
  unfold fireOneFast fireOne
  rw [tabulate_eq, settleFast_eq hfin]

theorem fireAllFast_eq (hfin : FiniteWorld w cells) :
    ∀ order a, fireAllFast w input cells order a = fireAll w input cells order a := by
  intro order
  induction order with
  | nil => intro a; rfl
  | cons p ps ih =>
    intro a
    simp only [fireAllFast, fireAll, fireOneFast_eq hfin, ih]

theorem stepFast_eq (hfin : FiniteWorld w cells) (s : TState) :
    stepFast w input rep cells s = stepWith w input rep cells (dueList cells s.pend) s := by
  simp only [stepFast, stepWith, fireAllFast_eq hfin, tabulateT_eq]

/-- **The executed run is the verified run.** -/
theorem runFast_eq (hfin : FiniteWorld w cells) (s0 : TState) :
    ∀ t, runFast w input rep cells s0 t = runDet w input rep cells s0 t := by
  intro t
  induction t with
  | zero => rfl
  | succ t ih =>
    show stepFast w input rep cells (runFast w input rep cells s0 t) = _
    rw [ih, stepFast_eq hfin]
    rfl

theorem runFast_isRun (hfin : FiniteWorld w cells) {s0 : TState} (h0 : PendGates w s0.pend) :
    IsRun w input rep (runFast w input rep cells s0) := by
  have : runFast w input rep cells s0 = runDet w input rep cells s0 := funext (runFast_eq hfin s0)
  rw [this]
  exact runDet_isRun hfin h0

/--
The start state `tick-check` uses: dust relaxed, and every unstable gate scheduled
with its delay (what a tick leaves behind). It satisfies the hypotheses of
`converges_runWith` and `arrives`.
-/
def startState (w : World) (input : Pos → Bool) (rep : Pos → Nat) (cells : List Pos)
    (lit : Pos → Bool) : TState :=
  let st := settleFast w cells ⟨lit, fun _ => 0⟩
  tabulateT cells st (nextPend w input rep (fun _ => none) st)

theorem startState_ok (hfin : FiniteWorld w cells) (lit : Pos → Bool) :
    DustSettled w (startState w input rep cells lit).st ∧
      PendOK w rep (startState w input rep cells lit).pend ∧
      PendGates w (startState w input rep cells lit).pend := by
  simp only [startState, tabulateT_eq, settleFast_eq hfin]
  refine ⟨settleDust_dustSettled hfin _, fun p k hk => ?_, fun p k hk => ?_⟩
  · simp only [nextPend] at hk
    split at hk
    · simp at hk
    · simp only [Option.some.injEq] at hk
      omega
  · simp only [nextPend] at hk
    split at hk
    · simp at hk
    · next hun =>
      cases hg : isGate w p with
      | true => rfl
      | false => exact absurd (gateTarget_of_not_gate hg).symm hun

end RedstoneFormal.Physics
