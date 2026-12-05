import RedstoneFormal.Convergence
import RedstoneFormal.Examples

/-!
# S1, S-b and S-c on concrete worlds

* The inverter of `Examples.lean` is `Staged` (lever stage 0, torch stage 1), so
  its settled state is unique for each lever input and every tick run settles
  in at most 4 ticks. A concrete three-tick run, from the settled state for
  input `false` after the lever is switched on, is checked tick by tick with the
  kernel (`decide`).
* Without `Staged` the conclusions fail. A two-torch latch has two settled
  states (so no stage function exists for it), and a torch that powers its own
  support through two dust cells has no settled state at all.
-/

set_option linter.unusedSimpArgs false

namespace RedstoneFormal.Physics

theorem Block.beq_def (a b : Block) : (a == b) = decide (a = b) := rfl

theorem finite_ofList (blocks : List (Pos × Block)) :
    FiniteWorld (World.ofList blocks) (blocks.map (·.1)) :=
  fun _ hp => World.ofList_air hp

theorem isGate_mem {blocks : List (Pos × Block)} {p : Pos}
    (h : isGate (World.ofList blocks) p = true) : p ∈ blocks.map (·.1) := by
  by_cases hp : p ∈ blocks.map (·.1)
  · exact hp
  · simp [isGate, World.ofList_air hp] at h

/-! ## Finite checks for dust and pending updates -/

theorem dustSettled_of_on {w : World} {cells : List Pos} (hfin : FiniteWorld w cells)
    {st : State}
    (h : cells.all (fun p => !(w p).isDust || st.level p == dustTarget w st p) = true) :
    DustSettled w st := by
  intro p hp
  by_cases hc : p ∈ cells
  · have := List.all_eq_true.1 h p hc
    simpa [hp] using this
  · simp [hfin p hc, Block.isDust] at hp

theorem pend_of_on {w : World} {input : Pos → Bool} {rep : Pos → Nat} {cells : List Pos}
    (hfin : FiniteWorld w cells) {pend pend' : Pos → Option Nat} {mid : State}
    (hout : ∀ p, p ∉ cells → pend p = none ∧ pend' p = none)
    (h : cells.all (fun p => pend' p == nextPend w input rep pend mid p) = true) :
    ∀ p, pend' p = nextPend w input rep pend mid p := by
  intro p
  by_cases hc : p ∈ cells
  · simpa using List.all_eq_true.1 h p hc
  · obtain ⟨h1, h2⟩ := hout p hc
    have hair := hfin p hc
    simp [nextPend, h1, h2, gateTarget, hair]

/-! ## The inverter -/

def inverterStage (p : Pos) : Nat := if p = torch then 1 else 0

theorem inverter_gates {p : Pos} (h : isGate inverter p = true) : p = lever ∨ p = torch := by
  have hm := isGate_mem (blocks := inverterBlocks) h
  simp only [inverterBlocks, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil,
    or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact Or.inl rfl
  · exact absurd h (by decide)
  · exact Or.inr rfl
  all_goals exact absurd h (by decide)

theorem inverter_lever_target (input : Pos → Bool) (st : State) :
    gateTarget inverter input st lever = input lever := rfl

theorem inverter_torch_target (input : Pos → Bool) (st : State) :
    gateTarget inverter input st torch = !st.lit lever := by
  simp (config := {decide := true}) [gateTarget, blockPowered, strongPowered, dustPowered, points,
    conn, Dir4.all, Attach.all, Dir6.opposite, Attach.dir, Dir4.toDir6, Pos.step4, Pos.step,
    inverter, World.ofList, inverterBlocks, support, lever, torch, dust₁, dust₂, Block.isSolid,
    Block.isDust, Block.isTorch, Block.sticks, Block.repeaterOnAxis, Dir4.perp, Dir4.opposite,
    Block.beq_def]

/-- The inverter is combinational: the torch reads only the lever. -/
theorem inverter_staged (input : Pos → Bool) : Staged inverter input inverterStage := by
  intro g hg a b _ _ hlow
  rcases inverter_gates hg with rfl | rfl
  · rfl
  · rw [inverter_torch_target, inverter_torch_target,
      hlow lever (by decide) (by decide)]

/-- S-b on the inverter: every settled state is `inverterState b` on gates and dust. -/
theorem inverter_unique (b : Bool) {st : State} (h : Settled inverter st (fun _ => b)) :
    GateAgree inverter st (inverterState b) ∧ DustAgree inverter st (inverterState b) :=
  settled_unique (finite_ofList inverterBlocks) (inverter_staged _) h (inverter_settled b)

/-- S-c on the inverter: every run settles into `inverterState b` within 4 ticks. -/
theorem inverter_converges (b : Bool) {rep : Pos → Nat} {r : Nat → TState}
    (hrun : IsRun inverter (fun _ => b) rep r) (hd0 : DustSettled inverter (r 0).st)
    (hp0 : PendOK inverter rep (r 0).pend) :
    ∀ t, 4 ≤ t →
      GateAgree inverter (r t).st (inverterState b) ∧ DustAgree inverter (r t).st (inverterState b) := by
  intro t ht
  refine converges_unique (finite_ofList inverterBlocks) (inverter_staged _) (S := 1)
    (cost := fun _ => 2) (fun g hg => ?_) (fun g hg => ?_) hrun hd0 hp0 (inverter_settled b) t
    (by rw [costSum_const]; omega)
  · rcases inverter_gates hg with rfl | rfl <;> decide
  · rcases inverter_gates hg with rfl | rfl
    · show gateDelay inverter rep lever + 1 ≤ 2
      have : gateDelay inverter rep lever = 1 := rfl
      omega
    · show gateDelay inverter rep torch + 1 ≤ 2
      have : gateDelay inverter rep torch = 1 := rfl
      omega

/-! ### A concrete run: the lever is switched on

Tick 0 sees the unstable lever and schedules it; tick 1 fires it, which makes
the torch unstable; tick 2 fires the torch and the dust goes dark. From tick 3
on the run sits in `inverterState true`.
-/

/-- Lever on, torch still lit, dust still at 15 and 14. -/
def invMid : State where
  lit p := decide (p = lever) || decide (p = torch)
  level := (inverterState false).level

def invRun : Nat → TState
  | 0 => quiet (inverterState false)
  | 1 => ⟨inverterState false, fun p => if p = lever then some 1 else none⟩
  | 2 => ⟨invMid, fun p => if p = torch then some 1 else none⟩
  | _ => quiet (inverterState true)

theorem lever_ne_torch : lever ≠ torch := by decide

theorem invCells_lever : lever ∈ inverterBlocks.map (·.1) := by decide
theorem invCells_torch : torch ∈ inverterBlocks.map (·.1) := by decide

theorem invRun_tick0 : Tick inverter (fun _ => true) (fun _ => 1) (invRun 0) (invRun 1) := by
  refine ⟨[], List.nodup_nil, fun p => by simp [invRun, quiet, isDue], FireSeq.nil _, ?_⟩
  apply pend_of_on (finite_ofList inverterBlocks)
  · intro p hp
    have : p ≠ lever := fun h => hp (h ▸ invCells_lever)
    simp [invRun, quiet, this]
  · decide

theorem invRun_tick1 : Tick inverter (fun _ => true) (fun _ => 1) (invRun 1) (invRun 2) := by
  refine ⟨[lever], by simp, fun p => ?_, ?_, ?_⟩
  · by_cases hp : p = lever <;> simp [invRun, hp, isDue]
  show FireSeq inverter (fun _ => true) [lever] (inverterState false) invMid
  refine FireSeq.cons (b := invMid) ⟨fun q => ?_, ?_, fun _ _ => rfl⟩ (FireSeq.nil _)
  · rw [inverter_lever_target]
    by_cases h1 : q = lever
    · subst h1; simp [invMid]
    · by_cases h2 : q = torch
      · subst h2; simp [invMid, inverterState, lever_ne_torch.symm]
      · simp [invMid, inverterState, h1, h2]
  · exact dustSettled_of_on (finite_ofList inverterBlocks) (by decide)
  · apply pend_of_on (finite_ofList inverterBlocks)
    · intro p hp
      have h1 : p ≠ lever := fun h => hp (h ▸ invCells_lever)
      have h2 : p ≠ torch := fun h => hp (h ▸ invCells_torch)
      simp [invRun, h1, h2]
    · decide

theorem invRun_tick2 : Tick inverter (fun _ => true) (fun _ => 1) (invRun 2) (invRun 3) := by
  refine ⟨[torch], by simp, fun p => ?_, ?_, ?_⟩
  · by_cases hp : p = torch <;> simp [invRun, hp, isDue]
  show FireSeq inverter (fun _ => true) [torch] invMid (inverterState true)
  refine FireSeq.cons (b := inverterState true) ⟨fun q => ?_, ?_, fun q hq => ?_⟩
    (FireSeq.nil _)
  · rw [inverter_torch_target]
    by_cases h1 : q = torch
    · subst h1; simp [invRun, quiet, invMid, inverterState, lever_ne_torch.symm]
    · by_cases h2 : q = lever
      · subst h2; simp [invRun, quiet, invMid, inverterState, lever_ne_torch]
      · simp [invRun, quiet, invMid, inverterState, h1, h2]
  · exact dustSettled_of_on (finite_ofList inverterBlocks) (by decide)
  · by_cases h1 : q = dust₁
    · subst h1; simp [Block.isDust] at hq; exact absurd hq (by decide)
    · by_cases h2 : q = dust₂
      · subst h2; exact absurd hq (by decide)
      · simp [invRun, quiet, invMid, inverterState, h1, h2]
  · apply pend_of_on (finite_ofList inverterBlocks)
    · intro p hp
      have h2 : p ≠ torch := fun h => hp (h ▸ invCells_torch)
      simp [invRun, quiet, h2]
    · decide

/-- `invRun` is a run of the inverter with the lever on (any delay setting: no repeaters). -/
theorem invRun_isRun : IsRun inverter (fun _ => true) (fun _ => 1) invRun := by
  intro t
  match t with
  | 0 => exact invRun_tick0
  | 1 => exact invRun_tick1
  | 2 => exact invRun_tick2
  | t + 3 => exact tick_of_settled (inverter_settled true)

/-- The run reaches the settled state at tick 3, within the bound 4 of `inverter_converges`. -/
theorem invRun_settles : ∀ t, 3 ≤ t → Settled inverter (invRun t).st (fun _ => true) := by
  intro t ht
  match t, ht with
  | t + 3, _ => exact inverter_settled true

/-- …and is not settled at tick 2: the bound is not vacuous. -/
theorem invRun_not_settled_2 : ¬ Settled inverter (invRun 2).st (fun _ => true) := by
  intro h
  have := h torch
  revert this
  decide

/-! ## Without `Staged`: a latch has two settled states -/

def latchA : Pos := ⟨0, 0, 1⟩
def latchT1 : Pos := ⟨1, 0, 1⟩
def latchD1 : Pos := ⟨2, 0, 1⟩
def latchB : Pos := ⟨3, 0, 1⟩
def latchT2 : Pos := ⟨4, 0, 1⟩

/-- Dust from `latchT2` back to the west side of `latchA`, with its levels when `latchT2` is lit. -/
def latchReturn : List (Pos × Nat) :=
  [(⟨4, 1, 1⟩, 15), (⟨4, 2, 1⟩, 14), (⟨3, 2, 1⟩, 13), (⟨2, 2, 1⟩, 12), (⟨1, 2, 1⟩, 11),
    (⟨0, 2, 1⟩, 10), (⟨-1, 2, 1⟩, 9), (⟨-2, 2, 1⟩, 8), (⟨-2, 1, 1⟩, 7), (⟨-2, 0, 1⟩, 6),
    (⟨-1, 0, 1⟩, 5)]

/--
Two torches, each switching off the other's support:
`latchT1` (on `latchA`) lights `latchD1`, which powers `latchB`; `latchT2`
(on `latchB`) lights the return dust, which powers `latchA` from the west.
-/
def latchBlocks : List (Pos × Block) :=
  [(latchA, .solid), (latchT1, .torch (.wall .west)), (latchD1, .dust), (latchB, .solid),
    (latchT2, .torch (.wall .west))] ++ latchReturn.map (fun c => (c.1, .dust))

def latch : World := World.ofList latchBlocks

def levelOf (l : List (Pos × Nat)) (p : Pos) : Nat :=
  ((l.find? (fun c => c.1 == p)).map (·.2)).getD 0

/-- `latchT1` lit. -/
def latchX : State where
  lit p := p = latchT1
  level p := if p = latchD1 then 15 else 0

/-- `latchT2` lit. -/
def latchY : State where
  lit p := p = latchT2
  level := levelOf latchReturn

theorem latchX_settled : Settled latch latchX (fun _ => false) := by
  apply settled_of_settledOn (cells := latchBlocks.map (·.1))
  · intro p hp; exact World.ofList_air hp
  · decide

theorem latchY_settled : Settled latch latchY (fun _ => false) := by
  apply settled_of_settledOn (cells := latchBlocks.map (·.1))
  · intro p hp; exact World.ofList_air hp
  · decide

/-- The latch has no stage function: S-b's hypothesis cannot be dropped. -/
theorem latch_not_staged : ∀ stage, ¬ Staged latch (fun _ => false) stage :=
  not_staged_of_two_settled latchX_settled latchY_settled (g := latchT1) (by decide) (by decide)

/-! ## Without `Staged`: a self-inverting torch has no settled state -/

def clockA : Pos := ⟨0, 0, 1⟩
def clockT : Pos := ⟨1, 0, 1⟩
def clockD1 : Pos := ⟨1, 0, 2⟩
def clockD2 : Pos := ⟨0, 0, 2⟩

/-- A torch on `clockA` lights the dust on top of it, which feeds the dust on top of `clockA`. -/
def clockBlocks : List (Pos × Block) :=
  [(clockA, .solid), (clockT, .torch (.wall .west)), (clockD1, .dust), (clockD2, .dust)]

def clock : World := World.ofList clockBlocks

theorem clock_T (input : Pos → Bool) (st : State) :
    cellSettled clock st input clockT = (st.lit clockT == !decide (st.level clockD2 > 0)) := by
  simp (config := {decide := true}) [cellSettled, blockPowered, strongPowered,
    dustPowered, points, conn, Dir4.all,
    Attach.all, Dir6.opposite, Attach.dir, Dir4.toDir6, Pos.step4, Pos.step, clock, World.ofList,
    clockBlocks, clockA, clockT, clockD1, clockD2, Block.isSolid, Block.isDust, Block.isTorch,
    Block.sticks, Block.repeaterOnAxis, Dir4.perp, Dir4.opposite, Block.beq_def]

theorem clock_D1 (input : Pos → Bool) (st : State) :
    cellSettled clock st input clockD1 =
      (st.level clockD1 == if st.lit clockT then 15 else st.level clockD2 - 1) := by
  simp (config := {decide := true}) [cellSettled, dustTarget, drivesDust, dustNeighbors,
    strongPowered, Dir6.all, Dir4.all, Attach.all, Dir6.opposite, Attach.dir, Dir4.toDir6,
    Pos.step4, Pos.step, clock, World.ofList, clockBlocks, clockA, clockT, clockD1, clockD2,
    Block.isSolid, Block.isDust, Block.isTorch, Block.beq_def]
  rfl

theorem clock_D2 (input : Pos → Bool) (st : State) :
    cellSettled clock st input clockD2 = (st.level clockD2 == st.level clockD1 - 1) := by
  simp (config := {decide := true}) [cellSettled, dustTarget, drivesDust, dustNeighbors,
    strongPowered, Dir6.all, Dir4.all, Attach.all, Dir6.opposite, Attach.dir, Dir4.toDir6,
    Pos.step4, Pos.step, clock, World.ofList, clockBlocks, clockA, clockT, clockD1, clockD2,
    Block.isSolid, Block.isDust, Block.isTorch, Block.beq_def]

/-- The clock never settles, whatever the state: S-c needs `Staged` (or some other cycle-freedom). -/
theorem clock_no_settled (input : Pos → Bool) (st : State) : ¬ Settled clock st input := by
  intro hs
  have hT := hs clockT
  have h1 := hs clockD1
  have h2 := hs clockD2
  rw [clock_T] at hT
  rw [clock_D1] at h1
  rw [clock_D2] at h2
  clear hs
  simp only [beq_iff_eq] at hT h1 h2
  cases hl : st.lit clockT
  · rw [hl] at hT h1
    simp only [Bool.false_eq_true, ite_false] at h1
    have h0 : st.level clockD2 = 0 := by omega
    simp [h0] at hT
  · rw [hl] at hT h1
    simp only [ite_true] at h1
    have h14 : st.level clockD2 = 14 := by omega
    simp [h14] at hT

end RedstoneFormal.Physics
