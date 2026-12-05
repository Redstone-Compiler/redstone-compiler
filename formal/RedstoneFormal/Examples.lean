import RedstoneFormal.Physics

/-!
# Evaluated examples of the settled-state semantics

A lever-driven inverter followed by two dust cells. These are the first
fixtures of the differential test planned in
`docs/lean_exact_placer_verification.md`: the same world must give the same
settled torch, repeater and dust values in `src/world/simulator.rs`.

```
z=1:  lever(wall E)  solid  torch(wall W)  dust  dust        x = 0 … 4
z=0:                                       solid solid
```
-/

namespace RedstoneFormal.Physics

/-- A world given by its occupied cells; everything else is air. -/
def World.ofList (blocks : List (Pos × Block)) : World :=
  fun p => ((blocks.find? (fun b => b.1 == p)).map (·.2)).getD .air

theorem World.ofList_air {blocks : List (Pos × Block)} {p : Pos}
    (h : p ∉ blocks.map (·.1)) : World.ofList blocks p = .air := by
  unfold World.ofList
  have hnone : blocks.find? (fun b => b.1 == p) = none := by
    rw [List.find?_eq_none]
    intro b hb heq
    apply h
    rw [List.mem_map]
    exact ⟨b, hb, by simpa using heq⟩
  simp [hnone]

def lever : Pos := ⟨0, 0, 1⟩
def support : Pos := ⟨1, 0, 1⟩
def torch : Pos := ⟨2, 0, 1⟩
def dust₁ : Pos := ⟨3, 0, 1⟩
def dust₂ : Pos := ⟨4, 0, 1⟩

def inverterBlocks : List (Pos × Block) :=
  [ (lever, .switch (.wall .east)),
    (support, .solid),
    (torch, .torch (.wall .west)),
    (dust₁, .dust),
    (dust₂, .dust),
    (⟨3, 0, 0⟩, .solid),
    (⟨4, 0, 0⟩, .solid) ]

def inverter : World := World.ofList inverterBlocks

/-- The expected settled state for lever input `b`. -/
def inverterState (b : Bool) : State where
  lit p := if p = lever then b else if p = torch then !b else false
  level p := if b then 0 else if p = dust₁ then 15 else if p = dust₂ then 14 else 0

theorem inverter_settled (b : Bool) :
    Settled inverter (inverterState b) (fun _ => b) := by
  apply settled_of_settledOn (cells := inverterBlocks.map (·.1))
  · intro p hp
    exact World.ofList_air hp
  · cases b <;> decide

/-- The torch computes NOT and the dust decays by one per cell. -/
theorem inverter_outputs (b : Bool) :
    (inverterState b).lit torch = !b ∧
    (inverterState b).level dust₂ = (if b then 0 else 14) := by
  cases b <;> decide

/-- A lit torch on a lever-powered support is rejected. -/
theorem inverter_rejects_wrong_torch :
    settledOn inverter { inverterState true with lit := fun p => p = lever ∨ p = torch }
      (fun _ => true) (inverterBlocks.map (·.1)) = false := by
  decide

/-- Dust at the wrong level is rejected too. -/
theorem inverter_rejects_wrong_level :
    settledOn inverter { inverterState false with level := fun p => if p = dust₁ then 15 else 0 }
      (fun _ => false) (inverterBlocks.map (·.1)) = false := by
  decide

end RedstoneFormal.Physics
