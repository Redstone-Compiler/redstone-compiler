import RedstoneFormal.Physics
import RedstoneFormal.Examples

/-!
# Recorded divergences of the differential test P1

`lake exe diff-check` compares every record that
`cargo test --release --test lean_differential` writes with `settledOn`
(`docs/lean_differential_p1.md`). Each world below represents one class of
records on which the two disagreed; `tests/lean_differential.rs` pins the Rust
side of the same world in the test named in the docstring.

Coordinates are the fixture's (`x` east, `y` north, `z` up). Uniqueness and
non-existence are stated over the finite family that matters: Bool values of
the torches and dust levels below 16 (a settled dust level is at most 15 by
`dustTarget`); the other values of a `State` are never read for these worlds.
-/

namespace RedstoneFormal.Physics.DiffFixtures

/-- The state with exactly `lit` lit and the listed dust levels (others 0). -/
def stateOf (lit : List Pos) (levels : List (Pos × Nat)) : State where
  lit p := lit.contains p
  level p := ((levels.find? (·.1 == p)).map (·.2)).getD 0

def litIf (b : Bool) (p : Pos) : List Pos := if b then [p] else []

/-! ## Two-torch loop (time-dependent)

`2x2x2-001998`, Rust test `divergence_two_torch_loop_oscillates_from_all_lit_start`.
Each torch's output reaches the other's support. The loop has exactly one
settled state, but the simulator's all-lit start toggles both torches together
and never settles: uniqueness of the settled state does not give convergence
when the stage order is cyclic.
-/

def loopT₁ : Pos := ⟨0, 1, 0⟩
def loopT₂ : Pos := ⟨0, 0, 1⟩
def loopD₁ : Pos := ⟨1, 0, 1⟩
def loopD₂ : Pos := ⟨1, 1, 1⟩

def twoTorchLoopBlocks : List (Pos × Block) :=
  [ (⟨1, 0, 0⟩, .solid), (loopT₁, .torch (.wall .east)), (⟨1, 1, 0⟩, .solid),
    (loopT₂, .torch (.wall .north)), (loopD₁, .dust), (⟨0, 1, 1⟩, .solid),
    (loopD₂, .dust) ]

def twoTorchLoop : World := World.ofList twoTorchLoopBlocks

theorem twoTorchLoop_settled :
    Settled twoTorchLoop (stateOf [loopT₂] [(loopD₁, 15), (loopD₂, 14)]) (fun _ => false) := by
  apply settled_of_settledOn (cells := twoTorchLoopBlocks.map (·.1))
  · intro p hp
    exact World.ofList_air hp
  · decide

/-- The only settled state of the family; in particular both-lit and both-dark are not. -/
theorem twoTorchLoop_unique :
    ∀ a b : Bool, ∀ l₁ l₂ : Fin 16,
      settledOn twoTorchLoop
          (stateOf (litIf a loopT₁ ++ litIf b loopT₂) [(loopD₁, l₁.val), (loopD₂, l₂.val)])
          (fun _ => false) (twoTorchLoopBlocks.map (·.1)) =
        (!a && b && l₁.val == 15 && l₂.val == 14) := by
  decide +kernel

/-! ## Torch–dust clock under a lever (time-dependent)

`2x2x2-004256` with the lever on, Rust test `divergence_clock_burns_out_under_lever`.
The lever turns the floor torch off; the wall torch then drives dust on its own
support through the block above it. There is no settled state; Rust stops the
clock by burning the torch out.
-/

def clockLever : Pos := ⟨1, 1, 0⟩
def clockWall : Pos := ⟨0, 1, 0⟩
def clockFloor : Pos := ⟨1, 0, 1⟩
def clockDust : Pos := ⟨0, 0, 1⟩

def leverClockBlocks : List (Pos × Block) :=
  [ (⟨0, 0, 0⟩, .solid), (⟨1, 0, 0⟩, .solid), (clockWall, .torch (.wall .south)),
    (clockLever, .switch (.wall .south)), (clockDust, .dust),
    (clockFloor, .torch .floor), (⟨0, 1, 1⟩, .solid) ]

def leverClock : World := World.ofList leverClockBlocks

theorem leverClock_unsettled_on :
    ∀ a b : Bool, ∀ l : Fin 16,
      settledOn leverClock
          (stateOf ([clockLever] ++ litIf a clockWall ++ litIf b clockFloor) [(clockDust, l.val)])
          (fun _ => true) (leverClockBlocks.map (·.1)) = false := by
  decide +kernel

/-! ## Permanent burnout (time-dependent)

`2x2x2-004258`, transition lever on → off, Rust test
`divergence_burnout_is_permanent_after_release`. The clock above plus a torch
on the block over the wall torch. With the lever off there is one settled
state, with that torch lit. Rust burned it out while the lever was on and never
relights it.
-/

def burnoutTop : Pos := ⟨1, 1, 1⟩

def burnoutBlocks : List (Pos × Block) :=
  leverClockBlocks ++ [(burnoutTop, .torch (.wall .west))]

def burnoutWorld : World := World.ofList burnoutBlocks

theorem burnoutWorld_settled_off :
    Settled burnoutWorld (stateOf [clockFloor, burnoutTop] [(clockDust, 15)]) (fun _ => false) := by
  apply settled_of_settledOn (cells := burnoutBlocks.map (·.1))
  · intro p hp
    exact World.ofList_air hp
  · decide

/-- What the simulator reports after the transition: the burned-out torch dark. -/
theorem burnoutWorld_rejects_rust :
    settledOn burnoutWorld (stateOf [clockFloor] [(clockDust, 15)]) (fun _ => false)
      (burnoutBlocks.map (·.1)) = false := by
  decide

/-! ## Missed torch update at a fresh start (Rust bug, fixed)

`3x1x3-047589-sym010` with both levers on, path `fresh`. The upper lever keeps
the dust lit through the block it is attached to, the dust powers the block it
lies on, and the torch on that block must be dark. This is the only settled
state. P1 found Rust leaving the torch lit in this orientation and darkening it
in the mirrored box (`missedTorch_rejects_rust` is that record). The simulator
now re-evaluates a torch that disagrees with its support before it reports a
settled run; Rust test `fresh_start_reevaluates_torch_whose_support_changed_source`
checks that it agrees with `missedTorch_settled`.
-/

def missedLow : Pos := ⟨0, 0, 0⟩
def missedHigh : Pos := ⟨0, 0, 2⟩
def missedT₀ : Pos := ⟨2, 0, 0⟩
def missedT₁ : Pos := ⟨1, 0, 1⟩
def missedDust : Pos := ⟨2, 0, 2⟩

def missedTorchBlocks : List (Pos × Block) :=
  [ (missedLow, .switch (.wall .east)), (⟨1, 0, 0⟩, .solid), (missedT₀, .torch (.wall .west)),
    (missedT₁, .torch (.wall .east)), (⟨2, 0, 1⟩, .solid), (missedHigh, .switch (.wall .east)),
    (⟨1, 0, 2⟩, .solid), (missedDust, .dust) ]

def missedTorch : World := World.ofList missedTorchBlocks

theorem missedTorch_settled :
    Settled missedTorch (stateOf [missedLow, missedHigh] [(missedDust, 15)]) (fun _ => true) := by
  apply settled_of_settledOn (cells := missedTorchBlocks.map (·.1))
  · intro p hp
    exact World.ofList_air hp
  · decide

theorem missedTorch_unique :
    ∀ a b : Bool, ∀ l : Fin 16,
      settledOn missedTorch
          (stateOf ([missedLow, missedHigh] ++ litIf a missedT₀ ++ litIf b missedT₁)
            [(missedDust, l.val)])
          (fun _ => true) (missedTorchBlocks.map (·.1)) =
        (!a && !b && l.val == 15) := by
  decide +kernel

/-- The simulator's record: the torch on the dust-powered block left lit. -/
theorem missedTorch_rejects_rust :
    settledOn missedTorch (stateOf [missedLow, missedHigh, missedT₁] [(missedDust, 15)])
      (fun _ => true) (missedTorchBlocks.map (·.1)) = false := by
  decide

end RedstoneFormal.Physics.DiffFixtures
