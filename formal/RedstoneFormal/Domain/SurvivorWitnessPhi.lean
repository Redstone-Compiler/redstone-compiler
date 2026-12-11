import RedstoneFormal.Domain.SurvivorWitness
import RedstoneFormal.TreeLibraryPhi

/-!
# Survivor witnesses as default-mode Φ solutions (track W2, `docs/survivor_witness.md`)

`SurvivorWitness.Wit.certified_of_check` certifies S0 physics, `GateAcyclic` and the
merged Φ of a witness. The default mode (no merged dust) had no Lean check there; the
default-MUX witness `muxD18` was argued only. `TreeLibraryPhi.phiWitOkσ` is a finite check
that a stored layout, with a lever bit map `σ`, is an admissible Φ solution of the
free-pin truth-table instance (`phiWitOkσ_sound`), in either mode.

* `muxD18_phiWit_fails` (proved): the PR #130 witness `muxD18` is **not** a free-pin
  Φ solution of the 3x6x4 MUX in the default mode: two of its levers are off the
  horizontal box boundary (rule "입력 핀", `interior_lever_not_phi`). Every other
  conjunct of `phiWitOkσ` passes (measured by evaluation, not a theorem).
* `muxD18b` (proved): a new 18-block witness the embedder found with the Φ box rules on
  (`SW_PHI=1`, boundary levers). `muxD18b_certified` is the S0/merged-Φ check of
  `SurvivorWitness`; `muxD18b_phiAdm` is the default-mode Φ solution with 18 blocks
  (`PhiAdm Mode.formula cfgDefault`, every flag setting); `muxD18b_same` says the two
  descriptions are the same world on the box.

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Domain.SurvivorWitnessPhi

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain
open RedstoneFormal.Search RedstoneFormal.Search.Lib RedstoneFormal.Search.LibPhi
open RedstoneFormal.Domain.SurvivorWitness

/-- The benchmark box of the MUX and the half adder. -/
def box364 : Box := ⟨3, 6, 4⟩

/-- `muxD18` as `TreeLibrary` cells (`SearchSpec.kindOf` codes). -/
def muxD18Cells : List (Pos × Nat) :=
  [(⟨1, 0, 0⟩, 7), (⟨1, 1, 0⟩, 1), (⟨2, 1, 0⟩, 14), (⟨0, 0, 1⟩, 4), (⟨1, 0, 1⟩, 1), (⟨1, 1, 1⟩, 11),
    (⟨2, 1, 1⟩, 7), (⟨1, 2, 1⟩, 13), (⟨2, 2, 1⟩, 1), (⟨1, 3, 1⟩, 13), (⟨2, 3, 1⟩, 1), (⟨0, 0, 2⟩, 1),
    (⟨1, 0, 2⟩, 8), (⟨2, 0, 2⟩, 7), (⟨2, 1, 2⟩, 1), (⟨2, 2, 2⟩, 11), (⟨2, 3, 2⟩, 3), (⟨0, 0, 3⟩, 2)]

theorem muxD18_same : box364.cells.all (fun p => muxD18.w p == witWorld box364 muxD18Cells p) = true := by
  decide +kernel

/-- **`muxD18` is no free-pin default-Φ solution** in 3x6x4, for any lever bit map: the
levers at `(1, 2, 1)` and `(1, 3, 1)` are interior. -/
theorem muxD18_phiWit_fails : phiWitOk Mode.formula cfgDefault box364 3 [202] 18 muxD18Cells = false := by
  decide +kernel

/-- The default-mode MUX witness with boundary levers (embedder, `SW_PHI=1`, survivor 0 of
`mux-default-18`). Levers: `a` at `(0, 3, 0)`, `s` at `(0, 3, 1)`, `b` at `(2, 4, 1)`;
output dust `(0, 0, 3)`. -/
def muxD18b : Wit where
  rows :=
    [ (⟨0, 1, 0⟩, .torch (.wall .north), 85, 1),
      (⟨0, 2, 0⟩, .solid, 170, 0),
      (⟨0, 3, 0⟩, .switch (.wall .south), 170, 0),
      (⟨0, 0, 1⟩, .torch (.wall .north), 10, 2),
      (⟨0, 1, 1⟩, .solid, 245, 1),
      (⟨0, 2, 1⟩, .repeater .north, 240, 1),
      (⟨1, 2, 1⟩, .torch (.wall .north), 15, 1),
      (⟨0, 3, 1⟩, .switch (.wall .east), 240, 0),
      (⟨1, 3, 1⟩, .solid, 240, 0),
      (⟨1, 4, 1⟩, .solid, 204, 0),
      (⟨2, 4, 1⟩, .switch (.wall .west), 204, 0),
      (⟨0, 0, 2⟩, .solid, 202, 4),
      (⟨0, 1, 2⟩, .repeater .north, 192, 4),
      (⟨0, 2, 2⟩, .torch (.wall .east), 192, 3),
      (⟨1, 2, 2⟩, .solid, 63, 2),
      (⟨1, 3, 2⟩, .repeater .north, 51, 2),
      (⟨1, 4, 2⟩, .torch .floor, 51, 1),
      (⟨0, 0, 3⟩, .dust, 202, 4) ]
  cases := 8

theorem muxD18b_certified :
    muxD18b.Certified [(⟨0, 0, 3⟩, 202), (⟨0, 3, 0⟩, 170), (⟨0, 3, 1⟩, 240), (⟨2, 4, 1⟩, 204)] 18 :=
  muxD18b.certified_of_check (by decide)

def muxD18bCells : List (Pos × Nat) :=
  [(⟨0, 1, 0⟩, 7), (⟨0, 2, 0⟩, 1), (⟨0, 3, 0⟩, 15), (⟨0, 0, 1⟩, 7), (⟨0, 1, 1⟩, 1), (⟨0, 2, 1⟩, 11),
    (⟨1, 2, 1⟩, 7), (⟨0, 3, 1⟩, 13), (⟨1, 3, 1⟩, 1), (⟨1, 4, 1⟩, 1), (⟨2, 4, 1⟩, 14), (⟨0, 0, 2⟩, 1),
    (⟨0, 1, 2⟩, 11), (⟨0, 2, 2⟩, 4), (⟨1, 2, 2⟩, 1), (⟨1, 3, 2⟩, 11), (⟨1, 4, 2⟩, 3), (⟨0, 0, 3⟩, 2)]

theorem muxD18b_same : box364.cells.all (fun p => muxD18b.w p == witWorld box364 muxD18bCells p) = true := by
  decide +kernel

/-- The default-Φ check with the lever bit map `a ↦ 0, s ↦ 2, b ↦ 1` (levers in box order). -/
theorem muxD18b_phiWit : phiWitOkσ Mode.formula cfgDefault box364 3 [202] 18 muxD18bCells [0, 2, 1] = true := by
  decide +kernel

/-- **The 18-block default MUX is a default-mode Φ solution** of the free-pin 3x6x4
instance (`PhiAdm`: Φ, the `Observe` kind clause, no given cells, `Reach15`,
`PhiAcyclic`), for every flag setting. -/
theorem muxD18b_phiAdm (fl : PhiMirror.Flags) :
    PhiAdm Mode.formula cfgDefault fl box364 3 [202] (witKappa box364 muxD18bCells [0, 2, 1]) ∧
      phiBlocks box364 (witKappa box364 muxD18bCells [0, 2, 1]) = 18 :=
  phiWitOkσ_sound fl muxD18b_phiWit

end RedstoneFormal.Domain.SurvivorWitnessPhi
