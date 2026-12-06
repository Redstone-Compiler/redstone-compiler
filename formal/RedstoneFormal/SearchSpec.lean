import RedstoneFormal.Domain.SupportBound

/-!
# Track S0: what a proof tree refutes

The specification half of the search proof trees of `docs/search_proof_trees.md`.
A search instance is a box, `n` levers and a list of output functions. A layout
**realizes** the instance (`Realizes`) when it is a staged S0 world inside the box
with exactly the hypotheses of `block_bound_support_staged`, plus one support rule
of the rsdsl model that S0 does not need elsewhere: a repeater stands on a solid
block (`RepeaterOnSolid`).

The search works on **partial assignments** (`Dom`): every cell carries the set of
the 17 block kinds (`kindIdx`) still allowed there, as a bit mask. A world
**extends** a partial assignment (`Ext`) when every cell's kind is allowed. The
root assignment `baseDom` allows every kind inside the box and only air outside,
and every realizing world extends it (`ext_baseDom`).

`SearchCheck.lean` builds the checker on top of these definitions.
-/

namespace RedstoneFormal.Search

open RedstoneFormal.Physics RedstoneFormal.Domain

/-! ## Block kinds as bit positions -/

/--
The 17 block kinds of S0, numbered `0 .. 16`: air, solid, dust, torch (floor,
east, west, south, north), repeater (east, west, south, north), switch (floor,
east, west, south, north).
-/
def kindIdx : Block → Nat
  | .air => 0
  | .solid => 1
  | .dust => 2
  | .torch .floor => 3
  | .torch (.wall .east) => 4
  | .torch (.wall .west) => 5
  | .torch (.wall .south) => 6
  | .torch (.wall .north) => 7
  | .repeater .east => 8
  | .repeater .west => 9
  | .repeater .south => 10
  | .repeater .north => 11
  | .switch .floor => 12
  | .switch (.wall .east) => 13
  | .switch (.wall .west) => 14
  | .switch (.wall .south) => 15
  | .switch (.wall .north) => 16

/-- The kind with number `i` (air beyond 16). -/
def kindOf : Nat → Block
  | 1 => .solid
  | 2 => .dust
  | 3 => .torch .floor
  | 4 => .torch (.wall .east)
  | 5 => .torch (.wall .west)
  | 6 => .torch (.wall .south)
  | 7 => .torch (.wall .north)
  | 8 => .repeater .east
  | 9 => .repeater .west
  | 10 => .repeater .south
  | 11 => .repeater .north
  | 12 => .switch .floor
  | 13 => .switch (.wall .east)
  | 14 => .switch (.wall .west)
  | 15 => .switch (.wall .south)
  | 16 => .switch (.wall .north)
  | _ => .air

def numKinds : Nat := 17

/-- Every kind: bits `0 .. 16`. -/
def allKinds : Nat := 2 ^ numKinds - 1

/-- Air only. -/
def airMask : Nat := 1
/-- Solid only. -/
def solidMask : Nat := 2
/-- The five torches, bits `3 .. 7`. -/
def torchMask : Nat := 0xF8
/-- The five switches, bits `12 .. 16`. -/
def switchMask : Nat := 0x1F000
/-- Output kinds (`OutCell`): dust, torches, repeaters, bits `2 .. 11`. -/
def outMask : Nat := 0xFFC

theorem kindOf_kindIdx (b : Block) : kindOf (kindIdx b) = b := by
  cases b with
  | torch a => cases a with
    | floor => rfl
    | wall d => cases d <;> rfl
  | repeater d => cases d <;> rfl
  | switch a => cases a with
    | floor => rfl
    | wall d => cases d <;> rfl
  | _ => rfl

theorem kindIdx_lt (b : Block) : kindIdx b < numKinds := by
  cases b with
  | torch a => cases a with
    | floor => decide
    | wall d => cases d <;> decide
  | repeater d => cases d <;> decide
  | switch a => cases a with
    | floor => decide
    | wall d => cases d <;> decide
  | _ => decide

theorem allKinds_testBit (b : Block) : allKinds.testBit (kindIdx b) = true := by
  simp [allKinds, Nat.testBit_two_pow_sub_one, kindIdx_lt b]

theorem kindIdx_air : kindIdx .air = 0 := rfl

theorem torchMask_testBit (a : Attach) : torchMask.testBit (kindIdx (.torch a)) = true := by
  cases a with
  | floor => decide
  | wall d => cases d <;> decide

theorem switchMask_testBit (a : Attach) : switchMask.testBit (kindIdx (.switch a)) = true := by
  cases a with
  | floor => decide
  | wall d => cases d <;> decide

theorem outMask_testBit {w : World} {o : Pos} (h : OutCell w o) :
    outMask.testBit (kindIdx (w o)) = true := by
  rcases h with h | ⟨d, h⟩ | ⟨a, h⟩ <;> rw [h]
  · decide
  · cases d <;> decide
  · cases a with
    | floor => decide
    | wall d => cases d <;> decide

/-! ## Boxes -/

/-- The box `[0, sx) × [0, sy) × [0, sz)`. -/
structure Box where
  sx : Nat
  sy : Nat
  sz : Nat
  deriving Repr

def Box.contains (bx : Box) (p : Pos) : Bool :=
  decide (0 ≤ p.x) && decide (p.x < bx.sx) && decide (0 ≤ p.y) && decide (p.y < bx.sy) &&
    decide (0 ≤ p.z) && decide (p.z < bx.sz)

/-- The cells of the box, `x` outermost. -/
def Box.cells (bx : Box) : List Pos :=
  (List.range bx.sx).flatMap fun (x : Nat) => (List.range bx.sy).flatMap fun (y : Nat) =>
    (List.range bx.sz).map fun (z : Nat) => Pos.mk (x : Int) (y : Int) (z : Int)

theorem Box.mem_cells_of_contains {bx : Box} {p : Pos} (h : bx.contains p = true) :
    p ∈ bx.cells := by
  obtain ⟨x, y, z⟩ := p
  simp only [Box.contains, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hx0, hx⟩, hy0⟩, hy⟩, hz0⟩, hz⟩ := h
  simp only [Box.cells, List.mem_flatMap, List.mem_range, List.mem_map]
  refine ⟨x.toNat, by omega, y.toNat, by omega, z.toNat, by omega, ?_⟩
  simp only [Pos.mk.injEq]
  omega

theorem Box.cells_nodup (bx : Box) : bx.cells.Nodup := by
  unfold List.Nodup Box.cells
  rw [List.pairwise_flatMap]
  refine ⟨fun x _ => ?_, ?_⟩
  · rw [List.pairwise_flatMap]
    refine ⟨fun y _ => ?_, ?_⟩
    · rw [List.pairwise_map]
      exact List.nodup_range.imp fun h e => h (by simp only [Pos.mk.injEq] at e; omega)
    · refine List.nodup_range.imp fun h p hp q hq e => h ?_
      simp only [List.mem_map] at hp hq
      obtain ⟨_, _, rfl⟩ := hp
      obtain ⟨_, _, rfl⟩ := hq
      simp only [Pos.mk.injEq] at e; omega
  · refine List.nodup_range.imp fun h p hp q hq e => h ?_
    simp only [List.mem_flatMap, List.mem_map] at hp hq
    obtain ⟨_, _, _, _, rfl⟩ := hp
    obtain ⟨_, _, _, _, rfl⟩ := hq
    simp only [Pos.mk.injEq] at e; omega

/-! ## Support -/

/-- A repeater stands on a solid block (rsdsl: "가루·리피터·바닥 토치는 아래 칸이 블록이어야 함"). -/
def RepeaterOnSolid (w : World) : Prop := ∀ p d, w p = .repeater d → w (p.step .down) = .solid

/-- The direction of the solid block a kind needs: below dust and repeaters, the attachment of torches and switches. -/
def needs : Block → Option Dir6
  | .dust => some .down
  | .repeater _ => some .down
  | .torch a => some a.dir
  | .switch a => some a.dir
  | _ => none

/-- Every kind's support block is solid. -/
def Supported (w : World) : Prop := ∀ p d, needs (w p) = some d → w (p.step d) = .solid

theorem supported_of {w : World} (hatt : Attached w) (hdust : DustOnSolid w)
    (hrep : RepeaterOnSolid w) : Supported w := by
  intro p d h
  cases hp : w p <;> rw [hp] at h <;> simp only [needs, Option.some.injEq, reduceCtorEq] at h <;>
    subst h
  · exact hdust p hp
  · exact hatt.torch p _ hp
  · exact hrep p _ hp
  · exact hatt.switch p _ hp

/-! ## Instances and realizing layouts -/

/-- A search instance: a box, `n` levers and the output functions (on input cases `x : Nat`). -/
structure Instance where
  box : Box
  n : Nat
  outs : List (Nat → Bool)

/--
**A layout realizing the instance.** Exactly the hypotheses of
`block_bound_support_staged` (with the box as the finite cell list and the torch list
derived from it), plus `RepeaterOnSolid`: the world is air outside the box, staged,
torches and levers attached, dust and repeaters on solid blocks, one lever per input
bit, and every output shown on a dust, repeater or torch cell in every settled state.
-/
def Realizes (I : Instance) (w : World) : Prop :=
  (∀ p, I.box.contains p = false → w p = .air) ∧
  (∃ (i0 : Pos → Bool) (stage : Pos → Nat), Staged w i0 stage) ∧
  Attached w ∧ DustOnSolid w ∧ RepeaterOnSolid w ∧
  ∃ (ls : List Pos) (enc : Nat → Pos → Bool) (outs : List (Pos × (Nat → Bool))),
    LeverList w ls ∧ ls.Nodup ∧ ls.length = I.n ∧ LeverBits I.n ls enc ∧
    (∀ x, ∃ s, Settled w s (enc x)) ∧ outs.map Prod.snd = I.outs ∧
    ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2

/-- The claim a proof tree establishes: no realizing layout has at most `b` blocks. -/
def NoLayoutWithin (I : Instance) (b : Nat) : Prop :=
  ¬ ∃ w, Realizes I w ∧ blocks w I.box.cells ≤ b

theorem Realizes.finite {I : Instance} {w : World} (h : Realizes I w) :
    FiniteWorld w I.box.cells := by
  intro p hp
  apply h.1
  cases hc : I.box.contains p
  · rfl
  · exact absurd (Box.mem_cells_of_contains hc) hp

theorem Realizes.supported {I : Instance} {w : World} (h : Realizes I w) : Supported w :=
  supported_of h.2.2.1 h.2.2.2.1 h.2.2.2.2.1

/-- A non-air cell of a realizing layout is a cell of the box. -/
theorem Realizes.mem_cells {I : Instance} {w : World} (h : Realizes I w) {p : Pos}
    (hp : w p ≠ .air) : p ∈ I.box.cells :=
  Classical.byContradiction fun hc => hp (h.finite p hc)

/-! ## Partial assignments -/

/-- A partial assignment: the mask of kinds still allowed at each cell. -/
abbrev Dom := Pos → Nat

/-- `w` extends `d`: every cell's kind is allowed. -/
def Ext (d : Dom) (w : World) : Prop := ∀ p, (d p).testBit (kindIdx (w p)) = true

/-- The root assignment: anything inside the box, air outside. -/
def baseDom (I : Instance) : Dom := fun p => if I.box.contains p then allKinds else airMask

theorem ext_baseDom {I : Instance} {w : World} (h : Realizes I w) : Ext (baseDom I) w := by
  intro p
  unfold baseDom
  cases hc : I.box.contains p
  · simp only [Bool.false_eq_true, ite_false]
    rw [h.1 p hc]; decide
  · simp only [ite_true]; exact allKinds_testBit _

/-- Narrow cell `q` to the kinds of `m`. -/
def Dom.restrict (d : Dom) (q : Pos) (m : Nat) : Dom := fun r => if r = q then d q &&& m else d r

theorem Ext.restrict {d : Dom} {w : World} (h : Ext d w) {q : Pos} {m : Nat}
    (hm : m.testBit (kindIdx (w q)) = true) : Ext (d.restrict q m) w := by
  intro r
  unfold Dom.restrict
  by_cases hr : r = q
  · subst hr; simp [Nat.testBit_and, h r, hm]
  · simp [hr, h r]

theorem ne_zero_of_testBit {x i : Nat} (h : x.testBit i = true) : x ≠ 0 := by
  rintro rfl; simp at h

theorem and_ne_zero_of_testBit {x m i : Nat} (hx : x.testBit i = true) (hm : m.testBit i = true) :
    x &&& m ≠ 0 :=
  ne_zero_of_testBit (i := i) (by simp [Nat.testBit_and, hx, hm])

end RedstoneFormal.Search
