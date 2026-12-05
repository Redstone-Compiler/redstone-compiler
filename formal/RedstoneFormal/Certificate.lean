import RedstoneFormal.Physics

/-!
# Certificate checker (roadmap M3, connection A)

A certificate states, for one finished world, a list of rows. A row gives the
lever values, the expected value at each output cell, and the settled state
the placer (in practice: the Rust verifier) claims for that row. `check`
re-judges every row with `settledOn` over the whole box and compares the
output read-out with the expectation. `check_sound` says what a `true`
answer means in terms of `Settled`.

The world, the lever function and the states are dense arrays over the box
`[0,sx) × [0,sy) × [0,sz)` and air / unlit / level 0 outside it, so the
checker runs in time linear in the box and the theorem needs no lemma about
hash maps. Turning the JSON file into a `Certificate` (and the NBT into that
JSON, on the Rust side) is trusted; see `docs/lean_certificate_checker.md`.

What the theorem does *not* say: that the claimed state is the only settled
state of the row (S-b) or that the world reaches it from any start (S-c).
-/

namespace RedstoneFormal.Certificate

open RedstoneFormal.Physics

/-- The box `[0,sx) × [0,sy) × [0,sz)`. -/
structure Box where
  sx : Nat
  sy : Nat
  sz : Nat
  deriving Repr

namespace Box

def contains (b : Box) (p : Pos) : Bool :=
  decide (0 ≤ p.x) && decide (p.x < b.sx) && decide (0 ≤ p.y) && decide (p.y < b.sy) &&
    decide (0 ≤ p.z) && decide (p.z < b.sz)

/-- Row-major index, `x` fastest; `NBT`'s order. -/
def index (b : Box) (p : Pos) : Nat :=
  (p.z.toNat * b.sy + p.y.toNat) * b.sx + p.x.toNat

def cells (b : Box) : List Pos :=
  (List.range b.sz).flatMap fun (z : Nat) => (List.range b.sy).flatMap fun (y : Nat) =>
    (List.range b.sx).map fun (x : Nat) => (⟨x, y, z⟩ : Pos)

theorem mem_cells {b : Box} {p : Pos} (h : b.contains p = true) : p ∈ b.cells := by
  obtain ⟨x, y, z⟩ := p
  simp only [contains, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hx0, hx1⟩, hy0⟩, hy1⟩, hz0⟩, hz1⟩ := h
  simp only [cells, List.mem_flatMap, List.mem_map, List.mem_range]
  refine ⟨z.toNat, by omega, y.toNat, by omega, x.toNat, by omega, ?_⟩
  simp only [Pos.mk.injEq]
  omega

/-- A dense array read as a function on positions, `d` outside the box. -/
def read {α : Type} (b : Box) (a : Array α) (d : α) (p : Pos) : α :=
  if b.contains p then a.getD (b.index p) d else d

theorem read_outside {α : Type} {b : Box} {a : Array α} {d : α} {p : Pos}
    (h : p ∉ b.cells) : b.read a d p = d := by
  have : b.contains p = false := by
    cases hc : b.contains p
    · rfl
    · exact absurd (mem_cells hc) h
  simp [read, this]

end Box

structure Port where
  name : String
  pos : Pos
  deriving Repr

structure Row where
  label : String
  /-- Lever values by input name; a missing name is off. -/
  inputs : List (String × Bool)
  /-- Expected value by output name. -/
  expect : List (String × Bool)
  /-- Claimed lit torches, repeaters and levers (dense over the box). -/
  lit : Array Bool
  /-- Claimed dust levels (dense over the box). -/
  level : Array Nat

structure Certificate where
  box : Box
  blocks : Array Block
  inputs : List Port
  outputs : List Port
  rows : List Row

namespace Certificate

variable (c : Certificate)

def world : World := c.box.read c.blocks .air

def state (r : Row) : State := ⟨c.box.read r.lit false, c.box.read r.level 0⟩

/-- A lever is on when some input port at its cell is on in the row. -/
def input (r : Row) (p : Pos) : Bool :=
  c.inputs.any fun q => q.pos == p && (r.inputs.lookup q.name).getD false

end Certificate

/--
What an output cell shows: a lit torch, repeater or lever; dust above level 0;
a powered solid block. This is the Rust verifier's `is_powered` read-out for
the blocks of the fragment.
-/
def readOut (w : World) (st : State) (p : Pos) : Bool :=
  match w p with
  | .torch _ | .repeater _ | .switch _ => st.lit p
  | .dust => decide (st.level p > 0)
  | .solid => blockPowered w st p
  | .air => false

namespace Certificate

variable (c : Certificate)

def outputsMatch (r : Row) : Bool :=
  c.outputs.all fun o => r.expect.lookup o.name == some (readOut c.world (c.state r) o.pos)

def checkRow (r : Row) : Bool :=
  settledOn c.world (c.state r) (c.input r) c.box.cells && c.outputsMatch r

/-- Every input port is a lever, so the row's input values reach the world. -/
def inputsAreLevers : Bool :=
  c.inputs.all fun q => match c.world q.pos with
    | .switch _ => true
    | _ => false

def check : Bool := c.inputsAreLevers && c.rows.all c.checkRow

/-- Soundness of one row: a settled state, with the expected outputs. -/
theorem checkRow_sound {r : Row} (h : c.checkRow r = true) :
    Settled c.world (c.state r) (c.input r) ∧
      ∀ o ∈ c.outputs, r.expect.lookup o.name = some (readOut c.world (c.state r) o.pos) := by
  simp only [checkRow, Bool.and_eq_true] at h
  obtain ⟨hs, ho⟩ := h
  refine ⟨settled_of_settledOn (fun p hp => Box.read_outside hp) hs, ?_⟩
  intro o ho'
  have := List.all_eq_true.1 ho o ho'
  simpa using this

/--
**Soundness.** If the checker accepts a certificate, then in every row the
claimed state is a settled state of the certificate's world under the row's
lever values (`Settled`, over all of `ℤ³`), and every output cell reads the
expected value.
-/
theorem check_sound (h : c.check = true) :
    ∀ r ∈ c.rows, Settled c.world (c.state r) (c.input r) ∧
      ∀ o ∈ c.outputs, r.expect.lookup o.name = some (readOut c.world (c.state r) o.pos) := by
  simp only [check, Bool.and_eq_true] at h
  exact fun r hr => c.checkRow_sound (List.all_eq_true.1 h.2 r hr)

/-- The input ports of an accepted certificate are levers. -/
theorem check_inputs_levers (h : c.check = true) :
    ∀ q ∈ c.inputs, ∃ a, c.world q.pos = .switch a := by
  simp only [check, Bool.and_eq_true] at h
  intro q hq
  have := List.all_eq_true.1 h.1 q hq
  revert this
  cases c.world q.pos <;> simp

/-! ## A sanity example: the inverter of `Examples.lean` as a certificate -/

/-- Lever (wall, facing +x) at `(0,0,0)`, solid at `(1,0,0)`, torch on its side at `(2,0,0)`. -/
def inverterBox : Box := ⟨3, 1, 1⟩

def inverterBlocks : Array Block := #[.switch (.wall .east), .solid, .torch (.wall .west)]

def inverter : Certificate where
  box := inverterBox
  blocks := inverterBlocks
  inputs := [⟨"a", ⟨0, 0, 0⟩⟩]
  outputs := [⟨"y", ⟨2, 0, 0⟩⟩]
  rows := [
    ⟨"a=0", [("a", false)], [("y", true)], #[false, false, true], #[0, 0, 0]⟩,
    ⟨"a=1", [("a", true)], [("y", false)], #[true, false, false], #[0, 0, 0]⟩]

theorem inverter_check : inverter.check = true := by decide +kernel

/-- A wrong claim (torch lit while the lever is on) is rejected. -/
theorem inverter_wrong_rejected :
    ({ inverter with rows := [⟨"bad", [("a", true)], [("y", true)],
        #[true, false, true], #[0, 0, 0]⟩] } : Certificate).check = false := by
  decide +kernel

end Certificate

end RedstoneFormal.Certificate
