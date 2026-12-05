/-!
# Settled-state physical semantics (v0)

A small, executable model of Java Edition redstone for the blocks the Exact
placer emits: solid blocks, dust, torches, repeaters and levers. It describes
*settled* states only — states in which no component would change — and
ignores tick timing, repeater delay and locking, torch burnout, the "dot"
dust shape and quasi-connectivity. The design document lists these gaps.

The rules follow the vanilla source behaviour as summarised in
`docs/lean_exact_placer_verification.md`:

* a block is powered by a lit torch below it, a lit repeater facing it, a lit
  lever attached to it (strong power), or lit dust on top of it or pointing
  into it (weak power);
* dust is at level 15 next to a lit torch, lever, repeater output, or a
  strongly powered block, and otherwise one less than its best connected
  dust neighbour; weak power does not reach other dust;
* a torch is lit exactly when its support is not powered;
* a repeater is lit exactly when its back side delivers power.

Coordinates follow `src/world/position.rs`: `z` is vertical, north is `+y`.
Everything is `Bool`-valued so that a world and a state can be checked by
evaluation; this is the reference for the planned differential test against
`src/world/simulator.rs`. It is unverified against Minecraft and against the
Rust simulator.
-/

namespace RedstoneFormal.Physics

inductive Dir4 where
  | east
  | west
  | south
  | north
  deriving DecidableEq, Repr

inductive Dir6 where
  | east
  | west
  | south
  | north
  | up
  | down
  deriving DecidableEq, Repr

namespace Dir4

def opposite : Dir4 → Dir4
  | east => west
  | west => east
  | south => north
  | north => south

def perp : Dir4 → List Dir4
  | east | west => [south, north]
  | south | north => [east, west]

def all : List Dir4 := [east, west, south, north]

def toDir6 : Dir4 → Dir6
  | east => .east
  | west => .west
  | south => .south
  | north => .north

end Dir4

namespace Dir6

def opposite : Dir6 → Dir6
  | east => west
  | west => east
  | south => north
  | north => south
  | up => down
  | down => up

def all : List Dir6 := [east, west, south, north, up, down]

end Dir6

structure Pos where
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr

def Pos.step (p : Pos) : Dir6 → Pos
  | .east => { p with x := p.x + 1 }
  | .west => { p with x := p.x - 1 }
  | .north => { p with y := p.y + 1 }
  | .south => { p with y := p.y - 1 }
  | .up => { p with z := p.z + 1 }
  | .down => { p with z := p.z - 1 }

def Pos.step4 (p : Pos) (d : Dir4) : Pos := p.step d.toDir6

/-- Where a torch or lever hangs: on the block below, or on the block toward `d`. -/
inductive Attach where
  | floor
  | wall (d : Dir4)
  deriving DecidableEq, Repr

/-- The direction of the supporting block, `δ(a)` in the constraint formula. -/
def Attach.dir : Attach → Dir6
  | .floor => .down
  | .wall d => d.toDir6

def Attach.all : List Attach := .floor :: Dir4.all.map .wall

/-- `Repeater(d)` reads from side `d` and drives `d.opposite`, as in the rsdsl model. -/
inductive Block where
  | air
  | solid
  | dust
  | torch (a : Attach)
  | repeater (d : Dir4)
  | switch (a : Attach)
  deriving DecidableEq, Repr

namespace Block

def isSolid : Block → Bool
  | solid => true
  | _ => false

def isDust : Block → Bool
  | dust => true
  | _ => false

def isTorch : Block → Bool
  | torch _ => true
  | _ => false

/-- Components dust turns toward from the side. -/
def sticks : Block → Bool
  | dust | torch _ | switch _ => true
  | _ => false

/-- A repeater whose axis is `d`'s axis (dust connects to either end). -/
def repeaterOnAxis (d : Dir4) : Block → Bool
  | repeater e => e == d || e == d.opposite
  | _ => false

end Block

abbrev World := Pos → Block

/-- Lit torches, repeaters and levers, and dust levels `0..15`. -/
structure State where
  lit : Pos → Bool
  level : Pos → Nat

section Rules

variable (w : World) (st : State)

/-- `Conn(c,d)`: dust at `c` connects toward `d`, flat or by a stair. -/
def conn (c : Pos) (d : Dir4) : Bool :=
  let n := c.step4 d
  (w c).isDust &&
    ((w n).sticks || (w n).repeaterOnAxis d ||
      (!(w (c.step .up)).isSolid && (w (n.step .up)).isDust) ||
      (!(w n).isSolid && (w (n.step .down)).isDust))

/-- `Points(c,d)`: a line or a cross; an unconnected dust is a cross. -/
def points (c : Pos) (d : Dir4) : Bool :=
  (w c).isDust && (conn w c d || d.perp.all (fun p => !conn w c p))

/-- Dust whose level `c` reads: flat neighbours, up a stair, down a stair. -/
def dustNeighbors (c : Pos) : List Pos :=
  (Dir4.all.flatMap fun d =>
    let n := c.step4 d
    n :: (if (w n).isSolid then (if (w (c.step .up)).isSolid then [] else [n.step .up])
          else [n.step .down])).filter (fun p => (w p).isDust)

/-- Strong power of a block: lit torch below, lit repeater facing it, lit lever on it. -/
def strongPowered (b : Pos) : Bool :=
  (w b).isSolid &&
    (((w (b.step .down)).isTorch && st.lit (b.step .down)) ||
      Dir4.all.any (fun d => w (b.step4 d) == .repeater d && st.lit (b.step4 d)) ||
      Attach.all.any (fun a =>
        w (b.step a.dir.opposite) == .switch a && st.lit (b.step a.dir.opposite)))

/-- Weak power of a block: lit dust on top of it or pointing into it. -/
def dustPowered (b : Pos) : Bool :=
  (w b).isSolid &&
    (((w (b.step .up)).isDust && decide (st.level (b.step .up) > 0)) ||
      Dir4.all.any (fun d => points w (b.step4 d) d.opposite && decide (st.level (b.step4 d) > 0)))

/-- A powered block turns its torches off and drives repeaters reading it. -/
def blockPowered (b : Pos) : Bool :=
  strongPowered w st b || dustPowered w st b

/-- The neighbour at `c.step e` drives dust at `c` at full strength. -/
def drivesDust (c : Pos) (e : Dir6) : Bool :=
  let n := c.step e
  match w n with
  | .torch a => st.lit n && e.opposite != a.dir
  | .switch _ => st.lit n
  | .repeater d => st.lit n && e == d.toDir6
  | .solid => strongPowered w st n
  | _ => false

/-- The level dust at `c` settles to. -/
def dustTarget (c : Pos) : Nat :=
  if Dir6.all.any (drivesDust w st c) then 15
  else (dustNeighbors w c).foldl (fun m n => max m (st.level n - 1)) 0

/-- What the back side of `Repeater(d)` at `r` delivers. -/
def repeaterInput (r : Pos) (d : Dir4) : Bool :=
  let n := r.step4 d
  match w n with
  | .dust => decide (st.level n > 0)
  | .torch _ => st.lit n
  | .switch _ => st.lit n
  | .repeater e => st.lit n && e == d
  | .solid => blockPowered w st n
  | .air => false

/-- No component at `p` would change, with lever inputs `input`. -/
def cellSettled (input : Pos → Bool) (p : Pos) : Bool :=
  match w p with
  | .switch _ => st.lit p == input p
  | .torch a => st.lit p == !(blockPowered w st (p.step a.dir))
  | .repeater d => st.lit p == repeaterInput w st p d
  | .dust => st.level p == dustTarget w st p
  | _ => true

/-- A settled state of world `w` under lever inputs `input`. -/
def Settled (input : Pos → Bool) : Prop :=
  ∀ p, cellSettled w st input p = true

/-- `Settled` checked on a finite list of cells, for evaluation. -/
def settledOn (input : Pos → Bool) (cells : List Pos) : Bool :=
  cells.all (cellSettled w st input)

end Rules

/-- Outside its occupied cells a world is air, where every state is settled. -/
theorem settled_of_settledOn {w : World} {st : State} {input : Pos → Bool}
    {cells : List Pos} (hair : ∀ p, p ∉ cells → w p = .air)
    (h : settledOn w st input cells = true) : Settled w st input := by
  intro p
  by_cases hp : p ∈ cells
  · exact List.all_eq_true.1 h p hp
  · simp [cellSettled, hair p hp]

/-! ## Physical counterparts of C12 and C32 -/

/-- In a settled state a torch whose support is powered is unlit (physical C12). -/
theorem torch_unlit_of_support_powered {w : World} {st : State} {input : Pos → Bool}
    (hs : Settled w st input) {t : Pos} {a : Attach} (ht : w t = .torch a)
    (hb : blockPowered w st (t.step a.dir) = true) : st.lit t = false := by
  have h := hs t
  simp only [cellSettled, ht, hb, Bool.not_true] at h
  simpa using h

/--
A lit lever attached to a torch's support turns the torch off (physical C32):
`W(u,a,k) ∧ T(t,b) ∧ support(u) = support(t) ⇒ ¬(on(k) ∧ lit t)`.
-/
theorem torch_unlit_of_lever_on_support {w : World} {st : State} {input : Pos → Bool}
    (hs : Settled w st input) {t u : Pos} {a b : Attach}
    (ht : w t = .torch b) (hu : w u = .switch a) (hsame : u.step a.dir = t.step b.dir)
    (hsolid : w (t.step b.dir) = .solid) (hlit : st.lit u = true) : st.lit t = false := by
  apply torch_unlit_of_support_powered hs ht
  have hback : (u.step a.dir).step a.dir.opposite = u := by
    cases u; cases a with
    | floor => simp [Pos.step, Attach.dir, Dir6.opposite]
    | wall d => cases d <;> simp [Pos.step, Attach.dir, Dir4.toDir6, Dir6.opposite]
  have hmem : a ∈ Attach.all := by
    cases a with
    | floor => simp [Attach.all]
    | wall d => cases d <;> simp [Attach.all, Dir4.all]
  have hstrong : strongPowered w st (t.step b.dir) = true := by
    simp only [strongPowered, hsolid, Block.isSolid, Bool.true_and, Bool.or_eq_true]
    refine Or.inr (List.any_eq_true.2 ⟨a, hmem, ?_⟩)
    rw [← hsame, hback, hu, hlit]
    simp
  simp [blockPowered, hstrong]

end RedstoneFormal.Physics
