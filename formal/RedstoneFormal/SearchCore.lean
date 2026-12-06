import RedstoneFormal.SearchCheck

/-!
# Track S1: the search core and the soundness of its propagation

The Lean twin of the Rust crate `crates/exact-core` (`docs/exact_core_aeneas.md`).
Every function here has the same structure as its Rust counterpart, on `Nat` and
`List Nat` instead of `u32`/`usize` and `Vec<u32>`; `formal-aeneas/AeneasBridge/`
proves that the Lean code Aeneas generates from the Rust crate computes exactly
these functions (`formal-aeneas` needs Mathlib, so the checker cannot run the
generated code itself; it runs this twin).

**Partial assignments as lists.** A box `sx × sy × sz` has cells `0 .. sx·sy·sz-1`,
cell `(x, y, z)` at index `(x·sy + y)·sz + z` (`cellIdx`, the order of
`Box.cells`); `posOf` inverts it. A list `a` of kind masks (`kindIdx` bits) is
extended by a world `w` (`ExtA`) when every cell's kind is allowed. Cells outside
the box are air in every realizing world.

**Propagators.**

* support (`pruneSupport`, `only m needDown` forcing): dust, floor torches,
  repeaters and floor switches need a solid block below;
* attachment (`pruneAttach`, `only m (needWall d)` forcing): wall torches and
  wall switches need the solid block they hang on.

`sweepCell` applies both at one cell, `sweep` at every cell, `propagate` until a
fixpoint (or `fuel` sweeps).

**Theorem (`propagate_sound`).** If `w` realizes the instance and extends `a`, then
`propagate` does not report `dead`, and `w` extends the propagated list. So
propagation never removes a kind that a realizing layout extending the
assignment uses.
-/

namespace RedstoneFormal.Search.Core

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search

/-! ## Constants (same values as the Rust crate) -/

def SOLID : Nat := 2
/-- Kinds standing on the block below: dust, floor torch, repeaters, floor switch. -/
def NEED_DOWN : Nat := 0x1F0C
def CHANGED : Nat := 1
def DEAD : Nat := 2

/-- Wall torch and wall switch hanging toward horizontal direction `d`. -/
def needWall (d : Nat) : Nat := 2 ^ (4 + d) ||| 2 ^ (13 + d)

/-- Direction codes `0 .. 5` in `Dir6.all` order (≥ 5 is down). -/
def dirOf : Nat → Dir6
  | 0 => .east
  | 1 => .west
  | 2 => .south
  | 3 => .north
  | 4 => .up
  | _ => .down

/-! ## The functions -/

/-- The neighbor of cell `i` toward `dir`, if it is in the box. -/
def neighbor (sx sy sz i dir : Nat) : Option Nat :=
  let plane := sy * sz
  let x := i / plane
  let y := i / sz % sy
  let z := i % sz
  if dir = 0 then (if x + 1 < sx then some (i + plane) else none)
  else if dir = 1 then (if x > 0 then some (i - plane) else none)
  else if dir = 2 then (if y > 0 then some (i - sz) else none)
  else if dir = 3 then (if y + 1 < sy then some (i + sz) else none)
  else if dir = 4 then (if z + 1 < sz then some (i + 1) else none)
  else (if z > 0 then some (i - 1) else none)

/-- The cell toward `dir` may be solid. -/
def allowsSolid (sx sy sz : Nat) (a : List Nat) (i dir : Nat) : Bool :=
  match neighbor sx sy sz i dir with
  | none => false
  | some j => a[j]! &&& SOLID != 0

/-- **Support pruning** at cell `i`. -/
def pruneSupport (sx sy sz : Nat) (a : List Nat) (i : Nat) : Nat :=
  if allowsSolid sx sy sz a i 5 then a[i]! else a[i]! &&& (allKinds ^^^ NEED_DOWN)

/-- One wall of `pruneAttach`. -/
def pruneWall (sx sy sz : Nat) (a : List Nat) (i d m : Nat) : Nat :=
  if allowsSolid sx sy sz a i d then m else m &&& (allKinds ^^^ needWall d)

/-- **Attachment pruning** at cell `i`. -/
def pruneAttach (sx sy sz : Nat) (a : List Nat) (i : Nat) : Nat :=
  pruneWall sx sy sz a i 3 (pruneWall sx sy sz a i 2 (pruneWall sx sy sz a i 1
    (pruneWall sx sy sz a i 0 a[i]!)))

/-- Every kind of `m` is in `need`. -/
def only (m need : Nat) : Bool := m &&& (allKinds ^^^ need) == 0

/-- Make the neighbor toward `dir` solid. -/
def forceToward (sx sy sz : Nat) (a : List Nat) (i dir : Nat) : Nat × List Nat :=
  match neighbor sx sy sz i dir with
  | none => (DEAD, a)
  | some j => if a[j]! &&& SOLID != a[j]! then (CHANGED, a.set j (a[j]! &&& SOLID)) else (0, a)

/-- Force toward `dir` when `c`, collecting the status. -/
def forceIf (sx sy sz : Nat) (c : Bool) (i dir : Nat) (sa : Nat × List Nat) : Nat × List Nat :=
  if c then
    let r := forceToward sx sy sz sa.2 i dir
    (sa.1 ||| r.1, r.2)
  else sa

/-- Both propagators at cell `i`. -/
def sweepCell (sx sy sz : Nat) (a : List Nat) (i : Nat) : Nat × List Nat :=
  let m0 := a[i]!
  let m1 := pruneSupport sx sy sz a i &&& pruneAttach sx sy sz a i
  let s0 : Nat × List Nat := if m1 != m0 then (CHANGED, a.set i m1) else (0, a)
  let s1 : Nat × List Nat := if m1 = 0 then (s0.1 ||| DEAD, s0.2) else s0
  let s2 := forceIf sx sy sz (only m1 NEED_DOWN) i 5 s1
  let s3 := forceIf sx sy sz (only m1 (needWall 0)) i 0 s2
  let s4 := forceIf sx sy sz (only m1 (needWall 1)) i 1 s3
  let s5 := forceIf sx sy sz (only m1 (needWall 2)) i 2 s4
  forceIf sx sy sz (only m1 (needWall 3)) i 3 s5

/-- The sweep loop from cell `i` (status `st`), over `len` cells. -/
def sweepFrom (sx sy sz len : Nat) (a : List Nat) (st i : Nat) : Nat × List Nat :=
  if i < len then
    let r := sweepCell sx sy sz a i
    sweepFrom sx sy sz len r.2 (st ||| r.1) (i + 1)
  else (st, a)
termination_by len - i

/-- One sweep over every cell. -/
def sweep (sx sy sz : Nat) (a : List Nat) : Nat × List Nat := sweepFrom sx sy sz a.length a 0 0

/-- The propagation loop (round `r` of `fuel`). -/
def propLoop (sx sy sz fuel : Nat) (a : List Nat) (dead go : Bool) (r : Nat) : Bool × List Nat :=
  if go && decide (r < fuel) then
    let s := sweep sx sy sz a
    if s.1 &&& DEAD != 0 then propLoop sx sy sz fuel s.2 true false (r + 1)
    else if s.1 = 0 then propLoop sx sy sz fuel s.2 dead false (r + 1)
    else propLoop sx sy sz fuel s.2 dead go (r + 1)
  else (dead, a)
termination_by fuel - r
decreasing_by
  all_goals (have h := ‹(go && decide (r < fuel)) = true›; simp only [Bool.and_eq_true,
    decide_eq_true_eq] at h; omega)

/-- Sweeps until nothing changes, the assignment dies, or `fuel` sweeps ran. -/
def propagate (sx sy sz : Nat) (a : List Nat) (fuel : Nat) : Bool × List Nat :=
  propLoop sx sy sz fuel a false true 0

/-- The fuel the checker uses: every changing sweep removes a kind. -/
def fixFuel (cells : Nat) : Nat := cells * 17 + 1

/-! ## Cells and positions -/

/-- The position of cell `i`. -/
def posOf (sy sz i : Nat) : Pos := ⟨(i / (sy * sz) : Nat), (i / sz % sy : Nat), (i % sz : Nat)⟩

/-- The index of a position of the box. -/
def cellIdx (bx : Box) (p : Pos) : Nat := (p.x.toNat * bx.sy + p.y.toNat) * bx.sz + p.z.toNat

def _root_.RedstoneFormal.Search.Box.size (bx : Box) : Nat := bx.sx * bx.sy * bx.sz

theorem div_mod_decomp {sy sz i : Nat} :
    i = sy * sz * (i / (sy * sz)) + sz * (i / sz % sy) + i % sz := by
  have h1 := Nat.div_add_mod i sz
  have h2 := Nat.div_add_mod (i / sz) sy
  rw [Nat.div_div_eq_div_mul, Nat.mul_comm sz sy] at h2
  have : sz * (i / sz) = sz * (sy * (i / (sy * sz)) + i / sz % sy) := by rw [h2]
  rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm sz sy] at this
  omega

theorem coords_of_mk {sy sz x y z : Nat} (hy : y < sy) (hz : z < sz) :
    (sy * sz * x + sz * y + z) / (sy * sz) = x ∧ (sy * sz * x + sz * y + z) / sz % sy = y ∧
      (sy * sz * x + sz * y + z) % sz = z := by
  have e : sy * sz * x + sz * y + z = sz * (sy * x + y) + z := by
    rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm sz sy]
  have hd : (sy * sz * x + sz * y + z) / sz = sy * x + y := by
    rw [e, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hz]; rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [Nat.mul_comm sy sz, ← Nat.div_div_eq_div_mul, Nat.mul_comm sz sy, hd,
      Nat.mul_add_div (by omega), Nat.div_eq_of_lt hy]; rfl
  · rw [hd, Nat.mul_add_mod, Nat.mod_eq_of_lt hy]
  · rw [e, Nat.mul_add_mod, Nat.mod_eq_of_lt hz]

theorem posOf_mk {sy sz x y z : Nat} (hy : y < sy) (hz : z < sz) :
    posOf sy sz (sy * sz * x + sz * y + z) = ⟨(x : Int), (y : Int), (z : Int)⟩ := by
  obtain ⟨h1, h2, h3⟩ := coords_of_mk (x := x) hy hz
  simp only [posOf, h1, h2, h3]

theorem pos_lt {sx sy sz i : Nat} (hi : i < sx * sy * sz) :
    i / (sy * sz) < sx ∧ i / sz % sy < sy ∧ i % sz < sz := by
  have hsz : 0 < sz := by
    rcases Nat.eq_zero_or_pos sz with h | h
    · subst h; simp at hi
    · exact h
  have hsy : 0 < sy := by
    rcases Nat.eq_zero_or_pos sy with h | h
    · subst h; simp at hi
    · exact h
  refine ⟨?_, Nat.mod_lt _ hsy, Nat.mod_lt _ hsz⟩
  rw [Nat.div_lt_iff_lt_mul (Nat.mul_pos hsy hsz), ← Nat.mul_assoc]; exact hi

theorem size_eq (bx : Box) : bx.size = bx.sy * bx.sz * bx.sx := by
  simp only [Box.size]; rw [Nat.mul_comm (bx.sy * bx.sz) bx.sx, Nat.mul_assoc]

theorem lt_size {bx : Box} {x y z : Nat} (hx : x < bx.sx) (hy : y < bx.sy) (hz : z < bx.sz) :
    bx.sy * bx.sz * x + bx.sz * y + z < bx.size := by
  have h1 : bx.sz * y + z < bx.sy * bx.sz := by
    have := Nat.mul_le_mul_left bx.sz (show y + 1 ≤ bx.sy by omega)
    rw [Nat.mul_comm bx.sy bx.sz]; rw [Nat.mul_succ] at this; omega
  have h2 := Nat.mul_le_mul_left (bx.sy * bx.sz) (show x + 1 ≤ bx.sx by omega)
  rw [Nat.mul_succ] at h2
  rw [size_eq]
  omega

theorem contains_posOf {bx : Box} {i : Nat} (hi : i < bx.size) :
    bx.contains (posOf bx.sy bx.sz i) = true := by
  obtain ⟨h1, h2, h3⟩ := pos_lt hi
  unfold posOf
  generalize i / (bx.sy * bx.sz) = x at h1
  generalize i / bx.sz % bx.sy = y at h2
  generalize i % bx.sz = z at h3
  simp [Box.contains]
  omega

theorem cellIdx_posOf {bx : Box} {i : Nat} (hi : i < bx.size) :
    cellIdx bx (posOf bx.sy bx.sz i) = i := by
  have hd := div_mod_decomp (sy := bx.sy) (sz := bx.sz) (i := i)
  simp only [cellIdx, posOf, Int.toNat_natCast]
  conv => rhs; rw [hd]
  rw [Nat.add_mul, Nat.mul_comm bx.sy bx.sz, Nat.mul_comm (i / (bx.sz * bx.sy) * bx.sy) bx.sz,
    Nat.mul_comm (i / bx.sz % bx.sy) bx.sz, Nat.mul_comm (i / (bx.sz * bx.sy)) bx.sy,
    Nat.mul_assoc]

theorem posOf_cellIdx {bx : Box} {p : Pos} (hp : bx.contains p = true) :
    posOf bx.sy bx.sz (cellIdx bx p) = p ∧ cellIdx bx p < bx.size := by
  obtain ⟨x, y, z⟩ := p
  simp only [Box.contains, Bool.and_eq_true, decide_eq_true_eq] at hp
  obtain ⟨⟨⟨⟨⟨hx0, hx⟩, hy0⟩, hy⟩, hz0⟩, hz⟩ := hp
  have e : cellIdx bx ⟨x, y, z⟩ = bx.sy * bx.sz * x.toNat + bx.sz * y.toNat + z.toNat := by
    simp only [cellIdx]; rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm x.toNat, Nat.mul_comm y.toNat]
  rw [e, posOf_mk (by omega) (by omega)]
  refine ⟨by simp only [Pos.mk.injEq]; omega, ?_⟩
  exact lt_size (by omega) (by omega) (by omega)

/-! ## Neighbors -/

/-- The cell `(x, y, z)` of the box, by its index. -/
theorem idx_mk {bx : Box} {x y z : Nat} (hx : x < bx.sx) (hy : y < bx.sy) (hz : z < bx.sz) :
    bx.sy * bx.sz * x + bx.sz * y + z < bx.size ∧
      posOf bx.sy bx.sz (bx.sy * bx.sz * x + bx.sz * y + z) = ⟨(x : Int), (y : Int), (z : Int)⟩ := by
  exact ⟨lt_size hx hy hz, posOf_mk hy hz⟩

theorem neighbor_spec {bx : Box} {i dir : Nat} (hi : i < bx.size) :
    match neighbor bx.sx bx.sy bx.sz i dir with
    | some j => j < bx.size ∧ posOf bx.sy bx.sz j = (posOf bx.sy bx.sz i).step (dirOf dir)
    | none => bx.contains ((posOf bx.sy bx.sz i).step (dirOf dir)) = false := by
  obtain ⟨hx, hy, hz⟩ := pos_lt hi
  have hd := div_mod_decomp (sy := bx.sy) (sz := bx.sz) (i := i)
  have hdiv : i / (bx.sy * bx.sz) = i / (bx.sy * bx.sz) := rfl
  unfold neighbor
  simp only []
  generalize i / (bx.sy * bx.sz) = x at hx hd ⊢
  generalize i / bx.sz % bx.sy = y at hy hd ⊢
  generalize i % bx.sz = z at hz hd ⊢
  clear hdiv
  have hpos : posOf bx.sy bx.sz i = ⟨(x : Int), (y : Int), (z : Int)⟩ := by
    rw [hd]; exact posOf_mk hy hz
  rw [hpos]
  have hmul : ∀ a b : Nat, 0 < b → a * b = a * (b - 1) + a := by
    intro a b hb
    rw [← Nat.mul_succ]; congr 1; omega
  rcases dir with _ | _ | _ | _ | _ | dir
  · -- east
    simp only [ite_true, dirOf, Pos.step]
    by_cases hc : x + 1 < bx.sx
    · simp only [hc, ite_true]
      have e : i + bx.sy * bx.sz = bx.sy * bx.sz * (x + 1) + bx.sz * y + z := by
        rw [Nat.mul_add, Nat.mul_one]; generalize bx.sy * bx.sz = P at *; omega
      rw [e, (idx_mk hc hy hz).2]
      exact ⟨(idx_mk hc hy hz).1, by simp only [Pos.mk.injEq, and_true, true_and, and_self]; omega⟩
    · simp only [hc, ite_false]
      simp [Box.contains]; omega
  · -- west
    simp only [dirOf, Pos.step, show (0 + 1 : Nat) ≠ 0 by omega, ite_true, ite_false]
    by_cases hc : x > 0
    · simp only [hc, ite_true]
      have hx1 : x - 1 < bx.sx := by omega
      have e : i - bx.sy * bx.sz = bx.sy * bx.sz * (x - 1) + bx.sz * y + z := by
        have := hmul (bx.sy * bx.sz) x hc
        generalize bx.sy * bx.sz = P at *; omega
      rw [e, (idx_mk hx1 hy hz).2]
      exact ⟨(idx_mk hx1 hy hz).1, by simp only [Pos.mk.injEq, and_true, true_and, and_self]; omega⟩
    · simp only [hc, ite_false]
      simp [Box.contains]; omega
  · -- south
    simp only [dirOf, Pos.step, show (0 + 1 + 1 : Nat) ≠ 0 by omega,
      show (0 + 1 + 1 : Nat) ≠ 1 by omega, ite_true, ite_false]
    by_cases hc : y > 0
    · simp only [hc, ite_true]
      have hy1 : y - 1 < bx.sy := by omega
      have e : i - bx.sz = bx.sy * bx.sz * x + bx.sz * (y - 1) + z := by
        have := hmul bx.sz y hc
        generalize bx.sy * bx.sz = P at *; omega
      rw [e, (idx_mk hx hy1 hz).2]
      exact ⟨(idx_mk hx hy1 hz).1, by simp only [Pos.mk.injEq, and_true, true_and, and_self]; omega⟩
    · simp only [hc, ite_false]
      simp [Box.contains]; omega
  · -- north
    simp only [dirOf, Pos.step, show (0 + 1 + 1 + 1 : Nat) ≠ 0 by omega,
      show (0 + 1 + 1 + 1 : Nat) ≠ 1 by omega, show (0 + 1 + 1 + 1 : Nat) ≠ 2 by omega,
      ite_true, ite_false]
    by_cases hc : y + 1 < bx.sy
    · simp only [hc, ite_true]
      have e : i + bx.sz = bx.sy * bx.sz * x + bx.sz * (y + 1) + z := by
        rw [Nat.mul_add bx.sz, Nat.mul_one]; generalize bx.sy * bx.sz = P at *; omega
      rw [e, (idx_mk hx hc hz).2]
      exact ⟨(idx_mk hx hc hz).1, by simp only [Pos.mk.injEq, and_true, true_and, and_self]; omega⟩
    · simp only [hc, ite_false]
      simp [Box.contains]; omega
  · -- up
    simp only [dirOf, Pos.step, show (0 + 1 + 1 + 1 + 1 : Nat) ≠ 0 by omega,
      show (0 + 1 + 1 + 1 + 1 : Nat) ≠ 1 by omega, show (0 + 1 + 1 + 1 + 1 : Nat) ≠ 2 by omega,
      show (0 + 1 + 1 + 1 + 1 : Nat) ≠ 3 by omega, ite_true, ite_false]
    by_cases hc : z + 1 < bx.sz
    · simp only [hc, ite_true]
      have e : i + 1 = bx.sy * bx.sz * x + bx.sz * y + (z + 1) := by
        generalize bx.sy * bx.sz = P at *; omega
      rw [e, (idx_mk hx hy hc).2]
      exact ⟨(idx_mk hx hy hc).1, by simp only [Pos.mk.injEq, and_true, true_and, and_self]; omega⟩
    · simp only [hc, ite_false]
      simp [Box.contains]; omega
  · -- down
    have hdir : dirOf (dir + 1 + 1 + 1 + 1 + 1) = .down := by simp [dirOf]
    simp only [hdir, Pos.step, show dir + 1 + 1 + 1 + 1 + 1 ≠ 0 by omega,
      show dir + 1 + 1 + 1 + 1 + 1 ≠ 1 by omega, show dir + 1 + 1 + 1 + 1 + 1 ≠ 2 by omega,
      show dir + 1 + 1 + 1 + 1 + 1 ≠ 3 by omega, show dir + 1 + 1 + 1 + 1 + 1 ≠ 4 by omega,
      ite_false]
    by_cases hc : z > 0
    · simp only [hc, ite_true]
      have hz1 : z - 1 < bx.sz := by omega
      have e : i - 1 = bx.sy * bx.sz * x + bx.sz * y + (z - 1) := by
        generalize bx.sy * bx.sz = P at *; omega
      rw [e, (idx_mk hx hy hz1).2]
      exact ⟨(idx_mk hx hy hz1).1, by simp only [Pos.mk.injEq, and_true, true_and, and_self]; omega⟩
    · simp only [hc, ite_false]
      simp [Box.contains]; omega

/-! ## Extension and its preservation -/

/-- `w` extends the list `a` of the box cells. -/
def ExtA (bx : Box) (a : List Nat) (w : World) : Prop :=
  ∀ i < a.length, (a[i]!).testBit (kindIdx (w (posOf bx.sy bx.sz i))) = true

theorem getElem!_set_eq {a : List Nat} {i v : Nat} (h : i < a.length) : (a.set i v)[i]! = v := by
  simp [h]

theorem getElem!_set_ne {a : List Nat} {i j v : Nat} (h : j ≠ i) : (a.set i v)[j]! = a[j]! := by
  simp [List.getElem!_eq_getElem?_getD, Ne.symm h]

theorem ExtA.set {bx : Box} {a : List Nat} {w : World} (h : ExtA bx a w) {i v : Nat}
    (hv : v.testBit (kindIdx (w (posOf bx.sy bx.sz i))) = true) : ExtA bx (a.set i v) w := by
  intro j hj
  rw [List.length_set] at hj
  by_cases hji : j = i
  · subst hji; rw [getElem!_set_eq hj]; exact hv
  · rw [getElem!_set_ne hji]; exact h j hj

theorem testBit_and_of {m k : Nat} {x : Nat} (hm : m.testBit k = true) (hx : x.testBit k = true) :
    (m &&& x).testBit k = true := by
  simp [Nat.testBit_and, hm, hx]

/-- Kinds in `NEED_DOWN` stand on the block below. -/
theorem needs_of_needDown (b : Block) (h : NEED_DOWN.testBit (kindIdx b) = true) :
    needs b = some .down := by
  revert h
  cases b with
  | torch a => cases a with
    | floor => intro _; rfl
    | wall d => cases d <;> decide
  | repeater d => intro _; rfl
  | switch a => cases a with
    | floor => intro _; rfl
    | wall d => cases d <;> decide
  | dust => intro _; rfl
  | _ => decide

/-- Kinds in `needWall d` hang on the block toward `d`. -/
theorem needs_of_needWall (b : Block) {d : Nat} (hd : d < 4) (h : (needWall d).testBit (kindIdx b) = true) :
    needs b = some (dirOf d) := by
  revert h
  rcases d with _ | _ | _ | _ | d
  all_goals first
    | omega
    | (cases b with
        | torch a => cases a with
          | floor => decide
          | wall e => cases e <;> decide
        | repeater e => cases e <;> decide
        | switch a => cases a with
          | floor => decide
          | wall e => cases e <;> decide
        | _ => decide)

theorem testBit_not_mask {m need k : Nat} (hk : k < numKinds) (hm : m.testBit k = true)
    (hn : need.testBit k = false) : (m &&& (allKinds ^^^ need)).testBit k = true := by
  simp [Nat.testBit_and, Nat.testBit_xor, hm, hn, allKinds, Nat.testBit_two_pow_sub_one, hk]

theorem only_testBit {m need k : Nat} (hk : k < numKinds) (h : only m need = true)
    (hm : m.testBit k = true) : need.testBit k = true := by
  cases hn : need.testBit k
  · have := testBit_not_mask hk hm hn
    simp only [only, beq_iff_eq] at h
    rw [h] at this; simp at this
  · rfl

theorem or_dead {s t : Nat} (hs : s &&& DEAD = 0) (ht : t &&& DEAD = 0) : (s ||| t) &&& DEAD = 0 := by
  rw [Nat.and_comm, Nat.and_or_distrib_left, Nat.and_comm, hs, Nat.and_comm, ht]; rfl

theorem changed_dead : CHANGED &&& DEAD = 0 := by decide
theorem zero_dead : 0 &&& DEAD = 0 := by decide

section Sound

variable {I : Instance} {w : World} (hreal : Realizes I w)
include hreal

/-- No solid toward `dir` when `allowsSolid` is false. -/
theorem not_solid_of_allows {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size)
    {i dir : Nat} (hi : i < I.box.size) (h : allowsSolid I.box.sx I.box.sy I.box.sz a i dir = false) :
    w ((posOf I.box.sy I.box.sz i).step (dirOf dir)) ≠ .solid := by
  have hn := neighbor_spec (bx := I.box) (dir := dir) hi
  unfold allowsSolid at h
  split at h
  · rename_i hN
    rw [hN] at hn
    rw [hreal.1 _ hn]; intro h; cases h
  · rename_i j hN
    rw [hN] at hn
    obtain ⟨hj, hpj⟩ := hn
    intro hs
    have := hext j (by omega)
    rw [hpj, hs] at this
    have h' : a[j]! &&& SOLID = 0 := by simpa using h
    have h2 : (a[j]! &&& SOLID).testBit 1 = true := testBit_and_of this (by decide)
    rw [h'] at h2; simp at h2

theorem pruneSupport_sound {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size)
    {i : Nat} (hi : i < I.box.size) :
    (pruneSupport I.box.sx I.box.sy I.box.sz a i).testBit (kindIdx (w (posOf I.box.sy I.box.sz i))) = true := by
  have hm := hext i (by omega)
  unfold pruneSupport
  split
  · exact hm
  · rename_i hs
    have hs' : allowsSolid I.box.sx I.box.sy I.box.sz a i 5 = false := by simpa using hs
    apply testBit_not_mask (kindIdx_lt _) hm
    cases hn : NEED_DOWN.testBit (kindIdx (w (posOf I.box.sy I.box.sz i)))
    · rfl
    · exfalso
      exact not_solid_of_allows hreal hext hlen hi hs'
        (hreal.supported _ _ (needs_of_needDown _ hn))

theorem pruneWall_sound {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size)
    {i d m : Nat} (hi : i < I.box.size) (hd : d < 4)
    (hm : m.testBit (kindIdx (w (posOf I.box.sy I.box.sz i))) = true) :
    (pruneWall I.box.sx I.box.sy I.box.sz a i d m).testBit
      (kindIdx (w (posOf I.box.sy I.box.sz i))) = true := by
  unfold pruneWall
  split
  · exact hm
  · rename_i hs
    have hs' : allowsSolid I.box.sx I.box.sy I.box.sz a i d = false := by simpa using hs
    apply testBit_not_mask (kindIdx_lt _) hm
    cases hn : (needWall d).testBit (kindIdx (w (posOf I.box.sy I.box.sz i)))
    · rfl
    · exfalso
      exact not_solid_of_allows hreal hext hlen hi hs'
        (hreal.supported _ _ (needs_of_needWall _ hd hn))

theorem pruneAttach_sound {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size)
    {i : Nat} (hi : i < I.box.size) :
    (pruneAttach I.box.sx I.box.sy I.box.sz a i).testBit (kindIdx (w (posOf I.box.sy I.box.sz i))) = true := by
  unfold pruneAttach
  refine pruneWall_sound hreal hext hlen hi (by decide) ?_
  refine pruneWall_sound hreal hext hlen hi (by decide) ?_
  refine pruneWall_sound hreal hext hlen hi (by decide) ?_
  exact pruneWall_sound hreal hext hlen hi (by decide) (hext i (by omega))

/-- The invariant of the sweep: same length, `w` extends it, and no `DEAD` flag. -/
def Inv (I : Instance) (w : World) (sa : Nat × List Nat) : Prop :=
  sa.2.length = I.box.size ∧ ExtA I.box sa.2 w ∧ sa.1 &&& DEAD = 0

theorem forceToward_sound {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size)
    {i dir : Nat} (hi : i < I.box.size)
    (hsolid : w ((posOf I.box.sy I.box.sz i).step (dirOf dir)) = .solid) :
    Inv I w (forceToward I.box.sx I.box.sy I.box.sz a i dir) := by
  have hn := neighbor_spec (bx := I.box) (dir := dir) hi
  unfold forceToward
  split
  · rename_i hN
    rw [hN] at hn
    rw [hreal.1 _ hn] at hsolid; cases hsolid
  · rename_i j hN
    rw [hN] at hn
    obtain ⟨hj, hpj⟩ := hn
    have hk := hext j (by omega)
    rw [hpj, hsolid] at hk
    split
    · refine ⟨by rw [List.length_set]; exact hlen, hext.set ?_, changed_dead⟩
      rw [hpj, hsolid]
      exact testBit_and_of hk (by decide)
    · exact ⟨hlen, hext, zero_dead⟩

theorem forceIf_sound {sa : Nat × List Nat} (hinv : Inv I w sa) {c : Bool} {i dir : Nat}
    (hi : i < I.box.size) (hc : c = true → w ((posOf I.box.sy I.box.sz i).step (dirOf dir)) = .solid) :
    Inv I w (forceIf I.box.sx I.box.sy I.box.sz c i dir sa) := by
  unfold forceIf
  cases c with
  | false => exact hinv
  | true =>
    obtain ⟨hl, he, hd⟩ := hinv
    obtain ⟨hl', he', hd'⟩ := forceToward_sound hreal he hl hi (dir := dir) (hc rfl)
    exact ⟨hl', he', or_dead hd hd'⟩

theorem sweepCell_sound {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size)
    {i : Nat} (hi : i < I.box.size) : Inv I w (sweepCell I.box.sx I.box.sy I.box.sz a i) := by
  have hk := pruneSupport_sound hreal hext hlen hi
  have hk' := pruneAttach_sound hreal hext hlen hi
  have hm1 := testBit_and_of hk hk'
  generalize hM : pruneSupport I.box.sx I.box.sy I.box.sz a i &&&
    pruneAttach I.box.sx I.box.sy I.box.sz a i = m1 at hm1
  have hlt := kindIdx_lt (w (posOf I.box.sy I.box.sz i))
  have hforce : ∀ need dir, (∀ b, need.testBit (kindIdx b) = true → needs b = some (dirOf dir)) →
      only m1 need = true → w ((posOf I.box.sy I.box.sz i).step (dirOf dir)) = .solid := by
    intro need dir hneed ho
    exact hreal.supported _ _ (hneed _ (only_testBit hlt ho hm1))
  have h0 : Inv I w (if m1 != a[i]! then (CHANGED, a.set i m1) else (0, a)) := by
    split
    · exact ⟨by rw [List.length_set]; exact hlen, hext.set hm1, changed_dead⟩
    · exact ⟨hlen, hext, zero_dead⟩
  have h1 : Inv I w (if m1 = 0 then ((if m1 != a[i]! then (CHANGED, a.set i m1) else (0, a)).1 ||| DEAD,
      (if m1 != a[i]! then (CHANGED, a.set i m1) else (0, a)).2)
      else (if m1 != a[i]! then (CHANGED, a.set i m1) else (0, a))) := by
    split
    · rename_i hz; rw [hz] at hm1; simp at hm1
    · exact h0
  unfold sweepCell
  simp only [hM]
  refine forceIf_sound hreal ?_ hi (hforce _ 3 fun b => needs_of_needWall b (by decide))
  refine forceIf_sound hreal ?_ hi (hforce _ 2 fun b => needs_of_needWall b (by decide))
  refine forceIf_sound hreal ?_ hi (hforce _ 1 fun b => needs_of_needWall b (by decide))
  refine forceIf_sound hreal ?_ hi (hforce _ 0 fun b => needs_of_needWall b (by decide))
  exact forceIf_sound hreal h1 hi (hforce _ 5 needs_of_needDown)

theorem sweepFrom_sound {a : List Nat} {st i : Nat} (hinv : Inv I w (st, a)) :
    Inv I w (sweepFrom I.box.sx I.box.sy I.box.sz I.box.size a st i) := by
  induction a, st, i using sweepFrom.induct (sx := I.box.sx) (sy := I.box.sy) (sz := I.box.sz)
    (len := I.box.size) with
  | case1 a st i hi r ih =>
    rw [sweepFrom]; simp only [hi, ↓reduceIte]
    obtain ⟨hl, he, hd⟩ := hinv
    obtain ⟨hl', he', hd'⟩ := sweepCell_sound hreal he hl hi
    exact ih ⟨hl', he', or_dead hd hd'⟩
  | case2 a st i hi =>
    rw [sweepFrom]; simp only [hi, ↓reduceIte]; exact hinv

theorem sweep_sound {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size) :
    Inv I w (sweep I.box.sx I.box.sy I.box.sz a) := by
  unfold sweep
  rw [hlen]
  exact sweepFrom_sound hreal ⟨hlen, hext, zero_dead⟩

theorem propLoop_sound {fuel : Nat} : ∀ (k : Nat) {a : List Nat} {dead go : Bool} {r : Nat},
    fuel - r = k → ExtA I.box a w → a.length = I.box.size → dead = false →
    (propLoop I.box.sx I.box.sy I.box.sz fuel a dead go r).1 = false ∧
      ExtA I.box (propLoop I.box.sx I.box.sy I.box.sz fuel a dead go r).2 w ∧
      (propLoop I.box.sx I.box.sy I.box.sz fuel a dead go r).2.length = I.box.size := by
  intro k
  induction k with
  | zero =>
    intro a dead go r hk hext hlen hdead
    rw [propLoop, if_neg (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]
    exact ⟨hdead, hext, hlen⟩
  | succ k ih =>
    intro a dead go r hk hext hlen hdead
    rw [propLoop]
    split
    · obtain ⟨hl, he, hz⟩ := sweep_sound hreal hext hlen
      have hz' : ((sweep I.box.sx I.box.sy I.box.sz a).1 &&& DEAD != 0) = false := by
        simp [hz]
      simp only [hz', Bool.false_eq_true, ite_false]
      split
      · exact ih (by omega) he hl hdead
      · exact ih (by omega) he hl hdead
    · exact ⟨hdead, hext, hlen⟩

/--
**Soundness of propagation.** A world realizing the instance and extending `a`
(a list of the box's cell masks) is not reported `dead` and extends the
propagated list. So neither the support nor the attachment propagator removes a
kind that such a world uses.
-/
theorem propagate_sound {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size)
    (fuel : Nat) :
    (propagate I.box.sx I.box.sy I.box.sz a fuel).1 = false ∧
      ExtA I.box (propagate I.box.sx I.box.sy I.box.sz a fuel).2 w ∧
      (propagate I.box.sx I.box.sy I.box.sz a fuel).2.length = I.box.size :=
  propLoop_sound hreal _ rfl hext hlen rfl

end Sound

end RedstoneFormal.Search.Core
