import RedstoneFormal.SearchCheckS3

/-!
# A fast checker for S3 search proof trees

`checkFast` accepts the same certificates as `Core.checkS3` (format
`s3-search-tree/1`) and is proved sound directly: `checkFast_sound : checkFast … = true →
NoLayoutWithin I b`. It differs from `checkS3` in how it runs, not in what a node
means.

* **Parallel lemmas.** `checkS3` checks the lemmas one after another, each against
  the lemmas before it. Here lemma `i` is checked against the whole lemma table with
  the bound `lim = i` (`ref j`/`mref j` need `j < lim`), so the lemmas are independent
  and are checked in `Task`s. Soundness is strong induction on `i`
  (`lemmas_refuted`). `Task.get (Task.spawn f) = f ()` holds by `rfl`, so the
  parallel code is the sequential function as far as proofs are concerned.
* **Parallel subtrees.** A `split` above depth `par` checks its `no` side in a
  `Task`.
* **Faster leaves.** Each leaf is checked by a function proved sound on its own
  (`semLeaf_sound`, `quotaLeaf_sound`, `fixLeaf_sound`); see the sections below.
-/

namespace RedstoneFormal.Search.Fast

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Search.Core

/-! ## Parallel `all` -/

/-- `l.all f`, with the list cut into `k + 1` contiguous parts checked in `Task`s (and a
last part for the elements beyond them, empty in practice). Contiguous parts keep
neighboring objects, allocated together, on one thread. -/
def parAll {α : Type} (k : Nat) (l : List α) (f : α → Bool) : Bool :=
  let chunk := l.length / (k + 1) + 1
  let parts := (List.range (k + 1)).map fun c =>
    Task.spawn fun _ => (l.zipIdx.filter fun e => e.2 / chunk == c).all fun e => f e.1
  parts.all Task.get && (l.zipIdx.filter fun e => decide (k + 1 ≤ e.2 / chunk)).all fun e => f e.1

theorem parAll_sound {α : Type} {k : Nat} {l : List α} {f : α → Bool}
    (h : parAll k l f = true) : ∀ a ∈ l, f a = true := by
  intro a ha
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ha
  simp only [parAll, Bool.and_eq_true, List.all_map, List.all_eq_true, List.mem_range,
    Function.comp_apply] at h
  have hmem : (l[i], i) ∈ l.zipIdx := List.mem_zipIdx_iff_getElem?.2 (by simp [hi])
  by_cases hc : i / (l.length / (k + 1) + 1) < k + 1
  · have hp := h.1 _ hc
    simp only [Task.spawn, List.all_eq_true, List.mem_filter, beq_iff_eq, and_imp] at hp
    exact hp (l[i], i) hmem rfl
  · have hp := h.2
    simp only [List.mem_filter, decide_eq_true_eq, and_imp] at hp
    exact hp (l[i], i) hmem (Nat.not_lt.1 hc)

/-! ## Propagation on arrays

Twins of `SearchCore.lean`'s propagation with `Array Nat` instead of `List Nat`
(constant-time access, in-place update). Each is proved equal to the list function
on `a.toList` (`propagateA_eq`). -/

/-- `needWall` as a table: compiled `Nat.pow` goes through GMP (`malloc` per call). -/
def needWallF : Nat → Nat
  | 0 => 8208
  | 1 => 16416
  | 2 => 32832
  | 3 => 65664
  | d => needWall d

theorem needWallF_eq (d : Nat) : needWallF d = needWall d := by
  match d with
  | 0 => decide
  | 1 => decide
  | 2 => decide
  | 3 => decide
  | _ + 4 => rfl

/-- `allowsSolid` on an array. -/
def allowsSolidA (sx sy sz : Nat) (a : Array Nat) (i dir : Nat) : Bool :=
  match neighbor sx sy sz i dir with
  | none => false
  | some j => a[j]! &&& SOLID != 0

def pruneSupportA (sx sy sz : Nat) (a : Array Nat) (i : Nat) : Nat :=
  if allowsSolidA sx sy sz a i 5 then a[i]! else a[i]! &&& (allKinds ^^^ NEED_DOWN)

def pruneWallA (sx sy sz : Nat) (a : Array Nat) (i d m : Nat) : Nat :=
  if allowsSolidA sx sy sz a i d then m else m &&& (allKinds ^^^ needWallF d)

def pruneAttachA (sx sy sz : Nat) (a : Array Nat) (i : Nat) : Nat :=
  pruneWallA sx sy sz a i 3 (pruneWallA sx sy sz a i 2 (pruneWallA sx sy sz a i 1
    (pruneWallA sx sy sz a i 0 a[i]!)))

def forceTowardA (sx sy sz : Nat) (a : Array Nat) (i dir : Nat) : Nat × Array Nat :=
  match neighbor sx sy sz i dir with
  | none => (DEAD, a)
  | some j => if a[j]! &&& SOLID != a[j]! then (CHANGED, a.set! j (a[j]! &&& SOLID)) else (0, a)

def forceIfA (sx sy sz : Nat) (c : Bool) (i dir : Nat) (sa : Nat × Array Nat) : Nat × Array Nat :=
  if c then
    let r := forceTowardA sx sy sz sa.2 i dir
    (sa.1 ||| r.1, r.2)
  else sa

def sweepCellA (sx sy sz : Nat) (a : Array Nat) (i : Nat) : Nat × Array Nat :=
  let m0 := a[i]!
  let m1 := pruneSupportA sx sy sz a i &&& pruneAttachA sx sy sz a i
  let s0 : Nat × Array Nat := if m1 != m0 then (CHANGED, a.set! i m1) else (0, a)
  let s1 : Nat × Array Nat := if m1 = 0 then (s0.1 ||| DEAD, s0.2) else s0
  let s2 := forceIfA sx sy sz (only m1 NEED_DOWN) i 5 s1
  let s3 := forceIfA sx sy sz (only m1 (needWallF 0)) i 0 s2
  let s4 := forceIfA sx sy sz (only m1 (needWallF 1)) i 1 s3
  let s5 := forceIfA sx sy sz (only m1 (needWallF 2)) i 2 s4
  forceIfA sx sy sz (only m1 (needWallF 3)) i 3 s5

def sweepFromA (sx sy sz len : Nat) (a : Array Nat) (st i : Nat) : Nat × Array Nat :=
  if i < len then
    let r := sweepCellA sx sy sz a i
    sweepFromA sx sy sz len r.2 (st ||| r.1) (i + 1)
  else (st, a)
termination_by len - i

def sweepA (sx sy sz : Nat) (a : Array Nat) : Nat × Array Nat := sweepFromA sx sy sz a.size a 0 0

def propLoopA (sx sy sz fuel : Nat) (a : Array Nat) (dead go : Bool) (r : Nat) : Bool × Array Nat :=
  if go && decide (r < fuel) then
    let s := sweepA sx sy sz a
    if s.1 &&& DEAD != 0 then propLoopA sx sy sz fuel s.2 true false (r + 1)
    else if s.1 = 0 then propLoopA sx sy sz fuel s.2 dead false (r + 1)
    else propLoopA sx sy sz fuel s.2 dead go (r + 1)
  else (dead, a)
termination_by fuel - r
decreasing_by
  all_goals (have h := ‹(go && decide (r < fuel)) = true›; simp only [Bool.and_eq_true,
    decide_eq_true_eq] at h; omega)

def propagateA (sx sy sz : Nat) (a : Array Nat) (fuel : Nat) : Bool × Array Nat :=
  propLoopA sx sy sz fuel a false true 0

section ArrayEq

variable {sx sy sz : Nat}

/-- The list view of a status/array pair. -/
abbrev tl (r : Nat × Array Nat) : Nat × List Nat := (r.1, r.2.toList)

theorem allowsSolidA_eq (a : Array Nat) (i dir : Nat) :
    allowsSolidA sx sy sz a i dir = allowsSolid sx sy sz a.toList i dir := by
  unfold allowsSolidA allowsSolid
  cases neighbor sx sy sz i dir <;> simp only [Array.getElem!_toList]

theorem pruneSupportA_eq (a : Array Nat) (i : Nat) :
    pruneSupportA sx sy sz a i = pruneSupport sx sy sz a.toList i := by
  simp only [pruneSupportA, pruneSupport, allowsSolidA_eq, Array.getElem!_toList]

theorem pruneWallA_eq (a : Array Nat) (i d m : Nat) :
    pruneWallA sx sy sz a i d m = pruneWall sx sy sz a.toList i d m := by
  simp only [pruneWallA, pruneWall, allowsSolidA_eq, needWallF_eq]

theorem pruneAttachA_eq (a : Array Nat) (i : Nat) :
    pruneAttachA sx sy sz a i = pruneAttach sx sy sz a.toList i := by
  simp only [pruneAttachA, pruneAttach, pruneWallA_eq, Array.getElem!_toList]

theorem forceTowardA_eq (a : Array Nat) (i dir : Nat) :
    tl (forceTowardA sx sy sz a i dir) = forceToward sx sy sz a.toList i dir := by
  unfold forceTowardA forceToward
  cases neighbor sx sy sz i dir with
  | none => rfl
  | some j =>
    simp only [Array.getElem!_toList]
    split <;> simp only [tl, Array.set!_eq_setIfInBounds, Array.toList_setIfInBounds]

theorem forceIfA_eq (c : Bool) (i dir : Nat) (sa : Nat × Array Nat) :
    tl (forceIfA sx sy sz c i dir sa) = forceIf sx sy sz c i dir (tl sa) := by
  unfold forceIfA forceIf
  cases c
  · rfl
  · have := forceTowardA_eq (sx := sx) (sy := sy) (sz := sz) sa.2 i dir
    simp only [tl, Prod.ext_iff] at this ⊢
    simp only [ite_true, this, and_self]

theorem sweepCellA_eq (a : Array Nat) (i : Nat) :
    tl (sweepCellA sx sy sz a i) = sweepCell sx sy sz a.toList i := by
  simp only [sweepCellA, sweepCell, pruneSupportA_eq, pruneAttachA_eq, Array.getElem!_toList,
    needWallF_eq]
  rw [forceIfA_eq, forceIfA_eq, forceIfA_eq, forceIfA_eq, forceIfA_eq]
  congr 1
  split <;> split <;> simp only [tl, Array.set!_eq_setIfInBounds, Array.toList_setIfInBounds]

theorem sweepFromA_eq (len : Nat) (a : Array Nat) (st i : Nat) :
    tl (sweepFromA sx sy sz len a st i) = sweepFrom sx sy sz len a.toList st i := by
  rw [sweepFromA, sweepFrom]
  by_cases hi : i < len
  · simp only [hi, ↓reduceIte]
    have h := sweepCellA_eq (sx := sx) (sy := sy) (sz := sz) a i
    have ih := sweepFromA_eq len (sweepCellA sx sy sz a i).2 (st ||| (sweepCellA sx sy sz a i).1) (i + 1)
    rw [← h]
    exact ih
  · simp only [hi, ↓reduceIte]
termination_by len - i

theorem sweepA_eq (a : Array Nat) : tl (sweepA sx sy sz a) = sweep sx sy sz a.toList := by
  unfold sweepA sweep; rw [sweepFromA_eq, Array.length_toList]

theorem propLoopA_eq (fuel : Nat) (a : Array Nat) (dead go : Bool) (r : Nat) :
    (fun x => (x.1, x.2.toList)) (propLoopA sx sy sz fuel a dead go r) =
      propLoop sx sy sz fuel a.toList dead go r := by
  rw [propLoopA, propLoop]
  by_cases hg : (go && decide (r < fuel)) = true
  · have hr : r < fuel := by simp only [Bool.and_eq_true, decide_eq_true_eq] at hg; exact hg.2
    simp only [hg, ↓reduceIte]
    have h := sweepA_eq (sx := sx) (sy := sy) (sz := sz) a
    simp only [tl, Prod.ext_iff] at h
    rw [← h.1, ← h.2]
    split
    · exact propLoopA_eq fuel _ true false (r + 1)
    · split
      · exact propLoopA_eq fuel _ dead false (r + 1)
      · exact propLoopA_eq fuel _ dead go (r + 1)
  · simp only [hg, Bool.false_eq_true, ↓reduceIte]
termination_by fuel - r

/-- **Array propagation is list propagation.** -/
theorem propagateA_eq (a : Array Nat) (fuel : Nat) :
    (propagateA sx sy sz a fuel).1 = (propagate sx sy sz a.toList fuel).1 ∧
      (propagateA sx sy sz a fuel).2.toList = (propagate sx sy sz a.toList fuel).2 := by
  have := propLoopA_eq (sx := sx) (sy := sy) (sz := sz) fuel a false true 0
  simp only [Prod.ext_iff] at this
  exact this

end ArrayEq

/-! ## Box cells by index, and counting on arrays -/

theorem cells_inner (sy sz x : Nat) : ∀ k, k ≤ sy →
    (List.range k).flatMap (fun (y : Nat) => (List.range sz).map fun (z : Nat) =>
      Pos.mk (x : Int) (y : Int) (z : Int)) =
      (List.range (sz * k)).map (fun j => posOf sy sz (sy * sz * x + j))
  | 0, _ => by simp
  | k + 1, hk => by
    rw [List.range_succ, List.flatMap_append, cells_inner sy sz x k (by omega), Nat.mul_succ,
      List.range_add, List.map_append, List.map_map]
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.append_cancel_left_eq]
    apply List.map_congr_left
    intro z hz
    rw [List.mem_range] at hz
    simp only [Function.comp_apply, ← Nat.add_assoc]
    rw [posOf_mk (by omega) hz]

theorem cells_outer (sy sz : Nat) : ∀ k,
    (List.range k).flatMap (fun (x : Nat) => (List.range sy).flatMap fun (y : Nat) =>
      (List.range sz).map fun (z : Nat) => Pos.mk (x : Int) (y : Int) (z : Int)) =
      (List.range (sy * sz * k)).map (posOf sy sz)
  | 0 => by simp
  | k + 1 => by
    rw [List.range_succ, List.flatMap_append, cells_outer sy sz k, Nat.mul_succ, List.range_add,
      List.map_append, List.map_map]
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.append_cancel_left_eq]
    rw [cells_inner sy sz k sy (Nat.le_refl _), Nat.mul_comm sz sy]
    rfl

/-- The box cells in index order. -/
theorem cells_eq (bx : Box) : bx.cells = (List.range bx.size).map (posOf bx.sy bx.sz) := by
  unfold Box.cells
  rw [cells_outer, size_eq]

/-- The cells read through `toDom` give back the list. -/
theorem cells_map_toDom {bx : Box} {a : List Nat} (hlen : a.length = bx.size) :
    bx.cells.map (toDom bx a) = a := by
  rw [cells_eq, List.map_map]
  apply List.ext_getElem (by simp [hlen])
  intro i h1 h2
  simp only [List.getElem_map, List.getElem_range, Function.comp_apply, toDom]
  simp only [List.length_map, List.length_range] at h1
  rw [if_pos (contains_posOf h1), cellIdx_posOf h1, List.getElem!_eq_getElem?_getD,
    List.getElem?_eq_getElem h2, Option.getD_some]

/-- Counting box cells through `toDom` is counting the list. -/
theorem count_toDom {bx : Box} {a : List Nat} (hlen : a.length = bx.size) (g : Nat → Bool) :
    (bx.cells.filter fun p => g (toDom bx a p)).length = (a.filter g).length := by
  conv => rhs; rw [← cells_map_toDom hlen]
  rw [List.filter_map, List.length_map]
  rfl

theorem all_toDom {bx : Box} {a : List Nat} (hlen : a.length = bx.size) (g : Nat → Bool) :
    (bx.cells.all fun p => g (toDom bx a p)) = a.all g := by
  conv => rhs; rw [← cells_map_toDom hlen]
  rw [List.all_map]
  rfl

/-- Cells excluding air. -/
def forcedA (a : Array Nat) : Nat := a.countP fun m => !m.testBit 0

/-- Cells excluding air and allowing a kind of `K`. -/
def overlapA (a : Array Nat) (K : Nat) : Nat := a.countP fun m => !m.testBit 0 && (m &&& K != 0)

theorem countP_eq (a : Array Nat) (g : Nat → Bool) : a.countP g = (a.toList.filter g).length := by
  rw [← Array.countP_toList, List.countP_eq_length_filter]

theorem forcedA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) :
    forcedA a = forcedCount I (toDom I.box a.toList) := by
  unfold forcedA forcedCount
  rw [countP_eq]
  exact (count_toDom (by simpa using h) (fun m => !m.testBit 0)).symm

theorem overlapA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (K : Nat) :
    overlapA a K = overlap I (toDom I.box a.toList) K := by
  unfold overlapA overlap
  rw [countP_eq]
  exact (count_toDom (by simpa using h) (fun m => !m.testBit 0 && (m &&& K != 0))).symm

def quotaValA (a : Array Nat) (qL qT qS qW : Nat) : Nat :=
  forcedA a + (qL - overlapA a switchMask) + (qT - overlapA a torchMask) +
    (qS - overlapA a solidMask) + (qW - overlapA a wireMask)

/-- `quotaFast` on an array. -/
def quotaA (I : Instance) (b : Nat) (pre : Nat × Nat) (a : Array Nat) : Bool :=
  decide (1 ≤ I.n) &&
    decide (b < quotaValA a I.n pre.1 (max 1 pre.1) pre.2) &&
    decide (b < quotaValA a I.n (pre.1 + 1) (pre.1 + 1) 0)

theorem quotaA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (b : Nat) (pre : Nat × Nat) :
    quotaA I b pre a = quotaFast I b pre (toDom I.box a.toList) := by
  simp only [quotaA, quotaFast, quotaValA, quotaVal, forcedA_eq h, overlapA_eq h]
  rfl

/-- The masks of the 17 kinds, `2 ^ k` (compiled powers and shifts go through GMP). -/
def pows : List Nat := [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
  32768, 65536]

theorem pows_eq : pows = (List.range numKinds).map (2 ^ ·) := by decide

/-- `decided` against the table. -/
def decidedF (m : Nat) : Bool := pows.any (m == ·)

theorem decidedF_eq (m : Nat) : decidedF m = decided m := by
  simp only [decidedF, decided, pows_eq, List.any_map]
  rfl

/-- `maskKind` by the binary logarithm. -/
def maskKindF (m : Nat) : Block := if decidedF m then kindOf m.log2 else .air

theorem maskKindF_eq (m : Nat) : maskKindF m = maskKind m := by
  unfold maskKindF
  rw [decidedF_eq]
  cases hd : decided m with
  | false => rw [maskKind_undecided hd]; rfl
  | true =>
    simp only [ite_true]
    unfold maskKind
    cases hf : (List.range numKinds).find? (fun k => m == 2 ^ k) with
    | none =>
      exfalso
      rw [List.find?_eq_none] at hf
      obtain ⟨k, hk, he⟩ := List.any_eq_true.1 hd
      exact hf k hk he
    | some k =>
      have he := List.find?_some hf
      simp only [beq_iff_eq] at he
      simp only [he, Nat.log2_two_pow]

/-- `detOk` on an array. -/
def detOkA (b : Nat) (a : Array Nat) : Bool :=
  let F := forcedA a
  a.all fun m => decidedF m || (m.testBit 0 && decide (b ≤ F))

theorem detOkA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (b : Nat) :
    detOkA b a = detOk I b (toDom I.box a.toList) := by
  unfold detOkA detOk
  simp only [← forcedA_eq h, decidedF_eq]
  have := all_toDom (bx := I.box) (a := a.toList) (by simpa using h)
    (fun m => decided m || (m.testBit 0 && decide (b ≤ forcedA a)))
  rw [← Array.all_toList]
  exact this.symm

theorem kindsA_eq {bx : Box} {a : Array Nat} (h : a.size = bx.size) :
    a.map maskKindF = kindsArr bx (toDom bx a.toList) := by
  apply Array.ext (by simp [kindsArr, h])
  intro i h1 h2
  simp only [Array.size_map] at h1
  simp only [Array.getElem_map, kindsArr, Array.getElem_ofFn, toDom, maskKindF_eq]
  rw [h] at h1
  rw [if_pos (contains_posOf h1), cellIdx_posOf h1, Array.getElem!_toList, getElem!_pos a i (by omega)]

/-! ### Box arrays read by matching on `Int.ofNat`

`arrWorld`/`arrState` test `Box.contains` (six `Int` comparisons) and compute
`cellIdx` (`Int.toNat`) at every lookup. The twins match the coordinates against
`Int.ofNat` once; they are the same functions (`arrWorldF_eq`, `arrStateF_eq`). -/

/-- The box index of `p`, if `p` is in the box. Encoded as index + 1 (0 = outside). -/
def idxF (bx : Box) (p : Pos) : Nat :=
  match p.x, p.y, p.z with
  | .ofNat x, .ofNat y, .ofNat z =>
    if x < bx.sx && y < bx.sy && z < bx.sz then (x * bx.sy + y) * bx.sz + z + 1 else 0
  | _, _, _ => 0

theorem idxF_spec (bx : Box) (p : Pos) :
    idxF bx p = if bx.contains p then cellIdx bx p + 1 else 0 := by
  obtain ⟨x, y, z⟩ := p
  rcases x with x | x <;> rcases y with y | y <;> rcases z with z | z <;>
    simp [idxF, Box.contains, cellIdx, Int.negSucc_not_nonneg] <;>
    by_cases h1 : x < bx.sx <;> by_cases h2 : y < bx.sy <;> by_cases h3 : z < bx.sz <;>
    simp [h1, h2, h3]

def arrWorldF (bx : Box) (ks : Array Block) : World := fun p =>
  match idxF bx p with
  | 0 => .air
  | i + 1 => ks.getD i .air

theorem arrWorldF_eq (bx : Box) (ks : Array Block) : arrWorldF bx ks = arrWorld bx ks := by
  funext p
  simp only [arrWorldF, arrWorld, idxF_spec]
  cases bx.contains p <;> rfl

def arrStateF (bx : Box) (lit : Array Bool) (lvl : Array Nat) : State :=
  ⟨fun p => match idxF bx p with
    | 0 => false
    | i + 1 => lit[i]!,
   fun p => match idxF bx p with
    | 0 => 0
    | i + 1 => lvl[i]!⟩

theorem arrStateF_eq (bx : Box) (lit : Array Bool) (lvl : Array Nat) :
    arrStateF bx lit lvl = arrState bx lit lvl := by
  simp only [arrStateF, arrState, idxF_spec]
  congr 1 <;> funext p <;> cases bx.contains p <;> rfl

def hintStateF (bx : Box) (w : World) (h : Hint) : State :=
  arrStateF bx (Array.ofFn (n := bx.size) fun i => h.1.testBit i) (hintLevels bx w h.2)

def candidateF (bx : Box) (w : World) (hints : List Hint) (j : Nat) (inp : Pos → Bool) : State :=
  match hints[j]? with
  | some h => hintStateF bx w h
  | none => simulate bx w inp

theorem candidateF_eq (bx : Box) (w : World) (hints : List Hint) (j : Nat) (inp : Pos → Bool) :
    candidateF bx w hints j inp = candidate bx w hints j inp := by
  simp only [candidateF, candidate, hintStateF, hintState, arrStateF_eq]
  rfl

/-! ### The world refutation with precomputed cells and case count

`worldRefuted` rebuilds `Box.cells` in every `settledOn`, `switches` and output pass
and computes `2 ^ I.n` (through GMP) in every `missesAt`. The twins take both as
arguments; with `cells = I.box.cells` and `N = 2 ^ I.n` they are the same functions
(`worldRefutedF_eq`, by unfolding). -/

def switchesF (cells : List Pos) (w : World) : List Pos := cells.filter fun p => switchB (w p)

def levResF (cells : List Pos) (I : Instance) (w : World) (L : List Pos) (hints : List Hint) :
    List (List Bool × State × Bool) :=
  (boolVecs L.length).zipIdx.map fun (v, j) =>
    let s := candidateF I.box w hints j (lk L v false)
    (v, s, settledOn w s (lk L v false) cells)

def missesAtF (N : Nat) (w : World) (res : List (List Bool × State × Bool)) (σ : List Nat)
    (f : Nat → Bool) (o : Pos) : Bool :=
  (List.range N).any fun x =>
    let v := σ.map fun k => x.testBit k
    res.any fun r => r.1 == v && r.2.2 && (obsAt w o r.2.1 != f x)

def sigmaRefutedF (cells : List Pos) (N : Nat) (I : Instance) (w : World)
    (res : List (List Bool × State × Bool)) (σ : List Nat) : Bool :=
  (I.outs.any fun f => cells.all fun o => !outB (w o) || missesAtF N w res σ f o) ||
    (List.range N).any fun x =>
      noSettled I.box w (lk (switchesF cells w) (σ.map fun k => x.testBit k) false)

def worldRefutedF (cells : List Pos) (N : Nat) (I : Instance) (w : World) (hints : List Hint) : Bool :=
  let L := switchesF cells w
  L.length != I.n ||
    let res := levResF cells I w L hints
    (tuples I.n L.length).all (sigmaRefutedF cells N I w res)

theorem worldRefutedF_eq (I : Instance) (w : World) (hints : List Hint) :
    worldRefutedF I.box.cells (2 ^ I.n) I w hints = worldRefuted I w hints := by
  simp only [worldRefutedF, worldRefuted, levResF, levRes, candidateF_eq]
  rfl

/-- **The semantic leaf on an array** (`semOk` with array counting, precomputed cells). -/
def semA (I : Instance) (cells : List Pos) (N : Nat) (b : Nat) (hints : List Hint) (a : Array Nat) : Bool :=
  detOkA b a && worldRefutedF cells N I (arrWorldF I.box (a.map maskKindF)) hints

theorem semA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (b : Nat) (hints : List Hint) :
    semA I I.box.cells (2 ^ I.n) b hints a = semOk I b hints (toDom I.box a.toList) := by
  simp only [semA, semOk, detOkA_eq h, kindsA_eq h, worldRefutedF_eq, arrWorldF_eq]

/-! ## The checker -/

/-- Narrow cell `k` of an array to `m`. -/
def narrowA (a : Array Nat) (k m : Nat) : Array Nat := a.set! k (a[k]! &&& m)

theorem narrowA_toList (a : Array Nat) (k m : Nat) : (narrowA a k m).toList = narrow a.toList k m := by
  simp only [narrowA, narrow, Array.set!_eq_setIfInBounds, Array.toList_setIfInBounds,
    Array.getElem!_toList]

theorem narrowA_size (a : Array Nat) (k m : Nat) : (narrowA a k m).size = a.size := by
  simp [narrowA]

/--
One tree, from the array assignment `a`. `L` is the whole lemma table; a reference
`ref j`/`mref j` is accepted only for `j < lim`. Above depth `par` a split checks its
`no` side in a `Task`.
-/
def chk (qp : @& Nat × Nat × Nat) (L : @& Array (List Nat)) (lim : @& Nat) (I : @& Instance)
    (cells : @& List Pos) (N : @& Nat) (b : @& Nat) : Nat → Array Nat → @& T3 → Bool
  | _, a, .leaf t => checkL props I b a.toList t
  | _, a, .quota fuel =>
    if fuel == qp.1 then quotaA I b qp.2 a else quotaOk I b fuel (toDom I.box a.toList)
  | _, a, .sem hints => semA I cells N b hints a
  | par, a, .fix t =>
    let r := propagateA I.box.sx I.box.sy I.box.sz a (fixFuel a.size)
    r.1 || chk qp L lim I cells N b par r.2 t
  | par, a, .split p m yes no =>
    I.box.contains p &&
      let k := cellIdx I.box p
      match par with
      | 0 => chk qp L lim I cells N b 0 (narrowA a k m) yes && chk qp L lim I cells N b 0 (narrowA a k (allKinds ^^^ m)) no
      | par + 1 =>
        let tn := Task.spawn fun _ => chk qp L lim I cells N b par (narrowA a k (allKinds ^^^ m)) no
        chk qp L lim I cells N b par (narrowA a k m) yes && tn.get
  | _, a, .ref i =>
    decide (i < lim) &&
      match L[i]? with
      | some c => subL a.toList c
      | none => false
  | _, a, .mref i =>
    decide (i < lim) &&
      match L[i]? with
      | some c => subL (mirrorList I.box a.toList) c
      | none => false

/-- A fresh copy of the instance (equal to it). Each task works on its own copy, so
that threads do not contend on the reference count of one shared object. -/
def cpI (I : Instance) (i : Nat) : Instance :=
  ⟨⟨I.box.sx + i - i, I.box.sy + i - i, I.box.sz + i - i⟩, I.n + i - i, I.outs.map fun f x => f x⟩

theorem cpI_eq (I : Instance) (i : Nat) : cpI I i = I := by
  obtain ⟨⟨sx, sy, sz⟩, n, outs⟩ := I
  simp [cpI]

/-- A fresh copy of the quota parameters. -/
def cpQ (qp : Nat × Nat × Nat) (i : Nat) : Nat × Nat × Nat := (qp.1 + i - i, qp.2.1 + i - i, qp.2.2 + i - i)

theorem cpQ_eq (qp : Nat × Nat × Nat) (i : Nat) : cpQ qp i = qp := by simp [cpQ]

/-- Lemma `i` of the table checks (against the lemmas before it). -/
def lemmaOk (qp : @& Nat × Nat × Nat) (L : @& Array (List Nat)) (I : @& Instance) (b : @& Nat)
    (lemmas : @& Array (List Nat × T3)) (i : Nat) : Bool :=
  match lemmas[i]? with
  | some (c, t) =>
    let I' := cpI I i
    c.length == I.box.size && chk (cpQ qp i) L i I' I'.box.cells (2 ^ I'.n) b 0 c.toArray t
  | none => false

/--
**The fast checker.** The lemmas in `threads + 1` `Task`s, then the root tree with
`par` levels of parallel splits.
-/
def checkFast (I : Instance) (b : Nat) (lemmas : Array (List Nat × T3)) (root : T3)
    (threads par : Nat) : Bool :=
  let qp := (quotaFuel, quotaPre I quotaFuel)
  let L := lemmas.map (·.1)
  parAll threads (List.range lemmas.size) (lemmaOk qp L I b lemmas) &&
    chk qp L L.size I I.box.cells (2 ^ I.n) b par (baseList I.box).toArray root

section Sound

variable {I : Instance} {b : Nat}

theorem chk_sound {qp : Nat × Nat × Nat} (hqp : qp.2 = quotaPre I qp.1) {L : Array (List Nat)}
    {cells : List Pos} {N : Nat} (hc : cells = I.box.cells) (hN : N = 2 ^ I.n)
    {lim : Nat} (hL : ∀ i < lim, ∀ c, L[i]? = some c → Refuted I b c)
    {w : World} (hreal : Realizes I w) (hb : blocks w I.box.cells ≤ b) :
    ∀ (t : T3) (par : Nat) (a : Array Nat), chk qp L lim I cells N b par a t = true →
      ExtA I.box a.toList w → a.size = I.box.size → False := by
  intro t
  induction t with
  | leaf t =>
    intro par a h hext hlen
    exact checkL_sound hreal hb t a.toList h hext (by simpa using hlen)
  | quota fuel =>
    intro par a h hext hlen
    have hlen' : a.toList.length = I.box.size := by simpa using hlen
    simp only [chk] at h
    split at h
    · rename_i hf
      simp only [beq_iff_eq] at hf
      rw [quotaA_eq hlen, hqp, ← hf, quotaFast_eq] at h
      have := quota_sound hreal (ext_toDom hreal hext hlen') h
      omega
    · have := quota_sound hreal (ext_toDom hreal hext hlen') h
      omega
  | sem hints =>
    intro par a h hext hlen
    simp only [chk] at h
    rw [hc, hN, semA_eq hlen] at h
    exact semOk_sound hreal hb (ext_toDom hreal hext (by simpa using hlen)) h
  | fix t ih =>
    intro par a h hext hlen
    have hlen' : a.toList.length = I.box.size := by simpa using hlen
    obtain ⟨hd, he, hl⟩ := propagate_sound hreal hext hlen' (fixFuel a.size)
    obtain ⟨e1, e2⟩ := propagateA_eq (sx := I.box.sx) (sy := I.box.sy) (sz := I.box.sz) a (fixFuel a.size)
    simp only [chk, e1, hd, Bool.false_or] at h
    refine ih par _ h (by rw [e2]; exact he) ?_
    rw [← Array.length_toList, e2]; exact hl
  | split p m yes no ihy ihn =>
    intro par a h hext hlen
    have hlen' : a.toList.length = I.box.size := by simpa using hlen
    have hy : ∀ q, chk qp L lim I cells N b q (narrowA a (cellIdx I.box p) m) yes = true →
        I.box.contains p = true → m.testBit (kindIdx (w p)) = true → False := by
      intro q hq hp hm
      obtain ⟨he, hl⟩ := hext.narrow hlen' hp hm
      exact ihy q _ hq (by rw [narrowA_toList]; exact he) (by rw [narrowA_size]; exact hlen)
    have hn : ∀ q, chk qp L lim I cells N b q (narrowA a (cellIdx I.box p) (allKinds ^^^ m)) no = true →
        I.box.contains p = true → m.testBit (kindIdx (w p)) = false → False := by
      intro q hq hp hm
      have hm' : (allKinds ^^^ m).testBit (kindIdx (w p)) = true := by
        simp [Nat.testBit_xor, allKinds_testBit, hm]
      obtain ⟨he, hl⟩ := hext.narrow hlen' hp hm'
      exact ihn q _ hq (by rw [narrowA_toList]; exact he) (by rw [narrowA_size]; exact hlen)
    cases par with
    | zero =>
      simp only [chk, Bool.and_eq_true] at h
      obtain ⟨hp, h1, h2⟩ := h
      cases hm : m.testBit (kindIdx (w p))
      · exact hn 0 h2 hp hm
      · exact hy 0 h1 hp hm
    | succ q =>
      simp only [chk, Bool.and_eq_true, Task.spawn] at h
      obtain ⟨hp, h1, h2⟩ := h
      cases hm : m.testBit (kindIdx (w p))
      · exact hn q h2 hp hm
      · exact hy q h1 hp hm
  | ref i =>
    intro par a h hext _
    simp only [chk, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨hi, h⟩ := h
    cases hc : L[i]? with
    | none => rw [hc] at h; cases h
    | some c =>
      rw [hc] at h
      exact hL i hi c hc w hreal hb (hext.sub h)
  | mref i =>
    intro par a h hext hlen
    simp only [chk, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨hi, h⟩ := h
    cases hc : L[i]? with
    | none => rw [hc] at h; cases h
    | some c =>
      rw [hc] at h
      exact hL i hi c hc _ (realizes_mirror hreal) (by rw [blocks_mirror]; exact hb)
        ((hext.mirror (by simpa using hlen)).sub h)

/-- Every lemma of an accepted table is refuted (strong induction on its index). -/
theorem lemmas_refuted {qp : Nat × Nat × Nat} (hqp : qp.2 = quotaPre I qp.1)
    {lemmas : Array (List Nat × T3)}
    (h : ∀ i < lemmas.size, lemmaOk qp (lemmas.map Prod.fst) I b lemmas i = true) :
    ∀ n : Nat, ∀ i < n, ∀ c, (lemmas.map Prod.fst)[i]? = some c → Refuted I b c := by
  intro n
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    intro i hi c hc
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
    · exact ih i hi c hc
    · rw [Array.getElem?_map] at hc
      cases he : lemmas[i]? with
      | none => rw [he] at hc; cases hc
      | some e =>
        rw [he] at hc
        simp only [Option.map_some, Option.some.injEq] at hc
        subst hc
        have hi' : i < lemmas.size := (Array.getElem?_eq_some_iff.1 he).1
        have hok := h i hi'
        unfold lemmaOk at hok
        rw [he, cpQ_eq, cpI_eq] at hok
        obtain ⟨c, t⟩ := e
        simp only [Bool.and_eq_true, beq_iff_eq] at hok
        intro w hreal hb hext
        exact chk_sound hqp rfl rfl ih hreal hb t 0 c.toArray hok.2 (by simpa using hext) (by simpa using hok.1)

/--
**Soundness of the fast checker.** An accepted certificate shows that no layout
realizing `I` has at most `b` blocks.
-/
theorem checkFast_sound {lemmas : Array (List Nat × T3)} {root : T3} {threads par : Nat}
    (h : checkFast I b lemmas root threads par = true) : NoLayoutWithin I b := by
  rintro ⟨w, hreal, hb⟩
  unfold checkFast at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨hl, hr⟩ := h
  have hall := parAll_sound hl
  have hlem := lemmas_refuted (I := I) (b := b) rfl (lemmas := lemmas)
    (fun i hi => hall i (List.mem_range.2 hi)) (lemmas.map Prod.fst).size
  exact chk_sound rfl rfl rfl hlem hreal hb root par _ hr (by simpa using extA_base)
    (by simp [baseList])

end Sound

end RedstoneFormal.Search.Fast
