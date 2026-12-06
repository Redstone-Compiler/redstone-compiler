import ExactCore
import RedstoneFormal.SearchCheckS1

/-!
# Rust `exact_core` propagation = the Lean twin `Search.Core`

Track S1 (`docs/exact_core_aeneas.md`). `ExactCore.lean` is the Lean code Aeneas
generates from `crates/exact-core`. This file proves that its propagation
functions compute exactly the functions of `formal/RedstoneFormal/SearchCore.lean`
(on `.val` of the scalars and of the vector entries), never fail (no panic,
overflow or out-of-range index) and terminate, under the size hypotheses
`i < sx·sy·sz = masks.length ≤ usize::MAX`. With `Search.Core.propagate_sound`
this makes the Rust propagation sound: it never removes a kind that a layout
realizing the instance and extending the assignment uses (`rust_propagate_sound`).
-/

open Aeneas Aeneas.Std Result exact_core

namespace RedstoneAeneas.ExactCoreBridge

open RedstoneFormal.Search

/-- Values of a list of `u32`. -/
def vals (l : List U32) : List Nat := l.map (·.val)

@[step]
theorem neighbor_spec' (sx sy sz i : Usize) (dir : U32)
    (hi : i.val < sx.val * sy.val * sz.val) (hB : sx.val * sy.val * sz.val ≤ Usize.max) :
    neighbor sx sy sz i dir ⦃ r => r.map (·.val) = Core.neighbor sx.val sy.val sz.val i.val dir.val ⦄ := by
  have hb := Core.neighbor_spec (bx := ⟨sx.val, sy.val, sz.val⟩) (i := i.val) (dir := dir.val) hi
  have hsx : 0 < sx.val := by
    rcases Nat.eq_zero_or_pos sx.val with h | h
    · rw [h] at hi; simp at hi
    · exact h
  have hP : sy.val * sz.val ≤ Usize.max := by
    have : sy.val * sz.val ≤ sx.val * sy.val * sz.val := by
      rw [Nat.mul_assoc]; exact Nat.le_mul_of_pos_left _ hsx
    omega
  have hP0 : 0 < sy.val * sz.val := by
    rcases Nat.eq_zero_or_pos (sy.val * sz.val) with h | h
    · rw [Nat.mul_assoc, h] at hi; simp at hi
    · exact h
  have hsz0 : 0 < sz.val := Nat.pos_of_mul_pos_left hP0
  unfold neighbor
  step as ⟨plane, hplane⟩
  step as ⟨x, hx⟩
  step as ⟨i1, hi1⟩
  step as ⟨y, hy⟩
  step as ⟨z, hz⟩
  have hxv : x.val = i.val / (sy.val * sz.val) := by rw [hx, hplane]
  have hyv : y.val = i.val / sz.val % sy.val := by rw [hy, hi1]
  simp only [Box.size] at hb
  have hxi : x.val ≤ i.val := by rw [hxv]; exact Nat.div_le_self _ _
  have hsy0 : 0 < sy.val := Nat.pos_of_mul_pos_right hP0
  have hyb : y.val < sy.val := by rw [hyv]; exact Nat.mod_lt _ hsy0
  have hzb : z.val < sz.val := by rw [hz]; exact Nat.mod_lt _ hsz0
  have hsyP : sy.val ≤ sy.val * sz.val := Nat.le_mul_of_pos_right _ hsz0
  have hszP : sz.val ≤ sy.val * sz.val := Nat.le_mul_of_pos_left _ hsy0
  have hE : dir = EAST ↔ dir.val = 0 := by unfold EAST; constructor <;> intro h <;> [simp [h]; scalar_tac]
  have hW : dir = WEST ↔ dir.val = 1 := by unfold WEST; constructor <;> intro h <;> [simp [h]; scalar_tac]
  have hS : dir = SOUTH ↔ dir.val = 2 := by unfold SOUTH; constructor <;> intro h <;> [simp [h]; scalar_tac]
  have hN : dir = NORTH ↔ dir.val = 3 := by unfold NORTH; constructor <;> intro h <;> [simp [h]; scalar_tac]
  have hU : dir = UP ↔ dir.val = 4 := by unfold UP; constructor <;> intro h <;> [simp [h]; scalar_tac]
  have hcore : Core.neighbor sx.val sy.val sz.val i.val dir.val =
      if dir.val = 0 then (if x.val + 1 < sx.val then some (i.val + sy.val * sz.val) else none)
      else if dir.val = 1 then (if x.val > 0 then some (i.val - sy.val * sz.val) else none)
      else if dir.val = 2 then (if y.val > 0 then some (i.val - sz.val) else none)
      else if dir.val = 3 then (if y.val + 1 < sy.val then some (i.val + sz.val) else none)
      else if dir.val = 4 then (if z.val + 1 < sz.val then some (i.val + 1) else none)
      else (if z.val > 0 then some (i.val - 1) else none) := by
    simp only [Core.neighbor, hxv, hyv, hz]
  rw [hcore] at hb ⊢
  by_cases h0 : dir.val = 0
  · rw [ite_eq_left_of_eq_true _ _ (eq_true (hE.2 h0))]
    simp only [h0, ite_true] at hb ⊢
    step as ⟨i2, hi2⟩
    split
    · have hlt : x.val + 1 < sx.val := by scalar_tac
      simp only [hlt, ite_true] at hb ⊢
      step as ⟨i3, hi3⟩
      simp [hi3, hplane]
    · have hlt : ¬ x.val + 1 < sx.val := by scalar_tac
      simp [hlt]
  rw [ite_eq_right_of_eq_false _ _ (eq_false (fun h => h0 (hE.1 h)))]
  simp only [h0, ite_false] at hb ⊢
  by_cases h1 : dir.val = 1
  · rw [ite_eq_left_of_eq_true _ _ (eq_true (hW.2 h1))]
    simp only [h1, ite_true] at hb ⊢
    split
    · have hlt : x.val > 0 := by scalar_tac
      simp only [hlt, ite_true] at hb ⊢
      have : sy.val * sz.val ≤ i.val := by
        rw [hxv] at hlt
        calc sy.val * sz.val = 1 * (sy.val * sz.val) := (Nat.one_mul _).symm
          _ ≤ i.val / (sy.val * sz.val) * (sy.val * sz.val) := Nat.mul_le_mul_right _ hlt
          _ ≤ i.val := Nat.div_mul_le_self _ _
      step as ⟨i3, hi3⟩
      simp [hi3, hplane]
    · have hlt : ¬ x.val > 0 := by scalar_tac
      simp [hlt]
  rw [ite_eq_right_of_eq_false _ _ (eq_false (fun h => h1 (hW.1 h)))]
  simp only [h1, ite_false] at hb ⊢
  by_cases h2 : dir.val = 2
  · rw [ite_eq_left_of_eq_true _ _ (eq_true (hS.2 h2))]
    simp only [h2, ite_true] at hb ⊢
    split
    · have hlt : y.val > 0 := by scalar_tac
      simp only [hlt, ite_true] at hb ⊢
      have : sz.val ≤ i.val := by
        have h1 : 1 ≤ i.val / sz.val := by
          rw [hyv] at hlt
          rcases Nat.eq_zero_or_pos (i.val / sz.val) with h | h
          · rw [h] at hlt; simp at hlt
          · exact h
        have := (Nat.le_div_iff_mul_le hsz0).1 h1
        omega
      step as ⟨i3, hi3⟩
      simp [hi3]
    · have hlt : ¬ y.val > 0 := by scalar_tac
      simp [hlt]
  rw [ite_eq_right_of_eq_false _ _ (eq_false (fun h => h2 (hS.1 h)))]
  simp only [h2, ite_false] at hb ⊢
  by_cases h3 : dir.val = 3
  · rw [ite_eq_left_of_eq_true _ _ (eq_true (hN.2 h3))]
    simp only [h3, ite_true] at hb ⊢
    step as ⟨i2, hi2⟩
    split
    · have hlt : y.val + 1 < sy.val := by scalar_tac
      simp only [hlt, ite_true] at hb ⊢
      step as ⟨i3, hi3⟩
      simp [hi3]
    · have hlt : ¬ y.val + 1 < sy.val := by scalar_tac
      simp [hlt]
  rw [ite_eq_right_of_eq_false _ _ (eq_false (fun h => h3 (hN.1 h)))]
  simp only [h3, ite_false] at hb ⊢
  by_cases h4 : dir.val = 4
  · rw [ite_eq_left_of_eq_true _ _ (eq_true (hU.2 h4))]
    simp only [h4, ite_true] at hb ⊢
    step as ⟨i2, hi2⟩
    split
    · have hlt : z.val + 1 < sz.val := by scalar_tac
      simp only [hlt, ite_true] at hb ⊢
      step as ⟨i3, hi3⟩
      simp [hi3]
    · have hlt : ¬ z.val + 1 < sz.val := by scalar_tac
      simp [hlt]
  rw [ite_eq_right_of_eq_false _ _ (eq_false (fun h => h4 (hU.1 h)))]
  simp only [h4, ite_false] at hb ⊢
  split
  · have hlt : z.val > 0 := by scalar_tac
    simp only [hlt, ite_true] at hb ⊢
    have : 1 ≤ i.val := by
      rw [hz] at hlt
      rcases Nat.eq_zero_or_pos i.val with h | h
      · rw [h] at hlt; simp at hlt
      · exact h
    step*
    simp [*]
  · have hlt : ¬ z.val > 0 := by scalar_tac
    simp [hlt]

/-! ## Lists of masks -/

@[simp] theorem deref_val (v : alloc.vec.Vec U32) : (alloc.vec.Vec.deref v).val = v.val := by
  unfold alloc.vec.Vec.deref; exact Slice.from_val _ _

@[simp] theorem vals_length (l : List U32) : (vals l).length = l.length := by simp [vals]

theorem vals_getElem! (l : List U32) (j : Nat) : (vals l)[j]! = (l[j]!).val := by
  simp only [vals, List.getElem!_eq_getElem?_getD, List.getElem?_map]
  cases l[j]? <;> simp [UScalar.default_val]

theorem vals_getElem (l : List U32) (j : Nat) (h : j < l.length) : (vals l)[j]! = (l[j]'h).val := by
  rw [vals_getElem!, getElem!_pos l j h]

theorem vals_set (l : List U32) (j : Nat) (x : U32) : vals (l.set j x) = (vals l).set j x.val := by
  simp [vals, List.map_set]

/-- The neighbor of an in-box cell is in the box. -/
theorem neighbor_lt {sx sy sz i dir j : Nat} (hi : i < sx * sy * sz)
    (h : Core.neighbor sx sy sz i dir = some j) : j < sx * sy * sz := by
  have hb := Core.neighbor_spec (bx := ⟨sx, sy, sz⟩) (i := i) (dir := dir) hi
  simp only [h, Box.size] at hb
  exact hb.1

/-! ## Constants and small functions -/

@[simp] theorem SOLID_val : SOLID.val = 2 := by unfold SOLID; rfl
@[simp] theorem NEED_DOWN_val : NEED_DOWN.val = Core.NEED_DOWN := by unfold NEED_DOWN; rfl
@[simp] theorem CHANGED_val : CHANGED.val = Core.CHANGED := by unfold CHANGED; rfl
@[simp] theorem DEAD_val : DEAD.val = Core.DEAD := by unfold DEAD; rfl
@[simp] theorem EAST_val : EAST.val = 0 := by unfold EAST; rfl
@[simp] theorem WEST_val : WEST.val = 1 := by unfold WEST; rfl
@[simp] theorem SOUTH_val : SOUTH.val = 2 := by unfold SOUTH; rfl
@[simp] theorem NORTH_val : NORTH.val = 3 := by unfold NORTH; rfl
@[simp] theorem DOWN_val : DOWN.val = 5 := by unfold DOWN; rfl

@[step]
theorem ALL_spec : ALL ⦃ a => a.val = allKinds ⦄ := by
  unfold ALL NUM_KINDS
  step*
  rw [a_post, i_post]; simp [allKinds, numKinds, U32.size, U32.numBits]

@[step]
theorem need_wall_spec (d : U32) (hd : d.val < 4) : need_wall d ⦃ r => r.val = Core.needWall d.val ⦄ := by
  unfold need_wall
  step*
  simp only [UScalar.val_or, i1_post, i3_post, i_post, i2_post, Core.needWall]
  generalize d.val = k at hd
  rcases k with _ | _ | _ | _ | k
  all_goals first | omega | simp [U32.size, U32.numBits]

@[step]
theorem only_spec (m need : U32) : «only» m need ⦃ b => b = Core.only m.val need.val ⦄ := by
  unfold «only»
  step*
  have h : i2.val = m.val &&& (allKinds ^^^ need.val) := by
    rw [i2_post, UScalar.val_and, i1_post, UScalar.val_xor, «RedstoneFormal.Search.allKinds_post»]
  rw [Bool.eq_iff_iff]
  simp only [decide_eq_true_eq, Core.only, beq_iff_eq, UScalar.eq_equiv, ← h]
  rfl

@[step]
theorem allows_solid_spec (sx sy sz : Usize) (masks : Slice U32) (i : Usize) (dir : U32)
    (hi : i.val < sx.val * sy.val * sz.val) (hB : sx.val * sy.val * sz.val ≤ Usize.max)
    (hlen : masks.length = sx.val * sy.val * sz.val) :
    allows_solid sx sy sz masks i dir ⦃ b =>
      b = Core.allowsSolid sx.val sy.val sz.val (vals masks.val) i.val dir.val ⦄ := by
  unfold allows_solid
  step as ⟨o, ho⟩
  unfold Core.allowsSolid
  rw [← ho]
  cases o with
  | none => simp
  | some j =>
    have hj := neighbor_lt hi ho.symm
    simp only
    step*
    show (i2 != 0#u32) = ((vals masks.val)[j.val]! &&& Core.SOLID != 0)
    rw [vals_getElem! masks.val j.val, getElem!_pos masks.val j.val (by simpa [hlen] using hj),
      ← i1_post]
    have h : i2.val = i1.val &&& 2 := by rw [i2_post, UScalar.val_and, SOLID_val]
    rw [Bool.eq_iff_iff]
    simp only [bne_iff_ne, ne_eq, UScalar.eq_equiv, ← h, Core.SOLID]
    rfl

/-! ## Pruning and forcing -/

section Box

variable (sx sy sz : Usize) (i : Usize)
  (hi : i.val < sx.val * sy.val * sz.val) (hB : sx.val * sy.val * sz.val ≤ Usize.max)
include hi hB

@[step]
theorem prune_support_spec (masks : Slice U32) (hlen : masks.length = sx.val * sy.val * sz.val) :
    prune_support sx sy sz masks i ⦃ m =>
      m.val = Core.pruneSupport sx.val sy.val sz.val (vals masks.val) i.val ⦄ := by
  unfold prune_support
  step as ⟨m, hm⟩
  step with allows_solid_spec sx sy sz masks i DOWN hi hB hlen as ⟨b, hb⟩
  unfold Core.pruneSupport
  rw [DOWN_val] at hb
  rw [← hb, vals_getElem _ _ (by simpa [hlen] using hi), ← hm]
  split
  · simp [*]
  · step*
    rw [UScalar.val_and, i2_post, UScalar.val_xor, «RedstoneFormal.Search.allKinds_post», NEED_DOWN_val]

omit hi hB in
theorem wall_block (m : U32) (b : Bool) (d : U32) (hd : d.val < 4) :
    (if b then ok m else do
      let i1 ← need_wall d
      let i2 ← ALL
      let i3 ← lift (i2 ^^^ i1)
      ok (m &&& i3)) ⦃ r =>
      r.val = if b then m.val else m.val &&& (allKinds ^^^ Core.needWall d.val) ⦄ := by
  split
  · simp [*]
  · step*

@[step]
theorem prune_attach_spec (masks : Slice U32) (hlen : masks.length = sx.val * sy.val * sz.val) :
    prune_attach sx sy sz masks i ⦃ m =>
      m.val = Core.pruneAttach sx.val sy.val sz.val (vals masks.val) i.val ⦄ := by
  unfold prune_attach
  step as ⟨m, hm⟩
  have hm' : (vals masks.val)[i.val]! = m.val := by
    rw [vals_getElem _ _ (by simpa [hlen] using hi), ← hm]
  unfold Core.pruneAttach Core.pruneWall
  rw [hm']
  step with allows_solid_spec sx sy sz masks i EAST hi hB hlen as ⟨b0, hb0⟩
  step with wall_block m b0 EAST (by simp) as ⟨m1, hm1⟩
  step with allows_solid_spec sx sy sz masks i WEST hi hB hlen as ⟨b1, hb1⟩
  step with wall_block m1 b1 WEST (by simp) as ⟨m2, hm2⟩
  step with allows_solid_spec sx sy sz masks i SOUTH hi hB hlen as ⟨b2, hb2⟩
  step with wall_block m2 b2 SOUTH (by simp) as ⟨m3, hm3⟩
  step with allows_solid_spec sx sy sz masks i NORTH hi hB hlen as ⟨b3, hb3⟩
  step with wall_block m3 b3 NORTH (by simp) as ⟨m4, hm4⟩
  simp only [EAST_val, WEST_val, SOUTH_val, NORTH_val] at *
  rw [hm4, hm3, hm2, hm1, hb0, hb1, hb2, hb3]

@[step]
theorem force_toward_spec (masks : alloc.vec.Vec U32) (dir : U32)
    (hlen : masks.length = sx.val * sy.val * sz.val) :
    force_toward sx sy sz masks i dir ⦃ st v =>
      st.val = (Core.forceToward sx.val sy.val sz.val (vals masks.val) i.val dir.val).1 ∧
      vals v.val = (Core.forceToward sx.val sy.val sz.val (vals masks.val) i.val dir.val).2 ⦄ := by
  unfold force_toward Core.forceToward
  step as ⟨o, ho⟩
  cases o with
  | none =>
    rw [← ho]
    simp
  | some j =>
    have ho' : Core.neighbor sx.val sy.val sz.val i.val dir.val = some j.val := by rw [← ho]; rfl
    have hj := neighbor_lt hi ho'
    have hjl : j.val < masks.val.length := by simpa [hlen] using hj
    rw [ho']
    simp only
    rw [vals_getElem _ _ hjl]
    step*
    all_goals simp_all [vals_set, UScalar.eq_equiv, Core.SOLID, Core.CHANGED, bne_iff_ne]

omit hi hB in
theorem forceToward_length (a : List Nat) (dir : Nat) :
    (Core.forceToward sx.val sy.val sz.val a i.val dir).2.length = a.length := by
  unfold Core.forceToward
  split
  · rfl
  · split <;> simp

omit hi hB in
theorem forceIf_length (c : Bool) (dir : Nat) (sa : Nat × List Nat) :
    (Core.forceIf sx.val sy.val sz.val c i.val dir sa).2.length = sa.2.length := by
  unfold Core.forceIf
  split
  · exact forceToward_length sx sy sz i _ _
  · rfl

/-- One forcing block of `sweep_cell` (all but the last). -/
theorem force_block (masks : alloc.vec.Vec U32) (st : U32) (c : Bool) (dir : U32)
    (hlen : masks.length = sx.val * sy.val * sz.val) :
    (if c then do
      let (i3, masks3) ← force_toward sx sy sz masks i dir
      let st3 ← lift (st ||| i3)
      ok (masks3, st3)
    else ok (masks, st)) ⦃ v st' =>
      st'.val = (Core.forceIf sx.val sy.val sz.val c i.val dir.val (st.val, vals masks.val)).1 ∧
      vals v.val = (Core.forceIf sx.val sy.val sz.val c i.val dir.val (st.val, vals masks.val)).2 ⦄ := by
  split
  · rename_i hc
    step with force_toward_spec sx sy sz i hi hB masks dir hlen as ⟨r, v, h1, h2⟩
    simp only [Core.forceIf, hc, ite_true]
    step*
  · rename_i hc
    simp [Core.forceIf, hc]

omit hB in
theorem first_block (masks : alloc.vec.Vec U32) (m1 m0 : U32)
    (hlen : masks.length = sx.val * sy.val * sz.val) :
    (if m1 != m0 then do
      let (_, index_mut_back) ← masks.index_mut_usize i
      let masks2 := index_mut_back m1
      ok (masks2, CHANGED)
    else ok (masks, 0#u32)) ⦃ v st =>
      st.val = (if m1.val != m0.val then (Core.CHANGED, (vals masks.val).set i.val m1.val)
        else (0, vals masks.val)).1 ∧
      vals v.val = (if m1.val != m0.val then (Core.CHANGED, (vals masks.val).set i.val m1.val)
        else (0, vals masks.val)).2 ⦄ := by
  have hil : i.val < masks.length := by rw [hlen]; exact hi
  split
  · rename_i hne
    have hne' : (m1.val != m0.val) = true := by simpa [UScalar.eq_equiv] using hne
    step*
    simp_all [vals_set]
  · rename_i hne
    have hne' : (m1.val != m0.val) = false := by simpa [UScalar.eq_equiv] using hne
    simp [hne']

omit hi hB in
theorem dead_block (m st : U32) :
    (if m = 0#u32 then ok (st ||| DEAD) else ok st) ⦃ r =>
      r.val = if m.val = 0 then st.val ||| Core.DEAD else st.val ⦄ := by
  split
  · rename_i h
    have : m.val = 0 := by simp [h]
    simp only [WP.spec_ok, this, ite_true, UScalar.val_or, DEAD_val]
  · rename_i h
    have : m.val ≠ 0 := by intro h'; exact h (UScalar.eq_equiv _ _ |>.mpr (by simpa using h'))
    simp [this]

/-- The last forcing block of `sweep_cell` (its result pair is `(st, masks)`). -/
theorem last_block (masks : alloc.vec.Vec U32) (st : U32) (c : Bool) (dir : U32)
    (hlen : masks.length = sx.val * sy.val * sz.val) :
    (if c then do
      let (i7, masks6) ← force_toward sx sy sz masks i dir
      let st6 ← lift (st ||| i7)
      ok (st6, masks6)
    else ok (st, masks)) ⦃ st' v =>
      st'.val = (Core.forceIf sx.val sy.val sz.val c i.val dir.val (st.val, vals masks.val)).1 ∧
      vals v.val = (Core.forceIf sx.val sy.val sz.val c i.val dir.val (st.val, vals masks.val)).2 ⦄ := by
  split
  · rename_i hc
    step with force_toward_spec sx sy sz i hi hB masks dir hlen as ⟨r, v, h1, h2⟩
    simp only [Core.forceIf, hc, ite_true]
    step*
  · rename_i hc
    simp [Core.forceIf, hc]

omit hi hB in
theorem vals_len_eq {v : alloc.vec.Vec U32} {l : List Nat} (h : vals v.val = l) :
    v.length = l.length := by
  rw [← h]; simp

@[step]
theorem sweep_cell_spec (masks : alloc.vec.Vec U32) (hlen : masks.length = sx.val * sy.val * sz.val) :
    sweep_cell sx sy sz masks i ⦃ st v =>
      st.val = (Core.sweepCell sx.val sy.val sz.val (vals masks.val) i.val).1 ∧
      vals v.val = (Core.sweepCell sx.val sy.val sz.val (vals masks.val) i.val).2 ⦄ := by
  have hil : i.val < masks.length := by rw [hlen]; exact hi
  unfold sweep_cell
  step as ⟨m0, hm0⟩
  step with prune_support_spec sx sy sz i hi hB (alloc.vec.Vec.deref masks) (by simp [hlen]) as ⟨a, ha⟩
  step with prune_attach_spec sx sy sz i hi hB (alloc.vec.Vec.deref masks) (by simp [hlen]) as ⟨b, hb⟩
  step as ⟨m1, hm1⟩
  step with first_block sx sy sz i hi masks m1 m0 hlen as ⟨masks1, st, h1, h2⟩
  -- the Core side, with the Rust values substituted
  have hm0' : (vals masks.val)[i.val]! = m0.val := by
    rw [vals_getElem _ _ hil]; simp [hm0]
  have hm1' : Core.pruneSupport sx.val sy.val sz.val (vals masks.val) i.val &&&
      Core.pruneAttach sx.val sy.val sz.val (vals masks.val) i.val = m1.val := by
    rw [hm1, UScalar.val_and, ha, hb]; simp
  simp only [Core.sweepCell, hm0', hm1']
  generalize hs0 : (if (m1.val != m0.val) = true then (Core.CHANGED, (vals masks.val).set i.val m1.val)
    else (0, vals masks.val)) = s0 at h1 h2 ⊢
  have hl1 : masks1.length = sx.val * sy.val * sz.val := by
    rw [vals_len_eq h2, ← hs0]; split <;> simp [hlen]
  step with dead_block m1 st as ⟨st1, hst1⟩
  have e1 : (st1.val, vals masks1.val) =
      (if m1.val = 0 then (s0.1 ||| Core.DEAD, s0.2) else s0) := by
    rw [hst1, h1, h2]; split <;> rfl
  rw [← e1]
  step with only_spec as ⟨c0, hc0⟩
  step with force_block sx sy sz i hi hB masks1 st1 c0 DOWN hl1 as ⟨masks2, st2, h21, h22⟩
  have hl2 : masks2.length = sx.val * sy.val * sz.val := by
    rw [vals_len_eq h22, forceIf_length]; simp [hl1]
  have e2 : ((st2.val, vals masks2.val) : Nat × List Nat) = _ := Prod.ext h21 h22
  rw [hc0, DOWN_val, NEED_DOWN_val] at e2
  rw [← e2]
  step with need_wall_spec EAST (by simp) as ⟨w1, hw1⟩
  step with only_spec as ⟨c1, hc1⟩
  step with force_block sx sy sz i hi hB masks2 st2 c1 EAST hl2 as ⟨masks3, st3, h31, h32⟩
  have hl3 : masks3.length = sx.val * sy.val * sz.val := by
    rw [vals_len_eq h32, forceIf_length]; simp [hl2]
  have e3 : ((st3.val, vals masks3.val) : Nat × List Nat) = _ := Prod.ext h31 h32
  rw [hc1, hw1, EAST_val] at e3
  rw [← e3]
  step with need_wall_spec WEST (by simp) as ⟨w2, hw2⟩
  step with only_spec as ⟨c2, hc2⟩
  step with force_block sx sy sz i hi hB masks3 st3 c2 WEST hl3 as ⟨masks4, st4, h41, h42⟩
  have hl4 : masks4.length = sx.val * sy.val * sz.val := by
    rw [vals_len_eq h42, forceIf_length]; simp [hl3]
  have e4 : ((st4.val, vals masks4.val) : Nat × List Nat) = _ := Prod.ext h41 h42
  rw [hc2, hw2, WEST_val] at e4
  rw [← e4]
  step with need_wall_spec SOUTH (by simp) as ⟨w3, hw3⟩
  step with only_spec as ⟨c3, hc3⟩
  step with force_block sx sy sz i hi hB masks4 st4 c3 SOUTH hl4 as ⟨masks5, st5, h51, h52⟩
  have hl5 : masks5.length = sx.val * sy.val * sz.val := by
    rw [vals_len_eq h52, forceIf_length]; simp [hl4]
  have e5 : ((st5.val, vals masks5.val) : Nat × List Nat) = _ := Prod.ext h51 h52
  rw [hc3, hw3, SOUTH_val] at e5
  rw [← e5]
  step with need_wall_spec NORTH (by simp) as ⟨w4, hw4⟩
  step with only_spec as ⟨c4, hc4⟩
  have := last_block sx sy sz i hi hB masks5 st5 c4 NORTH hl5
  rw [NORTH_val] at this hw4
  rw [hc4, hw4] at this ⊢
  exact this

end Box

/-! ## The loops: `sweep` and `propagate` -/

theorem core_forceToward_length (sx sy sz : Nat) (a : List Nat) (i dir : Nat) :
    (Core.forceToward sx sy sz a i dir).2.length = a.length := by
  unfold Core.forceToward
  split
  · rfl
  · split <;> simp

theorem core_forceIf_length (sx sy sz : Nat) (c : Bool) (i dir : Nat) (sa : Nat × List Nat) :
    (Core.forceIf sx sy sz c i dir sa).2.length = sa.2.length := by
  unfold Core.forceIf
  split
  · exact core_forceToward_length _ _ _ _ _ _
  · rfl

theorem core_sweepCell_length (sx sy sz : Nat) (a : List Nat) (i : Nat) :
    (Core.sweepCell sx sy sz a i).2.length = a.length := by
  simp only [Core.sweepCell, core_forceIf_length]
  split <;> split <;> simp

@[step]
theorem sweep_loop_spec (sx sy sz : Usize) (hB : sx.val * sy.val * sz.val ≤ Usize.max)
    (masks : alloc.vec.Vec U32) (st : U32) (i : Usize)
    (hlen : masks.length = sx.val * sy.val * sz.val) :
    sweep_loop sx sy sz masks st i ⦃ st' v =>
      st'.val = (Core.sweepFrom sx.val sy.val sz.val (sx.val * sy.val * sz.val) (vals masks.val)
        st.val i.val).1 ∧
      vals v.val = (Core.sweepFrom sx.val sy.val sz.val (sx.val * sy.val * sz.val) (vals masks.val)
        st.val i.val).2 ⦄ := by
  unfold sweep_loop
  dsimp only
  split
  · rename_i hlt
    have hi : i.val < sx.val * sy.val * sz.val := by
      have : i.val < (alloc.vec.Vec.len masks).val := by scalar_tac
      rw [alloc.vec.Vec.len_val] at this; simpa [hlen] using this
    step with sweep_cell_spec sx sy sz i hi hB masks hlen as ⟨c, v, h1, h2⟩
    step as ⟨st1, hst1⟩
    step as ⟨i3, hi3⟩
    have hl : v.length = sx.val * sy.val * sz.val := by
      have := congrArg List.length h2
      rw [core_sweepCell_length] at this
      simpa [hlen] using this
    step with sweep_loop_spec sx sy sz hB v st1 i3 hl as ⟨c', v', h1', h2'⟩
    rw [Core.sweepFrom]
    simp only [hi, ite_true]
    rw [← h1, ← h2]
    have e : st.val ||| c.val = st1.val := by rw [hst1, UScalar.val_or]
    rw [e, ← hi3]
    exact ⟨h1', h2'⟩
  · rename_i hlt
    have hi : ¬ i.val < sx.val * sy.val * sz.val := by
      intro h; apply hlt
      have : i.val < (alloc.vec.Vec.len masks).val := by
        rw [alloc.vec.Vec.len_val]; simpa [hlen] using h
      scalar_tac
    rw [Core.sweepFrom]
    simp [hi]
termination_by sx.val * sy.val * sz.val - i.val
decreasing_by all_goals scalar_tac

@[step]
theorem sweep_spec (sx sy sz : Usize) (hB : sx.val * sy.val * sz.val ≤ Usize.max)
    (masks : alloc.vec.Vec U32) (hlen : masks.length = sx.val * sy.val * sz.val) :
    sweep sx sy sz masks ⦃ st' v =>
      st'.val = (Core.sweep sx.val sy.val sz.val (vals masks.val)).1 ∧
      vals v.val = (Core.sweep sx.val sy.val sz.val (vals masks.val)).2 ⦄ := by
  unfold sweep
  have e : (vals masks.val).length = sx.val * sy.val * sz.val := by simpa using hlen
  simp only [Core.sweep, e]
  exact sweep_loop_spec sx sy sz hB masks 0#u32 0#usize hlen

theorem core_sweep_length (sx sy sz : Nat) (a : List Nat) :
    (Core.sweep sx sy sz a).2.length = a.length := by
  unfold Core.sweep
  suffices ∀ k st i (b : List Nat), a.length - i = k → b.length = a.length →
      (Core.sweepFrom sx sy sz a.length b st i).2.length = a.length by
    exact this _ 0 0 a rfl rfl
  intro k
  induction k with
  | zero =>
    intro st i b hk hb
    rw [Core.sweepFrom]; split
    · omega
    · exact hb
  | succ k ih =>
    intro st i b hk hb
    rw [Core.sweepFrom]; split
    · exact ih _ _ _ (by omega) (by rw [core_sweepCell_length, hb])
    · exact hb

/-- The flags after one round, as `Core.propLoop` chooses them. -/
def nextFlags (s : Nat) (dead go : Bool) : Bool × Bool :=
  if s &&& Core.DEAD != 0 then (true, false) else if s = 0 then (dead, false) else (dead, go)

theorem core_propLoop_step (sx sy sz fuel : Nat) (a : List Nat) (dead go : Bool) (r : Nat)
    (hgo : go = true) (hr : r < fuel) :
    Core.propLoop sx sy sz fuel a dead go r =
      Core.propLoop sx sy sz fuel (Core.sweep sx sy sz a).2
        (nextFlags (Core.sweep sx sy sz a).1 dead go).1
        (nextFlags (Core.sweep sx sy sz a).1 dead go).2 (r + 1) := by
  rw [Core.propLoop]
  simp only [hgo, hr, decide_true, Bool.and_self, ite_true, nextFlags]
  split <;> [rfl; split <;> rfl]

theorem flags_block (x st : U32) (v : alloc.vec.Vec U32) (dead go : Bool)
    (hx : x.val = st.val &&& Core.DEAD) :
    (if x != 0#u32 then ok (v, true, false)
     else do
      let b ← if st = 0#u32 then ok false else ok go
      ok (v, dead, b)) ⦃ m d g => m = v ∧ (d, g) = nextFlags st.val dead go ⦄ := by
  unfold nextFlags
  split
  · rename_i hne
    have : (st.val &&& Core.DEAD != 0) = true := by
      rw [← hx]; simpa [UScalar.neq_to_neq_val] using hne
    simp [this]
  · rename_i hne
    have h0 : (st.val &&& Core.DEAD != 0) = false := by
      have : x.val = 0 := by simpa using hne
      rw [hx] at this; simp [this]
    simp only [h0, Bool.false_eq_true, ite_false]
    split
    · rename_i hs
      have : st.val = 0 := by simp [hs]
      simp [this]
    · rename_i hs
      have : st.val ≠ 0 := by intro h; exact hs (by scalar_tac)
      simp [this]

theorem propagate_loop_spec (sx sy sz : Usize) (hB : sx.val * sy.val * sz.val ≤ Usize.max)
    (masks : alloc.vec.Vec U32) (fuel : Usize) (dead go : Bool) (r : Usize)
    (hlen : masks.length = sx.val * sy.val * sz.val) :
    propagate_loop sx sy sz masks fuel dead go r ⦃ d v =>
      d = (Core.propLoop sx.val sy.val sz.val fuel.val (vals masks.val) dead go r.val).1 ∧
      vals v.val = (Core.propLoop sx.val sy.val sz.val fuel.val (vals masks.val) dead go r.val).2 ⦄ := by
  unfold propagate_loop
  split
  · rename_i hgo
    split
    · rename_i hr
      have hr' : r.val < fuel.val := by scalar_tac
      step with sweep_spec sx sy sz hB masks hlen as ⟨st, v, h1, h2⟩
      have hl : v.length = sx.val * sy.val * sz.val := by
        have := congrArg List.length h2
        rw [core_sweep_length] at this
        simpa [hlen] using this
      step as ⟨x, hx⟩
      step with flags_block x st v dead go (by rw [hx, UScalar.val_and, DEAD_val]) as ⟨m, d, g, hm, hdg⟩
      step as ⟨r1, hr1⟩
      rw [core_propLoop_step _ _ _ _ _ _ _ _ hgo hr', ← h1, ← h2, ← hdg, hm, ← hr1]
      subst hm
      exact propagate_loop_spec sx sy sz hB m fuel d g r1 hl
    · rename_i hr
      have hr' : ¬ r.val < fuel.val := by scalar_tac
      rw [Core.propLoop]
      simp [hr']
  · rename_i hgo
    rw [Core.propLoop]
    simp [hgo]
termination_by fuel.val - r.val
decreasing_by all_goals scalar_tac

@[step]
theorem propagate_spec (sx sy sz : Usize) (hB : sx.val * sy.val * sz.val ≤ Usize.max)
    (masks : alloc.vec.Vec U32) (fuel : Usize)
    (hlen : masks.length = sx.val * sy.val * sz.val) :
    propagate sx sy sz masks fuel ⦃ d v =>
      d = (Core.propagate sx.val sy.val sz.val (vals masks.val) fuel.val).1 ∧
      vals v.val = (Core.propagate sx.val sy.val sz.val (vals masks.val) fuel.val).2 ⦄ := by
  unfold propagate
  exact propagate_loop_spec sx sy sz hB masks fuel false true 0#usize hlen

@[step]
theorem fix_fuel_spec (cells : Usize) (h : cells.val * 17 + 1 ≤ Usize.max) :
    fix_fuel cells ⦃ f => f.val = Core.fixFuel cells.val ⦄ := by
  unfold fix_fuel Core.fixFuel
  step*

/--
**Soundness of the Rust propagation.** For a box `I.box = sx × sy × sz` and any
world `w` realizing `I` whose kinds every mask allows, `exact_core::propagate`
returns (without failing) `dead = false` and masks that still allow every kind of
`w`. So the Rust support and attachment propagators never remove a value that
a valid extension uses.
-/
theorem rust_propagate_sound {I : Instance} {w : RedstoneFormal.Physics.World} (hreal : Realizes I w)
    (sx sy sz : Usize) (hsx : sx.val = I.box.sx) (hsy : sy.val = I.box.sy)
    (hsz : sz.val = I.box.sz) (hB : sx.val * sy.val * sz.val ≤ Usize.max)
    (masks : alloc.vec.Vec U32) (hlen : masks.length = sx.val * sy.val * sz.val)
    (hext : Core.ExtA I.box (vals masks.val) w) (fuel : Usize) :
    propagate sx sy sz masks fuel ⦃ d v =>
      d = false ∧ Core.ExtA I.box (vals v.val) w ∧ v.length = masks.length ⦄ := by
  have hl : (vals masks.val).length = I.box.size := by
    rw [Core.size_eq]; simp only [vals_length]
    have : masks.val.length = masks.length := rfl
    rw [this, hlen, hsx, hsy, hsz]; ring
  obtain ⟨hd, he, hl'⟩ := Core.propagate_sound hreal hext hl fuel.val
  step with propagate_spec sx sy sz hB masks fuel hlen as ⟨d, v, h1, h2⟩
  rw [hsx, hsy, hsz] at h1 h2
  refine ⟨h1.trans hd, h2 ▸ he, ?_⟩
  have := congrArg List.length h2
  rw [hl', vals_length] at this
  rw [← hl] at this
  simpa using this

/-! ## The bound leaf (not proved here)

`exact_core::block_bound_supp` is meant to equal `Domain.blockBoundSupp` for
`n ≤ 2` and masks below `2^(2^n)`. That equality is **not** proved: the
Aeneas translation's loops are `partial_fixpoint` definitions, which the kernel
cannot evaluate, and a loop-by-loop proof against the list-based Lean
definitions is left open (`docs/exact_core_aeneas.md`, section "남은 간극"). It is
stated here so the gap has a name. The checker never runs the Rust bound (its
`bound` leaf evaluates the Lean `blockBoundSupp`), so a mismatch can only make
the checker reject a tree, never accept a wrong one. The Rust tests compare the
two on every function of one and two inputs and on every pair of two-input
functions. -/

/-- The open bridge statement for the bound leaf. -/
def BoundAgrees : Prop :=
  ∀ (n : U32) (fs : Slice U32) (fuel : U32), n.val ≤ 2 → 1 ≤ n.val →
    (∀ f ∈ fs.val, f.val < 2 ^ 2 ^ n.val) →
    block_bound_supp n fs fuel ⦃ r =>
      r.val = RedstoneFormal.Domain.blockBoundSupp n.val (vals fs.val) fuel.val ⦄

end RedstoneAeneas.ExactCoreBridge
