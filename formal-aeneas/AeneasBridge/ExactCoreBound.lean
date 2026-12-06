import AeneasBridge.ExactCoreProp

/-!
# Rust `exact_core::block_bound_supp` = Lean `Domain.blockBoundSupp`

Track S1 follow-up (`docs/exact_core_aeneas.md`, section 2.4). `ExactCoreProp.lean`
stated the bridge `BoundAgrees` for the bound leaf of the search checker and left it
open. This file proves it (`boundAgrees`): for `1 ≤ n ≤ 2` inputs, any list of
truth-table masks below `2 ^ 2 ^ n` and any fuel, the Aeneas translation of the Rust
`block_bound_supp` terminates without failure (no panic, overflow or out-of-range
index) and returns exactly `blockBoundSupp n fs fuel`.

The proof has two halves.

* **Pure half.** Every Rust loop is described by a fold over `List.range'` (counted
  loops) or over `List.drop i` (loops over a slice), with the same body. The level
  sets are built by `pushU` ("append unless present") instead of `eraseDups`, so the
  Rust level list `lvlR` equals `lvl`/`lvlWF` only *as a set* (`mem_lvlR`), which is
  all `coversAt`, `wireForced` and `supportForced` read (`any`/`all`). The Rust
  `Vec::push` needs `len < usize::MAX`: the level lists have no duplicates and
  their entries are below `2 ^ 16` (`Inv`), so they have at most `2 ^ 16` entries.
  `min_gates` adds 1 to `fuel` when nothing covers; that would overflow at
  `fuel = u32::MAX`, but some level `d₀ ≤ 6` always covers every mask
  (`covers_exists`: the six minterm-style NOR gates for `n = 2`, one inverter for
  `n = 1`), so the loop stops by `d₀` and all sums stay below 20.
* **Aeneas half.** One WP lemma per translated function, by unfolding and
  `termination_by` on the loop counter, matching the folds above.
-/

open Aeneas Aeneas.Std Result exact_core

namespace RedstoneAeneas.ExactCoreBridge

open RedstoneFormal.Domain

/-! ## Pure facts -/

theorem shr_and_one (m k : Nat) : (m >>> k) &&& 1 = if m.testBit k then 1 else 0 := by
  rw [Nat.and_one_is_mod]
  by_cases h : m.testBit k
  · simp [h]; simpa [Nat.testBit, Nat.and_comm, Nat.and_one_is_mod] using h
  · simp [h]; simpa [Nat.testBit, Nat.and_comm, Nat.and_one_is_mod] using h

theorem range'_unroll {x N : Nat} (h : x < N) :
    List.range' x (N - x) = x :: List.range' (x + 1) (N - (x + 1)) := by
  rw [show N - x = (N - (x + 1)) + 1 by omega, List.range'_succ]

theorem range'_stop {x N : Nat} (h : ¬ x < N) : List.range' x (N - x) = [] := by
  rw [show N - x = 0 by omega]; rfl

theorem toMask_foldl (φ : Nat → Bool) (m : Nat) :
    toMask φ m = (List.range m).foldl (fun acc x => if φ x then acc ||| 2 ^ x else acc) 0 := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [toMask, ih, List.range_succ, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil]
    split <;> simp

theorem numMasks_le (n : Nat) (hn : n ≤ 2) : numMasks n ≤ 16 := by
  unfold numMasks
  rcases n with _ | _ | _ | n
  all_goals first | decide | omega

theorem lt16_of_lt_numMasks {n x : Nat} (hn : n ≤ 2) (hx : x < numMasks n) : x < 16 :=
  Nat.lt_of_lt_of_le hx (numMasks_le n hn)

theorem or_lt16 {x g : Nat} (hx : x < 16) (hg : g < 16) : x ||| g < 16 :=
  Nat.or_lt_two_pow (n := 4) hx hg

theorem two_pow_mod {k : Nat} (hk : k < 32) : (1 <<< k) % U32.size = 2 ^ k := by
  rw [Nat.one_shiftLeft, show U32.size = 2 ^ 32 by simp [U32.size, U32.numBits]]
  exact Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide) hk)

/-- `addOr` as the Rust loop computes it. -/
def addOrBody (c g : Nat) (acc x : Nat) : Nat := if c.testBit x then acc ||| 2 ^ (x ||| g) else acc

theorem addOr_eq (n C g : Nat) :
    addOr n C g = (List.range' 0 (numMasks n - 0)).foldl (addOrBody C g) C := by
  rw [Nat.sub_zero, ← List.range_eq_range']; rfl

/-- `cloOf n (inputMasks n ++ l)` unfolds into the input closure, then `l`. -/
theorem cloOf_append (n : Nat) (l : List Nat) :
    cloOf n (inputMasks n ++ l) = l.foldl (addOr n) (cloOf n (inputMasks n)) := by
  simp [cloOf, List.foldl_append]

theorem cloOf_inputs (n : Nat) :
    cloOf n (inputMasks n) = (List.range' 0 (n - 0)).foldl (fun c k => addOr n c (inMask n k)) 1 := by
  rw [Nat.sub_zero, ← List.range_eq_range']
  simp [cloOf, inputMasks, List.foldl_map]

theorem closure_eq (n S : Nat) :
    RedstoneFormal.Domain.closure n S = (List.range' 0 (numMasks n - 0)).foldl
      (fun c h => if S.testBit h then addOr n c h else c) (cloOf n (inputMasks n)) := by
  rw [Nat.sub_zero, ← List.range_eq_range', RedstoneFormal.Domain.closure, cloOf_append, members, List.foldl_filter]

/-- `(0 :: members n S).any (fun h => (cloOf n (inputMasks n ++ [h])).testBit t)`, as Rust computes it. -/
theorem anyOne_eq (n S t : Nat) :
    ((0 :: members n S).any fun h => (cloOf n (inputMasks n ++ [h])).testBit t) =
      ((addOr n (cloOf n (inputMasks n)) 0).testBit t ||
        (List.range' 0 (numMasks n - 0)).any fun h =>
          S.testBit h && (addOr n (cloOf n (inputMasks n)) h).testBit t) := by
  rw [Nat.sub_zero, ← List.range_eq_range', members, List.any_cons, List.any_filter]
  simp [cloOf_append]

/-! ### Sets as duplicate-free lists -/

/-- Append `x` unless it is there (Rust `push_unique`). -/
def pushU (l : List Nat) (x : Nat) : List Nat := if x ∈ l then l else l ++ [x]

theorem mem_pushU {l : List Nat} {x y : Nat} : y ∈ pushU l x ↔ y ∈ l ∨ y = x := by
  unfold pushU
  split
  · constructor
    · exact Or.inl
    · rintro (h | rfl) <;> assumption
  · simp

theorem mem_foldl_pushU {α : Type} (l : List α) (p : α → Bool) (v : α → Nat) (acc : List Nat)
    (x : Nat) :
    x ∈ l.foldl (fun acc h => if p h then pushU acc (v h) else acc) acc ↔
      x ∈ acc ∨ ∃ h ∈ l, p h = true ∧ x = v h := by
  induction l generalizing acc with
  | nil => simp
  | cons a l ih =>
    rw [List.foldl_cons, ih]
    by_cases hp : p a = true
    · simp only [hp, ite_true, mem_pushU, List.mem_cons]
      constructor
      · rintro ((h | h) | ⟨h, hl, hph, hx⟩)
        · exact Or.inl h
        · exact Or.inr ⟨a, Or.inl rfl, hp, h⟩
        · exact Or.inr ⟨h, Or.inr hl, hph, hx⟩
      · rintro (h | ⟨h, rfl | hl, hph, hx⟩)
        · exact Or.inl (Or.inl h)
        · exact Or.inl (Or.inr hx)
        · exact Or.inr ⟨h, hl, hph, hx⟩
    · simp only [hp, List.mem_cons]
      constructor
      · rintro (h | ⟨h, hl, hph, hx⟩)
        · exact Or.inl h
        · exact Or.inr ⟨h, Or.inr hl, hph, hx⟩
      · rintro (h | ⟨h, rfl | hl, hph, hx⟩)
        · exact Or.inl h
        · simp_all
        · exact Or.inr ⟨h, hl, hph, hx⟩

/-- No duplicates, every entry below `2 ^ 16`. -/
def Inv (l : List Nat) : Prop := l.Nodup ∧ ∀ y ∈ l, y < 2 ^ 16

theorem Inv.length_le {l : List Nat} (h : Inv l) : l.length ≤ 2 ^ 16 := by
  have := h.1.length_le_of_subset (l₂ := List.range (2 ^ 16))
    (fun y hy => List.mem_range.2 (h.2 y hy))
  simpa using this

theorem inv_pushU {l : List Nat} {x : Nat} (h : Inv l) (hx : x < 2 ^ 16) : Inv (pushU l x) := by
  unfold pushU
  split
  · exact h
  · rename_i hn
    refine ⟨?_, ?_⟩
    · exact List.nodup_append.2 ⟨h.1, List.nodup_singleton x, by
        intro a ha b hb; simp at hb; subst hb; intro e; subst e; exact hn ha⟩
    · intro y hy
      rcases List.mem_append.1 hy with hy | hy
      · exact h.2 y hy
      · simp at hy; subst hy; exact hx

theorem inv_foldl_pushU {α : Type} (l : List α) (p : α → Bool) (v : α → Nat) (acc : List Nat)
    (h : Inv acc) (hv : ∀ a ∈ l, p a = true → v a < 2 ^ 16) :
    Inv (l.foldl (fun acc h => if p h then pushU acc (v h) else acc) acc) := by
  induction l generalizing acc with
  | nil => exact h
  | cons a l ih =>
    rw [List.foldl_cons]
    apply ih
    · split
      · exact inv_pushU h (hv a (List.mem_cons_self) (by assumption))
      · exact h
    · intro b hb; exact hv b (List.mem_cons_of_mem _ hb)

theorem inv_nil : Inv [] := ⟨List.nodup_nil, by simp⟩

theorem inv_zero : Inv [0] := ⟨List.nodup_singleton 0, by simp⟩

theorem any_congr_mem {l₁ l₂ : List Nat} (h : ∀ x, x ∈ l₁ ↔ x ∈ l₂) (p : Nat → Bool) :
    l₁.any p = l₂.any p := by
  rw [Bool.eq_iff_iff]; simp only [List.any_eq_true]
  exact ⟨fun ⟨x, hx, hp⟩ => ⟨x, (h x).1 hx, hp⟩, fun ⟨x, hx, hp⟩ => ⟨x, (h x).2 hx, hp⟩⟩

theorem all_congr_mem {l₁ l₂ : List Nat} (h : ∀ x, x ∈ l₁ ↔ x ∈ l₂) (p : Nat → Bool) :
    l₁.all p = l₂.all p := by
  rw [Bool.eq_iff_iff]; simp only [List.all_eq_true]
  exact ⟨fun H x hx => H x ((h x).2 hx), fun H x hx => H x ((h x).1 hx)⟩

/-! ### Levels as Rust builds them -/

/-- The step test of Rust `step_ok` (`wf`: at most one member, else the closure). -/
def stepC (n S : Nat) (wf : Bool) (h : Nat) : Bool :=
  if wf then (0 :: members n S).any fun k => (cloOf n (inputMasks n ++ [k])).testBit (fullMask n ^^^ h)
  else (RedstoneFormal.Domain.closure n S).testBit (fullMask n ^^^ h)

/-- The new-set test of Rust `expand_into`. -/
def expC (n S : Nat) (wf : Bool) (h : Nat) : Bool := !S.testBit h && stepC n S wf h

/-- Rust `expand_into` on values: the successors of `S` pushed onto `acc`. -/
def expandF (n : Nat) (wf : Bool) (acc : List Nat) (S : Nat) : List Nat :=
  (List.range' 0 (numMasks n - 0)).foldl
    (fun acc h => if expC n S wf h then pushU acc (S ||| 2 ^ h) else acc) acc

/-- Rust `level` on values. -/
def lvlR (n : Nat) (wf : Bool) : Nat → List Nat
  | 0 => [0]
  | d + 1 => (lvlR n wf d).foldl (expandF n wf) []

theorem mem_expandF {n : Nat} {wf : Bool} {acc : List Nat} {S x : Nat} :
    x ∈ expandF n wf acc S ↔ x ∈ acc ∨ ∃ h < numMasks n, expC n S wf h = true ∧ x = S ||| 2 ^ h := by
  unfold expandF
  rw [mem_foldl_pushU]
  simp [List.mem_range']

theorem mem_foldl_expandF {n : Nat} {wf : Bool} (L acc : List Nat) (x : Nat) :
    x ∈ L.foldl (expandF n wf) acc ↔
      x ∈ acc ∨ ∃ S ∈ L, ∃ h < numMasks n, expC n S wf h = true ∧ x = S ||| 2 ^ h := by
  induction L generalizing acc with
  | nil => simp
  | cons a L ih =>
    rw [List.foldl_cons, ih, mem_expandF]
    constructor
    · rintro ((h | ⟨h, hh, he, hx⟩) | ⟨S, hS, h, hh, he, hx⟩)
      · exact Or.inl h
      · exact Or.inr ⟨a, List.mem_cons_self, h, hh, he, hx⟩
      · exact Or.inr ⟨S, List.mem_cons_of_mem _ hS, h, hh, he, hx⟩
    · rintro (h | ⟨S, hS, h, hh, he, hx⟩)
      · exact Or.inl (Or.inl h)
      · rcases List.mem_cons.1 hS with rfl | hS
        · exact Or.inl (Or.inr ⟨h, hh, he, hx⟩)
        · exact Or.inr ⟨S, hS, h, hh, he, hx⟩

theorem inv_expandF {n : Nat} (hn : n ≤ 2) {wf : Bool} {acc : List Nat} {S : Nat}
    (h : Inv acc) (hS : S < 2 ^ 16) : Inv (expandF n wf acc S) := by
  unfold expandF
  apply inv_foldl_pushU _ _ _ _ h
  intro g hg _
  have hg' : g < 16 := lt16_of_lt_numMasks hn (by simpa [List.mem_range'] using hg)
  exact Nat.or_lt_two_pow hS (Nat.pow_lt_pow_right (by decide) hg')

theorem inv_foldl_expandF {n : Nat} (hn : n ≤ 2) {wf : Bool} (L acc : List Nat)
    (h : Inv acc) (hL : ∀ S ∈ L, S < 2 ^ 16) : Inv (L.foldl (expandF n wf) acc) := by
  induction L generalizing acc with
  | nil => exact h
  | cons a L ih =>
    rw [List.foldl_cons]
    exact ih _ (inv_expandF hn h (hL a List.mem_cons_self))
      (fun S hS => hL S (List.mem_cons_of_mem _ hS))

theorem inv_lvlR {n : Nat} (hn : n ≤ 2) (wf : Bool) (d : Nat) : Inv (lvlR n wf d) := by
  induction d with
  | zero => exact inv_zero
  | succ d ih => exact inv_foldl_expandF hn _ _ inv_nil ih.2

theorem stepOk_eq {n S g : Nat} (hg : g < numMasks n) : stepOk n S g = expC n S false g := by
  simp [stepOk, expC, stepC, hg]

theorem wfStepOk_eq {n S g : Nat} (hg : g < numMasks n) : wfStepOk n S g = expC n S true g := by
  simp [wfStepOk, expC, stepC, hg]

theorem mem_lvlR_false (n d x : Nat) : x ∈ lvlR n false d ↔ x ∈ lvl n d := by
  induction d generalizing x with
  | zero => simp [lvlR, lvl]
  | succ d ih =>
    rw [lvlR, mem_foldl_expandF]
    simp only [lvl, List.mem_eraseDups, List.mem_flatMap, expand, List.mem_map, List.mem_filter,
      List.mem_range, List.not_mem_nil, false_or]
    constructor
    · rintro ⟨S, hS, h, hh, he, rfl⟩
      exact ⟨S, (ih S).1 hS, h, ⟨hh, by rw [stepOk_eq hh]; exact he⟩, rfl⟩
    · rintro ⟨S, hS, h, ⟨hh, he⟩, rfl⟩
      exact ⟨S, (ih S).2 hS, h, hh, by rw [← stepOk_eq hh]; exact he, rfl⟩

theorem mem_lvlR_true (n d x : Nat) : x ∈ lvlR n true d ↔ x ∈ lvlWF n d := by
  induction d generalizing x with
  | zero => simp [lvlR, lvlWF]
  | succ d ih =>
    rw [lvlR, mem_foldl_expandF]
    simp only [lvlWF, List.mem_eraseDups, List.mem_flatMap, expandWF, List.mem_map, List.mem_filter,
      List.mem_range, List.not_mem_nil, false_or]
    constructor
    · rintro ⟨S, hS, h, hh, he, rfl⟩
      exact ⟨S, (ih S).1 hS, h, ⟨hh, by rw [wfStepOk_eq hh]; exact he⟩, rfl⟩
    · rintro ⟨S, hS, h, ⟨hh, he⟩, rfl⟩
      exact ⟨S, (ih S).2 hS, h, hh, by rw [← wfStepOk_eq hh]; exact he, rfl⟩

/-! ### Some level always covers (so `min_gates` never overflows) -/

theorem minGates_le {n : Nat} {fs : List Nat} {d0 : Nat} (hc : coversAt n fs d0 = true) :
    ∀ r d, d ≤ d0 → minGatesUpTo n fs d r ≤ d0 := by
  intro r
  induction r with
  | zero =>
    intro d hd
    simp only [minGatesUpTo]
    split
    · exact hd
    · rename_i h
      have : d ≠ d0 := by rintro rfl; exact h hc
      omega
  | succ r ih =>
    intro d hd
    simp only [minGatesUpTo]
    split
    · exact hd
    · rename_i h
      have : d ≠ d0 := by rintro rfl; exact h hc
      exact ih _ (by omega)

/-- For `n = 2`: `¬a, ¬b, ¬a∧¬b, a∧b, a∧¬b, ¬a∧b` (masks 5, 3, 1, 8, 2, 4), six strict steps. -/
def S2 : Nat := 2 ^ 5 ||| 2 ^ 3 ||| 2 ^ 1 ||| 2 ^ 8 ||| 2 ^ 2 ||| 2 ^ 4

theorem S2_mem : S2 ∈ lvl 2 6 := by
  have h0 : (0 : Nat) ∈ lvl 2 0 := by simp [lvl]
  have h1 := mem_lvl_step h0 (g := 5) (by decide +kernel)
  have h2 := mem_lvl_step h1 (g := 3) (by decide +kernel)
  have h3 := mem_lvl_step h2 (g := 1) (by decide +kernel)
  have h4 := mem_lvl_step h3 (g := 8) (by decide +kernel)
  have h5 := mem_lvl_step h4 (g := 2) (by decide +kernel)
  have h6 := mem_lvl_step h5 (g := 4) (by decide +kernel)
  simpa [S2] using h6

theorem S2_full : (List.range 16).all (fun f => (RedstoneFormal.Domain.closure 2 S2).testBit f) = true := by
  decide +kernel

theorem S1_mem : (2 : Nat) ∈ lvl 1 1 := by
  have h0 : (0 : Nat) ∈ lvl 1 0 := by simp [lvl]
  simpa using mem_lvl_step h0 (g := 1) (by decide +kernel)

theorem S1_full : (List.range 4).all (fun f => (RedstoneFormal.Domain.closure 1 2).testBit f) = true := by
  decide +kernel

theorem covers_exists {n : Nat} {fs : List Nat} (hn1 : 1 ≤ n) (hn : n ≤ 2)
    (hfs : ∀ f ∈ fs, f < numMasks n) : ∃ d0 ≤ 6, coversAt n fs d0 = true := by
  have key : ∀ (d S K : Nat), S ∈ lvl n d → (List.range K).all (fun f => (RedstoneFormal.Domain.closure n S).testBit f) = true →
      numMasks n = K → coversAt n fs d = true := by
    intro d S K hS hall hK
    simp only [coversAt, List.any_eq_true, List.all_eq_true]
    refine ⟨S, hS, fun f hf => ?_⟩
    have := List.all_eq_true.1 hall f (List.mem_range.2 (hK ▸ hfs f hf))
    exact this
  rcases (show n = 1 ∨ n = 2 by omega) with rfl | rfl
  · exact ⟨1, by omega, key 1 2 4 S1_mem S1_full rfl⟩
  · exact ⟨6, le_refl _, key 6 S2 16 S2_mem S2_full rfl⟩

/-- For `n = 0` (constant functions): one torch with no input, mask `1` (always on). -/
theorem S0_mem : (2 : Nat) ∈ lvl 0 1 := by
  have h0 : (0 : Nat) ∈ lvl 0 0 := by simp [lvl]
  simpa using mem_lvl_step h0 (g := 1) (by decide +kernel)

theorem S0_full : (List.range 2).all (fun f => (RedstoneFormal.Domain.closure 0 2).testBit f) = true := by
  decide +kernel

/-- `covers_exists` for every size the crate represents, `n ≤ 2`, including `n = 0`. -/
theorem covers_exists_le2 {n : Nat} {fs : List Nat} (hn : n ≤ 2)
    (hfs : ∀ f ∈ fs, f < numMasks n) : ∃ d0 ≤ 6, coversAt n fs d0 = true := by
  rcases Nat.eq_zero_or_pos n with rfl | hn1
  · refine ⟨1, by omega, ?_⟩
    simp only [coversAt, List.any_eq_true, List.all_eq_true]
    refine ⟨2, S0_mem, fun f hf => ?_⟩
    exact List.all_eq_true.1 S0_full f (List.mem_range.2 (hfs f hf))
  · exact covers_exists hn1 hn hfs

/-! ## The Aeneas translation -/

theorem u32_eq_iff (a b : U32) : a = b ↔ a.val = b.val := UScalar.eq_equiv a b

@[simp] theorem one_u32_val : (1#u32 : U32).val = 1 := by simp
@[simp] theorem zero_u32_val : (0#u32 : U32).val = 0 := by simp

theorem bit_one_iff (c x i : U32) (hi : i.val = c.val >>> x.val) :
    (i &&& 1#u32) = 1#u32 ↔ c.val.testBit x.val = true := by
  rw [u32_eq_iff, UScalar.val_and, hi, one_u32_val, shr_and_one]
  split <;> simp_all

theorem bit_zero_iff (c x i : U32) (hi : i.val = c.val >>> x.val) :
    (i &&& 1#u32) = 0#u32 ↔ c.val.testBit x.val = false := by
  rw [u32_eq_iff, UScalar.val_and, hi, one_u32_val, zero_u32_val, shr_and_one]
  split <;> simp_all

@[step]
theorem num_masks_spec (n : U32) (hn : n.val ≤ 2) : num_masks n ⦃ r => r.val = numMasks n.val ⦄ := by
  unfold num_masks
  step as ⟨c, hc, _⟩
  have hc' : c.val = 2 ^ n.val := by rw [hc]; exact two_pow_mod (by omega)
  have hc4 : c.val ≤ 4 := by
    rw [hc']; rcases (show n.val = 0 ∨ n.val = 1 ∨ n.val = 2 by omega) with h | h | h <;> simp [h]
  step as ⟨r, hr, _⟩
  rw [hr, hc', two_pow_mod (by omega), numMasks]

theorem add_or_loop_spec (c g nm acc x : U32) (hnm : nm.val ≤ 16) (hg : g.val < 16) :
    add_or_loop c g nm acc x ⦃ r =>
      r.val = (List.range' x.val (nm.val - x.val)).foldl (addOrBody c.val g.val) acc.val ⦄ := by
  unfold add_or_loop
  split
  · rename_i hlt
    have hx : x.val < nm.val := by scalar_tac
    rw [range'_unroll hx, List.foldl_cons]
    step as ⟨i, hi, _⟩
    step as ⟨i1, hi1⟩
    have hb : i1 = 1#u32 ↔ c.val.testBit x.val = true := by
      rw [← bit_one_iff c x i hi, u32_eq_iff, u32_eq_iff, hi1]
    split
    · rename_i h1
      step as ⟨i2, hi2⟩
      have h16 := or_lt16 (x := x.val) (by omega) hg
      have h32 : i2.val < 32 := by rw [hi2, UScalar.val_or]; omega
      step as ⟨i3, hi3, _⟩
      step as ⟨x1, hx1⟩
      have e : addOrBody c.val g.val acc.val x.val = (acc ||| i3).val := by
        simp only [addOrBody, hb.1 h1, ite_true]
        rw [UScalar.val_or, hi3, hi2, UScalar.val_or, two_pow_mod (by omega)]
      rw [e, ← hx1]
      exact add_or_loop_spec c g nm _ x1 hnm hg
    · rename_i h1
      step as ⟨x1, hx1⟩
      have e : addOrBody c.val g.val acc.val x.val = acc.val := by
        have : c.val.testBit x.val = false := by
          cases h : c.val.testBit x.val
          · rfl
          · exact absurd (hb.2 h) h1
        simp only [addOrBody, this]; rfl
      rw [e, ← hx1]
      exact add_or_loop_spec c g nm _ x1 hnm hg
  · rename_i hlt
    have hx : ¬ x.val < nm.val := by scalar_tac
    rw [range'_stop hx]
    simp
termination_by nm.val - x.val
decreasing_by all_goals scalar_tac

theorem not_true_eq_false {b : Bool} (h : ¬ b = true) : b = false := by simpa using h

theorem usize_big : 2 ^ 16 < Usize.max := by
  rcases Usize.bounds_eq with h | h <;> rw [h] <;> simp [U32.max, U64.max, U32.numBits, U64.numBits]

theorem drop_vals_unroll (l : List U32) (j : Nat) (h : j < l.length) :
    (vals l).drop j = (l[j]).val :: (vals l).drop (j + 1) := by
  rw [List.drop_eq_getElem_cons (by simpa using h)]
  simp [vals]

theorem drop_vals_stop (l : List U32) (j : Nat) (h : ¬ j < l.length) : (vals l).drop j = [] :=
  List.drop_eq_nil_of_le (by simp; omega)

theorem numMasks_pos (n : Nat) : 0 < numMasks n := Nat.two_pow_pos _

/-- `in_mask` loop body. -/
def inMaskBody (k acc y : Nat) : Nat := if y.testBit k then acc ||| 2 ^ y else acc

theorem inMask_eq (n k : Nat) : inMask n k = (List.range' 0 (2 ^ n - 0)).foldl (inMaskBody k) 0 := by
  rw [Nat.sub_zero, ← List.range_eq_range', inMask, toMask_foldl]; rfl

theorem in_mask_loop_spec (k cases m x : U32) (hk : k.val < 32) (hc : cases.val ≤ 16) :
    in_mask_loop k cases m x ⦃ r =>
      r.val = (List.range' x.val (cases.val - x.val)).foldl (inMaskBody k.val) m.val ⦄ := by
  unfold in_mask_loop
  split
  · rename_i hlt
    have hx : x.val < cases.val := by scalar_tac
    rw [range'_unroll hx, List.foldl_cons]
    step as ⟨i, hi, _⟩
    step as ⟨i1, hi1⟩
    have hb : i1 = 1#u32 ↔ x.val.testBit k.val = true := by
      rw [← bit_one_iff x k i hi, u32_eq_iff, u32_eq_iff, hi1]
    split
    · rename_i h1
      step as ⟨i2, hi2, _⟩
      step as ⟨x1, hx1⟩
      have e : inMaskBody k.val m.val x.val = (m ||| i2).val := by
        simp only [inMaskBody, hb.1 h1, ite_true]
        rw [UScalar.val_or, hi2, two_pow_mod (by omega)]
      rw [e, ← hx1]
      exact in_mask_loop_spec k cases _ x1 hk hc
    · rename_i h1
      step as ⟨x1, hx1⟩
      have e : inMaskBody k.val m.val x.val = m.val := by
        simp only [inMaskBody, not_true_eq_false (fun h => h1 (hb.2 h))]; rfl
      rw [e, ← hx1]
      exact in_mask_loop_spec k cases _ x1 hk hc
  · rename_i hlt
    have hx : ¬ x.val < cases.val := by scalar_tac
    rw [range'_stop hx]
    simp
termination_by cases.val - x.val
decreasing_by all_goals scalar_tac

@[step]
theorem in_mask_spec (n k : U32) (hn : n.val ≤ 2) (hk : k.val < n.val) :
    in_mask n k ⦃ r => r.val = inMask n.val k.val ⦄ := by
  unfold in_mask
  step as ⟨c, hc, _⟩
  have hc' : c.val = 2 ^ n.val := by rw [hc]; exact two_pow_mod (by omega)
  have hc4 : c.val ≤ 16 := by
    rw [hc']; rcases (show n.val = 0 ∨ n.val = 1 ∨ n.val = 2 by omega) with h | h | h <;> simp [h]
  apply WP.spec_mono (in_mask_loop_spec k c 0#u32 0#u32 (by omega) hc4)
  intro r hr
  rw [hr, inMask_eq, ← hc']
  simp

@[step]
theorem add_or_spec (n c g : U32) (hn : n.val ≤ 2) (hg : g.val < numMasks n.val) :
    add_or n c g ⦃ r => r.val = addOr n.val c.val g.val ⦄ := by
  unfold add_or
  step as ⟨nm, hnm⟩
  apply WP.spec_mono (add_or_loop_spec c g nm c 0#u32 (by rw [hnm]; exact numMasks_le _ hn)
    (lt16_of_lt_numMasks hn hg))
  intro r hr
  rw [hr, addOr_eq, ← hnm]
  simp

theorem input_clo_loop_spec (n c k : U32) (hn : n.val ≤ 2) :
    input_clo_loop n c k ⦃ r =>
      r.val = (List.range' k.val (n.val - k.val)).foldl
        (fun c j => addOr n.val c (inMask n.val j)) c.val ⦄ := by
  unfold input_clo_loop
  split
  · rename_i hlt
    have hk : k.val < n.val := by scalar_tac
    rw [range'_unroll hk, List.foldl_cons]
    step as ⟨i, hi⟩
    have hilt : i.val < numMasks n.val := by
      have := toMask_lt (fun x => x.testBit k.val) (2 ^ n.val); rw [hi]; exact this
    step as ⟨c1, hc1⟩
    step as ⟨k1, hk1⟩
    rw [← hi, ← hc1, ← hk1]
    exact input_clo_loop_spec n c1 k1 hn
  · rename_i hlt
    have hk : ¬ k.val < n.val := by scalar_tac
    rw [range'_stop hk]
    simp
termination_by n.val - k.val
decreasing_by scalar_tac

@[step]
theorem input_clo_spec (n : U32) (hn : n.val ≤ 2) :
    input_clo n ⦃ r => r.val = cloOf n.val (inputMasks n.val) ⦄ := by
  unfold input_clo
  apply WP.spec_mono (input_clo_loop_spec n 1#u32 0#u32 hn)
  intro r hr
  rw [hr, cloOf_inputs]
  simp

theorem closure_loop_spec (n s nm c g : U32) (hn : n.val ≤ 2) (hnm : nm.val = numMasks n.val) :
    closure_loop n s nm c g ⦃ r =>
      r.val = (List.range' g.val (nm.val - g.val)).foldl
        (fun c h => if s.val.testBit h then addOr n.val c h else c) c.val ⦄ := by
  unfold closure_loop
  have h16 : nm.val ≤ 16 := by rw [hnm]; exact numMasks_le _ hn
  split
  · rename_i hlt
    have hg : g.val < nm.val := by scalar_tac
    have hgm : g.val < numMasks n.val := hnm ▸ hg
    rw [range'_unroll hg, List.foldl_cons]
    step as ⟨i, hi, _⟩
    step as ⟨i1, hi1⟩
    have hb : i1 = 1#u32 ↔ s.val.testBit g.val = true := by
      rw [← bit_one_iff s g i hi, u32_eq_iff, u32_eq_iff, hi1]
    split
    · rename_i h1
      step as ⟨c1, hc1⟩
      step as ⟨g1, hg1⟩
      simp only [hb.1 h1, ite_true]
      rw [← hc1, ← hg1]
      exact closure_loop_spec n s nm c1 g1 hn hnm
    · rename_i h1
      step as ⟨g1, hg1⟩
      simp only [not_true_eq_false (fun h => h1 (hb.2 h)), Bool.false_eq_true, ↓reduceIte]
      rw [← hg1]
      exact closure_loop_spec n s nm c g1 hn hnm
  · rename_i hlt
    have hg : ¬ g.val < nm.val := by scalar_tac
    rw [range'_stop hg]
    simp
termination_by nm.val - g.val
decreasing_by all_goals scalar_tac

@[step]
theorem closure_spec (n s : U32) (hn : n.val ≤ 2) :
    exact_core.closure n s ⦃ r => r.val = RedstoneFormal.Domain.closure n.val s.val ⦄ := by
  unfold exact_core.closure
  step as ⟨nm, hnm⟩
  step as ⟨c, hc⟩
  apply WP.spec_mono (closure_loop_spec n s nm c 0#u32 hn hnm)
  intro r hr
  rw [hr, closure_eq, ← hc, ← hnm]
  simp

theorem any_one_loop_spec (n s ic t nm : U32) (ok1 : Bool) (h : U32) (hn : n.val ≤ 2)
    (hnm : nm.val = numMasks n.val) (ht : t.val < 32) :
    any_one_loop n s ic t nm ok1 h ⦃ r =>
      r = (ok1 || (List.range' h.val (nm.val - h.val)).any fun h =>
        s.val.testBit h && (addOr n.val ic.val h).testBit t.val) ⦄ := by
  unfold any_one_loop
  have h16 : nm.val ≤ 16 := by rw [hnm]; exact numMasks_le _ hn
  split
  · rename_i hlt
    have hh : h.val < nm.val := by scalar_tac
    have hhm : h.val < numMasks n.val := hnm ▸ hh
    rw [range'_unroll hh, List.any_cons]
    step as ⟨i, hi, _⟩
    step as ⟨i1, hi1⟩
    have hb : i1 = 1#u32 ↔ s.val.testBit h.val = true := by
      rw [← bit_one_iff s h i hi, u32_eq_iff, u32_eq_iff, hi1]
    split
    · rename_i h1
      step as ⟨i2, hi2⟩
      step as ⟨i3, hi3, _⟩
      step as ⟨i4, hi4⟩
      have hb2 : i4 = 1#u32 ↔ (addOr n.val ic.val h.val).testBit t.val = true := by
        rw [← hi2, ← bit_one_iff i2 t i3 hi3, u32_eq_iff, u32_eq_iff, hi4]
      split
      · rename_i h2
        step as ⟨h1', hh1⟩
        rw [← hh1]
        apply WP.spec_mono (any_one_loop_spec n s ic t nm true h1' hn hnm ht)
        intro r hr
        rw [hr]
        simp [hb.1 h1, hb2.1 h2]
      · rename_i h2
        step as ⟨h1', hh1⟩
        rw [← hh1]
        apply WP.spec_mono (any_one_loop_spec n s ic t nm ok1 h1' hn hnm ht)
        intro r hr
        rw [hr]
        simp [not_true_eq_false (fun h => h2 (hb2.2 h))]
    · rename_i h1
      step as ⟨h1', hh1⟩
      rw [← hh1]
      apply WP.spec_mono (any_one_loop_spec n s ic t nm ok1 h1' hn hnm ht)
      intro r hr
      rw [hr]
      simp [not_true_eq_false (fun h => h1 (hb.2 h))]
  · rename_i hlt
    have hh : ¬ h.val < nm.val := by scalar_tac
    rw [range'_stop hh]
    simp
termination_by nm.val - h.val
decreasing_by all_goals scalar_tac

@[step]
theorem any_one_spec (n s ic t : U32) (hn : n.val ≤ 2)
    (hic : ic.val = cloOf n.val (inputMasks n.val)) (ht : t.val < numMasks n.val) :
    any_one n s ic t ⦃ r => r = ((0 :: members n.val s.val).any fun h =>
      (cloOf n.val (inputMasks n.val ++ [h])).testBit t.val) ⦄ := by
  have ht32 : t.val < 32 := by have := lt16_of_lt_numMasks hn ht; omega
  have hpos := numMasks_pos n.val
  unfold any_one
  step as ⟨nm, hnm⟩
  step as ⟨i, hi⟩
  step as ⟨i1, hi1, _⟩
  step as ⟨i2, hi2⟩
  have hb : i2 = 1#u32 ↔ (addOr n.val ic.val 0).testBit t.val = true := by
    rw [← hi, ← bit_one_iff i t i1 hi1, u32_eq_iff, u32_eq_iff, hi2]
  apply WP.spec_mono (any_one_loop_spec n s ic t nm _ 0#u32 hn hnm ht32)
  intro r hr
  rw [hr, anyOne_eq, ← hic, ← hnm]
  simp only [hb]
  simp

theorem push_unique_loop_spec (out : alloc.vec.Vec U32) (x : U32) (found : Bool) (j : Usize) :
    push_unique_loop out x found j ⦃ r =>
      r = (found || decide (x.val ∈ (vals out.val).drop j.val)) ⦄ := by
  unfold push_unique_loop
  dsimp only
  split
  · rename_i hlt
    have hj : j.val < out.val.length := by
      have : j.val < (alloc.vec.Vec.len out).val := by scalar_tac
      rwa [alloc.vec.Vec.len_val] at this
    rw [drop_vals_unroll _ _ hj]
    step as ⟨i1, hi1⟩
    split
    · rename_i he
      step as ⟨j1, hj1⟩
      rw [← hj1]
      apply WP.spec_mono (push_unique_loop_spec out x true j1)
      intro r hr
      rw [hr]
      subst he
      simp [hi1]
    · rename_i he
      step as ⟨j1, hj1⟩
      rw [← hj1]
      apply WP.spec_mono (push_unique_loop_spec out x found j1)
      intro r hr
      rw [hr]
      have : ¬ x.val = (out.val[j.val]).val := by
        intro h; apply he; rw [hi1]; exact (u32_eq_iff _ _).2 h.symm
      simp [this]
  · rename_i hlt
    have hj : ¬ j.val < out.val.length := by
      intro h; apply hlt
      have : j.val < (alloc.vec.Vec.len out).val := by rw [alloc.vec.Vec.len_val]; exact h
      scalar_tac
    rw [drop_vals_stop _ _ hj]
    simp
termination_by out.val.length - j.val
decreasing_by all_goals scalar_tac

@[step]
theorem push_unique_spec (out : alloc.vec.Vec U32) (x : U32) (hlen : out.val.length < Usize.max) :
    push_unique out x ⦃ r => vals r.val = pushU (vals out.val) x.val ⦄ := by
  unfold push_unique
  step with push_unique_loop_spec out x false 0#usize as ⟨found, hf⟩
  simp only [Bool.false_or] at hf
  split
  · rename_i hfd
    have : x.val ∈ vals out.val := by simpa [hfd] using hf
    simp [pushU, this]
  · rename_i hfd
    have : x.val ∉ vals out.val := by simpa [hfd] using hf
    step as ⟨v, hv⟩
    rw [pushU, ite_eq_right_of_eq_false _ _ (eq_false this), hv]
    simp [vals]

@[step]
theorem step_ok_spec (n s : U32) (wf : Bool) (ic cl t : U32) (hn : n.val ≤ 2)
    (hic : ic.val = cloOf n.val (inputMasks n.val))
    (hcl : cl.val = RedstoneFormal.Domain.closure n.val s.val) (ht : t.val < numMasks n.val) :
    step_ok n s wf ic cl t ⦃ r => r = (if wf then (0 :: members n.val s.val).any
      (fun k => (cloOf n.val (inputMasks n.val ++ [k])).testBit t.val)
      else (RedstoneFormal.Domain.closure n.val s.val).testBit t.val) ⦄ := by
  have ht32 : t.val < 32 := by have := lt16_of_lt_numMasks hn ht; omega
  unfold step_ok
  cases wf
  · simp only [Bool.false_eq_true, ↓reduceIte]
    step as ⟨i, hi, _⟩
    step as ⟨i1, hi1⟩
    have hb : i1 = 1#u32 ↔ cl.val.testBit t.val = true := by
      rw [← bit_one_iff cl t i hi, u32_eq_iff, u32_eq_iff, hi1]
    rw [← hcl, Bool.eq_iff_iff, decide_eq_true_iff]
    exact hb
  · exact any_one_spec n s ic t hn hic ht

theorem fullMask_xor_lt {n g : Nat} (hg : g < numMasks n) : fullMask n ^^^ g < numMasks n := by
  unfold fullMask numMasks at *
  exact Nat.xor_lt_two_pow (by have := Nat.two_pow_pos (2 ^ n); omega) hg

theorem expand_into_loop_spec (n s : U32) (wf : Bool) (out : alloc.vec.Vec U32)
    (nm full ic cl g : U32) (hn : n.val ≤ 2) (hnm : nm.val = numMasks n.val)
    (hfull : full.val = fullMask n.val) (hic : ic.val = cloOf n.val (inputMasks n.val))
    (hcl : cl.val = RedstoneFormal.Domain.closure n.val s.val) (hs : s.val < 2 ^ 16)
    (hinv : Inv (vals out.val)) :
    expand_into_loop n s wf out nm full ic cl g ⦃ r =>
      vals r.val = (List.range' g.val (nm.val - g.val)).foldl
        (fun acc h => if expC n.val s.val wf h then pushU acc (s.val ||| 2 ^ h) else acc)
        (vals out.val) ⦄ := by
  unfold expand_into_loop
  have h16 : nm.val ≤ 16 := by rw [hnm]; exact numMasks_le _ hn
  split
  · rename_i hlt
    have hg : g.val < nm.val := by scalar_tac
    have hgm : g.val < numMasks n.val := hnm ▸ hg
    rw [range'_unroll hg, List.foldl_cons]
    step as ⟨i, hi, _⟩
    step as ⟨i1, hi1⟩
    have hb : i1 = 0#u32 ↔ s.val.testBit g.val = false := by
      rw [← bit_zero_iff s g i hi, u32_eq_iff, u32_eq_iff, hi1]
    have hpow : s.val ||| 2 ^ g.val < 2 ^ 16 :=
      Nat.or_lt_two_pow hs (Nat.pow_lt_pow_right (by decide) (by omega))
    have hlen : out.val.length < Usize.max := by
      have := hinv.length_le; simp only [vals_length] at this; have := usize_big; omega
    split
    · rename_i h0
      step as ⟨i2, hi2⟩
      have ht : i2.val < numMasks n.val := by
        rw [hi2, UScalar.val_xor, hfull]; exact fullMask_xor_lt hgm
      step as ⟨b, hb2⟩
      have hexp : expC n.val s.val wf g.val = b := by
        rw [hb2, expC, stepC, hb.1 h0, hi2, UScalar.val_xor, hfull]; simp
      split
      · rename_i hbt
        step as ⟨i3, hi3, _⟩
        step as ⟨i4, hi4⟩
        step as ⟨out1, hout1⟩
        step as ⟨g1, hg1⟩
        have e : (if expC n.val s.val wf g.val then pushU (vals out.val) (s.val ||| 2 ^ g.val)
            else vals out.val) = vals out1.val := by
          rw [hexp, hbt, hout1, hi4, UScalar.val_or, hi3, two_pow_mod (by omega)]; rfl
        have hdec : nm.val - g1.val < nm.val - g.val := by omega
        rw [e, ← hg1]
        have hinv1 : Inv (vals out1.val) := by
          rw [hout1, hi4, UScalar.val_or, hi3, two_pow_mod (by omega)]; exact inv_pushU hinv hpow
        exact expand_into_loop_spec n s wf out1 nm full ic cl g1 hn hnm hfull hic hcl hs hinv1
      · rename_i hbt
        step as ⟨g1, hg1⟩
        have e : (if expC n.val s.val wf g.val then pushU (vals out.val) (s.val ||| 2 ^ g.val)
            else vals out.val) = vals out.val := by
          rw [hexp]; simp [hbt]
        have hdec : nm.val - g1.val < nm.val - g.val := by omega
        rw [e, ← hg1]
        exact expand_into_loop_spec n s wf out nm full ic cl g1 hn hnm hfull hic hcl hs hinv
    · rename_i h0
      step as ⟨g1, hg1⟩
      have hbt : s.val.testBit g.val = true := by
        cases h : s.val.testBit g.val
        · exact absurd (hb.2 h) h0
        · rfl
      have e : (if expC n.val s.val wf g.val then pushU (vals out.val) (s.val ||| 2 ^ g.val)
          else vals out.val) = vals out.val := by
        simp [expC, hbt]
      have hdec : nm.val - g1.val < nm.val - g.val := by omega
      rw [e, ← hg1]
      exact expand_into_loop_spec n s wf out nm full ic cl g1 hn hnm hfull hic hcl hs hinv
  · rename_i hlt
    have hg : ¬ g.val < nm.val := by scalar_tac
    rw [range'_stop hg]
    simp
termination_by nm.val - g.val
decreasing_by all_goals assumption

@[step]
theorem expand_into_spec (n s : U32) (wf : Bool) (out : alloc.vec.Vec U32) (hn : n.val ≤ 2)
    (hs : s.val < 2 ^ 16) (hinv : Inv (vals out.val)) :
    expand_into n s wf out ⦃ r => vals r.val = expandF n.val wf (vals out.val) s.val ⦄ := by
  have hpos := numMasks_pos n.val
  unfold expand_into
  step as ⟨nm, hnm⟩
  step as ⟨full, hfull⟩
  step as ⟨ic, hic⟩
  step as ⟨cl, hcl⟩
  apply WP.spec_mono (expand_into_loop_spec n s wf out nm full ic cl 0#u32 hn hnm
    (by rw [hfull, hnm]; rfl) hic hcl hs hinv)
  intro r hr
  rw [hr, expandF, ← hnm]
  simp

theorem next_level_loop_spec (n : U32) (prev : Slice U32) (wf : Bool) (out : alloc.vec.Vec U32)
    (i : Usize) (hn : n.val ≤ 2) (hprev : ∀ y ∈ prev.val, y.val < 2 ^ 16)
    (hinv : Inv (vals out.val)) :
    next_level_loop n prev wf out i ⦃ r =>
      vals r.val = ((vals prev.val).drop i.val).foldl (expandF n.val wf) (vals out.val) ⦄ := by
  unfold next_level_loop
  dsimp only
  split
  · rename_i hlt
    have hi : i.val < prev.val.length := by scalar_tac
    rw [drop_vals_unroll _ _ hi, List.foldl_cons]
    step as ⟨i2, hi2⟩
    have hs : i2.val < 2 ^ 16 := by rw [hi2]; exact hprev _ (List.getElem_mem _)
    step as ⟨out1, hout1⟩
    step as ⟨i3, hi3⟩
    rw [← hi2, ← hout1, ← hi3]
    exact next_level_loop_spec n prev wf out1 i3 hn hprev (by rw [hout1]; exact inv_expandF hn hinv hs)
  · rename_i hlt
    have hi : ¬ i.val < prev.val.length := by scalar_tac
    rw [drop_vals_stop _ _ hi]
    simp
termination_by prev.val.length - i.val
decreasing_by scalar_tac

@[step]
theorem next_level_spec (n : U32) (prev : Slice U32) (wf : Bool) (hn : n.val ≤ 2)
    (hprev : ∀ y ∈ prev.val, y.val < 2 ^ 16) :
    next_level n prev wf ⦃ r => vals r.val = (vals prev.val).foldl (expandF n.val wf) [] ⦄ := by
  unfold next_level
  apply WP.spec_mono (next_level_loop_spec n prev wf _ 0#usize hn hprev (by simpa [vals] using inv_nil))
  intro r hr
  rw [hr]
  simp [vals]

theorem level_loop_spec (n d : U32) (wf : Bool) (cur : alloc.vec.Vec U32) (r : U32) (hn : n.val ≤ 2)
    (hcur : vals cur.val = lvlR n.val wf r.val) (hr : r.val ≤ d.val) :
    level_loop n d wf cur r ⦃ res => vals res.val = lvlR n.val wf d.val ⦄ := by
  unfold level_loop
  split
  · rename_i hlt
    have hprev : ∀ y ∈ (alloc.vec.Vec.deref cur).val, y.val < 2 ^ 16 := by
      intro y hy
      have : y.val ∈ vals cur.val := by
        rw [deref_val] at hy; exact List.mem_map.2 ⟨y, hy, rfl⟩
      rw [hcur] at this
      exact (inv_lvlR hn wf _).2 _ this
    step as ⟨nxt, hnxt⟩
    step as ⟨r1, hr1⟩
    apply level_loop_spec n d wf nxt r1 hn _ (by scalar_tac)
    rw [hnxt, deref_val, hcur, hr1]
    rfl
  · rename_i hlt
    have : r.val = d.val := by scalar_tac
    simp only [WP.spec_ok]
    rw [hcur, this]
termination_by d.val - r.val
decreasing_by scalar_tac

@[step]
theorem level_spec (n d : U32) (wf : Bool) (hn : n.val ≤ 2) :
    level n d wf ⦃ res => vals res.val = lvlR n.val wf d.val ⦄ := by
  unfold level
  step as ⟨cur, hcur⟩
  exact level_loop_spec n d wf cur 0#u32 hn (by rw [hcur]; simp [vals, lvlR]) (by simp)

theorem all_in_loop_spec (fs : Slice U32) (c : U32) (ok1 : Bool) (i : Usize)
    (hfs : ∀ f ∈ fs.val, f.val < 32) :
    all_in_loop fs c ok1 i ⦃ r =>
      r = (ok1 && ((vals fs.val).drop i.val).all fun f => c.val.testBit f) ⦄ := by
  unfold all_in_loop
  dsimp only
  split
  · rename_i hlt
    have hi : i.val < fs.val.length := by scalar_tac
    rw [drop_vals_unroll _ _ hi, List.all_cons]
    step as ⟨i2, hi2⟩
    have h32 : i2.val < 32 := by rw [hi2]; exact hfs _ (List.getElem_mem _)
    step as ⟨i3, hi3, _⟩
    step as ⟨i4, hi4⟩
    have hb : i4 = 0#u32 ↔ c.val.testBit i2.val = false := by
      rw [← bit_zero_iff c i2 i3 hi3, u32_eq_iff, u32_eq_iff, hi4]
    rw [← hi2]
    split
    · rename_i h0
      step as ⟨i5, hi5⟩
      rw [← hi5]
      apply WP.spec_mono (all_in_loop_spec fs c false i5 hfs)
      intro r hr
      rw [hr, hb.1 h0]
      simp
    · rename_i h0
      step as ⟨i5, hi5⟩
      rw [← hi5]
      apply WP.spec_mono (all_in_loop_spec fs c ok1 i5 hfs)
      intro r hr
      have : c.val.testBit i2.val = true := by
        cases h : c.val.testBit i2.val
        · exact absurd (hb.2 h) h0
        · rfl
      rw [hr, this]
      simp
  · rename_i hlt
    have hi : ¬ i.val < fs.val.length := by scalar_tac
    rw [drop_vals_stop _ _ hi]
    simp
termination_by fs.val.length - i.val
decreasing_by all_goals scalar_tac

@[step]
theorem all_in_spec (fs : Slice U32) (c : U32) (hfs : ∀ f ∈ fs.val, f.val < 32) :
    all_in fs c ⦃ r => r = (vals fs.val).all fun f => c.val.testBit f ⦄ := by
  unfold all_in
  apply WP.spec_mono (all_in_loop_spec fs c true 0#usize hfs)
  intro r hr
  rw [hr]
  simp

theorem covers_at_loop_spec (n : U32) (fs : Slice U32) (lv : alloc.vec.Vec U32) (ok1 : Bool)
    (i : Usize) (hn : n.val ≤ 2) (hfs : ∀ f ∈ fs.val, f.val < 32) :
    covers_at_loop n fs lv ok1 i ⦃ r =>
      r = (ok1 || ((vals lv.val).drop i.val).any fun S =>
        (vals fs.val).all fun f => (RedstoneFormal.Domain.closure n.val S).testBit f) ⦄ := by
  unfold covers_at_loop
  dsimp only
  split
  · rename_i hlt
    have hi : i.val < lv.val.length := by
      have : i.val < (alloc.vec.Vec.len lv).val := by scalar_tac
      rwa [alloc.vec.Vec.len_val] at this
    rw [drop_vals_unroll _ _ hi, List.any_cons]
    step as ⟨i2, hi2⟩
    step as ⟨i3, hi3⟩
    step as ⟨b, hb⟩
    rw [← hi2, ← hi3, ← hb]
    split
    · rename_i hbt
      step as ⟨i4, hi4⟩
      rw [← hi4]
      apply WP.spec_mono (covers_at_loop_spec n fs lv true i4 hn hfs)
      intro r hr
      rw [hr, hbt]
      simp
    · rename_i hbt
      step as ⟨i4, hi4⟩
      rw [← hi4]
      apply WP.spec_mono (covers_at_loop_spec n fs lv ok1 i4 hn hfs)
      intro r hr
      rw [hr, not_true_eq_false hbt]
      simp
  · rename_i hlt
    have hi : ¬ i.val < lv.val.length := by
      intro h; apply hlt
      have : i.val < (alloc.vec.Vec.len lv).val := by rw [alloc.vec.Vec.len_val]; exact h
      scalar_tac
    rw [drop_vals_stop _ _ hi]
    simp
termination_by lv.val.length - i.val
decreasing_by all_goals scalar_tac

@[step]
theorem covers_at_spec (n : U32) (fs : Slice U32) (d : U32) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < 32) :
    covers_at n fs d ⦃ r => r = coversAt n.val (vals fs.val) d.val ⦄ := by
  unfold covers_at
  step as ⟨lv, hlv⟩
  apply WP.spec_mono (covers_at_loop_spec n fs lv false 0#usize hn hfs)
  intro r hr
  rw [hr, coversAt, hlv]
  simp only [Bool.false_or]
  exact any_congr_mem (mem_lvlR_false _ _) _

theorem minGatesUpTo_eq (n : Nat) (fs : List Nat) (d r : Nat) :
    minGatesUpTo n fs d r = if coversAt n fs d then d else if r = 0 then d + 1
      else minGatesUpTo n fs (d + 1) (r - 1) := by
  cases r with
  | zero => simp [minGatesUpTo]
  | succ r => simp [minGatesUpTo]

theorem min_gates_loop_spec (n : U32) (fs : Slice U32) (d r res : U32) (d0 : Nat) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < 32) (hc : coversAt n.val (vals fs.val) d0 = true) (hd0 : d0 ≤ 6)
    (hd : d.val ≤ d0) :
    min_gates_loop n fs d r res false ⦃ x => x.val = minGatesUpTo n.val (vals fs.val) d.val r.val ⦄ := by
  unfold min_gates_loop
  simp only [Bool.false_eq_true, ↓reduceIte]
  step as ⟨b, hb⟩
  rw [minGatesUpTo_eq]
  split
  · rename_i hbt
    unfold min_gates_loop
    simp [← hb, hbt]
  · rename_i hbt
    have hbf : coversAt n.val (vals fs.val) d.val = false := by rw [← hb]; simpa using hbt
    have hne : d.val ≠ d0 := by intro h; rw [h, hc] at hbf; exact absurd hbf (by decide)
    simp only [hbf, Bool.false_eq_true, ↓reduceIte]
    split
    · rename_i hr0
      have hr : r.val = 0 := by scalar_tac
      step as ⟨res1, hres1⟩
      unfold min_gates_loop
      simp [hr, hres1]
    · rename_i hr0
      have hr : r.val ≠ 0 := by intro h; apply hr0; exact (u32_eq_iff _ _).2 (by simp [h])
      simp only [hr, ↓reduceIte]
      step as ⟨d1, hd1⟩
      step as ⟨r1, hr1⟩
      rw [← hd1, ← hr1]
      exact min_gates_loop_spec n fs d1 r1 res d0 hn hfs hc hd0 (by omega)
termination_by r.val
decreasing_by scalar_tac

theorem wire_forced_loop_spec (fs : Slice U32) (lv : alloc.vec.Vec U32) (any : Bool) (i : Usize)
    (hfs : ∀ f ∈ fs.val, f.val < 32) :
    wire_forced_loop fs lv any i ⦃ r =>
      r = (any || ((vals lv.val).drop i.val).any fun S => (vals fs.val).all fun f => S.testBit f) ⦄ := by
  unfold wire_forced_loop
  dsimp only
  split
  · rename_i hlt
    have hi : i.val < lv.val.length := by
      have : i.val < (alloc.vec.Vec.len lv).val := by scalar_tac
      rwa [alloc.vec.Vec.len_val] at this
    rw [drop_vals_unroll _ _ hi, List.any_cons]
    step as ⟨i2, hi2⟩
    step as ⟨b, hb⟩
    rw [← hi2, ← hb]
    split
    · rename_i hbt
      step as ⟨i3, hi3⟩
      rw [← hi3]
      apply WP.spec_mono (wire_forced_loop_spec fs lv true i3 hfs)
      intro r hr
      rw [hr, hbt]
      simp
    · rename_i hbt
      step as ⟨i3, hi3⟩
      rw [← hi3]
      apply WP.spec_mono (wire_forced_loop_spec fs lv any i3 hfs)
      intro r hr
      rw [hr, not_true_eq_false hbt]
      simp
  · rename_i hlt
    have hi : ¬ i.val < lv.val.length := by
      intro h; apply hlt
      have : i.val < (alloc.vec.Vec.len lv).val := by rw [alloc.vec.Vec.len_val]; exact h
      scalar_tac
    rw [drop_vals_stop _ _ hi]
    simp
termination_by lv.val.length - i.val
decreasing_by all_goals scalar_tac

@[step]
theorem wire_forced_spec (n : U32) (fs : Slice U32) (d : U32) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < 32) :
    wire_forced n fs d ⦃ r => r = wireForced n.val (vals fs.val) d.val ⦄ := by
  unfold wire_forced
  step as ⟨lv, hlv⟩
  step with wire_forced_loop_spec fs lv false 0#usize hfs as ⟨a, ha⟩
  rw [wireForced, ← any_congr_mem (mem_lvlR_true _ _), ← hlv, ha, List.drop_zero]
  simp only [Bool.false_or]
  cases List.any (vals lv.val) (fun S => (vals fs.val).all fun f => S.testBit f) <;> rfl

theorem meets_all_loop_spec (s f nm : U32) (ok1 : Bool) (m : U32) (h16 : nm.val ≤ 16) :
    meets_all_loop s f nm ok1 m ⦃ r =>
      r = (ok1 && (List.range' m.val (nm.val - m.val)).all fun m =>
        !s.val.testBit m || f.val &&& m != 0) ⦄ := by
  unfold meets_all_loop
  split
  · rename_i hlt
    have hm : m.val < nm.val := by scalar_tac
    rw [range'_unroll hm, List.all_cons]
    step as ⟨i, hi, _⟩
    step as ⟨i1, hi1⟩
    have hb : i1 = 1#u32 ↔ s.val.testBit m.val = true := by
      rw [← bit_one_iff s m i hi, u32_eq_iff, u32_eq_iff, hi1]
    split
    · rename_i h1
      step as ⟨i2, hi2⟩
      have hz : i2 = 0#u32 ↔ f.val &&& m.val = 0 := by
        rw [u32_eq_iff, hi2, UScalar.val_and]; simp
      split
      · rename_i h2
        step as ⟨m1, hm1⟩
        rw [← hm1]
        apply WP.spec_mono (meets_all_loop_spec s f nm false m1 h16)
        intro r hr
        rw [hr]
        simp [hb.1 h1, hz.1 h2]
      · rename_i h2
        step as ⟨m1, hm1⟩
        rw [← hm1]
        apply WP.spec_mono (meets_all_loop_spec s f nm ok1 m1 h16)
        intro r hr
        rw [hr]
        have : (f.val &&& m.val != 0) = true := by
          have h' : f.val &&& m.val ≠ 0 := fun h => h2 (hz.2 h)
          simpa using h'
        simp [hb.1 h1, this]
    · rename_i h1
      step as ⟨m1, hm1⟩
      rw [← hm1]
      apply WP.spec_mono (meets_all_loop_spec s f nm ok1 m1 h16)
      intro r hr
      rw [hr]
      simp [not_true_eq_false (fun h => h1 (hb.2 h))]
  · rename_i hlt
    have hm : ¬ m.val < nm.val := by scalar_tac
    rw [range'_stop hm]
    simp
termination_by nm.val - m.val
decreasing_by all_goals scalar_tac

@[step]
theorem meets_all_spec (n s f : U32) (hn : n.val ≤ 2) :
    meets_all n s f ⦃ r => r = (members n.val s.val).all fun m => f.val &&& m != 0 ⦄ := by
  unfold meets_all
  step as ⟨nm, hnm⟩
  apply WP.spec_mono (meets_all_loop_spec s f nm true 0#u32 (by rw [hnm]; exact numMasks_le _ hn))
  intro r hr
  rw [hr, members, List.all_filter, List.range_eq_range', ← hnm]
  simp

@[step]
theorem supp_ok_spec (n s f : U32) (hn : n.val ≤ 2) (hf : f.val < numMasks n.val) :
    supp_ok n s f ⦃ r => r = suppOk n.val s.val f.val ⦄ := by
  have hf32 : f.val < 32 := by have := lt16_of_lt_numMasks hn hf; omega
  unfold supp_ok
  step as ⟨i, hi, _⟩
  step as ⟨i1, hi1⟩
  have hb : i1 = 0#u32 ↔ s.val.testBit f.val = false := by
    rw [← bit_zero_iff s f i hi, u32_eq_iff, u32_eq_iff, hi1]
  split
  · rename_i h0
    step as ⟨b, hb2⟩
    split
    · rename_i hbt
      step as ⟨i2, hi2⟩
      step as ⟨b1, hb1⟩
      rw [suppOk, hb.1 h0, ← hb2, hbt, ← hb1]
      simp
    · rename_i hbt
      rw [suppOk, hb.1 h0, ← hb2, not_true_eq_false hbt]
      simp
  · rename_i h0
    have : s.val.testBit f.val = true := by
      cases h : s.val.testBit f.val
      · exact absurd (hb.2 h) h0
      · rfl
    rw [suppOk, this]
    simp

theorem any_supp_loop_spec (n s : U32) (fs : Slice U32) (ok1 : Bool) (i : Usize) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    any_supp_loop n s fs ok1 i ⦃ r =>
      r = (ok1 || ((vals fs.val).drop i.val).any (suppOk n.val s.val)) ⦄ := by
  unfold any_supp_loop
  dsimp only
  split
  · rename_i hlt
    have hi : i.val < fs.val.length := by scalar_tac
    rw [drop_vals_unroll _ _ hi, List.any_cons]
    step as ⟨i2, hi2⟩
    have hf : i2.val < numMasks n.val := by rw [hi2]; exact hfs _ (List.getElem_mem _)
    step as ⟨b, hb⟩
    rw [← hi2, ← hb]
    split
    · rename_i hbt
      step as ⟨i3, hi3⟩
      rw [← hi3]
      apply WP.spec_mono (any_supp_loop_spec n s fs true i3 hn hfs)
      intro r hr
      rw [hr, hbt]
      simp
    · rename_i hbt
      step as ⟨i3, hi3⟩
      rw [← hi3]
      apply WP.spec_mono (any_supp_loop_spec n s fs ok1 i3 hn hfs)
      intro r hr
      rw [hr, not_true_eq_false hbt]
      simp
  · rename_i hlt
    have hi : ¬ i.val < fs.val.length := by scalar_tac
    rw [drop_vals_stop _ _ hi]
    simp
termination_by fs.val.length - i.val
decreasing_by all_goals scalar_tac

@[step]
theorem any_supp_spec (n s : U32) (fs : Slice U32) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    any_supp n s fs ⦃ r => r = (vals fs.val).any (suppOk n.val s.val) ⦄ := by
  unfold any_supp
  apply WP.spec_mono (any_supp_loop_spec n s fs false 0#usize hn hfs)
  intro r hr
  rw [hr]
  simp

/-- The test `support_forced` applies to each level set. -/
def suppTest (n : Nat) (fs : List Nat) (S : Nat) : Bool :=
  !(fs.all fun f => (RedstoneFormal.Domain.closure n S).testBit f) || fs.any (suppOk n S)

theorem support_forced_loop_spec (n : U32) (fs : Slice U32) (lv : alloc.vec.Vec U32) (ok1 : Bool)
    (i : Usize) (hn : n.val ≤ 2) (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    support_forced_loop n fs lv ok1 i ⦃ r =>
      r = (ok1 && ((vals lv.val).drop i.val).all (suppTest n.val (vals fs.val))) ⦄ := by
  have hfs32 : ∀ f ∈ fs.val, f.val < 32 := fun f hf => by
    have := lt16_of_lt_numMasks hn (hfs f hf); omega
  unfold support_forced_loop
  dsimp only
  split
  · rename_i hlt
    have hi : i.val < lv.val.length := by
      have : i.val < (alloc.vec.Vec.len lv).val := by scalar_tac
      rwa [alloc.vec.Vec.len_val] at this
    rw [drop_vals_unroll _ _ hi, List.all_cons]
    step as ⟨S, hS⟩
    step as ⟨i2, hi2⟩
    step as ⟨b, hb⟩
    rw [← hS]
    split
    · rename_i hbt
      step as ⟨b1, hb1⟩
      split
      · rename_i hb1t
        step as ⟨i3, hi3⟩
        rw [← hi3]
        apply WP.spec_mono (support_forced_loop_spec n fs lv ok1 i3 hn hfs)
        intro r hr
        rw [hr, suppTest, ← hi2, ← hb, hbt, ← hb1, hb1t]
        simp
      · rename_i hb1t
        step as ⟨i3, hi3⟩
        rw [← hi3]
        apply WP.spec_mono (support_forced_loop_spec n fs lv false i3 hn hfs)
        intro r hr
        rw [hr, suppTest, ← hi2, ← hb, hbt, ← hb1, not_true_eq_false hb1t]
        simp
    · rename_i hbt
      step as ⟨i3, hi3⟩
      rw [← hi3]
      apply WP.spec_mono (support_forced_loop_spec n fs lv ok1 i3 hn hfs)
      intro r hr
      rw [hr, suppTest, ← hi2, ← hb, not_true_eq_false hbt]
      simp
  · rename_i hlt
    have hi : ¬ i.val < lv.val.length := by
      intro h; apply hlt
      have : i.val < (alloc.vec.Vec.len lv).val := by rw [alloc.vec.Vec.len_val]; exact h
      scalar_tac
    rw [drop_vals_stop _ _ hi]
    simp
termination_by lv.val.length - i.val
decreasing_by all_goals scalar_tac

@[step]
theorem support_forced_spec (n : U32) (fs : Slice U32) (bigN : U32) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    support_forced n fs bigN ⦃ r => r = supportForced n.val (vals fs.val) bigN.val ⦄ := by
  unfold support_forced
  split
  · rename_i h0
    have : bigN.val = 0 := by rw [h0]; rfl
    simp [supportForced, this]
  · rename_i h0
    have h1 : 1 ≤ bigN.val := by
      rcases Nat.eq_zero_or_pos bigN.val with h | h
      · exact absurd ((u32_eq_iff _ _).2 (by simp [h])) h0
      · exact h
    step as ⟨lv, hlv⟩
    apply WP.spec_mono (support_forced_loop_spec n fs lv true 0#usize hn hfs)
    intro r hr
    rw [hr, supportForced, hlv]
    simp only [Bool.true_and, h1, decide_true]
    exact all_congr_mem (mem_lvlR_false _ _) _

theorem masks_ok_loop_spec (fs : Slice U32) (nm : U32) (ok1 : Bool) (i : Usize) :
    masks_ok_loop fs nm ok1 i ⦃ r =>
      r = (ok1 && ((vals fs.val).drop i.val).all fun f => decide (f < nm.val)) ⦄ := by
  unfold masks_ok_loop
  dsimp only
  split
  · rename_i hlt
    have hi : i.val < fs.val.length := by scalar_tac
    rw [drop_vals_unroll _ _ hi, List.all_cons]
    step as ⟨i2, hi2⟩
    rw [← hi2]
    split
    · rename_i hge
      step as ⟨i3, hi3⟩
      rw [← hi3]
      apply WP.spec_mono (masks_ok_loop_spec fs nm false i3)
      intro r hr
      have : ¬ i2.val < nm.val := by scalar_tac
      rw [hr]
      simp [this]
    · rename_i hge
      step as ⟨i3, hi3⟩
      rw [← hi3]
      apply WP.spec_mono (masks_ok_loop_spec fs nm ok1 i3)
      intro r hr
      have : i2.val < nm.val := by scalar_tac
      rw [hr]
      simp [this]
  · rename_i hlt
    have hi : ¬ i.val < fs.val.length := by scalar_tac
    rw [drop_vals_stop _ _ hi]
    simp
termination_by fs.val.length - i.val
decreasing_by all_goals scalar_tac

@[step]
theorem masks_ok_spec (n : U32) (fs : Slice U32) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    masks_ok n fs ⦃ r => r = true ⦄ := by
  unfold masks_ok
  step as ⟨nm, hnm⟩
  apply WP.spec_mono (masks_ok_loop_spec fs nm true 0#usize)
  intro r hr
  rw [hr]
  simp only [Bool.true_and, List.all_eq_true, decide_eq_true_eq]
  intro f hf
  obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hf
  rw [hnm]; exact hfs y hy

/-- `min_gates` with the bound `N ≤ 6` that rules out overflow, for every `n ≤ 2`. -/
theorem min_gates_spec_le2 (n : U32) (fs : Slice U32) (fuel : U32) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    min_gates n fs fuel ⦃ r => r.val = minGatesUpTo n.val (vals fs.val) 0 fuel.val ∧ r.val ≤ 6 ⦄ := by
  have hfs32 : ∀ f ∈ fs.val, f.val < 32 := fun f hf => by
    have := lt16_of_lt_numMasks hn (hfs f hf); omega
  obtain ⟨d0, hd0, hc⟩ := covers_exists_le2 (fs := vals fs.val) hn (by
    intro f hf; obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hf; exact hfs y hy)
  unfold min_gates
  apply WP.spec_mono (min_gates_loop_spec n fs 0#u32 fuel 0#u32 d0 hn hfs32 hc hd0 (by simp))
  intro r hr
  rw [zero_u32_val] at hr
  refine ⟨hr, ?_⟩
  rw [hr]
  exact Nat.le_trans (minGates_le hc _ 0 (Nat.zero_le _)) hd0

/-- `min_gates` with the bound `N ≤ 6` that rules out overflow. -/
theorem min_gates_spec (n : U32) (fs : Slice U32) (fuel : U32) (_hn1 : 1 ≤ n.val) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    min_gates n fs fuel ⦃ r => r.val = minGatesUpTo n.val (vals fs.val) 0 fuel.val ∧ r.val ≤ 6 ⦄ :=
  min_gates_spec_le2 n fs fuel hn hfs

/-- `block_bound` for every `n ≤ 2`, including `n = 0`. -/
@[step]
theorem block_bound_spec_le2 (n : U32) (fs : Slice U32) (fuel : U32) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    block_bound n fs fuel ⦃ r => r.val = blockBound n.val (vals fs.val) fuel.val ∧ r.val ≤ 17 ⦄ := by
  have hfs32 : ∀ f ∈ fs.val, f.val < 32 := fun f hf => by
    have := lt16_of_lt_numMasks hn (hfs f hf); omega
  unfold block_bound
  step with min_gates_spec_le2 n fs fuel hn hfs as ⟨N, hN, hN6⟩
  have hblk : (if N = 0#u32 then ok 1#u32 else ok N) ⦃ b =>
      b.val = max 1 N.val ∧ b.val ≤ 6 ⦄ := by
    split
    · rename_i h
      have : N.val = 0 := by rw [h]; rfl
      simp [this]
    · rename_i h
      have : N.val ≠ 0 := fun h' => h ((u32_eq_iff _ _).2 (by simp [h']))
      simp only [WP.spec_ok]
      omega
  step with hblk as ⟨blocks, hbl, hbl6⟩
  step with covers_at_spec n fs N hn hfs32 as ⟨c, hc⟩
  simp only [blockBound, ← hN, ← hbl, ← hc]
  split
  · rename_i hct
    step with wire_forced_spec n fs N hn hfs32 as ⟨w, hw⟩
    rw [← hw]
    split
    · rename_i hwt
      step as ⟨i, hi⟩
      step as ⟨i1, hi1⟩
      step as ⟨r, hr⟩
      simp only [hct, hwt, Bool.and_self, ite_true]
      omega
    · rename_i hwt
      step as ⟨i, hi⟩
      step as ⟨i1, hi1⟩
      step as ⟨r, hr⟩
      simp only [hct, hwt, Bool.and_false, Bool.false_eq_true, ite_false]
      simp only [Bool.not_eq_true] at hwt
      omega
  · rename_i hct
    step as ⟨i, hi⟩
    step as ⟨i1, hi1⟩
    step as ⟨r, hr⟩
    simp only [Bool.not_eq_true] at hct
    simp only [hct, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    omega

theorem block_bound_spec (n : U32) (fs : Slice U32) (fuel : U32) (_hn1 : 1 ≤ n.val) (hn : n.val ≤ 2)
    (hfs : ∀ f ∈ fs.val, f.val < numMasks n.val) :
    block_bound n fs fuel ⦃ r => r.val = blockBound n.val (vals fs.val) fuel.val ∧ r.val ≤ 17 ⦄ :=
  block_bound_spec_le2 n fs fuel hn hfs

/-- `masks_ok` for every `n ≤ 2`, whatever the masks: it checks `f < 2 ^ 2 ^ n`. -/
theorem masks_ok_spec_le2 (n : U32) (fs : Slice U32) (hn : n.val ≤ 2) :
    masks_ok n fs ⦃ r => (r = true ↔ ∀ f ∈ fs.val, f.val < numMasks n.val) ⦄ := by
  unfold masks_ok
  step as ⟨nm, hnm⟩
  apply WP.spec_mono (masks_ok_loop_spec fs nm true 0#usize)
  intro r hr
  rw [hr]
  simp only [Bool.true_and, List.all_eq_true, decide_eq_true_eq, vals]
  simp [hnm]

/-! ## The bridge for every size the crate represents, and for every input

A set of truth-table masks is a `u32` bitset over the `2 ^ 2 ^ n` masks, so the
crate represents exactly `n ≤ 2` (`2 ^ 2 ^ 3 = 256` bits fit no machine word; see
`docs/exact_core_aeneas.md`, section 2.5, for why no fixed-width or `Vec`-of-sets
representation gives a failure-free statement for every `n`). `BoundAgreesLe2`
covers all of `n ≤ 2`, including the constant case `n = 0`. `BoundTotal` covers
every `u32` input: the Rust function never fails, returns the Lean value inside the
represented range and `0` ("no bound") outside it, so `BoundLe` holds for every
input. -/

/-- The bridge for every `n ≤ 2` (proved as `boundAgreesLe2`). -/
def BoundAgreesLe2 : Prop :=
  ∀ (n : U32) (fs : Slice U32) (fuel : U32), n.val ≤ 2 →
    (∀ f ∈ fs.val, f.val < 2 ^ 2 ^ n.val) →
    block_bound_supp n fs fuel ⦃ r =>
      r.val = RedstoneFormal.Domain.blockBoundSupp n.val (vals fs.val) fuel.val ⦄

/-- The Rust function on every input (proved as `boundTotal`). -/
def BoundTotal : Prop :=
  ∀ (n : U32) (fs : Slice U32) (fuel : U32),
    block_bound_supp n fs fuel ⦃ r =>
      r.val = if n.val ≤ 2 ∧ ∀ f ∈ fs.val, f.val < 2 ^ 2 ^ n.val then
        RedstoneFormal.Domain.blockBoundSupp n.val (vals fs.val) fuel.val else 0 ⦄

/-- The Rust value never exceeds the Lean bound (proved as `boundLe`). -/
def BoundLe : Prop :=
  ∀ (n : U32) (fs : Slice U32) (fuel : U32),
    block_bound_supp n fs fuel ⦃ r =>
      r.val ≤ RedstoneFormal.Domain.blockBoundSupp n.val (vals fs.val) fuel.val ⦄

/--
**The bound bridge for every represented size.** For `n ≤ 2` inputs (including
`n = 0`) and masks below `2 ^ 2 ^ n`, the Rust `exact_core::block_bound_supp`
(its Aeneas translation) terminates without failure for every fuel and returns
`Domain.blockBoundSupp n fs fuel`.
-/
theorem boundAgreesLe2 : BoundAgreesLe2 := by
  intro n fs fuel hn hfs
  have hfs' : ∀ f ∈ fs.val, f.val < numMasks n.val := hfs
  unfold block_bound_supp
  split
  · rename_i h
    exfalso
    have : n.val > 2 := by scalar_tac
    omega
  · step with masks_ok_spec n fs hn hfs' as ⟨b, hb⟩
    subst hb
    simp only [ite_true]
    step with min_gates_spec_le2 n fs fuel hn hfs' as ⟨N, hN, hN6⟩
    step with support_forced_spec n fs N hn hfs' as ⟨b1, hb1⟩
    rw [blockBoundSupp, ← hN, ← hb1]
    split
    · rename_i hbt
      step with block_bound_spec_le2 n fs fuel hn hfs' as ⟨i, hi, hi17⟩
      step as ⟨r, hr⟩
      omega
    · rename_i hbt
      step with block_bound_spec_le2 n fs fuel hn hfs' as ⟨i, hi, hi17⟩
      step as ⟨r, hr⟩
      simp only [Bool.not_eq_true] at hbt
      omega

/--
**The bound bridge.** For `1 ≤ n ≤ 2` inputs and masks below `2 ^ 2 ^ n`, the Rust
`exact_core::block_bound_supp` (its Aeneas translation) terminates without failure
for every fuel and returns `Domain.blockBoundSupp n fs fuel`. (A special case of
`boundAgreesLe2`.)
-/
theorem boundAgrees : BoundAgrees := by
  intro n fs fuel hn _hn1 hfs
  exact boundAgreesLe2 n fs fuel hn hfs

/--
**Totality.** On every input (`n : u32`, any slice, any fuel) the Rust
`block_bound_supp` terminates without failure; it returns `blockBoundSupp` when
`n ≤ 2` and every mask is below `2 ^ 2 ^ n`, and `0` otherwise.
-/
theorem boundTotal : BoundTotal := by
  intro n fs fuel
  by_cases hn : n.val ≤ 2
  · by_cases hm : ∀ f ∈ fs.val, f.val < 2 ^ 2 ^ n.val
    · rw [ite_eq_left ⟨hn, hm⟩]
      exact boundAgreesLe2 n fs fuel hn hm
    · rw [ite_eq_right (fun h => hm h.2)]
      unfold block_bound_supp
      split
      · simp
      · step with masks_ok_spec_le2 n fs hn as ⟨b, hb⟩
        have hbf : b = false := by
          cases b
          · rfl
          · exact absurd (hb.1 rfl) hm
        subst hbf
        simp
  · rw [ite_eq_right (fun h => hn h.1)]
    unfold block_bound_supp
    split
    · simp
    · rename_i h
      exfalso
      have : n.val ≤ 2 := by scalar_tac
      exact hn this

/-- **The Rust value is never above the Lean bound**, on every input. Since
`blockBoundSupp` is a sound block lower bound for `n ≥ 1` (`Domain.block_bound_support`),
so is every value the Rust function returns (`rust_bound_sound`). -/
theorem boundLe : BoundLe := by
  intro n fs fuel
  apply WP.spec_mono (boundTotal n fs fuel)
  intro r hr
  rw [hr]
  split
  · exact le_refl _
  · exact Nat.zero_le _

/--
**The Rust bound is a sound block lower bound**, for every `u32` input count and every
fuel. Under the hypotheses of `Domain.block_bound_support` (a finite world with `n ≥ 1`
levers, attached torches and switches, dust on solid blocks, every output implemented),
if the Rust slice holds the outputs' truth-table masks, the Rust `block_bound_supp`
terminates without failure and its value is at most the number of non-air blocks.
-/
theorem rust_bound_sound {w : RedstoneFormal.Physics.World} {cells ts ls : List RedstoneFormal.Physics.Pos}
    {enc : Nat → RedstoneFormal.Physics.Pos → Bool} (n : U32) (fs : Slice U32) (fuel : U32)
    (hfin : RedstoneFormal.Physics.FiniteWorld w cells) (htl : TorchList w ts) (htn : ts.Nodup)
    (hord : TorchOrdered w ts) (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = n.val)
    (hn : 1 ≤ n.val) (hatt : Attached w) (hdust : DustOnSolid w) (henc : LeverBits n.val ls enc)
    (hex : ∀ x, ∃ s, RedstoneFormal.Physics.Settled w s (enc x))
    (outs : List (RedstoneFormal.Physics.Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2)
    (hfs : vals fs.val = outs.map fun of => toMask of.2 (2 ^ n.val)) :
    block_bound_supp n fs fuel ⦃ r => r.val ≤ blocks w cells ⦄ := by
  apply WP.spec_mono (boundLe n fs fuel)
  intro r hr
  rw [hfs] at hr
  exact Nat.le_trans hr (block_bound_support hfin htl htn hord hll hln hlen hn hatt hdust henc hex
    outs hout fuel.val)

end RedstoneAeneas.ExactCoreBridge
