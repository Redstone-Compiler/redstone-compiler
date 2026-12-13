import RedstoneFormal.SpecAnytime
import Std.Data.HashSet.Lemmas

/-!
# Free-OR lower bound for the three-input full adder

Start with input masks alone. Every distinct torch can add the complement
of any available OR. Two sets of torches with the same OR closure have
the same successors under this relaxation, so the search only keeps the
closures. It checks through six additions. A separate wire-free argument
shows that parity and its complement can never be the first of the pair
to appear in a trace where each gate reads at most one earlier torch.

`check_sound` transfers a successful evaluation of `check` to the existing
`Spec` static block bound. The executable evaluates the premise using compiled
Lean after replay of the tree. No layout or search history is required.
-/

namespace RedstoneFormal.Spec.FullAdderBound

open Physics Domain Search Search.Lib

private def targets := [150, 232]

/-- Fold over the active masks alone. -/
private def extend (C g : Nat) (ms : List Nat) : Nat :=
  ms.foldl (fun acc m => acc ||| (1 <<< (m ||| g))) C

private theorem extend_eq (C g : Nat) :
    extend C g (members 3 C) = addOr 3 C g := by
  simp only [extend, members, List.foldl_filter, Nat.shiftLeft_eq, Nat.one_mul, addOr]

private theorem extend_rev {C g x : Nat} (ms : List Nat) (h : (extend C g ms).testBit x = true) :
    C.testBit x = true ∨ ∃ m ∈ ms, m ||| g = x := by
  induction ms using snoc_induction with
  | h0 => exact Or.inl h
  | h1 ms m ih =>
    simp only [extend, List.foldl_append, List.foldl_cons, List.foldl_nil,
      Nat.shiftLeft_eq, Nat.one_mul, testBit_or_two_pow, Bool.or_eq_true, decide_eq_true_eq] at h
    rcases h with h | h
    · rcases ih (by simpa only [extend, Nat.shiftLeft_eq, Nat.one_mul] using h) with h | ⟨y, hy, he⟩
      · exact Or.inl h
      · exact Or.inr ⟨y, List.mem_append_left _ hy, he⟩
    · exact Or.inr ⟨m, by simp, h⟩

/-- Every mask in the computed closure really is an OR of selected generators. -/
private theorem closure_rev (gs : List Nat) (x : Nat) (h : (cloOf 3 gs).testBit x = true) :
    ∃ l : List Nat, (∀ i ∈ l, i ∈ gs) ∧ orOf l = x := by
  induction gs using snoc_induction generalizing x with
  | h0 =>
    change ((2 : Nat) ^ 0).testBit x = true at h
    rw [Nat.testBit_two_pow, decide_eq_true_eq] at h
    exact ⟨[], fun _ hi => hi, h⟩
  | h1 gs g ih =>
    rw [show cloOf 3 (gs ++ [g]) = addOr 3 (cloOf 3 gs) g by simp [cloOf], ← extend_eq] at h
    rcases extend_rev _ h with hc | ⟨m, hm, rfl⟩
    · obtain ⟨l, hl, rfl⟩ := ih x hc
      exact ⟨l, fun i hi => List.mem_append_left _ (hl i hi), rfl⟩
    · obtain ⟨l, hl, rfl⟩ := ih m (List.mem_filter.1 hm).2
      refine ⟨l ++ [g], ?_, by simp [orOf_append, show orOf [g] = g by simp [orOf]]⟩
      intro i hi
      rcases List.mem_append.1 hi with hi | hi
      · exact List.mem_append_left _ (hl i hi)
      · exact List.mem_append_right _ hi

private theorem closure_subset {as bs : List Nat}
    (hb : ∀ g ∈ bs, g < numMasks 3) (sub : ∀ g ∈ as, g ∈ bs)
    {x : Nat} (hx : (cloOf 3 as).testBit x = true) :
    (cloOf 3 bs).testBit x = true := by
  obtain ⟨l, hl, rfl⟩ := closure_rev as x hx
  exact cloOf_orOf hb (fun i hi => sub i (hl i hi))

private theorem insert_eq (S g : Nat) (hg : g < numMasks 3) :
    closure 3 (S ||| 2 ^ g) = addOr 3 (closure 3 S) g := by
  let a := inputMasks 3 ++ members 3 (S ||| 2 ^ g)
  let b := (inputMasks 3 ++ members 3 S) ++ [g]
  have ha : ∀ i ∈ a, i < numMasks 3 := by
    intro i hi
    rcases List.mem_append.1 hi with hi | hi
    · exact inputMasks_lt _ _ hi
    · exact members_lt _ _ _ hi
  have he (i : Nat) : i ∈ a ↔ i ∈ b := by
    simp only [a, b, members, List.mem_append, List.mem_singleton, List.mem_filter,
      List.mem_range, testBit_or_two_pow, Bool.or_eq_true, decide_eq_true_eq]
    by_cases h : i = g
    · simp [h, hg]
    · simp [h, Ne.symm h]
  have hb : ∀ i ∈ b, i < numMasks 3 := fun i hi => ha i ((he i).2 hi)
  change cloOf 3 a = _
  rw [show addOr 3 (closure 3 S) g = cloOf 3 b by simp [b, closure, cloOf]]
  apply Nat.eq_of_testBit_eq
  intro i
  exact Bool.eq_iff_iff.2 ⟨closure_subset hb (fun x => (he x).1),
    closure_subset ha (fun x => (he x).2)⟩

/-- Include the parent, so a level represents *at most* that many additions.
A redundant function is allowed, which only enlarges the search space. -/
private def children (C : Nat) : List Nat :=
  let ms := members 3 C
  C :: ms.map fun m => extend C (fullMask 3 ^^^ m) ms

private def layers : Nat → List Nat
  | 0 => [closure 3 0]
  | n + 1 => (Std.HashSet.ofList ((layers n).flatMap children)).toList

private theorem layer_succ {C d : Nat} (h : C ∈ layers d) {D : Nat} (hi : D ∈ children C) :
    D ∈ layers (d + 1) := by
  rw [layers, Std.HashSet.mem_toList, Std.HashSet.mem_ofList, List.contains_iff_mem]
  exact List.mem_flatMap.2 ⟨C, h, hi⟩

private theorem lift_step {S D : Nat} (hd : D ∈ expand 3 S) : closure 3 D ∈ children (closure 3 S) := by
  simp only [expand, List.mem_map, List.mem_filter, List.mem_range, stepOk, Bool.and_eq_true,
      decide_eq_true_eq] at hd
  obtain ⟨g, ⟨hg, _, he⟩, rfl⟩ := hd
  apply List.mem_cons_of_mem
  exact List.mem_map.2 ⟨fullMask 3 ^^^ g, List.mem_filter.2 ⟨List.mem_range.2 (fullMask_xor_lt hg), he⟩,
    by rw [fullMask_xor_xor hg, extend_eq, insert_eq _ _ hg]⟩

private theorem level_complete {d S : Nat} (hs : S ∈ lvl 3 d) :
    closure 3 S ∈ layers d := by
  induction d generalizing S with
  | zero =>
    rw [lvl, List.mem_singleton] at hs
    simp [hs, layers]
  | succ d ih =>
    rw [lvl, List.mem_eraseDups, List.mem_flatMap] at hs
    obtain ⟨s, hs, hd⟩ := hs
    exact layer_succ (ih hs) (lift_step hd)

private theorem lift_le {C i j : Nat} (h : C ∈ layers i) (le : i ≤ j) : C ∈ layers j := by
  induction le with
  | refl => exact h
  | step _ ih => exact layer_succ ih (List.mem_cons_self ..)

/-- A new mask must include the added generator. On the final step
look for a matching OR directly, without allocating the child bitset. -/
private def possible (C : Nat) (ms : List Nat) (g f : Nat) : Bool :=
  C.testBit f || ((f ||| g) == f && ms.any fun m => (m ||| g) == f)

private theorem possible_of_bit {C g f : Nat} {ms : List Nat}
    (h : (extend C g ms).testBit f = true) : possible C ms g f = true := by
  rcases extend_rev ms h with h | ⟨m, hm, rfl⟩
  · simp [possible, h]
  · simp only [possible, Bool.or_eq_true, Bool.and_eq_true]
    exact .inr ⟨by simp [Nat.or_assoc], List.any_eq_true.2 ⟨m, hm, by simp⟩⟩

private def misses (C : Nat) : Bool :=
  let ms := members 3 C
  !(targets.all C.testBit) && ms.all fun m =>
    !(targets.all (possible C ms (fullMask 3 ^^^ m)))

private def noCover (depth : Nat) : Bool := (layers depth).all misses

private theorem no_cover (ok : noCover 5 = true) (d : Nat) (le : d ≤ 6) :
    coversAt 3 targets d = false := by
  rw [coversAt, List.any_eq_false]
  intro S hs h
  have h' : closure 3 S ∈ layers (5 + 1) := lift_le (level_complete hs) le
  rw [layers, Std.HashSet.mem_toList, Std.HashSet.mem_ofList, List.contains_iff_mem,
    List.mem_flatMap] at h'
  obtain ⟨C, hc, hc'⟩ := h'
  have hmiss := List.all_eq_true.1 ok _ hc
  simp only [misses, Bool.and_eq_true] at hmiss
  obtain ⟨hc₀, hc₁⟩ := hmiss
  rcases List.mem_cons.1 hc' with he | he
  · subst C
    simp [h] at hc₀
  · obtain ⟨m, hm, he⟩ := List.mem_map.1 he
    have hn := List.all_eq_true.1 hc₁ _ hm
    rw [← he] at h
    rw [Bool.not_eq_true'] at hn
    exact (Bool.eq_false_iff.1 hn)
      (List.all_eq_true.2 fun f hf => possible_of_bit (List.all_eq_true.1 h _ hf))

/-! ## One more block is needed for wiring

An OR of nonempty input masks cannot be contained in parity or its
complement. With one available torch, the only way to form either of
these masks is to already have it. -/

private def inputs := cloOf 3 (inputMasks 3)

private theorem inputs_clean :
    inputs.testBit 150 = false ∧ inputs.testBit 105 = false ∧
    (members 3 inputs).all (fun m => m == 0 || ((m ||| 150) != 150 && (m ||| 105) != 105)) = true := by
  decide +kernel

private theorem need_prior {h f : Nat} (hf : f = 150 ∨ f = 105)
    (hit : (cloOf 3 (inputMasks 3 ++ [h])).testBit f = true) : h = f := by
  rw [show cloOf 3 (inputMasks 3 ++ [h]) = addOr 3 inputs h by simp [inputs, cloOf],
    ← extend_eq] at hit
  obtain ⟨hp, hn, hclean⟩ := inputs_clean
  rcases extend_rev _ hit with hit | ⟨m, hm, he⟩
  · rcases hf with rfl | rfl <;> simp [hp, hn] at hit
  · have hsub : m ||| f = f := by rw [← he, ← Nat.or_assoc, Nat.or_self]
    have hz := List.all_eq_true.1 hclean _ hm
    rw [Bool.or_eq_true] at hz
    rcases hz with hz | hz
    · simpa [beq_iff_eq.1 hz] using he
    · rcases hf with rfl | rfl <;> simp [hsub] at hz

private theorem wire_free_excludes {d S : Nat} (hs : S ∈ lvlWF 3 d) :
    S.testBit 150 = false ∧ S.testBit 105 = false := by
  induction d generalizing S with
  | zero =>
    rw [lvlWF, List.mem_singleton] at hs
    simp [hs]
  | succ d ih =>
    simp only [lvlWF, List.mem_eraseDups, List.mem_flatMap, expandWF, List.mem_map,
      List.mem_filter, wfStepOk, Bool.and_eq_true, List.any_eq_true] at hs
    obtain ⟨s, hs, g, ⟨_, _, h, hh, hok⟩, rfl⟩ := hs
    obtain ⟨hp, hn⟩ := ih hs
    have hne : h ≠ 150 ∧ h ≠ 105 := by
      rcases List.mem_cons.1 hh with rfl | hh
      · decide
      · have he := (List.mem_filter.1 hh).2
        constructor <;> intro e <;> subst h <;> simp [hp, hn] at he
    have hgp : g ≠ 150 := by
      intro he
      subst g
      exact hne.2 (need_prior (Or.inr (by decide)) hok)
    have hgn : g ≠ 105 := by
      intro he
      subst g
      exact hne.1 (need_prior (Or.inl (by decide)) hok)
    simp [hp, hn, hgp, hgn]

private theorem wire (d : Nat) : wireForced 3 targets d = true := by
  rw [wireForced, Bool.not_eq_true', List.any_eq_false]
  intro S hs
  simp [targets, (wire_free_excludes hs).1]

private theorem min_aux (ok : noCover 5 = true) (fuel d : Nat) (he : d + fuel = 7) :
    minGatesUpTo 3 targets d fuel = if coversAt 3 targets 7 then 7 else 8 := by
  induction fuel generalizing d with
  | zero => simp [show d = 7 by omega, minGatesUpTo]
  | succ fuel ih =>
    rw [minGatesUpTo, no_cover ok d (by omega)]
    simpa using ih (d + 1) (by omega)

private theorem le_supp (n k : Nat) (fs : List Nat) :
    blockBound n fs k ≤ blockBoundSupp n fs k :=
  Nat.le_add_right _ _

private theorem count (covers wired : Nat → Bool) (n : Nat)
    (eq : n = if covers 7 then 7 else 8) (wf : ∀ d, wired d = true) :
    18 ≤ 3 + n + max 1 n + (if covers n && wired n then 1 else 0) := by
  split at eq
  · rename_i hit
    simp [eq, hit, wf]
  · subst n
    omega

private theorem count_bound (fs : List Nat) (fuel : Nat)
    (eq : minGatesUpTo 3 fs 0 fuel = if coversAt 3 fs 7 then 7 else 8)
    (wf : ∀ d, wireForced 3 fs d = true) : 18 ≤ blockBound 3 fs fuel :=
  count (coversAt 3 fs) (wireForced 3 fs) (minGatesUpTo 3 fs 0 fuel) eq wf

/-- Every accepted run yields a bound for every box and pin rule.
Three levers, seven distinct torches, their seven distinct solid supports,
and at least one wire (or additional torches and supports) are necessary. -/
private theorem mask_bound (ok : noCover 5 = true) {P : PinRule} {bx : Box} {w : World}
    (h : Spec P (ttInst bx 3 targets) w) : 18 ≤ blocks w bx.cells := by
  have hle := spec_static_bound h (show 1 ≤ 3 by decide) 7
  change blockBoundSupp 3 targets 7 ≤ blocks w bx.cells at hle
  apply Nat.le_trans _ hle
  clear hle h
  apply Nat.le_trans _ (le_supp 3 7 targets)
  exact count_bound targets 7 (min_aux ok 7 0 rfl) wire

/-- Select the same three input bits and two output masks as the anytime
checker. The lower bound is independent of the box dimensions. -/
def matchesAdder (n : Nat) (masks : List Nat) : Bool :=
  n == 3 && (masks == targets || masks == [232, 150])

-- Keep the closed computation out of module initialization for other instances.
set_option compiler.extract_closed false in
def check (n : Nat) (masks : List Nat) : Bool := matchesAdder n masks && noCover 5

/-- The output order is immaterial. A witness in carry-first order gives
a sum-first witness on exactly the same world by reversing observations. -/
theorem check_sound (n : Nat) (masks : List Nat) (ok : check n masks = true)
    {P : PinRule} {bx : Box} {w : World}
    (hw : Spec P (ttInst bx n masks) w) : 18 ≤ blocks w bx.cells := by
  simp only [check, matchesAdder, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at ok
  obtain ⟨⟨hn, ho⟩, hc⟩ := ok
  rw [hn] at hw
  apply mask_bound hc (P := P)
  rcases ho with ho | ho <;> rw [ho] at hw
  · exact hw
  · obtain ⟨hin, hs, hac, hp, ls, enc, outs, hl, hnd, hlen, hb, hi, hex, hm, hout⟩ := hw
    refine ⟨hin, hs, hac, hp, ls, enc, outs.reverse, hl, hnd, hlen, hb, hi, hex, ?_,
      fun o ho => hout o (List.mem_reverse.1 ho)⟩
    rw [List.map_reverse, hm]
    rfl

#guard matchesAdder 3 [150, 232]
#guard matchesAdder 3 [232, 150]
#guard !matchesAdder 2 [150, 232]
#guard !matchesAdder 3 [150, 231]
#guard !matchesAdder 3 [150, 232, 232]

open RedstoneFormal.Search.Anytime

/-- Strengthen only a successful replay. This bound cannot justify a tree leaf. -/
def replay (bx : Box) (n : Nat) (masks : List Nat) (cert : Cert) (threads par : Nat) : Option LB :=
  (checkSpecMinPar ⟨bx, n, masks.map (SearchTreeFormat.maskFn n)⟩ cert threads par).map
    fun v => if check n masks then v.max (.val 18) else v

theorem replay_sound {bx : Box} {n : Nat} {masks : List Nat} {cert : Cert} {threads par : Nat}
    {v : LB} (hc : replay bx n masks cert threads par = some v)
    {P : PinRule} {w : World} (hw : Spec P (ttInst bx n masks) w) :
    v.Below (blocks w bx.cells) := by
  unfold replay at hc
  obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.1 hc
  rw [maskInst_eq] at hu
  have h := checkSpecMinPar_sound hu hw
  split
  · rename_i ok
    exact LB.below_max h (check_sound n masks ok hw)
  · exact h

theorem interval {P : PinRule} {bx : Box} {n : Nat} {masks : List Nat} {U : Nat}
    {cells : List (Pos × Nat)} {σ : List Nat} {cert : Cert} {threads par L : Nat}
    (hw : specWitOk P ⟨bx, n, masks.map (SearchTreeFormat.maskFn n)⟩ U cells σ = true)
    (hc : replay bx n masks cert threads par = some (.val L)) :
    ∃ c, SpecOpt P (ttInst bx n masks) c ∧ L ≤ c ∧ c ≤ U := by
  rw [maskInst_eq] at hw
  obtain ⟨hs, hb⟩ := specWitOk_sound (ttInst_periodic _ _ _) hw
  obtain ⟨c, hopt, hcU⟩ := specOpt_exists U ⟨_, hs, Nat.le_of_eq hb⟩
  refine ⟨c, hopt, ?_, hcU⟩
  obtain ⟨⟨w, hwc, hwb⟩, -⟩ := hopt
  rw [← hwb]
  exact replay_sound hc hwc

end RedstoneFormal.Spec.FullAdderBound
