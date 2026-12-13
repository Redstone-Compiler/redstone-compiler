import RedstoneFormal.SearchCheck

/-!
# An extra wire or torch for two-input XOR

A minimal set of distinct torch functions covering XOR consists of masks 1, 2 and 4.
If carry is also required, the unique minimal set adds mask 8. Kernel evaluation checks
the properties used below over all minimum covers. In both sets the XOR output (6)
has to be a wire. At input zero that wire and the levers are off. The torches with
masks 2 and 4 require two distinct powered supports. With no other wire, both supports
must have a lit torch directly underneath, yet only the torch with mask 1 is lit if
there are no duplicates. Either a second wire or an extra torch costs a block.

The proof applies to every realizing world, independent of box, pin rule and fuel.
-/

namespace RedstoneFormal.Search

open RedstoneFormal.Physics RedstoneFormal.Domain

/-- Check a candidate minimum and the properties needed of every tight cover. -/
private def xorCover (fs : List Nat) (d : Nat) : Bool :=
  minGatesUpTo 2 fs 0 d == d &&
    (lvl 2 d).all fun S =>
      !(fs.all fun f => (closure 2 S).testBit f) ||
        (S.testBit 2 && S.testBit 4 && !S.testBit 6 &&
          (members 2 S).all fun m => !m.testBit 0 || m == 1)

private theorem xorCover_three : xorCover [6] 3 = true := by decide +kernel
private theorem xorCover_four : xorCover [6, 8] 4 = true := by decide +kernel

private theorem mask_injective {ts : List Pos} {m : Pos → Nat} (hnd : (ts.map m).Nodup)
    {a b : Pos} (ha : a ∈ ts) (hb : b ∈ ts) (he : m a = m b) : a = b := by
  induction ts with
  | nil => simp at ha
  | cons t ts ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    rcases List.mem_cons.1 ha with rfl | hta <;> rcases List.mem_cons.1 hb with rfl | htb
    · rfl
    · exact (hnd.1 (List.mem_map.2 ⟨_, htb, he.symm⟩)).elim
    · exact (hnd.1 (List.mem_map.2 ⟨_, hta, he⟩)).elim
    · exact ih hnd.2 hta htb

variable {w : World} {cells ts ls : List Pos} {enc : Nat → Pos → Bool}

/-- With every lever and wire off, power can come only from the torch directly below. -/
private theorem torch_below {s : State} {p : Pos} (hll : LeverList w ls)
    (henc : LeverBits 2 ls enc) (hs : Settled w s (enc 0))
    (hw : ∀ q, IsWire w q → obsAt w q s = false)
    (hp : blockPowered w s p = true) :
    (w (p.step .down)).isTorch = true ∧ s.lit (p.step .down) = true := by
  have hdust : ∀ q, (w q).isDust = true → decide (s.level q > 0) = true → False := by
    intro q hq h
    have he : w q = .dust := by cases hq' : w q <;> simp_all [Block.isDust]
    have := hw q (Or.inl he)
    simp [obsAt, hq, h] at this
  simp only [blockPowered, Bool.or_eq_true] at hp
  rcases hp with h | h
  · simp only [strongPowered, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true,
      beq_iff_eq] at h
    obtain ⟨-, (h | ⟨d, -, hr, hl⟩) | ⟨e, -, hsw, hl⟩⟩ := h
    · exact h
    · have := hw _ (Or.inr ⟨d, hr⟩)
      simp [obsAt, hr, Block.isDust, hl] at this
    · obtain ⟨k, -, he⟩ := henc _ (hll.all _ _ hsw)
      have := hs (p.step e.dir.opposite)
      simp [cellSettled, hsw, hl, he] at this
  · simp only [dustPowered, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true] at h
    obtain ⟨-, ⟨hd, hl⟩ | ⟨d, -, hpt, hl⟩⟩ := h
    · exact (hdust _ hd hl).elim
    · simp only [points, Bool.and_eq_true] at hpt
      exact (hdust _ hpt.1 hl).elim

/-- The two different off torches cannot share the one lit torch below their supports. -/
private theorem tight_impossible (htl : TorchList w ts) (hll : LeverList w ls)
    (henc : LeverBits 2 ls enc) (sel : Nat → State) (hs : ∀ x, Settled w (sel x) (enc x))
    (hnd : (ts.map (tmask sel 2)).Nodup)
    (h2 : (setOfL (tmask sel 2) ts).testBit 2 = true)
    (h4 : (setOfL (tmask sel 2) ts).testBit 4 = true)
    (hlit : ∀ m ∈ members 2 (setOfL (tmask sel 2) ts), m.testBit 0 = true → m = 1)
    (hw : ∀ q, IsWire w q → obsAt w q (sel 0) = false) : False := by
  have under : ∀ t ∈ ts, (tmask sel 2 t).testBit 0 = false →
      (supp w t).step .down ∈ ts ∧ tmask sel 2 ((supp w t).step .down) = 1 := by
    intro t ht hoff
    obtain ⟨a, ha⟩ := torch_attach htl ht
    have hst := hs 0 t
    rw [tmask, testBit_toMask] at hoff
    change (sel 0).lit t = false at hoff
    simp [cellSettled, ha, hoff] at hst
    rw [supp_eq ha]
    obtain ⟨htorch, hon⟩ := torch_below hll henc (hs 0) hw hst
    have hu := htl.all _ htorch
    exact ⟨hu, hlit _ (members_of_setOfL (fun u _ => tmask_lt sel 2 u)
      (List.mem_map.2 ⟨_, hu, rfl⟩)) (by rw [tmask, testBit_toMask]; exact hon)⟩
  simp only [testBit_setOfL, List.any_eq_true, decide_eq_true_eq] at h2 h4
  obtain ⟨a, ha, hma⟩ := h2
  obtain ⟨b, hb, hmb⟩ := h4
  obtain ⟨hua, hla⟩ := under a ha (by rw [hma]; decide)
  obtain ⟨hub, hlb⟩ := under b hb (by rw [hmb]; decide)
  have he := mask_injective hnd hua hub (hla.trans hlb.symm)
  have hsupp : supp w a = supp w b := by
    simpa only [step_down_up] using congrArg (fun p => p.step .up) he
  obtain ⟨da, hda⟩ := torch_attach htl ha
  obtain ⟨db, hdb⟩ := torch_attach htl hb
  have hm : tmask sel 2 a = tmask sel 2 b := by
    apply toMask_congr
    intro x _
    rw [(settled_iff.1 (hs x)).1 a, (settled_iff.1 (hs x)).1 b]
    simp only [gateTarget, hda, hdb, ← supp_eq hda, ← supp_eq hdb, hsupp]
  rw [hma, hmb] at hm
  contradiction

/-- Distinct torch functions cost one torch and one solid each. At the minimum,
count the XOR output wire and either a second wire or a duplicate torch. -/
private theorem xor_count (hfin : FiniteWorld w cells) (htl : TorchList w ts)
    (htn : ts.Nodup) (hord : TorchOrdered w ts) (hatt : Attached w)
    (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = 2)
    (henc : LeverBits 2 ls enc) (hex : ∀ x, ∃ s, Settled w s (enc x))
    (outs : List (Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2)
    {fs : List Nat} {d : Nat} (hc : xorCover fs d = true) (h6 : 6 ∈ fs)
    (hfs : fs ⊆ outs.map fun of => toMask of.2 (2 ^ 2)) :
    2 + d + d + 2 ≤ blocks w cells := by
  classical
  let sel : Nat → State := fun x => Classical.choose (hex x)
  have hs : ∀ x, Settled w (sel x) (enc x) := fun x => Classical.choose_spec (hex x)
  let m := tmask sel 2
  let S := setOfL m ts
  let k := dcnt m ts
  have hS : S ∈ lvl 2 k :=
    buildL_lvl ts (trace_build hfin htl hord hll henc sel hs) (fun t _ => tmask_lt sel 2 t)
  have hcov : (fs.all fun f => (closure 2 S).testBit f) = true := by
    apply List.all_eq_true.2
    intro f hf
    obtain ⟨⟨o, φ⟩, hof, rfl⟩ := List.mem_map.1 (hfs hf)
    exact trace_cover hfin htl hord hll henc sel hs (hout _ hof).2
  have hcovered : coversAt 2 fs k = true := List.any_eq_true.2 ⟨_, hS, hcov⟩
  simp only [xorCover, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hc
  have hdk := minGatesUpTo_le 2 fs d 0 k (Nat.zero_le _) hcovered
  rw [hc.1] at hdk
  obtain ⟨reps, hsub, hlenr, hsn, hsolid⟩ := trace_reps (n := 2) htl hatt sel hs
  obtain ⟨hbn, hbk⟩ := base_facts htl htn hll hln hsn hsolid
  let B := ls ++ ts ++ reps.map (supp w)
  have hlenB : B.length = 2 + ts.length + k := by
    simp only [B, List.length_append, List.length_map, hlen, hlenr, k, m]
  have hkt : k ≤ ts.length := Nat.le_trans (Nat.le_of_eq hlenr.symm) hsub.length_le
  by_cases hk : d < k
  · have hb : B.length ≤ blocks w cells :=
      length_le_blocks hfin hbn (fun p hp => baseKind_ne_air (hbk p hp))
    omega
  have he : k = d := by omega
  have ht := hc.2 S (he ▸ hS)
  rw [hcov] at ht
  simp only [Bool.not_true, Bool.false_or, Bool.and_eq_true, Bool.not_eq_true',
    List.all_eq_true, Bool.or_eq_true, beq_iff_eq] at ht
  obtain ⟨⟨⟨h2, h4⟩, hno⟩, hl⟩ := ht
  -- The XOR output cannot be a torch. It is a wire outside the base list.
  obtain ⟨⟨o, φ⟩, hof, hmask⟩ := List.mem_map.1 (hfs h6)
  change toMask φ (2 ^ 2) = 6 at hmask
  have himp : ImplementsAll w enc (obsAt w o) φ := (hout _ hof).2
  have how : IsWire w o := by
    rcases (hout _ hof).1 with h | h | ⟨a, ha⟩
    · exact Or.inl h
    · exact Or.inr h
    · have hot := htl.all o (by simp [ha, Block.isTorch])
      have hm : m o = 6 := by
        rw [← hmask]
        apply toMask_congr
        intro x _
        rw [← (himp x).2 _ (hs x)]
        simp [obsAt, ha, Block.isDust]
      have : S.testBit 6 = true := by
        rw [show S = setOfL m ts from rfl, testBit_setOfL]
        exact List.any_eq_true.2 ⟨_, hot, decide_eq_true hm⟩
      exact (Bool.false_ne_true (hno.symm.trans this)).elim
  have hnb : ∀ q, IsWire w q → q ∉ B :=
    fun q hq hb => not_baseKind_wire hq (hbk q hb)
  by_cases hmore : ∃ q, IsWire w q ∧ q ≠ o
  · obtain ⟨q, hq, hqo⟩ := hmore
    have hb : B.length + 2 ≤ blocks w cells :=
      count_two hfin hbn hbk hqo (hnb q hq) (hnb o how) (wire_ne_air hq) (wire_ne_air how)
    omega
  have hcount : (o :: B).length ≤ blocks w cells := by
    apply length_le_blocks hfin (List.nodup_cons.2 ⟨hnb o how, hbn⟩)
    intro p hp
    rcases List.mem_cons.1 hp with rfl | h
    · exact wire_ne_air how
    · exact baseKind_ne_air (hbk p h)
  rw [List.length_cons] at hcount
  by_cases hdup : k < ts.length
  · omega
  obtain ⟨rs, hrs, hnd, hlenrs, -⟩ := reps_exist m ts
  have hre : rs = ts := hrs.eq_of_length (hlenrs.trans (show k = ts.length by omega))
  rw [hre] at hnd
  exfalso
  apply tight_impossible htl hll henc sel hs hnd h2 h4
  · intro u hu hon
    exact (hl u hu).resolve_left (by simp [hon])
  · intro q hq
    have hqo : q = o := Classical.byContradiction fun h => hmore ⟨q, hq, h⟩
    rw [hqo, (himp 0).2 _ (hs 0)]
    have hzero := congrArg (fun m => Nat.testBit m 0) hmask
    change (toMask φ (2 ^ 2)).testBit 0 = false at hzero
    rw [testBit_toMask] at hzero
    exact hzero

/-- A floor computed from just the XOR and carry outputs of a two-input problem. -/
def xorFloor (I : Instance) : Nat :=
  if I.n == 2 && (outMasks I).any (· == 6) then
    if (outMasks I).any (· == 8) then 12 else 10
  else 0

/-- **Every realization meets the XOR floor**, even when additional outputs are required. -/
theorem xorFloor_sound {I : Instance} (hr : Realizes I w) :
    xorFloor I ≤ blocks w I.box.cells := by
  unfold xorFloor
  split
  · rename_i h
    simp only [Bool.and_eq_true, beq_iff_eq, List.any_eq_true, exists_eq_right] at h
    obtain ⟨hn, hx⟩ := h
    have hcopy := hr
    obtain ⟨-, ⟨_, stage, hst⟩, hatt, -, -, ls, enc, outs, hll, hln, hlen, henc, hex, hmap,
      hout⟩ := hcopy
    let us := I.box.cells.filter fun p => (w p).isTorch
    let ts := us.mergeSort fun a b => decide (stage a ≤ stage b)
    have hp : ts.Perm us := List.mergeSort_perm us _
    have htl : TorchList w ts := by
      refine ⟨fun p ht => hp.mem_iff.2 (List.mem_filter.2 ⟨hr.mem_cells ?_, ht⟩),
        fun t ht => (List.mem_filter.1 (hp.mem_iff.1 ht)).2⟩
      intro ha
      rw [ha] at ht
      cases ht
    have htn : ts.Nodup := hp.nodup_iff.2 (List.Pairwise.sublist List.filter_sublist
      (Box.cells_nodup _))
    have hord : TorchOrdered w ts := torchOrdered_of_staged hst htl.gate (stage_sorted stage us)
    have hm : (outs.map fun of => toMask of.2 (2 ^ 2)) = outMasks I := by
      rw [outMasks, ← hmap, hn, List.map_map]
      rfl
    rw [hn] at hlen henc
    have hcount := @xor_count w I.box.cells ts ls enc hr.finite htl htn hord hatt hll hln
      hlen henc hex outs hout
    split
    · rename_i hc
      simp only [List.any_eq_true, beq_iff_eq, exists_eq_right] at hc
      apply hcount xorCover_four (by decide)
      rw [hm]
      intro f hf
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
      rcases hf with rfl | rfl
      · exact hx
      · exact hc
    · apply hcount xorCover_three (by decide)
      rw [hm]
      intro f hf
      simp only [List.mem_singleton] at hf
      exact hf.symm ▸ hx
  · exact Nat.zero_le _

end RedstoneFormal.Search
