import RedstoneFormal.SearchCheckS1

/-!
# Track S2: the quota leaf

`blockBoundSupp` (`bound` leaf) is a number for the whole instance and does not look
at the partial assignment. The **quota leaf** does. The proof of `block_bound_sound`
finds, in every realizing layout, disjoint groups of non-air cells: the `n` levers,
at least `N` torches, at least `max 1 N` solid blocks and (when forced) a wire, where
`N = minGatesUpTo n fs 0 fuel`; or, when the layout uses more than `N` torch
functions, at least `N + 1` torches and `N + 1` solid blocks (`block_parts`,
`quota_alt`). A partial assignment fixes a set `F` of cells that cannot be air. Group
`K` puts at most `|F ∩ allow K|` of its cells into `F`, so at least
`q_K − |F ∩ allow K|` lie outside `F`, in distinct cells:

  `blocks w ≥ |F| + Σ_K (q_K − |F ∩ allow K|)`        (`quotaVal_le_blocks`).

The leaf `quotaOk` accepts when both alternatives exceed the budget
(`quota_sound`). At the root (`F = ∅`) it is `blockBound` again; deeper it adds
every forced cell that cannot host a group quota.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

section Parts

variable {w : World} {cells ts ls : List Pos} {n : Nat} {enc : Nat → Pos → Bool}

/--
**The groups of `block_bound_sound`, before counting.** The torch functions number
`d` (covering, at most the torches), `max 1 d` distinct solid blocks, and a wire list
that is empty only if a wire-free set of `d` functions builds every output. The proof
is that of `block_bound_sound` up to its final count.
-/
theorem block_parts (hfin : FiniteWorld w cells) (htl : TorchList w ts) (htn : ts.Nodup)
    (hord : TorchOrdered w ts) (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = n)
    (hn : 1 ≤ n) (hatt : Attached w) (henc : LeverBits n ls enc)
    (hex : ∀ x, ∃ s, Settled w s (enc x))
    (outs : List (Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2) :
    ∃ (d : Nat) (sols wires : List Pos),
      coversAt n (outs.map fun of => toMask of.2 (2 ^ n)) d = true ∧ d ≤ ts.length ∧
      sols.Nodup ∧ (∀ q ∈ sols, w q = .solid) ∧ max 1 d ≤ sols.length ∧
      wires.Nodup ∧ (∀ q ∈ wires, IsWire w q) ∧
      (wires.length = 0 → (lvlWF n d).any
        (fun S => (outs.map fun of => toMask of.2 (2 ^ n)).all fun f => S.testBit f) = true) := by
  classical
  let sel : Nat → State := fun x => Classical.choose (hex x)
  have hsel : ∀ x, Settled w (sel x) (enc x) := fun x => Classical.choose_spec (hex x)
  let mk : Pos → Nat := fun t => toMask (fun x => (sel x).lit t) (2 ^ n)
  have hmk : ∀ t ∈ ts, mk t < numMasks n := fun t _ => toMask_lt_numMasks n _
  have hlev : ∀ p ∈ ls, toMask (fun x => enc x p) (2 ^ n) ∈ inputMasks n := by
    intro p hp
    obtain ⟨k, hk, hx⟩ := henc p hp
    rw [toMask_congr (ψ := fun x => x.testBit k) (fun x _ => hx x)]
    exact List.mem_map.2 ⟨k, List.mem_range.2 hk, rfl⟩
  -- The OR over levers of a read set, as masks.
  have hlevOr : ∀ (c : Pos → Bool), ∃ selIn : List Nat, (∀ g ∈ selIn, g ∈ inputMasks n) ∧
      toMask (fun x => ls.any fun p => enc x p && c p) (2 ^ n) = orOf selIn := by
    intro c
    refine ⟨(ls.filter c).map fun p => toMask (fun x => enc x p) (2 ^ n), ?_, ?_⟩
    · intro g hg
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hg
      exact hlev p (List.mem_filter.1 hp).1
    · rw [← toMask_any]
      congr 1; funext x; congr 1; funext p; exact Bool.and_comm _ _
  -- The OR over torches of a read set, as masks.
  have htorOr : ∀ (l : List Pos) (c : Pos → Bool),
      toMask (fun x => l.any fun u => (sel x).lit u && c u) (2 ^ n) = orOf ((l.filter c).map mk) := by
    intro l c
    rw [← toMask_any]
    congr 1; funext x; congr 1; funext u; exact Bool.and_comm _ _
  -- Torch masks: the trace.
  have hstep : ∀ pre t post, ts = pre ++ t :: post → ∃ selIn : List Nat,
      (∀ g ∈ selIn, g ∈ inputMasks n) ∧
      mk t = fullMask n ^^^ (orOf selIn ||| orOf ((pre.filter (RT w ts cells (supp w t))).map mk)) := by
    intro pre t post he
    obtain ⟨a, ha⟩ := torch_attach htl (t := t) (by rw [he]; simp)
    obtain ⟨selIn, hIn, hOr⟩ := hlevOr (RL w ts cells (supp w t))
    refine ⟨selIn, hIn, ?_⟩
    have hx : ∀ x, (sel x).lit t = !((ls.any fun p => enc x p && RL w ts cells (supp w t) p) ||
        (pre.any fun u => (sel x).lit u && RT w ts cells (supp w t) u)) := by
      intro x
      rw [supp_eq ha]
      exact torch_nor hfin htl hord hll (hsel x) he ha
    show toMask (fun x => (sel x).lit t) (2 ^ n) = _
    rw [show (fun x => (sel x).lit t) = _ from funext hx, toMask_not, toMask_or, hOr, htorOr]
  have hbuild : BuildL n mk false ts := by
    intro pre t post he
    obtain ⟨selIn, hIn, heq⟩ := hstep pre t post he
    refine ⟨selIn, _, hIn, ?_, by simp, heq⟩
    intro g hg
    obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hg
    exact List.mem_map.2 ⟨u, (List.mem_filter.1 hu).1, rfl⟩
  let S := setOfL mk ts
  let d := dcnt mk ts
  have hS : S ∈ lvl n d := buildL_lvl ts hbuild hmk
  let fs := outs.map fun of => toMask of.2 (2 ^ n)
  -- Every output mask is an OR of inputs and torch masks.
  have hcovf : ∀ f ∈ fs, (closure n S).testBit f = true := by
    intro f hf
    obtain ⟨⟨o, φ⟩, hof, rfl⟩ := List.mem_map.1 hf
    have himp := (hout _ hof).2
    obtain ⟨selIn, hIn, hOr⟩ := hlevOr (fun p => obsAt w o (plfp w ts boff cells (delta p)))
    have hx : ∀ x, φ x = ((ls.any fun p => enc x p && obsAt w o (plfp w ts boff cells (delta p))) ||
        (ts.any fun u => (sel x).lit u && obsAt w o (plfp w ts (delta u) cells boff))) :=
      fun x => output_or hfin htl hord hll himp (hsel x)
    show (closure n S).testBit (toMask φ (2 ^ n)) = true
    rw [show φ = _ from funext hx, toMask_or, hOr, htorOr, ← orOf_append]
    apply cloOf_orOf
    · intro g hg
      rcases List.mem_append.1 hg with hg | hg
      · exact inputMasks_lt n g hg
      · exact members_lt n _ g hg
    · intro g hg
      rcases List.mem_append.1 hg with hg | hg
      · exact List.mem_append_left _ (hIn g hg)
      · apply List.mem_append_right
        obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hg
        exact members_of_setOfL hmk (List.mem_map.2 ⟨u, (List.mem_filter.1 hu).1, rfl⟩)
  have hcov : coversAt n fs d = true := by
    simp only [coversAt, List.any_eq_true, List.all_eq_true]
    exact ⟨S, hS, hcovf⟩
  -- Representatives, their support blocks, and the solid blocks.
  obtain ⟨reps, hrsub, hrnd, hrlen, -⟩ := reps_exist mk ts
  have hsame : ∀ a ∈ reps, ∀ b ∈ reps, supp w a = supp w b → mk a = mk b := by
    intro r₁ h₁ r₂ h₂ hs
    obtain ⟨a₁, ha₁⟩ := torch_attach htl (hrsub.subset h₁)
    obtain ⟨a₂, ha₂⟩ := torch_attach htl (hrsub.subset h₂)
    show toMask _ _ = toMask _ _
    congr 1; funext x
    rw [(settled_iff.1 (hsel x)).1 r₁, (settled_iff.1 (hsel x)).1 r₂]
    simp only [gateTarget, ha₁, ha₂]
    rw [← supp_eq ha₁, ← supp_eq ha₂, hs]
  have hsupnd : (reps.map (supp w)).Nodup := nodup_map_of_factor hrnd hsame
  have hsupsolid : ∀ q ∈ reps.map (supp w), w q = .solid := by
    intro q hq
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hq
    obtain ⟨a, ha⟩ := torch_attach htl (hrsub.subset hr)
    rw [supp_eq ha]
    exact hatt.torch r a ha
  obtain ⟨p₀, hp₀⟩ : ∃ p, p ∈ ls := by
    cases ls with
    | nil => simp at hlen; omega
    | cons p _ => exact ⟨p, List.mem_cons_self ..⟩
  obtain ⟨a₀, ha₀⟩ := hll.switch p₀ hp₀
  let sols : List Pos := if reps = [] then [p₀.step a₀.dir] else reps.map (supp w)
  have hsolnd : sols.Nodup := by
    simp only [sols]; split
    · simp
    · exact hsupnd
  have hsolid : ∀ q ∈ sols, w q = .solid := by
    intro q hq
    simp only [sols] at hq; split at hq
    · simp at hq; subst hq; exact hatt.switch p₀ a₀ ha₀
    · exact hsupsolid q hq
  have hsollen : max 1 d ≤ sols.length := by
    simp only [sols]; split
    · next h => simp [h] at hrlen; simp; omega
    · next h =>
      simp only [List.length_map]
      have : reps.length ≠ 0 := fun h0 => h (List.length_eq_zero_iff.1 h0)
      omega
  -- Wires.
  obtain ⟨wires, hwnd, hwire, hwz⟩ : ∃ wires : List Pos, wires.Nodup ∧ (∀ q ∈ wires, IsWire w q) ∧
      (wires.length = 0 → (lvlWF n d).any (fun S => fs.all fun f => S.testBit f) = true) := by
    by_cases hW : (∃ of ∈ outs, ∀ a, w of.1 ≠ .torch a) ∨
        (∃ pre t post, ts = pre ++ t :: post ∧ ∃ u₁ ∈ pre, ∃ u₂ ∈ pre, u₁ ≠ u₂ ∧
          RT w ts cells (supp w t) u₁ = true ∧ RT w ts cells (supp w t) u₂ = true)
    · obtain ⟨q, hq⟩ : ∃ q, IsWire w q := by
        rcases hW with ⟨of, hof, hnt⟩ | ⟨pre, t, post, he, u₁, -, u₂, -, hne, h₁, h₂⟩
        · rcases (hout of hof).1 with h | ⟨d, h⟩ | ⟨a, h⟩
          · exact ⟨_, Or.inl h⟩
          · exact ⟨_, Or.inr ⟨d, h⟩⟩
          · exact absurd h (hnt a)
        · by_cases hf : u₁ = (supp w t).step .down
          · exact wire_of_far_torch htl h₂ (fun e => hne (hf.trans e.symm))
          · exact wire_of_far_torch htl h₁ hf
      exact ⟨[q], by simp, by simpa using hq, by simp⟩
    · refine ⟨[], by simp, by simp, fun _ => ?_⟩
      have hb : BuildL n mk true ts := by
        intro pre t post he
        obtain ⟨selIn, hIn, heq⟩ := hstep pre t post he
        refine ⟨selIn, _, hIn, ?_, fun _ => ?_, heq⟩
        · intro g hg
          obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hg
          exact List.mem_map.2 ⟨u, (List.mem_filter.1 hu).1, rfl⟩
        · rw [List.length_map]
          have hpre : pre.Nodup := (List.sublist_append_left pre (t :: post)).nodup (he ▸ htn)
          apply length_le_one_of_eq (hpre.filter _)
          intro u₁ h₁ u₂ h₂
          apply Classical.byContradiction
          intro hne
          exact hW (Or.inr ⟨pre, t, post, he, u₁, (List.mem_filter.1 h₁).1, u₂,
            (List.mem_filter.1 h₂).1, hne, by simpa using (List.mem_filter.1 h₁).2,
            by simpa using (List.mem_filter.1 h₂).2⟩)
      have hSWF : S ∈ lvlWF n d := buildL_lvlWF ts hb hmk
      simp only [List.any_eq_true, List.all_eq_true]
      refine ⟨S, hSWF, fun f hf => ?_⟩
      obtain ⟨⟨o, φ⟩, hof, rfl⟩ := List.mem_map.1 hf
      obtain ⟨a, ha⟩ : ∃ a, w o = .torch a := by
        apply Classical.byContradiction
        intro hno
        exact hW (Or.inl ⟨(o, φ), hof, fun a h => hno ⟨a, h⟩⟩)
      have ho : o ∈ ts := htl.all o (by simp [ha, Block.isTorch])
      have hφ : toMask φ (2 ^ n) = mk o := by
        congr 1; funext x
        have h := ((hout _ hof).2 x).2 _ (hsel x)
        simp only at h
        rw [← h]
        simp [obsAt, ha, Block.isDust]
      show (setOfL mk ts).testBit (toMask φ (2 ^ n)) = true
      rw [hφ, testBit_setOfL]
      exact List.any_eq_true.2 ⟨o, ho, by simp⟩
  have hk : d ≤ ts.length := by
    have := hrsub.length_le
    show dcnt mk ts ≤ ts.length
    omega
  exact ⟨d, sols, wires, hcov, hk, hsolnd, hsolid, hsollen, hwnd, hwire, hwz⟩

/-- `block_parts` for staged layouts (sort the torches by stage, as `block_bound_staged`). -/
theorem block_parts_staged (hfin : FiniteWorld w cells) {i0 : Pos → Bool} {stage : Pos → Nat}
    (hst : Staged w i0 stage) (htl : TorchList w ts) (htn : ts.Nodup)
    (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = n)
    (hn : 1 ≤ n) (hatt : Attached w) (henc : LeverBits n ls enc)
    (hex : ∀ x, ∃ s, Settled w s (enc x))
    (outs : List (Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2) :
    ∃ (d : Nat) (sols wires : List Pos),
      coversAt n (outs.map fun of => toMask of.2 (2 ^ n)) d = true ∧ d ≤ ts.length ∧
      sols.Nodup ∧ (∀ q ∈ sols, w q = .solid) ∧ max 1 d ≤ sols.length ∧
      wires.Nodup ∧ (∀ q ∈ wires, IsWire w q) ∧
      (wires.length = 0 → (lvlWF n d).any
        (fun S => (outs.map fun of => toMask of.2 (2 ^ n)).all fun f => S.testBit f) = true) := by
  let ts' := ts.mergeSort (fun a b => decide (stage a ≤ stage b))
  have hperm : ts'.Perm ts := List.mergeSort_perm ts _
  have htl' : TorchList w ts' :=
    ⟨fun p hp => hperm.mem_iff.2 (htl.all p hp), fun t ht => htl.torch t (hperm.mem_iff.1 ht)⟩
  have hord : TorchOrdered w ts' := torchOrdered_of_staged hst htl'.gate (stage_sorted stage ts)
  obtain ⟨d, sols, wires, h1, h2, h3⟩ := block_parts hfin htl' (hperm.nodup_iff.2 htn) hord hll
    hln hlen hn hatt henc hex outs hout
  exact ⟨d, sols, wires, h1, by rw [← hperm.length_eq]; exact h2, h3⟩

end Parts

/-- The wire quota of `blockBound`: one wire when the `N` functions cannot be wire-free. -/
def wireQuota (n : Nat) (fs : List Nat) (N : Nat) : Nat :=
  if coversAt n fs N && wireForced n fs N then 1 else 0

/--
**Two alternatives.** With `N = minGatesUpTo n fs 0 fuel`, the groups of
`block_parts` meet the quotas `(N, max 1 N, wireQuota)` or `(N + 1, N + 1, 0)`.
-/
theorem quota_alt {n : Nat} {fs : List Nat} (fuel : Nat) {d k sol wire : Nat}
    (hcov : coversAt n fs d = true) (hk : d ≤ k) (hsol : max 1 d ≤ sol)
    (hw : wire = 0 → (lvlWF n d).any (fun S => fs.all fun f => S.testBit f) = true) :
    (minGatesUpTo n fs 0 fuel ≤ k ∧ max 1 (minGatesUpTo n fs 0 fuel) ≤ sol ∧
        wireQuota n fs (minGatesUpTo n fs 0 fuel) ≤ wire) ∨
      (minGatesUpTo n fs 0 fuel + 1 ≤ k ∧ minGatesUpTo n fs 0 fuel + 1 ≤ sol) := by
  have hN := minGatesUpTo_le n fs fuel 0 d (Nat.zero_le _) hcov
  generalize minGatesUpTo n fs 0 fuel = N at hN ⊢
  by_cases hNd : N = d
  · subst hNd
    refine Or.inl ⟨hk, hsol, ?_⟩
    by_cases hwz : wire = 0
    · have : wireForced n fs N = false := by simp [wireForced, hw hwz]
      simp [wireQuota, this]
    · unfold wireQuota; split <;> omega
  · right; omega

end RedstoneFormal.Domain

namespace RedstoneFormal.Search

open RedstoneFormal.Physics RedstoneFormal.Domain

/-! ## The quota leaf on a partial assignment -/

/-- Dust and the four repeaters, bits `2, 8 .. 11`. -/
def wireMask : Nat := 0xF04

/-- Cell `p` excludes air. -/
def forcedAt (d : Dom) (p : Pos) : Bool := !(d p).testBit (kindIdx .air)

/-- Forced cells that allow some kind of `K`. -/
def overlap (I : Instance) (d : Dom) (K : Nat) : Nat :=
  (I.box.cells.filter fun p => forcedAt d p && (d p &&& K != 0)).length

/-- `|F| + Σ_K (q_K − |F ∩ allow K|)` for levers, torches, solids and wires. -/
def quotaVal (I : Instance) (d : Dom) (qL qT qS qW : Nat) : Nat :=
  forcedCount I d + (qL - overlap I d switchMask) + (qT - overlap I d torchMask) +
    (qS - overlap I d solidMask) + (qW - overlap I d wireMask)

/-- **The quota leaf**: both alternatives of `quota_alt` exceed the budget. -/
def quotaOk (I : Instance) (b fuel : Nat) (d : Dom) : Bool :=
  let N := minGatesUpTo I.n (outMasks I) 0 fuel
  decide (1 ≤ I.n) &&
    decide (b < quotaVal I d I.n N (max 1 N) (wireQuota I.n (outMasks I) N)) &&
    decide (b < quotaVal I d I.n (N + 1) (N + 1) 0)

section QuotaSound

variable {I : Instance} {w : World} {d : Dom}

theorem mask_excl {K₁ K₂ i : Nat} (h : K₁ &&& K₂ = 0) (h₁ : K₁.testBit i = true)
    (h₂ : K₂.testBit i = true) : False := by
  have := congrArg (fun x => x.testBit i) h
  simp [Nat.testBit_and, h₁, h₂] at this

/-- A group's forced cells are among the forced cells that allow the group. -/
theorem part_forced_le (hreal : Realizes I w) (hext : Ext d w) {K : Nat} {L : List Pos}
    (hnd : L.Nodup) (hK : ∀ p ∈ L, K.testBit (kindIdx (w p)) = true) (hna : ∀ p ∈ L, w p ≠ .air) :
    (L.filter (forcedAt d)).length ≤ overlap I d K := by
  apply List.Nodup.length_le_of_subset (hnd.filter _)
  intro p hp
  obtain ⟨hpL, hF⟩ := List.mem_filter.1 hp
  simp only [List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq]
  exact ⟨hreal.mem_cells (hna p hpL), hF, and_ne_zero_of_testBit (hext p) (hK p hpL)⟩

theorem part_split {L : List Pos} (c : Pos → Bool) :
    L.length = (L.filter c).length + (L.filter fun p => !c p).length := by
  induction L with
  | nil => rfl
  | cons a l ih => cases h : c a <;> simp [h, ih] <;> omega

/-- Forced cells are non-air. -/
theorem forced_ne_air (hext : Ext d w) {p : Pos} (h : forcedAt d p = true) : w p ≠ .air := by
  intro ha
  have := hext p
  rw [ha] at this
  simp [forcedAt, this] at h

/--
**Counting.** Four disjoint groups (`Nodup`, kinds in pairwise disjoint masks,
non-air) of lengths at least `qL qT qS qW` make `quotaVal` a lower bound.
-/
theorem quotaVal_le_blocks (hreal : Realizes I w) (hext : Ext d w)
    {LL TT SS WW : List Pos} {qL qT qS qW : Nat}
    (hL : LL.Nodup ∧ (∀ p ∈ LL, switchMask.testBit (kindIdx (w p)) = true) ∧ qL ≤ LL.length)
    (hT : TT.Nodup ∧ (∀ p ∈ TT, torchMask.testBit (kindIdx (w p)) = true) ∧ qT ≤ TT.length)
    (hS : SS.Nodup ∧ (∀ p ∈ SS, solidMask.testBit (kindIdx (w p)) = true) ∧ qS ≤ SS.length)
    (hW : WW.Nodup ∧ (∀ p ∈ WW, wireMask.testBit (kindIdx (w p)) = true) ∧ qW ≤ WW.length) :
    quotaVal I d qL qT qS qW ≤ blocks w I.box.cells := by
  have hna : ∀ {K : Nat} {L : List Pos}, (∀ p ∈ L, K.testBit (kindIdx (w p)) = true) →
      K.testBit 0 = false → ∀ p ∈ L, w p ≠ .air := by
    intro K L hK h0 p hp ha
    have := hK p hp
    rw [ha, kindIdx_air, h0] at this
    cases this
  have hnaL := hna hL.2.1 (by decide)
  have hnaT := hna hT.2.1 (by decide)
  have hnaS := hna hS.2.1 (by decide)
  have hnaW := hna hW.2.1 (by decide)
  let nf : Pos → Bool := fun p => !forcedAt d p
  let Fl := I.box.cells.filter (forcedAt d)
  let C := Fl ++ LL.filter nf ++ TT.filter nf ++ SS.filter nf ++ WW.filter nf
  -- disjointness of two groups by their masks
  have hx : ∀ {K₁ K₂ : Nat} {L₁ L₂ : List Pos}, K₁ &&& K₂ = 0 →
      (∀ p ∈ L₁, K₁.testBit (kindIdx (w p)) = true) → (∀ p ∈ L₂, K₂.testBit (kindIdx (w p)) = true) →
      ∀ a ∈ L₁.filter nf, ∀ b ∈ L₂.filter nf, a ≠ b := by
    intro K₁ K₂ L₁ L₂ h h₁ h₂ a ha b hb hab
    subst hab
    exact mask_excl h (h₁ a (List.mem_filter.1 ha).1) (h₂ a (List.mem_filter.1 hb).1)
  have hxF : ∀ {L : List Pos}, ∀ a ∈ Fl, ∀ b ∈ L.filter nf, a ≠ b := by
    intro L a ha b hb hab
    subst hab
    have h1 := (List.mem_filter.1 ha).2
    have h2 := (List.mem_filter.1 hb).2
    simp only [nf, h1, Bool.not_true] at h2
    cases h2
  have hCnd : C.Nodup := by
    simp only [C, List.nodup_append, List.mem_append]
    refine ⟨⟨⟨⟨(Box.cells_nodup _).filter _, hL.1.filter _, hxF⟩, hT.1.filter _, ?_⟩,
      hS.1.filter _, ?_⟩, hW.1.filter _, ?_⟩
    · rintro a (ha | ha) b hb
      · exact hxF a ha b hb
      · exact hx (by decide) hL.2.1 hT.2.1 a ha b hb
    · rintro a ((ha | ha) | ha) b hb
      · exact hxF a ha b hb
      · exact hx (by decide) hL.2.1 hS.2.1 a ha b hb
      · exact hx (by decide) hT.2.1 hS.2.1 a ha b hb
    · rintro a (((ha | ha) | ha) | ha) b hb
      · exact hxF a ha b hb
      · exact hx (by decide) hL.2.1 hW.2.1 a ha b hb
      · exact hx (by decide) hT.2.1 hW.2.1 a ha b hb
      · exact hx (by decide) hS.2.1 hW.2.1 a ha b hb
  have hCsub : C ⊆ I.box.cells.filter fun p => w p != .air := by
    intro p hp
    simp only [List.mem_filter, bne_iff_ne, ne_eq]
    have : w p ≠ .air := by
      simp only [C, List.mem_append] at hp
      rcases hp with ((((hp | hp) | hp) | hp) | hp)
      · exact forced_ne_air hext (List.mem_filter.1 hp).2
      · exact hnaL p (List.mem_filter.1 hp).1
      · exact hnaT p (List.mem_filter.1 hp).1
      · exact hnaS p (List.mem_filter.1 hp).1
      · exact hnaW p (List.mem_filter.1 hp).1
    exact ⟨hreal.mem_cells this, this⟩
  have hcount := hCnd.length_le_of_subset hCsub
  have g1 : qL - overlap I d switchMask ≤ (LL.filter nf).length := by
    have e : LL.length = (LL.filter (forcedAt d)).length + (LL.filter nf).length :=
      part_split _
    have o := part_forced_le hreal hext hL.1 hL.2.1 hnaL
    have := hL.2.2
    omega
  have g2 : qT - overlap I d torchMask ≤ (TT.filter nf).length := by
    have e : TT.length = (TT.filter (forcedAt d)).length + (TT.filter nf).length :=
      part_split _
    have o := part_forced_le hreal hext hT.1 hT.2.1 hnaT
    have := hT.2.2
    omega
  have g3 : qS - overlap I d solidMask ≤ (SS.filter nf).length := by
    have e : SS.length = (SS.filter (forcedAt d)).length + (SS.filter nf).length :=
      part_split _
    have o := part_forced_le hreal hext hS.1 hS.2.1 hnaS
    have := hS.2.2
    omega
  have g4 : qW - overlap I d wireMask ≤ (WW.filter nf).length := by
    have e : WW.length = (WW.filter (forcedAt d)).length + (WW.filter nf).length :=
      part_split _
    have o := part_forced_le hreal hext hW.1 hW.2.1 hnaW
    have := hW.2.2
    omega
  have hC : C.length = Fl.length + (LL.filter nf).length + (TT.filter nf).length +
      (SS.filter nf).length + (WW.filter nf).length := by
    simp only [C, List.length_append]
  have hF : forcedCount I d = Fl.length := rfl
  have hq : quotaVal I d qL qT qS qW = forcedCount I d + (qL - overlap I d switchMask) +
      (qT - overlap I d torchMask) + (qS - overlap I d solidMask) +
      (qW - overlap I d wireMask) := rfl
  have hb : blocks w I.box.cells = (I.box.cells.filter fun p => w p != .air).length := rfl
  rw [hq, hb]
  omega

/-- **Soundness of the quota leaf.** -/
theorem quota_sound (hreal : Realizes I w) (hext : Ext d w) {b fuel : Nat}
    (h : quotaOk I b fuel d = true) : b < blocks w I.box.cells := by
  simp only [quotaOk, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hn, h1⟩, h2⟩ := h
  have hfin := hreal.finite
  have hcopy := hreal
  obtain ⟨-, ⟨i0, stage, hst⟩, hatt, hdust, -, ls, enc, outs, hll, hln, hlen, henc, hex, hmap,
    hout⟩ := hcopy
  let ts := I.box.cells.filter fun p => (w p).isTorch
  have htl : TorchList w ts := by
    refine ⟨fun p hp => List.mem_filter.2 ⟨hreal.mem_cells ?_, hp⟩, fun t ht => (List.mem_filter.1 ht).2⟩
    intro ha; rw [ha] at hp; cases hp
  have htn : ts.Nodup := List.Pairwise.sublist List.filter_sublist (Box.cells_nodup _)
  obtain ⟨dd, sols, wires, hcov, hk, hsnd, hsol, hslen, hwnd, hwire, hwz⟩ :=
    block_parts_staged hfin hst htl htn hll hln hlen hn hatt henc hex outs hout
  have hm : (outs.map fun of => toMask of.2 (2 ^ I.n)) = outMasks I := by
    rw [outMasks, ← hmap, List.map_map]; rfl
  rw [hm] at hcov hwz
  have halt := quota_alt (n := I.n) (fs := outMasks I) fuel hcov hk hslen hwz
  have hLv : ls.Nodup ∧ (∀ p ∈ ls, switchMask.testBit (kindIdx (w p)) = true) ∧ I.n ≤ ls.length :=
    ⟨hln, fun p hp => by obtain ⟨a, ha⟩ := hll.switch p hp; rw [ha]; exact switchMask_testBit a,
      by omega⟩
  have hTk : ∀ p ∈ ts, torchMask.testBit (kindIdx (w p)) = true := by
    intro p hp
    obtain ⟨a, ha⟩ := torch_attach htl hp
    rw [ha]; exact torchMask_testBit a
  have hSk : ∀ p ∈ sols, solidMask.testBit (kindIdx (w p)) = true := by
    intro p hp; rw [hsol p hp]; decide
  have hWk : ∀ p ∈ wires, wireMask.testBit (kindIdx (w p)) = true := by
    intro p hp
    rcases hwire p hp with h | ⟨e, h⟩ <;> rw [h]
    · decide
    · cases e <;> decide
  rcases halt with ⟨a1, a2, a3⟩ | ⟨a1, a2⟩
  · have := quotaVal_le_blocks (I := I) hreal hext hLv ⟨htn, hTk, a1⟩ ⟨hsnd, hSk, a2⟩
      ⟨hwnd, hWk, a3⟩
    omega
  · have := quotaVal_le_blocks (I := I) (qW := 0) hreal hext hLv ⟨htn, hTk, a1⟩ ⟨hsnd, hSk, a2⟩
      ⟨hwnd, hWk, Nat.zero_le _⟩
    omega

end QuotaSound

end RedstoneFormal.Search
