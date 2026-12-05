import RedstoneFormal.Domain.BlockBound

/-!
# Domain theory: the output wire's support block

A tightening of `blockBound` (`BlockBound.lean`) by one block. The account and
the measurements are in `docs/block_lower_bound.md` (3.1, 3.2) and
`docs/fast_optimal_a_tier.md`.

`blockBound n fs = n + N + max 1 N + w` counts levers, torches, the blocks under
torches and one wire. It does not count the block under the wire. Dust stands
on a solid block (`DustOnSolid`), and that block can be one of the torch blocks
already counted. When it is, the dust powers that block whenever it is on
(`dustPowered`: dust on top of a block powers it), so the torch on that block is
off whenever the output is on: the output and that torch never hold together.

**Theorem (`block_bound_support`).** Under the hypotheses of `block_bound_sound`
and `DustOnSolid`, `blockBoundSupp n fs fuel ≤ blocks w cells`, where
`blockBoundSupp` adds 1 to `blockBound` when `supportForced n fs N` holds:
`N ≥ 1` and every set `S` of `N` torch functions that covers the outputs has an
output `f` (`suppOk n S f`) that

1. is not a member of `S` (so its cell is not a torch, hence dust or a repeater),
2. meets every member of `S` (`f &&& m ≠ 0`: dust on a torch's block is ruled out),
3. is not an OR of inputs and at most one member (a repeater output with no other
   wire reads a single cell: a lever, a torch, or a block powered by the torch
   below it and the levers on it).

**Proof.** With `d` distinct torch functions, `d > N` already gives
`n + 2d ≥ n + 2N + 2` blocks. With `d = N` the torch functions form a covering set
`S`; take the output `f` of `supportForced`. Its cell `o` is dust or a repeater.

* Dust: its support `s` is solid. If `s` were the block of a representative
  torch `r`, a case `x` with `f x` and `r x` (condition 2) has dust on `s` at a
  positive level, so `s` is powered and `r` is off, a contradiction. So `s` is a
  new block: `n + N + N + 2`.
* Repeater: if some other dust or repeater exists, it is a second wire:
  `n + N + N + 2`. Otherwise its back cell is air, a lever, a torch or a solid
  block powered only by the torch under it and levers on it (no dust exists, and
  the only repeater is `o`, which faces away), so `f` is an OR of inputs and at
  most one member, contradicting conditions 1 and 3.

Only NAND among the one- and two-input functions changes: 7 → 8
(`blockBoundSupp_nand2`, `blockBoundSupp_table2`). The 8-block NAND of
`docs/block_lower_bound.md` 3.1 meets it, so 8 is the physical optimum.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

/-! ## The condition and the bound -/

/-- Dust stands on a solid block (the rsdsl rule "가루·리피터·바닥 토치는 아래 칸이 블록이어야 함"). -/
def DustOnSolid (w : World) : Prop := ∀ p, w p = .dust → w (p.step .down) = .solid

/-- Output `f` of the covering set `S` needs a new support block or a second wire. -/
def suppOk (n S f : Nat) : Bool :=
  !S.testBit f && (members n S).all (fun m => f &&& m != 0) &&
    !((0 :: members n S).any fun h => (cloOf n (inputMasks n ++ [h])).testBit f)

/-- Every covering set of `N ≥ 1` torch functions has an output with `suppOk`. -/
def supportForced (n : Nat) (fs : List Nat) (N : Nat) : Bool :=
  decide (1 ≤ N) && (lvl n N).all fun S =>
    !(fs.all fun f => (closure n S).testBit f) || fs.any (suppOk n S)

/-- `blockBound`, plus the output wire's support block when it is forced. -/
def blockBoundSupp (n : Nat) (fs : List Nat) (fuel : Nat) : Nat :=
  blockBound n fs fuel + (if supportForced n fs (minGatesUpTo n fs 0 fuel) then 1 else 0)

theorem blockBound_le_wire (n : Nat) (fs : List Nat) (fuel : Nat) :
    blockBound n fs fuel ≤ n + minGatesUpTo n fs 0 fuel + max 1 (minGatesUpTo n fs 0 fuel) + 1 := by
  simp only [blockBound]
  split <;> omega

/-! ## Positions -/

theorem step_down_up (p : Pos) : (p.step .down).step .up = p := by
  obtain ⟨x, y, z⟩ := p
  show Pos.mk x y (z - 1 + 1) = Pos.mk x y z
  congr 1; omega

theorem step4_step4_ne (p : Pos) (d : Dir4) : (p.step4 d).step4 d ≠ p := by
  intro h
  cases p
  cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6] at h <;> omega

theorem step4_ne (p : Pos) (d : Dir4) : p.step4 d ≠ p := by
  intro h
  cases p
  cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6] at h <;> omega

/-! ## The trace, with a fixed choice of settled states -/

section Trace

variable {w : World} {cells ts ls : List Pos} {n : Nat} {enc : Nat → Pos → Bool}

/-- Mask of cell `t`'s output over the chosen settled states. -/
def tmask (sel : Nat → State) (n : Nat) (t : Pos) : Nat := toMask (fun x => (sel x).lit t) (2 ^ n)

theorem tmask_lt (sel : Nat → State) (n : Nat) (t : Pos) : tmask sel n t < numMasks n :=
  toMask_lt_numMasks n _

theorem lever_mask (henc : LeverBits n ls enc) {p : Pos} (hp : p ∈ ls) :
    toMask (fun x => enc x p) (2 ^ n) ∈ inputMasks n := by
  obtain ⟨k, hk, hx⟩ := henc p hp
  rw [toMask_congr (ψ := fun x => x.testBit k) (fun x _ => hx x)]
  exact List.mem_map.2 ⟨k, List.mem_range.2 hk, rfl⟩

theorem lever_or (henc : LeverBits n ls enc) (c : Pos → Bool) :
    ∃ selIn : List Nat, (∀ g ∈ selIn, g ∈ inputMasks n) ∧
      toMask (fun x => ls.any fun p => enc x p && c p) (2 ^ n) = orOf selIn := by
  refine ⟨(ls.filter c).map fun p => toMask (fun x => enc x p) (2 ^ n), ?_, ?_⟩
  · intro g hg
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hg
    exact lever_mask henc (List.mem_filter.1 hp).1
  · rw [← toMask_any]
    congr 1; funext x; congr 1; funext p; exact Bool.and_comm _ _

theorem torch_or (sel : Nat → State) (l : List Pos) (c : Pos → Bool) :
    toMask (fun x => l.any fun u => (sel x).lit u && c u) (2 ^ n) =
      orOf ((l.filter c).map (tmask sel n)) := by
  show _ = orOf ((l.filter c).map fun u => toMask (fun x => (sel x).lit u) (2 ^ n))
  rw [← toMask_any]
  congr 1; funext x; congr 1; funext u; exact Bool.and_comm _ _

theorem trace_build (hfin : FiniteWorld w cells) (htl : TorchList w ts) (hord : TorchOrdered w ts)
    (hll : LeverList w ls) (henc : LeverBits n ls enc) (sel : Nat → State)
    (hsel : ∀ x, Settled w (sel x) (enc x)) : BuildL n (tmask sel n) false ts := by
  intro pre t post he
  obtain ⟨a, ha⟩ := torch_attach htl (t := t) (by rw [he]; simp)
  obtain ⟨selIn, hIn, hOr⟩ := lever_or henc (RL w ts cells (supp w t))
  refine ⟨selIn, (pre.filter (RT w ts cells (supp w t))).map (tmask sel n), hIn, ?_, by simp, ?_⟩
  · intro g hg
    obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hg
    exact List.mem_map.2 ⟨u, (List.mem_filter.1 hu).1, rfl⟩
  · have hx : ∀ x, (sel x).lit t = !((ls.any fun p => enc x p && RL w ts cells (supp w t) p) ||
        (pre.any fun u => (sel x).lit u && RT w ts cells (supp w t) u)) := by
      intro x
      rw [supp_eq ha]
      exact torch_nor hfin htl hord hll (hsel x) he ha
    show toMask (fun x => (sel x).lit t) (2 ^ n) = _
    rw [show (fun x => (sel x).lit t) = _ from funext hx, toMask_not, toMask_or, hOr, torch_or]

theorem trace_cover (hfin : FiniteWorld w cells) (htl : TorchList w ts) (hord : TorchOrdered w ts)
    (hll : LeverList w ls) (henc : LeverBits n ls enc) (sel : Nat → State)
    (hsel : ∀ x, Settled w (sel x) (enc x)) {o : Pos} {φ : Nat → Bool}
    (himp : ImplementsAll w enc (obsAt w o) φ) :
    (closure n (setOfL (tmask sel n) ts)).testBit (toMask φ (2 ^ n)) = true := by
  obtain ⟨selIn, hIn, hOr⟩ := lever_or henc (fun p => obsAt w o (plfp w ts boff cells (delta p)))
  have hx : ∀ x, φ x = ((ls.any fun p => enc x p && obsAt w o (plfp w ts boff cells (delta p))) ||
      (ts.any fun u => (sel x).lit u && obsAt w o (plfp w ts (delta u) cells boff))) :=
    fun x => output_or hfin htl hord hll himp (hsel x)
  rw [show φ = _ from funext hx, toMask_or, hOr, torch_or, ← orOf_append]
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
      exact members_of_setOfL (fun t _ => tmask_lt sel n t)
        (List.mem_map.2 ⟨u, (List.mem_filter.1 hu).1, rfl⟩)

theorem trace_reps (htl : TorchList w ts) (hatt : Attached w) (sel : Nat → State)
    (hsel : ∀ x, Settled w (sel x) (enc x)) :
    ∃ reps : List Pos, reps.Sublist ts ∧ reps.length = dcnt (tmask sel n) ts ∧
      (reps.map (supp w)).Nodup ∧ (∀ q ∈ reps.map (supp w), w q = .solid) := by
  obtain ⟨reps, hrsub, hrnd, hrlen, -⟩ := reps_exist (tmask sel n) ts
  refine ⟨reps, hrsub, hrlen, ?_, ?_⟩
  · apply nodup_map_of_factor hrnd
    intro r₁ h₁ r₂ h₂ hs
    obtain ⟨a₁, ha₁⟩ := torch_attach htl (hrsub.subset h₁)
    obtain ⟨a₂, ha₂⟩ := torch_attach htl (hrsub.subset h₂)
    show toMask _ _ = toMask _ _
    congr 1; funext x
    rw [(settled_iff.1 (hsel x)).1 r₁, (settled_iff.1 (hsel x)).1 r₂]
    simp only [gateTarget, ha₁, ha₂]
    rw [← supp_eq ha₁, ← supp_eq ha₂, hs]
  · intro q hq
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hq
    obtain ⟨a, ha⟩ := torch_attach htl (hrsub.subset hr)
    rw [supp_eq ha]
    exact hatt.torch r a ha

/-! ## Counting distinct non-air cells -/

theorem length_le_blocks (hfin : FiniteWorld w cells) {L : List Pos} (hnd : L.Nodup)
    (hna : ∀ p ∈ L, w p ≠ .air) : L.length ≤ blocks w cells := by
  have hsub : L ⊆ cells.filter fun p => w p != .air := by
    intro p hp
    simp only [List.mem_filter, bne_iff_ne, ne_eq]
    refine ⟨?_, hna p hp⟩
    apply Classical.byContradiction
    intro hc
    exact hna p hp (hfin p hc)
  exact hnd.length_le_of_subset hsub

/-- Cells of the base list are levers, torches or solid blocks. -/
def BaseKind (w : World) (p : Pos) : Prop :=
  (∃ a, w p = .switch a) ∨ (∃ a, w p = .torch a) ∨ w p = .solid

theorem base_facts (htl : TorchList w ts) (htn : ts.Nodup) (hll : LeverList w ls) (hln : ls.Nodup)
    {sols : List Pos} (hsolnd : sols.Nodup) (hsolid : ∀ q ∈ sols, w q = .solid) :
    (ls ++ ts ++ sols).Nodup ∧ ∀ p ∈ ls ++ ts ++ sols, BaseKind w p := by
  refine ⟨?_, ?_⟩
  · simp only [List.nodup_append]
    refine ⟨⟨hln, htn, ?_⟩, hsolnd, ?_⟩
    · intro a ha b hb hab; subst hab
      obtain ⟨x, hx⟩ := hll.switch a ha
      obtain ⟨y, hy⟩ := torch_attach htl hb
      rw [hx] at hy; cases hy
    · intro a ha b hb hab; subst hab
      have := hsolid a hb
      rcases List.mem_append.1 ha with ha | ha
      · obtain ⟨x, hx⟩ := hll.switch a ha; rw [hx] at this; cases this
      · obtain ⟨y, hy⟩ := torch_attach htl ha; rw [hy] at this; cases this
  · intro p hp
    simp only [List.mem_append] at hp
    rcases hp with (hp | hp) | hp
    · exact Or.inl (hll.switch p hp)
    · exact Or.inr (Or.inl (torch_attach htl hp))
    · exact Or.inr (Or.inr (hsolid p hp))

theorem baseKind_ne_air {p : Pos} (h : BaseKind w p) : w p ≠ .air := by
  rcases h with ⟨a, h⟩ | ⟨a, h⟩ | h <;> simp [h]

theorem not_baseKind_wire {p : Pos} (h : IsWire w p) : ¬ BaseKind w p := by
  rcases h with h | ⟨d, h⟩ <;> rintro (⟨a, h'⟩ | ⟨a, h'⟩ | h') <;> rw [h] at h' <;> cases h'

theorem wire_ne_air {p : Pos} (h : IsWire w p) : w p ≠ .air := by
  rcases h with h | ⟨d, h⟩ <;> simp [h]

/-- The base list and two more distinct cells outside it. -/
theorem count_two (hfin : FiniteWorld w cells) {B : List Pos} (hB : B.Nodup)
    (hBk : ∀ p ∈ B, BaseKind w p) {u v : Pos} (huv : u ≠ v) (hu : u ∉ B) (hv : v ∉ B)
    (hua : w u ≠ .air) (hva : w v ≠ .air) : B.length + 2 ≤ blocks w cells := by
  have hnd : (B ++ [u, v]).Nodup := by
    rw [List.nodup_append]
    refine ⟨hB, by simp [huv], ?_⟩
    intro a ha b hb hab; subst hab
    simp at hb
    rcases hb with rfl | rfl
    · exact hu ha
    · exact hv ha
  have := length_le_blocks hfin hnd (by
    intro p hp
    rcases List.mem_append.1 hp with hp | hp
    · exact baseKind_ne_air (hBk p hp)
    · simp at hp; rcases hp with rfl | rfl
      · exact hua
      · exact hva)
  simpa using this

end Trace

/-! ## A repeater output with no other wire reads one torch at most -/

section Repeater

variable {w : World} {ts ls : List Pos} {n : Nat} {enc : Nat → Pos → Bool}

theorem cloOf_mem {n : Nat} {gens : List Nat} (hg : ∀ g ∈ gens, g < numMasks n) {f : Nat}
    (hf : f ∈ gens) : (cloOf n gens).testBit f = true := by
  have := cloOf_orOf (n := n) (gens := gens) (sel := [f]) hg (by simpa using hf)
  simpa [orOf] using this

theorem cloOf_zero {n : Nat} {gens : List Nat} (hg : ∀ g ∈ gens, g < numMasks n) :
    (cloOf n gens).testBit 0 = true := by
  simpa [orOf] using cloOf_orOf (n := n) (gens := gens) (sel := []) hg (by simp)

theorem gens_lt {n h : Nat} (hh : h < numMasks n) : ∀ g ∈ inputMasks n ++ [h], g < numMasks n := by
  intro g hg
  rcases List.mem_append.1 hg with hg | hg
  · exact inputMasks_lt n g hg
  · simp at hg; subst hg; exact hh

/--
**A lone repeater output.** If the only dust or repeater cell of `w` is the
output repeater `o`, its function is an OR of inputs and at most one torch
function: `f ∈ cloOf (inputs ++ [h])` with `h = 0` or `h` a torch's mask.
-/
theorem lone_repeater (htl : TorchList w ts) (hll : LeverList w ls) (henc : LeverBits n ls enc)
    (sel : Nat → State) (hsel : ∀ x, Settled w (sel x) (enc x))
    {o : Pos} {dd : Dir4} (ho : w o = .repeater dd) (hno : ∀ q, IsWire w q → q = o)
    {φ : Nat → Bool} (himp : ImplementsAll w enc (obsAt w o) φ) :
    ∃ h, (h = 0 ∨ ∃ t ∈ ts, h = tmask sel n t) ∧
      (cloOf n (inputMasks n ++ [h])).testBit (toMask φ (2 ^ n)) = true := by
  have hlit : ∀ x, φ x = repeaterInput w (sel x) o dd := by
    intro x
    have h := ((himp x).2 _ (hsel x))
    rw [← h]
    simp only [obsAt, ho, Block.isDust, Bool.false_eq_true, ite_false]
    rw [(settled_iff.1 (hsel x)).1 o]
    simp [gateTarget, ho]
  have hφ : toMask φ (2 ^ n) = toMask (fun x => repeaterInput w (sel x) o dd) (2 ^ n) :=
    toMask_congr fun x _ => hlit x
  have hsw : ∀ x p a, w p = .switch a → (sel x).lit p = enc x p := by
    intro x p a hp
    rw [(settled_iff.1 (hsel x)).1 p]
    simp [gateTarget, hp]
  have hnodust : ∀ q, (w q).isDust = false := by
    intro q
    cases hq : w q <;> simp [Block.isDust]
    have := hno q (Or.inl hq)
    subst this
    rw [ho] at hq; cases hq
  have h0 : ∀ g ∈ inputMasks n ++ [0], g < numMasks n := gens_lt (numMasks_pos n)
  cases hb : w (o.step4 dd) with
  | air =>
    refine ⟨0, Or.inl rfl, ?_⟩
    rw [hφ]
    have : (fun x => repeaterInput w (sel x) o dd) = fun _ => false := by
      funext x; simp only [repeaterInput, hb]
    rw [this, toMask_false]
    exact cloOf_zero h0
  | dust =>
    have := hno _ (Or.inl hb)
    exact absurd this (step4_ne o dd)
  | repeater e =>
    have := hno _ (Or.inr ⟨e, hb⟩)
    exact absurd this (step4_ne o dd)
  | torch a =>
    have ht : o.step4 dd ∈ ts := htl.all _ (by simp [hb, Block.isTorch])
    refine ⟨tmask sel n (o.step4 dd), Or.inr ⟨_, ht, rfl⟩, ?_⟩
    have : (fun x => repeaterInput w (sel x) o dd) = fun x => (sel x).lit (o.step4 dd) := by
      funext x; simp only [repeaterInput, hb]
    rw [hφ, this]
    exact cloOf_mem (gens_lt (tmask_lt sel n _)) (by simp [tmask])
  | switch a =>
    have hp : o.step4 dd ∈ ls := hll.all _ a hb
    refine ⟨0, Or.inl rfl, ?_⟩
    have : (fun x => repeaterInput w (sel x) o dd) = fun x => enc x (o.step4 dd) := by
      funext x; simp only [repeaterInput, hb]; exact hsw x _ a hb
    rw [hφ, this]
    exact cloOf_mem h0 (List.mem_append_left _ (lever_mask henc hp))
  | solid =>
    -- The block is powered only by the torch below it and levers on it.
    have hrep : ∀ d : Dir4, w ((o.step4 dd).step4 d) ≠ .repeater d := by
      intro d hd
      have he := hno _ (Or.inr ⟨d, hd⟩)
      rw [he, ho] at hd
      cases hd
      exact step4_step4_ne o dd he
    have hpts : ∀ c d, points w c d = false := by
      intro c d; simp [points, hnodust]
    have hpow : ∀ x, repeaterInput w (sel x) o dd =
        (((w ((o.step4 dd).step .down)).isTorch && (sel x).lit ((o.step4 dd).step .down)) ||
          Attach.all.any fun a => (w ((o.step4 dd).step a.dir.opposite) == .switch a) &&
            (sel x).lit ((o.step4 dd).step a.dir.opposite)) := by
      intro x
      have hr : ∀ d : Dir4, (w ((o.step4 dd).step4 d) == .repeater d) = false := fun d => by
        simpa using hrep d
      simp only [repeaterInput, hb, blockPowered, strongPowered, dustPowered, hpts, hnodust,
        hr, Block.isSolid, Bool.false_and, Bool.true_and]
      simp [Dir4.all]
    -- Levers on the block.
    obtain ⟨selIn, hIn, hOr⟩ : ∃ selIn : List Nat, (∀ g ∈ selIn, g ∈ inputMasks n) ∧
        toMask (fun x => Attach.all.any fun a => (w ((o.step4 dd).step a.dir.opposite) == .switch a) &&
            (sel x).lit ((o.step4 dd).step a.dir.opposite)) (2 ^ n) = orOf selIn := by
      refine ⟨(Attach.all.filter fun a => w ((o.step4 dd).step a.dir.opposite) == .switch a).map
        (fun a => toMask (fun x => (sel x).lit ((o.step4 dd).step a.dir.opposite)) (2 ^ n)), ?_, ?_⟩
      · intro g hg
        obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hg
        have hs : w ((o.step4 dd).step a.dir.opposite) = .switch a := by
          simpa using (List.mem_filter.1 ha).2
        rw [toMask_congr (ψ := fun x => enc x ((o.step4 dd).step a.dir.opposite))
          (fun x _ => hsw x _ a hs)]
        exact lever_mask henc (hll.all _ a hs)
      · rw [← toMask_any]
    by_cases ht : (w ((o.step4 dd).step .down)).isTorch = true
    · have htm : (o.step4 dd).step .down ∈ ts := htl.all _ ht
      refine ⟨tmask sel n ((o.step4 dd).step .down), Or.inr ⟨_, htm, rfl⟩, ?_⟩
      rw [hφ, show (fun x => repeaterInput w (sel x) o dd) = _ from funext hpow, toMask_or, hOr]
      have : toMask (fun x => (w ((o.step4 dd).step .down)).isTorch &&
          (sel x).lit ((o.step4 dd).step .down)) (2 ^ n) = tmask sel n ((o.step4 dd).step .down) := by
        simp [ht, tmask]
      rw [this, show tmask sel n ((o.step4 dd).step .down) ||| orOf selIn =
        orOf (tmask sel n ((o.step4 dd).step .down) :: selIn) by simp [orOf]]
      apply cloOf_orOf (gens_lt (tmask_lt sel n _))
      intro g hg
      rcases List.mem_cons.1 hg with rfl | hg
      · simp
      · exact List.mem_append_left _ (hIn g hg)
    · refine ⟨0, Or.inl rfl, ?_⟩
      rw [hφ, show (fun x => repeaterInput w (sel x) o dd) = _ from funext hpow, toMask_or, hOr]
      have : toMask (fun x => (w ((o.step4 dd).step .down)).isTorch &&
          (sel x).lit ((o.step4 dd).step .down)) (2 ^ n) = 0 := by
        simp only [Bool.not_eq_true] at ht
        simp [ht, toMask_false]
      rw [this, Nat.zero_or]
      exact cloOf_orOf h0 fun g hg => List.mem_append_left _ (hIn g hg)

end Repeater

/-! ## The bound -/

section Main

variable {w : World} {cells ts ls : List Pos} {n : Nat} {enc : Nat → Pos → Bool}

/--
**Block lower bound with the output wire's support.** Under the hypotheses of
`block_bound_sound` and `DustOnSolid`, the number of non-air blocks is at least
`blockBoundSupp n fs fuel`.
-/
theorem block_bound_support (hfin : FiniteWorld w cells) (htl : TorchList w ts) (htn : ts.Nodup)
    (hord : TorchOrdered w ts) (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = n)
    (hn : 1 ≤ n) (hatt : Attached w) (hdust : DustOnSolid w) (henc : LeverBits n ls enc)
    (hex : ∀ x, ∃ s, Settled w s (enc x))
    (outs : List (Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2)
    (fuel : Nat) :
    blockBoundSupp n (outs.map fun of => toMask of.2 (2 ^ n)) fuel ≤ blocks w cells := by
  classical
  have hold := block_bound_sound hfin htl htn hord hll hln hlen hn hatt henc hex outs hout fuel
  have hBB := blockBound_le_wire n (outs.map fun of => toMask of.2 (2 ^ n)) fuel
  unfold blockBoundSupp
  cases hF : supportForced n (outs.map fun of => toMask of.2 (2 ^ n))
      (minGatesUpTo n (outs.map fun of => toMask of.2 (2 ^ n)) 0 fuel)
  · simp only [Bool.false_eq_true, ite_false]; omega
  simp only [ite_true]
  generalize hN : minGatesUpTo n (outs.map fun of => toMask of.2 (2 ^ n)) 0 fuel = N at hF hBB
  simp only [supportForced, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hF
  obtain ⟨hN1, hall⟩ := hF
  suffices h : n + N + N + 2 ≤ blocks w cells by
    have : max 1 N = N := by omega
    omega
  let sel : Nat → State := fun x => Classical.choose (hex x)
  have hsel : ∀ x, Settled w (sel x) (enc x) := fun x => Classical.choose_spec (hex x)
  have hS : setOfL (tmask sel n) ts ∈ lvl n (dcnt (tmask sel n) ts) :=
    buildL_lvl ts (trace_build hfin htl hord hll henc sel hsel) (fun t _ => tmask_lt sel n t)
  have hcovf : ∀ f ∈ outs.map (fun of => toMask of.2 (2 ^ n)),
      (closure n (setOfL (tmask sel n) ts)).testBit f = true := by
    intro f hf
    obtain ⟨⟨o, φ⟩, hof, rfl⟩ := List.mem_map.1 hf
    exact trace_cover hfin htl hord hll henc sel hsel (hout _ hof).2
  have hcov : coversAt n (outs.map fun of => toMask of.2 (2 ^ n)) (dcnt (tmask sel n) ts) = true := by
    simp only [coversAt, List.any_eq_true, List.all_eq_true]
    exact ⟨_, hS, hcovf⟩
  have hNd : N ≤ dcnt (tmask sel n) ts := hN ▸ minGatesUpTo_le n _ fuel 0 _ (Nat.zero_le _) hcov
  obtain ⟨reps, hrsub, hrlen, hsupnd, hsupsolid⟩ := trace_reps (n := n) htl hatt sel hsel
  obtain ⟨hBnd, hBk⟩ := base_facts htl htn hll hln hsupnd hsupsolid
  have hBlen : (ls ++ ts ++ reps.map (supp w)).length = n + ts.length + dcnt (tmask sel n) ts := by
    simp [hlen, hrlen]; omega
  have hkt : dcnt (tmask sel n) ts ≤ ts.length := hrlen ▸ hrsub.length_le
  by_cases hdN : N < dcnt (tmask sel n) ts
  · have := length_le_blocks hfin hBnd (fun p hp => baseKind_ne_air (hBk p hp))
    omega
  have hdeq : dcnt (tmask sel n) ts = N := by omega
  have hcount2 : ∀ u v, u ≠ v → u ∉ ls ++ ts ++ reps.map (supp w) →
      v ∉ ls ++ ts ++ reps.map (supp w) → w u ≠ .air → w v ≠ .air → n + N + N + 2 ≤ blocks w cells := by
    intro u v huv hu hv hua hva
    have := count_two hfin hBnd hBk huv hu hv hua hva
    omega
  -- The covering set and the output chosen by `supportForced`.
  have hS' : setOfL (tmask sel n) ts ∈ lvl n N := hdeq ▸ hS
  have hany := hall _ hS'
  have hallc : ((outs.map fun of => toMask of.2 (2 ^ n)).all fun f =>
      (closure n (setOfL (tmask sel n) ts)).testBit f) = true := List.all_eq_true.2 hcovf
  rw [hallc] at hany
  simp only [Bool.not_true, Bool.false_or, List.any_eq_true] at hany
  obtain ⟨f, hf, hok⟩ := hany
  obtain ⟨⟨o, φ⟩, hof, rfl⟩ := List.mem_map.1 hf
  simp only [suppOk, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true, bne_iff_ne, ne_eq] at hok
  obtain ⟨⟨h1, h2⟩, h3⟩ := hok
  have hmem : ∀ t ∈ ts, tmask sel n t ∈ members n (setOfL (tmask sel n) ts) := fun t ht =>
    members_of_setOfL (fun t _ => tmask_lt sel n t) (List.mem_map.2 ⟨t, ht, rfl⟩)
  have himp : ImplementsAll w enc (obsAt w o) φ := (hout _ hof).2
  rcases (hout _ hof).1 with ho | ⟨dd, ho⟩ | ⟨a, ho⟩
  · -- Dust: its support block is new.
    have hs : w (o.step .down) = .solid := hdust o ho
    by_cases hin : o.step .down ∈ reps.map (supp w)
    · exfalso
      obtain ⟨r, hr, hrs⟩ := List.mem_map.1 hin
      obtain ⟨a, ha⟩ := torch_attach htl (hrsub.subset hr)
      obtain ⟨x, hx⟩ := Nat.exists_testBit_of_ne_zero (h2 _ (hmem r (hrsub.subset hr)))
      simp only [Nat.testBit_and, Bool.and_eq_true, testBit_toMask, tmask, decide_eq_true_eq] at hx
      obtain ⟨⟨-, hφx⟩, -, hrx⟩ := hx
      have hobs := (himp x).2 _ (hsel x)
      rw [hφx] at hobs
      simp only [obsAt, ho, Block.isDust, ite_true, decide_eq_true_eq] at hobs
      have hpow : blockPowered w (sel x) (r.step a.dir) = true := by
        rw [← supp_eq ha, hrs]
        simp [blockPowered, dustPowered, hs, Block.isSolid, step_down_up, ho, Block.isDust, hobs]
      have := torch_unlit_of_support_powered (hsel x) ha hpow
      rw [hrx] at this
      cases this
    · apply hcount2 o (o.step .down)
      · intro h; rw [← h, ho] at hs; cases hs
      · exact fun h => not_baseKind_wire (Or.inl ho) (hBk o h)
      · intro h
        simp only [List.mem_append] at h
        rcases h with (h | h) | h
        · obtain ⟨a, ha⟩ := hll.switch _ h; rw [ha] at hs; cases hs
        · obtain ⟨a, ha⟩ := torch_attach htl h; rw [ha] at hs; cases hs
        · exact hin h
      · simp [ho]
      · simp [hs]
  · -- Repeater: a second wire, or a function of one torch at most.
    by_cases hq : ∃ q, IsWire w q ∧ q ≠ o
    · obtain ⟨q, hqw, hqo⟩ := hq
      exact hcount2 q o hqo (fun h => not_baseKind_wire hqw (hBk q h))
        (fun h => not_baseKind_wire (Or.inr ⟨dd, ho⟩) (hBk o h)) (wire_ne_air hqw) (by simp [ho])
    · exfalso
      have hno : ∀ q, IsWire w q → q = o := fun q hq' =>
        Classical.byContradiction fun hne => hq ⟨q, hq', hne⟩
      obtain ⟨h, hh, hc⟩ := lone_repeater htl hll henc sel hsel ho hno himp
      have hh' : h ∈ 0 :: members n (setOfL (tmask sel n) ts) := by
        rcases hh with rfl | ⟨t, ht, rfl⟩
        · exact List.mem_cons_self ..
        · exact List.mem_cons_of_mem _ (hmem t ht)
      have := List.any_eq_false.1 h3 h hh'
      exact this hc
  · -- Torch: the output is a member of the covering set.
    exfalso
    have hot : o ∈ ts := htl.all o (by simp [ho, Block.isTorch])
    have hφ : toMask φ (2 ^ n) = tmask sel n o := by
      apply toMask_congr; intro x _
      have h := (himp x).2 _ (hsel x)
      rw [← h]; simp [obsAt, ho, Block.isDust]
    rw [hφ, testBit_setOfL] at h1
    have : (ts.any fun t => decide (tmask sel n t = tmask sel n o)) = true :=
      List.any_eq_true.2 ⟨o, hot, by simp⟩
    rw [this] at h1
    cases h1

/-- **Staged layouts**, as `block_bound_staged`. -/
theorem block_bound_support_staged (hfin : FiniteWorld w cells) {i0 : Pos → Bool}
    {stage : Pos → Nat} (hst : Staged w i0 stage) (htl : TorchList w ts) (htn : ts.Nodup)
    (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = n)
    (hn : 1 ≤ n) (hatt : Attached w) (hdust : DustOnSolid w) (henc : LeverBits n ls enc)
    (hex : ∀ x, ∃ s, Settled w s (enc x))
    (outs : List (Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2)
    (fuel : Nat) :
    blockBoundSupp n (outs.map fun of => toMask of.2 (2 ^ n)) fuel ≤ blocks w cells := by
  let ts' := ts.mergeSort (fun a b => decide (stage a ≤ stage b))
  have hperm : ts'.Perm ts := List.mergeSort_perm ts _
  have htl' : TorchList w ts' :=
    ⟨fun p hp => hperm.mem_iff.2 (htl.all p hp), fun t ht => htl.torch t (hperm.mem_iff.1 ht)⟩
  have hord : TorchOrdered w ts' := torchOrdered_of_staged hst htl'.gate (stage_sorted stage ts)
  exact block_bound_support hfin htl' (hperm.nodup_iff.2 htn) hord hll hln hlen hn hatt hdust henc
    hex outs hout fuel

/-! ## Values (kernel evaluation) -/

theorem blockBoundSupp_nand2 : blockBoundSupp 2 [toMask fNand2 (2 ^ 2)] 4 = 8 := by decide +kernel

/-- Every function of one input: unchanged. -/
theorem blockBoundSupp_table1 : (List.range 4).map (fun f => blockBoundSupp 1 [f] 6) = [3, 3, 3, 3] := by
  decide +kernel

/-- Every function of two inputs: only NAND (mask 7) rises, 7 → 8. `block_bound.rs` asserts the same table. -/
theorem blockBoundSupp_table2 : (List.range 16).map (fun f => blockBoundSupp 2 [f] 6) =
    [4, 4, 6, 4, 6, 4, 9, 8, 9, 11, 4, 5, 4, 5, 4, 4] := by
  decide +kernel

/-- Half adder (sum, carry): unchanged. -/
theorem blockBoundSupp_half_adder :
    blockBoundSupp 2 [toMask fXor2 (2 ^ 2), toMask fAnd2 (2 ^ 2)] 5 = 11 := by decide +kernel

/--
**NAND of two levers needs eight blocks.** Any finite staged S0 layout with one
lever per input, torches and levers on blocks and dust on blocks, that shows
`¬(a ∧ b)` on a dust, repeater or torch cell in every settled state has at least
8 non-air blocks (2 levers, 2 torches, 2 blocks under them, the output wire and
its block or a second wire). The 8-block layout of `docs/block_lower_bound.md` 3.1
meets it.
-/
theorem nand2_needs_eight_blocks (hfin : FiniteWorld w cells) {i0 : Pos → Bool}
    {stage : Pos → Nat} (hst : Staged w i0 stage) (htl : TorchList w ts) (htn : ts.Nodup)
    (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = 2) (hatt : Attached w)
    (hdust : DustOnSolid w) (henc : LeverBits 2 ls enc) (hex : ∀ x, ∃ s, Settled w s (enc x))
    {o : Pos} (ho : OutCell w o) (himp : ImplementsAll w enc (obsAt w o) fNand2) :
    8 ≤ blocks w cells := by
  have := block_bound_support_staged hfin hst htl htn hll hln hlen (by decide) hatt hdust henc hex
    [(o, fNand2)] (by simpa using ⟨ho, himp⟩) 4
  simp only [List.map_cons, List.map_nil] at this
  rwa [blockBoundSupp_nand2] at this

end Main

end RedstoneFormal.Domain
