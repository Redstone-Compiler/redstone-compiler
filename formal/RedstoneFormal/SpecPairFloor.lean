import RedstoneFormal.Spec

/-!
# Two distinct input bits need a fifth cell to distinguish cases 01 and 10

With at most four non-air cells the two levers and the observed output share a
single solid support. At either one-hot input a lever strongly powers it. Dust on
it is on, a torch on it is off, and a repeater standing on it must read air.
This uses the distinct inputs of `Spec`. A `Realizes` tree may assign both levers
the same bit, so this bound belongs at the Spec root, outside the tree.
-/
namespace RedstoneFormal.Spec

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search

variable {w : World} {ls : List Pos} {enc : Nat → Pos → Bool}

private theorem one_hot_on (hln : ls.Nodup) (hlen : ls.length = 2)
    (hb : LeverBits 2 ls enc) (hi : LeverInj 2 ls enc)
    {x : Nat} (hx : x = 1 ∨ x = 2) : ∃ p ∈ ls, enc x p = true := by
  obtain ⟨p, q, rfl⟩ : ∃ p q, ls = [p, q] := by
    match ls with
    | [] | [_] | _ :: _ :: _ :: _ => simp at hlen
    | [p, q] => exact ⟨p, q, rfl⟩
  have hp : p ∈ [p, q] := by simp
  have hq : q ∈ [p, q] := by simp
  obtain ⟨i, hi', hpi⟩ := hb p hp
  obtain ⟨j, hj', hqj⟩ := hb q hq
  have hne : i ≠ j := by
    intro he
    have := hi p hp q hq (by intro k _; rw [hpi, hqj, he])
    simp [this] at hln
  have hor : x.testBit i = true ∨ x.testBit j = true := by
    have hcases : i = 0 ∧ j = 1 ∨ i = 1 ∧ j = 0 := by omega
    rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rcases hx with rfl | rfl <;> decide
  rcases hor with h | h
  · exact ⟨p, hp, (hpi x).trans h⟩
  · exact ⟨q, hq, (hqj x).trans h⟩

private theorem above_back (o : Pos) (d : Dir4) (a : Attach) :
    (o.step4 d).step a.dir ≠ o.step .down := by
  cases o
  cases a with
  | floor => cases d <;> simp [Pos.step4, Pos.step, Attach.dir, Dir4.toDir6] <;> omega
  | wall e => cases d <;> cases e <;> simp [Pos.step4, Pos.step, Attach.dir, Dir4.toDir6] <;> omega

/-- If the support, both levers and the output fill the budget, no other cell exists. -/
private theorem four_cells {o s : Pos} {cells : List Pos}
    (hf : FiniteWorld w cells) (h4 : blocks w cells ≤ 4)
    (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = 2)
    (ho : OutCell w o) (hs : w s = .solid) :
    ∀ p, w p ≠ .air → p = s ∨ p = o ∨ p ∈ ls := by
  have hon : w o ≠ .air ∧ w o ≠ .solid ∧ (∀ a, w o ≠ .switch a) := by
    rcases ho with h | ⟨a, h⟩ | ⟨a, h⟩ <;> simp [h]
  have hnd : (s :: o :: ls).Nodup := by
    simp only [List.nodup_cons, List.mem_cons, not_or]
    refine ⟨⟨fun h => hon.2.1 (h ▸ hs), ?_⟩, ?_, hln⟩
    · intro h
      obtain ⟨a, ha⟩ := hll.switch _ h
      rw [hs] at ha
      cases ha
    · intro h
      obtain ⟨a, ha⟩ := hll.switch _ h
      exact hon.2.2 a ha
  intro p hp
  by_cases hm : p ∈ s :: o :: ls
  · simpa only [List.mem_cons] using hm
  have h := length_le_blocks hf (List.nodup_cons.2 ⟨hm, hnd⟩) (by
    intro q hq
    simp only [List.mem_cons] at hq
    rcases hq with rfl | rfl | rfl | hq
    · exact hp
    · simp [hs]
    · exact hon.1
    · obtain ⟨a, ha⟩ := hll.switch _ hq
      simp [ha])
  simp only [List.length_cons, hlen] at h
  omega

private theorem same_output {s o : Pos} (hs : w s = .solid)
    (hall : ∀ p, w p ≠ .air → p = s ∨ p = o ∨ p ∈ ls)
    (hll : LeverList w ls) (ha : Attached w) (hd : DustOnSolid w)
    (hr : RepeaterOnSolid w) (ho : OutCell w o)
    {i : Pos → Bool} {st : State} (hst : Settled w st i) (hon : ∃ p ∈ ls, i p = true) :
    obsAt w o st = (w o).isDust := by
  have hsolid : ∀ q, w q = .solid → q = s := by
    intro q hq
    rcases hall q (by simp [hq]) with he | rfl | h
    · exact he
    · rcases ho with h | ⟨d, h⟩ | ⟨a, h⟩ <;> rw [hq] at h <;> cases h
    · obtain ⟨a, h⟩ := hll.switch q h
      rw [hq] at h
      cases h
  obtain ⟨p, hp, hon⟩ := hon
  obtain ⟨a, ha'⟩ := hll.switch p hp
  have he := hsolid _ (ha.switch p a ha')
  have hl : st.lit p = true := by simpa [cellSettled, ha', hon] using hst p
  have hstrong : strongPowered w st s = true := by
    have hmem : a ∈ Attach.all := by
      cases a with
      | floor => simp [Attach.all]
      | wall d => cases d <;> simp [Attach.all, Dir4.all]
    simp only [strongPowered, hs, Block.isSolid, Bool.true_and, Bool.or_eq_true]
    refine Or.inr (List.any_eq_true.2 ⟨a, hmem, ?_⟩)
    rw [← he, Geo.step_opposite, ha', hl]
    simp
  rcases ho with h | ⟨d, h⟩ | ⟨b, h⟩
  · have he' := hsolid _ (hd o h)
    have hv : Dir6.all.any (drivesDust w st o) = true :=
      List.any_eq_true.2 ⟨.down, by decide, by simp [drivesDust, he', hs, hstrong]⟩
    have hl' : st.level o = 15 := by simpa [cellSettled, h, dustTarget, hv] using hst o
    simp [obsAt, h, Block.isDust, hl']
  · have he' := hsolid _ (hr o d h)
    have hair : w (o.step4 d) = .air := by
      apply Classical.byContradiction
      intro hn
      rcases hall _ hn with heq | heq | hm
      · have := heq.trans he'.symm
        cases o
        cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6] at this <;> omega
      · exact step4_ne _ _ heq
      · obtain ⟨e, heq⟩ := hll.switch _ hm
        exact above_back o d e ((hsolid _ (ha.switch _ e heq)).trans he'.symm)
    have hl' : st.lit o = false := by simpa [cellSettled, h, repeaterInput, hair] using hst o
    simp [obsAt, h, Block.isDust, hl']
  · have he' := hsolid _ (ha.torch o b h)
    have hoff := torch_unlit_of_support_powered hst h (by simp [blockPowered, he', hstrong])
    simp [obsAt, h, Block.isDust, hoff]

/-- If some output distinguishes 01 and 10, a two-input Spec layout needs five cells. -/
def pairFloor (I : Instance) : Nat :=
  if I.n == 2 && I.outs.any (fun f => f 1 != f 2) then 5 else 0

theorem pairFloor_sound {I : Instance} {P : PinRule} (h : Spec P I w) :
    pairFloor I ≤ blocks w I.box.cells := by
  unfold pairFloor
  split
  · rename_i hit
    apply Classical.byContradiction
    intro hlt
    have h4 : blocks w I.box.cells ≤ 4 := by omega
    simp only [Bool.and_eq_true, beq_iff_eq, List.any_eq_true, bne_iff_ne] at hit
    obtain ⟨hn, f, hf, hne⟩ := hit
    obtain ⟨ls, enc, outs, hll, hln, hlen, hb, hi, hex, hmap, hout⟩ := h.io
    rw [hn] at hlen hb hi
    rw [← hmap] at hf
    obtain ⟨⟨o, φ⟩, hof, rfl⟩ := List.mem_map.1 hf
    obtain ⟨ho, -, himp⟩ := hout _ hof
    obtain ⟨-, -, ha, hd, hr, -⟩ := h.realizes
    obtain ⟨p, hp, _⟩ := one_hot_on hln hlen hb hi (Or.inl rfl)
    obtain ⟨a, ha'⟩ := hll.switch p hp
    have hs := ha.switch p a ha'
    have hall := four_cells h.finite h4 hll hln hlen ho hs
    have hobs : ∀ x, x = 1 ∨ x = 2 → φ x = (w o).isDust := by
      intro x hx
      obtain ⟨st, hst⟩ := hex x
      exact ((himp x).2 st hst).symm.trans
        (same_output hs hall hll ha hd hr ho hst (one_hot_on hln hlen hb hi hx))
    exact hne ((hobs 1 (Or.inl rfl)).trans (hobs 2 (Or.inr rfl)).symm)
  · exact Nat.zero_le _

end RedstoneFormal.Spec
