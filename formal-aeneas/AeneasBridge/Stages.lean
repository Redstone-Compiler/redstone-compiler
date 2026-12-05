import StageRelax

open Aeneas Aeneas.Std Result stage_relax

namespace RedstoneAeneas

def strictN (a : Arc) : Nat := if a.strict then 1 else 0

/-- `stage[from] + strict ≤ stage[to]`. -/
def Respects (st : List Usize) (a : Arc) : Prop :=
  (st[a.from.val]!).val + strictN a ≤ (st[a.to.val]!).val

theorem relax_round_loop_spec (stage : alloc.vec.Vec Usize) (arcs : Slice Arc)
    (changed : Bool) (i : Usize) (M : Nat)
    (hi : i.val ≤ arcs.length)
    (hidx : ∀ a ∈ arcs.val, a.from.val < stage.length ∧ a.to.val < stage.length)
    (hM : ∀ j < stage.length, (stage.val[j]!).val ≤ M + i.val)
    (hB : M + arcs.length ≤ Usize.max) :
    relax_round_loop stage arcs changed i ⦃ changed' stage' =>
      stage'.length = stage.length ∧
      (∀ j < stage'.length, (stage'.val[j]!).val ≤ M + arcs.length) ∧
      (changed' = false → changed = false ∧ stage' = stage ∧
        ∀ k (hk : k < arcs.val.length), i.val ≤ k → Respects stage.val arcs.val[k]) ⦄ := by
  unfold relax_round_loop
  dsimp only
  split
  · step as ⟨arc, arc_post⟩
    have hlt : i.val < arcs.val.length := by scalar_tac
    have hmem : arc ∈ arcs.val := by rw [arc_post]; exact List.getElem_mem _
    obtain ⟨hf, ht⟩ := hidx arc hmem
    have hfv := hM arc.from.val hf
    have htv := hM arc.to.val ht
    have hfrom : (stage.val[arc.from.val]!) = stage.val[arc.from.val]'(by simpa using hf) :=
      getElem!_pos _ _ _
    have hto : (stage.val[arc.to.val]!) = stage.val[arc.to.val]'(by simpa using ht) :=
      getElem!_pos _ _ _
    have hneed : (if arc.strict = true then
          (do let i2 ← stage.index_usize arc.from
              i2 + 1#usize)
        else stage.index_usize arc.from)
        ⦃ need => need.val = (stage.val[arc.from.val]!).val + strictN arc ⦄ := by
      split
      · step*
        rw [hfrom] at hfv; simp only [strictN, *]; scalar_tac
      · step*
        simp [strictN, need_post, hfrom, ‹¬arc.strict = true›]
    step with hneed as ⟨need, hneed_post⟩
    step as ⟨i2, i2_post⟩
    split
    · step as ⟨x, hx1, hx2⟩
      obtain ⟨x1, back⟩ := x
      simp only at hx1 hx2 ⊢
      subst hx2
      step as ⟨i3, i3_post⟩
      have hlen : (stage.set arc.to need).length = stage.length := alloc.vec.Vec.set_length _ _ _
      have hidx' : ∀ a ∈ arcs.val, a.from.val < (stage.set arc.to need).length ∧
          a.to.val < (stage.set arc.to need).length := by
        rw [hlen]; exact hidx
      have hM' : ∀ j < (stage.set arc.to need).length,
          ((stage.set arc.to need).val[j]!).val ≤ M + i3.val := by
        intro j hj
        rw [hlen] at hj
        have hj' : j < stage.val.length := by simpa using hj
        rw [alloc.vec.Vec.set_val_eq]
        by_cases hjt : arc.to.val = j
        · subst hjt
          have : need.val ≤ M + i.val + 1 := by
            simp only [strictN] at hneed_post; split at hneed_post <;> omega
          simp [hj']
          omega
        · have := hM j hj
          have e1 : ((stage.val.set arc.to.val need)[j]!) = stage.val[j]! := by
            have hj2 : j < (stage.val.set arc.to.val need).length := by simpa using hj'
            rw [getElem!_pos (stage.val.set arc.to.val need) j hj2, getElem!_pos stage.val j hj',
              List.getElem_set_ne hjt]
          rw [e1]
          omega
      step with relax_round_loop_spec (stage.set arc.to need) arcs true i3 M
        (by scalar_tac) hidx' hM' hB as ⟨c', s', h1, h2, h3⟩
      refine ⟨h1.trans hlen, h2, fun hc => ?_⟩
      exact absurd (h3 hc).1 (by simp)
    · step as ⟨i3, i3_post⟩
      have hM' : ∀ j < stage.length, (stage.val[j]!).val ≤ M + i3.val :=
        fun j hj => by have := hM j hj; omega
      step with relax_round_loop_spec stage arcs changed i3 M (by scalar_tac) hidx hM' hB
        as ⟨c', s', h1, h2, h3⟩
      refine ⟨h1, h2, fun hc => ?_⟩
      obtain ⟨hc0, hs, hk⟩ := h3 hc
      refine ⟨hc0, hs, fun k hk' hik => ?_⟩
      rcases Nat.eq_or_lt_of_le hik with h | h
      · subst h
        have hle : need.val ≤ i2.val := by scalar_tac
        rw [← arc_post]
        unfold Respects
        rw [hto, ← i2_post]
        omega
      · exact hk k hk' (by omega)
  · step*
    refine ⟨fun j hj => ?_, fun hc => ⟨hc, fun k hk hik => ?_⟩⟩
    · have := hM j hj; omega
    · exfalso; scalar_tac
termination_by arcs.length - i.val
decreasing_by all_goals (simp only [Slice.length] at *; scalar_tac)


theorem stages_loop_spec (cells : Usize) (arcs : Slice Arc) (stage : alloc.vec.Vec Usize)
    (round : Usize)
    (hlen : stage.length = cells.val)
    (hidx : ∀ a ∈ arcs.val, a.from.val < cells.val ∧ a.to.val < cells.val)
    (hr : round.val ≤ cells.val + 1)
    (hM : ∀ j < stage.length, (stage.val[j]!).val ≤ round.val * arcs.length)
    (hB : (cells.val + 2) * (arcs.length + 1) ≤ Usize.max) :
    stages_loop cells arcs stage round ⦃ r => ∀ st, r = some st →
      st.length = cells.val ∧ ∀ a ∈ arcs.val, Respects st.val a ⦄ := by
  unfold stages_loop
  split
  · have hrc : round.val ≤ cells.val := by scalar_tac
    have hM0 : ∀ j < stage.length, (stage.val[j]!).val ≤ round.val * arcs.length + (0#usize).val := by
      simpa using hM
    have hB0 : round.val * arcs.length + arcs.length ≤ Usize.max := by
      have : round.val * arcs.length + arcs.length ≤ (cells.val + 2) * (arcs.length + 1) := by
        have := Nat.mul_le_mul_right arcs.length hrc
        nlinarith
      omega
    step with relax_round_loop_spec stage arcs false 0#usize (round.val * arcs.length)
      (by simp) (by rw [hlen]; exact hidx) hM0 hB0 as ⟨b, st1, h1, h2, h3⟩
    split
    · step as ⟨round1, hr1⟩
      have hM1 : ∀ j < st1.length, (st1.val[j]!).val ≤ round1.val * arcs.length := by
        intro j hj
        have := h2 j hj
        rw [hr1, Nat.succ_mul]
        exact this
      step with stages_loop_spec cells arcs st1 round1 (h1.trans hlen) hidx (by scalar_tac) hM1 hB
        as ⟨r, r_post⟩
      exact r_post _ ‹_›
    · obtain ⟨hs, hk⟩ := h3 (by simpa using ‹¬b = true›)
      simp only [WP.spec_ok, Option.some.injEq]
      rintro st rfl
      subst hs
      refine ⟨hlen, fun a ha => ?_⟩
      obtain ⟨k, hk', rfl⟩ := List.mem_iff_getElem.1 ha
      exact hk k hk' (Nat.zero_le _)
  · simp
termination_by cells.val + 1 - round.val
decreasing_by scalar_tac

/-- The Rust `stage_relax::stages`, run on in-range arcs without overflow risk,
never panics, and every stage function it returns respects every arc. -/
theorem stages_spec (cells : Usize) (arcs : Slice Arc)
    (hidx : ∀ a ∈ arcs.val, a.from.val < cells.val ∧ a.to.val < cells.val)
    (hB : (cells.val + 2) * (arcs.length + 1) ≤ Usize.max) :
    stages cells arcs ⦃ r => ∀ st, r = some st →
      st.length = cells.val ∧ ∀ a ∈ arcs.val, Respects st.val a ⦄ := by
  unfold stages
  step as ⟨stage, hval, hlen⟩
  apply stages_loop_spec cells arcs stage 0#usize hlen hidx (by simp) _ hB
  intro j hj
  rw [hval, List.getElem!_eq_getElem?_getD, List.getElem?_replicate_of_lt (by omega)]
  simp

end RedstoneAeneas
