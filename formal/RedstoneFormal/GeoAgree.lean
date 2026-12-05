import RedstoneFormal.GeoPhi

/-!
# Geometry agreement: rsdsl `Feeds` against the physical relations

Each lemma says that one physical relation of `Physics.lean` holds exactly when
some rsdsl `Feeds` into the cell exists whose source delivers power
(`physDelivers`). `Support` is needed where the rsdsl rule omits a direction
that `Support` makes impossible (dust above a torch, a torch or lever powering
its own support).
-/

namespace RedstoneFormal.Geo

open Physics

/-- What a source delivers physically along a relation of that kind. -/
def physDelivers (w : World) (st : State) (s : Pos) : Source → Sink → Bool
  | .dust, _ => decide (st.level s > 0)
  | .solid, .dust => strongPowered w st s
  | .solid, _ => blockPowered w st s
  | _, _ => st.lit s

theorem back_eq {p : Pos} {e d : Dir6} (h : (p.step e).step d = p) : d = e.opposite :=
  step_inj (h.trans (step_opposite p e).symm)

theorem beq_pos {p q : Pos} : (p == q) = true ↔ p = q := beq_iff_eq

theorem block_beq {a b : Block} : (a == b) = true ↔ a = b := beq_iff_eq

/-- rsdsl `Strong` is `strongPowered` with `Powered = lit`. -/
theorem strong_eq (w : World) (st : State) (c : Pos) :
    strong w st.lit c = strongPowered w st c := rfl

theorem hard_of_strong {w : World} {pw : Pos → Bool} {c : Pos} (h : strong w pw c = true) :
    hard w c = true := by
  simp only [strong, hard, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true] at h ⊢
  refine ⟨h.1, ?_⟩
  rcases h.2 with (h | ⟨d, hd, h⟩) | ⟨a, ha, h⟩
  · exact Or.inl (Or.inl h.1)
  · exact Or.inl (Or.inr ⟨d, hd, h.1⟩)
  · exact Or.inr ⟨a, ha, h.1⟩

theorem isDust_iff {b : Block} : b.isDust = true ↔ b = .dust := by
  cases b <;> simp [Block.isDust]

theorem isSolid_iff {b : Block} : b.isSolid = true ↔ b = .solid := by
  cases b <;> simp [Block.isSolid]

theorem isTorch_iff {b : Block} : b.isTorch = true ↔ ∃ a, b = .torch a := by
  cases b <;> simp [Block.isTorch]

/-! ## L-drive: `drivesDust` ⇔ a non-dust `Feeds` into the dust -/

theorem drivesDust_iff {w : World} (hS : Support w) {st : State} {c : Pos} (hc : w c = .dust)
    (e : Dir6) :
    drivesDust w st c e = true ↔
      ∃ f, f ≠ .dust ∧ feeds w (c.step e) c f .dust = true ∧
        physDelivers w st (c.step e) f .dust = true := by
  have hback := step_opposite c e
  constructor
  · intro h
    simp only [drivesDust] at h
    split at h
    next a hn =>
      simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at h
      refine ⟨.torch, by simp, ?_, by simpa [physDelivers] using h.1⟩
      simp only [feeds, hn, hc, Block.isTorch, Block.isDust, Bool.true_and,
        List.any_eq_true, Bool.and_eq_true, bne_iff_ne, ne_eq, beq_pos]
      refine ⟨e.opposite, mem_Dir6_all _, ?_, hback.symm⟩
      intro hup
      have he : e = .down := by cases e <;> simp_all [Dir6.opposite]
      subst he
      have := hS.dust c hc
      rw [hn] at this
      simp [Block.isSolid] at this
    next a hn =>
      refine ⟨.switch, by simp, ?_, by simpa [physDelivers] using h⟩
      simp only [feeds, hn, hc, Block.isDust, Bool.true_and, List.any_eq_true,
        Bool.and_eq_true, bne_iff_ne, ne_eq, beq_pos]
      refine ⟨e.opposite, mem_Dir6_all _, ?_, hback.symm⟩
      intro hdir
      have := hS.switch _ a hn
      rw [← hdir, hback, hc] at this
      simp [Block.isSolid] at this
    next d hn =>
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      refine ⟨.repeater, by simp, ?_, by simpa [physDelivers] using h.1⟩
      simp only [feeds, hn, hc, Block.isDust, Bool.and_true, beq_pos]
      rw [step4_eq, toDir6_opposite, ← h.2, hback]
    next hn =>
      refine ⟨.solid, by simp, ?_, by simpa [physDelivers] using h⟩
      have hh : hard w (c.step e) = true := hard_of_strong (by rwa [strong_eq])
      simp only [feeds, hh, hc, Block.isDust, Bool.true_and, List.any_eq_true, beq_pos]
      exact ⟨e.opposite, mem_Dir6_all _, hback.symm⟩
    next => simp at h
  · rintro ⟨f, hf, hfeed, hdel⟩
    simp only [drivesDust]
    cases f with
    | dust => exact absurd rfl hf
    | torch =>
      simp only [feeds, Bool.and_eq_true, List.any_eq_true, bne_iff_ne, ne_eq, beq_pos] at hfeed
      obtain ⟨⟨ht, -⟩, d, -, hup, hd⟩ := hfeed
      obtain ⟨a, ha⟩ := isTorch_iff.1 ht
      have hd' := back_eq hd.symm
      rw [ha]
      simp only [physDelivers] at hdel
      simp only [hdel, Bool.true_and, bne_iff_ne, ne_eq]
      intro hdir
      have := hS.torch _ a ha
      rw [← hdir, hback, hc] at this
      simp [Block.isSolid] at this
    | repeater =>
      simp only [feeds] at hfeed
      split at hfeed
      next d hn =>
        simp only [Bool.and_eq_true, beq_pos] at hfeed
        rw [hn]
        simp only [physDelivers] at hdel
        have := back_eq (hfeed.1.symm)
        rw [toDir6_opposite] at this
        have he : e = d.toDir6 := by
          have := congrArg Dir6.opposite this
          simpa [Dir6.opposite_opposite] using this.symm
        subst he
        simp [hdel]
      next => simp at hfeed
    | solid =>
      simp only [feeds, Bool.and_eq_true, hard] at hfeed
      have hs := isSolid_iff.1 hfeed.1.1.1
      rw [hs]
      simpa [physDelivers] using hdel
    | switch =>
      simp only [feeds] at hfeed
      split at hfeed
      next a hn =>
        rw [hn]
        simpa [physDelivers] using hdel
      next => simp at hfeed

theorem step4_back {r s : Pos} {d : Dir4} (h : r = s.step4 d) : s = r.step4 d.opposite := by
  subst h; rw [step4_eq, step4_eq, toDir6_opposite, step_opposite]

theorem step_up_down (p : Pos) : (p.step .up).step .down = p := step_opposite p .up

theorem step_down_up (p : Pos) : (p.step .down).step .up = p := step_opposite p .down

/-- `(p + d - z) + (-d) + z = p`, the stair seen from its upper end. -/
theorem stair_back (p : Pos) (d : Dir4) :
    (((p.step4 d).step .down).step4 d.opposite).step .up = p := by
  rw [pos_eq_iff]; cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6, Dir4.opposite] <;> omega

theorem stair_up (p : Pos) (d : Dir4) :
    ((p.step4 d).step .down).step .up = p.step4 d := step_down_up _

theorem stair_mid (p : Pos) (d : Dir4) :
    ((p.step4 d).step .up).step4 d.opposite = p.step .up := by
  rw [pos_eq_iff]; cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6, Dir4.opposite] <;> omega

/-! ## L-dust: `dustNeighbors` ⇔ dust-to-dust `Feeds` -/

theorem mem_dustNeighbors {w : World} {c n : Pos} :
    n ∈ dustNeighbors w c ↔ (w n).isDust = true ∧ ∃ d : Dir4,
      n = c.step4 d ∨
      ((w (c.step4 d)).isSolid = true ∧ (w (c.step .up)).isSolid = false ∧
        n = (c.step4 d).step .up) ∨
      ((w (c.step4 d)).isSolid = false ∧ n = (c.step4 d).step .down) := by
  unfold dustNeighbors
  rw [List.mem_filter, List.mem_flatMap]
  constructor
  · rintro ⟨⟨d, -, hn⟩, hd⟩
    refine ⟨hd, d, ?_⟩
    simp only [List.mem_cons] at hn
    rcases hn with hn | hn
    · exact Or.inl hn
    · cases h1 : (w (c.step4 d)).isSolid <;> cases h2 : (w (c.step .up)).isSolid <;>
        simp_all
  · rintro ⟨hd, d, hn⟩
    refine ⟨⟨d, mem_Dir4_all d, ?_⟩, hd⟩
    simp only [List.mem_cons]
    rcases hn with hn | ⟨h1, h2, hn⟩ | ⟨h1, hn⟩
    · exact Or.inl hn
    · simp [h1, h2, hn]
    · simp [h1, hn]

theorem dustNeighbors_iff {w : World} (hS : Support w) {c : Pos} (hc : w c = .dust) (n : Pos) :
    n ∈ dustNeighbors w c ↔ feeds w n c .dust .dust = true := by
  rw [mem_dustNeighbors]
  simp only [feeds, hc, Block.isDust, Bool.and_true, Bool.and_eq_true, List.any_eq_true,
    Bool.or_eq_true, beq_pos, Bool.not_eq_true']
  constructor
  · rintro ⟨hn, d, h | ⟨-, h2, h⟩ | ⟨h1, h⟩⟩
    · exact ⟨hn, d.opposite, mem_Dir4_all _, Or.inl (Or.inl (step4_back h))⟩
    · exact ⟨hn, d, mem_Dir4_all _, Or.inr ⟨h, h2⟩⟩
    · refine ⟨hn, d.opposite, mem_Dir4_all _, Or.inl (Or.inr ⟨?_, ?_⟩)⟩
      · rw [h, stair_back]
      · rw [h, stair_up, h1]
  · rintro ⟨hn, d, -, (h | ⟨h, h2⟩) | ⟨h, h2⟩⟩
    · exact ⟨hn, d.opposite, Or.inl (step4_back h)⟩
    · refine ⟨hn, d.opposite, Or.inr (Or.inr ⟨?_, ?_⟩)⟩
      · rw [h, stair_mid]; exact h2
      · rw [h, stair_mid, step_up_down]
    · refine ⟨hn, d, ?_⟩
      cases hs : (w (c.step4 d)).isSolid
      · exfalso
        have := hS.dust n (isDust_iff.1 hn)
        rw [h, step_up_down, hs] at this
        exact Bool.false_ne_true this
      · exact Or.inr (Or.inl ⟨rfl, h2, h⟩)

/-! ## L-block: `blockPowered` ⇔ a `Feeds` into the block from a delivering source -/

theorem blockPowered_iff {w : World} {st : State} {b : Pos} (hb : w b = .solid) :
    blockPowered w st b = true ↔
      ∃ s f, feeds w s b f .solid = true ∧ physDelivers w st s f .solid = true := by
  constructor
  · intro h
    simp only [blockPowered, strongPowered, dustPowered, hb, Block.isSolid, Bool.true_and,
      Bool.or_eq_true, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq] at h
    rcases h with ((⟨ht, hl⟩ | ⟨d, -, hr, hl⟩) | ⟨a, -, hsw, hl⟩) | (⟨hd, hl⟩ | ⟨d, -, hp, hl⟩)
    · refine ⟨b.step .down, .torch, ?_, by simpa [physDelivers] using hl⟩
      simp [feeds, ht, hb, Block.isSolid, step_down_up]
    · refine ⟨b.step4 d, .repeater, ?_, by simpa [physDelivers] using hl⟩
      rw [block_beq] at hr
      simp only [feeds, hr, hb, Block.isSolid, Bool.and_true, beq_pos]
      exact step4_back rfl
    · refine ⟨b.step a.dir.opposite, .switch, ?_, by simpa [physDelivers] using hl⟩
      rw [block_beq] at hsw
      simp only [feeds, hsw, beq_pos]
      have := step_opposite b a.dir.opposite
      rw [Dir6.opposite_opposite] at this
      exact this.symm
    · refine ⟨b.step .up, .dust, ?_, by simpa [physDelivers] using hl⟩
      simp [feeds, hd, step_up_down]
    · refine ⟨b.step4 d, .dust, ?_, by simpa [physDelivers] using hl⟩
      have hdust : (w (b.step4 d)).isDust = true := by
        simp only [points, Bool.and_eq_true] at hp; exact hp.1
      simp only [feeds, hdust, hb, Block.isSolid, Bool.true_and, Bool.and_true, Bool.or_eq_true,
        beq_pos, List.any_eq_true, Bool.and_eq_true]
      exact Or.inr ⟨d.opposite, mem_Dir4_all _, step4_back rfl, hp⟩
  · rintro ⟨s, f, hfeed, hdel⟩
    simp only [blockPowered, strongPowered, dustPowered, hb, Block.isSolid, Bool.true_and,
      Bool.or_eq_true, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq]
    cases f with
    | dust =>
      simp only [feeds, Bool.and_eq_true, Bool.or_eq_true, beq_pos, List.any_eq_true] at hfeed
      simp only [physDelivers, decide_eq_true_eq] at hdel
      obtain ⟨hd, h | ⟨d, -, ⟨hbs, hp⟩, -⟩⟩ := hfeed
      · subst h
        rw [step_down_up]
        exact Or.inr (Or.inl ⟨hd, hdel⟩)
      · have hs := step4_back hbs
        refine Or.inr (Or.inr ⟨d.opposite, mem_Dir4_all _, ?_, ?_⟩)
        · rw [← hs, Dir4.opposite_opposite]; exact hp
        · rw [← hs]; exact hdel
    | torch =>
      simp only [feeds, Bool.and_eq_true, beq_pos] at hfeed
      obtain ⟨⟨ht, h⟩, -⟩ := hfeed
      subst h
      rw [step_up_down]
      exact Or.inl (Or.inl (Or.inl ⟨ht, by simpa [physDelivers] using hdel⟩))
    | repeater =>
      simp only [feeds] at hfeed
      split at hfeed
      next d hr =>
        simp only [Bool.and_eq_true, beq_pos] at hfeed
        have hs := step4_back hfeed.1
        rw [Dir4.opposite_opposite] at hs
        subst hs
        refine Or.inl (Or.inl (Or.inr ⟨d, mem_Dir4_all _, by simp [hr], ?_⟩))
        simpa [physDelivers] using hdel
      next => simp at hfeed
    | solid => simp [feeds] at hfeed
    | switch =>
      simp only [feeds] at hfeed
      split at hfeed
      next a hsw =>
        rw [beq_pos] at hfeed
        subst hfeed
        refine Or.inl (Or.inr ⟨a, mem_Attach_all a, ?_, ?_⟩)
        · rw [step_opposite]; simp [hsw]
        · rw [step_opposite]; simpa [physDelivers] using hdel
      next => simp at hfeed

/-! ## L-rep: `repeaterInput` ⇔ a `Feeds` into the repeater from a delivering source -/

theorem repeater_back {w : World} {s r : Pos} {d e : Dir4} (hr : w r = .repeater d)
    (h : r = s.step4 e) (hk : w r = .repeater e.opposite) : s = r.step4 d := by
  rw [hr] at hk
  injection hk with hk
  subst hk
  exact step4_back h

theorem repeaterInput_iff {w : World} (hS : Support w) {st : State} {r : Pos} {d : Dir4}
    (hr : w r = .repeater d) :
    repeaterInput w st r d = true ↔
      ∃ s f, feeds w s r f .repeater = true ∧ physDelivers w st s f .repeater = true := by
  have hb : r = (r.step4 d).step4 d.opposite := by
    rw [step4_eq, step4_eq, toDir6_opposite, step_opposite]
  have hrk : w r = .repeater d.opposite.opposite := by rw [Dir4.opposite_opposite]; exact hr
  constructor
  · intro h
    simp only [repeaterInput] at h
    split at h
    next hn =>
      refine ⟨r.step4 d, .dust, ?_, by simpa [physDelivers] using h⟩
      simp only [feeds, hn, Block.isDust, Bool.true_and, List.any_eq_true, Bool.and_eq_true,
        beq_pos, block_beq]
      exact ⟨d.opposite, mem_Dir4_all _, hb, hrk⟩
    next a hn =>
      refine ⟨r.step4 d, .torch, ?_, by simpa [physDelivers] using h⟩
      simp only [feeds, hn, Block.isTorch, Bool.true_and, List.any_eq_true, Bool.and_eq_true,
        beq_pos, block_beq]
      exact ⟨d.opposite, mem_Dir4_all _, hb, hrk⟩
    next a hn =>
      refine ⟨r.step4 d, .switch, ?_, by simpa [physDelivers] using h⟩
      simp only [feeds, hn, List.any_eq_true, Bool.and_eq_true, beq_pos, block_beq,
        bne_iff_ne, ne_eq]
      refine ⟨d.opposite, mem_Dir4_all _, ⟨?_, hb⟩, hrk⟩
      intro hdir
      have := hS.switch _ a hn
      rw [← hdir, ← step4_eq, ← hb, hr] at this
      simp [Block.isSolid] at this
    next e hn =>
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨hl, rfl⟩ := h
      refine ⟨r.step4 e, .repeater, ?_, by simpa [physDelivers] using hl⟩
      simp only [feeds, hn, Bool.and_eq_true, beq_pos, block_beq]
      exact ⟨hb, hr⟩
    next hn =>
      refine ⟨r.step4 d, .solid, ?_, by simpa [physDelivers] using h⟩
      simp only [feeds, hn, Block.isSolid, Bool.true_and, List.any_eq_true, Bool.and_eq_true,
        beq_pos, block_beq]
      exact ⟨d.opposite, mem_Dir4_all _, hb, hrk⟩
    next => simp at h
  · rintro ⟨s, f, hfeed, hdel⟩
    simp only [repeaterInput]
    cases f with
    | dust =>
      simp only [feeds, Bool.and_eq_true, List.any_eq_true, beq_pos, block_beq] at hfeed
      obtain ⟨hd, e, -, he, hk⟩ := hfeed
      have hs := repeater_back hr he hk
      subst hs
      rw [isDust_iff.1 hd]
      simpa [physDelivers] using hdel
    | torch =>
      simp only [feeds, Bool.and_eq_true, List.any_eq_true, beq_pos, block_beq] at hfeed
      obtain ⟨ht, e, -, he, hk⟩ := hfeed
      have hs := repeater_back hr he hk
      subst hs
      obtain ⟨a, ha⟩ := isTorch_iff.1 ht
      rw [ha]
      simpa [physDelivers] using hdel
    | repeater =>
      simp only [feeds] at hfeed
      split at hfeed
      next e hn =>
        simp only [Bool.and_eq_true, beq_pos, block_beq] at hfeed
        obtain ⟨he, hk⟩ := hfeed
        have hed : e = d := by rw [hr] at hk; injection hk with hk; exact hk.symm
        subst hed
        have hs := step4_back he
        rw [Dir4.opposite_opposite] at hs
        subst hs
        rw [hn]
        simpa [physDelivers] using hdel
      next => simp at hfeed
    | solid =>
      simp only [feeds, Bool.and_eq_true, List.any_eq_true, beq_pos, block_beq] at hfeed
      obtain ⟨hd, e, -, he, hk⟩ := hfeed
      have hs := repeater_back hr he hk
      subst hs
      rw [isSolid_iff.1 hd]
      simpa [physDelivers] using hdel
    | switch =>
      simp only [feeds] at hfeed
      split at hfeed
      next a hn =>
        simp only [List.any_eq_true, Bool.and_eq_true, beq_pos, block_beq] at hfeed
        obtain ⟨e, -, ⟨-, he⟩, hk⟩ := hfeed
        have hs := repeater_back hr he hk
        subst hs
        rw [hn]
        simpa [physDelivers] using hdel
      next => simp at hfeed

end RedstoneFormal.Geo
