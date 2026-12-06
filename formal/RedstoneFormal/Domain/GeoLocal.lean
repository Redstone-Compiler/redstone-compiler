import RedstoneFormal.Domain.GeoSupport

/-!
# Local interference facts (start of track G2, `docs/geometric_network_bound.md` 5절)

The support count of `GeoSupport.lean` does not raise the XOR2 class bound (15): the
least networks already put every dust on a block of a fitting class. What rules out the
15-block XOR network is interference between neighbours. This file proves the local
facts that argument uses, on S0, with no Φ hypothesis.

* `dust_lit_of_strong_adj`, `dust_lit_of_switch_adj`, `dust_lit_of_torch_adj`: dust next
  to a strongly powered block (any of the six sides), a lit lever, or a lit torch that does
  not hang toward it, is lit. In class terms: every such neighbour's mask is inside the
  dust's class.
* `cross_points`, `cross_dust_powers`: dust with no connection is a cross; when lit it
  powers every solid block beside it. In class terms: `d ⊆ s` for every such block.
* `wall_torch_dust_window`: a wall torch under block `y`, hanging on block `z`, and dust on
  top of `z` put the dust beside `y`; if the dust is a cross it powers `y` whenever it is
  lit. This is the window that kills the cost-15 XOR network (doc 5절).
-/

namespace RedstoneFormal.Domain.Local

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.Proj

variable {w : World} {st : State} {i : Pos → Bool}

/-- Dust whose neighbour on side `e` drives it is lit (level 15). -/
theorem dust_lit_of_drives (hs : Settled w st i) {c : Pos} (hc : w c = .dust) {e : Dir6}
    (hd : drivesDust w st c e = true) : onSt w st c = true := by
  have h := hs c
  simp only [cellSettled, hc, beq_iff_eq] at h
  have hany : Dir6.all.any (drivesDust w st c) = true :=
    List.any_eq_true.2 ⟨e, by cases e <;> simp [Dir6.all], hd⟩
  have h15 : dustTarget w st c = 15 := by simp only [dustTarget, hany, ↓reduceIte]
  rw [onSt_dust hc, h, h15]
  decide

/-- Dust beside (or on, or under) a strongly powered block is lit. -/
theorem dust_lit_of_strong_adj (hs : Settled w st i) {c : Pos} (hc : w c = .dust) (e : Dir6)
    (hb : w (c.step e) = .solid) (hp : strongPowered w st (c.step e) = true) :
    onSt w st c = true :=
  dust_lit_of_drives hs hc (e := e) (by simp [drivesDust, hb, hp])

/-- Dust beside a lit lever is lit. -/
theorem dust_lit_of_switch_adj (hs : Settled w st i) {c : Pos} (hc : w c = .dust) (e : Dir6)
    {a : Attach} (hl : w (c.step e) = .switch a) (hp : st.lit (c.step e) = true) :
    onSt w st c = true :=
  dust_lit_of_drives hs hc (e := e) (by simp [drivesDust, hl, hp])

/-- Dust beside a lit torch is lit, unless the torch hangs toward the dust. -/
theorem dust_lit_of_torch_adj (hs : Settled w st i) {c : Pos} (hc : w c = .dust) (e : Dir6)
    {a : Attach} (ht : w (c.step e) = .torch a) (hp : st.lit (c.step e) = true)
    (hne : e.opposite ≠ a.dir) : onSt w st c = true :=
  dust_lit_of_drives hs hc (e := e) (by simp [drivesDust, ht, hp, hne])

/-- Dust with no connection points every way (a cross). -/
theorem cross_points {c : Pos} (hc : w c = .dust) (hx : ∀ d, conn w c d = false) (d : Dir4) :
    points w c d = true := by
  simp only [points, hc, Block.isDust, Bool.true_and, Bool.or_eq_true, hx, Bool.false_eq_true,
    false_or]
  simp

theorem step4_step4_opposite (p : Pos) (d : Dir4) : (p.step4 d).step4 d.opposite = p := by
  obtain ⟨x, y, z⟩ := p
  cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6, Dir4.opposite]

/-- A lit cross dust powers every solid block beside it. -/
theorem cross_dust_powers {c : Pos} (hc : w c = .dust) (hx : ∀ d, conn w c d = false)
    (hl : 0 < st.level c) (d : Dir4) (hb : w (c.step4 d) = .solid) :
    dustPowered w st (c.step4 d) = true := by
  simp only [dustPowered, hb, Block.isSolid, Bool.true_and, Bool.or_eq_true]
  refine Or.inr (List.any_eq_true.2 ⟨d.opposite, by cases d <;> simp [Dir4.all, Dir4.opposite], ?_⟩)
  rw [step4_step4_opposite, Dir4.opposite_opposite, cross_points hc hx d]
  simpa using hl

theorem up_step4 (p : Pos) (e : Dir4) : (p.step .up).step4 e = (p.step4 e).step .up := by
  obtain ⟨x, y, z⟩ := p
  cases e <;> simp [Pos.step4, Pos.step, Dir4.toDir6]

/--
**The window of the XOR network.** A torch at `q` hangs on the wall of block `z`
(`q = z.step4 e`) and stands under block `y` (`y = q.step .up`); dust `c` lies on top of
`z`. Then `c` is beside `y`, and if `c` is a cross, `y` is powered whenever `c` is lit:
the dust's class is inside `y`'s class.
-/
theorem wall_torch_dust_window {z : Pos} {e : Dir4}
    (hy : w ((z.step4 e).step .up) = .solid) (hc : w (z.step .up) = .dust)
    (hx : ∀ d, conn w (z.step .up) d = false) (hl : 0 < st.level (z.step .up)) :
    blockPowered w st ((z.step4 e).step .up) = true := by
  have h := cross_dust_powers (st := st) hc hx hl e (by rw [up_step4]; exact hy)
  rw [up_step4] at h
  simp [blockPowered, h]

end RedstoneFormal.Domain.Local
