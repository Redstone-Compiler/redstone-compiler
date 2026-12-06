import RedstoneFormal.Domain.GeoInterfere

/-!
# Tight layouts and the XOR2 survivors (track G3, `docs/geometric_network_bound.md` 9절)

G2 (`GeoInterfere.lean`) leaves four XOR2 node sets at the default-Φ budget 15 (all
wires repeaters). This file proves that none of them has a 15-block layout, on S0.

**Tightness (`tight_unique`).** If a layout has no more non-air cells than levers plus
network nodes, every node has exactly one cell and every non-air cell is a lever or a
node cell. This is the "one cell per node" step of the G2 measurement, now a theorem:
the levers, one cell per node and any further cell are distinct non-air cells
(`extra_cell`).

**Geometry (`xor_forced`, `xor_final`).** Positions are integer triples. The torches
`~a` and `~b` stand under the blocks `S(d,d)` and `S(b,b)` and hang on `S(a,a)` and
`S(c,c)`; each lever and the repeater of its class strongly power the two blocks whose
strong mask contains the lever class; a repeater reads its lever or its lever's block.
Heights alone force the lever to stand on top of its block and the repeater to read it
(`xor_forced`). Then the blocks under the two repeaters cannot be placed (`xor_final`).

**Physics (`xor_tight_false`).** S0 settled states, the support rules and the class
bits of the survivors' nodes give exactly the hypotheses of the geometric lemmas.
`xor2_survivor_bound` combines it with tightness: a layout whose projected nodes are
among the survivors' nodes has at least `levers + nodes + 1` blocks (16 for the
13-node survivors).
-/

namespace RedstoneFormal.Domain.Tight

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj Classical

/-! ## Tightness -/

section Tight

variable {w : World} {sel : Nat → State} {N : Nat} {cells ls : List Pos}

/-- Some cell of node `x` (if there is one). -/
noncomputable def cellOf (w : World) (sel : Nat → State) (N : Nat) (x : Node) : Pos :=
  if h : ∃ c, nodeOf w sel N c = some x then Classical.choose h else ⟨0, 0, 0⟩

theorem cellOf_spec {x : Node} (h : ∃ c, nodeOf w sel N c = some x) :
    nodeOf w sel N (cellOf w sel N x) = some x := by
  unfold cellOf
  split
  · exact Classical.choose_spec ‹_›
  · exact absurd h ‹_›

/--
**One more cell.** The levers, one cell `g x` per node and a non-air cell `e` that is
neither a lever nor any `g x` are distinct non-air cells.
-/
theorem extra_cell (hfin : FiniteWorld w cells) (hll : LeverList w ls) (hln : ls.Nodup)
    (g : Node → Pos) (hg : ∀ x ∈ nodesOf w sel N cells, nodeOf w sel N (g x) = some x)
    {e : Pos} (he : w e ≠ .air) (hel : ∀ a, w e ≠ .switch a)
    (heg : ∀ x ∈ nodesOf w sel N cells, g x ≠ e) :
    ls.length + (nodesOf w sel N cells).length + 1 ≤ blocks w cells := by
  have hnd : (nodesOf w sel N cells).Nodup := nodup_dedupL _
  have hG : ((nodesOf w sel N cells).map g).Nodup := by
    apply nodup_map_on _ _ hnd
    intro a ha b hb hab
    have h1 := hg a ha
    rw [hab, hg b hb] at h1
    exact (Option.some.inj h1).symm
  have hL : (ls ++ (nodesOf w sel N cells).map g ++ [e]).Nodup := by
    rw [List.nodup_append, List.nodup_append]
    refine ⟨⟨hln, hG, ?_⟩, List.nodup_cons.2 ⟨by simp, List.nodup_nil⟩, ?_⟩
    · intro a ha b hb hab
      subst hab
      obtain ⟨x, hx, hxa⟩ := List.mem_map.1 hb
      obtain ⟨s, hs⟩ := hll.switch _ ha
      have := hg x hx
      rw [hxa, nodeOf_switch hs] at this
      cases this
    · intro a ha b hb hab
      rw [List.mem_singleton] at hb
      subst hb
      subst hab
      rcases List.mem_append.1 ha with ha | ha
      · obtain ⟨s, hs⟩ := hll.switch _ ha
        exact hel s hs
      · obtain ⟨x, hx, hxe⟩ := List.mem_map.1 ha
        exact heg x hx hxe
  have hsub : ls ++ (nodesOf w sel N cells).map g ++ [e] ⊆ cells.filter fun p => w p != .air := by
    intro c hc
    rw [List.mem_filter]
    have hna : w c ≠ .air := by
      rcases List.mem_append.1 hc with hc | hc
      · rcases List.mem_append.1 hc with hc | hc
        · obtain ⟨a, ha⟩ := hll.switch c hc
          rw [ha]; simp
        · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hc
          exact nodeOf_ne_air (hg x hx)
      · rw [List.mem_singleton] at hc
        subst hc
        exact he
    exact ⟨Classical.byContradiction fun h => hna (hfin c h), by simpa using hna⟩
  have := ClassNetwork.length_le_of_nodup_subset _ _ hL hsub
  simp only [List.length_append, List.length_map, List.length_singleton] at this
  unfold blocks
  omega

/--
**Slack counting.** The levers, one cell `g x` per node and any duplicate-free list `E` of
further non-air cells (dead cells, second cells of a node, extra supports) are distinct
non-air cells: `levers + nodes + |E| ≤ blocks`. A layout with `blocks = levers + nodes + s`
has at most `s` such cells.
-/
theorem extra_cells (hfin : FiniteWorld w cells) (hll : LeverList w ls) (hln : ls.Nodup)
    (g : Node → Pos) (hg : ∀ x ∈ nodesOf w sel N cells, nodeOf w sel N (g x) = some x)
    {E : List Pos} (hE : E.Nodup) (he : ∀ e ∈ E, w e ≠ .air) (hel : ∀ e ∈ E, ∀ a, w e ≠ .switch a)
    (heg : ∀ e ∈ E, ∀ x ∈ nodesOf w sel N cells, g x ≠ e) :
    ls.length + (nodesOf w sel N cells).length + E.length ≤ blocks w cells := by
  have hnd : (nodesOf w sel N cells).Nodup := nodup_dedupL _
  have hG : ((nodesOf w sel N cells).map g).Nodup := by
    apply nodup_map_on _ _ hnd
    intro a ha b hb hab
    have h1 := hg a ha
    rw [hab, hg b hb] at h1
    exact (Option.some.inj h1).symm
  have hL : (ls ++ (nodesOf w sel N cells).map g ++ E).Nodup := by
    rw [List.nodup_append, List.nodup_append]
    refine ⟨⟨hln, hG, ?_⟩, hE, ?_⟩
    · intro a ha b hb hab
      subst hab
      obtain ⟨x, hx, hxa⟩ := List.mem_map.1 hb
      obtain ⟨s, hs⟩ := hll.switch _ ha
      have := hg x hx
      rw [hxa, nodeOf_switch hs] at this
      cases this
    · intro a ha b hb hab
      subst hab
      rcases List.mem_append.1 ha with ha | ha
      · obtain ⟨s, hs⟩ := hll.switch _ ha
        exact hel a hb s hs
      · obtain ⟨x, hx, hxe⟩ := List.mem_map.1 ha
        exact heg a hb x hx hxe
  have hsub : ls ++ (nodesOf w sel N cells).map g ++ E ⊆ cells.filter fun p => w p != .air := by
    intro c hc
    rw [List.mem_filter]
    have hna : w c ≠ .air := by
      rcases List.mem_append.1 hc with hc | hc
      · rcases List.mem_append.1 hc with hc | hc
        · obtain ⟨a, ha⟩ := hll.switch c hc
          rw [ha]; simp
        · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hc
          exact nodeOf_ne_air (hg x hx)
      · exact he c hc
    exact ⟨Classical.byContradiction fun h => hna (hfin c h), by simpa using hna⟩
  have := ClassNetwork.length_le_of_nodup_subset _ _ hL hsub
  simp only [List.length_append, List.length_map] at this
  unfold blocks
  omega

/-- Levers and one cell per node never exceed the blocks. -/
theorem nodes_count (hfin : FiniteWorld w cells) (hll : LeverList w ls) (hln : ls.Nodup) :
    ls.length + (nodesOf w sel N cells).length ≤ blocks w cells := by
  have hg : ∀ x ∈ nodesOf w sel N cells, nodeOf w sel N (cellOf w sel N x) = some x :=
    fun x hx => cellOf_spec ((mem_nodesOf hfin).1 hx)
  have hnd : (nodesOf w sel N cells).Nodup := nodup_dedupL _
  have hG : ((nodesOf w sel N cells).map (cellOf w sel N)).Nodup := by
    apply nodup_map_on _ _ hnd
    intro a ha b hb hab
    have h1 := hg a ha
    rw [hab, hg b hb] at h1
    exact (Option.some.inj h1).symm
  have hL : (ls ++ (nodesOf w sel N cells).map (cellOf w sel N)).Nodup := by
    rw [List.nodup_append]
    refine ⟨hln, hG, ?_⟩
    intro a ha b hb hab
    subst hab
    obtain ⟨x, hx, hxa⟩ := List.mem_map.1 hb
    obtain ⟨s, hs⟩ := hll.switch _ ha
    have := hg x hx
    rw [hxa, nodeOf_switch hs] at this
    cases this
  have hsub : ls ++ (nodesOf w sel N cells).map (cellOf w sel N) ⊆
      cells.filter fun p => w p != .air := by
    intro c hc
    rw [List.mem_filter]
    have hna : w c ≠ .air := by
      rcases List.mem_append.1 hc with hc | hc
      · obtain ⟨a, ha⟩ := hll.switch c hc
        rw [ha]; simp
      · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hc
        exact nodeOf_ne_air (hg x hx)
    exact ⟨Classical.byContradiction fun h => hna (hfin c h), by simpa using hna⟩
  have := ClassNetwork.length_le_of_nodup_subset _ _ hL hsub
  simp only [List.length_append, List.length_map] at this
  unfold blocks
  omega

/--
**Tight layouts.** If the non-air cells are no more than the levers plus the nodes, every
node has exactly one cell and every non-air cell is a lever or a node cell.
-/
theorem tight_unique (hfin : FiniteWorld w cells) (hll : LeverList w ls) (hln : ls.Nodup)
    (ht : blocks w cells ≤ ls.length + (nodesOf w sel N cells).length) :
    (∀ c c' x, nodeOf w sel N c = some x → nodeOf w sel N c' = some x → c = c') ∧
      (∀ c, w c ≠ .air → (∃ a, w c = .switch a) ∨ ∃ x, nodeOf w sel N c = some x) := by
  constructor
  · intro c c' x hc hc'
    refine Classical.byContradiction fun hne => ?_
    let g : Node → Pos := fun y => if y = x then c else cellOf w sel N y
    have hg : ∀ y ∈ nodesOf w sel N cells, nodeOf w sel N (g y) = some y := by
      intro y hy
      by_cases hyx : y = x
      · subst hyx
        simp only [g, ↓reduceIte]
        exact hc
      · simp only [g, hyx, ↓reduceIte]
        exact cellOf_spec ((mem_nodesOf hfin).1 hy)
    have := extra_cell hfin hll hln g hg (e := c') (nodeOf_ne_air hc')
      (fun a ha => by rw [nodeOf_switch ha] at hc'; cases hc')
      (by
        intro y hy hgy
        have h1 := hg y hy
        rw [hgy, hc'] at h1
        have hyx : x = y := Option.some.inj h1
        subst hyx
        simp only [g, ↓reduceIte] at hgy
        exact hne hgy)
    omega
  · intro c hc
    by_cases hs : ∃ a, w c = .switch a
    · exact Or.inl hs
    · right
      cases hx : nodeOf w sel N c with
      | some x => exact ⟨x, rfl⟩
      | none =>
        exfalso
        have := extra_cell hfin hll hln (cellOf w sel N)
          (fun x hx => cellOf_spec ((mem_nodesOf hfin).1 hx)) (e := c) hc
          (fun a ha => hs ⟨a, ha⟩)
          (by
            intro y hy hgy
            have h1 := cellOf_spec (w := w) (sel := sel) (N := N) ((mem_nodesOf hfin).1 hy)
            rw [hgy, hx] at h1
            cases h1)
        omega

end Tight

/-! ## Integer geometry -/

/-- `(u, v)` is a horizontal unit step. -/
def HU (u v : Int) : Prop :=
  (u = 1 ∧ v = 0) ∨ (u = -1 ∧ v = 0) ∨ (u = 0 ∧ v = 1) ∨ (u = 0 ∧ v = -1)

/-- `q` is directly above `p`. -/
def Above (p q : Pos) : Prop := q.x = p.x ∧ q.y = p.y ∧ q.z = p.z + 1

/-- `q` is a horizontal neighbour of `p`. -/
def Beside (p q : Pos) : Prop := q.z = p.z ∧ HU (q.x - p.x) (q.y - p.y)

/-- A torch or lever at `p` hangs on `q` (on top of it or on its side). -/
def Hang (p q : Pos) : Prop := Above q p ∨ Beside p q

/-- A repeater at `r` reads `b` and drives `f` (`f` opposite `b`). -/
def Rep (r b f : Pos) : Prop :=
  Beside r b ∧ f.z = r.z ∧ f.x - r.x = r.x - b.x ∧ f.y - r.y = r.y - b.y

/-- Equal coordinates. -/
def Same (p q : Pos) : Prop := p.x = q.x ∧ p.y = q.y ∧ p.z = q.z

/-- Different coordinates. -/
def Diff (p q : Pos) : Prop := p.x ≠ q.x ∨ p.y ≠ q.y ∨ p.z ≠ q.z

theorem HU.ne {u v : Int} (h : HU u v) : u ≠ 0 ∨ v ≠ 0 := by
  unfold HU at h; omega

theorem Rep.z {r b f : Pos} (h : Rep r b f) : b.z = r.z ∧ f.z = r.z := ⟨h.1.1, h.2.1⟩

theorem Rep.diff {r b f : Pos} (h : Rep r b f) : Diff b f := by
  obtain ⟨⟨-, hu⟩, -, hx, hy⟩ := h
  have := hu.ne
  unfold Diff
  omega

theorem Hang.z {p q : Pos} (h : Hang p q) : p.z = q.z + 1 ∨ p.z = q.z := by
  rcases h with ⟨-, -, h⟩ | ⟨h, -⟩ <;> omega

theorem Same.z {p q : Pos} (h : Same p q) : p.z = q.z := h.2.2

theorem same_diff {p q : Pos} (h : Same p q) (h' : Diff p q) : False := by
  unfold Same Diff at *
  omega

/--
**Heights force the configuration.** Torch `t5` hangs on `sa` under `sd`, torch `t3` hangs
on `sc` under `sb`. Lever `la` hangs on one of `sa`, `sb`; repeater `ra` drives the other
and reads `ba ∈ {la, sa}`. The same for `lb`, `rc`, `bc` with `sc`, `sd`. Then the levers
stand on top of `sa` and `sc`, the repeaters read the levers and drive `sb` and `sd`, and
both torches hang on walls.
-/
theorem xor_forced {sa sb sc sd t5 t3 la lb ra rc ba bc : Pos}
    (h1 : Above t5 sd) (h2 : Hang t5 sa) (h3 : Above t3 sb) (h4 : Hang t3 sc)
    (h5 : (Hang la sa ∧ Rep ra ba sb) ∨ (Hang la sb ∧ Rep ra ba sa))
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h7 : Same ba la ∨ Same ba sa) (h8 : Same bc lb ∨ Same bc sc) :
    Above sa la ∧ Same ba la ∧ Rep ra ba sb ∧ Above sc lb ∧ Same bc lb ∧ Rep rc bc sd ∧
      Beside t5 sa ∧ Beside t3 sc := by
  have z1 := h1.2.2
  have z3 := h3.2.2
  have z2 := h2.z
  have z4 := h4.z
  have z7 : ba.z = la.z ∨ ba.z = sa.z := h7.elim (fun h => Or.inl h.z) (fun h => Or.inr h.z)
  have z8 : bc.z = lb.z ∨ bc.z = sc.z := h8.elim (fun h => Or.inl h.z) (fun h => Or.inr h.z)
  rcases h5 with ⟨h5a, h5b⟩ | ⟨h5a, h5b⟩ <;> rcases h6 with ⟨h6a, h6b⟩ | ⟨h6a, h6b⟩ <;>
    have z5 := h5a.z <;> have z6 := h6a.z <;> have r5 := h5b.z <;> have r6 := h6b.z
  · have e7 : Same ba la := by
      rcases h7 with h | h
      · exact h
      · exfalso; have := h.z; omega
    have e8 : Same bc lb := by
      rcases h8 with h | h
      · exact h
      · exfalso; have := h.z; omega
    have := e7.z
    have := e8.z
    refine ⟨?_, e7, h5b, ?_, e8, h6b, ?_, ?_⟩
    · rcases h5a with h | h
      · exact h
      · exfalso; have := h.1; omega
    · rcases h6a with h | h
      · exact h
      · exfalso; have := h.1; omega
    · rcases h2 with h | h
      · exfalso; have := h.2.2; omega
      · exact h
    · rcases h4 with h | h
      · exfalso; have := h.2.2; omega
      · exact h
  · exfalso
    rcases h8 with h | h
    · have := h.z; omega
    · exact same_diff h h6b.diff
  · exfalso
    rcases h7 with h | h
    · have := h.z; omega
    · exact same_diff h h5b.diff
  · exfalso
    rcases h7 with h | h
    · rcases h8 with h' | h'
      · have := h.z; have := h'.z; omega
      · exact same_diff h' h6b.diff
    · exact same_diff h h5b.diff

/--
**No room for the repeater supports.** In the forced configuration the cells `pa`, `pc`
under the two repeaters are blocks: one of `sa`, `sb`, `sc`, `sd`, or a single further
block for both. Every choice puts a repeater on a lever cell or needs two horizontal unit
steps to add up to one.
-/
theorem xor_final {sa sb sc sd t5 t3 la lb ra rc ba bc pa pc : Pos}
    (h1 : Above t5 sd) (h3 : Above t3 sb)
    (f1 : Above sa la) (f2 : Same ba la) (f3 : Rep ra ba sb) (f4 : Above sc lb)
    (f5 : Same bc lb) (f6 : Rep rc bc sd) (f7 : Beside t5 sa) (f8 : Beside t3 sc)
    (h9 : Above pa ra) (h10 : Above pc rc)
    (h11 : Same pa sa ∨ Same pa sb ∨ Same pa sc ∨ Same pa sd ∨ Same pc sa ∨ Same pc sb ∨
      Same pc sc ∨ Same pc sd ∨ Same pa pc)
    (h12 : Diff rc la) (h13 : Diff ra lb) : False := by
  unfold Above Same Rep Beside at *
  rcases h11 with h | h | h | h | h | h | h | h | h <;> unfold HU Diff at * <;> omega

/-! ## From positions to the geometry predicates -/

theorem above_down (p : Pos) : Above (p.step .down) p := by
  obtain ⟨x, y, z⟩ := p
  simp [Above, Pos.step]

theorem hang_attach (p : Pos) (a : Attach) : Hang p (p.step a.dir) := by
  cases a with
  | floor => exact Or.inl (above_down p)
  | wall e =>
    right
    cases e <;> simp [Beside, HU, Attach.dir, Dir4.toDir6, Pos.step] <;> omega

theorem rep_geom (r : Pos) (d : Dir4) : Rep r (r.step4 d) (r.step4 d.opposite) := by
  cases d <;> simp [Rep, Beside, HU, Pos.step4, Pos.step, Dir4.toDir6, Dir4.opposite] <;> omega

theorem same_of_eq {p q : Pos} (h : p = q) : Same p q := by
  subst h
  exact ⟨rfl, rfl, rfl⟩

theorem diff_of_ne {p q : Pos} (h : p ≠ q) : Diff p q := by
  obtain ⟨a, b, c⟩ := p
  obtain ⟨a', b', c'⟩ := q
  unfold Diff
  simp only
  by_cases h1 : a = a'
  · by_cases h2 : b = b'
    · by_cases h3 : c = c'
      · subst h1; subst h2; subst h3; exact absurd rfl h
      · exact Or.inr (Or.inr h3)
    · exact Or.inr (Or.inl h2)
  · exact Or.inl h1

theorem step4_ne (p : Pos) (d : Dir4) : p.step4 d ≠ p := by
  intro h
  have := congrArg Pos.x h
  have h' := congrArg Pos.y h
  cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6] at this h' <;> omega

theorem step_dir_opposite (p : Pos) (e : Dir6) : (p.step e.opposite).step e = p := by
  have := step_opposite p e.opposite
  cases e <;> simpa [Dir6.opposite] using this

/-! ## Local physics -/

section Local

variable {w : World} {sel : Nat → State} {N : Nat}

/--
**A strong source.** A block strongly powered in case `k` has a lit torch under it, a lit
repeater facing it or a lit lever on it, whose class has bit `k` and lies inside the
block's strong mask.
-/
theorem strong_src {enc : Nat → Pos → Bool} (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    {b : Pos} {k : Nat} (hk : k < N) (h : strongPowered w (sel k) b = true) :
    ∃ q, (cls w sel N q).testBit k = true ∧ Sub N (cls w sel N q) (smask w sel N b) ∧
      ((∃ a, w q = .torch a ∧ q = b.step .down) ∨
        (∃ d, w q = .repeater d ∧ b = q.step4 d.opposite) ∨
        (∃ a, w q = .switch a ∧ b = q.step a.dir)) := by
  have _ := hsel
  have hb : (w b).isSolid = true := by
    unfold strongPowered at h
    simp only [Bool.and_eq_true] at h
    exact h.1
  have hbs : w b = .solid := isSolid_iff.1 hb
  unfold strongPowered at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true, beq_iff_eq] at h
  obtain ⟨-, (⟨ht, hl⟩ | ⟨d, -, hr, hl⟩) | ⟨a, -, hs, hl⟩⟩ := h
  · obtain ⟨a, ha⟩ := isTorch_iff.1 ht
    refine ⟨b.step .down, ?_, ?_, Or.inl ⟨a, ha, rfl⟩⟩
    · rw [cls_testBit hk, onSt_torch ha]; exact hl
    · intro j hj hx
      rw [cls_testBit hj, onSt_torch ha] at hx
      rw [smask_testBit hj]
      unfold strongPowered
      simp [hbs, Block.isSolid, ha, Block.isTorch, hx]
  · refine ⟨b.step4 d, ?_, ?_, Or.inr (Or.inl ⟨d, hr, (step4_back rfl)⟩)⟩
    · rw [cls_testBit hk, onSt_repeater hr]; exact hl
    · intro j hj hx
      rw [cls_testBit hj, onSt_repeater hr] at hx
      rw [smask_testBit hj]
      unfold strongPowered
      simp only [hbs, Block.isSolid, Bool.true_and, Bool.or_eq_true, List.any_eq_true,
        Bool.and_eq_true, beq_iff_eq]
      exact Or.inl (Or.inr ⟨d, by cases d <;> simp [Dir4.all], hr, hx⟩)
  · refine ⟨b.step a.dir.opposite, ?_, ?_, Or.inr (Or.inr ⟨a, hs, (step_dir_opposite b a.dir).symm⟩)⟩
    · rw [cls_testBit hk, onSt_switch hs]; exact hl
    · intro j hj hx
      rw [cls_testBit hj, onSt_switch hs] at hx
      rw [smask_testBit hj]
      unfold strongPowered
      simp only [hbs, Block.isSolid, Bool.true_and, Bool.or_eq_true, List.any_eq_true,
        Bool.and_eq_true, beq_iff_eq]
      refine Or.inr ⟨a, ?_, hs, hx⟩
      cases a with
      | floor => simp [Attach.all]
      | wall e => cases e <;> simp [Attach.all, Dir4.all]

/--
**What a repeater reads.** A live repeater's back cell is not air, a repeater there points
the same way, and the back cell has the repeater's class.
-/
theorem rep_back {enc : Nat → Pos → Bool} (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    {r : Pos} {d : Dir4} (hr : w r = .repeater d) (h0 : cls w sel N r ≠ 0) :
    w (r.step4 d) ≠ .air ∧ (∀ e, w (r.step4 d) = .repeater e → e = d) ∧
      cls w sel N (r.step4 d) = cls w sel N r := by
  have hin : ∀ k, k < N → onSt w (sel k) r = repeaterInput w (sel k) r d := by
    intro k hk
    have h := hsel k hk r
    simp only [cellSettled, hr, beq_iff_eq] at h
    rw [onSt_repeater hr, h]
  have hzero : (∀ k, k < N → repeaterInput w (sel k) r d = false) → False := by
    intro hf
    obtain ⟨k, hk, hon⟩ := exists_on_of_cls_ne h0
    rw [hin k hk, hf k hk] at hon
    cases hon
  have hna : w (r.step4 d) ≠ .air := by
    intro ha
    exact hzero fun k _ => by simp [repeaterInput, ha]
  have hrep : ∀ e, w (r.step4 d) = .repeater e → e = d := by
    intro e he
    refine Classical.byContradiction fun hne => hzero fun k _ => ?_
    simp [repeaterInput, he, hne]
  refine ⟨hna, hrep, ?_⟩
  apply cls_eq_of
  intro k hk
  rw [hin k hk]
  cases hn : w (r.step4 d) with
  | air => exact absurd hn hna
  | solid => simp [repeaterInput, hn, onSt]
  | dust => simp [repeaterInput, hn, onSt]
  | torch a => simp [repeaterInput, hn, onSt]
  | switch a => simp [repeaterInput, hn, onSt]
  | repeater e =>
    have := hrep e hn
    subst this
    simp [repeaterInput, hn, onSt]

end Local

/-! ## The XOR2 survivors -/

/-- The nodes of the four XOR2 survivors of G2 (their union). Classes are case masks with
`a = 0xa`, `b = 0xc`. -/
def xorNodes : List Node :=
  [.S 6 6, .S 10 10, .S 11 11, .S 12 12, .S 13 13, .T 2, .T 3, .T 4, .T 5,
    .R 10, .R 12, .R 2, .R 4, .R 6, .D 6]

/-- Mask inclusion on the four XOR2 cases, as a Boolean. -/
def subB (x y : Nat) : Bool := (List.range 4).all fun j => !x.testBit j || y.testBit j

theorem subB_of_Sub {x y : Nat} (h : Sub 4 x y) : subB x y = true := by
  unfold subB
  rw [List.all_eq_true]
  intro j hj
  rw [List.mem_range] at hj
  cases hx : x.testBit j
  · simp
  · simp [h j hj hx]

theorem ne_zero_of_bit {x k : Nat} (h : x.testBit k = true) : x ≠ 0 := by
  intro h0
  rw [h0] at h
  simp at h

/-- A tight layout whose nodes are the survivors' nodes (hypotheses of `xor_tight_false`). -/
structure XorTight (w : World) (sel : Nat → State) (enc : Nat → Pos → Bool) (la lb : Pos) :
    Prop where
  supp : Support w
  settled : ∀ k, k < 4 → Settled w (sel k) (enc k)
  la_sw : ∃ a, w la = .switch a
  lb_sw : ∃ a, w lb = .switch a
  levers : ∀ p a, w p = .switch a → p = la ∨ p = lb
  cla : cls w sel 4 la = 10
  clb : cls w sel 4 lb = 12
  nodes : ∀ c x, nodeOf w sel 4 c = some x → x ∈ xorNodes
  uniq : ∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c'
  sd : ∃ c, nodeOf w sel 4 c = some (.S 13 13)
  sb : ∃ c, nodeOf w sel 4 c = some (.S 11 11)

namespace XorTight

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}

theorem torch_cls (X : XorTight w sel enc la lb) {c : Pos} {a : Attach} (hc : w c = .torch a)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 2 ∨ cls w sel 4 c = 3 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_torch hc h0)
  simp [xorNodes] at this
  omega

theorem rep_cls (X : XorTight w sel enc la lb) {c : Pos} {d : Dir4} (hc : w c = .repeater d)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 10 ∨ cls w sel 4 c = 12 ∨ cls w sel 4 c = 2 ∨ cls w sel 4 c = 4 ∨
      cls w sel 4 c = 6 := by
  have := X.nodes c _ (nodeOf_repeater hc h0)
  simp [xorNodes] at this
  omega

theorem dust_cls (X : XorTight w sel enc la lb) {c : Pos} (hc : w c = .dust)
    (h0 : cls w sel 4 c ≠ 0) : cls w sel 4 c = 6 := by
  have := X.nodes c _ (nodeOf_dust hc h0)
  simp [xorNodes] at this
  omega

theorem solid_cls (X : XorTight w sel enc la lb) {c : Pos} (hc : w c = .solid) :
    (cls w sel 4 c = 6 ∧ smask w sel 4 c = 6) ∨ (cls w sel 4 c = 10 ∧ smask w sel 4 c = 10) ∨
      (cls w sel 4 c = 11 ∧ smask w sel 4 c = 11) ∨
      (cls w sel 4 c = 12 ∧ smask w sel 4 c = 12) ∨
      (cls w sel 4 c = 13 ∧ smask w sel 4 c = 13) := by
  have := X.nodes c _ (nodeOf_solid hc)
  simp [xorNodes] at this
  omega

/-- The strong sources of a block in one case, classified by the survivors' classes. -/
theorem case_src (X : XorTight w sel enc la lb) {b : Pos} {k m : Nat} (hk : k < 4)
    (hm : smask w sel 4 b = m) (hb : m.testBit k = true) :
    ∃ q c, cls w sel 4 q = c ∧ c.testBit k = true ∧ subB c m = true ∧
      ((∃ a, w q = .torch a ∧ q = b.step .down ∧ (c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5)) ∨
        (∃ d, w q = .repeater d ∧ b = q.step4 d.opposite ∧
          (c = 10 ∨ c = 12 ∨ c = 2 ∨ c = 4 ∨ c = 6)) ∨
        (∃ a, w q = .switch a ∧ b = q.step a.dir ∧ ((q = la ∧ c = 10) ∨ (q = lb ∧ c = 12)))) := by
  have hs : strongPowered w (sel k) b = true := by
    rw [← smask_testBit (N := 4) hk, hm]; exact hb
  obtain ⟨q, hbit, hsub, hq⟩ := strong_src X.settled hk hs
  refine ⟨q, _, rfl, hbit, by rw [← hm]; exact subB_of_Sub hsub, ?_⟩
  rcases hq with ⟨a, ha, hqb⟩ | ⟨d, hd, hqb⟩ | ⟨a, ha, hqb⟩
  · exact Or.inl ⟨a, ha, hqb, X.torch_cls ha (ne_zero_of_bit hbit)⟩
  · exact Or.inr (Or.inl ⟨d, hd, hqb, X.rep_cls hd (ne_zero_of_bit hbit)⟩)
  · refine Or.inr (Or.inr ⟨a, ha, hqb, ?_⟩)
    rcases X.levers q a ha with h | h
    · exact Or.inl ⟨h, by rw [h, X.cla]⟩
    · exact Or.inr ⟨h, by rw [h, X.clb]⟩

/-- The torch under a block of strong mask `13` (or `11`) in case 0 has class `5` (or `3`). -/
theorem torch_under (X : XorTight w sel enc la lb) {b : Pos} {m t : Nat}
    (hm : smask w sel 4 b = m) (hmt : (m = 13 ∧ t = 5) ∨ (m = 11 ∧ t = 3)) :
    ∃ a, w (b.step .down) = .torch a ∧ cls w sel 4 (b.step .down) = t := by
  have hb : m.testBit 0 = true := by rcases hmt with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  obtain ⟨q, c, hqc, hbit, hsub, H⟩ := X.case_src (k := 0) (by decide) hm hb
  rcases H with ⟨a, ha, rfl, hc⟩ | ⟨d, hd, -, hc⟩ | ⟨a, ha, -, ⟨-, hc⟩ | ⟨-, hc⟩⟩
  · refine ⟨a, ha, ?_⟩
    rw [hqc]
    rcases hmt with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      rcases hc with rfl | rfl | rfl | rfl <;>
      first | rfl | exact absurd hbit (by decide) | exact absurd hsub (by decide)
  · exfalso
    rcases hc with rfl | rfl | rfl | rfl | rfl <;> exact absurd hbit (by decide)
  · exfalso; subst hc; exact absurd hbit (by decide)
  · exfalso; subst hc; exact absurd hbit (by decide)

/-- The block a torch of class `t` hangs on has the complement class. -/
theorem torch_support (X : XorTight w sel enc la lb) {q : Pos} {a : Attach}
    (hq : w q = .torch a) :
    w (q.step a.dir) = .solid ∧ ∀ k, k < 4 →
      (cls w sel 4 (q.step a.dir)).testBit k = !(cls w sel 4 q).testBit k := by
  have hs : w (q.step a.dir) = .solid := isSolid_iff.1 (X.supp.torch q a hq)
  refine ⟨hs, fun k hk => ?_⟩
  rw [cls_testBit hk, cls_testBit hk, torch_on (X.settled k hk) hq hs, Bool.not_not]

/-- A block whose class is the complement of `5` (or `3`) is `S(10,10)` (or `S(12,12)`). -/
theorem compl_block (X : XorTight w sel enc la lb) {p : Pos} {t s : Nat} (hp : w p = .solid)
    (hts : (t = 5 ∧ s = 10) ∨ (t = 3 ∧ s = 12))
    (hc : ∀ k, k < 4 → (cls w sel 4 p).testBit k = !t.testBit k) :
    nodeOf w sel 4 p = some (.S s s) := by
  rw [nodeOf_solid hp]
  rcases X.solid_cls hp with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
    rw [h1, h2] <;> rw [h1] at hc <;>
    rcases hts with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    first | rfl | exact absurd hc (by decide)

/--
The class-`c` sources (lever `l` or a repeater of class `c`) in case 3 of a block whose
strong mask is `m`: for `m ∈ {10, 11}` they are lever `a` and `R(10)`, for `m ∈ {12, 13}`
lever `b` and `R(12)`.
-/
theorem src3 (X : XorTight w sel enc la lb) {b : Pos} {m c : Nat} {l : Pos}
    (hm : smask w sel 4 b = m)
    (hml : ((m = 10 ∨ m = 11) ∧ c = 10 ∧ l = la) ∨ ((m = 12 ∨ m = 13) ∧ c = 12 ∧ l = lb)) :
    (∃ q d, w q = .repeater d ∧ b = q.step4 d.opposite ∧ cls w sel 4 q = c) ∨
      (∃ a, w l = .switch a ∧ b = l.step a.dir) := by
  have hb : m.testBit 3 = true := by
    rcases hml with ⟨rfl | rfl, -⟩ | ⟨rfl | rfl, -⟩ <;> decide
  obtain ⟨q, c', hqc, hbit, hsub, H⟩ := X.case_src (k := 3) (by decide) hm hb
  rcases H with ⟨a, ha, -, hc⟩ | ⟨d, hd, hqb, hc⟩ | ⟨a, ha, hqb, ⟨hql, hc⟩ | ⟨hql, hc⟩⟩
  · exfalso
    rcases hc with rfl | rfl | rfl | rfl <;> exact absurd hbit (by decide)
  · rcases hml with ⟨hm' | hm', rfl, rfl⟩ | ⟨hm' | hm', rfl, rfl⟩ <;> subst hm' <;>
      rcases hc with rfl | rfl | rfl | rfl | rfl <;>
      first
      | exact absurd hbit (by decide)
      | exact absurd hsub (by decide)
      | exact Or.inl ⟨q, d, hd, hqb, hqc⟩
  · rcases hml with ⟨hm' | hm', rfl, rfl⟩ | ⟨hm' | hm', rfl, rfl⟩ <;> subst hm' <;> subst hc <;>
      first
      | exact absurd hsub (by decide)
      | (subst hql; exact Or.inr ⟨a, ha, hqb⟩)
  · rcases hml with ⟨hm' | hm', rfl, rfl⟩ | ⟨hm' | hm', rfl, rfl⟩ <;> subst hm' <;> subst hc <;>
      first
      | exact absurd hsub (by decide)
      | (subst hql; exact Or.inr ⟨a, ha, hqb⟩)

/--
**One lever, one repeater.** Two different blocks that both need a class-`c` source in case 3
get lever `l` on one and the (single) repeater of class `c` facing the other.
-/
theorem pair (X : XorTight w sel enc la lb) {s1 s2 l : Pos} {c : Nat} (hc0 : c ≠ 0)
    (hne : s1 ≠ s2)
    (h1 : (∃ q d, w q = .repeater d ∧ s1 = q.step4 d.opposite ∧ cls w sel 4 q = c) ∨
      (∃ a, w l = .switch a ∧ s1 = l.step a.dir))
    (h2 : (∃ q d, w q = .repeater d ∧ s2 = q.step4 d.opposite ∧ cls w sel 4 q = c) ∨
      (∃ a, w l = .switch a ∧ s2 = l.step a.dir)) :
    ∃ r d a, w r = .repeater d ∧ cls w sel 4 r = c ∧ w l = .switch a ∧
      ((s1 = l.step a.dir ∧ s2 = r.step4 d.opposite) ∨
        (s2 = l.step a.dir ∧ s1 = r.step4 d.opposite)) := by
  rcases h1 with ⟨q1, d1, hq1, hs1, hc1⟩ | ⟨a1, ha1, hs1⟩ <;>
    rcases h2 with ⟨q2, d2, hq2, hs2, hc2⟩ | ⟨a2, ha2, hs2⟩
  · exfalso
    have hn1 := nodeOf_repeater (sel := sel) (N := 4) hq1 (by rw [hc1]; exact hc0)
    have hn2 := nodeOf_repeater (sel := sel) (N := 4) hq2 (by rw [hc2]; exact hc0)
    rw [hc1] at hn1
    rw [hc2] at hn2
    have hq := X.uniq _ _ _ hn1 hn2
    subst hq
    rw [hq1] at hq2
    cases hq2
    exact hne (hs1.trans hs2.symm)
  · exact ⟨q1, d1, a2, hq1, hc1, ha2, Or.inr ⟨hs2, hs1⟩⟩
  · exact ⟨q2, d2, a1, hq2, hc2, ha1, Or.inl ⟨hs1, hs2⟩⟩
  · exfalso
    rw [ha1] at ha2
    cases ha2
    exact hne (hs1.trans hs2.symm)

/--
**The repeater reads its lever or its lever's block.** The back cell of a class-`c`
repeater is lever `l` or the block `s` (the only cells of class `c` that can drive it).
-/
theorem back (X : XorTight w sel enc la lb) {r : Pos} {d : Dir4} {c : Nat} {l s : Pos}
    (hr : w r = .repeater d) (hrc : cls w sel 4 r = c)
    (hcl : (c = 10 ∧ l = la) ∨ (c = 12 ∧ l = lb)) (hs : nodeOf w sel 4 s = some (.S c c)) :
    r.step4 d = l ∨ r.step4 d = s := by
  have hc0 : c ≠ 0 := by rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  obtain ⟨hna, hrep, hcls⟩ := rep_back X.settled hr (by rw [hrc]; exact hc0)
  rw [hrc] at hcls
  cases hn : w (r.step4 d) with
  | air => exact absurd hn hna
  | solid =>
    right
    apply X.uniq _ _ (.S c c) _ hs
    rw [nodeOf_solid hn, hcls]
    rcases X.solid_cls hn with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
      rw [h2] <;> rw [hcls] at h1 <;> subst h1 <;>
      rcases hcl with ⟨h, -⟩ | ⟨h, -⟩ <;> first | rfl | exact absurd h (by decide)
  | dust =>
    exfalso
    have := X.dust_cls hn (by rw [hcls]; exact hc0)
    rw [hcls] at this
    rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> exact absurd this (by decide)
  | torch a =>
    exfalso
    have := X.torch_cls hn (by rw [hcls]; exact hc0)
    rw [hcls] at this
    rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> omega
  | repeater e =>
    exfalso
    have he := hrep e hn
    subst he
    have hn1 := nodeOf_repeater (sel := sel) (N := 4) hn (by rw [hcls]; exact hc0)
    have hn2 := nodeOf_repeater (sel := sel) (N := 4) hr (by rw [hrc]; exact hc0)
    rw [hcls] at hn1
    rw [hrc] at hn2
    exact step4_ne r e (X.uniq _ _ _ hn1 hn2)
  | switch a =>
    left
    rcases X.levers _ a hn with h | h
    · rcases hcl with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact h
      · exfalso; rw [h, X.cla] at hcls; exact absurd hcls (by decide)
    · rcases hcl with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exfalso; rw [h, X.clb] at hcls; exact absurd hcls (by decide)
      · exact h

/-- Every block is one of the four named blocks or the `S(6,6)` block. -/
theorem solid_is (X : XorTight w sel enc la lb) {p sa sb sc sd : Pos} (hp : w p = .solid)
    (ha : nodeOf w sel 4 sa = some (.S 10 10)) (hb : nodeOf w sel 4 sb = some (.S 11 11))
    (hc : nodeOf w sel 4 sc = some (.S 12 12)) (hd : nodeOf w sel 4 sd = some (.S 13 13)) :
    p = sa ∨ p = sb ∨ p = sc ∨ p = sd ∨ nodeOf w sel 4 p = some (.S 6 6) := by
  have hn := nodeOf_solid (sel := sel) (N := 4) hp
  rcases X.solid_cls hp with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
    rw [h1, h2] at hn
  · exact Or.inr (Or.inr (Or.inr (Or.inr hn)))
  · exact Or.inl (X.uniq _ _ _ hn ha)
  · exact Or.inr (Or.inl (X.uniq _ _ _ hn hb))
  · exact Or.inr (Or.inr (Or.inl (X.uniq _ _ _ hn hc)))
  · exact Or.inr (Or.inr (Or.inr (Or.inl (X.uniq _ _ _ hn hd))))

end XorTight

/--
**No tight XOR2 survivor.** A layout with levers `a` (class `0xa`) and `b` (class `0xc`)
whose nodes are among the survivors' nodes, include `S(13,13)` and `S(11,11)`, and have
one cell each, does not exist.
-/
theorem xor_tight_false {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}
    (X : XorTight w sel enc la lb) : False := by
  -- The torches under `S(13,13)` and `S(11,11)` and the blocks they hang on.
  obtain ⟨sd, hsd⟩ := X.sd
  obtain ⟨sb, hsb⟩ := X.sb
  obtain ⟨-, -, hsdm⟩ := nodeOf_eq_S hsd
  obtain ⟨-, -, hsbm⟩ := nodeOf_eq_S hsb
  obtain ⟨a5, ht5, hc5⟩ := X.torch_under hsdm.symm (Or.inl ⟨rfl, rfl⟩)
  obtain ⟨a3, ht3, hc3⟩ := X.torch_under hsbm.symm (Or.inr ⟨rfl, rfl⟩)
  obtain ⟨hsaw, hsac⟩ := X.torch_support ht5
  obtain ⟨hscw, hscc⟩ := X.torch_support ht3
  rw [hc5] at hsac
  rw [hc3] at hscc
  have hsa := X.compl_block hsaw (Or.inl ⟨rfl, rfl⟩) hsac
  have hsc := X.compl_block hscw (Or.inr ⟨rfl, rfl⟩) hscc
  have hg1 : Above (sd.step .down) sd := above_down sd
  have hg2 : Hang (sd.step .down) ((sd.step .down).step a5.dir) := hang_attach _ a5
  have hg3 : Above (sb.step .down) sb := above_down sb
  have hg4 : Hang (sb.step .down) ((sb.step .down).step a3.dir) := hang_attach _ a3
  generalize sd.step .down = t5 at hg1 hg2 hsa
  generalize sb.step .down = t3 at hg3 hg4 hsc
  generalize t5.step a5.dir = sa at hg2 hsa
  generalize t3.step a3.dir = sc at hg4 hsc
  have hsam : smask w sel 4 sa = 10 := (nodeOf_eq_S hsa).2.2.symm
  have hscm : smask w sel 4 sc = 12 := (nodeOf_eq_S hsc).2.2.symm
  -- Each lever and the repeater of its class power the two blocks of its strong class.
  have Hsa := X.src3 hsam (Or.inl ⟨Or.inl rfl, rfl, rfl⟩)
  have Hsb := X.src3 hsbm.symm (Or.inl ⟨Or.inr rfl, rfl, rfl⟩)
  have Hsc := X.src3 hscm (Or.inr ⟨Or.inl rfl, rfl, rfl⟩)
  have Hsd := X.src3 hsdm.symm (Or.inr ⟨Or.inr rfl, rfl, rfl⟩)
  have hab : sa ≠ sb := fun h => by rw [h, hsb] at hsa; cases hsa
  have hcd : sc ≠ sd := fun h => by rw [h, hsd] at hsc; cases hsc
  obtain ⟨ra, d, a, hra, hrac, hla, H5⟩ := X.pair (by decide) hab Hsa Hsb
  obtain ⟨rc, d', a', hrc, hrcc, hlb, H6⟩ := X.pair (by decide) hcd Hsc Hsd
  -- What the repeaters read and stand on.
  have B5 := X.back hra hrac (Or.inl ⟨rfl, rfl⟩) hsa
  have B6 := X.back hrc hrcc (Or.inr ⟨rfl, rfl⟩) hsc
  have hpa : w (ra.step .down) = .solid := isSolid_iff.1 (X.supp.repeater ra d hra)
  have hpc : w (rc.step .down) = .solid := isSolid_iff.1 (X.supp.repeater rc d' hrc)
  have P5 := X.solid_is hpa hsa hsb hsc hsd
  have P6 := X.solid_is hpc hsa hsb hsc hsd
  -- The geometry.
  have h5 : (Hang la sa ∧ Rep ra (ra.step4 d) sb) ∨ (Hang la sb ∧ Rep ra (ra.step4 d) sa) := by
    rcases H5 with ⟨e1, e2⟩ | ⟨e1, e2⟩
    · left; rw [e1, e2]; exact ⟨hang_attach la a, rep_geom ra d⟩
    · right; rw [e1, e2]; exact ⟨hang_attach la a, rep_geom ra d⟩
  have h6 : (Hang lb sc ∧ Rep rc (rc.step4 d') sd) ∨ (Hang lb sd ∧ Rep rc (rc.step4 d') sc) := by
    rcases H6 with ⟨e1, e2⟩ | ⟨e1, e2⟩
    · left; rw [e1, e2]; exact ⟨hang_attach lb a', rep_geom rc d'⟩
    · right; rw [e1, e2]; exact ⟨hang_attach lb a', rep_geom rc d'⟩
  have h7 : Same (ra.step4 d) la ∨ Same (ra.step4 d) sa :=
    B5.elim (fun h => Or.inl (same_of_eq h)) (fun h => Or.inr (same_of_eq h))
  have h8 : Same (rc.step4 d') lb ∨ Same (rc.step4 d') sc :=
    B6.elim (fun h => Or.inl (same_of_eq h)) (fun h => Or.inr (same_of_eq h))
  obtain ⟨f1, f2, f3, f4, f5, f6, f7, f8⟩ := xor_forced hg1 hg2 hg3 hg4 h5 h6 h7 h8
  have h11 : Same (ra.step .down) sa ∨ Same (ra.step .down) sb ∨ Same (ra.step .down) sc ∨
      Same (ra.step .down) sd ∨ Same (rc.step .down) sa ∨ Same (rc.step .down) sb ∨
      Same (rc.step .down) sc ∨ Same (rc.step .down) sd ∨
      Same (ra.step .down) (rc.step .down) := by
    rcases P5 with e | e | e | e | e
    · exact Or.inl (same_of_eq e)
    · exact Or.inr (Or.inl (same_of_eq e))
    · exact Or.inr (Or.inr (Or.inl (same_of_eq e)))
    · exact Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq e))))
    · rcases P6 with e' | e' | e' | e' | e'
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq e')))))
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq e'))))))
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq e')))))))
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
          (same_of_eq e'))))))))
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
          (same_of_eq (X.uniq _ _ _ e e')))))))))
  have h12 : Diff rc la := diff_of_ne fun h => by
    obtain ⟨b, hb⟩ := X.la_sw
    rw [h, hb] at hrc
    cases hrc
  have h13 : Diff ra lb := diff_of_ne fun h => by
    obtain ⟨b, hb⟩ := X.lb_sw
    rw [h, hb] at hra
    cases hra
  exact xor_final hg1 hg3 f1 f2 f3 f4 f5 f6 f7 f8 (above_down ra) (above_down rc) h11 h12 h13

/-! ## The bound -/

/--
**The XOR2 survivors need one more block.** A layout with two levers of classes `0xa` and
`0xc` whose projected nodes are among the survivors' nodes and include `S(13,13)` and
`S(11,11)` has at least `levers + nodes + 1` non-air cells. For the four 13-node survivors
of G2 this is 16.
-/
theorem xor2_survivor_bound {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
    {cells : List Pos} {la lb : Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ x ∈ nodesOf w sel 4 cells, x ∈ xorNodes)
    (hsd : Node.S 13 13 ∈ nodesOf w sel 4 cells) (hsb : Node.S 11 11 ∈ nodesOf w sel 4 cells) :
    [la, lb].length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells := by
  rcases Nat.lt_or_ge ([la, lb].length + (nodesOf w sel 4 cells).length) (blocks w cells)
    with h | h
  · omega
  · exfalso
    obtain ⟨huniq, -⟩ := tight_unique (sel := sel) (N := 4) hfin hll hln h
    exact xor_tight_false (enc := enc) (la := la) (lb := lb) {
      supp := hS
      settled := hsel
      la_sw := hll.switch la (by simp)
      lb_sw := hll.switch lb (by simp)
      levers := fun p a hp => by simpa using hll.all p a hp
      cla := hcla
      clb := hclb
      nodes := fun c x hc => hnodes x (node_mem hfin hc)
      uniq := huniq
      sd := (mem_nodesOf hfin).1 hsd
      sb := (mem_nodesOf hfin).1 hsb }

section Phi

open RedstoneFormal RedstoneFormal.Domain.PhiNet

/-- **Default-mode Φ version** of `xor2_survivor_bound` (no Φ hypothesis beyond G2's). -/
theorem phi_xor2_survivor_bound {w : World} {pw : Nat → Pos → Bool} {cells : List Pos}
    {cfg : OrderConfig} {J : Justification Pos} {la lb : Pos}
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hnodes : ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ xorNodes)
    (hsd : Node.S 13 13 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hsb : Node.S 11 11 ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xor2_survivor_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hnodes hsd hsb

end Phi

end RedstoneFormal.Domain.Tight
