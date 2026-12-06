import RedstoneFormal.Domain.GeoTight4
import RedstoneFormal.Domain.GeoTight5R

/-!
# Track G5b: one spare cell (`docs/geometric_network_bound.md` 13절)

At the default-Φ budget 16, G4 leaves XOR2 node sets whose value is `levers + nodes + 1 = 16`
with 13 nodes: group A (the four G3 survivors, `xorA`) and group B (lever `a`'s block
`S(10,0)` powered by `D(10)` on top, `xorB`, and their input mirrors). Raising them to 17
means: no layout whose projected nodes *contain* the set has 16 blocks. Such a layout has
exactly one cell `e` beyond the levers and one cell per required node (`slack_cell`): a dead
cell, a second cell of a node, or the cell of one arbitrary extra node.

* `slack_cell`: counting. The structure `Slack` records the result (non-`e` cells carry
  nodes of the set, at most one cell each; every node of the set has a non-`e` cell).
* Group B (`xorB_slack_false`): every role of `e` dies on S0 alone. The decisive facts: the
  torch `~a` under `S(13,13)` hangs on a class-`10` block; if that block also carries `D(10)`
  the dust is lit in case 0 (G4); otherwise `D(10)` lies beside it, only lever `a` can drive
  it in case 3, and heights put the torch `~b` next to the dust.
* Group A (`xorA_slack_false`): the G3 argument with `e` in every role. A torch `T(9)` under
  `S(13,13)` or `S(11,11)` hanging on `S(6,6)` (the measured G4 obstacle) dies by heights:
  `S(6,6)`'s two strong cases need the torches `~a&b`, `a&~b` that hang on `S(11,11)` and
  `S(13,13)` at most one level above it. A second `R(a)`/`R(c)` dies by heights or a chain
  geometry, class-`a`/`c` dust by the G4 window, an extra block by the support cells. The
  torch repeaters `R(3)`/`R(5)` (G5a's sets) enter as a hypothesis `TightFreeC`, discharged
  by G5a's `xorC5_tight_false`/`xorC3_tight_false` (`tightFree_R5`, `tightFree_R3`,
  unconditional `xorA_set_bound'`, `phi_xorA_set_bound'`).
-/

namespace RedstoneFormal.Domain.Tight5

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Tight RedstoneFormal.Domain.Tight4 Classical

/-! ## Geometry -/

/-- Six-neighbours. -/
def Adj (p q : Pos) : Prop :=
  (q.x = p.x ∧ q.y = p.y ∧ (q.z = p.z + 1 ∨ q.z + 1 = p.z)) ∨ Beside p q

theorem adj_step (p : Pos) (e : Dir6) : Adj p (p.step e) := by
  obtain ⟨x, y, z⟩ := p
  cases e <;> simp [Adj, Beside, HU, Pos.step] <;> omega

/-- The torch and right-half facts put lever `a`'s block below `S(11,11)`. -/
theorem g_heights {sa sb sc sd t5 t3 lb rc bc : Pos}
    (h1 : Above t5 sd) (h2 : Hang t5 sa) (h3 : Above t3 sb) (h4 : Hang t3 sc)
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h8 : Same bc lb ∨ Same bc sc) : sa.z + 1 ≤ sb.z := by
  have z1 := h1.2.2
  have z3 := h3.2.2
  have z2 := h2.z
  have z4 := h4.z
  rcases h6 with ⟨h6a, h6b⟩ | ⟨h6a, h6b⟩ <;> have z6 := h6a.z <;> have r6 := h6b.z
  · rcases h8 with h | h <;> have := h.z <;> omega
  · rcases h8 with h | h
    · have := h.z; omega
    · exact absurd h6b.diff (fun hd => same_diff h hd)

/-- When `sb` is exactly one level above `sa`, the right half and both torches are rigid. -/
theorem g_right_rigid {sa sb sc sd t5 t3 lb rc bc : Pos}
    (h1 : Above t5 sd) (h2 : Hang t5 sa) (h3 : Above t3 sb) (h4 : Hang t3 sc)
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h8 : Same bc lb ∨ Same bc sc) (hz : sb.z = sa.z + 1) :
    Beside t5 sa ∧ Beside t3 sc ∧ Above sc lb ∧ Same bc lb ∧ Rep rc bc sd := by
  have z1 := h1.2.2
  have z3 := h3.2.2
  have z2 := h2.z
  have z4 := h4.z
  rcases h6 with ⟨h6a, h6b⟩ | ⟨h6a, h6b⟩ <;> have z6 := h6a.z <;> have r6 := h6b.z
  · have e8 : Same bc lb := by
      rcases h8 with h | h
      · exact h
      · exfalso; have := h.z; omega
    have := e8.z
    refine ⟨?_, ?_, ?_, e8, h6b⟩
    · rcases h2 with h | h
      · exfalso; have := h.2.2; omega
      · exact h
    · rcases h4 with h | h
      · exfalso; have := h.2.2; omega
      · exact h
    · rcases h6a with h | h
      · exact h
      · exfalso; have := h.1; omega
  · exfalso
    rcases h8 with h | h
    · have := h.z; omega
    · exact same_diff h h6b.diff

/-- **The chain.** Lever `a` on top of `sa`, two repeaters in a row from the lever into `sb`:
no room with the torches and the right half. -/
theorem g_chain {sa sb sc sd t5 t3 la lb r1 r2 rc bc : Pos}
    (h0 : Above sa la) (hr1 : Rep r1 la r2) (hr2 : Rep r2 r1 sb)
    (h1 : Above t5 sd) (h2 : Hang t5 sa) (h3 : Above t3 sb) (h4 : Hang t3 sc)
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h8 : Same bc lb ∨ Same bc sc) : False := by
  have hz : sb.z = sa.z + 1 := by
    have := h0.2.2; have := hr1.z; have := hr2.z; omega
  obtain ⟨f1, f2, f3, f4, f5⟩ := g_right_rigid h1 h2 h3 h4 h6 h8 hz
  obtain ⟨⟨_, u1⟩, _, x1, y1⟩ := hr1
  obtain ⟨_, _, x2, y2⟩ := hr2
  obtain ⟨⟨_, u6⟩, _, x5, y5⟩ := f5
  obtain ⟨_, ut5⟩ := f1
  obtain ⟨_, ut3⟩ := f2
  obtain ⟨a1, a2, _⟩ := h0
  obtain ⟨b1, b2, _⟩ := h1
  obtain ⟨c1, c2, _⟩ := h3
  obtain ⟨d1, d2, _⟩ := f3
  obtain ⟨e1, e2, _⟩ := f4
  unfold HU at u1 u6 ut5 ut3
  omega

/--
**Group B geometry.** Dust `da` lies beside the block `y` the torch `t5` hangs on; `t5` stands
under `sd`; lever `la` is next to `da` and hangs on `sb`; the torch `t3` under `sb` hangs on
`sc`; the right half is as in G3. Then `t3` is next to `da`.
-/
theorem g_b6 {da y t5 sd la sb t3 sc lb rc bc : Pos}
    (hy : Beside da y) (h1 : Above t5 sd) (h2 : Hang t5 y) (h3 : Above t3 sb) (h4 : Hang t3 sc)
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h8 : Same bc lb ∨ Same bc sc) (hl : Adj da la) (hla : Hang la sb) : Adj da t3 := by
  have hz := g_heights h1 h2 h3 h4 h6 h8
  obtain ⟨hyz, -⟩ := hy
  obtain ⟨c1, c2, c3⟩ := h3
  unfold Adj Beside at *
  unfold Hang Above Beside at hla
  unfold HU at *
  omega

/-- **The support cells of the rigid G3 configuration** are horizontal neighbours one level
below `sd` (and `sb`). -/
theorem g_supports {sa sb sc sd t5 t3 la lb ra rc ba bc pa pc : Pos}
    (h1 : Above t5 sd) (h3 : Above t3 sb)
    (f1 : Above sa la) (f2 : Same ba la) (f3 : Rep ra ba sb) (f4 : Above sc lb)
    (f5 : Same bc lb) (f6 : Rep rc bc sd) (f7 : Beside t5 sa) (f8 : Beside t3 sc)
    (h9 : Above pa ra) (h10 : Above pc rc) :
    Beside pa pc ∧ sd.z = pa.z + 1 ∧ sd.z = pc.z + 1 ∧ sb.z = pa.z + 1 := by
  obtain ⟨⟨_, u1⟩, _, x1, y1⟩ := f3
  obtain ⟨⟨_, u2⟩, _, x2, y2⟩ := f6
  obtain ⟨_, u3⟩ := f7
  obtain ⟨_, u4⟩ := f8
  unfold Above Same at *
  unfold Beside
  unfold HU at *
  omega

/-- A repeater reading one of two horizontal neighbours cannot drive the other. -/
theorem g_rep_neighbours {r p q : Pos} (h : Beside p q) (hr : Rep r p q) : False := by
  obtain ⟨_, u⟩ := h
  obtain ⟨⟨_, u'⟩, _, x, y⟩ := hr
  unfold HU at *
  omega

/-! ## Counting: one spare cell -/

section Count

variable {w : World} {sel : Nat → State} {cells ls : List Pos}

/-- Levers, one cell `g x` per node of a list `L`, and further non-air cells `E` are distinct. -/
theorem count_extra (hfin : FiniteWorld w cells) (hll : LeverList w ls) (hln : ls.Nodup)
    {L : List Node} (hL : L.Nodup) (g : Node → Pos)
    (hg : ∀ x ∈ L, nodeOf w sel 4 (g x) = some x) {E : List Pos} (hE : E.Nodup)
    (he : ∀ c ∈ E, w c ≠ .air) (hel : ∀ c ∈ E, c ∉ ls) (heg : ∀ c ∈ E, ∀ x ∈ L, g x ≠ c) :
    ls.length + L.length + E.length ≤ blocks w cells := by
  have hG : (L.map g).Nodup := by
    apply nodup_map_on _ _ hL
    intro a ha b hb hab
    have h1 := hg a ha
    rw [hab, hg b hb] at h1
    exact (Option.some.inj h1).symm
  have hB : (ls ++ L.map g ++ E).Nodup := by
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
      · exact hel a hb ha
      · obtain ⟨x, hx, hxe⟩ := List.mem_map.1 ha
        exact heg a hb x hx hxe
  have hsub : ls ++ L.map g ++ E ⊆ cells.filter fun p => w p != .air := by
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
  have := ClassNetwork.length_le_of_nodup_subset _ _ hB hsub
  simp only [List.length_append, List.length_map] at this
  unfold blocks
  omega

/--
**One spare cell.** If a layout with levers `la`, `lb` contains every node of `L` and has at
most `2 + |L| + 1` non-air cells, there is a cell `e` such that every other cell with a node
carries a node of `L`, no node of `L` has two cells besides `e`, and every node of `L` has a
cell other than `e`.
-/
theorem slack_cell (hfin : FiniteWorld w cells) {la lb : Pos} (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) {L : List Node} (hL : L.Nodup)
    (hsub : ∀ x ∈ L, ∃ c, nodeOf w sel 4 c = some x)
    (hb : blocks w cells ≤ 2 + L.length + 1) :
    ∃ e, (∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ L) ∧
      (∀ c c' x, c ≠ e → c' ≠ e → nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x →
        c = c') ∧
      (∀ x ∈ L, ∃ c, c ≠ e ∧ nodeOf w sel 4 c = some x) := by
  let g : Node → Pos := cellOf w sel 4
  have hg : ∀ x ∈ L, nodeOf w sel 4 (g x) = some x := fun x hx => cellOf_spec (hsub x hx)
  have hlev : ∀ c, c ∈ [la, lb] → ∀ x, nodeOf w sel 4 c ≠ some x := by
    intro c hc x h
    obtain ⟨s, hs⟩ := hll.switch c hc
    rw [nodeOf_switch hs] at h
    cases h
  -- every non-air cell outside the base list is the same cell
  have hone : ∀ e c, w e ≠ .air → w c ≠ .air → e ∉ [la, lb] → c ∉ [la, lb] →
      (∀ x ∈ L, g x ≠ e) → (∀ x ∈ L, g x ≠ c) → e = c := by
    intro e c he hc hel hcl heg hcg
    refine Classical.byContradiction fun hne => ?_
    have := count_extra (sel := sel) hfin hll hln hL g hg (E := [e, c])
      (by simp [hne]) (by simp [he, hc])
      (by intro d hd; simp only [List.mem_cons, List.not_mem_nil, or_false] at hd
          rcases hd with rfl | rfl
          · exact hel
          · exact hcl)
      (by intro d hd x hx; simp only [List.mem_cons, List.not_mem_nil, or_false] at hd
          rcases hd with rfl | rfl
          · exact heg x hx
          · exact hcg x hx)
    simp at this
    omega
  by_cases hex : ∃ e, w e ≠ .air ∧ e ∉ [la, lb] ∧ ∀ x ∈ L, g x ≠ e
  · obtain ⟨e, he, hel, heg⟩ := hex
    have hin : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → ∃ y ∈ L, g y = c := by
      intro c x hce hc
      refine Classical.byContradiction fun hn => ?_
      have hcg : ∀ y ∈ L, g y ≠ c := fun y hy h => hn ⟨y, hy, h⟩
      exact hce (hone e c he (nodeOf_ne_air hc) hel (fun h => hlev c h x hc) heg hcg).symm
    refine ⟨e, ?_, ?_, ?_⟩
    · intro c x hce hc
      obtain ⟨y, hy, rfl⟩ := hin c x hce hc
      rw [hg y hy] at hc
      rw [← Option.some.inj hc]
      exact hy
    · intro c c' x hce hce' hc hc'
      obtain ⟨y, hy, rfl⟩ := hin c x hce hc
      obtain ⟨y', hy', rfl⟩ := hin c' x hce' hc'
      rw [hg y hy] at hc
      rw [hg y' hy'] at hc'
      rw [Option.some.inj hc, Option.some.inj hc']
    · intro x hx
      exact ⟨g x, fun h => heg x hx h, hg x hx⟩
  · have hin : ∀ c x, nodeOf w sel 4 c = some x → ∃ y ∈ L, g y = c := by
      intro c x hc
      refine Classical.byContradiction fun hn => ?_
      exact hex ⟨c, nodeOf_ne_air hc, fun h => hlev c h x hc, fun y hy h => hn ⟨y, hy, h⟩⟩
    refine ⟨la, ?_, ?_, ?_⟩
    · intro c x _ hc
      obtain ⟨y, hy, rfl⟩ := hin c x hc
      rw [hg y hy] at hc
      rw [← Option.some.inj hc]
      exact hy
    · intro c c' x _ _ hc hc'
      obtain ⟨y, hy, rfl⟩ := hin c x hc
      obtain ⟨y', hy', rfl⟩ := hin c' x hc'
      rw [hg y hy] at hc
      rw [hg y' hy'] at hc'
      rw [Option.some.inj hc, Option.some.inj hc']
    · intro x hx
      refine ⟨g x, fun h => hlev la (by simp) x (h ▸ hg x hx), hg x hx⟩

end Count

/-! ## The slack structure -/

/-- The nodes of groups A and B (lever `a`'s side; the mirrored B sets go through `sw`). -/
def xorAll : List Node :=
  [.S 6 6, .S 10 10, .S 10 0, .S 11 11, .S 12 12, .S 13 13, .T 2, .T 3, .T 4, .T 5,
    .R 10, .R 12, .R 2, .R 4, .R 6, .D 6, .D 10]

/-- A layout with levers `a` (`0xa`), `b` (`0xc`) and one spare cell `e`: the other cells
carry nodes of `L` (at most one cell each) and every node of `L` has such a cell. `L` has
at most one of the output nodes `D(6)`, `R(6)`. -/
structure Slack (L : List Node) (w : World) (sel : Nat → State) (enc : Nat → Pos → Bool)
    (la lb e : Pos) : Prop where
  supp : Support w
  settled : ∀ k, k < 4 → Settled w (sel k) (enc k)
  la_sw : ∃ a, w la = .switch a
  lb_sw : ∃ a, w lb = .switch a
  levers : ∀ p a, w p = .switch a → p = la ∨ p = lb
  cla : cls w sel 4 la = 10
  clb : cls w sel 4 lb = 12
  sub : ∀ x ∈ L, x ∈ xorAll
  out : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L)
  nodes : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ L
  uniq : ∀ c c' x, c ≠ e → c' ≠ e → nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x →
    c = c'
  has : ∀ x ∈ L, ∃ c, c ≠ e ∧ nodeOf w sel 4 c = some x

/-- Complementary 4-bit masks add up to 15. -/
theorem compl15 : ∀ a, a < 16 → ∀ b, b < 16 → (∀ k, k < 4 → a.testBit k = !b.testBit k) →
    a + b = 15 := by
  decide

theorem cls_lt16 {w : World} {sel : Nat → State} (c : Pos) : cls w sel 4 c < 16 :=
  toMask_lt _ 4

theorem smask_lt16 {w : World} {sel : Nat → State} (c : Pos) : smask w sel 4 c < 16 :=
  toMask_lt _ 4

namespace Slack

variable {L : List Node} {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
  {la lb e : Pos}

theorem all (X : Slack L w sel enc la lb e) {c : Pos} {x : Node} (hc : c ≠ e)
    (h : nodeOf w sel 4 c = some x) : x ∈ xorAll :=
  X.sub _ (X.nodes c x hc h)

theorem torch_cls (X : Slack L w sel enc la lb e) {c : Pos} {a : Attach} (hce : c ≠ e)
    (hc : w c = .torch a) (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 2 ∨ cls w sel 4 c = 3 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 5 := by
  have := X.all hce (nodeOf_torch hc h0)
  simp [xorAll] at this
  omega

theorem rep_cls (X : Slack L w sel enc la lb e) {c : Pos} {d : Dir4} (hce : c ≠ e)
    (hc : w c = .repeater d) (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 10 ∨ cls w sel 4 c = 12 ∨ cls w sel 4 c = 2 ∨ cls w sel 4 c = 4 ∨
      cls w sel 4 c = 6 := by
  have := X.all hce (nodeOf_repeater hc h0)
  simp [xorAll] at this
  omega

theorem dust_cls (X : Slack L w sel enc la lb e) {c : Pos} (hce : c ≠ e) (hc : w c = .dust)
    (h0 : cls w sel 4 c ≠ 0) : cls w sel 4 c = 6 ∨ cls w sel 4 c = 10 := by
  have := X.all hce (nodeOf_dust hc h0)
  simp [xorAll] at this
  omega

theorem solid_cls (X : Slack L w sel enc la lb e) {c : Pos} (hce : c ≠ e) (hc : w c = .solid) :
    (cls w sel 4 c = 6 ∧ smask w sel 4 c = 6) ∨ (cls w sel 4 c = 10 ∧ smask w sel 4 c = 10) ∨
      (cls w sel 4 c = 10 ∧ smask w sel 4 c = 0) ∨
      (cls w sel 4 c = 11 ∧ smask w sel 4 c = 11) ∨
      (cls w sel 4 c = 12 ∧ smask w sel 4 c = 12) ∨
      (cls w sel 4 c = 13 ∧ smask w sel 4 c = 13) := by
  have := X.all hce (nodeOf_solid hc)
  simp [xorAll] at this
  omega

theorem solid_cls' (X : Slack L w sel enc la lb e) {c : Pos} (hce : c ≠ e) (hc : w c = .solid) :
    cls w sel 4 c = 6 ∨ cls w sel 4 c = 10 ∨ cls w sel 4 c = 11 ∨ cls w sel 4 c = 12 ∨
      cls w sel 4 c = 13 := by
  rcases X.solid_cls hce hc with h | h | h | h | h | h <;> omega

/-- The cell of a node of `L` (other than `e`). -/
theorem get (X : Slack L w sel enc la lb e) {x : Node} (hx : x ∈ L) :
    ∃ c, c ≠ e ∧ nodeOf w sel 4 c = some x :=
  X.has x hx

/-- A torch and its support have complementary classes. -/
theorem torch_compl (X : Slack L w sel enc la lb e) {q : Pos} {a : Attach}
    (hq : w q = .torch a) :
    w (q.step a.dir) = .solid ∧ cls w sel 4 q + cls w sel 4 (q.step a.dir) = 15 := by
  have hs : w (q.step a.dir) = .solid := isSolid_iff.1 (X.supp.torch q a hq)
  refine ⟨hs, compl15 _ (cls_lt16 _) _ (cls_lt16 _) fun k hk => ?_⟩
  rw [cls_testBit hk, cls_testBit hk, torch_on (X.settled k hk) hq hs]

/-- Every lit torch has class `2`, `3`, `4`, `5` (a node of the list) or `9` (the spare cell,
hanging on `S(6,6)`); only `e` can have class `9`. -/
theorem torch_cls_any (X : Slack L w sel enc la lb e) {q : Pos} {a : Attach}
    (hq : w q = .torch a) (h0 : cls w sel 4 q ≠ 0) :
    (cls w sel 4 q = 2 ∨ cls w sel 4 q = 3 ∨ cls w sel 4 q = 4 ∨ cls w sel 4 q = 5) ∨
      (q = e ∧ cls w sel 4 q = 9) := by
  by_cases hqe : q = e
  · subst hqe
    obtain ⟨hs, hsum⟩ := X.torch_compl hq
    have hne : q.step a.dir ≠ q := step_ne_self q a.dir
    have : cls w sel 4 q = 9 ∨ cls w sel 4 q = 5 ∨ cls w sel 4 q = 4 ∨ cls w sel 4 q = 3 ∨
        cls w sel 4 q = 2 := by
      rcases X.solid_cls' hne hs with h | h | h | h | h <;> rw [h] at hsum <;> omega
    rcases this with h | h | h | h | h
    · exact Or.inr ⟨rfl, h⟩
    all_goals left; omega
  · exact Or.inl (X.torch_cls hqe hq h0)

/-- A live repeater's class is one of the classes some other cell carries. -/
theorem rep_cls_any (X : Slack L w sel enc la lb e) {q : Pos} {d : Dir4}
    (hq : w q = .repeater d) (h0 : cls w sel 4 q ≠ 0) :
    (cls w sel 4 q = 10 ∨ cls w sel 4 q = 12 ∨ cls w sel 4 q = 2 ∨ cls w sel 4 q = 4 ∨
      cls w sel 4 q = 6) ∨
      (q = e ∧ (cls w sel 4 q = 3 ∨ cls w sel 4 q = 5 ∨ cls w sel 4 q = 11 ∨
        cls w sel 4 q = 13)) := by
  by_cases hqe : q = e
  · subst hqe
    obtain ⟨hna, hrep, hcls⟩ := rep_back X.settled hq h0
    have hne : q.step4 d ≠ q := step4_ne q d
    suffices H : cls w sel 4 (q.step4 d) = 10 ∨ cls w sel 4 (q.step4 d) = 12 ∨
        cls w sel 4 (q.step4 d) = 2 ∨ cls w sel 4 (q.step4 d) = 4 ∨
        cls w sel 4 (q.step4 d) = 6 ∨ cls w sel 4 (q.step4 d) = 3 ∨
        cls w sel 4 (q.step4 d) = 5 ∨ cls w sel 4 (q.step4 d) = 11 ∨
        cls w sel 4 (q.step4 d) = 13 by
      rw [← hcls]
      rcases H with h | h | h | h | h | h | h | h | h
      all_goals first
        | (left; omega)
        | exact Or.inr ⟨rfl, by omega⟩
    cases hb : w (q.step4 d) with
    | air => exact absurd hb hna
    | solid => rcases X.solid_cls' hne hb with h | h | h | h | h <;> omega
    | dust =>
      have := X.dust_cls hne hb (by rw [hcls]; exact h0)
      omega
    | torch a =>
      have := X.torch_cls hne hb (by rw [hcls]; exact h0)
      omega
    | repeater e' =>
      have := X.rep_cls hne hb (by rw [hcls]; exact h0)
      omega
    | switch a =>
      rcases X.levers _ a hb with h | h
      · rw [h, X.cla]; omega
      · rw [h, X.clb]; omega
  · exact Or.inl (X.rep_cls hqe hq h0)

/-- The strong sources of a block in one case, classified. -/
theorem case_src (X : Slack L w sel enc la lb e) {b : Pos} {k m : Nat} (hk : k < 4)
    (hm : smask w sel 4 b = m) (hb : m.testBit k = true) :
    ∃ q, (cls w sel 4 q).testBit k = true ∧ subB (cls w sel 4 q) m = true ∧
      ((∃ a, w q = .torch a ∧ q = b.step .down ∧
          ((cls w sel 4 q = 2 ∨ cls w sel 4 q = 3 ∨ cls w sel 4 q = 4 ∨ cls w sel 4 q = 5) ∨
            (q = e ∧ cls w sel 4 q = 9))) ∨
        (∃ d, w q = .repeater d ∧ b = q.step4 d.opposite ∧
          ((cls w sel 4 q = 10 ∨ cls w sel 4 q = 12 ∨ cls w sel 4 q = 2 ∨ cls w sel 4 q = 4 ∨
            cls w sel 4 q = 6) ∨
            (q = e ∧ (cls w sel 4 q = 3 ∨ cls w sel 4 q = 5 ∨ cls w sel 4 q = 11 ∨
              cls w sel 4 q = 13)))) ∨
        (∃ a, w q = .switch a ∧ b = q.step a.dir ∧
          ((q = la ∧ cls w sel 4 q = 10) ∨ (q = lb ∧ cls w sel 4 q = 12)))) := by
  have hs : strongPowered w (sel k) b = true := by
    rw [← smask_testBit (N := 4) hk, hm]; exact hb
  obtain ⟨q, hbit, hsub, hq⟩ := strong_src X.settled hk hs
  refine ⟨q, hbit, by rw [← hm]; exact subB_of_Sub hsub, ?_⟩
  rcases hq with ⟨a, ha, hqb⟩ | ⟨d, hd, hqb⟩ | ⟨a, ha, hqb⟩
  · exact Or.inl ⟨a, ha, hqb, X.torch_cls_any ha (ne_zero_of_bit hbit)⟩
  · exact Or.inr (Or.inl ⟨d, hd, hqb, X.rep_cls_any hd (ne_zero_of_bit hbit)⟩)
  · refine Or.inr (Or.inr ⟨a, ha, hqb, ?_⟩)
    rcases X.levers q a ha with h | h
    · exact Or.inl ⟨h, by rw [h, X.cla]⟩
    · exact Or.inr ⟨h, by rw [h, X.clb]⟩

theorem step4_ne_opposite (p : Pos) (d : Dir4) : p.step4 d ≠ p.step4 d.opposite := by
  intro h
  have hx := congrArg Pos.x h
  have hy := congrArg Pos.y h
  cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6, Dir4.opposite] at hx hy <;> omega

/-- The support of a torch of class `t ∈ {2, 4}` is the `S(13,13)` (or `S(11,11)`) cell `Y`,
unless it is a solid spare cell with bit 3. -/
theorem torch_on_Y (X : Slack L w sel enc la lb e) {q Y : Pos} {a : Attach} {t ys : Nat}
    (hq : w q = .torch a) (hqt : cls w sel 4 q = t) (hts : (t = 2 ∧ ys = 13) ∨ (t = 4 ∧ ys = 11))
    (hYe : Y ≠ e) (hY : nodeOf w sel 4 Y = some (.S ys ys))
    (he3 : w e = .solid → (cls w sel 4 e).testBit 3 = false) : q.step a.dir = Y := by
  obtain ⟨hs, hsum⟩ := X.torch_compl hq
  rw [hqt] at hsum
  have hys : cls w sel 4 (q.step a.dir) = ys := by omega
  have hne : q.step a.dir ≠ e := by
    intro h
    have := he3 (h ▸ hs)
    rw [← h, hys] at this
    rcases hts with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> exact absurd this (by decide)
  apply X.uniq _ _ _ hne hYe _ hY
  rw [nodeOf_solid hs, hys]
  rcases X.solid_cls hne hs with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
    rw [h2] <;> rw [hys] at h1 <;> rcases hts with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> first | rfl | omega

/--
**Where `S(6,6)`'s strong case `k` comes from.** Case 1 (`k = 1`) needs the torch `T(2)` under
`S(6,6)` or a repeater reading `T(2)`; `T(2)` hangs on `S(13,13)` (`Y`), so `Y` is at most as
high as `S(6,6)`. Case 2 is the same with `T(4)` and `S(11,11)`. Otherwise the source is a
repeater that is the spare cell or reads it.
-/
theorem s6_src (X : Slack L w sel enc la lb e) {s6 Y : Pos} {k t ys : Nat} (hs6e : s6 ≠ e)
    (hs6 : nodeOf w sel 4 s6 = some (.S 6 6)) (hYe : Y ≠ e) (hY : nodeOf w sel 4 Y = some (.S ys ys))
    (hk : (k = 1 ∧ t = 2 ∧ ys = 13) ∨ (k = 2 ∧ t = 4 ∧ ys = 11))
    (he3 : w e = .solid → (cls w sel 4 e).testBit 3 = false) :
    Y.z ≤ s6.z ∨ ∃ r d, w r = .repeater d ∧ s6 = r.step4 d.opposite ∧
      (cls w sel 4 r).testBit k = true ∧ subB (cls w sel 4 r) 6 = true ∧
      (r = e ∨ r.step4 d = e) := by
  obtain ⟨-, -, hm⟩ := nodeOf_eq_S hs6
  have hk4 : k < 4 := by omega
  have hbit : (6 : Nat).testBit k = true := by rcases hk with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  have hts : (t = 2 ∧ ys = 13) ∨ (t = 4 ∧ ys = 11) := by omega
  obtain ⟨q, hqk, hqs, H⟩ := X.case_src hk4 hm.symm hbit
  rcases H with ⟨a, ha, hqd, hc⟩ | ⟨d, hd, hqf, hc⟩ | ⟨a, ha, -, ⟨-, hc⟩ | ⟨-, hc⟩⟩
  · -- a torch under `S(6,6)`
    left
    have hqt : cls w sel 4 q = t := by
      rcases hc with (h | h | h | h) | ⟨-, h⟩ <;> rw [h] at hqk hqs ⊢ <;>
        rcases hk with ⟨rfl, rfl, -⟩ | ⟨rfl, rfl, -⟩ <;>
        first | rfl | exact absurd hqk (by decide) | exact absurd hqs (by decide)
    have hsY := X.torch_on_Y ha hqt hts hYe hY he3
    have h1 := (hang_attach q a).z
    rw [hsY] at h1
    have h2 : Above q s6 := by rw [hqd]; exact above_down s6
    have := h2.2.2
    omega
  · by_cases hqe : q = e
    · exact Or.inr ⟨q, d, hd, hqf, hqk, hqs, Or.inl hqe⟩
    have hc' : cls w sel 4 q = t ∨ cls w sel 4 q = 6 := by
      rcases hc with (h | h | h | h | h) | ⟨h, -⟩
      · rw [h] at hqs; exact absurd hqs (by decide)
      · rw [h] at hqs; exact absurd hqs (by decide)
      all_goals first
        | exact absurd h hqe
        | (rw [h] at hqk ⊢; rcases hk with ⟨rfl, rfl, -⟩ | ⟨rfl, rfl, -⟩ <;>
            first | exact Or.inl rfl | exact Or.inr rfl | exact absurd hqk (by decide))
    have h0 : cls w sel 4 q ≠ 0 := ne_zero_of_bit hqk
    obtain ⟨hna, hrep, hcls⟩ := rep_back X.settled hd h0
    by_cases hbe : q.step4 d = e
    · exact Or.inr ⟨q, d, hd, hqf, hqk, hqs, Or.inr hbe⟩
    left
    have hgeo := rep_geom q d
    rw [← hqf] at hgeo
    have hz := hgeo.z
    cases hb : w (q.step4 d) with
    | air => exact absurd hb hna
    | solid =>
      exfalso
      have hb6 : cls w sel 4 (q.step4 d) = 6 := by
        rcases X.solid_cls' hbe hb with h | h | h | h | h <;> rw [hcls] at h <;>
          rcases hts with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> omega
      have hn : nodeOf w sel 4 (q.step4 d) = some (.S 6 6) := by
        rw [nodeOf_solid hb, hb6]
        rcases X.solid_cls hbe hb with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
          ⟨h1, h2⟩ <;> rw [h2] <;> omega
      have := X.uniq _ _ _ hbe hs6e hn hs6
      rw [hqf] at this
      exact step4_ne_opposite q d this
    | dust =>
      exfalso
      have hb6 : cls w sel 4 (q.step4 d) = 6 := by
        rcases X.dust_cls hbe hb (by rw [hcls]; exact h0) with h | h <;> rw [hcls] at h <;>
          rcases hts with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> omega
      have hq6 : cls w sel 4 q = 6 := by rw [← hcls]; exact hb6
      have hD := X.nodes _ _ hbe (nodeOf_dust (sel := sel) (N := 4) hb (by rw [hb6]; decide))
      have hR := X.nodes _ _ hqe (nodeOf_repeater (sel := sel) (N := 4) hd h0)
      rw [hb6] at hD
      rw [hq6] at hR
      exact X.out ⟨hD, hR⟩
    | torch a' =>
      have hbt : cls w sel 4 (q.step4 d) = t := by
        have := X.torch_cls hbe hb (by rw [hcls]; exact h0)
        rcases hc' with h | h <;> rw [← hcls] at h <;> omega
      have hsY := X.torch_on_Y hb hbt hts hYe hY he3
      have h1 := (hang_attach (q.step4 d) a').z
      rw [hsY] at h1
      omega
    | repeater e' =>
      exfalso
      have he := hrep e' hb
      subst he
      have hn1 := nodeOf_repeater (sel := sel) (N := 4) hb (by rw [hcls]; exact h0)
      have hn2 := nodeOf_repeater (sel := sel) (N := 4) hd h0
      rw [hcls] at hn1
      exact step4_ne q _ (X.uniq _ _ _ hbe hqe hn1 hn2)
    | switch a' =>
      exfalso
      rcases X.levers _ a' hb with h | h
      · rw [h, X.cla] at hcls; rcases hc' with h' | h' <;> rcases hts with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;>
          omega
      · rw [h, X.clb] at hcls; rcases hc' with h' | h' <;> rcases hts with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;>
          omega
  · exfalso; rw [hc] at hqs; exact absurd hqs (by decide)
  · exfalso; rw [hc] at hqs; exact absurd hqs (by decide)

/--
**The dangling torch `T(9)`.** A spare torch of class `9` under `S(13,13)` or `S(11,11)` hangs on
`S(6,6)`, so that block is below it; but `S(6,6)`'s two strong cases put both `S(13,13)` and
`S(11,11)` at most as high as `S(6,6)`.
-/
theorem t9_false (X : Slack L w sel enc la lb e) {a : Attach} (he : w e = .torch a)
    (h9 : cls w sel 4 e = 9) {s6 sd sb : Pos} (hs6e : s6 ≠ e)
    (hs6 : nodeOf w sel 4 s6 = some (.S 6 6)) (hsde : sd ≠ e)
    (hsd : nodeOf w sel 4 sd = some (.S 13 13)) (hsbe : sb ≠ e)
    (hsb : nodeOf w sel 4 sb = some (.S 11 11)) (hX : e.step .up = sd ∨ e.step .up = sb) :
    False := by
  have he3 : w e = .solid → (cls w sel 4 e).testBit 3 = false := fun h => by rw [he] at h; cases h
  -- `e` hangs on `S(6,6)`
  obtain ⟨hs, hsum⟩ := X.torch_compl he
  rw [h9] at hsum
  have hsne : e.step a.dir ≠ e := step_ne_self e a.dir
  have hsn : nodeOf w sel 4 (e.step a.dir) = some (.S 6 6) := by
    rw [nodeOf_solid hs]
    rcases X.solid_cls hsne hs with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
      ⟨h1, h2⟩ <;> rw [h1, h2] <;> omega
  have hs6' := X.uniq _ _ _ hsne hs6e hsn hs6
  have hh := (hang_attach e a).z
  rw [hs6'] at hh
  have hup : Above e (e.step .up) := by
    obtain ⟨x, y, z⟩ := e; simp [Above, Pos.step]
  have hupz := hup.2.2
  -- the repeater alternatives: their class has bit 1 or 2 inside 6, never 9
  have no_e : ∀ {k : Nat}, (k = 1 ∨ k = 2) → ∀ r d, w r = .repeater d →
      (cls w sel 4 r).testBit k = true → subB (cls w sel 4 r) 6 = true →
      (r = e ∨ r.step4 d = e) → False := by
    intro k hk r d hr hbit hsub hre
    rcases hre with rfl | hre
    · rw [he] at hr; cases hr
    · obtain ⟨-, -, hcls⟩ := rep_back X.settled hr (ne_zero_of_bit hbit)
      rw [hre, h9] at hcls
      rw [← hcls] at hbit hsub
      exact absurd hsub (by decide)
  have h1 := X.s6_src hs6e hs6 hsde hsd (k := 1) (t := 2) (Or.inl ⟨rfl, rfl, rfl⟩) he3
  have h2 := X.s6_src hs6e hs6 hsbe hsb (k := 2) (t := 4) (Or.inr ⟨rfl, rfl, rfl⟩) he3
  rcases h1 with h1 | ⟨r, d, hr, -, hb, hs, hre⟩
  · rcases h2 with h2 | ⟨r, d, hr, -, hb, hs, hre⟩
    · rcases hX with h | h <;> rw [h] at hupz <;> omega
    · exact no_e (Or.inr rfl) r d hr hb hs hre
  · exact no_e (Or.inl rfl) r d hr hb hs hre


/-- The spare cell carrying a node outside `L` makes the layout tight over `L ++ [x]`. -/
theorem tight_of_e (X : Slack L w sel enc la lb e) {x : Node} (hx : nodeOf w sel 4 e = some x)
    (hxL : x ∉ L) :
    (∀ c y, nodeOf w sel 4 c = some y → y ∈ L ∨ y = x) ∧
      (∀ c c' y, nodeOf w sel 4 c = some y → nodeOf w sel 4 c' = some y → c = c') := by
  refine ⟨fun c y hc => ?_, fun c c' y hc hc' => ?_⟩
  · by_cases hce : c = e
    · rw [hce, hx] at hc; exact Or.inr (Option.some.inj hc).symm
    · exact Or.inl (X.nodes c y hce hc)
  · by_cases hce : c = e <;> by_cases hce' : c' = e
    · rw [hce, hce']
    · exfalso
      rw [hce, hx] at hc
      have := Option.some.inj hc
      subst this
      exact hxL (X.nodes c' _ hce' hc')
    · exfalso
      rw [hce', hx] at hc'
      have := Option.some.inj hc'
      subst this
      exact hxL (X.nodes c _ hce hc)
    · exact X.uniq c c' y hce hce' hc hc'

/-- Lit dust in case `k`. -/
theorem dust_level (X : Slack L w sel enc la lb e) {c : Pos} {k : Nat} (hk : k < 4)
    (hc : w c = .dust) (h : (cls w sel 4 c).testBit k = true) : (sel k).level c > 0 := by
  have _ := X
  rw [cls_testBit hk, onSt_dust hc] at h
  simpa using h

/-- The only dust lit in case 3 (other than the spare cell) is the `D(10)` cell. -/
theorem dust_lit3 (X : Slack L w sel enc la lb e) {c da : Pos} (hce : c ≠ e) (hc : w c = .dust)
    (hl : (sel 3).level c > 0) (hda : nodeOf w sel 4 da = some (.D 10)) (hdae : da ≠ e) :
    c = da := by
  have hbit : (cls w sel 4 c).testBit 3 = true := by
    rw [cls_testBit (by decide), onSt_dust hc]; simpa using hl
  have h0 := ne_zero_of_bit hbit
  have h10 : cls w sel 4 c = 10 := by
    rcases X.dust_cls hce hc h0 with h | h
    · rw [h] at hbit; exact absurd hbit (by decide)
    · exact h
  exact X.uniq _ _ _ hce hdae (by rw [nodeOf_dust hc h0, h10]) hda

/-- The strong sources of a block in case 3 when the spare cell is a block: a lever or a
repeater of class `10` or `12`. -/
theorem src3_solid (X : Slack L w sel enc la lb e) (he : w e = .solid) {b : Pos} {m : Nat}
    (hm : smask w sel 4 b = m) (hb : m.testBit 3 = true) :
    (∃ a, w la = .switch a ∧ b = la.step a.dir) ∨ (∃ a, w lb = .switch a ∧ b = lb.step a.dir) ∨
      (∃ q d, q ≠ e ∧ w q = .repeater d ∧ (cls w sel 4 q = 10 ∨ cls w sel 4 q = 12) ∧
        b = q.step4 d.opposite ∧ subB (cls w sel 4 q) m = true) := by
  obtain ⟨q, hqk, hqs, H⟩ := X.case_src (k := 3) (by decide) hm hb
  have hqe : ∀ {d}, w q = .repeater d → q ≠ e := fun hd hqe => by rw [hqe, he] at hd; cases hd
  rcases H with ⟨a, ha, -, hc⟩ | ⟨d, hd, hqb, hc⟩ | ⟨a, ha, hqb, ⟨hql, -⟩ | ⟨hql, -⟩⟩
  · exfalso
    rcases hc with (h | h | h | h) | ⟨hq, -⟩
    all_goals first
      | (rw [h] at hqk; exact absurd hqk (by decide))
      | (rw [hq, he] at ha; cases ha)
  · rcases hc with (h | h | h | h | h) | ⟨hq, -⟩
    · exact Or.inr (Or.inr ⟨q, d, hqe hd, hd, Or.inl h, hqb, hqs⟩)
    · exact Or.inr (Or.inr ⟨q, d, hqe hd, hd, Or.inr h, hqb, hqs⟩)
    all_goals first
      | (rw [h] at hqk; exact absurd hqk (by decide))
      | exact absurd hq (hqe hd)
  · rw [hql] at ha hqb; exact Or.inl ⟨a, ha, hqb⟩
  · rw [hql] at ha hqb; exact Or.inr (Or.inl ⟨a, ha, hqb⟩)

end Slack

/-! ## Pigeonhole -/

/-- A predicate true of at most one position fits in a list of length at most one. -/
theorem single_list (Q : Pos → Prop) (hQ : ∀ x y, Q x → Q y → x = y) :
    ∃ l : List Pos, l.length ≤ 1 ∧ (∀ b, Q b → b ∈ l) ∧ ((∀ x, ¬ Q x) → l = []) := by
  by_cases h : ∃ x, Q x
  · obtain ⟨x, hx⟩ := h
    exact ⟨[x], by simp, fun b hb => by simp [hQ _ _ hb hx], fun h => absurd hx (h x)⟩
  · exact ⟨[], by simp, fun b hb => absurd ⟨b, hb⟩ h, fun _ => rfl⟩

namespace Slack

variable {L : List Node} {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
  {la lb e : Pos}

/--
**Pigeonhole in case 3.** When the spare cell is a block, the blocks strongly powered in case 3
are among at most four cells (the two lever blocks and the fronts of the single `R(10)` and
`R(12)` cells), and at most three without a class-`10` repeater.
-/
theorem src3_list (X : Slack L w sel enc la lb e) (he : w e = .solid) :
    ∃ T : List Pos, T.length ≤ 4 ∧
      ((∀ q d, q ≠ e → w q = .repeater d → cls w sel 4 q ≠ 10) → T.length ≤ 3) ∧
      ∀ b, (smask w sel 4 b).testBit 3 = true → b ∈ T := by
  obtain ⟨a0, ha0⟩ := X.la_sw
  obtain ⟨b0, hb0⟩ := X.lb_sw
  have sub : ∀ c : Nat, c ≠ 0 → ∀ x y,
      (∃ q d, q ≠ e ∧ w q = .repeater d ∧ cls w sel 4 q = c ∧ x = q.step4 d.opposite) →
      (∃ q d, q ≠ e ∧ w q = .repeater d ∧ cls w sel 4 q = c ∧ y = q.step4 d.opposite) → x = y := by
    intro c hc0 x y ⟨q, d, hqe, hq, hqc, hx⟩ ⟨q', d', hqe', hq', hqc', hy⟩
    have n1 := nodeOf_repeater (sel := sel) (N := 4) hq (by rw [hqc]; exact hc0)
    have n2 := nodeOf_repeater (sel := sel) (N := 4) hq' (by rw [hqc']; exact hc0)
    rw [hqc] at n1
    rw [hqc'] at n2
    have := X.uniq _ _ _ hqe hqe' n1 n2
    subst this
    rw [hq] at hq'
    cases hq'
    rw [hx, hy]
  obtain ⟨l10, h10l, h10m, h10e⟩ := single_list _ (sub 10 (by decide))
  obtain ⟨l12, h12l, h12m, -⟩ := single_list _ (sub 12 (by decide))
  refine ⟨[la.step a0.dir, lb.step b0.dir] ++ l10 ++ l12, ?_, fun hno => ?_, fun b hb => ?_⟩
  · simp only [List.length_append, List.length_cons, List.length_nil]; omega
  · have : l10 = [] := h10e fun x hx => by
      obtain ⟨q, d, hqe, hq, hqc, -⟩ := hx
      exact hno q d hqe hq hqc
    subst this
    simp only [List.length_append, List.length_cons, List.length_nil]; omega
  · rcases X.src3_solid he rfl hb with ⟨a, ha, rfl⟩ | ⟨a, ha, rfl⟩ | ⟨q, d, hqe, hq, hc, hqb, -⟩
    · rw [ha0] at ha; cases ha; simp
    · rw [hb0] at ha; cases ha; simp
    · rcases hc with hc | hc
      · have := h10m b ⟨q, d, hqe, hq, hc, hqb⟩; simp [this]
      · have := h12m b ⟨q, d, hqe, hq, hc, hqb⟩; simp [this]

end Slack

/-! ## More geometry -/

theorem adj_exists {p q : Pos} (h : Adj p q) : ∃ e : Dir6, p.step e = q := by
  obtain ⟨px, py, pz⟩ := p
  obtain ⟨qx, qy, qz⟩ := q
  unfold Adj Beside HU at h
  simp only at h
  rcases h with ⟨hx, hy, hz | hz⟩ | ⟨hz, ⟨hx, hy⟩ | ⟨hx, hy⟩ | ⟨hx, hy⟩ | ⟨hx, hy⟩⟩
  · exact ⟨.up, by simp [Pos.step]; omega⟩
  · exact ⟨.down, by simp [Pos.step]; omega⟩
  · exact ⟨.east, by simp [Pos.step]; omega⟩
  · exact ⟨.west, by simp [Pos.step]; omega⟩
  · exact ⟨.north, by simp [Pos.step]; omega⟩
  · exact ⟨.south, by simp [Pos.step]; omega⟩

theorem beside_step4 (p : Pos) (d : Dir4) : Beside (p.step4 d) p := by
  obtain ⟨x, y, z⟩ := p
  cases d <;> simp [Beside, HU, Pos.step4, Pos.step, Dir4.toDir6] <;> omega

theorem mem_Dir4_all (d : Dir4) : d ∈ Dir4.all := by cases d <;> simp [Dir4.all]

namespace Slack

variable {L : List Node} {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
  {la lb e : Pos}

/--
**Weak power in case 3.** A block powered in case 3 but not strongly is powered by the `D(10)`
dust (on top of it or beside it); then it is also powered in case 1.
-/
theorem weak3 (X : Slack L w sel enc la lb e) (hedust : w e ≠ .dust) {b da : Pos}
    (hb : w b = .solid) (hda : nodeOf w sel 4 da = some (.D 10)) (hdae : da ≠ e)
    (hp : (cls w sel 4 b).testBit 3 = true) (hs : (smask w sel 4 b).testBit 3 = false) :
    (da = b.step .up ∨ ∃ d : Dir4, da = b.step4 d) ∧ (cls w sel 4 b).testBit 1 = true := by
  obtain ⟨hdaw, hdac, -⟩ := nodeOf_eq_D hda
  rw [cls_testBit (by decide), onSt_solid hb] at hp
  rw [smask_testBit (by decide)] at hs
  simp only [blockPowered, hs, Bool.false_or] at hp
  have hlit1 : (sel 1).level da > 0 := X.dust_level (by decide) hdaw (by rw [← hdac]; decide)
  have ne_e : ∀ {c}, w c = .dust → c ≠ e := fun hc h => hedust (h ▸ hc)
  rw [cls_testBit (by decide), onSt_solid hb]
  unfold dustPowered at hp
  simp only [hb, Block.isSolid, Bool.true_and, Bool.or_eq_true, Bool.and_eq_true,
    decide_eq_true_eq, List.any_eq_true] at hp
  rcases hp with ⟨hd, hl⟩ | ⟨d, -, hpt, hl⟩
  · have hd' := isDust_iff.1 hd
    have hc := X.dust_lit3 (ne_e hd') hd' hl hda hdae
    refine ⟨Or.inl hc.symm, ?_⟩
    have : dustPowered w (sel 1) b = true := by
      unfold dustPowered
      simp only [hb, Block.isSolid, Bool.true_and, Bool.or_eq_true, Bool.and_eq_true,
        decide_eq_true_eq]
      exact Or.inl ⟨hd, by rw [hc]; exact hlit1⟩
    simp [blockPowered, this]
  · have hd' : w (b.step4 d) = .dust := by
      unfold points at hpt
      simp only [Bool.and_eq_true] at hpt
      exact isDust_iff.1 hpt.1
    have hc := X.dust_lit3 (ne_e hd') hd' hl hda hdae
    refine ⟨Or.inr ⟨d, hc.symm⟩, ?_⟩
    have : dustPowered w (sel 1) b = true := by
      unfold dustPowered
      simp only [hb, Block.isSolid, Bool.true_and, Bool.or_eq_true, Bool.and_eq_true,
        decide_eq_true_eq, List.any_eq_true]
      exact Or.inr ⟨d, mem_Dir4_all d, hpt, by rw [hc]; exact hlit1⟩
    simp [blockPowered, this]

/-- A lever strongly powers the block it hangs on whenever it is on. -/
theorem lever_block (X : Slack L w sel enc la lb e) {l : Pos} {a : Attach}
    (hl : w l = .switch a) {k : Nat} (hk : k < 4) (hon : (cls w sel 4 l).testBit k = true) :
    w (l.step a.dir) = .solid ∧ (smask w sel 4 (l.step a.dir)).testBit k = true := by
  have hs : w (l.step a.dir) = .solid := isSolid_iff.1 (X.supp.switch l a hl)
  refine ⟨hs, ?_⟩
  rw [smask_testBit hk]
  rw [cls_testBit hk, onSt_switch hl] at hon
  exact strong_of_gate hs (Or.inr (Or.inr rfl)) (feeds_switch_solid hl) hon

end Slack

/-! ## Group B -/

/-- The nodes of the group B sets (lever `a`'s side): `xorNodesDa` without `R(5)`. -/
def xorBAll : List Node :=
  [.S 6 6, .S 10 0, .S 11 11, .S 12 12, .S 13 13, .T 2, .T 3, .T 4, .T 5, .D 10, .R 12,
    .R 2, .R 4, .R 6, .D 6]

theorem xorBAll_sub_Da : ∀ x ∈ xorBAll, x ∈ xorNodesDa := by decide

section GroupB

variable {L : List Node} {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
  {la lb e : Pos}

/-- Without `R(10)` no other cell is a class-`10` repeater. -/
theorem B_noR10 (nb : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorBAll)
    (q : Pos) (d : Dir4) (hqe : q ≠ e) (hq : w q = .repeater d) : cls w sel 4 q ≠ 10 := by
  intro h
  have := nb q _ hqe (nodeOf_repeater (sel := sel) (N := 4) hq (by rw [h]; decide))
  rw [h] at this
  exact absurd this (by decide)

/-- A block other than `e` with class `10` is `S(10,0)`. -/
theorem B_S10 (nb : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorBAll)
    {c : Pos} (hce : c ≠ e) (hc : w c = .solid) (h10 : cls w sel 4 c = 10) :
    nodeOf w sel 4 c = some (.S 10 0) := by
  have := nb c _ hce (nodeOf_solid hc)
  rw [h10] at this
  have h0 : smask w sel 4 c = 0 := by simp [xorBAll] at this; exact this
  rw [nodeOf_solid hc, h10, h0]

/-- **Pigeonhole (B).** A spare block is not strongly powered in case 3: `S(11,11)`,
`S(12,12)`, `S(13,13)` already use lever `a`, lever `b` and `R(12)`. -/
theorem B_e_smask3 (X : Slack L w sel enc la lb e)
    (nb : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorBAll) (he : w e = .solid)
    {sb sc sd : Pos} (hsbe : sb ≠ e) (hsb : nodeOf w sel 4 sb = some (.S 11 11))
    (hsce : sc ≠ e) (hsc : nodeOf w sel 4 sc = some (.S 12 12))
    (hsde : sd ≠ e) (hsd : nodeOf w sel 4 sd = some (.S 13 13)) :
    (smask w sel 4 e).testBit 3 = false := by
  cases h3 : (smask w sel 4 e).testBit 3
  · rfl
  exfalso
  obtain ⟨T, -, hT3, hT⟩ := X.src3_list he
  have hlen := hT3 (B_noR10 nb)
  have d1 : sb ≠ sc := fun h => by rw [h, hsc] at hsb; cases hsb
  have d2 : sb ≠ sd := fun h => by rw [h, hsd] at hsb; cases hsb
  have d3 : sc ≠ sd := fun h => by rw [h, hsd] at hsc; cases hsc
  have hnd : [sb, sc, sd, e].Nodup := by simp [d1, d2, d3, hsbe, hsce, hsde]
  have bit : ∀ {c m}, nodeOf w sel 4 c = some (.S m m) → m.testBit 3 = true →
      (smask w sel 4 c).testBit 3 = true := fun hc hm => by
    rw [← (nodeOf_eq_S hc).2.2]; exact hm
  have hsub : [sb, sc, sd, e] ⊆ T := by
    intro c hc
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl | rfl
    · exact hT _ (bit hsb (by decide))
    · exact hT _ (bit hsc (by decide))
    · exact hT _ (bit hsd (by decide))
    · exact hT _ h3
  have := ClassNetwork.length_le_of_nodup_subset _ _ hnd hsub
  simp at this
  omega

/-- The block under `D(10)` (other than `e`) is `S(10,0)` (as `XorTightDa.dust_block`). -/
theorem B_dust_below (X : Slack L w sel enc la lb e)
    (nb : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorBAll) {c : Pos}
    (hc : nodeOf w sel 4 c = some (.D 10)) (hbe : c.step .down ≠ e) :
    nodeOf w sel 4 (c.step .down) = some (.S 10 0) := by
  obtain ⟨hcw, hcc, -⟩ := nodeOf_eq_D hc
  have hb : w (c.step .down) = .solid := isSolid_iff.1 (X.supp.dust c hcw)
  have hlit : ∀ k, k < 4 → (cls w sel 4 c).testBit k = true →
      (cls w sel 4 (c.step .down)).testBit k = true := by
    intro k hk h
    rw [cls_testBit hk] at h ⊢
    rw [onSt_solid hb]
    rw [onSt_dust hcw] at h
    exact block_of_dust hb (feeds_dust_down hcw) (by simpa using h)
  have hstr : ∀ k, k < 4 → (smask w sel 4 (c.step .down)).testBit k = true →
      (cls w sel 4 c).testBit k = true := by
    intro k hk h
    rw [smask_testBit hk] at h
    rw [cls_testBit hk]
    exact Supp.dust_on_strong (X.settled k hk) hcw hb h
  rw [← hcc] at hlit hstr
  have hn := nb _ _ hbe (nodeOf_solid hb)
  rw [nodeOf_solid hb]
  rcases X.solid_cls hbe hb with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
      ⟨h1, h2⟩ <;> rw [h1, h2] <;> rw [h1, h2] at hn
  · exfalso; have := hlit 3 (by decide) (by decide); rw [h1] at this
    exact absurd this (by decide)
  · exact absurd hn (by decide)
  · exfalso; have := hstr 0 (by decide) (by rw [h2]; decide); exact absurd this (by decide)
  · exfalso; have := hlit 1 (by decide) (by decide); rw [h1] at this
    exact absurd this (by decide)
  · exfalso; have := hlit 1 (by decide) (by decide); rw [h1] at this
    exact absurd this (by decide)

/--
**Who lights `D(10)` in case 3 (B).** With a spare block that is not strongly powered in
case 3, only lever `a` itself can drive the dust: lever `b`, `R(12)` and the strongly powered
blocks `S(11,11)`, `S(12,12)`, `S(13,13)` would light it in case 0 or 2 too.
-/
theorem B_driver (X : Slack L w sel enc la lb e)
    (nb : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorBAll) (he : w e = .solid)
    (he3 : (smask w sel 4 e).testBit 3 = false) {da : Pos}
    (hda : nodeOf w sel 4 da = some (.D 10)) (hdae : da ≠ e) :
    ∃ a, w la = .switch a ∧ Adj da la := by
  obtain ⟨hdaw, hdac, -⟩ := nodeOf_eq_D hda
  have hl3 : (sel 3).level da > 0 := X.dust_level (by decide) hdaw (by rw [← hdac]; decide)
  have bad : ∀ k, k < 4 → (10 : Nat).testBit k = false → ∀ e',
      drivesDust w (sel k) da e' = true → False := by
    intro k hk hk10 e' hdk
    have := Local.dust_lit_of_drives (X.settled k hk) hdaw hdk
    rw [← cls_testBit hk, ← hdac, hk10] at this
    cases this
  have hne : ∀ {c}, w c ≠ .solid → c ≠ e := fun hc h => hc (h ▸ he)
  rcases Geo.lit_dust_cases (X.settled 3 (by decide)) hdaw hl3 with ⟨e', hd⟩ | ⟨n, hn, hlev⟩
  · cases hn : w (da.step e') with
    | air => simp [drivesDust, hn] at hd
    | dust => simp [drivesDust, hn] at hd
    | torch a =>
      exfalso
      simp only [drivesDust, hn, Bool.and_eq_true] at hd
      have hbit : (cls w sel 4 (da.step e')).testBit 3 = true := by
        rw [cls_testBit (by decide), onSt_torch hn]; exact hd.1
      rcases X.torch_cls (hne (by rw [hn]; simp)) hn (ne_zero_of_bit hbit) with h | h | h | h <;>
        rw [h] at hbit <;> exact absurd hbit (by decide)
    | switch a =>
      simp only [drivesDust, hn] at hd
      rcases X.levers _ a hn with h | h
      · exact ⟨a, h ▸ hn, h ▸ adj_step da e'⟩
      · exfalso
        have h2 : (sel 2).lit (da.step e') = true := by
          have : (cls w sel 4 lb).testBit 2 = true := by rw [X.clb]; decide
          rw [cls_testBit (by decide), onSt_switch (h ▸ hn), ← h] at this
          exact this
        exact bad 2 (by decide) (by decide) e' (by simp [drivesDust, hn, h2])
    | repeater d =>
      exfalso
      simp only [drivesDust, hn, Bool.and_eq_true, beq_iff_eq] at hd
      obtain ⟨hd1, rfl⟩ := hd
      have hbit : (cls w sel 4 (da.step d.toDir6)).testBit 3 = true := by
        rw [cls_testBit (by decide), onSt_repeater hn]; exact hd1
      have hqe := hne (c := da.step d.toDir6) (by rw [hn]; simp)
      have h12 : cls w sel 4 (da.step d.toDir6) = 12 := by
        rcases X.rep_cls hqe hn (ne_zero_of_bit hbit) with h | h | h | h | h
        · exact absurd h (B_noR10 nb _ d hqe hn)
        · exact h
        all_goals (rw [h] at hbit; exact absurd hbit (by decide))
      have h2 : (sel 2).lit (da.step d.toDir6) = true := by
        have : (cls w sel 4 (da.step d.toDir6)).testBit 2 = true := by rw [h12]; decide
        rw [cls_testBit (by decide), onSt_repeater hn] at this
        exact this
      exact bad 2 (by decide) (by decide) d.toDir6 (by simp [drivesDust, hn, h2])
    | solid =>
      exfalso
      simp only [drivesDust, hn] at hd
      have hbit : (smask w sel 4 (da.step e')).testBit 3 = true := by
        rw [smask_testBit (by decide)]; exact hd
      have hqe : da.step e' ≠ e := fun h => by rw [h, he3] at hbit; cases hbit
      have sk : ∀ k, k < 4 → (smask w sel 4 (da.step e')).testBit k = true →
          (10 : Nat).testBit k = false → False := fun k hk hs hk10 =>
        bad k hk hk10 e' (by rw [smask_testBit hk] at hs; simp [drivesDust, hn, hs])
      have hn' := nb _ _ hqe (nodeOf_solid hn)
      rcases X.solid_cls hqe hn with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
          ⟨h1, h2⟩ <;> rw [h2] at hbit sk
      · exact absurd hbit (by decide)
      · rw [h1, h2] at hn'; exact absurd hn' (by decide)
      · exact absurd hbit (by decide)
      · exact sk 0 (by decide) (by decide) (by decide)
      · exact sk 2 (by decide) (by decide) (by decide)
      · exact sk 0 (by decide) (by decide) (by decide)
  · exfalso
    have hnd : w n = .dust := by
      unfold dustNeighbors at hn
      exact isDust_iff.1 (List.mem_filter.1 hn).2
    have hn0 : (sel 3).level n > 0 := by omega
    have := X.dust_lit3 (hne (by rw [hnd]; simp)) hnd hn0 hda hdae
    subst this
    omega

set_option maxHeartbeats 1000000 in
/--
**Group B: no 16-block layout.** Levers `a` (`0xa`), `b` (`0xc`), one spare cell `e`, every
other cell carrying one node of `L ⊆ xorBAll` (at most one cell each), with `S(13,13)`,
`S(11,11)`, `S(12,12)`, `D(10)`, `S(6,6)` in `L`: impossible.
-/
theorem xorB_slack_false (X : Slack L w sel enc la lb e) (hB : ∀ x ∈ L, x ∈ xorBAll)
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.D 10 ∈ L) (h6 : Node.S 6 6 ∈ L) : False := by
  have nb : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorBAll :=
    fun c x h hc => hB _ (X.nodes c x h hc)
  obtain ⟨sd, hsde, hsd⟩ := X.get h13
  obtain ⟨sb, hsbe, hsb⟩ := X.get h11
  obtain ⟨sc, hsce, hsc⟩ := X.get h12
  obtain ⟨da, hdae, hda⟩ := X.get h10
  obtain ⟨s6, hs6e, hs6⟩ := X.get h6
  obtain ⟨hsdw, -, hsdm⟩ := nodeOf_eq_S hsd
  obtain ⟨-, -, hsbm⟩ := nodeOf_eq_S hsb
  obtain ⟨hdaw, hdac, -⟩ := nodeOf_eq_D hda
  have da_off : ∀ k, k < 4 → (10 : Nat).testBit k = false → onSt w (sel k) da = true →
      False := by
    intro k hk hk10 h
    rw [← cls_testBit hk, ← hdac, hk10] at h
    cases h
  -- Step 1: the torch `~a` under `S(13,13)`.
  obtain ⟨t5, a5, ht5, hc5, ht5d⟩ : ∃ t5 a5, w t5 = .torch a5 ∧ cls w sel 4 t5 = 5 ∧
      t5 = sd.step .down := by
    obtain ⟨q, hqk, hqs, H⟩ := X.case_src (k := 0) (by decide) hsdm.symm (by decide)
    rcases H with ⟨a, ha, hq, hc⟩ | ⟨d, hd, hqf, hc⟩ | ⟨a, ha, -, ⟨-, hc⟩ | ⟨-, hc⟩⟩
    · rcases hc with (h | h | h | h) | ⟨hqe, h9⟩
      · rw [h] at hqk; exact absurd hqk (by decide)
      · rw [h] at hqs; exact absurd hqs (by decide)
      · rw [h] at hqk; exact absurd hqk (by decide)
      · exact ⟨q, a, ha, h, hq⟩
      · exfalso
        rw [hqe] at ha h9 hq
        exact X.t9_false ha h9 hs6e hs6 hsde hsd hsbe hsb
          (Or.inl (by rw [hq]; exact Geo.step_down_up sd))
    · exfalso
      rcases hc with (h | h | h | h | h) | ⟨hqe, h | h | h | h⟩
      · rw [h] at hqk; exact absurd hqk (by decide)
      · rw [h] at hqk; exact absurd hqk (by decide)
      · rw [h] at hqk; exact absurd hqk (by decide)
      · rw [h] at hqk; exact absurd hqk (by decide)
      · rw [h] at hqk; exact absurd hqk (by decide)
      · rw [h] at hqs; exact absurd hqs (by decide)
      · -- `e = R(5)`: the layout is tight over `xorNodesDa`
        rw [hqe] at hd h
        have hx := nodeOf_repeater (sel := sel) (N := 4) hd (by rw [h]; decide)
        rw [h] at hx
        obtain ⟨hn, hu⟩ := X.tight_of_e hx (fun hm => absurd (hB _ hm) (by decide))
        exact xorDa_tight_false (enc := enc) (la := la) (lb := lb) {
          supp := X.supp
          settled := X.settled
          la_sw := X.la_sw
          lb_sw := X.lb_sw
          levers := X.levers
          cla := X.cla
          clb := X.clb
          nodes := fun c y hc => (hn c y hc).elim (fun h => xorBAll_sub_Da _ (hB _ h))
            (fun h => by rw [h]; decide)
          uniq := hu
          sd := ⟨sd, hsd⟩
          sb := ⟨sb, hsb⟩
          da := ⟨da, hda⟩ }
      · rw [h] at hqs; exact absurd hqs (by decide)
      · -- `e = R(13)` would read `S(13,13)` and drive it
        rw [hqe] at hd h hqf
        obtain ⟨hna, -, hcls⟩ := rep_back X.settled hd (by rw [h]; decide)
        rw [h] at hcls
        have hbe : e.step4 d ≠ e := step4_ne e d
        cases hb : w (e.step4 d) with
        | air => exact hna hb
        | solid =>
          have hn := nb _ _ hbe (nodeOf_solid hb)
          have hs : smask w sel 4 (e.step4 d) = 13 := by
            rw [hcls] at hn; simp [xorBAll] at hn; exact hn
          have := X.uniq _ _ _ hbe hsde (by rw [nodeOf_solid hb, hcls, hs]) hsd
          rw [hqf] at this
          exact Slack.step4_ne_opposite e d this
        | dust => have := X.dust_cls hbe hb (by rw [hcls]; decide); omega
        | torch a => have := X.torch_cls hbe hb (by rw [hcls]; decide); omega
        | repeater d' => have := X.rep_cls hbe hb (by rw [hcls]; decide); omega
        | switch a =>
          rcases X.levers _ a hb with h' | h'
          · rw [h', X.cla] at hcls; omega
          · rw [h', X.clb] at hcls; omega
    · exfalso; rw [hc] at hqk; exact absurd hqk (by decide)
    · exfalso; rw [hc] at hqk; exact absurd hqk (by decide)
  -- Step 2: the block `Y` that `~a` hangs on, and the block `Z` under `D(10)`.
  obtain ⟨hYw, hY15⟩ := X.torch_compl ht5
  rw [hc5] at hY15
  have hY10 : cls w sel 4 (t5.step a5.dir) = 10 := by omega
  have h2 : Hang t5 (t5.step a5.dir) := hang_attach t5 a5
  generalize t5.step a5.dir = Y at hYw hY10 h2
  have hYsa : Y ≠ e → nodeOf w sel 4 Y = some (.S 10 0) := fun hYe => B_S10 nb hYe hYw hY10
  have hZw : w (da.step .down) = .solid := isSolid_iff.1 (X.supp.dust da hdaw)
  have hZsa : da.step .down ≠ e → nodeOf w sel 4 (da.step .down) = some (.S 10 0) :=
    B_dust_below X nb hda
  have hA : Above (da.step .down) da := above_down da
  generalize hZdef : da.step .down = Z at hZw hZsa hA
  have h1 : Above t5 sd := by rw [ht5d]; exact above_down sd
  by_cases hYZ : Y = Z
  · -- G4: the dust on `~a`'s block touches `S(13,13)`
    subst hYZ
    have hB5 : Beside t5 Y :=
      beside_of_hang h2 hA (diff_of_block_ne (w := w) (by rw [ht5, hdaw]; simp))
    obtain ⟨e', he'⟩ := adj_up hB5 hA h1
    have hp : strongPowered w (sel 0) (da.step e') = true := by
      rw [he', ← smask_testBit (N := 4) (by decide), ← hsdm]; decide
    exact da_off 0 (by decide) (by decide)
      (Local.dust_lit_of_strong_adj (X.settled 0 (by decide)) hdaw e' (by rw [he']; exact hsdw) hp)
  -- Step 3: `Y ≠ Z`, so the spare cell is one of them, a block.
  have he : w e = .solid := by
    by_cases hYe : Y = e
    · rw [← hYe]; exact hYw
    · by_cases hZe : Z = e
      · rw [← hZe]; exact hZw
      · exact absurd (X.uniq _ _ _ hYe hZe (hYsa hYe) (hZsa hZe)) hYZ
  have he3 := B_e_smask3 X nb he hsbe hsb hsce hsc hsde hsd
  have hedust : w e ≠ .dust := by rw [he]; simp
  have hcle : cls w sel 4 e ≠ 12 := fun h => by
    have := (X.weak3 hedust he hda hdae (by rw [h]; decide) he3).2
    rw [h] at this
    exact absurd this (by decide)
  have hYs3 : (smask w sel 4 Y).testBit 3 = false := by
    by_cases hYe : Y = e
    · rw [hYe]; exact he3
    · rw [← (nodeOf_eq_S (hYsa hYe)).2.2]; decide
  obtain ⟨hgeo, -⟩ := X.weak3 hedust hYw hda hdae (by rw [hY10]; decide) hYs3
  have hy : Beside da Y := by
    rcases hgeo with h | ⟨d, h⟩
    · exfalso; apply hYZ; rw [← hZdef, h]; exact (Geo.step_up_down Y).symm
    · rw [h]; exact beside_step4 Y d
  -- Step 4: only lever `a` drives `D(10)` in case 3; it hangs on `S(11,11)`.
  obtain ⟨al, hal, hl⟩ := B_driver X nb he he3 hda hdae
  have hsbla : la.step al.dir = sb := by
    obtain ⟨hbw, hb1⟩ := X.lever_block hal (k := 1) (by decide) (by rw [X.cla]; decide)
    obtain ⟨-, hb3⟩ := X.lever_block hal (k := 3) (by decide) (by rw [X.cla]; decide)
    have hbe : la.step al.dir ≠ e := fun h => by rw [h, he3] at hb3; cases hb3
    have hn := nb _ _ hbe (nodeOf_solid hbw)
    apply X.uniq _ _ _ hbe hsbe _ hsb
    rw [nodeOf_solid hbw]
    rcases X.solid_cls hbe hbw with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
        ⟨h1, h2⟩ <;> rw [h2] at hb1 hb3 <;> rw [h1, h2] at hn
    · exact absurd hb3 (by decide)
    · exact absurd hn (by decide)
    · exact absurd hb3 (by decide)
    · rw [h1, h2]
    · exact absurd hb1 (by decide)
    · exact absurd hb1 (by decide)
  have hla : Hang la sb := by rw [← hsbla]; exact hang_attach la al
  -- Step 5: the torch `~b` under `S(11,11)` hangs on `S(12,12)`.
  obtain ⟨t3, a3, ht3, hc3, ht3d⟩ : ∃ t3 a3, w t3 = .torch a3 ∧ cls w sel 4 t3 = 3 ∧
      t3 = sb.step .down := by
    obtain ⟨q, hqk, hqs, H⟩ := X.case_src (k := 0) (by decide) hsbm.symm (by decide)
    rcases H with ⟨a, ha, hq, hc⟩ | ⟨d, hd, -, hc⟩ | ⟨a, ha, -, ⟨-, hc⟩ | ⟨-, hc⟩⟩
    · rcases hc with (h | h | h | h) | ⟨hqe, -⟩
      · rw [h] at hqk; exact absurd hqk (by decide)
      · exact ⟨q, a, ha, h, hq⟩
      · rw [h] at hqk; exact absurd hqk (by decide)
      · rw [h] at hqs; exact absurd hqs (by decide)
      · rw [hqe, he] at ha; cases ha
    · exfalso
      rcases hc with (h | h | h | h | h) | ⟨hqe, -⟩
      all_goals first
        | (rw [h] at hqk; exact absurd hqk (by decide))
        | (rw [hqe, he] at hd; cases hd)
    · exfalso; rw [hc] at hqk; exact absurd hqk (by decide)
    · exfalso; rw [hc] at hqk; exact absurd hqk (by decide)
  obtain ⟨hscw', hsc15⟩ := X.torch_compl ht3
  rw [hc3] at hsc15
  have hsc12 : cls w sel 4 (t3.step a3.dir) = 12 := by omega
  have hsce' : t3.step a3.dir ≠ e := fun h => hcle (by rw [← h]; exact hsc12)
  have hsc' : t3.step a3.dir = sc := by
    apply X.uniq _ _ _ hsce' hsce _ hsc
    rw [nodeOf_solid hscw', hsc12]
    rcases X.solid_cls hsce' hscw' with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
        ⟨h1, h2⟩ <;> rw [hsc12] at h1 <;> (try omega) <;> rw [h2]
  have h3 : Above t3 sb := by rw [ht3d]; exact above_down sb
  have h4 : Hang t3 sc := by rw [← hsc']; exact hang_attach t3 a3
  -- Step 6: lever `b` and `R(12)` power `S(12,12)` and `S(13,13)` in case 3.
  have dcb : sc ≠ sb := fun h => by rw [h, hsb] at hsc; cases hsc
  have ddb : sd ≠ sb := fun h => by rw [h, hsb] at hsd; cases hsd
  have dcd : sc ≠ sd := fun h => by rw [h, hsd] at hsc; cases hsc
  have R : ∀ s m, s ≠ sb → nodeOf w sel 4 s = some (.S m m) → m.testBit 3 = true →
      (∃ a, w lb = .switch a ∧ s = lb.step a.dir) ∨
        (∃ q d, q ≠ e ∧ w q = .repeater d ∧ cls w sel 4 q = 12 ∧ s = q.step4 d.opposite) := by
    intro s m hsb' hs hm
    rcases X.src3_solid he (nodeOf_eq_S hs).2.2.symm hm with ⟨a, ha, hs'⟩ | H |
        ⟨q, d, hqe, hq, hc, hqb, -⟩
    · exfalso; rw [hal] at ha; cases ha; exact hsb' (hs'.trans hsbla)
    · exact Or.inl H
    · rcases hc with hc | hc
      · exact absurd hc (B_noR10 nb q d hqe hq)
      · exact Or.inr ⟨q, d, hqe, hq, hc, hqb⟩
  obtain ⟨rc, dc, ab, hrce, hrc, hrcc, -, H6⟩ : ∃ rc dc ab, rc ≠ e ∧ w rc = .repeater dc ∧
      cls w sel 4 rc = 12 ∧ w lb = .switch ab ∧
      ((sc = lb.step ab.dir ∧ sd = rc.step4 dc.opposite) ∨
        (sd = lb.step ab.dir ∧ sc = rc.step4 dc.opposite)) := by
    rcases R sc 12 dcb hsc (by decide) with ⟨a1, ha1, hs1⟩ | ⟨q1, d1, hq1e, hq1, hc1, hs1⟩ <;>
      rcases R sd 13 ddb hsd (by decide) with ⟨a2, ha2, hs2⟩ | ⟨q2, d2, hq2e, hq2, hc2, hs2⟩
    · exfalso; rw [ha1] at ha2; cases ha2; exact dcd (hs1.trans hs2.symm)
    · exact ⟨q2, d2, a1, hq2e, hq2, hc2, ha1, Or.inl ⟨hs1, hs2⟩⟩
    · exact ⟨q1, d1, a2, hq1e, hq1, hc1, ha2, Or.inr ⟨hs2, hs1⟩⟩
    · exfalso
      have n1 := nodeOf_repeater (sel := sel) (N := 4) hq1 (by rw [hc1]; decide)
      have n2 := nodeOf_repeater (sel := sel) (N := 4) hq2 (by rw [hc2]; decide)
      rw [hc1] at n1
      rw [hc2] at n2
      have := X.uniq _ _ _ hq1e hq2e n1 n2
      subst this
      rw [hq1] at hq2
      cases hq2
      exact dcd (hs1.trans hs2.symm)
  have B6 : rc.step4 dc = lb ∨ rc.step4 dc = sc := by
    obtain ⟨hna, hrep, hcls⟩ := rep_back X.settled hrc (by rw [hrcc]; decide)
    rw [hrcc] at hcls
    have hbe : rc.step4 dc ≠ e := fun h => hcle (by rw [← h]; exact hcls)
    cases hb : w (rc.step4 dc) with
    | air => exact absurd hb hna
    | solid =>
      right
      apply X.uniq _ _ _ hbe hsce _ hsc
      rw [nodeOf_solid hb, hcls]
      rcases X.solid_cls hbe hb with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
          ⟨h1, h2⟩ <;> rw [hcls] at h1 <;> (try omega) <;> rw [h2]
    | dust => exfalso; have := X.dust_cls hbe hb (by rw [hcls]; decide); omega
    | torch a => exfalso; have := X.torch_cls hbe hb (by rw [hcls]; decide); omega
    | repeater d' =>
      exfalso
      have := hrep d' hb
      subst this
      have n1 := nodeOf_repeater (sel := sel) (N := 4) hb (by rw [hcls]; decide)
      have n2 := nodeOf_repeater (sel := sel) (N := 4) hrc (by rw [hrcc]; decide)
      rw [hcls] at n1
      rw [hrcc] at n2
      exact step4_ne rc _ (X.uniq _ _ _ hbe hrce n1 n2)
    | switch a =>
      left
      rcases X.levers _ a hb with h | h
      · exfalso; rw [h, X.cla] at hcls; omega
      · exact h
  have h6 : (Hang lb sc ∧ Rep rc (rc.step4 dc) sd) ∨ (Hang lb sd ∧ Rep rc (rc.step4 dc) sc) := by
    rcases H6 with ⟨e1, e2⟩ | ⟨e1, e2⟩
    · left; rw [e1, e2]; exact ⟨hang_attach lb ab, rep_geom rc dc⟩
    · right; rw [e1, e2]; exact ⟨hang_attach lb ab, rep_geom rc dc⟩
  have h8 : Same (rc.step4 dc) lb ∨ Same (rc.step4 dc) sc :=
    B6.elim (fun h => Or.inl (same_of_eq h)) (fun h => Or.inr (same_of_eq h))
  -- Step 7: the heights put `~b` next to `D(10)`, which it would light in case 0.
  obtain ⟨e', he'⟩ := adj_exists (g_b6 hy h1 h2 h3 h4 h6 h8 hl hla)
  have hlit : (sel 0).lit t3 = true := by
    have : (cls w sel 4 t3).testBit 0 = true := by rw [hc3]; decide
    rwa [cls_testBit (by decide), onSt_torch ht3] at this
  have hne : e'.opposite ≠ a3.dir := by
    intro h
    have hs := X.supp.torch t3 a3 ht3
    rw [← h, ← he', Geo.step_opposite, hdaw] at hs
    cases hs
  exact da_off 0 (by decide) (by decide)
    (Local.dust_lit_of_torch_adj (X.settled 0 (by decide)) hdaw e' (by rw [he']; exact ht3)
      (by rw [he']; exact hlit) hne)

end GroupB

/-! ## Group A: geometry of one input's half -/

theorem step4_two_ne (q : Pos) (d : Dir4) : (q.step4 d).step4 d ≠ q := by
  obtain ⟨x, y, z⟩ := q
  cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6] <;> omega

theorem rep_chain3 {q s : Pos} {d : Dir4} (h2 : s = (q.step4 d).step4 d)
    (h3 : s = q.step4 d.opposite) : False := by
  obtain ⟨x, y, z⟩ := q
  subst h2
  cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6, Dir4.opposite] at h3 <;> omega

theorem beside_symm {p q : Pos} (h : Beside p q) : Beside q p := by
  obtain ⟨hz, hu⟩ := h
  refine ⟨hz.symm, ?_⟩
  unfold HU at *
  omega

/--
**One input's half with a spare repeater.** The two blocks `s1` (lower) and `s2` of one input's
strong class get their case-3 power from the lever `l` or from class repeaters (`RepC`, at most
two cells, each reading `l`, `s1` or another one facing the same way). Then one lever and one
repeater serve them as in G3 (`xor_forced`'s `h5`, `h7`): two repeaters in a row from the lever
die by `hchain`, every other placement by heights.
-/
theorem half {l s1 s2 : Pos} {a : Attach} {RepC : Pos → Dir4 → Prop}
    (hz : s1.z + 1 ≤ s2.z)
    (hchain : ∀ r1 r2, Above s1 l → Rep r1 l r2 → Rep r2 r1 s2 → False)
    (hdir : ∀ q d d', RepC q d → RepC q d' → d = d')
    (htwo : ∀ q1 q2 q3 d1 d2 d3, RepC q1 d1 → RepC q2 d2 → RepC q3 d3 → q1 ≠ q2 → q1 ≠ q3 →
      q2 ≠ q3 → False)
    (hback : ∀ q d, RepC q d → q.step4 d = l ∨ q.step4 d = s1 ∨ RepC (q.step4 d) d)
    (hns : ∀ q d, RepC q d → q ≠ s1 ∧ q ≠ s2) (h12 : s1 ≠ s2)
    (hs1 : s1 = l.step a.dir ∨ ∃ q d, RepC q d ∧ s1 = q.step4 d.opposite)
    (hs2 : s2 = l.step a.dir ∨ ∃ q d, RepC q d ∧ s2 = q.step4 d.opposite) :
    ∃ q d, RepC q d ∧ ((Hang l s1 ∧ Rep q (q.step4 d) s2) ∨ (Hang l s2 ∧ Rep q (q.step4 d) s1)) ∧
      (q.step4 d = l ∨ q.step4 d = s1) := by
  have hang : ∀ {s}, s = l.step a.dir → Hang l s := fun h => h ▸ hang_attach l a
  have rep : ∀ {q d s}, s = q.step4 d.opposite → Rep q (q.step4 d) s := fun h => h ▸ rep_geom _ _
  have repb : ∀ q d, Rep (q.step4 d) ((q.step4 d).step4 d) q := fun q d => by
    have := rep_geom (q.step4 d) d
    rwa [Local.step4_step4_opposite] at this
  rcases hs1 with h1 | ⟨q, d, hq, h1⟩ <;> rcases hs2 with h2 | ⟨q', d', hq', h2⟩
  · exact absurd (h1.trans h2.symm) h12
  · rcases hback q' d' hq' with hb | hb | hb
    · exact ⟨q', d', hq', Or.inl ⟨hang h1, rep h2⟩, Or.inl hb⟩
    · exact ⟨q', d', hq', Or.inl ⟨hang h1, rep h2⟩, Or.inr hb⟩
    · exfalso
      have r2 : Rep q' (q'.step4 d') s2 := rep h2
      have r1g := repb q' d'
      rcases hback _ _ hb with hb' | hb' | hb'
      · rw [hb'] at r1g
        rcases hang h1 with hA | hB
        · exact hchain _ _ hA r1g r2
        · have := r1g.z; have := r2.z; have := hB.1; omega
      · rw [hb'] at r1g
        have := r1g.z; have := r2.z; omega
      · exact htwo _ _ _ _ _ _ hq' hb hb' (step4_ne q' d').symm (step4_two_ne q' d').symm
          (step4_ne _ d').symm
  · rcases hback q d hq with hb | hb | hb
    · exact ⟨q, d, hq, Or.inr ⟨hang h2, rep h1⟩, Or.inl hb⟩
    · exfalso; rw [h1] at hb; exact Slack.step4_ne_opposite q d hb
    · exfalso
      have r1 : Rep q (q.step4 d) s1 := rep h1
      have r1g := repb q d
      rcases hback _ _ hb with hb' | hb' | hb'
      · rw [hb'] at r1g
        have := r1g.z; have := r1.z; have := (hang h2).z; omega
      · exact rep_chain3 hb'.symm h1
      · exact htwo _ _ _ _ _ _ hq hb hb' (step4_ne q d).symm (step4_two_ne q d).symm
          (step4_ne _ d).symm
  · exfalso
    have hqq : q ≠ q' := fun h => by
      subst h
      have := hdir _ _ _ hq hq'
      subst this
      exact h12 (h1.trans h2.symm)
    have r1 : Rep q (q.step4 d) s1 := rep h1
    have r2 : Rep q' (q'.step4 d') s2 := rep h2
    rcases hback q d hq with hb | hb | hb
    · rcases hback q' d' hq' with hb2 | hb2 | hb2
      · rw [hb] at r1; rw [hb2] at r2
        have := r1.z; have := r2.z; omega
      · rw [hb2] at r2
        have := r2.z; omega
      · by_cases hqb : q'.step4 d' = q
        · rw [hqb] at hb2
          have := hdir _ _ _ hq hb2
          subst this
          have h' : q.step4 d.opposite = q' := by rw [← hqb]; exact Local.step4_step4_opposite q' d
          exact (hns q' _ hq').1 (by rw [h1, h'])
        · exact htwo _ _ _ _ _ _ hq hq' hb2 hqq (Ne.symm hqb) (step4_ne q' d').symm
    · rw [h1] at hb; exact Slack.step4_ne_opposite q d hb
    · by_cases hqb : q.step4 d = q'
      · rw [hqb] at hb
        have := hdir _ _ _ hq' hb
        subst this
        have h' : q'.step4 d'.opposite = q := by rw [← hqb]; exact Local.step4_step4_opposite q d'
        exact (hns q _ hq).2 (by rw [h2, h'])
      · exact htwo _ _ _ _ _ _ hq hq' hb hqq (step4_ne q d).symm (Ne.symm hqb)

/-- The same with a single class repeater cell: no heights needed (G3's `pair` and `back`). -/
theorem half1 {l s1 s2 : Pos} {a : Attach} {RepC : Pos → Dir4 → Prop}
    (hone : ∀ q q' d d', RepC q d → RepC q' d' → q = q' ∧ d = d')
    (hback : ∀ q d, RepC q d → q.step4 d = l ∨ q.step4 d = s1 ∨ RepC (q.step4 d) d)
    (h12 : s1 ≠ s2)
    (hs1 : s1 = l.step a.dir ∨ ∃ q d, RepC q d ∧ s1 = q.step4 d.opposite)
    (hs2 : s2 = l.step a.dir ∨ ∃ q d, RepC q d ∧ s2 = q.step4 d.opposite) :
    ∃ q d, RepC q d ∧ ((Hang l s1 ∧ Rep q (q.step4 d) s2) ∨ (Hang l s2 ∧ Rep q (q.step4 d) s1)) ∧
      (q.step4 d = l ∨ q.step4 d = s1) := by
  have hang : ∀ {s}, s = l.step a.dir → Hang l s := fun h => h ▸ hang_attach l a
  have rep : ∀ {q d s}, s = q.step4 d.opposite → Rep q (q.step4 d) s := fun h => h ▸ rep_geom _ _
  rcases hs1 with h1 | ⟨q, d, hq, h1⟩ <;> rcases hs2 with h2 | ⟨q', d', hq', h2⟩
  · exact absurd (h1.trans h2.symm) h12
  · rcases hback q' d' hq' with hb | hb | hb
    · exact ⟨q', d', hq', Or.inl ⟨hang h1, rep h2⟩, Or.inl hb⟩
    · exact ⟨q', d', hq', Or.inl ⟨hang h1, rep h2⟩, Or.inr hb⟩
    · exact absurd (hone _ _ _ _ hb hq').1 (step4_ne q' d')
  · rcases hback q d hq with hb | hb | hb
    · exact ⟨q, d, hq, Or.inr ⟨hang h2, rep h1⟩, Or.inl hb⟩
    · exfalso; rw [h1] at hb; exact Slack.step4_ne_opposite q d hb
    · exact absurd (hone _ _ _ _ hb hq).1 (step4_ne q d)
  · exfalso
    obtain ⟨rfl, rfl⟩ := hone _ _ _ _ hq hq'
    exact h12 (h1.trans h2.symm)

/-- No tight layout over `xorNodesC ++ [x]` with `S(13,13)`, `S(11,11)` (track G5a proves this for
`x = R(5)` and `x = R(3)`; here it is a hypothesis). -/
def TightFreeC (x : Node) : Prop :=
  ∀ (w : World) (sel : Nat → State) (enc : Nat → Pos → Bool) (la lb : Pos), Support w →
    (∀ k, k < 4 → Settled w (sel k) (enc k)) → (∃ a, w la = .switch a) →
    (∃ a, w lb = .switch a) → (∀ p a, w p = .switch a → p = la ∨ p = lb) →
    cls w sel 4 la = 10 → cls w sel 4 lb = 12 →
    (∀ c y, nodeOf w sel 4 c = some y → y ∈ xorNodesC ++ [x]) →
    (∀ c c' y, nodeOf w sel 4 c = some y → nodeOf w sel 4 c' = some y → c = c') →
    (∃ c, nodeOf w sel 4 c = some (.S 13 13)) → (∃ c, nodeOf w sel 4 c = some (.S 11 11)) → False

namespace Slack

variable {L : List Node} {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
  {la lb e : Pos}

/-- A block powered in case 3 but not strongly has lit dust on top or beside it. -/
theorem weak_src3 (X : Slack L w sel enc la lb e) {b : Pos} (hb : w b = .solid)
    (hp : (cls w sel 4 b).testBit 3 = true) (hs : (smask w sel 4 b).testBit 3 = false) :
    ∃ c, w c = .dust ∧ (sel 3).level c > 0 := by
  have _ := X
  rw [cls_testBit (by decide), onSt_solid hb] at hp
  rw [smask_testBit (by decide)] at hs
  simp only [blockPowered, hs, Bool.false_or] at hp
  unfold dustPowered at hp
  simp only [hb, Block.isSolid, Bool.true_and, Bool.or_eq_true, Bool.and_eq_true,
    decide_eq_true_eq, List.any_eq_true] at hp
  rcases hp with ⟨hd, hl⟩ | ⟨d, -, hpt, hl⟩
  · exact ⟨_, isDust_iff.1 hd, hl⟩
  · refine ⟨_, ?_, hl⟩
    unfold points at hpt
    simp only [Bool.and_eq_true] at hpt
    exact isDust_iff.1 hpt.1

/-- **The window (G4).** Dust `x` on top of the block a wall torch `t` hangs on is beside the
block `S` on top of `t`; if `S` is strongly powered in case 0, so is the dust lit. -/
theorem window (X : Slack L w sel enc la lb e) {x t S : Pos} {a0 : Attach} (hx : w x = .dust)
    (hx0 : (cls w sel 4 x).testBit 0 = false) (ht : w t = .torch a0)
    (hA : Above (t.step a0.dir) x) (htS : Above t S) (hSw : w S = .solid)
    (hS0 : (smask w sel 4 S).testBit 0 = true) : False := by
  have hB : Beside t (t.step a0.dir) :=
    beside_of_hang (hang_attach t a0) hA (diff_of_block_ne (w := w) (by rw [ht, hx]; simp))
  obtain ⟨e', he'⟩ := adj_up hB hA htS
  have hp : strongPowered w (sel 0) (x.step e') = true := by
    rw [he', ← smask_testBit (N := 4) (by decide)]; exact hS0
  have := Local.dust_lit_of_strong_adj (X.settled 0 (by decide)) hx e' (by rw [he']; exact hSw) hp
  rw [← cls_testBit (N := 4) (sel := sel) (show (0 : Nat) < 4 by decide), hx0] at this
  cases this

end Slack

section GroupA

variable {L : List Node} {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
  {la lb e : Pos}

/-- In group A no dust other than `e` is lit in case 3 (there is no `D(10)`). -/
theorem A_dust3 (X : Slack L w sel enc la lb e)
    (na : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorNodes) {c : Pos} (hce : c ≠ e)
    (hc : w c = .dust) (hl : (sel 3).level c > 0) : False := by
  have hbit : (cls w sel 4 c).testBit 3 = true := by
    rw [cls_testBit (by decide), onSt_dust hc]; simpa using hl
  have h0 := ne_zero_of_bit hbit
  rcases X.dust_cls hce hc h0 with h | h
  · rw [h] at hbit; exact absurd hbit (by decide)
  · have := na c _ hce (nodeOf_dust hc h0)
    rw [h] at this
    exact absurd this (by decide)

/-- **Pigeonhole (A).** A spare block is not powered in case 3: strongly, the four blocks
`S(10,10)`, `S(11,11)`, `S(12,12)`, `S(13,13)` use up lever `a`, lever `b`, `R(10)`, `R(12)`;
weakly, no dust is lit in case 3. -/
theorem A_he3 (X : Slack L w sel enc la lb e)
    (na : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorNodes)
    {sa sb sc sd : Pos} (hsae : sa ≠ e) (hsa : nodeOf w sel 4 sa = some (.S 10 10))
    (hsbe : sb ≠ e) (hsb : nodeOf w sel 4 sb = some (.S 11 11))
    (hsce : sc ≠ e) (hsc : nodeOf w sel 4 sc = some (.S 12 12))
    (hsde : sd ≠ e) (hsd : nodeOf w sel 4 sd = some (.S 13 13)) :
    w e = .solid → (cls w sel 4 e).testBit 3 = false := by
  intro he
  have hs3 : (smask w sel 4 e).testBit 3 = false := by
    cases h3 : (smask w sel 4 e).testBit 3
    · rfl
    exfalso
    obtain ⟨T, hT4, -, hT⟩ := X.src3_list he
    have d1 : sa ≠ sb := fun h => by rw [h, hsb] at hsa; cases hsa
    have d2 : sa ≠ sc := fun h => by rw [h, hsc] at hsa; cases hsa
    have d3 : sa ≠ sd := fun h => by rw [h, hsd] at hsa; cases hsa
    have d4 : sb ≠ sc := fun h => by rw [h, hsc] at hsb; cases hsb
    have d5 : sb ≠ sd := fun h => by rw [h, hsd] at hsb; cases hsb
    have d6 : sc ≠ sd := fun h => by rw [h, hsd] at hsc; cases hsc
    have hnd : [sa, sb, sc, sd, e].Nodup := by simp [d1, d2, d3, d4, d5, d6, hsae, hsbe, hsce, hsde]
    have bit : ∀ {c m}, nodeOf w sel 4 c = some (.S m m) → m.testBit 3 = true →
        (smask w sel 4 c).testBit 3 = true := fun hc hm => by
      rw [← (nodeOf_eq_S hc).2.2]; exact hm
    have hsub : [sa, sb, sc, sd, e] ⊆ T := by
      intro c hc
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl | rfl
      · exact hT _ (bit hsa (by decide))
      · exact hT _ (bit hsb (by decide))
      · exact hT _ (bit hsc (by decide))
      · exact hT _ (bit hsd (by decide))
      · exact hT _ h3
    have := ClassNetwork.length_le_of_nodup_subset _ _ hnd hsub
    simp at this
    omega
  cases hc : (cls w sel 4 e).testBit 3
  · rfl
  exfalso
  obtain ⟨c, hcd, hcl⟩ := X.weak_src3 he hc hs3
  exact A_dust3 X na (fun h => by rw [h, he] at hcd; cases hcd) hcd hcl

/--
**What a class repeater reads (A).** A repeater of class `10` (or `12`) reads lever `a` (`b`),
the `S(10,10)` (`S(12,12)`) cell `s1`, or another such repeater facing the same way. A spare
block cannot have the class (`he3`); spare dust would stand on `s1` and be lit through the
window of the torch hanging on `s1`.
-/
theorem A_back (X : Slack L w sel enc la lb e)
    (na : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorNodes)
    (he3 : w e = .solid → (cls w sel 4 e).testBit 3 = false) {c : Nat} {l s1 : Pos}
    (hcl : (c = 10 ∧ l = la) ∨ (c = 12 ∧ l = lb)) (hs1e : s1 ≠ e)
    (hs1 : nodeOf w sel 4 s1 = some (.S c c)) {t S : Pos} {a0 : Attach} (ht : w t = .torch a0)
    (hts : t.step a0.dir = s1) (htS : Above t S) (hSw : w S = .solid)
    (hS0 : (smask w sel 4 S).testBit 0 = true) {q : Pos} {d : Dir4} (hq : w q = .repeater d)
    (hqc : cls w sel 4 q = c) :
    q.step4 d = l ∨ q.step4 d = s1 ∨ (w (q.step4 d) = .repeater d ∧ cls w sel 4 (q.step4 d) = c) := by
  have hc0 : c ≠ 0 := by rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  have hc3 : c.testBit 3 = true := by rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  obtain ⟨hna, hrep, hcls⟩ := rep_back X.settled hq (by rw [hqc]; exact hc0)
  rw [hqc] at hcls
  cases hb : w (q.step4 d) with
  | air => exact absurd hb hna
  | solid =>
    right; left
    have hbe : q.step4 d ≠ e := fun h => by
      have := he3 (h ▸ hb)
      rw [← h, hcls, hc3] at this
      cases this
    apply X.uniq _ _ _ hbe hs1e _ hs1
    have hn := na _ _ hbe (nodeOf_solid hb)
    rw [nodeOf_solid hb, hcls]
    rw [hcls] at hn
    rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> simp [xorNodes] at hn <;> rw [hn]
  | dust =>
    exfalso
    by_cases hbe : q.step4 d = e
    · -- the spare dust stands on `s1`
      rw [hbe] at hb hcls
      have hZw : w (e.step .down) = .solid := isSolid_iff.1 (X.supp.dust e hb)
      have hZe : e.step .down ≠ e := step_ne_self e .down
      have hlit : ∀ k, k < 4 → c.testBit k = true → (cls w sel 4 (e.step .down)).testBit k = true := by
        intro k hk h
        rw [← hcls, cls_testBit hk] at h
        rw [cls_testBit hk, onSt_solid hZw]
        rw [onSt_dust hb] at h
        exact block_of_dust hZw (feeds_dust_down hb) (by simpa using h)
      have hstr : (smask w sel 4 (e.step .down)).testBit 0 = true → False := by
        intro h
        rw [smask_testBit (by decide)] at h
        have := Supp.dust_on_strong (X.settled 0 (by decide)) hb hZw h
        rw [← cls_testBit (N := 4) (sel := sel) (show (0 : Nat) < 4 by decide), hcls] at this
        rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> exact absurd this (by decide)
      have hZ : e.step .down = s1 := by
        apply X.uniq _ _ _ hZe hs1e _ hs1
        have hn := na _ _ hZe (nodeOf_solid hZw)
        rw [nodeOf_solid hZw]
        rcases X.solid_cls hZe hZw with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
            ⟨h1, h2⟩ <;> rw [h1, h2] <;> rw [h1, h2] at hn <;> rw [h2] at hstr <;>
          rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩
        all_goals first
          | rfl
          | exact absurd hn (by decide)
          | exact absurd (hstr (by decide)) id
          | (have := hlit 3 (by decide) (by decide); rw [h1] at this;
              exact absurd this (by decide))
          | (have := hlit 1 (by decide) (by decide); rw [h1] at this;
              exact absurd this (by decide))
          | (have := hlit 2 (by decide) (by decide); rw [h1] at this;
              exact absurd this (by decide))
      have hA : Above (t.step a0.dir) e := by rw [hts, ← hZ]; exact above_down e
      exact X.window hb (by rw [hcls]; rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide) ht hA htS
        hSw hS0
    · have h0 : cls w sel 4 (q.step4 d) ≠ 0 := by rw [hcls]; exact hc0
      have hn := na _ _ hbe (nodeOf_dust hb h0)
      rcases X.dust_cls hbe hb h0 with h | h <;> rw [h] at hcls hn
      · rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> exact absurd hcls (by decide)
      · exact absurd hn (by decide)
  | torch a =>
    exfalso
    have := X.torch_cls_any hb (by rw [hcls]; exact hc0)
    rw [hcls] at this
    rcases hcl with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> omega
  | repeater d' =>
    right; right
    have := hrep d' hb
    subst this
    exact ⟨rfl, hcls⟩
  | switch a =>
    left
    rcases X.levers _ a hb with h | h <;> rw [h] at hcls ⊢
    · rcases hcl with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rfl
      · rw [X.cla] at hcls; exact absurd hcls (by decide)
    · rcases hcl with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rw [X.clb] at hcls; exact absurd hcls (by decide)
      · rfl

/-- A spare repeater of class `11` (`13`) driving `S(11,11)` (`S(13,13)`) would read that block. -/
theorem A_self_rep (X : Slack L w sel enc la lb e)
    (na : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorNodes) {q b : Pos} {d : Dir4} {m : Nat}
    (hq : w q = .repeater d) (hqc : cls w sel 4 q = m) (hm : m = 11 ∨ m = 13)
    (hb : nodeOf w sel 4 b = some (.S m m)) (hbe : b ≠ e) (hqb : b = q.step4 d.opposite)
    (hbk : q.step4 d ≠ e) : False := by
  have hm0 : m ≠ 0 := by omega
  obtain ⟨hna, -, hcls⟩ := rep_back X.settled hq (by rw [hqc]; exact hm0)
  rw [hqc] at hcls
  cases hk : w (q.step4 d) with
  | air => exact hna hk
  | solid =>
    have hn := na _ _ hbk (nodeOf_solid hk)
    have hs : smask w sel 4 (q.step4 d) = m := by
      rw [hcls] at hn; rcases hm with rfl | rfl <;> simp [xorNodes] at hn <;> exact hn
    have := X.uniq _ _ _ hbk hbe (by rw [nodeOf_solid hk, hcls, hs]) hb
    rw [hqb] at this
    exact Slack.step4_ne_opposite q d this
  | dust => have := X.dust_cls hbk hk (by rw [hcls]; exact hm0); omega
  | torch a => have := X.torch_cls hbk hk (by rw [hcls]; exact hm0); omega
  | repeater d' => have := X.rep_cls hbk hk (by rw [hcls]; exact hm0); omega
  | switch a =>
    rcases X.levers _ a hk with h' | h'
    · rw [h', X.cla] at hcls; omega
    · rw [h', X.clb] at hcls; omega

/-- The spare cell as a torch repeater `R(5)` or `R(3)` makes the layout tight (G5a's sets). -/
theorem A_tight (X : Slack L w sel enc la lb e) (hA : ∀ x ∈ L, x ∈ xorNodes) {x : Node}
    (hx : nodeOf w sel 4 e = some x) (hxr : x = .R 5 ∨ x = .R 3) (HT : TightFreeC x)
    (hsd : ∃ c, nodeOf w sel 4 c = some (.S 13 13))
    (hsb : ∃ c, nodeOf w sel 4 c = some (.S 11 11)) : False := by
  have hxL : x ∉ L := fun h => by
    have := hA _ h
    rcases hxr with rfl | rfl <;> exact absurd this (by decide)
  obtain ⟨hn, hu⟩ := X.tight_of_e hx hxL
  refine HT w sel enc la lb X.supp X.settled X.la_sw X.lb_sw X.levers X.cla X.clb
    (fun c y hc => ?_) hu hsd hsb
  rcases hn c y hc with h | h
  · exact List.mem_append_left _ (xorNodes_sub_C _ (hA _ h))
  · rw [h]; exact List.mem_append_right _ (by simp)

/-- **The torches under `S(13,13)` and `S(11,11)` (A).** Case 0 of `S(13,13)` (`S(11,11)`) comes
from a torch of class `5` (`3`) below it: a spare `T(9)` dies by `t9_false`, a spare `R(5)`
(`R(3)`) is G5a's tight set, a spare `R(13)` (`R(11)`) would read its own block. -/
theorem A_torch_under (X : Slack L w sel enc la lb e) (hA : ∀ x ∈ L, x ∈ xorNodes) {b : Pos}
    (ht9 : ∀ a0, w e = .torch a0 → cls w sel 4 e = 9 → e.step .up = b → False)
    {m t : Nat} {x : Node} (hmt : (m = 13 ∧ t = 5 ∧ x = .R 5) ∨ (m = 11 ∧ t = 3 ∧ x = .R 3))
    (hbe : b ≠ e) (hb : nodeOf w sel 4 b = some (.S m m)) (HT : TightFreeC x)
    (hsd : ∃ c, nodeOf w sel 4 c = some (.S 13 13))
    (hsb : ∃ c, nodeOf w sel 4 c = some (.S 11 11)) :
    ∃ q a, w q = .torch a ∧ cls w sel 4 q = t ∧ q = b.step .down := by
  have na : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorNodes :=
    fun c x h hc => hA _ (X.nodes c x h hc)
  obtain ⟨-, -, hm⟩ := nodeOf_eq_S hb
  have hb0 : m.testBit 0 = true := by rcases hmt with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  obtain ⟨q, hqk, hqs, H⟩ := X.case_src (k := 0) (by decide) hm.symm hb0
  rcases H with ⟨a, ha, hq, hc⟩ | ⟨d, hd, hqf, hc⟩ | ⟨a, ha, -, ⟨-, hc⟩ | ⟨-, hc⟩⟩
  · rcases hc with (h | h | h | h) | ⟨hqe, h9⟩
    · rw [h] at hqk; exact absurd hqk (by decide)
    · rcases hmt with ⟨rfl, rfl, -⟩ | ⟨rfl, rfl, -⟩
      · rw [h] at hqs; exact absurd hqs (by decide)
      · exact ⟨q, a, ha, h, hq⟩
    · rw [h] at hqk; exact absurd hqk (by decide)
    · rcases hmt with ⟨rfl, rfl, -⟩ | ⟨rfl, rfl, -⟩
      · exact ⟨q, a, ha, h, hq⟩
      · rw [h] at hqs; exact absurd hqs (by decide)
    · exfalso
      rw [hqe] at ha h9 hq
      exact ht9 a ha h9 (by rw [hq]; exact Geo.step_down_up b)
  · exfalso
    have hrc : ∀ {r : Nat}, (r = 5 ∨ r = 3) → q = e → cls w sel 4 q = r → TightFreeC (.R r) →
        False := fun hr hqe h HT' => by
      rw [hqe] at hd h
      exact A_tight X hA (by rw [nodeOf_repeater (sel := sel) (N := 4) hd (by rw [h]; omega), h])
        (by rcases hr with rfl | rfl <;> simp) HT' hsd hsb
    rcases hc with (h | h | h | h | h) | ⟨hqe, h | h | h | h⟩
    · rw [h] at hqk; exact absurd hqk (by decide)
    · rw [h] at hqk; exact absurd hqk (by decide)
    · rw [h] at hqk; exact absurd hqk (by decide)
    · rw [h] at hqk; exact absurd hqk (by decide)
    · rw [h] at hqk; exact absurd hqk (by decide)
    · rcases hmt with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · rw [h] at hqs; exact absurd hqs (by decide)
      · exact hrc (Or.inr rfl) hqe h HT
    · rcases hmt with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact hrc (Or.inl rfl) hqe h HT
      · rw [h] at hqs; exact absurd hqs (by decide)
    · have hbk : q.step4 d ≠ e := fun h' => step4_ne q d (h'.trans hqe.symm)
      rcases hmt with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · rw [h] at hqs; exact absurd hqs (by decide)
      · exact A_self_rep X na hd h (Or.inl rfl) hb hbe hqf hbk
    · have hbk : q.step4 d ≠ e := fun h' => step4_ne q d (h'.trans hqe.symm)
      rcases hmt with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact A_self_rep X na hd h (Or.inr rfl) hb hbe hqf hbk
      · rw [h] at hqs; exact absurd hqs (by decide)
  · exfalso; rw [hc] at hqk; exact absurd hqk (by decide)
  · exfalso; rw [hc] at hqk; exact absurd hqk (by decide)

/-- **Case-3 sources (A).** `S(10,10)` and `S(11,11)` are driven by lever `a` or a class-`10`
repeater (possibly the spare cell), `S(12,12)` and `S(13,13)` by lever `b` or a class-`12`
repeater. -/
theorem A_src3 (X : Slack L w sel enc la lb e)
    (na : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorNodes)
    {b : Pos} {m c : Nat} {l : Pos}
    (ht9 : ∀ a0, w e = .torch a0 → cls w sel 4 e = 9 → e.step .up = b → (m = 11 ∨ m = 13) → False)
    (hml : ((m = 10 ∨ m = 11) ∧ c = 10 ∧ l = la) ∨ ((m = 12 ∨ m = 13) ∧ c = 12 ∧ l = lb))
    (hbe : b ≠ e) (hb : nodeOf w sel 4 b = some (.S m m)) :
    (∃ a, w l = .switch a ∧ b = l.step a.dir) ∨
      (∃ q d, w q = .repeater d ∧ cls w sel 4 q = c ∧ b = q.step4 d.opposite) := by
  obtain ⟨-, -, hm⟩ := nodeOf_eq_S hb
  have hb3 : m.testBit 3 = true := by rcases hml with ⟨rfl | rfl, -⟩ | ⟨rfl | rfl, -⟩ <;> decide
  obtain ⟨q, hqk, hqs, H⟩ := X.case_src (k := 3) (by decide) hm.symm hb3
  rcases H with ⟨a, ha, hq, hc⟩ | ⟨d, hd, hqf, hc⟩ | ⟨a, ha, hqb, ⟨hql, hc⟩ | ⟨hql, hc⟩⟩
  · exfalso
    rcases hc with (h | h | h | h) | ⟨hqe, h9⟩
    all_goals first
      | (rw [h] at hqk; exact absurd hqk (by decide))
      | skip
    rw [hqe] at ha h9 hq hqs
    rw [h9] at hqs
    rcases hml with ⟨rfl | rfl, -⟩ | ⟨rfl | rfl, -⟩
    · exact absurd hqs (by decide)
    · exact ht9 a ha h9 (by rw [hq]; exact Geo.step_down_up b) (Or.inl rfl)
    · exact absurd hqs (by decide)
    · exact ht9 a ha h9 (by rw [hq]; exact Geo.step_down_up b) (Or.inr rfl)
  · rcases hc with (h | h | h | h | h) | ⟨hqe, h | h | h | h⟩
    · rcases hml with ⟨hm' | hm', rfl, -⟩ | ⟨hm' | hm', rfl, -⟩ <;> subst hm' <;>
        first
        | exact Or.inr ⟨q, d, hd, h, hqf⟩
        | (rw [h] at hqs; exact absurd hqs (by decide))
    · rcases hml with ⟨hm' | hm', rfl, -⟩ | ⟨hm' | hm', rfl, -⟩ <;> subst hm' <;>
        first
        | exact Or.inr ⟨q, d, hd, h, hqf⟩
        | (rw [h] at hqs; exact absurd hqs (by decide))
    all_goals first
      | (rw [h] at hqk; exact absurd hqk (by decide))
      | skip
    · exfalso
      have hbk : q.step4 d ≠ e := fun h' => step4_ne q d (h'.trans hqe.symm)
      rcases hml with ⟨hm' | hm', rfl, -⟩ | ⟨hm' | hm', rfl, -⟩ <;> subst hm' <;>
        first
        | (rw [h] at hqs; exact absurd hqs (by decide))
        | exact A_self_rep X na hd h (by decide) hb hbe hqf hbk
    · exfalso
      have hbk : q.step4 d ≠ e := fun h' => step4_ne q d (h'.trans hqe.symm)
      rcases hml with ⟨hm' | hm', rfl, -⟩ | ⟨hm' | hm', rfl, -⟩ <;> subst hm' <;>
        first
        | (rw [h] at hqs; exact absurd hqs (by decide))
        | exact A_self_rep X na hd h (by decide) hb hbe hqf hbk
  · rw [hql] at ha hqb
    rw [hc] at hqs
    rcases hml with ⟨hm' | hm', rfl, rfl⟩ | ⟨hm' | hm', rfl, rfl⟩ <;> subst hm' <;>
      first
      | exact Or.inl ⟨a, ha, hqb⟩
      | exact absurd hqs (by decide)
  · rw [hql] at ha hqb
    rw [hc] at hqs
    rcases hml with ⟨hm' | hm', rfl, rfl⟩ | ⟨hm' | hm', rfl, rfl⟩ <;> subst hm' <;>
      first
      | exact Or.inl ⟨a, ha, hqb⟩
      | exact absurd hqs (by decide)

set_option maxHeartbeats 2000000 in
/--
**Group A: no 16-block layout.** Levers `a` (`0xa`), `b` (`0xc`), one spare cell `e`, every other
cell carrying one node of `L ⊆ xorNodes` (at most one cell each), with `S(13,13)`, `S(11,11)`,
`S(12,12)`, `S(10,10)`, `S(6,6)` in `L`: impossible, given G5a's theorems for the tight sets with
`R(5)` and `R(3)` (`H5`, `H3`).
-/
theorem xorA_slack_false (X : Slack L w sel enc la lb e) (hA : ∀ x ∈ L, x ∈ xorNodes)
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.S 10 10 ∈ L) (h6 : Node.S 6 6 ∈ L)
    (H5 : TightFreeC (.R 5)) (H3 : TightFreeC (.R 3)) : False := by
  have na : ∀ c x, c ≠ e → nodeOf w sel 4 c = some x → x ∈ xorNodes :=
    fun c x h hc => hA _ (X.nodes c x h hc)
  obtain ⟨sd, hsde, hsd⟩ := X.get h13
  obtain ⟨sb, hsbe, hsb⟩ := X.get h11
  obtain ⟨sc, hsce, hsc⟩ := X.get h12
  obtain ⟨sa, hsae, hsa⟩ := X.get h10
  obtain ⟨s6, hs6e, hs6⟩ := X.get h6
  have hsaw := (nodeOf_eq_S hsa).1
  have hsbw := (nodeOf_eq_S hsb).1
  have hscw := (nodeOf_eq_S hsc).1
  have hsdw := (nodeOf_eq_S hsd).1
  have he3 := A_he3 X na hsae hsa hsbe hsb hsce hsc hsde hsd
  have ht9 : ∀ a0, w e = .torch a0 → cls w sel 4 e = 9 →
      (e.step .up = sd ∨ e.step .up = sb) → False :=
    fun a0 h h9 hX => X.t9_false h h9 hs6e hs6 hsde hsd hsbe hsb hX
  have esd : ∃ c, nodeOf w sel 4 c = some (.S 13 13) := ⟨sd, hsd⟩
  have esb : ∃ c, nodeOf w sel 4 c = some (.S 11 11) := ⟨sb, hsb⟩
  -- Step 1: the torches `~a`, `~b` under `S(13,13)`, `S(11,11)` and the blocks they hang on.
  obtain ⟨t5, a5, ht5, hc5, ht5d⟩ := A_torch_under X hA (b := sd)
    (fun a0 h h9 hX => ht9 a0 h h9 (Or.inl hX)) (Or.inl ⟨rfl, rfl, rfl⟩) hsde hsd H5 esd esb
  obtain ⟨t3, a3, ht3, hc3, ht3d⟩ := A_torch_under X hA (b := sb)
    (fun a0 h h9 hX => ht9 a0 h h9 (Or.inr hX)) (Or.inr ⟨rfl, rfl, rfl⟩) hsbe hsb H3 esd esb
  have support : ∀ {q : Pos} {a : Attach} {t c : Nat} {s : Pos}, w q = .torch a →
      cls w sel 4 q = t → t + c = 15 → (c = 10 ∨ c = 12) → s ≠ e →
      nodeOf w sel 4 s = some (.S c c) → q.step a.dir = s := by
    intro q a t c s hq hqt htc hc hse hs
    obtain ⟨hw, hsum⟩ := X.torch_compl hq
    have hcls : cls w sel 4 (q.step a.dir) = c := by omega
    have hne : q.step a.dir ≠ e := fun h => by
      have := he3 (h ▸ hw)
      rw [← h, hcls] at this
      rcases hc with rfl | rfl <;> exact absurd this (by decide)
    apply X.uniq _ _ _ hne hse _ hs
    have hn := na _ _ hne (nodeOf_solid hw)
    rw [nodeOf_solid hw, hcls]
    rw [hcls] at hn
    rcases hc with rfl | rfl <;> simp [xorNodes] at hn <;> rw [hn]
  have hYa := support ht5 hc5 (by decide) (Or.inl rfl) hsae hsa
  have hWc := support ht3 hc3 (by decide) (Or.inr rfl) hsce hsc
  have hg1 : Above t5 sd := by rw [ht5d]; exact above_down sd
  have hg2 : Hang t5 sa := by rw [← hYa]; exact hang_attach t5 a5
  have hg3 : Above t3 sb := by rw [ht3d]; exact above_down sb
  have hg4 : Hang t3 sc := by rw [← hWc]; exact hang_attach t3 a3
  -- Step 2: case-3 sources and what class repeaters read.
  obtain ⟨al, hal⟩ := X.la_sw
  obtain ⟨bl, hbl⟩ := X.lb_sw
  have src : ∀ {s : Pos} {m c : Nat} {l : Pos} {a : Attach}, w l = .switch a →
      (((m = 10 ∨ m = 11) ∧ c = 10 ∧ l = la) ∨ ((m = 12 ∨ m = 13) ∧ c = 12 ∧ l = lb)) →
      (m = 11 → s = sb) → (m = 13 → s = sd) → s ≠ e → nodeOf w sel 4 s = some (.S m m) →
      s = l.step a.dir ∨
        ∃ q d, (w q = .repeater d ∧ cls w sel 4 q = c) ∧ s = q.step4 d.opposite := by
    intro s m c l a hl hml h11' h13' hse hs
    have ht9' : ∀ a0, w e = .torch a0 → cls w sel 4 e = 9 → e.step .up = s →
        (m = 11 ∨ m = 13) → False := by
      intro a0 h h9 hX hm
      rcases hm with hm | hm
      · exact ht9 a0 h h9 (Or.inr (hX.trans (h11' hm)))
      · exact ht9 a0 h h9 (Or.inl (hX.trans (h13' hm)))
    rcases A_src3 X na ht9' hml hse hs with ⟨a', ha', hs'⟩ | ⟨q, d, hq, hqc, hs'⟩
    · rw [hl] at ha'
      cases ha'
      exact Or.inl hs'
    · exact Or.inr ⟨q, d, ⟨hq, hqc⟩, hs'⟩
  have Sa := src (s := sa) hal (Or.inl ⟨Or.inl rfl, rfl, rfl⟩) (fun h => absurd h (by decide))
    (fun h => absurd h (by decide)) hsae hsa
  have Sb := src (s := sb) hal (Or.inl ⟨Or.inr rfl, rfl, rfl⟩) (fun _ => rfl)
    (fun h => absurd h (by decide)) hsbe hsb
  have Sc := src (s := sc) hbl (Or.inr ⟨Or.inl rfl, rfl, rfl⟩) (fun h => absurd h (by decide))
    (fun h => absurd h (by decide)) hsce hsc
  have Sd := src (s := sd) hbl (Or.inr ⟨Or.inr rfl, rfl, rfl⟩) (fun h => absurd h (by decide))
    (fun _ => rfl) hsde hsd
  have hsd0 : (smask w sel 4 sd).testBit 0 = true := by rw [← (nodeOf_eq_S hsd).2.2]; decide
  have hsb0 : (smask w sel 4 sb).testBit 0 = true := by rw [← (nodeOf_eq_S hsb).2.2]; decide
  have back10 : ∀ q d, (w q = .repeater d ∧ cls w sel 4 q = 10) →
      q.step4 d = la ∨ q.step4 d = sa ∨
        (w (q.step4 d) = .repeater d ∧ cls w sel 4 (q.step4 d) = 10) :=
    fun q d h => A_back X na he3 (Or.inl ⟨rfl, rfl⟩) hsae hsa ht5 hYa hg1 hsdw hsd0 h.1 h.2
  have back12 : ∀ q d, (w q = .repeater d ∧ cls w sel 4 q = 12) →
      q.step4 d = lb ∨ q.step4 d = sc ∨
        (w (q.step4 d) = .repeater d ∧ cls w sel 4 (q.step4 d) = 12) :=
    fun q d h => A_back X na he3 (Or.inr ⟨rfl, rfl⟩) hsce hsc ht3 hWc hg3 hsbw hsb0 h.1 h.2
  have hdir : ∀ (c : Nat) q d d', (w q = .repeater d ∧ cls w sel 4 q = c) →
      (w q = .repeater d' ∧ cls w sel 4 q = c) → d = d' := fun c q d d' h h' => by
    have := h.1.symm.trans h'.1
    cases this
    rfl
  have hsame : ∀ (c : Nat), c ≠ 0 → ∀ q q' d d', (w q = .repeater d ∧ cls w sel 4 q = c) →
      (w q' = .repeater d' ∧ cls w sel 4 q' = c) → q ≠ e → q' ≠ e → q = q' := by
    intro c hc q q' d d' h h' he he'
    have n1 := nodeOf_repeater (sel := sel) (N := 4) h.1 (by rw [h.2]; exact hc)
    have n2 := nodeOf_repeater (sel := sel) (N := 4) h'.1 (by rw [h'.2]; exact hc)
    rw [h.2] at n1
    rw [h'.2] at n2
    exact X.uniq _ _ _ he he' n1 n2
  have htwo : ∀ (c : Nat), c ≠ 0 → ∀ q1 q2 q3 d1 d2 d3,
      (w q1 = .repeater d1 ∧ cls w sel 4 q1 = c) → (w q2 = .repeater d2 ∧ cls w sel 4 q2 = c) →
      (w q3 = .repeater d3 ∧ cls w sel 4 q3 = c) → q1 ≠ q2 → q1 ≠ q3 → q2 ≠ q3 → False := by
    intro c hc q1 q2 q3 d1 d2 d3 h1 h2 h3 n12 n13 n23
    by_cases e1 : q1 = e
    · exact n23 (hsame c hc _ _ _ _ h2 h3 (fun h => n12 (e1.trans h.symm))
        (fun h => n13 (e1.trans h.symm)))
    · by_cases e2 : q2 = e
      · exact n13 (hsame c hc _ _ _ _ h1 h3 e1 (fun h => n23 (e2.trans h.symm)))
      · exact n12 (hsame c hc _ _ _ _ h1 h2 e1 e2)
  have hns : ∀ (c : Nat) {s1 s2 : Pos}, w s1 = .solid → w s2 = .solid → ∀ q d,
      (w q = .repeater d ∧ cls w sel 4 q = c) → q ≠ s1 ∧ q ≠ s2 := by
    intro c s1 s2 h1 h2 q d h
    refine ⟨fun h' => ?_, fun h' => ?_⟩
    · rw [h', h1] at h; cases h.1
    · rw [h', h2] at h; cases h.1
  have hone : ∀ (c : Nat), c ≠ 0 → (¬ ∃ d, w e = .repeater d ∧ cls w sel 4 e = c) → ∀ q q' d d',
      (w q = .repeater d ∧ cls w sel 4 q = c) → (w q' = .repeater d' ∧ cls w sel 4 q' = c) →
      q = q' ∧ d = d' := by
    intro c hc hn q q' d d' h h'
    have he : q ≠ e := fun hq => hn ⟨d, hq ▸ h.1, hq ▸ h.2⟩
    have he' : q' ≠ e := fun hq => hn ⟨d', hq ▸ h'.1, hq ▸ h'.2⟩
    have := hsame c hc _ _ _ _ h h' he he'
    subst this
    exact ⟨rfl, hdir c q d d' h h'⟩
  have hab : sa ≠ sb := fun h => by rw [h, hsb] at hsa; cases hsa
  have hcd : sc ≠ sd := fun h => by rw [h, hsd] at hsc; cases hsc
  -- Step 3: one lever and one repeater per input, as in G3.
  obtain ⟨⟨ra, d, ⟨hra, -⟩, h5, B5⟩, ⟨rc, d', ⟨hrc, -⟩, h6, B6⟩⟩ :
      (∃ q d, (w q = .repeater d ∧ cls w sel 4 q = 10) ∧
        ((Hang la sa ∧ Rep q (q.step4 d) sb) ∨ (Hang la sb ∧ Rep q (q.step4 d) sa)) ∧
        (q.step4 d = la ∨ q.step4 d = sa)) ∧
      (∃ q d, (w q = .repeater d ∧ cls w sel 4 q = 12) ∧
        ((Hang lb sc ∧ Rep q (q.step4 d) sd) ∨ (Hang lb sd ∧ Rep q (q.step4 d) sc)) ∧
        (q.step4 d = lb ∨ q.step4 d = sc)) := by
    by_cases hE10 : ∃ d, w e = .repeater d ∧ cls w sel 4 e = 10
    · have hn12 : ¬ ∃ d, w e = .repeater d ∧ cls w sel 4 e = 12 := fun ⟨_, _, hc⟩ => by
        obtain ⟨_, _, hc'⟩ := hE10
        rw [hc] at hc'
        exact absurd hc' (by decide)
      obtain ⟨rc, d', hR, h6, B6⟩ := half1 (RepC := fun q d => w q = .repeater d ∧
        cls w sel 4 q = 12) (hone 12 (by decide) hn12) back12 hcd Sc Sd
      have h8 : Same (rc.step4 d') lb ∨ Same (rc.step4 d') sc :=
        B6.elim (fun h => Or.inl (same_of_eq h)) (fun h => Or.inr (same_of_eq h))
      have hz := g_heights hg1 hg2 hg3 hg4 h6 h8
      exact ⟨half (RepC := fun q d => w q = .repeater d ∧ cls w sel 4 q = 10) hz
        (fun r1 r2 h0 hr1 hr2 => g_chain h0 hr1 hr2 hg1 hg2 hg3 hg4 h6 h8) (hdir 10)
        (htwo 10 (by decide)) back10 (hns 10 hsaw hsbw) hab Sa Sb, ⟨rc, d', hR, h6, B6⟩⟩
    · obtain ⟨ra, d, hR, h5, B5⟩ := half1 (RepC := fun q d => w q = .repeater d ∧
        cls w sel 4 q = 10) (hone 10 (by decide) hE10) back10 hab Sa Sb
      have h7 : Same (ra.step4 d) la ∨ Same (ra.step4 d) sa :=
        B5.elim (fun h => Or.inl (same_of_eq h)) (fun h => Or.inr (same_of_eq h))
      by_cases hE12 : ∃ d, w e = .repeater d ∧ cls w sel 4 e = 12
      · have hz := g_heights hg3 hg4 hg1 hg2 h5 h7
        exact ⟨⟨ra, d, hR, h5, B5⟩, half (RepC := fun q d => w q = .repeater d ∧
          cls w sel 4 q = 12) hz
          (fun r1 r2 h0 hr1 hr2 => g_chain h0 hr1 hr2 hg3 hg4 hg1 hg2 h5 h7) (hdir 12)
          (htwo 12 (by decide)) back12 (hns 12 hscw hsdw) hcd Sc Sd⟩
      · exact ⟨⟨ra, d, hR, h5, B5⟩, half1 (RepC := fun q d => w q = .repeater d ∧
          cls w sel 4 q = 12) (hone 12 (by decide) hE12) back12 hcd Sc Sd⟩
  have h7 : Same (ra.step4 d) la ∨ Same (ra.step4 d) sa :=
    B5.elim (fun h => Or.inl (same_of_eq h)) (fun h => Or.inr (same_of_eq h))
  have h8 : Same (rc.step4 d') lb ∨ Same (rc.step4 d') sc :=
    B6.elim (fun h => Or.inl (same_of_eq h)) (fun h => Or.inr (same_of_eq h))
  obtain ⟨f1, f2, f3, f4, f5, f6, f7, f8⟩ := xor_forced hg1 hg2 hg3 hg4 h5 h6 h7 h8
  -- Step 4: the repeater supports.
  have hpa : w (ra.step .down) = .solid := isSolid_iff.1 (X.supp.repeater ra d hra)
  have hpc : w (rc.step .down) = .solid := isSolid_iff.1 (X.supp.repeater rc d' hrc)
  have solid_is : ∀ p, w p = .solid → p = e ∨ p = sa ∨ p = sb ∨ p = sc ∨ p = sd ∨ p = s6 := by
    intro p hp
    by_cases hpe : p = e
    · exact Or.inl hpe
    right
    have hn := na _ _ hpe (nodeOf_solid hp)
    have u := fun {x : Node} {q : Pos} (hq : q ≠ e) (h : nodeOf w sel 4 q = some x)
      (h' : nodeOf w sel 4 p = some x) => X.uniq _ _ _ hpe hq h' h
    rcases X.solid_cls hpe hp with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
        ⟨h1, h2⟩ <;> rw [h1, h2] at hn
    · exact Or.inr (Or.inr (Or.inr (Or.inr (u hs6e hs6 (by rw [nodeOf_solid hp, h1, h2])))))
    · exact Or.inl (u hsae hsa (by rw [nodeOf_solid hp, h1, h2]))
    · exact absurd hn (by decide)
    · exact Or.inr (Or.inl (u hsbe hsb (by rw [nodeOf_solid hp, h1, h2])))
    · exact Or.inr (Or.inr (Or.inl (u hsce hsc (by rw [nodeOf_solid hp, h1, h2]))))
    · exact Or.inr (Or.inr (Or.inr (Or.inl (u hsde hsd (by rw [nodeOf_solid hp, h1, h2])))))
  have h12d : Diff rc la := diff_of_ne fun h => by rw [h, hal] at hrc; cases hrc
  have h13d : Diff ra lb := diff_of_ne fun h => by rw [h, hbl] at hra; cases hra
  have fin := fun h11 => xor_final hg1 hg3 f1 f2 f3 f4 f5 f6 f7 f8 (above_down ra)
    (above_down rc) h11 h12d h13d
  obtain ⟨S1, S2, S3, -⟩ := g_supports hg1 hg3 f1 f2 f3 f4 f5 f6 f7 f8 (above_down ra)
    (above_down rc)
  have s6arg : ∀ {p : Pos}, p = e → w p = .solid → Beside p s6 → sd.z = s6.z + 1 → False := by
    intro p hpe hpw hB hz
    rcases X.s6_src hs6e hs6 hsde hsd (k := 1) (t := 2) (Or.inl ⟨rfl, rfl, rfl⟩) he3 with
      h | ⟨r, dr, hr, hrs, -, -, hre⟩
    · omega
    · rcases hre with hre | hre
      · rw [hre, ← hpe, hpw] at hr; cases hr
      · have := rep_geom r dr
        rw [hre, ← hrs, ← hpe] at this
        exact g_rep_neighbours hB this
  rcases solid_is _ hpa with ea | ea | ea | ea | ea | ea
  · rcases solid_is _ hpc with ec | ec | ec | ec | ec | ec
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
        (same_of_eq (ea.trans ec.symm))))))))))
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq ec))))))
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq ec)))))))
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq ec))))))))
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
        (same_of_eq ec)))))))))
    · rw [ec] at S1 S3
      exact s6arg ea hpa S1 S3
  · exact fin (Or.inl (same_of_eq ea))
  · exact fin (Or.inr (Or.inl (same_of_eq ea)))
  · exact fin (Or.inr (Or.inr (Or.inl (same_of_eq ea))))
  · exact fin (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq ea)))))
  · rcases solid_is _ hpc with ec | ec | ec | ec | ec | ec
    · rw [ea] at S1 S2
      exact s6arg ec hpc (beside_symm S1) S2
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq ec))))))
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq ec)))))))
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq ec))))))))
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
        (same_of_eq ec)))))))))
    · exact fin (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
        (same_of_eq (ea.trans ec.symm))))))))))

end GroupA

/-! ## The bounds -/

/-- The group A sets: the G3 survivors (`R(2)` or `R(4)`, `D(6)` or `R(6)`). -/
def xorA (r : Nat) (o : Node) : List Node :=
  [.S 6 6, .S 10 10, .S 11 11, .S 12 12, .S 13 13, .T 2, .T 3, .T 4, .T 5, .R 10, .R 12, .R r, o]

/-- The group B sets on lever `a`'s side; the mirrored sets are `(xorB r o).map swNode`. -/
def xorB (r : Nat) (o : Node) : List Node :=
  [.S 6 6, .S 10 0, .S 11 11, .S 12 12, .S 13 13, .T 2, .T 3, .T 4, .T 5, .D 10, .R 12, .R r, o]

theorem xorNodes_sub_all : ∀ x ∈ xorNodes, x ∈ xorAll := by decide

theorem xorBAll_sub_all : ∀ x ∈ xorBAll, x ∈ xorAll := by decide

section Bounds

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {cells : List Pos}
  {la lb : Pos}

/-- **From a 16-block layout to a spare cell.** Levers `a` (`0xa`), `b` (`0xc`), projected nodes
containing `L` and at most `levers + |L| + 1` non-air cells give the structure `Slack`. -/
theorem slack_of_layout (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    {L : List Node} (hL : L.Nodup) (hsub : ∀ x ∈ L, x ∈ xorAll)
    (hout : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L)) (hmem : ∀ x ∈ L, x ∈ nodesOf w sel 4 cells)
    (hb : blocks w cells ≤ [la, lb].length + L.length + 1) :
    ∃ e, Slack L w sel enc la lb e := by
  obtain ⟨e, hn, hu, hh⟩ := slack_cell (sel := sel) hfin hll hln hL
    (fun x hx => (mem_nodesOf hfin).1 (hmem x hx)) (by simpa using hb)
  exact ⟨e, {
    supp := hS
    settled := hsel
    la_sw := hll.switch la (by simp)
    lb_sw := hll.switch lb (by simp)
    levers := fun p a hp => by simpa using hll.all p a hp
    cla := hcla
    clb := hclb
    sub := hsub
    out := hout
    nodes := hn
    uniq := hu
    has := hh }⟩

/--
**Group B needs two more blocks.** If the projected nodes contain a list `L ⊆ xorBAll` with
`S(13,13)`, `S(11,11)`, `S(12,12)`, `D(10)`, `S(6,6)` (and not both `D(6)`, `R(6)`), the layout
has at least `levers + |L| + 2` non-air cells: 17 for the 13-node group B sets.
-/
theorem xorB_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    {L : List Node} (hL : L.Nodup) (hB : ∀ x ∈ L, x ∈ xorBAll)
    (hout : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L))
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.D 10 ∈ L) (h6 : Node.S 6 6 ∈ L) (hmem : ∀ x ∈ L, x ∈ nodesOf w sel 4 cells) :
    [la, lb].length + L.length + 2 ≤ blocks w cells := by
  refine Nat.le_of_not_lt fun hlt => ?_
  obtain ⟨e, X⟩ := slack_of_layout (enc := enc) hfin hS hsel hll hln hcla hclb hL
    (fun x hx => xorBAll_sub_all x (hB x hx)) hout hmem (by omega)
  exact xorB_slack_false X hB h13 h11 h12 h10 h6

/--
**Group A needs two more blocks**, given G5a's theorems for the tight sets with `R(5)`, `R(3)`.
If the projected nodes contain a list `L ⊆ xorNodes` with `S(13,13)`, `S(11,11)`, `S(12,12)`,
`S(10,10)`, `S(6,6)` (and not both `D(6)`, `R(6)`): at least `levers + |L| + 2` non-air cells.
-/
theorem xorA_bound (H5 : TightFreeC (.R 5)) (H3 : TightFreeC (.R 3))
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    {L : List Node} (hL : L.Nodup) (hA : ∀ x ∈ L, x ∈ xorNodes)
    (hout : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L))
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.S 10 10 ∈ L) (h6 : Node.S 6 6 ∈ L) (hmem : ∀ x ∈ L, x ∈ nodesOf w sel 4 cells) :
    [la, lb].length + L.length + 2 ≤ blocks w cells := by
  refine Nat.le_of_not_lt fun hlt => ?_
  obtain ⟨e, X⟩ := slack_of_layout (enc := enc) hfin hS hsel hll hln hcla hclb hL
    (fun x hx => xorNodes_sub_all x (hA x hx)) hout hmem (by omega)
  exact xorA_slack_false X hA h13 h11 h12 h10 h6 H5 H3

/-- **The four group B sets on lever `a`'s side: 17 blocks.** -/
theorem xorB_set_bound {r : Nat} {o : Node} (hr : r = 2 ∨ r = 4) (ho : o = .D 6 ∨ o = .R 6)
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hmem : ∀ x ∈ xorB r o, x ∈ nodesOf w sel 4 cells) : 17 ≤ blocks w cells := by
  rcases hr with rfl | rfl <;> rcases ho with rfl | rfl <;>
    exact xorB_bound hfin hS hsel hll hln hcla hclb (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide) hmem

/-- **The four group A sets: 17 blocks**, given G5a's theorems. -/
theorem xorA_set_bound (H5 : TightFreeC (.R 5)) (H3 : TightFreeC (.R 3)) {r : Nat} {o : Node}
    (hr : r = 2 ∨ r = 4) (ho : o = .D 6 ∨ o = .R 6)
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hmem : ∀ x ∈ xorA r o, x ∈ nodesOf w sel 4 cells) : 17 ≤ blocks w cells := by
  rcases hr with rfl | rfl <;> rcases ho with rfl | rfl <;>
    exact xorA_bound H5 H3 hfin hS hsel hll hln hcla hclb (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide) (by decide) hmem

/-- **The four mirrored group B sets** (`S(12,0)`, `D(12)`, `R(10)`, `R(6 - r)`): 17 blocks.
Swap the inputs (cases 1 and 2) and apply `xorB_set_bound` with the levers exchanged. -/
theorem xorBc_set_bound {r : Nat} {o : Node} (hr : r = 2 ∨ r = 4) (ho : o = .D 6 ∨ o = .R 6)
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hmem : ∀ x ∈ (xorB r o).map swNode, x ∈ nodesOf w sel 4 cells) : 17 ≤ blocks w cells := by
  have hinv : ∀ x ∈ xorB r o, swNode (swNode x) = x := by
    rcases hr with rfl | rfl <;> rcases ho with rfl | rfl <;> decide
  refine xorB_set_bound (sel := fun k => sel (sw k)) (enc := fun k => enc (sw k)) (la := lb)
    (lb := la) hr ho hfin hS (fun k hk => hsel (sw k) (sw_lt hk))
    ⟨fun p a hp => by
      have := hll.all p a hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at this ⊢
      exact this.symm,
     fun p hp => hll.switch p (by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp ⊢
      exact hp.symm)⟩
    (by simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false] at hln ⊢
        exact ⟨fun h => hln.1 h.symm, by simp, List.nodup_nil⟩)
    (by rw [cls_sw, hclb]; decide) (by rw [cls_sw, hcla]; decide) (fun x hx => ?_)
  obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 (hmem (swNode x) (List.mem_map_of_mem hx))
  exact (mem_nodesOf hfin).2 ⟨c, by rw [nodeOf_sw, hc]; simp [hinv x hx]⟩

end Bounds

section Phi

open RedstoneFormal RedstoneFormal.Domain.PhiNet

variable {w : World} {pw : Nat → Pos → Bool} {cells : List Pos} {cfg : OrderConfig}
  {J : Justification Pos} {la lb : Pos}

/-- **Default-mode Φ version** of `xorB_set_bound` (no Φ hypothesis beyond G2's). -/
theorem phi_xorB_set_bound {r : Nat} {o : Node} (hr : r = 2 ∨ r = 4) (ho : o = .D 6 ∨ o = .R 6)
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hmem : ∀ x ∈ xorB r o, x ∈ nodesOf w (phiSel w pw) 4 cells) : 17 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorB_set_bound hr ho hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hmem

/-- **Default-mode Φ version** of `xorBc_set_bound`. -/
theorem phi_xorBc_set_bound {r : Nat} {o : Node} (hr : r = 2 ∨ r = 4) (ho : o = .D 6 ∨ o = .R 6)
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hmem : ∀ x ∈ (xorB r o).map swNode, x ∈ nodesOf w (phiSel w pw) 4 cells) :
    17 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorBc_set_bound hr ho hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hmem

/-- **Default-mode Φ version** of `xorA_set_bound` (given G5a's theorems). -/
theorem phi_xorA_set_bound (H5 : TightFreeC (.R 5)) (H3 : TightFreeC (.R 3)) {r : Nat}
    {o : Node} (hr : r = 2 ∨ r = 4) (ho : o = .D 6 ∨ o = .R 6)
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hmem : ∀ x ∈ xorA r o, x ∈ nodesOf w (phiSel w pw) 4 cells) : 17 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorA_set_bound H5 H3 hr ho hfin hS
    (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hmem

end Phi

/-! ### Discharging `TightFreeC` with G5a (`GeoTight5R.lean`)

G5a proves that the tight 14-node XOR2 sets `xorNodesC ++ [R 5]` and `xorNodesC ++ [R 3]` have no
layout. With those, group A holds unconditionally. -/

section Unconditional

/-- `TightFreeC (R 5)` is G5a's `xorC5_tight_false`. -/
theorem tightFree_R5 : TightFreeC (.R 5) :=
  fun _ _ _ _ _ hS hsel hla hlb hlev hcla hclb hn hu hsd hsb =>
    Tight5R.xorC5_tight_false ⟨hS, hsel, hla, hlb, hlev, hcla, hclb, hn, hu, hsd, hsb⟩

/-- `TightFreeC (R 3)` is G5a's `xorC3_tight_false`. -/
theorem tightFree_R3 : TightFreeC (.R 3) :=
  fun _ _ _ _ _ hS hsel hla hlb hlev hcla hclb hn hu hsd hsb =>
    Tight5R.xorC3_tight_false hS hsel hla hlb hlev hcla hclb hn hu hsd hsb

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {cells : List Pos}
  {la lb : Pos}

/-- **The four group A sets: 17 blocks, unconditionally** (`xorA_set_bound` with G5a). -/
theorem xorA_set_bound' {r : Nat} {o : Node} (hr : r = 2 ∨ r = 4) (ho : o = .D 6 ∨ o = .R 6)
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hmem : ∀ x ∈ xorA r o, x ∈ nodesOf w sel 4 cells) : 17 ≤ blocks w cells :=
  xorA_set_bound tightFree_R5 tightFree_R3 hr ho hfin hS hsel hll hln hcla hclb hmem

end Unconditional

section PhiUnconditional

open RedstoneFormal RedstoneFormal.Domain.PhiNet

variable {w : World} {pw : Nat → Pos → Bool} {cells : List Pos} {cfg : OrderConfig}
  {J : Justification Pos} {la lb : Pos}

/-- **Default-mode Φ version** of `xorA_set_bound'`. -/
theorem phi_xorA_set_bound' {r : Nat} {o : Node} (hr : r = 2 ∨ r = 4) (ho : o = .D 6 ∨ o = .R 6)
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hmem : ∀ x ∈ xorA r o, x ∈ nodesOf w (phiSel w pw) 4 cells) : 17 ≤ blocks w cells :=
  phi_xorA_set_bound tightFree_R5 tightFree_R3 hr ho hfin hS hΦ hgiven h15 hll hln hcla hclb
    hmem

end PhiUnconditional

end RedstoneFormal.Domain.Tight5
