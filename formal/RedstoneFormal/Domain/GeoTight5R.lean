import RedstoneFormal.Domain.GeoTight4

/-!
# Track G5a: tight XOR2 node sets with a torch repeater `R(5)` or `R(3)`
(`docs/geometric_network_bound.md` 12절)

At the default-Φ budget 16, G4 (`GeoTight4.lean`) leaves eight 14-node XOR2 sets in which
`~a` reaches `S(13,13)` through a torch repeater `R(5)`, or `~b` reaches `S(11,11)` through
`R(3)`. A 16-block layout of such a set is tight (`Tight.tight_unique`). This file proves that
no tight layout exists, on S0, for every node set inside `xorNodesC5 = xorNodesC ++ [R(5)]` or
its input mirror `xorNodesC3 = xorNodesC ++ [R(3)]` (with `S(13,13)`, `S(11,11)`).

* `XorTightC5`, `xorC5_tight_false`: the torch `~b` (class `3`) lies under `S(11,11)` (there
  is no `R(3)`). If `~a` (class `5`) lies under `S(13,13)`, G4's `c_geom_TT` applies. If it
  reaches `S(13,13)` through `R(5)`, the adjacency facts alone collide (`rt_geom`): no repeater
  supports are needed.
* `rt_geom` is a generated case split (`tools/geo_bound/g5a_rt_geom.py`). The height choices
  are split first and closed by `omega` over the positions; the eight branches that survive
  the heights are handed to the lemmas `rt_v1` … `rt_v8`, stated over the unit steps
  `(a_i, b_i)` of the remaining horizontal attachments. There each unit step is split with
  `rfl` patterns (so the leaves are closed arithmetic, `decide`), or closed early by `omega`
  from the bounds and the parity `(a + b) % 2 = 1` of a unit step (`HU.odd`, `HU.bnd`).
* `xorC3_tight_false`: the mirror (cases 1 and 2 swapped, `Tight4.nodeOf_sw`).
* `xorC5_bound`, `xorC3_bound` and the default-mode Φ versions: `levers + nodes + 1` blocks.
-/

namespace RedstoneFormal.Domain.Tight5R

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Tight RedstoneFormal.Domain.Tight4 Classical

/-! ## The node lists -/

/-- `xorNodesC` plus the torch repeater `R(5)` (`~a` reaching `S(13,13)` from the side). -/
def xorNodesC5 : List Node := xorNodesC ++ [.R 5]

/-- The input mirror of `xorNodesC5`: `xorNodesC` plus `R(3)`. -/
def xorNodesC3 : List Node := xorNodesC ++ [.R 3]

theorem xorNodesC_sub_C5 : ∀ x ∈ xorNodesC, x ∈ xorNodesC5 := by
  intro x hx; simp [xorNodesC5, hx]

/-! ## Unit steps -/

/-- A horizontal unit step has odd coordinate sum. -/
theorem HU.odd {u v : Int} (h : HU u v) : (u + v) % 2 = 1 := by
  unfold HU at h; omega

/-- A horizontal unit step has coordinates in `[-1, 1]`. -/
theorem HU.bnd {u v : Int} (h : HU u v) : -1 ≤ u ∧ u ≤ 1 ∧ -1 ≤ v ∧ v ≤ 1 := by
  unfold HU at h; omega

/-! ## The tight structure -/

/-- A tight layout whose nodes are among `xorNodesC5` (`xorNodesC` and `R(5)`). -/
structure XorTightC5 (w : World) (sel : Nat → State) (enc : Nat → Pos → Bool) (la lb : Pos) :
    Prop where
  supp : Support w
  settled : ∀ k, k < 4 → Settled w (sel k) (enc k)
  la_sw : ∃ a, w la = .switch a
  lb_sw : ∃ a, w lb = .switch a
  levers : ∀ p a, w p = .switch a → p = la ∨ p = lb
  cla : cls w sel 4 la = 10
  clb : cls w sel 4 lb = 12
  nodes : ∀ c x, nodeOf w sel 4 c = some x → x ∈ xorNodesC5
  uniq : ∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c'
  sd : ∃ c, nodeOf w sel 4 c = some (.S 13 13)
  sb : ∃ c, nodeOf w sel 4 c = some (.S 11 11)

namespace XorTightC5

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}

theorem torch_cls (X : XorTightC5 w sel enc la lb) {c : Pos} {a : Attach} (hc : w c = .torch a)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 2 ∨ cls w sel 4 c = 3 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_torch hc h0)
  simp [xorNodesC5, xorNodesC] at this
  omega

theorem rep_cls (X : XorTightC5 w sel enc la lb) {c : Pos} {d : Dir4} (hc : w c = .repeater d)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 10 ∨ cls w sel 4 c = 12 ∨ cls w sel 4 c = 2 ∨ cls w sel 4 c = 4 ∨
      cls w sel 4 c = 6 ∨ cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_repeater hc h0)
  simp [xorNodesC5, xorNodesC] at this
  omega

theorem dust_cls (X : XorTightC5 w sel enc la lb) {c : Pos} (hc : w c = .dust)
    (h0 : cls w sel 4 c ≠ 0) : cls w sel 4 c = 6 := by
  have := X.nodes c _ (nodeOf_dust hc h0)
  simp [xorNodesC5, xorNodesC] at this
  omega

theorem solid_cls (X : XorTightC5 w sel enc la lb) {c : Pos} (hc : w c = .solid) :
    (cls w sel 4 c = 6 ∧ smask w sel 4 c = 6) ∨ (cls w sel 4 c = 10 ∧ smask w sel 4 c = 10) ∨
      (cls w sel 4 c = 11 ∧ smask w sel 4 c = 11) ∨
      (cls w sel 4 c = 12 ∧ smask w sel 4 c = 12) ∨
      (cls w sel 4 c = 13 ∧ smask w sel 4 c = 13) ∨
      (cls w sel 4 c = 2 ∧ smask w sel 4 c = 2) ∨ (cls w sel 4 c = 4 ∧ smask w sel 4 c = 4) := by
  have := X.nodes c _ (nodeOf_solid hc)
  simp [xorNodesC5, xorNodesC] at this
  omega

/-- The strong sources of a block in one case, classified by the classes of `xorNodesC5`. -/
theorem case_src (X : XorTightC5 w sel enc la lb) {b : Pos} {k m : Nat} (hk : k < 4)
    (hm : smask w sel 4 b = m) (hb : m.testBit k = true) :
    ∃ q c, cls w sel 4 q = c ∧ c.testBit k = true ∧ subB c m = true ∧
      ((∃ a, w q = .torch a ∧ q = b.step .down ∧ (c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5)) ∨
        (∃ d, w q = .repeater d ∧ b = q.step4 d.opposite ∧
          (c = 10 ∨ c = 12 ∨ c = 2 ∨ c = 4 ∨ c = 6 ∨ c = 5)) ∨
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

/-- A repeater of class `t ∈ {2, 3, 4, 5}` (a torch class) reads a torch of class `t`, unless
its back cell is a block of class `t`. -/
theorem rep_reads_torch (X : XorTightC5 w sel enc la lb) {r : Pos} {d : Dir4} {t : Nat}
    (hr : w r = .repeater d) (hrc : cls w sel 4 r = t) (ht : t = 2 ∨ t = 3 ∨ t = 4 ∨ t = 5) :
    (∃ a, w (r.step4 d) = .torch a ∧ cls w sel 4 (r.step4 d) = t) ∨
      (w (r.step4 d) = .solid ∧ cls w sel 4 (r.step4 d) = t) := by
  have ht0 : t ≠ 0 := by omega
  obtain ⟨hna, hrep, hcls⟩ := rep_back X.settled hr (by rw [hrc]; exact ht0)
  rw [hrc] at hcls
  cases hn : w (r.step4 d) with
  | air => exact absurd hn hna
  | solid => exact Or.inr ⟨rfl, hcls⟩
  | dust =>
    exfalso
    have := X.dust_cls hn (by rw [hcls]; exact ht0)
    omega
  | torch a => exact Or.inl ⟨a, rfl, hcls⟩
  | repeater e =>
    exfalso
    have he := hrep e hn
    subst he
    have hn1 := nodeOf_repeater (sel := sel) (N := 4) hn (by rw [hcls]; exact ht0)
    have hn2 := nodeOf_repeater (sel := sel) (N := 4) hr (by rw [hrc]; exact ht0)
    rw [hcls] at hn1
    rw [hrc] at hn2
    exact step4_ne r e (X.uniq _ _ _ hn1 hn2)
  | switch a =>
    exfalso
    rcases X.levers _ a hn with h | h
    · rw [h, X.cla] at hcls; omega
    · rw [h, X.clb] at hcls; omega

/-- `S(13,13)` gets case 0 from a torch of class `5` (below, or through the single `R(5)`);
`S(11,11)` from a torch of class `3` directly below it (there is no `R(3)`). -/
theorem torch_link (X : XorTightC5 w sel enc la lb) {b : Pos} {m t : Nat}
    (hm : smask w sel 4 b = m) (hmt : (m = 13 ∧ t = 5) ∨ (m = 11 ∧ t = 3)) :
    ∃ q a, w q = .torch a ∧ cls w sel 4 q = t ∧ XorTightC.Link w sel q b ∧
      (m = 11 → q = b.step .down) := by
  have hb : m.testBit 0 = true := by rcases hmt with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  obtain ⟨q, c, hqc, hbit, hsub, H⟩ := X.case_src (k := 0) (by decide) hm hb
  rcases H with ⟨a, ha, rfl, hc⟩ | ⟨d, hd, hqb, hc⟩ | ⟨a, ha, -, ⟨-, hc⟩ | ⟨-, hc⟩⟩
  · refine ⟨_, a, ha, ?_, Or.inl rfl, fun _ => rfl⟩
    rw [hqc]
    rcases hmt with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      rcases hc with rfl | rfl | rfl | rfl <;>
      first | rfl | exact absurd hbit (by decide) | exact absurd hsub (by decide)
  · have hct : m = 13 ∧ c = 5 ∧ t = 5 := by
      rcases hmt with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
        rcases hc with rfl | rfl | rfl | rfl | rfl | rfl <;>
        first | exact ⟨rfl, rfl, rfl⟩ | exact absurd hbit (by decide) | exact absurd hsub (by decide)
    obtain ⟨rfl, rfl, rfl⟩ := hct
    rcases X.rep_reads_torch hd hqc (by decide) with ⟨a, ha, hac⟩ | ⟨hs, hsc⟩
    · exact ⟨_, a, ha, hac, Or.inr ⟨q, d, hd, hqb, rfl, by rw [hqc, hac]⟩, fun h => by omega⟩
    · exfalso
      rcases X.solid_cls hs with ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ |
        ⟨h1, -⟩ <;> rw [hsc] at h1 <;> omega
  · exfalso; subst hc; exact absurd hbit (by decide)
  · exfalso; subst hc; exact absurd hbit (by decide)

/-- The block a torch of class `t` hangs on has the complement class. -/
theorem torch_support (X : XorTightC5 w sel enc la lb) {q : Pos} {a : Attach}
    (hq : w q = .torch a) :
    w (q.step a.dir) = .solid ∧ ∀ k, k < 4 →
      (cls w sel 4 (q.step a.dir)).testBit k = !(cls w sel 4 q).testBit k := by
  have hs : w (q.step a.dir) = .solid := isSolid_iff.1 (X.supp.torch q a hq)
  refine ⟨hs, fun k hk => ?_⟩
  rw [cls_testBit hk, cls_testBit hk, torch_on (X.settled k hk) hq hs, Bool.not_not]

/-- A block whose class is the complement of a torch class `t ∈ {5, 3, 2, 4}` is the block
node `S(~t, ~t)`. -/
theorem compl_block (X : XorTightC5 w sel enc la lb) {p : Pos} {t s : Nat} (hp : w p = .solid)
    (hts : (t = 5 ∧ s = 10) ∨ (t = 3 ∧ s = 12) ∨ (t = 2 ∧ s = 13) ∨ (t = 4 ∧ s = 11))
    (hc : ∀ k, k < 4 → (cls w sel 4 p).testBit k = !t.testBit k) :
    nodeOf w sel 4 p = some (.S s s) := by
  rw [nodeOf_solid hp]
  rcases X.solid_cls hp with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
    ⟨h1, h2⟩ <;>
    rw [h1, h2] <;> rw [h1] at hc <;>
    rcases hts with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    first | rfl | exact absurd hc (by decide)

/-- The block a torch of class `t` hangs on is the unique `S(~t, ~t)` cell. -/
theorem torch_hangs (X : XorTightC5 w sel enc la lb) {q : Pos} {a : Attach} {t s : Nat}
    (hq : w q = .torch a) (hqt : cls w sel 4 q = t)
    (hts : (t = 5 ∧ s = 10) ∨ (t = 3 ∧ s = 12) ∨ (t = 2 ∧ s = 13) ∨ (t = 4 ∧ s = 11)) :
    nodeOf w sel 4 (q.step a.dir) = some (.S s s) := by
  obtain ⟨hs, hc⟩ := X.torch_support hq
  rw [hqt] at hc
  exact X.compl_block hs hts hc

/-- Case-3 sources of the four lever blocks (as in G3: no torch or torch repeater has bit 3). -/
theorem src3 (X : XorTightC5 w sel enc la lb) {b : Pos} {m c : Nat} {l : Pos}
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
      rcases hc with rfl | rfl | rfl | rfl | rfl | rfl <;>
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

/-- One lever, one repeater (as `XorTight.pair`). -/
theorem pair (X : XorTightC5 w sel enc la lb) {s1 s2 l : Pos} {c : Nat} (hc0 : c ≠ 0)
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

/-- The lever repeater reads its lever or its lever's block (as `XorTight.back`). -/
theorem back (X : XorTightC5 w sel enc la lb) {r : Pos} {d : Dir4} {c : Nat} {l s : Pos}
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
    rcases X.solid_cls hn with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
      ⟨h1, h2⟩ <;>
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

/--
**The extra blocks.** A block of node `S(2,2)` (or `S(4,4)`) is strongly powered in case 1
(or 2) by a torch of class `2` (or `4`) hanging on the `S(13,13)` (or `S(11,11)`) cell, from
below or through a repeater.
-/
theorem extra_link (X : XorTightC5 w sel enc la lb) {p : Pos} {t s : Nat}
    (hp : nodeOf w sel 4 p = some (.S t t)) (hts : (t = 2 ∧ s = 13) ∨ (t = 4 ∧ s = 11)) :
    ∃ q a, w q = .torch a ∧ cls w sel 4 q = t ∧ XorTightC.Link w sel q p ∧
      nodeOf w sel 4 (q.step a.dir) = some (.S s s) := by
  obtain ⟨hpw, -, hpm⟩ := nodeOf_eq_S hp
  have hk : (if t = 2 then 1 else 2) < 4 := by split <;> omega
  have hb : t.testBit (if t = 2 then 1 else 2) = true := by
    rcases hts with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  obtain ⟨q, c, hqc, hbit, hsub, H⟩ := X.case_src hk hpm.symm hb
  have hct : ∀ c, c.testBit (if t = 2 then 1 else 2) = true → subB c t = true →
      (c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5 ∨ c = 10 ∨ c = 12 ∨ c = 6) → c = t := by
    intro c h1 h2 h3
    rcases hts with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> (try simp only [↓reduceIte] at h1) <;>
      rcases h3 with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      first | rfl | exact absurd h1 (by decide) | exact absurd h2 (by decide)
  have htt : t = 2 ∨ t = 3 ∨ t = 4 ∨ t = 5 := by omega
  have hsh : (t = 5 ∧ s = 10) ∨ (t = 3 ∧ s = 12) ∨ (t = 2 ∧ s = 13) ∨ (t = 4 ∧ s = 11) := by
    omega
  rcases H with ⟨a, ha, hq, hc⟩ | ⟨d, hd, hqb, hc⟩ | ⟨a, ha, -, ⟨-, hc⟩ | ⟨-, hc⟩⟩
  · have := hct c hbit hsub (by omega)
    subst this
    exact ⟨q, a, ha, hqc, Or.inl hq, X.torch_hangs ha hqc hsh⟩
  · have := hct c hbit hsub (by omega)
    subst this
    rcases X.rep_reads_torch hd hqc htt with ⟨a, ha, hac⟩ | ⟨hs, hsc⟩
    · exact ⟨_, a, ha, hac, Or.inr ⟨q, d, hd, hqb, rfl, by rw [hqc, hac]⟩,
        X.torch_hangs ha hac hsh⟩
    · exfalso
      -- the back cell would be a second `S(c,c)` cell
      have hn : nodeOf w sel 4 (q.step4 d) = some (.S c c) := by
        rw [nodeOf_solid hs, hsc]
        rcases X.solid_cls hs with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
          ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h2] <;> rw [hsc] at h1 <;> subst h1 <;>
          first | rfl | omega
      have heq := X.uniq _ _ _ hn hp
      rw [hqb] at heq
      have := step4_ne q d
      have h2 := step4_ne q d.opposite
      -- `q.step4 d = q.step4 d.opposite` is impossible
      revert heq
      obtain ⟨x, y, z⟩ := q
      cases d <;> simp [Pos.step4, Pos.step, Dir4.toDir6, Dir4.opposite] <;> omega
  · exfalso; subst hc; rcases hts with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> exact absurd hsub (by decide)
  · exfalso; subst hc; rcases hts with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> exact absurd hsub (by decide)

/-- Every block is one of the four named blocks, the `S(6,6)` block or an extra block. -/
theorem solid_is (X : XorTightC5 w sel enc la lb) {p sa sb sc sd : Pos} (hp : w p = .solid)
    (ha : nodeOf w sel 4 sa = some (.S 10 10)) (hb : nodeOf w sel 4 sb = some (.S 11 11))
    (hc : nodeOf w sel 4 sc = some (.S 12 12)) (hd : nodeOf w sel 4 sd = some (.S 13 13)) :
    p = sa ∨ p = sb ∨ p = sc ∨ p = sd ∨ nodeOf w sel 4 p = some (.S 6 6) ∨
      nodeOf w sel 4 p = some (.S 2 2) ∨ nodeOf w sel 4 p = some (.S 4 4) := by
  have hn := nodeOf_solid (sel := sel) (N := 4) hp
  rcases X.solid_cls hp with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ |
    ⟨h1, h2⟩ <;> rw [h1, h2] at hn
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hn))))
  · exact Or.inl (X.uniq _ _ _ hn ha)
  · exact Or.inr (Or.inl (X.uniq _ _ _ hn hb))
  · exact Or.inr (Or.inr (Or.inl (X.uniq _ _ _ hn hc)))
  · exact Or.inr (Or.inr (Or.inr (Or.inl (X.uniq _ _ _ hn hd))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hn)))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr hn)))))

end XorTightC5
/-! ## `~a` through `R(5)`: the adjacency facts collide (generated) -/

/-! ### Unit-step lemmas for the branches that survive the heights -/

theorem rt_v1 (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int)
    (h0 : HU a0 b0)
    (h1 : HU a1 b1)
    (h2 : HU a2 b2)
    (h3 : HU a3 b3)
    (h4 : HU a4 b4)
    (h5 : HU a5 b5)
    (c0 : -2 * a0 + 2 * a1 - a2 - a3 + 2 * a4 + a5 = 0)
    (c1 : -2 * b0 + 2 * b1 - b2 - b3 + 2 * b4 + b5 = 0) : False := by
  have p0 := HU.odd h0
  have q0 := HU.bnd h0
  have p1 := HU.odd h1
  have q1 := HU.bnd h1
  have p2 := HU.odd h2
  have q2 := HU.bnd h2
  have p3 := HU.odd h3
  have q3 := HU.bnd h3
  have p4 := HU.odd h4
  have q4 := HU.bnd h4
  have p5 := HU.odd h5
  have q5 := HU.bnd h5
  omega

theorem rt_v2 (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 : Int)
    (h0 : HU a0 b0)
    (h1 : HU a1 b1)
    (h2 : HU a2 b2)
    (h3 : HU a3 b3)
    (h4 : HU a4 b4)
    (c0 : -2 * a0 + 2 * a1 - a2 - a3 + 2 * a4 = 0)
    (c1 : -2 * b0 + 2 * b1 - b2 - b3 + 2 * b4 = 0)
    (d_lb_ra : -a1 + a3 ≠ 0 ∨ -b1 + b3 ≠ 0)
    (d_sa_r5 : a0 + a2 ≠ 0 ∨ b0 + b2 ≠ 0)
    (d_t3_rc : -a3 + a4 ≠ 0 ∨ -b3 + b4 ≠ 0) : False := by
  have p0 := HU.odd h0
  have q0 := HU.bnd h0
  have p1 := HU.odd h1
  have q1 := HU.bnd h1
  have p2 := HU.odd h2
  have q2 := HU.bnd h2
  have p3 := HU.odd h3
  have q3 := HU.bnd h3
  have p4 := HU.odd h4
  have q4 := HU.bnd h4
  rcases h4 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact absurd d_t3_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c1 (by decide)
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_sa_r5 (by decide)
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
    · exact absurd d_t3_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c1 (by decide)
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_sa_r5 (by decide)
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
    · exact absurd d_t3_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
        · clear d_lb_ra d_sa_r5 d_t3_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_t3_rc
        omega
    · exact absurd d_t3_rc (by decide)

theorem rt_v3 (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int)
    (h0 : HU a0 b0)
    (h1 : HU a1 b1)
    (h2 : HU a2 b2)
    (h3 : HU a3 b3)
    (h4 : HU a4 b4)
    (h5 : HU a5 b5)
    (c0 : -2 * a0 + 2 * a1 - a2 - a3 + 2 * a4 = 0)
    (c1 : -2 * b0 + 2 * b1 - b2 - b3 + 2 * b4 = 0)
    (d_rc_r5 : a0 - 2 * a1 + a2 + a3 - a4 ≠ 0 ∨ b0 - 2 * b1 + b2 + b3 - b4 ≠ 0)
    (d_sa_r5 : a0 + a2 ≠ 0 ∨ b0 + b2 ≠ 0)
    (d_t3_rc : -a3 + a4 ≠ 0 ∨ -b3 + b4 ≠ 0) : False := by
  have p0 := HU.odd h0
  have q0 := HU.bnd h0
  have p1 := HU.odd h1
  have q1 := HU.bnd h1
  have p2 := HU.odd h2
  have q2 := HU.bnd h2
  have p3 := HU.odd h3
  have q3 := HU.bnd h3
  have p4 := HU.odd h4
  have q4 := HU.bnd h4
  have p5 := HU.odd h5
  have q5 := HU.bnd h5
  rcases h4 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact absurd d_t3_rc (by decide)
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c1 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c1 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_rc_r5 (by decide)
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_sa_r5 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
    · exact absurd d_t3_rc (by decide)
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c1 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c1 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_rc_r5 (by decide)
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_sa_r5 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
    · exact absurd d_t3_rc (by decide)
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_rc_r5 (by decide)
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
    · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
      · clear d_rc_r5 d_sa_r5 d_t3_rc
        omega
      · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_rc_r5 (by decide)
          · exact absurd c1 (by decide)
        · clear d_rc_r5 d_sa_r5 d_t3_rc
          omega
    · exact absurd d_t3_rc (by decide)

theorem rt_v4 (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 : Int)
    (h0 : HU a0 b0)
    (h1 : HU a1 b1)
    (h2 : HU a2 b2)
    (h3 : HU a3 b3)
    (h4 : HU a4 b4)
    (c0 : -2 * a0 + 2 * a1 - a2 - a3 + 2 * a4 = 0)
    (c1 : -2 * b0 + 2 * b1 - b2 - b3 + 2 * b4 = 0)
    (d_lb_ra : -a1 + a3 ≠ 0 ∨ -b1 + b3 ≠ 0)
    (d_sa_r5 : a0 + a2 ≠ 0 ∨ b0 + b2 ≠ 0)
    (d_sb_rc : -a3 + a4 ≠ 0 ∨ -b3 + b4 ≠ 0) : False := by
  have p0 := HU.odd h0
  have q0 := HU.bnd h0
  have p1 := HU.odd h1
  have q1 := HU.bnd h1
  have p2 := HU.odd h2
  have q2 := HU.bnd h2
  have p3 := HU.odd h3
  have q3 := HU.bnd h3
  have p4 := HU.odd h4
  have q4 := HU.bnd h4
  rcases h4 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact absurd d_sb_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c1 (by decide)
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_sa_r5 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · exact absurd d_sb_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c1 (by decide)
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_sa_r5 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · exact absurd d_sb_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
    · exact absurd d_sb_rc (by decide)

theorem rt_v5 (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int)
    (h0 : HU a0 b0)
    (h1 : HU a1 b1)
    (h2 : HU a2 b2)
    (h3 : HU a3 b3)
    (h4 : HU a4 b4)
    (h5 : HU a5 b5)
    (c0 : 2 * a0 - 2 * a1 + a2 + a3 + 2 * a4 + a5 = 0)
    (c1 : 2 * b0 - 2 * b1 + b2 + b3 + 2 * b4 + b5 = 0) : False := by
  have p0 := HU.odd h0
  have q0 := HU.bnd h0
  have p1 := HU.odd h1
  have q1 := HU.bnd h1
  have p2 := HU.odd h2
  have q2 := HU.bnd h2
  have p3 := HU.odd h3
  have q3 := HU.bnd h3
  have p4 := HU.odd h4
  have q4 := HU.bnd h4
  have p5 := HU.odd h5
  have q5 := HU.bnd h5
  omega

theorem rt_v6 (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int)
    (h0 : HU a0 b0)
    (h1 : HU a1 b1)
    (h2 : HU a2 b2)
    (h3 : HU a3 b3)
    (h4 : HU a4 b4)
    (h5 : HU a5 b5)
    (c0 : -2 * a0 + 2 * a1 - a2 - a3 + a4 + 2 * a5 = 0)
    (c1 : -2 * b0 + 2 * b1 - b2 - b3 + b4 + 2 * b5 = 0) : False := by
  have p0 := HU.odd h0
  have q0 := HU.bnd h0
  have p1 := HU.odd h1
  have q1 := HU.bnd h1
  have p2 := HU.odd h2
  have q2 := HU.bnd h2
  have p3 := HU.odd h3
  have q3 := HU.bnd h3
  have p4 := HU.odd h4
  have q4 := HU.bnd h4
  have p5 := HU.odd h5
  have q5 := HU.bnd h5
  omega

theorem rt_v7 (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int)
    (h0 : HU a0 b0)
    (h1 : HU a1 b1)
    (h2 : HU a2 b2)
    (h3 : HU a3 b3)
    (h4 : HU a4 b4)
    (h5 : HU a5 b5)
    (c0 : -2 * a0 + 2 * a1 - a2 - a3 + 2 * a5 = 0)
    (c1 : -2 * b0 + 2 * b1 - b2 - b3 + 2 * b5 = 0)
    (d_lb_ra : -a1 + a3 ≠ 0 ∨ -b1 + b3 ≠ 0)
    (d_sa_r5 : a0 + a2 ≠ 0 ∨ b0 + b2 ≠ 0)
    (d_sb_rc : -a3 + a5 ≠ 0 ∨ -b3 + b5 ≠ 0) : False := by
  have p0 := HU.odd h0
  have q0 := HU.bnd h0
  have p1 := HU.odd h1
  have q1 := HU.bnd h1
  have p2 := HU.odd h2
  have q2 := HU.bnd h2
  have p3 := HU.odd h3
  have q3 := HU.bnd h3
  have p4 := HU.odd h4
  have q4 := HU.bnd h4
  have p5 := HU.odd h5
  have q5 := HU.bnd h5
  rcases h5 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact absurd d_sb_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c1 (by decide)
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_sa_r5 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · exact absurd d_sb_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c1 (by decide)
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c1 (by decide)
          · exact absurd d_sa_r5 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
    · exact absurd d_sb_rc (by decide)
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
      · exact absurd d_lb_ra (by decide)
  · rcases h3 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · rcases h2 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
          · exact absurd c0 (by decide)
          · exact absurd d_sa_r5 (by decide)
          · exact absurd c0 (by decide)
          · exact absurd c0 (by decide)
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
    · rcases h1 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · rcases h0 with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
        · clear d_lb_ra d_sa_r5 d_sb_rc
          omega
      · exact absurd d_lb_ra (by decide)
      · clear d_lb_ra d_sa_r5 d_sb_rc
        omega
    · exact absurd d_sb_rc (by decide)

theorem rt_v8 (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 : Int)
    (h0 : HU a0 b0)
    (h1 : HU a1 b1)
    (h2 : HU a2 b2)
    (h3 : HU a3 b3)
    (h4 : HU a4 b4)
    (h5 : HU a5 b5)
    (c0 : -2 * a0 - 2 * a1 - a2 - a3 - a4 + 2 * a5 = 0)
    (c1 : -2 * b0 - 2 * b1 - b2 - b3 - b4 + 2 * b5 = 0) : False := by
  have p0 := HU.odd h0
  have q0 := HU.bnd h0
  have p1 := HU.odd h1
  have q1 := HU.bnd h1
  have p2 := HU.odd h2
  have q2 := HU.bnd h2
  have p3 := HU.odd h3
  have q3 := HU.bnd h3
  have p4 := HU.odd h4
  have q4 := HU.bnd h4
  have p5 := HU.odd h5
  have q5 := HU.bnd h5
  omega

/-! ### The case split over heights and attachments -/

set_option linter.unusedVariables false in
/-- `rt_geom`, lever `a` on `sa`, `R(10)` driving `sb`
(generated by `tools/geo_bound/g5a_rt_geom.py`). -/
theorem rt_geom_1 {sa sb sc sd t5 t3 la lb ra rc ba bc r5 : Pos}
    (h1 : Rep r5 t5 sd) (h2 : Hang t5 sa) (h3 : Above t3 sb) (h4 : Hang t3 sc)
    (h5 : Hang la sa ∧ Rep ra ba sb)
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h7 : Same ba la ∨ Same ba sa) (h8 : Same bc lb ∨ Same bc sc)
    (d_sa_r5 : Diff sa r5)
    (d_sb_rc : Diff sb rc)
    (d_t5_la : Diff t5 la)
    (d_t3_lb : Diff t3 lb)
    (d_t3_rc : Diff t3 rc)
    (d_lb_ra : Diff lb ra)
    (d_rc_r5 : Diff rc r5) : False := by
  obtain ⟨⟨e2, o1⟩, e3, l4, l5⟩ := h1
  obtain ⟨e7, e8, e9⟩ := h3
  obtain ⟨o11 ,⟨⟨e13, o12⟩, e14, l15, l16⟩⟩ := h5
  rcases h2 with ⟨e20, e21, e22⟩ | ⟨e24, o23⟩
  · rcases o11 with ⟨e25, e26, e27⟩ | ⟨e29, o28⟩
    · clear o1 h4 o12 h6 h7 h8
      exact absurd d_t5_la (by unfold Diff; omega)
    · rcases h4 with ⟨e30, e31, e32⟩ | ⟨e34, o33⟩
      · rcases h6 with ⟨o35 ,⟨⟨e37, o36⟩, e38, l39, l40⟩⟩ | ⟨o41 ,⟨⟨e43, o42⟩, e44, l45, l46⟩⟩
        · rcases h8 with ⟨e47, e48, e49⟩ | ⟨e50, e51, e52⟩
          · rcases o35 with ⟨e53, e54, e55⟩ | ⟨e57, o56⟩
            · clear o1 o12 h7 o28 o36
              exact absurd d_t3_lb (by unfold Diff; omega)
            · rcases h7 with ⟨e58, e59, e60⟩ | ⟨e61, e62, e63⟩
              · clear o1 o12 o28 o36 o56
                omega
              · clear o1 o12 o28 o36 o56
                omega
          · rcases h7 with ⟨e64, e65, e66⟩ | ⟨e67, e68, e69⟩
            · clear o1 o12 o28 o35 o36
              omega
            · clear o1 o12 o28 o35 o36
              omega
        · rcases h7 with ⟨e70, e71, e72⟩ | ⟨e73, e74, e75⟩
          · rcases h8 with ⟨e76, e77, e78⟩ | ⟨e79, e80, e81⟩
            · rcases o41 with ⟨e82, e83, e84⟩ | ⟨e86, o85⟩
              · clear o1 o12 o28 o42
                omega
              · clear o1 o12 o28 o42 o85
                omega
            · rcases o41 with ⟨e87, e88, e89⟩ | ⟨e91, o90⟩
              · rcases o42 with ⟨e92, e93⟩ | ⟨e94, e95⟩ | ⟨e96, e97⟩ | ⟨e98, e99⟩
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
              · rcases o42 with ⟨e100, e101⟩ | ⟨e102, e103⟩ | ⟨e104, e105⟩ | ⟨e106, e107⟩
                · clear o1 o12 o28 o90
                  omega
                · clear o1 o12 o28 o90
                  omega
                · clear o1 o12 o28 o90
                  omega
                · clear o1 o12 o28 o90
                  omega
          · rcases h8 with ⟨e108, e109, e110⟩ | ⟨e111, e112, e113⟩
            · rcases o41 with ⟨e114, e115, e116⟩ | ⟨e118, o117⟩
              · clear o1 o12 o28 o42
                omega
              · clear o1 o12 o28 o42 o117
                omega
            · rcases o41 with ⟨e119, e120, e121⟩ | ⟨e123, o122⟩
              · rcases o42 with ⟨e124, e125⟩ | ⟨e126, e127⟩ | ⟨e128, e129⟩ | ⟨e130, e131⟩
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
              · rcases o42 with ⟨e132, e133⟩ | ⟨e134, e135⟩ | ⟨e136, e137⟩ | ⟨e138, e139⟩
                · clear o1 o12 o28 o122
                  omega
                · clear o1 o12 o28 o122
                  omega
                · clear o1 o12 o28 o122
                  omega
                · clear o1 o12 o28 o122
                  omega
      · rcases h6 with ⟨o140 ,⟨⟨e142, o141⟩, e143, l144, l145⟩⟩ | ⟨o146 ,⟨⟨e148, o147⟩, e149, l150, l151⟩⟩
        · rcases h7 with ⟨e152, e153, e154⟩ | ⟨e155, e156, e157⟩
          · rcases h8 with ⟨e158, e159, e160⟩ | ⟨e161, e162, e163⟩
            · rcases o140 with ⟨e164, e165, e166⟩ | ⟨e168, o167⟩
              · clear o1 o12 o28 o33 o141
                omega
              · clear o1 o12 o28 o33 o141 o167
                omega
            · clear o1 o12 o28 o33 o140 o141
              omega
          · rcases h8 with ⟨e169, e170, e171⟩ | ⟨e172, e173, e174⟩
            · rcases o140 with ⟨e175, e176, e177⟩ | ⟨e179, o178⟩
              · clear o1 o12 o28 o33 o141
                omega
              · clear o1 o12 o28 o33 o141 o178
                omega
            · clear o1 o12 o28 o33 o140 o141
              omega
        · rcases h7 with ⟨e180, e181, e182⟩ | ⟨e183, e184, e185⟩
          · rcases h8 with ⟨e186, e187, e188⟩ | ⟨e189, e190, e191⟩
            · rcases o146 with ⟨e192, e193, e194⟩ | ⟨e196, o195⟩
              · clear o1 o12 o28 o33 o147
                omega
              · clear o1 o12 o28 o33 o147 o195
                omega
            · rcases o146 with ⟨e197, e198, e199⟩ | ⟨e201, o200⟩
              · rcases o147 with ⟨e202, e203⟩ | ⟨e204, e205⟩ | ⟨e206, e207⟩ | ⟨e208, e209⟩
                · clear o1 o12 o28 o33
                  omega
                · clear o1 o12 o28 o33
                  omega
                · clear o1 o12 o28 o33
                  omega
                · clear o1 o12 o28 o33
                  omega
              · rcases o147 with ⟨e210, e211⟩ | ⟨e212, e213⟩ | ⟨e214, e215⟩ | ⟨e216, e217⟩
                · clear o1 o12 o28 o33 o200
                  omega
                · clear o1 o12 o28 o33 o200
                  omega
                · clear o1 o12 o28 o33 o200
                  omega
                · clear o1 o12 o28 o33 o200
                  omega
          · rcases h8 with ⟨e218, e219, e220⟩ | ⟨e221, e222, e223⟩
            · rcases o146 with ⟨e224, e225, e226⟩ | ⟨e228, o227⟩
              · clear o1 o12 o28 o33 o147
                omega
              · clear o1 o12 o28 o33 o147 o227
                omega
            · rcases o146 with ⟨e229, e230, e231⟩ | ⟨e233, o232⟩
              · rcases o147 with ⟨e234, e235⟩ | ⟨e236, e237⟩ | ⟨e238, e239⟩ | ⟨e240, e241⟩
                · clear o1 o12 o28 o33
                  omega
                · clear o1 o12 o28 o33
                  omega
                · clear o1 o12 o28 o33
                  omega
                · clear o1 o12 o28 o33
                  omega
              · rcases o147 with ⟨e242, e243⟩ | ⟨e244, e245⟩ | ⟨e246, e247⟩ | ⟨e248, e249⟩
                · clear o1 o12 o28 o33 o232
                  omega
                · clear o1 o12 o28 o33 o232
                  omega
                · clear o1 o12 o28 o33 o232
                  omega
                · clear o1 o12 o28 o33 o232
                  omega
  · rcases h4 with ⟨e250, e251, e252⟩ | ⟨e254, o253⟩
    · rcases h6 with ⟨o255 ,⟨⟨e257, o256⟩, e258, l259, l260⟩⟩ | ⟨o261 ,⟨⟨e263, o262⟩, e264, l265, l266⟩⟩
      · rcases o255 with ⟨e267, e268, e269⟩ | ⟨e271, o270⟩
        · clear o1 o11 o12 h7 h8 o23 o256
          exact absurd d_t3_lb (by unfold Diff; omega)
        · rcases h7 with ⟨e272, e273, e274⟩ | ⟨e275, e276, e277⟩
          · rcases o11 with ⟨e278, e279, e280⟩ | ⟨e282, o281⟩
            · rcases h8 with ⟨e283, e284, e285⟩ | ⟨e286, e287, e288⟩
              · clear o1 o12 o23 o256 o270
                omega
              · clear o1 o12 o23 o256 o270
                omega
            · rcases h8 with ⟨e289, e290, e291⟩ | ⟨e292, e293, e294⟩
              · clear o1 o12 o23 o256 o270 o281
                omega
              · clear o1 o12 o23 o256 o270 o281
                omega
          · rcases h8 with ⟨e295, e296, e297⟩ | ⟨e298, e299, e300⟩
            · clear o1 o11 o12 o23 o256 o270
              omega
            · clear o1 o11 o12 o23 o256 o270
              omega
      · rcases o11 with ⟨e301, e302, e303⟩ | ⟨e305, o304⟩
        · rcases h7 with ⟨e306, e307, e308⟩ | ⟨e309, e310, e311⟩
          · rcases h8 with ⟨e312, e313, e314⟩ | ⟨e315, e316, e317⟩
            · rcases o261 with ⟨e318, e319, e320⟩ | ⟨e322, o321⟩
              · clear o1 o12 o23 o262
                omega
              · clear o1 o12 o23 o262 o321
                omega
            · rcases o261 with ⟨e323, e324, e325⟩ | ⟨e327, o326⟩
              · rcases o262 with ⟨e328, e329⟩ | ⟨e330, e331⟩ | ⟨e332, e333⟩ | ⟨e334, e335⟩
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
              · rcases o262 with ⟨e336, e337⟩ | ⟨e338, e339⟩ | ⟨e340, e341⟩ | ⟨e342, e343⟩
                · clear o1 o12 o23 o326
                  omega
                · clear o1 o12 o23 o326
                  omega
                · clear o1 o12 o23 o326
                  omega
                · clear o1 o12 o23 o326
                  omega
          · rcases h8 with ⟨e344, e345, e346⟩ | ⟨e347, e348, e349⟩
            · rcases o261 with ⟨e350, e351, e352⟩ | ⟨e354, o353⟩
              · clear o1 o12 o23 o262
                omega
              · clear o1 o12 o23 o262 o353
                omega
            · rcases o261 with ⟨e355, e356, e357⟩ | ⟨e359, o358⟩
              · rcases o262 with ⟨e360, e361⟩ | ⟨e362, e363⟩ | ⟨e364, e365⟩ | ⟨e366, e367⟩
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
              · rcases o262 with ⟨e368, e369⟩ | ⟨e370, e371⟩ | ⟨e372, e373⟩ | ⟨e374, e375⟩
                · clear o1 o12 o23 o358
                  omega
                · clear o1 o12 o23 o358
                  omega
                · clear o1 o12 o23 o358
                  omega
                · clear o1 o12 o23 o358
                  omega
        · rcases h7 with ⟨e376, e377, e378⟩ | ⟨e379, e380, e381⟩
          · rcases h8 with ⟨e382, e383, e384⟩ | ⟨e385, e386, e387⟩
            · rcases o261 with ⟨e388, e389, e390⟩ | ⟨e392, o391⟩
              · clear o1 o12 o23 o262 o304
                omega
              · clear o1 o12 o23 o262 o304 o391
                omega
            · rcases o261 with ⟨e393, e394, e395⟩ | ⟨e397, o396⟩
              · rcases o262 with ⟨e398, e399⟩ | ⟨e400, e401⟩ | ⟨e402, e403⟩ | ⟨e404, e405⟩
                · clear o1 o12 o23 o304
                  omega
                · clear o1 o12 o23 o304
                  omega
                · clear o1 o12 o23 o304
                  omega
                · clear o1 o12 o23 o304
                  omega
              · rcases o262 with ⟨e406, e407⟩ | ⟨e408, e409⟩ | ⟨e410, e411⟩ | ⟨e412, e413⟩
                · clear o1 o12 o23 o304 o396
                  omega
                · clear o1 o12 o23 o304 o396
                  omega
                · clear o1 o12 o23 o304 o396
                  omega
                · clear o1 o12 o23 o304 o396
                  omega
          · rcases h8 with ⟨e414, e415, e416⟩ | ⟨e417, e418, e419⟩
            · rcases o261 with ⟨e420, e421, e422⟩ | ⟨e424, o423⟩
              · clear o1 o12 o23 o262 o304
                omega
              · clear o1 o12 o23 o262 o304 o423
                omega
            · rcases o261 with ⟨e425, e426, e427⟩ | ⟨e429, o428⟩
              · rcases o262 with ⟨e430, e431⟩ | ⟨e432, e433⟩ | ⟨e434, e435⟩ | ⟨e436, e437⟩
                · clear o1 o12 o23 o304
                  omega
                · clear o1 o12 o23 o304
                  omega
                · clear o1 o12 o23 o304
                  omega
                · clear o1 o12 o23 o304
                  omega
              · rcases o262 with ⟨e438, e439⟩ | ⟨e440, e441⟩ | ⟨e442, e443⟩ | ⟨e444, e445⟩
                · clear o1 o12 o23 o304 o428
                  omega
                · clear o1 o12 o23 o304 o428
                  omega
                · clear o1 o12 o23 o304 o428
                  omega
                · clear o1 o12 o23 o304 o428
                  omega
    · rcases o11 with ⟨e446, e447, e448⟩ | ⟨e450, o449⟩
      · rcases h6 with ⟨o451 ,⟨⟨e453, o452⟩, e454, l455, l456⟩⟩ | ⟨o457 ,⟨⟨e459, o458⟩, e460, l461, l462⟩⟩
        · rcases h7 with ⟨e463, e464, e465⟩ | ⟨e466, e467, e468⟩
          · rcases h8 with ⟨e469, e470, e471⟩ | ⟨e472, e473, e474⟩
            · rcases o451 with ⟨e475, e476, e477⟩ | ⟨e479, o478⟩
              · clear o1 o12 o23 o253 o452
                omega
              · exact rt_v1 (t5.x - r5.x) (t5.y - r5.y) (ba.x - ra.x) (ba.y - ra.y) (sa.x - t5.x) (sa.y - t5.y) (sc.x - t3.x) (sc.y - t3.y) (bc.x - rc.x) (bc.y - rc.y) (sc.x - lb.x) (sc.y - lb.y)
                  o1 o12 o23 o253 o452 o478 (by omega) (by omega)
            · rcases o451 with ⟨e480, e481, e482⟩ | ⟨e484, o483⟩
              · exact rt_v2 (t5.x - r5.x) (t5.y - r5.y) (ba.x - ra.x) (ba.y - ra.y) (sa.x - t5.x) (sa.y - t5.y) (sc.x - t3.x) (sc.y - t3.y) (bc.x - rc.x) (bc.y - rc.y)
                  o1 o12 o23 o253 o452 (by omega) (by omega)
                  (by unfold Diff at d_lb_ra; omega) (by unfold Diff at d_sa_r5; omega) (by unfold Diff at d_t3_rc; omega)
              · exact rt_v3 (t5.x - r5.x) (t5.y - r5.y) (ba.x - ra.x) (ba.y - ra.y) (sa.x - t5.x) (sa.y - t5.y) (sc.x - t3.x) (sc.y - t3.y) (bc.x - rc.x) (bc.y - rc.y) (sc.x - lb.x) (sc.y - lb.y)
                  o1 o12 o23 o253 o452 o483 (by omega) (by omega)
                  (by unfold Diff at d_rc_r5; omega) (by unfold Diff at d_sa_r5; omega) (by unfold Diff at d_t3_rc; omega)
          · rcases h8 with ⟨e485, e486, e487⟩ | ⟨e488, e489, e490⟩
            · rcases o451 with ⟨e491, e492, e493⟩ | ⟨e495, o494⟩
              · exact rt_v4 (t5.x - r5.x) (t5.y - r5.y) (ba.x - ra.x) (ba.y - ra.y) (sa.x - t5.x) (sa.y - t5.y) (sc.x - t3.x) (sc.y - t3.y) (bc.x - rc.x) (bc.y - rc.y)
                  o1 o12 o23 o253 o452 (by omega) (by omega)
                  (by unfold Diff at d_lb_ra; omega) (by unfold Diff at d_sa_r5; omega) (by unfold Diff at d_sb_rc; omega)
              · clear o1 o12 o23 o253 o452 o494
                omega
            · clear o1 o12 o23 o253 o451 o452
              omega
        · rcases h7 with ⟨e496, e497, e498⟩ | ⟨e499, e500, e501⟩
          · rcases h8 with ⟨e502, e503, e504⟩ | ⟨e505, e506, e507⟩
            · rcases o457 with ⟨e508, e509, e510⟩ | ⟨e512, o511⟩
              · clear o1 o12 o23 o253 o458
                omega
              · exact rt_v5 (t5.x - r5.x) (t5.y - r5.y) (ba.x - ra.x) (ba.y - ra.y) (sa.x - t5.x) (sa.y - t5.y) (sc.x - t3.x) (sc.y - t3.y) (bc.x - rc.x) (bc.y - rc.y) (sd.x - lb.x) (sd.y - lb.y)
                  o1 o12 o23 o253 o458 o511 (by omega) (by omega)
            · rcases o457 with ⟨e513, e514, e515⟩ | ⟨e517, o516⟩
              · rcases o458 with ⟨e518, e519⟩ | ⟨e520, e521⟩ | ⟨e522, e523⟩ | ⟨e524, e525⟩
                · clear o1 o12 o23 o253
                  omega
                · clear o1 o12 o23 o253
                  omega
                · clear o1 o12 o23 o253
                  omega
                · clear o1 o12 o23 o253
                  omega
              · rcases o458 with ⟨e526, e527⟩ | ⟨e528, e529⟩ | ⟨e530, e531⟩ | ⟨e532, e533⟩
                · clear o1 o12 o23 o253 o516
                  omega
                · clear o1 o12 o23 o253 o516
                  omega
                · clear o1 o12 o23 o253 o516
                  omega
                · clear o1 o12 o23 o253 o516
                  omega
          · rcases h8 with ⟨e534, e535, e536⟩ | ⟨e537, e538, e539⟩
            · rcases o457 with ⟨e540, e541, e542⟩ | ⟨e544, o543⟩
              · clear o1 o12 o23 o253 o458
                omega
              · clear o1 o12 o23 o253 o458 o543
                omega
            · rcases o457 with ⟨e545, e546, e547⟩ | ⟨e549, o548⟩
              · rcases o458 with ⟨e550, e551⟩ | ⟨e552, e553⟩ | ⟨e554, e555⟩ | ⟨e556, e557⟩
                · clear o1 o12 o23 o253
                  omega
                · clear o1 o12 o23 o253
                  omega
                · clear o1 o12 o23 o253
                  omega
                · clear o1 o12 o23 o253
                  omega
              · rcases o458 with ⟨e558, e559⟩ | ⟨e560, e561⟩ | ⟨e562, e563⟩ | ⟨e564, e565⟩
                · clear o1 o12 o23 o253 o548
                  omega
                · clear o1 o12 o23 o253 o548
                  omega
                · clear o1 o12 o23 o253 o548
                  omega
                · clear o1 o12 o23 o253 o548
                  omega
      · rcases h6 with ⟨o566 ,⟨⟨e568, o567⟩, e569, l570, l571⟩⟩ | ⟨o572 ,⟨⟨e574, o573⟩, e575, l576, l577⟩⟩
        · rcases h7 with ⟨e578, e579, e580⟩ | ⟨e581, e582, e583⟩
          · rcases h8 with ⟨e584, e585, e586⟩ | ⟨e587, e588, e589⟩
            · rcases o566 with ⟨e590, e591, e592⟩ | ⟨e594, o593⟩
              · exact rt_v6 (t5.x - r5.x) (t5.y - r5.y) (ba.x - ra.x) (ba.y - ra.y) (sa.x - t5.x) (sa.y - t5.y) (sc.x - t3.x) (sc.y - t3.y) (sa.x - la.x) (sa.y - la.y) (bc.x - rc.x) (bc.y - rc.y)
                  o1 o12 o23 o253 o449 o567 (by omega) (by omega)
              · clear o1 o12 o23 o253 o449 o567 o593
                omega
            · clear o1 o12 o23 o253 o449 o566 o567
              omega
          · rcases h8 with ⟨e595, e596, e597⟩ | ⟨e598, e599, e600⟩
            · rcases o566 with ⟨e601, e602, e603⟩ | ⟨e605, o604⟩
              · exact rt_v7 (t5.x - r5.x) (t5.y - r5.y) (ba.x - ra.x) (ba.y - ra.y) (sa.x - t5.x) (sa.y - t5.y) (sc.x - t3.x) (sc.y - t3.y) (sa.x - la.x) (sa.y - la.y) (bc.x - rc.x) (bc.y - rc.y)
                  o1 o12 o23 o253 o449 o567 (by omega) (by omega)
                  (by unfold Diff at d_lb_ra; omega) (by unfold Diff at d_sa_r5; omega) (by unfold Diff at d_sb_rc; omega)
              · clear o1 o12 o23 o253 o449 o567 o604
                omega
            · clear o1 o12 o23 o253 o449 o566 o567
              omega
        · rcases h7 with ⟨e606, e607, e608⟩ | ⟨e609, e610, e611⟩
          · rcases h8 with ⟨e612, e613, e614⟩ | ⟨e615, e616, e617⟩
            · rcases o572 with ⟨e618, e619, e620⟩ | ⟨e622, o621⟩
              · clear o1 o12 o23 o253 o449 o573
                omega
              · clear o1 o12 o23 o253 o449 o573 o621
                omega
            · rcases o572 with ⟨e623, e624, e625⟩ | ⟨e627, o626⟩
              · rcases o573 with ⟨e628, e629⟩ | ⟨e630, e631⟩ | ⟨e632, e633⟩ | ⟨e634, e635⟩
                · clear o1 o12 o23 o253 o449
                  omega
                · clear o1 o12 o23 o253 o449
                  omega
                · clear o1 o12 o23 o253 o449
                  omega
                · clear o1 o12 o23 o253 o449
                  omega
              · rcases o573 with ⟨e636, e637⟩ | ⟨e638, e639⟩ | ⟨e640, e641⟩ | ⟨e642, e643⟩
                · clear o1 o12 o23 o253 o449 o626
                  omega
                · clear o1 o12 o23 o253 o449 o626
                  omega
                · clear o1 o12 o23 o253 o449 o626
                  omega
                · clear o1 o12 o23 o253 o449 o626
                  omega
          · rcases h8 with ⟨e644, e645, e646⟩ | ⟨e647, e648, e649⟩
            · rcases o572 with ⟨e650, e651, e652⟩ | ⟨e654, o653⟩
              · clear o1 o12 o23 o253 o449 o573
                omega
              · clear o1 o12 o23 o253 o449 o573 o653
                omega
            · rcases o572 with ⟨e655, e656, e657⟩ | ⟨e659, o658⟩
              · rcases o573 with ⟨e660, e661⟩ | ⟨e662, e663⟩ | ⟨e664, e665⟩ | ⟨e666, e667⟩
                · clear o1 o12 o23 o253 o449
                  omega
                · clear o1 o12 o23 o253 o449
                  omega
                · clear o1 o12 o23 o253 o449
                  omega
                · clear o1 o12 o23 o253 o449
                  omega
              · rcases o573 with ⟨e668, e669⟩ | ⟨e670, e671⟩ | ⟨e672, e673⟩ | ⟨e674, e675⟩
                · clear o1 o12 o23 o253 o449 o658
                  omega
                · clear o1 o12 o23 o253 o449 o658
                  omega
                · clear o1 o12 o23 o253 o449 o658
                  omega
                · clear o1 o12 o23 o253 o449 o658
                  omega

set_option linter.unusedVariables false in
/-- `rt_geom`, lever `a` on `sb`, `R(10)` driving `sa`
(generated by `tools/geo_bound/g5a_rt_geom.py`). -/
theorem rt_geom_2 {sa sb sc sd t5 t3 la lb ra rc ba bc r5 : Pos}
    (h1 : Rep r5 t5 sd) (h2 : Hang t5 sa) (h3 : Above t3 sb) (h4 : Hang t3 sc)
    (h5 : Hang la sb ∧ Rep ra ba sa)
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h7 : Same ba la ∨ Same ba sa) (h8 : Same bc lb ∨ Same bc sc)
    (d_sa_r5 : Diff sa r5)
    (d_sb_rc : Diff sb rc)
    (d_t5_la : Diff t5 la)
    (d_t3_lb : Diff t3 lb)
    (d_t3_rc : Diff t3 rc)
    (d_lb_ra : Diff lb ra)
    (d_rc_r5 : Diff rc r5) : False := by
  obtain ⟨⟨e2, o1⟩, e3, l4, l5⟩ := h1
  obtain ⟨e7, e8, e9⟩ := h3
  obtain ⟨o11 ,⟨⟨e13, o12⟩, e14, l15, l16⟩⟩ := h5
  rcases h2 with ⟨e20, e21, e22⟩ | ⟨e24, o23⟩
  · rcases h4 with ⟨e25, e26, e27⟩ | ⟨e29, o28⟩
    · rcases h6 with ⟨o30 ,⟨⟨e32, o31⟩, e33, l34, l35⟩⟩ | ⟨o36 ,⟨⟨e38, o37⟩, e39, l40, l41⟩⟩
      · rcases o30 with ⟨e42, e43, e44⟩ | ⟨e46, o45⟩
        · clear o1 o11 o12 h7 h8 o31
          exact absurd d_t3_lb (by unfold Diff; omega)
        · rcases o11 with ⟨e47, e48, e49⟩ | ⟨e51, o50⟩
          · rcases h7 with ⟨e52, e53, e54⟩ | ⟨e55, e56, e57⟩
            · rcases h8 with ⟨e58, e59, e60⟩ | ⟨e61, e62, e63⟩
              · clear o1 o12 o31 o45
                omega
              · clear o1 o12 o31 o45
                omega
            · rcases h8 with ⟨e64, e65, e66⟩ | ⟨e67, e68, e69⟩
              · rcases o12 with ⟨e70, e71⟩ | ⟨e72, e73⟩ | ⟨e74, e75⟩ | ⟨e76, e77⟩
                · clear o1 o31 o45
                  omega
                · clear o1 o31 o45
                  omega
                · clear o1 o31 o45
                  omega
                · clear o1 o31 o45
                  omega
              · rcases o12 with ⟨e78, e79⟩ | ⟨e80, e81⟩ | ⟨e82, e83⟩ | ⟨e84, e85⟩
                · clear o1 o31 o45
                  omega
                · clear o1 o31 o45
                  omega
                · clear o1 o31 o45
                  omega
                · clear o1 o31 o45
                  omega
          · rcases h7 with ⟨e86, e87, e88⟩ | ⟨e89, e90, e91⟩
            · rcases h8 with ⟨e92, e93, e94⟩ | ⟨e95, e96, e97⟩
              · clear o1 o12 o31 o45 o50
                omega
              · clear o1 o12 o31 o45 o50
                omega
            · rcases h8 with ⟨e98, e99, e100⟩ | ⟨e101, e102, e103⟩
              · rcases o12 with ⟨e104, e105⟩ | ⟨e106, e107⟩ | ⟨e108, e109⟩ | ⟨e110, e111⟩
                · clear o1 o31 o45 o50
                  omega
                · clear o1 o31 o45 o50
                  omega
                · clear o1 o31 o45 o50
                  omega
                · clear o1 o31 o45 o50
                  omega
              · rcases o12 with ⟨e112, e113⟩ | ⟨e114, e115⟩ | ⟨e116, e117⟩ | ⟨e118, e119⟩
                · clear o1 o31 o45 o50
                  omega
                · clear o1 o31 o45 o50
                  omega
                · clear o1 o31 o45 o50
                  omega
                · clear o1 o31 o45 o50
                  omega
      · rcases o11 with ⟨e120, e121, e122⟩ | ⟨e124, o123⟩
        · rcases h7 with ⟨e125, e126, e127⟩ | ⟨e128, e129, e130⟩
          · rcases h8 with ⟨e131, e132, e133⟩ | ⟨e134, e135, e136⟩
            · rcases o36 with ⟨e137, e138, e139⟩ | ⟨e141, o140⟩
              · clear o1 o12 o37
                omega
              · clear o1 o12 o37 o140
                omega
            · rcases o36 with ⟨e142, e143, e144⟩ | ⟨e146, o145⟩
              · rcases o37 with ⟨e147, e148⟩ | ⟨e149, e150⟩ | ⟨e151, e152⟩ | ⟨e153, e154⟩
                · clear o1 o12
                  omega
                · clear o1 o12
                  omega
                · clear o1 o12
                  omega
                · clear o1 o12
                  omega
              · rcases o37 with ⟨e155, e156⟩ | ⟨e157, e158⟩ | ⟨e159, e160⟩ | ⟨e161, e162⟩
                · clear o1 o12 o145
                  omega
                · clear o1 o12 o145
                  omega
                · clear o1 o12 o145
                  omega
                · clear o1 o12 o145
                  omega
          · rcases h8 with ⟨e163, e164, e165⟩ | ⟨e166, e167, e168⟩
            · rcases o36 with ⟨e169, e170, e171⟩ | ⟨e173, o172⟩
              · rcases o12 with ⟨e174, e175⟩ | ⟨e176, e177⟩ | ⟨e178, e179⟩ | ⟨e180, e181⟩
                · clear o1 o37
                  omega
                · clear o1 o37
                  omega
                · clear o1 o37
                  omega
                · clear o1 o37
                  omega
              · rcases o12 with ⟨e182, e183⟩ | ⟨e184, e185⟩ | ⟨e186, e187⟩ | ⟨e188, e189⟩
                · clear o1 o37 o172
                  omega
                · clear o1 o37 o172
                  omega
                · clear o1 o37 o172
                  omega
                · clear o1 o37 o172
                  omega
            · rcases o36 with ⟨e190, e191, e192⟩ | ⟨e194, o193⟩
              · rcases o12 with ⟨e195, e196⟩ | ⟨e197, e198⟩ | ⟨e199, e200⟩ | ⟨e201, e202⟩
                · clear o1 o37
                  omega
                · clear o1 o37
                  omega
                · clear o1 o37
                  omega
                · clear o1 o37
                  omega
              · rcases o12 with ⟨e203, e204⟩ | ⟨e205, e206⟩ | ⟨e207, e208⟩ | ⟨e209, e210⟩
                · clear o1 o37 o193
                  omega
                · clear o1 o37 o193
                  omega
                · clear o1 o37 o193
                  omega
                · clear o1 o37 o193
                  omega
        · rcases h7 with ⟨e211, e212, e213⟩ | ⟨e214, e215, e216⟩
          · rcases h8 with ⟨e217, e218, e219⟩ | ⟨e220, e221, e222⟩
            · rcases o36 with ⟨e223, e224, e225⟩ | ⟨e227, o226⟩
              · clear o1 o12 o37 o123
                omega
              · clear o1 o12 o37 o123 o226
                omega
            · rcases o36 with ⟨e228, e229, e230⟩ | ⟨e232, o231⟩
              · rcases o37 with ⟨e233, e234⟩ | ⟨e235, e236⟩ | ⟨e237, e238⟩ | ⟨e239, e240⟩
                · clear o1 o12 o123
                  omega
                · clear o1 o12 o123
                  omega
                · clear o1 o12 o123
                  omega
                · clear o1 o12 o123
                  omega
              · rcases o37 with ⟨e241, e242⟩ | ⟨e243, e244⟩ | ⟨e245, e246⟩ | ⟨e247, e248⟩
                · clear o1 o12 o123 o231
                  omega
                · clear o1 o12 o123 o231
                  omega
                · clear o1 o12 o123 o231
                  omega
                · clear o1 o12 o123 o231
                  omega
          · rcases h8 with ⟨e249, e250, e251⟩ | ⟨e252, e253, e254⟩
            · rcases o36 with ⟨e255, e256, e257⟩ | ⟨e259, o258⟩
              · rcases o12 with ⟨e260, e261⟩ | ⟨e262, e263⟩ | ⟨e264, e265⟩ | ⟨e266, e267⟩
                · clear o1 o37 o123
                  omega
                · clear o1 o37 o123
                  omega
                · clear o1 o37 o123
                  omega
                · clear o1 o37 o123
                  omega
              · rcases o12 with ⟨e268, e269⟩ | ⟨e270, e271⟩ | ⟨e272, e273⟩ | ⟨e274, e275⟩
                · clear o1 o37 o123 o258
                  omega
                · clear o1 o37 o123 o258
                  omega
                · clear o1 o37 o123 o258
                  omega
                · clear o1 o37 o123 o258
                  omega
            · rcases o36 with ⟨e276, e277, e278⟩ | ⟨e280, o279⟩
              · rcases o12 with ⟨e281, e282⟩ | ⟨e283, e284⟩ | ⟨e285, e286⟩ | ⟨e287, e288⟩
                · clear o1 o37 o123
                  omega
                · clear o1 o37 o123
                  omega
                · clear o1 o37 o123
                  omega
                · clear o1 o37 o123
                  omega
              · rcases o12 with ⟨e289, e290⟩ | ⟨e291, e292⟩ | ⟨e293, e294⟩ | ⟨e295, e296⟩
                · clear o1 o37 o123 o279
                  omega
                · clear o1 o37 o123 o279
                  omega
                · clear o1 o37 o123 o279
                  omega
                · clear o1 o37 o123 o279
                  omega
    · rcases o11 with ⟨e297, e298, e299⟩ | ⟨e301, o300⟩
      · rcases h6 with ⟨o302 ,⟨⟨e304, o303⟩, e305, l306, l307⟩⟩ | ⟨o308 ,⟨⟨e310, o309⟩, e311, l312, l313⟩⟩
        · rcases h7 with ⟨e314, e315, e316⟩ | ⟨e317, e318, e319⟩
          · rcases h8 with ⟨e320, e321, e322⟩ | ⟨e323, e324, e325⟩
            · rcases o302 with ⟨e326, e327, e328⟩ | ⟨e330, o329⟩
              · clear o1 o12 o28 o303
                omega
              · clear o1 o12 o28 o303 o329
                omega
            · clear o1 o12 o28 o302 o303
              omega
          · rcases h8 with ⟨e331, e332, e333⟩ | ⟨e334, e335, e336⟩
            · rcases o302 with ⟨e337, e338, e339⟩ | ⟨e341, o340⟩
              · rcases o12 with ⟨e342, e343⟩ | ⟨e344, e345⟩ | ⟨e346, e347⟩ | ⟨e348, e349⟩
                · clear o1 o28 o303
                  omega
                · clear o1 o28 o303
                  omega
                · clear o1 o28 o303
                  omega
                · clear o1 o28 o303
                  omega
              · rcases o12 with ⟨e350, e351⟩ | ⟨e352, e353⟩ | ⟨e354, e355⟩ | ⟨e356, e357⟩
                · clear o1 o28 o303 o340
                  omega
                · clear o1 o28 o303 o340
                  omega
                · clear o1 o28 o303 o340
                  omega
                · clear o1 o28 o303 o340
                  omega
            · rcases o302 with ⟨e358, e359, e360⟩ | ⟨e362, o361⟩
              · rcases o12 with ⟨e363, e364⟩ | ⟨e365, e366⟩ | ⟨e367, e368⟩ | ⟨e369, e370⟩
                · clear o1 o28 o303
                  omega
                · clear o1 o28 o303
                  omega
                · clear o1 o28 o303
                  omega
                · clear o1 o28 o303
                  omega
              · rcases o12 with ⟨e371, e372⟩ | ⟨e373, e374⟩ | ⟨e375, e376⟩ | ⟨e377, e378⟩
                · clear o1 o28 o303 o361
                  omega
                · clear o1 o28 o303 o361
                  omega
                · clear o1 o28 o303 o361
                  omega
                · clear o1 o28 o303 o361
                  omega
        · rcases h7 with ⟨e379, e380, e381⟩ | ⟨e382, e383, e384⟩
          · rcases h8 with ⟨e385, e386, e387⟩ | ⟨e388, e389, e390⟩
            · rcases o308 with ⟨e391, e392, e393⟩ | ⟨e395, o394⟩
              · clear o1 o12 o28 o309
                omega
              · clear o1 o12 o28 o309 o394
                omega
            · rcases o308 with ⟨e396, e397, e398⟩ | ⟨e400, o399⟩
              · rcases o309 with ⟨e401, e402⟩ | ⟨e403, e404⟩ | ⟨e405, e406⟩ | ⟨e407, e408⟩
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
                · clear o1 o12 o28
                  omega
              · rcases o309 with ⟨e409, e410⟩ | ⟨e411, e412⟩ | ⟨e413, e414⟩ | ⟨e415, e416⟩
                · clear o1 o12 o28 o399
                  omega
                · clear o1 o12 o28 o399
                  omega
                · clear o1 o12 o28 o399
                  omega
                · clear o1 o12 o28 o399
                  omega
          · rcases h8 with ⟨e417, e418, e419⟩ | ⟨e420, e421, e422⟩
            · rcases o308 with ⟨e423, e424, e425⟩ | ⟨e427, o426⟩
              · rcases o12 with ⟨e428, e429⟩ | ⟨e430, e431⟩ | ⟨e432, e433⟩ | ⟨e434, e435⟩
                · clear o1 o28 o309
                  omega
                · clear o1 o28 o309
                  omega
                · clear o1 o28 o309
                  omega
                · clear o1 o28 o309
                  omega
              · rcases o12 with ⟨e436, e437⟩ | ⟨e438, e439⟩ | ⟨e440, e441⟩ | ⟨e442, e443⟩
                · clear o1 o28 o309 o426
                  omega
                · clear o1 o28 o309 o426
                  omega
                · clear o1 o28 o309 o426
                  omega
                · clear o1 o28 o309 o426
                  omega
            · rcases o308 with ⟨e444, e445, e446⟩ | ⟨e448, o447⟩
              · rcases o12 with ⟨e449, e450⟩ | ⟨e451, e452⟩ | ⟨e453, e454⟩ | ⟨e455, e456⟩
                · clear o1 o28 o309
                  omega
                · clear o1 o28 o309
                  omega
                · clear o1 o28 o309
                  omega
                · clear o1 o28 o309
                  omega
              · rcases o12 with ⟨e457, e458⟩ | ⟨e459, e460⟩ | ⟨e461, e462⟩ | ⟨e463, e464⟩
                · clear o1 o28 o309 o447
                  omega
                · clear o1 o28 o309 o447
                  omega
                · clear o1 o28 o309 o447
                  omega
                · clear o1 o28 o309 o447
                  omega
      · rcases h6 with ⟨o465 ,⟨⟨e467, o466⟩, e468, l469, l470⟩⟩ | ⟨o471 ,⟨⟨e473, o472⟩, e474, l475, l476⟩⟩
        · rcases h7 with ⟨e477, e478, e479⟩ | ⟨e480, e481, e482⟩
          · rcases h8 with ⟨e483, e484, e485⟩ | ⟨e486, e487, e488⟩
            · rcases o465 with ⟨e489, e490, e491⟩ | ⟨e493, o492⟩
              · clear o1 o12 o28 o300 o466
                omega
              · clear o1 o12 o28 o300 o466 o492
                omega
            · clear o1 o12 o28 o300 o465 o466
              omega
          · rcases h8 with ⟨e494, e495, e496⟩ | ⟨e497, e498, e499⟩
            · rcases o465 with ⟨e500, e501, e502⟩ | ⟨e504, o503⟩
              · rcases o12 with ⟨e505, e506⟩ | ⟨e507, e508⟩ | ⟨e509, e510⟩ | ⟨e511, e512⟩
                · clear o1 o28 o300 o466
                  omega
                · clear o1 o28 o300 o466
                  omega
                · clear o1 o28 o300 o466
                  omega
                · clear o1 o28 o300 o466
                  omega
              · rcases o12 with ⟨e513, e514⟩ | ⟨e515, e516⟩ | ⟨e517, e518⟩ | ⟨e519, e520⟩
                · clear o1 o28 o300 o466 o503
                  omega
                · clear o1 o28 o300 o466 o503
                  omega
                · clear o1 o28 o300 o466 o503
                  omega
                · clear o1 o28 o300 o466 o503
                  omega
            · rcases o465 with ⟨e521, e522, e523⟩ | ⟨e525, o524⟩
              · rcases o12 with ⟨e526, e527⟩ | ⟨e528, e529⟩ | ⟨e530, e531⟩ | ⟨e532, e533⟩
                · clear o1 o28 o300 o466
                  omega
                · clear o1 o28 o300 o466
                  omega
                · clear o1 o28 o300 o466
                  omega
                · clear o1 o28 o300 o466
                  omega
              · rcases o12 with ⟨e534, e535⟩ | ⟨e536, e537⟩ | ⟨e538, e539⟩ | ⟨e540, e541⟩
                · clear o1 o28 o300 o466 o524
                  omega
                · clear o1 o28 o300 o466 o524
                  omega
                · clear o1 o28 o300 o466 o524
                  omega
                · clear o1 o28 o300 o466 o524
                  omega
        · rcases h7 with ⟨e542, e543, e544⟩ | ⟨e545, e546, e547⟩
          · rcases h8 with ⟨e548, e549, e550⟩ | ⟨e551, e552, e553⟩
            · rcases o471 with ⟨e554, e555, e556⟩ | ⟨e558, o557⟩
              · clear o1 o12 o28 o300 o472
                omega
              · clear o1 o12 o28 o300 o472 o557
                omega
            · rcases o471 with ⟨e559, e560, e561⟩ | ⟨e563, o562⟩
              · rcases o472 with ⟨e564, e565⟩ | ⟨e566, e567⟩ | ⟨e568, e569⟩ | ⟨e570, e571⟩
                · clear o1 o12 o28 o300
                  omega
                · clear o1 o12 o28 o300
                  omega
                · clear o1 o12 o28 o300
                  omega
                · clear o1 o12 o28 o300
                  omega
              · rcases o472 with ⟨e572, e573⟩ | ⟨e574, e575⟩ | ⟨e576, e577⟩ | ⟨e578, e579⟩
                · clear o1 o12 o28 o300 o562
                  omega
                · clear o1 o12 o28 o300 o562
                  omega
                · clear o1 o12 o28 o300 o562
                  omega
                · clear o1 o12 o28 o300 o562
                  omega
          · rcases h8 with ⟨e580, e581, e582⟩ | ⟨e583, e584, e585⟩
            · rcases o471 with ⟨e586, e587, e588⟩ | ⟨e590, o589⟩
              · rcases o12 with ⟨e591, e592⟩ | ⟨e593, e594⟩ | ⟨e595, e596⟩ | ⟨e597, e598⟩
                · clear o1 o28 o300 o472
                  omega
                · clear o1 o28 o300 o472
                  omega
                · clear o1 o28 o300 o472
                  omega
                · clear o1 o28 o300 o472
                  omega
              · rcases o12 with ⟨e599, e600⟩ | ⟨e601, e602⟩ | ⟨e603, e604⟩ | ⟨e605, e606⟩
                · clear o1 o28 o300 o472 o589
                  omega
                · clear o1 o28 o300 o472 o589
                  omega
                · clear o1 o28 o300 o472 o589
                  omega
                · clear o1 o28 o300 o472 o589
                  omega
            · rcases o471 with ⟨e607, e608, e609⟩ | ⟨e611, o610⟩
              · rcases o12 with ⟨e612, e613⟩ | ⟨e614, e615⟩ | ⟨e616, e617⟩ | ⟨e618, e619⟩
                · clear o1 o28 o300 o472
                  omega
                · clear o1 o28 o300 o472
                  omega
                · clear o1 o28 o300 o472
                  omega
                · clear o1 o28 o300 o472
                  omega
              · rcases o12 with ⟨e620, e621⟩ | ⟨e622, e623⟩ | ⟨e624, e625⟩ | ⟨e626, e627⟩
                · clear o1 o28 o300 o472 o610
                  omega
                · clear o1 o28 o300 o472 o610
                  omega
                · clear o1 o28 o300 o472 o610
                  omega
                · clear o1 o28 o300 o472 o610
                  omega
  · rcases h4 with ⟨e628, e629, e630⟩ | ⟨e632, o631⟩
    · rcases h6 with ⟨o633 ,⟨⟨e635, o634⟩, e636, l637, l638⟩⟩ | ⟨o639 ,⟨⟨e641, o640⟩, e642, l643, l644⟩⟩
      · rcases o633 with ⟨e645, e646, e647⟩ | ⟨e649, o648⟩
        · clear o1 o11 o12 h7 h8 o23 o634
          exact absurd d_t3_lb (by unfold Diff; omega)
        · rcases o11 with ⟨e650, e651, e652⟩ | ⟨e654, o653⟩
          · rcases h7 with ⟨e655, e656, e657⟩ | ⟨e658, e659, e660⟩
            · rcases h8 with ⟨e661, e662, e663⟩ | ⟨e664, e665, e666⟩
              · clear o1 o12 o23 o634 o648
                omega
              · clear o1 o12 o23 o634 o648
                omega
            · rcases h8 with ⟨e667, e668, e669⟩ | ⟨e670, e671, e672⟩
              · rcases o12 with ⟨e673, e674⟩ | ⟨e675, e676⟩ | ⟨e677, e678⟩ | ⟨e679, e680⟩
                · clear o1 o23 o634 o648
                  omega
                · clear o1 o23 o634 o648
                  omega
                · clear o1 o23 o634 o648
                  omega
                · clear o1 o23 o634 o648
                  omega
              · rcases o12 with ⟨e681, e682⟩ | ⟨e683, e684⟩ | ⟨e685, e686⟩ | ⟨e687, e688⟩
                · clear o1 o23 o634 o648
                  omega
                · clear o1 o23 o634 o648
                  omega
                · clear o1 o23 o634 o648
                  omega
                · clear o1 o23 o634 o648
                  omega
          · rcases h7 with ⟨e689, e690, e691⟩ | ⟨e692, e693, e694⟩
            · rcases h8 with ⟨e695, e696, e697⟩ | ⟨e698, e699, e700⟩
              · clear o1 o12 o23 o634 o648 o653
                omega
              · clear o1 o12 o23 o634 o648 o653
                omega
            · rcases h8 with ⟨e701, e702, e703⟩ | ⟨e704, e705, e706⟩
              · rcases o12 with ⟨e707, e708⟩ | ⟨e709, e710⟩ | ⟨e711, e712⟩ | ⟨e713, e714⟩
                · clear o1 o23 o634 o648 o653
                  omega
                · clear o1 o23 o634 o648 o653
                  omega
                · clear o1 o23 o634 o648 o653
                  omega
                · clear o1 o23 o634 o648 o653
                  omega
              · rcases o12 with ⟨e715, e716⟩ | ⟨e717, e718⟩ | ⟨e719, e720⟩ | ⟨e721, e722⟩
                · clear o1 o23 o634 o648 o653
                  omega
                · clear o1 o23 o634 o648 o653
                  omega
                · clear o1 o23 o634 o648 o653
                  omega
                · clear o1 o23 o634 o648 o653
                  omega
      · rcases o11 with ⟨e723, e724, e725⟩ | ⟨e727, o726⟩
        · rcases h7 with ⟨e728, e729, e730⟩ | ⟨e731, e732, e733⟩
          · rcases h8 with ⟨e734, e735, e736⟩ | ⟨e737, e738, e739⟩
            · rcases o639 with ⟨e740, e741, e742⟩ | ⟨e744, o743⟩
              · clear o1 o12 o23 o640
                omega
              · clear o1 o12 o23 o640 o743
                omega
            · rcases o639 with ⟨e745, e746, e747⟩ | ⟨e749, o748⟩
              · rcases o640 with ⟨e750, e751⟩ | ⟨e752, e753⟩ | ⟨e754, e755⟩ | ⟨e756, e757⟩
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
                · clear o1 o12 o23
                  omega
              · rcases o640 with ⟨e758, e759⟩ | ⟨e760, e761⟩ | ⟨e762, e763⟩ | ⟨e764, e765⟩
                · clear o1 o12 o23 o748
                  omega
                · clear o1 o12 o23 o748
                  omega
                · clear o1 o12 o23 o748
                  omega
                · clear o1 o12 o23 o748
                  omega
          · rcases h8 with ⟨e766, e767, e768⟩ | ⟨e769, e770, e771⟩
            · rcases o639 with ⟨e772, e773, e774⟩ | ⟨e776, o775⟩
              · rcases o12 with ⟨e777, e778⟩ | ⟨e779, e780⟩ | ⟨e781, e782⟩ | ⟨e783, e784⟩
                · clear o1 o23 o640
                  omega
                · clear o1 o23 o640
                  omega
                · clear o1 o23 o640
                  omega
                · clear o1 o23 o640
                  omega
              · rcases o12 with ⟨e785, e786⟩ | ⟨e787, e788⟩ | ⟨e789, e790⟩ | ⟨e791, e792⟩
                · clear o1 o23 o640 o775
                  omega
                · clear o1 o23 o640 o775
                  omega
                · clear o1 o23 o640 o775
                  omega
                · clear o1 o23 o640 o775
                  omega
            · rcases o639 with ⟨e793, e794, e795⟩ | ⟨e797, o796⟩
              · rcases o12 with ⟨e798, e799⟩ | ⟨e800, e801⟩ | ⟨e802, e803⟩ | ⟨e804, e805⟩
                · clear o1 o23 o640
                  omega
                · clear o1 o23 o640
                  omega
                · clear o1 o23 o640
                  omega
                · clear o1 o23 o640
                  omega
              · rcases o12 with ⟨e806, e807⟩ | ⟨e808, e809⟩ | ⟨e810, e811⟩ | ⟨e812, e813⟩
                · clear o1 o23 o640 o796
                  omega
                · clear o1 o23 o640 o796
                  omega
                · clear o1 o23 o640 o796
                  omega
                · clear o1 o23 o640 o796
                  omega
        · rcases h7 with ⟨e814, e815, e816⟩ | ⟨e817, e818, e819⟩
          · rcases h8 with ⟨e820, e821, e822⟩ | ⟨e823, e824, e825⟩
            · rcases o639 with ⟨e826, e827, e828⟩ | ⟨e830, o829⟩
              · clear o1 o12 o23 o640 o726
                omega
              · clear o1 o12 o23 o640 o726 o829
                omega
            · rcases o639 with ⟨e831, e832, e833⟩ | ⟨e835, o834⟩
              · rcases o640 with ⟨e836, e837⟩ | ⟨e838, e839⟩ | ⟨e840, e841⟩ | ⟨e842, e843⟩
                · clear o1 o12 o23 o726
                  omega
                · clear o1 o12 o23 o726
                  omega
                · clear o1 o12 o23 o726
                  omega
                · clear o1 o12 o23 o726
                  omega
              · rcases o640 with ⟨e844, e845⟩ | ⟨e846, e847⟩ | ⟨e848, e849⟩ | ⟨e850, e851⟩
                · clear o1 o12 o23 o726 o834
                  omega
                · clear o1 o12 o23 o726 o834
                  omega
                · clear o1 o12 o23 o726 o834
                  omega
                · clear o1 o12 o23 o726 o834
                  omega
          · rcases h8 with ⟨e852, e853, e854⟩ | ⟨e855, e856, e857⟩
            · rcases o639 with ⟨e858, e859, e860⟩ | ⟨e862, o861⟩
              · rcases o12 with ⟨e863, e864⟩ | ⟨e865, e866⟩ | ⟨e867, e868⟩ | ⟨e869, e870⟩
                · clear o1 o23 o640 o726
                  omega
                · clear o1 o23 o640 o726
                  omega
                · clear o1 o23 o640 o726
                  omega
                · clear o1 o23 o640 o726
                  omega
              · rcases o12 with ⟨e871, e872⟩ | ⟨e873, e874⟩ | ⟨e875, e876⟩ | ⟨e877, e878⟩
                · clear o1 o23 o640 o726 o861
                  omega
                · clear o1 o23 o640 o726 o861
                  omega
                · clear o1 o23 o640 o726 o861
                  omega
                · clear o1 o23 o640 o726 o861
                  omega
            · rcases o639 with ⟨e879, e880, e881⟩ | ⟨e883, o882⟩
              · rcases o12 with ⟨e884, e885⟩ | ⟨e886, e887⟩ | ⟨e888, e889⟩ | ⟨e890, e891⟩
                · clear o1 o23 o640 o726
                  omega
                · clear o1 o23 o640 o726
                  omega
                · clear o1 o23 o640 o726
                  omega
                · clear o1 o23 o640 o726
                  omega
              · rcases o12 with ⟨e892, e893⟩ | ⟨e894, e895⟩ | ⟨e896, e897⟩ | ⟨e898, e899⟩
                · clear o1 o23 o640 o726 o882
                  omega
                · clear o1 o23 o640 o726 o882
                  omega
                · clear o1 o23 o640 o726 o882
                  omega
                · clear o1 o23 o640 o726 o882
                  omega
    · rcases o11 with ⟨e900, e901, e902⟩ | ⟨e904, o903⟩
      · rcases h6 with ⟨o905 ,⟨⟨e907, o906⟩, e908, l909, l910⟩⟩ | ⟨o911 ,⟨⟨e913, o912⟩, e914, l915, l916⟩⟩
        · rcases h7 with ⟨e917, e918, e919⟩ | ⟨e920, e921, e922⟩
          · rcases h8 with ⟨e923, e924, e925⟩ | ⟨e926, e927, e928⟩
            · rcases o905 with ⟨e929, e930, e931⟩ | ⟨e933, o932⟩
              · clear o1 o12 o23 o631 o906
                omega
              · clear o1 o12 o23 o631 o906 o932
                omega
            · clear o1 o12 o23 o631 o905 o906
              omega
          · rcases h8 with ⟨e934, e935, e936⟩ | ⟨e937, e938, e939⟩
            · rcases o905 with ⟨e940, e941, e942⟩ | ⟨e944, o943⟩
              · rcases o12 with ⟨e945, e946⟩ | ⟨e947, e948⟩ | ⟨e949, e950⟩ | ⟨e951, e952⟩
                · clear o1 o23 o631 o906
                  omega
                · clear o1 o23 o631 o906
                  omega
                · clear o1 o23 o631 o906
                  omega
                · clear o1 o23 o631 o906
                  omega
              · rcases o12 with ⟨e953, e954⟩ | ⟨e955, e956⟩ | ⟨e957, e958⟩ | ⟨e959, e960⟩
                · clear o1 o23 o631 o906 o943
                  omega
                · clear o1 o23 o631 o906 o943
                  omega
                · clear o1 o23 o631 o906 o943
                  omega
                · clear o1 o23 o631 o906 o943
                  omega
            · rcases o905 with ⟨e961, e962, e963⟩ | ⟨e965, o964⟩
              · rcases o12 with ⟨e966, e967⟩ | ⟨e968, e969⟩ | ⟨e970, e971⟩ | ⟨e972, e973⟩
                · clear o1 o23 o631 o906
                  omega
                · clear o1 o23 o631 o906
                  omega
                · clear o1 o23 o631 o906
                  omega
                · clear o1 o23 o631 o906
                  omega
              · rcases o12 with ⟨e974, e975⟩ | ⟨e976, e977⟩ | ⟨e978, e979⟩ | ⟨e980, e981⟩
                · clear o1 o23 o631 o906 o964
                  omega
                · clear o1 o23 o631 o906 o964
                  omega
                · clear o1 o23 o631 o906 o964
                  omega
                · clear o1 o23 o631 o906 o964
                  omega
        · rcases h7 with ⟨e982, e983, e984⟩ | ⟨e985, e986, e987⟩
          · rcases h8 with ⟨e988, e989, e990⟩ | ⟨e991, e992, e993⟩
            · rcases o911 with ⟨e994, e995, e996⟩ | ⟨e998, o997⟩
              · clear o1 o12 o23 o631 o912
                omega
              · clear o1 o12 o23 o631 o912 o997
                omega
            · rcases o911 with ⟨e999, e1000, e1001⟩ | ⟨e1003, o1002⟩
              · rcases o912 with ⟨e1004, e1005⟩ | ⟨e1006, e1007⟩ | ⟨e1008, e1009⟩ | ⟨e1010, e1011⟩
                · clear o1 o12 o23 o631
                  omega
                · clear o1 o12 o23 o631
                  omega
                · clear o1 o12 o23 o631
                  omega
                · clear o1 o12 o23 o631
                  omega
              · rcases o912 with ⟨e1012, e1013⟩ | ⟨e1014, e1015⟩ | ⟨e1016, e1017⟩ | ⟨e1018, e1019⟩
                · clear o1 o12 o23 o631 o1002
                  omega
                · clear o1 o12 o23 o631 o1002
                  omega
                · clear o1 o12 o23 o631 o1002
                  omega
                · clear o1 o12 o23 o631 o1002
                  omega
          · rcases h8 with ⟨e1020, e1021, e1022⟩ | ⟨e1023, e1024, e1025⟩
            · rcases o911 with ⟨e1026, e1027, e1028⟩ | ⟨e1030, o1029⟩
              · rcases o12 with ⟨e1031, e1032⟩ | ⟨e1033, e1034⟩ | ⟨e1035, e1036⟩ | ⟨e1037, e1038⟩
                · clear o1 o23 o631 o912
                  omega
                · clear o1 o23 o631 o912
                  omega
                · clear o1 o23 o631 o912
                  omega
                · clear o1 o23 o631 o912
                  omega
              · rcases o12 with ⟨e1039, e1040⟩ | ⟨e1041, e1042⟩ | ⟨e1043, e1044⟩ | ⟨e1045, e1046⟩
                · clear o1 o23 o631 o912 o1029
                  omega
                · clear o1 o23 o631 o912 o1029
                  omega
                · clear o1 o23 o631 o912 o1029
                  omega
                · clear o1 o23 o631 o912 o1029
                  omega
            · rcases o911 with ⟨e1047, e1048, e1049⟩ | ⟨e1051, o1050⟩
              · rcases o12 with ⟨e1052, e1053⟩ | ⟨e1054, e1055⟩ | ⟨e1056, e1057⟩ | ⟨e1058, e1059⟩
                · clear o1 o23 o631 o912
                  omega
                · clear o1 o23 o631 o912
                  omega
                · clear o1 o23 o631 o912
                  omega
                · clear o1 o23 o631 o912
                  omega
              · rcases o12 with ⟨e1060, e1061⟩ | ⟨e1062, e1063⟩ | ⟨e1064, e1065⟩ | ⟨e1066, e1067⟩
                · clear o1 o23 o631 o912 o1050
                  omega
                · clear o1 o23 o631 o912 o1050
                  omega
                · clear o1 o23 o631 o912 o1050
                  omega
                · clear o1 o23 o631 o912 o1050
                  omega
      · rcases h6 with ⟨o1068 ,⟨⟨e1070, o1069⟩, e1071, l1072, l1073⟩⟩ | ⟨o1074 ,⟨⟨e1076, o1075⟩, e1077, l1078, l1079⟩⟩
        · rcases h7 with ⟨e1080, e1081, e1082⟩ | ⟨e1083, e1084, e1085⟩
          · rcases h8 with ⟨e1086, e1087, e1088⟩ | ⟨e1089, e1090, e1091⟩
            · rcases o1068 with ⟨e1092, e1093, e1094⟩ | ⟨e1096, o1095⟩
              · exact rt_v8 (t5.x - r5.x) (t5.y - r5.y) (ba.x - ra.x) (ba.y - ra.y) (sa.x - t5.x) (sa.y - t5.y) (sc.x - t3.x) (sc.y - t3.y) (sb.x - la.x) (sb.y - la.y) (bc.x - rc.x) (bc.y - rc.y)
                  o1 o12 o23 o631 o903 o1069 (by omega) (by omega)
              · clear o1 o12 o23 o631 o903 o1069 o1095
                omega
            · clear o1 o12 o23 o631 o903 o1068 o1069
              omega
          · rcases h8 with ⟨e1097, e1098, e1099⟩ | ⟨e1100, e1101, e1102⟩
            · rcases o1068 with ⟨e1103, e1104, e1105⟩ | ⟨e1107, o1106⟩
              · rcases o12 with ⟨e1108, e1109⟩ | ⟨e1110, e1111⟩ | ⟨e1112, e1113⟩ | ⟨e1114, e1115⟩
                · clear o1 o23 o631 o903 o1069
                  omega
                · clear o1 o23 o631 o903 o1069
                  omega
                · clear o1 o23 o631 o903 o1069
                  omega
                · clear o1 o23 o631 o903 o1069
                  omega
              · rcases o12 with ⟨e1116, e1117⟩ | ⟨e1118, e1119⟩ | ⟨e1120, e1121⟩ | ⟨e1122, e1123⟩
                · clear o1 o23 o631 o903 o1069 o1106
                  omega
                · clear o1 o23 o631 o903 o1069 o1106
                  omega
                · clear o1 o23 o631 o903 o1069 o1106
                  omega
                · clear o1 o23 o631 o903 o1069 o1106
                  omega
            · rcases o1068 with ⟨e1124, e1125, e1126⟩ | ⟨e1128, o1127⟩
              · rcases o12 with ⟨e1129, e1130⟩ | ⟨e1131, e1132⟩ | ⟨e1133, e1134⟩ | ⟨e1135, e1136⟩
                · clear o1 o23 o631 o903 o1069
                  omega
                · clear o1 o23 o631 o903 o1069
                  omega
                · clear o1 o23 o631 o903 o1069
                  omega
                · clear o1 o23 o631 o903 o1069
                  omega
              · rcases o12 with ⟨e1137, e1138⟩ | ⟨e1139, e1140⟩ | ⟨e1141, e1142⟩ | ⟨e1143, e1144⟩
                · clear o1 o23 o631 o903 o1069 o1127
                  omega
                · clear o1 o23 o631 o903 o1069 o1127
                  omega
                · clear o1 o23 o631 o903 o1069 o1127
                  omega
                · clear o1 o23 o631 o903 o1069 o1127
                  omega
        · rcases h7 with ⟨e1145, e1146, e1147⟩ | ⟨e1148, e1149, e1150⟩
          · rcases h8 with ⟨e1151, e1152, e1153⟩ | ⟨e1154, e1155, e1156⟩
            · rcases o1074 with ⟨e1157, e1158, e1159⟩ | ⟨e1161, o1160⟩
              · clear o1 o12 o23 o631 o903 o1075
                omega
              · clear o1 o12 o23 o631 o903 o1075 o1160
                omega
            · rcases o1074 with ⟨e1162, e1163, e1164⟩ | ⟨e1166, o1165⟩
              · rcases o1075 with ⟨e1167, e1168⟩ | ⟨e1169, e1170⟩ | ⟨e1171, e1172⟩ | ⟨e1173, e1174⟩
                · clear o1 o12 o23 o631 o903
                  omega
                · clear o1 o12 o23 o631 o903
                  omega
                · clear o1 o12 o23 o631 o903
                  omega
                · clear o1 o12 o23 o631 o903
                  omega
              · rcases o1075 with ⟨e1175, e1176⟩ | ⟨e1177, e1178⟩ | ⟨e1179, e1180⟩ | ⟨e1181, e1182⟩
                · clear o1 o12 o23 o631 o903 o1165
                  omega
                · clear o1 o12 o23 o631 o903 o1165
                  omega
                · clear o1 o12 o23 o631 o903 o1165
                  omega
                · clear o1 o12 o23 o631 o903 o1165
                  omega
          · rcases h8 with ⟨e1183, e1184, e1185⟩ | ⟨e1186, e1187, e1188⟩
            · rcases o1074 with ⟨e1189, e1190, e1191⟩ | ⟨e1193, o1192⟩
              · rcases o12 with ⟨e1194, e1195⟩ | ⟨e1196, e1197⟩ | ⟨e1198, e1199⟩ | ⟨e1200, e1201⟩
                · clear o1 o23 o631 o903 o1075
                  omega
                · clear o1 o23 o631 o903 o1075
                  omega
                · clear o1 o23 o631 o903 o1075
                  omega
                · clear o1 o23 o631 o903 o1075
                  omega
              · rcases o12 with ⟨e1202, e1203⟩ | ⟨e1204, e1205⟩ | ⟨e1206, e1207⟩ | ⟨e1208, e1209⟩
                · clear o1 o23 o631 o903 o1075 o1192
                  omega
                · clear o1 o23 o631 o903 o1075 o1192
                  omega
                · clear o1 o23 o631 o903 o1075 o1192
                  omega
                · clear o1 o23 o631 o903 o1075 o1192
                  omega
            · rcases o1074 with ⟨e1210, e1211, e1212⟩ | ⟨e1214, o1213⟩
              · rcases o12 with ⟨e1215, e1216⟩ | ⟨e1217, e1218⟩ | ⟨e1219, e1220⟩ | ⟨e1221, e1222⟩
                · clear o1 o23 o631 o903 o1075
                  omega
                · clear o1 o23 o631 o903 o1075
                  omega
                · clear o1 o23 o631 o903 o1075
                  omega
                · clear o1 o23 o631 o903 o1075
                  omega
              · rcases o12 with ⟨e1223, e1224⟩ | ⟨e1225, e1226⟩ | ⟨e1227, e1228⟩ | ⟨e1229, e1230⟩
                · clear o1 o23 o631 o903 o1075 o1213
                  omega
                · clear o1 o23 o631 o903 o1075 o1213
                  omega
                · clear o1 o23 o631 o903 o1075 o1213
                  omega
                · clear o1 o23 o631 o903 o1075 o1213
                  omega

/--
**No room for `R(5)`.** The torch `t5` (`~a`) hangs on `sa` (`S(10,10)`); the repeater `r5`
(`R(5)`) reads `t5` and drives `sd` (`S(13,13)`); the torch `t3` (`~b`) is directly under `sb`
(`S(11,11)`) and hangs on `sc` (`S(12,12)`); lever `a` hangs on `sa` or `sb` and `R(10)` (`ra`,
reading `ba`) drives the other; lever `b` and `R(12)` (`rc`, reading `bc`) likewise for `sc`,
`sd`. With seven distinctness facts every placement collides. No repeater support is used.
-/
theorem rt_geom {sa sb sc sd t5 t3 la lb ra rc ba bc r5 : Pos}
    (h1 : Rep r5 t5 sd) (h2 : Hang t5 sa) (h3 : Above t3 sb) (h4 : Hang t3 sc)
    (h5 : (Hang la sa ∧ Rep ra ba sb) ∨ (Hang la sb ∧ Rep ra ba sa))
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h7 : Same ba la ∨ Same ba sa) (h8 : Same bc lb ∨ Same bc sc)
    (d_sa_r5 : Diff sa r5)
    (d_sb_rc : Diff sb rc)
    (d_t5_la : Diff t5 la)
    (d_t3_lb : Diff t3 lb)
    (d_t3_rc : Diff t3 rc)
    (d_lb_ra : Diff lb ra)
    (d_rc_r5 : Diff rc r5) : False := by
  rcases h5 with h5 | h5
  · exact rt_geom_1 h1 h2 h3 h4 h5 h6 h7 h8 d_sa_r5 d_sb_rc d_t5_la d_t3_lb d_t3_rc d_lb_ra d_rc_r5
  · exact rt_geom_2 h1 h2 h3 h4 h5 h6 h7 h8 d_sa_r5 d_sb_rc d_t5_la d_t3_lb d_t3_rc d_lb_ra d_rc_r5


/-! ## No tight layout -/

/-- **No tight layout over `xorNodesC5`.** -/
theorem xorC5_tight_false {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}
    (X : XorTightC5 w sel enc la lb) : False := by
  obtain ⟨sd, hsd⟩ := X.sd
  obtain ⟨sb, hsb⟩ := X.sb
  obtain ⟨-, -, hsdm⟩ := nodeOf_eq_S hsd
  obtain ⟨hsbw, -, hsbm⟩ := nodeOf_eq_S hsb
  obtain ⟨t5, a5, ht5, hc5, L5, -⟩ := X.torch_link hsdm.symm (Or.inl ⟨rfl, rfl⟩)
  obtain ⟨t3, a3, ht3, hc3, -, hdown⟩ := X.torch_link hsbm.symm (Or.inr ⟨rfl, rfl⟩)
  have L3' : Above t3 sb := by rw [hdown rfl]; exact above_down sb
  have hsa := X.torch_hangs ht5 hc5 (Or.inl ⟨rfl, rfl⟩)
  have hsc := X.torch_hangs ht3 hc3 (Or.inr (Or.inl ⟨rfl, rfl⟩))
  have hg2 : Hang t5 (t5.step a5.dir) := hang_attach _ a5
  have hg4 : Hang t3 (t3.step a3.dir) := hang_attach _ a3
  generalize t5.step a5.dir = sa at hg2 hsa
  generalize t3.step a3.dir = sc at hg4 hsc
  obtain ⟨hsaw, -, hsam'⟩ := nodeOf_eq_S hsa
  have hsam : smask w sel 4 sa = 10 := hsam'.symm
  have hscm : smask w sel 4 sc = 12 := (nodeOf_eq_S hsc).2.2.symm
  have Hsa := X.src3 hsam (Or.inl ⟨Or.inl rfl, rfl, rfl⟩)
  have Hsb := X.src3 hsbm.symm (Or.inl ⟨Or.inr rfl, rfl, rfl⟩)
  have Hsc := X.src3 hscm (Or.inr ⟨Or.inl rfl, rfl, rfl⟩)
  have Hsd := X.src3 hsdm.symm (Or.inr ⟨Or.inr rfl, rfl, rfl⟩)
  have hab : sa ≠ sb := fun h => by rw [h, hsb] at hsa; cases hsa
  have hcd : sc ≠ sd := fun h => by rw [h, hsd] at hsc; cases hsc
  obtain ⟨ra, d, a, hra, hrac, hla, H5⟩ := X.pair (by decide) hab Hsa Hsb
  obtain ⟨rc, d', a', hrc, hrcc, hlb, H6⟩ := X.pair (by decide) hcd Hsc Hsd
  have B5 := X.back hra hrac (Or.inl ⟨rfl, rfl⟩) hsa
  have B6 := X.back hrc hrcc (Or.inr ⟨rfl, rfl⟩) hsc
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
  have d1 : Diff ra lb := diff_of_block_ne (w := w) (by rw [hra, hlb]; simp)
  have d2 : Diff rc la := diff_of_block_ne (w := w) (by rw [hrc, hla]; simp)
  rcases link_geom L5 with L5' | ⟨r5, d5, hr5, hr5c, hrep⟩
  · -- `~a` under `S(13,13)`: G4's geometry with the repeater supports
    have hpa : w (ra.step .down) = .solid := isSolid_iff.1 (X.supp.repeater ra d hra)
    have hpc : w (rc.step .down) = .solid := isSolid_iff.1 (X.supp.repeater rc d' hrc)
    have opts : ∀ p, w p = .solid → Same p sa ∨ Same p sb ∨ Same p sc ∨ Same p sd ∨
        nodeOf w sel 4 p = some (.S 6 6) ∨ XB sd sb p := by
      intro p hp
      rcases X.solid_is hp hsa hsb hsc hsd with e | e | e | e | e | e | e
      · exact Or.inl (same_of_eq e)
      · exact Or.inr (Or.inl (same_of_eq e))
      · exact Or.inr (Or.inr (Or.inl (same_of_eq e)))
      · exact Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq e))))
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl e))))
      all_goals
        refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_))))
      · obtain ⟨q, qa, -, -, hL, hn⟩ := X.extra_link e (Or.inl ⟨rfl, rfl⟩)
        have hh : Hang q sd := by
          have := hang_attach q qa; rw [X.uniq _ _ _ hn hsd] at this; exact this
        rcases link_geom hL with h | ⟨r, -, -, -, h⟩
        · exact ⟨q, q, Or.inl hh, Or.inl h⟩
        · exact ⟨q, r, Or.inl hh, Or.inr h⟩
      · obtain ⟨q, qa, -, -, hL, hn⟩ := X.extra_link e (Or.inr ⟨rfl, rfl⟩)
        have hh : Hang q sb := by
          have := hang_attach q qa; rw [X.uniq _ _ _ hn hsb] at this; exact this
        rcases link_geom hL with h | ⟨r, -, -, -, h⟩
        · exact ⟨q, q, Or.inr hh, Or.inl h⟩
        · exact ⟨q, r, Or.inr hh, Or.inr h⟩
    have hE : nodeOf w sel 4 (ra.step .down) = some (.S 6 6) →
        nodeOf w sel 4 (rc.step .down) = some (.S 6 6) → Same (ra.step .down) (rc.step .down) :=
      fun e1 e2 => same_of_eq (X.uniq _ _ _ e1 e2)
    exact c_geom_TT L5' hg2 L3' hg4 h5 h6 h7 h8 (above_down ra) (above_down rc)
      (opts _ hpa) (opts _ hpc) hE d1 d2
  · -- `~a` through `R(5)`: the adjacency facts collide
    obtain ⟨b, hb⟩ := X.la_sw
    obtain ⟨b', hb'⟩ := X.lb_sw
    have hr5c' : cls w sel 4 r5 = 5 := by rw [hr5c, hc5]
    exact rt_geom hrep hg2 L3' hg4 h5 h6 h7 h8
      (d_sa_r5 := diff_of_block_ne (w := w) (by rw [hsaw, hr5]; simp))
      (d_sb_rc := diff_of_block_ne (w := w) (by rw [hsbw, hrc]; simp))
      (d_t5_la := diff_of_block_ne (w := w) (by rw [ht5, hb]; simp))
      (d_t3_lb := diff_of_block_ne (w := w) (by rw [ht3, hb']; simp))
      (d_t3_rc := diff_of_block_ne (w := w) (by rw [ht3, hrc]; simp))
      (d_lb_ra := diff_of_block_ne (w := w) (by rw [hra, hb']; simp))
      (d_rc_r5 := diff_of_cls_ne (w := w) (sel := sel) (by rw [hrcc, hr5c']; decide))

/-! ## The mirror: `R(3)` -/

theorem swNode_C3 : ∀ x ∈ xorNodesC3, swNode x ∈ xorNodesC5 := by decide

theorem swNode_inj_C3 : ∀ x ∈ xorNodesC3, ∀ y ∈ xorNodesC3, swNode x = swNode y → x = y := by
  decide

/-- **No tight layout over `xorNodesC3`** (with `S(13,13)` and `S(11,11)`): swap the inputs
and apply `xorC5_tight_false`. -/
theorem xorC3_tight_false {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}
    (hS : Support w) (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k))
    (hla : ∃ a, w la = .switch a) (hlb : ∃ a, w lb = .switch a)
    (hlev : ∀ p a, w p = .switch a → p = la ∨ p = lb)
    (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ c x, nodeOf w sel 4 c = some x → x ∈ xorNodesC3)
    (huniq : ∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c')
    (hsd : ∃ c, nodeOf w sel 4 c = some (.S 13 13))
    (hsb : ∃ c, nodeOf w sel 4 c = some (.S 11 11)) : False := by
  have hpre : ∀ c x, nodeOf w (fun k => sel (sw k)) 4 c = some x →
      ∃ y, nodeOf w sel 4 c = some y ∧ x = swNode y := by
    intro c x h
    rw [nodeOf_sw] at h
    cases hy : nodeOf w sel 4 c with
    | none => rw [hy] at h; cases h
    | some y => rw [hy] at h; exact ⟨y, rfl, (Option.some.inj h).symm⟩
  have himg : ∀ y x, nodeOf w sel 4 y = some x →
      ∃ c, nodeOf w (fun k => sel (sw k)) 4 c = some (swNode x) :=
    fun y x h => ⟨y, by rw [nodeOf_sw, h]; rfl⟩
  obtain ⟨c1, h1⟩ := hsd
  obtain ⟨c2, h2⟩ := hsb
  exact xorC5_tight_false (w := w) (sel := fun k => sel (sw k)) (enc := fun k => enc (sw k))
    (la := lb) (lb := la) {
      supp := hS
      settled := fun k hk => hsel (sw k) (sw_lt hk)
      la_sw := hlb
      lb_sw := hla
      levers := fun p a hp => (hlev p a hp).symm
      cla := by rw [cls_sw, hclb]; decide
      clb := by rw [cls_sw, hcla]; decide
      nodes := fun c x h => by
        obtain ⟨y, hy, rfl⟩ := hpre c x h
        exact swNode_C3 y (hnodes c y hy)
      uniq := fun c c' x h h' => by
        obtain ⟨y, hy, rfl⟩ := hpre c x h
        obtain ⟨y', hy', e⟩ := hpre c' _ h'
        have := swNode_inj_C3 y (hnodes c y hy) y' (hnodes c' y' hy') e
        subst this
        exact huniq c c' y hy hy'
      sd := himg _ _ h2
      sb := himg _ _ h1 }

/-! ## The bounds -/

/--
**`xorNodesC5` needs one more block.** Levers `a` (`0xa`), `b` (`0xc`); projected nodes among
`xorNodesC5` including `S(13,13)` and `S(11,11)`: at least `levers + nodes + 1` blocks (17 for
the four 14-node sets with `R(5)`; this also re-proves `Tight4.xorC_bound`).
-/
theorem xorC5_bound {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
    {cells : List Pos} {la lb : Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ x ∈ nodesOf w sel 4 cells, x ∈ xorNodesC5)
    (hsd : Node.S 13 13 ∈ nodesOf w sel 4 cells) (hsb : Node.S 11 11 ∈ nodesOf w sel 4 cells) :
    [la, lb].length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells :=
  bound_of_tight_false hfin hll hln fun huniq =>
    xorC5_tight_false (enc := enc) (la := la) (lb := lb) {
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

/-- The mirror of `xorC5_bound` (`xorNodesC3`, the four 14-node sets with `R(3)`). -/
theorem xorC3_bound {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
    {cells : List Pos} {la lb : Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ x ∈ nodesOf w sel 4 cells, x ∈ xorNodesC3)
    (hsd : Node.S 13 13 ∈ nodesOf w sel 4 cells) (hsb : Node.S 11 11 ∈ nodesOf w sel 4 cells) :
    [la, lb].length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells :=
  bound_of_tight_false hfin hll hln fun huniq =>
    xorC3_tight_false (enc := enc) hS hsel (hll.switch la (by simp)) (hll.switch lb (by simp))
      (fun p a hp => by simpa using hll.all p a hp) hcla hclb
      (fun c x hc => hnodes x (node_mem hfin hc)) huniq ((mem_nodesOf hfin).1 hsd)
      ((mem_nodesOf hfin).1 hsb)

section Phi

open RedstoneFormal RedstoneFormal.Domain.PhiNet

variable {w : World} {pw : Nat → Pos → Bool} {cells : List Pos} {cfg : OrderConfig}
  {J : Justification Pos} {la lb : Pos}

/-- **Default-mode Φ version** of `xorC5_bound` (no Φ hypothesis beyond G2's). -/
theorem phi_xorC5_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hnodes : ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ xorNodesC5)
    (hsd : Node.S 13 13 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hsb : Node.S 11 11 ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorC5_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hnodes hsd hsb

/-- **Default-mode Φ version** of `xorC3_bound`. -/
theorem phi_xorC3_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hnodes : ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ xorNodesC3)
    (hsd : Node.S 13 13 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hsb : Node.S 11 11 ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorC3_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hnodes hsd hsb

end Phi

end RedstoneFormal.Domain.Tight5R
