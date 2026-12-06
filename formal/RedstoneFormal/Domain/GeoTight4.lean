import RedstoneFormal.Domain.GeoTight

/-!
# Track G4: tight XOR2 node sets beyond the G3 survivors (`docs/geometric_network_bound.md` 10절)

At the default-Φ budget 16 the G3 evaluator leaves 32 XOR2 node sets. Twenty of them have
14 nodes, so a 16-block layout realising one of them is tight (`Tight.tight_unique`): every
node has exactly one cell. This file proves that no such tight layout exists, on S0, for
twelve of the twenty (four with `S(2,2)`/`S(4,4)`, eight with dust on a lever block); the
eight with a torch repeater `R(3)`/`R(5)` stay open.

* `XorTightC`, `xorC_tight_false`: nodes among `xorNodesC` = the G3 survivors' nodes plus
  the extra blocks `S(2,2)`, `S(4,4)` (and the four G3 survivors themselves). The extra blocks
  need a torch hanging on `S(13,13)` or `S(11,11)` and so sit too high to carry the lever
  repeaters. The sets with a torch repeater `R(3)` or `R(5)` are not covered.
* `XorTightDa`, `xorDa_tight_false` (and the mirrored `XorTightDc`): lever `a` (or `b`)
  powers its block only weakly through dust on top (`S(10,0)` with `D(10)`), eight sets.
-/

namespace RedstoneFormal.Domain.Tight4

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Tight Classical

/-! ## The node list -/

/-- The G3 survivors' nodes plus the extra blocks `S(2,2)`, `S(4,4)`. (The torch repeaters
`R(3)`, `R(5)` are not covered: with them the adjacency facts alone admit placements, see
`docs/geometric_network_bound.md` 10절.) -/
def xorNodesC : List Node :=
  [.S 6 6, .S 10 10, .S 11 11, .S 12 12, .S 13 13, .S 2 2, .S 4 4, .T 2, .T 3, .T 4, .T 5,
    .R 10, .R 12, .R 2, .R 4, .R 6, .D 6]

theorem xorNodes_sub_C : ∀ x ∈ xorNodes, x ∈ xorNodesC := by
  intro x hx
  simp only [xorNodes, xorNodesC, List.mem_cons, List.not_mem_nil, or_false] at hx ⊢
  rcases hx with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;> simp [h]

/-- A tight layout whose nodes are among `xorNodesC`. -/
structure XorTightC (w : World) (sel : Nat → State) (enc : Nat → Pos → Bool) (la lb : Pos) :
    Prop where
  supp : Support w
  settled : ∀ k, k < 4 → Settled w (sel k) (enc k)
  la_sw : ∃ a, w la = .switch a
  lb_sw : ∃ a, w lb = .switch a
  levers : ∀ p a, w p = .switch a → p = la ∨ p = lb
  cla : cls w sel 4 la = 10
  clb : cls w sel 4 lb = 12
  nodes : ∀ c x, nodeOf w sel 4 c = some x → x ∈ xorNodesC
  uniq : ∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c'
  sd : ∃ c, nodeOf w sel 4 c = some (.S 13 13)
  sb : ∃ c, nodeOf w sel 4 c = some (.S 11 11)

namespace XorTightC

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}

theorem torch_cls (X : XorTightC w sel enc la lb) {c : Pos} {a : Attach} (hc : w c = .torch a)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 2 ∨ cls w sel 4 c = 3 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_torch hc h0)
  simp [xorNodesC] at this
  omega

theorem rep_cls (X : XorTightC w sel enc la lb) {c : Pos} {d : Dir4} (hc : w c = .repeater d)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 10 ∨ cls w sel 4 c = 12 ∨ cls w sel 4 c = 2 ∨ cls w sel 4 c = 4 ∨
      cls w sel 4 c = 6 ∨ cls w sel 4 c = 3 ∨ cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_repeater hc h0)
  simp [xorNodesC] at this
  omega

theorem dust_cls (X : XorTightC w sel enc la lb) {c : Pos} (hc : w c = .dust)
    (h0 : cls w sel 4 c ≠ 0) : cls w sel 4 c = 6 := by
  have := X.nodes c _ (nodeOf_dust hc h0)
  simp [xorNodesC] at this
  omega

theorem solid_cls (X : XorTightC w sel enc la lb) {c : Pos} (hc : w c = .solid) :
    (cls w sel 4 c = 6 ∧ smask w sel 4 c = 6) ∨ (cls w sel 4 c = 10 ∧ smask w sel 4 c = 10) ∨
      (cls w sel 4 c = 11 ∧ smask w sel 4 c = 11) ∨
      (cls w sel 4 c = 12 ∧ smask w sel 4 c = 12) ∨
      (cls w sel 4 c = 13 ∧ smask w sel 4 c = 13) ∨
      (cls w sel 4 c = 2 ∧ smask w sel 4 c = 2) ∨ (cls w sel 4 c = 4 ∧ smask w sel 4 c = 4) := by
  have := X.nodes c _ (nodeOf_solid hc)
  simp [xorNodesC] at this
  omega

/-- The strong sources of a block in one case, classified by the classes of `xorNodesC`. -/
theorem case_src (X : XorTightC w sel enc la lb) {b : Pos} {k m : Nat} (hk : k < 4)
    (hm : smask w sel 4 b = m) (hb : m.testBit k = true) :
    ∃ q c, cls w sel 4 q = c ∧ c.testBit k = true ∧ subB c m = true ∧
      ((∃ a, w q = .torch a ∧ q = b.step .down ∧ (c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5)) ∨
        (∃ d, w q = .repeater d ∧ b = q.step4 d.opposite ∧
          (c = 10 ∨ c = 12 ∨ c = 2 ∨ c = 4 ∨ c = 6 ∨ c = 3 ∨ c = 5)) ∨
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
theorem rep_reads_torch (X : XorTightC w sel enc la lb) {r : Pos} {d : Dir4} {t : Nat}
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

/-- The cell a torch source reaches a block through: under it, or behind a repeater of the
torch's class facing it. -/
def Link (w : World) (sel : Nat → State) (t b : Pos) : Prop :=
  t = b.step .down ∨
    ∃ r d, w r = .repeater d ∧ b = r.step4 d.opposite ∧ t = r.step4 d ∧ cls w sel 4 r = cls w sel 4 t

/--
**The torch of a strong case.** A block of strong mask `13` (or `11`) is powered in case 0 by
a torch of class `5` (or `3`), from below or through a repeater of that class.
-/
theorem torch_link (X : XorTightC w sel enc la lb) {b : Pos} {m t : Nat}
    (hm : smask w sel 4 b = m) (hmt : (m = 13 ∧ t = 5) ∨ (m = 11 ∧ t = 3)) :
    ∃ q a, w q = .torch a ∧ cls w sel 4 q = t ∧ Link w sel q b := by
  have hb : m.testBit 0 = true := by rcases hmt with ⟨rfl, -⟩ | ⟨rfl, -⟩ <;> decide
  obtain ⟨q, c, hqc, hbit, hsub, H⟩ := X.case_src (k := 0) (by decide) hm hb
  rcases H with ⟨a, ha, rfl, hc⟩ | ⟨d, hd, hqb, hc⟩ | ⟨a, ha, -, ⟨-, hc⟩ | ⟨-, hc⟩⟩
  · refine ⟨_, a, ha, ?_, Or.inl rfl⟩
    rw [hqc]
    rcases hmt with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      rcases hc with rfl | rfl | rfl | rfl <;>
      first | rfl | exact absurd hbit (by decide) | exact absurd hsub (by decide)
  · have hct : c = t := by
      rcases hmt with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
        rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        first | rfl | exact absurd hbit (by decide) | exact absurd hsub (by decide)
    subst hct
    have ht : c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5 := by
      rcases hmt with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> simp
    rcases X.rep_reads_torch hd hqc ht with ⟨a, ha, hac⟩ | ⟨hs, hsc⟩
    · exact ⟨_, a, ha, hac, Or.inr ⟨q, d, hd, hqb, rfl, by rw [hqc, hac]⟩⟩
    · exfalso
      rcases X.solid_cls hs with ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ |
        ⟨h1, -⟩ <;> rw [hsc] at h1 <;> rcases hmt with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> omega
  · exfalso; subst hc; exact absurd hbit (by decide)
  · exfalso; subst hc; exact absurd hbit (by decide)

/-- The block a torch of class `t` hangs on has the complement class. -/
theorem torch_support (X : XorTightC w sel enc la lb) {q : Pos} {a : Attach}
    (hq : w q = .torch a) :
    w (q.step a.dir) = .solid ∧ ∀ k, k < 4 →
      (cls w sel 4 (q.step a.dir)).testBit k = !(cls w sel 4 q).testBit k := by
  have hs : w (q.step a.dir) = .solid := isSolid_iff.1 (X.supp.torch q a hq)
  refine ⟨hs, fun k hk => ?_⟩
  rw [cls_testBit hk, cls_testBit hk, torch_on (X.settled k hk) hq hs, Bool.not_not]

/-- A block whose class is the complement of a torch class `t ∈ {5, 3, 2, 4}` is the block
node `S(~t, ~t)`. -/
theorem compl_block (X : XorTightC w sel enc la lb) {p : Pos} {t s : Nat} (hp : w p = .solid)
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
theorem torch_hangs (X : XorTightC w sel enc la lb) {q : Pos} {a : Attach} {t s : Nat}
    (hq : w q = .torch a) (hqt : cls w sel 4 q = t)
    (hts : (t = 5 ∧ s = 10) ∨ (t = 3 ∧ s = 12) ∨ (t = 2 ∧ s = 13) ∨ (t = 4 ∧ s = 11)) :
    nodeOf w sel 4 (q.step a.dir) = some (.S s s) := by
  obtain ⟨hs, hc⟩ := X.torch_support hq
  rw [hqt] at hc
  exact X.compl_block hs hts hc

/-- Case-3 sources of the four lever blocks (as in G3: no torch or torch repeater has bit 3). -/
theorem src3 (X : XorTightC w sel enc la lb) {b : Pos} {m c : Nat} {l : Pos}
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
      rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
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
theorem pair (X : XorTightC w sel enc la lb) {s1 s2 l : Pos} {c : Nat} (hc0 : c ≠ 0)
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
theorem back (X : XorTightC w sel enc la lb) {r : Pos} {d : Dir4} {c : Nat} {l s : Pos}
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
theorem extra_link (X : XorTightC w sel enc la lb) {p : Pos} {t s : Nat}
    (hp : nodeOf w sel 4 p = some (.S t t)) (hts : (t = 2 ∧ s = 13) ∨ (t = 4 ∧ s = 11)) :
    ∃ q a, w q = .torch a ∧ cls w sel 4 q = t ∧ Link w sel q p ∧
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
theorem solid_is (X : XorTightC w sel enc la lb) {p sa sb sc sd : Pos} (hp : w p = .solid)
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

end XorTightC

/-! ### Geometry of `xorNodesC` -/

/-- `p` is a block powered by a torch hanging on `sd` or `sb` (from below or through a
repeater): the extra blocks `S(2,2)`, `S(4,4)`. -/
def XB (sd sb p : Pos) : Prop :=
  ∃ t r, (Hang t sd ∨ Hang t sb) ∧ (Above t p ∨ Rep r t p)

/-- An extra block sits no lower than `sd` or `sb`: its torch hangs on one of them. -/
theorem xb_z {sd sb p : Pos} (h : XB sd sb p) : sd.z ≤ p.z ∨ sb.z ≤ p.z := by
  obtain ⟨t, r, h1, h2⟩ := h
  have z1 : t.z = sd.z + 1 ∨ t.z = sd.z ∨ t.z = sb.z + 1 ∨ t.z = sb.z := by
    rcases h1 with h | h <;> have := h.z <;> omega
  rcases h2 with h | h
  · have := h.2.2; omega
  · have := h.z; omega

/--
**No room in `xorNodesC`, both torches from below.** `Tight.xor_forced` fixes the heights; the
blocks `pa`, `pc` under the lever repeaters are then lower than `sd` and `sb`, so they are not
extra blocks (`xb_z`), and `Tight.xor_final` rules out the rest (`Ea`, `Ec`: a single
`S(6,6)` cell).
-/
theorem c_geom_TT {sa sb sc sd t5 t3 la lb ra rc ba bc pa pc : Pos} {Ea Ec : Prop}
    (L5 : Above t5 sd) (h2 : Hang t5 sa) (L3 : Above t3 sb) (h4 : Hang t3 sc)
    (h5 : (Hang la sa ∧ Rep ra ba sb) ∨ (Hang la sb ∧ Rep ra ba sa))
    (h6 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc))
    (h7 : Same ba la ∨ Same ba sa) (h8 : Same bc lb ∨ Same bc sc)
    (h9 : Above pa ra) (h10 : Above pc rc)
    (hpa : Same pa sa ∨ Same pa sb ∨ Same pa sc ∨ Same pa sd ∨ Ea ∨ XB sd sb pa)
    (hpc : Same pc sa ∨ Same pc sb ∨ Same pc sc ∨ Same pc sd ∨ Ec ∨ XB sd sb pc)
    (hE : Ea → Ec → Same pa pc) (d1 : Diff ra lb) (d2 : Diff rc la) : False := by
  obtain ⟨f1, f2, f3, f4, f5, f6, f7, f8⟩ := xor_forced L5 h2 L3 h4 h5 h6 h7 h8
  have z : pa.z < sd.z ∧ pa.z < sb.z ∧ pc.z < sd.z ∧ pc.z < sb.z := by
    have := f1.2.2; have := f2.2.2; have := f3.z; have := f4.2.2; have := f5.2.2
    have := f6.z; have := f7.1; have := f8.1; have := L5.2.2; have := L3.2.2
    have := h9.2.2; have := h10.2.2
    omega
  have nx : ∀ p : Pos, p.z < sd.z → p.z < sb.z → ¬ XB sd sb p := fun p a b h => by
    have := xb_z h; omega
  apply xor_final L5 L3 f1 f2 f3 f4 f5 f6 f7 f8 h9 h10 _ d2 d1
  rcases hpa with h | h | h | h | ha | h
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr (Or.inl h))
  · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
  · rcases hpc with h | h | h | h | hc | h
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h)))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h)))))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (hE ha hc))))))))
    · exact absurd h (nx _ z.2.2.1 z.2.2.2)
  · exact absurd h (nx _ z.1 z.2.1)

theorem diff_of_block_ne' {w : World} {p q : Pos} (h : w p ≠ w q) : Diff p q :=
  diff_of_ne fun e => h (by rw [e])

theorem link_geom {w : World} {sel : Nat → State} {t b : Pos} (h : XorTightC.Link w sel t b) :
    Above t b ∨ ∃ r d, w r = .repeater d ∧ cls w sel 4 r = cls w sel 4 t ∧ Rep r t b := by
  rcases h with h | ⟨r, d, hr, hb, ht, hc⟩
  · left; rw [h]; exact above_down b
  · right; exact ⟨r, d, hr, hc, by rw [hb, ht]; exact rep_geom r d⟩

/-- **No tight layout over `xorNodesC`.** -/
theorem xorC_tight_false {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}
    (X : XorTightC w sel enc la lb) : False := by
  obtain ⟨sd, hsd⟩ := X.sd
  obtain ⟨sb, hsb⟩ := X.sb
  obtain ⟨-, -, hsdm⟩ := nodeOf_eq_S hsd
  obtain ⟨-, -, hsbm⟩ := nodeOf_eq_S hsb
  obtain ⟨t5, a5, ht5, hc5, L5⟩ := X.torch_link hsdm.symm (Or.inl ⟨rfl, rfl⟩)
  obtain ⟨t3, a3, ht3, hc3, L3⟩ := X.torch_link hsbm.symm (Or.inr ⟨rfl, rfl⟩)
  have hsa := X.torch_hangs ht5 hc5 (Or.inl ⟨rfl, rfl⟩)
  have hsc := X.torch_hangs ht3 hc3 (Or.inr (Or.inl ⟨rfl, rfl⟩))
  have hg2 : Hang t5 (t5.step a5.dir) := hang_attach _ a5
  have hg4 : Hang t3 (t3.step a3.dir) := hang_attach _ a3
  generalize t5.step a5.dir = sa at hg2 hsa
  generalize t3.step a3.dir = sc at hg4 hsc
  have hsam : smask w sel 4 sa = 10 := (nodeOf_eq_S hsa).2.2.symm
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
  have hpa : w (ra.step .down) = .solid := isSolid_iff.1 (X.supp.repeater ra d hra)
  have hpc : w (rc.step .down) = .solid := isSolid_iff.1 (X.supp.repeater rc d' hrc)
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
  -- the blocks under the lever repeaters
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
  -- `R(3)`, `R(5)` are not in `xorNodesC`: both torches reach their blocks from below
  have L5' : Above t5 sd := by
    rcases link_geom L5 with h | ⟨r, d5, hr, hc, -⟩
    · exact h
    · have := X.nodes r _ (nodeOf_repeater (sel := sel) (N := 4) hr (by rw [hc, hc5]; decide))
      rw [hc, hc5] at this; simp [xorNodesC] at this
  have L3' : Above t3 sb := by
    rcases link_geom L3 with h | ⟨r, d3, hr, hc, -⟩
    · exact h
    · have := X.nodes r _ (nodeOf_repeater (sel := sel) (N := 4) hr (by rw [hc, hc3]; decide))
      rw [hc, hc3] at this; simp [xorNodesC] at this
  have d1 : Diff ra lb := diff_of_ne fun h => by
    obtain ⟨b, hb⟩ := X.lb_sw; rw [h, hb] at hra; cases hra
  have d2 : Diff rc la := diff_of_ne fun h => by
    obtain ⟨b, hb⟩ := X.la_sw; rw [h, hb] at hrc; cases hrc
  have hE : nodeOf w sel 4 (ra.step .down) = some (.S 6 6) →
      nodeOf w sel 4 (rc.step .down) = some (.S 6 6) → Same (ra.step .down) (rc.step .down) :=
    fun e1 e2 => same_of_eq (X.uniq _ _ _ e1 e2)
  exact c_geom_TT L5' hg2 L3' hg4 h5 h6 h7 h8 (above_down ra) (above_down rc)
    (opts _ hpa) (opts _ hpc) hE d1 d2

/-! ## Lever block powered through dust: `S(10,0)` with `D(10)` -/

/-- The nodes of the four 14-node sets where lever `a`'s block `S(10,0)` is powered only by
the dust `D(10)` on top, and `~a` reaches `S(13,13)` through `R(5)`. -/
def xorNodesDa : List Node :=
  [.S 6 6, .S 10 0, .S 11 11, .S 12 12, .S 13 13, .T 2, .T 3, .T 4, .T 5,
    .R 12, .R 2, .R 4, .R 6, .R 5, .D 6, .D 10]

/-- A tight layout whose nodes are among `xorNodesDa` and include `D(10)`. -/
structure XorTightDa (w : World) (sel : Nat → State) (enc : Nat → Pos → Bool) (la lb : Pos) :
    Prop where
  supp : Support w
  settled : ∀ k, k < 4 → Settled w (sel k) (enc k)
  la_sw : ∃ a, w la = .switch a
  lb_sw : ∃ a, w lb = .switch a
  levers : ∀ p a, w p = .switch a → p = la ∨ p = lb
  cla : cls w sel 4 la = 10
  clb : cls w sel 4 lb = 12
  nodes : ∀ c x, nodeOf w sel 4 c = some x → x ∈ xorNodesDa
  uniq : ∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c'
  sd : ∃ c, nodeOf w sel 4 c = some (.S 13 13)
  sb : ∃ c, nodeOf w sel 4 c = some (.S 11 11)
  da : ∃ c, nodeOf w sel 4 c = some (.D 10)

namespace XorTightDa

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}

theorem torch_cls (X : XorTightDa w sel enc la lb) {c : Pos} {a : Attach} (hc : w c = .torch a)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 2 ∨ cls w sel 4 c = 3 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_torch hc h0)
  simp [xorNodesDa] at this
  omega

theorem rep_cls (X : XorTightDa w sel enc la lb) {c : Pos} {d : Dir4} (hc : w c = .repeater d)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 12 ∨ cls w sel 4 c = 2 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 6 ∨
      cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_repeater hc h0)
  simp [xorNodesDa] at this
  omega

theorem dust_cls (X : XorTightDa w sel enc la lb) {c : Pos} (hc : w c = .dust)
    (h0 : cls w sel 4 c ≠ 0) : cls w sel 4 c = 6 ∨ cls w sel 4 c = 10 := by
  have := X.nodes c _ (nodeOf_dust hc h0)
  simp [xorNodesDa] at this
  omega

theorem solid_cls (X : XorTightDa w sel enc la lb) {c : Pos} (hc : w c = .solid) :
    (cls w sel 4 c = 6 ∧ smask w sel 4 c = 6) ∨ (cls w sel 4 c = 10 ∧ smask w sel 4 c = 0) ∨
      (cls w sel 4 c = 11 ∧ smask w sel 4 c = 11) ∨
      (cls w sel 4 c = 12 ∧ smask w sel 4 c = 12) ∨
      (cls w sel 4 c = 13 ∧ smask w sel 4 c = 13) := by
  have := X.nodes c _ (nodeOf_solid hc)
  simp [xorNodesDa] at this
  omega

theorem case_src (X : XorTightDa w sel enc la lb) {b : Pos} {k m : Nat} (hk : k < 4)
    (hm : smask w sel 4 b = m) (hb : m.testBit k = true) :
    ∃ q c, cls w sel 4 q = c ∧ c.testBit k = true ∧ subB c m = true ∧
      ((∃ a, w q = .torch a ∧ q = b.step .down ∧ (c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5)) ∨
        (∃ d, w q = .repeater d ∧ b = q.step4 d.opposite ∧
          (c = 12 ∨ c = 2 ∨ c = 4 ∨ c = 6 ∨ c = 5)) ∨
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

/-- `S(13,13)` gets case 0 from a torch of class `5` (below or through `R(5)`); `S(11,11)`
from a torch of class `3` below it. -/
theorem torch_link (X : XorTightDa w sel enc la lb) {b : Pos} {m t : Nat}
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
        rcases hc with rfl | rfl | rfl | rfl | rfl <;>
        first | exact ⟨rfl, rfl, rfl⟩ | exact absurd hbit (by decide) | exact absurd hsub (by decide)
    obtain ⟨rfl, rfl, rfl⟩ := hct
    obtain ⟨hna, hrep, hcls⟩ := rep_back X.settled hd (by rw [hqc]; decide)
    rw [hqc] at hcls
    cases hn : w (q.step4 d) with
    | air => exact absurd hn hna
    | solid =>
      exfalso
      rcases X.solid_cls hn with ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨h1, -⟩ <;> omega
    | dust =>
      exfalso
      have := X.dust_cls hn (by rw [hcls]; decide)
      omega
    | torch a =>
      exact ⟨_, a, hn, hcls, Or.inr ⟨q, d, hd, hqb, rfl, by rw [hqc, hcls]⟩, fun h => by omega⟩
    | repeater e =>
      exfalso
      have he := hrep e hn
      subst he
      have hn1 := nodeOf_repeater (sel := sel) (N := 4) hn (by rw [hcls]; decide)
      have hn2 := nodeOf_repeater (sel := sel) (N := 4) hd (by rw [hqc]; decide)
      rw [hcls] at hn1
      rw [hqc] at hn2
      exact step4_ne q e (X.uniq _ _ _ hn1 hn2)
    | switch a =>
      exfalso
      rcases X.levers _ a hn with h | h
      · rw [h, X.cla] at hcls; omega
      · rw [h, X.clb] at hcls; omega
  · exfalso; subst hc; exact absurd hbit (by decide)
  · exfalso; subst hc; exact absurd hbit (by decide)

/-- The dust `D(10)` stands on the `S(10,0)` cell: its block is powered whenever the dust is
lit, and the dust is lit whenever its block is strongly powered. -/
theorem dust_block (X : XorTightDa w sel enc la lb) {c : Pos}
    (hc : nodeOf w sel 4 c = some (.D 10)) : nodeOf w sel 4 (c.step .down) = some (.S 10 0) := by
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
  rw [nodeOf_solid hb]
  rcases X.solid_cls hb with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
    rw [h1, h2] <;> exfalso <;>
    first
    | (have := hlit 3 (by decide) (by decide); rw [h1] at this; exact absurd this (by decide))
    | (have := hlit 1 (by decide) (by decide); rw [h1] at this; exact absurd this (by decide))
    | (have := hstr 0 (by decide) (by rw [h2]; decide); exact absurd this (by decide))

/-- A torch of class `5` hangs on the `S(10,0)` cell; one of class `3` on the `S(12,12)` cell. -/
theorem torch_hangs (X : XorTightDa w sel enc la lb) {q : Pos} {a : Attach} {t s h : Nat}
    (hq : w q = .torch a) (hqt : cls w sel 4 q = t)
    (hts : (t = 5 ∧ s = 10 ∧ h = 0) ∨ (t = 3 ∧ s = 12 ∧ h = 12)) :
    nodeOf w sel 4 (q.step a.dir) = some (.S s h) := by
  have hs : w (q.step a.dir) = .solid := isSolid_iff.1 (X.supp.torch q a hq)
  have hc : ∀ k, k < 4 → (cls w sel 4 (q.step a.dir)).testBit k = !t.testBit k := by
    intro k hk
    rw [← hqt, cls_testBit hk, cls_testBit hk, torch_on (X.settled k hk) hq hs, Bool.not_not]
  rw [nodeOf_solid hs]
  rcases X.solid_cls hs with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
    rw [h1, h2] <;> rw [h1] at hc <;>
    rcases hts with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;>
    first | rfl | exact absurd hc (by decide)

/-- `S(11,11)` gets case 3 from lever `a` only; `S(12,12)` and `S(13,13)` from lever `b` or
`R(12)`. -/
theorem src3 (X : XorTightDa w sel enc la lb) {b : Pos} {m : Nat}
    (hm : smask w sel 4 b = m) (hml : m = 11 ∨ m = 12 ∨ m = 13) :
    (m = 11 → ∃ a, w la = .switch a ∧ b = la.step a.dir) ∧
      (m ≠ 11 → (∃ q d, w q = .repeater d ∧ b = q.step4 d.opposite ∧ cls w sel 4 q = 12) ∨
        (∃ a, w lb = .switch a ∧ b = lb.step a.dir)) := by
  have hb : m.testBit 3 = true := by rcases hml with rfl | rfl | rfl <;> decide
  obtain ⟨q, c', hqc, hbit, hsub, H⟩ := X.case_src (k := 3) (by decide) hm hb
  rcases H with ⟨a, ha, -, hc⟩ | ⟨d, hd, hqb, hc⟩ | ⟨a, ha, hqb, ⟨hql, hc⟩ | ⟨hql, hc⟩⟩
  · exfalso
    rcases hc with rfl | rfl | rfl | rfl <;> exact absurd hbit (by decide)
  · rcases hml with rfl | rfl | rfl <;>
      rcases hc with rfl | rfl | rfl | rfl | rfl <;>
      first
      | exact absurd hbit (by decide)
      | exact absurd hsub (by decide)
      | exact ⟨fun h => absurd h (by decide), fun _ => Or.inl ⟨q, d, hd, hqb, hqc⟩⟩
  · subst hql; subst hc
    rcases hml with rfl | rfl | rfl <;>
      first
      | exact absurd hsub (by decide)
      | exact ⟨fun _ => ⟨a, ha, hqb⟩, fun h => absurd rfl h⟩
  · subst hql; subst hc
    rcases hml with rfl | rfl | rfl <;>
      first
      | exact absurd hsub (by decide)
      | exact ⟨fun h => absurd h (by decide), fun _ => Or.inr ⟨a, ha, hqb⟩⟩

/-- `R(12)` reads lever `b` or the `S(12,12)` cell. -/
theorem back (X : XorTightDa w sel enc la lb) {r s : Pos} {d : Dir4}
    (hr : w r = .repeater d) (hrc : cls w sel 4 r = 12)
    (hs : nodeOf w sel 4 s = some (.S 12 12)) :
    r.step4 d = lb ∨ r.step4 d = s := by
  obtain ⟨hna, hrep, hcls⟩ := rep_back X.settled hr (by rw [hrc]; decide)
  rw [hrc] at hcls
  cases hn : w (r.step4 d) with
  | air => exact absurd hn hna
  | solid =>
    right
    apply X.uniq _ _ (.S 12 12) _ hs
    rw [nodeOf_solid hn, hcls]
    rcases X.solid_cls hn with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
      rw [h2] <;> omega
  | dust =>
    exfalso
    have := X.dust_cls hn (by rw [hcls]; decide)
    omega
  | torch a =>
    exfalso
    have := X.torch_cls hn (by rw [hcls]; decide)
    omega
  | repeater e =>
    exfalso
    have he := hrep e hn
    subst he
    have hn1 := nodeOf_repeater (sel := sel) (N := 4) hn (by rw [hcls]; decide)
    have hn2 := nodeOf_repeater (sel := sel) (N := 4) hr (by rw [hrc]; decide)
    rw [hcls] at hn1
    rw [hrc] at hn2
    exact step4_ne r e (X.uniq _ _ _ hn1 hn2)
  | switch a =>
    left
    rcases X.levers _ a hn with h | h
    · exfalso; rw [h, X.cla] at hcls; omega
    · exact h

theorem solid_is (X : XorTightDa w sel enc la lb) {p sa sb sc sd : Pos} (hp : w p = .solid)
    (ha : nodeOf w sel 4 sa = some (.S 10 0)) (hb : nodeOf w sel 4 sb = some (.S 11 11))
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

/-- One lever, one repeater (as `XorTight.pair`). -/
theorem pair (X : XorTightDa w sel enc la lb) {s1 s2 l : Pos} {c : Nat} (hc0 : c ≠ 0)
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

end XorTightDa

/-! ### Geometry of the dust sets -/

/-- A torch hanging on block `q` with another cell `d` on top of `q` hangs on its wall. -/
theorem beside_of_hang {p q d : Pos} (h1 : Hang p q) (h2 : Above q d) (h3 : Diff p d) :
    Beside p q := by
  rcases h1 with h | h
  · exfalso; unfold Above Diff at *; omega
  · exact h

/-- Under a wall torch `t` hanging on `sa`: the cell `c` on top of `sa` is a side neighbour of
the block `sd` on top of `t`. -/
theorem adj_up {t sa c sd : Pos} (h1 : Beside t sa) (h2 : Above sa c) (h3 : Above t sd) :
    ∃ e : Dir6, c.step e = sd := by
  obtain ⟨tx, ty, tz⟩ := t
  obtain ⟨ax, ay, az⟩ := sa
  obtain ⟨cx, cy, cz⟩ := c
  obtain ⟨dx, dy, dz⟩ := sd
  unfold Beside HU Above at *
  simp only at *
  rcases h1 with ⟨hz, ⟨hx, hy⟩ | ⟨hx, hy⟩ | ⟨hx, hy⟩ | ⟨hx, hy⟩⟩
  · exact ⟨.west, by simp [Pos.step]; omega⟩
  · exact ⟨.east, by simp [Pos.step]; omega⟩
  · exact ⟨.south, by simp [Pos.step]; omega⟩
  · exact ⟨.north, by simp [Pos.step]; omega⟩

set_option maxHeartbeats 4000000 in
/--
**No room for the dust sets.** `S(10,0)` (`sa`) carries the dust `da` on top and the wall torch
`t5`; `R(5)` (`r5`) reads `t5` and drives `S(13,13)` (`sd`); the torch `t3` under `S(11,11)`
(`sb`) hangs on `S(12,12)` (`sc`); lever `a` hangs on `sb`; lever `b` and `R(12)` (`rc`, reading
`bc`) power `sc` and `sd`; `r5` and `rc` stand on `p5` and `pc`, each one of the four blocks or
(`E5`, `Ec`) the single `S(6,6)` cell. Every placement collides.
-/
theorem da_geom {sa sb sc sd t5 t3 la lb rc bc r5 p5 pc da : Pos} {E5 Ec : Prop}
    (h1 : Above sa da) (h2 : Beside t5 sa) (h3 : Rep r5 t5 sd)
    (h4 : Above t3 sb) (h5 : Hang t3 sc) (h6 : Hang la sb)
    (h7 : (Hang lb sc ∧ Rep rc bc sd) ∨ (Hang lb sd ∧ Rep rc bc sc)) (h8 : Same bc lb ∨ Same bc sc)
    (h9 : Above p5 r5)
    (h10 : Same p5 sa ∨ Same p5 sb ∨ Same p5 sc ∨ Same p5 sd ∨ E5)
    (h11 : Above pc rc)
    (h12 : Same pc sa ∨ Same pc sb ∨ Same pc sc ∨ Same pc sd ∨ Ec)
    (hE : E5 → Ec → Same p5 pc)
    (h13 : Diff rc r5) (h14 : Diff rc da) : False := by
  have hE' : (E5 ∧ Ec) → Same p5 pc := fun h => hE h.1 h.2
  rcases h10 with h10 | h10 | h10 | h10 | h10 <;>
    rcases h12 with h12 | h12 | h12 | h12 | h12 <;>
    (try have h15 := hE' ⟨h10, h12⟩) <;>
    rcases h7 with ⟨h7a, h7b⟩ | ⟨h7a, h7b⟩ <;> rcases h8 with h8 | h8 <;>
    unfold Hang Rep at * <;> unfold Above Beside Same at * <;>
    first | omega | (unfold HU Diff at *; omega)

theorem diff_of_block_ne {w : World} {p q : Pos} (h : w p ≠ w q) : Diff p q :=
  diff_of_ne fun e => h (by rw [e])

theorem diff_of_cls_ne {w : World} {sel : Nat → State} {p q : Pos}
    (h : cls w sel 4 p ≠ cls w sel 4 q) : Diff p q :=
  diff_of_ne fun e => h (by rw [e])

/-- **No tight dust set.** A tight layout whose nodes are among `xorNodesDa` and include
`S(13,13)`, `S(11,11)` and `D(10)` does not exist. -/
theorem xorDa_tight_false {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}
    (X : XorTightDa w sel enc la lb) : False := by
  obtain ⟨da, hda⟩ := X.da
  obtain ⟨hdaw, hdac, -⟩ := nodeOf_eq_D hda
  have hsa := X.dust_block hda
  generalize hsa_def : da.step .down = sa at hsa
  have hA : Above sa da := by rw [← hsa_def]; exact above_down da
  obtain ⟨sd, hsd⟩ := X.sd
  obtain ⟨sb, hsb⟩ := X.sb
  obtain ⟨hsdw, -, hsdm⟩ := nodeOf_eq_S hsd
  obtain ⟨-, -, hsbm⟩ := nodeOf_eq_S hsb
  -- `~a` and its block
  obtain ⟨t5, a5, ht5, hc5, L5, -⟩ := X.torch_link hsdm.symm (Or.inl ⟨rfl, rfl⟩)
  have h5n := X.torch_hangs ht5 hc5 (Or.inl ⟨rfl, rfl, rfl⟩)
  have ht5sa : t5.step a5.dir = sa := X.uniq _ _ _ h5n hsa
  have hB5 : Beside t5 sa := by
    have := hang_attach t5 a5
    rw [ht5sa] at this
    exact beside_of_hang this hA (diff_of_block_ne (w := w) (by rw [ht5, hdaw]; simp))
  rcases L5 with hL | ⟨r5, d5, hr5, hsdr, ht5r, hr5c⟩
  · -- `~a` under `S(13,13)`: the dust beside `S(13,13)` is lit in case 0
    have hup : Above t5 sd := by rw [hL]; exact above_down sd
    obtain ⟨e, he⟩ := adj_up hB5 hA hup
    have hp : strongPowered w (sel 0) (da.step e) = true := by
      rw [he, ← smask_testBit (N := 4) (by decide), ← hsdm]; decide
    have hon := Local.dust_lit_of_strong_adj (X.settled 0 (by decide)) hdaw e
      (by rw [he]; exact hsdw) hp
    have : (cls w sel 4 da).testBit 0 = true := by rw [cls_testBit (by decide)]; exact hon
    rw [← hdac] at this
    exact absurd this (by decide)
  · -- `R(5)` drives `S(13,13)`
    have h3 : Rep r5 t5 sd := by rw [hsdr, ht5r]; exact rep_geom r5 d5
    obtain ⟨t3, a3, ht3, hc3, -, hdown⟩ := X.torch_link hsbm.symm (Or.inr ⟨rfl, rfl⟩)
    have ht3d := hdown rfl
    have h3n := X.torch_hangs ht3 hc3 (Or.inr ⟨rfl, rfl, rfl⟩)
    generalize hsc_def : t3.step a3.dir = sc at h3n
    have h4 : Above t3 sb := by rw [ht3d]; exact above_down sb
    have h5 : Hang t3 sc := by rw [← hsc_def]; exact hang_attach t3 a3
    obtain ⟨-, -, hscm⟩ := nodeOf_eq_S h3n
    obtain ⟨a, hla, hsbl⟩ := (X.src3 hsbm.symm (Or.inl rfl)).1 rfl
    have h6 : Hang la sb := by rw [hsbl]; exact hang_attach la a
    have Hsc := (X.src3 hscm.symm (Or.inr (Or.inl rfl))).2 (by decide)
    have Hsd := (X.src3 hsdm.symm (Or.inr (Or.inr rfl))).2 (by decide)
    have hcd : sc ≠ sd := fun h => by rw [h, hsd] at h3n; cases h3n
    obtain ⟨rc, d', a', hrc, hrcc, hlb, H6⟩ := X.pair (by decide) hcd Hsc Hsd
    have B6 := X.back hrc hrcc h3n
    have h7 : (Hang lb sc ∧ Rep rc (rc.step4 d') sd) ∨ (Hang lb sd ∧ Rep rc (rc.step4 d') sc) := by
      rcases H6 with ⟨e1, e2⟩ | ⟨e1, e2⟩
      · left; rw [e1, e2]; exact ⟨hang_attach lb a', rep_geom rc d'⟩
      · right; rw [e1, e2]; exact ⟨hang_attach lb a', rep_geom rc d'⟩
    have h8 : Same (rc.step4 d') lb ∨ Same (rc.step4 d') sc :=
      B6.elim (fun h => Or.inl (same_of_eq h)) (fun h => Or.inr (same_of_eq h))
    have hp5 : w (r5.step .down) = .solid := isSolid_iff.1 (X.supp.repeater r5 d5 hr5)
    have hpc : w (rc.step .down) = .solid := isSolid_iff.1 (X.supp.repeater rc d' hrc)
    have hsdn : nodeOf w sel 4 sd = some (.S 13 13) := hsd
    have opts : ∀ p, w p = .solid → Same p sa ∨ Same p sb ∨ Same p sc ∨ Same p sd ∨
        nodeOf w sel 4 p = some (.S 6 6) := by
      intro p hp
      rcases X.solid_is hp hsa hsb h3n hsdn with e | e | e | e | e
      · exact Or.inl (same_of_eq e)
      · exact Or.inr (Or.inl (same_of_eq e))
      · exact Or.inr (Or.inr (Or.inl (same_of_eq e)))
      · exact Or.inr (Or.inr (Or.inr (Or.inl (same_of_eq e))))
      · exact Or.inr (Or.inr (Or.inr (Or.inr e)))
    have hc5' : cls w sel 4 r5 = 5 := by rw [hr5c, hc5]
    exact da_geom hA hB5 h3 h4 h5 h6 h7 h8 (above_down r5) (opts _ hp5) (above_down rc)
      (opts _ hpc) (fun e1 e2 => same_of_eq (X.uniq _ _ _ e1 e2))
      (diff_of_cls_ne (w := w) (sel := sel) (by rw [hrcc, hc5']; decide))
      (diff_of_block_ne (w := w) (by rw [hrc, hdaw]; simp))

/-! ## The mirror: swapping the inputs `a` and `b` -/

/-- Swap cases 1 and 2 (`a = 1, b = 0` and `a = 0, b = 1`). -/
def sw (k : Nat) : Nat := if k = 1 then 2 else if k = 2 then 1 else k

theorem sw_lt {k : Nat} (hk : k < 4) : sw k < 4 := by unfold sw; split <;> (try split) <;> omega

theorem sw_sw {k : Nat} : sw (sw k) = k := by unfold sw; split <;> (try split) <;> simp_all <;> omega

/-- A 4-case mask with cases 1 and 2 swapped. -/
def swM (m : Nat) : Nat := toMask (fun k => m.testBit (sw k)) 4

/-- A node with its masks swapped. -/
def swNode : Node → Node
  | .T t => .T (swM t)
  | .S s h => .S (swM s) (swM h)
  | .D d => .D (swM d)
  | .R r => .R (swM r)

section Swap

variable {w : World} {sel : Nat → State}

theorem cls_sw (c : Pos) : cls w (fun k => sel (sw k)) 4 c = swM (cls w sel 4 c) := by
  unfold cls swM
  apply toMask_congr
  intro k hk
  rw [testBit_toMask]
  simp [sw_lt hk]

theorem smask_sw (c : Pos) : smask w (fun k => sel (sw k)) 4 c = swM (smask w sel 4 c) := by
  unfold smask swM
  apply toMask_congr
  intro k hk
  rw [testBit_toMask]
  simp [sw_lt hk]

theorem toMask_eq_zero {φ : Nat → Bool} {N : Nat} : toMask φ N = 0 ↔ ∀ k, k < N → φ k = false := by
  constructor
  · intro h k hk
    have := congrArg (fun m => m.testBit k) h
    simp only [testBit_toMask, Nat.zero_testBit] at this
    simpa [hk] using this
  · intro h
    apply Nat.eq_of_testBit_eq
    intro k
    simp only [testBit_toMask, Nat.zero_testBit]
    by_cases hk : k < N
    · simp [hk, h k hk]
    · simp [hk]

theorem cls_sw_zero (c : Pos) : cls w (fun k => sel (sw k)) 4 c = 0 ↔ cls w sel 4 c = 0 := by
  unfold cls
  rw [toMask_eq_zero, toMask_eq_zero]
  constructor
  · intro h k hk
    have := h (sw k) (sw_lt hk)
    simpa only [sw_sw] using this
  · intro h k hk
    exact h (sw k) (sw_lt hk)

theorem nodeOf_sw (c : Pos) :
    nodeOf w (fun k => sel (sw k)) 4 c = (nodeOf w sel 4 c).map swNode := by
  unfold nodeOf
  cases w c <;> simp only [cls_sw_zero, Option.map] <;>
    (try split) <;> simp [swNode, cls_sw, smask_sw]

end Swap

/-- The mirror of `xorNodesDa`: lever `b`'s block `S(12,0)` is powered by `D(12)` on top. -/
def xorNodesDc : List Node :=
  [.S 6 6, .S 12 0, .S 13 13, .S 10 10, .S 11 11, .T 4, .T 5, .T 2, .T 3,
    .R 10, .R 4, .R 2, .R 6, .R 3, .D 6, .D 12]

theorem swNode_Dc : ∀ x ∈ xorNodesDc, swNode x ∈ xorNodesDa := by decide

theorem swNode_inj_Dc : ∀ x ∈ xorNodesDc, ∀ y ∈ xorNodesDc, swNode x = swNode y → x = y := by
  decide

/-- **No tight mirrored dust set** (`xorNodesDc`, with `S(13,13)`, `S(11,11)` and `D(12)`). -/
theorem xorDc_tight_false {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}
    (hS : Support w) (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k))
    (hla : ∃ a, w la = .switch a) (hlb : ∃ a, w lb = .switch a)
    (hlev : ∀ p a, w p = .switch a → p = la ∨ p = lb)
    (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ c x, nodeOf w sel 4 c = some x → x ∈ xorNodesDc)
    (huniq : ∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c')
    (hsd : ∃ c, nodeOf w sel 4 c = some (.S 13 13)) (hsb : ∃ c, nodeOf w sel 4 c = some (.S 11 11))
    (hdc : ∃ c, nodeOf w sel 4 c = some (.D 12)) : False := by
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
  obtain ⟨c3, h3⟩ := hdc
  exact xorDa_tight_false (w := w) (sel := fun k => sel (sw k)) (enc := fun k => enc (sw k))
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
        exact swNode_Dc y (hnodes c y hy)
      uniq := fun c c' x h h' => by
        obtain ⟨y, hy, rfl⟩ := hpre c x h
        obtain ⟨y', hy', e⟩ := hpre c' _ h'
        have := swNode_inj_Dc y (hnodes c y hy) y' (hnodes c' y' hy') e
        subst this
        exact huniq c c' y hy hy'
      sd := himg _ _ h2
      sb := himg _ _ h1
      da := himg _ _ h3 }

/-! ## The bounds -/

/-- **From "no tight layout" to one more block.** If a layout with one cell per node is
impossible, the layout has at least `levers + nodes + 1` non-air cells. -/
theorem bound_of_tight_false {w : World} {sel : Nat → State} {cells : List Pos} {ls : List Pos}
    (hfin : FiniteWorld w cells) (hll : LeverList w ls) (hln : ls.Nodup)
    (H : (∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c') → False) :
    ls.length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells := by
  rcases Nat.lt_or_ge (ls.length + (nodesOf w sel 4 cells).length) (blocks w cells) with h | h
  · omega
  · exact (H (tight_unique (sel := sel) (N := 4) hfin hll hln h).1).elim

/--
**The dust sets need one more block.** Levers `a` (`0xa`) and `b` (`0xc`); projected nodes among
`xorNodesDa` including `S(13,13)`, `S(11,11)`, `D(10)`: at least `levers + nodes + 1` blocks
(17 for the four 14-node sets).
-/
theorem xorDa_bound {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
    {cells : List Pos} {la lb : Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ x ∈ nodesOf w sel 4 cells, x ∈ xorNodesDa)
    (hsd : Node.S 13 13 ∈ nodesOf w sel 4 cells) (hsb : Node.S 11 11 ∈ nodesOf w sel 4 cells)
    (hda : Node.D 10 ∈ nodesOf w sel 4 cells) :
    [la, lb].length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells :=
  bound_of_tight_false hfin hll hln fun huniq => xorDa_tight_false (enc := enc) (la := la) (lb := lb) {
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
    sb := (mem_nodesOf hfin).1 hsb
    da := (mem_nodesOf hfin).1 hda }

/-- The mirror of `xorDa_bound` (`xorNodesDc`, with `D(12)`). -/
theorem xorDc_bound {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
    {cells : List Pos} {la lb : Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ x ∈ nodesOf w sel 4 cells, x ∈ xorNodesDc)
    (hsd : Node.S 13 13 ∈ nodesOf w sel 4 cells) (hsb : Node.S 11 11 ∈ nodesOf w sel 4 cells)
    (hdc : Node.D 12 ∈ nodesOf w sel 4 cells) :
    [la, lb].length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells :=
  bound_of_tight_false hfin hll hln fun huniq =>
    xorDc_tight_false (enc := enc) hS hsel (hll.switch la (by simp)) (hll.switch lb (by simp))
      (fun p a hp => by simpa using hll.all p a hp) hcla hclb
      (fun c x hc => hnodes x (node_mem hfin hc)) huniq ((mem_nodesOf hfin).1 hsd)
      ((mem_nodesOf hfin).1 hsb) ((mem_nodesOf hfin).1 hdc)

/--
**`xorNodesC` needs one more block.** Levers `a` (`0xa`), `b` (`0xc`); projected nodes among
`xorNodesC` including `S(13,13)` and `S(11,11)`: at least `levers + nodes + 1` blocks (17 for the
14-node sets with `S(2,2)` or `S(4,4)`; this also re-proves
`Tight.xor2_survivor_bound`).
-/
theorem xorC_bound {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
    {cells : List Pos} {la lb : Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ x ∈ nodesOf w sel 4 cells, x ∈ xorNodesC)
    (hsd : Node.S 13 13 ∈ nodesOf w sel 4 cells) (hsb : Node.S 11 11 ∈ nodesOf w sel 4 cells) :
    [la, lb].length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells :=
  bound_of_tight_false hfin hll hln fun huniq => xorC_tight_false (enc := enc) (la := la) (lb := lb) {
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

variable {w : World} {pw : Nat → Pos → Bool} {cells : List Pos} {cfg : OrderConfig}
  {J : Justification Pos} {la lb : Pos}

/-- **Default-mode Φ version** of `xorC_bound` (no Φ hypothesis beyond G2's). -/
theorem phi_xorC_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hnodes : ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ xorNodesC)
    (hsd : Node.S 13 13 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hsb : Node.S 11 11 ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorC_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hnodes hsd hsb

/-- **Default-mode Φ version** of `xorDa_bound`. -/
theorem phi_xorDa_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hnodes : ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ xorNodesDa)
    (hsd : Node.S 13 13 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hsb : Node.S 11 11 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hda : Node.D 10 ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorDa_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hnodes hsd hsb hda

/-- **Default-mode Φ version** of `xorDc_bound`. -/
theorem phi_xorDc_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hnodes : ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ xorNodesDc)
    (hsd : Node.S 13 13 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hsb : Node.S 11 11 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hdc : Node.D 12 ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorDc_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hnodes hsd hsb hdc

end Phi

end RedstoneFormal.Domain.Tight4
