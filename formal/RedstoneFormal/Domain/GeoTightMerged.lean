import RedstoneFormal.Domain.GeoTight
import RedstoneFormal.Domain.GeoMergedNet

/-!
# The merged-mode XOR2 bound is attained (track G-merged, `docs/geometric_network_bound.md` 10절)

The merged-mode bound (`MergedNet.phi_interference_bound_merged`, evaluated by `geo_bound`
with `merged_rep_src`) is 14 for XOR2 and leaves 23 node sets at budget 14, all with 12
nodes, so a 14-block layout of any of them is tight (`Tight.tight_unique`). The plan was to
kill them as G3 killed the default-mode survivors. That is impossible for the first set:

**A 14-block witness (`Witness.mx_merged_phi`).** A concrete S0 layout with two levers and
twelve node cells computes `a XOR b` (`mx_xor`), is supported, settled in every case and
`GateAcyclic`, and by `Geo.physical_merged` is a merged Φ solution (eager merged Φ, the
per-case dust clause of `lazy_dust_merge`, founded in every case). So the merged XOR2 optimum
is 14 for every box that holds 2x3x4 (the benchmark box 2x6x4 included), up to the Φ
restrictions the Lean transcription does not model; no sound bound can exceed 14.

**Repeater survivors (`xor_tight_false_h`).** Three of the 23 sets have no dust but the
output `D(6)` and carry the `a`/`b` signals on repeaters `R(10)`, `R(12)`. Their nodes are
G3's `xorNodes` except that the output dust's block is `S(6,h6)` for some strong mask `h6`
(0, 2 or 4). The G3 argument (`Tight.xor_tight_false`) never reads that strong mask, so it
goes through for every `h6`: the lemmas below are G3's with `S 6 6` replaced by `S 6 h6`.
These three sets have no tight layout; the witness realizes a dust set instead.
-/

namespace RedstoneFormal.Domain.TightM

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Tight Classical

/-! ## The repeater survivors with any output-block strong mask -/

/-- G3's `xorNodes` with the output block `S(6, h6)`. -/
def xorNodesH (h6 : Nat) : List Node :=
  [.S 6 h6, .S 10 10, .S 11 11, .S 12 12, .S 13 13, .T 2, .T 3, .T 4, .T 5,
    .R 10, .R 12, .R 2, .R 4, .R 6, .D 6]

/-- A tight layout whose nodes are the survivors' nodes (hypotheses of `xor_tight_false`). -/
structure XorTightH (w : World) (sel : Nat → State) (enc : Nat → Pos → Bool) (la lb : Pos) (h6 : Nat) :
    Prop where
  supp : Support w
  settled : ∀ k, k < 4 → Settled w (sel k) (enc k)
  la_sw : ∃ a, w la = .switch a
  lb_sw : ∃ a, w lb = .switch a
  levers : ∀ p a, w p = .switch a → p = la ∨ p = lb
  cla : cls w sel 4 la = 10
  clb : cls w sel 4 lb = 12
  nodes : ∀ c x, nodeOf w sel 4 c = some x → x ∈ xorNodesH h6
  uniq : ∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c'
  sd : ∃ c, nodeOf w sel 4 c = some (.S 13 13)
  sb : ∃ c, nodeOf w sel 4 c = some (.S 11 11)

namespace XorTightH

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos} {h6 : Nat}

theorem torch_cls (X : XorTightH w sel enc la lb h6) {c : Pos} {a : Attach} (hc : w c = .torch a)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 2 ∨ cls w sel 4 c = 3 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_torch hc h0)
  simp [xorNodesH] at this
  omega

theorem rep_cls (X : XorTightH w sel enc la lb h6) {c : Pos} {d : Dir4} (hc : w c = .repeater d)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 10 ∨ cls w sel 4 c = 12 ∨ cls w sel 4 c = 2 ∨ cls w sel 4 c = 4 ∨
      cls w sel 4 c = 6 := by
  have := X.nodes c _ (nodeOf_repeater hc h0)
  simp [xorNodesH] at this
  omega

theorem dust_cls (X : XorTightH w sel enc la lb h6) {c : Pos} (hc : w c = .dust)
    (h0 : cls w sel 4 c ≠ 0) : cls w sel 4 c = 6 := by
  have := X.nodes c _ (nodeOf_dust hc h0)
  simp [xorNodesH] at this
  omega

theorem solid_cls (X : XorTightH w sel enc la lb h6) {c : Pos} (hc : w c = .solid) :
    (cls w sel 4 c = 6 ∧ smask w sel 4 c = h6) ∨ (cls w sel 4 c = 10 ∧ smask w sel 4 c = 10) ∨
      (cls w sel 4 c = 11 ∧ smask w sel 4 c = 11) ∨
      (cls w sel 4 c = 12 ∧ smask w sel 4 c = 12) ∨
      (cls w sel 4 c = 13 ∧ smask w sel 4 c = 13) := by
  have := X.nodes c _ (nodeOf_solid hc)
  simp [xorNodesH] at this
  omega

/-- The strong sources of a block in one case, classified by the survivors' classes. -/
theorem case_src (X : XorTightH w sel enc la lb h6) {b : Pos} {k m : Nat} (hk : k < 4)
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
theorem torch_under (X : XorTightH w sel enc la lb h6) {b : Pos} {m t : Nat}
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
theorem torch_support (X : XorTightH w sel enc la lb h6) {q : Pos} {a : Attach}
    (hq : w q = .torch a) :
    w (q.step a.dir) = .solid ∧ ∀ k, k < 4 →
      (cls w sel 4 (q.step a.dir)).testBit k = !(cls w sel 4 q).testBit k := by
  have hs : w (q.step a.dir) = .solid := isSolid_iff.1 (X.supp.torch q a hq)
  refine ⟨hs, fun k hk => ?_⟩
  rw [cls_testBit hk, cls_testBit hk, torch_on (X.settled k hk) hq hs, Bool.not_not]

/-- A block whose class is the complement of `5` (or `3`) is `S(10,10)` (or `S(12,12)`). -/
theorem compl_block (X : XorTightH w sel enc la lb h6) {p : Pos} {t s : Nat} (hp : w p = .solid)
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
theorem src3 (X : XorTightH w sel enc la lb h6) {b : Pos} {m c : Nat} {l : Pos}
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
theorem pair (X : XorTightH w sel enc la lb h6) {s1 s2 l : Pos} {c : Nat} (hc0 : c ≠ 0)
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
theorem back (X : XorTightH w sel enc la lb h6) {r : Pos} {d : Dir4} {c : Nat} {l s : Pos}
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
theorem solid_is (X : XorTightH w sel enc la lb h6) {p sa sb sc sd : Pos} (hp : w p = .solid)
    (ha : nodeOf w sel 4 sa = some (.S 10 10)) (hb : nodeOf w sel 4 sb = some (.S 11 11))
    (hc : nodeOf w sel 4 sc = some (.S 12 12)) (hd : nodeOf w sel 4 sd = some (.S 13 13)) :
    p = sa ∨ p = sb ∨ p = sc ∨ p = sd ∨ nodeOf w sel 4 p = some (.S 6 h6) := by
  have hn := nodeOf_solid (sel := sel) (N := 4) hp
  rcases X.solid_cls hp with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
    rw [h1, h2] at hn
  · exact Or.inr (Or.inr (Or.inr (Or.inr hn)))
  · exact Or.inl (X.uniq _ _ _ hn ha)
  · exact Or.inr (Or.inl (X.uniq _ _ _ hn hb))
  · exact Or.inr (Or.inr (Or.inl (X.uniq _ _ _ hn hc)))
  · exact Or.inr (Or.inr (Or.inr (Or.inl (X.uniq _ _ _ hn hd))))

end XorTightH

/--
**No tight XOR2 survivor.** A layout with levers `a` (class `0xa`) and `b` (class `0xc`)
whose nodes are among the survivors' nodes, include `S(13,13)` and `S(11,11)`, and have
one cell each, does not exist.
-/
theorem xor_tight_false_h {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}
    {h6 : Nat} (X : XorTightH w sel enc la lb h6) : False := by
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
theorem xor2_survivor_bound_h {h6 : Nat} {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
    {cells : List Pos} {la lb : Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ x ∈ nodesOf w sel 4 cells, x ∈ xorNodesH h6)
    (hsd : Node.S 13 13 ∈ nodesOf w sel 4 cells) (hsb : Node.S 11 11 ∈ nodesOf w sel 4 cells) :
    [la, lb].length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells := by
  rcases Nat.lt_or_ge ([la, lb].length + (nodesOf w sel 4 cells).length) (blocks w cells)
    with h | h
  · omega
  · exfalso
    obtain ⟨huniq, -⟩ := tight_unique (sel := sel) (N := 4) hfin hll hln h
    exact xor_tight_false_h (h6 := h6) (enc := enc) (la := la) (lb := lb) {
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

/--
**Merged-mode Φ version** of `xor2_survivor_bound_h`: a merged Φ solution (G1 hypotheses)
whose projected nodes are among `xorNodesH h6` and include `S(13,13)`, `S(11,11)` has at least
`levers + nodes + 1` blocks.
-/
theorem phi_xor2_survivor_bound_merged {h6 : Nat} {w : World} {pw : Nat → Pos → Bool}
    {cells : List Pos} {cfg : OrderConfig} {J : Justification Pos} {la lb : Pos}
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hnodes : ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ xorNodesH h6)
    (hsd : Node.S 13 13 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hsb : Node.S 11 11 ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_mergedDust hSA h15 hair 4
  exact xor2_survivor_bound_h hfin hS (fun k _ => phiSel_settled hS modeOK_mergedDust hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hnodes hsd hsb

end Phi

/-! ## A 14-block merged XOR2 layout

The merged-mode bound is attained. The layout below (box 2x3x4, `docs/geometric_network_bound.md`
10절) has two levers and twelve node cells; its projected node set is the first of the 23
survivors (`T2 T3 T4 T5 S(6,0) S(10,10) S(11,0) S(12,12) S(13,0) D6 D11 D13`). Each of
its three dust cells is the OR of two directly adjacent sources:

```
z = 3:  lb  S12    T3        (x = 0)      D13 T5  .      (x = 1)
z = 2:  T2  .      D11                    S13 S10 la
z = 1:  D6  T4     S11                    .   .   .
z = 0:  S6  .      .                      .   .   .
        y=0 y=1    y=2                    y=0 y=1 y=2
```

`D6 = T2 | T4` (`a XOR b`), `D13 = lb | T5` (`~a | b`, on `S13`), `D11 = la | T3`
(`a | ~b`, on `S11`); `T2 = ~S13`, `T4 = ~S11`, `T5 = ~S10`, `T3 = ~S12`; levers `a`, `b`
strongly power `S10`, `S12`. `Geo.physical_merged` makes it a merged Φ solution. -/

namespace Witness


open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo

def mxS6 : Pos := ⟨0, 0, 0⟩
def mxD6 : Pos := ⟨0, 0, 1⟩
def mxT2 : Pos := ⟨0, 0, 2⟩
def mxS13 : Pos := ⟨1, 0, 2⟩
def mxD13 : Pos := ⟨1, 0, 3⟩
def mxT4 : Pos := ⟨0, 1, 1⟩
def mxS11 : Pos := ⟨0, 2, 1⟩
def mxD11 : Pos := ⟨0, 2, 2⟩
def mxS10 : Pos := ⟨1, 1, 2⟩
def mxT5 : Pos := ⟨1, 1, 3⟩
def mxLa : Pos := ⟨1, 2, 2⟩
def mxS12 : Pos := ⟨0, 1, 3⟩
def mxT3 : Pos := ⟨0, 2, 3⟩
def mxLb : Pos := ⟨0, 0, 3⟩

def mxBlocks : List (Pos × Block) :=
  [ (mxS6, .solid), (mxD6, .dust), (mxT2, .torch (.wall .east)), (mxS13, .solid),
    (mxD13, .dust), (mxT4, .torch (.wall .north)), (mxS11, .solid), (mxD11, .dust),
    (mxS10, .solid), (mxT5, .torch .floor), (mxLa, .switch (.wall .south)), (mxS12, .solid),
    (mxT3, .torch (.wall .south)), (mxLb, .switch (.wall .north)) ]

def mxW : World := World.ofList mxBlocks

def mxCells : List Pos := mxBlocks.map (·.1)

def mxStB (a b : Bool) : State where
  lit p := (p == mxLa && a) || (p == mxLb && b) || (p == mxT2 && (a && !b)) ||
    (p == mxT4 && (!a && b)) || (p == mxT5 && !a) || (p == mxT3 && !b)
  level p := if (p == mxD6 && (a != b)) || (p == mxD13 && (!a || b)) ||
    (p == mxD11 && (a || !b)) then 15 else 0

theorem mx_fin : FiniteWorld mxW mxCells := finite_ofList mxBlocks

theorem mx_support : Support mxW := support_of_check mx_fin (by decide)

theorem mx_settledB (a b : Bool) : Settled mxW (mxStB a b) (mxStB a b).lit := by
  cases a <;> cases b <;> exact settled_of_settledOn mx_fin (by decide)

/-- Case `q`: bit 0 is lever `a`, bit 1 is lever `b`. -/
def mxSt (q : Nat) : State := mxStB (q.testBit 0) (q.testBit 1)

def mxInp (q : Nat) : Pos → Bool := (mxSt q).lit

theorem mx_settled (q : Nat) : Settled mxW (mxSt q) (mxInp q) := mx_settledB _ _

theorem mx_dust_mem {c : Pos} (h : mxW c = .dust) : c = mxD6 ∨ c = mxD13 ∨ c = mxD11 := by
  by_cases hc : c ∈ mxCells
  · have : ∀ c ∈ mxCells, mxW c = .dust → c = mxD6 ∨ c = mxD13 ∨ c = mxD11 := by decide
    exact this c hc h
  · rw [mx_fin c hc] at h; cases h

theorem mx_noDecay (q : Nat) : NoDecay mxW (mxSt q) := by
  intro s t hf _
  rcases mx_dust_mem (feeds_dust_src hf) with rfl | rfl | rfl <;>
    rcases mx_dust_mem (feeds_dust_dst hf) with rfl | rfl | rfl <;>
    exact absurd hf (by decide)

theorem mx_level (q : Nat) (p : Pos) : (mxSt q).level p ≤ 15 := by
  simp only [mxSt, mxStB]
  split <;> omega

theorem mx_wireFed : WireFed mxW := by
  intro c hc
  rcases hc with hc | ⟨d, hc⟩
  · rcases mx_dust_mem hc with rfl | rfl | rfl
    · exact ⟨mxT2, .torch, .dust, by decide, by decide⟩
    · exact ⟨mxLb, .switch, .dust, by decide, by decide⟩
    · exact ⟨mxLa, .switch, .dust, by decide, by decide⟩
  · by_cases hm : c ∈ mxCells
    · have : ∀ c ∈ mxCells, ∀ d ∈ Dir4.all, mxW c ≠ .repeater d := by decide
      exact absurd hc (this c hm d (mem_Dir4_all d))
    · rw [mx_fin c hm] at hc; cases hc

/-- Levers `0`, the lever blocks `S10`, `S12` `0`; `T5`, `T3`, `D13`, `D11`, `S13`, `S11` `1`;
`T2`, `T4`, `D6`, `S6` `2`. -/
def mxStage (p : Pos) : Nat :=
  if p == mxT2 || p == mxT4 || p == mxD6 || p == mxS6 then 2
  else if p == mxT5 || p == mxT3 || p == mxD13 || p == mxD11 || p == mxS13 || p == mxS11 then 1
  else 0

theorem mx_gateAcyclic : GateAcyclic mxW mxStage :=
  gateAcyclic_of_check mx_fin mx_support (by decide)

/-- `rank_levels = stage_levels = 24`, merged dust (`lazy_dust_merge`). -/
def mxCfg : OrderConfig := ⟨24, 24, true⟩

theorem mx_stage_le (p : Pos) : mxStage p ≤ mxCfg.stageLevels := by
  simp only [mxStage, mxCfg]
  split
  · omega
  · split <;> omega

/--
**A 14-block merged Φ solution of XOR2.** The physical power of the layout satisfies the
eager merged Φ, the per-case dust clause of `lazy_dust_merge` and is founded in the strong
power graph in every case (`Geo.physical_merged`).
-/
theorem mx_merged_phi :
    EagerPhi Mode.mergedDust mxCfg (kindsOf mxW) (torchesOf mxW)
        (toElectrical mxW (fun q => physPw mxW (mxSt q))) (physJ mxW mxStage) ∧
      DustCovered mxW (fun q => physPw mxW (mxSt q)) ∧
      ∀ q, Founded (strongGraph (toElectrical mxW (fun q => physPw mxW (mxSt q)))
        (kindsOf mxW) (torchesOf mxW))
        ((toElectrical mxW (fun q => physPw mxW (mxSt q))).powered q) :=
  physical_merged mx_support mx_gateAcyclic rfl mx_stage_le mx_wireFed mx_settled
    mx_noDecay mx_level

/-- The layout has 14 non-air cells (two levers and twelve node cells). -/
theorem mx_blocks : Domain.blocks mxW mxCells = 14 := by decide

/-- The output dust shows `a XOR b` (case bit 0 is lever `a`, bit 1 lever `b`). -/
theorem mx_xor : ∀ q, q < 4 →
    physPw mxW (mxSt q) mxD6 = (q.testBit 0 != q.testBit 1) := by
  intro q hq
  have : ∀ q ∈ List.range 4, physPw mxW (mxSt q) mxD6 = (q.testBit 0 != q.testBit 1) := by
    decide
  exact this q (List.mem_range.2 hq)

/-- The levers show their inputs: lever `a` is on in cases 1 and 3, lever `b` in 2 and 3. -/
theorem mx_levers : ∀ q, q < 4 →
    physPw mxW (mxSt q) mxLa = q.testBit 0 ∧ physPw mxW (mxSt q) mxLb = q.testBit 1 := by
  intro q hq
  have : ∀ q ∈ List.range 4,
      physPw mxW (mxSt q) mxLa = q.testBit 0 ∧ physPw mxW (mxSt q) mxLb = q.testBit 1 := by
    decide
  exact this q (List.mem_range.2 hq)

end Witness

end RedstoneFormal.Domain.TightM
