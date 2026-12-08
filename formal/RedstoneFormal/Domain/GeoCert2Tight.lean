import RedstoneFormal.Domain.GeoTight4

/-!
# Track G-cert2: the two-dust XOR2 sets (`docs/geometric_network_bound.md` 14절)

With the ranked block and contributor obligations of `GeoCert2.rkX`, the default-Φ XOR2
budget-16 certificate search is left with four 13-node sets
`{S(6,6), S(10,0), S(11,11), S(12,0), S(13,13), T(2..5), D(10), D(12), R(2)|R(4), D(6)|R(6)}`.
This file proves that no tight layout realises any node set among `xorNodesBB` that contains
`S(13,13)` and `D(10)`, so each such set needs one block more.

The argument is the first branch of `Tight4.xorDa_tight_false`: with no class-`5` repeater
the case-0 source of `S(13,13)` is a torch `T(5)` right below it, which hangs on the only
class-`10` block `S(10,0)`; that block carries `D(10)` on top, so the torch is a wall torch
and `D(10)` is a side neighbour of `S(13,13)`, lit in case 0. Class `10` has no bit 0.
-/

namespace RedstoneFormal.Domain.TightBB

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Tight Classical

/-- The nodes of the two-dust sets, with both repeater/OR choices. -/
def xorNodesBB : List Node :=
  [.S 6 6, .S 10 0, .S 11 11, .S 12 0, .S 13 13, .T 2, .T 3, .T 4, .T 5,
    .R 2, .R 4, .R 6, .D 6, .D 10, .D 12]

/-- A tight layout whose nodes are among `xorNodesBB` and include `S(13,13)` and `D(10)`. -/
structure XorTightBB (w : World) (sel : Nat → State) (enc : Nat → Pos → Bool) (la lb : Pos) :
    Prop where
  supp : Support w
  settled : ∀ k, k < 4 → Settled w (sel k) (enc k)
  levers : ∀ p a, w p = .switch a → p = la ∨ p = lb
  cla : cls w sel 4 la = 10
  clb : cls w sel 4 lb = 12
  nodes : ∀ c x, nodeOf w sel 4 c = some x → x ∈ xorNodesBB
  uniq : ∀ c c' x, nodeOf w sel 4 c = some x → nodeOf w sel 4 c' = some x → c = c'
  sd : ∃ c, nodeOf w sel 4 c = some (.S 13 13)
  da : ∃ c, nodeOf w sel 4 c = some (.D 10)

namespace XorTightBB

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}

theorem torch_cls (X : XorTightBB w sel enc la lb) {c : Pos} {a : Attach} (hc : w c = .torch a)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 2 ∨ cls w sel 4 c = 3 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 5 := by
  have := X.nodes c _ (nodeOf_torch hc h0)
  simp [xorNodesBB] at this
  omega

theorem rep_cls (X : XorTightBB w sel enc la lb) {c : Pos} {d : Dir4} (hc : w c = .repeater d)
    (h0 : cls w sel 4 c ≠ 0) :
    cls w sel 4 c = 2 ∨ cls w sel 4 c = 4 ∨ cls w sel 4 c = 6 := by
  have := X.nodes c _ (nodeOf_repeater hc h0)
  simp [xorNodesBB] at this
  omega

theorem solid_cls (X : XorTightBB w sel enc la lb) {c : Pos} (hc : w c = .solid) :
    (cls w sel 4 c = 6 ∧ smask w sel 4 c = 6) ∨ (cls w sel 4 c = 10 ∧ smask w sel 4 c = 0) ∨
      (cls w sel 4 c = 11 ∧ smask w sel 4 c = 11) ∨
      (cls w sel 4 c = 12 ∧ smask w sel 4 c = 0) ∨
      (cls w sel 4 c = 13 ∧ smask w sel 4 c = 13) := by
  have := X.nodes c _ (nodeOf_solid hc)
  simp [xorNodesBB] at this
  omega

/-- `S(13,13)` gets case 0 from a torch of class `5` right below it. -/
theorem torch_below (X : XorTightBB w sel enc la lb) {b : Pos}
    (hm : smask w sel 4 b = 13) :
    ∃ a, w (b.step .down) = .torch a ∧ cls w sel 4 (b.step .down) = 5 := by
  have hs : strongPowered w (sel 0) b = true := by
    rw [← smask_testBit (N := 4) (by decide), hm]; decide
  obtain ⟨q, hbit, hsub, hq⟩ := strong_src X.settled (by decide) hs
  have hsub' := subB_of_Sub hsub
  rw [hm] at hsub'
  rcases hq with ⟨a, ha, rfl⟩ | ⟨d, hd, -⟩ | ⟨a, ha, -⟩
  · refine ⟨a, ha, ?_⟩
    rcases X.torch_cls ha (ne_zero_of_bit hbit) with h | h | h | h <;> rw [h] at hbit hsub' ⊢ <;>
      first | rfl | exact absurd hbit (by decide) | exact absurd hsub' (by decide)
  · exfalso
    rcases X.rep_cls hd (ne_zero_of_bit hbit) with h | h | h <;> rw [h] at hbit <;>
      exact absurd hbit (by decide)
  · exfalso
    rcases X.levers q a ha with h | h
    · rw [h, X.cla] at hbit; exact absurd hbit (by decide)
    · rw [h, X.clb] at hbit; exact absurd hbit (by decide)

/-- The dust `D(10)` stands on the `S(10,0)` cell (as `Tight4.XorTightDa.dust_block`). -/
theorem dust_block (X : XorTightBB w sel enc la lb) {c : Pos}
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

/-- A torch of class `5` hangs on the `S(10,0)` cell. -/
theorem torch_hangs (X : XorTightBB w sel enc la lb) {q : Pos} {a : Attach}
    (hq : w q = .torch a) (hqt : cls w sel 4 q = 5) :
    nodeOf w sel 4 (q.step a.dir) = some (.S 10 0) := by
  have hs : w (q.step a.dir) = .solid := isSolid_iff.1 (X.supp.torch q a hq)
  have hc : ∀ k, k < 4 → (cls w sel 4 (q.step a.dir)).testBit k = !(5 : Nat).testBit k := by
    intro k hk
    rw [← hqt, cls_testBit hk, cls_testBit hk, torch_on (X.settled k hk) hq hs, Bool.not_not]
  rw [nodeOf_solid hs]
  rcases X.solid_cls hs with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
    rw [h1, h2] <;> rw [h1] at hc <;>
    first | rfl | exact absurd hc (by decide)

end XorTightBB

/-- **No tight two-dust set.** A tight layout whose nodes are among `xorNodesBB` and include
`S(13,13)` and `D(10)` does not exist. -/
theorem xorBB_tight_false {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {la lb : Pos}
    (X : XorTightBB w sel enc la lb) : False := by
  obtain ⟨da, hda⟩ := X.da
  obtain ⟨hdaw, hdac, -⟩ := nodeOf_eq_D hda
  have hsa := X.dust_block hda
  generalize hsa_def : da.step .down = sa at hsa
  have hA : Above sa da := by rw [← hsa_def]; exact above_down da
  obtain ⟨sd, hsd⟩ := X.sd
  obtain ⟨hsdw, -, hsdm⟩ := nodeOf_eq_S hsd
  obtain ⟨a5, ht5, hc5⟩ := X.torch_below hsdm.symm
  have h5n := X.torch_hangs ht5 hc5
  have ht5sa : (sd.step .down).step a5.dir = sa := X.uniq _ _ _ h5n hsa
  have hB5 : Beside (sd.step .down) sa := by
    have := hang_attach (sd.step .down) a5
    rw [ht5sa] at this
    exact Tight4.beside_of_hang this hA (Tight4.diff_of_block_ne (w := w) (by rw [ht5, hdaw]; simp))
  obtain ⟨e, he⟩ := Tight4.adj_up hB5 hA (above_down sd)
  have hp : strongPowered w (sel 0) (da.step e) = true := by
    rw [he, ← smask_testBit (N := 4) (by decide), ← hsdm]; decide
  have hon := Local.dust_lit_of_strong_adj (X.settled 0 (by decide)) hdaw e
    (by rw [he]; exact hsdw) hp
  have : (cls w sel 4 da).testBit 0 = true := by rw [cls_testBit (by decide)]; exact hon
  rw [← hdac] at this
  exact absurd this (by decide)

/--
**The two-dust sets need one more block.** Levers `a` (`0xa`) and `b` (`0xc`); projected nodes
among `xorNodesBB` including `S(13,13)` and `D(10)`: at least `levers + nodes + 1` blocks
(16 for the four 13-node sets).
-/
theorem xorBB_bound {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool}
    {cells : List Pos} {la lb : Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    (hnodes : ∀ x ∈ nodesOf w sel 4 cells, x ∈ xorNodesBB)
    (hsd : Node.S 13 13 ∈ nodesOf w sel 4 cells) (hda : Node.D 10 ∈ nodesOf w sel 4 cells) :
    [la, lb].length + (nodesOf w sel 4 cells).length + 1 ≤ blocks w cells :=
  Tight4.bound_of_tight_false hfin hll hln fun huniq =>
    xorBB_tight_false (enc := enc) (la := la) (lb := lb) {
      supp := hS
      settled := hsel
      levers := fun p a hp => by simpa using hll.all p a hp
      cla := hcla
      clb := hclb
      nodes := fun c x hc => hnodes x (node_mem hfin hc)
      uniq := huniq
      sd := (mem_nodesOf hfin).1 hsd
      da := (mem_nodesOf hfin).1 hda }

section Phi

open RedstoneFormal RedstoneFormal.Domain.PhiNet

variable {w : World} {pw : Nat → Pos → Bool} {cells : List Pos} {cfg : OrderConfig}
  {J : Justification Pos} {la lb : Pos}

/-- **Default-mode Φ version** of `xorBB_bound`. -/
theorem phi_xorBB_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (hnodes : ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ xorNodesBB)
    (hsd : Node.S 13 13 ∈ nodesOf w (phiSel w pw) 4 cells)
    (hda : Node.D 10 ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorBB_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hnodes hsd hda

end Phi

end RedstoneFormal.Domain.TightBB
