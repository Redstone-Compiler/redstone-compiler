import RedstoneFormal.Domain.GeoTight5AB

/-!
# Track G6: XOR2 budget-17 node sets (`docs/geometric_network_bound.md` 15절)

G5b proved that a layout whose projected nodes contain one of the 13-node sets `xorA r o`,
`xorB r o` (or the mirror of `xorB r o`) has at least 17 blocks. The underlying theorems
`xorA_bound` and `xorB_bound` are stronger: for *any* node list `L` inside the group's node
universe (`xorNodes` for A, `xorBAll` for B) that contains the five decisive nodes, the layout
has `levers + |L| + 2` non-air cells. The G5b evaluator rule only used them for `|L| = 13`.

This file states the general-`L` forms without hypotheses (A's `TightFreeC` assumptions are
G5a's theorems), adds the general-`L` input mirror of group B, and gives the default-mode Φ
versions. The evaluator flag `xor_slack_gen` (`geo_bound.rs`) uses them with
`L = leaf nodes ∩ universe`.
-/

namespace RedstoneFormal.Domain.Tight6

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Tight RedstoneFormal.Domain.Tight4
  RedstoneFormal.Domain.Tight5 Classical

section Bounds

variable {w : World} {sel : Nat → State} {enc : Nat → Pos → Bool} {cells : List Pos}
  {la lb : Pos}

/--
**Group A, any list.** If the projected nodes contain a list `L ⊆ xorNodes` with `S(13,13)`,
`S(11,11)`, `S(12,12)`, `S(10,10)`, `S(6,6)` (and not both `D(6)`, `R(6)`), the layout has at
least `levers + |L| + 2` non-air cells. No hypothesis: G5a discharges `TightFreeC`.
-/
theorem xorA_gen_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    {L : List Node} (hL : L.Nodup) (hA : ∀ x ∈ L, x ∈ xorNodes)
    (hout : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L))
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.S 10 10 ∈ L) (h6 : Node.S 6 6 ∈ L) (hmem : ∀ x ∈ L, x ∈ nodesOf w sel 4 cells) :
    [la, lb].length + L.length + 2 ≤ blocks w cells :=
  xorA_bound tightFree_R5 tightFree_R3 hfin hS hsel hll hln hcla hclb hL hA hout h13 h11 h12
    h10 h6 hmem

theorem swNode_swNode_B : ∀ x ∈ xorBAll, swNode (swNode x) = x := by decide

/--
**Mirrored group B, any list.** If the projected nodes contain the input mirror (`swNode`) of a
list `L ⊆ xorBAll` with `S(13,13)`, `S(11,11)`, `S(12,12)`, `D(10)`, `S(6,6)` (and not both
`D(6)`, `R(6)`), the layout has at least `levers + |L| + 2` non-air cells. Swap cases 1 and 2
and the levers, then apply `xorB_bound`.
-/
theorem xorBc_gen_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < 4 → Settled w (sel k) (enc k)) (hll : LeverList w [la, lb])
    (hln : [la, lb].Nodup) (hcla : cls w sel 4 la = 10) (hclb : cls w sel 4 lb = 12)
    {L : List Node} (hL : L.Nodup) (hB : ∀ x ∈ L, x ∈ xorBAll)
    (hout : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L))
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.D 10 ∈ L) (h6 : Node.S 6 6 ∈ L)
    (hmem : ∀ x ∈ L, swNode x ∈ nodesOf w sel 4 cells) :
    [la, lb].length + L.length + 2 ≤ blocks w cells := by
  have := xorB_bound (sel := fun k => sel (sw k)) (enc := fun k => enc (sw k)) (la := lb)
    (lb := la) hfin hS (fun k hk => hsel (sw k) (sw_lt hk))
    ⟨fun p a hp => by
      have := hll.all p a hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at this ⊢
      exact this.symm,
     fun p hp => hll.switch p (by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp ⊢
      exact hp.symm)⟩
    (by simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false] at hln ⊢
        exact ⟨fun h => hln.1 h.symm, by simp, List.nodup_nil⟩)
    (by rw [cls_sw, hclb]; decide) (by rw [cls_sw, hcla]; decide) hL hB hout h13 h11 h12 h10 h6
    (fun x hx => by
      obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 (hmem x hx)
      exact (mem_nodesOf hfin).2 ⟨c, by rw [nodeOf_sw, hc]; simp [swNode_swNode_B x (hB x hx)]⟩)
  simpa using this

end Bounds

section Phi

open RedstoneFormal RedstoneFormal.Domain.PhiNet

variable {w : World} {pw : Nat → Pos → Bool} {cells : List Pos} {cfg : OrderConfig}
  {J : Justification Pos} {la lb : Pos}

/-- **Default-mode Φ version** of `xorA_gen_bound` (no Φ hypothesis beyond G2's). -/
theorem phi_xorA_gen_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    {L : List Node} (hL : L.Nodup) (hA : ∀ x ∈ L, x ∈ xorNodes)
    (hout : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L))
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.S 10 10 ∈ L) (h6 : Node.S 6 6 ∈ L)
    (hmem : ∀ x ∈ L, x ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + L.length + 2 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorA_gen_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hL hA hout h13 h11 h12 h10 h6
    hmem

/-- **Default-mode Φ version** of `xorB_bound` (general list, no Φ hypothesis beyond G2's). -/
theorem phi_xorB_gen_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    {L : List Node} (hL : L.Nodup) (hB : ∀ x ∈ L, x ∈ xorBAll)
    (hout : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L))
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.D 10 ∈ L) (h6 : Node.S 6 6 ∈ L)
    (hmem : ∀ x ∈ L, x ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + L.length + 2 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorB_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hL hB hout h13 h11 h12 h10 h6
    hmem

/-- **Default-mode Φ version** of `xorBc_gen_bound`. -/
theorem phi_xorBc_gen_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    {L : List Node} (hL : L.Nodup) (hB : ∀ x ∈ L, x ∈ xorBAll)
    (hout : ¬ (Node.D 6 ∈ L ∧ Node.R 6 ∈ L))
    (h13 : Node.S 13 13 ∈ L) (h11 : Node.S 11 11 ∈ L) (h12 : Node.S 12 12 ∈ L)
    (h10 : Node.D 10 ∈ L) (h6 : Node.S 6 6 ∈ L)
    (hmem : ∀ x ∈ L, swNode x ∈ nodesOf w (phiSel w pw) 4 cells) :
    [la, lb].length + L.length + 2 ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair 4
  exact xorBc_gen_bound hfin hS (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k)
    hll hln (by rw [hcls]; exact hcla) (by rw [hcls]; exact hclb) hL hB hout h13 h11 h12 h10 h6
    hmem

end Phi

end RedstoneFormal.Domain.Tight6
