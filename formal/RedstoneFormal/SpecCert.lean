import RedstoneFormal.SpecNetwork
import RedstoneFormal.Domain.GeoCertIv

/-!
# Certified class-network bounds for `Spec` (`docs/spec_relations.md` 8절)

`spec_merged_interference_bound` (`SpecNetwork.lean`) turns a lower bound `L` over **every**
full-vocabulary merged class network into a `Spec` lower bound, but the value `L` came from
the Rust enumerator `geo_bound.rs` (completeness argued). This file replaces that value by a
certificate that Lean checks.

**`spec_certIv_bound`** (proved): for every `Spec` member (any pin rule) of `I` with
non-constant-0 outputs, if `GeoCertIv.checkCertIv J true fit b [] t = true` (contributor clauses, optional dust
fit clauses, interference leaves) for an
instance `J` that `SpecInst I J` describes (`2 ^ I.n` cases, merged mode, outputs
`outMasks I`, the inputs `inMask I.n k` in order `k = 0, 1, …`, every mask below
`2 ^ 2 ^ I.n` in the vocabulary), and `b ≤ 30`, the member has at least `b` blocks.

The chain:

1. below 30 blocks every settled state is `DustUniform` (`dustUniform_of_small`);
2. the projection is a `ClassNetM` with `ContribStrong` and a support plan
   (`MergedNet.phys_projects_merged_interference`; `ContribStrong` holds in merged mode
   without `WireRanked`, `MergedNet.proj_contribStrong_m`), so the contributor clauses
   (`cs = true`), the dust fit clauses (`fit = true`) and the interference leaves
   (`GeoCertIv.ivVal_le`: overload + clash) are sound for `Spec`;
3. the projected levers read distinct single-bit masks, so as a set they are the instance's
   inputs (`mem_inMask_iff`, counting by `Nodup.length_le_of_subset`), and a `ClassNetM`
   reads its inputs only as a set (`classNetM_inputs`);
4. `GeoCertIv.checkIv_sound_m` (via `GeoCert2.classNet_widen`; no survivor rules).

**`xor2_spec_certIv_bound`**: the XOR2 2x6x4 instance (`ttInst ⟨2, 6, 4⟩ 2 [6]`) with
`xor2FullInst` (inputs `[10, 12]`, output `6`, vocabulary `0 … 15`); the `SpecInst` side is
kernel `decide`. The certificate itself is checked by the compiled
`lake exe geo-cert2-check` (`A-compiled-checker`), so the bound it gives is *measured*; this
file proves the implication.

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Spec

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Lib
open RedstoneFormal.Domain.Net RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Supp
  RedstoneFormal.Domain.Interf RedstoneFormal.Domain.MergedNet
open RedstoneFormal.Domain.GeoCert RedstoneFormal.Domain.GeoCert2 RedstoneFormal.Domain.GeoCertFit
  RedstoneFormal.Domain.GeoCertIv

/-! ## A class network reads its inputs as a set -/

section Inputs

variable {P : Problem} {net : Net}

/-- `P` with another input list. -/
def withInputs (P : Problem) (l : List Nat) : Problem := { P with inputs := l }

/-- **`ClassNetM` depends on the inputs only as a set.** -/
theorem classNetM_inputs (h : ClassNetM P net) {l : List Nat} (hm : ∀ x, x ∈ P.inputs ↔ x ∈ l) :
    ClassNetM (withInputs P l) net where
  nodup := h.nodup
  vocab := h.vocab
  torch_ne := h.torch_ne
  dust_ne := h.dust_ne
  rep_ne := h.rep_ne
  strong_sub := h.strong_sub
  torch := h.torch
  below_wf := h.below_wf
  attach_wf := fun x y hxy => by
    obtain ⟨hi, hy, hs⟩ := h.attach_wf x y hxy
    exact ⟨(hm x).1 hi, hy, hs⟩
  repIn_wf := h.repIn_wf
  attach_one := fun i hi => h.attach_one i ((hm i).2 hi)
  under_wf := h.under_wf
  strong := h.strong
  contrib := h.contrib
  dust_support := h.dust_support
  repDust_wf := h.repDust_wf
  dust := fun d hd k hk hb hdef => by
    rcases h.dust d hd k hk hb hdef with ⟨x, hx, hif, hs⟩ | hr
    · refine Or.inl ⟨x, hx, hif, ?_⟩
      rcases hs with ⟨hi, hr⟩ | hs
      · exact Or.inl ⟨(hm x).1 hi, hr⟩
      · exact Or.inr hs
    · exact Or.inr hr
  rep := fun r hr => by
    rcases h.rep r hr with ⟨hi, hlt⟩ | hs
    · exact Or.inl ⟨(hm r).1 hi, hlt⟩
    · exact Or.inr hs
  rep_support := h.rep_support
  outputs := h.outputs

end Inputs

/-! ## Distinct single-bit lever masks are all of them -/

/-- `n` distinct masks among the `n` single-bit masks are exactly those masks. -/
theorem mem_inMask_iff {n : Nat} {L : List Nat} (hnd : L.Nodup) (hlen : L.length = n)
    (hsub : ∀ i ∈ L, ∃ k, k < n ∧ i = inMask n k) :
    ∀ x, x ∈ L ↔ x ∈ (List.range n).map (inMask n) := by
  have hLR : ∀ x ∈ L, x ∈ (List.range n).map (inMask n) := fun x hx => by
    obtain ⟨k, hk, rfl⟩ := hsub x hx
    exact List.mem_map.2 ⟨k, List.mem_range.2 hk, rfl⟩
  intro x
  refine ⟨hLR x, fun hx => ?_⟩
  refine Classical.byContradiction fun hxL => ?_
  have hnd' : (x :: L).Nodup := List.nodup_cons.2 ⟨hxL, hnd⟩
  have := hnd'.length_le_of_subset (fun y hy => by
    rcases List.mem_cons.1 hy with rfl | hy
    · exact hx
    · exact hLR y hy)
  simp only [List.length_cons, List.length_map, List.length_range, hlen] at this
  omega

/-! ## The certified `Spec` bound -/

/-- What a certificate instance must say for `Spec` members of `I`: `2 ^ I.n` cases, merged,
outputs `outMasks I`, inputs the single-bit masks in order, every mask in the vocabulary. -/
structure SpecInst (I : Instance) (J : Inst) : Prop where
  N : J.N = 2 ^ I.n
  merged : J.merged = true
  outputs : J.outputs = outMasks I
  inputs : J.inputs = (List.range I.n).map (inMask I.n)
  vocab : ∀ x, x < 2 ^ (2 ^ I.n) → x ∈ J.vocab

/--
**A certificate with contributor clauses, fit clauses and interference leaves is a `Spec`
lower bound** (any pin rule), up to 30 blocks. The certificate instance is merged with the
full vocabulary (`SpecInst`). Hypotheses beyond `Spec`: non-constant-0 outputs.
-/
theorem spec_certIv_bound {P : PinRule} {I : Instance} {w : World} (h : Spec P I w)
    (hnz : ∀ m ∈ outMasks I, m ≠ 0) {J : Inst} (hJ : SpecInst I J) {b : Nat} (hb30 : b ≤ 30)
    {fit : Bool} {t : Tree3} (hc : checkCertIv J true fit b [] t = true) :
    b ≤ blocks w I.box.cells := by
  by_cases hb : 30 ≤ blocks w I.box.cells
  · omega
  have hb : blocks w I.box.cells < 30 := by omega
  have hfin := h.finite
  obtain ⟨-, hS, ⟨stage, hga⟩, -, ls, enc, outs, hll, hln, hlen, hbits, hinj, hex, hmap, hout⟩ := h
  let N := 2 ^ I.n
  let sel : Nat → State := fun x => Classical.choose (hex x)
  have hsel : ∀ k, k < N → Settled w (sel k) (enc k) := fun k _ => Classical.choose_spec (hex k)
  have hU := dustUniform_of_small hfin hS hsel hb
  let outsM : List (Pos × Nat) := outs.map fun o => (o.1, toMask o.2 N)
  have hmapM : outsM.map (·.2) = outMasks I := by
    simp only [outsM, outMasks, List.map_map, ← hmap]
    rfl
  have houtM : ∀ o ∈ outsM, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2 := by
    intro o ho
    obtain ⟨⟨p, φ⟩, hpo, rfl⟩ := List.mem_map.1 ho
    obtain ⟨hcell, -, himp⟩ := hout _ hpo
    refine ⟨hcell, hnz _ (by rw [← hmapM]; exact List.mem_map.2 ⟨_, ho, rfl⟩), ?_⟩
    apply toMask_congr
    intro k hk
    rw [← obsAt_eq_onSt hcell]
    exact (himp k).2 _ (hsel k hk)
  -- lever classes: single-bit masks, pairwise distinct
  have hcl : ∀ p ∈ ls, ∀ x, x < N → (cls w sel N p).testBit x = enc x p := by
    intro p hp x hx
    have := hsel x hx p
    obtain ⟨a, ha⟩ := hll.switch p hp
    simp only [cellSettled, ha, beq_iff_eq] at this
    simp [cls, testBit_toMask, show x < N from hx, onSt, ha, this]
  have hcls : ∀ p ∈ ls, ∃ k, k < I.n ∧ cls w sel N p = inMask I.n k := by
    intro p hp
    obtain ⟨k, hk, hx⟩ := hbits p hp
    obtain ⟨a, ha⟩ := hll.switch p hp
    refine ⟨k, hk, toMask_congr fun x hx' => ?_⟩
    have hs := hsel x hx' p
    simp only [cellSettled, ha, beq_iff_eq] at hs
    simp only [onSt, ha, hs, hx]
  have hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q :=
    fun p hp q hq he => hinj p hp q hq he
  have hLnd : (ls.map (cls w sel N)).Nodup := by
    refine List.pairwise_map.2 (hln.imp_of_mem fun {p q} hp hq hne he => hne ?_)
    apply hinj p hp q hq
    intro x hx
    rw [← hcl p hp x hx, ← hcl q hq x hx, he]
  have hmem : ∀ x, x ∈ ls.map (cls w sel N) ↔ x ∈ J.inputs := by
    rw [hJ.inputs]
    refine mem_inMask_iff hLnd (by simp [hlen]) fun i hi => ?_
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hi
    exact hcls p hp
  have hJlen : J.inputs.length = ls.length := by
    rw [hJ.inputs, List.length_map, List.length_range, hlen]
  -- the projection
  have hvoc : ∀ c, w c ≠ .air → (cls w sel N c) ∈ J.vocab := fun c _ =>
    hJ.vocab _ (toMask_lt _ _)
  obtain ⟨hnet, hcs, sup, ts, hsp, htp, hcount⟩ :=
    phys_projects_merged_interference (vocab := (· ∈ J.vocab)) hfin hS hga hsel hll hln hlin
      houtM hvoc hU
  have hle := nodes_le_cost (proj w sel N I.box.cells (key w stage (mρ w) 2) ls true)
  have hnet' := classNetM_inputs hnet hmem
  have hM : Matches J (withInputs (probOf w sel N ls (outsM.map (·.2)) true (· ∈ J.vocab))
      J.inputs) :=
    ⟨hJ.N.symm, rfl, by simp [withInputs, probOf, hmapM, hJ.outputs],
      by simp [withInputs, probOf, hJ.merged], fun _ h => h⟩
  have hnorm : ∀ z ∈ (proj w sel N I.box.cells (key w stage (mρ w) 2) ls true).nodes,
      norm J.N z = z := fun z hz => by
    rw [hJ.N]
    exact norm_nodesOf hfin hz
  exact checkIv_sound_m hM hnet' (fun _ => hcs) hsp htp hnorm (B := blocks w I.box.cells)
    (by omega) hc

/-! ## XOR2 2x6x4 -/

/-- The full-vocabulary merged XOR2 instance of the certificate (`geo_cert2_emit` with
`GEO_CERT2_FULL=1 GEO_CERT2_MERGED=1`). -/
def xor2FullInst : Inst := ⟨4, [10, 12], [6], true, List.range 16⟩

theorem xor2FullInst_spec : SpecInst (ttInst ⟨2, 6, 4⟩ 2 [6]) xor2FullInst where
  N := rfl
  merged := rfl
  outputs := by decide
  inputs := by decide
  vocab := fun x hx => List.mem_range.2 hx

/--
**XOR2 2x6x4: a certificate gives a `Spec` lower bound** (any pin rule). If the checker accepts
a certificate for `xor2FullInst` with contributor clauses and bound `b ≤ 30`, every `Spec`
member has at least `b` blocks.
-/
theorem xor2_spec_certIv_bound {P : PinRule} {w : World} (h : Spec P (ttInst ⟨2, 6, 4⟩ 2 [6]) w)
    {b : Nat} (hb30 : b ≤ 30) {fit : Bool} {t : Tree3}
    (hc : checkCertIv xor2FullInst true fit b [] t = true) :
    b ≤ blocks w (ttInst ⟨2, 6, 4⟩ 2 [6]).box.cells :=
  spec_certIv_bound h (by decide) xor2FullInst_spec hb30 hc

/-- The same through the executable's fast checker (`checkCertIvFast_eq`): a VERIFIED run of
`lake exe geo-cert2-check` on such a file is this hypothesis. -/
theorem xor2_spec_certIvFast_bound {P : PinRule} {w : World}
    (h : Spec P (ttInst ⟨2, 6, 4⟩ 2 [6]) w) {b : Nat} (hb30 : b ≤ 30) {fit : Bool} {U : List Atom}
    {t : Tree3} (hc : checkCertIvFast xor2FullInst true fit b [] U t = true) :
    b ≤ blocks w (ttInst ⟨2, 6, 4⟩ 2 [6]).box.cells :=
  xor2_spec_certIv_bound h hb30 (by rw [← checkCertIvFast_eq]; exact hc)

/-- **`SpecNoneWithin` form**: an accepted certificate with bound `b` rules out every `Spec`
member of XOR2 2x6x4 with fewer than `b` blocks. -/
theorem xor2_spec_none_of_certIv {P : PinRule} {b : Nat} (hb0 : 0 < b) (hb30 : b ≤ 30)
    {fit : Bool} {U : List Atom} {t : Tree3}
    (hc : checkCertIvFast xor2FullInst true fit b [] U t = true) :
    SpecNoneWithin P (ttInst ⟨2, 6, 4⟩ 2 [6]) (b - 1) := by
  rintro ⟨w, h, hw⟩
  have := xor2_spec_certIvFast_bound h hb30 hc
  omega

end RedstoneFormal.Spec
