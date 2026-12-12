import RedstoneFormal.TreeLibraryPhi

/-!
# The reference problem `Spec` (`docs/spec_relations.md`)

Every number the project reports is a minimum over some set of layouts. Until now
"optimum" silently meant "optimum over Φ", the solver model, and Φ loses physical layouts
(`docs/representation_loss.md`). This file fixes **one** reference set per truth-table
instance and states how the other sets relate to it.

**`Spec P I w`** (a layout `w` solves the truth-table instance `I`, pins placed by the rule
`P`) holds iff

1. *S0 world in the box*: air outside `I.box`; the placement rules `Geo.Support` (torches
   and levers hang on solid blocks, dust and repeaters stand on solid blocks);
2. *combinational*: `GateAcyclic` for some stage function (no structural torch/repeater
   cycle; this gives `Staged` for every input and hence uniqueness and convergence, G1);
3. *pins*: there are exactly `I.n` levers, every lever reads one input bit, distinct levers
   read distinct bits (`LeverInj`), every lever stands on a cell the pin rule allows
   (`P.lever`), and every output is read on a dust, repeater or torch cell the pin rule
   allows (`P.out`);
4. *function*: for every input case a settled state exists and every settled state shows
   the output's truth-table value (`ImplementsAll`).

`SpecOpt P I c`: some member has `c` blocks and none has fewer.

**The pin rule is a parameter, and a choice.** `phiPins` is the default: levers on the
horizontal boundary of the box (`PhiMirror.boundary`, Rust `default_input_sites`), outputs
anywhere in the box. It matches Φ's free-pin rule in the pin sites only: Φ also has the
rsdsl bans (`NoSwitchSide`, `NoLock`, the repeater box rules), so Φ is narrower, and Φ
solutions are `Spec phiPins` members (`spec_of_phiAdm`). `facePins` (levers and outputs on any of the six faces) and
`anyPins` (no pin condition) are the other readings; `Spec.mono` moves between them. Every
lower bound in this file is proved for `anyPins` and so holds for every pin rule.

**Relations proved here.**

* `Spec.realizes`: `Spec P ⊆ Search.Realizes` (the S0 search specification). So every
  `NoLayoutWithin` refutation (S0–S3 search trees, `bound` leaves) and the static bound
  `blockBoundSupp` are `Spec` lower bounds (`spec_lower_of_noLayout`, `spec_static_bound`).
* `spec_of_phiAdm`: a free-pin Φ solution (`PhiAdm`, either mode, the G1 hypotheses
  `Reach15` and `PhiAcyclic`) is a `Spec phiPins` member with the same block count.
* `spec_of_phiAdmL`: the same without `Reach15` for at most 15 blocks in a lazy or ranked
  default configuration.
* `not_spec_of_interior_lever`: a lever off the horizontal boundary excludes `Spec phiPins`.

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Spec

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Core RedstoneFormal.Search.Lib RedstoneFormal.Search.LibPhi

/-! ## Pin rules -/

/-- Where levers and observed outputs may stand. A parameter of `Spec`, not physics. -/
structure PinRule where
  lever : Box → Pos → Bool
  out : Box → Pos → Bool

/-- On the horizontal boundary of the box (`PhiMirror.boundary`, Rust `default_input_sites`). -/
def hBoundary (bx : Box) (p : Pos) : Bool :=
  decide (p.x = 0) || decide (p.y = 0) || decide (p.x = (bx.sx : Int) - 1) ||
    decide (p.y = (bx.sy : Int) - 1)

theorem hBoundary_iff (bx : Box) (p : Pos) :
    hBoundary bx p = true ↔ PhiMirror.boundary bx.sx bx.sy p := by
  simp only [hBoundary, PhiMirror.boundary, Bool.or_eq_true, decide_eq_true_eq, or_assoc]

/-- On one of the six faces of the box. -/
def onFace (bx : Box) (p : Pos) : Bool :=
  hBoundary bx p || decide (p.z = 0) || decide (p.z = (bx.sz : Int) - 1)

/-- **The default pin rule = Φ's free pins**: levers on the horizontal boundary, outputs anywhere. -/
def phiPins : PinRule := ⟨hBoundary, fun _ _ => true⟩

/-- Levers and outputs on a face of the box (the literal "boundary pins" reading). -/
def facePins : PinRule := ⟨onFace, onFace⟩

/-- No pin condition. -/
def anyPins : PinRule := ⟨fun _ _ => true, fun _ _ => true⟩

/-- `P` allows no more than `P'`. -/
def PinRule.LE (P P' : PinRule) : Prop :=
  (∀ bx p, P.lever bx p = true → P'.lever bx p = true) ∧
    ∀ bx p, P.out bx p = true → P'.out bx p = true

theorem le_anyPins (P : PinRule) : P.LE anyPins := ⟨fun _ _ _ => rfl, fun _ _ _ => rfl⟩

theorem phiPins_le_lever_facePins (bx : Box) (p : Pos) (h : phiPins.lever bx p = true) :
    facePins.lever bx p = true := by
  simp only [phiPins, facePins, onFace] at h ⊢
  simp [h]

/-! ## The specification -/

/-- Distinct levers read distinct input bits (on the `2 ^ n` cases). -/
def LeverInj (n : Nat) (ls : List Pos) (enc : Nat → Pos → Bool) : Prop :=
  ∀ p ∈ ls, ∀ q ∈ ls, (∀ x, x < 2 ^ n → enc x p = enc x q) → p = q

/--
**The reference problem.** `w` is a combinational S0 layout in the box of `I` whose `I.n`
levers (pin rule `P.lever`, one per input bit) and outputs (pin rule `P.out`, on a dust,
repeater or torch) implement `I.outs` in every settled state of every input case.
-/
structure Spec (P : PinRule) (I : Instance) (w : World) : Prop where
  inBox : ∀ p, I.box.contains p = false → w p = .air
  support : Support w
  acyclic : ∃ stage, GateAcyclic w stage
  leverPin : ∀ p a, w p = .switch a → P.lever I.box p = true
  io : ∃ (ls : List Pos) (enc : Nat → Pos → Bool) (outs : List (Pos × (Nat → Bool))),
    LeverList w ls ∧ ls.Nodup ∧ ls.length = I.n ∧ LeverBits I.n ls enc ∧ LeverInj I.n ls enc ∧
    (∀ x, ∃ s, Settled w s (enc x)) ∧ outs.map Prod.snd = I.outs ∧
    ∀ of ∈ outs, OutCell w of.1 ∧ P.out I.box of.1 = true ∧ ImplementsAll w enc (obsAt w of.1) of.2

/-- `c` is the `Spec` optimum: some member has `c` blocks and none has fewer. -/
def SpecOpt (P : PinRule) (I : Instance) (c : Nat) : Prop :=
  (∃ w, Spec P I w ∧ blocks w I.box.cells = c) ∧ ∀ w, Spec P I w → c ≤ blocks w I.box.cells

/-- No `Spec` member has at most `b` blocks. -/
def SpecNoneWithin (P : PinRule) (I : Instance) (b : Nat) : Prop :=
  ¬ ∃ w, Spec P I w ∧ blocks w I.box.cells ≤ b

/-! ## Basic facts -/

section Basic

variable {P P' : PinRule} {I : Instance} {w : World}

theorem Spec.finite (h : Spec P I w) : FiniteWorld w I.box.cells := by
  intro p hp
  apply h.inBox
  cases hc : I.box.contains p
  · rfl
  · exact absurd (Box.mem_cells_of_contains hc) hp

/-- **Pin rules are monotone**: a looser rule has more members. -/
theorem Spec.mono (hle : P.LE P') (h : Spec P I w) : Spec P' I w := by
  obtain ⟨hin, hS, hac, hlp, ls, enc, outs, hll, hln, hlen, hb, hinj, hex, hmap, hout⟩ := h
  exact ⟨hin, hS, hac, fun p a hp => hle.1 _ _ (hlp p a hp),
    ls, enc, outs, hll, hln, hlen, hb, hinj, hex, hmap,
    fun of hof => ⟨(hout of hof).1, hle.2 _ _ (hout of hof).2.1, (hout of hof).2.2⟩⟩

/-- **`Spec ⊆ Realizes`**: a `Spec` member realizes the S0 search instance. -/
theorem Spec.realizes (h : Spec P I w) : Realizes I w := by
  have hfin := h.finite
  obtain ⟨hin, hS, ⟨stage, hga⟩, -, ls, enc, outs, hll, hln, hlen, hb, -, hex, hmap, hout⟩ := h
  exact ⟨hin, ⟨fun _ => false, stage, staged_of_gateAcyclic hS hfin hga _⟩,
    Attached.mk (fun p a ht => isSolid_eq (hS.torch p a ht)) (fun p a ht => isSolid_eq (hS.switch p a ht)),
    fun p ht => isSolid_eq (hS.dust p ht), fun p d ht => isSolid_eq (hS.repeater p d ht),
    ls, enc, outs, hll, hln, hlen, hb, hex, hmap, fun of hof => ⟨(hout of hof).1, (hout of hof).2.2⟩⟩

/-- A `NoLayoutWithin` refutation (search tree, `bound` leaf) is a `Spec` refutation. -/
theorem spec_none_of_noLayout {b : Nat} (hno : NoLayoutWithin I b) : SpecNoneWithin P I b :=
  fun ⟨w, hw, hb⟩ => hno ⟨w, hw.realizes, hb⟩

/-- **Lower bound from a refuted budget.** -/
theorem spec_lower_of_noLayout {b : Nat} (hno : NoLayoutWithin I b) (h : Spec P I w) :
    b + 1 ≤ blocks w I.box.cells :=
  Nat.not_le.1 fun hle => hno ⟨w, h.realizes, hle⟩

/-- **The static support bound is a `Spec` lower bound** (`block_bound_support_staged`). -/
theorem spec_static_bound (h : Spec P I w) (hn : 1 ≤ I.n) (fuel : Nat) :
    blockBoundSupp I.n (outMasks I) fuel ≤ blocks w I.box.cells :=
  bound_sound h.realizes hn fuel

/-- A refuted budget and a member one block above give the `Spec` optimum. -/
theorem specOpt_of {b : Nat} (hno : SpecNoneWithin P I b) (hw : Spec P I w)
    (hc : blocks w I.box.cells = b + 1) : SpecOpt P I (b + 1) :=
  ⟨⟨w, hw, hc⟩, fun w' hw' => Nat.not_le.1 fun hle => hno ⟨w', hw', hle⟩⟩

/-- A lower bound `L` and a member with `L` blocks give the `Spec` optimum. -/
theorem specOpt_of_bound {L : Nat} (hL : ∀ w, Spec P I w → L ≤ blocks w I.box.cells)
    (hw : Spec P I w) (hc : blocks w I.box.cells = L) : SpecOpt P I L :=
  ⟨⟨w, hw, hc⟩, hL⟩

/-- The `Spec` optimum is at least the physical (`Realizes`) optimum. -/
theorem isOpt_le_spec {c : Nat} (ho : IsOpt I c) (h : Spec P I w) : c ≤ blocks w I.box.cells :=
  ho.2 w h.realizes

/-- With a member at the physical optimum, the physical optimum is the `Spec` optimum. -/
theorem specOpt_of_isOpt {c : Nat} (ho : IsOpt I c) (hw : Spec P I w)
    (hc : blocks w I.box.cells = c) : SpecOpt P I c :=
  ⟨⟨w, hw, hc⟩, fun _ h => isOpt_le_spec ho h⟩

end Basic

/-! ## Interior levers -/

/-- **A lever off the horizontal boundary excludes `Spec phiPins`.** -/
theorem not_spec_of_interior_lever {I : Instance} {w : World} {p : Pos} {a : Attach}
    (hp : w p = .switch a) (hb : hBoundary I.box p = false) : ¬ Spec phiPins I w :=
  fun h => by have := h.leverPin p a hp; simp only [phiPins] at this; rw [hb] at this; cases this

/-! ## Distinct bits -/

theorem testBit_two_pow_eq {k j : Nat} : (2 ^ k).testBit j = decide (k = j) := by
  rw [Nat.testBit_two_pow]

/-- Levers that read the bits `bit p` (distinct on `ls`, below `n`) satisfy `LeverInj`. -/
theorem leverInj_of_bits {n : Nat} {ls : List Pos} {enc : Nat → Pos → Bool} (bit : Pos → Nat)
    (hlt : ∀ p ∈ ls, bit p < n) (henc : ∀ p ∈ ls, ∀ x, enc x p = x.testBit (bit p))
    (hinj : ∀ p ∈ ls, ∀ q ∈ ls, bit p = bit q → p = q) : LeverInj n ls enc := by
  intro p hp q hq h
  apply hinj p hp q hq
  have hx : 2 ^ bit p < 2 ^ n := Nat.pow_lt_pow_right (by decide) (hlt p hp)
  have := h _ hx
  rw [henc p hp, henc q hq, testBit_two_pow_eq, testBit_two_pow_eq] at this
  simpa using this.symm

/-! ## Φ solutions are `Spec` members -/

section Phi

variable {m : Mode} {cfg : OrderConfig} {fl : PhiMirror.Flags} {bx : Box} {n : Nat}
  {masks : List Nat} {κ : Pos → Kind Nat} {pw : Fin (2 ^ n) → Pos → Bool} {J : Justification Pos}

/--
**A free-pin Φ solution is a `Spec phiPins` member** (either mode, `ModeOK`), under the
hypotheses of G1: no `given` cells, `Reach15`, and `GateAcyclic`. The proof follows
`realizes_of_phi` and adds the two pin facts: levers on the horizontal boundary (rule
"입력 핀") and one lever per input class (rule "입력마다 스위치는 정확히 하나", hence
`LeverInj`).
-/
theorem spec_of_phi (hm : ModeOK m) (h : PhiMirror.PhiSol m cfg fl (ttPins bx n masks) κ pw J)
    (hobs : PhiObs (ttPins bx n masks) κ pw) (hgiven : ∀ c, ¬ J.given c)
    (h15 : Reach15 (decode κ) pw) {stage : Pos → Nat} (hacyc : GateAcyclic (decode κ) stage) :
    Spec phiPins (ttInst bx n masks) (decode κ) := by
  have hfin := phi_fin h
  have hS := h.support
  have hΦ := phiSA_of_eager h.eager hgiven
  have hst : ∀ input, Staged (decode κ) input stage := staged_of_gateAcyclic hS hfin hacyc
  obtain ⟨lev, hlev⟩ : ∃ lev : Nat → Pos, ∀ k, k < n → ∃ a, κ (lev k) = .switch a k := by
    refine ⟨fun k => if hk : k < n then Classical.choose (h.inputs k hk) else ⟨0, 0, 0⟩, ?_⟩
    intro k hk
    simp only [hk, dite_true]
    exact Classical.choose_spec (h.inputs k hk)
  have hinj : ∀ k k', k < n → k' < n → lev k = lev k' → k = k' := by
    intro k k' hk hk' he
    obtain ⟨a, ha⟩ := hlev k hk
    obtain ⟨a', ha'⟩ := hlev k' hk'
    rw [he, ha'] at ha
    cases ha; rfl
  have hset : ∀ x, Settled (decode κ) (decodeState (decode κ) (pw (caseOf n x))) (encPhi κ x) :=
    fun x => settled_congr_input (phi_input_congr h x) (settled_of_phi hS hm hΦ h15 _)
  have hset' : ∀ x s, Settled (decode κ) s (encPhi κ x) → Settled (decode κ) s (pw (caseOf n x)) :=
    fun x s hs => settled_congr_input (fun p a hp => (phi_input_congr h x p a hp).symm) hs
  obtain ⟨oc, hoc⟩ : ∃ oc : Fin masks.length → Pos, ∀ j, OutCell (decode κ) (oc j) ∧
      ∀ q, pw q (oc j) = ttOn n masks (n + j.val) q := by
    refine ⟨fun j => Classical.choose (hobs j), fun j => ?_⟩
    have := Classical.choose_spec (hobs j)
    exact ⟨this.2.1, this.2.2⟩
  have hbit : ∀ p ∈ (List.range n).map lev, ∃ k, k < n ∧ lev k = p ∧ ∀ x, encPhi κ x p = x.testBit k := by
    intro p hp
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hp
    have hkn := List.mem_range.1 hk
    obtain ⟨a, ha⟩ := hlev k hkn
    exact ⟨k, hkn, rfl, fun x => by simp [encPhi, inputOf, ha]⟩
  refine ⟨fun p hp => phi_air h hp, hS, ⟨stage, hacyc⟩, fun p a hp => ?_,
    (List.range n).map lev, encPhi κ,
    (List.finRange masks.length).map (fun j => (oc j, ttFn n masks[j])),
    LeverList.mk (fun p a hp => ?_) (fun p hp => ?_), ?_, by simp [ttInst], fun p hp => ?_, ?_,
    fun x => ⟨_, hset x⟩, ?_, ?_⟩
  · -- levers on the horizontal boundary
    obtain ⟨k, hk⟩ := decode_switch hp
    exact (hBoundary_iff _ _).2 (h.site p a k hk).2.1
  · obtain ⟨k, hk⟩ := decode_switch hp
    have hkn := phi_class_lt h hk
    obtain ⟨a', ha'⟩ := hlev k hkn
    have := h.unique _ _ _ _ k hk ha'
    exact List.mem_map.2 ⟨k, List.mem_range.2 hkn, this.symm⟩
  · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hp
    obtain ⟨a, ha⟩ := hlev k (List.mem_range.1 hk)
    exact ⟨a, by simp [decode, ha, decodeKind]⟩
  · exact List.pairwise_map.2 (List.nodup_range.imp_of_mem fun hk hk' hne he =>
      hne (hinj _ _ (List.mem_range.1 hk) (List.mem_range.1 hk') he))
  · obtain ⟨k, hkn, rfl, hx⟩ := hbit p hp
    exact ⟨k, hkn, hx⟩
  · -- distinct levers read distinct bits
    intro p hp q hq he
    obtain ⟨k, hkn, rfl, hxk⟩ := hbit p hp
    obtain ⟨k', hkn', rfl, hxk'⟩ := hbit q hq
    have hx : 2 ^ k < 2 ^ n := Nat.pow_lt_pow_right (by decide) hkn
    have := he _ hx
    rw [hxk, hxk', testBit_two_pow_eq, testBit_two_pow_eq] at this
    have hkk : k = k' := by simpa using this.symm
    rw [hkk]
  · simp only [List.map_map, Function.comp_def, ttInst]
    exact map_finRange_get masks (ttFn n)
  · intro of hof
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hof
    obtain ⟨hcell, hpow⟩ := hoc j
    refine ⟨hcell, rfl, fun x => ⟨⟨_, hset x⟩, fun s hs => ?_⟩⟩
    obtain ⟨hga, hda⟩ :=
      settled_unique hfin (hst _) (hset' x s hs) (settled_of_phi hS hm hΦ h15 (caseOf n x))
    show obsAt (decode κ) (oc j) s = ttFn n masks[j] x
    rw [obsAt_eq (outB_of_outCell' hcell) hga hda, obsAt_decode hS hm hΦ h15 _ hcell, hpow, ttOn_out]
    simp [ttFn, caseOf]

/-- **Φ ⊆ Spec** (`PhiAdm`, either mode), with the same block count. -/
theorem spec_of_phiAdm (hm : ModeOK m) (h : PhiAdm m cfg fl bx n masks κ) :
    Spec phiPins (ttInst bx n masks) (decode κ) ∧ blocks (decode κ) bx.cells = phiBlocks bx κ := by
  obtain ⟨pw, J, hs, hobs, hgiven, h15, hac⟩ := h
  obtain ⟨stage, hacyc⟩ := phiAcyclic_gate hs hac
  exact ⟨spec_of_phi hm hs hobs hgiven h15 hacyc, blocks_eq_phiBlocks bx κ⟩

/-- **Φ ⊆ Spec without `Reach15`** for at most 15 blocks (lazy loop clauses, or the default
mode with ranks on: `phiAdm_of_L`). -/
theorem spec_of_phiAdmL (hm : ModeOK m) (hcf : ReachConfig m cfg fl)
    (h : PhiAdmL m cfg fl bx n masks κ) (hb : phiBlocks bx κ ≤ 15) :
    Spec phiPins (ttInst bx n masks) (decode κ) ∧ blocks (decode κ) bx.cells = phiBlocks bx κ :=
  spec_of_phiAdm hm (phiAdm_of_L hcf h hb)

/-- **A `Spec` lower bound bounds the Φ optimum.** -/
theorem phi_lower_of_spec (hm : ModeOK m) {L : Nat}
    (hL : ∀ w, Spec phiPins (ttInst bx n masks) w → L ≤ blocks w bx.cells)
    (h : PhiAdm m cfg fl bx n masks κ) : L ≤ phiBlocks bx κ := by
  obtain ⟨hs, hb⟩ := spec_of_phiAdm hm h
  rw [← hb]; exact hL _ hs

/-- **`SpecOpt ≤ PhiOpt`**: the Φ optimum is never below the `Spec` optimum. -/
theorem specOpt_le_phiOpt (hm : ModeOK m) {c d : Nat} (hs : SpecOpt phiPins (ttInst bx n masks) c)
    (hp : PhiOpt m cfg fl bx n masks d) : c ≤ d := by
  obtain ⟨⟨κ, hκ, rfl⟩, -⟩ := hp
  exact phi_lower_of_spec hm hs.2 hκ

end Phi

end RedstoneFormal.Spec
