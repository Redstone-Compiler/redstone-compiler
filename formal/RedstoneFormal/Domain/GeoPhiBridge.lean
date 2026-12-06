import RedstoneFormal.Domain.GeoProjection
import RedstoneFormal.MergedDust
import RedstoneFormal.PhiCheck

/-!
# Φ solutions satisfy the projection hypotheses (closes gap D10 of `docs/class_network_projection.md`)

`phys_projects_to_network` (`GeoProjection.lean`) takes two hypotheses that are not
physics, `DustUniform` and `WireRanked`. This file derives them from the Lean
transcription of the solver model Φ, with `sel k = decodeState w (pw k)` (Φ's own
state for case `k`, settled by S-a):

* `onSt_phiSel`: what a cell shows in Φ's state is `Powered[k, c]`, so `cls` is the
  truth table of `Powered` (`cls_phiSel`);
* `dustUniform_of_phi`: **both modes**. Every mode with the forward implications
  (`ModeOK`) gives `DustUniform`, because dust-to-dust relations come in both
  directions;
* `wireRanked_of_phi_default`: **default mode** (`Mode.formula`, `rank_levels > 0`,
  no merged dust). `ρ = Rank`, `K = rank_levels + 1`. A lit dust follows its
  contributions down `Rank` to the first non-dust source (`dust_driver`); the dust
  reverse implication makes every relation on the way copy the dust's power, which is
  the exact clause. A weakly powered block's contribution is a lit dust of lower rank;
* `phi_projects_to_network_default`, `phi_class_network_bound_default`: the combined
  statement. For every default-mode Φ solution (with `Reach15` and `GateAcyclic`, the
  hypotheses of G1), levers + class-network cost ≤ blocks, and every lower bound
  certified on the class network is a block lower bound;
* `phi_projects_to_network_merged`: the merged mode with `DustUniform` discharged and
  `WireRanked` still a hypothesis;
* **merged-mode counterexample** (`cx_merged_phi`, `cx_not_wireRanked`): a six-block
  layout that is a merged Φ solution (eager merged Φ, the per-case dust clause and
  foundedness in every case, via `physical_merged`) for which no `ρ` makes
  `WireRanked` hold. Lever `A` strongly powers block `B`, which drives dust `W` in
  case `A`; lever `C` lights `W` in case `C`, and `W` points into `B`, powering it
  weakly. The dust clause needs `ρ B < ρ W` (case `A`), the weak clause needs
  `ρ W < ρ B` (case `C`).
-/

namespace RedstoneFormal.Domain.PhiNet

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj

/-- Φ's state for case `k`: gates show `Powered[k, ·]`, dust has the distance levels. -/
def phiSel (w : World) (pw : Nat → Pos → Bool) (k : Nat) : State := decodeState w (pw k)

/-- What a non-dust source delivers into dust in Φ: `Strong` for a block, `Powered` otherwise. -/
def phiDel (w : World) (pw : Nat → Pos → Bool) (q : Nat) (s : Pos) (f : Source) : Bool :=
  if f = .solid then strong w (pw q) s else pw q s

section Decode

variable {m : Mode} {w : World} {pw : Nat → Pos → Bool}

/-- Air is never powered in an eager Φ solution (`KindsCover`). -/
theorem air_off {cfg : OrderConfig} {J : Justification Pos}
    (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J) :
    ∀ k c, w c = .air → pw k c = false := by
  intro k c hc
  cases hp : pw k c
  · rfl
  · exfalso
    rcases h.kinds k c hp with h | h | h | h <;>
      simp_all [kindsOf, torchesOf, Block.isTorch]

/-- **What a cell shows in Φ's state is `Powered`.** -/
theorem onSt_phiSel (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw) (h15 : Reach15 w pw)
    (hair : ∀ k c, w c = .air → pw k c = false) (k : Nat) (c : Pos) :
    onSt w (phiSel w pw k) c = pw k c := by
  cases hc : w c with
  | air => rw [hair k c hc]; simp [onSt, hc]
  | solid => rw [onSt_solid hc]; exact Bool.eq_iff_iff.2 (solid_iff hS hm hΦ h15 k hc)
  | dust =>
    rw [onSt_dust hc]
    apply Bool.eq_iff_iff.2
    rw [decide_eq_true_iff]
    exact level_pos_iff hS hm hΦ h15 k hc
  | torch a => rw [onSt_torch hc]; rfl
  | repeater d => rw [onSt_repeater hc]; rfl
  | switch a => rw [onSt_switch hc]; rfl

/-- The projected class of a cell is the truth table of `Powered`. -/
theorem cls_phiSel (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw) (h15 : Reach15 w pw)
    (hair : ∀ k c, w c = .air → pw k c = false) (N : Nat) (c : Pos) :
    cls w (phiSel w pw) N c = toMask (fun k => pw k c) N :=
  toMask_congr fun k _ => onSt_phiSel hS hm hΦ h15 hair k c

/-- Φ's state is settled for every case (S-a). -/
theorem phiSel_settled (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw) (h15 : Reach15 w pw)
    (k : Nat) : Settled w (phiSel w pw k) (pw k) :=
  settled_of_phi hS hm hΦ h15 k

/-- What a non-dust source physically delivers into dust in Φ's state is `phiDel`. -/
theorem physDelivers_phiSel {σ : Pos} {f : Source} (hf : f ≠ .dust) (k : Nat) :
    physDelivers w (phiSel w pw k) σ f .dust = phiDel w pw k σ f := by
  cases f with
  | dust => exact absurd rfl hf
  | solid => simp only [physDelivers, phiDel, ite_true]; exact (strong_eq w _ σ).symm
  | torch => simp [physDelivers, phiDel, phiSel, decodeState]
  | repeater => simp [physDelivers, phiDel, phiSel, decodeState]
  | switch => simp [physDelivers, phiDel, phiSel, decodeState]

/-- **`DustUniform` holds in every mode with the forward implications** (both Φ modes). -/
theorem dustUniform_of_phi (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw)
    (h15 : Reach15 w pw) (hair : ∀ k c, w c = .air → pw k c = false) (N : Nat) :
    DustUniform w (phiSel w pw) N := by
  intro a b k hf _
  rw [onSt_phiSel hS hm hΦ h15 hair k a, onSt_phiSel hS hm hΦ h15 hair k b]
  apply Bool.eq_iff_iff.2
  constructor
  · intro ha
    exact phi_forward hm hΦ hf (by simpa using ha)
  · intro hb
    exact phi_forward hm hΦ (feeds_dust_symm hf) (by simpa using hb)

end Decode

/-! ## Default mode: `WireRanked` from rule "정당화" -/

section Default

variable {w : World} {pw : Nat → Pos → Bool} {cfg : OrderConfig} {J : Justification Pos}

/-- The default mode's dust soundness is an equation: a relation into dust copies the dust. -/
theorem formula_dust_eq (hs : (toElectrical w pw).Soundness Mode.formula) {s t : Pos}
    {f : Source} (hfeed : feeds w s t f .dust = true) (q : Nat) :
    phiDel w pw q s f = pw q t := by
  have h := hs ⟨s, t, f, .dust⟩ q hfeed (fun h => h.2)
  have h1 := h.1 rfl
  have h2 := h.2 rfl
  apply Bool.eq_iff_iff.2
  by_cases hf : f = .solid
  · subst hf
    simp only [Electrical.delivered, toElectrical, and_self, ite_true] at h1 h2
    simp only [phiDel, ite_true]
    exact ⟨h1, h2⟩
  · simp only [Electrical.delivered, toElectrical, hf, false_and, ite_false] at h1 h2
    simp only [phiDel, hf, ite_false]
    exact ⟨h1, h2⟩

/--
**Every dust that is not `Unpowered` has a driver of its wire.** Following
contributions (coverage, rule "정당화") down `Rank` from a dust cell reaches a
non-dust source feeding a dust cell of the same wire; that source has lower rank,
and it delivers exactly the dust's power in every case.
-/
theorem dust_driver (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w)
      (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) :
    ∀ c, w c = .dust → ¬ J.unpowered c →
      ∃ σ c' f, DustConn w c c' ∧ f ≠ .dust ∧ feeds w σ c' f .dust = true ∧
        J.rank σ < J.rank c ∧ ∀ q, phiDel w pw q σ f = pw q c := by
  suffices H : ∀ n c, J.rank c < n → w c = .dust → ¬ J.unpowered c →
      ∃ σ c' f, DustConn w c c' ∧ f ≠ .dust ∧ feeds w σ c' f .dust = true ∧
        J.rank σ < J.rank c ∧ ∀ q, phiDel w pw q σ f = pw q c from
    fun c => H _ c (Nat.lt_succ_self _)
  intro n
  induction n with
  | zero => intro c h; exact absurd h (Nat.not_lt_zero _)
  | succ n ih =>
    intro c hlt hc hu
    obtain ⟨e, hJ, hd, hj⟩ := (hΦ.coverage c (hgiven c)).1 (Or.inl hc) hu
    have hO := hΦ.order e (by rw [hd]; exact hgiven c) hJ
    obtain ⟨s, t, f, j⟩ := e
    simp only at hd hj hO
    subst hd
    have hfeed0 : feeds w s t f j = true := hO.1
    have hjd : j = .dust := by
      cases j with
      | dust => rfl
      | solid => exact absurd rfl hj
      | repeater =>
        obtain ⟨d, hd⟩ := feeds_rep_dst hfeed0
        rw [hc] at hd; cases hd
    subst hjd
    have hr : J.rank s < J.rank t := hO.2.2.1 (by simp) hrank
    have heq := formula_dust_eq hΦ.sound hfeed0
    by_cases hf : f = .dust
    · subst hf
      have hs := feeds_dust_src hfeed0
      have hus : ¬ J.unpowered s := hO.2.2.2.2 (by simp)
      obtain ⟨σ, c', g, hconn, hg, hfeed', hρ, hdel⟩ := ih s (by omega) hs hus
      refine ⟨σ, c', g, DustConn.step (feeds_dust_symm hfeed0) hconn, hg, hfeed', by omega,
        fun q => ?_⟩
      rw [hdel q, ← heq q]
      simp [phiDel]
    · exact ⟨s, t, f, DustConn.refl t, hf, hfeed0, hr, heq⟩

/--
**`WireRanked` holds for default-mode Φ solutions**, with `ρ = Rank` and
`K = rank_levels + 1`.
-/
theorem wireRanked_of_phi_default (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) (h15 : Reach15 w pw) (N : Nat) :
    WireRanked w (phiSel w pw) N J.rank (cfg.rankLevels + 1) false := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  refine ⟨fun c => Nat.lt_succ_of_le (hΦ.bounded c).1, ?_, ?_⟩
  · intro c k hc _ hlev
    have hp : pw k c = true := (level_pos_iff hS modeOK_formula hSA h15 k hc).1 hlev
    have hu : ¬ J.unpowered c := fun hu => hΦ.unpowered c k hu hp
    obtain ⟨σ, c', f, hconn, hf, hfeed, hρ, hdel⟩ := dust_driver hΦ hgiven hrank c hc hu
    refine ⟨σ, c', f, hconn, hf, hfeed, ?_, fun _ => hρ, fun _ j _ => ?_⟩
    · rw [physDelivers_phiSel hf, hdel]; exact hp
    · rw [physDelivers_phiSel hf, hdel, onSt_phiSel hS modeOK_formula hSA h15 hair]
  · intro b k hb _ hbp hst
    have hp : pw k b = true := (solid_iff hS modeOK_formula hSA h15 k hb).1 hbp
    obtain ⟨e, hJ, hd, hj, hsrc⟩ := (hΦ.coverage b (hgiven b)).2 k hp hb
    have hO := hΦ.order e (by rw [hd]; exact hgiven b) hJ
    obtain ⟨s, t, f, j⟩ := e
    simp only at hd hj hO hsrc
    subst hd hj
    have hfeed : feeds w s t f .solid = true := hO.1
    have hr : J.rank s < J.rank t := hO.2.2.1 (by simp) hrank
    have hsrc' : pw k s = true := hsrc
    rcases source_cases f with rfl | rfl | hf
    · exact ⟨s, hfeed, (level_pos_iff hS modeOK_formula hSA h15 k (feeds_dust_src hfeed)).2 hsrc',
        hr⟩
    · simp [feeds] at hfeed
    · exfalso
      have := (strongPowered_iff (st := phiSel w pw k) hb).2 ⟨s, f, hf, hfeed, hsrc'⟩
      rw [hst] at this
      cases this

end Default

/-! ## The combined theorems -/

section Combined

variable {w : World} {pw : Nat → Pos → Bool} {cfg : OrderConfig} {J : Justification Pos}
  {cells : List Pos} {stage : Pos → Nat} {N : Nat} {ls : List Pos}

/--
**Every default-mode Φ solution projects to a class network** with
`levers + cost ≤ blocks`, without the hypotheses `DustUniform` and `WireRanked`.
The hypotheses are those of G1 (`g1_default`: finite world, placement rules, eager
Φ without `given` cells, `Reach15`, `GateAcyclic`), rank order on (`rank_levels > 0`,
no merged dust), and the instance shape of `class_bound.rs` (one lever per input with
distinct functions, outputs on dust/repeaters/torches with non-zero masks, classes in
the vocabulary). Masks are truth tables of `Powered`.
-/
theorem phi_projects_to_network_default (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (toMask (fun k => pw k c) N)) :
    ClassNet (probOf w (phiSel w pw) N ls (outs.map (·.2)) false vocab)
        (proj w (phiSel w pw) N cells (key w stage J.rank (cfg.rankLevels + 1)) ls false) ∧
      ls.length + cost (proj w (phiSel w pw) N cells (key w stage J.rank (cfg.rankLevels + 1))
        ls false) ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair N
  exact phys_projects_to_network hfin hS hga
    (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k) hll hln hlin
    (fun o ho => by
      obtain ⟨h1, h2, h3⟩ := hout o ho
      exact ⟨h1, h2, by rw [hcls]; exact h3⟩)
    (fun c hc => by rw [hcls]; exact hvoc c hc)
    (dustUniform_of_phi hS modeOK_formula hSA h15 hair N)
    (wireRanked_of_phi_default hS hΦ hgiven hrank h15 N)

/--
**The default-mode class-network bound is Lean-backed relative to Φ.** If every
`ClassNet` of the projected instance with ranks in `1..cost` (the Rust range) has
`levers + cost ≥ L` (what `class_floor` and the N3/N4 cube covers certify), then
every default-mode Φ solution has at least `L` blocks.
-/
theorem phi_class_network_bound_default (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (toMask (fun k => pw k c) N))
    {L : Nat}
    (hL : ∀ net, ClassNet (probOf w (phiSel w pw) N ls (outs.map (·.2)) false vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → L ≤ ls.length + cost net) :
    L ≤ blocks w cells := by
  obtain ⟨hnet, hcount⟩ := phi_projects_to_network_default hfin hS hΦ hgiven hrank h15 hga hll
    hln hlin hout hvoc
  obtain ⟨hc, hcost, hrange⟩ := compress_classNet hnet
  have := hL _ hc (fun x hx => by rw [hcost]; exact hrange x hx)
  rw [hcost] at this
  omega

/--
The merged mode with `DustUniform` discharged by Φ. `WireRanked` stays a hypothesis:
it is false for some merged Φ solutions (`cx_not_wireRanked`).
-/
theorem phi_projects_to_network_merged (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (toMask (fun k => pw k c) N))
    {ρ : Pos → Nat} {K : Nat} (hW : WireRanked w (phiSel w pw) N ρ K true) :
    ClassNet (probOf w (phiSel w pw) N ls (outs.map (·.2)) true vocab)
        (proj w (phiSel w pw) N cells (key w stage ρ K) ls true) ∧
      ls.length + cost (proj w (phiSel w pw) N cells (key w stage ρ K) ls true) ≤
        blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_mergedDust hSA h15 hair N
  exact phys_projects_to_network hfin hS hga
    (fun k _ => phiSel_settled hS modeOK_mergedDust hSA h15 k) hll hln hlin
    (fun o ho => by
      obtain ⟨h1, h2, h3⟩ := hout o ho
      exact ⟨h1, h2, by rw [hcls]; exact h3⟩)
    (fun c hc => by rw [hcls]; exact hvoc c hc)
    (dustUniform_of_phi hS modeOK_mergedDust hSA h15 hair N) hW

end Combined

/-! ## Merged mode: `WireRanked` is false for a merged Φ solution

```
z = 1:   A  B  W  C  D        A, C: levers on the west face of B, D
z = 0:         S              S: the block under the dust W
```

Case bit 0 is lever `A`, bit 1 is lever `C`. In case `A` the block `B` is strongly
powered and drives `W` (no other source of `W` is on). In case `C` the lever `C`
lights `W`, and `W` (a line toward `C`) points west into `B`, which is then powered
only weakly. -/

section Counterexample

def cxA : Pos := ⟨-1, 0, 1⟩
def cxB : Pos := ⟨0, 0, 1⟩
def cxW : Pos := ⟨1, 0, 1⟩
def cxC : Pos := ⟨2, 0, 1⟩
def cxD : Pos := ⟨3, 0, 1⟩
def cxS : Pos := ⟨1, 0, 0⟩

def cxBlocks : List (Pos × Block) :=
  [ (cxA, .switch (.wall .east)), (cxB, .solid), (cxW, .dust), (cxS, .solid),
    (cxC, .switch (.wall .east)), (cxD, .solid) ]

def cxW_ : World := World.ofList cxBlocks

def cxCells : List Pos := cxBlocks.map (·.1)

/-- The physical state for lever values `a` (lever `A`) and `c` (lever `C`). -/
def cxStB (a c : Bool) : State where
  lit p := (p == cxA && a) || (p == cxC && c)
  level p := if p == cxW && (a || c) then 15 else 0

/-- Case `q`: bit 0 is lever `A`, bit 1 is lever `C`. -/
def cxSt (q : Nat) : State := cxStB (q.testBit 0) (q.testBit 1)

def cxInp (q : Nat) : Pos → Bool := (cxSt q).lit

theorem cx_fin : FiniteWorld cxW_ cxCells := finite_ofList cxBlocks

theorem cx_support : Support cxW_ := support_of_check cx_fin (by decide)

theorem cx_settledB (a c : Bool) : Settled cxW_ (cxStB a c) (cxStB a c).lit := by
  cases a <;> cases c <;> exact settled_of_settledOn cx_fin (by decide)

theorem cx_settled (q : Nat) : Settled cxW_ (cxSt q) (cxInp q) := cx_settledB _ _

theorem cx_dust_eq {c : Pos} (h : cxW_ c = .dust) : c = cxW := by
  by_cases hc : c ∈ cxCells
  · have : ∀ c ∈ cxCells, cxW_ c = .dust → c = cxW := by decide
    exact this c hc h
  · rw [cx_fin c hc] at h; cases h

theorem cx_noDecay (q : Nat) : NoDecay cxW_ (cxSt q) := by
  intro s t hf _
  have hs := cx_dust_eq (feeds_dust_src hf)
  have ht := cx_dust_eq (feeds_dust_dst hf)
  subst hs ht
  exact absurd hf (by decide)

theorem cx_level (q : Nat) (p : Pos) : (cxSt q).level p ≤ 15 := by
  simp only [cxSt, cxStB]
  split <;> omega

theorem cx_wireFed : WireFed cxW_ := by
  intro c hc
  rcases hc with hc | ⟨d, hc⟩
  · have := cx_dust_eq hc
    subst this
    exact ⟨cxC, .switch, .dust, by decide, by decide⟩
  · by_cases hm : c ∈ cxCells
    · have : ∀ c ∈ cxCells, ∀ d ∈ Dir4.all, cxW_ c ≠ .repeater d := by decide
      exact absurd hc (this c hm d (mem_Dir4_all d))
    · rw [cx_fin c hm] at hc; cases hc

theorem cx_gateAcyclic : GateAcyclic cxW_ (fun _ => 0) :=
  gateAcyclic_of_check cx_fin cx_support (by decide)

/-- `rank_levels = stage_levels = 24`, merged dust (`lazy_dust_merge`). -/
def cxCfg : OrderConfig := ⟨24, 24, true⟩

/--
**The layout is a merged Φ solution**: the physical power satisfies the eager merged
Φ, the per-case dust clause of `lazy_dust_merge`, and is founded in the strong power
graph in every case (so every lazy loop clause holds).
-/
theorem cx_merged_phi :
    EagerPhi Mode.mergedDust cxCfg (kindsOf cxW_) (torchesOf cxW_)
        (toElectrical cxW_ (fun q => physPw cxW_ (cxSt q))) (physJ cxW_ (fun _ => 0)) ∧
      DustCovered cxW_ (fun q => physPw cxW_ (cxSt q)) ∧
      ∀ q, Founded (strongGraph (toElectrical cxW_ (fun q => physPw cxW_ (cxSt q)))
        (kindsOf cxW_) (torchesOf cxW_))
        ((toElectrical cxW_ (fun q => physPw cxW_ (cxSt q))).powered q) :=
  physical_merged cx_support cx_gateAcyclic rfl (fun _ => Nat.zero_le _) cx_wireFed cx_settled
    cx_noDecay cx_level

/-- The only wire of `W` is `W`. -/
theorem cx_conn {c : Pos} (h : DustConn cxW_ cxW c) : c = cxW := by
  suffices H : ∀ a, DustConn cxW_ a c → a = cxW → c = cxW from H _ h rfl
  intro a ha
  clear h
  induction ha with
  | refl => exact id
  | step hf _ ih => intro _; exact ih (cx_dust_eq (feeds_dust_dst hf))

/-- In case `A` only the block `B` delivers into `W`. -/
theorem cx_driver_A {σ : Pos} {f : Source} (hf : f ≠ .dust) (hfeed : feeds cxW_ σ cxW f .dust = true)
    (hdel : physDelivers cxW_ (cxSt 1) σ f .dust = true) : σ = cxB ∧ f = .solid := by
  have hσ : σ ∈ cxCells := Classical.byContradiction fun h =>
    feeds_src_ne_air hfeed (cx_fin σ h)
  have : ∀ σ ∈ cxCells, ∀ f ∈ allSources, f ≠ .dust → feeds cxW_ σ cxW f .dust = true →
      physDelivers cxW_ (cxSt 1) σ f .dust = true → σ = cxB ∧ f = .solid := by decide
  exact this σ hσ f (mem_allSources f) hf hfeed hdel

/--
**No order `ρ` makes the merged Φ solution `WireRanked`.** (Any choice of settled
states agrees with `cxSt` by G1; `cxSt` is the physical one.)
-/
theorem cx_not_wireRanked (ρ : Pos → Nat) (K : Nat) : ¬ WireRanked cxW_ cxSt 4 ρ K true := by
  intro hW
  -- case `C`: `B` is powered, not strongly, so its weak dust `W` comes first
  obtain ⟨e, hfe, -, hre⟩ := hW.weak cxB 2 rfl (by decide) (by decide) (by decide)
  have he := cx_dust_eq (feeds_dust_src hfe)
  subst he
  -- case `A`: `W` is lit and only `B` drives it, so `B` comes first
  obtain ⟨σ, c', f, hconn, hf, hfeed, hdel, hρ, -⟩ := hW.dust cxW 1 rfl (by decide) (by decide)
  have hc' := cx_conn hconn
  subst hc'
  obtain ⟨rfl, rfl⟩ := cx_driver_A hf hfeed hdel
  have := hρ rfl
  omega

/-- The class-network shape of the counterexample: `W` carries `A ∨ C`, `B` carries
`A ∨ C` with strong mask `A`. -/
theorem cx_classes :
    cls cxW_ cxSt 4 cxW = 0b1110 ∧ cls cxW_ cxSt 4 cxB = 0b1110 ∧
      smask cxW_ cxSt 4 cxB = 0b1010 := by
  decide

end Counterexample

end RedstoneFormal.Domain.PhiNet
