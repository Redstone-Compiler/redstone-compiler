import RedstoneFormal.DefaultMode

/-!
# The merged-dust mode (`lazy_dust_merge`, `Mode.mergedDust`): soundness and preservation

`lazy_dust_merge` (and `case_rank_levels > 0`) select `merged_dust()` in
`exact_placer.rsdsl`. Three things change against the default mode:

1. rule "건전성" grounds only the forward implication for dust sinks
   (`Mode.mergedDust`), so a dust line may carry the OR of several sources;
2. rule "정당화" grounds no `Rank` inequality (`RankOn` needs `¬ merged_dust()`),
   so acyclicity is left to the host's lazy loop clauses (`acyclic::refine`);
3. with `lazy_dust_merge`, rule "켜진 것은 켜진 원천이 있어야 함" adds a per-case
   dust clause: a powered dust has a contribution from a source that delivers
   in that case (`DustCovered` below).

This file states what that mode guarantees.

**Soundness (G1).** `g1_merged`: S-a, S-b and S-c never read the dust reverse
implication, so `g1_default` holds verbatim for `Mode.mergedDust` with the same
hypotheses (`Reach15`, `GateAcyclic`). The lazy loop clauses are what make
`Reach15` plausible: without them, two dust cells that power each other satisfy
every eager rule of the merged mode (`pair_eager`) although no settled state lights
them (`pair_unlit`, `pair_not_reach15`). Conversely, a merged solution founded in
the strong power graph (what the lazy clauses enforce on combinational
instances) lights only dust that physically reaches a driver (`reach_of_founded`);
the 15-step bound of `Reach15` is the remaining distance hypothesis.

**Preservation (G2).** `physical_merged`: take any world with the placement rules
and, for every case, a settled state. If the world is `GateAcyclic` with a stage
within `stage_levels`, every wire has an incoming relation, and lit dust never
decays to 0 along a dust relation, then the physical power assignment satisfies
the eager merged Φ (`EagerPhi Mode.mergedDust`), the extra per-case dust clause
(`DustCovered`), and is founded in the strong power graph in every case
(`physical_founded`), hence satisfies every region cut (`regionCut_of_founded`).
So neither the merged CNF fragment nor the lazy loop clauses cut a gate-acyclic
physical layout; what they can cut is confined to layouts with a structural gate
cycle (`physical_founded` needs only `FeedsStaged`). The default mode does not
have this property: the physical state of an OR made by one dust between two
levers violates `Soundness Mode.formula` (`or_formula_fails`) but satisfies the
merged mode (`or_merged_sound`).

What `physical_merged` does not cover: the class vocabulary (`Sig[c] is Carry(k)`,
`R` in `docs/representation_loss.md`), `allow_unpowered_wires = false` and the
rule that a torch carries a class that is not constantly off (`U`, `dead-torch`),
`grouped_feed_coverage`, the symmetry rules and `case_rank_levels > 0`.
-/

namespace RedstoneFormal.Geo

open Physics

/-! ## Configuration -/

/-- Merged dust switches the rank order off: acyclicity is lazy. -/
theorem merged_rankOff {cfg : OrderConfig} (h : cfg.mergedDust = true) : ¬ cfg.RankOn :=
  fun hr => by rw [hr.2] at h; cases h

/-! ## G1 -/

section G1

variable {Case : Type} {cfg : OrderConfig} {w : World} {pw : Case → Pos → Bool}
  {J : Justification Pos} {cells : List Pos}

/--
**G1 in the merged-dust mode.** `g1_default` for `Mode.mergedDust`: the S-a, S-b
and S-c proofs read the forward implications and the repeater reverse ones only.
-/
theorem g1_merged (hfin : FiniteWorld w cells) (hS : Support w)
    (h : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw) {stage : Pos → Nat}
    (hacyc : GateAcyclic w stage) (q : Case) :
    Settled w (decodeState w (pw q)) (pw q) ∧
    (∀ st, Settled w st (pw q) →
      GateAgree w st (decodeState w (pw q)) ∧ DustAgree w st (decodeState w (pw q))) ∧
    (∀ (rep : Pos → Nat) (r : Nat → TState) (S D : Nat),
      (∀ g, isGate w g = true → stage g ≤ S) →
      (∀ g, isGate w g = true → gateDelay w rep g ≤ D) →
      IsRun w (pw q) rep r → DustSettled w (r 0).st → PendOK w rep (r 0).pend →
      ∀ t, (S + 1) * (D + 1) ≤ t →
        GateAgree w (r t).st (decodeState w (pw q)) ∧
        DustAgree w (r t).st (decodeState w (pw q))) :=
  g1_default hfin hS modeOK_mergedDust h hgiven h15 hacyc q

/-- `g1_merged` with the structural check's certificate stage (`gate_cycle_check`). -/
theorem g1_merged_of_check (hfin : FiniteWorld w cells) (hS : Support w)
    (h : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw) {stage : Pos → Nat}
    (hcheck : gateAcyclicCheck w cells stage = true) (q : Case) :
    Settled w (decodeState w (pw q)) (pw q) ∧
    (∀ st, Settled w st (pw q) →
      GateAgree w st (decodeState w (pw q)) ∧ DustAgree w st (decodeState w (pw q))) :=
  g1_default_of_check hfin hS modeOK_mergedDust h hgiven h15 hcheck q

end G1

/-! ## Geometric helpers -/

section Helpers

variable {w : World}

/-- The source kind a block can send as. -/
def srcOf : Block → Option Source
  | .dust => some .dust
  | .solid => some .solid
  | .torch _ => some .torch
  | .repeater _ => some .repeater
  | .switch _ => some .switch
  | .air => none

/-- A relation's source kind is the kind of its source block. -/
theorem feeds_srcOf {s t : Pos} {f : Source} {j : Sink} (h : feeds w s t f j = true) :
    srcOf (w s) = some f := by
  cases f with
  | dust => cases j <;> simp only [feeds, Bool.and_eq_true] at h
            · rw [isDust_iff.1 h.1.1]; rfl
            · rw [isDust_iff.1 h.1]; rfl
            · rw [isDust_iff.1 h.1]; rfl
  | torch =>
    have ht : (w s).isTorch = true := by
      cases j <;> simp only [feeds, Bool.and_eq_true] at h
      · exact h.1.1
      · exact h.1
      · exact h.1.1
    obtain ⟨a, ha⟩ := isTorch_iff.1 ht
    rw [ha]; rfl
  | repeater => simp only [feeds] at h; split at h <;> simp_all [srcOf]
  | switch => simp only [feeds] at h; split at h <;> simp_all [srcOf]
  | solid =>
    cases j with
    | solid => simp [feeds] at h
    | dust =>
      simp only [feeds, hard, Bool.and_eq_true] at h
      rw [isSolid_iff.1 h.1.1.1]; rfl
    | repeater =>
      simp only [feeds, Bool.and_eq_true] at h
      rw [isSolid_iff.1 h.1]; rfl

/-- A non-dust relation into dust comes from a neighbour. -/
theorem feeds_adj {s t : Pos} {f : Source} (h : feeds w s t f .dust = true) (hf : f ≠ .dust) :
    ∃ e, s = t.step e := by
  cases f with
  | dust => exact absurd rfl hf
  | torch =>
    simp only [feeds, Bool.and_eq_true, List.any_eq_true, bne_iff_ne, ne_eq, beq_pos] at h
    obtain ⟨-, d, -, -, hd⟩ := h
    exact ⟨d.opposite, eq_step_iff.1 hd⟩
  | solid =>
    simp only [feeds, Bool.and_eq_true, List.any_eq_true, beq_pos] at h
    obtain ⟨-, d, -, hd⟩ := h
    exact ⟨d.opposite, eq_step_iff.1 hd⟩
  | repeater =>
    simp only [feeds] at h
    split at h
    next d _ =>
      simp only [Bool.and_eq_true, beq_pos] at h
      have h1 : t = s.step d.opposite.toDir6 := h.1
      exact ⟨d.opposite.toDir6.opposite, eq_step_iff.1 h1⟩
    next => simp at h
  | switch =>
    simp only [feeds] at h
    split at h
    next a _ =>
      simp only [Bool.and_eq_true, List.any_eq_true, bne_iff_ne, ne_eq, beq_pos] at h
      obtain ⟨-, d, -, -, hd⟩ := h
      exact ⟨d.opposite, eq_step_iff.1 hd⟩
    next => simp at h

/-- A relation into a block ends at a block (dust under dust is a block by `Support`). -/
theorem feeds_solid_dst (hS : Support w) {s t : Pos} {f : Source} (h : feeds w s t f .solid = true) :
    w t = .solid := by
  cases f with
  | dust =>
    simp only [feeds, Bool.and_eq_true, Bool.or_eq_true, beq_pos, List.any_eq_true] at h
    obtain ⟨hd, h | ⟨d, -, ⟨-, h⟩⟩⟩ := h
    · subst h; exact isSolid_iff.1 (hS.dust s (isDust_iff.1 hd))
    · exact isSolid_iff.1 h
  | torch => simp only [feeds, Bool.and_eq_true] at h; exact isSolid_iff.1 h.2
  | repeater =>
    simp only [feeds] at h
    split at h
    · simp only [Bool.and_eq_true] at h; exact isSolid_iff.1 h.2
    · simp at h
  | solid => simp [feeds] at h
  | switch =>
    simp only [feeds] at h
    split at h
    next a hsw => rw [beq_pos] at h; subst h; exact isSolid_iff.1 (hS.switch s a hsw)
    next => simp at h

/-- A relation into a repeater reads the repeater's back side. -/
theorem feeds_rep_back {s t : Pos} {f : Source} {d : Dir4} (ht : w t = .repeater d)
    (h : feeds w s t f .repeater = true) : s = t.step4 d := by
  cases f with
  | dust | torch | solid =>
    simp only [feeds, Bool.and_eq_true, List.any_eq_true, beq_pos, block_beq] at h
    obtain ⟨-, e, -, h1, h2⟩ := h
    exact repeater_back ht h1 h2
  | repeater =>
    simp only [feeds] at h
    split at h
    next e _ =>
      simp only [Bool.and_eq_true, beq_pos, block_beq] at h
      have hk : w t = .repeater e.opposite.opposite := by rw [Dir4.opposite_opposite]; exact h.2
      exact repeater_back ht h.1 hk
    next => simp at h
  | switch =>
    simp only [feeds] at h
    split at h
    next a _ =>
      simp only [Bool.and_eq_true, List.any_eq_true, beq_pos, block_beq] at h
      obtain ⟨e, -, ⟨-, h1⟩, h2⟩ := h
      exact repeater_back ht h1 h2
    next => simp at h

/-- A relation into a repeater ends at a repeater. -/
theorem feeds_rep_dst {s t : Pos} {f : Source} (h : feeds w s t f .repeater = true) :
    ∃ d, w t = .repeater d := by
  cases f with
  | dust | torch | solid =>
    simp only [feeds, Bool.and_eq_true, List.any_eq_true, beq_pos, block_beq] at h
    obtain ⟨-, e, -, -, h2⟩ := h
    exact ⟨_, h2⟩
  | repeater =>
    simp only [feeds] at h
    split at h
    next e _ => simp only [Bool.and_eq_true, block_beq] at h; exact ⟨_, h.2⟩
    next => simp at h
  | switch =>
    simp only [feeds] at h
    split at h
    next a _ =>
      simp only [Bool.and_eq_true, List.any_eq_true, block_beq] at h
      obtain ⟨e, -, -, h2⟩ := h
      exact ⟨_, h2⟩
    next => simp at h

/-- `foldl max` returns its start or one of the values. -/
theorem foldl_max_attain (g : Pos → Nat) : ∀ (l : List Pos) (a : Nat),
    l.foldl (fun m n => max m (g n)) a = a ∨ ∃ n ∈ l, l.foldl (fun m n => max m (g n)) a = g n
  | [], _ => Or.inl rfl
  | x :: xs, a => by
    simp only [List.foldl_cons]
    rcases foldl_max_attain g xs (max a (g x)) with h | ⟨n, hn, h⟩
    · rw [h]
      rcases Nat.le_total a (g x) with hle | hle
      · exact Or.inr ⟨x, List.mem_cons_self .., Nat.max_eq_right hle⟩
      · exact Or.inl (Nat.max_eq_left hle)
    · exact Or.inr ⟨n, List.mem_cons_of_mem _ hn, h⟩

end Helpers

/-! ## The physical power assignment -/

/-- The power of a cell in a physical state: dust by level, blocks by `blockPowered`, gates lit. -/
def physPw (w : World) (st : State) (c : Pos) : Bool :=
  match w c with
  | .dust => decide (st.level c > 0)
  | .solid => blockPowered w st c
  | .air => false
  | _ => st.lit c

section Physical

variable {w : World} {st : State}

theorem physPw_gate {c : Pos} (h : isGate w c = true) : physPw w st c = st.lit c := by
  cases hw : w c <;> simp_all [isGate, physPw]

theorem physPw_dust {c : Pos} (h : w c = .dust) : physPw w st c = decide (st.level c > 0) := by
  simp [physPw, h]

theorem physPw_solid {c : Pos} (h : w c = .solid) : physPw w st c = blockPowered w st c := by
  simp [physPw, h]

theorem torch_and (x : Pos) : ((w x).isTorch && physPw w st x) = ((w x).isTorch && st.lit x) := by
  cases hw : w x <;> simp [physPw, hw, Block.isTorch]

theorem beq_and (x : Pos) (b : Block) (hb : isGate (fun _ => b) x = true) :
    ((w x == b) && physPw w st x) = ((w x == b) && st.lit x) := by
  by_cases hx : w x = b
  · have : isGate w x = true := by unfold isGate at hb ⊢; rw [hx]; exact hb
    rw [physPw_gate this]
  · simp [beq_eq_false_iff_ne.2 hx]

/-- rsdsl `Strong` over the physical power is `strongPowered`. -/
theorem strong_physPw (c : Pos) : strong w (physPw w st) c = strongPowered w st c := by
  rw [← strong_eq]
  have h1 : ∀ d : Dir4, (w (c.step4 d) == .repeater d && physPw w st (c.step4 d)) =
      (w (c.step4 d) == .repeater d && st.lit (c.step4 d)) :=
    fun d => beq_and _ _ (by simp [isGate])
  have h2 : ∀ a : Attach, (w (c.step a.dir.opposite) == .switch a &&
      physPw w st (c.step a.dir.opposite)) =
      (w (c.step a.dir.opposite) == .switch a && st.lit (c.step a.dir.opposite)) :=
    fun a => beq_and _ _ (by simp [isGate])
  simp only [strong, torch_and, h1, h2]

/-- What a relation delivers, read through the physical power, is `physDelivers`. -/
theorem delivered_phys {s t : Pos} {f : Source} {j : Sink} (h : feeds w s t f j = true) :
    (if f = .solid ∧ j = .dust then strong w (physPw w st) s else physPw w st s) =
      physDelivers w st s f j := by
  have hsrc := feeds_srcOf h
  cases f with
  | dust =>
    have : w s = .dust := by cases hw : w s <;> simp_all [srcOf]
    simp [physPw_dust this, physDelivers]
  | solid =>
    have : w s = .solid := by cases hw : w s <;> simp_all [srcOf]
    cases j with
    | dust => simp [strong_physPw, physDelivers]
    | _ => simp [physPw_solid this, physDelivers]
  | torch | repeater | switch =>
    rw [physPw_gate (isGate_of_feeds h (by simp))]
    simp [physDelivers]

/-- The delivered value of the projected `Electrical`. -/
theorem elec_delivered_iff {Case : Type} {st : Case → State} {q : Case} {s t : Pos} {f : Source}
    {j : Sink} (h : feeds w s t f j = true) :
    (toElectrical w (fun q => physPw w (st q))).delivered q ⟨s, t, f, j⟩ ↔
      physDelivers w (st q) s f j = true := by
  rw [← delivered_phys h]
  unfold Electrical.delivered
  simp only [toElectrical]
  split <;> simp_all

/-- Lit dust never decays to 0 along a dust relation (the physical side of `Reach15`). -/
def NoDecay (w : World) (st : State) : Prop :=
  ∀ s t, feeds w s t .dust .dust = true → st.level s > 0 → st.level t > 0

/-- Every wire has an incoming relation (no isolated dust or repeater). -/
def WireFed (w : World) : Prop :=
  ∀ c, (w c = .dust ∨ ∃ d, w c = .repeater d) → ∃ s f j, j ≠ .solid ∧ feeds w s c f j = true

/--
The extra per-case clause of `lazy_dust_merge` in rule "켜진 것은 켜진 원천이 있어야 함":
a powered dust has a relation from a source that delivers in that case.
-/
def DustCovered {Case : Type} (w : World) (pw : Case → Pos → Bool) : Prop :=
  ∀ q c, w c = .dust → pw q c = true → ∃ s f, feeds w s c f .dust = true ∧
    (if f = .solid then strong w (pw q) s else pw q s) = true

theorem level_eq_target {inp : Pos → Bool} (hst : Settled w st inp) {c : Pos} (hc : w c = .dust) :
    st.level c = dustTarget w st c :=
  (settled_iff.1 hst).2 c (by simp [hc, Block.isDust])

theorem lit_eq_target {inp : Pos → Bool} (hst : Settled w st inp) (c : Pos) :
    st.lit c = gateTarget w inp st c :=
  (settled_iff.1 hst).1 c

theorem target_driven {c : Pos} {e : Dir6} (h : drivesDust w st c e = true) :
    dustTarget w st c = 15 := by
  unfold dustTarget
  have : Dir6.all.any (drivesDust w st c) = true := List.any_eq_true.2 ⟨e, mem_Dir6_all e, h⟩
  simp [this]

/-- A lit dust is driven, or it has a dust neighbour one level higher. -/
theorem lit_dust_cases {inp : Pos → Bool} (hst : Settled w st inp) {c : Pos} (hc : w c = .dust)
    (hl : st.level c > 0) :
    (∃ e, drivesDust w st c e = true) ∨
      ∃ n ∈ dustNeighbors w c, st.level c = st.level n - 1 := by
  have ht := level_eq_target hst hc
  unfold dustTarget at ht
  split at ht
  next hany =>
    obtain ⟨e, -, he⟩ := List.any_eq_true.1 hany
    exact Or.inl ⟨e, he⟩
  next =>
    rcases foldl_max_attain (fun n => st.level n - 1) (dustNeighbors w c) 0 with h | ⟨n, hn, h⟩
    · rw [h] at ht; omega
    · exact Or.inr ⟨n, hn, ht.trans h⟩

end Physical

section PhysicalPhi

variable {Case : Type} {w : World} {st : Case → State} {inp : Case → Pos → Bool}

/-- **The physical assignment satisfies rule "건전성" of the merged mode.** -/
theorem phys_sound (hS : Support w) (hst : ∀ q, Settled w (st q) (inp q))
    (hnd : ∀ q, NoDecay w (st q)) :
    (toElectrical w (fun q => physPw w (st q))).Soundness Mode.mergedDust := by
  intro e q hfeed _
  obtain ⟨s, t, f, j⟩ := e
  have hfeed : feeds w s t f j = true := hfeed
  have hpw : ∀ c, (toElectrical w (fun q => physPw w (st q))).powered q c ↔
      physPw w (st q) c = true := fun _ => Iff.rfl
  constructor
  · intro _ hd
    rw [elec_delivered_iff hfeed] at hd
    rw [hpw]
    cases j with
    | dust =>
      have ht := feeds_dust_dst hfeed
      rw [physPw_dust ht, decide_eq_true_eq]
      by_cases hf : f = .dust
      · subst hf
        exact hnd q s t hfeed (by simpa [physDelivers] using hd)
      · obtain ⟨e, rfl⟩ := feeds_adj hfeed hf
        have hdr := (drivesDust_iff hS ht e).2 ⟨f, hf, hfeed, hd⟩
        rw [level_eq_target (hst q) ht, target_driven hdr]; omega
    | solid =>
      have ht := feeds_solid_dst hS hfeed
      rw [physPw_solid ht]
      exact (blockPowered_iff ht).2 ⟨s, f, hfeed, hd⟩
    | repeater =>
      obtain ⟨d, ht⟩ := feeds_rep_dst hfeed
      rw [physPw_gate (by simp [isGate, ht])]
      have := lit_eq_target (hst q) t
      simp only [gateTarget, ht] at this
      rw [this]
      exact (repeaterInput_iff hS ht).2 ⟨s, f, hfeed, hd⟩
  · intro hr hp
    have hj : j = .repeater := by cases j <;> simp_all [Mode.mergedDust]
    subst hj
    rw [elec_delivered_iff hfeed]
    rw [hpw] at hp
    obtain ⟨d, ht⟩ := feeds_rep_dst hfeed
    rw [physPw_gate (by simp [isGate, ht])] at hp
    have := lit_eq_target (hst q) t
    simp only [gateTarget, ht] at this
    rw [this] at hp
    obtain ⟨s', f', hfeed', hd'⟩ := (repeaterInput_iff hS ht).1 hp
    have hs : s = s' := (feeds_rep_back ht hfeed).trans (feeds_rep_back ht hfeed').symm
    subst hs
    have hf : f = f' := Option.some.inj ((feeds_srcOf hfeed).symm.trans (feeds_srcOf hfeed'))
    subst hf
    exact hd'

/-- The physical assignment satisfies the torch rule. -/
theorem phys_torch (hS : Support w) (hst : ∀ q, Settled w (st q) (inp q)) :
    TorchRule (toElectrical w (fun q => physPw w (st q))) (torchesOf w) := by
  intro t q ht
  obtain ⟨a, ha⟩ := isTorch_iff.1 ht
  simp only [toElectrical, torchesOf, ha]
  have hsup := isSolid_iff.1 (hS.torch t a ha)
  rw [physPw_gate (by simp [isGate, ha]), physPw_solid hsup]
  have := lit_eq_target (hst q) t
  simp only [gateTarget, ha] at this
  rw [this]
  cases blockPowered w (st q) (t.step a.dir) <;> simp

/-- The physical assignment satisfies the coverage S-a reads. -/
theorem phys_phiSA (hS : Support w) (hst : ∀ q, Settled w (st q) (inp q))
    (hnd : ∀ q, NoDecay w (st q)) : PhiSA Mode.mergedDust w (fun q => physPw w (st q)) where
  sound := phys_sound hS hst hnd
  torch := phys_torch hS hst
  solidCovered := by
    intro q b hb hp
    rw [physPw_solid hb] at hp
    obtain ⟨s, f, hfeed, hd⟩ := (blockPowered_iff hb).1 hp
    refine ⟨s, f, hfeed, ?_⟩
    have := delivered_phys (st := st q) hfeed
    simp only [reduceCtorEq, and_false, ↓reduceIte] at this
    rw [this]; exact hd
  repeaterCovered := by
    intro q r d hr hp
    rw [physPw_gate (by simp [isGate, hr])] at hp
    have := lit_eq_target (hst q) r
    simp only [gateTarget, hr] at this
    rw [this] at hp
    obtain ⟨s, f, hfeed, -⟩ := (repeaterInput_iff hS hr).1 hp
    exact ⟨s, f, hfeed⟩

/-- **The physical assignment satisfies the per-case dust clause of `lazy_dust_merge`.** -/
theorem phys_dustCovered (hS : Support w) (hst : ∀ q, Settled w (st q) (inp q)) :
    DustCovered w (fun q => physPw w (st q)) := by
  intro q c hc hp
  simp only at hp ⊢
  rw [physPw_dust hc, decide_eq_true_eq] at hp
  rcases lit_dust_cases (hst q) hc hp with ⟨e, he⟩ | ⟨n, hn, hl⟩
  · obtain ⟨f, hf, hfeed, hd⟩ := (drivesDust_iff hS hc e).1 he
    refine ⟨c.step e, f, hfeed, ?_⟩
    have := delivered_phys (st := st q) hfeed
    simp only [and_true] at this
    rw [this]; exact hd
  · have hnd := isDust_iff.1 (mem_dustNeighbors_isDust hn)
    refine ⟨n, .dust, (dustNeighbors_iff hS hc n).1 hn, ?_⟩
    simp only [reduceCtorEq, ↓reduceIte]
    rw [physPw_dust hnd, decide_eq_true_eq]; omega

end PhysicalPhi

/-! ## Foundedness: what the lazy loop clauses keep -/

section Founded

variable {Case : Type} {w : World}

/-- The tie-break inside a stage: gates, then dust by falling level, then blocks. -/
def physSub (w : World) (st : State) (c : Pos) : Nat :=
  match w c with
  | .dust => 16 - st.level c
  | .solid => 17
  | _ => 0

theorem physSub_le {st : State} (c : Pos) : physSub w st c ≤ 17 := by
  unfold physSub; split <;> omega

theorem physSub_le_of_ne {st : State} {c : Pos} (h : w c ≠ .solid) : physSub w st c ≤ 16 := by
  cases hw : w c <;> simp_all [physSub]

theorem physSub_gate {st : State} {c : Pos} (h : isGate w c = true) : physSub w st c = 0 := by
  cases hw : w c <;> simp_all [isGate, physSub]

theorem physSub_dust {st : State} {c : Pos} (h : w c = .dust) : physSub w st c = 16 - st.level c := by
  simp [physSub, h]

theorem physSub_solid {st : State} {c : Pos} (h : w c = .solid) : physSub w st c = 17 := by
  simp [physSub, h]

/--
**The physical assignment of a gate-acyclic world is founded** in the strong power
graph (`LazyIndex` of a combinational instance), in every case. The lazy loop
clauses (`acyclic::refine`, region cuts) only exclude unfounded assignments
(`regionCut_of_founded`), so they never exclude it. Only `FeedsStaged` is needed:
torches are drivers.
-/
theorem physical_founded (hS : Support w) {stage : Pos → Nat} (hF : FeedsStaged w stage)
    {st : Case → State} {inp : Case → Pos → Bool} (hst : ∀ q, Settled w (st q) (inp q))
    (hlev : ∀ q p, (st q).level p ≤ 15) (q : Case) :
    Founded (strongGraph (toElectrical w (fun q => physPw w (st q))) (kindsOf w) (torchesOf w))
      ((toElectrical w (fun q => physPw w (st q))).powered q) := by
  apply founded_of_measure (fun c => stage c * 32 + physSub w (st q) c)
  intro c hp
  change physPw w (st q) c = true at hp
  cases hw : w c with
  | air => simp [physPw, hw] at hp
  | torch a => exact Or.inl (Or.inl (by simp [torchesOf, hw, Block.isTorch]))
  | switch a => exact Or.inl (Or.inr ⟨a, hw⟩)
  | solid =>
    rw [physPw_solid hw] at hp
    obtain ⟨s, f, hfeed, hd⟩ := (blockPowered_iff hw).1 hp
    have hns : w s ≠ .solid := by
      intro h
      have := feeds_srcOf hfeed
      rw [h] at this
      cases f <;> simp_all [srcOf, feeds]
    refine Or.inr (Or.inr ⟨.plain ⟨s, c, f, .solid⟩, rfl, ⟨hfeed, by simp⟩, ?_, ?_⟩)
    · change physPw w (st q) s = true
      have := delivered_phys (st := st q) hfeed
      simp only [reduceCtorEq, and_false, ↓reduceIte] at this
      rw [this]; exact hd
    · show stage s * 32 + physSub w (st q) s < stage c * 32 + physSub w (st q) c
      have h1 := (hF s c f .solid hfeed).1
      have h2 := physSub_le_of_ne (st := st q) hns
      rw [physSub_solid hw]; omega
  | repeater d =>
    rw [physPw_gate (by simp [isGate, hw])] at hp
    have := lit_eq_target (hst q) c
    simp only [gateTarget, hw] at this
    rw [this] at hp
    obtain ⟨s, f, hfeed, hd⟩ := (repeaterInput_iff hS hw).1 hp
    refine Or.inr (Or.inr ⟨.plain ⟨s, c, f, .repeater⟩, rfl, ⟨hfeed, by simp⟩, ?_, ?_⟩)
    · change physPw w (st q) s = true
      have := delivered_phys (st := st q) hfeed
      simp only [reduceCtorEq, and_false, ↓reduceIte] at this
      rw [this]; exact hd
    · show stage s * 32 + physSub w (st q) s < stage c * 32 + physSub w (st q) c
      have h1 := (hF s c f .repeater hfeed).2 rfl
      have h2 := physSub_le (st := st q) (w := w) s
      rw [physSub_gate (c := c) (by simp [isGate, hw])]; omega
  | dust =>
    rw [physPw_dust hw, decide_eq_true_eq] at hp
    have hsub : physSub w (st q) c = 16 - (st q).level c := physSub_dust hw
    have hl := hlev q c
    rcases lit_dust_cases (hst q) hw hp with ⟨e, he⟩ | ⟨n, hn, hln⟩
    · obtain ⟨f, hf, hfeed, hd⟩ := (drivesDust_iff hS hw e).1 he
      have hstage := (hF _ _ _ _ hfeed).1
      by_cases hfs : f = .solid
      · subst hfs
        have hb : w (c.step e) = .solid := by
          have := feeds_srcOf hfeed
          cases hw' : w (c.step e) <;> simp_all [srcOf]
        simp only [physDelivers] at hd
        obtain ⟨s0, f0, hf0, hfeed0, hlit⟩ := (strongPowered_iff hb).1 hd
        refine Or.inr (Or.inr ⟨.strong ⟨s0, c.step e, f0, .solid⟩ ⟨c.step e, c, .solid, .dust⟩,
          rfl, ⟨hfeed, rfl, rfl, hfeed0, ⟨rfl, hf0⟩, rfl⟩, ?_, ?_⟩)
        · change physPw w (st q) s0 = true
          rw [physPw_gate (isGate_of_feeds hfeed0 hf0)]; exact hlit
        · show stage s0 * 32 + physSub w (st q) s0 < stage c * 32 + physSub w (st q) c
          rw [physSub_gate (isGate_of_feeds hfeed0 hf0), hsub]
          have := (hF _ _ _ _ hfeed0).1
          omega
      · have hg : f = .torch ∨ f = .repeater ∨ f = .switch := by cases f <;> simp_all
        refine Or.inr (Or.inr ⟨.plain ⟨c.step e, c, f, .dust⟩, rfl, ⟨hfeed, by simp [hfs]⟩, ?_, ?_⟩)
        · change physPw w (st q) (c.step e) = true
          rw [physPw_gate (isGate_of_feeds hfeed hg)]
          rcases hg with rfl | rfl | rfl <;> simpa [physDelivers] using hd
        · show stage (c.step e) * 32 + physSub w (st q) (c.step e) < stage c * 32 + physSub w (st q) c
          rw [physSub_gate (isGate_of_feeds hfeed hg), hsub]; omega
    · have hnd := isDust_iff.1 (mem_dustNeighbors_isDust hn)
      have hfeed := (dustNeighbors_iff hS hw n).1 hn
      refine Or.inr (Or.inr ⟨.plain ⟨n, c, .dust, .dust⟩, rfl, ⟨hfeed, by simp⟩, ?_, ?_⟩)
      · change physPw w (st q) n = true
        rw [physPw_dust hnd, decide_eq_true_eq]; omega
      · show stage n * 32 + physSub w (st q) n < stage c * 32 + physSub w (st q) c
        rw [physSub_dust hnd, hsub]
        have := (hF _ _ _ _ hfeed).1
        have := hlev q n
        omega

/--
**Founded merged power reaches a driver.** In the strong power graph, every dust a
founded assignment lights is a finite number of dust steps from a dust cell a
lit source drives. `Reach15` adds the bound 14 on that number.
-/
theorem reach_step (hS : Support w) {pw : Case → Pos → Bool} (q : Case) (e : PowerArc Pos)
    (ha : (strongGraph (toElectrical w pw) (kindsOf w) (torchesOf w)).active e)
    (hps : pw q ((strongGraph (toElectrical w pw) (kindsOf w) (torchesOf w)).src e) = true)
    (ih : w ((strongGraph (toElectrical w pw) (kindsOf w) (torchesOf w)).src e) = .dust →
      ∃ k, reach w (pw q) k ((strongGraph (toElectrical w pw) (kindsOf w) (torchesOf w)).src e) = true)
    (hc : w ((strongGraph (toElectrical w pw) (kindsOf w) (torchesOf w)).dst e) = .dust) :
    ∃ k, reach w (pw q) k ((strongGraph (toElectrical w pw) (kindsOf w) (torchesOf w)).dst e) = true := by
  cases e with
  | plain e =>
    obtain ⟨s, t, f, j⟩ := e
    obtain ⟨hfeed, hns⟩ := ha
    have hfeed : feeds w s t f j = true := hfeed
    change pw q s = true at hps
    change w t = .dust at hc
    change w s = .dust → ∃ k, reach w (pw q) k s = true at ih
    change ∃ k, reach w (pw q) k t = true
    have hj : j = .dust := by
      cases j with
      | dust => rfl
      | solid => rw [feeds_solid_dst hS hfeed] at hc; cases hc
      | repeater => obtain ⟨d, hd⟩ := feeds_rep_dst hfeed; rw [hd] at hc; cases hc
    subst hj
    by_cases hfd : f = .dust
    · subst hfd
      have hsd : w s = .dust := by
        have := feeds_srcOf hfeed; cases hw : w s <;> simp_all [srcOf]
      obtain ⟨k, hk⟩ := ih hsd
      refine ⟨k + 1, ?_⟩
      simp only [reach, Bool.or_eq_true, List.any_eq_true]
      exact Or.inr ⟨s, (dustNeighbors_iff hS hc s).2 hfeed, hk⟩
    · obtain ⟨e, rfl⟩ := feeds_adj hfeed hfd
      have hfs : f ≠ .solid := fun h => hns ⟨h, rfl⟩
      have hdr : drivesDust w ⟨pw q, fun _ => 0⟩ t e = true := by
        refine (drivesDust_iff hS hc e).2 ⟨f, hfd, hfeed, ?_⟩
        cases f <;> simp_all [physDelivers]
      refine ⟨0, ?_⟩
      simp only [reach, Bool.and_eq_true, List.any_eq_true]
      exact ⟨by simp [hc, Block.isDust], e, mem_Dir6_all e, hdr⟩
  | strong d r =>
    obtain ⟨s0, b, f0, j0⟩ := d
    obtain ⟨b', t, f, j⟩ := r
    obtain ⟨hfr, hf, hj, hfd, ⟨hj0, hf0⟩, hdst⟩ := ha
    simp only at hf hj hj0 hdst hf0
    subst hf hj hj0 hdst
    have hfr : feeds w b t .solid .dust = true := hfr
    have hfd : feeds w s0 b f0 .solid = true := hfd
    change pw q s0 = true at hps
    change w t = .dust at hc
    change ∃ k, reach w (pw q) k t = true
    obtain ⟨e, rfl⟩ := feeds_adj hfr (by simp)
    have hb := feeds_solid_dst hS hfd
    have hdr : drivesDust w ⟨pw q, fun _ => 0⟩ t e = true := by
      refine (drivesDust_iff hS hc e).2 ⟨.solid, by simp, hfr, ?_⟩
      simp only [physDelivers]
      exact (strongPowered_iff hb).2 ⟨s0, f0, hf0, hfd, hps⟩
    refine ⟨0, ?_⟩
    simp only [reach, Bool.and_eq_true, List.any_eq_true]
    exact ⟨by simp [hc, Block.isDust], e, mem_Dir6_all e, hdr⟩

/--
**Founded merged power reaches a driver.** In the strong power graph, every dust a
founded assignment lights is a finite number of dust steps from a dust cell a
lit source drives. `Reach15` adds the bound 14 on that number.
-/
theorem reach_of_founded (hS : Support w) {pw : Case → Pos → Bool} (q : Case)
    (hf : Founded (strongGraph (toElectrical w pw) (kindsOf w) (torchesOf w))
      ((toElectrical w pw).powered q)) :
    ∀ c, w c = .dust → pw q c = true → ∃ k, reach w (pw q) k c = true := by
  intro c hc hp
  have h := hf c hp
  clear hp
  revert hc
  induction h with
  | driver hd _ =>
    intro hc
    rcases hd with ht | ⟨a, ha⟩
    · simp [torchesOf, hc, Block.isTorch] at ht
    · rw [hc] at ha; cases ha
  | @state e hs =>
    cases e with
    | plain e => exact fun _ => hs.2.2.elim
    | strong _ r => exact fun _ => hs.2.2.elim
  | step ha hps _ ih => exact reach_step hS q _ ha hps ih

end Founded

/-! ## Preservation (G2) -/

/-- The justification a physical layout carries: every present relation contributes. -/
def physJ (w : World) (stage : Pos → Nat) : Justification Pos where
  contrib e := feeds w e.src e.dst e.source e.sink = true
  rank _ := 0
  stage := stage
  given _ := False
  unpowered _ := False

section Preservation

variable {Case : Type} {w : World} {st : Case → State} {inp : Case → Pos → Bool}

/--
**Preservation for the merged mode (G2, electrical and lazy part).** A world with
the placement rules, a settled state for every case, a `GateAcyclic` stage within
`stage_levels`, no isolated wire, levels in `0..15` and no decay to 0 along a dust
relation: its physical power assignment, with every present relation as a
contribution, satisfies the eager merged Φ, the per-case dust clause of
`lazy_dust_merge`, and is founded in the strong power graph in every case (so it
satisfies every region cut the lazy loop clauses can add).
-/
theorem physical_merged (hS : Support w) {stage : Pos → Nat} (hacyc : GateAcyclic w stage)
    {cfg : OrderConfig} (hm : cfg.mergedDust = true) (hbound : ∀ c, stage c ≤ cfg.stageLevels)
    (hwire : WireFed w) (hst : ∀ q, Settled w (st q) (inp q)) (hnd : ∀ q, NoDecay w (st q))
    (hlev : ∀ q p, (st q).level p ≤ 15) :
    EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w)
        (toElectrical w (fun q => physPw w (st q))) (physJ w stage) ∧
      DustCovered w (fun q => physPw w (st q)) ∧
      ∀ q, Founded (strongGraph (toElectrical w (fun q => physPw w (st q))) (kindsOf w)
        (torchesOf w)) ((toElectrical w (fun q => physPw w (st q))).powered q) := by
  have hsa := phys_phiSA hS hst hnd
  refine ⟨⟨hsa.sound, hsa.torch, strongExplained_geo, ?_, ?_, ?_, ?_, ?_, ?_⟩,
    phys_dustCovered hS hst, physical_founded hS hacyc.1 hst hlev⟩
  · intro e _ hJ
    have hJ : feeds w e.src e.dst e.source e.sink = true := hJ
    exact ⟨hJ, fun hj _ _ => (hacyc.1 _ _ _ _ hJ).2 hj, fun _ hr => absurd hr (merged_rankOff hm),
      fun _ _ _ => (hacyc.1 _ _ _ _ hJ).1, fun _ h => h⟩
  · intro t ht _ _
    obtain ⟨a, ha⟩ := isTorch_iff.1 ht
    have := hacyc.2 t a ha
    simpa [physJ, torchesOf, ha] using this
  · intro c; exact ⟨Nat.zero_le _, hbound c⟩
  · intro c _
    refine ⟨fun hwc _ => ?_, fun q hp hs => ?_⟩
    · obtain ⟨s, f, j, hj, hfeed⟩ := hwire c hwc
      exact ⟨⟨s, c, f, j⟩, hfeed, rfl, hj⟩
    · obtain ⟨s, f, hfeed, hps⟩ := hsa.solidCovered q c hs hp
      exact ⟨⟨s, c, f, .solid⟩, hfeed, rfl, rfl, hps⟩
  · intro _ _ h; exact h.elim
  · intro q c hp
    change physPw w (st q) c = true at hp
    simp only [kindsOf, torchesOf]
    cases hw : w c with
    | air => simp [physPw, hw] at hp
    | solid => exact Or.inl rfl
    | dust => exact Or.inr (Or.inl (Or.inl rfl))
    | torch a => exact Or.inr (Or.inr (Or.inl (by simp [Block.isTorch])))
    | repeater d => exact Or.inr (Or.inl (Or.inr ⟨d, rfl⟩))
    | switch a => exact Or.inr (Or.inr (Or.inr ⟨a, rfl⟩))

/-- Every region cut holds on the physical assignment (strong and relay graphs). -/
theorem physical_regionCut (hS : Support w) {stage : Pos → Nat} (hF : FeedsStaged w stage)
    (hst : ∀ q, Settled w (st q) (inp q)) (hnd : ∀ q, NoDecay w (st q)) (hlev : ∀ q p, (st q).level p ≤ 15) (q : Case)
    (S : Pos → Prop) :
    RegionCut (strongGraph (toElectrical w (fun q => physPw w (st q))) (kindsOf w) (torchesOf w))
        ((toElectrical w (fun q => physPw w (st q))).powered q) S ∧
      RegionCut (relayGraph (toElectrical w (fun q => physPw w (st q))) (kindsOf w) (torchesOf w))
        ((toElectrical w (fun q => physPw w (st q))).powered q) S := by
  have hf := physical_founded hS hF hst hlev q
  refine ⟨regionCut_of_founded hf S, regionCut_of_founded ?_ S⟩
  exact founded_relay_of_strong (phys_sound hS hst hnd) (fun _ => rfl) hf

end Preservation

/-! ## Gate-free worlds and an order checker without ranks -/

section Checks

variable {Case : Type} {w : World}

/-- In a world without torches, repeaters and levers nothing drives dust. -/
theorem drivesDust_gateFree (hg : ∀ p, isGate w p = false) (st : State) (c : Pos) (e : Dir6) :
    drivesDust w st c e = false := by
  have ht : ∀ p, (w p).isTorch = false := fun p => by
    have := hg p; cases hw : w p <;> simp_all [isGate, Block.isTorch]
  have hr : ∀ p d, (w p == .repeater d) = false := fun p d => by
    have := hg p; cases hw : w p <;> simp_all [isGate]
  have hs : ∀ p a, (w p == .switch a) = false := fun p a => by
    have := hg p; cases hw : w p <;> simp_all [isGate]
  have hgc := hg (c.step e)
  cases hw : w (c.step e) <;> simp_all [drivesDust, isGate, strongPowered]

/-- `orderCheck` without the rank inequality (`RankOn` is off in the merged mode). -/
def orderCheckNoRank (w : World) (contrib : List (Feed Pos)) (stage : List (Pos × Nat)) : Bool :=
  contrib.all fun e => feeds w e.src e.dst e.source e.sink &&
    (e.sink != .repeater || decide (lookupNat stage e.src < lookupNat stage e.dst)) &&
    (e.sink == .repeater || decide (lookupNat stage e.src ≤ lookupNat stage e.dst))

theorem order_of_check_noRank {pw : Case → Pos → Bool} {contrib : List (Feed Pos)}
    {rank stage : List (Pos × Nat)} (cfg : OrderConfig) (hr : ¬ cfg.RankOn)
    (h : orderCheckNoRank w contrib stage = true) :
    OrderRules cfg (toElectrical w pw) (listJ contrib rank stage) := by
  intro e _ he
  have := List.all_eq_true.1 h e he
  simp only [Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, ne_eq, beq_iff_eq,
    decide_eq_true_eq] at this
  obtain ⟨⟨hf, h1⟩, h2⟩ := this
  refine ⟨hf, fun hj _ _ => ?_, fun _ h => absurd h hr, fun hj _ _ => ?_, fun _ h => h⟩
  · rcases h1 with h1 | h1
    · exact absurd hj h1
    · exact h1
  · rcases h2 with h2 | h2
    · exact absurd h2 hj
    · exact h2

end Checks

/-! ## Without the lazy loop clauses the merged mode is unsound -/

namespace Pair

def sA : Pos := ⟨0, 0, 0⟩
def sB : Pos := ⟨1, 0, 0⟩
def dA : Pos := ⟨0, 0, 1⟩
def dB : Pos := ⟨1, 0, 1⟩

/-- Two dust cells side by side on two blocks; nothing else. -/
def blocks : List (Pos × Block) := [(sA, .solid), (sB, .solid), (dA, .dust), (dB, .dust)]

def W : World := World.ofList blocks

def cells : List Pos := blocks.map (·.1)

/-- Φ's power: both dust cells and the blocks under them are on, in every case. -/
def pw (_ : Bool) (p : Pos) : Bool := decide (p ∈ cells)

/-- Each dust contributes to the other and to its block. -/
def contrib : List (Feed Pos) :=
  [⟨dA, dB, .dust, .dust⟩, ⟨dB, dA, .dust, .dust⟩, ⟨dA, sA, .dust, .solid⟩, ⟨dB, sB, .dust, .solid⟩]

def J : Justification Pos := listJ contrib [] []

/-- `rank_levels = stage_levels = 24` with `lazy_dust_merge`. -/
def cfg : OrderConfig := ⟨24, 24, true⟩

theorem fin : FiniteWorld W cells := finite_ofList blocks

theorem support : Support W := support_of_check fin (by decide)

theorem gateFree : ∀ p, isGate W p = false :=
  forall_of_cells fin (fun c hc => by simp [isGate, hc]) (by decide)

theorem pw_mem : ∀ q c, pw q c = true → c ∈ cells := by
  intro q c h; simpa [pw] using h

/-- **The pair satisfies every eager rule of the merged mode.** -/
theorem eager : EagerPhi Mode.mergedDust cfg (kindsOf W) (torchesOf W) (toElectrical W pw) J where
  sound := sound_of_check (cases := [false, true]) fin support bool_cases (by decide)
  torch := torch_of_check (cases := [false, true]) fin bool_cases (by decide)
  strong := strongExplained_geo
  order := order_of_check_noRank cfg (merged_rankOff rfl) (by decide)
  torchStage := torchStage_of_check fin cfg (by decide)
  bounded := bounded_of_check cfg (by decide) (by decide)
  coverage := coverage_of_check (cases := [false, true]) fin bool_cases (by decide)
  unpowered := fun _ _ h => h.elim
  kinds := kinds_of_check bool_cases pw_mem (by decide)

/-- It also satisfies the per-case dust clause of `lazy_dust_merge`. -/
theorem dustCovered : DustCovered W pw := by
  intro q c hc hp
  have hcm := pw_mem q c hp
  have : ∀ c ∈ cells, W c = .dust → c = dA ∨ c = dB := by decide
  rcases this c hcm hc with rfl | rfl
  · exact ⟨dB, .dust, by decide, by simp [pw, cells, blocks]⟩
  · exact ⟨dA, .dust, by decide, by simp [pw, cells, blocks]⟩

theorem neighbors_A : dustNeighbors W dA = [dB] := by decide
theorem neighbors_B : dustNeighbors W dB = [dA] := by decide

/-- **No settled state lights the pair**, whatever the inputs. -/
theorem unlit (st : State) (inp : Pos → Bool) (h : Settled W st inp) :
    st.level dA = 0 ∧ st.level dB = 0 := by
  have ha := level_eq_target h (c := dA) (by decide)
  have hb := level_eq_target h (c := dB) (by decide)
  have hnone : ∀ c, Dir6.all.any (drivesDust W st c) = false := fun c => by
    simp [drivesDust_gateFree gateFree]
  simp only [dustTarget, hnone, neighbors_A, neighbors_B, List.foldl_cons, List.foldl_nil,
    Bool.false_eq_true, ↓reduceIte] at ha hb
  omega

/-- Hence Φ's power is not the power of a settled state, and `Reach15` fails. -/
theorem not_reach15 : ¬ Reach15 W pw := by
  intro h15
  have hS := settled_of_phi support modeOK_mergedDust (phiSA_of_eager eager (fun _ h => h)) h15 true
  have hpos := (level_pos_iff support modeOK_mergedDust (phiSA_of_eager eager (fun _ h => h)) h15
    true (c := dA) (by decide)).2 (by decide)
  have := (unlit _ _ hS).1
  omega

/-- The lazy loop clauses reject it: the pair is unfounded in both power graphs. -/
theorem not_founded (q : Bool) :
    ¬ Founded (strongGraph (toElectrical W pw) (kindsOf W) (torchesOf W))
      ((toElectrical W pw).powered q) := by
  intro hf
  have hp : (toElectrical W pw).powered q dA := show decide (dA ∈ cells) = true by decide
  rcases regionCut_of_founded hf (fun _ => True) ⟨dA, trivial, hp⟩ with
    ⟨x, _, hd, _⟩ | ⟨e, _, hst⟩ | ⟨e, _, hout, _⟩
  · rcases hd with ht | ⟨a, ha⟩
    · have := gateFree x
      obtain ⟨a, ha⟩ := isTorch_iff.1 ht
      simp [isGate, ha] at this
    · have := gateFree x; simp [isGate, ha] at this
  · cases e with
    | plain e => exact hst.2.2
    | strong _ r => exact hst.2.2
  · exact hout trivial

end Pair

/--
**Merged Φ without the lazy loop clauses is unsound.** Two dust cells that power
each other satisfy the eager merged Φ and its per-case dust clause, but no settled
state lights them, so S-a fails for Φ's power (`Reach15` fails). The region cut
over the pair (`acyclic::refine`) is what rejects it.
-/
theorem merged_eager_not_physical :
    EagerPhi Mode.mergedDust Pair.cfg (kindsOf Pair.W) (torchesOf Pair.W)
        (toElectrical Pair.W Pair.pw) Pair.J ∧
      DustCovered Pair.W Pair.pw ∧
      (∀ st inp, Settled Pair.W st inp → st.level Pair.dA = 0) ∧
      ¬ Reach15 Pair.W Pair.pw ∧
      ∀ q, ¬ Founded (strongGraph (toElectrical Pair.W Pair.pw) (kindsOf Pair.W) (torchesOf Pair.W))
        ((toElectrical Pair.W Pair.pw).powered q) :=
  ⟨Pair.eager, Pair.dustCovered, fun st inp h => (Pair.unlit st inp h).1, Pair.not_reach15,
    Pair.not_founded⟩

/-! ## A merged OR: physical, merged-sound, not formula-sound -/

namespace OrDust

def sL : Pos := ⟨0, 0, 0⟩
def sM : Pos := ⟨1, 0, 0⟩
def sR : Pos := ⟨2, 0, 0⟩
def la : Pos := ⟨0, 0, 1⟩
def d : Pos := ⟨1, 0, 1⟩
def lb : Pos := ⟨2, 0, 1⟩

/--
```
z=1:  La  *  Lb      (floor levers on both sides of one dust)
z=0:  #   #  #
```
-/
def blocks : List (Pos × Block) :=
  [(sL, .solid), (sM, .solid), (sR, .solid), (la, .switch .floor), (d, .dust), (lb, .switch .floor)]

def W : World := World.ofList blocks

def cells : List Pos := blocks.map (·.1)

/-- Input `a = 1`, `b = 0`. -/
def inp (p : Pos) : Bool := p == la

/-- The settled state: lever `a` lit, the dust at 15. -/
def st : State where
  lit p := p == la
  level p := if p = d then 15 else 0

theorem fin : FiniteWorld W cells := finite_ofList blocks

theorem support : Support W := support_of_check fin (by decide)

theorem settled : Settled W st inp := settled_of_settledOn fin (by decide)

/-- Φ's view of that state. -/
def pw (_ : Unit) : Pos → Bool := physPw W st

theorem acyclic : GateAcyclic W (fun _ => 0) := gateAcyclic_of_check fin support (by decide)

theorem noDecay : NoDecay W st := by
  intro s t h _
  obtain ⟨hs, ht⟩ := feeds_mem fin support h
  have : ∀ s ∈ cells, ∀ t ∈ cells, feeds W s t .dust .dust = false := by decide
  rw [this s hs t ht] at h; cases h

theorem wireFed : WireFed W := by
  intro c hc
  have hcm : c ∈ cells := by
    refine Classical.byContradiction fun hn => ?_
    rcases hc with h | ⟨_, h⟩ <;> rw [fin c hn] at h <;> cases h
  have : ∀ c ∈ cells, isWireB (W c) = true → c = d := by decide
  have hwb : isWireB (W c) = true := by rcases hc with h | ⟨_, h⟩ <;> simp [h, isWireB]
  rw [this c hcm hwb]
  exact ⟨la, .switch, .dust, by decide, by decide⟩

theorem levels : ∀ (_ : Unit) p, st.level p ≤ 15 := by
  intro _ p; simp only [st]; split <;> omega

/-- **The physical OR is a merged-mode solution** (eager Φ, dust clause, founded). -/
theorem merged :
    EagerPhi Mode.mergedDust ⟨24, 24, true⟩ (kindsOf W) (torchesOf W) (toElectrical W pw)
        (physJ W (fun _ => 0)) ∧
      DustCovered W pw ∧
      ∀ q, Founded (strongGraph (toElectrical W pw) (kindsOf W) (torchesOf W))
        ((toElectrical W pw).powered q) :=
  physical_merged (cfg := ⟨24, 24, true⟩) (st := fun _ => st) (inp := fun _ => inp) support acyclic
    rfl (fun _ => by decide) wireFed (fun _ => settled) (fun _ => noDecay) levels

/-- **The same state violates rule "건전성" of the default mode**: the dust is on, lever `b` off. -/
theorem formula_fails : ¬ (toElectrical W pw).Soundness Mode.formula := by
  intro h
  have hf : feeds W lb d .switch .dust = true := by decide
  have hd : pw () d = true := by decide
  have hb : pw () lb = false := by decide
  have := (h ⟨lb, d, .switch, .dust⟩ () hf (fun h => h.2)).2 rfl hd
  simp [Electrical.delivered, toElectrical, hb] at this

end OrDust

/--
**The merged mode keeps a physical OR the default mode loses.** One dust between two
levers carries `a ∨ b`. Its physical state (`a = 1`, `b = 0`) satisfies the eager
merged Φ, the per-case dust clause and is founded, but violates the default
mode's reverse dust implication (`representation_loss.md`, cause `M`).
-/
theorem merged_keeps_or :
    (toElectrical OrDust.W OrDust.pw).Soundness Mode.mergedDust ∧
      ¬ (toElectrical OrDust.W OrDust.pw).Soundness Mode.formula :=
  ⟨OrDust.merged.1.sound, OrDust.formula_fails⟩

end RedstoneFormal.Geo
