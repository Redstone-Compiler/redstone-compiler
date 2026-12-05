import RedstoneFormal.PhiStaged
import RedstoneFormal.Order

/-!
# From the abstract Φ fragments of `Order.lean` to the geometric hypotheses

`Order.lean` states rule "정당화", coverage and the timing rules over an
abstract `Electrical`. Instantiated with `toElectrical w pw`, they give the
hypotheses that S-a and `staged_of_timing` read:

* `phiSA_of_eager`: `EagerPhi` (no `given` cells) ⇒ `PhiSA`;
* `strongExplained_geo`: `StrongExplained` holds for every geometric solution
  (it was a hypothesis in `Order.lean`);
* `feedsStaged_of_timing`, `torchStaged_of_rules`: `TimingRules` and the torch
  stage rule ⇒ `FeedsStaged`, `TorchStaged`.

`g1_of_eager` restates G1 with these inputs.
-/

namespace RedstoneFormal.Geo

open Physics

/-- The kinds coverage distinguishes, read off a world. -/
def kindsOf (w : World) : Kinds Pos where
  solid c := w c = .solid
  wire c := w c = .dust ∨ ∃ d, w c = .repeater d
  switch c := ∃ a, w c = .switch a

theorem feeds_dust_dst {w : World} {s t : Pos} {f : Source} (h : feeds w s t f .dust = true) :
    w t = .dust := by
  cases f <;> simp only [feeds, Bool.and_eq_true] at h
  · exact isDust_iff.1 h.1.2
  · exact isDust_iff.1 h.1.2
  · split at h
    · simp only [Bool.and_eq_true] at h; exact isDust_iff.1 h.2
    · simp at h
  · exact isDust_iff.1 h.1.2
  · split at h
    · simp only [Bool.and_eq_true] at h; exact isDust_iff.1 h.1
    · simp at h

variable {Case : Type} {w : World} {pw : Case → Pos → Bool}

/-- `StrongExplained` is a theorem of the geometry, not an assumption. -/
theorem strongExplained_geo : StrongExplained (toElectrical w pw) := by
  intro q b hb
  simp only [toElectrical] at hb
  have hsolid : w b = .solid := by
    simp only [strong, Bool.and_eq_true] at hb; exact isSolid_iff.1 hb.1
  have : strongPowered w ⟨pw q, fun _ => 0⟩ b = true := hb
  obtain ⟨s, f, hf, hfeed, hl⟩ := (strongPowered_iff hsolid).1 this
  refine ⟨⟨s, b, f, .solid⟩, hfeed, rfl, ⟨rfl, hf⟩, hl⟩

/-- The eager order and coverage rules give the coverage S-a reads. -/
theorem phiSA_of_eager {m : Mode} {cfg : OrderConfig} {J : Justification Pos}
    (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) : PhiSA m w pw where
  sound := h.sound
  torch := h.torch
  solidCovered := by
    intro q b hb hp
    obtain ⟨e, hJ, hd, hj, hs⟩ := (h.coverage b (hgiven b)).2 q hp hb
    have hfeed := (h.order e (by rw [hd]; exact hgiven b) hJ).1
    refine ⟨e.src, e.source, ?_, hs⟩
    have : feeds w e.src e.dst e.source e.sink = true := hfeed
    rwa [hd, hj] at this
  repeaterCovered := by
    intro q r d hr hp
    have hu : ¬ J.unpowered r := fun hu => h.unpowered r q hu hp
    obtain ⟨e, hJ, hd, hj⟩ := (h.coverage r (hgiven r)).1 (Or.inr ⟨d, hr⟩) hu
    have hfeed : feeds w e.src e.dst e.source e.sink = true :=
      (h.order e (by rw [hd]; exact hgiven r) hJ).1
    rw [hd] at hfeed
    refine ⟨e.src, e.source, ?_⟩
    cases hk : e.sink with
    | solid => exact absurd hk hj
    | dust => rw [hk] at hfeed; rw [feeds_dust_dst hfeed] at hr; cases hr
    | repeater => rwa [hk] at hfeed

/-- Rule "타이밍: 모든 전원 관계…" over the geometry is `FeedsStaged`. -/
theorem feedsStaged_of_timing {J : Justification Pos}
    (h : TimingRules (toElectrical w pw) (torchesOf w) J) : FeedsStaged w J.stage := by
  intro s t f j hfeed
  have := h.1 ⟨s, t, f, j⟩ hfeed
  simp only at this
  constructor
  · split at this <;> omega
  · intro hj; subst hj; simp at this; omega

/-- The torch stage rule (non-given torches) and the timing rule (given ones). -/
theorem torchStaged_of_rules {cfg : OrderConfig} {J : Justification Pos}
    (h : TimingRules (toElectrical w pw) (torchesOf w) J) (hT : TorchStage cfg (torchesOf w) J)
    (hon : cfg.StageOn) : TorchStaged w J.stage := by
  intro t a ht
  have htorch : (torchesOf w).torch t := by simp [torchesOf, ht, Block.isTorch]
  have hsup : (torchesOf w).support t = t.step a.dir := by simp [torchesOf, ht]
  by_cases hg : J.given t
  · have := h.2 t htorch hg; rwa [hsup] at this
  · have := hT t htorch hon hg; rwa [hsup] at this

/--
**G1 from the Order vocabulary.** An eager Φ solution with the timing rules
(no `given` cells, stages on), the placement rules, `Reach15`, a mode with the
forward and repeater-reverse implications, in a finite world: for every case the
decoded state is settled, unique, and every S1 run reaches it.
-/
theorem g1_of_eager {m : Mode} {cfg : OrderConfig} {J : Justification Pos} {cells : List Pos}
    (hfin : FiniteWorld w cells) (hS : Support w) (hm : ModeOK m)
    (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hon : cfg.StageOn)
    (htime : TimingRules (toElectrical w pw) (torchesOf w) J) (h15 : Reach15 w pw) (q : Case) :
    Settled w (decodeState w (pw q)) (pw q) ∧
    (∀ st, Settled w st (pw q) →
      GateAgree w st (decodeState w (pw q)) ∧ DustAgree w st (decodeState w (pw q))) ∧
    (∀ (rep : Pos → Nat) (r : Nat → TState) (S D : Nat),
      (∀ g, isGate w g = true → J.stage g ≤ S) →
      (∀ g, isGate w g = true → gateDelay w rep g ≤ D) →
      IsRun w (pw q) rep r → DustSettled w (r 0).st → PendOK w rep (r 0).pend →
      ∀ t, (S + 1) * (D + 1) ≤ t →
        GateAgree w (r t).st (decodeState w (pw q)) ∧
        DustAgree w (r t).st (decodeState w (pw q))) :=
  g1_combinational hfin hS hm (phiSA_of_eager h hgiven) h15 (feedsStaged_of_timing htime)
    (torchStaged_of_rules htime h.torchStage hon) q

end RedstoneFormal.Geo
