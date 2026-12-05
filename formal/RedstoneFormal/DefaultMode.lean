import RedstoneFormal.PhiExamples

/-!
# Combinational G1 in the default mode (no `timing`)

Without `timing`, rule "정당화" orders only the chosen contributions, and the
repeater ring of `PhiExamples.lean` is an eager Φ solution with a second
settled state (`ring_not_staged`). The Rust placer accepts that ring as it
stands (`docs/lean_g1_default_mode.md`). This file:

* names the missing world property, `GateAcyclic`: some stage function
  respects every present relation (`FeedsStaged`) and every torch support
  (`TorchStaged`). It is a property of the decoded world alone, and it is what
  `ExactTuning::gate_cycle_check` (Rust `gate_cycles.rs`) checks; the Rust check
  returns the stage function, which `stagedCheck`/`torchStagedCheck` re-check;
* proves G1 for default-mode eager Φ solutions under `GateAcyclic`
  (`g1_default`, `g1_default_of_check`);
* characterizes what `timing` removes from the default mode: an eager solution
  can be re-staged to satisfy the timing rules iff its world is `GateAcyclic`
  within `stage_levels` (`timing_iff_gateAcyclic`). So turning `timing` on, or
  adding the structural check, loses exactly the layouts with a structural gate
  cycle (and, for `timing`, those whose gate depth exceeds `stage_levels`);
* shows that foundedness (every region cut, all inputs) does not replace it:
  the ring is founded in both cases (`ring_founded`) and still has two settled
  states, and it is not `GateAcyclic` (`ring_not_gateAcyclic`).
-/

namespace RedstoneFormal.Geo

open Physics

/-- Some stage function respects every present relation and torch support. -/
def GateAcyclic (w : World) (stage : Pos → Nat) : Prop :=
  FeedsStaged w stage ∧ TorchStaged w stage

/-- The finite check a certificate stage passes (`PhiCheck.lean` checkers). -/
def gateAcyclicCheck (w : World) (cells : List Pos) (stage : Pos → Nat) : Bool :=
  stagedCheck w cells stage && torchStagedCheck w cells stage

theorem gateAcyclic_of_check {w : World} {cells : List Pos} {stage : Pos → Nat}
    (hfin : FiniteWorld w cells) (hS : Support w) (h : gateAcyclicCheck w cells stage = true) :
    GateAcyclic w stage := by
  simp only [gateAcyclicCheck, Bool.and_eq_true] at h
  exact ⟨feedsStaged_of_check hfin hS h.1, torchStaged_of_check hfin h.2⟩

/-- A `GateAcyclic` world is `Staged` for every lever input. -/
theorem staged_of_gateAcyclic {w : World} {stage : Pos → Nat} {cells : List Pos}
    (hS : Support w) (hfin : FiniteWorld w cells) (h : GateAcyclic w stage)
    (input : Pos → Bool) : Staged w input stage :=
  staged_of_timing hS h.1 hfin h.2 input

section G1

variable {Case : Type} {m : Mode} {cfg : OrderConfig} {w : World} {pw : Case → Pos → Bool}
  {J : Justification Pos} {cells : List Pos}

/--
**G1 in the default mode.** An eager Φ solution (rule "정당화" on chosen
contributions only, any rank/stage configuration, no `given` cells) in a mode
with the forward and repeater-reverse implications, with `Reach15`, in a finite
world with the placement rules, whose world is `GateAcyclic` for some `stage`:
for every case the decoded state is settled, every settled state agrees with
it, and every S1 run reaches it (with `stage` bounding the convergence time).
-/
theorem g1_default (hfin : FiniteWorld w cells) (hS : Support w) (hm : ModeOK m)
    (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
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
  g1_combinational hfin hS hm (phiSA_of_eager h hgiven) h15 hacyc.1 hacyc.2 q

/-- `g1_default` with the structural check's certificate stage. -/
theorem g1_default_of_check (hfin : FiniteWorld w cells) (hS : Support w) (hm : ModeOK m)
    (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw) {stage : Pos → Nat}
    (hcheck : gateAcyclicCheck w cells stage = true) (q : Case) :
    Settled w (decodeState w (pw q)) (pw q) ∧
    (∀ st, Settled w st (pw q) →
      GateAgree w st (decodeState w (pw q)) ∧ DustAgree w st (decodeState w (pw q))) :=
  let g := g1_default hfin hS hm h hgiven h15 (gateAcyclic_of_check hfin hS hcheck) q
  ⟨g.1, g.2.1⟩

end G1

/-! ## What `timing` removes -/

section Timing

variable {Case : Type} {m : Mode} {cfg : OrderConfig} {w : World} {pw : Case → Pos → Bool}
  {J : Justification Pos}

/-- The timing rules and the torch stage rule make the solver's own `Stage` a `GateAcyclic` witness. -/
theorem gateAcyclic_of_timing (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hon : cfg.StageOn) (htime : TimingRules (toElectrical w pw) (torchesOf w) J) :
    GateAcyclic w J.stage :=
  ⟨feedsStaged_of_timing htime, torchStaged_of_rules htime h.torchStage hon⟩

/--
Re-staging: an eager solution whose world is `GateAcyclic` for a `stage` within
`stage_levels` stays an eager solution with `Stage := stage`, and then also
satisfies the timing rules. Nothing else changes (contributions, ranks, power).
-/
theorem timing_of_gateAcyclic
    (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    {stage : Pos → Nat} (hacyc : GateAcyclic w stage) (hb : ∀ c, stage c ≤ cfg.stageLevels) :
    EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) { J with stage := stage } ∧
    TimingRules (toElectrical w pw) (torchesOf w) { J with stage := stage } := by
  have hF := hacyc.1
  have hT : ∀ t, (torchesOf w).torch t → stage ((torchesOf w).support t) < stage t := by
    intro t ht
    obtain ⟨a, ha⟩ := isTorch_iff.1 ht
    have hsup : (torchesOf w).support t = t.step a.dir := by simp [torchesOf, ha]
    rw [hsup]; exact hacyc.2 t a ha
  refine ⟨{ h with order := ?_, torchStage := ?_, bounded := ?_ }, ?_, ?_⟩
  · intro e hg hc
    obtain ⟨hf, _, hrk, _, hun⟩ := h.order e hg hc
    have hfs := hF e.src e.dst e.source e.sink hf
    refine ⟨hf, fun hj _ _ => hfs.2 hj, hrk, fun _ _ _ => hfs.1, hun⟩
  · intro t ht _ _; exact hT t ht
  · intro c; exact ⟨(h.bounded c).1, hb c⟩
  · intro e hf
    have hfs := hF e.src e.dst e.source e.sink hf
    show stage e.src + _ ≤ stage e.dst
    split
    · next hj => have := hfs.2 hj; omega
    · omega
  · intro t ht _; exact hT t ht

/--
**`timing` loses exactly the structural gate cycles.** With stages on, an
eager default-mode solution can be completed to a timing-mode solution by
changing only `Stage` iff its world is `GateAcyclic` with a stage function
bounded by `stage_levels`.
-/
theorem timing_iff_gateAcyclic
    (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J) (hon : cfg.StageOn) :
    (∃ stage : Pos → Nat,
      EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) { J with stage := stage } ∧
      TimingRules (toElectrical w pw) (torchesOf w) { J with stage := stage }) ↔
    (∃ stage : Pos → Nat, GateAcyclic w stage ∧ ∀ c, stage c ≤ cfg.stageLevels) := by
  constructor
  · rintro ⟨stage, he, ht⟩
    exact ⟨stage, gateAcyclic_of_timing he hon ht, fun c => (he.bounded c).2⟩
  · rintro ⟨stage, hacyc, hb⟩
    exact ⟨stage, timing_of_gateAcyclic h hacyc hb⟩

end Timing

/-! ## The ring: founded, not `GateAcyclic` -/

/-- The ring world admits no `GateAcyclic` stage. -/
theorem ring_not_gateAcyclic : ∀ stage, ¬ GateAcyclic ringW stage :=
  fun stage hacyc => ring_not_staged stage (staged_of_gateAcyclic ring_support ring_fin hacyc _)

/--
**Foundedness does not give uniqueness.** In both lever cases the ring's Φ
power is founded in the relay graph (so every region cut of `acyclic.rs` holds),
yet with the lever off the world has a second settled state.
-/
theorem ring_founded (q : Bool) :
    Founded (relayGraph (toElectrical ringW ringPw) (kindsOf ringW) (torchesOf ringW))
      ((toElectrical ringW ringPw).powered q) :=
  founded_withRoots
    (eager_founded ring_eager ⟨by decide, rfl⟩ (show 0 < 24 by decide)
      (fun _ => ⟨rfl, rfl⟩) (fun _ => rfl) q)
    (fun _ h => h.elim)

/-- Founded in every case, yet two settled states with the lever off. -/
theorem ring_founded_not_unique :
    (∀ q, Founded (relayGraph (toElectrical ringW ringPw) (kindsOf ringW) (torchesOf ringW))
      ((toElectrical ringW ringPw).powered q)) ∧
    Settled ringW (decodeState ringW (ringPw false)) (ringPw false) ∧
    Settled ringW ringOn (ringPw false) ∧
    (decodeState ringW (ringPw false)).lit ringR1 ≠ ringOn.lit ringR1 :=
  ⟨ring_founded, ring_settled_off, ring_settled_on, by decide⟩

/-! ## The inverter: certificate stage -/

/-- The inverter's timing stage passes the structural check. -/
theorem inv_gateAcyclic : GateAcyclic (decode invκ) (lookupNat invStage) :=
  ⟨inv_feedsStaged, inv_torchStaged⟩

end RedstoneFormal.Geo
