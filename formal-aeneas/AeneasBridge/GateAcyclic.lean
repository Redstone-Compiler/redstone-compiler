import AeneasBridge.Stages
import RedstoneFormal.DefaultMode

/-!
# Rust gate-cycle acceptance ⇒ `GateAcyclic`

`stages_spec` (in `Stages.lean`) is a statement about the Lean code Aeneas
generated from `crates/stage-relax`, the function `gate_cycles.rs` uses to
accept a layout. This file links it to `formal/`'s `GateAcyclic`
(`DefaultMode.lean`), under which `g1_default` gives combinational G1.

The link has one hypothesis that is **not proved**: `ArcsCover`, i.e. the arc
list Rust builds from the SAT model (`gate_cycles::arcs`, reading
`Encoding.relations` and `Encoding.torch`) contains every present `Feeds`
relation and every torch support of the decoded world, with cell indices given
by `idx`. That is the encoding ↔ world correspondence (grounding of
`exact_placer.rsdsl` by `dsl.rs` and the decoder), which this experiment does
not translate.
-/

namespace RedstoneAeneas

open Aeneas Aeneas.Std Result stage_relax
open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo

/-- The arc list covers the world: every present relation and torch support is
an arc between the indices of its cells, strict for repeater sinks and torch
supports. Assumed (see the module docstring). -/
def ArcsCover (w : World) (idx : Pos → Nat) (arcs : List Arc) : Prop :=
  (∀ s t f j, feeds w s t f j = true →
    ∃ a ∈ arcs, a.from.val = idx s ∧ a.to.val = idx t ∧ (j = .repeater → a.strict = true)) ∧
  (∀ t b, w t = .torch b →
    ∃ a ∈ arcs, a.from.val = idx (t.step b.dir) ∧ a.to.val = idx t ∧ a.strict = true)

/-- A stage list respecting every arc of a covering list is a `GateAcyclic` witness. -/
theorem gateAcyclic_of_respects {w : World} {idx : Pos → Nat} {arcs : List Arc}
    {st : List Usize} (hc : ArcsCover w idx arcs) (hr : ∀ a ∈ arcs, Respects st a) :
    GateAcyclic w (fun p => (st[idx p]!).val) := by
  refine ⟨fun s t f j hfeed => ?_, fun t b hb => ?_⟩
  · obtain ⟨a, ha, hs, ht, hj⟩ := hc.1 s t f j hfeed
    have := hr a ha
    unfold Respects strictN at this
    rw [hs, ht] at this
    dsimp only
    refine ⟨by split at this <;> omega, fun hrep => ?_⟩
    rw [hj hrep, ite_eq_left rfl] at this
    omega
  · obtain ⟨a, ha, hs, ht, hstrict⟩ := hc.2 t b hb
    have := hr a ha
    unfold Respects strictN at this
    rw [hs, ht, hstrict, ite_eq_left rfl] at this
    dsimp only
    omega

/--
**Rust acceptance ⇒ `GateAcyclic`.** If the Rust `stage_relax::stages` (as
translated by Aeneas) returns a stage vector for an arc list that covers the
world, the world is `GateAcyclic` with that stage function. Hypotheses: indices
in range and no `usize` overflow (`hB`), and the unproved `ArcsCover`.
-/
theorem gateAcyclic_of_stages {w : World} {idx : Pos → Nat}
    (cells : Usize) (arcs : Slice Arc)
    (hidx : ∀ a ∈ arcs.val, a.from.val < cells.val ∧ a.to.val < cells.val)
    (hB : (cells.val + 2) * (arcs.length + 1) ≤ Usize.max)
    (hc : ArcsCover w idx arcs.val)
    {st : alloc.vec.Vec Usize} (h : stages cells arcs = ok (some st)) :
    GateAcyclic w (fun p => (st.val[idx p]!).val) := by
  have hs := stages_spec cells arcs hidx hB
  rw [h, WP.spec_ok] at hs
  exact gateAcyclic_of_respects hc (hs st rfl).2

/-- Under the same index and overflow hypotheses the Rust function does not
panic (index out of bounds, overflow) and does not diverge. -/
theorem stages_no_panic (cells : Usize) (arcs : Slice Arc)
    (hidx : ∀ a ∈ arcs.val, a.from.val < cells.val ∧ a.to.val < cells.val)
    (hB : (cells.val + 2) * (arcs.length + 1) ≤ Usize.max) :
    (∀ e, stages cells arcs ≠ fail e) ∧ stages cells arcs ≠ div := by
  have hs := stages_spec cells arcs hidx hB
  refine ⟨fun e he => ?_, fun he => ?_⟩
  · rw [he, WP.spec_fail] at hs; exact hs
  · rw [he, WP.spec_div] at hs; exact hs

/-- Combined with `g1_default`: a default-mode eager Φ solution whose arc list
Rust accepted has a unique settled state per case realizing the truth table
(the hypotheses of `g1_default` other than `GateAcyclic` are unchanged). -/
theorem gateAcyclic_witness_exists {w : World} {idx : Pos → Nat}
    (cells : Usize) (arcs : Slice Arc)
    (hidx : ∀ a ∈ arcs.val, a.from.val < cells.val ∧ a.to.val < cells.val)
    (hB : (cells.val + 2) * (arcs.length + 1) ≤ Usize.max)
    (hc : ArcsCover w idx arcs.val)
    {st : alloc.vec.Vec Usize} (h : stages cells arcs = ok (some st)) :
    ∃ stage : Pos → Nat, GateAcyclic w stage :=
  ⟨_, gateAcyclic_of_stages cells arcs hidx hB hc h⟩

end RedstoneAeneas
