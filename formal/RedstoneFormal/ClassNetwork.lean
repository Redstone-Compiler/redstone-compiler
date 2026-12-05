import RedstoneFormal.Phi

/-!
# Local facts behind the class-network bound (`docs/fast_optimal_xor.md`)

The class-network bound (`class_bound.rs`) projects a Φ solution onto an
abstract network over the signal vocabulary. This file proves the local,
per-relation facts that projection uses, on the electrical fragment of Φ
(`Phi.lean`): no geometry, any box.

* `torch_complement`, `support_class_ne`: a torch carries the complement of
  its support's class, so torches of different classes sit on supports of
  different classes.
* `copy_class`: in the default mode (`Mode.formula`) a present feed into dust
  or a repeater, other than a block's strong power into dust, carries exactly
  the class of the sink (rule "건전성", both directions).
* `strong_copy`: the same for a block's strong power into dust, with the
  block's strong power in place of its class.
* `solid_sub`, `merged_dust_sub`: a feed into a solid (any mode), and in the
  merged-dust mode any feed into dust, carries a subset of the sink's class.
* `nodes_le_cells`: distinct abstract nodes realized by cells need that many
  distinct cells (the counting step; with `node ∘ above` it is the torch
  capacity: torches of one class power at most as many blocks as there are
  such torches).

What is *not* proved here: that the whole projection of a Φ solution is a
model of the abstract SAT problem (the coverage and ordering parts and the
sum over nodes). That argument is in the doc and is labelled "argued".
-/

namespace RedstoneFormal
namespace ClassNetwork

variable {Cell Case Class : Type}

/-- Classes are told apart by their truth tables (vocabulary classes have
distinct functions). -/
def Separated (on : Class → Case → Prop) : Prop :=
  ∀ j k, (∀ q, on j q ↔ on k q) → j = k

/-- A torch carries the complement of its support's class. -/
theorem torch_complement {E : Electrical Cell Case} {T : Torches Cell}
    {on : Class → Case → Prop} {sig : Cell → Class}
    (hT : TorchRule E T) (hL : Labelled E on sig) {t : Cell} (ht : T.torch t) :
    ∀ q, on (sig t) q ↔ ¬ on (sig (T.support t)) q := by
  intro q
  rw [← hL q t, ← hL q (T.support t)]
  exact hT t q ht

/-- Torches of different classes have supports of different classes. -/
theorem support_class_ne {E : Electrical Cell Case} {T : Torches Cell}
    {on : Class → Case → Prop} {sig : Cell → Class}
    (hT : TorchRule E T) (hL : Labelled E on sig) (hsep : Separated on)
    {t u : Cell} (ht : T.torch t) (hu : T.torch u) (hne : sig t ≠ sig u) :
    sig (T.support t) ≠ sig (T.support u) := by
  intro hs
  apply hne
  apply hsep
  intro q
  rw [torch_complement hT hL ht q, torch_complement hT hL hu q, hs]

/-- Default mode: a present, uncut feed into dust or a repeater delivers
exactly the sink's power in every case. -/
theorem formula_delivers {E : Electrical Cell Case} (hS : E.Soundness Mode.formula)
    {e : Feed Cell} (he : E.feeds e) (hopen : ¬ E.isOpen e) (hsink : e.sink ≠ .solid) :
    ∀ q, E.delivered q e ↔ E.powered q e.dst := by
  intro q
  have h := hS e q he hopen
  have hr : Mode.formula.reverse e.source e.sink = true := by
    simp [Mode.formula, hsink]
  exact ⟨h.1 rfl, h.2 hr⟩

/-- Default mode: a present, uncut feed into dust or a repeater that is not a
block's strong power into dust carries exactly the sink's class. -/
theorem copy_class {E : Electrical Cell Case} {on : Class → Case → Prop} {sig : Cell → Class}
    (hS : E.Soundness Mode.formula) (hL : Labelled E on sig) (hsep : Separated on)
    {e : Feed Cell} (he : E.feeds e) (hopen : ¬ E.isOpen e) (hsink : e.sink ≠ .solid)
    (hweak : ¬ (e.source = .solid ∧ e.sink = .dust)) :
    sig e.src = sig e.dst := by
  apply hsep
  intro q
  have h := formula_delivers hS he hopen hsink q
  simp only [Electrical.delivered, hweak, ite_false] at h
  rw [← hL q e.src, ← hL q e.dst]
  exact h

/-- Default mode: dust beside a block copies the block's strong power. -/
theorem strong_copy {E : Electrical Cell Case} {on : Class → Case → Prop} {sig : Cell → Class}
    (hS : E.Soundness Mode.formula) (hL : Labelled E on sig)
    {e : Feed Cell} (he : E.feeds e) (hopen : ¬ E.isOpen e)
    (hsrc : e.source = .solid) (hsink : e.sink = .dust) :
    ∀ q, E.strong q e.src ↔ on (sig e.dst) q := by
  intro q
  have h := formula_delivers hS he hopen (by rw [hsink]; decide) q
  simp only [Electrical.delivered, hsrc, hsink, and_self, ite_true] at h
  rw [← hL q e.dst]
  exact h

/-- Any mode that grounds the forward implication: a feed into a solid
carries a subset of the solid's class. -/
theorem solid_sub {E : Electrical Cell Case} {on : Class → Case → Prop} {sig : Cell → Class}
    {m : Mode} (hS : E.Soundness m) (hL : Labelled E on sig)
    {e : Feed Cell} (he : E.feeds e) (hopen : ¬ E.isOpen e) (hsink : e.sink = .solid)
    (hf : m.forward e.source .solid = true) :
    ∀ q, on (sig e.src) q → on (sig e.dst) q := by
  intro q hq
  have h := (hS e q he hopen).1 (by rw [hsink]; exact hf)
  have hweak : ¬ (e.source = .solid ∧ e.sink = .dust) := by
    rintro ⟨_, h2⟩
    rw [hsink] at h2
    cases h2
  rw [← hL q e.dst]
  apply h
  simp only [Electrical.delivered, hweak, ite_false]
  rw [hL q e.src]
  exact hq

/-- Merged-dust mode: a feed into dust (other than strong power) carries a
subset of the dust's class. -/
theorem merged_dust_sub {E : Electrical Cell Case} {on : Class → Case → Prop} {sig : Cell → Class}
    (hS : E.Soundness Mode.mergedDust) (hL : Labelled E on sig)
    {e : Feed Cell} (he : E.feeds e) (hopen : ¬ E.isOpen e) (_hsink : e.sink = .dust)
    (hweak : e.source ≠ .solid) :
    ∀ q, on (sig e.src) q → on (sig e.dst) q := by
  intro q hq
  have h := (hS e q he hopen).1 rfl
  have hw : ¬ (e.source = .solid ∧ e.sink = .dust) := fun h => hweak h.1
  rw [← hL q e.dst]
  apply h
  simp only [Electrical.delivered, hw, ite_false]
  rw [hL q e.src]
  exact hq

/-- A duplicate-free list inside another is no longer. -/
theorem length_le_of_nodup_subset {α : Type} [DecidableEq α] :
    ∀ (xs ys : List α), xs.Nodup → xs ⊆ ys → xs.length ≤ ys.length
  | [], _, _, _ => Nat.zero_le _
  | x :: xs, ys, hn, hs => by
    rw [List.nodup_cons] at hn
    have hx : x ∈ ys := hs (List.mem_cons_self ..)
    have hsub : xs ⊆ ys.erase x := by
      intro y hy
      have hne : y ≠ x := fun h => hn.1 (h ▸ hy)
      exact (List.mem_erase_of_ne hne).2 (hs (List.mem_cons_of_mem _ hy))
    have ih := length_le_of_nodup_subset xs (ys.erase x) hn.2 hsub
    rw [List.length_erase_of_mem hx] at ih
    have hpos : 0 < ys.length := List.length_pos_of_mem hx
    simp only [List.length_cons]
    omega

/-- Pigeonhole: distinct nodes, each realized by one of the cells, need at
least as many cells. -/
theorem nodes_le_cells {Node : Type} [DecidableEq Node] (cells : List Cell) (node : Cell → Node)
    (ns : List Node) (hn : ns.Nodup) (hr : ∀ x ∈ ns, ∃ c ∈ cells, node c = x) :
    ns.length ≤ cells.length := by
  have hsub : ns ⊆ cells.map node := by
    intro x hx
    obtain ⟨c, hc, rfl⟩ := hr x hx
    exact List.mem_map_of_mem hc
  have := length_le_of_nodup_subset ns (cells.map node) hn hsub
  simpa using this

end ClassNetwork
end RedstoneFormal
