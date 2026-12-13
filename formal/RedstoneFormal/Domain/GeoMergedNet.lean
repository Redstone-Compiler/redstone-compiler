import RedstoneFormal.Domain.GeoPhiBridge
import RedstoneFormal.Domain.GeoInterfere

/-!
# The merged-mode class network without `WireRanked` (track D10b, `docs/class_network_projection.md` 9절)

`phys_projects_to_network` (`GeoProjection.lean`) needs `WireRanked`, and in merged-dust
mode some Φ solutions have no such order (`PhiNet.cx_not_wireRanked`): a block `B` drives a
dust wire `W` in one case and is weakly powered by `W` in another, so the dust clause
wants `ρ B < ρ W` and the weak clause wants `ρ W < ρ B`.

**The fix (network side).** A block that drives dust in case `k` is strongly powered in
case `k` by a lit torch, repeater or lever. Use that gate as the dust's source instead of
the block. In merged mode every source only has to be a subset of the dust's class, and
the gate's class is (the gate lights the block strongly, the block drives the wire, the
wire is uniform). The network needs one new source option, `RepSrcM`: a repeater node
`R x` with `x ⊆ d`, ranked before `D d`, **without** an adjacency edge (the repeater faces
the block, not the dust; the edge costs nothing). Torches (`T x`) and levers (inputs)
already need no adjacency in `DustSrc`. `ClassNetM` is `ClassNet` with `DustSrcM = DustSrc ∨
RepSrcM` as the dust clause. It is a relaxation (`classNetM_of_classNet`) and equal to
`ClassNet` in default mode (`classNet_of_classNetM_default`).

With block drivers gone, the rank no longer has to put a driving block before its dust.
`ρ = mρ` (dust `0`, blocks `1`, `K = 2`) puts every dust before every block of the same
stage, which is what the weak clause needs.

**Results.**

* `dust_reaches_driver` (physics, any mode): a lit dust cell of a settled finite world
  reaches, along its wire, a cell driven by a non-dust source (levels rise by one per
  step and are bounded).
* `phys_projects_to_merged_network`: for every finite, supported, `GateAcyclic` S0 layout
  with `DustUniform`, the projection with rank key `key w stage mρ 2` is a `ClassNetM` of the
  merged instance and `levers + cost ≤ blocks`. No `WireRanked`.
* `phys_projects_merged_interference`: the same with `ContribStrong`, a support plan and a
  torch plan (`levers + cost + overload + clash ≤ blocks`).
* `merged_class_network_bound_sound`, `merged_support_bound_sound`,
  `merged_interference_bound_sound`: lower bounds over `ClassNetM` (ranks in `1..cost`) are
  block lower bounds.
* `phi_projects_to_merged_network`, `phi_class_network_bound_merged`,
  `phi_interference_bound_merged`: the same for every merged Φ solution (`DustUniform` from
  `dustUniform_of_phi`). No hypothesis beyond those of G1 and the instance shape remains.
-/

namespace RedstoneFormal.Domain.MergedNet

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Supp RedstoneFormal.Domain.Interf Classical

/-! ## The relaxed network -/

section NetDefs

variable (P : Problem) (net : Net)

/-- Merged mode: a repeater node of a class inside the dust, ranked before it (no edge). -/
def RepSrcM (d k : Nat) : Prop :=
  P.merged = true ∧ ∃ x, x.testBit k = true ∧ Sub P.N x d ∧ Node.R x ∈ net.nodes ∧
    net.rank (.R x) < net.rank (.D d)

/-- The dust sources of `ClassNetM`. -/
def DustSrcM (d k : Nat) : Prop := DustSrc P net d k ∨ RepSrcM P net d k

/-- `ClassNet` with `DustSrcM` as the dust clause (every other field unchanged). -/
structure ClassNetM : Prop where
  nodup : net.nodes.Nodup
  vocab : ∀ x ∈ net.nodes, P.vocab x.cls
  torch_ne : ∀ t, .T t ∈ net.nodes → t ≠ 0
  dust_ne : ∀ d, .D d ∈ net.nodes → d ≠ 0
  rep_ne : ∀ r, .R r ∈ net.nodes → r ≠ 0
  strong_sub : ∀ s h, .S s h ∈ net.nodes → Sub P.N h s
  torch : ∀ t, .T t ∈ net.nodes →
    ∃ c h, Compl P.N t c ∧ .S c h ∈ net.nodes ∧ net.rank (.S c h) < net.rank (.T t)
  below_wf : ∀ x y, net.below x y →
    .T x ∈ net.nodes ∧ y ∈ net.nodes ∧ ∃ s h, y = .S s h ∧ Sub P.N x h
  attach_wf : ∀ x y, net.attach x y →
    x ∈ P.inputs ∧ y ∈ net.nodes ∧ ∃ s h, y = .S s h ∧ Sub P.N x h
  repIn_wf : ∀ x y, net.repIn x y →
    .R x ∈ net.nodes ∧ y ∈ net.nodes ∧ ∃ s h, y = .S s h ∧ Sub P.N x h
  attach_one : ∀ i ∈ P.inputs, (∃ y, net.attach i y) ∧
    ∀ y y', net.attach i y → net.attach i y' → y = y'
  under_wf : ∀ y x, y ∈ net.nodes → net.under y = some x →
    net.below x y ∧ net.rank (.T x) < net.rank y
  strong : ∀ s h, .S s h ∈ net.nodes → ∀ k, k < P.N → h.testBit k = true →
    StrongSrc net (.S s h) k
  contrib : ∀ s h, .S s h ∈ net.nodes → ∀ k, k < P.N → s.testBit k = true →
    StrongSrc net (.S s h) k ∨
      ∃ x, x.testBit k = true ∧ .D x ∈ net.nodes ∧ Sub P.N x s ∧
        net.rank (.D x) < net.rank (.S s h)
  dust_support : ∀ d, .D d ∈ net.nodes → ∃ s h, .S s h ∈ net.nodes ∧ Sub P.N d s
  repDust_wf : ∀ r d, net.repDust r d →
    .R r ∈ net.nodes ∧ .D d ∈ net.nodes ∧ (if P.merged then Sub P.N r d else r = d) ∧
      net.rank (.R r) < net.rank (.D d)
  dust : ∀ d, .D d ∈ net.nodes → ∀ k, k < P.N → d.testBit k = true →
    (P.merged = false → ∀ j, j < k → d.testBit j = false) → DustSrcM P net d k
  rep : ∀ r, .R r ∈ net.nodes →
    (r ∈ P.inputs ∧ 0 < net.rank (.R r)) ∨
    (∃ h, .S r h ∈ net.nodes ∧ net.rank (.S r h) < net.rank (.R r)) ∨
    (.D r ∈ net.nodes ∧ net.rank (.D r) < net.rank (.R r)) ∨
    (.T r ∈ net.nodes ∧ net.rank (.T r) < net.rank (.R r))
  rep_support : ∀ r, .R r ∈ net.nodes → ∃ s h, .S s h ∈ net.nodes
  outputs : ∀ o ∈ P.outputs, .T o ∈ net.nodes ∨ .D o ∈ net.nodes ∨ .R o ∈ net.nodes

end NetDefs

section NetFacts

variable {P : Problem} {net : Net}

/-- **`ClassNetM` relaxes `ClassNet`**: its least cost is at most the `ClassNet` one. -/
theorem classNetM_of_classNet (h : ClassNet P net) : ClassNetM P net :=
  { h with dust := fun d hd k hk hb hdef => Or.inl (h.dust d hd k hk hb hdef) }

/-- In default mode the new option is off and `ClassNetM` is `ClassNet`. -/
theorem classNet_of_classNetM_default (hm : P.merged = false) (h : ClassNetM P net) :
    ClassNet P net :=
  { h with
    dust := fun d hd k hk hb hdef => by
      rcases h.dust d hd k hk hb hdef with h' | ⟨hm', -⟩
      · exact h'
      · rw [hm] at hm'; cases hm' }

/-- **Rank compression** for `ClassNetM` (the Rust order-encoding range `1..cost`). -/
theorem compress_classNetM (h : ClassNetM P net) :
    ClassNetM P (compress net) ∧ cost (compress net) = cost net ∧
      ∀ x ∈ (compress net).nodes, 1 ≤ (compress net).rank x ∧ (compress net).rank x ≤ cost net := by
  have mono : ∀ a b, a ∈ net.nodes → net.rank a < net.rank b →
      (compress net).rank a < (compress net).rank b := fun a b ha hab => crank_lt net ha hab
  have pos : ∀ b, 0 < (compress net).rank b := fun b => by
    show 0 < crank net b; unfold crank; omega
  have hstrong : ∀ y k, StrongSrc net y k → StrongSrc (compress net) y k := by
    rintro y k ⟨x, hx, hu | ha | ⟨hr, hlt⟩⟩
    · exact ⟨x, hx, Or.inl hu⟩
    · exact ⟨x, hx, Or.inr (Or.inl ha)⟩
    · exact ⟨x, hx, Or.inr (Or.inr ⟨hr, mono _ _ (h.repIn_wf _ _ hr).1 hlt⟩)⟩
  refine ⟨{
    nodup := h.nodup
    vocab := h.vocab
    torch_ne := h.torch_ne
    dust_ne := h.dust_ne
    rep_ne := h.rep_ne
    strong_sub := h.strong_sub
    torch := fun t ht => by
      obtain ⟨c, hh, hc, hs, hlt⟩ := h.torch t ht
      exact ⟨c, hh, hc, hs, mono _ _ hs hlt⟩
    below_wf := h.below_wf
    attach_wf := h.attach_wf
    repIn_wf := h.repIn_wf
    attach_one := h.attach_one
    under_wf := fun y x hy hu => by
      obtain ⟨hb, hlt⟩ := h.under_wf y x hy hu
      exact ⟨hb, mono _ _ (h.below_wf _ _ hb).1 hlt⟩
    strong := fun s hh hy k hk hb => hstrong _ _ (h.strong s hh hy k hk hb)
    contrib := fun s hh hy k hk hb => by
      rcases h.contrib s hh hy k hk hb with hs | ⟨x, hx, hd, hsub, hlt⟩
      · exact Or.inl (hstrong _ _ hs)
      · exact Or.inr ⟨x, hx, hd, hsub, mono _ _ hd hlt⟩
    dust_support := h.dust_support
    repDust_wf := fun r d hr => by
      obtain ⟨h1, h2, h3, hlt⟩ := h.repDust_wf r d hr
      exact ⟨h1, h2, h3, mono _ _ h1 hlt⟩
    dust := fun d hd k hk hb hdef => by
      rcases h.dust d hd k hk hb hdef with ⟨x, hx, hm, hsrc⟩ | ⟨hm, x, hx, hsub, hr, hlt⟩
      · refine Or.inl ⟨x, hx, hm, ?_⟩
        rcases hsrc with ⟨hi, -⟩ | ⟨ht, hlt⟩ | hr | ⟨hm', hne, hdx, hlt⟩ | ⟨hne, s, hs, hlt⟩
        · exact Or.inl ⟨hi, pos _⟩
        · exact Or.inr (Or.inl ⟨ht, mono _ _ ht hlt⟩)
        · exact Or.inr (Or.inr (Or.inl hr))
        · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨hm', hne, hdx, mono _ _ hdx hlt⟩)))
        · exact Or.inr (Or.inr (Or.inr (Or.inr ⟨hne, s, hs, mono _ _ hs hlt⟩)))
      · exact Or.inr ⟨hm, x, hx, hsub, hr, mono _ _ hr hlt⟩
    rep := fun r hr => by
      rcases h.rep r hr with ⟨hi, -⟩ | ⟨hh, hs, hlt⟩ | ⟨hd, hlt⟩ | ⟨ht, hlt⟩
      · exact Or.inl ⟨hi, pos _⟩
      · exact Or.inr (Or.inl ⟨hh, hs, mono _ _ hs hlt⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hd, mono _ _ hd hlt⟩))
      · exact Or.inr (Or.inr (Or.inr ⟨ht, mono _ _ ht hlt⟩))
    rep_support := h.rep_support
    outputs := h.outputs }, rfl, ?_⟩
  intro x hx
  exact ⟨pos x, Nat.le_trans (crank_le net hx) (nodes_le_cost net)⟩

/-- Rank compression keeps `ContribStrong` of a `ClassNetM`. -/
theorem contribStrong_compressM (h : ClassNetM P net) (hc : ContribStrong P net) :
    ContribStrong P (compress net) := by
  have hstrong : ∀ y k, StrongSrc net y k → StrongSrc (compress net) y k := by
    rintro y k ⟨x, hx, hu | ha | ⟨hr, hlt⟩⟩
    · exact ⟨x, hx, Or.inl hu⟩
    · exact ⟨x, hx, Or.inr (Or.inl ha)⟩
    · exact ⟨x, hx, Or.inr (Or.inr ⟨hr, crank_lt net (h.repIn_wf _ _ hr).1 hlt⟩)⟩
  intro s hh hy k hk hs
  rcases hc s hh hy k hk hs with hs' | ⟨x, hx, hd, hsub, hsub', hlt⟩
  · exact Or.inl (hstrong _ _ hs')
  · exact Or.inr ⟨x, hx, hd, hsub, hsub', crank_lt net hd hlt⟩

end NetFacts

/-! ## Physics: lit dust reaches a driver of its wire -/

section Physics

variable {w : World}

/--
**A lit dust cell reaches a driven cell of its wire.** In a settled state of a finite
world, a dust cell with a positive level is joined by dust-to-dust relations to a cell
that a non-dust source drives (and delivers to). Undriven dust takes its level from a
neighbour one level higher; levels are bounded on the finite world.
-/
theorem dust_reaches_driver {cells : List Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    {st : State} {i : Pos → Bool} (hs : Settled w st i) :
    ∀ c, w c = .dust → 0 < st.level c →
      ∃ σ c' f, DustConn w c c' ∧ f ≠ .dust ∧ feeds w σ c' f .dust = true ∧
        physDelivers w st σ f .dust = true := by
  obtain ⟨B, hB⟩ := list_bound (fun p => st.level p) cells
  suffices H : ∀ n c, w c = .dust → 0 < st.level c → B < st.level c + n →
      ∃ σ c' f, DustConn w c c' ∧ f ≠ .dust ∧ feeds w σ c' f .dust = true ∧
        physDelivers w st σ f .dust = true from
    fun c hc hl => H (B + 1) c hc hl (by omega)
  intro n
  induction n with
  | zero =>
    intro c hc _ hlt
    have hcell : c ∈ cells := Classical.byContradiction fun h => by
      rw [hfin c h] at hc; cases hc
    have := hB c hcell
    omega
  | succ n ih =>
    intro c hc hpos hlt
    have h := hs c
    simp only [cellSettled, hc, beq_iff_eq] at h
    by_cases hd : Dir6.all.any (drivesDust w st c) = true
    · obtain ⟨e, -, he⟩ := List.any_eq_true.1 hd
      obtain ⟨f, hf, hfeed, hdel⟩ := (drivesDust_iff hS hc e).1 he
      exact ⟨_, c, f, DustConn.refl c, hf, hfeed, hdel⟩
    · have ht : dustTarget w st c =
          (dustNeighbors w c).foldl (fun m n => max m (st.level n - 1)) 0 := by
        unfold dustTarget
        simp only [hd, Bool.false_eq_true, ↓reduceIte]
      rw [ht] at h
      rcases foldl_max_witness (fun n => st.level n - 1) (dustNeighbors w c) 0 with h0 | ⟨m, hm, hfm⟩
      · omega
      · have hmd := isDust_iff.1 (mem_dustNeighbors_isDust hm)
        have hfeed := (dustNeighbors_iff hS hc m).1 hm
        have hlm : st.level m = st.level c + 1 := by omega
        obtain ⟨σ, c', f, hconn, hf, hfeed', hdel⟩ := ih m hmd (by omega) (by omega)
        exact ⟨σ, c', f, DustConn.step (feeds_dust_symm hfeed) hconn, hf, hfeed', hdel⟩

/-- A block powered but not strongly has a lit dust feeding it. -/
theorem weak_dust {st : State} {b : Pos} (hb : w b = .solid) (hbp : blockPowered w st b = true)
    (hst : strongPowered w st b = false) :
    ∃ e, feeds w e b .dust .solid = true ∧ 0 < st.level e := by
  obtain ⟨s, f, hfeed, hdel⟩ := (blockPowered_iff hb).1 hbp
  cases f with
  | dust => exact ⟨s, hfeed, by simpa [physDelivers] using hdel⟩
  | solid => simp [feeds] at hfeed
  | torch =>
    have := (strongPowered_iff hb).2 ⟨s, .torch, Or.inl rfl, hfeed, by simpa [physDelivers] using hdel⟩
    rw [hst] at this; cases this
  | repeater =>
    have := (strongPowered_iff hb).2
      ⟨s, .repeater, Or.inr (Or.inl rfl), hfeed, by simpa [physDelivers] using hdel⟩
    rw [hst] at this; cases this
  | switch =>
    have := (strongPowered_iff hb).2
      ⟨s, .switch, Or.inr (Or.inr rfl), hfeed, by simpa [physDelivers] using hdel⟩
    rw [hst] at this; cases this

/-- The gate kinds. -/
def IsGateCell (w : World) (g : Pos) : Prop :=
  (∃ a, w g = .torch a) ∨ (∃ d, w g = .repeater d) ∨ (∃ a, w g = .switch a)

theorem onSt_gate {st : State} {g : Pos} (hg : IsGateCell w g) : onSt w st g = st.lit g := by
  rcases hg with ⟨a, h⟩ | ⟨d, h⟩ | ⟨a, h⟩
  · exact onSt_torch h
  · exact onSt_repeater h
  · exact onSt_switch h

theorem isWire_gate {g : Pos} (hg : IsGateCell w g) : isWire (w g) = false := by
  rcases hg with ⟨a, h⟩ | ⟨d, h⟩ | ⟨a, h⟩ <;> simp [h, isWire]

/--
**A dust driver can be replaced by a gate.** If a non-dust source `σ` feeds dust `c'` and
delivers in case `k`, some gate `g` (torch, repeater or lever) is lit in case `k`, is not
after `c'` in stage, and lights `c'` in every settled state where it is lit: `σ` itself, or,
for a block `σ`, the gate that powers it strongly in case `k`.
-/
theorem gate_driver (hS : Support w) {stage : Pos → Nat} (hga : GateAcyclic w stage)
    {sel : Nat → State} {N : Nat} {enc : Nat → Pos → Bool}
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) {σ c' : Pos} {f : Source}
    (hc' : w c' = .dust) (hf : f ≠ .dust) (hfeed : feeds w σ c' f .dust = true) {k : Nat}
    (hdel : physDelivers w (sel k) σ f .dust = true) :
    ∃ g, IsGateCell w g ∧ (sel k).lit g = true ∧ stage g ≤ stage c' ∧
      ∀ j, j < N → (sel j).lit g = true → onSt w (sel j) c' = true := by
  have hσc := (hga.1 _ _ _ _ hfeed).1
  have direct : IsGateCell w σ → (∀ st : State, physDelivers w st σ f .dust = st.lit σ) →
      ∃ g, IsGateCell w g ∧ (sel k).lit g = true ∧ stage g ≤ stage c' ∧
        ∀ j, j < N → (sel j).lit g = true → onSt w (sel j) c' = true := by
    intro hg hpd
    refine ⟨σ, hg, by rw [← hpd]; exact hdel, hσc, fun j hj hl => ?_⟩
    exact dust_driven hS (hsel j hj) hc' hf hfeed (by rw [hpd]; exact hl)
  cases f with
  | dust => exact absurd rfl hf
  | torch =>
    obtain ⟨a, ha⟩ := feeds_torch_dust_inv hfeed
    exact direct (Or.inl ⟨a, ha⟩) (fun _ => rfl)
  | repeater =>
    obtain ⟨d, hd, -⟩ := feeds_rep_dust_inv hfeed
    exact direct (Or.inr (Or.inl ⟨d, hd⟩)) (fun _ => rfl)
  | switch =>
    obtain ⟨a, ha⟩ := feeds_switch_dust_inv hfeed
    exact direct (Or.inr (Or.inr ⟨a, ha⟩)) (fun _ => rfl)
  | solid =>
    have hσ := feeds_solid_dust_inv hfeed
    have hstr : strongPowered w (sel k) σ = true := by simpa [physDelivers] using hdel
    obtain ⟨g, f', hf', hfeed', hlit⟩ := (strongPowered_iff hσ).1 hstr
    have hgσ := (hga.1 _ _ _ _ hfeed').1
    have hg : IsGateCell w g := by
      rcases hf' with rfl | rfl | rfl
      · obtain ⟨ht, -⟩ := feeds_torch_solid_inv hfeed'
        exact Or.inl (isTorch_iff.1 ht)
      · obtain ⟨d, hd, -⟩ := feeds_rep_solid_inv hfeed'
        exact Or.inr (Or.inl ⟨d, hd⟩)
      · obtain ⟨a, ha, -⟩ := feeds_switch_solid_inv hfeed'
        exact Or.inr (Or.inr ⟨a, ha⟩)
    refine ⟨g, hg, hlit, Nat.le_trans hgσ hσc, fun j hj hl => ?_⟩
    have hs' : strongPowered w (sel j) σ = true := strong_of_gate hσ hf' hfeed' hl
    exact dust_driven hS (hsel j hj) hc' hf hfeed (by simpa [physDelivers] using hs')

end Physics

/-! ## The projection in merged mode -/

/-- The merged-mode wire order: dust before blocks (`K = 2`). -/
def mρ (w : World) (c : Pos) : Nat := if w c = .solid then 1 else 0

theorem mρ_lt (w : World) (c : Pos) : mρ w c < 2 := by
  unfold mρ; split <;> omega

section Main

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {stage : Pos → Nat}
  {enc : Nat → Pos → Bool} {ls : List Pos} {merged : Bool}

/-- The contributor clause with `ρ = mρ`, from physics alone (any mode). -/
theorem proj_contrib_m (hfin : FiniteWorld w cells) (hga : GateAcyclic w stage)
    (hll : LeverList w ls) {s h : Nat}
    (hy : Node.S s h ∈ nodesOf w sel N cells) {k : Nat} (hk : k < N) (hs : s.testBit k = true) :
    (∃ x, x.testBit k = true ∧
      (underOf w sel N cells (key w stage (mρ w) 2) (.S s h) = some x ∨
        (∃ l ∈ ls, cls w sel N l = x ∧ nodeOf w sel N (hangOn w l) = some (.S s h)) ∨
        ((Node.R x ∈ nodesOf w sel N cells ∧ Node.S s h ∈ nodesOf w sel N cells ∧
          (∃ s' h', Node.S s h = .S s' h' ∧ Sub N x h') ∧ Fronted w sel N x (.S s h)) ∧
          key w stage (mρ w) 2 (repOf w sel N cells (key w stage (mρ w) 2) (.R x)) <
            key w stage (mρ w) 2 (repOf w sel N cells (key w stage (mρ w) 2) (.S s h))))) ∨
      ∃ x, x.testBit k = true ∧ Node.D x ∈ nodesOf w sel N cells ∧ Sub N x s ∧
        key w stage (mρ w) 2 (repOf w sel N cells (key w stage (mρ w) 2) (.D x)) <
          key w stage (mρ w) 2 (repOf w sel N cells (key w stage (mρ w) 2) (.S s h)) := by
  obtain ⟨hbn, -⟩ := rep_spec (kf := key w stage (mρ w) 2) hfin hy
  obtain ⟨hb, hsb, hhb⟩ := nodeOf_eq_S hbn
  by_cases hst : strongPowered w (sel k) (repOf w sel N cells (key w stage (mρ w) 2) (.S s h)) = true
  · left
    apply proj_strong hfin hga hll hy hk
    rw [hhb, smask_testBit hk]; exact hst
  · right
    have hbp : blockPowered w (sel k) (repOf w sel N cells (key w stage (mρ w) 2) (.S s h)) = true := by
      rw [hsb, cls_testBit hk, onSt_solid hb] at hs; exact hs
    obtain ⟨e, hfeed, hlev⟩ := weak_dust hb hbp (Bool.eq_false_iff.2 hst)
    have he := feeds_dust_solid_src hfeed
    have hbit : (cls w sel N e).testBit k = true := by
      rw [cls_testBit hk, onSt_dust he]; simpa using hlev
    have hne : cls w sel N e ≠ 0 := fun h0 => by rw [h0] at hbit; simp at hbit
    have hen := nodeOf_dust (sel := sel) (N := N) he hne
    refine ⟨_, hbit, node_mem hfin hen, ?_, ?_⟩
    · intro j hj hx
      rw [cls_testBit hj, onSt_dust he] at hx
      rw [hsb, cls_testBit hj, onSt_solid hb]
      exact block_of_dust hb hfeed (by simpa using hx)
    · refine Nat.lt_of_le_of_lt (rank_le hfin hen) ?_
      exact key_lt_wire (mρ_lt w) (hga.1 _ _ _ _ hfeed).1 (by simp [he, isWire])
        (by simp [hb, isWire]) (by simp [mρ, he, hb])

/--
**The dust clause in merged mode, without `WireRanked`.** Every on-case of a dust node has
a `DustSrcM` source: the gate behind the wire's driver (`gate_driver`).
-/
theorem proj_dust_m (hfin : FiniteWorld w cells) (hS : Support w) (hga : GateAcyclic w stage)
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (hll : LeverList w ls)
    (hU : DustUniform w sel N) {outs : List Nat} {vocab : Nat → Prop} {d : Nat}
    (hd : Node.D d ∈ nodesOf w sel N cells) {k : Nat} (hk : k < N) (hbk : d.testBit k = true) :
    DustSrcM (probOf w sel N ls outs true vocab)
      (proj w sel N cells (key w stage (mρ w) 2) ls true) d k := by
  unfold DustSrcM DustSrc RepSrcM
  simp only [proj, probOf, ite_true]
  obtain ⟨hcn, -⟩ := rep_spec (kf := key w stage (mρ w) 2) hfin hd
  generalize repOf w sel N cells (key w stage (mρ w) 2) (.D d) = c at *
  obtain ⟨hcw, hdc, hd0⟩ := nodeOf_eq_D hcn
  have hlev : 0 < (sel k).level c := by
    rw [hdc, cls_testBit hk, onSt_dust hcw] at hbk; simpa using hbk
  obtain ⟨σ, c', f, hconn, hfd, hfeed, hdel⟩ := dust_reaches_driver hfin hS (hsel k hk) c hcw hlev
  have hc'w := dustConn_isDust hcw hconn
  have hstage := dustConn_stage hga.1 hconn
  have hon := dustConn_on hU hconn
  have hcwire : isWire (w c) = true := by simp [hcw, isWire]
  obtain ⟨g, hg, hlit, hgst, himp⟩ := gate_driver hS hga hsel hc'w hfd hfeed hdel
  have hbit : (cls w sel N g).testBit k = true := by
    rw [cls_testBit hk, onSt_gate hg]; exact hlit
  have hne : cls w sel N g ≠ 0 := fun h0 => by rw [h0] at hbit; simp at hbit
  have hsub : Sub N (cls w sel N g) d := by
    intro j hj hxj
    rw [cls_testBit hj, onSt_gate hg] at hxj
    rw [hdc, cls_testBit hj, hon j hj]
    exact himp j hj hxj
  have hlt : key w stage (mρ w) 2 g < key w stage (mρ w) 2 c :=
    key_lt_gate_wire (hstage ▸ hgst) (isWire_gate hg) hcwire
  rcases hg with ⟨a, ha⟩ | ⟨d', hd'⟩ | ⟨a, ha⟩
  · have hgn := nodeOf_torch (sel := sel) (N := N) ha hne
    exact Or.inl ⟨_, hbit, hsub, Or.inr (Or.inl ⟨node_mem hfin hgn,
      Nat.lt_of_le_of_lt (rank_le hfin hgn) hlt⟩)⟩
  · have hgn := nodeOf_repeater (sel := sel) (N := N) hd' hne
    exact Or.inr ⟨trivial, _, hbit, hsub, node_mem hfin hgn,
      Nat.lt_of_le_of_lt (rank_le hfin hgn) hlt⟩
  · exact Or.inl ⟨_, hbit, hsub, Or.inl ⟨List.mem_map.2 ⟨g, hll.all g a ha, rfl⟩,
      key_pos_wire hcwire⟩⟩

/-- `ContribStrong` of the merged projection, from physics alone. -/
theorem proj_contribStrong_m (hfin : FiniteWorld w cells) (hga : GateAcyclic w stage)
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (hll : LeverList w ls)
    {outs : List Nat} {vocab : Nat → Prop} :
    ContribStrong (probOf w sel N ls outs merged vocab)
      (proj w sel N cells (key w stage (mρ w) 2) ls merged) := by
  intro s h hy k hk hs
  change k < N at hk
  have hy' : Node.S s h ∈ nodesOf w sel N cells := hy
  obtain ⟨hbn, -⟩ := rep_spec (kf := key w stage (mρ w) 2) hfin hy'
  obtain ⟨hb, hsb, hhb⟩ := nodeOf_eq_S hbn
  by_cases hst : strongPowered w (sel k) (repOf w sel N cells (key w stage (mρ w) 2) (.S s h)) = true
  · left
    exact proj_strong hfin hga hll hy' hk (by rw [hhb, smask_testBit hk]; exact hst)
  · right
    have hbp : blockPowered w (sel k) (repOf w sel N cells (key w stage (mρ w) 2) (.S s h)) = true := by
      rw [hsb, cls_testBit hk, onSt_solid hb] at hs; exact hs
    obtain ⟨e, hfeed, hlev⟩ := weak_dust hb hbp (Bool.eq_false_iff.2 hst)
    have he := feeds_dust_solid_src hfeed
    have hbit : (cls w sel N e).testBit k = true := by
      rw [cls_testBit hk, onSt_dust he]; simpa using hlev
    have hne : cls w sel N e ≠ 0 := fun h0 => by rw [h0] at hbit; simp at hbit
    have hen := nodeOf_dust (sel := sel) (N := N) he hne
    refine ⟨_, hbit, node_mem hfin hen, ?_, ?_, ?_⟩
    · intro j hj hx
      change j < N at hj
      rw [cls_testBit hj, onSt_dust he] at hx
      rw [hsb, cls_testBit hj, onSt_solid hb]
      exact block_of_dust hb hfeed (by simpa using hx)
    · rw [hhb]
      exact smask_sub_cls_of_feeds hsel he hb hfeed
    · show key w stage (mρ w) 2 (repOf w sel N cells (key w stage (mρ w) 2) (.D (cls w sel N e))) <
        key w stage (mρ w) 2 (repOf w sel N cells (key w stage (mρ w) 2) (.S s h))
      refine Nat.lt_of_le_of_lt (rank_le hfin hen) ?_
      exact key_lt_wire (mρ_lt w) (hga.1 _ _ _ _ hfeed).1 (by simp [he, isWire])
        (by simp [hb, isWire]) (by simp [mρ, he, hb])

end Main

/-! ## The theorems -/

section Theorem

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {stage : Pos → Nat}
  {enc : Nat → Pos → Bool} {ls : List Pos}

/--
**Every merged-mode layout projects to a relaxed class network.** For a finite,
supported, `GateAcyclic` S0 layout with settled states `sel` and `DustUniform`, the
projection with rank key `key w stage mρ 2` is a `ClassNetM` of the merged instance and the
levers plus the network cost are at most the non-air blocks. No `WireRanked`.
-/
theorem phys_projects_to_merged_network (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) :
    ClassNetM (probOf w sel N ls (outs.map (·.2)) true vocab)
        (proj w sel N cells (key w stage (mρ w) 2) ls true) ∧
      ls.length + cost (proj w sel N cells (key w stage (mρ w) 2) ls true) ≤ blocks w cells := by
  refine ⟨{
    nodup := nodup_dedupL _
    vocab := proj_vocab hfin hvoc
    torch_ne := fun t ht => by
      obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 ht
      exact (nodeOf_eq_T hc).2.2
    dust_ne := fun d hd => by
      obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hd
      exact (nodeOf_eq_D hc).2.2
    rep_ne := fun r hr => by
      obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hr
      exact (nodeOf_eq_R hc).2.2
    strong_sub := fun s h hx => proj_strong_sub hfin hx
    torch := fun t ht => proj_torch hfin hS hga hsel (mρ_lt w) ht
    below_wf := fun x y h => ⟨h.1, h.2.1, h.2.2.1⟩
    attach_wf := fun x y h => proj_attach_wf hfin hS hsel hll h
    repIn_wf := fun x y h => ⟨h.1, h.2.1, h.2.2.1⟩
    attach_one := proj_attach_one hfin hS hsel hll hlin
    under_wf := fun y x hy hu => proj_under_wf hfin hga hy hu
    strong := fun s h hy k hk hh => proj_strong hfin hga hll hy hk hh
    contrib := fun s h hy k hk hs => proj_contrib_m hfin hga hll hy hk hs
    dust_support := fun d hd => proj_dust_support hfin hS hd
    repDust_wf := fun r d h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1⟩
    dust := fun d hd k hk hb _ => proj_dust_m hfin hS hga hsel hll hU hd hk hb
    rep := fun r hr => proj_rep hfin hS hga hsel hll (mρ_lt w) hr
    rep_support := fun r hr => proj_rep_support hfin hS hr
    outputs := proj_outputs hfin hout }, proj_count hfin hll hln _⟩

/--
**With the interference terms.** The merged projection is a `ClassNetM` with `ContribStrong`,
and it has a support plan and a torch plan with `levers + cost + overload + clash ≤ blocks`.
-/
theorem phys_projects_merged_interference (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) :
    ClassNetM (probOf w sel N ls (outs.map (·.2)) true vocab)
        (proj w sel N cells (key w stage (mρ w) 2) ls true) ∧
      ContribStrong (probOf w sel N ls (outs.map (·.2)) true vocab)
        (proj w sel N cells (key w stage (mρ w) 2) ls true) ∧
      ∃ sup ts, SupportPlan N (proj w sel N cells (key w stage (mρ w) 2) ls true) sup ∧
        TorchPlan N (proj w sel N cells (key w stage (mρ w) 2) ls true) ts ∧
        ls.length + cost (proj w sel N cells (key w stage (mρ w) 2) ls true) + overload sup +
          clash (proj w sel N cells (key w stage (mρ w) 2) ls true) sup ts ≤ blocks w cells :=
  ⟨(phys_projects_to_merged_network hfin hS hga hsel hll hln hlin hout hvoc hU).1,
    proj_contribStrong_m hfin hga hsel hll, proj_interference_count hfin hS hsel hll hln _⟩

/--
**The merged interference bound is a block lower bound.** If every `ClassNetM` of the
projected merged instance with `ContribStrong`, ranks in `1..cost`, a support plan and a
torch plan gives `levers + cost + overload + clash ≥ L`, the layout has at least `L` blocks.
This is what `spec_search/geo_bound.rs` checks with `merged_rep_src` and every term on.
-/
theorem merged_interference_bound_sound (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) {L : Nat}
    (hL : ∀ net sup ts, ClassNetM (probOf w sel N ls (outs.map (·.2)) true vocab) net →
      ContribStrong (probOf w sel N ls (outs.map (·.2)) true vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → SupportPlan N net sup →
      TorchPlan N net ts → L ≤ ls.length + cost net + overload sup + clash net sup ts) :
    L ≤ blocks w cells := by
  obtain ⟨hnet, hcs, sup, ts, hplan, htp, hcount⟩ :=
    phys_projects_merged_interference hfin hS hga hsel hll hln hlin hout hvoc hU
  obtain ⟨hc, hcost, hrange⟩ := compress_classNetM hnet
  have := hL _ sup ts hc (contribStrong_compressM hnet hcs)
    (fun x hx => by rw [hcost]; exact hrange x hx) (supportPlan_compress hplan)
    (torchPlan_compress htp)
  rw [hcost, clash_compress] at this
  omega

/-- **The merged support bound** (`geo_bound` with `support` only) is a block lower bound. -/
theorem merged_support_bound_sound (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) {L : Nat}
    (hL : ∀ net sup, ClassNetM (probOf w sel N ls (outs.map (·.2)) true vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → SupportPlan N net sup →
      L ≤ ls.length + cost net + overload sup) :
    L ≤ blocks w cells :=
  merged_interference_bound_sound hfin hS hga hsel hll hln hlin hout hvoc hU
    (fun net sup _ h1 _ h3 h4 _ => Nat.le_trans (hL net sup h1 h3 h4) (Nat.le_add_right _ _))

/-- **The merged class-network bound** (no plan terms) is a block lower bound. -/
theorem merged_class_network_bound_sound (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) {L : Nat}
    (hL : ∀ net, ClassNetM (probOf w sel N ls (outs.map (·.2)) true vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → L ≤ ls.length + cost net) :
    L ≤ blocks w cells := by
  obtain ⟨hnet, hcount⟩ :=
    phys_projects_to_merged_network hfin hS hga hsel hll hln hlin hout hvoc hU
  obtain ⟨hc, hcost, hrange⟩ := compress_classNetM hnet
  have := hL _ hc (fun x hx => by rw [hcost]; exact hrange x hx)
  rw [hcost] at this
  omega

end Theorem

/-! ## Relative to merged-mode Φ -/

section Phi

open RedstoneFormal.Domain.PhiNet

variable {w : World} {pw : Nat → Pos → Bool} {cfg : OrderConfig} {J : Justification Pos}
  {cells : List Pos} {stage : Pos → Nat} {N : Nat} {ls : List Pos}

/--
**Every merged-mode Φ solution projects to a relaxed class network** with
`levers + cost ≤ blocks`. Hypotheses: those of G1 in merged mode (finite world, placement
rules, eager merged Φ without `given` cells, `Reach15`, `GateAcyclic`) and the instance
shape. Neither `DustUniform` nor `WireRanked` is assumed.
-/
theorem phi_projects_to_merged_network (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (toMask (fun k => pw k c) N)) :
    ClassNetM (probOf w (phiSel w pw) N ls (outs.map (·.2)) true vocab)
        (proj w (phiSel w pw) N cells (key w stage (mρ w) 2) ls true) ∧
      ls.length + cost (proj w (phiSel w pw) N cells (key w stage (mρ w) 2) ls true) ≤
        blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_mergedDust hSA h15 hair N
  exact phys_projects_to_merged_network hfin hS hga
    (fun k _ => phiSel_settled hS modeOK_mergedDust hSA h15 k) hll hln hlin
    (fun o ho => by
      obtain ⟨h1, h2, h3⟩ := hout o ho
      exact ⟨h1, h2, by rw [hcls]; exact h3⟩)
    (fun c hc => by rw [hcls]; exact hvoc c hc)
    (dustUniform_of_phi hS modeOK_mergedDust hSA h15 hair N)

/--
**The merged-mode class-network bound is Lean-backed relative to Φ.** If every `ClassNetM`
of the projected instance with ranks in `1..cost` has `levers + cost ≥ L`, every merged Φ
solution has at least `L` blocks.
-/
theorem phi_class_network_bound_merged (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (toMask (fun k => pw k c) N))
    {L : Nat}
    (hL : ∀ net, ClassNetM (probOf w (phiSel w pw) N ls (outs.map (·.2)) true vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → L ≤ ls.length + cost net) :
    L ≤ blocks w cells := by
  obtain ⟨hnet, hcount⟩ := phi_projects_to_merged_network hfin hS hΦ hgiven h15 hga hll
    hln hlin hout hvoc
  obtain ⟨hc, hcost, hrange⟩ := compress_classNetM hnet
  have := hL _ hc (fun x hx => by rw [hcost]; exact hrange x hx)
  rw [hcost] at this
  omega

/--
**The merged-mode interference bound relative to Φ** (`geo_bound` with `merged_rep_src` and
`support`, `interference`, `torch_support`).
-/
theorem phi_interference_bound_merged (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (toMask (fun k => pw k c) N))
    {L : Nat}
    (hL : ∀ net sup ts, ClassNetM (probOf w (phiSel w pw) N ls (outs.map (·.2)) true vocab) net →
      ContribStrong (probOf w (phiSel w pw) N ls (outs.map (·.2)) true vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → SupportPlan N net sup →
      TorchPlan N net ts → L ≤ ls.length + cost net + overload sup + clash net sup ts) :
    L ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_mergedDust hSA h15 hair N
  exact merged_interference_bound_sound (enc := pw)
    hfin hS hga (fun k _ => phiSel_settled hS modeOK_mergedDust hSA h15 k) hll hln hlin
    (fun o ho => by
      obtain ⟨h1, h2, h3⟩ := hout o ho
      exact ⟨h1, h2, by rw [hcls]; exact h3⟩)
    (fun c hc => by rw [hcls]; exact hvoc c hc)
    (dustUniform_of_phi hS modeOK_mergedDust hSA h15 hair N) hL

end Phi

/-! ## The `WireRanked` counterexample projects

`PhiNet.cx_not_wireRanked`: no order makes the six-block merged Φ solution `cxW_`
`WireRanked`. The relaxed projection needs no order, so `cxW_` (levers `A`, `C`, no
outputs) projects to a `ClassNetM` with `2 + cost ≤ 6`. -/

section Counterexample

open RedstoneFormal.Domain.PhiNet

theorem cx_leverList : LeverList cxW_ [cxA, cxC] where
  all := by
    intro p a hp
    by_cases hc : p ∈ cxCells
    · have h : ∀ p ∈ cxCells, (match cxW_ p with
          | .switch _ => decide (p ∈ [cxA, cxC])
          | _ => true) = true := by decide
      have := h p hc
      rw [hp] at this
      simpa using this
    · rw [cx_fin p hc] at hp; cases hp
  switch := by
    intro p hp
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl
    · exact ⟨.wall .east, by decide⟩
    · exact ⟨.wall .east, by decide⟩

theorem cx_dustUniform : DustUniform cxW_ cxSt 4 := by
  intro a b k hf _
  have ha := cx_dust_eq (feeds_dust_src hf)
  have hb := cx_dust_eq (feeds_dust_dst hf)
  subst ha hb
  exact absurd hf (by decide)

/-- **The counterexample to `WireRanked` projects to a `ClassNetM`** with
`2 + cost ≤ 6` blocks. -/
theorem cx_projects_merged :
    ClassNetM (probOf cxW_ cxSt 4 [cxA, cxC] [] true (fun _ => True))
        (proj cxW_ cxSt 4 cxCells (key cxW_ (fun _ => 0) (mρ cxW_) 2) [cxA, cxC] true) ∧
      [cxA, cxC].length +
          cost (proj cxW_ cxSt 4 cxCells (key cxW_ (fun _ => 0) (mρ cxW_) 2) [cxA, cxC] true) ≤
        blocks cxW_ cxCells :=
  phys_projects_to_merged_network (outs := []) cx_fin cx_support cx_gateAcyclic
    (fun k _ => cx_settled k) cx_leverList (by decide)
    (fun p hp q hq h => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp hq
      rcases hp with rfl | rfl <;> rcases hq with rfl | rfl
      · rfl
      · exact absurd (h 1 (by decide)) (by decide)
      · exact absurd (h 1 (by decide)) (by decide)
      · rfl)
    (by simp) (fun _ _ => trivial) cx_dustUniform

end Counterexample

end RedstoneFormal.Domain.MergedNet
