import RedstoneFormal.OptCertificate

/-!
# Split refutation certificates (track L0)

Recorded in `docs/xor_split_certificate.md`. The default-Φ optimum of XOR2 in a
2×6×4 box is 20 blocks; the lower bound is a refutation of budget 19 that tracks
N3 and N4 split into about 7.5k SAT calls. Each call is now an LRAT certificate
checked by Lean's verified `LRAT.check` (`lake exe lrat-check`). This file says
how the pieces combine.

* **Cover** (`cube_of_cover`): the class-network CNF `net` with one blocking
  clause `∨_{v ∈ c} ¬v` per cube `c` (`coverCnf`) has an accepted LRAT proof, so
  every model of `net` lies in some cube. This part is proved from the CNF's
  shape; that the DIMACS file the checker read is `coverCnf net cubes` (the
  Rust writer and the DIMACS parser) is trusted, as for every certificate.
* **Partition** (`yz_groups_cover`, `yz_groups_disjoint`): the 24 (y, z) groups
  of the input's switch sites cover the default candidate sites of a 2×6×4 box,
  each site in exactly one group. A finite fact, checked by `decide` on a
  transcription of `encode::default_input_sites`.
* **Leaves** (`LeavesChecked`): every cube, and every cube × group for the
  refined cubes, has a checked LRAT proof of its leaf CNF.
* **Combination** (`budget_refuted_of_split`): with the three, and the explicit
  assumptions below, no layout costs at most `b`.

Assumptions, stated as hypotheses (none is proved here):
* `ProjectionFaithful`: every layout within `b` projects onto a model of the
  network CNF (the class-network projection argument, `docs/fast_optimal_xor.md`
  4.2; the abstract layer facts are `ClassCnf.lean`).
* `LeafFaithful`: a layout within `b` whose projection lies in cube `c` and whose
  switch is in group `g` gives a model of that leaf's CNF (`BudgetFaithful` per
  leaf: rsdsl grounding, class layer, cube units, site restriction, lazy cuts).
* `SitesFaithful`: the input's switch sits at one of the default candidate sites.
* `LeaderClosed` (for `budget_refuted_of_split_mirror`): the mirror lex-leader
  rule keeps a layout of no larger cost (x mirror is proved in S0, y and xy
  mirror and Φ's closure are assumed, `docs/exact_dominance.md`).
-/

namespace RedstoneFormal.XorSplit

open Std.Sat Std.Tactic.BVDecide
open RedstoneFormal.OptCert

/-! ## Part 1: the cover -/

/-- The blocking clause of a positive cube: `∨_{v ∈ c} ¬v`. -/
def blockClause (c : List Nat) : CNF.Clause Nat :=
  CNF.Clause.ofLiterals (c.map fun v => (v, false))

/-- The network CNF with one blocking clause per cube. -/
def coverCnf (net : CNF Nat) (cubes : List (List Nat)) : CNF Nat :=
  net ++ ⟨(cubes.map blockClause).toArray⟩

/-- An assignment lies in a positive cube: every atom of the cube is true. -/
def InCube (a : Nat → Bool) (c : List Nat) : Prop := ∀ v ∈ c, a v = true

theorem blockClause_eval (a : Nat → Bool) (c : List Nat) :
    (blockClause c).eval a = true ↔ ∃ v ∈ c, a v = false := by
  simp [blockClause, CNF.Clause.eval, CNF.Clause.literals_ofLiterals, List.any_map]

theorem coverCnf_eval (a : Nat → Bool) (net : CNF Nat) (cubes : List (List Nat)) :
    (coverCnf net cubes).eval a = true ↔
      net.eval a = true ∧ ∀ c ∈ cubes, ∃ v ∈ c, a v = false := by
  simp only [coverCnf, CNF.eval_append, Bool.and_eq_true]
  refine and_congr Iff.rfl ?_
  simp only [CNF.eval, List.all_toArray, List.all_map, List.all_eq_true, Function.comp_def,
    blockClause_eval]

/-- **Cover.** A checked cover certificate: every model of the network lies in a cube. -/
theorem cube_of_cover {net : CNF Nat} {cubes : List (List Nat)} (proof : Array LRAT.IntAction)
    (h : LRAT.check proof (coverCnf net cubes) = true) (a : Nat → Bool)
    (ha : net.eval a = true) : ∃ c ∈ cubes, InCube a c := by
  refine Classical.byContradiction fun hno => ?_
  have hall : ∀ c ∈ cubes, ∃ v ∈ c, a v = false := by
    intro c hc
    refine Classical.byContradiction fun hv => hno ⟨c, hc, fun v hv' => ?_⟩
    cases hav : a v
    · exact absurd ⟨v, hv', hav⟩ hv
    · rfl
  have hsat := (coverCnf_eval a net cubes).2 ⟨ha, hall⟩
  have := cnf_unsat_of_check proof _ h a
  rw [this] at hsat
  exact Bool.false_ne_true hsat

/-! ## Part 2: combining cover, partition and leaves -/

section Split

variable {α σ : Type}

/-- The split of one refutation: network and cubes of the cover, the input's
candidate sites and their groups, which cubes are refined by site group, and the
CNF of each leaf (`none`: the whole cube). -/
structure SplitData (σ : Type) where
  net : CNF Nat
  cubes : List (List Nat)
  sites : List σ
  groups : List (List σ)
  refined : List Nat → Bool
  leaf : List Nat → Option (List σ) → CNF Nat

/-- The leaf jobs: `(c, none)` for a plain cube, `(c, some g)` for every group `g`
of a refined cube. -/
def SplitData.jobs (d : SplitData σ) : List (List Nat × Option (List σ)) :=
  d.cubes.flatMap fun c => if d.refined c then d.groups.map fun g => (c, some g) else [(c, none)]

/-- Every leaf has an accepted LRAT proof (what `fast_opt_l0_leaves` runs). -/
def LeavesChecked (d : SplitData σ) : Prop :=
  ∀ j ∈ d.jobs, ∃ proof : Array LRAT.IntAction, LRAT.check proof (d.leaf j.1 j.2) = true

/-- The groups cover the sites. -/
def Covers (sites : List σ) (groups : List (List σ)) : Prop :=
  ∀ s ∈ sites, ∃ g ∈ groups, s ∈ g

/-- **Assumed.** Every layout within `b` projects onto a model of the network CNF. -/
def ProjectionFaithful (S : α → Prop) (cost : α → Nat) (b : Nat) (net : CNF Nat)
    (proj : α → Nat → Bool) : Prop :=
  ∀ x, S x → cost x ≤ b → net.eval (proj x) = true

/-- **Assumed.** A layout within `b` in cube `c` (by its projection) with its switch
in the group (if any) gives a model of the leaf CNF. -/
def LeafFaithful (S : α → Prop) (cost : α → Nat) (b : Nat) (proj : α → Nat → Bool)
    (site : α → σ) (leaf : List Nat → Option (List σ) → CNF Nat) : Prop :=
  ∀ x, S x → cost x ≤ b → ∀ c og, InCube (proj x) c → (∀ g, og = some g → site x ∈ g) →
    ∃ a, (leaf c og).eval a = true

/-- **Assumed.** The input's switch sits at a candidate site. -/
def SitesFaithful (S : α → Prop) (site : α → σ) (sites : List σ) : Prop :=
  ∀ x, S x → site x ∈ sites

theorem mem_jobs_plain {d : SplitData σ} {c : List Nat} (hc : c ∈ d.cubes)
    (hr : d.refined c = false) : (c, none) ∈ d.jobs := by
  simp only [SplitData.jobs, List.mem_flatMap]
  exact ⟨c, hc, by simp [hr]⟩

theorem mem_jobs_refined {d : SplitData σ} {c : List Nat} {g : List σ} (hc : c ∈ d.cubes)
    (hr : d.refined c = true) (hg : g ∈ d.groups) : (c, some g) ∈ d.jobs := by
  simp only [SplitData.jobs, List.mem_flatMap]
  exact ⟨c, hc, by simp [hr, hg]⟩

/-- A leaf CNF with an accepted proof has no model. -/
theorem leaf_unsat {d : SplitData σ} (hl : LeavesChecked d) {j : List Nat × Option (List σ)}
    (hj : j ∈ d.jobs) (a : Nat → Bool) : (d.leaf j.1 j.2).eval a = false := by
  obtain ⟨p, hp⟩ := hl j hj
  exact cnf_unsat_of_check p _ hp a

/-- **Budget refuted by a split.** A checked cover, a covering partition of the
switch sites and checked leaves refute budget `b`, under the projection, leaf and
site assumptions. -/
theorem budget_refuted_of_split {S : α → Prop} {cost : α → Nat} {b : Nat}
    {proj : α → Nat → Bool} {site : α → σ} (d : SplitData σ)
    (hproj : ProjectionFaithful S cost b d.net proj)
    (hleaf : LeafFaithful S cost b proj site d.leaf)
    (hsites : SitesFaithful S site d.sites)
    (coverProof : Array LRAT.IntAction)
    (hcover : LRAT.check coverProof (coverCnf d.net d.cubes) = true)
    (hpart : Covers d.sites d.groups)
    (hleaves : LeavesChecked d) :
    ∀ x, S x → b < cost x := by
  intro x hx
  refine Nat.lt_of_not_le fun hle => ?_
  obtain ⟨c, hc, hin⟩ := cube_of_cover coverProof hcover (proj x) (hproj x hx hle)
  cases hr : d.refined c
  · obtain ⟨a, ha⟩ := hleaf x hx hle c none hin (fun _ h => nomatch h)
    have := leaf_unsat hleaves (mem_jobs_plain hc hr) a
    rw [this] at ha
    exact Bool.false_ne_true ha
  · obtain ⟨g, hg, hsg⟩ := hpart (site x) (hsites x hx)
    obtain ⟨a, ha⟩ := hleaf x hx hle c (some g) hin (fun g' h => by cases h; exact hsg)
    have := leaf_unsat hleaves (mem_jobs_refined hc hr hg) a
    rw [this] at ha
    exact Bool.false_ne_true ha

/-- **Assumed** (mirror rule y/xy): every layout of the full set has one in the
symmetry-reduced set of no larger cost. -/
def LeaderClosed (Sfull S : α → Prop) (cost : α → Nat) : Prop :=
  ∀ x, Sfull x → ∃ y, S y ∧ cost y ≤ cost x

/-- The split refutes the budget for the full set too, through the mirror rule. -/
theorem budget_refuted_of_split_mirror {Sfull S : α → Prop} {cost : α → Nat} {b : Nat}
    {proj : α → Nat → Bool} {site : α → σ} (d : SplitData σ)
    (hlead : LeaderClosed Sfull S cost)
    (hproj : ProjectionFaithful S cost b d.net proj)
    (hleaf : LeafFaithful S cost b proj site d.leaf)
    (hsites : SitesFaithful S site d.sites)
    (coverProof : Array LRAT.IntAction)
    (hcover : LRAT.check coverProof (coverCnf d.net d.cubes) = true)
    (hpart : Covers d.sites d.groups)
    (hleaves : LeavesChecked d) :
    ∀ x, Sfull x → b < cost x := by
  intro x hx
  obtain ⟨y, hy, hyc⟩ := hlead x hx
  exact Nat.lt_of_lt_of_le
    (budget_refuted_of_split d hproj hleaf hsites coverProof hcover hpart hleaves y hy) hyc

/-- **Optimum from a split.** With a layout of cost at most `b + 1`, it is optimal. -/
theorem optimal_of_split {Sfull S : α → Prop} {cost : α → Nat} {b : Nat}
    {proj : α → Nat → Bool} {site : α → σ} (d : SplitData σ)
    (hlead : LeaderClosed Sfull S cost)
    (hproj : ProjectionFaithful S cost b d.net proj)
    (hleaf : LeafFaithful S cost b proj site d.leaf)
    (hsites : SitesFaithful S site d.sites)
    (coverProof : Array LRAT.IntAction)
    (hcover : LRAT.check coverProof (coverCnf d.net d.cubes) = true)
    (hpart : Covers d.sites d.groups)
    (hleaves : LeavesChecked d) {w : α} (hw : Sfull w) (hc : cost w ≤ b + 1) :
    IsOptimal Sfull cost w :=
  ⟨hw, fun y hy => Nat.le_trans hc
    (budget_refuted_of_split_mirror d hlead hproj hleaf hsites coverProof hcover hpart
      hleaves y hy)⟩

end Split

/-! ## Part 3: the switch-site partition of a 2×6×4 box -/

/-- A switch site `(x, y, z, attach)`; `attach` indexes `TORCH_ATTACH`
(Bottom, East, West, North, South). -/
abbrev Site := Nat × Nat × Nat × Nat

/-- Transcription of `encode::default_input_sites`: every boundary column cell
(x or y on the box edge) at every height, with each attachment, in the Rust order. -/
def defaultInputSites (W L H : Nat) : List Site :=
  (List.range H).flatMap fun z => (List.range L).flatMap fun y => (List.range W).flatMap fun x =>
    if x == 0 || y == 0 || x + 1 == W || y + 1 == L then (List.range 5).map fun d => (x, y, z, d)
    else []

/-- The (y, z) groups of `fast_opt_l0.rs::site_groups` in key order. -/
def yzGroups (W L H : Nat) : List (List Site) :=
  (List.range L).flatMap fun y => (List.range H).map fun z =>
    (defaultInputSites W L H).filter fun s => s.2.1 == y && s.2.2.1 == z

theorem xor_sites_length : (defaultInputSites 2 6 4).length = 240 := by decide +kernel

theorem xor_groups_length : (yzGroups 2 6 4).length = 24 := by decide +kernel

/-- Each candidate site is in exactly one group (Boolean form, by `decide`). -/
theorem xor_sites_once :
    ((defaultInputSites 2 6 4).all fun s =>
      ((yzGroups 2 6 4).filter fun g => g.contains s).length == 1) = true := by decide +kernel

/-- **Partition, cover half.** The (y, z) groups cover the 2×6×4 default sites. -/
theorem yz_groups_cover : Covers (defaultInputSites 2 6 4) (yzGroups 2 6 4) := by
  intro s hs
  have h := List.all_eq_true.1 xor_sites_once s hs
  have h1 : ((yzGroups 2 6 4).filter fun g => g.contains s).length = 1 := by
    simpa using h
  obtain ⟨g, hg⟩ : ∃ g, g ∈ (yzGroups 2 6 4).filter fun g => g.contains s := by
    cases hl : (yzGroups 2 6 4).filter fun g => g.contains s with
    | nil => rw [hl] at h1; exact absurd h1 (by decide)
    | cons g _ => exact ⟨g, by simp⟩
  rw [List.mem_filter] at hg
  exact ⟨g, hg.1, by simpa using hg.2⟩

/-- **Partition, disjoint half.** No site is in two different group positions. -/
theorem yz_groups_disjoint (s : Site) (hs : s ∈ defaultInputSites 2 6 4) :
    ((yzGroups 2 6 4).filter fun g => g.contains s).length = 1 := by
  simpa using List.all_eq_true.1 xor_sites_once s hs

/-- Every group consists of candidate sites. -/
theorem yz_groups_sub (g : List Site) (hg : g ∈ yzGroups 2 6 4) :
    ∀ s ∈ g, s ∈ defaultInputSites 2 6 4 := by
  intro s hs
  simp only [yzGroups, List.mem_flatMap, List.mem_map] at hg
  obtain ⟨_, _, _, _, rfl⟩ := hg
  exact (List.mem_filter.1 hs).1

end RedstoneFormal.XorSplit
