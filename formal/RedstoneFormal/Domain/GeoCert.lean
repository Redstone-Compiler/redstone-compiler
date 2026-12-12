import RedstoneFormal.Domain.GeoNetwork

/-!
# Checkable certificates for the class-network bound (track G-cert)

`geo_bound.rs` computes the least `levers + cost` over class networks by enumeration;
its completeness was an argument. This file replaces the argument by a checker with a
soundness theorem: `check_sound` says that an accepted certificate tree proves
`b ≤ levers + cost net` for **every** `ClassNet` of the instance. Combined with the
projection theorems (`GeoCertBound.lean`) this gives a Lean-backed block lower bound.
`docs/geometric_network_bound.md` 11절.

**Abstract nodes.** `ClassNet` allows block nodes `S s h` whose strong mask `h` has bits
at or above `N`; every clause reads only the first `N` bits. A certificate talks about
`norm N x` (the strong mask cut to `N` bits), a finite universe. An abstract node `a`
is *present* in `net` (`Pres`) when some node of `net` has norm `a`.

**Atoms.** A certificate decides *atoms* (`Atom`): `node a` (abstract node `a` is
present, `Pres`) and `att i y` (lever `i` is attached to a block node with norm `y`,
`PresA`). A lever attaches to one block (`attach_one`), so on a path where `att i y` is
decided present every other `att i y'` counts as absent (`effNeg`, `effNeg_sound`).

**Obligations.** For each atom the checker computes, from the instance alone,
* `rkA I a`: *ranked* obligations (from `rawRk`). Each is a list of atoms; if `a` is
  present, some member is present at a strictly lower rank (`rkA_sound`). They come
  from `torch`, `strong`, `contrib`, `dust` and `rep`, plus the single-torch
  obligations of `blockObl` (a block has one torch under it, so its lever-free cases
  share one source). A case a lever can serve is dropped;
* `urA I a`: unranked obligations (`dust_support`, `rep_support`) and, for block
  nodes, `blockA`: each strong case is served by a lever attachment or a source node;
* `glA I`: global clauses (`outputs`, one `att` clause per lever with `m ⊆ s`).

Every ranked or unranked obligation of a decided-present atom is also a clause.
Torch and repeater multiplicity (`below`, `repIn` injectivity) is not used.

**Trees.** A tree splits on an atom. A leaf lists clauses; each must be *valid* for
the path (`valid`): either a global, unranked or ranked obligation of a decided-present
atom that no decided-present atom satisfies (its members are `effNeg` or listed), or
the *grounding* clause: with `G` the nodes grounded inside the decided-present set
`pos` (`ground`), every node of `pos \ G` has an obligation outside `G` whose members
are decided or listed. Each valid clause contains a present atom outside `pos`
(`valid_sound`; for grounding, take the lowest-ranked node of `pos \ G`). A leaf closes
when some valid clause is empty, or the clauses consist of node atoms, are pairwise
disjoint and `levers + |pos nodes| + |clauses| ≥ b` (distinct witnesses, `count_le`).

**Fast checker.** `checkCertFast I b U t` memoises `rkA`/`urA` for the atoms listed in
`U` (`tblOf`, computed by Lean, not read from the certificate) and shares the per-leaf
grounding computation. It is proved equal to `checkCert` (`checkCertFast_eq`), hence
sound (`checkFast_sound`); the executable runs it.

No `sorry`, no `native_decide`. The checker is run by `lake exe geo-cert-check`
(compiled evaluation is trusted, as for `lrat-check` and `search-check`).
-/

namespace RedstoneFormal.Domain.GeoCert

open RedstoneFormal.Domain.Net

/-! ## Instance and abstract nodes -/

/-- The instance in executable form (`geo_cert.rs::Inst`); `vocab` is a list. -/
structure Inst where
  N : Nat
  inputs : List Nat
  outputs : List Nat
  merged : Bool
  vocab : List Nat
  deriving Repr, DecidableEq

/-- `I` describes `P`: same cases, levers, outputs, mode; `P`'s vocabulary inside `I.vocab`. -/
structure Matches (I : Inst) (P : Problem) : Prop where
  N : P.N = I.N
  inputs : P.inputs = I.inputs
  outputs : P.outputs = I.outputs
  merged : P.merged = I.merged
  vocab : ∀ x, P.vocab x → x ∈ I.vocab

/-- `Sub` as a Boolean. -/
def subB (N a b : Nat) : Bool := (List.range N).all fun k => !a.testBit k || b.testBit k

/-- `Compl` as a Boolean. -/
def complB (N t c : Nat) : Bool := (List.range N).all fun k => c.testBit k == !t.testBit k

/-- Strong masks of the abstract universe. -/
def masks (N : Nat) : List Nat := List.range (2 ^ N)

/-- The abstract node: block strong masks cut to the first `N` bits. -/
def norm (N : Nat) : Node → Node
  | .S s h => .S s (h % 2 ^ N)
  | x => x

/-- Abstract nodes a `ClassNet` node can project to. -/
def adm (I : Inst) : Node → Bool
  | .S s h => decide (s ∈ I.vocab) && decide (h < 2 ^ I.N) && subB I.N h s
  | .T x => decide (x ∈ I.vocab) && x != 0
  | .D x => decide (x ∈ I.vocab) && x != 0
  | .R x => decide (x ∈ I.vocab) && x != 0

/-- Some lever can serve case `k` of a block with strong mask `h` (`attach`). -/
def leverOk (I : Inst) (k h : Nat) : Bool := I.inputs.any fun x => x.testBit k && subB I.N x h

/-- Torch and repeater sources of case `k` inside `h`. -/
def srcs (I : Inst) (k h : Nat) : List Node :=
  (I.vocab.filter fun x => x != 0 && x.testBit k && subB I.N x h).flatMap fun x => [.T x, .R x]

/-- Merged-mode dust sources of case `k` inside `d`. -/
def mSrcs (I : Inst) (d k : Nat) : List Node :=
  ((I.vocab.filter fun x => x.testBit k && subB I.N x d).flatMap fun x =>
      [Node.T x, .R x] ++ (if x = d then [] else [.D x])) ++
    I.vocab.flatMap fun s => ((masks I.N).filter fun m => m.testBit k && subB I.N m d).map (.S s)

/-- Cases of block `S s h` that no lever can serve. -/
def blockCases (I : Inst) (s h : Nat) : List Nat :=
  (List.range I.N).filter fun k => s.testBit k && !leverOk I k h

/-- The case sets the single-torch obligations use: singletons, pairs, and all cases. -/
def caseSets (C : List Nat) : List (List Nat) :=
  C.map (fun k => [k]) ++ (C.flatMap fun a => (C.filter (a < ·)).map fun b => [a, b]) ++
    (if 2 < C.length then [C] else [])

/-- **One torch under a block.** For a set `K` of lever-free cases of `S s h`: either a
single torch `T x` with `K ⊆ x ⊆ h` (the torch under the block's representative,
`Net.under` is one class), or a repeater with a case of `K`, or a dust with a weak case
of `K`. -/
def blockObl (I : Inst) (s h : Nat) (K : List Nat) : List Node :=
  ((I.vocab.filter fun x => x != 0 && K.all (x.testBit ·) && subB I.N x h).map .T) ++
    ((I.vocab.filter fun x => x != 0 && K.any (x.testBit ·) && subB I.N x h).map .R) ++
    ((I.vocab.filter fun x => x != 0 && K.any (fun k => x.testBit k && !h.testBit k) &&
      subB I.N x s).map .D)

/-- Ranked obligations before the admissibility filter. -/
def rawRk (I : Inst) : Node → List (List Node)
  | .T t => [(I.vocab.filter (complB I.N t)).flatMap fun c => (masks I.N).map (.S c)]
  | .S s h => ((List.range I.N).flatMap fun k =>
      (if h.testBit k && !leverOk I k h then [srcs I k h] else []) ++
      (if s.testBit k && !leverOk I k h then
        [srcs I k h ++ (I.vocab.filter fun x => x != 0 && x.testBit k && subB I.N x s).map .D]
       else [])) ++
      (caseSets (blockCases I s h)).map (blockObl I s h)
  | .D d =>
    if I.merged then
      (List.range I.N).flatMap fun k =>
        if d.testBit k && !(I.inputs.any fun x => x.testBit k && subB I.N x d) then [mSrcs I d k]
        else []
    else if (List.range I.N).any (d.testBit ·) && !(I.inputs.contains d) then
      [[.T d, .R d] ++ I.vocab.map fun s => .S s (d % 2 ^ I.N)]
    else []
  | .R r => if I.inputs.contains r then [] else [(masks I.N).map (.S r) ++ [.D r, .T r]]

/-- Unranked obligations before the filter: dust and repeater support. -/
def rawUr (I : Inst) : Node → List (List Node)
  | .D d => [I.vocab.flatMap fun s => if subB I.N d s then (masks I.N).map (.S s) else []]
  | .R _ => [I.vocab.flatMap fun s => (masks I.N).map (.S s)]
  | _ => []

/-- Global clauses before the filter: outputs and the block of each lever. -/
def rawGl (I : Inst) : List (List Node) :=
  I.outputs.map (fun o => [.T o, .D o, .R o]) ++
    I.inputs.map fun i => I.vocab.flatMap fun s => ((masks I.N).filter (subB I.N i)).map (.S s)

def rk (I : Inst) (a : Node) : List (List Node) := (rawRk I a).map (·.filter (adm I))
def ur (I : Inst) (a : Node) : List (List Node) := (rawUr I a).map (·.filter (adm I))
def gl (I : Inst) : List (List Node) := (rawGl I).map (·.filter (adm I))

/-! ## Bit helpers -/

theorem subB_iff {N a b : Nat} : subB N a b = true ↔ Net.Sub N a b := by
  unfold subB Net.Sub
  simp only [List.all_eq_true, List.mem_range, Bool.or_eq_true, Bool.not_eq_true']
  constructor
  · intro h k hk ha
    rcases h k hk with h | h
    · rw [ha] at h; cases h
    · exact h
  · intro h k hk
    cases ha : a.testBit k
    · exact Or.inl rfl
    · exact Or.inr (h k hk ha)

theorem complB_iff {N t c : Nat} : complB N t c = true ↔ Net.Compl N t c := by
  unfold complB Net.Compl
  simp only [List.all_eq_true, List.mem_range, beq_iff_eq]

theorem testBit_mod {h N k : Nat} (hk : k < N) : (h % 2 ^ N).testBit k = h.testBit k := by
  rw [Nat.testBit_mod_two_pow]; simp [hk]

theorem sub_mod_left {N h s : Nat} : Net.Sub N (h % 2 ^ N) s ↔ Net.Sub N h s := by
  unfold Net.Sub
  constructor
  · intro H k hk hb; exact H k hk (by rw [testBit_mod hk]; exact hb)
  · intro H k hk hb; exact H k hk (by rw [testBit_mod hk] at hb; exact hb)

theorem sub_mod_right {N x h : Nat} : Net.Sub N x (h % 2 ^ N) ↔ Net.Sub N x h := by
  unfold Net.Sub
  constructor
  · intro H k hk hb; have := H k hk hb; rwa [testBit_mod hk] at this
  · intro H k hk hb; rw [testBit_mod hk]; exact H k hk hb

theorem mod_mem_masks (N h : Nat) : h % 2 ^ N ∈ masks N :=
  List.mem_range.2 (Nat.mod_lt _ (Nat.two_pow_pos N))

/-! ## Soundness of the obligations -/

section Obligations

variable {I : Inst} {P : Problem} {net : Net}

/-- `a` is the norm of a node of `net`. -/
def Pres (N : Nat) (net : Net) (a : Node) : Prop := ∃ z ∈ net.nodes, norm N z = a

theorem adm_norm (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes) :
    adm I (norm I.N z) = true := by
  have hv := hM.vocab _ (h.vocab z hz)
  cases z with
  | T t => simp [norm, adm, Node.cls] at hv ⊢; exact ⟨hv, h.torch_ne t hz⟩
  | D d => simp [norm, adm, Node.cls] at hv ⊢; exact ⟨hv, h.dust_ne d hz⟩
  | R r => simp [norm, adm, Node.cls] at hv ⊢; exact ⟨hv, h.rep_ne r hz⟩
  | S s x =>
    simp only [norm, adm, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨⟨hv, Nat.mod_lt _ (Nat.two_pow_pos _)⟩, subB_iff.2 ?_⟩
    have := h.strong_sub s x hz
    rw [hM.N] at this
    exact sub_mod_left.2 this

/-- A raw obligation member that is the norm of a node is in the filtered obligation. -/
theorem mem_filter_adm (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes)
    {o : List Node} (ho : norm I.N z ∈ o) : norm I.N z ∈ o.filter (adm I) :=
  List.mem_filter.2 ⟨ho, adm_norm hM h hz⟩


/-- The first case of a property below `N`. -/
theorem exists_first {N : Nat} {p : Nat → Prop} :
    ∀ k, k < N → p k → ∃ k', k' < N ∧ p k' ∧ ∀ j, j < k' → ¬ p j := by
  intro k
  induction k using Nat.strongRecOn with
  | _ k ih =>
    intro hk hp
    by_cases hj : ∃ j, j < k ∧ p j
    · obtain ⟨j, hjk, hpj⟩ := hj
      exact ih j hjk (Nat.lt_trans hjk hk) hpj
    · exact ⟨k, hk, hp, fun j hjk hpj => hj ⟨j, hjk, hpj⟩⟩

/-- A strong source of `S s x` on a case no lever can serve is a torch or repeater in `srcs`. -/
theorem strong_case (hM : Matches I P) (h : ClassNet P net) {s x k : Nat}
    (hz : Node.S s x ∈ net.nodes) (hlev : leverOk I k (x % 2 ^ I.N) = false)
    (hs : StrongSrc net (.S s x) k) :
    ∃ z' ∈ net.nodes, norm I.N z' ∈ srcs I k (x % 2 ^ I.N) ∧ net.rank z' < net.rank (.S s x) := by
  obtain ⟨y, hyk, hu | ha | ⟨hr, hlt⟩⟩ := hs
  · obtain ⟨hb, hlt⟩ := h.under_wf _ y hz hu
    obtain ⟨hT, -, s', h', heq, hsub⟩ := h.below_wf y _ hb
    cases heq
    rw [hM.N] at hsub
    refine ⟨.T y, hT, ?_, hlt⟩
    simp only [norm, srcs, List.mem_flatMap, List.mem_filter]
    refine ⟨y, ⟨hM.vocab _ (h.vocab _ hT), ?_⟩, by simp⟩
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq]
    exact ⟨⟨h.torch_ne y hT, hyk⟩, subB_iff.2 (sub_mod_right.2 hsub)⟩
  · obtain ⟨hi, -, s', h', heq, hsub⟩ := h.attach_wf y _ ha
    cases heq
    rw [hM.N] at hsub
    have : leverOk I k (x % 2 ^ I.N) = true := by
      simp only [leverOk, List.any_eq_true, Bool.and_eq_true]
      exact ⟨y, hM.inputs ▸ hi, hyk, subB_iff.2 (sub_mod_right.2 hsub)⟩
    rw [hlev] at this; cases this
  · obtain ⟨hR, -, s', h', heq, hsub⟩ := h.repIn_wf y _ hr
    cases heq
    rw [hM.N] at hsub
    refine ⟨.R y, hR, ?_, hlt⟩
    simp only [norm, srcs, List.mem_flatMap, List.mem_filter]
    refine ⟨y, ⟨hM.vocab _ (h.vocab _ hR), ?_⟩, by simp⟩
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq]
    exact ⟨⟨h.rep_ne y hR, hyk⟩, subB_iff.2 (sub_mod_right.2 hsub)⟩

/-- The source of a lever-free case `k` of block `S s x`: the torch under it, a lower
repeater, or (weak case) a lower dust. -/
theorem case_src (hM : Matches I P) (h : ClassNet P net) {s x k : Nat}
    (hz : Node.S s x ∈ net.nodes) (hk : k < I.N) (hs : s.testBit k = true)
    (hlev : leverOk I k (x % 2 ^ I.N) = false) :
    (∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧ Node.T u ∈ net.nodes ∧
        Net.Sub I.N u x ∧ net.rank (.T u) < net.rank (.S s x)) ∨
      (∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x ∧
        net.rank (.R u) < net.rank (.S s x)) ∨
      (∃ u, u.testBit k = true ∧ x.testBit k = false ∧ Node.D u ∈ net.nodes ∧ Net.Sub I.N u s ∧
        net.rank (.D u) < net.rank (.S s x)) := by
  have hk' : k < P.N := hM.N ▸ hk
  have strong : StrongSrc net (.S s x) k → ((∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧ Node.T u ∈ net.nodes ∧
        Net.Sub I.N u x ∧ net.rank (.T u) < net.rank (.S s x)) ∨
      (∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x ∧
        net.rank (.R u) < net.rank (.S s x)) ∨
      (∃ u, u.testBit k = true ∧ x.testBit k = false ∧ Node.D u ∈ net.nodes ∧ Net.Sub I.N u s ∧
        net.rank (.D u) < net.rank (.S s x))) := fun hs => by
    obtain ⟨y, hyk, hu | ha | ⟨hr, hlt⟩⟩ := hs
    · obtain ⟨hb, hlt⟩ := h.under_wf _ y hz hu
      obtain ⟨hT, -, s', h', heq, hsub⟩ := h.below_wf y _ hb
      cases heq
      rw [hM.N] at hsub
      exact Or.inl ⟨y, hu, hyk, hT, hsub, hlt⟩
    · obtain ⟨hi, -, s', h', heq, hsub⟩ := h.attach_wf y _ ha
      cases heq
      rw [hM.N] at hsub
      have : leverOk I k (x % 2 ^ I.N) = true := by
        simp only [leverOk, List.any_eq_true, Bool.and_eq_true]
        exact ⟨y, hM.inputs ▸ hi, hyk, subB_iff.2 (sub_mod_right.2 hsub)⟩
      rw [hlev] at this; cases this
    · obtain ⟨hR, -, s', h', heq, hsub⟩ := h.repIn_wf y _ hr
      cases heq
      rw [hM.N] at hsub
      exact Or.inr (Or.inl ⟨y, hyk, hR, hsub, hlt⟩)
  by_cases hxk : x.testBit k = true
  · exact strong (h.strong s x hz k hk' hxk)
  · rcases h.contrib s x hz k hk' hs with hst | ⟨y, hyk, hD, hsub, hlt⟩
    · exact strong hst
    · rw [hM.N] at hsub
      exact Or.inr (Or.inr ⟨y, hyk, by simpa using hxk, hD, hsub, hlt⟩)

theorem mem_caseSets {C K : List Nat} (h : K ∈ caseSets C) : K ≠ [] ∧ ∀ k ∈ K, k ∈ C := by
  simp only [caseSets, List.mem_append, List.mem_map, List.mem_flatMap, List.mem_filter] at h
  rcases h with (⟨k, hk, rfl⟩ | ⟨a, ha, b, ⟨hb, -⟩, rfl⟩) | h
  · exact ⟨by simp, by simp [hk]⟩
  · exact ⟨by simp, by intro k hk; simp at hk; rcases hk with rfl | rfl <;> assumption⟩
  · split at h
    · simp only [List.mem_singleton] at h
      subst h
      refine ⟨fun he => ?_, fun k hk => hk⟩
      subst he; simp at *
    · cases h

/-- **The single-torch obligation is sound.** -/
theorem blockObl_sound (hM : Matches I P) (h : ClassNet P net) {s x : Nat}
    (hz : Node.S s x ∈ net.nodes) {K : List Nat}
    (hK : K ∈ caseSets (blockCases I s (x % 2 ^ I.N))) :
    ∃ z' ∈ net.nodes, norm I.N z' ∈ blockObl I s (x % 2 ^ I.N) K ∧
      net.rank z' < net.rank (.S s x) := by
  obtain ⟨hne, hKC⟩ := mem_caseSets hK
  have hcase : ∀ k ∈ K, k < I.N ∧ s.testBit k = true ∧ leverOk I k (x % 2 ^ I.N) = false := by
    intro k hk
    have := hKC k hk
    simp only [blockCases, List.mem_filter, List.mem_range, Bool.and_eq_true,
      Bool.not_eq_true'] at this
    exact ⟨this.1, this.2.1, this.2.2⟩
  have hsrc := fun k hk => case_src hM h hz (hcase k hk).1 (hcase k hk).2.1 (hcase k hk).2.2
  by_cases hR : ∃ k ∈ K, ∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x ∧
      net.rank (.R u) < net.rank (.S s x)
  · obtain ⟨k, hk, u, huk, hR, hsub, hlt⟩ := hR
    refine ⟨.R u, hR, List.mem_append_left _ (List.mem_append_right _ ?_), hlt⟩
    simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq,
      List.any_eq_true]
    exact ⟨u, ⟨hM.vocab _ (h.vocab _ hR), ⟨h.rep_ne u hR, k, hk, huk⟩,
      subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩
  by_cases hD : ∃ k ∈ K, ∃ u, u.testBit k = true ∧ x.testBit k = false ∧ Node.D u ∈ net.nodes ∧
      Net.Sub I.N u s ∧ net.rank (.D u) < net.rank (.S s x)
  · obtain ⟨k, hk, u, huk, hxk, hD, hsub, hlt⟩ := hD
    refine ⟨.D u, hD, List.mem_append_right _ ?_, hlt⟩
    simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq,
      List.any_eq_true, Bool.not_eq_true']
    refine ⟨u, ⟨hM.vocab _ (h.vocab _ hD), ⟨h.dust_ne u hD, k, hk, huk, ?_⟩, subB_iff.2 hsub⟩, rfl⟩
    rw [testBit_mod (hcase k hk).1]; exact hxk
  have hU : ∀ k ∈ K, ∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧
      Node.T u ∈ net.nodes ∧ Net.Sub I.N u x ∧ net.rank (.T u) < net.rank (.S s x) := by
    intro k hk
    rcases hsrc k hk with hu | hr | hd
    · exact hu
    · exact absurd ⟨k, hk, hr⟩ hR
    · exact absurd ⟨k, hk, hd⟩ hD
  obtain ⟨k0, hk0⟩ := List.exists_mem_of_ne_nil _ hne
  obtain ⟨u, hu, -, hT, hsub, hlt⟩ := hU k0 hk0
  refine ⟨.T u, hT, List.mem_append_left _ (List.mem_append_left _ ?_), hlt⟩
  simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq,
    List.all_eq_true]
  refine ⟨u, ⟨hM.vocab _ (h.vocab _ hT), ⟨h.torch_ne u hT, fun k hk => ?_⟩,
    subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩
  obtain ⟨u', hu', hbit, -⟩ := hU k hk
  rw [hu] at hu'
  cases hu'
  exact hbit

/-- **Ranked obligations are sound**: a member of every raw ranked obligation of a node's
norm is the norm of a node of lower rank. -/
theorem rawRk_sound (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes)
    {o : List Node} (ho : o ∈ rawRk I (norm I.N z)) :
    ∃ z' ∈ net.nodes, norm I.N z' ∈ o ∧ net.rank z' < net.rank z := by
  cases z with
  | T t =>
    simp only [norm, rawRk, List.mem_singleton] at ho
    subst ho
    obtain ⟨c, hh, hc, hS, hlt⟩ := h.torch t hz
    rw [hM.N] at hc
    refine ⟨.S c hh, hS, ?_, hlt⟩
    simp only [norm, List.mem_flatMap, List.mem_filter, List.mem_map]
    exact ⟨c, ⟨hM.vocab _ (h.vocab _ hS), complB_iff.2 hc⟩, _, mod_mem_masks _ _, rfl⟩
  | S s x =>
    simp only [norm, rawRk, List.mem_append] at ho
    rcases ho with ho | ho
    rotate_left
    · obtain ⟨K, hK, rfl⟩ := List.mem_map.1 ho
      exact blockObl_sound hM h hz hK
    simp only [List.mem_flatMap, List.mem_range, List.mem_append] at ho
    obtain ⟨k, hk, ho⟩ := ho
    have hk' : k < P.N := hM.N ▸ hk
    rcases ho with ho | ho
    · by_cases hc : ((x % 2 ^ I.N).testBit k && !leverOk I k (x % 2 ^ I.N)) = true
      · simp only [hc, ↓reduceIte, List.mem_singleton] at ho
        subst ho
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
        rw [testBit_mod hk] at hc
        exact strong_case hM h hz hc.2 (h.strong s x hz k hk' hc.1)
      · simp only [hc, Bool.false_eq_true, ↓reduceIte, List.not_mem_nil] at ho
    · by_cases hc : (s.testBit k && !leverOk I k (x % 2 ^ I.N)) = true
      · simp only [hc, ↓reduceIte, List.mem_singleton] at ho
        subst ho
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
        rcases h.contrib s x hz k hk' hc.1 with hs | ⟨y, hyk, hD, hsub, hlt⟩
        · obtain ⟨z', hz', hm, hlt⟩ := strong_case hM h hz hc.2 hs
          exact ⟨z', hz', List.mem_append_left _ hm, hlt⟩
        · rw [hM.N] at hsub
          refine ⟨.D y, hD, List.mem_append_right _ ?_, hlt⟩
          simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq]
          exact ⟨y, ⟨hM.vocab _ (h.vocab _ hD), ⟨h.dust_ne y hD, hyk⟩, subB_iff.2 hsub⟩, rfl⟩
      · simp only [hc, Bool.false_eq_true, ↓reduceIte, List.not_mem_nil] at ho
  | D d =>
    simp only [norm, rawRk] at ho
    by_cases hm : I.merged = true
    · simp only [hm, ↓reduceIte] at ho
      simp only [List.mem_flatMap, List.mem_range] at ho
      obtain ⟨k, hk, ho⟩ := ho
      by_cases hc : (d.testBit k && !(I.inputs.any fun x => x.testBit k && subB I.N x d)) = true
      · simp only [hc, ↓reduceIte, List.mem_singleton] at ho
        subst ho
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
        have hPm : P.merged = true := hM.merged ▸ hm
        obtain ⟨x, hxk, hsx, hsrc⟩ :=
          h.dust d hz k (hM.N ▸ hk) hc.1 (fun hf => by rw [hPm] at hf; cases hf)
        simp only [hPm, ↓reduceIte] at hsx
        rw [hM.N] at hsx
        have hxd : subB I.N x d = true := subB_iff.2 hsx
        have hleft : ∀ y, x ∈ I.vocab →
            y ∈ [Node.T x, .R x] ++ (if x = d then [] else [.D x]) → y ∈ mSrcs I d k :=
          fun y hv hy => List.mem_append_left _
            (List.mem_flatMap.2 ⟨x, List.mem_filter.2 ⟨hv, by simp [hxk, hxd]⟩, hy⟩)
        rcases hsrc with ⟨hi, -⟩ | ⟨hT, hlt⟩ | hr | ⟨-, hne, hD, hlt⟩ | ⟨-, s, hS, hlt⟩
        · have : (I.inputs.any fun x => x.testBit k && subB I.N x d) = true :=
            List.any_eq_true.2 ⟨x, hM.inputs ▸ hi, by simp [hxk, hxd]⟩
          rw [hc.2] at this; cases this
        · exact ⟨.T x, hT, hleft _ (hM.vocab _ (h.vocab _ hT)) (by simp [norm]), hlt⟩
        · obtain ⟨hR, -, -, hlt⟩ := h.repDust_wf x d hr
          exact ⟨.R x, hR, hleft _ (hM.vocab _ (h.vocab _ hR)) (by simp [norm]), hlt⟩
        · exact ⟨.D x, hD, hleft _ (hM.vocab _ (h.vocab _ hD)) (by simp [norm, hne]), hlt⟩
        · refine ⟨.S s x, hS, ?_, hlt⟩
          simp only [norm, mSrcs]
          refine List.mem_append_right _ (List.mem_flatMap.2 ⟨s, hM.vocab _ (h.vocab _ hS), ?_⟩)
          refine List.mem_map.2 ⟨x % 2 ^ I.N, List.mem_filter.2 ⟨mod_mem_masks _ _, ?_⟩, rfl⟩
          simp only [Bool.and_eq_true]
          exact ⟨by rw [testBit_mod hk]; exact hxk, subB_iff.2 (sub_mod_left.2 hsx)⟩
      · simp only [hc, Bool.false_eq_true, ↓reduceIte, List.not_mem_nil] at ho
    · have hm' : I.merged = false := by cases h' : I.merged <;> simp_all
      have hPm : P.merged = false := hM.merged ▸ hm'
      simp only [hm', Bool.false_eq_true, ↓reduceIte] at ho
      by_cases hc : ((List.range I.N).any (d.testBit ·) && !(I.inputs.contains d)) = true
      · simp only [hc, ↓reduceIte, List.mem_singleton] at ho
        subst ho
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_true, List.mem_range] at hc
        obtain ⟨⟨k0, hk0, hb0⟩, hin⟩ := hc
        obtain ⟨k, hk, hbk, hfirst⟩ := exists_first (p := fun j => d.testBit j = true) k0 hk0 hb0
        obtain ⟨x, -, hsx, hsrc⟩ := h.dust d hz k (hM.N ▸ hk) hbk (fun _ j hj => by
          cases hj' : d.testBit j
          · rfl
          · exact absurd hj' (hfirst j hj))
        simp only [hPm, Bool.false_eq_true, ↓reduceIte] at hsx
        subst hsx
        rcases hsrc with ⟨hi, -⟩ | ⟨hT, hlt⟩ | hr | ⟨hf, -⟩ | ⟨-, s, hS, hlt⟩
        · have : I.inputs.contains x = true := List.contains_iff_mem.2 (hM.inputs ▸ hi)
          rw [hin] at this; cases this
        · exact ⟨.T x, hT, by simp [norm], hlt⟩
        · obtain ⟨hR, -, -, hlt⟩ := h.repDust_wf x x hr
          exact ⟨.R x, hR, by simp [norm], hlt⟩
        · rw [hPm] at hf; cases hf
        · refine ⟨.S s x, hS, ?_, hlt⟩
          simp only [norm, List.mem_append, List.mem_map]
          exact Or.inr ⟨s, hM.vocab _ (h.vocab _ hS), rfl⟩
      · simp only [hc, Bool.false_eq_true, ↓reduceIte, List.not_mem_nil] at ho
  | R r =>
    simp only [norm, rawRk] at ho
    by_cases hc : I.inputs.contains r = true
    · simp only [hc, ↓reduceIte, List.not_mem_nil] at ho
    · simp only [hc, Bool.false_eq_true, ↓reduceIte, List.mem_singleton] at ho
      subst ho
      rcases h.rep r hz with ⟨hi, -⟩ | ⟨hh, hS, hlt⟩ | ⟨hD, hlt⟩ | ⟨hT, hlt⟩
      · exact absurd (List.contains_iff_mem.2 (hM.inputs ▸ hi)) hc
      · refine ⟨.S r hh, hS, ?_, hlt⟩
        simp only [norm, List.mem_append, List.mem_map]
        exact Or.inl ⟨_, mod_mem_masks _ _, rfl⟩
      · exact ⟨.D r, hD, by simp [norm], hlt⟩
      · exact ⟨.T r, hT, by simp [norm], hlt⟩

/-- Unranked obligations are sound (no rank). -/
theorem rawUr_sound (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes)
    {o : List Node} (ho : o ∈ rawUr I (norm I.N z)) : ∃ z' ∈ net.nodes, norm I.N z' ∈ o := by
  cases z with
  | D d =>
    simp only [norm, rawUr, List.mem_singleton] at ho
    subst ho
    obtain ⟨s, hh, hS, hsub⟩ := h.dust_support d hz
    rw [hM.N] at hsub
    refine ⟨.S s hh, hS, List.mem_flatMap.2 ⟨s, hM.vocab _ (h.vocab _ hS), ?_⟩⟩
    simp only [subB_iff.2 hsub, ↓reduceIte, norm, List.mem_map]
    exact ⟨_, mod_mem_masks _ _, rfl⟩
  | R r =>
    simp only [norm, rawUr, List.mem_singleton] at ho
    subst ho
    obtain ⟨s, hh, hS⟩ := h.rep_support r hz
    refine ⟨.S s hh, hS, List.mem_flatMap.2 ⟨s, hM.vocab _ (h.vocab _ hS), ?_⟩⟩
    simp only [norm, List.mem_map]
    exact ⟨_, mod_mem_masks _ _, rfl⟩
  | T _ => simp [norm, rawUr] at ho
  | S _ _ => simp [norm, rawUr] at ho

/-- Global clauses are sound. -/
theorem rawGl_sound (hM : Matches I P) (h : ClassNet P net) {o : List Node}
    (ho : o ∈ rawGl I) : ∃ z ∈ net.nodes, norm I.N z ∈ o := by
  simp only [rawGl, List.mem_append, List.mem_map] at ho
  rcases ho with ⟨x, hx, rfl⟩ | ⟨i, hi, rfl⟩
  · rcases h.outputs x (hM.outputs ▸ hx) with hT | hD | hR
    · exact ⟨_, hT, by simp [norm]⟩
    · exact ⟨_, hD, by simp [norm]⟩
    · exact ⟨_, hR, by simp [norm]⟩
  · obtain ⟨⟨y, hy⟩, -⟩ := h.attach_one i (hM.inputs ▸ hi)
    obtain ⟨-, hY, s, hh, rfl, hsub⟩ := h.attach_wf i y hy
    rw [hM.N] at hsub
    refine ⟨_, hY, List.mem_flatMap.2 ⟨s, hM.vocab _ (h.vocab _ hY), ?_⟩⟩
    simp only [norm, List.mem_map, List.mem_filter]
    exact ⟨_, ⟨mod_mem_masks _ _, subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩

theorem rk_sound (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes)
    {o : List Node} (ho : o ∈ rk I (norm I.N z)) :
    ∃ z' ∈ net.nodes, norm I.N z' ∈ o ∧ net.rank z' < net.rank z := by
  obtain ⟨o₀, h₀, rfl⟩ := List.mem_map.1 ho
  obtain ⟨z', hz', hm, hlt⟩ := rawRk_sound hM h hz h₀
  exact ⟨z', hz', mem_filter_adm hM h hz' hm, hlt⟩

theorem ur_sound (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes)
    {o : List Node} (ho : o ∈ ur I (norm I.N z)) : ∃ z' ∈ net.nodes, norm I.N z' ∈ o := by
  obtain ⟨o₀, h₀, rfl⟩ := List.mem_map.1 ho
  obtain ⟨z', hz', hm⟩ := rawUr_sound hM h hz h₀
  exact ⟨z', hz', mem_filter_adm hM h hz' hm⟩

theorem gl_sound (hM : Matches I P) (h : ClassNet P net) {o : List Node} (ho : o ∈ gl I) :
    ∃ z ∈ net.nodes, norm I.N z ∈ o := by
  obtain ⟨o₀, h₀, rfl⟩ := List.mem_map.1 ho
  obtain ⟨z, hz, hm⟩ := rawGl_sound hM h h₀
  exact ⟨z, hz, mem_filter_adm hM h hz hm⟩

end Obligations

/-! ## Atoms: nodes and lever attachments

A lever hangs on exactly one block node (`attach_one`). The checker can decide
*attachment atoms* `att i y` ("lever class `i` hangs on a block with abstract node
`y`"). Two attachments of the same lever on different abstract blocks cannot both
hold (`effNeg_sound`), and a block case a lever could serve needs that attachment
(`blockA`). Attachments cost nothing; only node atoms are counted. -/

inductive Atom where
  | node (x : Node)
  | att (i : Nat) (y : Node)
  deriving DecidableEq, Repr

def Atom.isNode : Atom → Bool
  | .node _ => true
  | .att _ _ => false

/-- All cases of a block class. -/
def sCases (I : Inst) (s : Nat) : List Nat := (List.range I.N).filter (s.testBit ·)

/-- Unranked block obligations with attachments: for a case set `K` of `S s h`, one torch
`T x ⊇ K`, a repeater or dust with a case of `K`, or a lever with a case of `K`
attached to this block. -/
def blockA (I : Inst) : Node → List (List Atom)
  | .S s h => (caseSets (sCases I s)).map fun K =>
      ((blockObl I s h K).filter (adm I)).map .node ++
        (I.inputs.filter fun x => K.any (x.testBit ·) && subB I.N x h).map fun x => .att x (.S s h)
  | _ => []

def rkA (I : Inst) : Atom → List (List Atom)
  | .node x => (rk I x).map (·.map .node)
  | .att _ _ => []

def urA (I : Inst) : Atom → List (List Atom)
  | .node x => (ur I x).map (·.map .node) ++ blockA I x
  | .att _ _ => []

/-- Global clauses: outputs and lever blocks (as nodes), and each lever's attachment. -/
def glA (I : Inst) : List (List Atom) :=
  (gl I).map (·.map .node) ++
    I.inputs.map fun i =>
      I.vocab.flatMap fun s =>
        ((masks I.N).filter fun m => subB I.N i m && subB I.N m s).map fun m => Atom.att i (.S s m)

/-- Decided absent, or an attachment of a lever already attached elsewhere. -/
def effNeg (pos neg : List Atom) : Atom → Bool
  | .att i y => decide (Atom.att i y ∈ neg) || pos.any fun
      | .att j y' => j == i && y' != y
      | .node _ => false
  | .node x => decide (Atom.node x ∈ neg)

/-! ## The checker -/

/-- Atoms of `pos` grounded inside `pos` by ranked obligations (`fuel` rounds). -/
def ground (I : Inst) (pos : List Atom) : Nat → List Atom
  | 0 => []
  | n + 1 =>
    let g := ground I pos n
    pos.filter fun a => (rkA I a).all fun o => o.any fun x => decide (x ∈ g)

/-- A global, unranked or ranked clause unsatisfied by `pos`, its other members inside `c`. -/
def validGlobal (I : Inst) (pos neg c : List Atom) : Bool :=
  (glA I ++ pos.flatMap (urA I) ++ pos.flatMap (rkA I)).any fun g =>
    g.all (fun x => !decide (x ∈ pos)) && g.all fun x => effNeg pos neg x || decide (x ∈ c)

/-- The grounding clause. -/
def validGround (I : Inst) (pos neg c : List Atom) : Bool :=
  let g := ground I pos (pos.length + 1)
  let q := pos.filter fun a => !decide (a ∈ g)
  !q.isEmpty && q.all fun a => (rkA I a).any fun o =>
    o.all (fun x => !decide (x ∈ g)) &&
      o.all fun x => decide (x ∈ pos) || effNeg pos neg x || decide (x ∈ c)

def valid (I : Inst) (pos neg c : List Atom) : Bool :=
  validGlobal I pos neg c || validGround I pos neg c

/-- Pairwise disjoint clauses. -/
def disjointAll : List (List Atom) → Bool
  | [] => true
  | c :: cs => cs.all (fun d => c.all fun x => !decide (x ∈ d)) && disjointAll cs

/-- A leaf: an empty valid clause, or disjoint valid node clauses that reach `b`. -/
def leafOk (I : Inst) (b : Nat) (pos neg : List Atom) (cls : List (List Atom)) : Bool :=
  cls.all (valid I pos neg) &&
    (cls.any List.isEmpty ||
      (cls.all (·.all Atom.isNode) && disjointAll cls &&
        decide (b ≤ I.inputs.length + (pos.filter Atom.isNode).length + cls.length)))

/-- A certificate tree. -/
inductive Tree where
  | leaf (cls : List (List Atom))
  | split (x : Atom) (yes no : Tree)

def check (I : Inst) (b : Nat) : List Atom → List Atom → Tree → Bool
  | pos, neg, .leaf cls => leafOk I b pos neg cls
  | pos, neg, .split x yes no =>
    !decide (x ∈ pos) && check I b (x :: pos) neg yes && check I b pos (x :: neg) no

/-- The certificate check from the root. -/
def checkCert (I : Inst) (b : Nat) (t : Tree) : Bool := check I b [] [] t

/-! ## Soundness of the checker -/

/-- A duplicate-free list whose members all have preimages in `M` is no longer than `M`. -/
theorem length_le_of_preimage {α β : Type} [DecidableEq α] (f : α → β) :
    ∀ (L : List β) (M : List α), L.Nodup → (∀ a ∈ L, ∃ z ∈ M, f z = a) → L.length ≤ M.length
  | [], _, _, _ => Nat.zero_le _
  | a :: L, M, hn, hp => by
    obtain ⟨z, hz, rfl⟩ := hp _ (List.mem_cons_self ..)
    rw [List.nodup_cons] at hn
    have ih := length_le_of_preimage f L (M.erase z) hn.2 (fun b hb => by
      obtain ⟨z', hz', hfz⟩ := hp b (List.mem_cons_of_mem _ hb)
      have hne : z' ≠ z := fun he => hn.1 (by subst he; rw [hfz]; exact hb)
      exact ⟨z', (List.mem_erase_of_ne hne).2 hz', hfz⟩)
    rw [List.length_erase_of_mem hz] at ih
    have : 0 < M.length := List.length_pos_of_mem hz
    simp only [List.length_cons]
    omega

section Check

variable {I : Inst} {P : Problem} {net : Net}

/-- An atom holds in `net`. -/
def PresA (N : Nat) (net : Net) : Atom → Prop
  | .node a => ∃ z ∈ net.nodes, norm N z = a
  | .att i y => ∃ z ∈ net.nodes, norm N z = y ∧ net.attach i z

/-- The source of a case `k` of block `S s x`: the torch under it, an attached lever, a
lower repeater, or (weak case) a lower dust. -/
theorem case_src_all (hM : Matches I P) (h : ClassNet P net) {s x k : Nat}
    (hz : Node.S s x ∈ net.nodes) (hk : k < I.N) (hs : s.testBit k = true) :
    (∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧ Node.T u ∈ net.nodes ∧
        Net.Sub I.N u x) ∨
      (∃ u, u.testBit k = true ∧ u ∈ I.inputs ∧ net.attach u (.S s x) ∧ Net.Sub I.N u x) ∨
      (∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x) ∨
      (∃ u, u.testBit k = true ∧ x.testBit k = false ∧ Node.D u ∈ net.nodes ∧
        Net.Sub I.N u s) := by
  have hk' : k < P.N := hM.N ▸ hk
  have strong : StrongSrc net (.S s x) k →
      ((∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧ Node.T u ∈ net.nodes ∧
        Net.Sub I.N u x) ∨
      (∃ u, u.testBit k = true ∧ u ∈ I.inputs ∧ net.attach u (.S s x) ∧ Net.Sub I.N u x) ∨
      (∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x) ∨
      (∃ u, u.testBit k = true ∧ x.testBit k = false ∧ Node.D u ∈ net.nodes ∧
        Net.Sub I.N u s)) := fun hs => by
    obtain ⟨y, hyk, hu | ha | ⟨hr, -⟩⟩ := hs
    · obtain ⟨hb, -⟩ := h.under_wf _ y hz hu
      obtain ⟨hT, -, s', h', heq, hsub⟩ := h.below_wf y _ hb
      cases heq
      rw [hM.N] at hsub
      exact Or.inl ⟨y, hu, hyk, hT, hsub⟩
    · obtain ⟨hi, -, s', h', heq, hsub⟩ := h.attach_wf y _ ha
      cases heq
      rw [hM.N] at hsub
      exact Or.inr (Or.inl ⟨y, hyk, hM.inputs ▸ hi, ha, hsub⟩)
    · obtain ⟨hR, -, s', h', heq, hsub⟩ := h.repIn_wf y _ hr
      cases heq
      rw [hM.N] at hsub
      exact Or.inr (Or.inr (Or.inl ⟨y, hyk, hR, hsub⟩))
  by_cases hxk : x.testBit k = true
  · exact strong (h.strong s x hz k hk' hxk)
  · rcases h.contrib s x hz k hk' hs with hst | ⟨y, hyk, hD, hsub, -⟩
    · exact strong hst
    · rw [hM.N] at hsub
      exact Or.inr (Or.inr (Or.inr ⟨y, hyk, by simpa using hxk, hD, hsub⟩))

/-- **The attachment-aware block obligation is sound.** -/
theorem blockA_sound (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes)
    {o : List Atom} (ho : o ∈ blockA I (norm I.N z)) : ∃ x ∈ o, PresA I.N net x := by
  cases z with
  | S s x =>
    simp only [norm, blockA, List.mem_map] at ho
    obtain ⟨K, hK, rfl⟩ := ho
    obtain ⟨hne, hKC⟩ := mem_caseSets hK
    have hcase : ∀ k ∈ K, k < I.N ∧ s.testBit k = true := by
      intro k hk
      have := hKC k hk
      simp only [sCases, List.mem_filter, List.mem_range] at this
      exact this
    have hsrc := fun k hk => case_src_all hM h hz (hcase k hk).1 (hcase k hk).2
    have hnode : ∀ y ∈ net.nodes, norm I.N y ∈ blockObl I s (x % 2 ^ I.N) K →
        ∃ a ∈ ((blockObl I s (x % 2 ^ I.N) K).filter (adm I)).map Atom.node ++
          (I.inputs.filter fun u => K.any (u.testBit ·) && subB I.N u (x % 2 ^ I.N)).map
            (fun u => Atom.att u (.S s (x % 2 ^ I.N))), PresA I.N net a :=
      fun y hy hm => ⟨.node (norm I.N y), List.mem_append_left _
        (List.mem_map.2 ⟨_, mem_filter_adm hM h hy hm, rfl⟩), ⟨y, hy, rfl⟩⟩
    by_cases hA : ∃ k ∈ K, ∃ u, u.testBit k = true ∧ u ∈ I.inputs ∧ net.attach u (.S s x) ∧
        Net.Sub I.N u x
    · obtain ⟨k, hk, u, huk, hi, ha, hsub⟩ := hA
      refine ⟨.att u (.S s (x % 2 ^ I.N)), List.mem_append_right _ ?_, ⟨_, hz, rfl, ha⟩⟩
      simp only [List.mem_map, List.mem_filter, Bool.and_eq_true, List.any_eq_true]
      exact ⟨u, ⟨hi, ⟨k, hk, huk⟩, subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩
    by_cases hR : ∃ k ∈ K, ∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x
    · obtain ⟨k, hk, u, huk, hR, hsub⟩ := hR
      refine hnode _ hR (List.mem_append_left _ (List.mem_append_right _ ?_))
      simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq,
        List.any_eq_true]
      exact ⟨u, ⟨hM.vocab _ (h.vocab _ hR), ⟨h.rep_ne u hR, k, hk, huk⟩,
        subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩
    by_cases hD : ∃ k ∈ K, ∃ u, u.testBit k = true ∧ x.testBit k = false ∧
        Node.D u ∈ net.nodes ∧ Net.Sub I.N u s
    · obtain ⟨k, hk, u, huk, hxk, hD, hsub⟩ := hD
      refine hnode _ hD (List.mem_append_right _ ?_)
      simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq,
        List.any_eq_true, Bool.not_eq_true']
      refine ⟨u, ⟨hM.vocab _ (h.vocab _ hD), ⟨h.dust_ne u hD, k, hk, huk, ?_⟩,
        subB_iff.2 hsub⟩, rfl⟩
      rw [testBit_mod (hcase k hk).1]; exact hxk
    have hU : ∀ k ∈ K, ∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧
        Node.T u ∈ net.nodes ∧ Net.Sub I.N u x := by
      intro k hk
      rcases hsrc k hk with hu | ha | hr | hd
      · exact hu
      · exact absurd ⟨k, hk, ha⟩ hA
      · exact absurd ⟨k, hk, hr⟩ hR
      · exact absurd ⟨k, hk, hd⟩ hD
    obtain ⟨k0, hk0⟩ := List.exists_mem_of_ne_nil _ hne
    obtain ⟨u, hu, -, hT, hsub⟩ := hU k0 hk0
    refine hnode _ hT (List.mem_append_left _ (List.mem_append_left _ ?_))
    simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq,
      List.all_eq_true]
    refine ⟨u, ⟨hM.vocab _ (h.vocab _ hT), ⟨h.torch_ne u hT, fun k hk => ?_⟩,
      subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩
    obtain ⟨u', hu', hbit, -⟩ := hU k hk
    rw [hu] at hu'
    cases hu'
    exact hbit
  | T _ => simp [norm, blockA] at ho
  | D _ => simp [norm, blockA] at ho
  | R _ => simp [norm, blockA] at ho

theorem urA_sound (hM : Matches I P) (h : ClassNet P net) {a : Atom} (ha : PresA I.N net a)
    {o : List Atom} (ho : o ∈ urA I a) : ∃ x ∈ o, PresA I.N net x := by
  cases a with
  | att _ _ => simp [urA] at ho
  | node y =>
    obtain ⟨z, hz, rfl⟩ := ha
    simp only [urA, List.mem_append] at ho
    rcases ho with ho | ho
    · obtain ⟨o₀, h₀, rfl⟩ := List.mem_map.1 ho
      obtain ⟨z', hz', hm⟩ := ur_sound hM h hz h₀
      exact ⟨_, List.mem_map.2 ⟨_, hm, rfl⟩, z', hz', rfl⟩
    · exact blockA_sound hM h hz ho

theorem glA_sound (hM : Matches I P) (h : ClassNet P net) {o : List Atom} (ho : o ∈ glA I) :
    ∃ x ∈ o, PresA I.N net x := by
  simp only [glA, List.mem_append, List.mem_map] at ho
  rcases ho with ⟨o₀, h₀, rfl⟩ | ⟨i, hi, rfl⟩
  · obtain ⟨z, hz, hm⟩ := gl_sound hM h h₀
    exact ⟨_, List.mem_map.2 ⟨_, hm, rfl⟩, z, hz, rfl⟩
  · obtain ⟨⟨y, hy⟩, -⟩ := h.attach_one i (hM.inputs ▸ hi)
    obtain ⟨-, hY, s, hh, rfl, hsub⟩ := h.attach_wf i y hy
    rw [hM.N] at hsub
    refine ⟨.att i (.S s (hh % 2 ^ I.N)), List.mem_flatMap.2 ⟨s, hM.vocab _ (h.vocab _ hY), ?_⟩,
      ⟨_, hY, rfl, hy⟩⟩
    have hss := h.strong_sub s hh hY
    rw [hM.N] at hss
    simp only [List.mem_map, List.mem_filter, Bool.and_eq_true]
    exact ⟨_, ⟨mod_mem_masks _ _, subB_iff.2 (sub_mod_right.2 hsub),
      subB_iff.2 (sub_mod_left.2 hss)⟩, rfl⟩

theorem rkA_sound (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes)
    {o : List Atom} (ho : o ∈ rkA I (.node (norm I.N z))) :
    ∃ z' ∈ net.nodes, Atom.node (norm I.N z') ∈ o ∧ net.rank z' < net.rank z := by
  simp only [rkA] at ho
  obtain ⟨o₀, h₀, rfl⟩ := List.mem_map.1 ho
  obtain ⟨z', hz', hm, hlt⟩ := rk_sound hM h hz h₀
  exact ⟨z', hz', List.mem_map.2 ⟨_, hm, rfl⟩, hlt⟩

/-- **Effectively absent atoms are absent.** -/
theorem effNeg_sound (h : ClassNet P net) {pos neg : List Atom}
    (hpos : ∀ a ∈ pos, PresA I.N net a) (hneg : ∀ a ∈ neg, ¬ PresA I.N net a) {x : Atom}
    (he : effNeg pos neg x = true) : ¬ PresA I.N net x := by
  cases x with
  | node y =>
    simp only [effNeg, decide_eq_true_eq] at he
    exact hneg _ he
  | att i y =>
    simp only [effNeg, Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true] at he
    rcases he with he | ⟨a, ha, hb⟩
    · exact hneg _ he
    · cases a with
      | node _ => simp at hb
      | att j y' =>
        simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at hb
        obtain ⟨rfl, hne⟩ := hb
        rintro ⟨z, hz, rfl, hat⟩
        obtain ⟨z', hz', rfl, hat'⟩ := hpos _ ha
        have hi : j ∈ P.inputs := (h.attach_wf j z hat).1
        have := (h.attach_one j hi).2 _ _ hat hat'
        subst this
        exact hne rfl

/-- **A valid clause has a present member outside `pos`.** -/
theorem valid_sound (hM : Matches I P) (h : ClassNet P net) {pos neg c : List Atom}
    (hpos : ∀ a ∈ pos, PresA I.N net a) (hneg : ∀ a ∈ neg, ¬ PresA I.N net a)
    (hv : valid I pos neg c = true) : ∃ x ∈ c, PresA I.N net x ∧ x ∉ pos := by
  unfold valid at hv
  rcases Bool.or_eq_true_iff.1 hv with hg | hg
  · unfold validGlobal at hg
    obtain ⟨g, hg, hc⟩ := List.any_eq_true.1 hg
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
      Bool.or_eq_true, decide_eq_true_eq] at hc
    obtain ⟨hnp, hin⟩ := hc
    have : ∃ x ∈ g, PresA I.N net x := by
      rcases List.mem_append.1 hg with hg | hg
      · rcases List.mem_append.1 hg with hg | hg
        · exact glA_sound hM h hg
        · obtain ⟨a, ha, hga⟩ := List.mem_flatMap.1 hg
          exact urA_sound hM h (hpos a ha) hga
      · obtain ⟨a, ha, hga⟩ := List.mem_flatMap.1 hg
        cases a with
        | att _ _ => simp [rkA] at hga
        | node y =>
          obtain ⟨z, hz, rfl⟩ := hpos _ ha
          obtain ⟨z', hz', hm, -⟩ := rkA_sound hM h hz hga
          exact ⟨_, hm, z', hz', rfl⟩
    obtain ⟨x, hxg, hp⟩ := this
    rcases hin _ hxg with hn | hc
    · exact absurd hp (effNeg_sound h hpos hneg hn)
    · exact ⟨_, hc, hp, hnp _ hxg⟩
  · unfold validGround at hg
    generalize ground I pos (pos.length + 1) = G at hg
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true,
      List.any_eq_true, List.mem_filter, decide_eq_false_iff_not, Bool.or_eq_true,
      decide_eq_true_eq] at hg
    obtain ⟨hne, hq⟩ := hg
    obtain ⟨a0, ha0⟩ := List.exists_mem_of_ne_nil _ hne
    rw [List.mem_filter] at ha0
    simp only [Bool.not_eq_true', decide_eq_false_iff_not] at ha0
    obtain ⟨o0, ho0, -⟩ := hq a0 ha0
    cases a0 with
    | att _ _ => simp [rkA] at ho0
    | node y0 =>
      obtain ⟨z0, hz0, rfl⟩ := hpos _ ha0.1
      obtain ⟨z, hz, ⟨hzp, hzG⟩, hmin⟩ := exists_min (fun z => net.rank z)
        (fun z => Atom.node (norm I.N z) ∈ pos ∧ Atom.node (norm I.N z) ∉ G) net.nodes
        ⟨z0, hz0, ha0⟩
      obtain ⟨o, ho, hoG, hoc⟩ := hq (.node (norm I.N z)) ⟨hzp, hzG⟩
      obtain ⟨z', hz', hm, hlt⟩ := rkA_sound hM h hz ho
      have hp : PresA I.N net (.node (norm I.N z')) := ⟨z', hz', rfl⟩
      have hout : Atom.node (norm I.N z') ∉ pos := fun hpo =>
        absurd (hmin z' hz' ⟨hpo, hoG _ hm⟩) (Nat.not_le.2 hlt)
      rcases hoc _ hm with (hpo | hn) | hc
      · exact absurd hpo hout
      · exact absurd hp (effNeg_sound h hpos hneg hn)
      · exact ⟨_, hc, hp, hout⟩

/-- Pairwise disjoint clauses with present members outside `pos` give distinct witnesses. -/
theorem witnesses {pos : List Atom} :
    ∀ (cls : List (List Atom)), disjointAll cls = true →
      (∀ c ∈ cls, ∃ x ∈ c, PresA I.N net x ∧ x ∉ pos) →
      ∃ ws : List Atom, ws.length = cls.length ∧ ws.Nodup ∧
        ∀ w ∈ ws, PresA I.N net w ∧ w ∉ pos ∧ ∃ c ∈ cls, w ∈ c
  | [], _, _ => ⟨[], rfl, List.nodup_nil, by simp⟩
  | c :: cs, hd, hw => by
    simp only [disjointAll, Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true',
      decide_eq_false_iff_not] at hd
    obtain ⟨x, hxc, hxp, hxn⟩ := hw c (List.mem_cons_self ..)
    obtain ⟨ws, hl, hn, hws⟩ := witnesses cs hd.2 (fun d hd' => hw d (List.mem_cons_of_mem _ hd'))
    refine ⟨x :: ws, by simp [hl], List.nodup_cons.2 ⟨fun hx => ?_, hn⟩, ?_⟩
    · obtain ⟨-, -, d, hd', hxd⟩ := hws x hx
      exact hd.1 d hd' x hxc hxd
    · intro w hw'
      rcases List.mem_cons.1 hw' with rfl | hw'
      · exact ⟨hxp, hxn, c, List.mem_cons_self .., hxc⟩
      · obtain ⟨a, b, d, hd', hwd⟩ := hws w hw'
        exact ⟨a, b, d, List.mem_cons_of_mem _ hd', hwd⟩

theorem leaf_sound (hM : Matches I P) (h : ClassNet P net) {b : Nat} {pos neg : List Atom}
    {cls : List (List Atom)} (hn : pos.Nodup) (hpos : ∀ a ∈ pos, PresA I.N net a)
    (hneg : ∀ a ∈ neg, ¬ PresA I.N net a) (hl : leafOk I b pos neg cls = true) :
    b ≤ I.inputs.length + cost net := by
  simp only [leafOk, Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true, List.any_eq_true,
    decide_eq_true_eq] at hl
  obtain ⟨hv, hl⟩ := hl
  have hw := fun c hc => valid_sound hM h hpos hneg (hv c hc)
  rcases hl with ⟨c, hc, he⟩ | ⟨⟨hnode, hd⟩, hb⟩
  · obtain ⟨x, hx, -⟩ := hw c hc
    rw [List.isEmpty_iff] at he
    subst he
    cases hx
  · obtain ⟨ws, hlen, hwn, hws⟩ := witnesses cls hd hw
    have hnd : (pos.filter Atom.isNode ++ ws).Nodup := List.nodup_append.2
      ⟨nodup_filter _ hn, hwn, fun a ha b hb hab => by
        subst hab; exact (hws a hb).2.1 (List.mem_filter.1 ha).1⟩
    have hle := length_le_of_preimage (fun z => Atom.node (norm I.N z))
      (pos.filter Atom.isNode ++ ws) net.nodes hnd (fun a ha => by
        have hp : PresA I.N net a ∧ a.isNode = true := by
          rcases List.mem_append.1 ha with ha | ha
          · exact ⟨hpos a (List.mem_filter.1 ha).1, (List.mem_filter.1 ha).2⟩
          · obtain ⟨hp, -, c, hc, hac⟩ := hws a ha
            exact ⟨hp, hnode c hc a hac⟩
        cases a with
        | node y =>
          obtain ⟨z, hz, rfl⟩ := hp.1
          exact ⟨z, hz, rfl⟩
        | att _ _ => simp [Atom.isNode] at hp)
    have := nodes_le_cost net
    simp only [List.length_append] at hle
    omega

theorem check_sound_aux (hM : Matches I P) (h : ClassNet P net) {b : Nat} :
    ∀ (t : Tree) (pos neg : List Atom), pos.Nodup → (∀ a ∈ pos, PresA I.N net a) →
      (∀ a ∈ neg, ¬ PresA I.N net a) → check I b pos neg t = true →
      b ≤ I.inputs.length + cost net
  | .leaf cls, pos, neg, hn, hpos, hneg, hc => leaf_sound hM h hn hpos hneg hc
  | .split x yes no, pos, neg, hn, hpos, hneg, hc => by
    simp only [check, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hc
    obtain ⟨⟨hx, hy⟩, hno⟩ := hc
    by_cases hp : PresA I.N net x
    · refine check_sound_aux hM h yes (x :: pos) neg (List.nodup_cons.2 ⟨hx, hn⟩) ?_ hneg hy
      intro a ha
      rcases List.mem_cons.1 ha with rfl | ha
      · exact hp
      · exact hpos a ha
    · refine check_sound_aux hM h no pos (x :: neg) hn hpos ?_ hno
      intro a ha
      rcases List.mem_cons.1 ha with rfl | ha
      · exact hp
      · exact hneg a ha

/--
**Certificate soundness.** If `checkCert I b t` accepts, every `ClassNet` of a problem
described by `I` has `levers + cost ≥ b`.
-/
theorem check_sound (hM : Matches I P) (h : ClassNet P net) {b : Nat} {t : Tree}
    (hc : checkCert I b t = true) : b ≤ P.inputs.length + cost net := by
  rw [hM.inputs]
  exact check_sound_aux hM h t [] [] List.nodup_nil (by simp) (by simp) hc

/-- The form the projection theorems take (`class_network_bound_sound`,
`phi_class_network_bound_default`): ranks are not even needed. -/
theorem check_bound (hM : Matches I P) {b : Nat} {t : Tree} (hc : checkCert I b t = true) :
    ∀ net, ClassNet P net → (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) →
      b ≤ P.inputs.length + cost net :=
  fun _ h _ => check_sound hM h hc

/-! ## The fast checker (`lake exe geo-cert-check`)

The same checks with shared work: global clauses computed once, obligations looked up in
a table built from the certificate's atom list (falling back to direct computation), and
per leaf the clause list and `ground` computed once instead of once per clause.
`checkFast_eq` shows it returns what `check` returns. -/

/-- Obligation table: `(atom, ranked, unranked)`. -/
abbrev Tbl := List (Atom × List (List Atom) × List (List Atom))

def tblOf (I : Inst) (U : List Atom) : Tbl := U.map fun a => (a, rkA I a, urA I a)

def lk (I : Inst) (tbl : Tbl) (a : Atom) : List (List Atom) × List (List Atom) :=
  match tbl.find? (fun p => p.1 == a) with
  | some p => p.2
  | none => (rkA I a, urA I a)

theorem lk_tblOf (I : Inst) (U : List Atom) (a : Atom) :
    lk I (tblOf I U) a = (rkA I a, urA I a) := by
  unfold lk tblOf
  induction U with
  | nil => rfl
  | cons b U ih =>
    simp only [List.map_cons, List.find?_cons]
    by_cases hb : b = a
    · subst hb; simp
    · have : (b == a) = false := by simpa using hb
      simp only [this]
      exact ih

def groundF (I : Inst) (tbl : Tbl) (pos : List Atom) : Nat → List Atom
  | 0 => []
  | n + 1 =>
    let g := groundF I tbl pos n
    pos.filter fun a => (lk I tbl a).1.all fun o => o.any fun x => decide (x ∈ g)

def leafOkF (I : Inst) (b : Nat) (gl0 : List (List Atom)) (tbl : Tbl) (pos neg : List Atom)
    (cls : List (List Atom)) : Bool :=
  let allCl := gl0 ++ pos.flatMap (fun a => (lk I tbl a).2) ++ pos.flatMap (fun a => (lk I tbl a).1)
  let g := groundF I tbl pos (pos.length + 1)
  let q := pos.filter fun a => !decide (a ∈ g)
  let validC := fun c =>
    (allCl.any fun gc =>
      gc.all (fun x => !decide (x ∈ pos)) && gc.all fun x => effNeg pos neg x || decide (x ∈ c)) ||
    (!q.isEmpty && q.all fun a => (lk I tbl a).1.any fun o =>
      o.all (fun x => !decide (x ∈ g)) &&
        o.all fun x => decide (x ∈ pos) || effNeg pos neg x || decide (x ∈ c))
  cls.all validC &&
    (cls.any List.isEmpty ||
      (cls.all (·.all Atom.isNode) && disjointAll cls &&
        decide (b ≤ I.inputs.length + (pos.filter Atom.isNode).length + cls.length)))

def checkF (I : Inst) (b : Nat) (gl0 : List (List Atom)) (tbl : Tbl) :
    List Atom → List Atom → Tree → Bool
  | pos, neg, .leaf cls => leafOkF I b gl0 tbl pos neg cls
  | pos, neg, .split x yes no =>
    !decide (x ∈ pos) && checkF I b gl0 tbl (x :: pos) neg yes &&
      checkF I b gl0 tbl pos (x :: neg) no

/-- The checker run by the executable; `U` is any atom list (the certificate's table). -/
def checkCertFast (I : Inst) (b : Nat) (U : List Atom) (t : Tree) : Bool :=
  checkF I b (glA I) (tblOf I U) [] [] t

theorem groundF_eq (I : Inst) (U : List Atom) (pos : List Atom) :
    ∀ n, groundF I (tblOf I U) pos n = ground I pos n
  | 0 => rfl
  | n + 1 => by
    simp only [groundF, ground, lk_tblOf, groundF_eq I U pos n]

theorem leafOkF_eq (I : Inst) (U : List Atom) (b : Nat) (pos neg : List Atom)
    (cls : List (List Atom)) :
    leafOkF I b (glA I) (tblOf I U) pos neg cls = leafOk I b pos neg cls := by
  simp only [leafOkF, lk_tblOf, groundF_eq]
  rfl

theorem checkF_eq (I : Inst) (U : List Atom) (b : Nat) :
    ∀ (t : Tree) (pos neg : List Atom),
      checkF I b (glA I) (tblOf I U) pos neg t = check I b pos neg t
  | .leaf cls, pos, neg => leafOkF_eq I U b pos neg cls
  | .split x yes no, pos, neg => by
    simp only [checkF, check, checkF_eq I U b yes, checkF_eq I U b no]

theorem checkCertFast_eq (I : Inst) (b : Nat) (U : List Atom) (t : Tree) :
    checkCertFast I b U t = checkCert I b t := checkF_eq I U b t [] []

/-- **Soundness of the executable's checker.** -/
theorem checkFast_sound (hM : Matches I P) (h : ClassNet P net)
    {b : Nat} {U : List Atom} {t : Tree} (hc : checkCertFast I b U t = true) :
    b ≤ P.inputs.length + cost net :=
  check_sound hM h (by rw [← checkCertFast_eq I b U t]; exact hc)

end Check

end RedstoneFormal.Domain.GeoCert
