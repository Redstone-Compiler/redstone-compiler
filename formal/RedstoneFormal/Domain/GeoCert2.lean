import RedstoneFormal.Domain.GeoCertBound
import RedstoneFormal.Domain.GeoTight5AB
import RedstoneFormal.Domain.GeoMergedNet
import RedstoneFormal.Domain.GeoCert2Tight

/-!
# Certificates with survivor leaves (track G-cert2)

`GeoCert.lean` certifies the plain class-network relaxation (`levers + cost ≥ b` for every
`ClassNet`). The XOR2 bounds 16 and 17 of G3–G5b come from theorems about S0 layouts
(`GeoTight*.lean`), not from `ClassNet` alone. This file adds a certificate leaf that
closes a branch by one of those theorems and proves the combined chain
(`docs/geometric_network_bound.md` 14절).

**Rules.** A `Rule` is one of two kinds, read on the abstract nodes of a branch:

* *tight* (`tight = true`, list `L`, required `R`): the G3/G4/G5a theorems say that a layout
  whose projected nodes all lie in `L` and include `R` has `levers + nodes + 1 ≤ blocks`.
  The leaf `sv i cls` closes when `R` is decided present, the decided-present nodes lie in
  `L`, `cls` are valid pairwise disjoint node clauses with members in `L`, and
  `b ≤ levers + |present nodes| + |cls| + 1`. Either all nodes lie in `L` (the theorem) or
  some node outside `L` is one more node (`nodes_count`); both give `b ≤ blocks`.
* *superset* (`tight = false`, required set `R`, value `val`): the G5b theorems say that a
  layout whose projected nodes include `R` has `val ≤ blocks`. The leaf closes when `R` is
  decided present and `b ≤ val`.

**Soundness at the physics level.** The checker is generic; its soundness
`check2_sound` takes the rules' meaning as a hypothesis `RuleHolds` about the one network it
is applied to, with a bound `B`. For XOR2 (`xorRules`) `xorRules_hold` discharges it for the
Φ projection with `B = blocks` from the survivor theorems, and `phi_cert_bound_default'` is
the chain "default Φ solution + accepted certificate ⇒ `b ≤ blocks`".

**Node counts.** Leaves only ever count nodes, so the plain checker is sound with
`levers + |nodes|` in place of `levers + cost` (`check_nodes_sound`). That form also covers
the merged relaxation `ClassNetM` of `GeoMergedNet.lean` (`classNet_widen`: add the
repeater-to-dust edges as `repDust`, nodes unchanged), giving the merged-mode Φ chain
`phi_cert_bound_merged` without `WireRanked`.
-/

namespace RedstoneFormal.Domain.GeoCert2

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain
  RedstoneFormal.Domain.Net RedstoneFormal.Domain.Proj RedstoneFormal.Domain.PhiNet
  RedstoneFormal.Domain.GeoCert RedstoneFormal.Domain.Interf

/-! ## Stronger obligations

Two strengthenings of `GeoCert`'s relaxation, both read on abstract nodes:

* **Ranked block clauses** (always on). `blockA` says a case set of a block is served by an
  attached lever, a torch under it, a facing repeater or a contributing dust. The last three
  are ranked before the block (`under_wf`, `StrongSrc`, `contrib`), so `blockA` is also a
  ranked obligation whose attachment members are unranked.
* **Contributor interference** (`cs = true`, default mode). `ContribStrong` (`GeoInterfere`):
  a weak case of `S(s,h)` comes from a strong source or from a dust `D x` with `h ⊆ x ⊆ s`,
  ranked before the block (`csA`).

A ranked obligation now promises a present member that is an attachment or a node of lower
rank (`rkX_sound`); the grounding clause stays sound because attachments in `pos` are always
grounded (`rkX` of an attachment is empty). -/

/-- `ContribStrong` as one clause per case of a block: a torch or repeater source, a
contributing dust with `h ⊆ x ⊆ s`, or an attached lever. -/
def csA (I : Inst) : Node → List (List Atom)
  | .S s h => (sCases I s).map fun k =>
      (srcs I k h).map Atom.node ++
        (I.vocab.filter fun x => x != 0 && x.testBit k && subB I.N x s && subB I.N h x).map
          (fun x => Atom.node (.D x)) ++
        (I.inputs.filter fun x => x.testBit k && subB I.N x h).map fun x => Atom.att x (.S s h)
  | _ => []

/-- Ranked obligations of the strengthened relaxation. -/
def rkX (I : Inst) (cs : Bool) : Atom → List (List Atom)
  | .node x => rkA I (.node x) ++ blockA I x ++ (if cs then csA I x else [])
  | .att _ _ => []

/-- `GeoCert.ground` with `rkX`. -/
def groundX (I : Inst) (cs : Bool) (pos : List Atom) : Nat → List Atom
  | 0 => []
  | n + 1 =>
    let g := groundX I cs pos n
    pos.filter fun a => (rkX I cs a).all fun o => o.any fun x => decide (x ∈ g)

/-- `GeoCert.valid` with `rkX`: a global, unranked or ranked clause unsatisfied by `pos`, or
the grounding clause. -/
def validX (I : Inst) (cs : Bool) (pos neg c : List Atom) : Bool :=
  (glA I ++ pos.flatMap (urA I) ++ pos.flatMap (rkX I cs)).any (fun g =>
    g.all (fun x => !decide (x ∈ pos)) && g.all fun x => effNeg pos neg x || decide (x ∈ c)) ||
  (let g := groundX I cs pos (pos.length + 1)
   let q := pos.filter fun a => !decide (a ∈ g)
   !q.isEmpty && q.all fun a => (rkX I cs a).any fun o =>
     o.all (fun x => !decide (x ∈ g)) &&
       o.all fun x => decide (x ∈ pos) || effNeg pos neg x || decide (x ∈ c))

section Obl

variable {I : Inst} {P : Problem} {net : Net}

/-- `case_src_all` with ranks. -/
theorem case_src_ranked (hM : Matches I P) (h : ClassNet P net) {s x k : Nat}
    (hz : Node.S s x ∈ net.nodes) (hk : k < I.N) (hs : s.testBit k = true) :
    (∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧ Node.T u ∈ net.nodes ∧
        Net.Sub I.N u x ∧ net.rank (.T u) < net.rank (.S s x)) ∨
      (∃ u, u.testBit k = true ∧ u ∈ I.inputs ∧ net.attach u (.S s x) ∧ Net.Sub I.N u x) ∨
      (∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x ∧
        net.rank (.R u) < net.rank (.S s x)) ∨
      (∃ u, u.testBit k = true ∧ x.testBit k = false ∧ Node.D u ∈ net.nodes ∧
        Net.Sub I.N u s ∧ net.rank (.D u) < net.rank (.S s x)) := by
  have hk' : k < P.N := hM.N ▸ hk
  have strong : StrongSrc net (.S s x) k →
      ((∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧ Node.T u ∈ net.nodes ∧
        Net.Sub I.N u x ∧ net.rank (.T u) < net.rank (.S s x)) ∨
      (∃ u, u.testBit k = true ∧ u ∈ I.inputs ∧ net.attach u (.S s x) ∧ Net.Sub I.N u x) ∨
      (∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x ∧
        net.rank (.R u) < net.rank (.S s x)) ∨
      (∃ u, u.testBit k = true ∧ x.testBit k = false ∧ Node.D u ∈ net.nodes ∧
        Net.Sub I.N u s ∧ net.rank (.D u) < net.rank (.S s x))) := fun hs => by
    obtain ⟨y, hyk, hu | ha | ⟨hr, hlt⟩⟩ := hs
    · obtain ⟨hb, hlt⟩ := h.under_wf _ y hz hu
      obtain ⟨hT, -, s', h', heq, hsub⟩ := h.below_wf y _ hb
      cases heq
      rw [hM.N] at hsub
      exact Or.inl ⟨y, hu, hyk, hT, hsub, hlt⟩
    · obtain ⟨hi, -, s', h', heq, hsub⟩ := h.attach_wf y _ ha
      cases heq
      rw [hM.N] at hsub
      exact Or.inr (Or.inl ⟨y, hyk, hM.inputs ▸ hi, ha, hsub⟩)
    · obtain ⟨hR, -, s', h', heq, hsub⟩ := h.repIn_wf y _ hr
      cases heq
      rw [hM.N] at hsub
      exact Or.inr (Or.inr (Or.inl ⟨y, hyk, hR, hsub, hlt⟩))
  by_cases hxk : x.testBit k = true
  · exact strong (h.strong s x hz k hk' hxk)
  · rcases h.contrib s x hz k hk' hs with hst | ⟨y, hyk, hD, hsub, hlt⟩
    · exact strong hst
    · rw [hM.N] at hsub
      exact Or.inr (Or.inr (Or.inr ⟨y, hyk, by simpa using hxk, hD, hsub, hlt⟩))

/-- The conclusion of a ranked obligation: a present attachment or a lower node. -/
def Ranked (N : Nat) (net : Net) (z : Node) (x : Atom) : Prop :=
  PresA N net x ∧ (x.isNode = false ∨ ∃ z' ∈ net.nodes, x = .node (norm N z') ∧
    net.rank z' < net.rank z)

theorem ranked_node {z z' : Node} (hz' : z' ∈ net.nodes) (hlt : net.rank z' < net.rank z) :
    Ranked I.N net z (.node (norm I.N z')) :=
  ⟨⟨z', hz', rfl⟩, Or.inr ⟨z', hz', rfl, hlt⟩⟩

/-- **The block clause is ranked** (attachments unranked). -/
theorem blockA_ranked (hM : Matches I P) (h : ClassNet P net) {z : Node} (hz : z ∈ net.nodes)
    {o : List Atom} (ho : o ∈ blockA I (norm I.N z)) : ∃ x ∈ o, Ranked I.N net z x := by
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
    have hsrc := fun k hk => case_src_ranked hM h hz (hcase k hk).1 (hcase k hk).2
    have hnode : ∀ y ∈ net.nodes, net.rank y < net.rank (.S s x) →
        norm I.N y ∈ blockObl I s (x % 2 ^ I.N) K →
        ∃ a ∈ ((blockObl I s (x % 2 ^ I.N) K).filter (adm I)).map Atom.node ++
          (I.inputs.filter fun u => K.any (u.testBit ·) && subB I.N u (x % 2 ^ I.N)).map
            (fun u => Atom.att u (.S s (x % 2 ^ I.N))), Ranked I.N net (.S s x) a :=
      fun y hy hlt hm => ⟨.node (norm I.N y), List.mem_append_left _
        (List.mem_map.2 ⟨_, mem_filter_adm hM h hy hm, rfl⟩), ranked_node hy hlt⟩
    by_cases hA : ∃ k ∈ K, ∃ u, u.testBit k = true ∧ u ∈ I.inputs ∧ net.attach u (.S s x) ∧
        Net.Sub I.N u x
    · obtain ⟨k, hk, u, huk, hi, ha, hsub⟩ := hA
      refine ⟨.att u (.S s (x % 2 ^ I.N)), List.mem_append_right _ ?_,
        ⟨⟨_, hz, rfl, ha⟩, Or.inl rfl⟩⟩
      simp only [List.mem_map, List.mem_filter, Bool.and_eq_true, List.any_eq_true]
      exact ⟨u, ⟨hi, ⟨k, hk, huk⟩, subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩
    by_cases hR : ∃ k ∈ K, ∃ u, u.testBit k = true ∧ Node.R u ∈ net.nodes ∧ Net.Sub I.N u x ∧
        net.rank (.R u) < net.rank (.S s x)
    · obtain ⟨k, hk, u, huk, hR, hsub, hlt⟩ := hR
      refine hnode _ hR hlt (List.mem_append_left _ (List.mem_append_right _ ?_))
      simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq,
        List.any_eq_true]
      exact ⟨u, ⟨hM.vocab _ (h.vocab _ hR), ⟨h.rep_ne u hR, k, hk, huk⟩,
        subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩
    by_cases hD : ∃ k ∈ K, ∃ u, u.testBit k = true ∧ x.testBit k = false ∧
        Node.D u ∈ net.nodes ∧ Net.Sub I.N u s ∧ net.rank (.D u) < net.rank (.S s x)
    · obtain ⟨k, hk, u, huk, hxk, hD, hsub, hlt⟩ := hD
      refine hnode _ hD hlt (List.mem_append_right _ ?_)
      simp only [norm, List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq,
        List.any_eq_true, Bool.not_eq_true']
      refine ⟨u, ⟨hM.vocab _ (h.vocab _ hD), ⟨h.dust_ne u hD, k, hk, huk, ?_⟩,
        subB_iff.2 hsub⟩, rfl⟩
      rw [testBit_mod (hcase k hk).1]; exact hxk
    have hU : ∀ k ∈ K, ∃ u, net.under (.S s x) = some u ∧ u.testBit k = true ∧
        Node.T u ∈ net.nodes ∧ Net.Sub I.N u x ∧ net.rank (.T u) < net.rank (.S s x) := by
      intro k hk
      rcases hsrc k hk with hu | ⟨u, a1, a2, a3, a4⟩ | ⟨u, a1, a2, a3, a4⟩ |
          ⟨u, a1, a2, a3, a4, a5⟩
      · exact hu
      · exact absurd ⟨k, hk, u, a1, a2, a3, a4⟩ hA
      · exact absurd ⟨k, hk, u, a1, a2, a3, a4⟩ hR
      · exact absurd ⟨k, hk, u, a1, a2, a3, a4, a5⟩ hD
    obtain ⟨k0, hk0⟩ := List.exists_mem_of_ne_nil _ hne
    obtain ⟨u, hu, -, hT, hsub, hlt⟩ := hU k0 hk0
    refine hnode _ hT hlt (List.mem_append_left _ (List.mem_append_left _ ?_))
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

/-- **The contributor clause is sound** under `ContribStrong`. -/
theorem csA_ranked (hM : Matches I P) (h : ClassNet P net) (hc : ContribStrong P net)
    {z : Node} (hz : z ∈ net.nodes) {o : List Atom} (ho : o ∈ csA I (norm I.N z)) :
    ∃ x ∈ o, Ranked I.N net z x := by
  cases z with
  | S s x =>
    simp only [norm, csA, List.mem_map] at ho
    obtain ⟨k, hk, rfl⟩ := ho
    simp only [sCases, List.mem_filter, List.mem_range] at hk
    have hk' : k < P.N := hM.N ▸ hk.1
    rcases hc s x hz k hk' hk.2 with ⟨y, hyk, hu | ha | ⟨hr, hlt⟩⟩ | ⟨y, hyk, hD, hsub, hhx, hlt⟩
    · obtain ⟨hb, hlt⟩ := h.under_wf _ y hz hu
      obtain ⟨hT, -, s', h', heq, hsub⟩ := h.below_wf y _ hb
      cases heq
      rw [hM.N] at hsub
      refine ⟨.node (.T y), List.mem_append_left _ (List.mem_append_left _ ?_),
        ranked_node (z' := .T y) hT hlt⟩
      simp only [srcs, List.mem_map, List.mem_flatMap, List.mem_filter, Bool.and_eq_true,
        bne_iff_ne, ne_eq]
      exact ⟨.T y, ⟨y, ⟨hM.vocab _ (h.vocab _ hT), ⟨h.torch_ne y hT, hyk⟩,
        subB_iff.2 (sub_mod_right.2 hsub)⟩, by simp⟩, rfl⟩
    · obtain ⟨hi, -, s', h', heq, hsub⟩ := h.attach_wf y _ ha
      cases heq
      rw [hM.N] at hsub
      refine ⟨.att y (.S s (x % 2 ^ I.N)), List.mem_append_right _ ?_,
        ⟨⟨_, hz, rfl, ha⟩, Or.inl rfl⟩⟩
      simp only [List.mem_map, List.mem_filter, Bool.and_eq_true]
      exact ⟨y, ⟨hM.inputs ▸ hi, hyk, subB_iff.2 (sub_mod_right.2 hsub)⟩, rfl⟩
    · obtain ⟨hR, -, s', h', heq, hsub⟩ := h.repIn_wf y _ hr
      cases heq
      rw [hM.N] at hsub
      refine ⟨.node (.R y), List.mem_append_left _ (List.mem_append_left _ ?_),
        ranked_node (z' := .R y) hR hlt⟩
      simp only [srcs, List.mem_map, List.mem_flatMap, List.mem_filter, Bool.and_eq_true,
        bne_iff_ne, ne_eq]
      exact ⟨.R y, ⟨y, ⟨hM.vocab _ (h.vocab _ hR), ⟨h.rep_ne y hR, hyk⟩,
        subB_iff.2 (sub_mod_right.2 hsub)⟩, by simp⟩, rfl⟩
    · rw [hM.N] at hsub hhx
      refine ⟨.node (.D y), List.mem_append_left _ (List.mem_append_right _ ?_),
        ranked_node (z' := .D y) hD hlt⟩
      simp only [List.mem_map, List.mem_filter, Bool.and_eq_true, bne_iff_ne, ne_eq]
      exact ⟨y, ⟨hM.vocab _ (h.vocab _ hD), ⟨⟨⟨h.dust_ne y hD, hyk⟩, subB_iff.2 hsub⟩,
        subB_iff.2 (sub_mod_left.2 hhx)⟩⟩, rfl⟩
  | T _ => simp [norm, csA] at ho
  | D _ => simp [norm, csA] at ho
  | R _ => simp [norm, csA] at ho

/-- **Ranked obligations of the strengthened relaxation are sound.** -/
theorem rkX_sound (hM : Matches I P) (h : ClassNet P net) {cs : Bool}
    (hcs : cs = true → ContribStrong P net) {z : Node} (hz : z ∈ net.nodes) {o : List Atom}
    (ho : o ∈ rkX I cs (.node (norm I.N z))) : ∃ x ∈ o, Ranked I.N net z x := by
  simp only [rkX, List.mem_append] at ho
  rcases ho with (ho | ho) | ho
  · obtain ⟨z', hz', hm, hlt⟩ := rkA_sound hM h hz ho
    exact ⟨_, hm, ranked_node hz' hlt⟩
  · exact blockA_ranked hM h hz ho
  · cases hb : cs
    · rw [hb] at ho; simp at ho
    · rw [hb] at ho
      exact csA_ranked hM h (hcs hb) hz (by simpa using ho)

theorem att_mem_groundX {cs : Bool} {pos : List Atom} {i : Nat} {y : Node}
    (ha : Atom.att i y ∈ pos) (n : Nat) : Atom.att i y ∈ groundX I cs pos (n + 1) := by
  simp only [groundX, List.mem_filter]
  exact ⟨ha, by simp [rkX]⟩

/-- **A valid clause has a present member outside `pos`** (strengthened relaxation). -/
theorem validX_sound (hM : Matches I P) (h : ClassNet P net) {cs : Bool}
    (hcs : cs = true → ContribStrong P net) {pos neg c : List Atom}
    (hpos : ∀ a ∈ pos, PresA I.N net a) (hneg : ∀ a ∈ neg, ¬ PresA I.N net a)
    (hv : validX I cs pos neg c = true) : ∃ x ∈ c, PresA I.N net x ∧ x ∉ pos := by
  unfold validX at hv
  rcases Bool.or_eq_true_iff.1 hv with hg | hg
  · obtain ⟨g, hg, hc⟩ := List.any_eq_true.1 hg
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
        | att _ _ => simp [rkX] at hga
        | node y =>
          obtain ⟨z, hz, rfl⟩ := hpos _ ha
          obtain ⟨x, hx, hp, -⟩ := rkX_sound hM h hcs hz hga
          exact ⟨x, hx, hp⟩
    obtain ⟨x, hxg, hp⟩ := this
    rcases hin _ hxg with hn | hc
    · exact absurd hp (effNeg_sound h hpos hneg hn)
    · exact ⟨_, hc, hp, hnp _ hxg⟩
  · have hattG : ∀ i y, Atom.att i y ∈ pos → Atom.att i y ∈ groundX I cs pos (pos.length + 1) :=
      fun i y ha => att_mem_groundX ha _
    simp only at hg
    generalize groundX I cs pos (pos.length + 1) = G at hg hattG
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true,
      List.any_eq_true, List.mem_filter, decide_eq_false_iff_not, Bool.or_eq_true,
      decide_eq_true_eq] at hg
    obtain ⟨hne, hq⟩ := hg
    obtain ⟨a0, ha0⟩ := List.exists_mem_of_ne_nil _ hne
    rw [List.mem_filter] at ha0
    simp only [Bool.not_eq_true', decide_eq_false_iff_not] at ha0
    obtain ⟨o0, ho0, -⟩ := hq a0 ha0
    cases a0 with
    | att _ _ => simp [rkX] at ho0
    | node y0 =>
      obtain ⟨z0, hz0, rfl⟩ := hpos _ ha0.1
      obtain ⟨z, hz, ⟨hzp, hzG⟩, hmin⟩ := exists_min (fun z => net.rank z)
        (fun z => Atom.node (norm I.N z) ∈ pos ∧ Atom.node (norm I.N z) ∉ G) net.nodes
        ⟨z0, hz0, ha0⟩
      obtain ⟨o, ho, hoG, hoc⟩ := hq (.node (norm I.N z)) ⟨hzp, hzG⟩
      obtain ⟨x, hxo, hp, hr⟩ := rkX_sound hM h hcs hz ho
      have hout : x ∉ pos := by
        intro hxp
        rcases hr with hr | ⟨z', hz', rfl, hlt⟩
        · cases x with
          | att i y => exact hoG _ hxo (hattG i y hxp)
          | node _ => simp [Atom.isNode] at hr
        · exact absurd (hmin z' hz' ⟨hxp, hoG _ hxo⟩) (Nat.not_le.2 hlt)
      rcases hoc _ hxo with (hpo | hn) | hc
      · exact absurd hpo hout
      · exact absurd hp (effNeg_sound h hpos hneg hn)
      · exact ⟨_, hc, hp, hout⟩

end Obl

/-! ## Rules and the checker -/

/-- A survivor rule (see the module docstring). -/
structure Rule where
  tight : Bool
  L : List Node
  R : List Node
  val : Nat
  deriving Repr

/-- A certificate tree with survivor leaves. -/
inductive Tree2 where
  | leaf (cls : List (List Atom))
  | sv (i : Nat) (cls : List (List Atom))
  | split (x : Atom) (yes no : Tree2)

/-- An atom inside `L` (attachments are never inside). -/
def inL (L : List Node) : Atom → Bool
  | .node x => decide (x ∈ L)
  | .att _ _ => false

/-- A clause-validity test `V pos neg c` (`GeoCert.valid` or `validX`). -/
abbrev VTest := List Atom → List Atom → List Atom → Bool

/-- A plain leaf over `V` (`GeoCert.leafOk` is the case `V = valid I`). -/
def leafOkV (V : VTest) (I : Inst) (b : Nat) (pos neg : List Atom) (cls : List (List Atom)) :
    Bool :=
  cls.all (V pos neg) &&
    (cls.any List.isEmpty ||
      (cls.all (·.all Atom.isNode) && disjointAll cls &&
        decide (b ≤ I.inputs.length + (pos.filter Atom.isNode).length + cls.length)))

/-- A survivor leaf with rule `r`. -/
def svLeafV (V : VTest) (I : Inst) (b : Nat) (r : Rule) (pos neg : List Atom)
    (cls : List (List Atom)) : Bool :=
  r.R.all (fun x => decide (Atom.node x ∈ pos)) &&
    if r.tight then
      pos.all (fun a => !a.isNode || inL r.L a) && cls.all (V pos neg) &&
        cls.all (·.all (inL r.L)) && disjointAll cls &&
        decide (b ≤ I.inputs.length + (pos.filter Atom.isNode).length + cls.length + 1)
    else decide (b ≤ r.val)

def svOkV (V : VTest) (I : Inst) (b : Nat) (rules : List Rule) (pos neg : List Atom) (i : Nat)
    (cls : List (List Atom)) : Bool :=
  match rules[i]? with
  | some r => svLeafV V I b r pos neg cls
  | none => false

def checkV (V : VTest) (I : Inst) (b : Nat) (rules : List Rule) :
    List Atom → List Atom → Tree2 → Bool
  | pos, neg, .leaf cls => leafOkV V I b pos neg cls
  | pos, neg, .sv i cls => svOkV V I b rules pos neg i cls
  | pos, neg, .split x yes no =>
    !decide (x ∈ pos) && checkV V I b rules (x :: pos) neg yes &&
      checkV V I b rules pos (x :: neg) no

/-- **The certificate check from the root**: strengthened relaxation (`cs` switches the
contributor clauses), survivor leaves from `rules`. -/
def checkCert2 (I : Inst) (cs : Bool) (b : Nat) (rules : List Rule) (t : Tree2) : Bool :=
  checkV (validX I cs) I b rules [] [] t

/-! ## Soundness -/

section Sound

variable {I : Inst} {P : Problem} {net : Net}

/-- What a rule says about a network, relative to a bound `B` (blocks, at the physics level). -/
def RuleHolds (N inputs : Nat) (net : Net) (B : Nat) (r : Rule) : Prop :=
  (r.tight = true → (∀ z ∈ net.nodes, norm N z ∈ r.L) →
      (∀ x ∈ r.R, PresA N net (.node x)) → inputs + net.nodes.length + 1 ≤ B) ∧
    (r.tight = false → (∀ x ∈ r.R, PresA N net (.node x)) → r.val ≤ B)

/-- A sound validity test: a valid clause has a present member outside `pos`. -/
def VSound (N : Nat) (net : Net) (V : VTest) : Prop :=
  ∀ pos neg c, (∀ a ∈ pos, PresA N net a) → (∀ a ∈ neg, ¬ PresA N net a) →
    V pos neg c = true → ∃ x ∈ c, PresA N net x ∧ x ∉ pos

theorem vsound_valid (hM : Matches I P) (h : ClassNet P net) : VSound I.N net (valid I) :=
  fun _ _ _ hpos hneg hv => valid_sound hM h hpos hneg hv

theorem vsound_validX (hM : Matches I P) (h : ClassNet P net) {cs : Bool}
    (hcs : cs = true → ContribStrong P net) : VSound I.N net (validX I cs) :=
  fun _ _ _ hpos hneg hv => validX_sound hM h hcs hpos hneg hv

/-- Present distinct node atoms are no more than the nodes. -/
theorem atoms_le_nodes {A : List Atom} (hn : A.Nodup) (hp : ∀ a ∈ A, PresA I.N net a)
    (hnode : ∀ a ∈ A, a.isNode = true) : A.length ≤ net.nodes.length :=
  length_le_of_preimage (fun z => Atom.node (norm I.N z)) A net.nodes hn fun a ha => by
    have := hnode a ha
    cases a with
    | node y =>
      obtain ⟨z, hz, rfl⟩ := hp _ ha
      exact ⟨z, hz, rfl⟩
    | att _ _ => simp [Atom.isNode] at this

/-- `leaf_sound` with the node count in place of the cost. -/
theorem leafV_sound {V : VTest} (hV : VSound I.N net V) {b : Nat} {pos neg : List Atom}
    {cls : List (List Atom)} (hn : pos.Nodup) (hpos : ∀ a ∈ pos, PresA I.N net a)
    (hneg : ∀ a ∈ neg, ¬ PresA I.N net a) (hl : leafOkV V I b pos neg cls = true) :
    b ≤ I.inputs.length + net.nodes.length := by
  simp only [leafOkV, Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true, List.any_eq_true,
    decide_eq_true_eq] at hl
  obtain ⟨hv, hl⟩ := hl
  have hw := fun c hc => hV pos neg c hpos hneg (hv c hc)
  rcases hl with ⟨c, hc, he⟩ | ⟨⟨hnode, hd⟩, hb⟩
  · obtain ⟨x, hx, -⟩ := hw c hc
    rw [List.isEmpty_iff] at he
    subst he
    cases hx
  · obtain ⟨ws, hlen, hwn, hws⟩ := witnesses cls hd hw
    have hnd : (pos.filter Atom.isNode ++ ws).Nodup := List.nodup_append.2
      ⟨nodup_filter _ hn, hwn, fun a ha b hb hab => by
        subst hab; exact (hws a hb).2.1 (List.mem_filter.1 ha).1⟩
    have hle := atoms_le_nodes (I := I) (net := net) hnd
      (fun a ha => by
        rcases List.mem_append.1 ha with ha | ha
        · exact hpos a (List.mem_filter.1 ha).1
        · exact (hws a ha).1)
      (fun a ha => by
        rcases List.mem_append.1 ha with ha | ha
        · exact (List.mem_filter.1 ha).2
        · obtain ⟨-, -, c, hc, hac⟩ := hws a ha
          exact hnode c hc a hac)
    simp only [List.length_append] at hle
    omega

/-- `GeoCert.leafOk` in node-count form. -/
theorem leaf_nodes_sound (hM : Matches I P) (h : ClassNet P net) {b : Nat} {pos neg : List Atom}
    {cls : List (List Atom)} (hn : pos.Nodup) (hpos : ∀ a ∈ pos, PresA I.N net a)
    (hneg : ∀ a ∈ neg, ¬ PresA I.N net a) (hl : leafOk I b pos neg cls = true) :
    b ≤ I.inputs.length + net.nodes.length :=
  leafV_sound (vsound_valid hM h) hn hpos hneg hl

/-- **A survivor leaf is sound** when its rule holds for the network. -/
theorem svLeafV_sound {V : VTest} (hV : VSound I.N net V) {b B : Nat} {r : Rule}
    (hB : I.inputs.length + net.nodes.length ≤ B) (hr : RuleHolds I.N I.inputs.length net B r)
    {pos neg : List Atom} {cls : List (List Atom)} (hn : pos.Nodup)
    (hpos : ∀ a ∈ pos, PresA I.N net a) (hneg : ∀ a ∈ neg, ¬ PresA I.N net a)
    (hl : svLeafV V I b r pos neg cls = true) : b ≤ B := by
  unfold svLeafV at hl
  rw [Bool.and_eq_true] at hl
  obtain ⟨hR, hl⟩ := hl
  have hRp : ∀ x ∈ r.R, PresA I.N net (.node x) := by
    intro x hx
    rw [List.all_eq_true] at hR
    exact hpos _ (of_decide_eq_true (hR x hx))
  cases ht : r.tight with
  | false =>
    rw [ht] at hl
    simp only [Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hl
    exact Nat.le_trans hl (hr.2 ht hRp)
  | true =>
    rw [ht] at hl
    simp only [↓reduceIte, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hl
    obtain ⟨⟨⟨⟨hpL, hv⟩, hcL⟩, hd⟩, hb⟩ := hl
    have hw := fun c hc => hV pos neg c hpos hneg (hv c hc)
    obtain ⟨ws, hlen, hwn, hws⟩ := witnesses cls hd hw
    have hwsL : ∀ a ∈ ws, inL r.L a = true := fun a ha => by
      obtain ⟨-, -, c, hc, hac⟩ := hws a ha
      exact hcL c hc a hac
    have hposL : ∀ a ∈ pos.filter Atom.isNode, inL r.L a = true := fun a ha => by
      have h1 := hpL a (List.mem_filter.1 ha).1
      rw [(List.mem_filter.1 ha).2] at h1
      simpa using h1
    have hnd : (pos.filter Atom.isNode ++ ws).Nodup := List.nodup_append.2
      ⟨nodup_filter _ hn, hwn, fun a ha b hb hab => by
        subst hab; exact (hws a hb).2.1 (List.mem_filter.1 ha).1⟩
    have hAp : ∀ a ∈ pos.filter Atom.isNode ++ ws, PresA I.N net a := fun a ha => by
      rcases List.mem_append.1 ha with ha | ha
      · exact hpos a (List.mem_filter.1 ha).1
      · exact (hws a ha).1
    have hAL : ∀ a ∈ pos.filter Atom.isNode ++ ws, inL r.L a = true := fun a ha => by
      rcases List.mem_append.1 ha with ha | ha
      · exact hposL a ha
      · exact hwsL a ha
    have hAn : ∀ a ∈ pos.filter Atom.isNode ++ ws, a.isNode = true := fun a ha => by
      have := hAL a ha
      cases a with
      | node _ => rfl
      | att _ _ => simp [inL] at this
    have hle := atoms_le_nodes (I := I) (net := net) hnd hAp hAn
    simp only [List.length_append] at hle
    by_cases hall : ∀ z ∈ net.nodes, norm I.N z ∈ r.L
    · have := hr.1 ht hall hRp
      omega
    · simp only [Classical.not_forall] at hall
      obtain ⟨z, hz, hzL⟩ := hall
      have hnd' : (pos.filter Atom.isNode ++ ws ++ [Atom.node (norm I.N z)]).Nodup :=
        List.nodup_append.2 ⟨hnd, List.nodup_cons.2 ⟨by simp, List.nodup_nil⟩,
          fun a ha b hb hab => by
            rw [List.mem_singleton] at hb
            subst hb; subst hab
            have := hAL _ ha
            simp [inL] at this
            exact hzL this⟩
      have hle' := atoms_le_nodes (I := I) (net := net) hnd'
        (fun a ha => by
          rcases List.mem_append.1 ha with ha | ha
          · exact hAp a ha
          · rw [List.mem_singleton] at ha; subst ha; exact ⟨z, hz, rfl⟩)
        (fun a ha => by
          rcases List.mem_append.1 ha with ha | ha
          · exact hAn a ha
          · rw [List.mem_singleton] at ha; subst ha; rfl)
      simp only [List.length_append, List.length_singleton] at hle'
      omega

theorem checkV_sound_aux {V : VTest} (hV : VSound I.N net V) {b B : Nat} {rules : List Rule}
    (hB : I.inputs.length + net.nodes.length ≤ B)
    (hr : ∀ r ∈ rules, RuleHolds I.N I.inputs.length net B r) :
    ∀ (t : Tree2) (pos neg : List Atom), pos.Nodup → (∀ a ∈ pos, PresA I.N net a) →
      (∀ a ∈ neg, ¬ PresA I.N net a) → checkV V I b rules pos neg t = true → b ≤ B
  | .leaf cls, pos, neg, hn, hpos, hneg, hc =>
    Nat.le_trans (leafV_sound hV hn hpos hneg hc) hB
  | .sv i cls, pos, neg, hn, hpos, hneg, hc => by
    simp only [checkV, svOkV] at hc
    split at hc
    · rename_i r hri
      exact svLeafV_sound hV hB (hr r (List.mem_of_getElem? hri)) hn hpos hneg hc
    · cases hc
  | .split x yes no, pos, neg, hn, hpos, hneg, hc => by
    simp only [checkV, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hc
    obtain ⟨⟨hx, hy⟩, hno⟩ := hc
    by_cases hp : PresA I.N net x
    · refine checkV_sound_aux hV hB hr yes (x :: pos) neg (List.nodup_cons.2 ⟨hx, hn⟩) ?_
        hneg hy
      intro a ha
      rcases List.mem_cons.1 ha with rfl | ha
      · exact hp
      · exact hpos a ha
    · refine checkV_sound_aux hV hB hr no pos (x :: neg) hn hpos ?_ hno
      intro a ha
      rcases List.mem_cons.1 ha with rfl | ha
      · exact hp
      · exact hneg a ha

/--
**Soundness of certificates with survivor leaves.** If `checkCert2 I cs b rules t` accepts,
`ClassNet P net` holds (and `ContribStrong P net` when `cs`), `levers + nodes ≤ B`, and
every rule holds for `net` with bound `B`, then `b ≤ B`.
-/
theorem check2_sound (hM : Matches I P) (h : ClassNet P net) {cs : Bool}
    (hcs : cs = true → ContribStrong P net) {b B : Nat} {rules : List Rule}
    {t : Tree2} (hB : I.inputs.length + net.nodes.length ≤ B)
    (hr : ∀ r ∈ rules, RuleHolds I.N I.inputs.length net B r)
    (hc : checkCert2 I cs b rules t = true) : b ≤ B :=
  checkV_sound_aux (vsound_validX hM h hcs) hB hr t [] [] List.nodup_nil (by simp) (by simp) hc

/-- A tree without survivor leaves. -/
def Tree.lift : Tree → Tree2
  | .leaf cls => .leaf cls
  | .split x y n => .split x (Tree.lift y) (Tree.lift n)

theorem checkV_lift (I : Inst) (b : Nat) (rules : List Rule) :
    ∀ (t : Tree) (pos neg : List Atom),
      checkV (valid I) I b rules pos neg (Tree.lift t) = check I b pos neg t
  | .leaf _, _, _ => rfl
  | .split x y n, pos, neg => by
    simp only [Tree.lift, checkV, check, checkV_lift I b rules y, checkV_lift I b rules n]

/-- **The plain checker in node-count form**: an accepted `geo-cert/1` tree gives
`b ≤ levers + nodes` (no cost multiplicities are used). -/
theorem check_nodes_sound (hM : Matches I P) (h : ClassNet P net) {b : Nat} {t : Tree}
    (hc : checkCert I b t = true) : b ≤ I.inputs.length + net.nodes.length :=
  checkV_sound_aux (rules := []) (vsound_valid hM h) (Nat.le_refl _) (by simp) (Tree.lift t) [] []
    List.nodup_nil (by simp) (by simp) (by rw [checkV_lift]; exact hc)

/-! ### The fast checker (`lake exe geo-cert2-check`)

Plain leaves share the clause list and grounding (`leafOkFX`), with obligations looked up in
a table built from the certificate's atom list; survivor leaves use `svOkV` directly.
`checkCert2Fast_eq` shows it returns what `checkCert2` returns. -/

/-- Obligation table: `(atom, ranked, unranked)`. -/
def tblX (I : Inst) (cs : Bool) (U : List Atom) : Tbl := U.map fun a => (a, rkX I cs a, urA I a)

def lkX (I : Inst) (cs : Bool) (tbl : Tbl) (a : Atom) : List (List Atom) × List (List Atom) :=
  match tbl.find? (fun p => p.1 == a) with
  | some p => p.2
  | none => (rkX I cs a, urA I a)

theorem lkX_tblX (I : Inst) (cs : Bool) (U : List Atom) (a : Atom) :
    lkX I cs (tblX I cs U) a = (rkX I cs a, urA I a) := by
  unfold lkX tblX
  induction U with
  | nil => rfl
  | cons b U ih =>
    simp only [List.map_cons, List.find?_cons]
    by_cases hb : b = a
    · subst hb; simp
    · have : (b == a) = false := by simpa using hb
      simp only [this]
      exact ih

def groundFX (I : Inst) (cs : Bool) (tbl : Tbl) (pos : List Atom) : Nat → List Atom
  | 0 => []
  | n + 1 =>
    let g := groundFX I cs tbl pos n
    pos.filter fun a => (lkX I cs tbl a).1.all fun o => o.any fun x => decide (x ∈ g)

def leafOkFX (I : Inst) (cs : Bool) (b : Nat) (gl0 : List (List Atom)) (tbl : Tbl)
    (pos neg : List Atom) (cls : List (List Atom)) : Bool :=
  let allCl := gl0 ++ pos.flatMap (fun a => (lkX I cs tbl a).2) ++
    pos.flatMap (fun a => (lkX I cs tbl a).1)
  let g := groundFX I cs tbl pos (pos.length + 1)
  let q := pos.filter fun a => !decide (a ∈ g)
  let validC := fun c =>
    (allCl.any fun gc =>
      gc.all (fun x => !decide (x ∈ pos)) && gc.all fun x => effNeg pos neg x || decide (x ∈ c)) ||
    (!q.isEmpty && q.all fun a => (lkX I cs tbl a).1.any fun o =>
      o.all (fun x => !decide (x ∈ g)) &&
        o.all fun x => decide (x ∈ pos) || effNeg pos neg x || decide (x ∈ c))
  cls.all validC &&
    (cls.any List.isEmpty ||
      (cls.all (·.all Atom.isNode) && disjointAll cls &&
        decide (b ≤ I.inputs.length + (pos.filter Atom.isNode).length + cls.length)))

def checkFX (I : Inst) (cs : Bool) (b : Nat) (rules : List Rule) (gl0 : List (List Atom))
    (tbl : Tbl) : List Atom → List Atom → Tree2 → Bool
  | pos, neg, .leaf cls => leafOkFX I cs b gl0 tbl pos neg cls
  | pos, neg, .sv i cls => svOkV (validX I cs) I b rules pos neg i cls
  | pos, neg, .split x yes no =>
    !decide (x ∈ pos) && checkFX I cs b rules gl0 tbl (x :: pos) neg yes &&
      checkFX I cs b rules gl0 tbl pos (x :: neg) no

/-- The checker run by the executable; `U` is any atom list (the certificate's table). -/
def checkCert2Fast (I : Inst) (cs : Bool) (b : Nat) (rules : List Rule) (U : List Atom)
    (t : Tree2) : Bool :=
  checkFX I cs b rules (glA I) (tblX I cs U) [] [] t

theorem groundFX_eq (I : Inst) (cs : Bool) (U : List Atom) (pos : List Atom) :
    ∀ n, groundFX I cs (tblX I cs U) pos n = groundX I cs pos n
  | 0 => rfl
  | n + 1 => by
    simp only [groundFX, groundX, lkX_tblX, groundFX_eq I cs U pos n]

theorem leafOkFX_eq (I : Inst) (cs : Bool) (U : List Atom) (b : Nat) (pos neg : List Atom)
    (cls : List (List Atom)) :
    leafOkFX I cs b (glA I) (tblX I cs U) pos neg cls = leafOkV (validX I cs) I b pos neg cls := by
  simp only [leafOkFX, lkX_tblX, groundFX_eq]
  rfl

theorem checkFX_eq (I : Inst) (cs : Bool) (U : List Atom) (b : Nat) (rules : List Rule) :
    ∀ (t : Tree2) (pos neg : List Atom),
      checkFX I cs b rules (glA I) (tblX I cs U) pos neg t = checkV (validX I cs) I b rules pos neg t
  | .leaf cls, pos, neg => leafOkFX_eq I cs U b pos neg cls
  | .sv _ _, _, _ => rfl
  | .split x yes no, pos, neg => by
    simp only [checkFX, checkV, checkFX_eq I cs U b rules yes, checkFX_eq I cs U b rules no]

theorem checkCert2Fast_eq (I : Inst) (cs : Bool) (b : Nat) (rules : List Rule) (U : List Atom)
    (t : Tree2) : checkCert2Fast I cs b rules U t = checkCert2 I cs b rules t :=
  checkFX_eq I cs U b rules t [] []

end Sound

/-! ## The XOR2 rules -/

/-- The XOR2 (`a = 0xa`, `b = 0xc`) rules, in the order of `geo_cert.rs::xor_rules`:
six tight rules (G3 `xorNodes`, G4 `xorNodesC`/`xorNodesDa`/`xorNodesDc`, G5a
`xorNodesC5`/`xorNodesC3`), then for `r ∈ {2, 4}`, `o ∈ {D(6), R(6)}` the G5b sets
`xorB r o`, its input mirror and `xorA r o` with value 17, and last the G-cert2 tight rule
`TightBB.xorNodesBB` (requires `S(13,13)`, `D(10)`). -/
def xorRules : List Rule :=
  [⟨true, Tight.xorNodes, [.S 13 13, .S 11 11], 0⟩,
    ⟨true, Tight4.xorNodesC, [.S 13 13, .S 11 11], 0⟩,
    ⟨true, Tight4.xorNodesDa, [.S 13 13, .S 11 11, .D 10], 0⟩,
    ⟨true, Tight4.xorNodesDc, [.S 13 13, .S 11 11, .D 12], 0⟩,
    ⟨true, Tight5R.xorNodesC5, [.S 13 13, .S 11 11], 0⟩,
    ⟨true, Tight5R.xorNodesC3, [.S 13 13, .S 11 11], 0⟩] ++
  ([2, 4].flatMap fun r => [Node.D 6, Node.R 6].flatMap fun o =>
    [⟨false, [], Tight5.xorB r o, 17⟩, ⟨false, [], (Tight5.xorB r o).map Tight4.swNode, 17⟩,
      ⟨false, [], Tight5.xorA r o, 17⟩]) ++
  [⟨true, TightBB.xorNodesBB, [.S 13 13, .D 10], 0⟩]

section Xor

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos}

/-- Projected block nodes have strong masks below `2 ^ N`, so `norm` fixes them. -/
theorem norm_nodesOf (hfin : FiniteWorld w cells) {x : Node} (hx : x ∈ nodesOf w sel N cells) :
    norm N x = x := by
  obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hx
  cases x with
  | S s h =>
    obtain ⟨-, -, rfl⟩ := nodeOf_eq_S hc
    simp only [norm, smask]
    rw [Nat.mod_eq_of_lt (toMask_lt _ _)]
  | T _ => rfl
  | D _ => rfl
  | R _ => rfl

theorem presA_proj (hfin : FiniteWorld w cells) {kf : Pos → Nat} {ls : List Pos} {m : Bool}
    {x : Node} : PresA N (proj w sel N cells kf ls m) (.node x) ↔ x ∈ nodesOf w sel N cells := by
  constructor
  · rintro ⟨z, hz, rfl⟩
    rw [norm_nodesOf hfin hz]; exact hz
  · intro hx
    exact ⟨x, hx, norm_nodesOf hfin hx⟩

variable {pw : Nat → Pos → Bool} {cfg : OrderConfig} {J : Justification Pos}

/--
**The XOR2 rules hold for the Φ projection with `B = blocks`.** Each rule is one of the
G3–G5b default-Φ theorems (`phi_xor2_survivor_bound`, `phi_xorC_bound`, `phi_xorDa_bound`,
`phi_xorDc_bound`, `phi_xorC5_bound`, `phi_xorC3_bound`, `phi_xorB_set_bound`,
`phi_xorBc_set_bound`, `phi_xorA_set_bound'`, `TightBB.phi_xorBB_bound`).
-/
theorem xorRules_hold (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw) {la lb : Pos}
    (hll : LeverList w [la, lb]) (hln : [la, lb].Nodup)
    (hcla : toMask (fun k => pw k la) 4 = 10) (hclb : toMask (fun k => pw k lb) 4 = 12)
    (kf : Pos → Nat) (m : Bool) :
    ∀ r ∈ xorRules, RuleHolds 4 2 (proj w (phiSel w pw) 4 cells kf [la, lb] m) (blocks w cells) r := by
  have hP : ∀ x, PresA 4 (proj w (phiSel w pw) 4 cells kf [la, lb] m) (.node x) ↔
      x ∈ nodesOf w (phiSel w pw) 4 cells := fun x => presA_proj hfin
  have hL : ∀ L : List Node, (∀ z ∈ (proj w (phiSel w pw) 4 cells kf [la, lb] m).nodes,
      norm 4 z ∈ L) → ∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ L := fun L h x hx => by
    have := h x hx
    rwa [norm_nodesOf hfin hx] at this
  have tight : ∀ (L R : List Node),
      ((∀ x ∈ nodesOf w (phiSel w pw) 4 cells, x ∈ L) → (∀ x ∈ R, x ∈ nodesOf w (phiSel w pw) 4 cells) →
        [la, lb].length + (nodesOf w (phiSel w pw) 4 cells).length + 1 ≤ blocks w cells) →
      RuleHolds 4 2 (proj w (phiSel w pw) 4 cells kf [la, lb] m) (blocks w cells) ⟨true, L, R, 0⟩ :=
    fun L R H => ⟨fun _ hall hR => H (hL L hall) (fun x hx => (hP x).1 (hR x hx)),
      fun h => by simp at h⟩
  have sup : ∀ (R : List Node),
      ((∀ x ∈ R, x ∈ nodesOf w (phiSel w pw) 4 cells) → 17 ≤ blocks w cells) →
      RuleHolds 4 2 (proj w (phiSel w pw) 4 cells kf [la, lb] m) (blocks w cells) ⟨false, [], R, 17⟩ :=
    fun R H => ⟨fun h => by simp at h, fun _ hR => H (fun x hx => (hP x).1 (hR x hx))⟩
  intro r hr
  unfold xorRules at hr
  rcases List.mem_append.1 hr with hr | hr
  rotate_left
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    subst hr
    exact tight _ _ fun hn hR => TightBB.phi_xorBB_bound hfin hS hΦ hgiven h15 hll hln
      hcla hclb hn (hR _ (by simp)) (hR _ (by simp))
  simp only [List.mem_append, List.mem_cons, List.mem_flatMap, List.not_mem_nil,
    or_false] at hr
  rcases hr with (rfl | rfl | rfl | rfl | rfl | rfl) | ⟨r', hr', o, ho, hro⟩
  · exact tight _ _ fun hn hR => Tight.phi_xor2_survivor_bound hfin hS hΦ hgiven h15 hll hln
      hcla hclb hn (hR _ (by simp)) (hR _ (by simp))
  · exact tight _ _ fun hn hR => Tight4.phi_xorC_bound hfin hS hΦ hgiven h15 hll hln
      hcla hclb hn (hR _ (by simp)) (hR _ (by simp))
  · exact tight _ _ fun hn hR => Tight4.phi_xorDa_bound hfin hS hΦ hgiven h15 hll hln
      hcla hclb hn (hR _ (by simp)) (hR _ (by simp)) (hR _ (by simp))
  · exact tight _ _ fun hn hR => Tight4.phi_xorDc_bound hfin hS hΦ hgiven h15 hll hln
      hcla hclb hn (hR _ (by simp)) (hR _ (by simp)) (hR _ (by simp))
  · exact tight _ _ fun hn hR => Tight5R.phi_xorC5_bound hfin hS hΦ hgiven h15 hll hln
      hcla hclb hn (hR _ (by simp)) (hR _ (by simp))
  · exact tight _ _ fun hn hR => Tight5R.phi_xorC3_bound hfin hS hΦ hgiven h15 hll hln
      hcla hclb hn (hR _ (by simp)) (hR _ (by simp))
  · have hr2 : r' = 2 ∨ r' = 4 := by simpa using hr'
    have ho2 : o = .D 6 ∨ o = .R 6 := by simpa using ho
    rcases hro with rfl | rfl | rfl
    · exact sup _ fun hm => Tight5.phi_xorB_set_bound hr2 ho2 hfin hS hΦ hgiven h15 hll hln
        hcla hclb hm
    · exact sup _ fun hm => Tight5.phi_xorBc_set_bound hr2 ho2 hfin hS hΦ hgiven h15 hll hln
        hcla hclb hm
    · exact sup _ fun hm => Tight5.phi_xorA_set_bound' hr2 ho2 hfin hS hΦ hgiven h15 hll hln
        hcla hclb hm

/--
**Φ → projection → certificate with survivor leaves (default mode, XOR2).** Every
default-mode Φ solution of an instance with four cases and levers of classes `0xa`, `0xc`
has at least `b` blocks when `checkCert2 I cs b xorRules t` accepts (either `cs`: the
projection satisfies `ContribStrong` by `proj_contribStrong` and `wireRanked_of_phi_default`).
Hypotheses: those of `phi_cert_bound_default` with `N = 4` and `I.inputs = [10, 12]`.
-/
theorem phi_cert_bound_default' {stage : Pos → Nat} {ls : List Pos}
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < 4 → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) 4 = o.2)
    {I : Inst} (hvoc : ∀ c, w c ≠ .air → toMask (fun k => pw k c) 4 ∈ I.vocab)
    (hN : 4 = I.N) (hin : ls.map (cls w (phiSel w pw) 4) = I.inputs) (hI : I.inputs = [10, 12])
    (hout' : outs.map (·.2) = I.outputs) (hm : I.merged = false)
    {cs : Bool} {b : Nat} {t : Tree2} (hc : checkCert2 I cs b xorRules t = true) :
    b ≤ blocks w cells := by
  obtain ⟨hnet, hcount⟩ := phi_projects_to_network_default (vocab := (· ∈ I.vocab)) hfin hS hΦ
    hgiven hrank h15 hga hll hln hlin hout hvoc
  have hCS := proj_contribStrong hfin hga
    (fun k _ => phiSel_settled hS modeOK_formula (phiSA_of_eager hΦ hgiven) h15 k)
    (wireRanked_of_phi_default hS hΦ hgiven hrank h15 4) hnet
  have hM : Matches I (probOf w (phiSel w pw) 4 ls (outs.map (·.2)) false (· ∈ I.vocab)) :=
    ⟨hN, hin, hout', hm.symm, fun _ h => h⟩
  have hSA := phiSA_of_eager hΦ hgiven
  have hcls := cls_phiSel hS modeOK_formula hSA h15 (air_off hΦ) 4
  have hlen := congrArg List.length hin
  rw [List.length_map, hI] at hlen
  rcases ls with _ | ⟨la, _ | ⟨lb, _ | ⟨lc, ls⟩⟩⟩
  · simp at hlen
  · simp at hlen
  · rw [hI] at hin
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hin
    rw [hcls, hcls] at hin
    refine check2_sound hM hnet (fun _ => hCS) (B := blocks w cells) ?_ ?_ hc
    · have := nodes_le_cost (proj w (phiSel w pw) 4 cells (key w stage J.rank (cfg.rankLevels + 1))
        [la, lb] false)
      rw [hI]
      simp only [List.length_cons, List.length_nil] at hcount ⊢
      omega
    · rw [← hN, hI]
      exact xorRules_hold hfin hS hΦ hgiven h15 hll hln hin.1 hin.2 _ _
  · simp at hlen

end Xor

/-! ## The merged chain without `WireRanked` -/

section Merged

open RedstoneFormal.Domain.MergedNet

variable {I : Inst} {P : Problem} {net : Net}

/-- `net` with merged-mode repeater-to-dust sources (`RepSrcM`) added as `repDust` edges. -/
def widen (P : Problem) (net : Net) : Net :=
  { net with repDust := fun r d => net.repDust r d ∨
      (P.merged = true ∧ Node.R r ∈ net.nodes ∧ Node.D d ∈ net.nodes ∧ Sub P.N r d ∧
        net.rank (.R r) < net.rank (.D d)) }

/-- **A relaxed merged network is a `ClassNet` after widening** (same nodes). -/
theorem classNet_widen (h : ClassNetM P net) : ClassNet P (widen P net) where
  nodup := h.nodup
  vocab := h.vocab
  torch_ne := h.torch_ne
  dust_ne := h.dust_ne
  rep_ne := h.rep_ne
  strong_sub := h.strong_sub
  torch := h.torch
  below_wf := h.below_wf
  attach_wf := h.attach_wf
  repIn_wf := h.repIn_wf
  attach_one := h.attach_one
  under_wf := h.under_wf
  strong := h.strong
  contrib := h.contrib
  dust_support := h.dust_support
  repDust_wf := fun r d hrd => by
    rcases hrd with hrd | ⟨hm, hR, hD, hsub, hlt⟩
    · exact h.repDust_wf r d hrd
    · exact ⟨hR, hD, by simp [hm, hsub], hlt⟩
  dust := fun d hd k hk hb hdef => by
    rcases h.dust d hd k hk hb hdef with ⟨x, hx, hif, hsrc⟩ | ⟨hm, x, hx, hsub, hR, hlt⟩
    · refine ⟨x, hx, hif, ?_⟩
      rcases hsrc with h1 | h1 | h1 | h1 | h1
      · exact Or.inl h1
      · exact Or.inr (Or.inl h1)
      · exact Or.inr (Or.inr (Or.inl (Or.inl h1)))
      · exact Or.inr (Or.inr (Or.inr (Or.inl h1)))
      · exact Or.inr (Or.inr (Or.inr (Or.inr h1)))
    · exact ⟨x, hx, by simp [hm, hsub], Or.inr (Or.inr (Or.inl
        (Or.inr ⟨hm, hR, hd, hsub, hlt⟩)))⟩
  rep := h.rep
  rep_support := h.rep_support
  outputs := h.outputs

/-- **The plain certificate is sound for `ClassNetM`** (node-count form). -/
theorem check_sound_m (hM : Matches I P) (h : ClassNetM P net) {b : Nat} {t : Tree}
    (hc : checkCert I b t = true) : b ≤ I.inputs.length + net.nodes.length :=
  check_nodes_sound (net := widen P net) hM (classNet_widen h) hc

variable {w : World} {pw : Nat → Pos → Bool} {cfg : OrderConfig} {J : Justification Pos}
  {cells : List Pos} {stage : Pos → Nat} {N : Nat} {ls : List Pos}

/--
**Φ → projection → certificate (merged mode).** Every merged-mode Φ solution has at least
`b` blocks when a certificate for its instance is accepted. Hypotheses: those of
`phi_class_network_bound_merged` (G1 in merged mode and the instance shape); neither
`DustUniform` nor `WireRanked` is assumed.
-/
theorem phi_cert_bound_merged (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {I : Inst} (hvoc : ∀ c, w c ≠ .air → toMask (fun k => pw k c) N ∈ I.vocab)
    (hN : N = I.N) (hin : ls.map (cls w (phiSel w pw) N) = I.inputs)
    (hout' : outs.map (·.2) = I.outputs) (hm : I.merged = true)
    {b : Nat} {t : Tree} (hc : checkCert I b t = true) :
    b ≤ blocks w cells := by
  obtain ⟨hnet, hcount⟩ := phi_projects_to_merged_network (vocab := (· ∈ I.vocab)) hfin hS hΦ
    hgiven h15 hga hll hln hlin hout hvoc
  have hM : Matches I (probOf w (phiSel w pw) N ls (outs.map (·.2)) true (· ∈ I.vocab)) :=
    ⟨hN, hin, hout', hm.symm, fun _ h => h⟩
  have := check_sound_m hM hnet hc
  have hle := nodes_le_cost (proj w (phiSel w pw) N cells (key w stage (mρ w) 2) ls true)
  rw [← hM.inputs] at this
  simp only [probOf, List.length_map] at this
  omega

/--
**Merged mode with the strengthened checker** (stated with `cs = false` and no survivor
rules). Same hypotheses as `phi_cert_bound_merged`. Note: `cs = false` is a choice of this
statement, not a necessity. `ContribStrong` holds for the merged projection without `WireRanked`
(`MergedNet.proj_contribStrong_m`), and `Spec.spec_certIv_bound` uses `cs = true` in merged mode
(`docs/spec_relations.md` 8.1).
-/
theorem phi_cert2_bound_merged (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.mergedDust cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {I : Inst} (hvoc : ∀ c, w c ≠ .air → toMask (fun k => pw k c) N ∈ I.vocab)
    (hN : N = I.N) (hin : ls.map (cls w (phiSel w pw) N) = I.inputs)
    (hout' : outs.map (·.2) = I.outputs) (hm : I.merged = true)
    {b : Nat} {t : Tree2} (hc : checkCert2 I false b [] t = true) :
    b ≤ blocks w cells := by
  obtain ⟨hnet, hcount⟩ := phi_projects_to_merged_network (vocab := (· ∈ I.vocab)) hfin hS hΦ
    hgiven h15 hga hll hln hlin hout hvoc
  have hM : Matches I (probOf w (phiSel w pw) N ls (outs.map (·.2)) true (· ∈ I.vocab)) :=
    ⟨hN, hin, hout', hm.symm, fun _ h => h⟩
  have hle := nodes_le_cost (proj w (phiSel w pw) N cells (key w stage (mρ w) 2) ls true)
  have hl : I.inputs.length = ls.length := by rw [← hin, List.length_map]
  exact check2_sound (net := widen _ _) hM (classNet_widen hnet) (fun h => by cases h)
    (B := blocks w cells) (by simp only [widen]; omega) (by simp) hc

end Merged

end RedstoneFormal.Domain.GeoCert2
