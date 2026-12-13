import RedstoneFormal.Domain.GeoProjection

/-!
# Support counting on top of the class-network projection (track G1, `docs/geometric_network_bound.md`)

`phys_projects_to_network` (G0) counts one cell per node, plus one torch cell per
block a torch class powers from below and one repeater cell per repeater target.
Every dust and repeater cell also stands on a block (`Support`), and a block holds
one cell on top. The network counts only one cell (the representative) per block
node, so several dust or repeater units standing on blocks of the same node force
extra blocks.

**Network-level statement.** The *demand* of a network is one unit per dust node and
`nodeCost` units per repeater node (its witness cells). A *support plan* assigns a
block node to every unit (`SuppFit`): for dust `D d` on a block `S s h`, the dust
powers the block (`d ⊆ s`, as `dust_support`) and the block's strong power drives the
dust (`h ⊆ d`, new). The overload of a plan is the number of units beyond the first on
each block node, `overload sup = sup.length - (dedupL sup).length`.

**Theorem (`phys_projects_supported`).** Under the hypotheses of
`phys_projects_to_network`, the projection is a `ClassNet`, it has a support plan, and

  `levers + cost + overload ≤ blocks`.

**Proof.** The witness cells of G0 are distinct. The cells under the dust and repeater
witness cells are distinct solid blocks. Among them, at most one per block node is that
node's representative (a witness cell); the others are new non-air cells, at least
`overload` of them.

The minimum over networks and plans (`class_support_bound_sound`) is what the evaluator
(`spec_search/geo_bound.rs`) computes; for a fixed network the least overload is
`demand - (maximum matching of units to distinct block nodes)`.
-/

namespace RedstoneFormal.Domain.Supp

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj Classical

/-! ## The network-level statement -/

/-- Block node `y` can stand under a demand unit of node `x` (dust: `h ⊆ d ⊆ s`). -/
def SuppFit (N : Nat) (x y : Node) : Prop :=
  ∃ s h, y = .S s h ∧ ∀ d, x = .D d → Sub N d s ∧ Sub N h d

/-- Does a node's cell stand on a block (dust and repeaters)? -/
def onTop : Node → Bool
  | .D _ => true
  | .R _ => true
  | _ => false

/-- One unit per dust node and `nodeCost` units per repeater node. -/
noncomputable def demand (net : Net) : List Node :=
  net.nodes.flatMap fun x => if onTop x then List.replicate (nodeCost net x) x else []

/-- Units beyond the first on each block node. -/
def overload (sup : List Node) : Nat := sup.length - (dedupL sup).length

/-- Pointwise `SuppFit` of two lists of the same length. -/
inductive Fits (N : Nat) : List Node → List Node → Prop
  | nil : Fits N [] []
  | cons {x y : Node} {xs ys : List Node} : SuppFit N x y → Fits N xs ys → Fits N (x :: xs) (y :: ys)

/-- A support plan: a fitting block node of the network under every demand unit. -/
structure SupportPlan (N : Nat) (net : Net) (sup : List Node) : Prop where
  fit : Fits N (demand net) sup
  mem : ∀ y ∈ sup, y ∈ net.nodes

/-! ## List helpers -/

theorem flatMap_congr' {α β : Type} {f g : α → List β} :
    ∀ {l : List α}, (∀ x ∈ l, f x = g x) → l.flatMap f = l.flatMap g
  | [], _ => rfl
  | a :: l, h => by
    rw [List.flatMap_cons, List.flatMap_cons, h a (List.mem_cons_self ..),
      flatMap_congr' (fun x hx => h x (List.mem_cons_of_mem _ hx))]

theorem fits_map {N : Nat} {α : Type} {f : α → Node} {g : α → Node} :
    ∀ {l : List α}, (∀ a ∈ l, SuppFit N (f a) (g a)) → Fits N (l.map f) (l.map g)
  | [], _ => Fits.nil
  | a :: _, h => Fits.cons (h a (List.mem_cons_self ..))
      (fits_map fun x hx => h x (List.mem_cons_of_mem _ hx))

theorem length_filter_split {α : Type} (p : α → Bool) :
    ∀ (l : List α), l.length = (l.filter p).length + (l.filter fun a => !p a).length
  | [] => rfl
  | a :: l => by
    have ih := length_filter_split p l
    simp only [List.filter_cons]
    cases p a <;> simp <;> omega

/-! ## The projection's plan -/

section Count

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {ls : List Pos}
  {merged : Bool}

/-- The block node of a solid cell. -/
def sOf (w : World) (sel : Nat → State) (N : Nat) (c : Pos) : Node :=
  .S (cls w sel N c) (smask w sel N c)

/-- Witness cells that stand on a block. -/
noncomputable def topWit (w : World) (sel : Nat → State) (N : Nat) (cells : List Pos)
    (kf : Pos → Nat) (net : Net) (x : Node) : List Pos :=
  if onTop x then wit w sel N cells kf net x else []

/-- (node, witness cell) pairs of the demand. -/
noncomputable def dpairs (w : World) (sel : Nat → State) (N : Nat) (cells : List Pos)
    (kf : Pos → Nat) (net : Net) : List (Node × Pos) :=
  net.nodes.flatMap fun x => (topWit w sel N cells kf net x).map fun c => (x, c)

theorem step_down_inj {a b : Pos} (h : a.step .down = b.step .down) : a = b := by
  rw [← step_down_up a, ← step_down_up b, h]

/-- Dust on top of a strongly powered block is lit. -/
theorem dust_on_strong {st : State} {i : Pos → Bool} (hs : Settled w st i) {c : Pos}
    (hc : w c = .dust) (hb : w (c.step .down) = .solid)
    (hp : strongPowered w st (c.step .down) = true) : onSt w st c = true := by
  have hd : drivesDust w st c .down = true := by simp [drivesDust, hb, hp]
  have h := hs c
  simp only [cellSettled, hc, beq_iff_eq] at h
  have h15 : dustTarget w st c = 15 := by
    have hany : Dir6.all.any (drivesDust w st c) = true :=
      List.any_eq_true.2 ⟨.down, by simp [Dir6.all], hd⟩
    simp only [dustTarget, hany, ↓reduceIte]
  rw [onSt_dust hc, h, h15]
  decide

/-- **Support counting.** The projection has a support plan whose overload counts new blocks. -/
theorem proj_support_count (hfin : FiniteWorld w cells) (hS : Support w)
    {enc : Nat → Pos → Bool} (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup) (kf : Pos → Nat) :
    ∃ sup, SupportPlan N (proj w sel N cells kf ls merged) sup ∧
      ls.length + cost (proj w sel N cells kf ls merged) + overload sup ≤ blocks w cells := by
  have hnd : (nodesOf w sel N cells).Nodup := nodup_dedupL _
  let net := proj w sel N cells kf ls merged
  let W := wit w sel N cells kf net
  let W' := topWit w sel N cells kf net
  have hok : ∀ x ∈ nodesOf w sel N cells, (W x).Nodup ∧ (∀ c ∈ W x, nodeOf w sel N c = some x) ∧
      (W x).length = nodeCost net x := fun x hx => wit_ok hfin kf hx
  have hok' : ∀ x ∈ nodesOf w sel N cells, (W' x).Nodup ∧ ∀ c ∈ W' x, nodeOf w sel N c = some x := by
    intro x hx
    show (topWit w sel N cells kf net x).Nodup ∧ ∀ c ∈ topWit w sel N cells kf net x, _
    unfold topWit
    split
    · exact ⟨(hok x hx).1, (hok x hx).2.1⟩
    · exact ⟨List.nodup_nil, by simp⟩
  -- The pairs, their cells, the cells below.
  let P := dpairs w sel N cells kf net
  have hP : ∀ p ∈ P, p.1 ∈ nodesOf w sel N cells ∧ onTop p.1 = true ∧
      nodeOf w sel N p.2 = some p.1 := by
    intro p hp
    obtain ⟨x, hx, hpx⟩ := List.mem_flatMap.1 hp
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hpx
    have hc' : c ∈ topWit w sel N cells kf net x := hc
    refine ⟨hx, ?_, (hok' x hx).2 c hc⟩
    unfold topWit at hc'
    split at hc'
    · assumption
    · simp at hc'
  have hPsnd : P.map Prod.snd = (nodesOf w sel N cells).flatMap W' := by
    show (dpairs w sel N cells kf net).map Prod.snd = _
    unfold dpairs
    rw [List.map_flatMap]
    apply flatMap_congr'
    intro x _
    rw [List.map_map]
    exact List.map_id'' (fun _ => rfl) _
  have hPsnd_nd : (P.map Prod.snd).Nodup := by
    rw [hPsnd]
    exact nodup_flatMap_fiber (nodeOf w sel N) W' _ hnd hok'
  -- Every pair's cell is dust or a repeater on a solid block.
  have hcell : ∀ p ∈ P, w (p.2.step .down) = .solid := by
    intro p hp
    obtain ⟨-, htop, hn⟩ := hP p hp
    match hx : p.1, htop with
    | .D d, _ =>
      rw [hx] at hn
      exact isSolid_iff.1 (hS.dust _ (nodeOf_eq_D hn).1)
    | .R r, _ =>
      rw [hx] at hn
      obtain ⟨⟨d, hd⟩, -⟩ := nodeOf_eq_R hn
      exact isSolid_iff.1 (hS.repeater _ d hd)
  let SC := P.map fun p => p.2.step .down
  have hSC_nd : SC.Nodup := by
    have : SC = (P.map Prod.snd).map fun c => c.step .down := by
      show P.map _ = _; rw [List.map_map]; rfl
    rw [this]
    exact nodup_map_on _ (fun a _ b _ h => step_down_inj h) hPsnd_nd
  have hSC_solid : ∀ b ∈ SC, w b = .solid := by
    intro b hb
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hb
    exact hcell p hp
  let sup := SC.map (sOf w sel N)
  -- The plan.
  have hplan : SupportPlan N net sup := by
    have hdem : demand net = P.map Prod.fst := by
      show _ = (dpairs w sel N cells kf net).map Prod.fst
      unfold dpairs demand
      rw [List.map_flatMap]
      apply flatMap_congr'
      intro x hx
      rw [List.map_map]
      show _ = (topWit w sel N cells kf net x).map fun _ => x
      rw [List.map_const']
      unfold topWit
      split
      · congr 1
        exact ((hok x hx).2.2).symm
      · rfl
    refine ⟨?_, ?_⟩
    · rw [hdem]
      have hsupP : sup = P.map fun p => sOf w sel N (p.2.step .down) := by
        show (P.map _).map _ = _
        rw [List.map_map]; rfl
      rw [hsupP]
      apply fits_map
      intro p hp
      have hb := hcell p hp
      refine ⟨_, _, rfl, ?_⟩
      intro d hd
      have hn := (hP p hp).2.2
      rw [hd] at hn
      obtain ⟨hcw, rfl, -⟩ := nodeOf_eq_D hn
      constructor
      · intro j hj hx
        rw [cls_testBit hj, onSt_dust hcw] at hx
        rw [cls_testBit hj, onSt_solid hb]
        exact block_of_dust hb (feeds_dust_down hcw) (by simpa using hx)
      · intro j hj hx
        rw [smask_testBit hj] at hx
        rw [cls_testBit hj]
        exact dust_on_strong (hsel j hj) hcw hb hx
    · intro y hy
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hy
      exact node_mem hfin (nodeOf_solid (hSC_solid b hb))
  -- The new blocks: supports that are not their node's representative.
  let rp : Pos → Pos := fun b => repOf w sel N cells kf (sOf w sel N b)
  let E := SC.filter fun b => !decide (b = rp b)
  let R := SC.filter fun b => decide (b = rp b)
  have hsplit : SC.length = R.length + E.length := length_filter_split _ SC
  have hR : R.length ≤ (dedupL sup).length := by
    have hRnd : (R.map (sOf w sel N)).Nodup := by
      apply nodup_map_on
      · intro a ha b hb hab
        have ha' := of_decide_eq_true (List.mem_filter.1 ha).2
        have hb' := of_decide_eq_true (List.mem_filter.1 hb).2
        rw [ha', hb']
        show repOf w sel N cells kf (sOf w sel N a) = repOf w sel N cells kf (sOf w sel N b)
        rw [hab]
      · exact nodup_filter _ hSC_nd
    have hsub : R.map (sOf w sel N) ⊆ dedupL sup := by
      intro y hy
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hy
      exact mem_dedupL.2 (List.mem_map.2 ⟨b, (List.mem_filter.1 hb).1, rfl⟩)
    have := ClassNetwork.length_le_of_nodup_subset _ _ hRnd hsub
    rw [List.length_map] at this
    exact this
  have hover : overload sup ≤ E.length := by
    unfold overload
    show (SC.map (sOf w sel N)).length - _ ≤ _
    rw [List.length_map]
    omega
  -- The witness cells and the levers, as in `proj_count`.
  let F := (nodesOf w sel N cells).flatMap W
  have hflat : F.Nodup :=
    nodup_flatMap_fiber (nodeOf w sel N) W _ hnd (fun x hx => ⟨(hok x hx).1, (hok x hx).2.1⟩)
  have hLF : (ls ++ F).Nodup := by
    rw [List.nodup_append]
    refine ⟨hln, hflat, ?_⟩
    intro a ha b hb hab
    subst hab
    obtain ⟨x', hx', hax'⟩ := List.mem_flatMap.1 hb
    obtain ⟨sa, hsa⟩ := hll.switch a ha
    have := (hok x' hx').2.1 a hax'
    rw [nodeOf_switch hsa] at this
    cases this
  have hall : (ls ++ F ++ E).Nodup := by
    rw [List.nodup_append]
    refine ⟨hLF, nodup_filter _ hSC_nd, ?_⟩
    intro a ha b hb hab
    subst hab
    have hmem := List.mem_filter.1 hb
    have hsol := hSC_solid a hmem.1
    have hne : a ≠ rp a := by simpa using hmem.2
    rcases List.mem_append.1 ha with ha | ha
    · obtain ⟨sa, hsa⟩ := hll.switch a ha
      rw [hsa] at hsol; cases hsol
    · obtain ⟨x, hx, hax⟩ := List.mem_flatMap.1 ha
      have hn := (hok x hx).2.1 a hax
      rw [nodeOf_solid hsol] at hn
      have hxe : x = sOf w sel N a := (Option.some.inj hn).symm
      subst hxe
      have : W (sOf w sel N a) = [repOf w sel N cells kf (sOf w sel N a)] := by
        show wit w sel N cells kf net (Node.S _ _) = _
        rfl
      rw [this] at hax
      exact hne (List.mem_singleton.1 hax)
  have hsub : ls ++ F ++ E ⊆ cells.filter fun p => w p != .air := by
    intro c hc
    rw [List.mem_filter]
    have hna : w c ≠ .air := by
      rcases List.mem_append.1 hc with hc | hc
      · rcases List.mem_append.1 hc with hc | hc
        · obtain ⟨a, ha⟩ := hll.switch c hc
          rw [ha]; simp
        · obtain ⟨x, hx, hcx⟩ := List.mem_flatMap.1 hc
          exact nodeOf_ne_air ((hok x hx).2.1 c hcx)
      · rw [hSC_solid c (List.mem_filter.1 hc).1]; simp
    exact ⟨Classical.byContradiction fun h => hna (hfin c h), by simpa using hna⟩
  have hlen := ClassNetwork.length_le_of_nodup_subset _ _ hall hsub
  rw [List.length_append, List.length_append, List.length_flatMap] at hlen
  have hmap : (nodesOf w sel N cells).map (fun x => (W x).length) =
      (nodesOf w sel N cells).map (nodeCost net) :=
    List.map_congr_left (fun x hx => (hok x hx).2.2)
  rw [hmap] at hlen
  refine ⟨sup, hplan, ?_⟩
  show ls.length + (List.map (nodeCost net) (nodesOf w sel N cells)).sum + overload sup ≤ _
  unfold blocks
  omega

end Count

/-! ## The theorem -/

section Theorem

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {stage ρ : Pos → Nat}
  {K : Nat} {enc : Nat → Pos → Bool} {ls : List Pos} {merged : Bool}

/--
**Every layout projects to a supported class network.** Under the hypotheses of
`phys_projects_to_network`, the projection is a `ClassNet` with a support plan `sup`, and
the levers, the network cost and the plan's overload are at most the non-air blocks.
-/
theorem phys_projects_supported (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) :
    ClassNet (probOf w sel N ls (outs.map (·.2)) merged vocab)
        (proj w sel N cells (key w stage ρ K) ls merged) ∧
      ∃ sup, SupportPlan N (proj w sel N cells (key w stage ρ K) ls merged) sup ∧
        ls.length + cost (proj w sel N cells (key w stage ρ K) ls merged) + overload sup ≤
          blocks w cells :=
  ⟨(phys_projects_to_network hfin hS hga hsel hll hln hlin hout hvoc hU hW).1,
    proj_support_count hfin hS hsel hll hln _⟩

/-- Rank compression keeps the nodes, hence the demand and every support plan. -/
theorem supportPlan_compress {N : Nat} {net : Net} {sup : List Node}
    (h : SupportPlan N net sup) : SupportPlan N (compress net) sup := by
  have hc : ∀ x, nodeCost (compress net) x = nodeCost net x := by
    intro x; cases x <;> rfl
  have hd : demand (compress net) = demand net := by
    unfold demand
    show List.flatMap _ net.nodes = _
    apply flatMap_congr'
    intro x _
    rw [hc]
  exact ⟨hd ▸ h.fit, h.mem⟩

/--
**The supported class-network bound is a block lower bound.** If every `ClassNet` of the
projected instance with ranks in `1..cost` and every support plan of it give
`levers + cost + overload ≥ L`, the layout has at least `L` blocks. This is the claim the
evaluator `spec_search/geo_bound.rs` checks by enumeration.
-/
theorem class_support_bound_sound (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) {L : Nat}
    (hL : ∀ net sup, ClassNet (probOf w sel N ls (outs.map (·.2)) merged vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → SupportPlan N net sup →
      L ≤ (probOf w sel N ls (outs.map (·.2)) merged vocab).inputs.length + cost net +
        overload sup) :
    L ≤ blocks w cells := by
  obtain ⟨hnet, sup, hplan, hcount⟩ :=
    phys_projects_supported hfin hS hga hsel hll hln hlin hout hvoc hU hW
  obtain ⟨hc, hcost, hrange⟩ := compress_classNet hnet
  have := hL _ sup hc (fun x hx => by rw [hcost]; exact hrange x hx) (supportPlan_compress hplan)
  simp only [probOf, List.length_map] at this
  rw [hcost] at this
  omega

end Theorem

end RedstoneFormal.Domain.Supp
