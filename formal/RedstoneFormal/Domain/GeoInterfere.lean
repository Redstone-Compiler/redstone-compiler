import RedstoneFormal.Domain.GeoLocal
import RedstoneFormal.Domain.GeoPhiBridge

/-!
# Neighbour interference as network constraints (track G2, `docs/geometric_network_bound.md` 8절)

G1 (`GeoSupport.lean`) counted support blocks and added nothing on the measured
instances. The local facts of `GeoLocal.lean` say why least networks are still too
small: cells that a network edge puts side by side also power each other. This file
turns two such facts into network-level constraints, proves that every layout's
projection satisfies them, and states the strengthened bound.

**Contributor interference (`contribStrong`).** A block weakly powered by dust has
that dust next to it (on top, or pointing into it). Dust next to a strongly powered
block is lit (`dust_lit_of_strong_adj`). So the contributing dust's class contains the
block's strong mask: in `ClassNet.contrib` the dust `D x` of a block `S s h` must have
`h ⊆ x`, not only `x ⊆ s`. The network then needs a different dust node (often one
that does not exist at the budget).

**Torch support interference (`torch_under_not_dust_top`).** A lit torch standing under
a solid block powers that block strongly. If the torch hangs on the wall of block `z`
and dust lies on top of `z`, the dust is beside the powered block, hence lit, hence
`z` is powered and the torch is off: a contradiction. A floor torch occupies the top
of `z` itself. So the support of a torch that stands under a block never has dust on
top. Counted per block node, a node that carries dust units and the support of such a
torch needs one cell more (`TorchPlan`, `torch_support_count`).

The main theorems are `class_interference_bound_sound` (physics with the two Φ
hypotheses of G0) and `phi_interference_bound_default` (default-mode Φ, no extra
hypotheses).
-/

namespace RedstoneFormal.Domain.Interf

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Supp RedstoneFormal.Domain.Local Classical

/-! ## Local facts -/

section Local

variable {w : World}

/-- Dust that feeds a block lies next to it (on top of it or beside it). -/
theorem feeds_dust_solid_adj {e b : Pos} (h : feeds w e b .dust .solid = true) :
    ∃ d : Dir6, b = e.step d := by
  simp only [feeds, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, List.any_eq_true] at h
  rcases h.2 with h | ⟨d, -, h⟩
  · exact ⟨.down, h⟩
  · exact ⟨d.toDir6, h.1.1⟩

/-- Dust feeding a block shows (at least) the block's strong mask. -/
theorem smask_sub_cls_of_feeds {sel : Nat → State} {N : Nat} {enc : Nat → Pos → Bool}
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) {e b : Pos} (he : w e = .dust)
    (hb : w b = .solid) (hf : feeds w e b .dust .solid = true) :
    Sub N (smask w sel N b) (cls w sel N e) := by
  intro j hj hx
  rw [smask_testBit hj] at hx
  rw [cls_testBit hj]
  obtain ⟨d, rfl⟩ := feeds_dust_solid_adj hf
  exact dust_lit_of_strong_adj (hsel j hj) he d hb hx

theorem wall_up_back (q : Pos) (e : Dir4) :
    ((q.step e.toDir6).step .up).step e.opposite.toDir6 = q.step .up := by
  obtain ⟨x, y, z⟩ := q
  cases e <;> simp [Pos.step, Dir4.toDir6, Dir4.opposite] <;> omega

/--
**A torch under a block never hangs on a dust-topped block.** In a settled state, a lit
torch `q` with a solid block above it cannot have dust on top of its support.
-/
theorem torch_under_not_dust_top {st : State} {i : Pos → Bool} (hs : Settled w st i)
    {q : Pos} {a : Attach} (hq : w q = .torch a) (hy : w (q.step .up) = .solid)
    (hz : w (q.step a.dir) = .solid) (hd : w ((q.step a.dir).step .up) = .dust)
    (hlit : st.lit q = true) : False := by
  cases a with
  | floor =>
    have : (q.step Attach.floor.dir).step .up = q := step_down_up q
    rw [this, hq] at hd
    cases hd
  | wall e =>
    -- The block above the torch is strongly powered.
    have hstrong : strongPowered w st (q.step .up) = true := by
      have hdn : (q.step .up).step .down = q := by
        obtain ⟨x, y, z⟩ := q; simp [Pos.step]
      simp [strongPowered, hy, hdn, hq, Block.isTorch, hlit, Block.isSolid]
    -- The dust on the support is beside it, hence lit.
    have hback : ((q.step (Attach.wall e).dir).step .up).step e.opposite.toDir6 = q.step .up :=
      wall_up_back q e
    have hon := dust_lit_of_strong_adj hs hd e.opposite.toDir6
      (by rw [hback]; exact hy) (by rw [hback]; exact hstrong)
    rw [onSt_dust hd] at hon
    -- So the support is powered and the torch is off.
    have hpow : blockPowered w st (q.step (Attach.wall e).dir) = true := by
      have : dustPowered w st (q.step (Attach.wall e).dir) = true := by
        simp only [dustPowered, hz, Block.isSolid, Bool.true_and, Bool.or_eq_true]
        exact Or.inl (by simpa [hd, Block.isDust] using hon)
      simp [blockPowered, this]
    have := torch_unlit_of_support_powered hs hq hpow
    rw [hlit] at this
    cases this

end Local

/-! ## Contributor interference as a network constraint -/

/-- Weak cases of a block come from dust that also shows the block's strong mask. -/
def ContribStrong (P : Problem) (net : Net) : Prop :=
  ∀ s h, Node.S s h ∈ net.nodes → ∀ k, k < P.N → s.testBit k = true →
    StrongSrc net (.S s h) k ∨
      ∃ x, x.testBit k = true ∧ Node.D x ∈ net.nodes ∧ Sub P.N x s ∧ Sub P.N h x ∧
        net.rank (.D x) < net.rank (.S s h)

section Proj

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {stage ρ : Pos → Nat}
  {K : Nat} {enc : Nat → Pos → Bool} {ls : List Pos} {merged : Bool}

/-- The projection satisfies `ContribStrong`. -/
theorem proj_contribStrong (hfin : FiniteWorld w cells) (hga : GateAcyclic w stage)
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hW : WireRanked w sel N ρ K merged) {outs : List Nat} {vocab : Nat → Prop}
    (hnet : ClassNet (probOf w sel N ls outs merged vocab)
      (proj w sel N cells (key w stage ρ K) ls merged)) :
    ContribStrong (probOf w sel N ls outs merged vocab)
      (proj w sel N cells (key w stage ρ K) ls merged) := by
  intro s h hy k hk hs
  change k < N at hk
  have hy' : Node.S s h ∈ nodesOf w sel N cells := hy
  obtain ⟨hbn, -⟩ := rep_spec (kf := key w stage ρ K) hfin hy'
  obtain ⟨hb, hsb, hhb⟩ := nodeOf_eq_S hbn
  by_cases hst : strongPowered w (sel k) (repOf w sel N cells (key w stage ρ K) (.S s h)) = true
  · left
    apply hnet.strong s h hy k hk
    rw [hhb, smask_testBit hk]; exact hst
  · right
    have hbp : blockPowered w (sel k) (repOf w sel N cells (key w stage ρ K) (.S s h)) = true := by
      rw [hsb, cls_testBit hk, onSt_solid hb] at hs; exact hs
    obtain ⟨e, hfeed, hlev, hρe⟩ := hW.weak _ k hb hk hbp (Bool.eq_false_iff.2 hst)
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
    · show key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.D (cls w sel N e))) <
        key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.S s h))
      refine Nat.lt_of_le_of_lt (rank_le hfin hen) ?_
      exact key_lt_wire hW.bound (hga.1 _ _ _ _ hfeed).1 (by simp [he, isWire])
        (by simp [hb, isWire]) hρe

end Proj

/-- Rank compression keeps strong sources. -/
theorem strongSrc_compress {P : Problem} {net : Net} (h : ClassNet P net) {y : Node} {k : Nat}
    (hs : StrongSrc net y k) : StrongSrc (compress net) y k := by
  obtain ⟨x, hx, hu | ha | ⟨hr, hlt⟩⟩ := hs
  · exact ⟨x, hx, Or.inl hu⟩
  · exact ⟨x, hx, Or.inr (Or.inl ha)⟩
  · exact ⟨x, hx, Or.inr (Or.inr ⟨hr, crank_lt net (h.repIn_wf _ _ hr).1 hlt⟩)⟩

/-- Rank compression keeps `ContribStrong`. -/
theorem contribStrong_compress {P : Problem} {net : Net} (h : ClassNet P net)
    (hc : ContribStrong P net) : ContribStrong P (compress net) := by
  intro s hh hy k hk hs
  rcases hc s hh hy k hk hs with hs' | ⟨x, hx, hd, hsub, hsub', hlt⟩
  · exact Or.inl (strongSrc_compress h hs')
  · exact Or.inr ⟨x, hx, hd, hsub, hsub', crank_lt net hd hlt⟩


/-! ## Torch support interference as a count -/

/-- Torch class `t` is a node that stands under a block node (a `below` edge). -/
def IsUnder (net : Net) (t : Nat) : Prop :=
  Node.T t ∈ net.nodes ∧ ∃ y ∈ net.nodes, net.below t y

/-- A torch plan: a support block node of the complement class for every torch class that
stands under a block node. -/
def TorchPlan (N : Nat) (net : Net) (ts : Nat → Node) : Prop :=
  ∀ t, IsUnder net t → ∃ s h, ts t = .S s h ∧ Compl N t s ∧ Node.S s h ∈ net.nodes

/-- A support plan puts a repeater unit on block node `y`. -/
def RepOn (net : Net) (sup : List Node) (y : Node) : Prop :=
  ∃ r, (Node.R r, y) ∈ (demand net).zip sup

/-- Block nodes of the plan with dust units only that also carry the support of a torch
under a block: each needs a cell beyond the overload. -/
noncomputable def clashNodes (net : Net) (sup : List Node) (ts : Nat → Node) : List Node :=
  (dedupL sup).filter fun y => decide (¬ RepOn net sup y ∧ ∃ t, IsUnder net t ∧ ts t = y)

/-- The torch-support interference term. -/
noncomputable def clash (net : Net) (sup : List Node) (ts : Nat → Node) : Nat :=
  (clashNodes net sup ts).length

theorem zip_map_map {α β γ : Type} (f : α → β) (g : α → γ) :
    ∀ (l : List α), (l.map f).zip (l.map g) = l.map fun a => (f a, g a)
  | [] => rfl
  | a :: l => by simp [zip_map_map f g l]

theorem nodup_of_map {α β : Type} (f : α → β) : ∀ {l : List α}, (l.map f).Nodup → l.Nodup
  | [], _ => List.nodup_nil
  | a :: l, h => by
    rw [List.map_cons, List.nodup_cons] at h
    exact List.nodup_cons.2 ⟨fun ha => h.1 (List.mem_map.2 ⟨a, ha, rfl⟩), nodup_of_map f h.2⟩

theorem length_dedupL_le {α : Type} [DecidableEq α] : ∀ (l : List α), (dedupL l).length ≤ l.length
  | [] => by simp [dedupL]
  | a :: l => by
    have := length_dedupL_le l
    simp only [dedupL]
    split <;> simp <;> omega

section Count

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {ls : List Pos}
  {merged : Bool}

/-- The canonical support cells: the cells under the dust and repeater witness cells. -/
noncomputable def supCells (w : World) (sel : Nat → State) (N : Nat) (cells : List Pos)
    (kf : Pos → Nat) (net : Net) : List Pos :=
  (dpairs w sel N cells kf net).map fun p => p.2.step .down

/-- The canonical support plan (as in `proj_support_count`). -/
noncomputable def supOf (w : World) (sel : Nat → State) (N : Nat) (cells : List Pos)
    (kf : Pos → Nat) (net : Net) : List Node :=
  (supCells w sel N cells kf net).map (sOf w sel N)

theorem dpairs_spec (hfin : FiniteWorld w cells) (kf : Pos → Nat) {net : Net}
    (hnet : net = proj w sel N cells kf ls merged) {p : Node × Pos}
    (hp : p ∈ dpairs w sel N cells kf net) :
    p.1 ∈ nodesOf w sel N cells ∧ onTop p.1 = true ∧ nodeOf w sel N p.2 = some p.1 := by
  subst hnet
  obtain ⟨x, hx, hpx⟩ := List.mem_flatMap.1 hp
  obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hpx
  have hok := wit_ok (merged := merged) (ls := ls) hfin kf hx
  unfold topWit at hc
  split at hc
  · next htop => exact ⟨hx, htop, hok.2.1 c hc⟩
  · simp at hc

theorem demand_eq_dpairs (hfin : FiniteWorld w cells) (kf : Pos → Nat) :
    demand (proj w sel N cells kf ls merged) =
      (dpairs w sel N cells kf (proj w sel N cells kf ls merged)).map Prod.fst := by
  unfold dpairs demand
  rw [List.map_flatMap]
  apply flatMap_congr'
  intro x hx
  rw [List.map_map]
  show _ = (topWit w sel N cells kf _ x).map fun _ => x
  rw [List.map_const']
  unfold topWit
  split
  · congr 1
    exact ((wit_ok (merged := merged) (ls := ls) hfin kf hx).2.2).symm
  · rfl

theorem dpairs_solid (hfin : FiniteWorld w cells) (hS : Support w) (kf : Pos → Nat)
    {p : Node × Pos} (hp : p ∈ dpairs w sel N cells kf (proj w sel N cells kf ls merged)) :
    w (p.2.step .down) = .solid := by
  obtain ⟨-, htop, hn⟩ := dpairs_spec hfin kf rfl hp
  match hx : p.1, htop with
  | .D d, _ =>
    rw [hx] at hn
    exact isSolid_iff.1 (hS.dust _ (nodeOf_eq_D hn).1)
  | .R r, _ =>
    rw [hx] at hn
    obtain ⟨⟨d, hd⟩, -⟩ := nodeOf_eq_R hn
    exact isSolid_iff.1 (hS.repeater _ d hd)

/--
**Support counting with extra cells.** Solid cells `Z` that are not canonical support
cells and belong to distinct nodes of the canonical plan add to the G1 count.
-/
theorem proj_support_extra (hfin : FiniteWorld w cells) (hS : Support w)
    {enc : Nat → Pos → Bool} (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup) (kf : Pos → Nat) {Z : List Pos}
    (hZs : ∀ z ∈ Z, w z = .solid)
    (hZsc : ∀ z ∈ Z, z ∉ supCells w sel N cells kf (proj w sel N cells kf ls merged))
    (hZn : (Z.map (sOf w sel N)).Nodup)
    (hZin : ∀ z ∈ Z, sOf w sel N z ∈ supOf w sel N cells kf (proj w sel N cells kf ls merged)) :
    SupportPlan N (proj w sel N cells kf ls merged)
        (supOf w sel N cells kf (proj w sel N cells kf ls merged)) ∧
      ls.length + cost (proj w sel N cells kf ls merged) +
        overload (supOf w sel N cells kf (proj w sel N cells kf ls merged)) + Z.length ≤
          blocks w cells := by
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
  let P := dpairs w sel N cells kf net
  have hP : ∀ p ∈ P, p.1 ∈ nodesOf w sel N cells ∧ onTop p.1 = true ∧
      nodeOf w sel N p.2 = some p.1 := fun p hp => dpairs_spec hfin kf rfl hp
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
  have hcell : ∀ p ∈ P, w (p.2.step .down) = .solid := fun p hp => dpairs_solid hfin hS kf hp
  let SC := supCells w sel N cells kf net
  have hSC_nd : SC.Nodup := by
    have : SC = (P.map Prod.snd).map fun c => c.step .down := by
      show P.map _ = _; rw [List.map_map]; rfl
    rw [this]
    exact nodup_map_on _ (fun a _ b _ h => step_down_inj h) hPsnd_nd
  have hSC_solid : ∀ b ∈ SC, w b = .solid := by
    intro b hb
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hb
    exact hcell p hp
  let sup := supOf w sel N cells kf net
  -- The plan.
  have hplan : SupportPlan N net sup := by
    have hdem : demand net = P.map Prod.fst := demand_eq_dpairs hfin kf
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
  -- Representatives, new support blocks, and the extra cells.
  let rp : Pos → Pos := fun b => repOf w sel N cells kf (sOf w sel N b)
  let E := SC.filter fun b => !decide (b = rp b)
  let R := SC.filter fun b => decide (b = rp b)
  let Z1 := Z.filter fun b => !decide (b = rp b)
  let Z0 := Z.filter fun b => decide (b = rp b)
  have hsplit : SC.length = R.length + E.length := length_filter_split _ SC
  have hZsplit : Z.length = Z0.length + Z1.length := length_filter_split _ Z
  have hZnd : Z.Nodup := nodup_of_map _ hZn
  have hRZ : R.length + Z0.length ≤ (dedupL sup).length := by
    have hRnd : (R.map (sOf w sel N)).Nodup := by
      apply nodup_map_on
      · intro a ha b hb hab
        have ha' := of_decide_eq_true (List.mem_filter.1 ha).2
        have hb' := of_decide_eq_true (List.mem_filter.1 hb).2
        rw [ha', hb']
        show repOf w sel N cells kf (sOf w sel N a) = repOf w sel N cells kf (sOf w sel N b)
        rw [hab]
      · exact nodup_filter _ hSC_nd
    have hZ0nd : (Z0.map (sOf w sel N)).Nodup :=
      List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) hZn
    have hall : ((R ++ Z0).map (sOf w sel N)).Nodup := by
      rw [List.map_append, List.nodup_append]
      refine ⟨hRnd, hZ0nd, ?_⟩
      intro a ha b hb hab
      subst hab
      obtain ⟨r, hr, rfl⟩ := List.mem_map.1 ha
      obtain ⟨z, hz, hzr⟩ := List.mem_map.1 hb
      have hr' := of_decide_eq_true (List.mem_filter.1 hr).2
      have hz' := of_decide_eq_true (List.mem_filter.1 hz).2
      have : r = z := by
        rw [hr', hz']
        show repOf w sel N cells kf (sOf w sel N r) = repOf w sel N cells kf (sOf w sel N z)
        rw [hzr]
      exact hZsc z (List.mem_filter.1 hz).1 (this ▸ (List.mem_filter.1 hr).1)
    have hsub : (R ++ Z0).map (sOf w sel N) ⊆ dedupL sup := by
      intro y hy
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hy
      rcases List.mem_append.1 hb with hb | hb
      · exact mem_dedupL.2 (List.mem_map.2 ⟨b, (List.mem_filter.1 hb).1, rfl⟩)
      · exact mem_dedupL.2 (hZin b (List.mem_filter.1 hb).1)
    have := ClassNetwork.length_le_of_nodup_subset _ _ hall hsub
    rw [List.length_map, List.length_append] at this
    exact this
  have hdd : (dedupL sup).length ≤ sup.length := length_dedupL_le sup
  have hover : overload sup + Z0.length ≤ E.length := by
    unfold overload
    show (SC.map (sOf w sel N)).length - _ + _ ≤ _
    have : sup.length = SC.length := List.length_map _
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
  -- A solid cell of `ls ++ F` is its node's representative.
  have hLFrep : ∀ a ∈ ls ++ F, w a = .solid → a = rp a := by
    intro a ha hsol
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
      exact List.mem_singleton.1 hax
  have hLFE : (ls ++ F ++ E).Nodup := by
    rw [List.nodup_append]
    refine ⟨hLF, nodup_filter _ hSC_nd, ?_⟩
    intro a ha b hb hab
    subst hab
    have hmem := List.mem_filter.1 hb
    have hne : a ≠ rp a := by simpa using hmem.2
    exact hne (hLFrep a ha (hSC_solid a hmem.1))
  have hall : (ls ++ F ++ E ++ Z1).Nodup := by
    rw [List.nodup_append]
    refine ⟨hLFE, nodup_filter _ hZnd, ?_⟩
    intro a ha b hb hab
    subst hab
    have hmem := List.mem_filter.1 hb
    have hne : a ≠ rp a := by simpa using hmem.2
    have hsol := hZs a hmem.1
    rcases List.mem_append.1 ha with ha | ha
    · exact hne (hLFrep a ha hsol)
    · exact hZsc a hmem.1 (List.mem_filter.1 ha).1
  have hsub : ls ++ F ++ E ++ Z1 ⊆ cells.filter fun p => w p != .air := by
    intro c hc
    rw [List.mem_filter]
    have hna : w c ≠ .air := by
      rcases List.mem_append.1 hc with hc | hc
      · rcases List.mem_append.1 hc with hc | hc
        · rcases List.mem_append.1 hc with hc | hc
          · obtain ⟨a, ha⟩ := hll.switch c hc
            rw [ha]; simp
          · obtain ⟨x, hx, hcx⟩ := List.mem_flatMap.1 hc
            exact nodeOf_ne_air ((hok x hx).2.1 c hcx)
        · rw [hSC_solid c (List.mem_filter.1 hc).1]; simp
      · rw [hZs c (List.mem_filter.1 hc).1]; simp
    exact ⟨Classical.byContradiction fun h => hna (hfin c h), by simpa using hna⟩
  have hlen := ClassNetwork.length_le_of_nodup_subset _ _ hall hsub
  rw [List.length_append, List.length_append, List.length_append, List.length_flatMap] at hlen
  have hmap : (nodesOf w sel N cells).map (fun x => (W x).length) =
      (nodesOf w sel N cells).map (nodeCost net) :=
    List.map_congr_left (fun x hx => (hok x hx).2.2)
  rw [hmap] at hlen
  refine ⟨hplan, ?_⟩
  show ls.length + (List.map (nodeCost net) (nodesOf w sel N cells)).sum + overload sup +
    Z.length ≤ _
  unfold blocks
  omega

/-! ### The physical torch plan -/

/-- The block a torch hangs on. -/
def tsupp (w : World) (q : Pos) : Pos :=
  match w q with
  | .torch a => q.step a.dir
  | _ => q

/-- A cell of torch class `t` under a solid block (if there is one). -/
noncomputable def underCell (w : World) (sel : Nat → State) (N : Nat) (t : Nat) : Pos :=
  if h : ∃ q, nodeOf w sel N q = some (.T t) ∧ w (q.step .up) = .solid then Classical.choose h
  else ⟨0, 0, 0⟩

/-- The physical torch plan: the node of that torch cell's support. -/
noncomputable def tsOf (w : World) (sel : Nat → State) (N : Nat) (t : Nat) : Node :=
  sOf w sel N (tsupp w (underCell w sel N t))

theorem underCell_spec {kf : Pos → Nat} {t : Nat}
    (h : IsUnder (proj w sel N cells kf ls merged) t) :
    nodeOf w sel N (underCell w sel N t) = some (.T t) ∧
      w ((underCell w sel N t).step .up) = .solid := by
  obtain ⟨-, y, -, -, -, ⟨s, hh, rfl, -⟩, q, hq, hqy⟩ := h
  have hex : ∃ q, nodeOf w sel N q = some (.T t) ∧ w (q.step .up) = .solid :=
    ⟨q, hq, (nodeOf_eq_S hqy).1⟩
  unfold underCell
  rw [dif_pos hex]
  exact Classical.choose_spec hex

theorem tsupp_spec (hS : Support w) {q : Pos} {t : Nat} (hq : nodeOf w sel N q = some (.T t)) :
    ∃ a, w q = .torch a ∧ tsupp w q = q.step a.dir ∧ w (q.step a.dir) = .solid := by
  obtain ⟨⟨a, ha⟩, -⟩ := nodeOf_eq_T hq
  exact ⟨a, ha, by simp [tsupp, ha], isSolid_iff.1 (hS.torch q a ha)⟩

theorem proj_torchPlan (hfin : FiniteWorld w cells) (hS : Support w)
    {enc : Nat → Pos → Bool} (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (kf : Pos → Nat) :
    TorchPlan N (proj w sel N cells kf ls merged) (tsOf w sel N) := by
  intro t ht
  obtain ⟨hq, -⟩ := underCell_spec ht
  unfold tsOf
  generalize underCell w sel N t = q at *
  obtain ⟨a, ha, hts, hb⟩ := tsupp_spec hS hq
  obtain ⟨-, htc, -⟩ := nodeOf_eq_T hq
  refine ⟨_, _, by unfold sOf; rw [hts], ?_, node_mem hfin (nodeOf_solid hb)⟩
  intro k hk
  rw [cls_testBit hk, htc, cls_testBit hk, torch_on (hsel k hk) ha hb, Bool.not_not]

/-- The support cell standing for a clash node. -/
noncomputable def clashCell (w : World) (sel : Nat → State) (N : Nat) (net : Net) (y : Node) : Pos :=
  if h : ∃ t, IsUnder net t ∧ tsOf w sel N t = y then
    tsupp w (underCell w sel N (Classical.choose h))
  else ⟨0, 0, 0⟩

theorem clashCell_spec (hfin : FiniteWorld w cells) (hS : Support w)
    {enc : Nat → Pos → Bool} (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (kf : Pos → Nat)
    {y : Node}
    (hy : y ∈ clashNodes (proj w sel N cells kf ls merged)
      (supOf w sel N cells kf (proj w sel N cells kf ls merged)) (tsOf w sel N)) :
    sOf w sel N (clashCell w sel N (proj w sel N cells kf ls merged) y) = y ∧
      w (clashCell w sel N (proj w sel N cells kf ls merged) y) = .solid ∧
      clashCell w sel N (proj w sel N cells kf ls merged) y ∉
        supCells w sel N cells kf (proj w sel N cells kf ls merged) := by
  let net := proj w sel N cells kf ls merged
  obtain ⟨-, hcond⟩ := List.mem_filter.1 hy
  obtain ⟨hnrep, hex⟩ := of_decide_eq_true hcond
  have hcc : clashCell w sel N net y = tsupp w (underCell w sel N (Classical.choose hex)) := by
    unfold clashCell; rw [dif_pos hex]
  have hspec := Classical.choose_spec hex
  generalize Classical.choose hex = t at hspec hcc
  obtain ⟨hut, hts⟩ := hspec
  obtain ⟨hq, hqup⟩ := underCell_spec hut
  unfold tsOf at hts
  generalize underCell w sel N t = q at *
  obtain ⟨a, ha, hsupp, hb⟩ := tsupp_spec hS hq
  rw [hcc, hsupp]
  have hsy : sOf w sel N (q.step a.dir) = y := by
    rw [← hts, hsupp]
  refine ⟨hsy, hb, ?_⟩
  intro hmem
  obtain ⟨p, hp, hpz⟩ := List.mem_map.1 hmem
  obtain ⟨-, htop, hn⟩ := dpairs_spec hfin kf rfl hp
  match hx : p.1, htop with
  | .R r, _ =>
    apply hnrep
    refine ⟨r, ?_⟩
    rw [demand_eq_dpairs hfin kf]
    show (Node.R r, y) ∈ (List.map Prod.fst (dpairs w sel N cells kf net)).zip
      ((supCells w sel N cells kf net).map (sOf w sel N))
    unfold supCells
    rw [List.map_map, zip_map_map]
    refine List.mem_map.2 ⟨p, hp, ?_⟩
    simp only [Function.comp, hx, hpz, hsy]
  | .D d, _ =>
    rw [hx] at hn
    have hdust := (nodeOf_eq_D hn).1
    have hup : (q.step a.dir).step .up = p.2 := by
      rw [← hpz]; exact step_down_up p.2
    obtain ⟨-, htc, ht0⟩ := nodeOf_eq_T hq
    obtain ⟨k, hk, hon⟩ := exists_on_of_cls_ne (htc ▸ ht0 : cls w sel N q ≠ 0)
    rw [onSt_torch ha] at hon
    exact torch_under_not_dust_top (hsel k hk) ha hqup hb (by rw [hup]; exact hdust) hon

/--
**Torch support interference.** The projection has a support plan and a torch plan with
`levers + cost + overload + clash ≤ blocks`.
-/
theorem proj_interference_count (hfin : FiniteWorld w cells) (hS : Support w)
    {enc : Nat → Pos → Bool} (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup) (kf : Pos → Nat) :
    ∃ sup ts, SupportPlan N (proj w sel N cells kf ls merged) sup ∧
      TorchPlan N (proj w sel N cells kf ls merged) ts ∧
      ls.length + cost (proj w sel N cells kf ls merged) + overload sup +
        clash (proj w sel N cells kf ls merged) sup ts ≤ blocks w cells := by
  let net := proj w sel N cells kf ls merged
  let cn := clashNodes net (supOf w sel N cells kf net) (tsOf w sel N)
  let Z := cn.map (clashCell w sel N net)
  have hspec : ∀ y ∈ cn, _ := fun y hy => clashCell_spec (merged := merged) (ls := ls) hfin hS hsel kf hy
  have hZmap : Z.map (sOf w sel N) = cn := by
    show (cn.map _).map _ = cn
    rw [List.map_map]
    conv => rhs; rw [← List.map_id cn]
    exact List.map_congr_left (fun y hy => (hspec y hy).1)
  have hcn_nd : cn.Nodup := nodup_filter _ (nodup_dedupL _)
  obtain ⟨hplan, hcount⟩ := proj_support_extra (merged := merged) (Z := Z) hfin hS hsel hll hln kf
    (fun z hz => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hz
      exact (hspec y hy).2.1)
    (fun z hz => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hz
      exact (hspec y hy).2.2)
    (by rw [hZmap]; exact hcn_nd)
    (fun z hz => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hz
      rw [(hspec y hy).1]
      exact mem_dedupL.1 (List.mem_filter.1 hy).1)
  refine ⟨_, _, hplan, proj_torchPlan hfin hS hsel kf, ?_⟩
  have hlen : Z.length = clash net (supOf w sel N cells kf net) (tsOf w sel N) := by
    show (cn.map _).length = cn.length
    exact List.length_map _
  rw [← hlen]
  exact hcount

end Count

/-! ## Rank compression keeps the plans -/

theorem demand_compress (net : Net) : demand (compress net) = demand net := by
  have hc : ∀ x, nodeCost (compress net) x = nodeCost net x := by
    intro x; cases x <;> rfl
  unfold demand
  show List.flatMap _ net.nodes = _
  apply flatMap_congr'
  intro x _
  rw [hc]

theorem torchPlan_compress {N : Nat} {net : Net} {ts : Nat → Node} (h : TorchPlan N net ts) :
    TorchPlan N (compress net) ts := h

theorem clash_compress (net : Net) (sup : List Node) (ts : Nat → Node) :
    clash (compress net) sup ts = clash net sup ts := by
  unfold clash clashNodes RepOn
  rw [demand_compress]
  rfl

/-! ## The bound -/

section Theorem

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {stage ρ : Pos → Nat}
  {K : Nat} {enc : Nat → Pos → Bool} {ls : List Pos} {merged : Bool}

/--
**Every layout projects to an interference-respecting network.** Under the hypotheses of
`phys_projects_to_network`, the projection is a `ClassNet` with `ContribStrong`, and it has a
support plan and a torch plan with `levers + cost + overload + clash ≤ blocks`.
-/
theorem phys_projects_interference (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) :
    ClassNet (probOf w sel N ls (outs.map (·.2)) merged vocab)
        (proj w sel N cells (key w stage ρ K) ls merged) ∧
      ContribStrong (probOf w sel N ls (outs.map (·.2)) merged vocab)
        (proj w sel N cells (key w stage ρ K) ls merged) ∧
      ∃ sup ts, SupportPlan N (proj w sel N cells (key w stage ρ K) ls merged) sup ∧
        TorchPlan N (proj w sel N cells (key w stage ρ K) ls merged) ts ∧
        ls.length + cost (proj w sel N cells (key w stage ρ K) ls merged) + overload sup +
          clash (proj w sel N cells (key w stage ρ K) ls merged) sup ts ≤ blocks w cells := by
  have hnet := (phys_projects_to_network hfin hS hga hsel hll hln hlin hout hvoc hU hW).1
  exact ⟨hnet, proj_contribStrong hfin hga hsel hW hnet,
    proj_interference_count hfin hS hsel hll hln _⟩

/--
**The interference bound is a block lower bound.** If every `ClassNet` of the projected
instance with `ContribStrong`, ranks in `1..cost`, a support plan and a torch plan gives
`levers + cost + overload + clash ≥ L`, the layout has at least `L` blocks. This is the
claim `spec_search/geo_bound.rs` checks with `interference` and `torch_support`.
-/
theorem class_interference_bound_sound (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) {L : Nat}
    (hL : ∀ net sup ts, ClassNet (probOf w sel N ls (outs.map (·.2)) merged vocab) net →
      ContribStrong (probOf w sel N ls (outs.map (·.2)) merged vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → SupportPlan N net sup →
      TorchPlan N net ts →
      L ≤ (probOf w sel N ls (outs.map (·.2)) merged vocab).inputs.length + cost net +
        overload sup + clash net sup ts) :
    L ≤ blocks w cells := by
  obtain ⟨hnet, hcs, sup, ts, hplan, htp, hcount⟩ :=
    phys_projects_interference hfin hS hga hsel hll hln hlin hout hvoc hU hW
  obtain ⟨hc, hcost, hrange⟩ := compress_classNet hnet
  have := hL _ sup ts hc (contribStrong_compress hnet hcs)
    (fun x hx => by rw [hcost]; exact hrange x hx) (supportPlan_compress hplan)
    (torchPlan_compress htp)
  simp only [probOf, List.length_map] at this
  rw [hcost, clash_compress] at this
  omega

end Theorem

/-! ## Relative to default-mode Φ -/

section Phi

open RedstoneFormal RedstoneFormal.Domain.PhiNet

variable {w : World} {pw : Nat → Pos → Bool} {N : Nat} {cells : List Pos} {stage : Pos → Nat}
  {ls : List Pos} {cfg : OrderConfig} {J : Justification Pos}

/--
**Default-mode Φ version.** Every default-mode Φ solution (hypotheses of
`phi_class_network_bound_default`) has at least `L` blocks if every interference-respecting
network with plans gives `levers + cost + overload + clash ≥ L`. No `DustUniform` or
`WireRanked` hypothesis remains.
-/
theorem phi_interference_bound_default (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (toMask (fun k => pw k c) N))
    {L : Nat}
    (hL : ∀ net sup ts, ClassNet (probOf w (phiSel w pw) N ls (outs.map (·.2)) false vocab) net →
      ContribStrong (probOf w (phiSel w pw) N ls (outs.map (·.2)) false vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → SupportPlan N net sup →
      TorchPlan N net ts → L ≤ ls.length + cost net + overload sup + clash net sup ts) :
    L ≤ blocks w cells := by
  have hSA := phiSA_of_eager hΦ hgiven
  have hair := air_off hΦ
  have hcls := cls_phiSel hS modeOK_formula hSA h15 hair N
  refine class_interference_bound_sound (enc := pw) (merged := false)
    hfin hS hga (fun k _ => phiSel_settled hS modeOK_formula hSA h15 k) hll hln hlin
    (fun o ho => by
      obtain ⟨h1, h2, h3⟩ := hout o ho
      exact ⟨h1, h2, by rw [hcls]; exact h3⟩)
    (fun c hc => by rw [hcls]; exact hvoc c hc)
    (dustUniform_of_phi hS modeOK_formula hSA h15 hair N)
    (wireRanked_of_phi_default hS hΦ hgiven hrank h15 N) ?_
  intro net sup ts h1 h2 h3 h4 h5
  have := hL net sup ts h1 h2 h3 h4 h5
  simpa [probOf] using this

end Phi

end RedstoneFormal.Domain.Interf
