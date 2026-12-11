import RedstoneFormal.Domain.GeoCertFit

/-!
# Interference leaves in class-network certificates (`docs/spec_relations.md` 8절)

The merged interference bound of `GeoMergedNet` is `levers + cost + overload + clash ≤ blocks`
(`MergedNet.phys_projects_merged_interference`): several dust units on one block node cost
extra blocks (`Supp.overload`), and a block node that carries dust and is also the support of
a torch under another block costs one more (`Interf.clash`). The certificate checkers of
`GeoCert2`/`GeoCertFit` count only `levers + nodes`. This file adds a leaf that also counts a
lower bound on `overload + clash`, read off the decided atoms of the path:

* every present dust `D d` has all its `fitNodes` decided; its unit stands on one of the
  present ones;
* a witness `(t, s, h, k)` says torch `T t` is the only possible strong source of case `k`
  of the present block `S s h` (no lever serves `k` on `h`, every other torch class able to is
  absent, every repeater is absent), so `T t` stands under a block (`IsUnder`); all block
  nodes of the complement class are decided, and its torch support is one of the present ones.

`ivVal` is the least `(|dusts| - |distinct dust blocks|) + |distinct dust blocks that are
torch supports|` over every choice of present candidates. `ivVal_le` (proved) shows it is at
most `overload + clash` for every network with a support plan and a torch plan whose block
strong masks are below `2 ^ N` (`norm` is the identity on its nodes, true for projections,
`GeoCert2.norm_nodesOf`).

The tree `Tree3` has the leaves of `Tree2` and `iv tw cls`; `checkV3_sound_aux` (proved) is
`GeoCert2.checkV_sound_aux` with interference leaves, `checkCertIvFast` the checker of
`lake exe geo-cert2-check` (`checkCertIvFast_eq`).

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Domain.GeoCertIv

open RedstoneFormal RedstoneFormal.Domain RedstoneFormal.Domain.Net RedstoneFormal.Domain.Supp
  RedstoneFormal.Domain.GeoCert RedstoneFormal.Domain.GeoCert2 RedstoneFormal.Domain.Interf
  RedstoneFormal.Domain.GeoCertFit RedstoneFormal.Domain.MergedNet

/-! ## Definitions -/

/-- One member of every list, in order. -/
def choices {α : Type} : List (List α) → List (List α)
  | [] => [[]]
  | c :: cs => c.flatMap fun x => (choices cs).map (x :: ·)

/-- Block nodes of the complement class of torch `t`. -/
def complNodes (I : Inst) (t : Nat) : List Node :=
  I.vocab.flatMap fun s =>
    if complB I.N t s then ((masks I.N).filter fun m => subB I.N m s).map (Node.S s ·) else []

def isPres (pos : List Atom) (x : Node) : Bool := decide (Atom.node x ∈ pos)

def decidedN (pos neg : List Atom) (x : Node) : Bool :=
  decide (Atom.node x ∈ pos) || decide (Atom.node x ∈ neg)

/-- The present dust classes. -/
def posDust : List Atom → List Nat
  | [] => []
  | .node (.D d) :: l => d :: posDust l
  | _ :: l => posDust l

/-- Every repeater atom of the vocabulary is absent. -/
def repAbsent (I : Inst) (neg : List Atom) : Bool :=
  (I.vocab.filter (· != 0)).all fun x => decide (Atom.node (.R x) ∈ neg)

/-- Witness `(t, s, h, k)`: `T t` is the only possible strong source of case `k` of `S s h`. -/
def underOk (I : Inst) (pos neg : List Atom) (w : Nat × Nat × Nat × Nat) : Bool :=
  decide (Atom.node (.T w.1) ∈ pos) && decide (Atom.node (.S w.2.1 w.2.2.1) ∈ pos) &&
    decide (w.2.2.2 < I.N) && w.2.2.1.testBit w.2.2.2 && w.1.testBit w.2.2.2 &&
    subB I.N w.1 w.2.2.1 &&
    I.inputs.all (fun i => !(i.testBit w.2.2.2 && subB I.N i w.2.2.1)) &&
    (I.vocab.filter fun u => u != w.1 && u.testBit w.2.2.2 && subB I.N u w.2.2.1).all
      fun u => decide (Atom.node (.T u) ∈ neg)

/-- The side conditions of an interference leaf. -/
def ivOk (I : Inst) (pos neg : List Atom) (tw : List (Nat × Nat × Nat × Nat)) : Bool :=
  (posDust pos).all (fun d => (fitNodes I d).all (decidedN pos neg)) &&
    (tw.isEmpty || repAbsent I neg) &&
    tw.all fun w => underOk I pos neg w && (complNodes I w.1).all (decidedN pos neg)

/-- Overload of `n` units on the blocks `ys`, plus the distinct blocks that are in `zs`. -/
def ivCost (n : Nat) (ys zs : List Node) : Nat :=
  (n - (dedupL ys).length) + ((dedupL ys).filter fun y => decide (y ∈ zs)).length

/-- The least `ivCost` over every choice of present candidates. -/
def ivVal (I : Inst) (pos : List Atom) (tw : List (Nat × Nat × Nat × Nat)) : Nat :=
  lmin ((choices ((posDust pos).map fun d => (fitNodes I d).filter (isPres pos))).flatMap
    fun ys => (choices (tw.map fun w => (complNodes I w.1).filter (isPres pos))).map
      fun zs => ivCost (posDust pos).length ys zs)

/-! ## List facts -/

theorem mem_choices {α β : Type} (F : β → List α) (G : β → α) :
    ∀ (l : List β), (∀ b ∈ l, G b ∈ F b) → l.map G ∈ choices (l.map F)
  | [], _ => by simp [choices]
  | b :: l, h => by
    simp only [List.map_cons, choices, List.mem_flatMap, List.mem_map]
    exact ⟨G b, h b (List.mem_cons_self ..), _,
      mem_choices F G l (fun x hx => h x (List.mem_cons_of_mem _ hx)), rfl⟩

theorem mem_posDust {d : Nat} : ∀ {pos : List Atom}, d ∈ posDust pos ↔ Atom.node (.D d) ∈ pos
  | [] => by simp [posDust]
  | a :: l => by
    have ih := @mem_posDust d l
    match a with
    | .node (.D e) =>
      simp only [posDust, List.mem_cons, ih, Atom.node.injEq, Node.D.injEq]
    | .node (.S _ _) => simp [posDust, ih]
    | .node (.T _) => simp [posDust, ih]
    | .node (.R _) => simp [posDust, ih]
    | .att _ _ => simp [posDust, ih]

theorem nodup_posDust : ∀ {pos : List Atom}, pos.Nodup → (posDust pos).Nodup
  | [], _ => by simp [posDust]
  | a :: l, h => by
    rw [List.nodup_cons] at h
    match a with
    | .node (.D e) =>
      simp only [posDust]
      exact List.nodup_cons.2 ⟨fun he => h.1 (mem_posDust.1 he), nodup_posDust h.2⟩
    | .node (.S _ _) => simpa [posDust] using nodup_posDust h.2
    | .node (.T _) => simpa [posDust] using nodup_posDust h.2
    | .node (.R _) => simpa [posDust] using nodup_posDust h.2
    | .att _ _ => simpa [posDust] using nodup_posDust h.2

theorem fits_length {N : Nat} : ∀ {xs ys : List Node}, Fits N xs ys → xs.length = ys.length
  | _, _, .nil => rfl
  | _, _, .cons _ hr => by simp [fits_length hr]

theorem fits_zip {N : Nat} : ∀ {xs ys : List Node}, Fits N xs ys →
    ∀ x ∈ xs, ∃ y, (x, y) ∈ xs.zip ys ∧ SuppFit N x y
  | _, _, .nil => fun _ h => by cases h
  | _, _, .cons hf hr => fun x hx => by
    rcases List.mem_cons.1 hx with rfl | hx
    · exact ⟨_, by simp, hf⟩
    · obtain ⟨y, hy, hfy⟩ := fits_zip hr x hx
      exact ⟨y, List.mem_cons_of_mem _ hy, hfy⟩

/-- A first component that occurs once in `xs` has one partner in `xs.zip ys`. -/
theorem zip_unique {α β : Type} [DecidableEq α] {x : α} :
    ∀ {xs : List α} {ys : List β}, xs.count x ≤ 1 → ∀ {y y' : β},
      (x, y) ∈ xs.zip ys → (x, y') ∈ xs.zip ys → y = y'
  | [], _, _, _, _, h, _ => by simp at h
  | _ :: _, [], _, _, _, h, _ => by simp at h
  | a :: xs, b :: ys, hc, y, y', h1, h2 => by
    simp only [List.zip_cons_cons, List.mem_cons, Prod.mk.injEq] at h1 h2
    by_cases hax : a = x
    · subst hax
      rw [List.count_cons_self] at hc
      have hnx : a ∉ xs := fun hm => by
        have := List.count_pos_iff.2 hm
        omega
      rcases h1 with ⟨-, rfl⟩ | h1
      · rcases h2 with ⟨-, rfl⟩ | h2
        · rfl
        · exact absurd (List.of_mem_zip h2).1 hnx
      · exact absurd (List.of_mem_zip h1).1 hnx
    · rw [List.count_cons, ite_eq_right_iff.2 (fun h => absurd (by simpa using h) hax)] at hc
      rcases h1 with ⟨h, -⟩ | h1
      · exact absurd h.symm hax
      rcases h2 with ⟨h, -⟩ | h2
      · exact absurd h.symm hax
      exact zip_unique (by simpa using hc) h1 h2

/-! ## Soundness of the value -/

section Sound

variable {I : Inst} {P : Problem} {net : Net}

theorem mem_demand {x : Node} (hx : x ∈ demand net) : x ∈ net.nodes ∧ onTop x = true := by
  unfold demand at hx
  obtain ⟨z, hz, hxz⟩ := List.mem_flatMap.1 hx
  split at hxz
  · rename_i ho
    have := List.eq_of_mem_replicate hxz
    subst this
    exact ⟨hz, ho⟩
  · cases hxz

theorem count_flatMap_demand_le (d : Nat) : ∀ (l : List Node),
    (l.flatMap fun x => if onTop x then List.replicate (nodeCost net x) x else []).count (Node.D d) ≤
      l.count (Node.D d)
  | [] => by simp
  | z :: l => by
    have ih := count_flatMap_demand_le d l
    have hz : (if onTop z then List.replicate (nodeCost net z) z else []).count (Node.D d) ≤
        [z].count (Node.D d) := by
      cases z with
      | D e => simp [onTop, nodeCost]
      | R r => simp [onTop, List.count_replicate]
      | S _ _ => simp [onTop]
      | T _ => simp [onTop]
    have hc : (z :: l).count (Node.D d) = [z].count (Node.D d) + l.count (Node.D d) := by
      rw [← List.singleton_append, List.count_append]
    rw [List.flatMap_cons, List.count_append, hc]
    omega

/-- A dust node is one demand unit. -/
theorem count_demand_le_one (hnd : net.nodes.Nodup) (d : Nat) : (demand net).count (Node.D d) ≤ 1 := by
  have h := count_flatMap_demand_le (net := net) d net.nodes
  rw [List.Nodup.count hnd] at h
  unfold demand
  split at h <;> omega

open Classical in
/--
**The interference value is a lower bound on overload plus clash** of every network with a
support plan and a torch plan whose block strong masks lie below `2 ^ N`, on a path whose
present atoms are present and absent atoms absent.
-/
theorem ivVal_le (hM : Matches I P) (h : ClassNetM P net) {sup : List Node} {ts : Nat → Node}
    (hsp : SupportPlan P.N net sup) (htp : TorchPlan P.N net ts)
    (hnorm : ∀ z ∈ net.nodes, norm I.N z = z) {pos neg : List Atom} (hn : pos.Nodup)
    (hpos : ∀ a ∈ pos, PresA I.N net a) (hneg : ∀ a ∈ neg, ¬ PresA I.N net a)
    {tw : List (Nat × Nat × Nat × Nat)} (hok : ivOk I pos neg tw = true) :
    ivVal I pos tw ≤ overload sup + clash net sup ts := by
  have presN : ∀ {x : Node}, PresA I.N net (.node x) → x ∈ net.nodes := by
    rintro x ⟨z, hz, hzx⟩
    rw [hnorm z hz] at hzx
    exact hzx ▸ hz
  have nodeP : ∀ {x : Node}, x ∈ net.nodes → PresA I.N net (.node x) := fun hx =>
    ⟨_, hx, hnorm _ hx⟩
  have inPos : ∀ {x : Node}, x ∈ net.nodes → decidedN pos neg x = true → Atom.node x ∈ pos := by
    intro x hx hd
    simp only [decidedN, Bool.or_eq_true, decide_eq_true_eq] at hd
    rcases hd with hd | hd
    · exact hd
    · exact absurd (nodeP hx) (hneg _ hd)
  simp only [ivOk, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, List.isEmpty_iff] at hok
  obtain ⟨⟨hfitD, hrep⟩, htw⟩ := hok
  have hnoR : tw ≠ [] → ∀ r, Node.R r ∈ net.nodes → False := by
    intro hne r hr
    rcases hrep with h0 | hra
    · exact hne h0
    simp only [repAbsent, List.all_eq_true, List.mem_filter, decide_eq_true_eq, bne_iff_ne,
      ne_eq] at hra
    exact hneg _ (hra r ⟨hM.vocab _ (h.vocab _ hr), h.rep_ne r hr⟩) (nodeP hr)
  -- forced torches stand under a block
  have hunder : ∀ w ∈ tw, IsUnder net w.1 := by
    intro w hw
    have hu := (htw w hw).1
    obtain ⟨t, s, hh, k⟩ := w
    simp only [underOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hu
    obtain ⟨⟨⟨⟨⟨⟨⟨hT, hS⟩, hk⟩, hhk⟩, -⟩, -⟩, hin⟩, hoth⟩ := hu
    have hSn := presN (hpos _ hS)
    have hk' : k < P.N := hM.N ▸ hk
    obtain ⟨x, hxk, hsrc⟩ := h.strong s hh hSn k hk' hhk
    rcases hsrc with hu | ha | ⟨hr, -⟩
    · obtain ⟨hb, -⟩ := h.under_wf _ x hSn hu
      obtain ⟨hTx, -, s', h', heq, hsub⟩ := h.below_wf x _ hb
      cases heq
      by_cases hxt : x = t
      · subst hxt
        exact ⟨hTx, _, hSn, hb⟩
      · exfalso
        refine hneg (.node (.T x)) (hoth x (List.mem_filter.2 ⟨hM.vocab _ (h.vocab _ hTx), ?_⟩))
          (nodeP hTx)
        simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, hxt, not_false_eq_true, hxk, true_and,
          subB_iff]
        exact hM.N ▸ hsub
    · exfalso
      obtain ⟨hi, -, s', h', heq, hsub⟩ := h.attach_wf x _ ha
      cases heq
      have := hin x (hM.inputs ▸ hi)
      rw [hxk, subB_iff.2 (hM.N ▸ hsub)] at this
      cases this
    · exact (hnoR (List.ne_nil_of_mem hw) x (h.repIn_wf x _ hr).1).elim
  -- torch supports are present complement blocks
  have hts : ∀ w ∈ tw, ts w.1 ∈ (complNodes I w.1).filter (isPres pos) := by
    intro w hw
    obtain ⟨s, hh, he, hc, hS⟩ := htp _ (hunder w hw)
    have hdec := (htw w hw).2
    rw [he]
    have hn' := hnorm _ hS
    simp only [norm, Node.S.injEq, true_and] at hn'
    have hmem : Node.S s hh ∈ complNodes I w.1 := by
      simp only [complNodes, List.mem_flatMap]
      refine ⟨s, hM.vocab _ (h.vocab _ hS), ?_⟩
      rw [ite_eq_left (complB_iff.2 (hM.N ▸ hc))]
      simp only [List.mem_map, List.mem_filter]
      exact ⟨hh, ⟨by rw [← hn']; exact mod_mem_masks _ _,
        subB_iff.2 (hM.N ▸ h.strong_sub s hh hS)⟩, rfl⟩
    exact List.mem_filter.2 ⟨hmem, by simpa [isPres] using inPos hS (hdec _ hmem)⟩
  -- dust supports
  have hlen := fits_length hsp.fit
  have hy : ∀ d, ∃ y, d ∈ posDust pos →
      (Node.D d, y) ∈ (demand net).zip sup ∧ SuppFit P.N (.D d) y := by
    intro d
    by_cases hd : d ∈ posDust pos
    · have hD := presN (hpos _ (mem_posDust.1 hd))
      have hdem : Node.D d ∈ demand net := by
        unfold demand
        exact List.mem_flatMap.2 ⟨_, hD, by simp [onTop, nodeCost]⟩
      obtain ⟨y, hy⟩ := fits_zip hsp.fit _ hdem
      exact ⟨y, fun _ => hy⟩
    · exact ⟨.T 0, fun h => absurd h hd⟩
  let yOf : Nat → Node := fun d => Classical.choose (hy d)
  have hyOf : ∀ d ∈ posDust pos,
      (Node.D d, yOf d) ∈ (demand net).zip sup ∧ SuppFit P.N (.D d) (yOf d) :=
    fun d hd => Classical.choose_spec (hy d) hd
  have hyc : ∀ d ∈ posDust pos, yOf d ∈ (fitNodes I d).filter (isPres pos) := by
    intro d hd
    have hzf := hyOf d hd
    generalize yOf d = y at hzf ⊢
    obtain ⟨hz, s, hh, he, hf⟩ := hzf
    obtain ⟨hds, hhd⟩ := hf d rfl
    have hS : y ∈ net.nodes := hsp.mem _ (List.of_mem_zip hz).2
    subst he
    have hn' := hnorm _ hS
    simp only [norm, Node.S.injEq, true_and] at hn'
    have hmem : Node.S s hh ∈ fitNodes I d :=
      mem_fitNodes.2 ⟨hM.vocab _ (h.vocab _ hS), by rw [← hn']; exact mod_mem_masks _ _,
        hM.N ▸ hds, hM.N ▸ hhd, hM.N ▸ h.strong_sub s hh hS⟩
    exact List.mem_filter.2 ⟨hmem, by simpa [isPres] using inPos hS (hfitD d hd _ hmem)⟩
  -- the actual choice
  let us := posDust pos
  let ys := us.map yOf
  let zs := tw.map fun w => ts w.1
  have hle : ivVal I pos tw ≤ ivCost us.length ys zs :=
    lmin_le _ _ (List.mem_flatMap.2 ⟨ys, mem_choices _ _ _ hyc,
      List.mem_map.2 ⟨zs, mem_choices _ _ _ hts, rfl⟩⟩)
  -- overload
  let Z := (demand net).zip sup
  let p : Node × Node → Bool := fun q => decide (q.1 ∈ us.map Node.D)
  have hZ : Z.map Prod.snd = sup := List.map_snd_zip (by omega)
  have hsub : ∀ y ∈ dedupL sup, y ∈ dedupL ys ++ (Z.filter fun q => !p q).map Prod.snd := by
    intro y hy'
    rw [mem_dedupL, ← hZ] at hy'
    obtain ⟨⟨x, y'⟩, hq, rfl⟩ := List.mem_map.1 hy'
    by_cases hp : p (x, y') = true
    · simp only [p, decide_eq_true_eq, List.mem_map] at hp
      obtain ⟨d, hd, rfl⟩ := hp
      have he := zip_unique (count_demand_le_one h.nodup d) hq (hyOf d hd).1
      exact List.mem_append_left _ (mem_dedupL.2 (List.mem_map.2 ⟨d, hd, he.symm⟩))
    · exact List.mem_append_right _
        (List.mem_map.2 ⟨_, List.mem_filter.2 ⟨hq, by simpa using hp⟩, rfl⟩)
  have h1 := (nodup_dedupL sup).length_le_of_subset hsub
  simp only [List.length_append, List.length_map] at h1
  have hA : (us.map fun d => (Node.D d, yOf d)).Nodup :=
    List.pairwise_map.2 ((nodup_posDust hn).imp fun hne he => hne (by simpa using congrArg Prod.fst he))
  have h2 := hA.length_le_of_subset (l₂ := Z.filter p) fun q hq => by
    obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hq
    exact List.mem_filter.2 ⟨(hyOf d hd).1, decide_eq_true (List.mem_map.2 ⟨d, hd, rfl⟩)⟩
  simp only [List.length_map] at h2
  have h3 := length_filter_split p Z
  have hZlen : Z.length = sup.length := by simp [Z, List.length_zip, hlen]
  -- clash
  have hc : ((dedupL ys).filter fun y => decide (y ∈ zs)).length ≤ clash net sup ts := by
    refine (nodup_filter _ (nodup_dedupL ys)).length_le_of_subset fun y hy' => ?_
    obtain ⟨hy1, hy2⟩ := List.mem_filter.1 hy'
    rw [mem_dedupL] at hy1
    simp only [decide_eq_true_eq] at hy2
    obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hy1
    obtain ⟨w, hw, hwe⟩ := List.mem_map.1 hy2
    have hsup : yOf d ∈ sup := (List.of_mem_zip (hyOf d hd).1).2
    refine List.mem_filter.2 ⟨mem_dedupL.2 hsup, ?_⟩
    rw [decide_eq_true_iff]
    refine ⟨?_, w.1, hunder w hw, hwe⟩
    rintro ⟨r, hr⟩
    exact hnoR (List.ne_nil_of_mem hw) r (mem_demand (List.of_mem_zip hr).1).1
  unfold ivCost at hle
  unfold overload
  omega

end Sound

/-! ## Trees with interference leaves -/

/-- `Tree2` with interference leaves. -/
inductive Tree3 where
  | leaf (cls : List (List Atom))
  | sv (i : Nat) (cls : List (List Atom))
  | iv (tw : List (Nat × Nat × Nat × Nat)) (cls : List (List Atom))
  | split (x : Atom) (yes no : Tree3)

/-- An interference leaf: its side conditions, disjoint valid node clauses, and
`b ≤ levers + |present nodes| + |clauses| + ivVal`. -/
def ivLeafV (V : VTest) (I : Inst) (b : Nat) (pos neg : List Atom)
    (tw : List (Nat × Nat × Nat × Nat)) (cls : List (List Atom)) : Bool :=
  ivOk I pos neg tw && cls.all (V pos neg) && cls.all (·.all Atom.isNode) && disjointAll cls &&
    decide (b ≤ I.inputs.length + (pos.filter Atom.isNode).length + cls.length + ivVal I pos tw)

def checkV3 (V : VTest) (I : Inst) (b : Nat) (rules : List Rule) :
    List Atom → List Atom → Tree3 → Bool
  | pos, neg, .leaf cls => leafOkV V I b pos neg cls
  | pos, neg, .sv i cls => svOkV V I b rules pos neg i cls
  | pos, neg, .iv tw cls => ivLeafV V I b pos neg tw cls
  | pos, neg, .split x yes no =>
    !decide (x ∈ pos) && checkV3 V I b rules (x :: pos) neg yes &&
      checkV3 V I b rules pos (x :: neg) no

/-- The certificate check with fit clauses and interference leaves. -/
def checkCertIv (I : Inst) (cs fit : Bool) (b : Nat) (rules : List Rule) (t : Tree3) : Bool :=
  checkV3 (validF I cs fit) I b rules [] [] t

section Sound3

variable {I : Inst} {net : Net}

/-- **Soundness of trees with interference leaves.** `E` bounds every interference value on
the network (`ivVal_le` gives `E = overload + clash`). -/
theorem checkV3_sound_aux {V : VTest} (hV : VSound I.N net V) {E : Nat}
    (hE : ∀ pos neg tw, pos.Nodup → (∀ a ∈ pos, PresA I.N net a) →
      (∀ a ∈ neg, ¬ PresA I.N net a) → ivOk I pos neg tw = true → ivVal I pos tw ≤ E)
    {b B : Nat} {rules : List Rule} (hB : I.inputs.length + net.nodes.length + E ≤ B)
    (hr : ∀ r ∈ rules, RuleHolds I.N I.inputs.length net B r) :
    ∀ (t : Tree3) (pos neg : List Atom), pos.Nodup → (∀ a ∈ pos, PresA I.N net a) →
      (∀ a ∈ neg, ¬ PresA I.N net a) → checkV3 V I b rules pos neg t = true → b ≤ B
  | .leaf cls, pos, neg, hn, hpos, hneg, hc => by
    have := leafV_sound hV hn hpos hneg hc
    omega
  | .sv i cls, pos, neg, hn, hpos, hneg, hc => by
    simp only [checkV3, svOkV] at hc
    split at hc
    · rename_i r hri
      exact svLeafV_sound hV (by omega) (hr r (List.mem_of_getElem? hri)) hn hpos hneg hc
    · cases hc
  | .iv tw cls, pos, neg, hn, hpos, hneg, hc => by
    simp only [checkV3, ivLeafV, Bool.and_eq_true, decide_eq_true_eq] at hc
    obtain ⟨⟨⟨⟨hok, hv⟩, hnode⟩, hd⟩, hb⟩ := hc
    have hl : leafOkV V I (I.inputs.length + (pos.filter Atom.isNode).length + cls.length) pos neg
        cls = true := by
      simp only [leafOkV, hv, hnode, hd, Bool.true_and, Nat.le_refl, decide_true, Bool.or_true]
    have h1 := leafV_sound hV hn hpos hneg hl
    have h2 := hE pos neg tw hn hpos hneg hok
    omega
  | .split x yes no, pos, neg, hn, hpos, hneg, hc => by
    simp only [checkV3, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hc
    obtain ⟨⟨hx, hy⟩, hno⟩ := hc
    by_cases hp : PresA I.N net x
    · refine checkV3_sound_aux hV hE hB hr yes (x :: pos) neg (List.nodup_cons.2 ⟨hx, hn⟩) ?_
        hneg hy
      intro a ha
      rcases List.mem_cons.1 ha with rfl | ha
      · exact hp
      · exact hpos a ha
    · refine checkV3_sound_aux hV hE hB hr no pos (x :: neg) hn hpos ?_ hno
      intro a ha
      rcases List.mem_cons.1 ha with rfl | ha
      · exact hp
      · exact hneg a ha

end Sound3

section Merged

variable {I : Inst} {P : Problem} {net : Net}

/--
**Soundness for a merged class network** (`ClassNetM`, via `GeoCert2.widen`) with
`ContribStrong`, a support plan, a torch plan and block strong masks below `2 ^ N`: an
accepted certificate gives `b ≤ B` whenever `levers + nodes + overload + clash ≤ B`.
-/
theorem checkIv_sound_m (hM : Matches I P) (h : ClassNetM P net) {cs fit : Bool}
    (hcs : cs = true → ContribStrong P net) {sup : List Node} {ts : Nat → Node}
    (hsp : SupportPlan P.N net sup) (htp : TorchPlan P.N net ts)
    (hnorm : ∀ z ∈ net.nodes, norm I.N z = z) {b B : Nat} {t : Tree3}
    (hB : I.inputs.length + net.nodes.length + (overload sup + clash net sup ts) ≤ B)
    (hc : checkCertIv I cs fit b [] t = true) : b ≤ B :=
  checkV3_sound_aux (net := widen P net)
    (vsound_validF hM (classNet_widen h) (fun h' => hcs h') (fun _ => show DustFit P.N net from dustFit_of_plan hsp))
    (fun _ _ _ hn hpos hneg hok => ivVal_le hM h hsp htp hnorm hn hpos hneg hok)
    hB (by simp) t [] [] List.nodup_nil (by simp) (by simp) hc

end Merged

/-! ## The fast checker -/

def checkFF3 (I : Inst) (cs fit : Bool) (b : Nat) (rules : List Rule) (gl0 : List (List Atom))
    (tbl : Tbl) : List Atom → List Atom → Tree3 → Bool
  | pos, neg, .leaf cls => leafOkFF I cs fit b gl0 tbl pos neg cls
  | pos, neg, .sv i cls => svOkV (validF I cs fit) I b rules pos neg i cls
  | pos, neg, .iv tw cls => ivLeafV (validF I cs fit) I b pos neg tw cls
  | pos, neg, .split x yes no =>
    !decide (x ∈ pos) && checkFF3 I cs fit b rules gl0 tbl (x :: pos) neg yes &&
      checkFF3 I cs fit b rules gl0 tbl pos (x :: neg) no

/-- The checker run by `lake exe geo-cert2-check` on files with `"iv": true`. -/
def checkCertIvFast (I : Inst) (cs fit : Bool) (b : Nat) (rules : List Rule) (U : List Atom)
    (t : Tree3) : Bool :=
  checkFF3 I cs fit b rules (glA I) (tblX I cs U) [] [] t

theorem checkFF3_eq (I : Inst) (cs fit : Bool) (U : List Atom) (b : Nat) (rules : List Rule) :
    ∀ (t : Tree3) (pos neg : List Atom),
      checkFF3 I cs fit b rules (glA I) (tblX I cs U) pos neg t =
        checkV3 (validF I cs fit) I b rules pos neg t
  | .leaf cls, pos, neg => leafOkFF_eq I cs fit U b pos neg cls
  | .sv _ _, _, _ => rfl
  | .iv _ _, _, _ => rfl
  | .split x yes no, pos, neg => by
    simp only [checkFF3, checkV3, checkFF3_eq I cs fit U b rules yes,
      checkFF3_eq I cs fit U b rules no]

theorem checkCertIvFast_eq (I : Inst) (cs fit : Bool) (b : Nat) (rules : List Rule)
    (U : List Atom) (t : Tree3) :
    checkCertIvFast I cs fit b rules U t = checkCertIv I cs fit b rules t :=
  checkFF3_eq I cs fit U b rules t [] []

end RedstoneFormal.Domain.GeoCertIv
