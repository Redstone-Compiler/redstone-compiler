import RedstoneFormal.Domain.GeoCert2

/-!
# Dust support fit in class-network certificates (`docs/spec_relations.md` 8절)

`GeoCert2`'s relaxation knows that every dust node `D d` has a block node `S s h` with
`d ⊆ s` (`dust_support`). The support plans of `GeoSupport.lean` say more: the dust's cell
stands on a block whose node fits it, `h ⊆ d ⊆ s` (`Supp.SuppFit`: the block's strong power
drives the dust, so its strong cases are dust cases). Every projected layout has a support
plan (`Supp.phys_projects_supported`, merged: `MergedNet.phys_projects_merged_interference`).

This file adds that obligation to the certificate checker as one more unranked clause per
dust atom (`fitA`), with a validity test `validF` (`GeoCert2.validX` or a violated fit
clause), its soundness `vsound_validF` under "some support plan exists", the checker
`checkCertFit` (= `GeoCert2.checkV (validF …)`), the fast form `checkCertFitFast` run by
`lake exe geo-cert2-check` (`checkCertFitFast_eq`), and the soundness theorem
`checkFit_sound`.

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Domain.GeoCertFit

open RedstoneFormal RedstoneFormal.Domain RedstoneFormal.Domain.Net RedstoneFormal.Domain.Supp
  RedstoneFormal.Domain.GeoCert RedstoneFormal.Domain.GeoCert2 RedstoneFormal.Domain.Interf

/-! ## The fit obligation -/

/-- The abstract block nodes a dust `D d` can stand on: `S s m` with `m ⊆ d ⊆ s` (and
`m ⊆ s`, as every block node). -/
def fitNodes (I : Inst) (d : Nat) : List Node :=
  I.vocab.flatMap fun s =>
    ((masks I.N).filter fun m => subB I.N d s && subB I.N m d && subB I.N m s).map
      fun m => Node.S s m

/-- A dust atom `D d` stands on one of its `fitNodes`. -/
def fitA (I : Inst) : Atom → List (List Atom)
  | .node (.D d) => [(fitNodes I d).map Atom.node]
  | _ => []

/-- A fit clause of `pos` that `pos` leaves unsatisfied, members absent or listed in `c`. -/
def fitValid (I : Inst) (pos neg c : List Atom) : Bool :=
  (pos.flatMap (fitA I)).any fun g =>
    g.all (fun x => !decide (x ∈ pos)) && g.all fun x => effNeg pos neg x || decide (x ∈ c)

/-- `GeoCert2.validX`, or (`fit`) a violated fit clause. -/
def validF (I : Inst) (cs fit : Bool) (pos neg c : List Atom) : Bool :=
  validX I cs pos neg c || (fit && fitValid I pos neg c)

/-- The certificate check with fit clauses (no survivor rules needed, but allowed). -/
def checkCertFit (I : Inst) (cs fit : Bool) (b : Nat) (rules : List Rule) (t : Tree2) : Bool :=
  checkV (validF I cs fit) I b rules [] [] t

/-- `checkCertFit` without fit clauses is `checkCert2`. -/
theorem checkCertFit_false (I : Inst) (cs : Bool) (b : Nat) (rules : List Rule) (t : Tree2) :
    checkCertFit I cs false b rules t = checkCert2 I cs b rules t := by
  have : validF I cs false = validX I cs := by
    funext pos neg c
    simp [validF]
  simp only [checkCertFit, checkCert2, this]

/-! ## Soundness -/

section Sound

variable {I : Inst} {P : Problem} {net : Net}

theorem mem_fitNodes {I : Inst} {d s m : Nat} :
    Node.S s m ∈ fitNodes I d ↔ s ∈ I.vocab ∧ m ∈ masks I.N ∧ Net.Sub I.N d s ∧
      Net.Sub I.N m d ∧ Net.Sub I.N m s := by
  simp only [fitNodes, List.mem_flatMap, List.mem_map, List.mem_filter, Bool.and_eq_true,
    subB_iff, Node.S.injEq]
  constructor
  · rintro ⟨s', hs', m', ⟨hm', ⟨h1, h2⟩, h3⟩, rfl, rfl⟩
    exact ⟨hs', hm', h1, h2, h3⟩
  · rintro ⟨hs, hm, h1, h2, h3⟩
    exact ⟨s, hs, m, ⟨hm, ⟨h1, h2⟩, h3⟩, rfl, rfl⟩

theorem fits_mem {N : Nat} : ∀ {xs ys : List Node}, Fits N xs ys →
    ∀ x ∈ xs, ∃ y ∈ ys, SuppFit N x y
  | _, _, .nil => fun _ h => by cases h
  | _, _, .cons hf hr => fun x hx => by
    rcases List.mem_cons.1 hx with rfl | hx
    · exact ⟨_, List.mem_cons_self .., hf⟩
    · obtain ⟨y, hy, hfy⟩ := fits_mem hr x hx
      exact ⟨y, List.mem_cons_of_mem _ hy, hfy⟩

/-- Every dust node stands on a block node that fits it (what a support plan gives). -/
def DustFit (N : Nat) (net : Net) : Prop :=
  ∀ d, Node.D d ∈ net.nodes → ∃ y ∈ net.nodes, SuppFit N (.D d) y

/-- A support plan puts every dust unit on a fitting block node. -/
theorem dustFit_of_plan {N : Nat} {sup : List Node} (hsp : SupportPlan N net sup) : DustFit N net := by
  intro d hD
  have hdem : Node.D d ∈ demand net := by
    unfold demand
    exact List.mem_flatMap.2 ⟨.D d, hD, by simp [onTop, nodeCost]⟩
  obtain ⟨y, hy, hfit⟩ := fits_mem hsp.fit _ hdem
  exact ⟨y, hsp.mem _ hy, hfit⟩

/-- **A fit clause has a present member** when every dust has a fitting block node. -/
theorem fitA_sound (hM : Matches I P) (h : ClassNet P net) (hdf : DustFit P.N net)
    {a : Atom} (ha : PresA I.N net a) {o : List Atom}
    (ho : o ∈ fitA I a) : ∃ x ∈ o, PresA I.N net x := by
  cases a with
  | att _ _ => simp [fitA] at ho
  | node y =>
    obtain ⟨z, hz, rfl⟩ := ha
    cases z with
    | S _ _ => simp [norm, fitA] at ho
    | T _ => simp [norm, fitA] at ho
    | R _ => simp [norm, fitA] at ho
    | D d =>
      simp only [norm, fitA, List.mem_singleton] at ho
      subst ho
      obtain ⟨y, hY, s, hh, rfl, hfit⟩ := hdf d hz
      obtain ⟨hds, hhd⟩ := hfit d rfl
      have hss := h.strong_sub s hh hY
      rw [hM.N] at hds hhd hss
      refine ⟨.node (.S s (hh % 2 ^ I.N)), List.mem_map.2 ⟨_, ?_, rfl⟩, ⟨_, hY, rfl⟩⟩
      exact mem_fitNodes.2 ⟨hM.vocab _ (h.vocab _ hY), mod_mem_masks _ _, hds,
        sub_mod_left.2 hhd, sub_mod_left.2 hss⟩

/-- **`validF` is sound** (`ContribStrong` when `cs`, `DustFit` when `fit`). -/
theorem vsound_validF (hM : Matches I P) (h : ClassNet P net) {cs fit : Bool}
    (hcs : cs = true → ContribStrong P net)
    (hfit : fit = true → DustFit P.N net) : VSound I.N net (validF I cs fit) := by
  intro pos neg c hpos hneg hv
  rcases Bool.or_eq_true_iff.1 hv with hv | hv
  · exact validX_sound hM h hcs hpos hneg hv
  · obtain ⟨hf, hv⟩ := Bool.and_eq_true_iff.1 hv
    have hdf := hfit hf
    obtain ⟨g, hg, hc⟩ := List.any_eq_true.1 hv
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', decide_eq_false_iff_not,
      Bool.or_eq_true, decide_eq_true_eq] at hc
    obtain ⟨hnp, hin⟩ := hc
    obtain ⟨a, ha, hga⟩ := List.mem_flatMap.1 hg
    obtain ⟨x, hxg, hp⟩ := fitA_sound hM h hdf (hpos a ha) hga
    rcases hin _ hxg with hn | hc
    · exact absurd hp (effNeg_sound h hpos hneg hn)
    · exact ⟨_, hc, hp, hnp _ hxg⟩

/--
**Soundness of certificates with fit clauses.** As `GeoCert2.check2_sound`, plus `DustFit`
(from a support plan, `dustFit_of_plan`) when `fit`.
-/
theorem checkFit_sound (hM : Matches I P) (h : ClassNet P net) {cs fit : Bool}
    (hcs : cs = true → ContribStrong P net)
    (hfit : fit = true → DustFit P.N net) {b B : Nat} {rules : List Rule}
    {t : Tree2} (hB : I.inputs.length + net.nodes.length ≤ B)
    (hr : ∀ r ∈ rules, RuleHolds I.N I.inputs.length net B r)
    (hc : checkCertFit I cs fit b rules t = true) : b ≤ B :=
  checkV_sound_aux (vsound_validF hM h hcs hfit) hB hr t [] [] List.nodup_nil (by simp) (by simp) hc

end Sound

/-! ## The fast checker (`lake exe geo-cert2-check` with `"fit": true`) -/

def leafOkFF (I : Inst) (cs fit : Bool) (b : Nat) (gl0 : List (List Atom)) (tbl : Tbl)
    (pos neg : List Atom) (cls : List (List Atom)) : Bool :=
  let allCl := gl0 ++ pos.flatMap (fun a => (lkX I cs tbl a).2) ++
    pos.flatMap (fun a => (lkX I cs tbl a).1)
  let g := groundFX I cs tbl pos (pos.length + 1)
  let q := pos.filter fun a => !decide (a ∈ g)
  let validC := fun c =>
    ((allCl.any fun gc =>
      gc.all (fun x => !decide (x ∈ pos)) && gc.all fun x => effNeg pos neg x || decide (x ∈ c)) ||
    (!q.isEmpty && q.all fun a => (lkX I cs tbl a).1.any fun o =>
      o.all (fun x => !decide (x ∈ g)) &&
        o.all fun x => decide (x ∈ pos) || effNeg pos neg x || decide (x ∈ c))) ||
    (fit && fitValid I pos neg c)
  cls.all validC &&
    (cls.any List.isEmpty ||
      (cls.all (·.all Atom.isNode) && disjointAll cls &&
        decide (b ≤ I.inputs.length + (pos.filter Atom.isNode).length + cls.length)))

def checkFF (I : Inst) (cs fit : Bool) (b : Nat) (rules : List Rule) (gl0 : List (List Atom))
    (tbl : Tbl) : List Atom → List Atom → Tree2 → Bool
  | pos, neg, .leaf cls => leafOkFF I cs fit b gl0 tbl pos neg cls
  | pos, neg, .sv i cls => svOkV (validF I cs fit) I b rules pos neg i cls
  | pos, neg, .split x yes no =>
    !decide (x ∈ pos) && checkFF I cs fit b rules gl0 tbl (x :: pos) neg yes &&
      checkFF I cs fit b rules gl0 tbl pos (x :: neg) no

/-- The checker run by the executable; `U` is any atom list (the certificate's table). -/
def checkCertFitFast (I : Inst) (cs fit : Bool) (b : Nat) (rules : List Rule) (U : List Atom)
    (t : Tree2) : Bool :=
  checkFF I cs fit b rules (glA I) (tblX I cs U) [] [] t

theorem leafOkFF_eq (I : Inst) (cs fit : Bool) (U : List Atom) (b : Nat) (pos neg : List Atom)
    (cls : List (List Atom)) :
    leafOkFF I cs fit b (glA I) (tblX I cs U) pos neg cls =
      leafOkV (validF I cs fit) I b pos neg cls := by
  simp only [leafOkFF, lkX_tblX, groundFX_eq]
  rfl

theorem checkFF_eq (I : Inst) (cs fit : Bool) (U : List Atom) (b : Nat) (rules : List Rule) :
    ∀ (t : Tree2) (pos neg : List Atom),
      checkFF I cs fit b rules (glA I) (tblX I cs U) pos neg t =
        checkV (validF I cs fit) I b rules pos neg t
  | .leaf cls, pos, neg => leafOkFF_eq I cs fit U b pos neg cls
  | .sv _ _, _, _ => rfl
  | .split x yes no, pos, neg => by
    simp only [checkFF, checkV, checkFF_eq I cs fit U b rules yes,
      checkFF_eq I cs fit U b rules no]

theorem checkCertFitFast_eq (I : Inst) (cs fit : Bool) (b : Nat) (rules : List Rule)
    (U : List Atom) (t : Tree2) :
    checkCertFitFast I cs fit b rules U t = checkCertFit I cs fit b rules t :=
  checkFF_eq I cs fit U b rules t [] []

end RedstoneFormal.Domain.GeoCertFit
