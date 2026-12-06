import RedstoneFormal.SearchCheckS2
import RedstoneFormal.OptCertificate

/-!
# Track S3: `Realizes` is invariant under the east–west box mirror

`OptCert.mirrorWorld W w` is `w` mirrored inside the box (`x ↦ W - 1 - x`, east and
west swapped in every torch, lever and repeater). `Mirror.settled_mirror_iff` and
`Mirror.implementsAll_mirror` show the settled states and implemented functions
follow the mirror. The search specification `Realizes` asks for more: `Staged`,
attachment and support, the lever list and its bits, and output cells. This file
proves all of them follow (`realizes_mirror`), that the mirror keeps the block count
(`blocks_mirror`), and that a cell-mask list mirrored with `mirrorList` (cells
permuted, kinds mapped by `Mirror.fB`) is extended by the mirrored world
(`ExtA.mirror`). `SearchCheckS3.lean` uses this for the `mref` node: a branch whose
mirrored assignment lies inside a refuted lemma is refuted.
-/

namespace RedstoneFormal.Search.Core

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.OptCert

/-! ## Gates and dust under the mirror `x ↦ -x` -/

section MW

variable (w : World)

theorem isGate_mw (p : Pos) : isGate (Mirror.mw w) p = isGate w (Mirror.refl p) := by
  simp only [isGate, Mirror.mw_apply]
  cases w (Mirror.refl p) <;> rfl

theorem gateTarget_mw (input : Pos → Bool) (st : State) (p : Pos) :
    gateTarget (Mirror.mw w) (fun q => input (Mirror.refl q)) (stComp st Mirror.refl) p =
      gateTarget w input st (Mirror.refl p) := by
  unfold gateTarget
  simp only [Mirror.mw_apply, stComp_lit]
  cases h : w (Mirror.refl p) with
  | torch a =>
    simp only [Mirror.fB]
    rw [Mirror.blockPowered_mirror, Mirror.refl_step, Mirror.fA_dir, Mirror.f6_f6]
  | repeater d =>
    simp only [Mirror.fB]
    rw [Mirror.repeaterInput_mirror, Mirror.f4_f4]
  | _ => rfl

theorem dustSettled_mw (st : State) :
    DustSettled (Mirror.mw w) (stComp st Mirror.refl) ↔ DustSettled w st := by
  constructor
  · intro h p hp
    have := h (Mirror.refl p) (by rw [Mirror.mw_apply, Mirror.refl_refl, Mirror.isDust_fB]; exact hp)
    rw [stComp_level, Mirror.dustTarget_mirror, Mirror.refl_refl] at this
    exact this
  · intro h p hp
    rw [Mirror.mw_apply, Mirror.isDust_fB] at hp
    rw [stComp_level, Mirror.dustTarget_mirror]
    exact h _ hp

theorem staged_mw {input : Pos → Bool} {stage : Pos → Nat} (hst : Staged w input stage) :
    Staged (Mirror.mw w) (fun q => input (Mirror.refl q)) (fun q => stage (Mirror.refl q)) := by
  intro g hg a b ha hb hlow
  have ea : a = stComp (stComp a Mirror.refl) Mirror.refl := (Mirror.stComp_refl_refl a).symm
  have eb : b = stComp (stComp b Mirror.refl) Mirror.refl := (Mirror.stComp_refl_refl b).symm
  rw [ea, eb, gateTarget_mw, gateTarget_mw]
  rw [ea] at ha
  rw [eb] at hb
  refine hst (Mirror.refl g) (by rwa [← isGate_mw]) _ _ ((dustSettled_mw w _).1 ha)
    ((dustSettled_mw w _).1 hb) ?_
  intro h hh hlt
  have := hlow (Mirror.refl h) (by rw [isGate_mw, Mirror.refl_refl]; exact hh)
    (by simp only [Mirror.refl_refl]; exact hlt)
  simpa only [stComp_lit, Mirror.refl_refl] using this

end MW

/-! ## Gates and dust under a translation -/

section Comp

variable {τ σ : Pos → Pos} (hτ : StepHom τ) (hστ : ∀ p, σ (τ p) = p) (hτσ : ∀ p, τ (σ p) = p)
  (w : World)

theorem isGate_comp (p : Pos) : isGate (w ∘ τ) p = isGate w (τ p) := rfl

include hτ in
theorem gateTarget_comp (input : Pos → Bool) (st : State) (p : Pos) :
    gateTarget (w ∘ τ) (fun q => input (τ q)) (stComp st τ) p = gateTarget w input st (τ p) := by
  unfold gateTarget
  simp only [Function.comp_apply, stComp_lit]
  split
  · rfl
  · rw [blockPowered_comp hτ, hτ]
  · rw [repeaterInput_comp hτ]
  · rfl

include hτ hτσ in
theorem dustSettled_comp (st : State) : DustSettled (w ∘ τ) (stComp st τ) ↔ DustSettled w st := by
  constructor
  · intro h p hp
    have := h (σ p) (by simp only [Function.comp_apply, hτσ]; exact hp)
    rw [stComp_level, dustTarget_comp hτ, hτσ] at this
    exact this
  · intro h p hp
    rw [stComp_level, dustTarget_comp hτ]
    exact h _ hp

include hστ in
theorem stComp_inv (st : State) : stComp (stComp st σ) τ = st := by
  cases st
  simp only [stComp, hστ]

include hτ hστ hτσ in
theorem staged_comp {input : Pos → Bool} {stage : Pos → Nat} (hst : Staged w input stage) :
    Staged (w ∘ τ) (fun q => input (τ q)) (fun q => stage (τ q)) := by
  intro g hg a b ha hb hlow
  have ea : a = stComp (stComp a σ) τ := (stComp_inv hστ a).symm
  have eb : b = stComp (stComp b σ) τ := (stComp_inv hστ b).symm
  rw [ea, eb, gateTarget_comp hτ, gateTarget_comp hτ]
  rw [ea] at ha
  rw [eb] at hb
  refine hst (τ g) hg _ _ ((dustSettled_comp hτ hτσ w _).1 ha) ((dustSettled_comp hτ hτσ w _).1 hb) ?_
  intro h hh hlt
  have := hlow (σ h) (by show isGate w (τ (σ h)) = true; rw [hτσ]; exact hh)
    (by simp only [hτσ]; exact hlt)
  simpa only [stComp_lit, hτσ] using this

end Comp

/-! ## The box mirror -/

section Box

variable (W : Nat)

/-- The translation that turns `Mirror.refl` into the box mirror. -/
def boxShift (W : Nat) : Pos := ⟨-((W : Int) - 1), 0, 0⟩

theorem mbox_eq (p : Pos) : mbox W p = Mirror.refl (translate (boxShift W) p) := by
  simp only [mbox, Mirror.refl, translate, boxShift, Pos.mk.injEq]
  omega

theorem mbox_step (p : Pos) (e : Dir6) : mbox W (p.step e) = (mbox W p).step (Mirror.f6 e) := by
  rw [mbox_eq, mbox_eq, translate_stepHom, Mirror.refl_step]

theorem mirrorWorld_apply (w : World) (p : Pos) : mirrorWorld W w p = Mirror.fB (w (mbox W p)) := rfl

theorem stComp_mbox (st : State) :
    stComp st (mbox W) = stComp (stComp st Mirror.refl) (translate (boxShift W)) := by
  cases st
  simp only [stComp, mbox_eq]

theorem translate_back (p : Pos) :
    translate ⟨-(boxShift W).x, -(boxShift W).y, -(boxShift W).z⟩ (translate (boxShift W) p) = p :=
  translate_neg _ p

theorem translate_fwd (p : Pos) :
    translate (boxShift W) (translate ⟨-(boxShift W).x, -(boxShift W).y, -(boxShift W).z⟩ p) = p := by
  simp only [translate]; cases p; simp only [Pos.mk.injEq]; omega

/-- **Settled states follow the box mirror.** -/
theorem settled_box_iff (w : World) (st : State) (input : Pos → Bool) :
    Settled (mirrorWorld W w) (stComp st (mbox W)) (fun q => input (mbox W q)) ↔
      Settled w st input := by
  rw [mirrorWorld_eq, stComp_mbox]
  change Settled (Mirror.mw w ∘ translate (boxShift W)) _ _ ↔ _
  have hin : (fun q => input (mbox W q)) =
      (fun q => (fun r => input (Mirror.refl r)) (translate (boxShift W) q)) := by
    funext q; rw [mbox_eq]
  rw [hin]
  exact (settled_comp_iff (translate_stepHom _) (Mirror.mw w) (stComp st Mirror.refl)
    (translate_surjective _) _).trans (Mirror.settled_mirror_iff w st input)

theorem staged_box {w : World} {input : Pos → Bool} {stage : Pos → Nat}
    (hst : Staged w input stage) :
    Staged (mirrorWorld W w) (fun q => input (mbox W q)) (fun q => stage (mbox W q)) := by
  have h1 := staged_mw w hst
  have h2 := staged_comp (translate_stepHom (boxShift W)) (translate_back W) (translate_fwd W) _ h1
  rw [mirrorWorld_eq]
  have e1 : (fun q => input (mbox W q)) = (fun q => input (Mirror.refl (translate (boxShift W) q))) := by
    funext q; rw [mbox_eq]
  have e2 : (fun q => stage (mbox W q)) = (fun q => stage (Mirror.refl (translate (boxShift W) q))) := by
    funext q; rw [mbox_eq]
  rw [e1, e2]
  exact h2

theorem mbox_injective : Function.Injective (mbox W) := fun p q h => by
  rw [← mbox_mbox W p, h, mbox_mbox]

theorem fB_eq_air {b : Block} : Mirror.fB b = .air ↔ b = .air := by
  cases b <;> simp [Mirror.fB]

theorem decide_mbox (W : Nat) (x : Int) :
    (decide (0 ≤ (W : Int) - 1 - x) && decide ((W : Int) - 1 - x < W)) =
      (decide (0 ≤ x) && decide (x < W)) := by
  by_cases h1 : 0 ≤ x <;> by_cases h2 : x < W <;> simp [h1, h2] <;> omega

theorem fB_bne_air (b : Block) : (Mirror.fB b != .air) = (b != .air) := by
  cases b <;> rfl

theorem contains_mbox {bx : Box} {p : Pos} : bx.contains (mbox bx.sx p) = bx.contains p := by
  obtain ⟨x, y, z⟩ := p
  unfold Box.contains mbox
  dsimp only
  rw [decide_mbox]

/-- The mirror permutes the box cells, so the block count is unchanged. -/
theorem blocks_mirror (bx : Box) (w : World) :
    blocks (mirrorWorld bx.sx w) bx.cells = blocks w bx.cells := by
  have hperm : (bx.cells.map (mbox bx.sx)).Perm bx.cells := by
    rw [List.perm_ext_iff_of_nodup (List.Pairwise.map _ (fun _ _ h e => h (mbox_injective _ e)) (Box.cells_nodup bx)) (Box.cells_nodup bx)]
    intro p
    constructor
    · intro hp
      obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hp
      apply Box.mem_cells_of_contains
      rw [contains_mbox]
      cases hc : bx.contains q
      · exfalso
        obtain ⟨x, y, z⟩ := q
        simp only [Box.cells, List.mem_flatMap, List.mem_range, List.mem_map] at hq
        obtain ⟨a, ha, b, hb, c, hc', he⟩ := hq
        simp only [Pos.mk.injEq] at he
        obtain ⟨rfl, rfl, rfl⟩ := he
        simp [Box.contains] at hc
        omega
      · rfl
    · intro hp
      refine List.mem_map.2 ⟨mbox bx.sx p, ?_, mbox_mbox _ _⟩
      apply Box.mem_cells_of_contains
      rw [contains_mbox]
      cases hc : bx.contains p
      · exfalso
        obtain ⟨x, y, z⟩ := p
        simp only [Box.cells, List.mem_flatMap, List.mem_range, List.mem_map] at hp
        obtain ⟨a, ha, b, hb, c, hc', he⟩ := hp
        simp only [Pos.mk.injEq] at he
        obtain ⟨rfl, rfl, rfl⟩ := he
        simp [Box.contains] at hc
        omega
      · rfl
  unfold blocks
  have : (bx.cells.filter fun p => mirrorWorld bx.sx w p != .air) =
      (bx.cells.filter fun p => (fun q => w q != .air) (mbox bx.sx p)) := by
    congr 1; funext p
    simp only [mirrorWorld_apply, fB_bne_air]
  rw [this, ← List.length_map (f := mbox bx.sx),
    show (fun p => (fun q => w q != Block.air) (mbox bx.sx p)) =
      (fun q => w q != Block.air) ∘ mbox bx.sx from rfl, ← List.filter_map]
  exact (hperm.filter _).length_eq

end Box

/-! ## `Realizes` under the box mirror -/

section Realizes

variable {I : Instance} {w : World}

theorem fB_torch {b : Block} {a : Attach} (h : Mirror.fB b = .torch a) : b = .torch (Mirror.fA a) := by
  cases b <;> simp [Mirror.fB] at h
  subst h; rw [Mirror.fA_fA]

theorem fB_switch {b : Block} {a : Attach} (h : Mirror.fB b = .switch a) : b = .switch (Mirror.fA a) := by
  cases b <;> simp [Mirror.fB] at h
  subst h; rw [Mirror.fA_fA]

theorem fB_repeater {b : Block} {d : Dir4} (h : Mirror.fB b = .repeater d) :
    b = .repeater (Mirror.f4 d) := by
  cases b <;> simp [Mirror.fB] at h
  subst h; rw [Mirror.f4_f4]

theorem fB_dust {b : Block} (h : Mirror.fB b = .dust) : b = .dust := by
  cases b <;> simp [Mirror.fB] at h ⊢

theorem fB_solid {b : Block} : Mirror.fB b = .solid ↔ b = .solid := by
  cases b <;> simp [Mirror.fB]

theorem obsAt_mirror (o : Pos) (st : State) :
    obsAt (mirrorWorld I.box.sx w) (mbox I.box.sx o) st = obsAt w o (stComp st (mbox I.box.sx)) := by
  unfold obsAt
  rw [mirrorWorld_apply, mbox_mbox, Mirror.isDust_fB]
  rfl

/-- **`Realizes` is invariant under the box mirror.** -/
theorem realizes_mirror (h : Realizes I w) : Realizes I (mirrorWorld I.box.sx w) := by
  obtain ⟨hair, ⟨i0, stage, hst⟩, hatt, hdust, hrep, ls, enc, outs, hll, hln, hlen, henc, hex,
    hmap, hout⟩ := h
  have W := I.box.sx
  refine ⟨?_, ⟨fun q => i0 (mbox I.box.sx q), fun q => stage (mbox I.box.sx q), staged_box _ hst⟩,
    ⟨?_, ?_⟩, ?_, ?_, ls.map (mbox I.box.sx), fun x q => enc x (mbox I.box.sx q),
    outs.map (fun of => (mbox I.box.sx of.1, of.2)), ⟨?_, ?_⟩, (List.Pairwise.map _ (fun _ _ h e => h (mbox_injective _ e)) hln), ?_, ?_,
    ?_, ?_, ?_⟩
  · intro p hp
    rw [mirrorWorld_apply, hair _ (by rw [contains_mbox]; exact hp)]; rfl
  · intro p a hp
    rw [mirrorWorld_apply] at hp ⊢
    have := hatt.torch _ _ (fB_torch hp)
    rw [Mirror.fA_dir, ← mbox_step] at this
    rw [fB_solid]
    simpa [Mirror.f6_f6] using this
  · intro p a hp
    rw [mirrorWorld_apply] at hp ⊢
    have := hatt.switch _ _ (fB_switch hp)
    rw [Mirror.fA_dir, ← mbox_step] at this
    rw [fB_solid]
    simpa [Mirror.f6_f6] using this
  · intro p hp
    rw [mirrorWorld_apply] at hp ⊢
    have := hdust _ (fB_dust hp)
    rw [fB_solid, mbox_step]
    exact this
  · intro p d hp
    rw [mirrorWorld_apply] at hp ⊢
    have := hrep _ _ (fB_repeater hp)
    rw [fB_solid, mbox_step]
    exact this
  · intro p a hp
    rw [mirrorWorld_apply] at hp
    exact List.mem_map.2 ⟨_, hll.all _ _ (fB_switch hp), mbox_mbox _ _⟩
  · intro p hp
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hp
    obtain ⟨a, ha⟩ := hll.switch q hq
    exact ⟨Mirror.fA a, by rw [mirrorWorld_apply, mbox_mbox, ha]; rfl⟩
  · rw [List.length_map, hlen]
  · intro p hp
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hp
    obtain ⟨k, hk, he⟩ := henc q hq
    exact ⟨k, hk, fun x => by show enc x (mbox _ (mbox _ q)) = _; rw [mbox_mbox]; exact he x⟩
  · intro x
    obtain ⟨s, hs⟩ := hex x
    exact ⟨stComp s (mbox I.box.sx), (settled_box_iff _ w s (enc x)).2 hs⟩
  · rw [List.map_map]; exact hmap
  · intro of hof
    obtain ⟨⟨o, f⟩, hof', rfl⟩ := List.mem_map.1 hof
    obtain ⟨ho, himp⟩ := hout _ hof'
    refine ⟨?_, ?_⟩
    · simp only [OutCell, mirrorWorld_apply, mbox_mbox]
      rcases ho with h | ⟨d, h⟩ | ⟨a, h⟩
      · exact Or.inl (by rw [h]; rfl)
      · exact Or.inr (Or.inl ⟨Mirror.f4 d, by rw [h]; rfl⟩)
      · exact Or.inr (Or.inr ⟨Mirror.fA a, by rw [h]; rfl⟩)
    · intro x
      obtain ⟨⟨s, hs⟩, hall⟩ := himp x
      refine ⟨⟨stComp s (mbox I.box.sx), (settled_box_iff _ w s (enc x)).2 hs⟩, ?_⟩
      intro st hst
      have hst' : Settled w (stComp st (mbox I.box.sx)) (enc x) := by
        rw [← settled_box_iff I.box.sx w _ (enc x)]
        have : stComp (stComp st (mbox I.box.sx)) (mbox I.box.sx) = st := by
          cases st; simp only [stComp, mbox_mbox]
        rw [this]; exact hst
      simp only
      rw [obsAt_mirror]
      exact hall _ hst'

end Realizes

/-! ## Mirrored cell-mask lists -/

/-- A kind mask with every kind mirrored. -/
def fMask (m : Nat) : Nat := toMask (fun k => m.testBit (kindIdx (Mirror.fB (kindOf k)))) numKinds

theorem kindIdx_fB_lt (b : Block) : kindIdx b < numKinds := kindIdx_lt b

theorem fMask_testBit (m : Nat) (b : Block) :
    (fMask m).testBit (kindIdx (Mirror.fB b)) = m.testBit (kindIdx b) := by
  simp only [fMask, testBit_toMask, kindIdx_lt, decide_true, Bool.true_and, kindOf_kindIdx, fB_fB]

/-- The cell-mask list of the box mirror: cell `i` takes the mirrored mask of its mirror cell. -/
def mirrorList (bx : Box) (a : List Nat) : List Nat :=
  (List.range bx.size).map fun i => fMask (a[cellIdx bx (mbox bx.sx (posOf bx.sy bx.sz i))]!)

theorem mirrorList_length (bx : Box) (a : List Nat) : (mirrorList bx a).length = bx.size := by
  simp [mirrorList]

theorem ExtA.mirror {w : World} {bx : Box} {a : List Nat} (hext : ExtA bx a w) (hlen : a.length = bx.size) :
    ExtA bx (mirrorList bx a) (mirrorWorld bx.sx w) := by
  intro i hi
  rw [mirrorList_length] at hi
  have hc : bx.contains (mbox bx.sx (posOf bx.sy bx.sz i)) = true := by
    rw [contains_mbox]; exact contains_posOf hi
  obtain ⟨hp, hlt⟩ := posOf_cellIdx hc
  have := hext _ (by omega : cellIdx bx (mbox bx.sx (posOf bx.sy bx.sz i)) < a.length)
  rw [hp] at this
  simp only [mirrorList, List.getElem!_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi,
    Option.map_some, Option.getD_some, mirrorWorld_apply]
  rw [fMask_testBit]
  simpa [List.getElem!_eq_getElem?_getD] using this

end RedstoneFormal.Search.Core
