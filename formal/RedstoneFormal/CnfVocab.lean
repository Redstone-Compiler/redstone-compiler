import RedstoneFormal.CnfLate
import RedstoneFormal.Domain.PhiMirrorTrust

/-!
# Track V-CNF3, part 2: the vocabulary restriction and the mirror lex-leader

`Vocab` (`CnfPhi.lean`) bundles what the CNF asks of a layout beyond `PhiSol`. It has two
kinds of parts:

* **restrictions of Φ itself** (`VocabCore`): a signal labelling `sg` with one class of the
  instance per filled cell and `pw` its truth tables, constant-off classes only on blocks,
  levers carrying their input class, torches carrying a class that is not constant off, no
  `given` cells, and each output observed at an allowed cell on an allowed kind with its
  class. The rsdsl model states these as rules of Φ; the Lean `PhiSol` is coarser (it keeps
  only the per-case power `pw`), so they stay part of the definition of the searched set,
  `PhiInst` below;
* **the mirror lex-leader rule** (`MirrorLex`), a symmetry-breaking rule. It is not part of
  Φ: every in-vocabulary layout within the budget is matched by a lex-leader one within the
  budget (`exists_mirrorLex`), proved from the Φ mirror closure of `Domain/PhiMirror.lean`
  (`PhiSol.map`) and the Rust bit-chain lemma of `Domain/PhiMirrorTrust.lean`
  (`chainSat_iff_key`), provided the dumped instance is mirror-symmetric and its mirror
  tuples are the ones `mirror_tuples` builds (`Inst.mirrorOk`, checked by `cnf-check`).

`no_phiInst_of_lrat` is the end-to-end theorem with neither `LateHold` nor the lex-leader
part of `Vocab` as a hypothesis: no layout of `PhiInst` within the budget.
-/

set_option linter.unusedSimpArgs false

namespace RedstoneFormal.CnfGround

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain
open RedstoneFormal.Domain.PhiMirror RedstoneFormal.Domain.PhiMirrorTrust

/-! ## The vocabulary, split -/

/-- `Vocab` without the mirror lex-leader rule: the restrictions of Φ itself. -/
structure VocabCore (I : Inst) (κ : Pos → Geo.Kind Nat) (pw : Nat → Pos → Bool)
    (J : Justification Pos) (sg : Pos → Option Nat) : Prop where
  sgBox : ∀ p, I.inside p = false → sg p = none
  sgDom : ∀ p j, sg p = some j → j < I.classes
  airNone : ∀ p, I.inside p = true → (κ p = .air ↔ sg p = none)
  label : ∀ q, q < I.cases → ∀ p, pw q p = pwOf I sg q p
  unpSolid : ∀ p, unpOf I sg p = true → κ p = .solid
  unpJ : ∀ p, J.unpowered p ↔ unpOf I sg p = true
  switchSig : ∀ p a k, κ p = .switch a k → sg p = some k
  torchSig : ∀ p a, κ p = .torch a → (sg p).isSome = true ∧ unpOf I sg p = false
  noGiven : ∀ p, ¬ J.given p
  observed : ∀ o, o < I.outputs → ∃ c ∈ I.cells, I.outputSiteAt o c = true ∧
    obsKind I o c (kmOf (κ c)) = true ∧ ∃ j, (o, j) ∈ I.outputClass ∧ sg c = some j

/-- The mirror lex-leader rule (rule "대칭 제거"), the `lex` field of `Vocab`. -/
def MirrorLex (I : Inst) (κ : Pos → Geo.Kind Nat) : Prop :=
  ∀ g i c m, (g, i, c, m) ∈ I.mirror → sameOf I κ g i = true →
    mirrorBit I κ c = true → mirrorBit I κ m = true

theorem Vocab.core {I : Inst} {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool}
    {J : Justification Pos} {sg : Pos → Option Nat} (h : Vocab I κ pw J sg) :
    VocabCore I κ pw J sg :=
  ⟨h.sgBox, h.sgDom, h.airNone, h.label, h.unpSolid, h.unpJ, h.switchSig, h.torchSig,
    h.noGiven, h.observed⟩

theorem vocab_of_core {I : Inst} {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool}
    {J : Justification Pos} {sg : Pos → Option Nat} (h : VocabCore I κ pw J sg)
    (hl : MirrorLex I κ) : Vocab I κ pw J sg :=
  ⟨h.sgBox, h.sgDom, h.airNone, h.label, h.unpSolid, h.unpJ, h.switchSig, h.torchSig,
    h.noGiven, h.observed, hl⟩

/--
**The instance's Φ with its signal vocabulary.** A Kind assignment `κ` is in `PhiInst I fl`
when some per-case power `pw`, justification `J` and signal labelling `sg` make it a
default-mode `PhiSol` of the dumped instance (pins `I.pins`, order configuration `I.cfg`,
optional rule groups `fl`) that satisfies the vocabulary restrictions `VocabCore`. This is
the set the Exact search ranges over, before symmetry breaking.
-/
def PhiInst (I : Inst) (fl : Flags) (κ : Pos → Geo.Kind Nat) : Prop :=
  ∃ (pw : Nat → Pos → Bool) (J : Justification Pos) (sg : Pos → Option Nat),
    PhiSol Mode.formula I.cfg fl I.pins κ pw J ∧ VocabCore I κ pw J sg

/-- Within the dumped `max_blocks` (no bound when there is none). -/
def Within (I : Inst) (κ : Pos → Geo.Kind Nat) : Prop :=
  ∀ b, I.maxBlocks = some b → cost I κ ≤ b

/-! ## The mirror tuples of a dump -/

/-- Group `g` of rule "대칭 제거" mirrors by `mirrorOf I g` (`mirror_tuples`: 0 is `flip_x`,
1 is `flip_y`, 2 is both). -/
def mirrorOf (I : Inst) : Nat → HInv
  | 0 => mirrorX I.W
  | 1 => mirrorY I.L
  | _ => mirrorXY I.W I.L

/-- The tuples `mirror_tuples` builds for group `g` from a cell order: the cells the mirror
moves, numbered in order, with their images. -/
def groupTuples (I : Inst) (ord : List Pos) (g : Nat) : List (Nat × Nat × Pos × Pos) :=
  ((ord.filter fun c => c != (mirrorOf I g).σ c).zipIdx).map fun (c, i) =>
    (g, i, c, (mirrorOf I g).σ c)

/-- The groups that occur in the dump, in order. -/
def Inst.mirrorGroups (I : Inst) : List Nat := (I.mirror.map (·.1)).eraseDups

/-- `length_first`: cells sorted by `(y, z, x)`. -/
def yzxLe (a b : Pos) : Bool :=
  a.y < b.y || (a.y == b.y && (a.z < b.z || (a.z == b.z && a.x ≤ b.x)))

/-- The cell orders `mirror_tuples` may use. Only the tuple list matters for the proofs. -/
def Inst.mirrorOrders (I : Inst) : List (List Pos) := [I.cells, I.cells.mergeSort yzxLe]

/-- The instance is symmetric under `H`: lever sites and output sites are mapped to sites. -/
def Inst.symOk (I : Inst) (H : HInv) : Bool :=
  I.switchSite.all (fun (c, a, k) => I.isSwitchSite (H.σ c) (H.gA a) k) &&
  I.outputSite.all (fun (o, c) => I.outputSiteAt o (H.σ c))

/--
**The mirror check `cnf-check` prints.** Every group's mirror keeps the instance, and the
dumped tuples are exactly the groups' `groupTuples` for one cell order.
-/
def Inst.mirrorOk (I : Inst) : Bool :=
  I.mirrorGroups.all (fun g => I.symOk (mirrorOf I g)) &&
  I.mirrorOrders.any (fun ord => decide (I.mirror = I.mirrorGroups.flatMap (groupTuples I ord)))

/-! ## Symmetry facts -/

theorem inside_mirrorOf (I : Inst) (g : Nat) (p : Pos) :
    I.inside ((mirrorOf I g).σ p) = I.inside p := by
  obtain ⟨x, y, z⟩ := p
  apply Bool.eq_iff_iff.mpr
  match g with
  | 0 => simp [mirrorOf, mirrorX, Inst.inside]; omega
  | 1 => simp [mirrorOf, mirrorY, Inst.inside]; omega
  | n + 2 => simp [mirrorOf, mirrorXY, Inst.inside]; omega

theorem outputSiteAt_mem {I : Inst} {o : Nat} {c : Pos} (h : I.outputSiteAt o c = true) :
    (o, c) ∈ I.outputSite := by
  unfold Inst.outputSiteAt at h
  obtain ⟨⟨o', c'⟩, hm, he⟩ := List.any_eq_true.mp h
  simp only [Bool.and_eq_true, beq_iff_eq] at he
  obtain ⟨rfl, rfl⟩ := he
  exact hm

theorem outputSiteAt_of_mem {I : Inst} {o : Nat} {c : Pos} (h : (o, c) ∈ I.outputSite) :
    I.outputSiteAt o c = true :=
  List.any_eq_true.mpr ⟨_, h, by simp⟩

theorem isSwitchSite_of_mem {I : Inst} {c : Pos} {a : Attach} {k : Nat}
    (h : (c, a, k) ∈ I.switchSite) : I.isSwitchSite c a k = true :=
  List.any_eq_true.mpr ⟨_, h, by simp⟩

section Sym

variable {I : Inst} {H : HInv}

theorem site_sym (h : I.symOk H = true) (c : Pos) (a : Attach) (k : Nat) :
    I.isSwitchSite (H.σ c) (H.gA a) k = I.isSwitchSite c a k := by
  simp only [Inst.symOk, Bool.and_eq_true, List.all_eq_true] at h
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro hs
    have := h.1 _ (isSwitchSite_mem hs)
    simpa [H.σ_σ, H.gA_gA] using this
  · intro hs
    exact h.1 _ (isSwitchSite_mem hs)

theorem out_sym (h : I.symOk H = true) (o : Nat) (c : Pos) :
    I.outputSiteAt o (H.σ c) = I.outputSiteAt o c := by
  simp only [Inst.symOk, Bool.and_eq_true, List.all_eq_true] at h
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro hs
    have := h.2 _ (outputSiteAt_mem hs)
    simpa [H.σ_σ] using this
  · intro hs
    exact h.2 _ (outputSiteAt_mem hs)

/-- A symmetric instance's pins are their own mirror image. -/
theorem pins_map (h : I.symOk H = true) (hbox : ∀ p, I.inside (H.σ p) = I.inside p) :
    I.pins.map H = I.pins := by
  simp only [Pins.map, Inst.pins]
  congr 1
  · funext p; rw [hbox]
  · funext c a k; rw [site_sym h]
  · funext o c; rw [out_sym h]

end Sym

/-! ## The vocabulary and the cost are mirror invariant -/

section Map

variable {I : Inst} {H : HInv}

theorem kmOf_gK_air (k : Geo.Kind Nat) : (kmOf (H.gK k) != .air) = (kmOf k != .air) := by
  cases k <;> rfl

theorem obsKind_map (hbox : ∀ p, I.inside (H.σ p) = I.inside p) (o : Nat) (c : Pos)
    (k : Geo.Kind Nat) : obsKind I o (H.σ c) (kmOf (H.gK k)) = obsKind I o c (kmOf k) := by
  unfold obsKind
  split
  · congr 1
    · cases k <;> rfl
    · have key : ∀ e : Dir4,
          I.inside (I.st4 (H.σ c) (H.g e).opposite) = I.inside (I.st4 c e.opposite) := by
        intro e
        simp only [Inst.st4, inside_st]
        rw [← step4_eq, ← step4_eq, H.opp_g, H.step4_σ, hbox]
      rw [← H.any4]
      congr 1
      funext d
      rw [key]
      congr 1
      cases k <;> apply Bool.eq_iff_iff.mpr <;> simp [kmOf, HInv.gK]
      exact ⟨fun h => H.g_inj h, fun h => h ▸ rfl⟩
  · split
    · cases k <;> rfl
    · cases k <;> rfl

/-- **The vocabulary restrictions are closed under a symmetry of the instance.** -/
theorem VocabCore.map (hsym : I.symOk H = true) (hbox : ∀ p, I.inside (H.σ p) = I.inside p)
    {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool} {J : Justification Pos}
    {sg : Pos → Option Nat} (h : VocabCore I κ pw J sg) :
    VocabCore I (H.kmap κ) (fun q c => pw q (H.σ c)) (justMap H.σ J) (fun c => sg (H.σ c)) where
  sgBox p hp := h.sgBox _ (by rw [hbox]; exact hp)
  sgDom p j hj := h.sgDom _ j hj
  airNone p hp := by
    simp only [HInv.kmap]
    rw [H.gK_eq_iff]
    exact h.airNone _ (by rw [hbox]; exact hp)
  label q hq p := h.label q hq (H.σ p)
  unpSolid p hp := by
    have := h.unpSolid (H.σ p) hp
    simp [HInv.kmap, this, HInv.gK]
  unpJ p := h.unpJ (H.σ p)
  switchSig p a k hk := by
    rw [HInv.kmap_switch] at hk
    exact h.switchSig _ _ _ hk
  torchSig p a ha := by
    simp only [HInv.kmap] at ha
    rw [H.gK_eq_iff] at ha
    exact h.torchSig _ _ ha
  noGiven p := h.noGiven (H.σ p)
  observed o ho := by
    obtain ⟨c, hc, hs, hk, j, hj, hsg⟩ := h.observed o ho
    refine ⟨H.σ c, mem_cells.mpr (by rw [hbox]; exact mem_cells.mp hc),
      by rw [out_sym hsym]; exact hs, ?_, j, hj, by simp [H.σ_σ, hsg]⟩
    simp only [HInv.kmap, H.σ_σ]
    rw [obsKind_map hbox]
    exact hk

/-- **The block count is mirror invariant.** -/
theorem cost_map (hW : I.WF) (hbox : ∀ p, I.inside (H.σ p) = I.inside p)
    (κ : Pos → Geo.Kind Nat) : cost I (H.kmap κ) = cost I κ := by
  unfold cost
  simp only [HInv.kmap, kmOf_gK_air]
  have hperm : (I.cells.map H.σ).Perm I.cells := by
    rw [List.perm_ext_iff_of_nodup (List.Pairwise.map _ (fun a b hab e => hab (H.σ_inj e))
      hW.cellsNodup) hW.cellsNodup]
    intro x
    simp only [List.mem_map, mem_cells]
    constructor
    · rintro ⟨y, hy, rfl⟩; rw [hbox]; exact hy
    · intro hx; exact ⟨H.σ x, by rw [hbox]; exact hx, H.σ_σ x⟩
  have := (hperm.filter (fun c => kmOf (κ c) != .air)).length_eq
  rw [List.filter_map, List.length_map] at this
  exact this

end Map

/-- **`PhiInst` is closed under a symmetry of the instance** (`PhiSol.map` of the Φ mirror
closure, with the vocabulary restrictions carried along). -/
theorem phiInst_map {I : Inst} {H : HInv} {fl : Flags} (hsym : I.symOk H = true)
    (hbox : ∀ p, I.inside (H.σ p) = I.inside p) {κ : Pos → Geo.Kind Nat}
    (h : PhiInst I fl κ) : PhiInst I fl (H.kmap κ) := by
  obtain ⟨pw, J, sg, hP, hV⟩ := h
  have hP' := hP.map H
  rw [pins_map hsym hbox] at hP'
  exact ⟨_, _, _, hP', hV.map hsym hbox⟩

/-! ## The lex-leader rule from the bit key -/

/-- The bit the rule compares: torch (`mirror_torches`) or filled. -/
def mbit (I : Inst) (k : Geo.Kind Nat) : Bool :=
  if I.mirrorTorches then torchBit k else fillBit k

theorem mirrorBit_eq (I : Inst) (κ : Pos → Geo.Kind Nat) (c : Pos) :
    mirrorBit I κ c = mbit I (κ c) := by
  unfold mirrorBit mbit
  split <;> cases κ c <;> rfl

theorem mbit_gK (I : Inst) (G : HInv) (k : Geo.Kind Nat) : mbit I (G.gK k) = mbit I k := by
  unfold mbit; split
  · exact torchBit_gK G k
  · exact fillBit_gK G k

/-- In a lex-ordered pair, a position whose prefix agrees has `x ≤ y`. -/
theorem lexLe_get : ∀ (xs ys : List Bool), lexLe xs ys = true →
    ∀ i (hx : i < xs.length) (hy : i < ys.length), (∀ j (hj : j < i), xs[j]'(by omega) = ys[j]'(by omega)) →
      xs[i] = true → ys[i] = true
  | [], _, _, i, hx, _, _, _ => absurd hx (by simp)
  | _ :: _, [], _, i, _, hy, _, _ => absurd hy (by simp)
  | x :: xs, y :: ys, h, i, hx, hy, hpre, hxi => by
    simp only [lexLe, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', bne_iff_ne,
      ne_eq] at h
    cases i with
    | zero =>
      simp only [List.getElem_cons_zero] at hxi ⊢
      rcases h.1 with h1 | h1
      · rw [hxi] at h1; cases h1
      · exact h1
    | succ i =>
      have h0 := hpre 0 (by omega)
      simp only [List.getElem_cons_zero] at h0
      have hl : lexLe xs ys = true := by
        rcases h.2 with h2 | h2
        · exact absurd h0 h2
        · exact h2
      simp only [List.getElem_cons_succ] at hxi ⊢
      exact lexLe_get xs ys hl i (by simpa using hx) (by simpa using hy)
        (fun j hj => by simpa using hpre (j + 1) (by omega)) hxi

theorem mem_groupTuples {I : Inst} {ord : List Pos} {g g' i : Nat} {c m : Pos}
    (h : (g', i, c, m) ∈ groupTuples I ord g) :
    g' = g ∧ m = (mirrorOf I g).σ c ∧
      ∃ hi : i < (ord.filter fun c => c != (mirrorOf I g).σ c).length,
        c = (ord.filter fun c => c != (mirrorOf I g).σ c)[i] := by
  unfold groupTuples at h
  obtain ⟨⟨c0, i0⟩, hz, he⟩ := List.mem_map.mp h
  simp only [Prod.mk.injEq] at he
  obtain ⟨rfl, rfl, rfl, rfl⟩ := he
  have := List.mem_zipIdx hz
  simp only [Nat.zero_le, true_and, Nat.zero_add, Nat.sub_zero] at this
  exact ⟨rfl, rfl, this.1, this.2⟩

theorem groupTuples_get (I : Inst) (ord : List Pos) (g j : Nat)
    (hj : j < (ord.filter fun c => c != (mirrorOf I g).σ c).length) :
    (g, j, (ord.filter fun c => c != (mirrorOf I g).σ c)[j],
      (mirrorOf I g).σ (ord.filter fun c => c != (mirrorOf I g).σ c)[j]) ∈ groupTuples I ord g := by
  unfold groupTuples
  apply List.mem_map.mpr
  refine ⟨((ord.filter fun c => c != (mirrorOf I g).σ c)[j], j), ?_, rfl⟩
  have hl : j < ((ord.filter fun c => c != (mirrorOf I g).σ c).zipIdx).length := by simpa using hj
  have := List.getElem_mem hl
  rw [List.getElem_zipIdx] at this
  simpa using this

/-- **The lex-leader rule holds when the key does not grow under any group's mirror.** -/
theorem mirrorLex_of_key {I : Inst} {ord : List Pos}
    (hord : I.mirror = I.mirrorGroups.flatMap (groupTuples I ord)) (κ : Pos → Geo.Kind Nat)
    (hK : ∀ g ∈ I.mirrorGroups,
      key ord (mbit I) κ ≤ key ord (mbit I) ((mirrorOf I g).kmap κ)) : MirrorLex I κ := by
  intro g i c m hmem hsame hc
  have hmem' := hmem
  rw [hord] at hmem'
  obtain ⟨g0, hg0, hmem'⟩ := List.mem_flatMap.mp hmem'
  obtain ⟨rfl, rfl, hi, rfl⟩ := mem_groupTuples hmem'
  have hchain := (chainSat_iff_key ord (mbit I) (mirrorOf I g) (mbit_gK I _) κ).mpr (hK g hg0)
  rw [chainSat_iff_lexLe] at hchain
  unfold rustXs rustYs at hchain
  have := lexLe_get _ _ hchain i (by simpa using hi) (by simpa using hi) ?_ ?_
  · simpa [mirrorBit_eq] using this
  · intro j hj
    have hjm : (g, j, (ord.filter fun c => c != (mirrorOf I g).σ c)[j]'(by omega),
        (mirrorOf I g).σ ((ord.filter fun c => c != (mirrorOf I g).σ c)[j]'(by omega))) ∈
          I.mirror := by
      rw [hord]; exact List.mem_flatMap.mpr ⟨g, hg0, groupTuples_get I ord g j (by omega)⟩
    simp only [sameOf, List.all_eq_true] at hsame
    have := hsame _ hjm
    simp only [beq_self_eq_true, Bool.true_and, Bool.or_eq_true, Bool.not_eq_true',
      decide_eq_false_iff_not, Nat.not_lt, beq_iff_eq] at this
    rcases this with h | h
    · omega
    · simpa [mirrorBit_eq] using h
  · simpa [mirrorBit_eq] using hc

/-! ## Dropping the lex-leader part of `Vocab` -/

/--
**Every in-vocabulary layout within the budget has a lex-leader one within the budget.**
For a well-formed instance that passes the mirror check, the Φ of the instance with its
vocabulary (`PhiInst`) is closed under each group's box mirror, which keeps the block count,
so the lex-leader of the orbit (smallest key `key ord (mbit I)`) satisfies the rule's
clauses (`mirrorLex_of_key`): `lex_leader_partial`.
-/
theorem exists_mirrorLex {I : Inst} {fl : Flags} (hW : I.WF) (hm : I.mirrorOk = true)
    {κ : Pos → Geo.Kind Nat} (hκ : PhiInst I fl κ) (hw : Within I κ) :
    ∃ κ', PhiInst I fl κ' ∧ MirrorLex I κ' ∧ Within I κ' := by
  simp only [Inst.mirrorOk, Bool.and_eq_true, List.all_eq_true, List.any_eq_true,
    decide_eq_true_eq] at hm
  obtain ⟨hsyms, ord, -, hord⟩ := hm
  have hP := lex_leader_partial (S := PhiInst I fl) (cost := cost I) (key ord (mbit I))
    (I.mirrorGroups.map fun g => (mirrorOf I g).kmap)
    (by
      intro G hG κ hκ
      obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hG
      exact phiInst_map (hsyms g hg) (inside_mirrorOf I g) hκ)
    (by
      intro G hG κ
      obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hG
      exact Nat.le_of_eq (cost_map hW (inside_mirrorOf I g) κ))
    (MirrorLex I)
    (fun κ h => mirrorLex_of_key hord κ (fun g hg => h _ (List.mem_map.mpr ⟨g, hg, rfl⟩)))
  obtain ⟨κ', h1, h2, h3⟩ := hP κ hκ
  exact ⟨κ', h1, h2, fun b hb => Nat.le_trans h3 (hw b hb)⟩

/-- The budget question is the same with or without the lex-leader rule. -/
theorem within_iff_mirrorLex {I : Inst} {fl : Flags} (hW : I.WF) (hm : I.mirrorOk = true) :
    (∃ κ, PhiInst I fl κ ∧ Within I κ) ↔ (∃ κ, PhiInst I fl κ ∧ MirrorLex I κ ∧ Within I κ) :=
  ⟨fun ⟨_, hκ, hw⟩ => exists_mirrorLex hW hm hκ hw, fun ⟨κ, hκ, _, hw⟩ => ⟨κ, hκ, hw⟩⟩

/-! ## End to end -/

/--
**No layout of the instance's Φ within the budget.** If `cnf-check` accepts the dump
(`r.ok`), the instance is well formed (`Inst.wf`) and passes the mirror check
(`Inst.mirrorOk`), and Lean's verified LRAT checker accepts a refutation of the final CNF,
then no Kind assignment of `PhiInst d.inst fl` (default-mode `PhiSol` with the vocabulary
restrictions, any optional rule groups `fl`) uses at most `max_blocks` blocks. Neither
`LateHold` nor the mirror lex-leader rule is a hypothesis.
-/
theorem no_phiInst_of_lrat {d : Dump} {finalCnf : Array (List Lit)} {numVars : Nat}
    {r : Report} (h : check d finalCnf numVars = .ok r) (hok : r.ok = true)
    (hwf : d.inst.wf = true) (hm : d.inst.mirrorOk = true)
    (proof : Array Std.Tactic.BVDecide.LRAT.IntAction)
    (hl : Std.Tactic.BVDecide.LRAT.check proof (dimacsCnf finalCnf.toList) = true)
    (fl : Flags) : ¬ ∃ κ, PhiInst d.inst fl κ ∧ Within d.inst κ := by
  rintro ⟨κ, hκ, hw⟩
  obtain ⟨κ', ⟨pw, J, sg, hP, hV⟩, hlex, hw'⟩ := exists_mirrorLex (Inst.wf_spec hwf) hm hκ hw
  exact no_phi_layout_of_lrat_wf' h hok hwf proof hl hP (vocab_of_core hV hlex) hw'

end RedstoneFormal.CnfGround
