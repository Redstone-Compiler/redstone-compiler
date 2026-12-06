import RedstoneFormal.SearchSpec

/-!
# Track S0: proof trees and their proven checker

A proof tree refutes "some layout realizing instance `I` has at most `b` blocks"
(`NoLayoutWithin`, `SearchSpec.lean`). The checker walks the tree with a partial
assignment `d : Dom`, starting from `baseDom I`. The invariant is: every realizing
world within budget that extends `d` leads to `False`.

**Grammar** (`Tree`):

* `split p m yes no` — exhaustive binary split of cell `p`: `yes` sees `d p ∩ m`,
  `no` sees `d p ∖ m`. Multi-way splits are chains of `split`. No side condition:
  every kind is in `m` or not.
* `prop r p t` — run propagator number `r` of the registry (`Propagator`) at cell
  `p`. It returns a cell `q` and a mask `m`; `t` sees `d` with `q` narrowed to `m`.
  Each registered propagator carries its own soundness proof (`Propagator.sound`).
  Two are registered: `pruneUnsupported` (drop kinds whose support cell cannot be
  solid) and `forceSupport` (when every allowed kind of `p` needs a solid block in
  the same direction, make that cell solid).
* Leaves:
  * `empty p` — `d p = 0`;
  * `budget` — more than `b` cells of the box exclude air;
  * `levers` — fewer than `n` cells allow a switch;
  * `noOut` — some output exists and no cell allows dust, a torch or a repeater;
  * `noTorch k x y` — output `k` is not monotone (`x ⊆ y`, `f x`, `¬ f y`) and no
    cell allows a torch (`torch_of_not_monotone`);
  * `bound fuel` — the static bound `blockBoundSupp` already exceeds `b`
    (`block_bound_support_staged`).

**Theorem (`check_sound`).** `check I b t = true → NoLayoutWithin I b`.

The propagator registry is the seam for track S1: a Rust propagator translated by
Aeneas becomes one more `Propagator` whose `sound` field is proved in
`formal-aeneas/`; trees name it by its registry index.
-/

namespace RedstoneFormal.Search

open RedstoneFormal.Physics RedstoneFormal.Domain

/-! ## Propagators -/

/--
A propagator: from a partial assignment and a cell, a cell `q` and a mask `m` that
contains the kind at `q` of every realizing world extending the assignment.
-/
structure Propagator where
  name : String
  run : Instance → Dom → Pos → Option (Pos × Nat)
  sound : ∀ (I : Instance) (d : Dom) (p q : Pos) (m : Nat) (w : World),
    run I d p = some (q, m) → Ext d w → Realizes I w → m.testBit (kindIdx (w q)) = true

/-- The kinds of `d p` whose support cell (if any) still allows a solid block. -/
def pruneMask (d : Dom) (p : Pos) : Nat :=
  toMask (fun i => match needs (kindOf i) with
    | none => true
    | some e => (d (p.step e)).testBit (kindIdx .solid)) numKinds

theorem pruneMask_sound {d : Dom} {w : World} (hext : Ext d w) (hsup : Supported w) (p : Pos) :
    (pruneMask d p).testBit (kindIdx (w p)) = true := by
  simp only [pruneMask, testBit_toMask, kindIdx_lt, decide_true, Bool.true_and, kindOf_kindIdx]
  cases hn : needs (w p) with
  | none => rfl
  | some e =>
    simp only
    have := hext (p.step e)
    rwa [hsup p e hn] at this

/-- **Support pruning.** Remove from `p` every kind whose support block cannot be solid. -/
def pruneUnsupported : Propagator where
  name := "prune-unsupported"
  run _ d p := some (p, pruneMask d p)
  sound := by
    intro I d p q m w hrun hext hreal
    simp only [Option.some.injEq, Prod.mk.injEq] at hrun
    obtain ⟨rfl, rfl⟩ := hrun
    exact pruneMask_sound hext hreal.supported _

/-- Every kind allowed at `p` needs a solid block toward `e`. -/
def allNeed (d : Dom) (p : Pos) (e : Dir6) : Bool :=
  (List.range numKinds).all fun i => !(d p).testBit i || needs (kindOf i) == some e

/-- The first direction every allowed kind of `p` needs, if any. -/
def commonNeed (d : Dom) (p : Pos) : Option Dir6 := Dir6.all.find? (allNeed d p)

theorem allNeed_sound {d : Dom} {w : World} (hext : Ext d w) {p : Pos} {e : Dir6}
    (h : allNeed d p e = true) : needs (w p) = some e := by
  have := List.all_eq_true.1 h (kindIdx (w p)) (List.mem_range.2 (kindIdx_lt _))
  simpa [hext p, kindOf_kindIdx] using this

/-- **Forced support.** If every allowed kind of `p` hangs on the block toward `e`, that block is solid. -/
def forceSupport : Propagator where
  name := "force-support"
  run _ d p := (commonNeed d p).map fun e => (p.step e, solidMask)
  sound := by
    intro I d p q m w hrun hext hreal
    simp only [Option.map_eq_some_iff, Prod.mk.injEq] at hrun
    obtain ⟨e, he, rfl, rfl⟩ := hrun
    have hall : allNeed d p e = true := List.find?_some he
    rw [hreal.supported p e (allNeed_sound hext hall)]
    decide

/-- The registered propagators; trees refer to them by index. -/
def props : List Propagator := [pruneUnsupported, forceSupport]

/-! ## Trees -/

inductive Tree where
  | bound (fuel : Nat)
  | budget
  | levers
  | noOut
  | noTorch (k x y : Nat)
  | empty (p : Pos)
  | prop (r : Nat) (p : Pos) (t : Tree)
  | split (p : Pos) (m : Nat) (yes no : Tree)
  /-- Track S1 (`SearchCheckS1.lean`): run the whole-box support/attachment
  propagation of `SearchCore.lean` (the Lean twin of Rust `exact_core::propagate`)
  and continue with `t`. `checkAt` rejects it. -/
  | fix (t : Tree)
  /-- Track S1 leaf: that propagation empties the assignment. `checkAt` rejects it. -/
  | dead
  deriving Repr, Inhabited

/-- Output masks over the `2 ^ n` input cases. -/
def outMasks (I : Instance) : List Nat := I.outs.map fun f => toMask f (2 ^ I.n)

/-- Cells of the box that exclude air. -/
def forcedCount (I : Instance) (d : Dom) : Nat :=
  (I.box.cells.filter fun p => !(d p).testBit (kindIdx .air)).length

/-- Cells of the box that allow some kind of `mask`. -/
def allowCount (I : Instance) (d : Dom) (mask : Nat) : Nat :=
  (I.box.cells.filter fun p => d p &&& mask != 0).length

/-- Output `k` is true on `x`, false on `y`, and `x ⊆ y` bitwise. -/
def notMonoAt (I : Instance) (k x y : Nat) : Bool :=
  decide (x &&& y = x) &&
    match I.outs[k]? with
    | some f => f x && !f y
    | none => false

/-- Leaf conditions. -/
def leafOk (I : Instance) (b : Nat) (d : Dom) : Tree → Bool
  | .bound fuel => decide (1 ≤ I.n) && decide (b < blockBoundSupp I.n (outMasks I) fuel)
  | .budget => decide (b < forcedCount I d)
  | .levers => decide (allowCount I d switchMask < I.n)
  | .noOut => !I.outs.isEmpty && allowCount I d outMask == 0
  | .noTorch k x y => notMonoAt I k x y && allowCount I d torchMask == 0
  | .empty p => d p == 0
  | _ => false

/-- The checker, from a partial assignment, with propagator registry `reg`. -/
def checkAt (reg : List Propagator) (I : Instance) (b : Nat) : Dom → Tree → Bool
  | d, .prop r p t =>
    match reg[r]? with
    | none => false
    | some P =>
      match P.run I d p with
      | none => false
      | some (q, m) => checkAt reg I b (d.restrict q m) t
  | d, .split p m yes no =>
    checkAt reg I b (d.restrict p m) yes && checkAt reg I b (d.restrict p (allKinds ^^^ m)) no
  | d, t => leafOk I b d t

/-- The checker with any registry; S1 adds Aeneas-translated propagators here. -/
def checkWith (reg : List Propagator) (I : Instance) (b : Nat) (t : Tree) : Bool :=
  checkAt reg I b (baseDom I) t

/-- **The checker**, with the registered propagators `props`. -/
def check (I : Instance) (b : Nat) (t : Tree) : Bool := checkWith props I b t

/-- Number of nodes. -/
def Tree.size : Tree → Nat
  | .prop _ _ t => t.size + 1
  | .split _ _ yes no => yes.size + no.size + 1
  | .fix t => t.size + 1
  | _ => 1

/-! ## Soundness of the leaves -/

section Leaves

variable {I : Instance} {w : World} {d : Dom}

theorem filter_length_le {α : Type} {l : List α} {f g : α → Bool} (h : ∀ a ∈ l, f a = true → g a = true) :
    (l.filter f).length ≤ (l.filter g).length := by
  induction l with
  | nil => simp
  | cons a l ih =>
    have ih' := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    by_cases hf : f a = true
    · simp [hf, h a (List.mem_cons_self ..) hf]; omega
    · simp only [List.filter_cons, hf, Bool.false_eq_true, ite_false]
      split <;> simp <;> omega

theorem budget_sound (hext : Ext d w) : forcedCount I d ≤ blocks w I.box.cells := by
  apply filter_length_le
  intro p _ hp
  simp only [Bool.not_eq_true'] at hp
  simp only [bne_iff_ne, ne_eq]
  intro ha
  have := hext p
  rw [ha] at this
  rw [this] at hp
  cases hp

/-- Every cell holding a kind of `mask` is counted by `allowCount`. -/
theorem allow_mem (hreal : Realizes I w) (hext : Ext d w) {mask : Nat} {p : Pos}
    (hm : mask.testBit (kindIdx (w p)) = true) (hna : w p ≠ .air) :
    p ∈ I.box.cells.filter fun p => d p &&& mask != 0 := by
  simp only [List.mem_filter, bne_iff_ne, ne_eq]
  exact ⟨hreal.mem_cells hna, and_ne_zero_of_testBit (hext p) hm⟩

theorem allowCount_zero (hreal : Realizes I w) (hext : Ext d w) {mask : Nat}
    (h : allowCount I d mask = 0) {p : Pos} (hm : mask.testBit (kindIdx (w p)) = true)
    (hna : w p ≠ .air) : False := by
  have := allow_mem hreal hext hm hna
  unfold allowCount at h
  rw [List.length_eq_zero_iff] at h
  rw [h] at this
  cases this

theorem levers_sound (hreal : Realizes I w) (hext : Ext d w) : I.n ≤ allowCount I d switchMask := by
  have hcopy := hreal
  obtain ⟨-, -, -, -, -, ls, -, -, hll, hln, hlen, -⟩ := hcopy
  rw [← hlen]
  apply hln.length_le_of_subset
  intro p hp
  obtain ⟨a, ha⟩ := hll.switch p hp
  exact allow_mem hreal hext (by rw [ha]; exact switchMask_testBit a) (by simp [ha])

theorem noOut_sound (hreal : Realizes I w) (hext : Ext d w) (hne : I.outs ≠ [])
    (h : allowCount I d outMask = 0) : False := by
  have hcopy := hreal
  obtain ⟨-, -, -, -, -, ls, enc, outs, -, -, -, -, -, hmap, hout⟩ := hcopy
  cases outs with
  | nil => exact hne (by simp [← hmap])
  | cons of _ =>
    have ho := (hout of (List.mem_cons_self ..)).1
    refine allowCount_zero hreal hext h (outMask_testBit ho) ?_
    rcases ho with h | ⟨_, h⟩ | ⟨_, h⟩ <;> simp [h]

theorem obsAt_mono {o : Pos} (ho : OutCell w o) : MonoObs w (obsAt w o) := by
  intro s s' hss hk
  rcases ho with h | ⟨e, h⟩ | ⟨a, h⟩
  · have := monoObs_dust (w := w) (o := o) (by simp [h, Block.isDust])
    simp only [obsAt, h, Block.isDust, ite_true] at hk ⊢
    exact this s s' hss hk
  · have := monoObs_lit (w := w) (o := o) (by simp [h, isGate])
    simp only [obsAt, h, Block.isDust, Bool.false_eq_true, ite_false] at hk ⊢
    exact this s s' hss hk
  · have := monoObs_lit (w := w) (o := o) (by simp [h, isGate])
    simp only [obsAt, h, Block.isDust, Bool.false_eq_true, ite_false] at hk ⊢
    exact this s s' hss hk

theorem noTorch_sound (hreal : Realizes I w) (hext : Ext d w) {k x y : Nat}
    (hnm : notMonoAt I k x y = true) (h : allowCount I d torchMask = 0) : False := by
  have hfin := hreal.finite
  have hcopy := hreal
  obtain ⟨-, -, -, -, -, ls, enc, outs, hll, -, -, henc, -, hmap, hout⟩ := hcopy
  simp only [notMonoAt, Bool.and_eq_true, decide_eq_true_eq] at hnm
  obtain ⟨hxy, hf⟩ := hnm
  cases hk : I.outs[k]? with
  | none => rw [hk] at hf; cases hf
  | some f =>
    rw [hk] at hf
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hf
    obtain ⟨hfx, hfy⟩ := hf
    have hfmem : f ∈ I.outs := List.mem_of_getElem? hk
    rw [← hmap] at hfmem
    obtain ⟨⟨o, f'⟩, hof, rfl⟩ := List.mem_map.1 hfmem
    obtain ⟨ho, himp⟩ := hout _ hof
    have hle : InputLE w (enc x) (enc y) := by
      intro p a hp hx
      obtain ⟨kk, -, hb⟩ := henc p (hll.all p a hp)
      rw [hb] at hx ⊢
      have := congrArg (fun z => z.testBit kk) hxy
      simp only [Nat.testBit_and, hx, Bool.true_and] at this
      exact this
    obtain ⟨p, a, hp⟩ := torch_of_not_monotone hfin (obsAt_mono ho) himp hle hfx hfy
    exact allowCount_zero hreal hext h (by rw [hp]; exact torchMask_testBit a) (by simp [hp])

theorem bound_sound (hreal : Realizes I w) (hn : 1 ≤ I.n) (fuel : Nat) :
    blockBoundSupp I.n (outMasks I) fuel ≤ blocks w I.box.cells := by
  have hfin := hreal.finite
  have hcopy := hreal
  obtain ⟨-, ⟨i0, stage, hst⟩, hatt, hdust, -, ls, enc, outs, hll, hln, hlen, henc, hex, hmap,
    hout⟩ := hcopy
  let ts := I.box.cells.filter fun p => (w p).isTorch
  have htl : TorchList w ts := by
    refine ⟨fun p hp => List.mem_filter.2 ⟨hreal.mem_cells ?_, hp⟩, fun t ht => (List.mem_filter.1 ht).2⟩
    intro ha; rw [ha] at hp; cases hp
  have htn : ts.Nodup := List.Pairwise.sublist List.filter_sublist (Box.cells_nodup _)
  have := block_bound_support_staged hfin hst htl htn hll hln hlen hn hatt hdust henc hex outs hout fuel
  have hm : (outs.map fun of => toMask of.2 (2 ^ I.n)) = outMasks I := by
    rw [outMasks, ← hmap, List.map_map]; rfl
  rwa [hm] at this

end Leaves

/-! ## Soundness of the checker -/

theorem checkAt_sound {reg : List Propagator} {I : Instance} {b : Nat} {w : World}
    (hreal : Realizes I w) (hb : blocks w I.box.cells ≤ b) :
    ∀ (t : Tree) (d : Dom), checkAt reg I b d t = true → Ext d w → False := by
  intro t
  induction t with
  | bound fuel =>
    intro d h _
    simp only [checkAt, leafOk, Bool.and_eq_true, decide_eq_true_eq] at h
    have := bound_sound hreal h.1 fuel
    omega
  | budget =>
    intro d h hext
    simp only [checkAt, leafOk, decide_eq_true_eq] at h
    have := budget_sound (I := I) hext
    omega
  | levers =>
    intro d h hext
    simp only [checkAt, leafOk, decide_eq_true_eq] at h
    have := levers_sound hreal hext
    omega
  | noOut =>
    intro d h hext
    simp only [checkAt, leafOk, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
      List.isEmpty_eq_false_iff] at h
    exact noOut_sound hreal hext h.1 h.2
  | noTorch k x y =>
    intro d h hext
    simp only [checkAt, leafOk, Bool.and_eq_true, beq_iff_eq] at h
    exact noTorch_sound hreal hext h.1 h.2
  | empty p =>
    intro d h hext
    simp only [checkAt, leafOk, beq_iff_eq] at h
    have := hext p
    rw [h] at this
    simp at this
  | prop r p t ih =>
    intro d h hext
    simp only [checkAt] at h
    cases hP : reg[r]? with
    | none => rw [hP] at h; cases h
    | some P =>
      rw [hP] at h
      simp only at h
      cases hrun : P.run I d p with
      | none => rw [hrun] at h; cases h
      | some qm =>
        obtain ⟨q, m⟩ := qm
        rw [hrun] at h
        exact ih _ h (hext.restrict (P.sound I d p q m w hrun hext hreal))
  | fix t _ =>
    intro d h _
    simp [checkAt, leafOk] at h
  | dead =>
    intro d h _
    simp [checkAt, leafOk] at h
  | split p m yes no ihy ihn =>
    intro d h hext
    simp only [checkAt, Bool.and_eq_true] at h
    cases hm : m.testBit (kindIdx (w p)) with
    | true => exact ihy _ h.1 (hext.restrict hm)
    | false =>
      refine ihn _ h.2 (hext.restrict ?_)
      simp [Nat.testBit_xor, allKinds_testBit, hm]

/--
**Soundness of the search checker.** A tree accepted for instance `I` and budget `b`
shows that no layout realizing `I` (`Realizes`: a staged S0 world in the box with
the hypotheses of `block_bound_support_staged` and `RepeaterOnSolid`) has at most
`b` non-air blocks.
-/
theorem checkWith_sound {reg : List Propagator} {I : Instance} {b : Nat} {t : Tree}
    (h : checkWith reg I b t = true) : NoLayoutWithin I b := by
  rintro ⟨w, hreal, hb⟩
  exact checkAt_sound hreal hb t _ h (ext_baseDom hreal)

theorem check_sound {I : Instance} {b : Nat} {t : Tree} (h : check I b t = true) :
    NoLayoutWithin I b :=
  checkWith_sound h

/--
**Optimality.** An accepted tree at budget `b` and a realizing layout with `b + 1`
blocks make `b + 1` the minimum.
-/
theorem optimal_of_check {I : Instance} {b : Nat} {t : Tree} (h : check I b t = true)
    {w : World} (_hw : Realizes I w) (hcount : blocks w I.box.cells = b + 1) :
    (∀ w', Realizes I w' → b + 1 ≤ blocks w' I.box.cells) ∧ blocks w I.box.cells = b + 1 := by
  refine ⟨fun w' hw' => ?_, hcount⟩
  apply Classical.byContradiction
  intro hlt
  exact check_sound h ⟨w', hw', by omega⟩

/-! ## Examples (kernel evaluation) -/

/-- The inverter instance of the A tier: box 1x3x2, one lever, output `¬a`. -/
def inverter132 : Instance := ⟨⟨1, 3, 2⟩, 1, [fun x => !x.testBit 0]⟩

/-- The static bound closes budget 2 at the root (the optimum is 3). -/
theorem inverter132_bound_leaf : check inverter132 2 (.bound 6) = true := by decide +kernel

theorem inverter132_no_two_blocks : NoLayoutWithin inverter132 2 :=
  check_sound inverter132_bound_leaf

/-- A one-cell box: a lone torch has no support (`prune-unsupported` empties the
cell), and a torch-free layout cannot invert (`noTorch`). -/
def inverter111 : Instance := ⟨⟨1, 1, 1⟩, 1, [fun x => !x.testBit 0]⟩

theorem inverter111_tree :
    check inverter111 5
      (.split ⟨0, 0, 0⟩ torchMask (.prop 0 ⟨0, 0, 0⟩ (.empty ⟨0, 0, 0⟩)) (.noTorch 0 0 1)) = true := by
  decide +kernel

theorem inverter111_none : NoLayoutWithin inverter111 5 := check_sound inverter111_tree

end RedstoneFormal.Search
