import RedstoneFormal.CnfCompose
import RedstoneFormal.Domain.PhiMirror

/-!
# Track V-CNF2, part 2: from a `PhiSol` layout to an atom valuation

`CnfCompose.check_sound` turns an atom valuation that satisfies every regrounded rule
item into a model of the final CNF. This file builds that valuation from a layout:

* `nuOf I κ sg J`: `Kind[c] is m` from the Kind assignment `κ`, `Sig[c] is Carry(j)` from
  a signal labelling `sg`, `Rank[c] ≥ v` / `Stage[c] ≥ v` / `Contrib` from the
  justification variables `J` of `PhiSol`, `Same[g, i]` from the mirror rows;
* `Vocab`: what the CNF asks beyond `PhiSol` (every occupied cell carries one class of
  the instance, the constant-off class only on blocks, levers carry their input class,
  torches never carry the constant-off class, outputs are observed at an allowed cell
  with an allowed kind, the mirror lex-leader rule) — the vocabulary restriction;
* `decl_hold`, `early_hold`: the declaration families (choices and integer chains) and
  the rule families that read no `Feeds` relation hold, **proved** from `PhiSol` and
  `Vocab`;
* the three families over `Feeds` (soundness, justification, coverage) need the
  agreement of the rsdsl `Feeds` contributions with `Geo.feeds`; they are the remaining
  hypothesis `LateHold` (see `docs/cnf_grounding_check.md` §6).
-/

namespace RedstoneFormal.CnfGround

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.PhiMirror

/-! ## Instance facts checked at run time -/

/-- Facts about the instance the proofs read: the cell list enumerates distinct box cells,
the Kind domains, lever sites and mirror rows have no repeats. `cnf-check` evaluates it. -/
def Inst.wf (I : Inst) : Bool :=
  I.cells.all I.inside && decide I.cells.Nodup &&
  I.cells.all (fun c => decide (I.kindDomain c).Nodup) &&
  decide I.switchSite.Nodup &&
  decide (I.mirror.map fun (g, i, _, _) => (g, i)).Nodup

structure Inst.WF (I : Inst) : Prop where
  cellsInside : ∀ c ∈ I.cells, I.inside c = true
  cellsNodup : I.cells.Nodup
  domNodup : ∀ c ∈ I.cells, (I.kindDomain c).Nodup
  sitesNodup : I.switchSite.Nodup
  mirrorNodup : (I.mirror.map fun (g, i, _, _) => (g, i)).Nodup

theorem Inst.wf_spec {I : Inst} (h : I.wf = true) : I.WF := by
  simp only [Inst.wf, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩ := h
  exact ⟨h1, h2, h3, h4, h5⟩

/-! ## The atom valuation of a layout -/

/-- rsdsl `Kind` member of a Lean `Kind`. -/
def kmOf : Geo.Kind Nat → KM
  | .air => .air
  | .solid => .solid
  | .dust => .dust
  | .torch a => .torch a
  | .repeater d => .repeater d
  | .switch a k => .switch a k

/-- The mirror rule's per-cell bit (occupied, or a torch with `mirror_torches`). -/
def mirrorBit (I : Inst) (κ : Pos → Geo.Kind Nat) (c : Pos) : Bool :=
  if I.mirrorTorches then isTorch (kmOf (κ c)) else kmOf (κ c) != .air

/-- `Same[g, i]`: the mirror rows of group `g` before position `i` agree. -/
def sameOf (I : Inst) (κ : Pos → Geo.Kind Nat) (g i : Nat) : Bool :=
  I.mirror.all fun (g', i', c, m) => !(g' == g && i' < i) || mirrorBit I κ c == mirrorBit I κ m

open Classical in
/-- **The atom valuation of a layout.** -/
noncomputable def nuOf (I : Inst) (κ : Pos → Geo.Kind Nat) (sg : Pos → Option Nat)
    (J : Justification Pos) : Atom → Bool
  | .kind c m => if I.inside c then kmOf (κ c) == m else m == .air
  | .sig c j => if I.inside c then sg c == j else j.isNone
  | .rank c v => I.inside c && decide (v ≤ J.rank c)
  | .stage c v => I.inside c && decide (v ≤ J.stage c)
  | .contrib s t f j => I.inside s && I.inside t && decide (J.contrib ⟨s, t, f, j⟩)
  | .same g i => sameOf I κ g i

theorem nuOf_outside (I : Inst) (κ : Pos → Geo.Kind Nat) (sg : Pos → Option Nat)
    (J : Justification Pos) : Outside I (nuOf I κ sg J) := by
  intro x b h
  cases x with
  | kind c m =>
    simp only [outsideOf] at h; split at h
    · simp at h
    · rename_i hc; simp only [Option.some.injEq] at h; subst h; simp [nuOf, hc]
  | sig c j =>
    simp only [outsideOf] at h; split at h
    · simp at h
    · rename_i hc; simp only [Option.some.injEq] at h; subst h; simp [nuOf, hc]
  | rank c v =>
    simp only [outsideOf] at h; split at h
    · simp at h
    · rename_i hc; simp only [Option.some.injEq] at h; subst h; simp [nuOf, hc]
  | stage c v =>
    simp only [outsideOf] at h; split at h
    · simp at h
    · rename_i hc; simp only [Option.some.injEq] at h; subst h; simp [nuOf, hc]
  | contrib s t f j =>
    simp only [outsideOf] at h; split at h
    · simp at h
    · rename_i hc; simp only [Option.some.injEq] at h; subst h
      simp only [nuOf]; simp only [Bool.not_eq_true] at hc; rw [hc]; rfl
  | same g i => simp [outsideOf] at h

/-! ## Evaluating the rsdsl vocabulary -/

/-- The power of a labelled cell in case `k`. -/
def pwOf (I : Inst) (sg : Pos → Option Nat) (k : Nat) (c : Pos) : Bool :=
  match sg c with
  | some j => I.onCase j k
  | none => false

section Eval

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {sg : Pos → Option Nat} {J : Justification Pos}

/-- What evaluation needs: nothing outside the box, every kind in its rsdsl domain,
every class in range. -/
structure Fits (I : Inst) (κ : Pos → Geo.Kind Nat) (sg : Pos → Option Nat) : Prop where
  box : ∀ p, I.inside p = false → κ p = .air
  sgBox : ∀ p, I.inside p = false → sg p = none
  dom : ∀ p, I.inside p = true → kmOf (κ p) ∈ I.kindDomain p
  sgDom : ∀ p j, sg p = some j → j < I.classes

theorem eval_kindIs (hF : Fits I κ sg) (p : Pos) (m : KM) :
    (kindIs I p m).eval (nuOf I κ sg J) = (kmOf (κ p) == m) := by
  unfold kindIs
  cases hp : I.inside p
  · simp only [Bool.false_eq_true, if_false, RF.eval_c, hF.box p hp, kmOf]
    cases m <;> rfl
  · simp only [if_true]
    split
    · simp [nuOf, hp]
    · rename_i hm
      simp only [RF.eval_c]
      have := hF.dom p hp
      cases e : (kmOf (κ p) == m)
      · rfl
      · simp only [beq_iff_eq] at e; rw [e] at this; exact absurd this (by simpa using hm)

theorem eval_kindAny (hF : Fits I κ sg) (p : Pos) (P : KM → Bool) :
    (kindAny I p P).eval (nuOf I κ sg J) = P (kmOf (κ p)) := by
  unfold kindAny
  cases hp : I.inside p
  · simp only [Bool.false_eq_true, if_false, RF.eval_c, hF.box p hp, kmOf]
  · simp only [if_true, RF.eval_or, List.any_map, Function.comp_def, RF.eval_atom, nuOf, hp]
    have hd := hF.dom p hp
    apply Bool.eq_iff_iff.mpr
    simp only [List.any_eq_true, List.mem_filter, beq_iff_eq]
    constructor
    · rintro ⟨m, ⟨_, hm⟩, rfl⟩; exact hm
    · intro h; exact ⟨_, ⟨hd, h⟩, rfl⟩

theorem eval_carries (hF : Fits I κ sg) (c : Pos) (j : Nat) :
    (carries c j).eval (nuOf I κ sg J) = (sg c == some j) := by
  unfold carries
  cases hp : I.inside c
  · simp [nuOf, hp, hF.sgBox c hp]
  · simp [nuOf, hp]

theorem eval_powered (hF : Fits I κ sg) (k : Nat) (c : Pos) :
    (powered I k c).eval (nuOf I κ sg J) = pwOf I sg k c := by
  unfold powered pwOf
  simp only [RF.eval_named, RF.eval_or, List.any_map, Function.comp_def, eval_carries hF]
  cases h : sg c with
  | none => simp
  | some j =>
    have hj := hF.sgDom c j h
    apply Bool.eq_iff_iff.mpr
    simp only [List.any_eq_true, List.mem_filter, List.mem_range, beq_iff_eq, Option.some.injEq]
    constructor
    · rintro ⟨j', ⟨_, hon⟩, rfl⟩; exact hon
    · intro hon; exact ⟨j, ⟨hj, hon⟩, rfl⟩

/-- `Unpowered[c]`: the cell carries a constant-off class. -/
def unpOf (I : Inst) (sg : Pos → Option Nat) (c : Pos) : Bool :=
  match sg c with
  | some j => I.unpowered.contains j
  | none => false

theorem eval_unpowered (hF : Fits I κ sg) (c : Pos) :
    (unpoweredF I c).eval (nuOf I κ sg J) = unpOf I sg c := by
  unfold unpoweredF unpOf
  simp only [RF.eval_named, RF.eval_or, List.any_map, Function.comp_def, eval_carries hF]
  cases h : sg c with
  | none => simp
  | some j =>
    apply Bool.eq_iff_iff.mpr
    simp only [List.any_eq_true, beq_iff_eq, Option.some.injEq, List.contains_iff_mem]
    constructor
    · rintro ⟨j', hj', rfl⟩; exact hj'
    · intro hj; exact ⟨j, hj, rfl⟩

theorem inside_nowhere (I : Inst) : I.inside Inst.nowhere = false := by
  simp [Inst.inside, Inst.nowhere]

/-- `step` through rsdsl's `none` cell lands on the same kind as the plain step. -/
theorem kind_st (hF : Fits I κ sg) (p : Pos) (d : Dir6) : κ (I.st p d) = κ (p.step d) := by
  unfold Inst.st
  split
  · rfl
  · rename_i h
    rw [hF.box _ (inside_nowhere I), hF.box _ (by simpa using h)]

theorem sg_st (hF : Fits I κ sg) (p : Pos) (d : Dir6) : sg (I.st p d) = sg (p.step d) := by
  unfold Inst.st
  split
  · rfl
  · rename_i h
    rw [hF.sgBox _ (inside_nowhere I), hF.sgBox _ (by simpa using h)]

theorem pwOf_st (hF : Fits I κ sg) (k : Nat) (p : Pos) (d : Dir6) :
    pwOf I sg k (I.st p d) = pwOf I sg k (p.step d) := by
  simp only [pwOf, sg_st hF]

end Eval

/-! ## Declarations: choices and integer chains -/

theorem chainOk_of_get {ν : Atom → Bool} : ∀ (xs : List Atom),
    (∀ i (h : i + 1 < xs.length), ν xs[i + 1] = true → ν xs[i] = true) → ChainOk ν xs
  | [], _ => trivial
  | [_], _ => trivial
  | x :: y :: rest, h => by
    refine ⟨fun hy => h 0 (by simp) hy, chainOk_of_get (y :: rest) fun i hi hv => ?_⟩
    exact h (i + 1) (by simp at hi ⊢; omega) hv

theorem chain_range {ν : Atom → Bool} (f : Nat → Atom) (n : Nat)
    (h : ∀ v, v + 1 < n → ν (f (v + 1)) = true → ν (f v) = true) :
    ChainOk ν ((List.range n).map f) := by
  apply chainOk_of_get
  intro i hi hv
  simp only [List.length_map, List.length_range] at hi
  simp only [List.getElem_map, List.getElem_range] at hv ⊢
  exact h i hi hv

theorem filter_length_one {α : Type} [DecidableEq α] : ∀ {l : List α} {x : α}, l.Nodup → x ∈ l →
    (l.filter (fun m => decide (x = m))).length = 1
  | [], _, _, hx => by simp at hx
  | y :: ys, x, hn, hx => by
    rw [List.nodup_cons] at hn
    by_cases e : x = y
    · subst e
      have : ys.filter (fun m => decide (x = m)) = [] := by
        rw [List.filter_eq_nil_iff]; intro m hm; simp only [decide_eq_true_eq]
        intro e; subst e; exact hn.1 hm
      simp [List.filter_cons, this]
    · have hx' : x ∈ ys := by simpa [e] using hx
      simp only [List.filter_cons, e, decide_false, Bool.false_eq_true, if_false]
      exact filter_length_one hn.2 hx'

theorem nodup_map_some : ∀ (l : List Nat), l.Nodup → (l.map some).Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
    rw [List.nodup_cons] at h
    simp only [List.map_cons, List.nodup_cons, List.mem_map, Option.some.injEq, not_exists,
      not_and]
    exact ⟨fun y hy e => h.1 (e ▸ hy), nodup_map_some xs h.2⟩

theorem sigDomain_nodup (I : Inst) : I.sigDomain.Nodup := by
  unfold Inst.sigDomain
  rw [List.nodup_cons]
  exact ⟨by simp, nodup_map_some _ List.nodup_range⟩

section Decl

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {sg : Pos → Option Nat} {J : Justification Pos}

/-- **The declaration families hold** (Kind and Sig are one-hot, Rank and Stage are order
encodings). -/
theorem decl_hold (hW : I.WF) (hF : Fits I κ sg) :
    FamiliesHold (nuOf I κ sg J) (declFamilies I) := by
  intro fam hfam it hit
  simp only [declFamilies, List.mem_cons, List.not_mem_nil, or_false] at hfam
  rcases hfam with rfl | rfl | rfl | rfl
  · simp only [List.mem_map] at hit
    obtain ⟨c, hc, rfl⟩ := hit
    have hin := hW.cellsInside c hc
    simp only [Item.Holds, List.filter_map, List.length_map]
    have : ((I.kindDomain c).filter ((nuOf I κ sg J) ∘ Atom.kind c)) =
        (I.kindDomain c).filter (fun m => decide (kmOf (κ c) = m)) := by
      apply List.filter_congr; intro m _; simp only [Function.comp_apply, nuOf, hin, if_true]; rw [Bool.eq_iff_iff]; simp
    rw [this]
    exact filter_length_one (hW.domNodup c hc) (hF.dom c hin)
  · simp only [List.mem_map] at hit
    obtain ⟨c, hc, rfl⟩ := hit
    have hin := hW.cellsInside c hc
    simp only [Item.Holds, List.filter_map, List.length_map]
    have : (I.sigDomain.filter ((nuOf I κ sg J) ∘ Atom.sig c)) =
        I.sigDomain.filter (fun m => decide (sg c = m)) := by
      apply List.filter_congr; intro m _; simp only [Function.comp_apply, nuOf, hin, if_true]; rw [Bool.eq_iff_iff]; simp
    rw [this]
    apply filter_length_one (sigDomain_nodup I)
    unfold Inst.sigDomain
    cases h : sg c with
    | none => simp
    | some j => simp [hF.sgDom c j h]
  · simp only [List.mem_map] at hit
    obtain ⟨c, hc, rfl⟩ := hit
    simp only [Item.Holds]
    apply chain_range (fun v => Atom.rank c (v + 1))
    intro v _ hv
    simp only [nuOf, Bool.and_eq_true, decide_eq_true_eq] at hv ⊢
    exact ⟨hv.1, by omega⟩
  · simp only [List.mem_map] at hit
    obtain ⟨c, hc, rfl⟩ := hit
    simp only [Item.Holds]
    apply chain_range (fun v => Atom.stage c (v + 1))
    intro v _ hv
    simp only [nuOf, Bool.and_eq_true, decide_eq_true_eq] at hv ⊢
    exact ⟨hv.1, by omega⟩

end Decl

/-! ## `PhiSol` of a dumped instance, and the vocabulary restriction -/

/-- The instance's public interface as `PhiSol` pins (classes and cases are numbers). -/
def Inst.pins (I : Inst) : Pins Nat Nat (Fin I.outputs) where
  inside p := I.inside p = true
  on j q := I.onCase j q
  input k := k ∈ I.inputClass ∧ k ∈ I.present
  inSite c a k := I.isSwitchSite c a k = true
  outSite o c := I.outputSiteAt o.val c = true
  outClass o := ((I.outputClass.find? (·.1 == o.val)).map (·.2)).getD 0

/-- The default-mode order configuration of the dump (`merged_dust()` off). -/
def Inst.cfg (I : Inst) : OrderConfig := ⟨I.rankLevels, I.stageLevels, false⟩

/-- No optional rule groups (no `timing`, no lazy loop clauses, no dust clause): the
fewest demands, so a refutation is about the largest `PhiSol` set. -/
def flags0 : Flags := ⟨false, false, false⟩

/-- The kinds an output may be observed on (rsdsl `Observe`, default outputs). -/
def obsKind (I : Inst) (o : Nat) (c : Pos) (m : KM) : Bool :=
  if I.driving.contains o then
    isTorch m || Dir4.all.any (fun d => !I.inside (I.st4 c d.opposite) && m == .repeater d)
  else if I.solidOutput.contains o then m == .solid
  else m == .dust || isRepeater m || isTorch m

/--
**The vocabulary restriction.** What the CNF demands of a layout beyond `PhiSol`: a signal
labelling `sg` (one class of the instance per filled cell, `pw` its truth table), the
constant-off classes only on blocks, levers labelled with their input class, torches with
a class that is not constant off, no `given` cells, each output observed at an allowed cell
on an allowed kind with its class, and the mirror lex-leader rule.
-/
structure Vocab (I : Inst) (κ : Pos → Geo.Kind Nat) (pw : Nat → Pos → Bool)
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
  lex : ∀ g i c m, (g, i, c, m) ∈ I.mirror → sameOf I κ g i = true →
    mirrorBit I κ c = true → mirrorBit I κ m = true

/-- The number of filled cells, the block objective. -/
def cost (I : Inst) (κ : Pos → Geo.Kind Nat) : Nat := (I.cells.filter fun c => kmOf (κ c) != .air).length

section FromPhi

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool} {J : Justification Pos}
  {sg : Pos → Option Nat}

theorem inside_st (I : Inst) (p : Pos) (d : Dir6) : I.inside (I.st p d) = I.inside (p.step d) := by
  unfold Inst.st; split
  · rfl
  · rename_i h; rw [inside_nowhere]; simpa using h

theorem decode_solid {p : Pos} : (decode κ p).isSolid = true ↔ κ p = .solid := by
  simp only [decode]; cases κ p <;> simp [decodeKind, Block.isSolid]

theorem inside_of_solid (hbox : ∀ p, I.inside p = false → κ p = .air) {p : Pos}
    (h : κ p = .solid) : I.inside p = true := by
  cases e : I.inside p
  · rw [hbox p e] at h; cases h
  · rfl

/-- `PhiSol` and the labelling put every kind in its rsdsl domain. -/
theorem fits_of_phi {m : Mode} {fl : Flags}
    (hP : PhiSol m I.cfg fl I.pins κ pw J) (hV : Vocab I κ pw J sg) : Fits I κ sg where
  box p hp := hP.box p (by simp [Inst.pins, hp])
  sgBox := hV.sgBox
  sgDom := hV.sgDom
  dom p hp := by
    have hbox : ∀ p, I.inside p = false → κ p = .air := fun p hp => hP.box p (by simp [Inst.pins, hp])
    have below : ∀ (b : Block), decode κ p = b → (b = .dust ∨ (∃ d, b = .repeater d)) →
        I.inside (I.st p .down) = true := by
      intro b hb hk
      rw [inside_st]
      apply inside_of_solid hbox
      rw [← decode_solid]
      rcases hk with rfl | ⟨d, rfl⟩
      · exact hP.support.dust p hb
      · exact hP.support.repeater p d hb
    unfold Inst.kindDomain
    cases h : κ p with
    | air => simp [kmOf]
    | solid => simp [kmOf]
    | dust =>
      have := below .dust (by simp [decode, h, decodeKind]) (Or.inl rfl)
      simp [kmOf, this]
    | torch a =>
      have : I.inside (I.st p a.dir) = true := by
        rw [inside_st]; apply inside_of_solid hbox; rw [← decode_solid]
        exact hP.support.torch p a (by simp [decode, h, decodeKind])
      simp only [kmOf, List.mem_append, List.mem_map, List.mem_filter]
      left; left; right
      exact ⟨a, ⟨mem_Attach_all a, this⟩, rfl⟩
    | repeater d =>
      have hb := below (.repeater d) (by simp [decode, h, decodeKind]) (Or.inr ⟨d, rfl⟩)
      have hrb := hP.repeaterBox p d h
      simp only [Inst.pins] at hrb
      have h1 : I.inside (I.st4 p d) = true := by
        unfold Inst.st4; rw [inside_st]; exact hrb.1
      have h2 : I.inside (I.st4 p d.opposite) = true := by
        unfold Inst.st4; rw [inside_st]; exact hrb.2
      simp only [kmOf, List.mem_append, List.mem_map, List.mem_filter]
      left; right
      exact ⟨d, ⟨mem_Dir4_all d, by simp [hb, h1, h2]⟩, rfl⟩
    | switch a k =>
      have hs := hP.site p a k h
      simp only [Inst.pins] at hs
      have hk := hV.sgDom p k (hV.switchSig p a k h)
      simp only [kmOf, List.mem_append, List.mem_flatMap, List.mem_filterMap, List.mem_range]
      right
      exact ⟨a, mem_Attach_all a, k, hk, by simp [hs]⟩

end FromPhi

/-! ## Order encodings -/

/-- `Rank[c]` / `Stage[c]` as rsdsl reads it (0 outside the box). -/
def valIn (I : Inst) (f : Pos → Nat) (c : Pos) : Nat := if I.inside c then f c else 0

theorem eval_strictlyBelow {ν : Atom → Bool} (ge ge' : Nat → RF) (hi d xs xt : Nat) (hxs : xs ≤ hi)
    (hg : ∀ v, (ge v).eval ν = decide (v ≤ xs)) (hg' : ∀ v, (ge' v).eval ν = decide (v ≤ xt)) :
    (strictlyBelow ge ge' hi d).eval ν = decide (xs + d ≤ xt) := by
  unfold strictlyBelow
  simp only [RF.eval_and, List.all_map, Function.comp_def, RF.eval_or, RF.eval_not, hg, hg',
    List.any_cons, List.any_nil, Bool.or_false]
  apply Bool.eq_iff_iff.mpr
  simp only [List.all_eq_true, List.mem_range, Bool.or_eq_true, Bool.not_eq_true',
    decide_eq_false_iff_not, decide_eq_true_eq, Nat.not_le]
  constructor
  · intro h
    rcases h xs (by omega) with h | h
    · omega
    · exact h
  · intro h v _
    by_cases hv : v ≤ xs
    · right; omega
    · left; omega

section Order

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {sg : Pos → Option Nat} {J : Justification Pos}

theorem eval_stageGe (hb : ∀ c, J.stage c ≤ I.stageLevels) (c : Pos) (v : Nat) :
    (stageGe I c v).eval (nuOf I κ sg J) = decide (v ≤ valIn I J.stage c) := by
  unfold stageGe valIn
  have := hb c
  by_cases h0 : v = 0
  · subst h0; simp
  · simp only [beq_iff_eq, h0, if_false]
    split
    · rename_i hv; simp only [RF.eval_c]
      cases I.inside c <;> simp <;> omega
    · simp only [RF.eval_atom, nuOf]
      cases I.inside c <;> simp <;> omega

theorem eval_rankGe (hb : ∀ c, J.rank c ≤ I.rankLevels) (c : Pos) (v : Nat) :
    (rankGe I c v).eval (nuOf I κ sg J) = decide (v ≤ valIn I J.rank c) := by
  unfold rankGe valIn
  have := hb c
  by_cases h0 : v = 0
  · subst h0; simp
  · simp only [beq_iff_eq, h0, if_false]
    split
    · rename_i hv; simp only [RF.eval_c]
      cases I.inside c <;> simp <;> omega
    · simp only [RF.eval_atom, nuOf]
      cases I.inside c <;> simp <;> omega

theorem valIn_le {f : Pos → Nat} {hi : Nat} (hb : ∀ c, f c ≤ hi) (c : Pos) : valIn I f c ≤ hi := by
  unfold valIn; split
  · exact hb c
  · omega

theorem eval_stageLt (hb : ∀ c, J.stage c ≤ I.stageLevels) (s t : Pos) :
    (stageLt I s t).eval (nuOf I κ sg J) = decide (valIn I J.stage s < valIn I J.stage t) :=
  eval_strictlyBelow _ _ _ 1 _ _ (valIn_le hb s) (eval_stageGe hb s) (eval_stageGe hb t)

theorem eval_stageLe (hb : ∀ c, J.stage c ≤ I.stageLevels) (s t : Pos) :
    (stageLe I s t).eval (nuOf I κ sg J) = decide (valIn I J.stage s ≤ valIn I J.stage t) := by
  rw [stageLe, eval_strictlyBelow _ _ _ 0 _ _ (valIn_le hb s) (eval_stageGe hb s) (eval_stageGe hb t)]
  simp

theorem eval_rankLt (hb : ∀ c, J.rank c ≤ I.rankLevels) (s t : Pos) :
    (rankLt I s t).eval (nuOf I κ sg J) = decide (valIn I J.rank s < valIn I J.rank t) :=
  eval_strictlyBelow _ _ _ 1 _ _ (valIn_le hb s) (eval_rankGe hb s) (eval_rankGe hb t)

end Order

/-! ## The rules that read no `Feeds` relation -/

theorem filter_unique {α : Type} [DecidableEq α] {l : List α} {p : α → Bool} {x : α} (hn : l.Nodup)
    (hx : x ∈ l) (hpx : p x = true) (hu : ∀ y ∈ l, p y = true → y = x) : (l.filter p).length = 1 := by
  have : l.filter p = l.filter (fun y => decide (x = y)) := by
    apply List.filter_congr
    intro y hy
    cases hp : p y
    · simp only [Bool.false_eq_true, false_eq_decide_iff]
      intro e; subst e; rw [hpx] at hp; cases hp
    · simp [hu y hy hp]
  rw [this]; exact filter_length_one hn hx

theorem filter_filterMap_length {α β : Type} (l : List α) (f : α → Option β) (q : β → Bool) :
    ((l.filterMap f).filter q).length = (l.filter fun x => (f x).any q).length := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.filterMap_cons, List.filter_cons]
    cases h : f x with
    | none => simp [ih]
    | some y => cases hq : q y <;> simp [List.filter_cons, hq, ih]

theorem mem_of_map_nodup {α β : Type} {f : α → β} : ∀ {l : List α}, (l.map f).Nodup →
    ∀ {x y}, x ∈ l → y ∈ l → f x = f y → x = y
  | [], _, _, _, hx, _, _ => by simp at hx
  | z :: zs, hn, x, y, hx, hy, he => by
    simp only [List.map_cons, List.nodup_cons, List.mem_map, not_exists, not_and] at hn
    rcases List.mem_cons.mp hx with rfl | hx' <;> rcases List.mem_cons.mp hy with rfl | hy'
    · rfl
    · exact absurd he.symm (hn.1 y hy')
    · exact absurd he (hn.1 x hx')
    · exact mem_of_map_nodup hn.2 hx' hy' he

theorem decode_eq_iff {κ : Pos → Geo.Kind Nat} {p : Pos} {b : Block} :
    decode κ p = b ↔ (match b with
      | .air => κ p = .air | .solid => κ p = .solid | .dust => κ p = .dust
      | .torch a => κ p = .torch a | .repeater d => κ p = .repeater d
      | .switch a => ∃ k, κ p = .switch a k) := by
  simp only [decode]
  cases κ p <;> cases b <;> simp [decodeKind]

theorem kmOf_eq_switch_iff (k' : Geo.Kind Nat) (a : Attach) (k : Nat) :
    kmOf k' = .switch a k ↔ k' = .switch a k := by
  cases k' <;> simp [kmOf]

@[simp] theorem kmOf_air' : kmOf (.air : Geo.Kind Nat) = .air := rfl
@[simp] theorem kmOf_solid' : kmOf (.solid : Geo.Kind Nat) = .solid := rfl
@[simp] theorem kmOf_dust' : kmOf (.dust : Geo.Kind Nat) = .dust := rfl
@[simp] theorem kmOf_torch' (a : Attach) : kmOf (.torch a : Geo.Kind Nat) = .torch a := rfl
@[simp] theorem kmOf_repeater' (d : Dir4) : kmOf (.repeater d : Geo.Kind Nat) = .repeater d := rfl
@[simp] theorem kmOf_switch' (a : Attach) (k : Nat) : kmOf (.switch a k) = .switch a k := rfl
@[simp] theorem kmOf_eq_air (k : Geo.Kind Nat) : kmOf k = .air ↔ k = .air := by
  cases k <;> simp
@[simp] theorem kmOf_eq_solid (k : Geo.Kind Nat) : kmOf k = .solid ↔ k = .solid := by
  cases k <;> simp
@[simp] theorem kmOf_eq_dust (k : Geo.Kind Nat) : kmOf k = .dust ↔ k = .dust := by
  cases k <;> simp
@[simp] theorem kmOf_eq_torch (k : Geo.Kind Nat) (a : Attach) : kmOf k = .torch a ↔ k = .torch a := by
  cases k <;> simp
@[simp] theorem kmOf_eq_repeater (k : Geo.Kind Nat) (d : Dir4) :
    kmOf k = .repeater d ↔ k = .repeater d := by
  cases k <;> simp

theorem or_of_eq {α : Type} {a b : α} {P : Prop} (h : a = b → P) : ¬a = b ∨ P :=
  (Classical.em (a = b)).elim (fun e => Or.inr (h e)) Or.inl

section Early

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool} {J : Justification Pos}
  {sg : Pos → Option Nat}

theorem supp_down (hP : Support (decode κ)) {c : Pos}
    (h : κ c = .dust ∨ (∃ d, κ c = .repeater d) ∨ κ c = .torch .floor) :
    κ (c.step .down) = .solid := by
  rw [← decode_solid]
  rcases h with h | ⟨d, h⟩ | h
  · exact hP.dust c (by simp [decode, h, decodeKind])
  · exact hP.repeater c d (by simp [decode, h, decodeKind])
  · exact hP.torch c .floor (by simp [decode, h, decodeKind])

theorem supp_dir (hP : Support (decode κ)) {c : Pos} {a : Attach}
    (h : κ c = .torch a ∨ ∃ k, κ c = .switch a k) : κ (c.step a.dir) = .solid := by
  rw [← decode_solid]
  rcases h with h | ⟨k, h⟩
  · exact hP.torch c a (by simp [decode, h, decodeKind])
  · exact hP.switch c a (by simp [decode, h, decodeKind])

theorem isSwitchSite_mem {c : Pos} {a : Attach} {k : Nat} (h : I.isSwitchSite c a k = true) :
    (c, a, k) ∈ I.switchSite := by
  unfold Inst.isSwitchSite at h
  obtain ⟨⟨c', a', k'⟩, hm, he⟩ := List.any_eq_true.mp h
  simp only [Bool.and_eq_true, beq_iff_eq] at he
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ := he
  exact hm

theorem mirrorBit_eval (hF : Fits I κ sg) (c : Pos) :
    (if I.mirrorTorches then kindAny I c isTorch else .not (kindIs I c .air)).eval
      (nuOf I κ sg J) = mirrorBit I κ c := by
  unfold mirrorBit
  split
  · exact eval_kindAny hF c isTorch
  · simp only [RF.eval_not, eval_kindIs hF]
    cases kmOf (κ c) <;> rfl

/--
**The early families hold.** Every rule of `earlyFamilies` (support, attachment, one lever
per input, the block budget, signals of filled cells, constant-off blocks, lever and torch
signals, repeater locks, lever sides, the torch rule with its stage, the mirror rule and
the outputs) holds for the valuation of a `PhiSol` layout with the vocabulary restriction
and at most `b` filled cells, `b` the dumped `max_blocks`.
-/
theorem early_hold {m : Mode} {fl : Flags} (hW : I.WF)
    (hP : PhiSol m I.cfg fl I.pins κ pw J) (hV : Vocab I κ pw J sg)
    (hcost : ∀ b, I.maxBlocks = some b → cost I κ ≤ b) :
    FamiliesHold (nuOf I κ sg J) (earlyFamilies I) := by
  have hF := fits_of_phi hP hV
  have hsup := hP.support
  intro fam hfam it hit
  simp only [earlyFamilies, List.mem_cons, List.not_mem_nil, or_false] at hfam
  rcases hfam with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · -- support below
    obtain ⟨c, _, rfl⟩ := List.mem_map.mp hit
    simp only [Item.Holds, RF.eval_imp, eval_kindAny hF, eval_kindIs hF, kind_st hF]
    cases h : κ c <;> simp [isRepeater] <;>
      first
      | exact supp_down hsup (by simp [h])
      | (refine or_of_eq fun e => ?_; subst e; exact supp_down hsup (by simp [h]))
  · -- attachment
    simp only [List.mem_flatMap] at hit
    obtain ⟨c, _, a, _, hit⟩ := hit
    rw [List.mem_append] at hit
    rcases hit with hit | hit
    · split at hit
      · simp only [List.mem_singleton] at hit; subst hit
        simp only [Item.Holds, RF.eval_imp, eval_kindIs hF, kind_st hF]
        cases h : κ c <;> simp
        rename_i a'; refine or_of_eq fun e => ?_; subst e
        exact supp_dir hsup (Or.inl h)
      · simp at hit
    · simp only [List.mem_singleton] at hit; subst hit
      simp only [Item.Holds, RF.eval_imp, eval_kindAny hF, eval_kindIs hF, kind_st hF]
      cases h : κ c <;> simp [isSwitchA]
      rename_i a' k; refine or_of_eq fun e => ?_; subst e
      exact supp_dir hsup (Or.inr ⟨k, h⟩)
  · -- one lever per input
    obtain ⟨k, _, hit⟩ := List.mem_filterMap.mp hit
    split at hit
    · rename_i hk
      simp only [Option.some.injEq] at hit; subst hit
      simp only [Bool.and_eq_true, List.contains_iff_mem] at hk
      simp only [Item.Holds, CardHolds]
      rw [filter_filterMap_length]
      obtain ⟨c, a, hca⟩ := hP.inputs k hk
      have hs := hP.site c a k hca
      simp only [Inst.pins] at hs
      have key : ∀ x : Pos × Attach × Nat,
          ((if x.2.2 == k then some (kindIs I x.1 (KM.switch x.2.1 k)) else none).any
            (RF.eval (nuOf I κ sg J))) = decide (x = (c, a, k)) := by
        rintro ⟨c', a', k'⟩
        simp only
        by_cases e : k' = k
        · subst e
          simp only [beq_self_eq_true, if_true, Option.any_some, eval_kindIs hF]
          apply Bool.eq_iff_iff.mpr
          simp only [beq_iff_eq, kmOf_eq_switch_iff, decide_eq_true_eq, Prod.mk.injEq, and_true]
          constructor
          · intro h'
            have := hP.unique c' c a' a k' h' hca
            subst this
            rw [hca] at h'; cases h'; exact ⟨rfl, rfl⟩
          · rintro ⟨rfl, rfl⟩; exact hca
        · simp [e]
      have : (I.switchSite.filter fun x =>
          (if x.2.2 == k then some (kindIs I x.1 (KM.switch x.2.1 k)) else none).any
            (RF.eval (nuOf I κ sg J))) = I.switchSite.filter (fun x => decide ((c, a, k) = x)) := by
        apply List.filter_congr; intro x _; rw [key x]; simp [eq_comm]
      rw [this, filter_length_one hW.sitesNodup (isSwitchSite_mem hs)]
      rfl
    · simp at hit
  · -- block budget
    split at hit
    · rename_i b hb
      simp only [List.mem_singleton] at hit; subst hit
      simp only [Item.Holds, CardHolds, List.filter_map, List.length_map]
      have := hcost b hb
      unfold cost at this
      have e : (I.cells.filter (RF.eval (nuOf I κ sg J) ∘ fun c => RF.not (kindIs I c .air))) =
          I.cells.filter (fun c => kmOf (κ c) != .air) := by
        apply List.filter_congr; intro c _
        simp only [Function.comp_apply, RF.eval_not, eval_kindIs hF]; rfl
      rw [e]; exact_mod_cast this
    · simp at hit
  · -- filled cells carry a signal
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hit
    have hin := hW.cellsInside c hc
    simp only [Item.Holds, RF.eval_iff, eval_kindIs hF, RF.eval_atom, nuOf, hin, if_true]
    have := hV.airNone c hin
    cases hk : κ c <;> cases hs : sg c <;> simp_all
  · -- constant-off only on blocks
    obtain ⟨c, _, rfl⟩ := List.mem_map.mp hit
    simp only [Item.Holds, RF.eval_imp, RF.eval_or, eval_unpowered hF, eval_kindIs hF,
      List.any_cons, List.any_nil, RF.eval_c, Bool.or_false]
    cases h : unpOf I sg c
    · rfl
    · simp [hV.unpSolid c h, kmOf]
  · -- levers carry their class
    obtain ⟨⟨c, a, k⟩, _, rfl⟩ := List.mem_map.mp hit
    simp only [Item.Holds, RF.eval_imp, eval_kindIs hF, eval_carries hF]
    cases h : kmOf (κ c) == KM.switch a k
    · rfl
    · simp only [beq_iff_eq, kmOf_eq_switch_iff] at h
      simp [hV.switchSig c a k h]
  · -- torches carry a class that is not constant off
    obtain ⟨c, _, rfl⟩ := List.mem_map.mp hit
    simp only [Item.Holds, RF.eval_imp, eval_kindAny hF, RF.eval_and, RF.eval_or, RF.eval_not,
      eval_unpowered hF, List.all_cons, List.all_nil, Bool.and_true, List.any_map,
      Function.comp_def, eval_carries hF]
    cases h : κ c <;> simp [isTorch]
    rename_i a
    obtain ⟨hs, hu⟩ := hV.torchSig c a h
    obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp hs
    refine ⟨⟨j, hV.sgDom c j hj, by simp [hj]⟩, by simpa using hu⟩
  · -- repeater locks
    simp only [List.mem_flatMap, List.mem_map] at hit
    obtain ⟨c, _, d, _, p, hp, rfl⟩ := hit
    simp only [Item.Holds, RF.eval_not, RF.eval_and, List.all_cons, List.all_nil, Bool.and_true,
      eval_kindIs hF, Inst.st4, kind_st hF]
    have := hP.noLock c d p hp
    rw [decode_eq_iff, decode_eq_iff] at this
    simp only [Pos.step4] at this
    cases h1 : κ c <;> simp
    rename_i d'
    refine or_of_eq fun e => ?_; subst e
    intro h2
    exact this ⟨h1, h2⟩
  · -- lever sides
    simp only [List.mem_flatMap] at hit
    obtain ⟨c, _, a, _, hit⟩ := hit
    split at hit
    · simp at hit
    · simp only [List.mem_flatMap] at hit
      obtain ⟨d, _, hit⟩ := hit
      split at hit
      · simp at hit
      · rename_i hd
        have hdne : d ≠ a.dir := by simpa using hd
        rw [List.mem_append, List.mem_map, List.mem_map] at hit
        -- the lever condition
        have hsw : ∀ k, κ c = .switch a k → (∀ b, κ ((c.step d).step b.dir.opposite) ≠ .torch b) ∧
            (∀ e, ¬ (κ (c.step d) = .solid ∧ κ ((c.step d).step4 e) = .repeater e.opposite)) := by
          intro k hk
          have := hP.noSwitchSide c a d (by simp [decode, hk, decodeKind]) hdne
          refine ⟨fun b hb => this.1 b ?_, fun e he => this.2 e ?_⟩
          · simp [decode, hb, decodeKind]
          · simp [decode, he.1, he.2, decodeKind]
        -- through rsdsl's `none` cell
        have hst : ∀ (x : Dir6), κ (I.st (I.st c d) x) =
            if I.inside (c.step d) then κ ((c.step d).step x) else .air := by
          intro x
          rw [kind_st hF]
          unfold Inst.st
          split
          · rfl
          · exact hF.box _ (by
              unfold Inst.inside Inst.nowhere Pos.step; cases x <;> simp)
        have hst0 : κ (I.st c d) = if I.inside (c.step d) then κ (c.step d) else .air := by
          rw [kind_st hF]
          split
          · rfl
          · rename_i h; exact hF.box _ (by simpa using h)
        rcases hit with ⟨b, _, rfl⟩ | ⟨e, _, rfl⟩
        · simp only [Item.Holds, RF.eval_not, RF.eval_and, List.all_cons, List.all_nil,
            Bool.and_true, eval_kindAny hF, eval_kindIs hF, hst]
          cases h : κ c <;> simp [isSwitchA]
          rename_i a' k; refine or_of_eq fun e => ?_; subst e
          split
          · exact (hsw k h).1 b
          · simp
        · simp only [Item.Holds, RF.eval_not, RF.eval_and, List.all_cons, List.all_nil,
            Bool.and_true, eval_kindAny hF, eval_kindIs hF, Inst.st4, hst, hst0]
          cases h : κ c <;> simp [isSwitchA]
          rename_i a' k; refine or_of_eq fun e' => ?_; subst e'
          split
          · have := (hsw k h).2 e
            simp only [Pos.step4] at this
            by_cases h2 : κ (c.step d) = .solid
            · exact Or.inr fun h3 => this ⟨h2, h3⟩
            · exact Or.inl h2
          · simp
  · -- the torch rule and its stage
    simp only [List.mem_flatMap] at hit
    obtain ⟨c, hc, a, _, hit⟩ := hit
    have hin := hW.cellsInside c hc
    split at hit
    · simp at hit
    · rw [List.mem_append] at hit
      have htorch : ∀ q, κ c = .torch a →
          (pw q c = true ↔ ¬ pw q (c.step a.dir) = true) := by
        intro q h
        have := hP.eager.torch c q (by simp [torchesOf, decode, h, decodeKind, Block.isTorch])
        simpa [toElectrical, torchesOf, decode, h, decodeKind, Block.isTorch] using this
      rcases hit with hit | hit
      · obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hit
        rw [List.mem_range] at hk
        simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil,
          Bool.and_true, RF.eval_c, Bool.true_and, eval_kindIs hF, RF.eval_iff, eval_powered hF,
          RF.eval_not, pwOf_st hF]
        cases h : κ c <;> simp
        rename_i a'; refine or_of_eq fun e => ?_; subst e
        have := htorch k h
        rw [hV.label k hk, hV.label k hk] at this
        cases h1 : pwOf I sg k c <;> cases h2 : pwOf I sg k (c.step a'.dir) <;> simp_all
      · split at hit
        · rename_i hst
          simp only [List.mem_singleton] at hit; subst hit
          simp only [Item.Holds, RF.eval_imp, eval_kindIs hF,
            eval_stageLt (fun c => (hP.eager.bounded c).2)]
          cases h : κ c <;> simp
          rename_i a'; refine or_of_eq fun e => ?_; subst e
          have hs := hP.eager.torchStage c (by simp [torchesOf, decode, h, decodeKind, Block.isTorch])
            hst (hV.noGiven c)
          simp only [torchesOf, decode, h, decodeKind] at hs
          have hsin : I.inside (c.step a'.dir) = true := inside_of_solid hF.box (supp_dir hsup (Or.inl h))
          have hsin' : I.inside (I.st c a'.dir) = true := by rw [inside_st]; exact hsin
          unfold valIn
          rw [if_pos hsin', if_pos hin]
          unfold Inst.st; rw [if_pos hsin]; exact hs
        · simp at hit
  · -- mirror lex-leader
    simp only [List.mem_flatMap] at hit
    obtain ⟨⟨g, i, c, mm⟩, hrow, hit⟩ := hit
    rw [List.mem_append] at hit
    rcases hit with hit | hit
    · split at hit
      · rename_i hi
        simp only [List.mem_singleton] at hit; subst hit
        simp only [beq_iff_eq] at hi; subst hi
        simp only [Item.Holds, RF.eval_atom, nuOf, sameOf, List.all_eq_true]
        intro x _; simp
      · simp at hit
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hit
      rcases hit with rfl | rfl
      · simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil,
          Bool.and_true, RF.eval_atom, mirrorBit_eval hF]
        cases h1 : nuOf I κ sg J (.same g i) <;> simp
        cases h2 : mirrorBit I κ c <;> simp
        exact hV.lex g i c mm hrow (by simpa [nuOf] using h1) h2
      · simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil,
          Bool.and_true, RF.eval_atom, RF.eval_iff, mirrorBit_eval hF]
        cases h1 : nuOf I κ sg J (.same g i) <;> simp
        refine or_of_eq fun heq => ?_
        simp only [nuOf, sameOf, List.all_eq_true] at h1 ⊢
        rintro ⟨g', i', c', m'⟩ hr
        simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_false_iff, beq_iff_eq,
          decide_eq_false_iff_not, Nat.not_lt]
        by_cases hg : g' = g
        · subst hg
          by_cases hii : i' < i
          · have := h1 _ hr
            simp only [beq_self_eq_true, Bool.true_and, Bool.or_eq_true, Bool.not_eq_true',
              decide_eq_false_iff_not, hii, not_true_eq_false, false_or] at this
            right; simpa using this
          · by_cases hii' : i' = i
            · subst hii'
              have := mem_of_map_nodup hW.mirrorNodup hr hrow rfl
              simp only [Prod.mk.injEq] at this
              obtain ⟨-, -, rfl, rfl⟩ := this
              right; simpa using heq
            · left; right; omega
        · left; left; simpa using hg
  · -- outputs
    obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hit
    rw [List.mem_range] at ho
    obtain ⟨c, hc, hsite, hkind, j, hj, hsg⟩ := hV.observed o ho
    simp only [Item.Holds, RF.eval_or, List.any_map, List.any_eq_true, List.mem_filter,
      Function.comp_apply]
    refine ⟨c, ⟨hc, hsite⟩, ?_⟩
    unfold observe
    simp only [hsite, Bool.not_true, Bool.false_eq_true, if_false, RF.eval_named, RF.eval_and,
      List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true]
    constructor
    · unfold obsKind at hkind
      split
      · rename_i hd; rw [if_pos hd] at hkind
        simp only [RF.eval_or, List.any_cons, List.any_nil, Bool.or_false, eval_kindAny hF,
          List.any_filterMap, Bool.or_eq_true] at hkind ⊢
        rcases hkind with hk | hk
        · left; exact hk
        · right
          obtain ⟨d, hd4, hdd⟩ := List.any_eq_true.mp hk
          rw [Bool.and_eq_true] at hdd
          rw [List.any_eq_true]
          refine ⟨d, hd4, ?_⟩
          simp only [hdd.1, Bool.not_true, if_true, Option.any_some, eval_kindIs hF]
          exact hdd.2
      · split
        · rename_i hd hs; rw [if_neg hd, if_pos hs] at hkind
          rw [eval_kindIs hF]; exact hkind
        · rename_i hd hs; rw [if_neg hd, if_neg hs] at hkind
          rw [eval_kindAny hF]; exact hkind
    · simp only [RF.eval_or, List.any_filterMap, List.any_eq_true]
      exact ⟨(o, j), hj, by simp [eval_carries hF, hsg]⟩

end Early

/-! ## The rules that read `Feeds` -/

/--
**The `Feeds` rules over every grounded tuple** (soundness, justification and coverage of
`lateFamilies`, before the checker drops tuples it finds constantly false). This is the
remaining assumption of the layout-level end-to-end theorem: proving it needs the
agreement of `feedContribs` with the geometric `Feeds` relations and `EagerPhi`'s
soundness, justification and coverage rules (see `docs/cnf_grounding_check.md`).
-/
def LateHold (I : Inst) (ν : Atom → Bool) : Prop := FamiliesHold ν (lateFamilies I (feedTuples I))

theorem any_filterMap_transfer {α β : Type} {l1 l2 : List α} {p : α → Bool} {g : α → Option β}
    {e : β → Bool} (h : ∀ x ∈ l1, p x = true → (g x).any e = true → x ∈ l2) :
    ((l1.filter p).filterMap g).any e = true → ((l2.filter p).filterMap g).any e = true := by
  simp only [List.any_eq_true, List.mem_filterMap, List.mem_filter]
  rintro ⟨b, ⟨x, ⟨hx, hp⟩, hg⟩, he⟩
  exact ⟨b, ⟨x, ⟨h x hx hp (by simp [hg, he]), hp⟩, hg⟩, he⟩

/--
**Dropping dead tuples keeps the `Feeds` rules.** If the rules hold over every grounded
tuple, they hold over the live ones the checker keeps: a used contribution forces its
tuple formula, and a tuple whose formula holds is live (`live_complete`).
-/
theorem late_live {d : Dump} {numVars : Nat} {P : Prepared} (hp : prepare d numVars = .ok P)
    (hM : MeaningOk P.T) (hdead : P.deadOk = true) {ν : Atom → Bool} (hO : Outside d.inst ν)
    (hL : LateHold d.inst ν) : FamiliesHold ν (lateFamilies d.inst P.live) := by
  obtain ⟨_, hlv, _, hperm⟩ := prepare_spec hp
  have hsub : ∀ x ∈ P.live, x ∈ feedTuples d.inst := by
    intro x hx
    rw [hlv, List.mem_filter] at hx
    exact hperm.mem_iff.mp hx.1
  simp only [LateHold, FamiliesHold, lateFamilies, List.mem_cons, List.not_mem_nil, or_false,
    forall_eq_or_imp, forall_eq] at hL
  obtain ⟨hL1, hL2, hL3⟩ := hL
  have hused : ∀ x ∈ feedTuples d.inst,
      ν (.contrib x.1.1 x.1.2.1 x.1.2.2.1 x.1.2.2.2) = true → x ∈ P.live := by
    rintro ⟨⟨s, t, f, j⟩, r⟩ hx hc
    have := hL2 (Item.req (.imp (.atom (.contrib s t f j)) r))
      (List.mem_flatMap.mpr ⟨_, hx, by simp⟩)
    simp only [Item.Holds, RF.eval_imp, RF.eval_atom, hc, Bool.not_true, Bool.false_or] at this
    exact live_complete hp hM hdead hO (hperm.mem_iff.mpr hx) this
  simp only [FamiliesHold, lateFamilies, List.mem_cons, List.not_mem_nil, or_false,
    forall_eq_or_imp, forall_eq]
  refine ⟨?_, ?_, ?_⟩
  · intro it hit
    obtain ⟨x, hx, hit⟩ := List.mem_flatMap.mp hit
    exact hL1 it (List.mem_flatMap.mpr ⟨x, hsub x hx, hit⟩)
  · intro it hit
    obtain ⟨x, hx, hit⟩ := List.mem_flatMap.mp hit
    exact hL2 it (List.mem_flatMap.mpr ⟨x, hsub x hx, hit⟩)
  · intro it hit
    obtain ⟨c, hc, hit⟩ := List.mem_flatMap.mp hit
    rw [List.mem_append] at hit
    rcases hit with hit | hit
    · simp only [List.mem_singleton] at hit; subst hit
      have h := hL3 _ (List.mem_flatMap.mpr ⟨c, hc, List.mem_append_left _ (List.mem_singleton_self _)⟩)
      simp only [Item.Holds, RF.eval_imp, RF.eval_or, Bool.or_eq_true] at h ⊢
      rcases h with h | h
      · exact Or.inl h
      · right
        refine any_filterMap_transfer ?_ h
        rintro ⟨⟨s, t, f, j⟩, r⟩ hx _ hg
        apply hused _ hx
        simp only at hg ⊢
        split at hg
        · simpa [RF.eval_atom] using hg
        · simp at hg
    · obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hit
      have h := hL3 _ (List.mem_flatMap.mpr ⟨c, hc, List.mem_append_right _
        (List.mem_map.mpr ⟨k, hk, rfl⟩)⟩)
      simp only [Item.Holds, RF.eval_imp, RF.eval_or, Bool.or_eq_true] at h ⊢
      rcases h with h | h
      · exact Or.inl h
      · right
        refine any_filterMap_transfer ?_ h
        rintro ⟨⟨s, t, f, j⟩, r⟩ hx _ hg
        apply hused _ hx
        simp only at hg ⊢
        split at hg
        · simp only [Option.any_some, RF.eval_and, List.all_cons, List.all_nil, Bool.and_true,
            Bool.and_eq_true, RF.eval_atom] at hg
          exact hg.1
        · simp at hg

/-! ## End to end -/

/--
**No default-mode `PhiSol` layout within the budget.** If `cnf-check` accepts the dump of
instance `d.inst` with `max_blocks = some b`, the instance is well formed, and Lean's
verified LRAT checker accepts a refutation of the final CNF, then no layout `κ` with
order levels `J`, truth tables `pw` and a vocabulary labelling `sg` that is a
`PhiSol` (any mode, no optional rule groups needed beyond `flags`) of the instance's
pins and default order configuration, uses at most `b` blocks, and satisfies the
`Feeds` rules (`LateHold`) exists.
-/
theorem no_phi_layout_of_lrat {d : Dump} {finalCnf : Array (List Lit)} {numVars : Nat} {r : Report}
    (h : check d finalCnf numVars = .ok r) (hok : r.ok = true) (hW : d.inst.WF)
    (proof : Array Std.Tactic.BVDecide.LRAT.IntAction)
    (hl : Std.Tactic.BVDecide.LRAT.check proof (dimacsCnf finalCnf.toList) = true)
    {m : Mode} {fl : Flags} {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool}
    {J : Justification Pos} {sg : Pos → Option Nat}
    (hP : PhiSol m d.inst.cfg fl d.inst.pins κ pw J) (hV : Vocab d.inst κ pw J sg)
    (hcost : ∀ b, d.inst.maxBlocks = some b → cost d.inst κ ≤ b)
    (hL : LateHold d.inst (nuOf d.inst κ sg J)) : False := by
  obtain ⟨P, hp, hM, hdead, hno⟩ := no_valuation_of_lrat h hok proof hl
  refine hno (nuOf d.inst κ sg J) (nuOf_outside _ _ _ _) ?_
  intro fam hfam
  simp only [allFamilies, List.mem_append] at hfam
  rcases hfam with (hfam | hfam) | hfam
  · exact decl_hold (J := J) hW (fits_of_phi hP hV) fam hfam
  · exact early_hold hW hP hV hcost fam hfam
  · exact late_live hp hM hdead (nuOf_outside _ _ _ _) hL fam hfam

/-- `no_phi_layout_of_lrat` with the well-formedness check as the Boolean `cnf-check`
prints (`Inst.wf`), so every hypothesis about the dump is a computed verdict. -/
theorem no_phi_layout_of_lrat_wf {d : Dump} {finalCnf : Array (List Lit)} {numVars : Nat}
    {r : Report} (h : check d finalCnf numVars = .ok r) (hok : r.ok = true)
    (hwf : d.inst.wf = true) (proof : Array Std.Tactic.BVDecide.LRAT.IntAction)
    (hl : Std.Tactic.BVDecide.LRAT.check proof (dimacsCnf finalCnf.toList) = true)
    {m : Mode} {fl : Flags} {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool}
    {J : Justification Pos} {sg : Pos → Option Nat}
    (hP : PhiSol m d.inst.cfg fl d.inst.pins κ pw J) (hV : Vocab d.inst κ pw J sg)
    (hcost : ∀ b, d.inst.maxBlocks = some b → cost d.inst κ ≤ b)
    (hL : LateHold d.inst (nuOf d.inst κ sg J)) : False :=
  no_phi_layout_of_lrat h hok (Inst.wf_spec hwf) proof hl hP hV hcost hL

end RedstoneFormal.CnfGround
