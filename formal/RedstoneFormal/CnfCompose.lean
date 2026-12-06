import RedstoneFormal.CnfSound
import RedstoneFormal.OptCertificate

/-!
# Track V-CNF2: the accepted regrounding as one theorem

`CnfSound.lean` proves the pieces (encoder mirror, cardinality validator, trace
checker). This file joins them through `check` (`CnfCheckLib.lean`):

* `asg T ν`, the **meaning assignment** of an atom valuation `ν`: variable `v` gets the
  value its meaning-table entry gives it (atoms from `ν`, junctions from their children,
  counters by counting), defined by recursion on the variable number;
* `resolve_sound`: a resolved formula evaluates under `asg T ν` like the raw formula
  under `ν`, as long as the fixed literals agree with `asg T ν` (`FixInv`);
* `family_sound`: the regrounding loop keeps `FixInv` and only records clauses that
  `asg T ν` satisfies, when `ν` satisfies every rule item;
* **`check_sound`**: if `check` reports `ok`, then for every atom valuation that
  satisfies every rule item of the regrounded families (and the out-of-box convention
  `Outside`), the meaning assignment satisfies every clause of the final CNF.

So an LRAT refutation of the final CNF shows that no atom valuation satisfies the
rule items (`no_valuation_of_unsat`). `CnfPhi.lean` builds such a valuation from a
`PhiSol` layout. See `docs/cnf_grounding_check.md`.
-/

namespace RedstoneFormal.CnfGround

open RedstoneFormal.Physics

/-! ## Literal 0 never occurs -/

namespace F

/-- `NoZero`, decidable. -/
def nzb : F → Bool
  | .const _ => true
  | .lit l => l != 0
  | .and fs => fs.attach.all fun ⟨f, _⟩ => nzb f
  | .or fs => fs.attach.all fun ⟨f, _⟩ => nzb f

@[simp] theorem nzb_and (fs : List F) : (F.and fs).nzb = fs.all nzb := by simp [nzb]
@[simp] theorem nzb_const (b : Bool) : (F.const b).nzb = true := by simp [nzb]
@[simp] theorem nzb_lit (l : Lit) : (F.lit l).nzb = (l != 0) := by simp [nzb]
@[simp] theorem nzb_or (fs : List F) : (F.or fs).nzb = fs.all nzb := by simp [nzb]

theorem noZero_of_nzb : ∀ f : F, f.nzb = true → NoZero f
  | .const _, _ => by simp [NoZero]
  | .lit l, h => by
    simp only [nzb_lit, bne_iff_ne, ne_eq] at h; simpa [NoZero] using h
  | .and fs, h => by
    simp only [nzb_and, List.all_eq_true] at h
    unfold NoZero
    intro f hf
    have : sizeOf f < 1 + sizeOf fs := by have := List.sizeOf_lt_of_mem hf; omega
    exact noZero_of_nzb f (h f hf)
  | .or fs, h => by
    simp only [nzb_or, List.all_eq_true] at h
    unfold NoZero
    intro f hf
    have : sizeOf f < 1 + sizeOf fs := by have := List.sizeOf_lt_of_mem hf; omega
    exact noZero_of_nzb f (h f hf)
termination_by f => sizeOf f
decreasing_by all_goals (simp_wf; omega)

theorem flatten_nzb (isAnd : Bool) : ∀ (items out : List F), items.all nzb = true →
    flatten isAnd items = some out → out.all nzb = true
  | [], out, _, h => by simp [flatten] at h; subst h; rfl
  | f :: rest, out, hi, h => by
    simp only [List.all_cons, Bool.and_eq_true] at hi
    have ih := flatten_nzb isAnd rest
    cases f with
    | const b =>
      simp only [flatten] at h; split at h
      · exact ih out hi.2 h
      · simp at h
    | lit l =>
      by_cases e1 : (l == (if isAnd then 1 else -1)) = true
      · simp only [flatten, e1, if_true] at h; exact ih out hi.2 h
      · by_cases e2 : (l == (if isAnd then -1 else 1)) = true
        · simp only [flatten, e1, e2, if_true, Bool.false_eq_true, if_false] at h; simp at h
        · simp only [flatten, e1, e2, Bool.false_eq_true, if_false] at h
          cases hr : flatten isAnd rest with
          | none => simp [hr] at h
          | some o =>
            simp only [hr, Option.map_some, Option.some.injEq] at h; subst h
            simp only [List.all_cons, Bool.and_eq_true]
            exact ⟨hi.1, ih o hi.2 hr⟩
    | and inner =>
      simp only [flatten] at h
      cases hr : flatten isAnd rest with
      | none => split at h <;> simp [hr] at h
      | some o =>
        have := ih o hi.2 hr
        split at h <;> simp only [hr, Option.map_some, Option.some.injEq] at h <;> subst h
        · simp only [nzb_and] at hi; simp [List.all_append, hi.1, this]
        · simp [hi.1, this]
    | or inner =>
      simp only [flatten] at h
      cases hr : flatten isAnd rest with
      | none => split at h <;> simp [hr] at h
      | some o =>
        have := ih o hi.2 hr
        split at h <;> simp only [hr, Option.map_some, Option.some.injEq] at h <;> subst h
        · simp only [nzb_or] at hi; simp [List.all_append, hi.1, this]
        · simp [hi.1, this]

theorem junction_nzb (isAnd : Bool) (items : List F) (h : items.all nzb = true) :
    (junction isAnd items).nzb = true := by
  unfold junction
  simp only
  generalize hflat : (if items.any (nested isAnd) then flatten isAnd items else some items) = flat
  have key : ∀ out, flat = some out → out.all nzb = true := by
    intro out ho; subst hflat; split at ho
    · exact flatten_nzb isAnd items out h ho
    · simp at ho; subst ho; exact h
  cases flat with
  | none => simp
  | some out =>
    have hout := key out rfl
    simp only
    generalize hits : (if out.length > 1 then dedupLits (out.mergeSort keyLe) else out) = its
    have hi : its.all nzb = true := by
      rw [← hits]; split
      · rw [dedupLits_all, (List.mergeSort_perm out keyLe).all_eq]; exact hout
      · exact hout
    split
    · simp
    · match its, hi with
      | [], _ => simp
      | [f], hi => simpa using hi
      | _ :: _ :: _, hi => cases isAnd <;> simpa using hi

theorem neg_nzb : ∀ f : F, f.nzb = true → f.neg.nzb = true
  | .const _, _ => by simp [neg]
  | .lit l, h => by simpa [neg] using h
  | .and fs, h => by
    simp only [nzb_and, List.all_eq_true] at h
    simp only [neg]
    apply junction_nzb
    simp only [List.all_map, List.all_eq_true, Function.comp]
    intro x _
    have : sizeOf x.val < 1 + sizeOf fs := by have := List.sizeOf_lt_of_mem x.property; omega
    exact neg_nzb x.val (h x.val x.property)
  | .or fs, h => by
    simp only [nzb_or, List.all_eq_true] at h
    simp only [neg]
    apply junction_nzb
    simp only [List.all_map, List.all_eq_true, Function.comp]
    intro x _
    have : sizeOf x.val < 1 + sizeOf fs := by have := List.sizeOf_lt_of_mem x.property; omega
    exact neg_nzb x.val (h x.val x.property)
termination_by f => sizeOf f
decreasing_by all_goals (simp_wf; omega)

theorem eval_neg' {a : Nat → Bool} (h1 : a 1 = true) (f : F) (h : f.nzb = true) :
    f.neg.eval a = !f.eval a := eval_neg h1 f (noZero_of_nzb f h)

end F

/-! ## The meaning assignment -/

/-- The value a meaning gives, reading other variables from `p`. -/
def mval (p : Nat → Bool) (ν : Atom → Bool) : Option Meaning → Bool
  | some .tru => true
  | some (.atom x pos) => if pos then ν x else !ν x
  | some (.junc pos isAnd cs) => if pos then lv p isAnd cs else !lv p isAnd cs
  | some (.ctr L i j) => decide (prefixCount p L i ≥ j + 1)
  | none => false

/-- The meaning assignment on variables `≤ n`. -/
def asgUpTo (T : Tables) (ν : Atom → Bool) : Nat → Nat → Bool
  | 0 => fun _ => false
  | n + 1 => fun v =>
    if v = n + 1 then mval (asgUpTo T ν n) ν (T.meaning[n + 1]?.join) else asgUpTo T ν n v

/-- **The meaning assignment** of an atom valuation. -/
def asg (T : Tables) (ν : Atom → Bool) : Nat → Bool := asgUpTo T ν T.meaning.size

section Asg

variable {T : Tables} {ν : Atom → Bool}

theorem asgUpTo_gt : ∀ (n v : Nat), n < v → asgUpTo T ν n v = false
  | 0, _, _ => rfl
  | n + 1, v, h => by
    simp only [asgUpTo]; rw [if_neg (by omega)]; exact asgUpTo_gt n v (by omega)

theorem asgUpTo_le : ∀ (n v : Nat), v ≤ n → asgUpTo T ν n v = asgUpTo T ν v v
  | 0, v, h => by have : v = 0 := by omega
                  subst this; rfl
  | n + 1, v, h => by
    by_cases e : v = n + 1
    · subst e; rfl
    · simp only [asgUpTo]; rw [if_neg e]; exact asgUpTo_le n v (by omega)

/-- `asgUpTo k` agrees with `asg` below `k` (for `k ≤ size`). -/
theorem asgUpTo_agree {k w : Nat} (hk : k ≤ T.meaning.size) (hw : w ≤ k) :
    asgUpTo T ν k w = asg T ν w := by
  unfold asg
  rw [asgUpTo_le k w hw, asgUpTo_le T.meaning.size w (by omega)]

theorem litVal_agree {k : Nat} (hk : k ≤ T.meaning.size) {l : Lit} (hl : l.natAbs ≤ k) :
    litVal (asgUpTo T ν k) l = litVal (asg T ν) l := by
  simp only [litVal, asgUpTo_agree hk hl]

theorem lv_agree {k : Nat} (hk : k ≤ T.meaning.size) (isAnd : Bool) {cs : List Lit}
    (hcs : ∀ c ∈ cs, c.natAbs ≤ k) : lv (asgUpTo T ν k) isAnd cs = lv (asg T ν) isAnd cs := by
  have : ∀ c ∈ cs, litVal (asgUpTo T ν k) c = litVal (asg T ν) c :=
    fun c hc => litVal_agree hk (hcs c hc)
  cases isAnd
  · simp only [lv, Bool.false_eq_true, if_false]
    exact Bool.eq_iff_iff.mpr (by simp only [List.any_eq_true]; exact ⟨fun ⟨c, hc, h⟩ => ⟨c, hc, (this c hc) ▸ h⟩, fun ⟨c, hc, h⟩ => ⟨c, hc, (this c hc).symm ▸ h⟩⟩)
  · simp only [lv, if_true]
    exact Bool.eq_iff_iff.mpr (by simp only [List.all_eq_true]; exact ⟨fun h c hc => (this c hc) ▸ h c hc, fun h c hc => (this c hc).symm ▸ h c hc⟩)

theorem prefixCount_agree {k : Nat} (hk : k ≤ T.meaning.size) {L : List Lit} (i : Nat)
    (hL : ∀ c ∈ L, c.natAbs ≤ k) : prefixCount (asgUpTo T ν k) L i = prefixCount (asg T ν) L i := by
  unfold prefixCount
  congr 1
  apply List.filter_congr
  intro c hc
  exact litVal_agree hk (hL c (List.mem_of_mem_take hc))

/-- The meaning assignment at a variable in range is the variable's meaning. -/
theorem asg_eq {v : Nat} (hv : v < T.meaning.size) (h0 : v ≠ 0) :
    asg T ν v = mval (asgUpTo T ν (v - 1)) ν (T.meaning[v]?.join) := by
  unfold asg
  rw [asgUpTo_le _ v (by omega)]
  obtain ⟨k, rfl⟩ : ∃ k, v = k + 1 := ⟨v - 1, by omega⟩
  simp only [asgUpTo, if_true, Nat.add_sub_cancel]

/-- What `Tables.meaningOk` says. -/
structure MeaningOk (T : Tables) : Prop where
  zero : T.meaning[0]? = some none
  one : T.meaning[1]? = some (some Meaning.tru)
  junc : ∀ v pos isAnd cs, T.meaning[v]? = some (some (Meaning.junc pos isAnd cs)) → ∀ c ∈ cs, c.natAbs < v
  ctr : ∀ v L i j, T.meaning[v]? = some (some (Meaning.ctr L i j)) → ∀ c ∈ L, c.natAbs < v

theorem meaningOk_spec (h : T.meaningOk = true) : MeaningOk T := by
  unfold Tables.meaningOk at h
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨h0, h1⟩, hall⟩ := h
  refine ⟨?_, ?_, ?_, ?_⟩
  · split at h0 <;> simp_all
  · split at h1 <;> simp_all
  · intro v pos isAnd cs hv c hc
    have hlt : v < T.meaning.size := by
      rcases Nat.lt_or_ge v T.meaning.size with h | h
      · exact h
      · rw [Array.getElem?_eq_none h] at hv; simp at hv
    have := hall v hlt
    rw [hv] at this
    simp only [List.all_eq_true, decide_eq_true_eq] at this
    exact this c hc
  · intro v L i j hv c hc
    have hlt : v < T.meaning.size := by
      rcases Nat.lt_or_ge v T.meaning.size with h | h
      · exact h
      · rw [Array.getElem?_eq_none h] at hv; simp at hv
    have := hall v hlt
    rw [hv] at this
    simp only [List.all_eq_true, decide_eq_true_eq] at this
    exact this c hc

theorem size_of_some {v : Nat} {m : Option Meaning} (h : T.meaning[v]? = some m) :
    v < T.meaning.size := by
  rcases Nat.lt_or_ge v T.meaning.size with h' | h'
  · exact h'
  · rw [Array.getElem?_eq_none h'] at h; simp at h

theorem ne_zero_of_some {v : Nat} {m : Meaning} (hM : MeaningOk T)
    (h : T.meaning[v]? = some (some m)) : v ≠ 0 := by
  intro e; subst e; rw [hM.zero] at h; simp at h

theorem asg_one (hM : MeaningOk T) : asg T ν 1 = true := by
  rw [asg_eq (size_of_some hM.one) (by omega), hM.one]; rfl

/-- An atom variable has the atom's value. -/
theorem litVal_atom (hM : MeaningOk T) {l : Lit} {x : Atom}
    (h : T.meaning[l.natAbs]? = some (some (.atom x (decide (l > 0))))) :
    litVal (asg T ν) l = ν x := by
  have hv := size_of_some h
  have h0 := ne_zero_of_some hM h
  have := asg_eq (ν := ν) hv h0
  rw [h] at this
  simp only [Option.join, Option.bind_some, id_eq, mval] at this
  unfold litVal
  by_cases hl : l > 0
  · simp only [hl, decide_true, if_true] at this ⊢; exact this
  · simp only [hl, decide_false, Bool.false_eq_true, if_false] at this ⊢; rw [this]; simp

/-- The meaning assignment respects every confirmed junction. -/
theorem jRespects (hM : MeaningOk T) : JRespects (asg T ν) T.J := by
  intro l isAnd key hok
  simp only [Tables.J] at hok
  split at hok
  · rename_i pos a cs' hm
    simp only [Bool.and_eq_true, beq_iff_eq] at hok
    obtain ⟨⟨hpos, ha⟩, hcs⟩ := hok
    subst ha; subst hcs
    have hv := size_of_some hm
    have h0 := ne_zero_of_some hM hm
    have hc := hM.junc _ _ _ _ hm
    have := asg_eq (ν := ν) hv h0
    rw [hm] at this
    simp only [Option.join, Option.bind_some, id_eq, mval] at this
    rw [lv_agree (by omega) a (fun c hcm => by have := hc c hcm; omega)] at this
    unfold litVal
    by_cases hl : l > 0
    · simp only [hl, decide_true] at hpos; subst hpos
      simp only [hl, if_true] at this ⊢; exact this
    · simp only [hl, decide_false] at hpos; subst hpos
      simp only [hl, Bool.false_eq_true, if_false] at this ⊢; rw [this]; simp
  · simp at hok

/-- The meaning assignment respects every counter variable. -/
theorem ctrRespects (hM : MeaningOk T) : CtrRespects (asg T ν) T := by
  intro v L i j h
  unfold Tables.ctrOf at h
  split at h
  · rename_i hpos
    split at h
    · rename_i L' i' j' hm
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      have hv := size_of_some hm
      have h0 := ne_zero_of_some hM hm
      have hc := hM.ctr _ _ _ _ hm
      have := asg_eq (ν := ν) hv h0
      rw [hm] at this
      simp only [Option.join, Option.bind_some, id_eq, mval] at this
      rw [prefixCount_agree (by omega) _ (fun c hcm => by have := hc c hcm; omega)] at this
      simp only [litVal, hpos, if_true]; exact this
    · simp at h
  · simp at h

end Asg

/-! ## Raw formulas: evaluation lemmas -/

namespace RF

@[simp] theorem eval_c (ν : Atom → Bool) (b : Bool) : (RF.c b).eval ν = b := by simp [eval]
@[simp] theorem eval_atom (ν : Atom → Bool) (x : Atom) : (RF.atom x).eval ν = ν x := by simp [eval]
@[simp] theorem eval_not (ν : Atom → Bool) (f : RF) : (RF.not f).eval ν = !f.eval ν := by simp [eval]
@[simp] theorem eval_and (ν : Atom → Bool) (fs : List RF) : (RF.and fs).eval ν = fs.all (eval ν) := by
  simp [eval]
@[simp] theorem eval_or (ν : Atom → Bool) (fs : List RF) : (RF.or fs).eval ν = fs.any (eval ν) := by
  simp [eval]
@[simp] theorem eval_imp (ν : Atom → Bool) (a b : RF) : (RF.imp a b).eval ν = (!a.eval ν || b.eval ν) := by
  simp [eval]
@[simp] theorem eval_iff (ν : Atom → Bool) (a b : RF) : (RF.iff a b).eval ν = (a.eval ν == b.eval ν) := by
  simp [eval]
@[simp] theorem eval_named (ν : Atom → Bool) (f : RF) : (RF.named f).eval ν = f.eval ν := by simp [eval]

end RF

/-! ## Fixed literals and `resolve` -/

/-- The fixed literals agree with the assignment `a` (and never name variable 0). -/
def FixInv (a : Nat → Bool) (S : St) : Prop :=
  ∀ v b, S.fixed.get? v = some b → v ≠ 0 ∧ a v = b

/-- The out-of-box convention of `resolve` (`outsideOf`) holds in `ν`. -/
def Outside (I : Inst) (ν : Atom → Bool) : Prop :=
  ∀ x b, outsideOf I x = some b → ν x = b

theorem fixInv_empty (a : Nat → Bool) : FixInv a ({} : St) := by
  intro v b h
  simp [St.fixed] at h

theorem fixInv_fix {a : Nat → Bool} {S : St} (hF : FixInv a S) {l : Lit} (hl : litVal a l = true) :
    FixInv a (S.fix l) := by
  unfold St.fix
  split
  · exact hF
  · rename_i h0
    intro v b h
    simp only [Std.HashMap.get?_insert] at h
    split at h
    · rename_i e
      simp only [beq_iff_eq] at e; subst e
      simp only [Option.some.injEq] at h; subst h
      have hl0 : l ≠ 0 := by simpa using h0
      refine ⟨Int.natAbs_ne_zero.mpr hl0, ?_⟩
      unfold litVal at hl
      by_cases hp : l > 0
      · simp only [hp, if_true] at hl; simp [hp, hl]
      · simp only [hp, Bool.false_eq_true, if_false, Bool.not_eq_true'] at hl; simp [hp, hl]
    · exact hF v b h

theorem fixInv_foldl {a : Nat → Bool} : ∀ {S : St} (ls : List Lit), FixInv a S →
    (∀ l ∈ ls, litVal a l = true) → FixInv a (ls.foldl St.fix S)
  | _, [], hF, _ => hF
  | _, l :: ls, hF, h => by
    simp only [List.foldl_cons]
    exact fixInv_foldl ls (fixInv_fix hF (h l List.mem_cons_self))
      (fun m hm => h m (List.mem_cons_of_mem _ hm))

theorem fixedVal_eq {a : Nat → Bool} {S : St} (hF : FixInv a S) {l : Lit} {b : Bool}
    (h : S.fixedVal l = some b) : b = litVal a l := by
  unfold St.fixedVal at h
  cases hg : S.fixed.get? l.natAbs with
  | none => rw [hg] at h; simp at h
  | some b' =>
    rw [hg] at h
    simp only [Option.map_some, Option.some.injEq] at h
    have := (hF _ _ hg).2
    subst h
    unfold litVal
    by_cases hp : l > 0 <;> simp [hp, this]

theorem F.imp_spec {a : Nat → Bool} (h1 : a 1 = true) (p q : F) (hp : p.nzb = true)
    (hq : q.nzb = true) : (F.imp p q).eval a = (!p.eval a || q.eval a) ∧ (F.imp p q).nzb = true := by
  refine ⟨?_, F.junction_nzb false _ (by simp [F.neg_nzb p hp, hq])⟩
  rw [F.imp, F.mkOr, F.eval_junction h1]
  simp [F.jv, F.eval_neg' h1 p hp]

theorem F.iff_spec {a : Nat → Bool} (h1 : a 1 = true) (p q : F) (hp : p.nzb = true)
    (hq : q.nzb = true) : (F.iff p q).eval a = (p.eval a == q.eval a) ∧ (F.iff p q).nzb = true := by
  unfold F.iff
  split
  · rename_i x
    cases x
    · simp [F.eval_neg' h1 q hq, F.neg_nzb q hq]
    · simp [hq]
  · rename_i x _
    cases x
    · simp [F.eval_neg' h1 p hp, F.neg_nzb p hp]
    · simp [hp]
  · have hi1 := F.imp_spec h1 p q hp hq
    have hi2 := F.imp_spec h1 q p hq hp
    refine ⟨?_, F.junction_nzb true _ (by simp [hi1.2, hi2.2])⟩
    rw [F.mkAnd, F.eval_junction h1]
    simp only [F.jv, if_true, List.all_cons, List.all_nil, Bool.and_true, hi1.1, hi2.1]
    cases p.eval a <;> cases q.eval a <;> rfl

section Resolve

variable {I : Inst} {T : Tables} {S : St} {ν : Atom → Bool}

theorem needLit_ne_zero {J : Junctions} {f : F} {l : Lit} (h : needLit J f = .ok l) : l ≠ 0 := by
  unfold needLit at h
  split at h
  · split at h
    · simp [throw, throwThe, MonadExceptOf.throw] at h
    · rename_i hne; simp [pure, Except.pure] at h; subst h; simpa using hne
  · simp [throw, throwThe, MonadExceptOf.throw] at h

theorem resolveAtom_sound (hM : MeaningOk T) (hO : Outside I ν) (hF : FixInv (asg T ν) S)
    {x : Atom} {g : F} (h : resolveAtom I T S x = .ok g) :
    g.eval (asg T ν) = ν x ∧ g.nzb = true := by
  unfold resolveAtom at h
  split at h
  · rename_i b hb
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    simp [hO x b hb]
  · split at h
    · simp [throw, throwThe, MonadExceptOf.throw] at h
    · rename_i l _
      split at h
      · rename_i y pos hm
        split at h
        · rename_i hyx
          simp only [Bool.and_eq_true, beq_iff_eq] at hyx
          obtain ⟨rfl, rfl⟩ := hyx
          have hlv := litVal_atom (ν := ν) hM hm
          split at h
          · rename_i b hb
            simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
            simp [fixedVal_eq hF hb, hlv]
          · simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
            have h0 := ne_zero_of_some hM hm
            simp only [F.eval_lit, hlv, F.nzb_lit, bne_iff_ne, ne_eq, true_and]
            exact fun e => h0 (by simp [e])
        · simp [throw, throwThe, MonadExceptOf.throw] at h
      · simp [throw, throwThe, MonadExceptOf.throw] at h

/-- Two lists related elementwise. -/
inductive F2 {α β : Type} (P : α → β → Prop) : List α → List β → Prop where
  | nil : F2 P [] []
  | cons {x y xs ys} : P x y → F2 P xs ys → F2 P (x :: xs) (y :: ys)

/-- A `mapM` that succeeds relates each input to its output. -/
theorem mapM_forall2 {α β : Type} {g : α → G β} {P : α → β → Prop} :
    ∀ (xs : List α) (ys : List β), (∀ x ∈ xs, ∀ y, g x = .ok y → P x y) →
      xs.mapM g = .ok ys → F2 P xs ys
  | [], ys, _, h => by simp [pure, Except.pure] at h; subst h; exact .nil
  | x :: xs, ys, hP, h => by
    simp only [List.mapM_cons] at h
    obtain ⟨y, hy, h⟩ := except_bind_ok h
    obtain ⟨zs, hzs, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    exact .cons (hP x List.mem_cons_self y hy)
      (mapM_forall2 xs zs (fun x' hx' => hP x' (List.mem_cons_of_mem _ hx')) hzs)

theorem forall2_all {α β : Type} {p : α → Bool} {q : β → Bool} :
    ∀ {xs : List α} {ys : List β}, F2 (fun x y => q y = p x) xs ys → ys.all q = xs.all p
  | _, _, .nil => rfl
  | _, _, .cons h t => by simp only [List.all_cons, h, forall2_all t]

theorem forall2_any {α β : Type} {p : α → Bool} {q : β → Bool} :
    ∀ {xs : List α} {ys : List β}, F2 (fun x y => q y = p x) xs ys → ys.any q = xs.any p
  | _, _, .nil => rfl
  | _, _, .cons h t => by simp only [List.any_cons, h, forall2_any t]

theorem forall2_imp {α β : Type} {P Q : α → β → Prop} (hPQ : ∀ x y, P x y → Q x y) :
    ∀ {xs : List α} {ys : List β}, F2 P xs ys → F2 Q xs ys
  | _, _, .nil => .nil
  | _, _, .cons h t => .cons (hPQ _ _ h) (forall2_imp hPQ t)

theorem forall2_right {α β : Type} {P : α → β → Prop} {q : β → Prop} (hq : ∀ x y, P x y → q y) :
    ∀ {xs : List α} {ys : List β}, F2 P xs ys → ∀ y ∈ ys, q y
  | _, _, .nil => by simp
  | _, _, .cons h t => by
    intro y hy
    rcases List.mem_cons.mp hy with rfl | hy
    · exact hq _ _ h
    · exact forall2_right hq t y hy

theorem attach_all {α : Type} (xs : List α) (p : α → Bool) :
    (xs.attach.all fun x => p x.val) = xs.all p := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp

theorem attach_any {α : Type} (xs : List α) (p : α → Bool) :
    (xs.attach.any fun x => p x.val) = xs.any p := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp

/-- **`resolve` is correct.** Under the meaning assignment, a resolved formula has the
value of the raw formula, and it never mentions literal 0. -/
theorem resolve_sound (hM : MeaningOk T) (hO : Outside I ν) (hF : FixInv (asg T ν) S) :
    ∀ (r : RF) (g : F), resolve I T S r = .ok g → g.eval (asg T ν) = r.eval ν ∧ g.nzb = true
  | .c b, g, h => by
    simp only [resolve, pure, Except.pure, Except.ok.injEq] at h; subst h; simp
  | .atom x, g, h => by
    simp only [resolve] at h
    simpa using resolveAtom_sound hM hO hF h
  | .not f, g, h => by
    simp only [resolve] at h
    obtain ⟨gf, hgf, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    have ih := resolve_sound hM hO hF f gf hgf
    have h1 := asg_one (ν := ν) hM
    refine ⟨?_, F.neg_nzb gf ih.2⟩
    rw [F.eval_neg' h1 gf ih.2, ih.1, RF.eval_not]
  | .and fs, g, h => by
    simp only [resolve] at h
    obtain ⟨gs, hgs, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    have h1 := asg_one (ν := ν) hM
    have hfa := mapM_forall2 (P := fun x y => y.eval (asg T ν) = x.val.eval ν ∧ y.nzb = true)
      fs.attach gs (fun x _ y hy =>
        have : sizeOf x.val < 1 + sizeOf fs := by
          have := List.sizeOf_lt_of_mem x.property; omega
        resolve_sound hM hO hF x.val y hy) hgs
    have hnz : gs.all F.nzb = true := List.all_eq_true.mpr (forall2_right (fun _ _ h => h.2) hfa)
    refine ⟨?_, F.junction_nzb true gs hnz⟩
    rw [F.mkAnd, F.eval_junction h1, F.jv, if_pos rfl, RF.eval_and,
      forall2_all (forall2_imp (fun _ _ h => h.1) hfa), attach_all]
  | .or fs, g, h => by
    simp only [resolve] at h
    obtain ⟨gs, hgs, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    have h1 := asg_one (ν := ν) hM
    have hfa := mapM_forall2 (P := fun x y => y.eval (asg T ν) = x.val.eval ν ∧ y.nzb = true)
      fs.attach gs (fun x _ y hy =>
        have : sizeOf x.val < 1 + sizeOf fs := by
          have := List.sizeOf_lt_of_mem x.property; omega
        resolve_sound hM hO hF x.val y hy) hgs
    have hnz : gs.all F.nzb = true := List.all_eq_true.mpr (forall2_right (fun _ _ h => h.2) hfa)
    refine ⟨?_, F.junction_nzb false gs hnz⟩
    rw [F.mkOr, F.eval_junction h1, F.jv, if_neg (by simp), RF.eval_or,
      forall2_any (forall2_imp (fun _ _ h => h.1) hfa), attach_any]
  | .imp p q, g, h => by
    simp only [resolve] at h
    obtain ⟨gp, hgp, h⟩ := except_bind_ok h
    obtain ⟨gq, hgq, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    have ihp := resolve_sound hM hO hF p gp hgp
    have ihq := resolve_sound hM hO hF q gq hgq
    have h1 := asg_one (ν := ν) hM
    refine ⟨?_, F.junction_nzb false _ (by simp [F.neg_nzb gp ihp.2, ihq.2])⟩
    rw [F.imp, F.mkOr, F.eval_junction h1]
    simp [F.jv, F.eval_neg' h1 gp ihp.2, ihp.1, ihq.1]
  | .iff p q, g, h => by
    simp only [resolve] at h
    obtain ⟨gp, hgp, h⟩ := except_bind_ok h
    obtain ⟨gq, hgq, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    have ihp := resolve_sound hM hO hF p gp hgp
    have ihq := resolve_sound hM hO hF q gq hgq
    have h1 := asg_one (ν := ν) hM
    rw [RF.eval_iff, ← ihp.1, ← ihq.1]
    exact F.iff_spec h1 gp gq ihp.2 ihq.2
  | .named f, g, h => by
    simp only [resolve] at h
    obtain ⟨gf, hgf, h⟩ := except_bind_ok h
    have ih := resolve_sound hM hO hF f gf hgf
    have h1 := asg_one (ν := ν) hM
    split at h
    · simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
      simpa using ih
    · obtain ⟨l, hl, h⟩ := except_bind_ok h
      simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
      have := needLit_sound h1 (jRespects hM) hl
      simp only [F.eval_lit, this, ih.1, RF.eval_named, F.nzb_lit, bne_iff_ne, ne_eq, true_and]
      exact needLit_ne_zero hl
termination_by r => sizeOf r
decreasing_by all_goals (simp_wf; try omega)

end Resolve

/-! ## Rule items and what they demand -/

/-- An integer order chain: a later threshold implies the earlier one. -/
def ChainOk (ν : Atom → Bool) : List Atom → Prop
  | x :: y :: rest => (ν y = true → ν x = true) ∧ ChainOk ν (y :: rest)
  | _ => True

/-- A cardinality demand on the number of true items. -/
def CardHolds (op : CardOp) (k : Int) (n : Nat) : Prop :=
  match op with
  | .le => (n : Int) ≤ k
  | .ge => k ≤ (n : Int)
  | .eq => (n : Int) = k

/-- **What a rule item asks of an atom valuation** (plain Boolean semantics). -/
def Item.Holds (ν : Atom → Bool) : Item → Prop
  | .req f => f.eval ν = true
  | .card items op k _ => CardHolds op k (items.filter (RF.eval ν)).length
  | .choice opts => (opts.filter ν).length = 1
  | .chain xs => ChainOk ν xs

/-- Every item of every family holds. -/
def FamiliesHold (ν : Atom → Bool) (fams : List Family) : Prop :=
  ∀ fam ∈ fams, ∀ it ∈ fam.2, it.Holds ν

/-- What a regrounded clause promises: an untagged clause holds; a cardinality
clause's demand `count(lits) ≤ k` holds (then `cardValid` decides the clause). -/
def TaggedTrue (a : Nat → Bool) : Tagged → Prop
  | (c, none) => clauseVal a c = true
  | (_, some (lits, k)) => (count a lits : Int) ≤ k

/-! ### Counting -/

theorem count_nil (a : Nat → Bool) : count a [] = 0 := rfl

theorem count_cons (a : Nat → Bool) (l : Lit) (ls : List Lit) :
    count a (l :: ls) = (if litVal a l then 1 else 0) + count a ls := by
  unfold count; cases h : litVal a l <;> simp [List.filter_cons, h]; omega

theorem count_le_length (a : Nat → Bool) (ls : List Lit) : count a ls ≤ ls.length :=
  List.length_filter_le _ _

theorem count_neg (a : Nat → Bool) : ∀ (ls : List Lit), (∀ l ∈ ls, l ≠ 0) →
    count a (ls.map (- ·)) + count a ls = ls.length
  | [], _ => rfl
  | l :: ls, h => by
    have ih := count_neg a ls (fun m hm => h m (List.mem_cons_of_mem _ hm))
    simp only [List.map_cons, count_cons, List.length_cons]
    rw [litVal_neg a (h l List.mem_cons_self)]
    cases litVal a l <;> simp <;> omega

theorem filter_length_f2 {α β : Type} {p : α → Bool} {q : β → Bool} :
    ∀ {xs : List α} {ys : List β}, F2 (fun x y => q y = p x) xs ys →
      (ys.filter q).length = (xs.filter p).length
  | _, _, .nil => rfl
  | _, _, .cons h t => by
    rename_i x y _ _
    have := filter_length_f2 t
    simp only [List.filter_cons, h]
    cases p x <;> simp [this]

theorem f2_length {α β : Type} {P : α → β → Prop} :
    ∀ {xs : List α} {ys : List β}, F2 P xs ys → ys.length = xs.length
  | _, _, .nil => rfl
  | _, _, .cons _ t => by simp [f2_length t]

theorem all_of_filter_length {α : Type} (p : α → Bool) :
    ∀ (xs : List α), (xs.filter p).length = xs.length → xs.all p = true
  | [], _ => rfl
  | x :: xs, h => by
    cases hx : p x
    · simp only [List.filter_cons, hx, Bool.false_eq_true, if_false, List.length_cons] at h
      have := List.length_filter_le p xs; omega
    · simp only [List.filter_cons, hx, if_true, List.length_cons, Nat.add_right_cancel_iff] at h
      simp [hx, all_of_filter_length p xs h]

theorem none_of_filter_length {α : Type} (p : α → Bool) (xs : List α)
    (h : (xs.filter p).length = 0) : ∀ x ∈ xs, p x = false := by
  intro x hx
  cases hp : p x
  · rfl
  · have : x ∈ xs.filter p := List.mem_filter.mpr ⟨hx, hp⟩
    have := List.length_pos_of_mem this; omega

theorem any_of_filter_length {α : Type} (p : α → Bool) (xs : List α)
    (h : 0 < (xs.filter p).length) : xs.any p = true := by
  obtain ⟨x, hx⟩ := List.exists_mem_of_length_pos h
  exact List.any_eq_true.mpr ⟨x, (List.mem_filter.mp hx).1, (List.mem_filter.mp hx).2⟩

/-! ### Folded cardinalities -/

section Card

variable {a : Nat → Bool}

theorem eval_mkAnd (h1 : a 1 = true) (fs : List F) : (F.mkAnd fs).eval a = fs.all (F.eval a) := by
  rw [F.mkAnd, F.eval_junction h1]; rfl

theorem eval_mkOr (h1 : a 1 = true) (fs : List F) : (F.mkOr fs).eval a = fs.any (F.eval a) := by
  rw [F.mkOr, F.eval_junction h1]; rfl

theorem eval_mkAnd_neg (h1 : a 1 = true) (fs : List F) (hnz : fs.all F.nzb = true) :
    (F.mkAnd (fs.map F.neg)).eval a = fs.all (fun f => !f.eval a) := by
  rw [eval_mkAnd h1, List.all_map]
  apply Bool.eq_iff_iff.mpr
  simp only [List.all_eq_true, Function.comp]
  constructor
  · intro h f hf; rw [← F.eval_neg' h1 f (List.all_eq_true.mp hnz f hf)]; exact h f hf
  · intro h f hf; rw [F.eval_neg' h1 f (List.all_eq_true.mp hnz f hf)]; exact h f hf

theorem cardFold_sound (h1 : a 1 = true) {fs : List F} (hnz : fs.all F.nzb = true) {op : CardOp}
    {k : Int} (hc : CardHolds op k (fs.filter (F.eval a)).length) {g : F}
    (h : cardFold fs op k = some g) : g.eval a = true := by
  have hle := List.length_filter_le (F.eval a) fs
  have none_true : (fs.filter (F.eval a)).length = 0 → (F.mkAnd (fs.map F.neg)).eval a = true := by
    intro h0
    rw [eval_mkAnd_neg h1 fs hnz, List.all_eq_true]
    intro f hf; simp [none_of_filter_length _ fs h0 f hf]
  have all_true : ((fs.filter (F.eval a)).length : Int) = fs.length → (F.mkAnd fs).eval a = true := by
    intro hn
    rw [eval_mkAnd h1]; exact all_of_filter_length _ fs (by omega)
  unfold cardFold at h
  unfold CardHolds at hc
  cases op <;> simp only at h hc
  · split at h
    · omega
    · split at h
      · simp only [Option.some.injEq] at h; subst h; simp
      · split at h
        · simp only [Option.some.injEq] at h; subst h
          rename_i hk; simp only [beq_iff_eq] at hk; exact none_true (by omega)
        · simp at h
  · split at h
    · simp only [Option.some.injEq] at h; subst h; simp
    · split at h
      · omega
      · split at h
        · simp only [Option.some.injEq] at h; subst h
          rename_i hk; simp only [beq_iff_eq] at hk; exact all_true (by omega)
        · split at h
          · simp only [Option.some.injEq] at h; subst h
            rw [eval_mkOr h1]; exact any_of_filter_length _ fs (by omega)
          · simp at h
  · split at h
    · rename_i hk; simp only [Bool.or_eq_true, decide_eq_true_eq] at hk; omega
    · split at h
      · simp only [Option.some.injEq] at h; subst h
        rename_i hk; simp only [beq_iff_eq] at hk; exact none_true (by omega)
      · split at h
        · simp only [Option.some.injEq] at h; subst h
          rename_i hk; simp only [beq_iff_eq] at hk; exact all_true (by omega)
        · simp at h

theorem mem_tag {t : Tagged} {xs : List (List Lit)} {d : List Lit × Int}
    (h : t ∈ xs.map (·, some d)) : t.2 = some d := by
  obtain ⟨c, _, rfl⟩ := List.mem_map.mp h; rfl

theorem mem_untagged {t : Tagged} {xs : List (List Lit)} (h : t ∈ xs.map (·, none)) :
    t.2 = none ∧ t.1 ∈ xs := by
  obtain ⟨c, hc, rfl⟩ := List.mem_map.mp h; exact ⟨rfl, hc⟩

theorem taggedTrue_of_some {t : Tagged} {lits : List Lit} {k : Int} (h : t.2 = some (lits, k))
    (hc : (count a lits : Int) ≤ k) : TaggedTrue a t := by
  obtain ⟨c, d⟩ := t; simp only at h; subst h; exact hc

theorem taggedTrue_of_none {t : Tagged} (h : t.2 = none) (hc : clauseVal a t.1 = true) :
    TaggedTrue a t := by
  obtain ⟨c, d⟩ := t; simp only at h; subst h; exact hc

theorem tagAtMost_sound {C : Counters} {lits : List Lit} {k : Int} {pw : Bool} {us : List Tagged}
    (h : tagAtMost C lits k pw = .ok us) : ∀ t ∈ us, (count a lits : Int) ≤ k → TaggedTrue a t := by
  intro t ht hk
  unfold tagAtMost at h
  obtain ⟨xs, _, h⟩ := except_bind_ok h
  simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
  exact taggedTrue_of_some (mem_tag ht) hk

/-- The clauses of a cardinality demand that holds: untagged ones hold, tagged ones
carry a demand that holds; a folded formula is true. -/
theorem cardClauses_sound (h1 : a 1 = true) {J : Junctions} (hJ : JRespects a J) {C : Counters}
    {fs : List F} (hnz : fs.all F.nzb = true) {op : CardOp} {k : Int} {pw : Bool}
    (hc : CardHolds op k (fs.filter (F.eval a)).length) {cls : List Tagged} {folded : Option F}
    (h : cardClauses J C fs op k pw = .ok (cls, folded)) :
    (∀ t ∈ cls, TaggedTrue a t) ∧ (∀ g, folded = some g → g.eval a = true) := by
  unfold cardClauses at h
  split at h
  · rename_i g hg
    have hgv := cardFold_sound h1 hnz hc hg
    obtain ⟨cs, hcs, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    refine ⟨fun t ht => ?_, fun g' hg' => by simp only [Option.some.injEq] at hg'; subst hg'; exact hgv⟩
    obtain ⟨h2, hm⟩ := mem_untagged ht
    exact taggedTrue_of_none h2 (require_sound h1 hJ g hgv hcs _ hm)
  · obtain ⟨lits, hlits, h'⟩ := except_bind_ok h
    clear h; have h := h'; clear h'
    have hf2 := mapM_forall2 (P := fun f l => litVal a l = f.eval a ∧ l ≠ 0) fs lits
      (fun f _ l hl => ⟨needLit_sound h1 hJ hl, needLit_ne_zero hl⟩) hlits
    have hcount : count a lits = (fs.filter (F.eval a)).length :=
      filter_length_f2 (forall2_imp (fun _ _ h => h.1) hf2)
    have hlen : lits.length = fs.length := f2_length hf2
    have hnz' : ∀ l ∈ lits, l ≠ 0 := forall2_right (fun _ _ h => h.2) hf2
    have hneg := count_neg a lits hnz'
    have hone : 1 ≤ count a lits → ∀ c ∈ (normClause lits).toList, clauseVal a c = true := by
      intro h1c
      apply normClause_toList h1
      unfold count at h1c
      exact any_of_filter_length _ lits (by omega)
    have up : ∀ (us : List Tagged), tagAtMost C lits k pw = .ok us →
        (count a lits : Int) ≤ k → ∀ t ∈ us, TaggedTrue a t := by
      intro us hus hk t ht
      exact tagAtMost_sound hus t ht hk
    have lo : ∀ (us : List Tagged), tagAtMost C (lits.map (- ·)) ((fs.length : Int) - k) pw = .ok us →
        k ≤ (count a lits : Int) → ∀ t ∈ us, TaggedTrue a t := by
      intro us hus hk t ht
      exact tagAtMost_sound hus t ht (by omega)
    unfold CardHolds at hc
    rw [← hcount] at hc
    cases op <;> simp only at h hc
    · obtain ⟨us, hus, h⟩ := except_bind_ok h
      simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨up us hus hc, by simp⟩
    · split at h
      · rename_i hk
        simp only [beq_iff_eq] at hk; subst hk
        simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        refine ⟨fun t ht => ?_, by simp⟩
        obtain ⟨h2, hm⟩ := mem_untagged ht
        exact taggedTrue_of_none h2 (hone (by omega) _ hm)
      · obtain ⟨us, hus, h⟩ := except_bind_ok h
        simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact ⟨lo us hus hc, by simp⟩
    · split at h
      · rename_i hk
        simp only [beq_iff_eq] at hk; subst hk
        obtain ⟨us, hus, h⟩ := except_bind_ok h
        simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        refine ⟨fun t ht => ?_, by simp⟩
        rcases List.mem_append.mp ht with ht | ht
        · obtain ⟨h2, hm⟩ := mem_untagged ht
          exact taggedTrue_of_none h2 (hone (by omega) _ hm)
        · exact up us hus (by omega) t ht
      · obtain ⟨us, hus, h⟩ := except_bind_ok h
        obtain ⟨vs, hvs, h⟩ := except_bind_ok h
        simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        refine ⟨fun t ht => ?_, by simp⟩
        rcases List.mem_append.mp ht with ht | ht
        · exact up us hus (by omega) t ht
        · exact lo vs hvs (by omega) t ht

end Card

/-! ### One item -/

theorem fixedBy_true {a : Nat → Bool} {g : F} (hg : g.eval a = true) :
    ∀ l ∈ fixedBy g, litVal a l = true := by
  intro l hl
  cases g with
  | lit m => simp only [fixedBy, List.mem_singleton] at hl; subst hl; simpa using hg
  | and items =>
    simp only [fixedBy, List.mem_filterMap] at hl
    obtain ⟨f, hf, hfl⟩ := hl
    rw [F.eval_and, List.all_eq_true] at hg
    have := hg f hf
    cases f <;> simp at hfl
    subst hfl; simpa using this
  | const _ => simp [fixedBy] at hl
  | or _ => simp [fixedBy] at hl

theorem fix_clauses (S : St) (l : Lit) : (S.fix l).clauses = S.clauses := by
  unfold St.fix; split <;> rfl

theorem fix_foldl_clauses : ∀ (ls : List Lit) (S : St), (ls.foldl St.fix S).clauses = S.clauses
  | [], _ => rfl
  | l :: ls, S => by simp only [List.foldl_cons, fix_foldl_clauses ls, fix_clauses]

theorem chain_pairs {a : Nat → Bool} {ν : Atom → Bool} :
    ∀ (xs : List Atom) (ys : List Lit), F2 (fun x l => litVal a l = ν x ∧ l ≠ 0) xs ys →
      ChainOk ν xs → ∀ p ∈ ys.zip (ys.drop 1), litVal a p.2 = true → litVal a p.1 = true
  | [], [], .nil, _ => by simp
  | [_], [_], .cons _ .nil, _ => by simp
  | x :: x' :: xs, y :: y' :: ys, .cons h (.cons h' t), hc => by
    intro p hp
    simp only [List.drop_succ_cons, List.drop_zero, List.zip_cons_cons, List.mem_cons] at hp
    simp only [ChainOk] at hc
    rcases hp with rfl | hp
    · simp only [h.1, h'.1]; exact hc.1
    · have := chain_pairs (x' :: xs) (y' :: ys) (.cons h' t) hc.2 p
      simp only [List.drop_succ_cons, List.drop_zero] at this
      exact this hp

section ItemSound

variable {I : Inst} {T : Tables} {ν : Atom → Bool}

theorem atomLits_f2 (hM : MeaningOk T) (hO : Outside I ν) {S : St} (hF : FixInv (asg T ν) S)
    {msg : Atom → String} (xs : List Atom) {lits : List Lit}
    (h : xs.mapM (fun x => do
      match ← resolve I T S (.atom x) with
      | .lit l => pure l
      | _ => throw (msg x)) = .ok lits) :
    F2 (fun x l => litVal (asg T ν) l = ν x ∧ l ≠ 0) xs lits := by
  apply mapM_forall2 _ _ _ h
  intro x _ l hl
  obtain ⟨g, hg, hl⟩ := except_bind_ok hl
  have := resolve_sound hM hO hF _ g hg
  split at hl
  · simp only [pure, Except.pure, Except.ok.injEq] at hl; subst hl
    simp only [F.eval_lit, RF.eval_atom, F.nzb_lit, bne_iff_ne, ne_eq] at this
    exact this
  · simp [throw, throwThe, MonadExceptOf.throw] at hl

/-- **One item.** If `ν` satisfies an item, every clause `itemClauses` emits is true under
the meaning assignment (or carries a true demand), and the fixed literals stay true. -/
theorem itemClauses_sound (hM : MeaningOk T) (hO : Outside I ν) {S : St}
    (hF : FixInv (asg T ν) S) (it : Item) (hit : it.Holds ν) {cls : List Tagged} {S' : St}
    (h : itemClauses I T S it = .ok (cls, S')) :
    (∀ t ∈ cls, TaggedTrue (asg T ν) t) ∧ FixInv (asg T ν) S' ∧ S'.clauses = S.clauses := by
  have h1 := asg_one (ν := ν) hM
  have hJ := jRespects (ν := ν) hM
  cases it with
  | req f =>
    simp only [Item.Holds] at hit
    simp only [itemClauses] at h
    obtain ⟨g, hg, h⟩ := except_bind_ok h
    obtain ⟨cs, hcs, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have hgv := resolve_sound hM hO hF f g hg
    rw [hit] at hgv
    refine ⟨fun t ht => ?_, fixInv_foldl _ hF (fixedBy_true hgv.1), fix_foldl_clauses _ _⟩
    obtain ⟨h2, hm⟩ := mem_untagged ht
    exact taggedTrue_of_none h2 (require_sound h1 hJ g hgv.1 hcs _ hm)
  | card items op k pw =>
    simp only [Item.Holds] at hit
    simp only [itemClauses] at h
    obtain ⟨fs, hfs, h⟩ := except_bind_ok h
    obtain ⟨⟨cs, folded⟩, hcs, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have hf2 := mapM_forall2 (P := fun r g => g.eval (asg T ν) = r.eval ν ∧ g.nzb = true)
      items fs (fun r _ g hg => resolve_sound hM hO hF r g hg) hfs
    have hnz : fs.all F.nzb = true := List.all_eq_true.mpr (forall2_right (fun _ _ h => h.2) hf2)
    have hcnt : (fs.filter (F.eval (asg T ν))).length = (items.filter (RF.eval ν)).length :=
      filter_length_f2 (forall2_imp (fun _ _ h => h.1) hf2)
    rw [← hcnt] at hit
    obtain ⟨hcl, hfold⟩ := cardClauses_sound h1 hJ hnz hit hcs
    refine ⟨hcl, ?_, ?_⟩
    · cases folded with
      | none => exact hF
      | some g => exact fixInv_foldl _ hF (fixedBy_true (hfold g rfl))
    · cases folded with
      | none => rfl
      | some g => exact fix_foldl_clauses _ _
  | choice opts =>
    simp only [Item.Holds] at hit
    simp only [itemClauses] at h
    obtain ⟨lits, hlits, h⟩ := except_bind_ok h
    obtain ⟨us, hus, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have hf2 := atomLits_f2 hM hO hF opts hlits
    have hcount : count (asg T ν) lits = (opts.filter ν).length :=
      filter_length_f2 (forall2_imp (fun _ _ h => h.1) hf2)
    refine ⟨fun t ht => ?_, hF, rfl⟩
    rcases List.mem_append.mp ht with ht | ht
    · obtain ⟨h2, hm⟩ := mem_untagged ht
      apply taggedTrue_of_none h2
      apply normClause_toList h1 _ _ hm
      unfold count at hcount
      exact any_of_filter_length _ lits (by omega)
    · exact taggedTrue_of_some (mem_tag ht) (by omega)
  | chain xs =>
    simp only [Item.Holds] at hit
    simp only [itemClauses] at h
    obtain ⟨lits, hlits, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have hf2 := atomLits_f2 hM hO hF xs hlits
    have hp := chain_pairs xs lits hf2 hit
    refine ⟨fun t ht => ?_, hF, rfl⟩
    obtain ⟨h2, hm⟩ := mem_untagged ht
    apply taggedTrue_of_none h2
    obtain ⟨⟨prev, l⟩, hpl, hn⟩ := List.mem_filterMap.mp hm
    apply normClause_sound h1 _ hn
    have hpv := hp _ hpl
    have hl0 : l ≠ 0 := by
      have := List.of_mem_zip hpl
      exact forall2_right (fun _ _ h => h.2) hf2 l (List.mem_of_mem_drop this.2)
    simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false, litVal_neg _ hl0]
    cases hlv : litVal (asg T ν) l
    · rfl
    · simp [hpv hlv]

end ItemSound

/-! ### The regrounding loop -/

/-- The loop invariant: recorded clauses hold, fixed literals agree. -/
def StInv (a : Nat → Bool) (S : St) : Prop :=
  (∀ c, S.clauses.contains c = true → clauseVal a c = true) ∧ FixInv a S

theorem stInv_empty (a : Nat → Bool) : StInv a ({} : St) :=
  ⟨fun c h => by simp [St.clauses] at h, fixInv_empty a⟩

theorem taggedOk_sound {a : Nat → Bool} {T : Tables} (hC : CtrRespects a T) {t : Tagged}
    (hok : taggedOk T t = true) (ht : TaggedTrue a t) : clauseVal a t.1 = true := by
  obtain ⟨c, d⟩ := t
  cases d with
  | none => exact ht
  | some d =>
    obtain ⟨lits, k⟩ := d
    exact cardValid_sound hC lits k c ht hok

theorem addClauses_sound {a : Nat → Bool} {T : Tables} (hC : CtrRespects a T) (label : String) :
    ∀ (cls : List Tagged) (S : St) (bad : Nat) (msg : String), StInv a S →
      (∀ t ∈ cls, TaggedTrue a t) → StInv a (St.addClauses T label (S, bad, msg) cls).1
  | [], S, _, _, hS, _ => hS
  | t :: rest, S, bad, msg, hS, ht => by
    have hrest : ∀ t ∈ rest, TaggedTrue a t := fun t' h => ht t' (List.mem_cons_of_mem _ h)
    simp only [St.addClauses]
    split
    · exact addClauses_sound hC label rest _ _ _ hS hrest
    · rename_i hok
      simp only [Bool.not_eq_true', Bool.not_eq_false] at hok
      split
      · exact addClauses_sound hC label rest _ _ _ hS hrest
      · apply addClauses_sound hC label rest _ _ _ _ hrest
        refine ⟨fun c hc => ?_, hS.2⟩
        simp only [Std.HashMap.contains_insert, Bool.or_eq_true, beq_iff_eq] at hc
        rcases hc with rfl | hc
        · exact taggedOk_sound hC hok (ht t List.mem_cons_self)
        · exact hS.1 c hc

theorem item_sound {I : Inst} {T : Tables} {ν : Atom → Bool} (hM : MeaningOk T) (hO : Outside I ν)
    (label : String) (acc : St × Nat × Nat × String) (it : Item) (hit : it.Holds ν)
    (hS : StInv (asg T ν) acc.1) : StInv (asg T ν) (St.item I T label acc it).1 := by
  obtain ⟨S, ok, bad, msg⟩ := acc
  simp only [St.item]
  split
  · rename_i cls S' hic
    have := itemClauses_sound hM hO hS.2 it hit hic
    exact addClauses_sound (ctrRespects hM) label cls S' bad msg
      ⟨fun c hc => hS.1 c (by rw [← this.2.2]; exact hc), this.2.1⟩ this.1
  · exact hS

theorem items_foldl_sound {I : Inst} {T : Tables} {ν : Atom → Bool} (hM : MeaningOk T)
    (hO : Outside I ν) (label : String) :
    ∀ (its : List Item) (acc : St × Nat × Nat × String), (∀ it ∈ its, it.Holds ν) →
      StInv (asg T ν) acc.1 → StInv (asg T ν) (its.foldl (St.item I T label) acc).1
  | [], _, _, hS => hS
  | it :: rest, acc, hit, hS => by
    simp only [List.foldl_cons]
    exact items_foldl_sound hM hO label rest _ (fun i h => hit i (List.mem_cons_of_mem _ h))
      (item_sound hM hO label acc it (hit it List.mem_cons_self) hS)

theorem family_sound {I : Inst} {T : Tables} {ν : Atom → Bool} (hM : MeaningOk T)
    (hO : Outside I ν) (S : St) (fam : Family) (hfam : ∀ it ∈ fam.2, it.Holds ν)
    (hS : StInv (asg T ν) S) : StInv (asg T ν) (S.family I T fam) := by
  have := items_foldl_sound hM hO fam.1 fam.2 (S, 0, 0, "") hfam hS
  unfold St.family
  exact this

/-- **The regrounding loop.** After all families, every recorded clause holds under the
meaning assignment of a valuation that satisfies every item. -/
theorem families_sound {I : Inst} {T : Tables} {ν : Atom → Bool} (hM : MeaningOk T)
    (hO : Outside I ν) : ∀ (fams : List Family) (S : St), FamiliesHold ν fams →
      StInv (asg T ν) S → StInv (asg T ν) (fams.foldl (fun S fam => S.family I T fam) S)
  | [], _, _, hS => hS
  | fam :: rest, S, hf, hS => by
    simp only [List.foldl_cons]
    exact families_sound hM hO rest _ (fun f h => hf f (List.mem_cons_of_mem _ h))
      (family_sound hM hO S fam (hf fam List.mem_cons_self) hS)

/-! ## Accepting the Rust clauses -/

theorem asg_zero {T : Tables} {ν : Atom → Bool} : asg T ν 0 = false := by
  unfold asg
  suffices ∀ n, asgUpTo T ν n 0 = false from this _
  intro n
  induction n with
  | zero => rfl
  | succ n ih => simp only [asgUpTo]; rw [if_neg (by omega)]; exact ih

theorem litVal_zero {a : Nat → Bool} (h0 : a 0 = false) : litVal a 0 = true := by
  simp [litVal, h0]

/-- A clause holds when its normal form does. -/
theorem normClause_back {a : Nat → Bool} (h1 : a 1 = true) {ls c : List Lit}
    (h : normClause ls = some c) (hc : clauseVal a c = true) : clauseVal a ls = true := by
  unfold normClause at h
  split at h
  · simp at h
  · simp only at h
    split at h
    · simp at h
    · split at h
      · simp only [Option.some.injEq] at h; subst h
        simp [clauseVal, litVal_neg_one h1] at hc
      · simp only [Option.some.injEq] at h; subst h
        obtain ⟨l, hl, hlv⟩ := List.any_eq_true.mp hc
        rw [List.mem_eraseDups, List.mem_mergeSort, List.mem_filter] at hl
        exact List.any_eq_true.mpr ⟨l, hl.1, hlv⟩

/-- The definition clauses of a junction hold when the junction literal has the junction's value. -/
theorem junctionDefs_true {a : Nat → Bool} (h0 : a 0 = false) {l : Lit} (hl : l ≠ 0)
    {isAnd : Bool} {cs : List Lit} (hv : litVal a l = lv a isAnd cs) :
    ∀ d ∈ junctionDefs l isAnd cs, clauseVal a d = true := by
  have hflip : ∀ c ∈ cs, litVal a c = false → litVal a (-c) = true := by
    intro c _ hc
    have : c ≠ 0 := by intro e; subst e; rw [litVal_zero h0] at hc; simp at hc
    rw [litVal_neg a this, hc]; rfl
  intro d hd
  cases isAnd
  · simp only [junctionDefs, Bool.false_eq_true, if_false, List.mem_append, List.mem_singleton,
      List.mem_map] at hd
    simp only [lv, Bool.false_eq_true, if_false] at hv
    rcases hd with rfl | ⟨c, hc, rfl⟩
    · simp only [clauseVal, List.any_cons, litVal_neg a hl, hv]
      cases h : cs.any (litVal a) <;> simp [h]
    · simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false, hv]
      cases h : litVal a c
      · simp [hflip c hc h]
      · simp [List.any_eq_true.mpr ⟨c, hc, h⟩]
  · simp only [junctionDefs, if_true, List.mem_append, List.mem_singleton, List.mem_map] at hd
    simp only [lv, if_true] at hv
    rcases hd with ⟨c, hc, rfl⟩ | rfl
    · simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false, litVal_neg a hl, hv]
      cases h : litVal a c
      · simp; exact ⟨c, hc, h⟩
      · simp
    · simp only [clauseVal, List.any_cons, hv]
      cases h : cs.all (litVal a)
      · obtain ⟨c, hc, hcv⟩ := List.all_eq_false.mp h
        simp only [Bool.false_or, List.any_map, List.any_eq_true, Function.comp]
        exact ⟨c, hc, hflip c hc (by simpa using hcv)⟩
      · rfl

theorem ok_ne_zero {T : Tables} (hM : MeaningOk T) {l : Lit} {isAnd : Bool} {cs : List Lit}
    (h : T.J.ok l isAnd cs = true) : l ≠ 0 := by
  simp only [Tables.J] at h
  split at h
  · rename_i hm
    have := ne_zero_of_some hM hm
    exact fun e => this (by simp [e])
  · simp at h

theorem junctionClauses_sound {T : Tables} {ν : Atom → Bool} (hM : MeaningOk T) {key : List Lit}
    (h : (junctionClauses T).contains key = true) : clauseVal (asg T ν) key = true := by
  have h1 := asg_one (ν := ν) hM
  unfold junctionClauses at h
  rw [Std.HashSet.contains_ofList, List.contains_iff_mem, List.mem_flatMap] at h
  obtain ⟨⟨⟨isAnd, cs⟩, l⟩, _, hk⟩ := h
  simp only at hk
  by_cases hok : T.J.ok l isAnd cs = true
  · rw [if_pos hok] at hk
    obtain ⟨d, hd, hn⟩ := List.mem_filterMap.mp hk
    exact normClause_sound h1
      (junctionDefs_true asg_zero (ok_ne_zero hM hok) (jRespects hM l isAnd cs hok) d hd) hn
  · rw [if_neg hok] at hk; simp at hk

theorem acceptKey_sound {T : Tables} {S : St} {ν : Atom → Bool} (hM : MeaningOk T)
    (hS : StInv (asg T ν) S) {c : List Lit} (h : acceptKey S (junctionClauses T) c = true) :
    clauseVal (asg T ν) c = true := by
  have h1 := asg_one (ν := ν) hM
  unfold acceptKey at h
  simp only [Bool.or_eq_true, beq_iff_eq] at h
  have hkey : clauseVal (asg T ν) ((normClause c).getD c) = true := by
    rcases h with (h | h) | h
    · exact hS.1 _ h
    · rw [h]; simp [clauseVal, litVal_one h1]
    · exact junctionClauses_sound hM h
  cases hn : normClause c with
  | none => rw [hn] at hkey; exact hkey
  | some k => rw [hn] at hkey; exact normClause_back h1 hn hkey

/-! ## Fixed literals and the final CNF -/

theorem fixed_true {a : Nat → Bool} {S : St} (hF : FixInv a S) {fixed : List Lit}
    (h : (sortLits (S.fixed.toList.map (fun (v, b) => if b then (v : Int) else -(v : Int))) ==
      sortLits fixed) = true) : ∀ l ∈ fixed, litVal a l = true := by
  intro l hl
  simp only [beq_iff_eq] at h
  have : l ∈ sortLits fixed := by unfold sortLits; rw [List.mem_mergeSort]; exact hl
  rw [← h] at this
  unfold sortLits at this
  rw [List.mem_mergeSort, List.mem_map] at this
  obtain ⟨⟨v, b⟩, hvb, rfl⟩ := this
  rw [Std.HashMap.mem_toList_iff_getElem?_eq_some, ← Std.HashMap.get?_eq_getElem?] at hvb
  obtain ⟨hv0, hab⟩ := hF v b hvb
  have hpos : (v : Int) > 0 := by omega
  cases b
  · simp only [Bool.false_eq_true, if_false]
    rw [litVal_neg a (by omega)]
    simp [litVal, hab, Nat.pos_of_ne_zero hv0]
  · simp [litVal, hab, Nat.pos_of_ne_zero hv0]

/-- The final CNF holds when the pre-propagation clauses and the fixed literals do. -/
theorem finalVerdict_sound {a : Nat → Bool} {fixed : List Lit} {pre : List (List Lit)}
    {finalCnf : Array (List Lit)} {numVars : Nat}
    (hv : (finalVerdict fixed pre finalCnf numVars).1 = true)
    (hfix : ∀ l ∈ fixed, litVal a l = true) (hpre : ∀ c ∈ pre, clauseVal a c = true) :
    ∀ c ∈ finalCnf.toList, clauseVal a c = true := by
  unfold finalVerdict at hv
  split at hv
  · rename_i trace _
    split at hv
    · rename_i asgS hcheck
      simp only [beq_iff_eq] at hv
      rw [hv]
      apply expectedFinal_sound pre asgS numVars _ hpre
      apply checkTrace_sound _ _ trace.toList {} asgS _ hcheck
      · intro l hl
        rw [Std.HashSet.contains_ofList, List.contains_iff_mem] at hl
        exact hfix l hl
      · intro c hc
        rw [Std.HashSet.contains_ofList, List.contains_iff_mem] at hc
        exact hpre c hc
      · intro m hm; simp at hm
    · simp at hv
  · simp only [beq_iff_eq] at hv
    rw [hv]; exact hpre

/-! ## The whole check -/

theorem prepare_spec {d : Dump} {numVars : Nat} {P : Prepared} (h : prepare d numVars = .ok P) :
    P.S = (allFamilies d.inst P.live).foldl (fun S fam => S.family d.inst P.T fam) {} ∧
    P.live = P.tuples.filter (fun x => !isDead d.inst P.T0 x.2) ∧
    P.deadOk = P.tuples.all (fun x => !isDead d.inst P.T0 x.2 || isDead d.inst P.T x.2) ∧
    P.tuples.Perm (feedTuples d.inst) := by
  unfold prepare at h
  obtain ⟨T0, _, h⟩ := except_bind_ok h
  obtain ⟨T, _, h⟩ := except_bind_ok h
  simp only [pure, Except.pure, Except.ok.injEq] at h
  subst h
  exact ⟨rfl, rfl, rfl, List.mergeSort_perm _ _⟩

/-- A tuple whose formula holds is live (it was not dropped as dead). -/
theorem live_complete {d : Dump} {numVars : Nat} {P : Prepared} (h : prepare d numVars = .ok P)
    (hM : MeaningOk P.T) (hdead : P.deadOk = true) {ν : Atom → Bool} (hO : Outside d.inst ν)
    {x : Tuple} (hx : x ∈ P.tuples) (hv : x.2.eval ν = true) : x ∈ P.live := by
  obtain ⟨_, hlive, hdk, _⟩ := prepare_spec h
  rw [hlive, List.mem_filter]
  refine ⟨hx, ?_⟩
  rw [hdk, List.all_eq_true] at hdead
  have := hdead x hx
  cases h0 : isDead d.inst P.T0 x.2
  · rfl
  · rw [h0] at this
    simp only [Bool.not_true, Bool.false_or] at this
    unfold isDead at this
    split at this
    · rename_i hr
      have := (resolve_sound hM hO (fixInv_empty (asg P.T ν)) x.2 _ hr).1
      rw [hv] at this; simp at this
    · simp at this

/--
**The regrounding check, as one theorem.** If `check` reports `ok`, then for every atom
valuation `ν` that follows the out-of-box convention and satisfies every item of the
regrounded rule families, the meaning assignment `asg P.T ν` satisfies every clause of
the final CNF the solver receives (with variable 1 true).
-/
theorem check_sound {d : Dump} {finalCnf : Array (List Lit)} {numVars : Nat} {r : Report}
    (h : check d finalCnf numVars = .ok r) (hok : r.ok = true) :
    ∃ P : Prepared, prepare d numVars = .ok P ∧ MeaningOk P.T ∧ P.deadOk = true ∧
      (∀ c ∈ finalCnf.toList, 0 ∉ c) ∧
      ∀ ν, Outside d.inst ν → FamiliesHold ν (allFamilies d.inst P.live) →
        asg P.T ν 1 = true ∧ ∀ c ∈ finalCnf.toList, clauseVal (asg P.T ν) c = true := by
  unfold check at h
  dsimp only at h
  split at h
  · simp only [pure, Except.pure, Except.ok.injEq] at h; subst h; simp at hok
  · obtain ⟨P, hP, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    simp only [Bool.and_eq_true] at hok
    obtain ⟨⟨⟨⟨⟨hacc, hfix⟩, hstrict⟩, hmean⟩, hdead⟩, hnz⟩ := hok
    have hM := meaningOk_spec hmean
    refine ⟨P, hP, hM, hdead, ?_, fun ν hO hfam => ?_⟩
    · intro c hc h0
      have := List.all_eq_true.mp hnz c hc
      rw [List.contains_iff_mem.mpr h0] at this
      simp at this
    · have hS : StInv (asg P.T ν) P.S := by
        rw [(prepare_spec hP).1]
        exact families_sound hM hO _ {} hfam (stInv_empty _)
      refine ⟨asg_one hM, ?_⟩
      apply finalVerdict_sound hstrict (fixed_true hS.2 hfix)
      intro c hc
      exact acceptKey_sound hM hS (List.all_eq_true.mp hacc c hc)

/-! ## The LRAT side -/

/-- The CNF over `Nat` atoms that `lrat-check` builds from a DIMACS file (`LratCheck.parseDimacs`):
literal `v` is atom `|v| - 1` with polarity `v > 0`. -/
def dimacsCnf (cls : List (List Lit)) : Std.Sat.CNF Nat :=
  ⟨(cls.map fun c =>
    Std.Sat.CNF.Clause.ofLiterals (c.map fun v => (v.natAbs - 1, decide (v > 0)))).toArray⟩

theorem dimacsClause_eval (a : Nat → Bool) (c : List Lit) (hnz : 0 ∉ c) :
    Std.Sat.CNF.Clause.eval (fun i => a (i + 1))
      (Std.Sat.CNF.Clause.ofLiterals (c.map fun v => (v.natAbs - 1, decide (v > 0)))) =
      clauseVal a c := by
  simp only [Std.Sat.CNF.Clause.eval, Std.Sat.CNF.Clause.literals_ofLiterals, List.any_map,
    clauseVal]
  have key : ∀ v ∈ c, (a (v.natAbs - 1 + 1) == decide (v > 0)) = litVal a v := by
    intro v hv
    have h0 : v ≠ 0 := fun e => hnz (e ▸ hv)
    have : v.natAbs - 1 + 1 = v.natAbs := Nat.sub_add_cancel (Int.natAbs_pos.mpr h0)
    rw [this]
    unfold litVal
    by_cases hp : v > 0 <;> cases a v.natAbs <;> simp [hp]
  apply Bool.eq_iff_iff.mpr
  simp only [List.any_eq_true, Function.comp]
  constructor
  · rintro ⟨v, hv, h⟩; exact ⟨v, hv, by rw [← key v hv]; exact h⟩
  · rintro ⟨v, hv, h⟩; exact ⟨v, hv, by rw [key v hv]; exact h⟩

/-- A model of the clause list gives a model of the DIMACS CNF (shifted by one variable). -/
theorem dimacsCnf_eval (a : Nat → Bool) (cls : List (List Lit)) (hnz : ∀ c ∈ cls, 0 ∉ c)
    (hc : ∀ c ∈ cls, clauseVal a c = true) : (dimacsCnf cls).eval (fun i => a (i + 1)) = true := by
  simp only [Std.Sat.CNF.eval, dimacsCnf, List.all_toArray, List.all_map, List.all_eq_true,
    Function.comp]
  intro c hcm
  rw [dimacsClause_eval a c (hnz c hcm)]
  exact hc c hcm

/--
**End to end, at the level of the rule items.** If `cnf-check` accepts the dump
(`check … = .ok r`, `r.ok`) and Lean's verified LRAT checker accepts a proof for the
final CNF, then no atom valuation that follows the out-of-box convention satisfies
every item of the regrounded rule families.
-/
theorem no_valuation_of_lrat {d : Dump} {finalCnf : Array (List Lit)} {numVars : Nat} {r : Report}
    (h : check d finalCnf numVars = .ok r) (hok : r.ok = true)
    (proof : Array Std.Tactic.BVDecide.LRAT.IntAction)
    (hl : Std.Tactic.BVDecide.LRAT.check proof (dimacsCnf finalCnf.toList) = true) :
    ∃ P : Prepared, prepare d numVars = .ok P ∧ MeaningOk P.T ∧ P.deadOk = true ∧
      ∀ ν, Outside d.inst ν → ¬ FamiliesHold ν (allFamilies d.inst P.live) := by
  obtain ⟨P, hP, hM, hdead, hnz, hsound⟩ := check_sound h hok
  refine ⟨P, hP, hM, hdead, fun ν hO hfam => ?_⟩
  obtain ⟨_, hc⟩ := hsound ν hO hfam
  have hsat := dimacsCnf_eval (asg P.T ν) finalCnf.toList hnz hc
  have hunsat := OptCert.cnf_unsat_of_check proof _ hl (fun i => asg P.T ν (i + 1))
  rw [hunsat] at hsat
  exact Bool.false_ne_true hsat

end RedstoneFormal.CnfGround
