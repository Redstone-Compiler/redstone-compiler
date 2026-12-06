import RedstoneFormal.CnfCheckLib

/-!
# Track V-CNF, part 4: what an accepted regrounding means

The encoder mirror of `CnfGround.lean` is correct with respect to plain Boolean
evaluation: a normalised junction evaluates like the junction it came from
(`eval_junction`), negation negates (`eval_neg`), a literal found by `litOf`
evaluates like its formula (`litVal_litOf`), every clause `require` emits holds
when the formula holds (`require_sound`), and a normalised clause holds exactly
when the clause does (`normClause_some`, `normClause_none`).

Everything is stated for an arbitrary assignment `a : Nat → Bool` with `a 1 = true`
(variable 1 is rsdsl's constant true) and an arbitrary junction table whose
`ok` answers are *respected* by `a` (`JRespects`). `CnfSoundMain.lean` builds such
an assignment from an atom valuation and the dumped meaning table.
-/

namespace RedstoneFormal.CnfGround

/-! ## Literal and formula semantics -/

/-- The value of a literal; variable `natAbs`, true when positive. -/
def litVal (a : Nat → Bool) (l : Lit) : Bool := if l > 0 then a l.natAbs else !(a l.natAbs)

def clauseVal (a : Nat → Bool) (c : List Lit) : Bool := c.any (litVal a)

theorem litVal_neg (a : Nat → Bool) {l : Int} (h : l ≠ 0) : litVal a (-l) = !litVal a l := by
  unfold litVal
  rw [Int.natAbs_neg]
  by_cases hl : l > 0
  · have : ¬ (-l > 0) := by omega
    simp only [hl, this, ite_true, ite_false]
  · have : -l > 0 := by omega
    simp only [hl, this, ite_true, ite_false, Bool.not_not]

theorem litVal_one {a : Nat → Bool} (h1 : a 1 = true) : litVal a 1 = true := by
  simp [litVal, h1]

theorem litVal_neg_one {a : Nat → Bool} (h1 : a 1 = true) : litVal a (-1) = false := by
  simp [litVal, h1]

namespace F

/-- Plain evaluation of the formula IR. -/
def eval (a : Nat → Bool) : F → Bool
  | .const b => b
  | .lit l => litVal a l
  | .and fs => fs.attach.all fun ⟨f, _⟩ => eval a f
  | .or fs => fs.attach.any fun ⟨f, _⟩ => eval a f

/-- The value of a junction of kind `isAnd` over a list. -/
def jv (a : Nat → Bool) (isAnd : Bool) (fs : List F) : Bool :=
  if isAnd then fs.all (eval a) else fs.any (eval a)

@[simp] theorem eval_and (a : Nat → Bool) (fs : List F) : (F.and fs).eval a = fs.all (eval a) := by
  simp [eval]

@[simp] theorem eval_or (a : Nat → Bool) (fs : List F) : (F.or fs).eval a = fs.any (eval a) := by
  simp [eval]

@[simp] theorem eval_const (a : Nat → Bool) (b : Bool) : (F.const b).eval a = b := by simp [eval]
@[simp] theorem eval_lit (a : Nat → Bool) (l : Lit) : (F.lit l).eval a = litVal a l := by simp [eval]

theorem jv_cons (a : Nat → Bool) (isAnd : Bool) (f : F) (fs : List F) :
    jv a isAnd (f :: fs) = (if isAnd then f.eval a && jv a isAnd fs else f.eval a || jv a isAnd fs) := by
  cases isAnd <;> simp [jv]

theorem jv_append (a : Nat → Bool) (isAnd : Bool) (xs ys : List F) :
    jv a isAnd (xs ++ ys) = (if isAnd then jv a isAnd xs && jv a isAnd ys
      else jv a isAnd xs || jv a isAnd ys) := by
  cases isAnd <;> simp [jv]

/-- What `flatten` returns. -/
theorem flatten_spec {a : Nat → Bool} (h1 : a 1 = true) (isAnd : Bool) (items : List F) :
    (∀ out, flatten isAnd items = some out → jv a isAnd out = jv a isAnd items) ∧
    (flatten isAnd items = none → jv a isAnd items = !isAnd) := by
  induction items with
  | nil => simp [flatten]
  | cons f rest ih =>
    obtain ⟨ihs, ihn⟩ := ih
    cases f with
    | const b =>
      cases b <;> cases isAnd <;> simp_all [flatten, jv]
    | lit l =>
      have hb1 : litVal a 1 = true := litVal_one h1
      have hb2 : litVal a (-1) = false := litVal_neg_one h1
      cases hr : flatten isAnd rest with
      | none =>
        have := ihn hr
        by_cases hu : l = 1
        · subst hu; cases isAnd <;> simp_all [flatten, jv]
        · by_cases hz : l = -1
          · subst hz; cases isAnd <;> simp_all [flatten, jv]
          · cases isAnd <;> simp_all [flatten, jv]
      | some o =>
        have := ihs o hr
        by_cases hu : l = 1
        · subst hu; cases isAnd <;> simp_all [flatten, jv]
        · by_cases hz : l = -1
          · subst hz; cases isAnd <;> simp_all [flatten, jv]
          · cases isAnd <;> simp_all [flatten, jv]
    | and inner =>
      cases hr : flatten isAnd rest with
      | none => have := ihn hr; cases isAnd <;> simp_all [flatten, jv]
      | some o =>
        have := ihs o hr
        cases isAnd <;> simp_all [flatten, jv] <;> intro out h <;> subst h <;> simp_all
    | or inner =>
      cases hr : flatten isAnd rest with
      | none => have := ihn hr; cases isAnd <;> simp_all [flatten, jv]
      | some o =>
        have := ihs o hr
        cases isAnd <;> simp_all [flatten, jv] <;> intro out h <;> subst h <;> simp_all

theorem dedupLits_all (p : F → Bool) : ∀ l : List F, (dedupLits l).all p = l.all p
  | [] => by simp [dedupLits]
  | [x] => by simp [dedupLits]
  | x :: y :: rest => by
    have ih := dedupLits_all p (y :: rest)
    cases x <;> cases y <;> simp only [dedupLits] <;> (try split) <;> simp_all <;>
      (try (rename_i h; subst h)) <;> simp_all [Bool.and_assoc]

theorem dedupLits_any (p : F → Bool) : ∀ l : List F, (dedupLits l).any p = l.any p
  | [] => by simp [dedupLits]
  | [x] => by simp [dedupLits]
  | x :: y :: rest => by
    have ih := dedupLits_any p (y :: rest)
    cases x <;> cases y <;> simp only [dedupLits] <;> (try split) <;> simp_all <;>
      (try (rename_i h; subst h)) <;> simp_all [Bool.or_assoc]

theorem jv_dedup (a : Nat → Bool) (isAnd : Bool) (l : List F) :
    jv a isAnd (dedupLits l) = jv a isAnd l := by
  cases isAnd <;> simp [jv, dedupLits_all, dedupLits_any]

theorem jv_perm (a : Nat → Bool) (isAnd : Bool) {l l' : List F} (h : l.Perm l') :
    jv a isAnd l = jv a isAnd l' := by
  cases isAnd <;> simp [jv, h.all_eq, h.any_eq]

theorem complementary_mem : ∀ l : List F, complementary l = true →
    ∃ x : Int, x ≠ 0 ∧ F.lit x ∈ l ∧ F.lit (-x) ∈ l
  | [] => by simp [complementary]
  | [_] => by simp [complementary]
  | x :: y :: rest => by
    intro h
    simp only [complementary, Bool.or_eq_true] at h
    rcases h with h | h
    · cases x <;> cases y <;> simp at h
      rename_i u v
      obtain ⟨h1, h2⟩ := h
      refine ⟨u, h2, by simp, ?_⟩
      subst h1; simp
    · obtain ⟨z, hz, h1, h2⟩ := complementary_mem (y :: rest) h
      exact ⟨z, hz, List.mem_cons_of_mem _ h1, List.mem_cons_of_mem _ h2⟩

theorem jv_complementary (a : Nat → Bool) (isAnd : Bool) (l : List F)
    (h : complementary l = true) : jv a isAnd l = !isAnd := by
  obtain ⟨x, hx, h1, h2⟩ := complementary_mem l h
  have hn := litVal_neg a hx
  cases isAnd
  · simp only [jv, Bool.false_eq_true, if_false, Bool.not_false, List.any_eq_true]
    by_cases hv : litVal a x = true
    · exact ⟨_, h1, by simpa using hv⟩
    · exact ⟨_, h2, by simp_all⟩
  · simp only [jv, if_true, Bool.not_true, List.all_eq_false]
    by_cases hv : litVal a x = true
    · exact ⟨_, h2, by simp_all⟩
    · exact ⟨_, h1, by simpa using hv⟩

/-- `junction` evaluates like the junction it normalises. -/
theorem eval_junction {a : Nat → Bool} (h1 : a 1 = true) (isAnd : Bool) (items : List F) :
    (junction isAnd items).eval a = jv a isAnd items := by
  obtain ⟨hs, hn⟩ := flatten_spec h1 isAnd items
  unfold junction
  simp only
  generalize hflat : (if items.any (nested isAnd) then flatten isAnd items else some items) = flat
  have key : ∀ out, flat = some out → jv a isAnd out = jv a isAnd items := by
    intro out h; subst hflat; split at h
    · exact hs out h
    · simp at h; subst h; rfl
  have keyn : flat = none → jv a isAnd items = !isAnd := by
    intro h; subst hflat; split at h
    · exact hn h
    · simp at h
  cases flat with
  | none => simp [keyn rfl]
  | some out =>
    have hout := key out rfl
    simp only
    generalize hits : (if out.length > 1 then dedupLits (out.mergeSort keyLe) else out) = its
    have hits' : jv a isAnd its = jv a isAnd items := by
      rw [← hout, ← hits]; split
      · rw [jv_dedup, jv_perm a isAnd (List.mergeSort_perm out keyLe)]
      · rfl
    by_cases hc : (its.length > 1 && complementary its) = true
    · simp only [hc, if_true, eval_const]
      simp only [Bool.and_eq_true] at hc
      rw [← hits', jv_complementary a isAnd its hc.2]
    · simp only [hc, Bool.false_eq_true, if_false]
      rw [← hits']
      match its with
      | [] => cases isAnd <;> simp [jv]
      | [f] => cases isAnd <;> simp [jv]
      | f :: g :: rest => cases isAnd <;> simp [jv]

/-- No literal `0` anywhere (rsdsl never builds one). -/
def NoZero : F → Prop
  | .const _ => True
  | .lit l => l ≠ 0
  | .and fs => ∀ f ∈ fs, NoZero f
  | .or fs => ∀ f ∈ fs, NoZero f

theorem eval_neg {a : Nat → Bool} (h1 : a 1 = true) : ∀ f : F, NoZero f → f.neg.eval a = !f.eval a
  | .const b, _ => by simp [neg]
  | .lit l, h => by simp [neg, NoZero] at h ⊢; exact litVal_neg a h
  | .and fs, h => by
    simp only [neg]; rw [eval_junction h1]
    have ih : ∀ x ∈ fs.attach, x.val.neg.eval a = !x.val.eval a :=
      fun x _ =>
        have : sizeOf x.val < 1 + sizeOf fs := by
          have := List.sizeOf_lt_of_mem x.property; omega
        eval_neg h1 x.val (by unfold NoZero at h; exact h x.val x.property)
    simp only [jv, Bool.false_eq_true, if_false, eval_and, List.any_map]
    cases hv : fs.all (eval a)
    · simp only [List.all_eq_false] at hv; obtain ⟨f, hf, hv⟩ := hv
      simp only [Bool.not_false, List.any_eq_true]
      refine ⟨⟨f, hf⟩, List.mem_attach _ _, ?_⟩
      simp only [Function.comp, ih ⟨f, hf⟩ (List.mem_attach _ _)]; simpa using hv
    · simp only [List.all_eq_true] at hv
      simp only [Bool.not_true, List.any_eq_false]; intro x hx
      simp only [Function.comp, ih x hx, hv x.val x.property]; simp
  | .or fs, h => by
    simp only [neg]; rw [eval_junction h1]
    have ih : ∀ x ∈ fs.attach, x.val.neg.eval a = !x.val.eval a :=
      fun x _ =>
        have : sizeOf x.val < 1 + sizeOf fs := by
          have := List.sizeOf_lt_of_mem x.property; omega
        eval_neg h1 x.val (by unfold NoZero at h; exact h x.val x.property)
    simp only [jv, if_true, eval_or, List.all_map]
    cases hv : fs.any (eval a)
    · simp only [List.any_eq_false] at hv
      simp only [Bool.not_false, List.all_eq_true]; intro x hx
      simp only [Function.comp, ih x hx]; simpa using hv x.val x.property
    · simp only [List.any_eq_true] at hv; obtain ⟨f, hf, hv⟩ := hv
      simp only [Bool.not_true, List.all_eq_false]
      refine ⟨⟨f, hf⟩, List.mem_attach _ _, ?_⟩
      simp only [Function.comp, ih ⟨f, hf⟩ (List.mem_attach _ _), hv]; simp
termination_by f => sizeOf f
decreasing_by all_goals (simp_wf; omega)

end F

end RedstoneFormal.CnfGround

namespace RedstoneFormal.CnfGround

/-! ## Junction literals -/

/-- A junction of kind `isAnd` over literals. -/
def lv (a : Nat → Bool) (isAnd : Bool) (ls : List Lit) : Bool :=
  if isAnd then ls.all (litVal a) else ls.any (litVal a)

/-- `a` gives every confirmed junction literal the value of its junction. -/
def JRespects (a : Nat → Bool) (J : Junctions) : Prop :=
  ∀ l isAnd key, J.ok l isAnd key = true → litVal a l = lv a isAnd key

theorem lv_append (a : Nat → Bool) (isAnd : Bool) (xs ys : List Lit) :
    lv a isAnd (xs ++ ys) = (if isAnd then lv a isAnd xs && lv a isAnd ys
      else lv a isAnd xs || lv a isAnd ys) := by
  cases isAnd <;> simp [lv]

@[simp] theorem lv_single (a : Nat → Bool) (isAnd : Bool) (l : Lit) : lv a isAnd [l] = litVal a l := by
  cases isAnd <;> simp [lv]

theorem lv_mem (a : Nat → Bool) (isAnd : Bool) {l : Lit} {xs : List Lit} (h : l ∈ xs) :
    (if isAnd then lv a isAnd xs && litVal a l else lv a isAnd xs || litVal a l) = lv a isAnd xs := by
  cases isAnd
  · simp only [lv, Bool.false_eq_true, ite_false]
    cases hv : litVal a l
    · simp
    · simp only [Bool.or_true]; symm; rw [List.any_eq_true]; exact ⟨l, h, hv⟩
  · simp only [lv, ite_true]
    cases hv : litVal a l
    · simp only [Bool.and_false]; symm; rw [List.all_eq_false]; exact ⟨l, h, by simp [hv]⟩
    · simp

theorem lv_perm (a : Nat → Bool) (isAnd : Bool) {l l' : List Lit} (h : l.Perm l') :
    lv a isAnd l = lv a isAnd l' := by
  cases isAnd <;> simp [lv, h.all_eq, h.any_eq]

/-- Fold invariant of `childLits`. -/
def CInv (a : Nat → Bool) (isAnd : Bool) (P : List Lit) : Option (List Lit) → Prop
  | none => lv a isAnd P = !isAnd
  | some out => lv a isAnd out = lv a isAnd P

theorem childLits_step {a : Nat → Bool} (h1 : a 1 = true) (isAnd : Bool) (P : List Lit)
    (acc : Option (List Lit)) (l : Lit) (h : CInv a isAnd P acc) :
    CInv a isAnd (P ++ [l]) (childStep isAnd acc l) := by
  unfold childStep
  have hb1 : litVal a 1 = true := litVal_one h1
  have hb2 : litVal a (-1) = false := litVal_neg_one h1
  cases acc with
  | none => simp only [CInv] at h ⊢; rw [lv_append, h]; cases isAnd <;> simp
  | some out =>
    simp only [CInv] at h
    simp only
    by_cases hz : l = (if isAnd then -1 else 1)
    · simp only [hz, beq_self_eq_true, ite_true, CInv]; rw [lv_append]
      cases isAnd <;> simp [lv, hb1, hb2]
    · have hz' : (l == (if isAnd then -1 else 1)) = false := by simpa using hz
      simp only [hz', Bool.false_eq_true, ite_false]
      by_cases hu : (l == (if isAnd then 1 else -1) || out.contains l) = true
      · simp only [hu, ite_true, CInv]; rw [lv_append, ← h]
        simp only [Bool.or_eq_true, beq_iff_eq, List.contains_iff_mem] at hu
        rcases hu with hu | hu
        · subst hu; cases isAnd <;> simp [lv, hb1, hb2]
        · rw [lv_single]; exact (lv_mem a isAnd hu).symm
      · simp only [hu, Bool.false_eq_true, ite_false]
        by_cases hc : (l != 0 && out.contains (-l)) = true
        · simp only [hc, ite_true, CInv]; rw [lv_append, ← h, lv_single]
          simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, List.contains_iff_mem] at hc
          have hn := litVal_neg a hc.1
          have hm := lv_mem a isAnd hc.2
          cases isAnd
          · simp only [Bool.false_eq_true, ite_false] at hm ⊢
            cases hv : litVal a l <;> simp_all
          · simp only [ite_true] at hm ⊢
            cases hv : litVal a l <;> simp_all
        · simp only [hc, Bool.false_eq_true, ite_false, CInv]; rw [lv_append, lv_append, h]

theorem childLits_spec {a : Nat → Bool} (h1 : a 1 = true) (isAnd : Bool) (cs : List Lit) :
    CInv a isAnd cs (childLits isAnd cs) := by
  unfold childLits
  suffices ∀ P acc, CInv a isAnd P acc → CInv a isAnd (P ++ cs) (cs.foldl (childStep isAnd) acc) by
    have := this [] (some []) (by simp [CInv])
    rwa [List.nil_append] at this
  induction cs with
  | nil => intro P acc h; simpa using h
  | cons l rest ih =>
    intro P acc h
    simp only [List.foldl_cons]
    have := ih (P ++ [l]) _ (childLits_step h1 isAnd P acc l h)
    rwa [List.append_assoc, List.singleton_append] at this

/-- `litOf.go` answers with the value of the junction over its child literals. -/
theorem go_lv {a : Nat → Bool} (h1 : a 1 = true) {J : Junctions} (hJ : JRespects a J)
    (isAnd : Bool) (cs : List (Option Lit)) (vs : List Lit) (hvs : cs.mapM id = some vs)
    (l : Lit) (h : litOf.go J isAnd cs = some l) : litVal a l = lv a isAnd vs := by
  have hb1 : litVal a 1 = true := litVal_one h1
  have hb2 : litVal a (-1) = false := litVal_neg_one h1
  simp only [litOf.go, hvs] at h
  by_cases hz : vs.contains (if isAnd then -1 else 1) = true
  · simp only [hz, ite_true, Option.some.injEq] at h; subst h
    have hm := lv_mem a isAnd (List.contains_iff_mem.mp hz)
    cases isAnd <;> simp_all
  · simp only [hz, Bool.false_eq_true, ite_false] at h
    have hc := childLits_spec h1 isAnd vs
    split at h
    · rename_i hn; rw [hn] at hc; simp only [CInv] at hc
      simp only [Option.some.injEq] at h; subst h; rw [hc]; cases isAnd <;> simp_all
    · rename_i hn; rw [hn] at hc; simp only [CInv] at hc
      simp only [Option.some.injEq] at h; subst h; rw [← hc]; cases isAnd <;> simp_all [lv]
    · rename_i x hn; rw [hn] at hc; simp only [CInv] at hc
      simp only [Option.some.injEq] at h; subst h; rw [← hc]; cases isAnd <;> simp [lv]
    · rename_i ls _ _ hn; rw [hn] at hc; simp only [CInv] at hc
      split at h
      · rename_i k _
        split at h
        · rename_i hok
          simp only [Option.some.injEq] at h; subst h
          rw [hJ _ _ _ hok, ← hc]
          exact lv_perm a isAnd (List.mergeSort_perm ls _)
        · simp at h
      · simp at h

theorem mapM_vals {α : Type} (a : Nat → Bool) (g : α → Option Lit) (e : α → Bool) :
    ∀ (xs : List α) (vs : List Lit), (∀ x ∈ xs, ∀ m, g x = some m → litVal a m = e x) →
      (xs.map g).mapM id = some vs →
      vs.all (litVal a) = xs.all e ∧ vs.any (litVal a) = xs.any e
  | [], vs, _, h => by simp at h; subst h; simp
  | x :: xs, vs, hch, h => by
    simp only [List.map_cons, List.mapM_cons, id] at h
    cases hx : g x with
    | none => simp [hx] at h
    | some m =>
      cases hr : (xs.map g).mapM id with
      | none => simp [hx, hr] at h
      | some ws =>
        simp [hx, hr] at h; subst h
        have := mapM_vals a g e xs ws (fun y hy => hch y (List.mem_cons_of_mem _ hy)) hr
        have hm := hch x (List.mem_cons_self) m hx
        simp [hm, this.1, this.2]

/-- `litOf` names a literal with the formula's value. -/
theorem litVal_litOf {a : Nat → Bool} (h1 : a 1 = true) {J : Junctions} (hJ : JRespects a J) :
    ∀ (f : F) (l : Lit), litOf J f = some l → litVal a l = f.eval a
  | .const true, l, h => by simp [litOf] at h; subst h; simp [litVal_one h1]
  | .const false, l, h => by simp [litOf] at h; subst h; simp [litVal_neg_one h1]
  | .lit x, l, h => by simp [litOf] at h; subst h; simp
  | .and fs, l, h => by
    simp only [litOf] at h
    have hch : ∀ x ∈ fs.attach, ∀ m, litOf J x.val = some m → litVal a m = x.val.eval a :=
      fun x _ m hm =>
        have : sizeOf x.val < 1 + sizeOf fs := by
          have := List.sizeOf_lt_of_mem x.property; omega
        litVal_litOf h1 hJ x.val m hm
    cases hv : (fs.attach.map fun x => litOf J x.val).mapM id with
    | none => simp only [litOf.go, hv, reduceCtorEq] at h
    | some vs =>
      rw [go_lv h1 hJ true _ vs hv l h]
      have := mapM_vals a (fun x => litOf J x.val) (fun x => x.val.eval a) fs.attach vs hch hv
      simp only [lv, ite_true, this.1, F.eval_and]
      simp
  | .or fs, l, h => by
    simp only [litOf] at h
    have hch : ∀ x ∈ fs.attach, ∀ m, litOf J x.val = some m → litVal a m = x.val.eval a :=
      fun x _ m hm =>
        have : sizeOf x.val < 1 + sizeOf fs := by
          have := List.sizeOf_lt_of_mem x.property; omega
        litVal_litOf h1 hJ x.val m hm
    cases hv : (fs.attach.map fun x => litOf J x.val).mapM id with
    | none => simp only [litOf.go, hv, reduceCtorEq] at h
    | some vs =>
      rw [go_lv h1 hJ false _ vs hv l h]
      have := mapM_vals a (fun x => litOf J x.val) (fun x => x.val.eval a) fs.attach vs hch hv
      simp only [lv, Bool.false_eq_true, ite_false, this.2, F.eval_or]
      simp
termination_by f => sizeOf f
decreasing_by all_goals (simp_wf; omega)

end RedstoneFormal.CnfGround

namespace RedstoneFormal.CnfGround

/-! ## Clauses emitted by `require` -/

theorem clauseVal_append (a : Nat → Bool) (xs ys : List Lit) :
    clauseVal a (xs ++ ys) = (clauseVal a xs || clauseVal a ys) := by
  simp [clauseVal]

/-- A normalised clause holds whenever the clause it came from holds. -/
theorem normClause_sound {a : Nat → Bool} (h1 : a 1 = true) {ls c : List Lit}
    (hv : clauseVal a ls = true) (h : normClause ls = some c) : clauseVal a c = true := by
  unfold normClause at h
  split at h
  · simp at h
  · simp only at h
    obtain ⟨l, hl, hlv⟩ := List.any_eq_true.mp hv
    have hne : l ≠ -1 := by
      intro e; subst e; rw [litVal_neg_one h1] at hlv; simp at hlv
    have hmem : l ∈ ((ls.filter (· != -1)).mergeSort
        (fun a b => a.natAbs < b.natAbs || (a.natAbs == b.natAbs && a ≤ b))).eraseDups := by
      rw [List.mem_eraseDups, List.mem_mergeSort]
      simp [hl, hne]
    split at h
    · simp at h
    · split at h
      · rename_i he
        simp only [List.isEmpty_iff] at he
        rw [he] at hmem; simp at hmem
      · simp only [Option.some.injEq] at h; subst h
        exact List.any_eq_true.mpr ⟨l, hmem, hlv⟩

theorem normClause_toList {a : Nat → Bool} (h1 : a 1 = true) {ls : List Lit}
    (hv : clauseVal a ls = true) : ∀ c ∈ (normClause ls).toList, clauseVal a c = true := by
  intro c hc
  cases hn : normClause ls with
  | none => simp [hn] at hc
  | some c' => simp [hn] at hc; subst hc; exact normClause_sound h1 hv hn

theorem except_bind_ok {α β : Type} {m : G α} {f : α → G β} {b : β}
    (h : (m >>= f) = .ok b) : ∃ x, m = .ok x ∧ f x = .ok b := by
  cases m with
  | error e => simp [bind, Except.bind] at h
  | ok x => exact ⟨x, rfl, by simpa [bind, Except.bind] using h⟩

theorem needLit_sound {a : Nat → Bool} (h1 : a 1 = true) {J : Junctions} (hJ : JRespects a J)
    {f : F} {l : Lit} (h : needLit J f = .ok l) : litVal a l = f.eval a := by
  unfold needLit at h
  split at h
  · rename_i m hm
    split at h
    · simp [throw, throwThe, MonadExceptOf.throw] at h
    · simp [pure, Except.pure] at h; subst h; exact litVal_litOf h1 hJ f m hm
  · simp [throw, throwThe, MonadExceptOf.throw] at h

theorem appendLits_sound {a : Nat → Bool} (h1 : a 1 = true) {J : Junctions} (hJ : JRespects a J) :
    ∀ (cs : List F) (ls out : List Lit), appendLits J ls cs = .ok out →
      clauseVal a out = (clauseVal a ls || cs.any (F.eval a))
  | [], ls, out, h => by simp [appendLits, pure, Except.pure] at h; subst h; simp
  | c :: cs, ls, out, h => by
    simp only [appendLits] at h
    obtain ⟨m, hm, h⟩ := except_bind_ok h
    have := appendLits_sound h1 hJ cs _ out h
    have hm' := needLit_sound h1 hJ hm
    rw [this, clauseVal_append]
    simp [clauseVal, hm', Bool.or_assoc]

theorem flatPart_sound (a : Nat → Bool) :
    ∀ (p : F) (ls : List Lit), flatPart p = some ls → clauseVal a ls = p.eval a
  | .lit l, ls, h => by simp [flatPart] at h; subst h; simp [clauseVal]
  | .or inner, ls, h => by
    simp only [flatPart] at h
    rw [F.eval_or]
    suffices ∀ (xs : List F) (ys : List Lit),
        xs.mapM (fun q => match q with | .lit l => some l | _ => none) = some ys →
        clauseVal a ys = xs.any (F.eval a) from this inner ls h
    intro xs
    induction xs with
    | nil => intro ys h; simp at h; subst h; simp [clauseVal]
    | cons x xs ih =>
      intro ys h
      simp only [List.mapM_cons] at h
      cases x with
      | lit l =>
        cases hr : xs.mapM (fun q => match q with | .lit l => some l | _ => none) with
        | none => simp [hr] at h
        | some zs =>
          simp [hr] at h; subst h
          have := ih zs hr
          simp only [clauseVal, List.any_cons] at this ⊢; rw [this]; simp
      | const _ => simp at h
      | and _ => simp at h
      | or _ => simp at h
  | .const _, ls, h => by simp [flatPart] at h
  | .and _, ls, h => by simp [flatPart] at h

/-- Every item of a junction is a literal or a compound. -/
theorem or_witness {a : Nat → Bool} {items : List F} (hv : (F.or items).eval a = true) :
    (∃ l, F.lit l ∈ items ∧ litVal a l = true) ∨
      ∃ c ∈ items.filter (fun f => match f with | .lit _ => false | _ => true), c.eval a = true := by
  rw [F.eval_or, List.any_eq_true] at hv
  obtain ⟨x, hx, hxv⟩ := hv
  cases x with
  | lit l => exact Or.inl ⟨l, hx, by simpa using hxv⟩
  | const b => exact Or.inr ⟨_, List.mem_filter.mpr ⟨hx, rfl⟩, hxv⟩
  | and fs => exact Or.inr ⟨_, List.mem_filter.mpr ⟨hx, rfl⟩, hxv⟩
  | or fs => exact Or.inr ⟨_, List.mem_filter.mpr ⟨hx, rfl⟩, hxv⟩

theorem lits_clause {a : Nat → Bool} {items : List F} {l : Lit} (hm : F.lit l ∈ items)
    (hl : litVal a l = true) :
    clauseVal a (items.filterMap (fun f => match f with | .lit l => some l | _ => none)) = true :=
  List.any_eq_true.mpr ⟨l, List.mem_filterMap.mpr ⟨_, hm, rfl⟩, hl⟩

/-- `requireOr` emits only clauses that the disjunction implies. -/
theorem requireOr_sound {a : Nat → Bool} (h1 : a 1 = true) {J : Junctions} (hJ : JRespects a J)
    (items : List F) (hv : (F.or items).eval a = true) {cls : List (List Lit)}
    (h : requireOr J items = .ok cls) : ∀ c ∈ cls, clauseVal a c = true := by
  unfold requireOr at h
  simp only at h
  generalize hlits : items.filterMap (fun f => match f with | .lit l => some l | _ => none) = lits at h
  generalize hcomp : items.filter (fun f => match f with | .lit _ => false | _ => true) = compound at h
  have hw := or_witness hv
  rw [hcomp] at hw
  split at h
  · obtain ⟨out, hout, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    apply normClause_toList h1
    rw [appendLits_sound h1 hJ compound lits out hout]
    rcases hw with ⟨l, hm, hl⟩ | ⟨c, hc, hcv⟩
    · rw [← hlits, lits_clause hm hl]; simp
    · have : compound.any (F.eval a) = true := List.any_eq_true.mpr ⟨c, hc, hcv⟩
      rw [this]; simp
  · rename_i i hi
    obtain ⟨ls, hls, h⟩ := except_bind_ok h
    have hval := appendLits_sound h1 hJ _ lits ls hls
    -- the literal list that replaces `ls` keeps its value
    obtain ⟨ls', hls', h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    have hls'v : clauseVal a ls' = clauseVal a ls := by
      unfold shareOr at hls'
      split at hls'
      · obtain ⟨m, hm, hls'⟩ := except_bind_ok hls'
        simp only [pure, Except.pure, Except.ok.injEq] at hls'; subst hls'
        have hm' := needLit_sound h1 hJ hm
        rw [F.mkOr, F.eval_junction h1] at hm'
        simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false, hm']
        simp [F.jv, List.any_map, Function.comp_def]
      · simp only [pure, Except.pure, Except.ok.injEq] at hls'; subst hls'; rfl
    obtain ⟨hil, hdi, _⟩ := List.findIdx?_eq_some_iff_getElem.mp hi
    intro c hc
    rw [List.mem_flatMap] at hc
    obtain ⟨p, hp, hc⟩ := hc
    apply normClause_toList h1 _ c hc
    rw [clauseVal_append, hls'v, hval]
    -- either another item holds, or the distributed conjunction does
    by_cases hrest : (clauseVal a lits || (compound.eraseIdx i).any (F.eval a)) = true
    · rw [hrest]; simp
    · have hcv : compound[i].eval a = true := by
        rcases hw with ⟨l, hm, hl⟩ | ⟨x, hx, hxv⟩
        · exfalso; apply hrest; rw [← hlits, lits_clause hm hl]; simp
        · obtain ⟨j, hj, hjx⟩ := List.getElem_of_mem hx
          by_cases hji : j = i
          · subst hji; rw [hjx]; exact hxv
          · exfalso; apply hrest
            have : x ∈ compound.eraseIdx i :=
              List.mem_eraseIdx_iff_getElem.mpr ⟨j, hj, hji, hjx⟩
            rw [List.any_eq_true.mpr ⟨x, this, hxv⟩]; simp
      have hdist := hdi
      generalize hci : compound[i] = ci at hcv hdist
      cases ci with
      | and ps =>
        have hpi : compound[i]? = some (F.and ps) := by
          rw [List.getElem?_eq_getElem hil, hci]
        simp only [hpi, andParts] at hp
        simp only [distributable, Bool.and_eq_true, List.all_eq_true] at hdist
        obtain ⟨fp, hfp⟩ := Option.isSome_iff_exists.mp (hdist.2 p hp)
        rw [F.eval_and, List.all_eq_true] at hcv
        rw [hfp, Option.getD_some, flatPart_sound a p fp hfp, hcv p hp]; simp
      | const _ => simp [distributable] at hdist
      | lit _ => simp [distributable] at hdist
      | or _ => simp [distributable] at hdist

theorem requireItem_sound {a : Nat → Bool} (h1 : a 1 = true) {J : Junctions} (hJ : JRespects a J)
    (f : F) (hv : f.eval a = true) {cls : List (List Lit)}
    (h : requireItem J f = .ok cls) : ∀ c ∈ cls, clauseVal a c = true := by
  unfold requireItem at h
  split at h
  · simp [pure, Except.pure] at h; subst h; simp
  · simp at hv
  · simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    exact normClause_toList h1 (by simpa [clauseVal] using hv)
  · exact requireOr_sound h1 hJ _ hv h
  · obtain ⟨m, hm, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    apply normClause_toList h1
    simp [clauseVal, needLit_sound h1 hJ hm, hv]

theorem mapM_requireItem_sound {a : Nat → Bool} (h1 : a 1 = true) {J : Junctions}
    (hJ : JRespects a J) :
    ∀ (items : List F), items.all (F.eval a) = true → ∀ {parts : List (List (List Lit))},
      items.mapM (requireItem J) = .ok parts → ∀ c ∈ parts.flatten, clauseVal a c = true
  | [], _, parts, h => by
    simp [pure, Except.pure] at h; subst h; simp
  | x :: xs, hv, parts, h => by
    simp only [List.all_cons, Bool.and_eq_true] at hv
    simp only [List.mapM_cons] at h
    obtain ⟨p, hp, h⟩ := except_bind_ok h
    obtain ⟨ps, hps, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    intro c hc
    rw [List.flatten_cons, List.mem_append] at hc
    rcases hc with hc | hc
    · exact requireItem_sound h1 hJ x hv.1 hp c hc
    · exact mapM_requireItem_sound h1 hJ xs hv.2 hps c hc

/--
**Encoder-mirror soundness.** Under any assignment that gives `1` the value true and
every confirmed junction literal the value of its junction, every clause the Lean
mirror of rsdsl `require` emits for a true formula holds.
-/
theorem require_sound {a : Nat → Bool} (h1 : a 1 = true) {J : Junctions} (hJ : JRespects a J)
    (f : F) (hv : f.eval a = true) {cls : List (List Lit)}
    (h : require J f = .ok cls) : ∀ c ∈ cls, clauseVal a c = true := by
  unfold require at h
  split at h
  · rename_i items
    obtain ⟨parts, hp, h⟩ := except_bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
    exact mapM_requireItem_sound h1 hJ items (by simpa using hv) hp
  · exact requireItem_sound h1 hJ f hv h

end RedstoneFormal.CnfGround

namespace RedstoneFormal.CnfGround

/-! ## Cardinality clauses accepted by meaning -/

/-- How many of the first `i + 1` literals of `L` hold. -/
def prefixCount (a : Nat → Bool) (L : List Lit) (i : Nat) : Nat :=
  ((L.take (i + 1)).filter (litVal a)).length

/-- How many literals of `L` hold. -/
def count (a : Nat → Bool) (L : List Lit) : Nat := (L.filter (litVal a)).length

/-- Every counter variable of `T` means "at least `j + 1` of the first `i + 1`". -/
def CtrRespects (a : Nat → Bool) (T : Tables) : Prop :=
  ∀ v L i j, T.ctrOf v = some (L, i, j) → litVal a v = decide (prefixCount a L i ≥ j + 1)

theorem count_perm (a : Nat → Bool) {L L' : List Lit} (h : L.Perm L') : count a L = count a L' :=
  (h.filter _).length_eq

theorem count_mem_true (a : Nat → Bool) {L : List Lit} {x : Lit} (hx : x ∈ L)
    (hv : litVal a x = true) : 1 ≤ count a L := by
  unfold count
  have : x ∈ L.filter (litVal a) := List.mem_filter.mpr ⟨hx, hv⟩
  exact List.length_pos_of_mem this

theorem count_two (a : Nat → Bool) {L : List Lit} {x y : Lit} (hx : x ∈ L) (hy : y ∈ L)
    (hxy : x ≠ y) (hvx : litVal a x = true) (hvy : litVal a y = true) : 2 ≤ count a L := by
  unfold count
  have h1 : x ∈ L.filter (litVal a) := List.mem_filter.mpr ⟨hx, hvx⟩
  have h2 : y ∈ L.filter (litVal a) := List.mem_filter.mpr ⟨hy, hvy⟩
  generalize L.filter (litVal a) = M at h1 h2
  match M, h1, h2 with
  | [], h1, _ => simp at h1
  | [z], h1, h2 => simp at h1 h2; subst h1; subst h2; exact absurd rfl hxy
  | _ :: _ :: _, _, _ => simp

theorem prefixCount_mono (a : Nat → Bool) (L : List Lit) {i i' : Nat} (h : i ≤ i') :
    prefixCount a L i ≤ prefixCount a L i' := by
  unfold prefixCount
  have : List.Sublist (L.take (i + 1)) (L.take (i' + 1)) :=
    (List.take_prefix_take_left (l := L) (by omega : i + 1 ≤ i' + 1)).sublist
  exact (this.filter _).length_le

theorem prefixCount_le_count (a : Nat → Bool) (L : List Lit) (i : Nat) :
    prefixCount a L i ≤ count a L :=
  ((List.take_sublist _ _).filter _).length_le

theorem prefixCount_drop (a : Nat → Bool) (L : List Lit) (i : Nat) {x : Lit}
    (hx : x ∈ L.drop (i + 1)) (hv : litVal a x = true) : prefixCount a L i + 1 ≤ count a L := by
  unfold prefixCount count
  conv => rhs; rw [← List.take_append_drop (i + 1) L]
  rw [List.filter_append, List.length_append]
  have := count_mem_true a hx hv
  unfold count at this
  omega

theorem prefixCount_succ (a : Nat → Bool) (L : List Lit) (i : Nat) {x : Lit}
    (hx : L[i + 1]? = some x) :
    prefixCount a L (i + 1) = prefixCount a L i + (if litVal a x then 1 else 0) := by
  unfold prefixCount
  rw [List.take_add_one, hx]
  simp only [Option.toList_some, List.filter_append, List.length_append, List.filter_cons,
    List.filter_nil]
  cases litVal a x <;> simp

theorem litVal_neg' (a : Nat → Bool) {y : Int} (hy : y < 0) : litVal a y = !litVal a (-y) := by
  rw [litVal_neg a (by omega : y ≠ 0)]; simp

theorem litVal_flip (a : Nat → Bool) {y : Int} (hy : y ≠ 0) : litVal a y = !litVal a (-y) := by
  rw [litVal_neg a hy]; simp

/--
**Soundness of `cardValid`.** Under counter variables that mean what the table says,
a clause accepted for the demand "at most `k` of `lits`" holds whenever the demand does.
-/
theorem cardValid_sound {a : Nat → Bool} {T : Tables} (hC : CtrRespects a T) (lits : List Lit)
    (k : Int) (c : List Lit) (hk : (count a lits : Int) ≤ k) (h : cardValid T lits k c = true) :
    clauseVal a c = true := by
  unfold cardValid at h
  simp only at h
  by_cases hneg : k < 0
  · omega
  simp only [hneg, decide_false, if_false, Bool.false_eq_true] at h
  -- the shapes, one lemma each
  have incl : ∀ y v : Lit, (y != 0 && match T.ctrOf v with
      | some (L, i, j) => j == 0 && (L.take (i + 1)).contains (-y)
      | none => false) = true → (litVal a y || litVal a v) = true := by
    intro y v hs
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at hs
    obtain ⟨hy, hs⟩ := hs
    split at hs
    · rename_i L i j hc
      simp only [Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at hs
      obtain ⟨hj, hm⟩ := hs
      subst hj
      rw [hC v L i 0 hc, litVal_flip a hy]
      cases hv : litVal a (-y)
      · simp
      · have := count_mem_true a hm hv
        simp [prefixCount, count] at this ⊢; omega
    · simp at hs
  have mono : ∀ y v : Lit, (y < 0 && match T.ctrOf (-y), T.ctrOf v with
      | some (L, i, j), some (L', i', j') => L == L' && j == j' && i ≤ i'
      | _, _ => false) = true → (litVal a y || litVal a v) = true := by
    intro y v hs
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hs
    obtain ⟨hy, hs⟩ := hs
    split at hs
    · rename_i L i j L' i' j' hu hv
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hs
      obtain ⟨⟨hL, hj⟩, hi⟩ := hs
      subst hL; subst hj
      rw [hC v L i' j hv, litVal_neg' a hy, hC (-y) L i j hu]
      have := prefixCount_mono a L hi
      by_cases hp : prefixCount a L i ≥ j + 1 <;> simp [hp] <;> omega
    · simp at hs
  have over : ∀ y z : Lit, (y != 0 && z < 0 && match T.ctrOf (-z) with
      | some (L, i, j) => sortLits L == sortLits lits && ((j + 1 : Nat) : Int) ≥ k &&
          (L.drop (i + 1)).contains (-y)
      | none => false) = true → (litVal a y || litVal a z) = true := by
    intro y z hs
    simp only [Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne, ne_eq] at hs
    obtain ⟨⟨hy, hz⟩, hs⟩ := hs
    split at hs
    · rename_i L i j hc
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.contains_iff_mem] at hs
      obtain ⟨⟨hsame, hjk⟩, hm⟩ := hs
      rw [litVal_flip a hy, litVal_neg' a hz, hC (-z) L i j hc]
      have hperm : L.Perm lits := by
        have hp1 := List.mergeSort_perm L (fun a b => decide (a ≤ b))
        have hp2 := List.mergeSort_perm lits (fun a b => decide (a ≤ b))
        unfold sortLits at hsame; rw [hsame] at hp1; exact hp1.symm.trans hp2
      have hcnt := count_perm a hperm
      cases hv : litVal a (-y)
      · simp
      · have := prefixCount_drop a L i hm hv
        by_cases hp : prefixCount a L i ≥ j + 1
        · exfalso; omega
        · simp [hp]
    · simp at hs
  have step : ∀ y z w : Lit, (y != 0 && z < 0 && match T.ctrOf (-z), T.ctrOf w with
      | some (L, i, j), some (L', i', j') =>
          L == L' && i' == i + 1 && j' == j + 1 && L[i + 1]? == some (-y)
      | _, _ => false) = true → (litVal a y || litVal a z || litVal a w) = true := by
    intro y z w hs
    simp only [Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne, ne_eq] at hs
    obtain ⟨⟨hy, hz⟩, hs⟩ := hs
    split at hs
    · rename_i L i j L' i' j' hu hw
      simp only [Bool.and_eq_true, beq_iff_eq] at hs
      obtain ⟨⟨⟨hL, hi⟩, hj⟩, hx⟩ := hs
      subst hL; subst hi; subst hj
      rw [litVal_flip a hy, litVal_neg' a hz, hC (-z) L i j hu, hC w L (i + 1) (j + 1) hw,
        prefixCount_succ a L i hx]
      cases litVal a (-y) <;> by_cases hp : prefixCount a L i ≥ j + 1 <;> simp [hp] <;> omega
    · simp at hs
  split at h
  · -- unit
    rename_i y
    simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq, List.contains_iff_mem] at h
    obtain ⟨⟨hk0, hy⟩, hm⟩ := h
    simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false]
    rw [litVal_flip a hy]
    cases hv : litVal a (-y)
    · rfl
    · have := count_mem_true a hm hv; omega
  · rename_i y z
    simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false]
    simp only [Bool.or_eq_true] at h
    rcases h with (((((h | h) | h) | h) | h) | h) | h
    · simp only [Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne, ne_eq,
        List.contains_iff_mem] at h
      obtain ⟨⟨⟨⟨⟨hk1, hy⟩, hz⟩, hyz⟩, hmy⟩, hmz⟩ := h
      rw [litVal_flip a hy, litVal_flip a hz]
      cases hvy : litVal a (-y) <;> cases hvz : litVal a (-z) <;> simp
      have := count_two a hmy hmz (fun e => hyz (Int.neg_inj.mp e)) hvy hvz; omega
    · exact incl y z h
    · have := incl z y h; rw [Bool.or_comm]; exact this
    · exact mono y z h
    · have := mono z y h; rw [Bool.or_comm]; exact this
    · exact over y z h
    · have := over z y h; rw [Bool.or_comm]; exact this
  · rename_i y z w
    simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false]
    simp only [Bool.or_eq_true] at h
    rcases h with ((((h | h) | h) | h) | h) | h
    · simpa [Bool.or_assoc] using step y z w h
    · have := step y w z h; revert this; cases litVal a y <;> cases litVal a z <;> cases litVal a w <;> simp
    · have := step z y w h; revert this; cases litVal a y <;> cases litVal a z <;> cases litVal a w <;> simp
    · have := step z w y h; revert this; cases litVal a y <;> cases litVal a z <;> cases litVal a w <;> simp
    · have := step w y z h; revert this; cases litVal a y <;> cases litVal a z <;> cases litVal a w <;> simp
    · have := step w z y h; revert this; cases litVal a y <;> cases litVal a z <;> cases litVal a w <;> simp
  · simp at h

end RedstoneFormal.CnfGround

namespace RedstoneFormal.CnfGround

/-! ## The final CNF: trace replay -/

theorem stepOk_sound {a : Nat → Bool} {fixed : Std.HashSet Lit} {pre : Std.HashSet (List Lit)}
    {asg : Std.HashSet Lit}
    (hfix : ∀ l, fixed.contains l = true → litVal a l = true)
    (hpre : ∀ c, pre.contains c = true → clauseVal a c = true)
    (hasg : ∀ m, asg.contains m = true → litVal a m = true)
    (st : Lit × Option (List Lit)) (h : stepOk fixed pre asg st = true) : litVal a st.1 = true := by
  obtain ⟨l, oc⟩ := st
  cases oc with
  | none =>
    simp only [stepOk, Bool.and_eq_true] at h
    exact hfix l h.2
  | some c =>
    simp only [stepOk, Bool.and_eq_true, List.all_eq_true] at h
    obtain ⟨⟨⟨_, hc⟩, _⟩, hall⟩ := h
    obtain ⟨m, hm, hmv⟩ := List.any_eq_true.mp (hpre c hc)
    have := hall m hm
    simp only [Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, bne_iff_ne, ne_eq] at this
    rcases this with e | ⟨hm0, hneg⟩
    · subst e; exact hmv
    · have := hasg _ hneg
      rw [litVal_neg a hm0, hmv] at this
      simp at this

/-- Every literal a checked trace assigns holds in every model of the clauses and fixed literals. -/
theorem checkTrace_sound {a : Nat → Bool} {fixed : Std.HashSet Lit} {pre : Std.HashSet (List Lit)}
    (hfix : ∀ l, fixed.contains l = true → litVal a l = true)
    (hpre : ∀ c, pre.contains c = true → clauseVal a c = true) :
    ∀ (trace : List (Lit × Option (List Lit))) (asg out : Std.HashSet Lit),
      (∀ m, asg.contains m = true → litVal a m = true) →
      checkTrace fixed pre trace asg = some out →
      ∀ m, out.contains m = true → litVal a m = true
  | [], asg, out, hasg, h => by
    simp only [checkTrace, Option.some.injEq] at h; subst h; exact hasg
  | st :: rest, asg, out, hasg, h => by
    simp only [checkTrace] at h
    split at h
    · rename_i hok
      apply checkTrace_sound hfix hpre rest _ out _ h
      intro m hm
      rw [Std.HashSet.contains_insert] at hm
      simp only [Bool.or_eq_true, beq_iff_eq] at hm
      rcases hm with e | hm
      · subst e; exact stepOk_sound hfix hpre hasg st hok
      · exact hasg m hm
    · simp at h

/-- Every clause of `expectedFinal` holds in every model of `pre` that makes the traced literals true. -/
theorem expectedFinal_sound {a : Nat → Bool} (pre : List (List Lit)) (asg : Std.HashSet Lit)
    (numVars : Nat) (hasg : ∀ m, asg.contains m = true → litVal a m = true)
    (hpre : ∀ c ∈ pre, clauseVal a c = true) :
    ∀ c ∈ expectedFinal pre asg numVars, clauseVal a c = true := by
  intro c hc
  simp only [expectedFinal, List.mem_append, List.mem_map, List.mem_filter, List.mem_filterMap,
    List.mem_range] at hc
  rcases hc with ⟨p, ⟨hp, hnone⟩, rfl⟩ | ⟨v, ⟨w, _, rfl⟩, hv⟩
  · obtain ⟨m, hm, hmv⟩ := List.any_eq_true.mp (hpre p hp)
    have hnm : asg.contains m = false := by
      cases e : asg.contains m
      · rfl
      · exfalso; simp only [Bool.not_eq_true'] at hnone
        rw [List.any_eq_false] at hnone; exact hnone m hm e
    apply List.any_eq_true.mpr
    refine ⟨m, List.mem_filter.mpr ⟨hm, ?_⟩, hmv⟩
    simp only [Bool.and_eq_true, Bool.not_eq_true', hnm, and_true]
    cases hn : asg.contains (-m)
    · rfl
    · have := hasg _ hn
      have hm0 : m ≠ 0 := by
        intro e; subst e; simp only [Int.neg_zero] at hn; rw [hn] at hnm; simp at hnm
      rw [litVal_neg a hm0, hmv] at this; simp at this
  · split at hv
    · rename_i hc; simp only [Option.some.injEq] at hv; subst hv
      have := hasg _ hc; simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false]; exact this
    · split at hv
      · rename_i hc; simp only [Option.some.injEq] at hv; subst hv
        have := hasg _ hc; simp only [clauseVal, List.any_cons, List.any_nil, Bool.or_false]; exact this
      · simp at hv

end RedstoneFormal.CnfGround
