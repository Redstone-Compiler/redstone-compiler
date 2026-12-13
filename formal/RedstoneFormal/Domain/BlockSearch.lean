/-!
# Sets of torch functions reachable with free OR (pure combinatorics)

The search half of the block bound (`BlockBound.lean`, `docs/block_lower_bound.md`).
Nothing here mentions redstone.

A Boolean function of `n` inputs is its truth-table **mask**: bit `x` is the value
in input case `x` (input `k` is bit `k` of `x`), so masks are below
`2 ^ 2 ^ n`. A **set of functions** is again a bitset: bit `g` is set when the
mask `g` is in the set.

Starting from the empty set, a **step** adds a new function `g` that is the
complement of an OR of inputs and functions already in the set
(`stepOk`). A **wire-free step** may use at most one function of the set
(`wfStepOk`). `lvl n d` lists every set reachable in exactly `d` strict steps
and `lvlWF n d` every set reachable in `d` strict wire-free steps
(`mem_lvl_step`, `mem_lvlWF_step`). The bound reads them:

* `minGates n f` is the least `d` such that some set in `lvl n d` makes `f` an
  OR of inputs and members (`closure`);
* `wireForced n f d` says no set in `lvlWF n d` contains `f`;
* `blockBound n f = n + N + max 1 N + w`.
-/

namespace RedstoneFormal.Domain

/-! ## Masks -/

/-- Number of masks of `n`-input functions: `2 ^ 2 ^ n`. -/
def numMasks (n : Nat) : Nat := 2 ^ 2 ^ n

/-- The constant-true mask. -/
def fullMask (n : Nat) : Nat := numMasks n - 1

/-- Truth-table mask of `φ` on the cases `0 .. m-1`. -/
def toMask (φ : Nat → Bool) : Nat → Nat
  | 0 => 0
  | m + 1 => toMask φ m ||| (if φ m then 2 ^ m else 0)

/-- Mask of input `k`. -/
def inMask (n k : Nat) : Nat := toMask (fun x => x.testBit k) (2 ^ n)

/-- Masks of all inputs. -/
def inputMasks (n : Nat) : List Nat := (List.range n).map (inMask n)

/-- Members of a bitset of masks. -/
def members (n S : Nat) : List Nat := (List.range (numMasks n)).filter S.testBit

/-- `C ∪ {c ||| g | c ∈ C}`. -/
def addOr (n C g : Nat) : Nat :=
  (List.range (numMasks n)).foldl (fun acc c => if C.testBit c then acc ||| 2 ^ (c ||| g) else acc) C

/-- Every OR of a subset of `gens`, as a bitset of masks (contains `0`). -/
def cloOf (n : Nat) (gens : List Nat) : Nat := gens.foldl (addOr n) 1

/-- ORs of inputs and members of `S`. -/
def closure (n S : Nat) : Nat := cloOf n (inputMasks n ++ members n S)

/-! ## Steps and levels -/

/-- `g` is a new function, the complement of an OR of inputs and members of `S`. -/
def stepOk (n S g : Nat) : Bool :=
  g < numMasks n && !S.testBit g && (closure n S).testBit (fullMask n ^^^ g)

/-- `g` is new and the complement of an OR of inputs and at most one member. -/
def wfStepOk (n S g : Nat) : Bool :=
  g < numMasks n && !S.testBit g &&
    (0 :: members n S).any fun h => (cloOf n (inputMasks n ++ [h])).testBit (fullMask n ^^^ g)

def expand (n S : Nat) : List Nat :=
  ((List.range (numMasks n)).filter (stepOk n S)).map fun g => S ||| 2 ^ g

def expandWF (n S : Nat) : List Nat :=
  ((List.range (numMasks n)).filter (wfStepOk n S)).map fun g => S ||| 2 ^ g

/-- Cache the OR closure once per parent set instead of recomputing it for each
of the `numMasks n` candidate masks. -/
def expandCached (n S : Nat) : List Nat :=
  let C := closure n S
  ((List.range (numMasks n)).filter fun g =>
    g < numMasks n && !S.testBit g && C.testBit (fullMask n ^^^ g)).map fun g => S ||| 2 ^ g

/-- Likewise, each choice of at most one prior torch gives one reusable closure. -/
def expandWFCached (n S : Nat) : List Nat :=
  let Cs := (0 :: members n S).map fun h => cloOf n (inputMasks n ++ [h])
  ((List.range (numMasks n)).filter fun g =>
    g < numMasks n && !S.testBit g &&
      Cs.any fun C => C.testBit (fullMask n ^^^ g)).map fun g => S ||| 2 ^ g

@[csimp] theorem expand_eq_cached : expand = expandCached := rfl

@[csimp] theorem expandWF_eq_cached : expandWF = expandWFCached := by
  funext n S
  simp only [expandWF, expandWFCached, List.any_map]
  rfl

/-- Sets reachable in exactly `d` strict steps. -/
def lvl (n : Nat) : Nat → List Nat
  | 0 => [0]
  | d + 1 => ((lvl n d).flatMap (expand n)).eraseDups

/-- Sets reachable in exactly `d` strict wire-free steps. -/
def lvlWF (n : Nat) : Nat → List Nat
  | 0 => [0]
  | d + 1 => ((lvlWF n d).flatMap (expandWF n)).eraseDups

theorem mem_lvl_step {n d S g : Nat} (hS : S ∈ lvl n d) (hg : stepOk n S g = true) :
    S ||| 2 ^ g ∈ lvl n (d + 1) := by
  simp only [lvl, List.mem_eraseDups, List.mem_flatMap]
  refine ⟨S, hS, ?_⟩
  simp only [expand, List.mem_map, List.mem_filter, List.mem_range]
  refine ⟨g, ⟨?_, hg⟩, rfl⟩
  simp only [stepOk, Bool.and_eq_true, decide_eq_true_eq] at hg
  exact hg.1.1

theorem mem_lvlWF_step {n d S g : Nat} (hS : S ∈ lvlWF n d) (hg : wfStepOk n S g = true) :
    S ||| 2 ^ g ∈ lvlWF n (d + 1) := by
  simp only [lvlWF, List.mem_eraseDups, List.mem_flatMap]
  refine ⟨S, hS, ?_⟩
  simp only [expandWF, List.mem_map, List.mem_filter, List.mem_range]
  refine ⟨g, ⟨?_, hg⟩, rfl⟩
  simp only [wfStepOk, Bool.and_eq_true, decide_eq_true_eq] at hg
  exact hg.1.1

/-! ## The bound -/

/-- Some set reachable in `d` steps makes every target an OR of inputs and members. -/
def coversAt (n : Nat) (fs : List Nat) (d : Nat) : Bool :=
  (lvl n d).any fun S => fs.all fun f => (closure n S).testBit f

/-- Least `d ≤ fuel` with `coversAt`, else `fuel + 1` (still a lower bound). -/
def minGatesUpTo (n : Nat) (fs : List Nat) : Nat → Nat → Nat
  | d, 0 => if coversAt n fs d then d else d + 1
  | d, fuel + 1 => if coversAt n fs d then d else minGatesUpTo n fs (d + 1) fuel

/-- No wire-free set of `d` functions contains every target. -/
def wireForced (n : Nat) (fs : List Nat) (d : Nat) : Bool :=
  !(lvlWF n d).any fun S => fs.all fun f => S.testBit f

/-- The block bound: `n` levers, `N` torches on `max 1 N` blocks, and a wire if forced. -/
def blockBound (n : Nat) (fs : List Nat) (fuel : Nat) : Nat :=
  let N := minGatesUpTo n fs 0 fuel
  n + N + max 1 N + (if coversAt n fs N && wireForced n fs N then 1 else 0)


/-! ## Mask lemmas -/

theorem testBit_toMask (φ : Nat → Bool) (m x : Nat) :
    (toMask φ m).testBit x = (decide (x < m) && φ x) := by
  induction m with
  | zero => simp [toMask]
  | succ m ih =>
    simp only [toMask, Nat.testBit_or, ih]
    by_cases hx : x = m
    · subst hx; cases φ x <;> simp [Nat.testBit_two_pow]
    · have : (decide (x < m + 1)) = decide (x < m) := by
        by_cases h : x < m <;> simp [h] <;> omega
      rw [this]
      cases φ m <;> simp [Nat.testBit_two_pow, Ne.symm hx]

theorem toMask_lt (φ : Nat → Bool) (m : Nat) : toMask φ m < 2 ^ m := by
  induction m with
  | zero => simp [toMask]
  | succ m ih =>
    simp only [toMask]
    apply Nat.or_lt_two_pow
    · exact Nat.lt_of_lt_of_le ih (Nat.pow_le_pow_right (by decide) (Nat.le_succ m))
    · split
      · exact Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self m)
      · exact Nat.two_pow_pos _

theorem toMask_lt_numMasks (n : Nat) (φ : Nat → Bool) : toMask φ (2 ^ n) < numMasks n :=
  toMask_lt φ _

theorem toMask_congr {φ ψ : Nat → Bool} {m : Nat} (h : ∀ x, x < m → φ x = ψ x) :
    toMask φ m = toMask ψ m := by
  apply Nat.eq_of_testBit_eq
  intro x
  simp only [testBit_toMask]
  by_cases hx : x < m
  · simp [hx, h x hx]
  · simp [hx]

/-- OR of a list of masks. -/
def orOf (l : List Nat) : Nat := l.foldr (· ||| ·) 0

theorem testBit_orOf (l : List Nat) (i : Nat) : (orOf l).testBit i = l.any (·.testBit i) := by
  induction l with
  | nil => simp [orOf]
  | cons g l ih => simp [orOf, Nat.testBit_or] at ih ⊢; rw [ih]

theorem orOf_lt {l : List Nat} {k : Nat} (h : ∀ g ∈ l, g < 2 ^ k) : orOf l < 2 ^ k := by
  induction l with
  | nil => exact Nat.two_pow_pos k
  | cons g l ih =>
    exact Nat.or_lt_two_pow (h g (List.mem_cons_self ..)) (ih fun g' hg => h g' (List.mem_cons_of_mem _ hg))

theorem orOf_append (l l' : List Nat) : orOf (l ++ l') = orOf l ||| orOf l' := by
  apply Nat.eq_of_testBit_eq; intro i
  simp [testBit_orOf, Nat.testBit_or, List.any_append]

theorem toMask_or (φ ψ : Nat → Bool) (m : Nat) :
    toMask (fun x => φ x || ψ x) m = toMask φ m ||| toMask ψ m := by
  apply Nat.eq_of_testBit_eq; intro i
  simp only [testBit_toMask, Nat.testBit_or]
  cases decide (i < m) <;> simp

theorem toMask_not (φ : Nat → Bool) (n : Nat) :
    toMask (fun x => !φ x) (2 ^ n) = fullMask n ^^^ toMask φ (2 ^ n) := by
  apply Nat.eq_of_testBit_eq; intro i
  simp only [testBit_toMask, Nat.testBit_xor, fullMask, numMasks, Nat.testBit_two_pow_sub_one]
  cases decide (i < 2 ^ n) <;> cases φ i <;> rfl

theorem toMask_false (m : Nat) : toMask (fun _ => false) m = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simp [toMask, ih]

/-- The mask of a disjunction over a list is the OR of the masks of the selected members. -/
theorem toMask_any {α : Type} (l : List α) (c : α → Bool) (φ : α → Nat → Bool) (m : Nat) :
    toMask (fun x => l.any fun a => c a && φ a x) m = orOf ((l.filter c).map fun a => toMask (φ a) m) := by
  induction l with
  | nil => simp [toMask_false, orOf]
  | cons a l ih =>
    simp only [List.any_cons]
    rw [toMask_or (fun x => c a && φ a x), ih, List.filter_cons]
    cases hc : c a
    · simp [toMask_false]
    · simp [orOf]

theorem fullMask_xor_xor {n c : Nat} (hc : c < numMasks n) : fullMask n ^^^ (fullMask n ^^^ c) = c := by
  rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]

theorem fullMask_xor_lt {n c : Nat} (hc : c < numMasks n) : fullMask n ^^^ c < numMasks n := by
  apply Nat.xor_lt_two_pow _ hc
  simp only [fullMask, numMasks]
  have := Nat.two_pow_pos (2 ^ n)
  omega

/-! ## Closures contain every OR of generators -/

theorem testBit_or_two_pow (S k i : Nat) : (S ||| 2 ^ k).testBit i = (S.testBit i || decide (k = i)) := by
  simp [Nat.testBit_or, Nat.testBit_two_pow]

theorem addOr_fold_mono (C g : Nat) (l : List Nat) (acc i : Nat) (h : acc.testBit i = true) :
    (l.foldl (fun acc c => if C.testBit c then acc ||| 2 ^ (c ||| g) else acc) acc).testBit i = true := by
  induction l generalizing acc with
  | nil => exact h
  | cons c l ih =>
    simp only [List.foldl_cons]
    apply ih
    split
    · simp [testBit_or_two_pow, h]
    · exact h

theorem addOr_fold_new (C g : Nat) (l : List Nat) (acc c : Nat) (hc : c ∈ l) (hC : C.testBit c = true) :
    (l.foldl (fun acc c => if C.testBit c then acc ||| 2 ^ (c ||| g) else acc) acc).testBit (c ||| g) = true := by
  induction l generalizing acc with
  | nil => simp at hc
  | cons d l ih =>
    simp only [List.foldl_cons]
    rcases List.mem_cons.1 hc with rfl | hc'
    · apply addOr_fold_mono
      simp [hC, testBit_or_two_pow]
    · exact ih _ hc'

theorem addOr_mono {n C g i : Nat} (h : C.testBit i = true) : (addOr n C g).testBit i = true :=
  addOr_fold_mono C g _ C i h

theorem addOr_new {n C g c : Nat} (hc : c < numMasks n) (hC : C.testBit c = true) :
    (addOr n C g).testBit (c ||| g) = true :=
  addOr_fold_new C g _ C c (List.mem_range.2 hc) hC

/-- Folding `addOr` from a set containing `v` reaches `v ||| OR (filter)`. -/
theorem cloFrom_filter (n : Nat) (p : Nat → Bool) (gens : List Nat) (hg : ∀ g ∈ gens, g < numMasks n)
    (C v : Nat) (hv : v < numMasks n) (hC : C.testBit v = true) :
    (gens.foldl (addOr n) C).testBit (v ||| orOf (gens.filter p)) = true := by
  induction gens generalizing C v with
  | nil => simpa [orOf] using hC
  | cons g gs ih =>
    simp only [List.foldl_cons, List.filter_cons]
    have hgs : ∀ g ∈ gs, g < numMasks n := fun g hm => hg g (List.mem_cons_of_mem _ hm)
    have hg0 : g < numMasks n := hg g (List.mem_cons_self ..)
    cases hp : p g
    · simp only [Bool.false_eq_true, ite_false]
      exact ih hgs _ v hv (addOr_mono hC)
    · simp only [ite_true, orOf, List.foldr_cons]
      rw [← Nat.or_assoc]
      exact ih hgs _ (v ||| g) (Nat.or_lt_two_pow hv hg0) (addOr_new hv hC)

theorem numMasks_pos (n : Nat) : 0 < numMasks n := Nat.two_pow_pos _

/-- Every OR of masks drawn from the generators is in their closure. -/
theorem cloOf_orOf {n : Nat} {gens sel : List Nat} (hg : ∀ g ∈ gens, g < numMasks n)
    (hs : ∀ g ∈ sel, g ∈ gens) : (cloOf n gens).testBit (orOf sel) = true := by
  have heq : orOf sel = 0 ||| orOf (gens.filter fun g => decide (g ∈ sel)) := by
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.zero_or, testBit_orOf]
    apply Bool.eq_iff_iff.2
    simp only [List.any_eq_true, List.mem_filter, decide_eq_true_eq]
    constructor
    · rintro ⟨g, hgs, hb⟩; exact ⟨g, ⟨hs g hgs, hgs⟩, hb⟩
    · rintro ⟨g, ⟨-, hgs⟩, hb⟩; exact ⟨g, hgs, hb⟩
  rw [heq]
  exact cloFrom_filter n _ gens hg 1 0 (numMasks_pos n) (by decide)

/-! ## Gate lists, read in order, reach the levels -/

section Build

variable {α : Type}

/-- Induction from the right end of a list. -/
theorem snoc_induction {P : List α → Prop} (h0 : P []) (h1 : ∀ l t, P l → P (l ++ [t])) :
    ∀ l, P l := by
  suffices h : ∀ r : List α, P r.reverse by
    intro l; simpa using h l.reverse
  intro r
  induction r with
  | nil => exact h0
  | cons t r ih => simpa using h1 _ t ih

/--
`l` read in order with masks `m`: each element is the complement of an OR of
input masks and masks of earlier elements; with `wf`, of at most one earlier element.
-/
def BuildL (n : Nat) (m : α → Nat) (wf : Bool) (l : List α) : Prop :=
  ∀ pre t post, l = pre ++ t :: post → ∃ selIn selG : List Nat,
    (∀ g ∈ selIn, g ∈ inputMasks n) ∧ (∀ g ∈ selG, g ∈ pre.map m) ∧
    (wf = true → selG.length ≤ 1) ∧ m t = fullMask n ^^^ (orOf selIn ||| orOf selG)

/-- The set of masks of `l`. -/
def setOfL (m : α → Nat) (l : List α) : Nat := l.foldl (fun S t => S ||| 2 ^ m t) 0

/-- Number of distinct masks of `l` (first occurrences). -/
def dcnt (m : α → Nat) (l : List α) : Nat :=
  (l.foldl (fun (Sd : Nat × Nat) t => if Sd.1.testBit (m t) then Sd else (Sd.1 ||| 2 ^ m t, Sd.2 + 1))
    (0, 0)).2

theorem scan_fst (m : α → Nat) (l : List α) :
    (l.foldl (fun (Sd : Nat × Nat) t => if Sd.1.testBit (m t) then Sd else (Sd.1 ||| 2 ^ m t, Sd.2 + 1))
      (0, 0)).1 = setOfL m l := by
  suffices h : ∀ (S d : Nat), (l.foldl (fun (Sd : Nat × Nat) t =>
      if Sd.1.testBit (m t) then Sd else (Sd.1 ||| 2 ^ m t, Sd.2 + 1)) (S, d)).1 =
      l.foldl (fun S t => S ||| 2 ^ m t) S from h 0 0
  induction l with
  | nil => intro S d; rfl
  | cons t l ih =>
    intro S d
    simp only [List.foldl_cons]
    split
    · next hb =>
      rw [ih]
      congr 1
      apply Nat.eq_of_testBit_eq; intro i
      simp only [testBit_or_two_pow]
      by_cases hi : m t = i
      · subst hi; simp [hb]
      · simp [hi]
    · exact ih _ _

theorem setOfL_snoc (m : α → Nat) (l : List α) (t : α) :
    setOfL m (l ++ [t]) = setOfL m l ||| 2 ^ m t := by
  simp [setOfL, List.foldl_append]

theorem dcnt_snoc (m : α → Nat) (l : List α) (t : α) :
    dcnt m (l ++ [t]) = if (setOfL m l).testBit (m t) then dcnt m l else dcnt m l + 1 := by
  simp only [dcnt, List.foldl_append, List.foldl_cons, List.foldl_nil]
  rw [scan_fst]
  split <;> rfl

theorem testBit_setOfL (m : α → Nat) (l : List α) (g : Nat) :
    (setOfL m l).testBit g = l.any fun t => decide (m t = g) := by
  induction l using snoc_induction with
  | h0 => simp [setOfL]
  | h1 l t ih =>
    rw [setOfL_snoc, testBit_or_two_pow, ih, List.any_append]
    simp

theorem setOfL_or_self {S k : Nat} (h : S.testBit k = true) : S ||| 2 ^ k = S := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [testBit_or_two_pow]
  by_cases hi : k = i
  · subst hi; simp [h]
  · simp [hi]

theorem buildL_prefix {n : Nat} {m : α → Nat} {wf : Bool} {l : List α} {t : α}
    (h : BuildL n m wf (l ++ [t])) : BuildL n m wf l := by
  intro pre u post he
  exact h pre u (post ++ [t]) (by rw [he]; simp)

theorem members_of_setOfL {n : Nat} {m : α → Nat} {l : List α} (hm : ∀ t ∈ l, m t < numMasks n)
    {g : Nat} (hg : g ∈ l.map m) : g ∈ members n (setOfL m l) := by
  obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hg
  simp only [members, List.mem_filter, List.mem_range]
  refine ⟨hm t ht, ?_⟩
  rw [testBit_setOfL]
  exact List.any_eq_true.2 ⟨t, ht, by simp⟩

theorem inputMasks_lt (n : Nat) : ∀ g ∈ inputMasks n, g < numMasks n := by
  intro g hg
  obtain ⟨k, -, rfl⟩ := List.mem_map.1 hg
  exact toMask_lt_numMasks n _

theorem members_lt (n S : Nat) : ∀ g ∈ members n S, g < numMasks n := by
  intro g hg
  exact List.mem_range.1 (List.mem_filter.1 hg).1

/-- A gate list reaches `lvl` at its number of distinct masks. -/
theorem buildL_lvl {n : Nat} {m : α → Nat} {wf : Bool} (l : List α) (hb : BuildL n m wf l)
    (hm : ∀ t ∈ l, m t < numMasks n) : setOfL m l ∈ lvl n (dcnt m l) := by
  induction l using snoc_induction with
  | h0 => simp [setOfL, dcnt, lvl]
  | h1 l t ih =>
    have hm' : ∀ u ∈ l, m u < numMasks n := fun u hu => hm u (by simp [hu])
    have hS := ih (buildL_prefix hb) hm'
    rw [setOfL_snoc, dcnt_snoc]
    split
    · next hbit => rw [setOfL_or_self hbit]; exact hS
    · next hbit =>
      apply mem_lvl_step hS
      obtain ⟨selIn, selG, hIn, hG, -, heq⟩ := hb l t [] rfl
      have htm := hm t (by simp)
      simp only [stepOk, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true']
      refine ⟨⟨htm, by simpa using hbit⟩, ?_⟩
      have hlt : orOf selIn ||| orOf selG < numMasks n := by
        apply Nat.or_lt_two_pow
        · exact orOf_lt fun g hg => inputMasks_lt n g (hIn g hg)
        · exact orOf_lt fun g hg => by
            obtain ⟨u, hu, rfl⟩ := List.mem_map.1 (hG g hg)
            exact hm' u hu
      rw [heq, fullMask_xor_xor hlt, ← orOf_append]
      apply cloOf_orOf
      · intro g hg
        rcases List.mem_append.1 hg with hg | hg
        · exact inputMasks_lt n g hg
        · exact members_lt n _ g hg
      · intro g hg
        rcases List.mem_append.1 hg with hg | hg
        · exact List.mem_append_left _ (hIn g hg)
        · exact List.mem_append_right _ (members_of_setOfL hm' (hG g hg))

/-- A wire-free gate list reaches `lvlWF` at its number of distinct masks. -/
theorem buildL_lvlWF {n : Nat} {m : α → Nat} (l : List α) (hb : BuildL n m true l)
    (hm : ∀ t ∈ l, m t < numMasks n) : setOfL m l ∈ lvlWF n (dcnt m l) := by
  induction l using snoc_induction with
  | h0 => simp [setOfL, dcnt, lvlWF]
  | h1 l t ih =>
    have hm' : ∀ u ∈ l, m u < numMasks n := fun u hu => hm u (by simp [hu])
    have hS := ih (buildL_prefix hb) hm'
    rw [setOfL_snoc, dcnt_snoc]
    split
    · next hbit => rw [setOfL_or_self hbit]; exact hS
    · next hbit =>
      apply mem_lvlWF_step hS
      obtain ⟨selIn, selG, hIn, hG, hlen, heq⟩ := hb l t [] rfl
      have htm := hm t (by simp)
      have hlt : orOf selIn ||| orOf selG < numMasks n := by
        apply Nat.or_lt_two_pow
        · exact orOf_lt fun g hg => inputMasks_lt n g (hIn g hg)
        · exact orOf_lt fun g hg => by
            obtain ⟨u, hu, rfl⟩ := List.mem_map.1 (hG g hg)
            exact hm' u hu
      simp only [wfStepOk, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true']
      refine ⟨⟨htm, by simpa using hbit⟩, ?_⟩
      rw [heq, fullMask_xor_xor hlt, List.any_eq_true]
      have hl1 := hlen rfl
      match selG, hG, hl1 with
      | [], _, _ =>
        refine ⟨0, List.mem_cons_self .., ?_⟩
        simp only [orOf, List.foldr_nil, Nat.or_zero]
        apply cloOf_orOf
        · intro g hg
          rcases List.mem_append.1 hg with hg | hg
          · exact inputMasks_lt n g hg
          · simp at hg; subst hg; exact numMasks_pos n
        · intro g hg; exact List.mem_append_left _ (hIn g hg)
      | [h], hG, _ =>
        refine ⟨h, List.mem_cons_of_mem _ (members_of_setOfL hm' (hG h (List.mem_singleton_self _))), ?_⟩
        rw [show orOf selIn ||| orOf [h] = orOf (selIn ++ [h]) from (orOf_append _ _).symm]
        apply cloOf_orOf
        · intro g hg
          rcases List.mem_append.1 hg with hg | hg
          · exact inputMasks_lt n g hg
          · simp at hg; subst hg
            exact members_lt n _ g (members_of_setOfL hm' (hG g (List.mem_singleton_self _)))
        · intro g hg
          rcases List.mem_append.1 hg with hg | hg
          · exact List.mem_append_left _ (hIn g hg)
          · exact List.mem_append_right _ hg
      | _ :: _ :: _, _, h2 => simp at h2

/-- First occurrences: a sublist with pairwise distinct masks, one per distinct mask. -/
theorem reps_exist (m : α → Nat) (l : List α) :
    ∃ reps : List α, reps.Sublist l ∧ (reps.map m).Nodup ∧ reps.length = dcnt m l ∧
      ∀ r ∈ reps, (setOfL m l).testBit (m r) = true := by
  induction l using snoc_induction with
  | h0 => exact ⟨[], List.Sublist.slnil, List.nodup_nil, rfl, by simp⟩
  | h1 l t ih =>
    obtain ⟨reps, hsub, hnd, hlen, hin⟩ := ih
    rw [dcnt_snoc]
    split
    · next hbit =>
      refine ⟨reps, hsub.trans (List.sublist_append_left _ _), hnd, hlen, fun r hr => ?_⟩
      rw [setOfL_snoc, testBit_or_two_pow, hin r hr, Bool.true_or]
    · next hbit =>
      refine ⟨reps ++ [t], List.Sublist.append hsub (List.Sublist.refl _), ?_, by simp [hlen], ?_⟩
      · rw [List.map_append, List.nodup_append]
        refine ⟨hnd, by simp, ?_⟩
        intro a ha b hb heq
        simp at hb; subst hb
        obtain ⟨r, hr, rfl⟩ := List.mem_map.1 ha
        exact hbit (heq ▸ hin r hr)
      · intro r hr
        rw [setOfL_snoc, testBit_or_two_pow]
        rcases List.mem_append.1 hr with hr | hr
        · rw [hin r hr, Bool.true_or]
        · simp at hr; subst hr; simp

end Build

/-! ## From a gate trace to the bound -/

theorem minGatesUpTo_le (n : Nat) (fs : List Nat) :
    ∀ fuel d0 d, d0 ≤ d → coversAt n fs d = true → minGatesUpTo n fs d0 fuel ≤ d := by
  intro fuel
  induction fuel with
  | zero =>
    intro d0 d hle hc
    simp only [minGatesUpTo]
    split
    · exact hle
    · next h =>
      have : d0 ≠ d := fun e => h (e ▸ hc)
      omega
  | succ fuel ih =>
    intro d0 d hle hc
    simp only [minGatesUpTo]
    split
    · exact hle
    · next h =>
      have : d0 ≠ d := fun e => h (e ▸ hc)
      exact ih (d0 + 1) d (by omega) hc

/--
**Bound from a trace.** If `d` distinct torch functions cover every target, the
layout has at least `d` torches, `max 1 d` blocks for them and the levers, and
either a wire or a wire-free set of `d` functions containing every target, then
`blockBound` is at most its block count.
-/
theorem bound_of_trace {n : Nat} {fs : List Nat} (fuel : Nat) {d k sol wire : Nat}
    (hcov : coversAt n fs d = true) (hk : d ≤ k) (hsol : max 1 d ≤ sol)
    (hw : wire = 0 → (lvlWF n d).any (fun S => fs.all fun f => S.testBit f) = true) :
    blockBound n fs fuel ≤ n + k + sol + wire := by
  have hN := minGatesUpTo_le n fs fuel 0 d (Nat.zero_le _) hcov
  simp only [blockBound]
  generalize minGatesUpTo n fs 0 fuel = N at hN ⊢
  by_cases hwz : wire = 0
  · have hany := hw hwz
    by_cases hNd : N = d
    · subst hNd
      have : wireForced n fs N = false := by simp [wireForced, hany]
      simp only [this, Bool.and_false, Bool.false_eq_true, ite_false]
      omega
    · split <;> omega
  · split <;> omega

/-! ## Values (kernel evaluation) -/

/-- Masks of the two-input functions (input `a` = bit 0, `b` = bit 1 of the case). -/
def mA : Nat := 0b1010
def mB : Nat := 0b1100

example : inputMasks 2 = [mA, mB] := by decide
example : blockBound 1 [0b01] 4 = 3 := by decide +kernel      -- NOT
example : blockBound 2 [0b0001] 4 = 4 := by decide +kernel    -- NOR
example : blockBound 2 [0b1110] 4 = 4 := by decide +kernel    -- OR
example : blockBound 2 [0b1000] 4 = 9 := by decide +kernel    -- AND
example : blockBound 2 [0b0111] 4 = 7 := by decide +kernel    -- NAND
example : blockBound 2 [0b0110] 4 = 9 := by decide +kernel    -- XOR
example : blockBound 2 [0b1001] 5 = 11 := by decide +kernel   -- XNOR
example : blockBound 2 [0b0110, 0b1000] 5 = 11 := by decide +kernel  -- half adder (sum, carry)

/-- Every function of one and two inputs; `block_bound.rs` asserts the same table. -/
theorem blockBound_table1 : (List.range 4).map (fun f => blockBound 1 [f] 6) = [3, 3, 3, 3] := by
  decide +kernel

theorem blockBound_table2 : (List.range 16).map (fun f => blockBound 2 [f] 6) =
    [4, 4, 6, 4, 6, 4, 9, 7, 9, 11, 4, 5, 4, 5, 4, 4] := by
  decide +kernel

end RedstoneFormal.Domain
