import RedstoneFormal.SearchCheckFast
import RedstoneFormal.SearchXorBound

/-!
# Anytime lower bounds: budget-free search trees (`docs/anytime_bounds.md`)

The S0–S4 proof trees (`SearchCheck*.lean`) refute one budget `b`: every leaf is closed
relative to `b`, and a search stopped early proves nothing. Here the same branching (splits
of partial kind assignments, `fix` propagation, lemma references `ref`/`mref`) carries a
**value** at every leaf:

* **refuted** leaves, value `∞` (`LB.top`): propagation dies (`dead`), too few switch cells
  (`levers`), no output cell (`noOut`), a non-monotone output without a torch cell
  (`noTorch`), an empty cell (`empty`), and the semantic leaf `sem` on a fully decided
  assignment (S3's `worldRefuted`);
* **open** leaves, a number: `bound v` claims `v ≤ lb d`, and `lb` takes `v := lb d`, where
  `lb d` (`lbA`) is the largest of the forced-cell count (S0 `budget`), the two quota
  alternatives of S2 (`quotaVal`, `quota_sound`) and the static bounds `blockBoundSupp`
  (S0 `bound`) and `xorFloor` (two-input XOR, with or without carry). A `sem` leaf whose
  undecided cells all allow air gives `max (F + 1) (lb d)` (`F` forced cells).

The checker `mn` returns `some v`, the minimum leaf value, or `none` when some split is not
in the box or some leaf claim fails. Lemmas carry a claimed value, accepted when it is at
most the value of their tree, and references return the claimed value.

**Theorems.**

* `checkMin_sound : checkMin I c = some (.val L) → ∀ w, Realizes I w → L ≤ blocks w`;
* `checkMin_top_sound : checkMin I c = some .top → ∀ w, ¬ Realizes I w`;
* `expand_mono` / `checkMin_expand`: replacing a subtree by one whose value at the same
  assignment is not smaller does not lower the root value (expansion is local). The premise
  is needed: splitting `bound 8` into two leaves whose `lb` is 7 lowers the value.
* `cap v hints t` (value `max v (val t)`, guard `capOk`: `v ≤ lb d` or the `sem` value is at
  least `v`): `expand_cap` and its instances `expand_lb_cap`, `expand_bound_cap`,
  `expand_sem_cap` make the premise of `expand_mono` hold by construction, so an emitter
  that wraps every expanded leaf in `cap` never lowers the root value.

The checker is array-based (the twins of `SearchCheckFast.lean`), with parallel lemmas and
parallel splits above depth `par`, and is proved sound directly; `mn_par` shows that `par`
does not change the value.
-/

namespace RedstoneFormal.Search.Anytime

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search RedstoneFormal.Search.Core
open RedstoneFormal.Search.Fast

/-! ## Values -/

/-- A lower-bound value: a number or `∞`. -/
inductive LB where
  | top
  | val (n : Nat)
  deriving Repr, DecidableEq, Inhabited

namespace LB

/-- The smaller value. -/
def min : LB → LB → LB
  | .top, b => b
  | .val x, .top => .val x
  | .val x, .val y => .val (Nat.min x y)

/-- `a ≤ b`, `∞` largest. -/
def leq : LB → LB → Bool
  | _, .top => true
  | .top, .val _ => false
  | .val x, .val y => decide (x ≤ y)

/-- `a` bounds the block count `c` from below. `∞` bounds no count: a world it applies to
does not exist. -/
def Below : LB → Nat → Prop
  | .top, _ => False
  | .val x, c => x ≤ c

def toString : LB → String
  | .top => "inf"
  | .val n => s!"{n}"

/-- The larger value. -/
def max : LB → LB → LB
  | .top, _ => .top
  | .val _, .top => .top
  | .val x, .val y => .val (if x ≤ y then y else x)

/-- Both bounds hold, so the larger one does. -/
theorem below_max {a b : LB} {c : Nat} (ha : a.Below c) (hb : b.Below c) : (a.max b).Below c := by
  cases a with
  | top => exact ha.elim
  | val x =>
    cases b with
    | top => exact hb.elim
    | val y => simp only [max, Below] at ha hb ⊢; split <;> omega

theorem leq_max_left (a b : LB) : a.leq (a.max b) = true := by
  cases a <;> cases b <;> simp only [max, leq, decide_eq_true_eq] <;> (try split) <;> omega

theorem max_mono_right (a : LB) {b b' : LB} (hb : b.leq b' = true) :
    (a.max b).leq (a.max b') = true := by
  cases a <;> cases b <;> cases b' <;>
    simp only [max, leq, decide_eq_true_eq, Bool.false_eq_true] at hb ⊢ <;>
    (repeat' split) <;> omega

theorem below_min_left {a : LB} (b : LB) {c : Nat} (h : a.Below c) : (a.min b).Below c := by
  cases a with
  | top => exact h.elim
  | val x =>
    cases b with
    | top => exact h
    | val y => exact Nat.le_trans (Nat.min_le_left x y) h

theorem below_min_right (a : LB) {b : LB} {c : Nat} (h : b.Below c) : (a.min b).Below c := by
  cases b with
  | top => exact h.elim
  | val y =>
    cases a with
    | top => exact h
    | val x => exact Nat.le_trans (Nat.min_le_right x y) h

theorem below_of_leq {a b : LB} {c : Nat} (hab : a.leq b = true) (h : b.Below c) : a.Below c := by
  cases b with
  | top => exact h.elim
  | val y =>
    cases a with
    | top => simp [leq] at hab
    | val x => simp only [leq, decide_eq_true_eq, Below] at hab h ⊢; omega

theorem leq_refl (a : LB) : a.leq a = true := by
  cases a <;> simp [leq]

theorem leq_trans {a b c : LB} (h1 : a.leq b = true) (h2 : b.leq c = true) : a.leq c = true := by
  cases a <;> cases b <;> cases c <;>
    simp only [leq, decide_eq_true_eq, Bool.false_eq_true] at h1 h2 ⊢ <;> omega

theorem min_mono {a a' b b' : LB} (ha : a.leq a' = true) (hb : b.leq b' = true) :
    (a.min b).leq (a'.min b') = true := by
  cases a <;> cases a' <;> cases b <;> cases b' <;>
    simp only [min, leq, decide_eq_true_eq, Bool.false_eq_true, Nat.min_def] at ha hb ⊢ <;>
    (repeat' split) <;> omega

end LB

/-- Both values present: their minimum. -/
def minO : Option LB → Option LB → Option LB
  | some a, some b => some (a.min b)
  | _, _ => none

theorem minO_some {x y : Option LB} {v : LB} (h : minO x y = some v) :
    ∃ a b, x = some a ∧ y = some b ∧ v = a.min b := by
  cases x <;> cases y <;> simp_all [minO]

/-! ## Trees -/

/-- A budget-free search tree. -/
inductive AT where
  /-- Exhaustive split of cell `p`: `yes` sees the kinds of `m`, `no` the others. Value: the minimum. -/
  | split (p : Pos) (m : Nat) (yes no : AT)
  /-- Whole-box support/attachment propagation; `∞` if it dies. -/
  | fix (t : AT)
  /-- The current assignment lies inside lemma `i`; its claimed value. -/
  | ref (i : Nat)
  /-- The box mirror of the current assignment lies inside lemma `i`; its claimed value. -/
  | mref (i : Nat)
  /-- Refuted: propagation dies. -/
  | dead
  /-- Refuted: fewer than `n` cells allow a switch. -/
  | levers
  /-- Refuted: no cell allows an output kind. -/
  | noOut
  /-- Refuted: output `k` is not monotone and no cell allows a torch. -/
  | noTorch (k x y : Nat)
  /-- Refuted: cell `p` allows nothing. -/
  | empty (p : Pos)
  /-- Semantic leaf: `∞` on a fully decided assignment, else `max (F + 1) lb`. -/
  | sem (hints : List Hint)
  /-- Open leaf with claimed value `v ≤ lb`. -/
  | bound (v : Nat)
  /-- Open leaf with value `lb`. -/
  | lb
  /-- **Cap**: the value of `t`, raised to at least `v`. Accepted when `v ≤ lb` at the current
  assignment, or when the semantic leaf with state hints `hints` accepts it with a value
  `≥ v`. Wrapping an expanded node in `cap` makes expansion monotone by construction
  (`expand_bound_cap`). -/
  | cap (v : Nat) (hints : List Hint) (t : AT)
  deriving Repr, Inhabited

/-- Number of nodes. -/
def AT.size : AT → Nat
  | .split _ _ yes no => yes.size + no.size + 1
  | .fix t => t.size + 1
  | .cap _ _ t => t.size + 1
  | _ => 1

/-- A certificate: the fuel of the bounds, the lemmas `(dom, claimed value, tree)` and the root. -/
structure Cert where
  fuel : Nat
  lemmas : Array (List Nat × LB × AT)
  root : AT
  deriving Inhabited

/-! ## The lower bound of an assignment -/

/-- Instance data computed once: quota parameters, static bound, box cells, `2 ^ n`. -/
structure Ctx where
  fuel : Nat
  pre : Nat × Nat
  sb : Nat
  cells : List Pos
  N : Nat

/-- Compute both instance-wide bounds once, independent of the tree size. -/
def staticFloor (I : Instance) (fuel : Nat) : Nat :=
  max (blockBoundSupp I.n (outMasks I) fuel) (xorFloor I)

def mkCtx (I : Instance) (fuel : Nat) : Ctx :=
  ⟨fuel, quotaPre I fuel, staticFloor I fuel, I.box.cells, 2 ^ I.n⟩

/-- The context belongs to `I`. -/
def Ctx.Ok (I : Instance) (c : Ctx) : Prop :=
  c.pre = quotaPre I c.fuel ∧ c.sb = staticFloor I c.fuel ∧
    c.cells = I.box.cells ∧ c.N = 2 ^ I.n

theorem mkCtx_ok (I : Instance) (fuel : Nat) : (mkCtx I fuel).Ok I := ⟨rfl, rfl, rfl, rfl⟩

/--
**The lower bound of an assignment.** Forced cells; with at least one input also the
smaller of the two quota alternatives (`quota_alt`) and the static bound `staticFloor`.
-/
def lbA (I : @& Instance) (c : @& Ctx) (a : @& Array Nat) : Nat :=
  if 1 ≤ I.n then
    max (forcedA a)
      (max (min (quotaValA a I.n c.pre.1 (max 1 c.pre.1) c.pre.2)
        (quotaValA a I.n (c.pre.1 + 1) (c.pre.1 + 1) 0)) c.sb)
  else forcedA a

section LbSound

variable {I : Instance} {w : World}

theorem quotaValA_eq {a : Array Nat} (h : a.size = I.box.size) (qL qT qS qW : Nat) :
    quotaValA a qL qT qS qW = quotaVal I (toDom I.box a.toList) qL qT qS qW := by
  simp only [quotaValA, quotaVal, forcedA_eq h, overlapA_eq h]

theorem allowCountA_eq {a : Array Nat} (h : a.size = I.box.size) (K : Nat) :
    a.countP (fun m => m &&& K != 0) = allowCount I (toDom I.box a.toList) K := by
  unfold allowCount
  rw [countP_eq]
  exact (count_toDom (by simpa using h) (fun m => m &&& K != 0)).symm

/-- **`lbA` is a lower bound** of every realizing world extending the assignment. -/
theorem lbA_sound {c : Ctx} (hc : c.Ok I) (hreal : Realizes I w) {a : Array Nat}
    (hext : ExtA I.box a.toList w) (hlen : a.size = I.box.size) :
    lbA I c a ≤ blocks w I.box.cells := by
  have hlen' : a.toList.length = I.box.size := by simpa using hlen
  have hd := ext_toDom hreal hext hlen'
  have hF : forcedA a ≤ blocks w I.box.cells := by
    rw [forcedA_eq hlen]; exact budget_sound hd
  unfold lbA
  split
  · rename_i hn
    obtain ⟨hpre, hsb, -, -⟩ := hc
    have hS : c.sb ≤ blocks w I.box.cells := by
      rw [hsb, staticFloor]
      exact Nat.max_le.2 ⟨bound_sound hreal hn c.fuel, xorFloor_sound hreal⟩
    have hQ : min (quotaValA a I.n c.pre.1 (max 1 c.pre.1) c.pre.2)
        (quotaValA a I.n (c.pre.1 + 1) (c.pre.1 + 1) 0) ≤ blocks w I.box.cells := by
      apply Classical.byContradiction
      intro hlt
      have hlt' := Nat.lt_of_not_le hlt
      have hm1 := Nat.min_le_left (quotaValA a I.n c.pre.1 (max 1 c.pre.1) c.pre.2)
        (quotaValA a I.n (c.pre.1 + 1) (c.pre.1 + 1) 0)
      have hm2 := Nat.min_le_right (quotaValA a I.n c.pre.1 (max 1 c.pre.1) c.pre.2)
        (quotaValA a I.n (c.pre.1 + 1) (c.pre.1 + 1) 0)
      have hok : quotaOk I (blocks w I.box.cells) c.fuel (toDom I.box a.toList) = true := by
        rw [← quotaFast_eq, ← hpre]
        simp only [quotaFast, Bool.and_eq_true, decide_eq_true_eq]
        rw [← quotaValA_eq hlen, ← quotaValA_eq hlen]
        refine ⟨⟨hn, ?_⟩, ?_⟩ <;> omega
      have := quota_sound hreal hd hok
      omega
    omega
  · exact hF

end LbSound

/-! ## Leaves -/

/-- The semantic leaf. S3's `semOk` at budget `F` (the forced cells): `∞` when every cell is
decided, else `max (F + 1) lb`. -/
def semV (I : @& Instance) (c : @& Ctx) (hints : @& List Hint) (a : @& Array Nat) : Option LB :=
  if semA I c.cells c.N (forcedA a) hints a then
    if a.all decidedF then some .top else some (.val (max (forcedA a + 1) (lbA I c a)))
  else none

theorem semV_sound {I : Instance} {c : Ctx} (hc : c.Ok I) {w : World} (hreal : Realizes I w)
    {hints : List Hint} {a : Array Nat} {v : LB} (h : semV I c hints a = some v)
    (hext : ExtA I.box a.toList w) (hlen : a.size = I.box.size) :
    v.Below (blocks w I.box.cells) := by
  have hlen' : a.toList.length = I.box.size := by simpa using hlen
  have hd := ext_toDom hreal hext hlen'
  have hcells := hc.2.2.1
  have hN := hc.2.2.2
  unfold semV at h
  split at h
  · rename_i hsem
    rw [hcells, hN] at hsem
    split at h
    · rename_i hall
      simp only [Option.some.injEq] at h
      subst h
      -- every cell decided: the world is determined at any budget
      have hsem' : semA I I.box.cells (2 ^ I.n) (blocks w I.box.cells) hints a = true := by
        simp only [semA, Bool.and_eq_true] at hsem ⊢
        refine ⟨?_, hsem.2⟩
        simp only [detOkA, Array.all_eq_true] at hall ⊢
        intro i hi
        simp [hall i hi]
      rw [semA_eq hlen] at hsem'
      exact semOk_sound hreal (Nat.le_refl _) hd hsem'
    · simp only [Option.some.injEq] at h
      subst h
      rw [semA_eq hlen] at hsem
      have h1 : forcedA a + 1 ≤ blocks w I.box.cells := by
        apply Classical.byContradiction
        intro hlt
        exact semOk_sound hreal (by omega) hd hsem
      have h2 := lbA_sound hc hreal hext hlen
      show max (forcedA a + 1) (lbA I c a) ≤ blocks w I.box.cells
      omega
  · cases h

/-- The guard of `cap v hints`: `v` is at most `lb`, or at most the semantic leaf's value. -/
def capOk (I : @& Instance) (c : @& Ctx) (v : Nat) (hints : @& List Hint) (a : @& Array Nat) : Bool :=
  decide (v ≤ lbA I c a) ||
    match semV I c hints a with
    | some .top => true
    | some (.val u) => decide (v ≤ u)
    | none => false

theorem capOk_sound {I : Instance} {c : Ctx} (hc : c.Ok I) {w : World} (hreal : Realizes I w)
    {v : Nat} {hints : List Hint} {a : Array Nat} (h : capOk I c v hints a = true)
    (hext : ExtA I.box a.toList w) (hlen : a.size = I.box.size) : v ≤ blocks w I.box.cells := by
  simp only [capOk, Bool.or_eq_true, decide_eq_true_eq] at h
  rcases h with h | h
  · exact Nat.le_trans h (lbA_sound hc hreal hext hlen)
  · split at h
    · rename_i hs
      exact (semV_sound hc hreal hs hext hlen).elim
    · rename_i u hs
      simp only [decide_eq_true_eq] at h
      exact Nat.le_trans h (semV_sound hc hreal hs hext hlen)
    · cases h

/-! ## The checker -/

/-- The two halves of a split, the second in a `Task` when `par > 0`. -/
def parPair {α : Type} (par : Nat) (f g : Unit → α) : α × α :=
  match par with
  | 0 => (f (), g ())
  | _ + 1 =>
    let t := Task.spawn g
    (f (), t.get)

theorem parPair_eq {α : Type} (par : Nat) (f g : Unit → α) : parPair par f g = (f (), g ()) := by
  cases par <;> rfl

/-- Count the cells of an array that allow a kind of `K`. -/
def allowA (a : @& Array Nat) (K : Nat) : Nat := a.countP fun m => m &&& K != 0

/--
**The checker.** The value of tree `t` at the array assignment `a`. `L` is the lemma table
(cells, claimed value); a reference `ref j`/`mref j` is accepted only for `j < lim`. Above
depth `par` a split computes its `no` side in a `Task`.
-/
def mn (c : @& Ctx) (L : @& Array (List Nat × LB)) (lim : @& Nat) (I : @& Instance) :
    Nat → Array Nat → @& AT → Option LB
  | par, a, .split p m yes no =>
    if I.box.contains p then
      let k := cellIdx I.box p
      let r := parPair par (fun _ => mn c L lim I (par - 1) (narrowA a k m) yes)
        (fun _ => mn c L lim I (par - 1) (narrowA a k (allKinds ^^^ m)) no)
      minO r.1 r.2
    else none
  | par, a, .fix t =>
    let r := propagateA I.box.sx I.box.sy I.box.sz a (fixFuel a.size)
    if r.1 then some .top else mn c L lim I par r.2 t
  | _, a, .ref i =>
    if i < lim then
      match L[i]? with
      | some (d, v) => if subL a.toList d then some v else none
      | none => none
    else none
  | _, a, .mref i =>
    if i < lim then
      match L[i]? with
      | some (d, v) => if subL (mirrorList I.box a.toList) d then some v else none
      | none => none
    else none
  | _, a, .dead =>
    if (propagateA I.box.sx I.box.sy I.box.sz a (fixFuel a.size)).1 then some .top else none
  | _, a, .levers => if allowA a switchMask < I.n then some .top else none
  | _, a, .noOut => if !I.outs.isEmpty && allowA a outMask == 0 then some .top else none
  | _, a, .noTorch k x y =>
    if notMonoAt I k x y && allowA a torchMask == 0 then some .top else none
  | _, a, .empty p => if I.box.contains p && a[cellIdx I.box p]! == 0 then some .top else none
  | _, a, .sem hints => semV I c hints a
  | _, a, .bound v => if v ≤ lbA I c a then some (.val v) else none
  | _, a, .lb => some (.val (lbA I c a))
  | par, a, .cap v hints t =>
    if capOk I c v hints a then (mn c L lim I par a t).map (LB.max (.val v)) else none

/-- A fresh copy of the context for the copy `cpI I i` of the instance (equal to it, by
`cpC_ok`). Each lemma task works on its own copies, so that threads do not contend on the
reference counts of shared objects (as `checkFast`). -/
def cpC (I : Instance) (c : Ctx) (i : Nat) : Ctx :=
  ⟨c.fuel + i - i, (c.pre.1 + i - i, c.pre.2 + i - i), c.sb + i - i, I.box.cells, 2 ^ I.n⟩

theorem cpC_ok {I : Instance} {c : Ctx} (hc : c.Ok I) (i : Nat) : (cpC (cpI I i) c i).Ok I := by
  obtain ⟨h1, h2, -, -⟩ := hc
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [cpC, cpI_eq, Nat.add_sub_cancel]
  · exact h1
  · exact h2

/-- Lemma `i` checks: its cell list has the box size and its claimed value is at most the
value of its tree (which may cite lemmas `j < i`). -/
def lemmaOkA (c : @& Ctx) (L : @& Array (List Nat × LB)) (I : @& Instance)
    (lemmas : @& Array (List Nat × LB × AT)) (i : Nat) : Bool :=
  match lemmas[i]? with
  | some (d, v, t) =>
    let I' := cpI I i
    d.length == I.box.size &&
      match mn (cpC I' c i) L i I' 0 d.toArray t with
      | some u => v.leq u
      | none => false
  | none => false

/-- The lemma table of a certificate: cells and claimed values. -/
def Cert.table (cert : Cert) : Array (List Nat × LB) := cert.lemmas.map fun e => (e.1, e.2.1)

/--
**The anytime checker** with `threads + 1` lemma tasks and `par` levels of parallel splits:
`some v` with `v` the minimum leaf value of the root, or `none`.
-/
def checkMinPar (I : Instance) (cert : Cert) (threads par : Nat) : Option LB :=
  let c := mkCtx I cert.fuel
  let L := cert.table
  if parAll threads (List.range cert.lemmas.size) (lemmaOkA c L I cert.lemmas) then
    mn c L L.size I par (baseList I.box).toArray cert.root
  else none

/-- **The anytime checker** (sequential splits). -/
def checkMin (I : Instance) (cert : Cert) : Option LB := checkMinPar I cert 0 0

/-! ## Soundness -/

/-- Every realizing world extending the cell list `d` has a block count bounded by `v`. -/
def Bounded (I : Instance) (d : List Nat) (v : LB) : Prop :=
  ∀ w, Realizes I w → ExtA I.box d w → v.Below (blocks w I.box.cells)

section Sound

variable {I : Instance}

theorem empty_toDom {a : Array Nat} {p : Pos} (hp : I.box.contains p = true) :
    toDom I.box a.toList p = a[cellIdx I.box p]! := by
  simp [toDom, hp, getElem!_def]

theorem mn_sound {c : Ctx} (hc : c.Ok I) {L : Array (List Nat × LB)} {lim : Nat}
    (hL : ∀ i < lim, ∀ d v, L[i]? = some (d, v) → Bounded I d v)
    {w : World} (hreal : Realizes I w) :
    ∀ (t : AT) (par : Nat) (a : Array Nat) (v : LB), mn c L lim I par a t = some v →
      ExtA I.box a.toList w → a.size = I.box.size → v.Below (blocks w I.box.cells) := by
  intro t
  induction t with
  | split p m yes no ihy ihn =>
    intro par a v h hext hlen
    have hlen' : a.toList.length = I.box.size := by simpa using hlen
    simp only [mn, parPair_eq] at h
    split at h
    · rename_i hp
      obtain ⟨y, n, hy, hn, rfl⟩ := minO_some h
      cases hm : m.testBit (kindIdx (w p)) with
      | true =>
        obtain ⟨he, -⟩ := hext.narrow hlen' hp hm
        exact LB.below_min_left _ (ihy _ _ _ hy (by rw [narrowA_toList]; exact he)
          (by rw [narrowA_size]; exact hlen))
      | false =>
        have hm' : (allKinds ^^^ m).testBit (kindIdx (w p)) = true := by
          simp [Nat.testBit_xor, allKinds_testBit, hm]
        obtain ⟨he, -⟩ := hext.narrow hlen' hp hm'
        exact LB.below_min_right _ (ihn _ _ _ hn (by rw [narrowA_toList]; exact he)
          (by rw [narrowA_size]; exact hlen))
    · cases h
  | fix t ih =>
    intro par a v h hext hlen
    have hlen' : a.toList.length = I.box.size := by simpa using hlen
    obtain ⟨hd, he, hl⟩ := propagate_sound hreal hext hlen' (fixFuel a.size)
    obtain ⟨e1, e2⟩ := propagateA_eq (sx := I.box.sx) (sy := I.box.sy) (sz := I.box.sz) a
      (fixFuel a.size)
    simp only [mn, e1, hd, Bool.false_eq_true, ite_false] at h
    refine ih par _ v h (by rw [e2]; exact he) ?_
    rw [← Array.length_toList, e2]; exact hl
  | ref i =>
    intro par a v h hext _
    simp only [mn] at h
    split at h
    · rename_i hi
      cases hc : L[i]? with
      | none => rw [hc] at h; cases h
      | some e =>
        obtain ⟨d, u⟩ := e
        rw [hc] at h
        simp only at h
        split at h
        · rename_i hs
          simp only [Option.some.injEq] at h
          subst h
          exact hL i hi d u hc w hreal (hext.sub hs)
        · cases h
    · cases h
  | mref i =>
    intro par a v h hext hlen
    simp only [mn] at h
    split at h
    · rename_i hi
      cases hc : L[i]? with
      | none => rw [hc] at h; cases h
      | some e =>
        obtain ⟨d, u⟩ := e
        rw [hc] at h
        simp only at h
        split at h
        · rename_i hs
          simp only [Option.some.injEq] at h
          subst h
          have := hL i hi d u hc _ (realizes_mirror hreal)
            ((hext.mirror (by simpa using hlen)).sub hs)
          rwa [blocks_mirror] at this
        · cases h
    · cases h
  | dead =>
    intro par a v h hext hlen
    have hlen' : a.toList.length = I.box.size := by simpa using hlen
    obtain ⟨hd, -, -⟩ := propagate_sound hreal hext hlen' (fixFuel a.size)
    obtain ⟨e1, -⟩ := propagateA_eq (sx := I.box.sx) (sy := I.box.sy) (sz := I.box.sz) a
      (fixFuel a.size)
    simp only [mn, e1, hd, Bool.false_eq_true, ite_false] at h
    cases h
  | levers =>
    intro par a v h hext hlen
    have hd := ext_toDom hreal hext (by simpa using hlen)
    simp only [mn] at h
    split at h
    · rename_i hlt
      have := levers_sound hreal hd
      rw [allowA, allowCountA_eq hlen] at hlt
      omega
    · cases h
  | noOut =>
    intro par a v h hext hlen
    have hd := ext_toDom hreal hext (by simpa using hlen)
    simp only [mn] at h
    split at h
    · rename_i hc0
      simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, List.isEmpty_eq_false_iff] at hc0
      rw [allowA, allowCountA_eq hlen] at hc0
      exact (noOut_sound hreal hd hc0.1 hc0.2).elim
    · cases h
  | noTorch k x y =>
    intro par a v h hext hlen
    have hd := ext_toDom hreal hext (by simpa using hlen)
    simp only [mn] at h
    split at h
    · rename_i hc0
      simp only [Bool.and_eq_true, beq_iff_eq] at hc0
      rw [allowA, allowCountA_eq hlen] at hc0
      exact (noTorch_sound hreal hd hc0.1 hc0.2).elim
    · cases h
  | empty p =>
    intro par a v h hext hlen
    have hd := ext_toDom hreal hext (by simpa using hlen)
    simp only [mn] at h
    split at h
    · rename_i hc0
      simp only [Bool.and_eq_true, beq_iff_eq] at hc0
      have := hd p
      rw [empty_toDom hc0.1, hc0.2] at this
      simp at this
    · cases h
  | sem hints =>
    intro par a v h hext hlen
    exact semV_sound hc hreal h hext hlen
  | bound u =>
    intro par a v h hext hlen
    simp only [mn] at h
    split at h
    · rename_i hu
      simp only [Option.some.injEq] at h
      subst h
      exact Nat.le_trans hu (lbA_sound hc hreal hext hlen)
    · cases h
  | lb =>
    intro par a v h hext hlen
    simp only [mn, Option.some.injEq] at h
    subst h
    exact lbA_sound hc hreal hext hlen
  | cap u hints t ih =>
    intro par a v h hext hlen
    simp only [mn] at h
    split at h
    · rename_i hok
      cases ht : mn c L lim I par a t with
      | none => rw [ht] at h; cases h
      | some x =>
        rw [ht] at h
        simp only [Option.map_some, Option.some.injEq] at h
        subst h
        exact LB.below_max (capOk_sound hc hreal hok hext hlen) (ih par a x ht hext hlen)
    · cases h

/-- Every lemma of an accepted table is bounded by its claimed value (strong induction on its
index). -/
theorem lemmas_bounded {cert : Cert}
    (h : ∀ i < cert.lemmas.size, lemmaOkA (mkCtx I cert.fuel) cert.table I cert.lemmas i = true) :
    ∀ n : Nat, ∀ i < n, ∀ d v, cert.table[i]? = some (d, v) → Bounded I d v := by
  intro n
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    intro i hi d v hd
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
    · exact ih i hi d v hd
    · rw [Cert.table, Array.getElem?_map] at hd
      cases he : cert.lemmas[i]? with
      | none => rw [he] at hd; cases hd
      | some e =>
        rw [he] at hd
        obtain ⟨d', v', t⟩ := e
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hd
        obtain ⟨rfl, rfl⟩ := hd
        have hi' : i < cert.lemmas.size := (Array.getElem?_eq_some_iff.1 he).1
        have hok := h i hi'
        unfold lemmaOkA at hok
        rw [he] at hok
        simp only [Bool.and_eq_true, beq_iff_eq] at hok
        obtain ⟨hlen, hok⟩ := hok
        have hc := cpC_ok (mkCtx_ok I cert.fuel) i
        generalize cpC (cpI I i) (mkCtx I cert.fuel) i = c at hok hc
        rw [cpI_eq] at hok
        split at hok
        · rename_i u hu
          intro w hreal hext
          exact LB.below_of_leq hok (mn_sound hc ih hreal t 0 _ u hu
            (by simpa using hext) (by simpa using hlen))
        · cases hok

/-- **Soundness of the anytime checker**, any value. -/
theorem checkMinPar_below {cert : Cert} {threads par : Nat} {v : LB}
    (h : checkMinPar I cert threads par = some v) :
    ∀ w, Realizes I w → v.Below (blocks w I.box.cells) := by
  intro w hreal
  unfold checkMinPar at h
  simp only at h
  split at h
  · rename_i hl
    have hall := parAll_sound hl
    have hlem := lemmas_bounded (I := I) (cert := cert)
      (fun i hi => hall i (List.mem_range.2 hi)) cert.table.size
    exact mn_sound (mkCtx_ok I cert.fuel) hlem hreal cert.root par _ v h
      (by simpa using extA_base) (by simp [baseList])
  · cases h

/-- **Soundness of the anytime checker** (parallel form): an accepted root value `L` is a
lower bound of every realizing layout. -/
theorem checkMinPar_sound {cert : Cert} {threads par L : Nat}
    (h : checkMinPar I cert threads par = some (.val L)) :
    ∀ w, Realizes I w → L ≤ blocks w I.box.cells :=
  checkMinPar_below h

/-- **Soundness of the anytime checker.** `checkMin I cert = some (.val L)` makes `L` a lower
bound of the block count of every layout realizing `I`. -/
theorem checkMin_sound {cert : Cert} {L : Nat} (h : checkMin I cert = some (.val L)) :
    ∀ w, Realizes I w → L ≤ blocks w I.box.cells :=
  checkMinPar_sound h

/-- **Value `∞`**: no layout realizes `I` in its box. -/
theorem checkMin_top_sound {cert : Cert} (h : checkMin I cert = some .top) :
    ∀ w, ¬ Realizes I w :=
  fun w hreal => checkMinPar_below h w hreal

theorem checkMinPar_top_sound {cert : Cert} {threads par : Nat}
    (h : checkMinPar I cert threads par = some .top) : ∀ w, ¬ Realizes I w :=
  fun w hreal => checkMinPar_below h w hreal

/-- **Link to the fixed-budget trees**: an anytime value `L` refutes every budget below `L`. -/
theorem noLayout_of_checkMin {cert : Cert} {L b : Nat} (h : checkMin I cert = some (.val L))
    (hb : b < L) : NoLayoutWithin I b :=
  fun ⟨w, hreal, hw⟩ => by have := checkMin_sound h w hreal; omega

theorem noLayout_of_checkMin_top {cert : Cert} (h : checkMin I cert = some .top) (b : Nat) :
    NoLayoutWithin I b :=
  fun ⟨w, hreal, _⟩ => checkMin_top_sound h w hreal

end Sound

/-! ## Parallelism does not change the value -/

theorem mn_par (c : Ctx) (L : Array (List Nat × LB)) (lim : Nat) (I : Instance) :
    ∀ (t : AT) (par : Nat) (a : Array Nat), mn c L lim I par a t = mn c L lim I 0 a t := by
  intro t
  induction t with
  | split p m yes no ihy ihn =>
    intro par a
    simp only [mn, parPair_eq, ihy, ihn]
  | fix t ih =>
    intro par a
    simp only [mn, ih]
  | cap v hints t ih =>
    intro par a
    simp only [mn, ih]
  | _ => intro par a; rfl

theorem checkMinPar_eq (I : Instance) (cert : Cert) (threads par : Nat) :
    checkMinPar I cert threads par = checkMinPar I cert threads 0 := by
  simp only [checkMinPar, mn_par]

/-! ## Expansion is local

A **hole** is a path of splits and `fix` nodes from the root to a subtree. `Hole.plug` puts
a subtree into it and `Hole.reach` is the assignment the subtree sees (`none` when a `fix` on
the path dies or a split is outside the box: then the subtree is never evaluated). -/

inductive Hole where
  | here
  /-- Inside the `yes` side of a split (the `no` side is `t`). -/
  | onYes (p : Pos) (m : Nat) (h : Hole) (t : AT)
  /-- Inside the `no` side of a split (the `yes` side is `t`). -/
  | onNo (p : Pos) (m : Nat) (t : AT) (h : Hole)
  | fix (h : Hole)
  /-- Below a `cap v hints`. -/
  | onCap (v : Nat) (hints : List Hint) (h : Hole)
  deriving Inhabited

def Hole.plug : Hole → AT → AT
  | .here, s => s
  | .onYes p m h t, s => .split p m (h.plug s) t
  | .onNo p m t h, s => .split p m t (h.plug s)
  | .fix h, s => .fix (h.plug s)
  | .onCap v hints h, s => .cap v hints (h.plug s)

def Hole.reach (I : Instance) : Hole → Array Nat → Option (Array Nat)
  | .here, a => some a
  | .onYes p m h _, a => if I.box.contains p then h.reach I (narrowA a (cellIdx I.box p) m) else none
  | .onNo p m _ h, a =>
    if I.box.contains p then h.reach I (narrowA a (cellIdx I.box p) (allKinds ^^^ m)) else none
  | .fix h, a =>
    let r := propagateA I.box.sx I.box.sy I.box.sz a (fixFuel a.size)
    if r.1 then none else h.reach I r.2
  | .onCap _ _ h, a => h.reach I a

/--
**Expansion is local.** If the root value of a tree is `v`, and at the assignment that reaches
the hole the new subtree `s'` is accepted with a value at least that of the old subtree `s`,
then the new tree is accepted with a root value at least `v`.
-/
theorem expand_mono (c : Ctx) (L : Array (List Nat × LB)) (lim : Nat) (I : Instance)
    {s s' : AT} :
    ∀ (C : Hole) (a : Array Nat) (v : LB), mn c L lim I 0 a (C.plug s) = some v →
      (∀ a', C.reach I a = some a' → ∀ u, mn c L lim I 0 a' s = some u →
        ∃ u', mn c L lim I 0 a' s' = some u' ∧ u.leq u' = true) →
      ∃ v', mn c L lim I 0 a (C.plug s') = some v' ∧ v.leq v' = true := by
  intro C
  induction C with
  | here =>
    intro a v h hs
    exact hs a rfl v h
  | onYes p m C t ih =>
    intro a v h hs
    simp only [Hole.plug, mn, parPair_eq] at h ⊢
    simp only [Hole.reach] at hs
    split at h
    · rename_i hp
      simp only [hp, ite_true] at hs
      obtain ⟨y, n, hy, hn, rfl⟩ := minO_some h
      obtain ⟨y', hy', hyy⟩ := ih _ y hy hs
      refine ⟨y'.min n, ?_, LB.min_mono hyy (LB.leq_refl n)⟩
      simp only [Nat.zero_sub] at hy' hn
      simp only [hp, ↓reduceIte, Nat.zero_sub, hy', hn, minO]
    · cases h
  | onNo p m t C ih =>
    intro a v h hs
    simp only [Hole.plug, mn, parPair_eq] at h ⊢
    simp only [Hole.reach] at hs
    split at h
    · rename_i hp
      simp only [hp, ite_true] at hs
      obtain ⟨y, n, hy, hn, rfl⟩ := minO_some h
      obtain ⟨n', hn', hnn⟩ := ih _ n hn hs
      refine ⟨y.min n', ?_, LB.min_mono (LB.leq_refl y) hnn⟩
      simp only [Nat.zero_sub] at hy hn'
      simp only [hp, ↓reduceIte, Nat.zero_sub, hy, hn', minO]
    · cases h
  | fix C ih =>
    intro a v h hs
    simp only [Hole.plug, mn] at h ⊢
    simp only [Hole.reach] at hs
    split at h
    · rename_i hd
      simp only [Option.some.injEq] at h
      subst h
      exact ⟨.top, by simp [hd], LB.leq_refl _⟩
    · rename_i hd
      simp only [hd, Bool.false_eq_true, ite_false] at hs ⊢
      exact ih _ v h hs
  | onCap u hints C ih =>
    intro a v h hs
    simp only [Hole.plug, mn] at h ⊢
    simp only [Hole.reach] at hs
    split at h
    · rename_i hok
      cases hx : mn c L lim I 0 a (C.plug s) with
      | none => rw [hx] at h; cases h
      | some x =>
        rw [hx] at h
        simp only [Option.map_some, Option.some.injEq] at h
        subst h
        obtain ⟨x', hx', hxx⟩ := ih a x hx hs
        refine ⟨(LB.val u).max x', ?_, LB.max_mono_right _ hxx⟩
        simp only [hok, ↓reduceIte, hx', Option.map_some]
    · cases h

/-- **Expanding an open leaf.** Replacing the leaf `bound u` (or any subtree of value `u`) by a
subtree whose value at the reached assignment is at least `u` does not lower the root value. -/
theorem expand_leaf (c : Ctx) (L : Array (List Nat × LB)) (lim : Nat) (I : Instance)
    {s s' : AT} (C : Hole) {a : Array Nat} {v : LB}
    (h : mn c L lim I 0 a (C.plug s) = some v)
    (hs : ∀ a', C.reach I a = some a' → ∀ u, mn c L lim I 0 a' s = some u →
      ∃ u', mn c L lim I 0 a' s' = some u' ∧ u.leq u' = true) :
    ∃ v', mn c L lim I 0 a (C.plug s') = some v' ∧ v.leq v' = true :=
  expand_mono c L lim I C a v h hs

/-- A `cap v hints t` whose guard holds and whose subtree is accepted has a value at least `v`. -/
theorem cap_ge (c : Ctx) (L : Array (List Nat × LB)) (lim : Nat) (I : Instance) {par : Nat}
    {a : Array Nat} {v : Nat} {hints : List Hint} {t : AT} {x : LB}
    (hok : capOk I c v hints a = true) (ht : mn c L lim I par a t = some x) :
    mn c L lim I par a (.cap v hints t) = some ((LB.val v).max x) ∧
      (LB.val v).leq ((LB.val v).max x) = true := by
  refine ⟨?_, LB.leq_max_left _ _⟩
  simp only [mn, hok, ↓reduceIte, ht, Option.map_some]

/--
**Monotone expansion by construction.** Replace the subtree `s` at hole `C` by
`cap k hints t`, where every value of `s` at the reached assignment is at most `k`, the
guard `capOk` holds there, and `t` is accepted there. Then `expand_mono`'s premise holds, so
the root value does not drop, whatever `t` is.
-/
theorem expand_cap (c : Ctx) (L : Array (List Nat × LB)) (lim : Nat) (I : Instance)
    {s t : AT} {k : Nat} {hints : List Hint} (C : Hole) {a : Array Nat} {v : LB}
    (h : mn c L lim I 0 a (C.plug s) = some v)
    (hs : ∀ a', C.reach I a = some a' →
      (∀ u, mn c L lim I 0 a' s = some u → u.leq (.val k) = true) ∧
      capOk I c k hints a' = true ∧ ∃ x, mn c L lim I 0 a' t = some x) :
    ∃ v', mn c L lim I 0 a (C.plug (.cap k hints t)) = some v' ∧ v.leq v' = true := by
  refine expand_mono c L lim I C a v h ?_
  intro a' hr u hu
  obtain ⟨hle, hok, x, hx⟩ := hs a' hr
  obtain ⟨hc, hge⟩ := cap_ge c L lim I hok hx
  exact ⟨_, hc, LB.leq_trans (hle u hu) hge⟩

/-- An open `lb` leaf expanded under `cap (lbA …)`: the guard holds by definition. -/
theorem expand_lb_cap (c : Ctx) (L : Array (List Nat × LB)) (lim : Nat) (I : Instance)
    {t : AT} (C : Hole) {a a' : Array Nat} {v : LB}
    (h : mn c L lim I 0 a (C.plug .lb) = some v) (hr : C.reach I a = some a')
    (ht : ∃ x, mn c L lim I 0 a' t = some x) :
    ∃ v', mn c L lim I 0 a (C.plug (.cap (lbA I c a') [] t)) = some v' ∧ v.leq v' = true := by
  refine expand_cap c L lim I C h ?_
  intro a'' hr'
  rw [hr] at hr'
  cases hr'
  refine ⟨?_, ?_, ht⟩
  · intro u hu
    simp only [mn, Option.some.injEq] at hu
    subst hu
    exact LB.leq_refl _
  · simp [capOk]

/-- A `bound k` leaf expanded under `cap k`: the leaf's own guard is the cap's guard. -/
theorem expand_bound_cap (c : Ctx) (L : Array (List Nat × LB)) (lim : Nat) (I : Instance)
    {t : AT} {k : Nat} (C : Hole) {a : Array Nat} {v : LB}
    (h : mn c L lim I 0 a (C.plug (.bound k)) = some v)
    (ht : ∀ a', C.reach I a = some a' → ∃ x, mn c L lim I 0 a' t = some x) :
    ∃ v', mn c L lim I 0 a (C.plug (.cap k [] t)) = some v' ∧ v.leq v' = true := by
  refine expand_mono c L lim I C a v h ?_
  intro a' hr u hu
  simp only [mn] at hu
  split at hu
  · rename_i hk
    simp only [Option.some.injEq] at hu
    subst hu
    have hok : capOk I c k [] a' = true := by simp [capOk, hk]
    obtain ⟨x, hx⟩ := ht a' hr
    obtain ⟨hc, hge⟩ := cap_ge c L lim I hok hx
    exact ⟨_, hc, hge⟩
  · cases hu

/-- A `sem hints` leaf of finite value `k` expanded under `cap k hints`. -/
theorem expand_sem_cap (c : Ctx) (L : Array (List Nat × LB)) (lim : Nat) (I : Instance)
    {t : AT} {k : Nat} {hints : List Hint} (C : Hole) {a a' : Array Nat} {v : LB}
    (h : mn c L lim I 0 a (C.plug (.sem hints)) = some v) (hr : C.reach I a = some a')
    (hk : semV I c hints a' = some (.val k))
    (ht : ∃ x, mn c L lim I 0 a' t = some x) :
    ∃ v', mn c L lim I 0 a (C.plug (.cap k hints t)) = some v' ∧ v.leq v' = true := by
  refine expand_cap c L lim I C h ?_
  intro a'' hr'
  rw [hr] at hr'
  cases hr'
  refine ⟨?_, ?_, ht⟩
  · intro u hu
    simp only [mn, hk, Option.some.injEq] at hu
    subst hu
    exact LB.leq_refl _
  · simp [capOk, hk]

/-- **Expansion at the checker level**: same fuel and lemmas, the root's subtree at hole `C`
replaced. -/
theorem checkMin_expand {I : Instance} {fuel : Nat} {lemmas : Array (List Nat × LB × AT)}
    (C : Hole) {s s' : AT} {v : LB}
    (h : checkMin I ⟨fuel, lemmas, C.plug s⟩ = some v)
    (hs : ∀ a', C.reach I (baseList I.box).toArray = some a' → ∀ u,
      mn (mkCtx I fuel) (Cert.table ⟨fuel, lemmas, s⟩) lemmas.size I 0 a' s = some u →
      ∃ u', mn (mkCtx I fuel) (Cert.table ⟨fuel, lemmas, s⟩) lemmas.size I 0 a' s' = some u' ∧
        u.leq u' = true) :
    ∃ v', checkMin I ⟨fuel, lemmas, C.plug s'⟩ = some v' ∧ v.leq v' = true := by
  unfold checkMin checkMinPar at h ⊢
  simp only [Cert.table, Array.size_map] at h hs ⊢
  split at h
  · rename_i hl
    simp only [hl, ↓reduceIte]
    exact expand_mono _ _ _ I C _ v h hs
  · cases h

end RedstoneFormal.Search.Anytime
