import RedstoneFormal.SearchQuota

/-!
# Track S2: proof trees with lemmas (shared refuted assignments) and the quota leaf

A search that meets the same partial assignment twice (or a narrower one) does not
need to refute it twice. An S2 certificate is a list of **lemmas** `(c, t)` followed
by a root tree: lemma `j` claims that no realizing layout within budget extends the
cell-mask list `c`, and its tree `t` may close a branch with `ref i` (`i < j`) when
the current assignment is cellwise inside lemma `i`'s (`subL`). Each lemma is checked
once, however often it is referenced; this is how shared subtrees are checked once
(the DAG of `s1-search-tree/1` is re-checked under every parent).

Tree nodes (`T2`):

* `leaf t` — an S1 tree (`checkL props`, so every S0/S1 leaf, `fix`, `split`);
* `quota fuel` — the quota leaf (`SearchQuota.lean`);
* `fix t`, `split p m yes no` — as in `checkL`;
* `ref i` — the current assignment lies inside lemma `i`.

**Theorem (`checkS2_sound`).** `checkS2 I b lemmas root = true → NoLayoutWithin I b`.
-/

namespace RedstoneFormal.Search.Core

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search

inductive T2 where
  | leaf (t : Tree)
  | quota (fuel : Nat)
  | fix (t : T2)
  | split (p : Pos) (m : Nat) (yes no : T2)
  | ref (i : Nat)
  deriving Repr, Inhabited

/-- `a` is cellwise inside `c` (same length, every mask a subset). -/
def subL : List Nat → List Nat → Bool
  | [], [] => true
  | x :: xs, y :: ys => (x &&& y == x) && subL xs ys
  | _, _ => false

/-- The checker for one tree, given the assignments of the lemmas proved so far. -/
def checkT (L : Array (List Nat)) (I : Instance) (b : Nat) : List Nat → T2 → Bool
  | a, .leaf t => checkL props I b a t
  | a, .quota fuel => quotaOk I b fuel (toDom I.box a)
  | a, .fix t =>
    let r := propagate I.box.sx I.box.sy I.box.sz a (fixFuel a.length)
    r.1 || checkT L I b r.2 t
  | a, .split p m yes no =>
    I.box.contains p &&
      (checkT L I b (narrow a (cellIdx I.box p) m) yes &&
        checkT L I b (narrow a (cellIdx I.box p) (allKinds ^^^ m)) no)
  | a, .ref i =>
    match L[i]? with
    | some c => subL a c
    | none => false

/-- Check the lemmas in order; each may refer to the earlier ones. -/
def runLemmas (I : Instance) (b : Nat) : Array (List Nat) → List (List Nat × T2) → Option (Array (List Nat))
  | acc, [] => some acc
  | acc, (c, t) :: rest =>
    if c.length == I.box.size && checkT acc I b c t then runLemmas I b (acc.push c) rest else none

/-- **The S2 checker**: the lemmas, then the root tree from `baseList`. -/
def checkS2 (I : Instance) (b : Nat) (lemmas : List (List Nat × T2)) (root : T2) : Bool :=
  match runLemmas I b #[] lemmas with
  | some acc => checkT acc I b (baseList I.box) root
  | none => false

/-- Number of nodes. -/
def T2.size : T2 → Nat
  | .leaf t => t.size
  | .fix t => t.size + 1
  | .split _ _ yes no => yes.size + no.size + 1
  | _ => 1

section Sound

variable {I : Instance} {b : Nat}

/-- No realizing layout within budget extends the cell list `c`. -/
def Refuted (I : Instance) (b : Nat) (c : List Nat) : Prop :=
  ∀ w, Realizes I w → blocks w I.box.cells ≤ b → ExtA I.box c w → False

theorem subL_spec : ∀ {a c : List Nat}, subL a c = true →
    a.length = c.length ∧ ∀ i < a.length, a[i]! &&& c[i]! = a[i]!
  | [], [], _ => ⟨rfl, fun i h => by simp at h⟩
  | x :: xs, y :: ys, h => by
    simp only [subL, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨hl, hi⟩ := subL_spec h.2
    refine ⟨by simp [hl], fun i hi' => ?_⟩
    cases i with
    | zero => simpa using h.1
    | succ i =>
      simp only [List.length_cons] at hi'
      simpa using hi i (by omega)
  | [], _ :: _, h => by simp [subL] at h
  | _ :: _, [], h => by simp [subL] at h

theorem ExtA.sub {w : World} {a c : List Nat} (hext : ExtA I.box a w) (h : subL a c = true) :
    ExtA I.box c w := by
  obtain ⟨hl, hi⟩ := subL_spec h
  intro i hic
  have hia : i < a.length := by omega
  have hx := hext i hia
  have := congrArg (fun x => x.testBit (kindIdx (w (posOf I.box.sy I.box.sz i)))) (hi i hia)
  simp only [Nat.testBit_and, hx, Bool.true_and] at this
  exact this

theorem checkT_sound {L : Array (List Nat)} (hL : ∀ (i : Nat) c, L[i]? = some c → Refuted I b c)
    {w : World} (hreal : Realizes I w) (hb : blocks w I.box.cells ≤ b) :
    ∀ (t : T2) (a : List Nat), checkT L I b a t = true → ExtA I.box a w →
      a.length = I.box.size → False := by
  intro t
  induction t with
  | leaf t =>
    intro a h hext hlen
    exact checkL_sound hreal hb t a h hext hlen
  | quota fuel =>
    intro a h hext hlen
    have := quota_sound hreal (ext_toDom hreal hext hlen) h
    omega
  | fix t ih =>
    intro a h hext hlen
    obtain ⟨hd, he, hl⟩ := propagate_sound hreal hext hlen (fixFuel a.length)
    simp only [checkT, hd, Bool.false_or] at h
    exact ih _ h he hl
  | split p m yes no ihy ihn =>
    intro a h hext hlen
    simp only [checkT, Bool.and_eq_true] at h
    obtain ⟨hp, hy, hn⟩ := h
    cases hm : m.testBit (kindIdx (w p)) with
    | true =>
      obtain ⟨he, hl⟩ := hext.narrow hlen hp hm
      exact ihy _ hy he hl
    | false =>
      have hm' : (allKinds ^^^ m).testBit (kindIdx (w p)) = true := by
        simp [Nat.testBit_xor, allKinds_testBit, hm]
      obtain ⟨he, hl⟩ := hext.narrow hlen hp hm'
      exact ihn _ hn he hl
  | ref i =>
    intro a h hext _
    simp only [checkT] at h
    cases hc : L[i]? with
    | none => rw [hc] at h; cases h
    | some c =>
      rw [hc] at h
      exact hL i c hc w hreal hb (hext.sub h)

theorem runLemmas_sound : ∀ (lemmas : List (List Nat × T2)) (acc out : Array (List Nat)),
    (∀ (i : Nat) c, acc[i]? = some c → Refuted I b c) → runLemmas I b acc lemmas = some out →
    ∀ (i : Nat) c, out[i]? = some c → Refuted I b c := by
  intro lemmas
  induction lemmas with
  | nil =>
    intro acc out hacc h
    simp only [runLemmas, Option.some.injEq] at h
    subst h; exact hacc
  | cons lt rest ih =>
    obtain ⟨c, t⟩ := lt
    intro acc out hacc h
    simp only [runLemmas] at h
    split at h
    · rename_i hok
      simp only [Bool.and_eq_true, beq_iff_eq] at hok
      apply ih (acc.push c) out _ h
      intro i c' hi
      rw [Array.getElem?_push] at hi
      split at hi
      · simp only [Option.some.injEq] at hi
        subst hi
        intro w hreal hb hext
        exact checkT_sound hacc hreal hb t c hok.2 hext hok.1
      · exact hacc i c' hi
    · cases h

/--
**Soundness of the S2 checker.** Accepted lemmas and root tree for instance `I` and
budget `b` show that no layout realizing `I` has at most `b` blocks.
-/
theorem checkS2_sound {lemmas : List (List Nat × T2)} {root : T2}
    (h : checkS2 I b lemmas root = true) : NoLayoutWithin I b := by
  rintro ⟨w, hreal, hb⟩
  unfold checkS2 at h
  split at h
  · rename_i out hrun
    have hout := runLemmas_sound lemmas #[] out (fun i c hi => by simp at hi) hrun
    exact checkT_sound hout hreal hb root _ h extA_base (by simp [baseList])
  · cases h

end Sound

/-! ## Examples (kernel evaluation) -/

/-- The quota leaf closes the inverter at budget 2 at the root (`blockBound` is 3). -/
theorem inverter132_quota : checkS2 inverter132 2 [] (.quota 6) = true := by decide +kernel

/-- A lemma used by reference: the one-cell box refuted once, then cited by the root. -/
theorem inverter111_lemma :
    checkS2 inverter111 5 [([allKinds], .fix (.leaf .levers))] (.ref 0) = true := by decide +kernel

end RedstoneFormal.Search.Core
