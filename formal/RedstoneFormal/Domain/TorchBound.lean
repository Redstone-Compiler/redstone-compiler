import RedstoneFormal.Domain.Monotone
import RedstoneFormal.StateCut

/-!
# Domain theory: a Markov-type lower bound on the number of torches

Layer (B) of `docs/formal_layers_plan.md`, stated on the physical semantics S0
only (no Φ, no encoding, no rank/stage variables of the solver). The full
account, with assumptions, counterexamples and the Rust comparison, is
`docs/torch_lower_bound.md`.

**Decreases.** Along a chain of lever inputs `x₀ ≤ x₁ ≤ … ≤ xₘ` (each step only
turns levers on), a *drop* is a step where some observed output goes from 1 to 0
(`dropAt`, `drops`). For one output this is Markov's decrease count; for several
outputs a step counts once if *any* output drops (Markov's multi-output
definition).

**Theorem (`drops_lt_pow`).** Let `w` be a finite world, `ts` a list containing
every torch of `w` (and only torches), and suppose the torches are *ordered*
(`TorchOrdered`): with every torch cut open as in `StateCut.lean`, the target of
the `r`-th torch depends only on the stored values of the torches before it. If
`w` implements `f` in the `ImplementsAll` sense (a settled state exists and every
settled state shows `f`) with monotone observations, then every ascending chain
has fewer than `2 ^ ts.length` drops. Equivalently, `d` drops force at least
`⌈log₂(d+1)⌉ = log₂ d + 1` torches (`torches_ge_log2`).

`TorchOrdered` follows from `Staged` (the combinational hypothesis of the G1
proofs) when the torches are listed by stage (`torchOrdered_of_staged`), and a
stage-sorted list of all torches always exists (`torch_lower_bound_staged`).

**Proof idea.** Fix the torch values `σ` (the cut). Every other rule is monotone
(`Monotone.lean`), so the cut world has a least cut-settled state, reached by
Kleene iteration (`plfp`), monotone in the input. Reading the torch values of the
chosen settled states as a binary number `code` with the first torch as the
most significant bit:
* `TorchOrdered` makes `code` non-increasing along the chain (`torch_descends`):
  the first torch whose value changes can only go 1 → 0, because its input is a
  monotone function of the input and of the torches before it;
* with equal torch values the output cannot drop (`settled_le_of_same_torches`):
  the least cut-settled state is then itself settled and lies below the later
  state.
So every drop strictly decreases a number below `2 ^ k`.

**Assumptions** are those of `Monotone.lean` (component set S0, monotone
observation, `ImplementsAll`, finite world) plus `TorchOrdered`. Without an
ordering hypothesis the argument breaks at `torch_descends` (a cross-coupled
torch pair satisfies neither order); whether the bound itself survives for cyclic
torch networks under `ImplementsAll` is left open.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

/-! ## Chains and drops -/

section Drops

variable {X O : Type}

/-- `R` holds between neighbours of the list. -/
def Ascending (R : X → X → Prop) : List X → Prop
  | x :: y :: rest => R x y ∧ Ascending R (y :: rest)
  | _ => True

instance Ascending.decidable (R : X → X → Prop) [DecidableRel R] :
    DecidablePred (Ascending R)
  | [] => isTrue trivial
  | [_] => isTrue trivial
  | x :: y :: rest =>
    have := Ascending.decidable R (y :: rest)
    if h : R x y then
      if h' : Ascending R (y :: rest) then isTrue ⟨h, h'⟩ else isFalse fun k => h' k.2
    else isFalse fun k => h k.1

/-- Some output in `os` goes from 1 at `x` to 0 at `y`. -/
def dropAt (os : List O) (f : X → O → Bool) (x y : X) : Bool :=
  os.any fun o => f x o && !f y o

/-- Number of drops along a chain. -/
def drops (os : List O) (f : X → O → Bool) : List X → Nat
  | x :: y :: rest => (if dropAt os f x y then 1 else 0) + drops os f (y :: rest)
  | _ => 0

/-- A potential that never rises along `R` and falls at every drop bounds the drops. -/
theorem drops_le_potential {os : List O} {f : X → O → Bool} {R : X → X → Prop} (c : X → Nat)
    (hle : ∀ x y, R x y → c y ≤ c x)
    (hlt : ∀ x y, R x y → dropAt os f x y = true → c y < c x) :
    ∀ x rest, Ascending R (x :: rest) → drops os f (x :: rest) ≤ c x
  | x, [], _ => by simp [drops]
  | x, y :: rest, ⟨hxy, hrest⟩ => by
    have ih := drops_le_potential c hle hlt y rest hrest
    simp only [drops]
    split
    · next hd => have := hlt x y hxy hd; omega
    · have := hle x y hxy; omega

theorem dropAt_true {os : List O} {f : X → O → Bool} {x y : X} (h : dropAt os f x y = true) :
    ∃ o ∈ os, f x o = true ∧ f y o = false := by
  simp only [dropAt, List.any_eq_true, Bool.and_eq_true, Bool.not_eq_true'] at h
  exact h

end Drops

/-! ## Binary code of the torch values -/

section Code

/-- The torch values as a binary number, the first torch the most significant bit. -/
def code (σ : Pos → Bool) : List Pos → Nat
  | [] => 0
  | t :: ts => (if σ t then 2 ^ ts.length else 0) + code σ ts

theorem code_lt (σ : Pos → Bool) : ∀ ts : List Pos, code σ ts < 2 ^ ts.length
  | [] => by simp [code]
  | t :: ts => by
    have := code_lt σ ts
    simp only [code, List.length_cons, Nat.pow_succ]
    split <;> omega

/--
If the first torch that differs can only go from lit to unlit, the code does not
rise, and it falls when some torch differs.
-/
theorem code_anti {σ σ' : Pos → Bool} : ∀ ts : List Pos,
    (∀ pre t post, ts = pre ++ t :: post → (∀ h ∈ pre, σ h = σ' h) →
      σ t = false → σ' t = false) →
    code σ' ts ≤ code σ ts ∧ ((∃ h ∈ ts, σ h ≠ σ' h) → code σ' ts < code σ ts)
  | [], _ => ⟨Nat.le_refl _, fun ⟨_, h, _⟩ => by simp at h⟩
  | t :: rest, H => by
    have H0 := H [] t rest rfl (fun _ h => by simp at h)
    by_cases heq : σ t = σ' t
    · have Hrest : ∀ pre u post, rest = pre ++ u :: post → (∀ h ∈ pre, σ h = σ' h) →
          σ u = false → σ' u = false := by
        intro pre u post he ha
        apply H (t :: pre) u post (by simp [he])
        intro h hh
        rcases List.mem_cons.1 hh with rfl | hh
        · exact heq
        · exact ha h hh
      obtain ⟨ih1, ih2⟩ := code_anti rest Hrest
      simp only [code, heq]
      refine ⟨by omega, fun ⟨h, hh, hne⟩ => ?_⟩
      rcases List.mem_cons.1 hh with rfl | hh
      · exact absurd heq hne
      · have := ih2 ⟨h, hh, hne⟩; omega
    · have hσ : σ t = true := by
        cases h : σ t
        · exact absurd ((H0 h).trans h.symm).symm heq
        · rfl
      have hσ' : σ' t = false := by
        cases h : σ' t
        · rfl
        · exact absurd (hσ.trans h.symm) heq
      have h1 := code_lt σ' rest
      simp only [code, hσ, hσ', ite_true, Bool.false_eq_true, ite_false]
      constructor <;> omega

end Code

/-! ## Kleene iteration with pinned torches -/

section Pinned

variable (w : World) (C : List Pos) (σ : Pos → Bool)

/-- One synchronous pass with the gates of `C` pinned to `σ`. -/
def pstep (i : Pos → Bool) (st : State) : State :=
  ⟨fun p => if p ∈ C then σ p else gateTarget w i st p,
   fun p => if (w p).isDust then dustTarget w st p else st.level p⟩

/-- `n` pinned passes from the all-off state. -/
def piter (i : Pos → Bool) : Nat → State
  | 0 => bot
  | n + 1 => pstep w C σ i (piter i n)

/-- The least cut-settled state: `16 · |cells|` pinned passes. -/
def plfp (cells : List Pos) (i : Pos → Bool) : State :=
  piter w C σ i (16 * cells.length)

end Pinned

variable {w : World} {C : List Pos} {σ : Pos → Bool}

theorem pstep_bounded {i : Pos → Bool} {a : State} (ha : Bounded w a) :
    Bounded w (pstep w C σ i a) := by
  intro q hq
  simp only [pstep, hq, ite_true]
  exact dustTarget_le ha q

theorem piter_bounded (i : Pos → Bool) (n : Nat) : Bounded w (piter w C σ i n) := by
  induction n with
  | zero => intro q _; exact Nat.zero_le _
  | succ n ih => exact pstep_bounded ih

/-- With every torch pinned, one pass is monotone in the input and the state. -/
theorem pstep_mono (htc : ∀ p, (w p).isTorch = true → p ∈ C) {i j : Pos → Bool}
    (hi : InputLE w i j) {a b : State} (ha : Bounded w a) (h : SLE w a b) :
    SLE w (pstep w C σ i a) (pstep w C σ j b) := by
  refine ⟨fun p hp k => ?_, fun p hp => ?_⟩
  · simp only [pstep] at k ⊢
    by_cases hc : p ∈ C
    · simpa [hc] using k
    · simp only [hc, ite_false] at k ⊢
      have ht : (w p).isTorch = false := by
        cases h' : (w p).isTorch
        · rfl
        · exact absurd (htc p h') hc
      exact gateTarget_mono hi h hp ht k
  · simp only [pstep, hp, ite_true]
    exact dustTarget_mono' ha h p

/-- A cut-settled state is a fixed point of the pinned pass. -/
theorem pstep_cutSettled {i : Pos → Bool} {s : State} (hs : CutSettled w C i σ s) :
    pstep w C σ i s = s := by
  obtain ⟨hc, hr, hd⟩ := hs
  cases s with
  | mk lit level =>
    simp only [pstep, State.mk.injEq]
    refine ⟨funext fun p => ?_, funext fun p => ?_⟩
    · split
      · next h => exact (hc p h).symm
      · next h => exact (hr p h).symm
    · split
      · next h => exact (hd p h).symm
      · rfl

/-- **Pinned Kleene bound.** Every pinned iterate under `i` is below every
cut-settled state with the same pins of every input `j ≥ i`. -/
theorem piter_le (htc : ∀ p, (w p).isTorch = true → p ∈ C) {i j : Pos → Bool}
    (hi : InputLE w i j) {s : State} (hs : CutSettled w C j σ s) (n : Nat) :
    SLE w (piter w C σ i n) s := by
  induction n with
  | zero => exact bot_le s
  | succ n ih =>
    have := pstep_mono (σ := σ) htc hi (piter_bounded i n) ih
    rw [pstep_cutSettled hs] at this
    exact this

theorem piter_chain (htc : ∀ p, (w p).isTorch = true → p ∈ C) (i : Pos → Bool) (n : Nat) :
    SLE w (piter w C σ i n) (piter w C σ i (n + 1)) := by
  induction n with
  | zero => exact bot_le _
  | succ n ih => exact pstep_mono (σ := σ) htc (InputLE.refl i) (piter_bounded i n) ih

/-- If a monotone pinned pass does not raise the potential, the state is cut-settled. -/
theorem cutSettled_of_pot {cells : List Pos} (hfin : FiniteWorld w cells)
    (hCg : ∀ c ∈ C, isGate w c = true) {i : Pos → Bool} {a : State}
    (hle : SLE w a (pstep w C σ i a)) (hsum : pot w (pstep w C σ i a) cells ≤ pot w a cells) :
    CutSettled w C i σ a := by
  have hgate : ∀ p, isGate w p = true → a.lit p = (pstep w C σ i a).lit p := by
    intro p hg
    have hc := mem_of_isGate hfin hg
    cases hl : a.lit p with
    | true => exact (hle.lit p hg hl).symm
    | false =>
      cases ht : (pstep w C σ i a).lit p with
      | false => rfl
      | true =>
        exfalso
        have := pot_lt hle hc (Or.inl ⟨hg, hl, ht⟩)
        omega
  refine ⟨fun c hc => ?_, fun p hp => ?_, fun p hp => ?_⟩
  · rw [hgate c (hCg c hc)]
    simp [pstep, hc]
  · cases hg : isGate w p with
    | false => exact (gateTarget_of_not_gate hg).symm
    | true =>
      rw [hgate p hg]
      simp [pstep, hp]
  · have hc : p ∈ cells := by
      by_cases hc : p ∈ cells
      · exact hc
      · simp [hfin p hc, Block.isDust] at hp
    have h1 := hle.level p hp
    simp only [pstep, hp, ite_true] at h1
    rcases Nat.eq_or_lt_of_le h1 with heq | hlt
    · exact heq
    · exfalso
      have := pot_lt hle hc (Or.inr ⟨hp, by simpa [pstep, hp] using hlt⟩)
      omega

theorem piter_stays {i : Pos → Bool} {n : Nat} (h : CutSettled w C i σ (piter w C σ i n)) :
    ∀ m, n ≤ m → piter w C σ i m = piter w C σ i n := by
  intro m hm
  induction m with
  | zero =>
    have : n = 0 := by omega
    subst this; rfl
  | succ m ih =>
    rcases Nat.eq_or_lt_of_le hm with heq | hlt
    · rw [heq]
    · show pstep w C σ i (piter w C σ i m) = _
      rw [ih (by omega), pstep_cutSettled h]

/-- **Existence.** In a finite world with every torch pinned, `plfp` is cut-settled. -/
theorem plfp_cutSettled {cells : List Pos} (hfin : FiniteWorld w cells)
    (htc : ∀ p, (w p).isTorch = true → p ∈ C) (hCg : ∀ c ∈ C, isGate w c = true)
    (i : Pos → Bool) : CutSettled w C i σ (plfp w C σ cells i) := by
  unfold plfp
  generalize hN : 16 * cells.length = N
  by_cases h : CutSettled w C i σ (piter w C σ i N)
  · exact h
  · exfalso
    have hnot : ∀ m, m ≤ N → ¬ CutSettled w C i σ (piter w C σ i m) := by
      intro m hm hs
      exact h (by rw [piter_stays hs N hm]; exact hs)
    have grow : ∀ m, m ≤ N + 1 → m ≤ pot w (piter w C σ i m) cells := by
      intro m
      induction m with
      | zero => intro _; exact Nat.zero_le _
      | succ m ih =>
        intro hm
        have := ih (by omega)
        have hstep : pot w (piter w C σ i m) cells < pot w (piter w C σ i (m + 1)) cells := by
          apply Nat.lt_of_not_le
          intro hle
          exact hnot m (by omega) (cutSettled_of_pot hfin hCg (piter_chain htc i m) hle)
        omega
    have h1 := grow (N + 1) (Nat.le_refl _)
    have h2 := pot_bound (w := w) (piter_bounded (w := w) (C := C) (σ := σ) i (N + 1)) cells
    omega

theorem plfp_le {cells : List Pos} (htc : ∀ p, (w p).isTorch = true → p ∈ C)
    {i j : Pos → Bool} (hi : InputLE w i j) {s : State} (hs : CutSettled w C j σ s) :
    SLE w (plfp w C σ cells i) s :=
  piter_le htc hi hs _

/-! ## Ordered torches -/

/-- `ts` lists every torch of `w`, and nothing else. -/
structure TorchList (w : World) (ts : List Pos) : Prop where
  all : ∀ p, (w p).isTorch = true → p ∈ ts
  torch : ∀ t ∈ ts, (w t).isTorch = true

theorem isGate_of_isTorch {p : Pos} (h : (w p).isTorch = true) : isGate w p = true := by
  cases hw : w p <;> simp_all [Block.isTorch, isGate]

theorem TorchList.gate {ts : List Pos} (h : TorchList w ts) : ∀ t ∈ ts, isGate w t = true :=
  fun t ht => isGate_of_isTorch (h.torch t ht)

/--
With every torch of `ts` cut open, the target of each torch depends only on the
input and the stored values of the torches listed before it.
-/
def TorchOrdered (w : World) (ts : List Pos) : Prop :=
  ∀ pre t post, ts = pre ++ t :: post → ∀ (i σ σ' : Pos → Bool) (a b : State),
    (∀ h ∈ pre, σ h = σ' h) → CutSettled w ts i σ a → CutSettled w ts i σ' b →
    gateTarget w i a t = gateTarget w i b t

theorem cut_of_settled {ts : List Pos} {i : Pos → Bool} {s : State} (hs : Settled w s i) :
    CutSettled w ts i s.lit s :=
  ((settled_iff_cut (C := ts)).1 hs).1

section Ordered

variable {ts : List Pos} {cells : List Pos}

/--
**Equal torch values, no drop.** Two settled states for inputs `i ≤ j` with the same
torch values: some settled state for `i` lies below the one for `j`.
-/
theorem settled_le_of_same_torches (hfin : FiniteWorld w cells) (htl : TorchList w ts)
    (hord : TorchOrdered w ts) {i j : Pos → Bool} (hij : InputLE w i j) {s s' : State}
    (hs : Settled w s i) (hs' : Settled w s' j) (hτ : ∀ t ∈ ts, s.lit t = s'.lit t) :
    ∃ L, Settled w L i ∧ SLE w L s' := by
  let L := plfp w ts s'.lit cells i
  have hL : CutSettled w ts i s'.lit L := plfp_cutSettled hfin htl.all htl.gate i
  refine ⟨L, ?_, plfp_le htl.all hij (cut_of_settled hs')⟩
  apply (settled_iff_cut (C := ts)).2
  refine ⟨cutSettled_congr (fun c hc => (hL.1 c hc).symm) hL, fun c hc => ?_⟩
  obtain ⟨pre, post, he⟩ := List.append_of_mem hc
  have h := hord pre c post he i s.lit s'.lit s L (fun h hh => hτ h (by rw [he]; simp [hh]))
    (cut_of_settled hs) hL
  rw [← h, ← (settled_iff.1 hs).1 c, hτ c hc, hL.1 c hc]

/--
**Torches descend.** For inputs `i ≤ j`, if the torches before `t` show the same
values, `t` can only go from lit to unlit.
-/
theorem torch_descends (hfin : FiniteWorld w cells) (htl : TorchList w ts)
    (hord : TorchOrdered w ts) {i j : Pos → Bool} (hij : InputLE w i j) {s s' : State}
    (hs : Settled w s i) (hs' : Settled w s' j) {pre post : List Pos} {t : Pos}
    (he : ts = pre ++ t :: post) (hpre : ∀ h ∈ pre, s.lit h = s'.lit h)
    (hoff : s.lit t = false) : s'.lit t = false := by
  let L := plfp w ts s'.lit cells i
  have hL : CutSettled w ts i s'.lit L := plfp_cutSettled hfin htl.all htl.gate i
  have hLe : SLE w L s' := plfp_le htl.all hij (cut_of_settled hs')
  have h := hord pre t post he i s.lit s'.lit s L hpre (cut_of_settled hs) hL
  have ht : (w t).isTorch = true := htl.torch t (by rw [he]; simp)
  obtain ⟨a, ha⟩ : ∃ a, w t = .torch a := by
    cases hw : w t <;> simp_all [Block.isTorch]
  rw [(settled_iff.1 hs).1 t] at hoff
  rw [h] at hoff
  simp only [gateTarget, ha, Bool.not_eq_false'] at hoff
  have hp := blockPowered_mono hLe _ hoff
  rw [(settled_iff.1 hs').1 t]
  simp [gateTarget, ha, hp]

end Ordered

/-! ## The bound -/

section Bound

variable {X O : Type} {ts cells : List Pos}

/--
**Markov-type torch bound.** A finite world whose torches `ts` are ordered, read
monotonically and implementing `f` in every settled state, has fewer than
`2 ^ |ts|` drops along every ascending chain of inputs.
-/
theorem drops_lt_pow (hfin : FiniteWorld w cells) (htl : TorchList w ts)
    (hord : TorchOrdered w ts) {enc : X → Pos → Bool} {obs : O → State → Bool}
    {f : X → O → Bool} (hobs : ∀ o, MonoObs w (obs o))
    (hex : ∀ x, ∃ s, Settled w s (enc x))
    (himp : ∀ o, ∀ x s, Settled w s (enc x) → obs o s = f x o)
    (os : List O) (l : List X) (hl : Ascending (fun x y => InputLE w (enc x) (enc y)) l) :
    drops os f l < 2 ^ ts.length := by
  let sel : X → State := fun x => Classical.choose (hex x)
  have hsel : ∀ x, Settled w (sel x) (enc x) := fun x => Classical.choose_spec (hex x)
  let c : X → Nat := fun x => code (sel x).lit ts
  have hanti : ∀ x y, InputLE w (enc x) (enc y) →
      c y ≤ c x ∧ ((∃ h ∈ ts, (sel x).lit h ≠ (sel y).lit h) → c y < c x) := by
    intro x y hxy
    exact code_anti ts fun pre t post he hpre hoff =>
      torch_descends hfin htl hord hxy (hsel x) (hsel y) he hpre hoff
  cases l with
  | nil => simpa [drops] using Nat.two_pow_pos ts.length
  | cons x rest =>
    have hle := drops_le_potential (os := os) (f := f) c (fun x y h => (hanti x y h).1)
      (fun x y hxy hd => by
        apply (hanti x y hxy).2
        apply Classical.byContradiction
        intro hno
        have hτ : ∀ t ∈ ts, (sel x).lit t = (sel y).lit t := by
          intro t ht
          apply Classical.byContradiction
          intro hne
          exact hno ⟨t, ht, hne⟩
        obtain ⟨L, hL, hLe⟩ := settled_le_of_same_torches hfin htl hord hxy (hsel x) (hsel y) hτ
        obtain ⟨o, -, hfx, hfy⟩ := dropAt_true hd
        have h1 : obs o L = true := by rw [himp o x L hL]; exact hfx
        have h2 := hobs o _ _ hLe h1
        rw [himp o y _ (hsel y), hfy] at h2
        exact Bool.false_ne_true h2)
      x rest hl
    have hc : c x < 2 ^ ts.length := code_lt (sel x).lit ts
    omega

/-- The same bound with every output read through `ImplementsAll`. -/
theorem drops_lt_pow_all (hfin : FiniteWorld w cells) (htl : TorchList w ts)
    (hord : TorchOrdered w ts) {enc : X → Pos → Bool} {obs : O → State → Bool}
    {f : X → O → Bool} (hobs : ∀ o, MonoObs w (obs o)) (o₀ : O)
    (himp : ∀ o, ImplementsAll w enc (obs o) (fun x => f x o))
    (os : List O) (l : List X) (hl : Ascending (fun x y => InputLE w (enc x) (enc y)) l) :
    drops os f l < 2 ^ ts.length :=
  drops_lt_pow hfin htl hord hobs (fun x => (himp o₀ x).1) (fun o x s hs => (himp o x).2 s hs)
    os l hl

/-- **In logarithms.** `d ≥ 1` drops need at least `log₂ d + 1 = ⌈log₂(d+1)⌉` torches. -/
theorem log2_lt_of_drops {d k : Nat} (hd : d ≠ 0) (h : d < 2 ^ k) : Nat.log2 d < k :=
  (Nat.log2_lt hd).2 h

/-- Single output, `ImplementsAll`: `d` drops along an ascending chain force
`log₂ d < |ts|` torches. -/
theorem torches_ge_log2 (hfin : FiniteWorld w cells) (htl : TorchList w ts)
    (hord : TorchOrdered w ts) {enc : X → Pos → Bool} {obs : State → Bool} {f : X → Bool}
    (hobs : MonoObs w obs) (himp : ImplementsAll w enc obs f) (l : List X)
    (hl : Ascending (fun x y => InputLE w (enc x) (enc y)) l)
    (hd : drops [()] (fun x _ => f x) l ≠ 0) :
    Nat.log2 (drops [()] (fun x _ => f x) l) < ts.length :=
  log2_lt_of_drops hd
    (drops_lt_pow_all (O := Unit) hfin htl hord (fun _ => hobs) () (fun _ => himp) [()] l hl)

end Bound

/-! ## Staged worlds are ordered -/

section Staged

variable {ts : List Pos}

/--
**Stage order gives torch order.** If `w` is staged and every torch of `ts` with a
lower stage than `t` is listed before `t`, then `ts` is ordered.
-/
theorem torchOrdered_of_staged {i0 : Pos → Bool} {stage : Pos → Nat}
    (hst : Staged w i0 stage) (hCg : ∀ t ∈ ts, isGate w t = true)
    (hsort : ∀ pre t post, ts = pre ++ t :: post → ∀ h ∈ ts, stage h < stage t → h ∈ pre) :
    TorchOrdered w ts := by
  intro pre t post he i σ σ' a b hpre ha hb
  have hst' := staged_input (i' := i) hst
  have key : ∀ n, ∀ g, isGate w g = true → stage g < n → stage g < stage t →
      a.lit g = b.lit g := by
    intro n
    induction n with
    | zero => intro g _ h; omega
    | succ n ih =>
      intro g hg hn hlt
      by_cases hgt : g ∈ ts
      · have hp := hsort pre t post he g hgt hlt
        rw [ha.1 g hgt, hb.1 g hgt]
        exact hpre g hp
      · rw [ha.2.1 g hgt, hb.2.1 g hgt]
        exact hst' g hg a b ha.2.2 hb.2.2 fun h hh hl => ih h hh (by omega) (by omega)
  exact hst' t (hCg t (by rw [he]; simp)) a b ha.2.2 hb.2.2
    fun h hh hl => key (stage h + 1) h hh (by omega) hl

/-- Sorting by stage gives a list that satisfies the hypothesis of
`torchOrdered_of_staged`. -/
theorem stage_sorted (stage : Pos → Nat) (l : List Pos) :
    ∀ pre t post, l.mergeSort (fun a b => decide (stage a ≤ stage b)) = pre ++ t :: post →
      ∀ h ∈ l.mergeSort (fun a b => decide (stage a ≤ stage b)),
        stage h < stage t → h ∈ pre := by
  intro pre t post he h hh hlt
  have hs := List.pairwise_mergeSort (le := fun a b => decide (stage a ≤ stage b))
    (fun a b c hab hbc => by simp at hab hbc ⊢; omega)
    (fun a b => by simp; omega) l
  rw [he] at hs hh
  rw [List.pairwise_append] at hs
  rcases List.mem_append.1 hh with hp | hp
  · exact hp
  · exfalso
    rcases List.mem_cons.1 hp with rfl | hp
    · omega
    · have := (List.pairwise_cons.1 hs.2.1).1 h hp
      simp at this
      omega

/--
**Torch bound for staged worlds.** A finite staged world with `k` torch cells
(`TorchList`, no duplicates needed) implementing `f` with monotone observations
in every settled state has fewer than `2 ^ k` drops along every ascending chain.
-/
theorem torch_lower_bound_staged {X O : Type} {cells : List Pos} (hfin : FiniteWorld w cells)
    {i0 : Pos → Bool} {stage : Pos → Nat} (hst : Staged w i0 stage) (htl : TorchList w ts)
    {enc : X → Pos → Bool} {obs : O → State → Bool} {f : X → O → Bool}
    (hobs : ∀ o, MonoObs w (obs o)) (o₀ : O)
    (himp : ∀ o, ImplementsAll w enc (obs o) (fun x => f x o))
    (os : List O) (l : List X) (hl : Ascending (fun x y => InputLE w (enc x) (enc y)) l) :
    drops os f l < 2 ^ ts.length := by
  let ts' := ts.mergeSort (fun a b => decide (stage a ≤ stage b))
  have hperm : ts'.Perm ts := List.mergeSort_perm ts _
  have htl' : TorchList w ts' :=
    ⟨fun p hp => hperm.mem_iff.2 (htl.all p hp), fun t ht => htl.torch t (hperm.mem_iff.1 ht)⟩
  have hord : TorchOrdered w ts' := torchOrdered_of_staged hst htl'.gate (stage_sorted stage ts)
  have := drops_lt_pow_all hfin htl' hord hobs o₀ himp os l hl
  rwa [hperm.length_eq] at this

end Staged

/-! ## Decreases of small functions (kernel computation)

Inputs are bit masks (`Nat`), bit `b` the `b`-th lever; `x ≤ y` as sets of bits
(`x &&& y = x`). `decr` is the largest number of drops over chains that add one
bit at a time (refining a chain never removes a drop, so this is the maximum over
all chains). The torch bound reads only witness chains, checked by `decide`. -/

section Examples

/-- Submask order. -/
def SubMask (x y : Nat) : Prop := x &&& y = x

instance : DecidableRel SubMask := fun x y => inferInstanceAs (Decidable (x &&& y = x))

/-- Maximum drops over one-bit-at-a-time chains from `0` to `x` (`k` bits left). -/
def decr (n : Nat) (f : Nat → Bool) : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, x => (List.range n).foldl (fun m b =>
      if x.testBit b then
        max m (decr n f k (x - 2 ^ b) + (if f (x - 2 ^ b) && !f x then 1 else 0))
      else m) 0

/-- Markov's decrease of an `n`-input function. -/
def decreases (n : Nat) (f : Nat → Bool) : Nat := decr n f n (2 ^ n - 1)

/-- Multi-output version: a step drops if any output drops. -/
def decrM (n : Nat) (f : Nat → List Bool) : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, x => (List.range n).foldl (fun m b =>
      if x.testBit b then
        max m (decrM n f k (x - 2 ^ b) +
          (if (List.zipWith (fun u v => u && !v) (f (x - 2 ^ b)) (f x)).any id then 1 else 0))
      else m) 0

def decreasesM (n : Nat) (f : Nat → List Bool) : Nat := decrM n f n (2 ^ n - 1)

/-- Least `k` with `d < 2 ^ k`, i.e. `⌈log₂(d+1)⌉`. -/
def torchBound (d : Nat) : Nat := if d = 0 then 0 else Nat.log2 d + 1

def bit (x b : Nat) : Bool := x.testBit b
def parity (n x : Nat) : Bool := (List.range n).foldl (fun acc b => acc ^^ bit x b) false
def maj3 (x : Nat) : Bool := (bit x 0 && bit x 1) || (bit x 0 && bit x 2) || (bit x 1 && bit x 2)
def notF (x : Nat) : Bool := !bit x 0
def xor2 (x : Nat) : Bool := bit x 0 ^^ bit x 1
def xnor2 (x : Nat) : Bool := !(bit x 0 ^^ bit x 1)
def and2 (x : Nat) : Bool := bit x 0 && bit x 1
def mux (x : Nat) : Bool := if bit x 2 then bit x 1 else bit x 0
/-- Full adder `(sum, carry)` of bits 0, 1, 2. -/
def fullAdder (x : Nat) : List Bool := [parity 3 x, maj3 x]
/-- 2-bit adder `a = bits 0,1`, `b = bits 2,3`: sum bits and carry. -/
def adder2 (x : Nat) : List Bool :=
  let s := x % 4 + x / 4
  [s.testBit 0, s.testBit 1, s.testBit 2]

example : decreases 1 notF = 1 := by decide
example : decreases 2 and2 = 0 := by decide
example : decreases 2 xor2 = 1 := by decide
example : decreases 2 xnor2 = 1 := by decide
example : decreases 3 maj3 = 0 := by decide
example : decreases 3 mux = 1 := by decide
example : decreases 3 (parity 3) = 1 := by decide
example : decreases 4 (parity 4) = 2 := by decide
example : decreases 5 (parity 5) = 2 := by decide
example : decreasesM 3 fullAdder = 1 := by decide
example : decreasesM 4 adder2 = 2 := by decide
example : torchBound (decreases 4 (parity 4)) = 2 := by decide
example : torchBound (decreasesM 4 adder2) = 2 := by decide

/-- Witness chains: the drops the bound uses. -/
theorem parity4_chain : Ascending SubMask [0, 1, 3, 7, 15] ∧ drops [()] (fun x _ => parity 4 x) [0, 1, 3, 7, 15] = 2 := by
  decide

theorem parity8_chain :
    Ascending SubMask [0, 1, 3, 7, 15, 31, 63, 127, 255] ∧
      drops [()] (fun x _ => parity 8 x) [0, 1, 3, 7, 15, 31, 63, 127, 255] = 4 := by
  decide

/--
**Parity of four levers needs two torches.** In a finite world whose torches are
ordered, with an encoding that is monotone in the lever masks and a monotone
observation implementing 4-bit parity in every settled state, there are at least
two torches. The same argument with `parity8_chain` gives three for 8-bit parity.
-/
theorem parity4_needs_two_torches {cells ts : List Pos} (hfin : FiniteWorld w cells)
    (htl : TorchList w ts) (hord : TorchOrdered w ts) {enc : Nat → Pos → Bool}
    (henc : ∀ x y, SubMask x y → InputLE w (enc x) (enc y)) {obs : State → Bool}
    (hobs : MonoObs w obs) (himp : ImplementsAll w enc obs (parity 4)) : 2 ≤ ts.length := by
  have hl : Ascending (fun x y => InputLE w (enc x) (enc y)) [0, 1, 3, 7, 15] := by
    obtain ⟨⟨h1, h2, h3, h4, -⟩, -⟩ := parity4_chain
    exact ⟨henc _ _ h1, henc _ _ h2, henc _ _ h3, henc _ _ h4, trivial⟩
  have := torches_ge_log2 hfin htl hord hobs himp _ hl (by rw [parity4_chain.2]; decide)
  rw [show drops [()] (fun x _ => parity 4 x) [0, 1, 3, 7, 15] = 2 from parity4_chain.2] at this
  simp at this
  omega

theorem parity8_needs_three_torches {cells ts : List Pos} (hfin : FiniteWorld w cells)
    (htl : TorchList w ts) (hord : TorchOrdered w ts) {enc : Nat → Pos → Bool}
    (henc : ∀ x y, SubMask x y → InputLE w (enc x) (enc y)) {obs : State → Bool}
    (hobs : MonoObs w obs) (himp : ImplementsAll w enc obs (parity 8)) : 3 ≤ ts.length := by
  have hl : Ascending (fun x y => InputLE w (enc x) (enc y)) [0, 1, 3, 7, 15, 31, 63, 127, 255] := by
    obtain ⟨⟨h1, h2, h3, h4, h5, h6, h7, h8, -⟩, -⟩ := parity8_chain
    exact ⟨henc _ _ h1, henc _ _ h2, henc _ _ h3, henc _ _ h4, henc _ _ h5, henc _ _ h6,
      henc _ _ h7, henc _ _ h8, trivial⟩
  have := torches_ge_log2 hfin htl hord hobs himp _ hl (by rw [parity8_chain.2]; decide)
  rw [show drops [()] (fun x _ => parity 8 x) [0, 1, 3, 7, 15, 31, 63, 127, 255] = 4
    from parity8_chain.2] at this
  simp at this
  omega

end Examples

end RedstoneFormal.Domain
