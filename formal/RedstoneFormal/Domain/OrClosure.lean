import RedstoneFormal.Domain.TorchBound

/-!
# Domain theory: with the torches pinned, every signal is an OR of atoms

Layer (B) of `docs/formal_layers_plan.md`, on the physical semantics S0 only.
The account, with the block bound built on it, is `docs/block_lower_bound.md`.

`TorchBound.lean` pins every torch to a stored value `σ` (the state cut) and
runs the remaining rules from the all-off state (`piter`, `plfp`). Here we show
that this pinned pass is **additive**: it maps the join of two (input, pins,
state) triples to the join of the results (`pstep_join`), where states join by
`||` on lit bits and `max` on dust levels. Every rule except the torch rule is a
disjunction of its inputs (a block is powered if a torch below *or* a repeater
*or* a lever *or* dust powers it; dust takes the largest neighbour level minus
one), and the torch rule is pinned.

Iterating, the least cut state of a join is the join of the least cut states
(`plfp_join`), and with all inputs off it is the all-off state (`plfp_zero`).
So for a finite set of *atoms* — one lever on, or one torch pinned on — the
least cut state of any input is the join of the least cut states of its active
atoms (`plfp_atoms`). Each observation that is a disjunction (a block powered,
a gate lit, a dust level positive) is then the OR of the same observation on
the active atoms (`blockPowered_atoms`, `lit_atoms`, `level_atoms`).

This is the "OR-closure" abstraction of `docs/torch_lower_bound.md` 5.2, proved
for the least cut state. `BlockBound.lean` combines it with the ordering
hypothesis to read every torch as a NOR of a fixed set of levers and earlier
torches.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

/-! ## Joins -/

/-- Join of states: lit bits by `||`, dust levels by `max`. -/
def sjoin (a b : State) : State :=
  ⟨fun p => a.lit p || b.lit p, fun p => max (a.level p) (b.level p)⟩

/-- Join of lever inputs or pins. -/
def bor (i j : Pos → Bool) : Pos → Bool := fun p => i p || j p

/-- No lever on, no pin on. -/
def boff : Pos → Bool := fun _ => false

theorem any_bor {α : Type} (l : List α) (f g : α → Bool) :
    l.any (fun x => f x || g x) = (l.any f || l.any g) := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.any_cons, ih]
    cases f x <;> cases g x <;> cases xs.any f <;> cases xs.any g <;> rfl

theorem and_bor (c x y : Bool) : (c && (x || y)) = ((c && x) || (c && y)) := by
  cases c <;> cases x <;> cases y <;> rfl

theorem decide_max_pos (x y : Nat) :
    decide (max x y > 0) = (decide (x > 0) || decide (y > 0)) := by
  by_cases hx : x > 0 <;> by_cases hy : y > 0 <;> simp [hx, hy] <;> omega

variable {w : World}

section Join

variable (a b : State)

theorem sjoin_lit (p : Pos) : (sjoin a b).lit p = (a.lit p || b.lit p) := rfl

theorem sjoin_level (p : Pos) : (sjoin a b).level p = max (a.level p) (b.level p) := rfl

theorem sjoin_pos (p : Pos) :
    decide ((sjoin a b).level p > 0) = (decide (a.level p > 0) || decide (b.level p > 0)) := by
  simp only [sjoin]
  by_cases hx : a.level p > 0 <;> by_cases hy : b.level p > 0 <;> simp [hx, hy] <;> omega

theorem strongPowered_join (x : Pos) :
    strongPowered w (sjoin a b) x = (strongPowered w a x || strongPowered w b x) := by
  simp only [strongPowered, sjoin_lit, and_bor, any_bor]
  ac_rfl

theorem dustPowered_join (x : Pos) :
    dustPowered w (sjoin a b) x = (dustPowered w a x || dustPowered w b x) := by
  simp only [dustPowered, sjoin_pos, and_bor, any_bor]
  ac_rfl

theorem blockPowered_join (x : Pos) :
    blockPowered w (sjoin a b) x = (blockPowered w a x || blockPowered w b x) := by
  simp only [blockPowered, strongPowered_join, dustPowered_join]
  ac_rfl

theorem drivesDust_join (c : Pos) (e : Dir6) :
    drivesDust w (sjoin a b) c e = (drivesDust w a c e || drivesDust w b c e) := by
  simp only [drivesDust]
  split
  · simp only [sjoin_lit]
    cases a.lit (c.step e) <;> cases b.lit (c.step e) <;> simp
  · rfl
  · simp only [sjoin_lit]
    cases a.lit (c.step e) <;> cases b.lit (c.step e) <;> simp
  · exact strongPowered_join a b _
  · rfl

theorem repeaterInput_join (r : Pos) (d : Dir4) :
    repeaterInput w (sjoin a b) r d = (repeaterInput w a r d || repeaterInput w b r d) := by
  simp only [repeaterInput]
  split
  · exact sjoin_pos a b _
  · rfl
  · rfl
  · simp only [sjoin_lit]
    cases a.lit (r.step4 d) <;> cases b.lit (r.step4 d) <;> simp
  · exact blockPowered_join a b _
  · rfl

theorem foldl_max_join {α : Type} (f g : α → Nat) (l : List α) (i j : Nat) :
    l.foldl (fun m y => max m (max (f y) (g y) - 1)) (max i j) =
      max (l.foldl (fun m y => max m (f y - 1)) i) (l.foldl (fun m y => max m (g y - 1)) j) := by
  induction l generalizing i j with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [← ih]
    congr 1
    omega

theorem dustTarget_join (ha : Bounded w a) (hb : Bounded w b) (c : Pos) :
    dustTarget w (sjoin a b) c = max (dustTarget w a c) (dustTarget w b c) := by
  have hda := dustTarget_le ha c
  have hdb := dustTarget_le hb c
  have hd : Dir6.all.any (drivesDust w (sjoin a b) c) =
      (Dir6.all.any (drivesDust w a c) || Dir6.all.any (drivesDust w b c)) := by
    rw [← any_bor]
    congr 1
    funext e
    exact drivesDust_join a b c e
  revert hda hdb
  unfold dustTarget
  rw [hd]
  cases hA : Dir6.all.any (drivesDust w a c) <;> cases hB : Dir6.all.any (drivesDust w b c)
  · simp only [Bool.or_self, Bool.false_eq_true, ite_false]
    intro _ _
    have := foldl_max_join (fun n => a.level n) (fun n => b.level n) (dustNeighbors w c) 0 0
    simpa [sjoin] using this
  · simp only [Bool.or_true, ite_true, Bool.false_eq_true, ite_false]
    intro h1 _
    omega
  · simp only [Bool.true_or, ite_true, Bool.false_eq_true, ite_false]
    intro _ h2
    omega
  · simp

end Join

/-! ## The pinned pass is additive -/

section Pinned

variable {C : List Pos}

theorem gateTarget_join (htc : ∀ p, (w p).isTorch = true → p ∈ C) {i j : Pos → Bool}
    (a b : State) {p : Pos} (hp : p ∉ C) :
    gateTarget w (bor i j) (sjoin a b) p = (gateTarget w i a p || gateTarget w j b p) := by
  unfold gateTarget
  split
  · rfl
  · next t heq => exact absurd (htc p (by simp [heq, Block.isTorch])) hp
  · exact repeaterInput_join a b p _
  · rfl

theorem pstep_join (htc : ∀ p, (w p).isTorch = true → p ∈ C) {σ σ' i j : Pos → Bool}
    {a b : State} (ha : Bounded w a) (hb : Bounded w b) :
    pstep w C (bor σ σ') (bor i j) (sjoin a b) =
      sjoin (pstep w C σ i a) (pstep w C σ' j b) := by
  simp only [pstep, sjoin, State.mk.injEq]
  refine ⟨funext fun p => ?_, funext fun p => ?_⟩
  · by_cases hp : p ∈ C
    · simp [hp, bor]
    · simp only [hp, ite_false]
      exact gateTarget_join htc a b hp
  · by_cases hd : (w p).isDust = true
    · simp only [hd, ite_true]
      exact dustTarget_join a b ha hb p
    · simp [hd]

theorem bot_join : (bot : State) = sjoin bot bot := by
  simp [bot, sjoin]

theorem piter_join (htc : ∀ p, (w p).isTorch = true → p ∈ C) (σ σ' i j : Pos → Bool) (n : Nat) :
    piter w C (bor σ σ') (bor i j) n = sjoin (piter w C σ i n) (piter w C σ' j n) := by
  induction n with
  | zero => exact bot_join
  | succ n ih =>
    simp only [piter]
    rw [ih]
    exact pstep_join htc (piter_bounded i n) (piter_bounded j n)

theorem plfp_join (htc : ∀ p, (w p).isTorch = true → p ∈ C) (cells : List Pos)
    (σ σ' i j : Pos → Bool) :
    plfp w C (bor σ σ') cells (bor i j) = sjoin (plfp w C σ cells i) (plfp w C σ' cells j) :=
  piter_join htc σ σ' i j _

theorem drivesDust_bot (c : Pos) (e : Dir6) : drivesDust w bot c e = false := by
  simp only [drivesDust]
  split <;> simp [bot, strongPowered]

/-- With no lever on and no torch pinned on, the least cut state is all off. -/
theorem piter_zero (htc : ∀ p, (w p).isTorch = true → p ∈ C) (n : Nat) :
    piter w C boff boff n = bot := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [piter, ih]
    conv => rhs; unfold bot
    unfold pstep
    simp only [State.mk.injEq]
    refine ⟨funext fun p => ?_, funext fun p => ?_⟩
    · by_cases hp : p ∈ C
      · simp [hp, boff]
      · simp only [hp, ite_false]
        unfold gateTarget
        split
        · rfl
        · next t heq => exact absurd (htc p (by simp [heq, Block.isTorch])) hp
        · simp only [repeaterInput]
          split <;> simp [bot, blockPowered, strongPowered, dustPowered]
        · rfl
    · by_cases hd : (w p).isDust = true
      · simp only [hd, ite_true]
        have hnd : Dir6.all.any (drivesDust w bot p) = false := by
          rw [List.any_eq_false]
          intro e _
          simp [drivesDust_bot]
        unfold dustTarget
        rw [hnd]
        simp only [Bool.false_eq_true, ite_false]
        apply Nat.le_antisymm _ (Nat.zero_le _)
        apply foldl_max_le (Nat.le_refl 0)
        intro n _
        simp [bot]
      · simp [hd, bot]

/-- Inputs only matter at levers, pins only on `C`. -/
theorem pstep_congr {σ σ' i j : Pos → Bool} (hσ : ∀ c ∈ C, σ c = σ' c)
    (hi : ∀ p a, w p = .switch a → i p = j p) (st : State) :
    pstep w C σ i st = pstep w C σ' j st := by
  simp only [pstep, State.mk.injEq, and_true]
  funext p
  by_cases hp : p ∈ C
  · simp [hp, hσ p hp]
  · simp only [hp, ite_false]
    unfold gateTarget
    split
    · next a heq => exact hi p a heq
    all_goals rfl

theorem plfp_congr (cells : List Pos) {σ σ' i j : Pos → Bool} (hσ : ∀ c ∈ C, σ c = σ' c)
    (hi : ∀ p a, w p = .switch a → i p = j p) :
    plfp w C σ cells i = plfp w C σ' cells j := by
  unfold plfp
  generalize 16 * cells.length = n
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [piter, ih]
    exact pstep_congr hσ hi _

end Pinned

/-! ## Atoms -/

section Atoms

variable {C : List Pos}

/-- One position on. -/
def delta (q : Pos) : Pos → Bool := fun p => decide (p = q)

/-- `g` restricted to the positions of `l`. -/
def onList (l : List Pos) (g : Pos → Bool) : Pos → Bool :=
  fun p => l.any fun q => g q && decide (p = q)

theorem onList_self {l : List Pos} {g : Pos → Bool} {p : Pos} (hp : p ∈ l) :
    onList l g p = g p := by
  unfold onList
  cases hg : g p
  · rw [List.any_eq_false]
    intro q _
    by_cases h : p = q
    · subst h; simp [hg]
    · simp [h]
  · rw [List.any_eq_true]
    exact ⟨p, hp, by simp [hg]⟩

theorem onList_nil (g : Pos → Bool) : onList [] g = boff := rfl

theorem onList_cons (q : Pos) (l : List Pos) (g : Pos → Bool) :
    onList (q :: l) g = bor (if g q then delta q else boff) (onList l g) := by
  funext p
  simp only [onList, List.any_cons, bor]
  cases hq : g q
  · simp [boff]
  · simp [delta]

theorem bor_boff_left (g : Pos → Bool) : bor boff g = g := rfl

/-- An observation that maps joins to `||` and the all-off state to `false`. -/
structure Additive (O : State → Bool) : Prop where
  join : ∀ a b, O (sjoin a b) = (O a || O b)
  bot : O bot = false

theorem additive_blockPowered (x : Pos) : Additive (fun s => blockPowered w s x) :=
  ⟨fun a b => blockPowered_join a b x, by simp [blockPowered, strongPowered, dustPowered, bot]⟩

theorem additive_lit (p : Pos) : Additive (fun s : State => s.lit p) :=
  ⟨fun a b => sjoin_lit a b p, rfl⟩

theorem additive_pos (p : Pos) : Additive (fun s : State => decide (s.level p > 0)) :=
  ⟨fun a b => sjoin_pos a b p, by simp [bot]⟩

/--
**Atom decomposition.** With every torch pinned (`C` holds all torches), an
additive observation of the least cut state is the OR, over the levers `ls` that
are on and the pins `ts` that are on, of the observation with that atom alone.
-/
theorem plfp_atoms (htc : ∀ p, (w p).isTorch = true → p ∈ C) (cells : List Pos)
    {O : State → Bool} (hO : Additive O) (ls ts : List Pos) (i σ : Pos → Bool) :
    O (plfp w C (onList ts σ) cells (onList ls i)) =
      (ls.any (fun p => i p && O (plfp w C boff cells (delta p))) ||
        ts.any (fun t => σ t && O (plfp w C (delta t) cells boff))) := by
  have hz : plfp w C boff cells boff = bot := piter_zero htc _
  induction ls with
  | nil =>
    simp only [onList_nil, List.any_nil, Bool.false_or]
    induction ts with
    | nil => simp [onList_nil, hz, hO.bot]
    | cons t ts ih =>
      have hj := plfp_join htc cells (if σ t then delta t else boff) (onList ts σ) boff boff
      rw [show bor boff boff = boff from rfl] at hj
      rw [onList_cons, hj, hO.join, ih, List.any_cons]
      cases σ t <;> simp [hz, hO.bot]
  | cons p ls ih =>
    have hj := plfp_join htc cells boff (onList ts σ) (if i p then delta p else boff) (onList ls i)
    rw [bor_boff_left] at hj
    rw [onList_cons, hj, hO.join, ih, List.any_cons]
    cases i p <;> simp [hz, hO.bot, Bool.or_assoc]

/-- The same for the least cut state of any input and pins, when `ls` lists every
lever and `C` lists every torch (and pins only matter on `C`). -/
theorem plfp_atoms' (htc : ∀ p, (w p).isTorch = true → p ∈ C) (cells : List Pos)
    {O : State → Bool} (hO : Additive O) {ls : List Pos}
    (hls : ∀ p a, w p = .switch a → p ∈ ls) (i σ : Pos → Bool) :
    O (plfp w C σ cells i) =
      (ls.any (fun p => i p && O (plfp w C boff cells (delta p))) ||
        C.any (fun t => σ t && O (plfp w C (delta t) cells boff))) := by
  rw [← plfp_atoms htc cells hO ls C i σ]
  congr 1
  apply plfp_congr
  · intro c hc; exact (onList_self hc).symm
  · intro p a hp; exact (onList_self (hls p a hp)).symm

end Atoms

end RedstoneFormal.Domain
