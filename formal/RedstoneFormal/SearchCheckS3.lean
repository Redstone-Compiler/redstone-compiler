import RedstoneFormal.SearchMirror

/-!
# Track S3: the semantic leaf

Every S0–S2 leaf only counts kinds. XOR2 2x6x4 shows the limit: a complete
assignment with 9 non-air cells passes every counting leaf at budget 9 and does not
compute XOR (`docs/search_driver.md` §4.3). The **semantic leaf** evaluates the
physics instead.

**Determined worlds (`detOk`).** A partial assignment determines the world when every
box cell is a single kind, or allows air while the forced (air-free) cells already
use the whole budget: a realizing world within budget then has air in every cell
that is not forced (`det_world`, a strict count against `blocks`). The determined
world is `detWorld`, backed by an array.

**Refuting a world (`worldRefuted`).** `Realizes` asks for `n` levers, each reading
one input bit (`LeverBits`), and every output function shown on some dust, torch or
repeater cell in **every** settled state (`ImplementsAll`). No uniqueness or `Staged`
is needed: one settled state that shows the wrong value refutes an output cell. The
checker

1. lists the switches `L` (in box order); `Realizes` needs `|L| = n`
   (`switches_length`), so any other count refutes the world outright;
2. tries every bit map `σ : L → [0, n)` (`tuples`); the true map of the layout is
   among them;
3. for each input case `x < 2 ^ n`, computes a candidate state with `simulate` (gate
   rounds of Jacobi dust relaxation from zero; arrays, no proof needed) and keeps it
   only if `settledOn` accepts it;
4. accepts `σ` when some output function `f` has, for every output-kind cell `o`, a
   kept state with `obsAt w o s ≠ f x`.

`worldRefuted_sound : Realizes I w → worldRefuted I w = true → False`, and the leaf
`semOk` (= `detOk` + `worldRefuted` of `detWorld`) is sound for every partial
assignment it accepts (`semOk_sound`).

The tree format `T3` adds `sem` to the S2 nodes (`s3-search-tree/1`); S2 certificates
stay valid under `checkS2`.

**Theorem (`checkS3_sound`).** `checkS3 I b lemmas root = true → NoLayoutWithin I b`.
-/

namespace RedstoneFormal.Search.Core

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search

/-! ## Determined worlds -/

/-- The kind of a one-bit mask (air when the mask is not a single kind). -/
def maskKind (m : Nat) : Block :=
  match (List.range numKinds).find? (fun k => m == 2 ^ k) with
  | some k => kindOf k
  | none => .air

/-- The mask allows exactly one kind. -/
def decided (m : Nat) : Bool := (List.range numKinds).any (fun k => m == 2 ^ k)

theorem maskKind_of_testBit {m : Nat} {b : Block} (hd : decided m = true)
    (hb : m.testBit (kindIdx b) = true) : maskKind m = b := by
  unfold maskKind
  cases hf : (List.range numKinds).find? (fun k => m == 2 ^ k) with
  | none =>
    exfalso
    rw [List.find?_eq_none] at hf
    obtain ⟨k, hk, he⟩ := List.any_eq_true.1 hd
    exact hf k hk he
  | some k =>
    have he := List.find?_some hf
    simp only [beq_iff_eq] at he
    subst he
    rw [Nat.testBit_two_pow] at hb
    simp only [decide_eq_true_eq] at hb
    simp only
    rw [hb, kindOf_kindIdx]

theorem maskKind_undecided {m : Nat} (hd : decided m = false) : maskKind m = .air := by
  unfold maskKind
  cases hf : (List.range numKinds).find? (fun k => m == 2 ^ k) with
  | none => rfl
  | some k =>
    exfalso
    have he := List.find?_some hf
    have hk := List.mem_of_find?_eq_some hf
    have : decided m = true := List.any_eq_true.2 ⟨k, hk, he⟩
    rw [hd] at this; cases this

/-- The kinds of a partial assignment, one per box cell (index order). -/
def kindsArr (bx : Box) (d : Dom) : Array Block :=
  Array.ofFn (n := bx.size) fun i => maskKind (d (posOf bx.sy bx.sz i))

/-- A world stored as an array over the box (air outside). -/
def arrWorld (bx : Box) (ks : Array Block) : World :=
  fun p => if bx.contains p then ks.getD (cellIdx bx p) .air else .air

/-- The world a partial assignment determines (`detOk`). -/
def detWorld (bx : Box) (d : Dom) : World := arrWorld bx (kindsArr bx d)

theorem detWorld_apply {bx : Box} {d : Dom} {p : Pos} (h : bx.contains p = true) :
    detWorld bx d p = maskKind (d p) := by
  obtain ⟨hp, hlt⟩ := posOf_cellIdx h
  simp [detWorld, arrWorld, h, kindsArr, Array.getD_eq_getD_getElem?, hlt, hp]

theorem detWorld_out {bx : Box} {d : Dom} {p : Pos} (h : bx.contains p = false) :
    detWorld bx d p = .air := by
  simp [detWorld, arrWorld, h]

/--
The partial assignment determines the world: every box cell is one kind, or allows
air while the forced cells already reach the budget.
-/
def detOk (I : Instance) (b : Nat) (d : Dom) : Bool :=
  let F := forcedCount I d
  I.box.cells.all fun p => decided (d p) || ((d p).testBit (kindIdx .air) && decide (b ≤ F))

theorem filter_length_lt {α : Type} {l : List α} {f g : α → Bool}
    (h : ∀ a ∈ l, f a = true → g a = true) {q : α} (hq : q ∈ l) (hg : g q = true)
    (hf : f q = false) : (l.filter f).length < (l.filter g).length := by
  induction l with
  | nil => cases hq
  | cons a l ih =>
    have hle := filter_length_le (l := l) (f := f) (g := g) fun x hx => h x (List.mem_cons_of_mem _ hx)
    rcases List.mem_cons.1 hq with rfl | hq'
    · simp only [List.filter_cons, hf, hg, Bool.false_eq_true, ite_false, ite_true,
        List.length_cons]
      omega
    · have ih' := ih (fun x hx => h x (List.mem_cons_of_mem _ hx)) hq'
      by_cases hfa : f a = true
      · simp [hfa, h a (List.mem_cons_self ..) hfa]; omega
      · simp only [List.filter_cons, hfa, Bool.false_eq_true, ite_false]
        split <;> simp <;> omega

/-- **Determined worlds.** A realizing world within budget that extends `d` is `detWorld`. -/
theorem det_world {I : Instance} {b : Nat} {d : Dom} {w : World} (hreal : Realizes I w)
    (hb : blocks w I.box.cells ≤ b) (hext : Ext d w) (h : detOk I b d = true) :
    w = detWorld I.box d := by
  funext p
  cases hc : I.box.contains p with
  | false => rw [detWorld_out hc, hreal.1 p hc]
  | true =>
    rw [detWorld_apply hc]
    have hmem := Box.mem_cells_of_contains hc
    have hp := List.all_eq_true.1 h p hmem
    cases hdec : decided (d p) with
    | true => exact (maskKind_of_testBit hdec (hext p)).symm
    | false =>
      rw [maskKind_undecided hdec]
      simp only [hdec, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq] at hp
      obtain ⟨hair, hF⟩ := hp
      apply Classical.byContradiction
      intro hne
      have hlt : forcedCount I d < blocks w I.box.cells := by
        unfold forcedCount blocks
        refine filter_length_lt ?_ hmem (by simpa using hne) (by simp [hair])
        intro q _ hq
        simp only [Bool.not_eq_true'] at hq
        simp only [bne_iff_ne, ne_eq]
        intro ha
        have := hext q
        rw [ha] at this
        rw [this] at hq
        cases hq
      omega

/-! ## A candidate settled state (untrusted computation, checked by `settledOn`) -/

/-- A state stored as arrays over the box (unlit and level 0 outside). -/
def arrState (bx : Box) (lit : Array Bool) (lvl : Array Nat) : State :=
  ⟨fun p => if bx.contains p then lit[cellIdx bx p]! else false,
   fun p => if bx.contains p then lvl[cellIdx bx p]! else 0⟩

/-- Every gate's target output. -/
def gateArr (bx : Box) (w : World) (inp : Pos → Bool) (st : State) : Array Bool :=
  Array.ofFn (n := bx.size) fun i =>
    let p := posOf bx.sy bx.sz i
    match w p with
    | .switch _ => inp p
    | .torch a => !blockPowered w st (p.step a.dir)
    | .repeater d => repeaterInput w st p d
    | _ => false

/-- Every dust cell's target level. -/
def dustArr (bx : Box) (w : World) (st : State) : Array Nat :=
  Array.ofFn (n := bx.size) fun i =>
    let p := posOf bx.sy bx.sz i
    if (w p).isDust then dustTarget w st p else 0

/-- Jacobi dust relaxation with the gate outputs `lit` fixed. -/
def dustFix (bx : Box) (w : World) (lit : Array Bool) : Nat → Array Nat → Array Nat
  | 0, l => l
  | k + 1, l =>
    let l' := dustArr bx w (arrState bx lit l)
    if l' == l then l else dustFix bx w lit k l'

/-- Gate rounds: relax the dust from zero, then update every gate at once. -/
def simGates (bx : Box) (w : World) (inp : Pos → Bool) (df : Nat) : Nat → Array Bool → State
  | 0, lit => arrState bx lit (dustFix bx w lit df (Array.replicate bx.size 0))
  | k + 1, lit =>
    let lvl := dustFix bx w lit df (Array.replicate bx.size 0)
    let lit' := gateArr bx w inp (arrState bx lit lvl)
    if lit' == lit then arrState bx lit lvl else simGates bx w inp df k lit'

/-- A candidate settled state of `w` under the lever inputs `inp`. -/
def simulate (bx : Box) (w : World) (inp : Pos → Bool) : State :=
  simGates bx w inp (16 * bx.size + 1) (bx.size + 2) (Array.replicate bx.size false)

/-! ## Refuting a determined world -/

/-- Output kinds (`OutCell`): dust, torches, repeaters. -/
def outB : Block → Bool
  | .dust => true
  | .torch _ => true
  | .repeater _ => true
  | _ => false

def switchB : Block → Bool
  | .switch _ => true
  | _ => false

/-- The switches of `w` in the box, in box order. -/
def switches (bx : Box) (w : World) : List Pos := bx.cells.filter fun p => switchB (w p)

/-- Every list of length `m` with entries below `n`. -/
def tuples (n : Nat) : Nat → List (List Nat)
  | 0 => [[]]
  | m + 1 => (List.range n).flatMap fun k => (tuples n m).map (k :: ·)

/-- The value aligned with `p` in `L` (default `d`). -/
def lk {α : Type} : List Pos → List α → α → Pos → α
  | q :: qs, v :: vs, d, p => if q = p then v else lk qs vs d p
  | _, _, d, _ => d

/-- Every Boolean list of length `m`. -/
def boolVecs : Nat → List (List Bool)
  | 0 => [[]]
  | m + 1 => (boolVecs m).flatMap fun v => [false :: v, true :: v]

/-- A state hint of the certificate: the lit gates as a bit mask over cell indices,
and the dust levels in cell-index order of the dust cells. -/
abbrev Hint := Nat × List Nat

/-- The dust levels of a hint, spread over the box cells. -/
def hintLevels (bx : Box) (w : World) (ls : List Nat) : Array Nat := Id.run do
  let mut out : Array Nat := Array.mkEmpty bx.size
  let mut rest := ls
  for i in [0:bx.size] do
    if (w (posOf bx.sy bx.sz i)).isDust then
      out := out.push (rest.headD 0)
      rest := rest.tail
    else
      out := out.push 0
  return out

/-- The state a hint describes. -/
def hintState (bx : Box) (w : World) (h : Hint) : State :=
  arrState bx (Array.ofFn (n := bx.size) fun i => h.1.testBit i) (hintLevels bx w h.2)

/-- The candidate state for lever vector number `j`: the certificate's hint if it has
one, else `simulate`. Either way it is only used once `settledOn` accepts it. -/
def candidate (bx : Box) (w : World) (hints : List Hint) (j : Nat) (inp : Pos → Bool) : State :=
  match hints[j]? with
  | some h => hintState bx w h
  | none => simulate bx w inp

/-- For each lever vector `v` (aligned with `L`): the candidate state and whether it
is settled. One state per lever vector, shared by every bit map and case. -/
def levRes (I : Instance) (w : World) (L : List Pos) (hints : List Hint) :
    List (List Bool × State × Bool) :=
  (boolVecs L.length).zipIdx.map fun (v, j) =>
    let s := candidate I.box w hints j (lk L v false)
    (v, s, settledOn w s (lk L v false) I.box.cells)

/-- Under bit map `σ`, some case `x` has a settled candidate showing a value other
than `f` at `o`. -/
def missesAt (I : Instance) (w : World) (res : List (List Bool × State × Bool)) (σ : List Nat)
    (f : Nat → Bool) (o : Pos) : Bool :=
  (List.range (2 ^ I.n)).any fun x =>
    let v := σ.map fun k => x.testBit k
    res.any fun r => r.1 == v && r.2.2 && (obsAt w o r.2.1 != f x)

/-! ### No settled state

A dust-settled state is determined by its gate outputs (`dust_unique`), so the
settled states of a finite world are found by trying every gate assignment: relax
the dust from zero and check that the result is dust-settled and gate-stable. If
every gate assignment fails while the dust check passes, no settled state exists
(`noSettled_sound`) — e.g. a torch clock. -/

/-- The gate cells of the box (torches, repeaters, switches), in box order. -/
def gateCells (bx : Box) (w : World) : List Pos := bx.cells.filter fun p => isGate w p

/-- Every dust cell of the box is at its target level. -/
def dustOkOn (bx : Box) (w : World) (st : State) : Bool :=
  bx.cells.all fun p => !(w p).isDust || st.level p == dustTarget w st p

/-- Every gate of the box shows its target. -/
def gatesOkOn (bx : Box) (w : World) (inp : Pos → Bool) (st : State) : Bool :=
  (gateCells bx w).all fun p => st.lit p == gateTarget w inp st p

/-- The gates of `G` set to `g`, the dust relaxed from zero. -/
def gateState (bx : Box) (w : World) (G : List Pos) (g : List Bool) : State :=
  let lit := Array.ofFn (n := bx.size) fun i => lk G g false (posOf bx.sy bx.sz i)
  arrState bx lit (dustFix bx w lit (16 * bx.size + 1) (Array.replicate bx.size 0))

/-- No gate assignment gives a settled state (and the dust relaxation is exact). -/
def noSettled (bx : Box) (w : World) (inp : Pos → Bool) : Bool :=
  let G := gateCells bx w
  (boolVecs G.length).all fun g =>
    let t := gateState bx w G g
    dustOkOn bx w t && !gatesOkOn bx w inp t

/-- Under the bit map `σ`, some output function is shown on no output-kind cell, or
some input case has no settled state. -/
def sigmaRefuted (I : Instance) (w : World) (res : List (List Bool × State × Bool))
    (σ : List Nat) : Bool :=
  (I.outs.any fun f => I.box.cells.all fun o => !outB (w o) || missesAt I w res σ f o) ||
    (List.range (2 ^ I.n)).any fun x =>
      noSettled I.box w (lk (switches I.box w) (σ.map fun k => x.testBit k) false)

/-- **The world refutation**: wrong lever count, or every bit map refuted. -/
def worldRefuted (I : Instance) (w : World) (hints : List Hint) : Bool :=
  let L := switches I.box w
  L.length != I.n ||
    let res := levRes I w L hints
    (tuples I.n L.length).all (sigmaRefuted I w res)

/-- **The semantic leaf.** -/
def semOk (I : Instance) (b : Nat) (hints : List Hint) (d : Dom) : Bool :=
  let ks := kindsArr I.box d
  detOk I b d && worldRefuted I (arrWorld I.box ks) hints

section Sound

variable {I : Instance} {w : World}

theorem mem_tuples {n : Nat} : ∀ (l : List Nat), (∀ k ∈ l, k < n) → l ∈ tuples n l.length
  | [], _ => by simp [tuples]
  | k :: l, h => by
    simp only [tuples, List.length_cons, List.mem_flatMap, List.mem_range, List.mem_map]
    exact ⟨k, h k (List.mem_cons_self ..), l, mem_tuples l fun j hj => h j (List.mem_cons_of_mem _ hj), rfl⟩

theorem lk_map {α : Type} (g : Pos → α) (d : α) :
    ∀ {L : List Pos} {p : Pos}, p ∈ L → lk L (L.map g) d p = g p
  | [], _, hp => by cases hp
  | q :: qs, p, hp => by
    simp only [List.map_cons, lk]
    by_cases hq : q = p
    · simp [hq]
    · simp only [hq, ↓reduceIte]
      rcases List.mem_cons.1 hp with rfl | hp'
      · exact absurd rfl hq
      · exact lk_map g d hp'

theorem mem_boolVecs : ∀ (v : List Bool), v ∈ boolVecs v.length
  | [] => by simp [boolVecs]
  | b :: v => by
    simp only [boolVecs, List.length_cons, List.mem_flatMap]
    refine ⟨v, mem_boolVecs v, ?_⟩
    cases b <;> simp

theorem contains_of_mem_cells {bx : Box} {p : Pos} (h : p ∈ bx.cells) : bx.contains p = true := by
  obtain ⟨x, y, z⟩ := p
  simp only [Box.cells, List.mem_flatMap, List.mem_range, List.mem_map] at h
  obtain ⟨a, ha, b, hb, c, hc, he⟩ := h
  simp only [Pos.mk.injEq] at he
  obtain ⟨rfl, rfl, rfl⟩ := he
  simp [Box.contains]
  omega

theorem arrState_lit {bx : Box} {lit : Array Bool} {lvl : Array Nat} {p : Pos}
    (h : bx.contains p = true) (hl : lit.size = bx.size) :
    (arrState bx lit lvl).lit p = lit[cellIdx bx p]'(by have := (posOf_cellIdx h).2; omega) := by
  simp [arrState, h, getElem!_pos, (posOf_cellIdx h).2, hl]

/-- **No settled state.** -/
theorem noSettled_sound {bx : Box} {w : World} {inp : Pos → Bool} (hfin : FiniteWorld w bx.cells)
    (h : noSettled bx w inp = true) (s : State) (hs : Settled w s inp) : False := by
  have hmem : ∀ p, w p ≠ .air → p ∈ bx.cells := fun p hp =>
    Classical.byContradiction fun hc => hp (hfin p hc)
  have hgmem : ∀ p, isGate w p = true → p ∈ bx.cells := fun p hp => hmem p (by
    intro ha; simp [isGate, ha] at hp)
  let G := gateCells bx w
  have hg := List.all_eq_true.1 h (G.map s.lit) (by
    have := mem_boolVecs (G.map s.lit); rwa [List.length_map] at this)
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hg
  obtain ⟨hdust, hgates⟩ := hg
  let t := gateState bx w G (G.map s.lit)
  have hagree : GateAgree w t s := by
    intro p hp
    have hc : bx.contains p = true := contains_of_mem_cells (hgmem p hp)
    have hpG : p ∈ G := List.mem_filter.2 ⟨hgmem p hp, hp⟩
    obtain ⟨hpos, hlt⟩ := posOf_cellIdx hc
    simp only [t, gateState]
    rw [arrState_lit hc (by simp)]
    simp only [Array.getElem_ofFn, hpos]
    exact lk_map s.lit false hpG
  have htd : DustSettled w t := by
    intro p hp
    have := List.all_eq_true.1 hdust p (hmem p (by intro ha; rw [ha] at hp; cases hp))
    simp only [hp, Bool.not_true, Bool.false_or, beq_iff_eq] at this
    exact this
  have hsd := (settled_iff.1 hs)
  have hda := dust_unique hfin hagree htd hsd.2
  have : gatesOkOn bx w inp t = true := by
    apply List.all_eq_true.2
    intro p hp
    have hpg : isGate w p = true := (List.mem_filter.1 hp).2
    simp only [beq_iff_eq]
    rw [hagree p hpg, gateTarget_congr hagree hda hpg]
    exact hsd.1 p
  rw [this] at hgates
  cases hgates

theorem settled_congr_input {st : State} {i1 i2 : Pos → Bool}
    (h : ∀ p a, w p = .switch a → i1 p = i2 p) (hs : Settled w st i1) : Settled w st i2 := by
  intro p
  have hp := hs p
  unfold cellSettled at hp ⊢
  cases hw : w p with
  | switch a =>
    rw [hw] at hp
    simp only at hp ⊢
    rw [← h p a hw]; exact hp
  | _ => rw [hw] at hp <;> exact hp

theorem outB_of_outCell {o : Pos} (h : OutCell w o) : outB (w o) = true := by
  rcases h with h | ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] <;> rfl

theorem mem_switches {ls : List Pos} (hreal : Realizes I w) (hll : LeverList w ls) {p : Pos} :
    p ∈ switches I.box w ↔ p ∈ ls := by
  unfold switches
  rw [List.mem_filter]
  constructor
  · rintro ⟨-, hs⟩
    cases hw : w p with
    | switch a => exact hll.all p a hw
    | _ => rw [hw] at hs; cases hs
  · intro hp
    obtain ⟨a, ha⟩ := hll.switch p hp
    exact ⟨hreal.mem_cells (by simp [ha]), by rw [ha]; rfl⟩

/-- `Realizes` fixes the number of switches: `n`. -/
theorem switches_length {ls : List Pos} (hreal : Realizes I w) (hll : LeverList w ls)
    (hln : ls.Nodup) : (switches I.box w).length = ls.length := by
  have hnd : (switches I.box w).Nodup := (Box.cells_nodup _).filter _
  apply Nat.le_antisymm
  · exact hnd.length_le_of_subset fun p hp => (mem_switches hreal hll).1 hp
  · exact hln.length_le_of_subset fun p hp => (mem_switches hreal hll).2 hp

/-- **Soundness of the world refutation.** A realizing world is never refuted. -/
theorem worldRefuted_sound {hints : List Hint} (hreal : Realizes I w)
    (h : worldRefuted I w hints = true) : False := by
  have hfin := hreal.finite
  have hcopy := hreal
  obtain ⟨-, -, -, -, -, ls, enc, outs, hll, hln, hlen, henc, hex, hmap, hout⟩ := hcopy
  have hLlen := switches_length hreal hll hln
  rw [hlen] at hLlen
  simp only [worldRefuted, hLlen, bne_self_eq_false, Bool.false_or] at h
  have hk : ∀ p, ∃ k, p ∈ ls → k < I.n ∧ ∀ x, enc x p = x.testBit k := by
    intro p
    by_cases hp : p ∈ ls
    · obtain ⟨k, hk1, hk2⟩ := henc p hp
      exact ⟨k, fun _ => ⟨hk1, hk2⟩⟩
    · exact ⟨0, fun h => absurd h hp⟩
  let kf : Pos → Nat := fun p => Classical.choose (hk p)
  have hkf : ∀ p, p ∈ ls → kf p < I.n ∧ ∀ x, enc x p = x.testBit (kf p) :=
    fun p => Classical.choose_spec (hk p)
  have hσ : (switches I.box w).map kf ∈ tuples I.n I.n := by
    have := mem_tuples (n := I.n) ((switches I.box w).map kf) (by
      intro k hk
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hk
      exact (hkf p ((mem_switches hreal hll).1 hp)).1)
    rwa [List.length_map, hLlen] at this
  have hs := List.all_eq_true.1 h _ hσ
  simp only [sigmaRefuted, Bool.or_eq_true] at hs
  rcases hs.symm with hns | hs
  · simp only [List.any_eq_true, List.mem_range] at hns
    obtain ⟨x, -, hx⟩ := hns
    obtain ⟨s, hs⟩ := hex x
    refine noSettled_sound hfin hx s (settled_congr_input (fun p a hp => ?_) hs)
    have hpl : p ∈ ls := hll.all p a hp
    have hpL : p ∈ switches I.box w := (mem_switches hreal hll).2 hpl
    rw [List.map_map, lk_map _ _ hpL]
    exact (hkf p hpl).2 x
  simp only [List.any_eq_true, List.all_eq_true, Bool.or_eq_true,
    Bool.not_eq_true'] at hs
  obtain ⟨f, hf, hall⟩ := hs
  rw [← hmap] at hf
  obtain ⟨⟨o, f'⟩, hof, rfl⟩ := List.mem_map.1 hf
  obtain ⟨ho, himp⟩ := hout _ hof
  have homem : o ∈ I.box.cells := hreal.mem_cells (by
    rcases ho with h | ⟨_, h⟩ | ⟨_, h⟩ <;> simp [h])
  rcases hall o homem with hno | hmiss
  · rw [outB_of_outCell ho] at hno; cases hno
  simp only [missesAt, List.any_eq_true, List.mem_range, Bool.and_eq_true, beq_iff_eq,
    bne_iff_ne, ne_eq] at hmiss
  obtain ⟨x, -, r, hr, ⟨hv, hset⟩, hobs⟩ := hmiss
  simp only [levRes, List.mem_map] at hr
  obtain ⟨⟨v, j⟩, -, rfl⟩ := hr
  simp only at hv hset hobs
  subst hv
  have hst := settled_of_settledOn hfin hset
  refine hobs ((himp x).2 _ (settled_congr_input (fun p a hp => ?_) hst))
  have hpl : p ∈ ls := hll.all p a hp
  have hpL : p ∈ switches I.box w := (mem_switches hreal hll).2 hpl
  rw [List.map_map, lk_map _ _ hpL]
  exact ((hkf p hpl).2 x).symm

/-- **Soundness of the semantic leaf.** -/
theorem semOk_sound {b : Nat} {hints : List Hint} {d : Dom} (hreal : Realizes I w) (hb : blocks w I.box.cells ≤ b)
    (hext : Ext d w) (h : semOk I b hints d = true) : False := by
  simp only [semOk, Bool.and_eq_true] at h
  have hw := det_world hreal hb hext h.1
  have h2 : worldRefuted I (detWorld I.box d) hints = true := h.2
  subst hw
  exact worldRefuted_sound hreal h2

end Sound

/-! ## Trees with semantic leaves -/

/-- The instance part of the quota leaf (`N`, the wire quota), computed once. -/
def quotaPre (I : Instance) (fuel : Nat) : Nat × Nat :=
  let N := minGatesUpTo I.n (outMasks I) 0 fuel
  (N, wireQuota I.n (outMasks I) N)

/-- `quotaOk` with its instance part precomputed. -/
def quotaFast (I : Instance) (b : Nat) (pre : Nat × Nat) (d : Dom) : Bool :=
  decide (1 ≤ I.n) &&
    decide (b < quotaVal I d I.n pre.1 (max 1 pre.1) pre.2) &&
    decide (b < quotaVal I d I.n (pre.1 + 1) (pre.1 + 1) 0)

theorem quotaFast_eq (I : Instance) (b fuel : Nat) (d : Dom) :
    quotaFast I b (quotaPre I fuel) d = quotaOk I b fuel d := rfl

/-- The fuel the quota precomputation of `checkS3` uses (the driver's). -/
def quotaFuel : Nat := 6

inductive T3 where
  | leaf (t : Tree)
  | quota (fuel : Nat)
  /-- The semantic leaf `semOk`, with the certificate's state hints. -/
  | sem (hints : List Hint)
  | fix (t : T3)
  | split (p : Pos) (m : Nat) (yes no : T3)
  | ref (i : Nat)
  /-- The box mirror of the current assignment lies inside lemma `i` (`SearchMirror.lean`). -/
  | mref (i : Nat)
  deriving Repr, Inhabited

/-- The checker for one tree (as `checkT`, plus `sem` and `mref`). -/
def checkT3 (qp : Nat × Nat × Nat) (L : Array (List Nat)) (I : Instance) (b : Nat) :
    List Nat → T3 → Bool
  | a, .leaf t => checkL props I b a t
  | a, .quota fuel =>
    if fuel == qp.1 then quotaFast I b qp.2 (toDom I.box a) else quotaOk I b fuel (toDom I.box a)
  | a, .sem hints => semOk I b hints (toDom I.box a)
  | a, .fix t =>
    let r := propagate I.box.sx I.box.sy I.box.sz a (fixFuel a.length)
    r.1 || checkT3 qp L I b r.2 t
  | a, .split p m yes no =>
    I.box.contains p &&
      (checkT3 qp L I b (narrow a (cellIdx I.box p) m) yes &&
        checkT3 qp L I b (narrow a (cellIdx I.box p) (allKinds ^^^ m)) no)
  | a, .ref i =>
    match L[i]? with
    | some c => subL a c
    | none => false
  | a, .mref i =>
    match L[i]? with
    | some c => subL (mirrorList I.box a) c
    | none => false

/-- Check the lemmas in order; each may refer to the earlier ones. -/
def runLemmas3 (qp : Nat × Nat × Nat) (I : Instance) (b : Nat) : Array (List Nat) → List (List Nat × T3) → Option (Array (List Nat))
  | acc, [] => some acc
  | acc, (c, t) :: rest =>
    if c.length == I.box.size && checkT3 qp acc I b c t then runLemmas3 qp I b (acc.push c) rest else none

/-- **The S3 checker**: the lemmas, then the root tree from `baseList`. -/
def checkS3 (I : Instance) (b : Nat) (lemmas : List (List Nat × T3)) (root : T3) : Bool :=
  let qp := (quotaFuel, quotaPre I quotaFuel)
  match runLemmas3 qp I b #[] lemmas with
  | some acc => checkT3 qp acc I b (baseList I.box) root
  | none => false

/-- Number of nodes. -/
def T3.size : T3 → Nat
  | .leaf t => t.size
  | .fix t => t.size + 1
  | .split _ _ yes no => yes.size + no.size + 1
  | _ => 1

section Sound3

variable {I : Instance} {b : Nat}

theorem checkT3_sound {qp : Nat × Nat × Nat} (hqp : qp.2 = quotaPre I qp.1) {L : Array (List Nat)} (hL : ∀ (i : Nat) c, L[i]? = some c → Refuted I b c)
    {w : World} (hreal : Realizes I w) (hb : blocks w I.box.cells ≤ b) :
    ∀ (t : T3) (a : List Nat), checkT3 qp L I b a t = true → ExtA I.box a w →
      a.length = I.box.size → False := by
  intro t
  induction t with
  | leaf t =>
    intro a h hext hlen
    exact checkL_sound hreal hb t a h hext hlen
  | quota fuel =>
    intro a h hext hlen
    simp only [checkT3] at h
    split at h
    · rename_i hf
      simp only [beq_iff_eq] at hf
      rw [hqp, ← hf, quotaFast_eq] at h
      have := quota_sound hreal (ext_toDom hreal hext hlen) h
      omega
    · have := quota_sound hreal (ext_toDom hreal hext hlen) h
      omega
  | sem hints =>
    intro a h hext hlen
    exact semOk_sound hreal hb (ext_toDom hreal hext hlen) h
  | fix t ih =>
    intro a h hext hlen
    obtain ⟨hd, he, hl⟩ := propagate_sound hreal hext hlen (fixFuel a.length)
    simp only [checkT3, hd, Bool.false_or] at h
    exact ih _ h he hl
  | split p m yes no ihy ihn =>
    intro a h hext hlen
    simp only [checkT3, Bool.and_eq_true] at h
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
    simp only [checkT3] at h
    cases hc : L[i]? with
    | none => rw [hc] at h; cases h
    | some c =>
      rw [hc] at h
      exact hL i c hc w hreal hb (hext.sub h)
  | mref i =>
    intro a h hext hlen
    simp only [checkT3] at h
    cases hc : L[i]? with
    | none => rw [hc] at h; cases h
    | some c =>
      rw [hc] at h
      exact hL i c hc _ (realizes_mirror hreal) (by rw [blocks_mirror]; exact hb)
        ((hext.mirror hlen).sub h)

theorem runLemmas3_sound {qp : Nat × Nat × Nat} (hqp : qp.2 = quotaPre I qp.1) :
    ∀ (lemmas : List (List Nat × T3)) (acc out : Array (List Nat)),
    (∀ (i : Nat) c, acc[i]? = some c → Refuted I b c) → runLemmas3 qp I b acc lemmas = some out →
    ∀ (i : Nat) c, out[i]? = some c → Refuted I b c := by
  intro lemmas
  induction lemmas with
  | nil =>
    intro acc out hacc h
    simp only [runLemmas3, Option.some.injEq] at h
    subst h; exact hacc
  | cons lt rest ih =>
    obtain ⟨c, t⟩ := lt
    intro acc out hacc h
    simp only [runLemmas3] at h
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
        exact checkT3_sound hqp hacc hreal hb t c hok.2 hext hok.1
      · exact hacc i c' hi
    · cases h

/--
**Soundness of the S3 checker.** Accepted lemmas and root tree (with semantic leaves)
for instance `I` and budget `b` show that no layout realizing `I` has at most `b`
blocks.
-/
theorem checkS3_sound {lemmas : List (List Nat × T3)} {root : T3}
    (h : checkS3 I b lemmas root = true) : NoLayoutWithin I b := by
  rintro ⟨w, hreal, hb⟩
  unfold checkS3 at h
  simp only at h
  split at h
  · rename_i out hrun
    have hout := runLemmas3_sound rfl lemmas #[] out (fun i c hi => by simp at hi) hrun
    exact checkT3_sound rfl hout hreal hb root _ h extA_base (by simp [baseList])
  · cases h

end Sound3

/-! ## Examples (kernel evaluation) -/

/-- Inverter 1x3x2, a complete assignment without a torch (cells `(0, y, z)` in index
order): a solid with a floor lever on it, a solid with dust on it, two air cells. The
dust shows the lever, not its negation. -/
def copy132 : List Nat := [2, 2 ^ 12, 2, 4, 1, 1]

/-- The semantic leaf refutes it (the dust shows `a`, the instance wants `¬a`). -/
theorem copy132_sem : semOk inverter132 4 [] (toDom inverter132.box copy132) = true := by
  decide +kernel

/-- As a lemma cited by `ref`. -/
theorem copy132_lemma : runLemmas3 (quotaFuel, quotaPre inverter132 quotaFuel) inverter132 4 #[] [(copy132, .sem [])] = some #[copy132] := by
  decide +kernel

/-- The inverter in a 2x1x1 box. -/
def inverter211 : Instance := ⟨⟨2, 1, 1⟩, 1, [fun x => !x.testBit 0]⟩

/-- Lemma 0: east cell air leaves no support for a lever (`levers`). Lemma 1, the
west cell air, is its mirror image (`mref 0`). -/
theorem inverter211_mref :
    runLemmas3 (quotaFuel, quotaPre inverter211 quotaFuel) inverter211 5 #[]
      [([allKinds, airMask], .fix (.leaf .levers)), ([airMask, allKinds], .mref 0)] =
      some #[[allKinds, airMask], [airMask, allKinds]] := by
  decide +kernel

/-- A torch clock in a 1x2x4 box: a wall torch at `(0,0,2)` on the solid `(0,1,2)`
powers the solid `(0,0,3)` above it, which powers the dust `(0,1,3)`, which powers
the torch's own block. The open world of XOR2 2x6x4 at budget 9 contains it. -/
def clock124 : World := fun p =>
  if p = ⟨0, 0, 2⟩ then .torch (.wall .north)
  else if p = ⟨0, 1, 2⟩ ∨ p = ⟨0, 0, 3⟩ then .solid
  else if p = ⟨0, 1, 3⟩ then .dust
  else .air

/-- It has no settled state (checked by the kernel; `noSettled_sound` turns this into
`¬ Settled`). -/
theorem clock124_noSettled : noSettled ⟨1, 2, 4⟩ clock124 (fun _ => false) = true := by
  decide +kernel

end RedstoneFormal.Search.Core
