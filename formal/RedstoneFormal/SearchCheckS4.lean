import RedstoneFormal.SearchCheckS3

/-!
# Track S4: closed components of a partial assignment

S3's semantic leaf only fires once the whole world is determined. XOR2 2x6x4 then
needs more than 10⁸ nodes at budget 9: every placement of the remaining blocks is
enumerated, although most of the box cannot affect the levers and the output.

**Links.** In a world, two non-air cells are *linked* when they share a face, or
when both are dust and one is a diagonal stair neighbour of the other (one
horizontal step and one vertical step, `diagOf`). A set `k` of cells is **closed**
(`Closed`) when every link from a non-air cell of `k` stays in `k`.

**Locality (`cellSettled_restrict`).** For a closed `k` and a cell of `k`, being
settled reads the world only at cells of `k` and at air: it is the same in `w`
and in `restrictB w k` (air outside `k`). Every rule of `Physics.lean` reads the
cell, its face neighbours, the neighbours of a solid face neighbour, and the dust
diagonal stairs; a read outside `k` sees air, or a block of which only
`isDust` is asked and which is not dust. The complement of a closed set is closed
(`closed_compl`), so states can be cut along `k` and merged (`mergeB`,
`cellSettled_mergeB_in`/`_out`).

**Dependence (`indep_of_closed`).** If the output cell of `f` lies in a closed set
and no lever inside reads bit `j` differently in cases `x` and `y`, then
`f x = f y`. So the side of a closed set holding the output holds a lever for
every bit `f` depends on (`depCount_le`).

**The leaf (`compOk`).** The certificate names a cell set `K` (a bit mask over cell
indices). The checker verifies that `K` is closed in every extension (`closedOk`:
every cell of `K` decided and not air, face neighbours in `K` or forced air, dust
diagonal neighbours in `K` or without dust). With `m` the switches inside `K`, it
accepts when

* **cut**: some output depends on more than `m` and more than `n − m` bits, or
* **sim**: `n ≤ m`, every output depends on some bit, and the world restricted to
  `K` (`kWorld`) is refuted by S3's `worldRefuted`.

Neither needs the budget or a determined world. `compOk_sound` proves the leaf.
`checkS4` adds it to the S3 trees (`s4-search-tree/1`), `checkS4_sound`.
-/

namespace RedstoneFormal.Search.Core

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search

/-! ## Closed sets and restriction -/

/-- The diagonal stair neighbours: one horizontal step and one vertical step. -/
def diagOf (p : Pos) : List Pos :=
  Dir4.all.flatMap fun d => [(p.step4 d).step .up, (p.step4 d).step .down]

/-- `k` is closed in `w`: from a non-air cell of `k`, every non-air face neighbour
and, from dust, every dust diagonal neighbour is in `k`. -/
def Closed (w : World) (k : Pos → Bool) : Prop :=
  ∀ p, k p = true → w p ≠ .air →
    (∀ e : Dir6, w (p.step e) ≠ .air → k (p.step e) = true) ∧
    ((w p).isDust = true → ∀ q ∈ diagOf p, (w q).isDust = true → k q = true)

/-- `w` with air outside `k`. -/
def restrictB (w : World) (k : Pos → Bool) : World := fun q => if k q then w q else .air

theorem step_opposite (p : Pos) (e : Dir6) : (p.step e).step e.opposite = p := by
  obtain ⟨x, y, z⟩ := p
  cases e <;> simp [Pos.step, Dir6.opposite]

theorem mem_diagOf_symm {p q : Pos} (h : q ∈ diagOf p) : p ∈ diagOf q := by
  simp only [diagOf, Dir4.all, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at h ⊢
  obtain ⟨x, y, z⟩ := p
  rcases h with (h | h) | (h | h) | (h | h) | h | h <;> subst h <;>
    simp [Pos.step4, Pos.step, Dir4.toDir6]

theorem isDust_ne_air {b : Block} (h : b.isDust = true) : b ≠ .air := by
  rintro rfl; cases h

theorem isSolid_ne_air {b : Block} (h : b.isSolid = true) : b ≠ .air := by
  rintro rfl; cases h

section Restrict

variable {w : World} {k : Pos → Bool} (hk : Closed w k)
include hk

theorem rb_in {p : Pos} (hp : k p = true) : restrictB w k p = w p := by
  simp [restrictB, hp]

/-- From a non-air cell of a closed set, the restriction agrees on every face neighbour. -/
theorem rb_face {p : Pos} (hp : k p = true) (hne : w p ≠ .air) (e : Dir6) :
    restrictB w k (p.step e) = w (p.step e) := by
  unfold restrictB
  cases hq : k (p.step e) with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ite_false]
    apply Eq.symm
    apply Classical.byContradiction
    intro hn
    rw [(hk p hp hne).1 e hn] at hq
    cases hq

theorem k_face {p : Pos} (hp : k p = true) (hne : w p ≠ .air) {e : Dir6}
    (hq : w (p.step e) ≠ .air) : k (p.step e) = true :=
  (hk p hp hne).1 e hq

/-- From dust of a closed set, the restriction agrees on `isDust` at every diagonal neighbour. -/
theorem rb_diag {p : Pos} (hp : k p = true) (hd : (w p).isDust = true) {q : Pos}
    (hq : q ∈ diagOf p) : (restrictB w k q).isDust = (w q).isDust := by
  unfold restrictB
  cases hkq : k q with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ite_false]
    cases hwq : (w q).isDust with
    | false => rfl
    | true =>
      rw [(hk p hp (isDust_ne_air hd)).2 hd q hq hwq] at hkq
      cases hkq

theorem conn_rb {c : Pos} (hc : restrictB w k c = w c) (hck : (w c).isDust = true → k c = true)
    (d : Dir4) : conn (restrictB w k) c d = conn w c d := by
  unfold conn
  simp only
  rw [hc]
  cases hd : (w c).isDust with
  | false => simp
  | true =>
    have hkc := hck hd
    have hne := isDust_ne_air hd
    have hn : ∀ e, restrictB w k (c.step e) = w (c.step e) := rb_face hk hkc hne
    have h1 : (c.step4 d).step .up ∈ diagOf c := by
      cases d <;> simp [diagOf, Dir4.all]
    have h2 : (c.step4 d).step .down ∈ diagOf c := by
      cases d <;> simp [diagOf, Dir4.all]
    simp only [Pos.step4] at h1 h2 ⊢
    rw [hn, hn, rb_diag hk hkc hd h1, rb_diag hk hkc hd h2]

theorem points_rb {c : Pos} (hc : restrictB w k c = w c) (hck : (w c).isDust = true → k c = true)
    (d : Dir4) : points (restrictB w k) c d = points w c d := by
  unfold points
  have hp : d.perp.all (fun p => !conn (restrictB w k) c p) = d.perp.all (fun p => !conn w c p) := by
    congr 1; funext p; rw [conn_rb hk hc hck p]
  rw [hc, conn_rb hk hc hck d, hp]

theorem strong_rb {x : Pos} (hx : restrictB w k x = w x) (hs : (w x).isSolid = true → k x = true)
    (st : State) : strongPowered (restrictB w k) st x = strongPowered w st x := by
  unfold strongPowered
  rw [hx]
  cases hsol : (w x).isSolid with
  | false => simp
  | true =>
    have hn : ∀ e, restrictB w k (x.step e) = w (x.step e) := rb_face hk (hs hsol) (isSolid_ne_air hsol)
    simp only [Pos.step4, hn]

theorem dustP_rb {x : Pos} (hx : restrictB w k x = w x) (hs : (w x).isSolid = true → k x = true)
    (st : State) : dustPowered (restrictB w k) st x = dustPowered w st x := by
  unfold dustPowered
  rw [hx]
  cases hsol : (w x).isSolid with
  | false => simp
  | true =>
    have hkx := hs hsol
    have hne := isSolid_ne_air hsol
    have hn : ∀ e, restrictB w k (x.step e) = w (x.step e) := rb_face hk hkx hne
    have hpts : ∀ d : Dir4, points (restrictB w k) (x.step4 d) d.opposite = points w (x.step4 d) d.opposite :=
      fun d => points_rb hk (hn _) (fun hdd => k_face hk hkx hne (isDust_ne_air hdd)) _
    simp only [hpts]
    simp only [Pos.step4, hn]

theorem blockP_rb {x : Pos} (hx : restrictB w k x = w x) (hs : (w x).isSolid = true → k x = true)
    (st : State) : blockPowered (restrictB w k) st x = blockPowered w st x := by
  unfold blockPowered
  rw [strong_rb hk hx hs, dustP_rb hk hx hs]

/-- Neighbour facts of a non-air cell of a closed set. -/
theorem nb_rb {p : Pos} (hp : k p = true) (hne : w p ≠ .air) (e : Dir6) :
    restrictB w k (p.step e) = w (p.step e) ∧ ((w (p.step e)).isSolid = true → k (p.step e) = true) :=
  ⟨rb_face hk hp hne e, fun hs => k_face hk hp hne (isSolid_ne_air hs)⟩

theorem drives_rb {c : Pos} (hc : k c = true) (hne : w c ≠ .air) (st : State) (e : Dir6) :
    drivesDust (restrictB w k) st c e = drivesDust w st c e := by
  obtain ⟨h1, h2⟩ := nb_rb hk hc hne e
  unfold drivesDust
  simp only
  rw [h1]
  split
  · rfl
  · rfl
  · rfl
  · rename_i heq
    exact strong_rb hk h1 h2 st
  · rfl

theorem dustNeighbors_rb {c : Pos} (hc : k c = true) (hd : (w c).isDust = true) :
    dustNeighbors (restrictB w k) c = dustNeighbors w c := by
  have hne := isDust_ne_air hd
  have hn : ∀ e, restrictB w k (c.step e) = w (c.step e) := rb_face hk hc hne
  unfold dustNeighbors
  simp only [Pos.step4, hn]
  apply List.filter_congr
  intro q hq
  simp only [List.mem_flatMap] at hq
  obtain ⟨d, _, hq⟩ := hq
  simp only [List.mem_cons] at hq
  rcases hq with rfl | hq
  · simp only [Pos.step4, hn]
  · have hu : (c.step4 d).step .up ∈ diagOf c := by cases d <;> simp [diagOf, Dir4.all]
    have hdn : (c.step4 d).step .down ∈ diagOf c := by cases d <;> simp [diagOf, Dir4.all]
    simp only [Pos.step4] at hu hdn
    split at hq
    · split at hq
      · simp at hq
      · simp only [List.mem_singleton] at hq; subst hq; rw [rb_diag hk hc hd hu]
    · simp only [List.mem_singleton] at hq; subst hq; rw [rb_diag hk hc hd hdn]

theorem dustTarget_rb {c : Pos} (hc : k c = true) (hd : (w c).isDust = true) (st : State) :
    dustTarget (restrictB w k) st c = dustTarget w st c := by
  have hne := isDust_ne_air hd
  have h1 : Dir6.all.any (drivesDust (restrictB w k) st c) = Dir6.all.any (drivesDust w st c) :=
    any_congr' (fun e _ => drives_rb hk hc hne st e)
  unfold dustTarget
  rw [h1, dustNeighbors_rb hk hc hd]

theorem repIn_rb {r : Pos} (hr : k r = true) (hne : w r ≠ .air) (st : State) (d : Dir4) :
    repeaterInput (restrictB w k) st r d = repeaterInput w st r d := by
  obtain ⟨h1, h2⟩ := nb_rb hk hr hne d.toDir6
  unfold repeaterInput
  simp only [Pos.step4]
  rw [h1]
  split
  · rfl
  · rfl
  · rfl
  · rfl
  · exact blockP_rb hk h1 h2 st
  · rfl

/-- **Locality on a closed set.** A cell of a closed set is settled in `w` iff it is
settled in the world restricted to the set. -/
theorem cellSettled_restrict {p : Pos} (hp : k p = true) (st : State) (i : Pos → Bool) :
    cellSettled w st i p = cellSettled (restrictB w k) st i p := by
  by_cases hne : w p = .air
  · have : restrictB w k p = .air := by rw [rb_in hk hp, hne]
    simp [cellSettled, hne, this]
  · unfold cellSettled
    rw [rb_in hk hp]
    split
    · rfl
    · rename_i a _
      obtain ⟨h1, h2⟩ := nb_rb hk hp hne a.dir
      rw [blockP_rb hk h1 h2]
    · rename_i d _
      rw [repIn_rb hk hp hne]
    · rename_i heq
      rw [dustTarget_rb hk hp (by rw [heq]; rfl)]
    · rfl

end Restrict

/-- The complement of a closed set is closed. -/
theorem closed_compl {w : World} {k : Pos → Bool} (hk : Closed w k) : Closed w (fun p => !k p) := by
  intro p hp hne
  simp only [Bool.not_eq_true'] at hp
  refine ⟨fun e he => ?_, fun hd q hq hqd => ?_⟩
  · simp only [Bool.not_eq_true']
    cases hq : k (p.step e) with
    | false => rfl
    | true =>
      have := (hk _ hq he).1 e.opposite (by rw [step_opposite]; exact hne)
      rw [step_opposite, hp] at this
      cases this
  · simp only [Bool.not_eq_true']
    cases hkq : k q with
    | false => rfl
    | true =>
      have := (hk q hkq (isDust_ne_air hqd)).2 hqd p (mem_diagOf_symm hq) hd
      rw [hp] at this
      cases this

/-! ## Cutting and merging states -/

/-- `a` on `k`, `b` elsewhere. -/
def mergeB (k : Pos → Bool) (a b : State) : State :=
  ⟨fun q => if k q then a.lit q else b.lit q, fun q => if k q then a.level q else b.level q⟩

theorem cellSettled_input {w : World} {st : State} {i j : Pos → Bool} {p : Pos}
    (h : ∀ a, w p = .switch a → i p = j p) : cellSettled w st i p = cellSettled w st j p := by
  unfold cellSettled
  split
  · rename_i a heq; rw [h a heq]
  · rfl
  · rfl
  · rfl
  · rfl

theorem gate_in {w : World} {k : Pos → Bool} {q : Pos} (h : isGate (restrictB w k) q = true) :
    k q = true := by
  unfold isGate restrictB at h
  cases hq : k q with
  | true => rfl
  | false => simp [hq] at h

theorem dust_in {w : World} {k : Pos → Bool} {q : Pos} (h : (restrictB w k q).isDust = true) :
    k q = true := by
  unfold restrictB at h
  cases hq : k q with
  | true => rfl
  | false => simp [hq, Block.isDust] at h

/-- On a cell of the closed set the merged state is settled iff the first state is. -/
theorem cellSettled_mergeB_in {w : World} {k : Pos → Bool} (hk : Closed w k) {p : Pos}
    (hp : k p = true) (a b : State) (i : Pos → Bool) :
    cellSettled w (mergeB k a b) i p = cellSettled w a i p := by
  rw [cellSettled_restrict hk hp, cellSettled_restrict hk hp]
  apply cellSettled_congr_state
  · intro q hq; simp [mergeB, gate_in hq]
  · intro q hq; simp [mergeB, dust_in hq]
  · rfl

/-- Off the closed set the merged state is settled iff the second state is. -/
theorem cellSettled_mergeB_out {w : World} {k : Pos → Bool} (hk : Closed w k) {p : Pos}
    (hp : k p = false) (a b : State) (i : Pos → Bool) :
    cellSettled w (mergeB k a b) i p = cellSettled w b i p := by
  have hc := closed_compl hk
  have hp' : (fun p => !k p) p = true := by simp [hp]
  rw [cellSettled_restrict hc hp', cellSettled_restrict hc hp']
  apply cellSettled_congr_state
  · intro q hq
    have := gate_in hq
    simp only [Bool.not_eq_true'] at this
    simp [mergeB, this]
  · intro q hq
    have := dust_in hq
    simp only [Bool.not_eq_true'] at this
    simp [mergeB, this]
  · rfl

/-- **Dependence through a closed set.** The output cell `o` of `f` lies in a closed
set, and every switch inside reads the same in cases `x` and `y`: then `f x = f y`. -/
theorem indep_of_closed {X : Type} {w : World} {k : Pos → Bool} (hk : Closed w k)
    {enc : X → Pos → Bool} {o : Pos} (ho : k o = true) {f : X → Bool}
    (himp : ImplementsAll w enc (obsAt w o) f) {x y : X}
    (hsw : ∀ p a, w p = .switch a → k p = true → enc x p = enc y p) : f x = f y := by
  obtain ⟨⟨s, hs⟩, -⟩ := himp x
  obtain ⟨⟨s2, hs2⟩, hall⟩ := himp y
  have hm : Settled w (mergeB k s s2) (enc y) := by
    intro p
    cases hp : k p with
    | true =>
      rw [cellSettled_mergeB_in hk hp,
        cellSettled_input (j := enc x) (fun a ha => (hsw p a ha hp).symm)]
      exact hs p
    | false =>
      rw [cellSettled_mergeB_out hk hp]
      exact hs2 p
  have h1 := hall _ hm
  have h2 := (himp x).2 s hs
  rw [← h1, ← h2]
  simp [obsAt, mergeB, ho]

/-! ## Counting the levers on one side -/

/-- The bits `j < n` that `f` depends on (on the cases below `2 ^ n`). -/
def depBits (n : Nat) (f : Nat → Bool) : List Nat :=
  (List.range n).filter fun j => (List.range (2 ^ n)).any fun x => f x != f (x ^^^ 2 ^ j)

def depCount (n : Nat) (f : Nat → Bool) : Nat := (depBits n f).length

theorem nodup_map_of_inj {α β : Type} {f : α → β} :
    ∀ {l : List α}, l.Nodup → (∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) → (l.map f).Nodup
  | [], _, _ => List.nodup_nil
  | a :: l, hn, hi => by
    rw [List.nodup_cons] at hn
    rw [List.map_cons, List.nodup_cons]
    refine ⟨fun hm => ?_, nodup_map_of_inj hn.2 fun x hx y hy => hi x (List.mem_cons_of_mem _ hx) y
      (List.mem_cons_of_mem _ hy)⟩
    obtain ⟨b, hb, he⟩ := List.mem_map.1 hm
    exact hn.1 (hi b (List.mem_cons_of_mem _ hb) a (List.mem_cons_self ..) he ▸ hb)

theorem length_filter_add_not {α : Type} (p : α → Bool) :
    ∀ (l : List α), (l.filter p).length + (l.filter fun a => !p a).length = l.length
  | [] => rfl
  | a :: l => by
    have := length_filter_add_not p l
    cases h : p a <;> simp [List.filter_cons, h] <;> omega

theorem testBit_xor_pow {x j i : Nat} (h : i ≠ j) : (x ^^^ 2 ^ j).testBit i = x.testBit i := by
  simp [Nat.testBit_xor, Nat.testBit_two_pow, Ne.symm h]

/-- **The side of a closed set that holds an output holds a lever for every bit the
output depends on.** -/
theorem depCount_le {w : World} {k : Pos → Bool} (hk : Closed w k) {n : Nat} {ls : List Pos}
    {enc : Nat → Pos → Bool} (hll : LeverList w ls) (henc : LeverBits n ls enc) {o : Pos}
    (ho : k o = true) {f : Nat → Bool} (himp : ImplementsAll w enc (obsAt w o) f) :
    depCount n f ≤ (ls.filter k).length := by
  have hwit : ∀ j, ∃ ℓ, j ∈ depBits n f → ℓ ∈ ls ∧ k ℓ = true ∧ ∀ x, enc x ℓ = x.testBit j := by
    intro j
    by_cases hj : j ∈ depBits n f
    · apply Classical.byContradiction
      intro hno
      simp only [not_exists] at hno
      simp only [depBits, List.mem_filter, List.mem_range, List.any_eq_true, bne_iff_ne,
        ne_eq] at hj
      obtain ⟨-, x, -, hx⟩ := hj
      apply hx
      apply indep_of_closed hk ho himp
      intro p a hp hkp
      have hpl : p ∈ ls := hll.all p a hp
      obtain ⟨kp, -, hkp'⟩ := henc p hpl
      by_cases hkj : kp = j
      · subst hkj
        exact absurd (fun _ => ⟨hpl, hkp, hkp'⟩) (hno p)
      · rw [hkp', hkp', testBit_xor_pow hkj]
    · exact ⟨o, fun h => absurd h hj⟩
  let ℓ : Nat → Pos := fun j => Classical.choose (hwit j)
  have hℓ : ∀ j ∈ depBits n f, ℓ j ∈ ls ∧ k (ℓ j) = true ∧ ∀ x, enc x (ℓ j) = x.testBit j :=
    fun j hj => Classical.choose_spec (hwit j) hj
  have hnd : ((depBits n f).map ℓ).Nodup := by
    apply nodup_map_of_inj (List.nodup_range.filter _)
    intro a ha b hb he
    have h1 := (hℓ a ha).2.2 (2 ^ a)
    have h2 := (hℓ b hb).2.2 (2 ^ a)
    rw [he, h2] at h1
    simp [Nat.testBit_two_pow] at h1
    omega
  have hsub : (depBits n f).map ℓ ⊆ ls.filter k := by
    intro p hp
    obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
    exact List.mem_filter.2 ⟨(hℓ j hj).1, (hℓ j hj).2.1⟩
  have := hnd.length_le_of_subset hsub
  rwa [List.length_map] at this

/-! ## World refutation from the facts it reads -/

theorem mem_switches_of {I : Instance} {v : World} (hfin : FiniteWorld v I.box.cells)
    {ls : List Pos} (hll : LeverList v ls) {p : Pos} : p ∈ switches I.box v ↔ p ∈ ls := by
  unfold switches
  rw [List.mem_filter]
  constructor
  · rintro ⟨-, hs⟩
    cases hw : v p with
    | switch a => exact hll.all p a hw
    | _ => rw [hw] at hs; cases hs
  · intro hp
    obtain ⟨a, ha⟩ := hll.switch p hp
    refine ⟨Classical.byContradiction fun hc => ?_, by rw [ha]; rfl⟩
    have := hfin p hc
    rw [ha] at this; cases this

theorem switches_length_of {I : Instance} {v : World} (hfin : FiniteWorld v I.box.cells)
    {ls : List Pos} (hll : LeverList v ls) (hln : ls.Nodup) :
    (switches I.box v).length = ls.length := by
  have hnd : (switches I.box v).Nodup := (Box.cells_nodup _).filter _
  apply Nat.le_antisymm
  · exact hnd.length_le_of_subset fun p hp => (mem_switches_of hfin hll).1 hp
  · exact hln.length_le_of_subset fun p hp => (mem_switches_of hfin hll).2 hp

/-- **Soundness of the world refutation**, from exactly the facts it reads (no
`Staged`, attachment or support): finite, the levers, a settled state for every
case, and the outputs shown in every settled state. -/
theorem worldRefuted_sound_of {I : Instance} {v : World} {hints : List Hint}
    (hfin : FiniteWorld v I.box.cells) {ls : List Pos} {enc : Nat → Pos → Bool}
    {outs : List (Pos × (Nat → Bool))} (hll : LeverList v ls) (hln : ls.Nodup)
    (hlen : ls.length = I.n) (henc : LeverBits I.n ls enc) (hex : ∀ x, ∃ s, Settled v s (enc x))
    (hmap : outs.map Prod.snd = I.outs)
    (hout : ∀ of ∈ outs, OutCell v of.1 ∧ ImplementsAll v enc (obsAt v of.1) of.2)
    (h : worldRefuted I v hints = true) : False := by
  have hLlen := switches_length_of hfin hll hln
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
  have hσ : (switches I.box v).map kf ∈ tuples I.n I.n := by
    have := mem_tuples (n := I.n) ((switches I.box v).map kf) (by
      intro k hk
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hk
      exact (hkf p ((mem_switches_of hfin hll).1 hp)).1)
    rwa [List.length_map, hLlen] at this
  have hs := List.all_eq_true.1 h _ hσ
  simp only [sigmaRefuted, Bool.or_eq_true] at hs
  rcases hs.symm with hns | hs
  · simp only [List.any_eq_true, List.mem_range] at hns
    obtain ⟨x, -, hx⟩ := hns
    obtain ⟨s, hs⟩ := hex x
    refine noSettled_sound hfin hx s (settled_congr_input (fun p a hp => ?_) hs)
    have hpl : p ∈ ls := hll.all p a hp
    have hpL : p ∈ switches I.box v := (mem_switches_of hfin hll).2 hpl
    rw [List.map_map, lk_map _ _ hpL]
    exact (hkf p hpl).2 x
  simp only [List.any_eq_true, List.all_eq_true, Bool.or_eq_true,
    Bool.not_eq_true'] at hs
  obtain ⟨f, hf, hall⟩ := hs
  rw [← hmap] at hf
  obtain ⟨⟨o, f'⟩, hof, rfl⟩ := List.mem_map.1 hf
  obtain ⟨ho, himp⟩ := hout _ hof
  have homem : o ∈ I.box.cells := Classical.byContradiction fun hc => by
    have := hfin o hc
    rcases ho with h | ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] at this <;> cases this
  rcases hall o homem with hno | hmiss
  · rw [outB_of_outCell ho] at hno; cases hno
  simp only [missesAt, List.any_eq_true, List.mem_range, Bool.and_eq_true, beq_iff_eq,
    bne_iff_ne, ne_eq] at hmiss
  obtain ⟨x, -, r, hr, ⟨hv, hset⟩, hobs⟩ := hmiss
  simp only [levRes, List.mem_map] at hr
  obtain ⟨⟨vv, j⟩, -, rfl⟩ := hr
  simp only at hv hset hobs
  subst hv
  have hst := settled_of_settledOn hfin hset
  refine hobs ((himp x).2 _ (settled_congr_input (fun p a hp => ?_) hst))
  have hpl : p ∈ ls := hll.all p a hp
  have hpL : p ∈ switches I.box v := (mem_switches_of hfin hll).2 hpl
  rw [List.map_map, lk_map _ _ hpL]
  exact ((hkf p hpl).2 x).symm

/-! ## The closed-component leaf -/

/-- Cell `p` is in the certificate's set `km`, a bit mask over cell indices. -/
def inK (bx : Box) (km : Nat) (p : Pos) : Bool := bx.contains p && km.testBit (cellIdx bx p)

/-- Dust only. -/
def dustOnly : Nat := 4

/-- `km` is closed in every extension of `d`: its cells are decided and not air,
their face neighbours are in `km` or forced air, and the diagonal neighbours of its
dust are in `km` or cannot be dust. -/
def closedOk (bx : Box) (d : Dom) (km : Nat) : Bool :=
  bx.cells.all fun p => !inK bx km p ||
    (decided (d p) && !(d p).testBit 0 &&
      Dir6.all.all (fun e => inK bx km (p.step e) || d (p.step e) == airMask) &&
      (d p != dustOnly || (diagOf p).all fun q => inK bx km q || !(d q).testBit 2))

/-- The world restricted to `km`: the decided kinds inside, air outside. -/
def kindsK (bx : Box) (d : Dom) (km : Nat) : Array Block :=
  Array.ofFn (n := bx.size) fun i =>
    if km.testBit i then maskKind (d (posOf bx.sy bx.sz i)) else .air

def kWorld (bx : Box) (d : Dom) (km : Nat) : World := arrWorld bx (kindsK bx d km)

/-- The switches inside `km`. -/
def swCount (bx : Box) (d : Dom) (km : Nat) : Nat :=
  (bx.cells.filter fun p => inK bx km p && switchB (maskKind (d p))).length

/-- **The closed-component leaf.** `km` is closed, and with `m` switches inside it,
either some output depends on more bits than `m` and than `n − m` (**cut**), or every
lever is inside, every output depends on some bit, and the world restricted to `km`
is refuted (**sim**). -/
def compOk (I : Instance) (hints : List Hint) (d : Dom) (km : Nat) : Bool :=
  closedOk I.box d km &&
    ((I.outs.any fun f => decide (swCount I.box d km < depCount I.n f) &&
        decide (I.n - swCount I.box d km < depCount I.n f)) ||
      (decide (I.n ≤ swCount I.box d km) && I.outs.all (fun f => decide (0 < depCount I.n f)) &&
        worldRefuted I (kWorld I.box d km) hints))

section CompSound

theorem decided_testBit {m i : Nat} (hd : decided m = true) (hb : m.testBit i = true) : m = 2 ^ i := by
  obtain ⟨k, -, he⟩ := List.any_eq_true.1 hd
  simp only [beq_iff_eq] at he
  subst he
  rw [Nat.testBit_two_pow] at hb
  simp only [decide_eq_true_eq] at hb
  rw [hb]

theorem air_of_airMask {b : Block} (h : airMask.testBit (kindIdx b) = true) : b = .air := by
  have : kindIdx b = 0 := by
    have h' : (2 ^ 0 : Nat).testBit (kindIdx b) = true := h
    rw [Nat.testBit_two_pow] at h'
    simp only [decide_eq_true_eq] at h'
    exact h'.symm
  rw [← kindOf_kindIdx b, this]; rfl

theorem dust_of_isDust {b : Block} (h : b.isDust = true) : b = .dust := by
  cases b <;> simp_all [Block.isDust]

variable {I : Instance} {w : World} {d : Dom} {km : Nat}

theorem closedOk_at (h : closedOk I.box d km = true) {p : Pos} (hp : inK I.box km p = true) :
    decided (d p) = true ∧ (d p).testBit 0 = false ∧
      (∀ e ∈ Dir6.all, inK I.box km (p.step e) = true ∨ d (p.step e) = airMask) ∧
      (d p = dustOnly → ∀ q ∈ diagOf p, inK I.box km q = true ∨ (d q).testBit 2 = false) := by
  have hc : I.box.contains p = true := by
    simp only [inK, Bool.and_eq_true] at hp; exact hp.1
  have := List.all_eq_true.1 h p (Box.mem_cells_of_contains hc)
  simp only [hp, Bool.not_true, Bool.false_or, Bool.and_eq_true, Bool.not_eq_true',
    List.all_eq_true, Bool.or_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at this
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := this
  refine ⟨h1, h2, h3, fun hd q hq => ?_⟩
  rcases h4 with h4 | h4
  · exact absurd hd h4
  · exact h4 q hq

/-- `w` agrees with the decided kinds on `km`. -/
theorem w_of_inK (hext : Ext d w) (h : closedOk I.box d km = true) {p : Pos}
    (hp : inK I.box km p = true) : w p = maskKind (d p) :=
  (maskKind_of_testBit (closedOk_at h hp).1 (hext p)).symm

theorem closedOk_closed (hext : Ext d w) (h : closedOk I.box d km = true) :
    Closed w (inK I.box km) := by
  intro p hp hne
  obtain ⟨_, _, hface, hdiag⟩ := closedOk_at h hp
  refine ⟨fun e he => ?_, fun hd q hq hqd => ?_⟩
  · rcases hface e (by cases e <;> simp [Dir6.all]) with h1 | h1
    · exact h1
    · have := hext (p.step e)
      rw [h1] at this
      exact absurd (air_of_airMask this) he
  · have hdp : d p = dustOnly := by
      have hb := hext p
      rw [dust_of_isDust hd] at hb
      exact decided_testBit (closedOk_at h hp).1 hb
    rcases hdiag hdp q hq with h1 | h1
    · exact h1
    · have := hext q
      rw [dust_of_isDust hqd] at this
      change (d q).testBit 2 = true at this
      rw [h1] at this; cases this

theorem kWorld_apply (p : Pos) :
    kWorld I.box d km p = if inK I.box km p then maskKind (d p) else .air := by
  cases hc : I.box.contains p with
  | false => simp [kWorld, arrWorld, hc, inK]
  | true =>
    obtain ⟨hp, hlt⟩ := posOf_cellIdx hc
    simp [kWorld, arrWorld, hc, kindsK, Array.getD_eq_getD_getElem?, hlt, hp, inK]

theorem kWorld_eq (hext : Ext d w) (h : closedOk I.box d km = true) :
    kWorld I.box d km = restrictB w (inK I.box km) := by
  funext p
  rw [kWorld_apply]
  unfold restrictB
  split
  · rename_i hp; exact (w_of_inK hext h hp).symm
  · rfl

/-- **Soundness of the closed-component leaf.** -/
theorem compOk_sound {hints : List Hint} (hreal : Realizes I w) (hext : Ext d w)
    (h : compOk I hints d km = true) : False := by
  simp only [compOk, Bool.and_eq_true, Bool.or_eq_true] at h
  obtain ⟨hcl, h⟩ := h
  have hfinw := hreal.finite
  obtain ⟨-, -, -, -, -, ls, enc, outs, hll, hln, hlen, henc, hex, hmap, hout⟩ := hreal
  let k := inK I.box km
  have hk : Closed w k := closedOk_closed hext hcl
  -- the levers inside `k` are the switches the assignment decides there
  have hLk : (ls.filter k).length = swCount I.box d km := by
    have hnd1 : (ls.filter k).Nodup := hln.filter _
    have hnd2 : (I.box.cells.filter fun p => inK I.box km p && switchB (maskKind (d p))).Nodup :=
      (Box.cells_nodup _).filter _
    apply Nat.le_antisymm
    · apply hnd1.length_le_of_subset
      intro p hp
      obtain ⟨hpl, hpk⟩ := List.mem_filter.1 hp
      obtain ⟨a, ha⟩ := hll.switch p hpl
      refine List.mem_filter.2 ⟨Classical.byContradiction fun hc => ?_, ?_⟩
      · have := hfinw p hc; rw [ha] at this; cases this
      · have hpk' : inK I.box km p = true := hpk
        rw [hpk', ← w_of_inK hext hcl hpk', ha]; rfl
    · apply hnd2.length_le_of_subset
      intro p hp
      obtain ⟨-, hpk⟩ := List.mem_filter.1 hp
      simp only [Bool.and_eq_true] at hpk
      rw [← w_of_inK hext hcl hpk.1] at hpk
      refine List.mem_filter.2 ⟨?_, hpk.1⟩
      cases hw : w p with
      | switch a => exact hll.all p a hw
      | _ => rw [hw] at hpk; cases hpk.2
  have hLnk : (ls.filter fun p => !k p).length = I.n - swCount I.box d km := by
    have := length_filter_add_not k ls
    omega
  have hkc : Closed w (fun p => !k p) := closed_compl hk
  -- the output of `f` lies on a side holding a lever for each bit `f` depends on
  have hside : ∀ of ∈ outs, depCount I.n of.2 ≤ swCount I.box d km ∨
      (k of.1 = false ∧ depCount I.n of.2 ≤ I.n - swCount I.box d km) := by
    intro of hof
    obtain ⟨-, himp⟩ := hout of hof
    cases ho : k of.1 with
    | true => exact Or.inl (hLk ▸ depCount_le hk hll henc ho himp)
    | false =>
      exact Or.inr ⟨rfl, hLnk ▸ depCount_le hkc hll henc (by simp [ho]) himp⟩
  rcases h with hcut | ⟨⟨hn, hdep⟩, hw⟩
  · obtain ⟨f, hf, hfm⟩ := List.any_eq_true.1 hcut
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hfm
    rw [← hmap] at hf
    obtain ⟨of, hof, rfl⟩ := List.mem_map.1 hf
    rcases hside of hof with h1 | ⟨-, h1⟩ <;> omega
  · simp only [decide_eq_true_eq] at hn
    -- every lever is inside `k`
    have hall : ∀ p ∈ ls, k p = true := by
      have h1 := List.length_filter_le k ls
      have h2 : (ls.filter k).length = ls.length := by omega
      intro p hp
      exact (List.length_filter_eq_length_iff.1 h2) p hp
    have hnone : (ls.filter fun p => !k p).length = 0 := by
      rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
      intro p hp; simp [hall p hp]
    -- every output is inside `k`
    have hoin : ∀ of ∈ outs, k of.1 = true := by
      intro of hof
      have hpos : 0 < depCount I.n of.2 := by
        have := List.all_eq_true.1 hdep of.2 (hmap ▸ List.mem_map_of_mem hof)
        simpa using this
      cases ho : k of.1 with
      | true => rfl
      | false =>
        obtain ⟨-, himp⟩ := hout of hof
        have := depCount_le hkc hll henc (by simp [ho]) himp
        omega
    rw [kWorld_eq hext hcl] at hw
    let v := restrictB w k
    have hvk : ∀ p, v p ≠ .air → k p = true := by
      intro p hp
      cases hkp : k p with
      | true => rfl
      | false => exact absurd (by simp [v, restrictB, hkp]) hp
    have hfin : FiniteWorld v I.box.cells := by
      intro p hp
      apply Classical.byContradiction
      intro hne
      have hkp := hvk p hne
      simp only [k, inK, Bool.and_eq_true] at hkp
      exact hp (Box.mem_cells_of_contains hkp.1)
    have hllv : LeverList v ls := by
      constructor
      · intro p a hp
        have hkp := hvk p (by rw [hp]; simp)
        simp only [v, restrictB, hkp, ite_true] at hp
        exact hll.all p a hp
      · intro p hp
        obtain ⟨a, ha⟩ := hll.switch p hp
        exact ⟨a, by simp [v, restrictB, hall p hp, ha]⟩
    have hsetv : ∀ s i, Settled w s i → Settled v s i := by
      intro s i hs p
      cases hkp : k p with
      | true => rw [← cellSettled_restrict hk hkp]; exact hs p
      | false => simp [cellSettled, v, restrictB, hkp]
    refine worldRefuted_sound_of hfin hllv hln hlen henc (fun x => ?_) hmap (fun of hof => ?_) hw
    · obtain ⟨s, hs⟩ := hex x
      exact ⟨s, hsetv s _ hs⟩
    · obtain ⟨ho, himp⟩ := hout of hof
      have hko := hoin of hof
      have hvo : v of.1 = w of.1 := by simp [v, restrictB, hko]
      refine ⟨by unfold OutCell; rw [hvo]; exact ho, fun x => ⟨?_, fun t ht => ?_⟩⟩
      · obtain ⟨s, hs⟩ := hex x
        exact ⟨s, hsetv s _ hs⟩
      · obtain ⟨s, hs⟩ := hex x
        have hm : Settled w (mergeB k t s) (enc x) := by
          intro p
          cases hkp : k p with
          | true =>
            rw [cellSettled_mergeB_in hk hkp, cellSettled_restrict hk hkp]
            exact ht p
          | false =>
            rw [cellSettled_mergeB_out hk hkp]
            exact hs p
        have := (himp x).2 _ hm
        rw [← this]
        simp [obsAt, mergeB, hko, hvo]

end CompSound

/-! ## The reach leaf

The component of an output cell (the cells linked to it, `Reach`) is closed, so it
holds a lever for every bit the output depends on (`depCount_le`). A potential `D`
that grows by at most the cost of a cell along every possible link (cost 1 for a
cell that may still be air, 0 for a forced cell) and starts at most at the cost of
every output-capable cell bounds the cells a link path needs: a world reaching a
lever `ℓ` from its output has at least `D ℓ` non-air cells outside the forced ones
(`reach_levels`), so `forcedCount + D ℓ ≤ blocks` (`reach_blocks`). The leaf
`reachOk` accepts when fewer switch-capable cells than some output needs lie within
the budget. The checker computes `D` by Bellman–Ford sweeps (`reachPot`, not
trusted) and checks the inequalities (`potOk`). -/

/-- Cells linked to `o` in `w`. -/
inductive Reach (w : World) (o : Pos) : Pos → Prop
  | base : w o ≠ .air → Reach w o o
  | face {p : Pos} (e : Dir6) : Reach w o p → w (p.step e) ≠ .air → Reach w o (p.step e)
  | diag {p q : Pos} : Reach w o p → (w p).isDust = true → q ∈ diagOf p → (w q).isDust = true →
      Reach w o q

theorem Reach.ne_air {w : World} {o p : Pos} (h : Reach w o p) : w p ≠ .air := by
  induction h with
  | base h => exact h
  | face _ _ h _ => exact h
  | diag _ _ _ h _ => exact isDust_ne_air h

open Classical in
/-- The component of `o`. -/
noncomputable def reachB (w : World) (o : Pos) : Pos → Bool := fun q => decide (Reach w o q)

theorem reach_closed (w : World) (o : Pos) : Closed w (reachB w o) := by
  intro p hp hne
  simp only [reachB, decide_eq_true_eq] at hp
  refine ⟨fun e he => ?_, fun hd q hq hqd => ?_⟩
  · simp only [reachB, decide_eq_true_eq]; exact hp.face e he
  · simp only [reachB, decide_eq_true_eq]; exact hp.diag hd hq hqd

/-- The mask allows a non-air kind. -/
def nonAir (m : Nat) : Bool := decide (2 ≤ m)

/-- 1 if the cell may still be air, 0 if it is forced. -/
def cost (d : Dom) (p : Pos) : Nat := if (d p).testBit 0 then 1 else 0

/-- The potential inequalities: at most the cost at output-capable cells, and along
every link that the assignment allows, at most the potential before plus the cost. -/
def potOk (bx : Box) (d : Dom) (D : Pos → Nat) : Bool :=
  bx.cells.all fun q =>
    (d q &&& outMask == 0 || decide (D q ≤ cost d q)) &&
    (!nonAir (d q) ||
      (Dir6.all.all fun e => !(bx.contains (q.step e) && nonAir (d (q.step e))) ||
          decide (D (q.step e) ≤ D q + cost d (q.step e))) &&
      (!(d q).testBit 2 || (diagOf q).all fun r => !(bx.contains r && (d r).testBit 2) ||
          decide (D r ≤ D q + cost d r)))

theorem nonAir_of_ext {d : Dom} {w : World} (hext : Ext d w) {p : Pos} (h : w p ≠ .air) :
    nonAir (d p) = true := by
  have hk : 1 ≤ kindIdx (w p) := by
    cases hw : w p with
    | air => exact absurd hw h
    | torch a => cases a with
      | floor => decide
      | wall d => cases d <;> decide
    | repeater d => cases d <;> decide
    | switch a => cases a with
      | floor => decide
      | wall d => cases d <;> decide
    | _ => decide
  have := Nat.ge_two_pow_of_testBit (hext p)
  have h2 : 2 ^ 1 ≤ 2 ^ kindIdx (w p) := Nat.pow_le_pow_right (by omega) hk
  simp only [nonAir, decide_eq_true_eq]
  omega

section ReachSound

variable {I : Instance} {w : World} {d : Dom} {D : Pos → Nat}

theorem potOk_at (h : potOk I.box d D = true) {q : Pos} (hq : q ∈ I.box.cells) :
    (d q &&& outMask ≠ 0 → D q ≤ cost d q) ∧
    (nonAir (d q) = true →
      (∀ e, I.box.contains (q.step e) = true → nonAir (d (q.step e)) = true →
        D (q.step e) ≤ D q + cost d (q.step e)) ∧
      ((d q).testBit 2 = true → ∀ r ∈ diagOf q, I.box.contains r = true → (d r).testBit 2 = true →
        D r ≤ D q + cost d r)) := by
  have := List.all_eq_true.1 h q hq
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq, Bool.not_eq_true',
    List.all_eq_true] at this
  obtain ⟨h1, h2⟩ := this
  refine ⟨fun hne => h1.resolve_left hne, fun hna => ?_⟩
  rcases h2 with h2 | ⟨h2, h3⟩
  · rw [hna] at h2; cases h2
  refine ⟨fun e hc hn => ?_, fun hd r hr hc hrd => ?_⟩
  · rcases h2 e (by cases e <;> simp [Dir6.all]) with h | h
    · simp [hc, hn] at h
    · exact h
  · rcases h3 with h | h
    · rw [hd] at h; cases h
    · rcases h r hr with h | h
      · simp [hc, hrd] at h
      · exact h

theorem mem_cells_of_ne_air (hreal : Realizes I w) {p : Pos} (h : w p ≠ .air) :
    I.box.contains p = true :=
  contains_of_mem_cells (hreal.mem_cells h)

/-- **Levels.** Along the component of an output cell, every value `1 .. D q` is the
potential of a not-forced cell of the component. -/
theorem reach_levels (hreal : Realizes I w) (hext : Ext d w) (hpot : potOk I.box d D = true)
    {o : Pos} (ho : OutCell w o) {q : Pos} (hq : Reach w o q) :
    ∀ j, 1 ≤ j → j ≤ D q → ∃ r, Reach w o r ∧ cost d r = 1 ∧ D r = j := by
  induction hq with
  | base hne =>
    intro j h1 h2
    have hout : d o &&& outMask ≠ 0 :=
      and_ne_zero_of_testBit (hext o) (outMask_testBit ho)
    have := (potOk_at hpot (hreal.mem_cells hne)).1 hout
    have hc : cost d o ≤ 1 := by unfold cost; split <;> omega
    exact ⟨o, .base hne, by omega, by omega⟩
  | face e hp hne ih =>
    rename_i p
    intro j h1 h2
    have hpn := hp.ne_air
    have hle := ((potOk_at hpot (hreal.mem_cells hpn)).2 (nonAir_of_ext hext hpn)).1 e
      (mem_cells_of_ne_air hreal hne) (nonAir_of_ext hext hne)
    by_cases hj : j ≤ D p
    · exact ih j h1 hj
    · have hc : cost d (p.step e) ≤ 1 := by unfold cost; split <;> omega
      exact ⟨p.step e, .face e hp hne, by omega, by omega⟩
  | diag hp hd hqd hq ih =>
    rename_i p q
    intro j h1 h2
    have hpn := hp.ne_air
    have hdp : (d p).testBit 2 = true := by
      have := hext p; rwa [dust_of_isDust hd] at this
    have hdq : (d q).testBit 2 = true := by
      have := hext q; rwa [dust_of_isDust hq] at this
    have hle := ((potOk_at hpot (hreal.mem_cells hpn)).2 (nonAir_of_ext hext hpn)).2 hdp q hqd
      (mem_cells_of_ne_air hreal (isDust_ne_air hq)) hdq
    by_cases hj : j ≤ D p
    · exact ih j h1 hj
    · have hc : cost d q ≤ 1 := by unfold cost; split <;> omega
      exact ⟨q, .diag hp hd hqd hq, by omega, by omega⟩

/-- **Reach bound.** A cell linked to an output cell costs its potential on top of
the forced cells. -/
theorem reach_blocks (hreal : Realizes I w) (hext : Ext d w) (hpot : potOk I.box d D = true)
    {o : Pos} (ho : OutCell w o) {q : Pos} (hq : Reach w o q) :
    forcedCount I d + D q ≤ blocks w I.box.cells := by
  have hlev := reach_levels hreal hext hpot ho hq
  have hex : ∀ j, ∃ r, 1 ≤ j → j ≤ D q → Reach w o r ∧ cost d r = 1 ∧ D r = j := by
    intro j
    by_cases h : 1 ≤ j ∧ j ≤ D q
    · obtain ⟨r, hr⟩ := hlev j h.1 h.2
      exact ⟨r, fun _ _ => hr⟩
    · exact ⟨o, fun h1 h2 => absurd ⟨h1, h2⟩ h⟩
  let rr : Nat → Pos := fun j => Classical.choose (hex j)
  have hrr : ∀ j, 1 ≤ j → j ≤ D q → Reach w o (rr j) ∧ cost d (rr j) = 1 ∧ D (rr j) = j :=
    fun j => Classical.choose_spec (hex j)
  let F := I.box.cells.filter fun p => !(d p).testBit (kindIdx .air)
  let R := (List.range' 1 (D q)).map rr
  have hF : F.Nodup := (Box.cells_nodup _).filter _
  have hmemR : ∀ r ∈ R, ∃ j, 1 ≤ j ∧ j ≤ D q ∧ rr j = r := by
    intro r hr
    obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hr
    rw [List.mem_range'_1] at hj
    exact ⟨j, by omega, by omega, rfl⟩
  have hR : R.Nodup := by
    apply nodup_map_of_inj List.nodup_range'
    intro a ha b hb he
    rw [List.mem_range'_1] at ha hb
    have h1 := (hrr a (by omega) (by omega)).2.2
    have h2 := (hrr b (by omega) (by omega)).2.2
    rw [he] at h1
    omega
  have hdisj : ∀ r ∈ F, r ∉ R := by
    intro r hrF hrR
    obtain ⟨j, h1, h2, rfl⟩ := hmemR r hrR
    have hc := (hrr j h1 h2).2.1
    have hf := (List.mem_filter.1 hrF).2
    simp only [kindIdx_air, Bool.not_eq_true'] at hf
    simp [cost, hf] at hc
  have hnd : (F ++ R).Nodup := List.nodup_append.2 ⟨hF, hR, fun a ha b hb hab => hdisj a ha (hab ▸ hb)⟩
  have hsub : F ++ R ⊆ I.box.cells.filter fun p => w p != .air := by
    intro r hr
    rcases List.mem_append.1 hr with hr | hr
    · obtain ⟨hc, hf⟩ := List.mem_filter.1 hr
      refine List.mem_filter.2 ⟨hc, ?_⟩
      simp only [bne_iff_ne, ne_eq]
      intro ha
      have := hext r
      rw [ha] at this
      rw [this] at hf; cases hf
    · obtain ⟨j, h1, h2, rfl⟩ := hmemR _ hr
      have hne := (hrr j h1 h2).1.ne_air
      exact List.mem_filter.2 ⟨hreal.mem_cells hne, by simpa using hne⟩
  have := hnd.length_le_of_subset hsub
  simp only [List.length_append, R, List.length_map, List.length_range'] at this
  unfold forcedCount blocks
  exact this

end ReachSound

/-- The cells that may hold a switch within the budget of an output, by `D`. -/
def nearSwitches (I : Instance) (b : Nat) (d : Dom) (D : Pos → Nat) : Nat :=
  (I.box.cells.filter fun p => (d p &&& switchMask != 0) && decide (forcedCount I d + D p ≤ b)).length

/-- **The reach leaf** for a potential `D`. -/
def reachOkWith (I : Instance) (b : Nat) (d : Dom) (D : Pos → Nat) : Bool :=
  potOk I.box d D && I.outs.any fun f => decide (nearSwitches I b d D < depCount I.n f)

theorem reachOkWith_sound {I : Instance} {w : World} {b : Nat} {d : Dom} {D : Pos → Nat}
    (hreal : Realizes I w) (hb : blocks w I.box.cells ≤ b) (hext : Ext d w)
    (h : reachOkWith I b d D = true) : False := by
  simp only [reachOkWith, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq] at h
  obtain ⟨hpot, f, hf, hlt⟩ := h
  have hfinw := hreal.finite
  have hcopy := hreal
  obtain ⟨-, -, -, -, -, ls, enc, outs, hll, hln, hlen, henc, hex, hmap, hout⟩ := hcopy
  rw [← hmap] at hf
  obtain ⟨⟨o, f'⟩, hof, rfl⟩ := List.mem_map.1 hf
  obtain ⟨ho, himp⟩ := hout _ hof
  have hcl := reach_closed w o
  have hone : w o ≠ .air := by
    rcases ho with h | ⟨_, h⟩ | ⟨_, h⟩ <;> rw [h] <;> simp
  have hoo : reachB w o o = true := by
    simp only [reachB, decide_eq_true_eq]; exact .base hone
  have hdep := depCount_le hcl hll henc hoo himp
  have hsub : ls.filter (reachB w o) ⊆ I.box.cells.filter fun p =>
      (d p &&& switchMask != 0) && decide (forcedCount I d + D p ≤ b) := by
    intro p hp
    obtain ⟨hpl, hpr⟩ := List.mem_filter.1 hp
    simp only [reachB, decide_eq_true_eq] at hpr
    obtain ⟨a, ha⟩ := hll.switch p hpl
    have hne : w p ≠ .air := by rw [ha]; simp
    refine List.mem_filter.2 ⟨hreal.mem_cells hne, ?_⟩
    simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq]
    refine ⟨and_ne_zero_of_testBit (hext p) (by rw [ha]; exact switchMask_testBit a), ?_⟩
    have := reach_blocks hreal hext hpot ho hpr
    omega
  have hnd' : (ls.filter (reachB w o)).Nodup := hln.filter _
  have := hnd'.length_le_of_subset hsub
  unfold nearSwitches at hlt
  omega

/-- Bellman–Ford sweeps for the potential (not trusted: `potOk` checks the result). -/
def potInf : Nat := 1000000

def potSweep (bx : Box) (d : Dom) (D : Array Nat) : Array Nat :=
  Array.ofFn (n := bx.size) fun i =>
    let q := posOf bx.sy bx.sz i
    let cur := D.getD i potInf
    if !nonAir (d q) then cur else
      let c := cost d q
      let m1 := Dir6.all.foldl (fun m e =>
        let r := q.step e
        if bx.contains r && nonAir (d r) then min m (D.getD (cellIdx bx r) potInf + c) else m) cur
      if (d q).testBit 2 then
        (diagOf q).foldl (fun m r =>
          if bx.contains r && (d r).testBit 2 then min m (D.getD (cellIdx bx r) potInf + c) else m) m1
      else m1

def potLoop (bx : Box) (d : Dom) : Nat → Array Nat → Array Nat
  | 0, D => D
  | k + 1, D =>
    let D' := potSweep bx d D
    if D' == D then D else potLoop bx d k D'

/-- The potential the checker uses: start at the cost on output-capable cells. -/
def reachPot (bx : Box) (d : Dom) : Array Nat :=
  potLoop bx d (bx.size + 1) <| Array.ofFn (n := bx.size) fun i =>
    let q := posOf bx.sy bx.sz i
    if d q &&& outMask != 0 then cost d q else potInf

/-- **The reach leaf.** -/
def reachOk (I : Instance) (b : Nat) (d : Dom) : Bool :=
  let D := reachPot I.box d
  reachOkWith I b d fun p => D.getD (cellIdx I.box p) potInf

theorem reachOk_sound {I : Instance} {w : World} {b : Nat} {d : Dom}
    (hreal : Realizes I w) (hb : blocks w I.box.cells ≤ b) (hext : Ext d w)
    (h : reachOk I b d = true) : False :=
  reachOkWith_sound hreal hb hext h

/-! ## Trees with closed-component leaves -/

/-- `toDom` read from an array (constant-time cell lookup in the checker). -/
def arrDom (bx : Box) (A : Array Nat) : Dom :=
  fun p => if bx.contains p then A[cellIdx bx p]! else airMask

theorem arrDom_toArray (bx : Box) (a : List Nat) : arrDom bx a.toArray = toDom bx a := by
  funext p
  simp [arrDom, toDom]

inductive T4 where
  | leaf (t : Tree)
  | quota (fuel : Nat)
  | sem (hints : List Hint)
  /-- The closed-component leaf `compOk` for the cell set `km`, with state hints. -/
  | comp (km : Nat) (hints : List Hint)
  /-- The reach leaf `reachOk`. -/
  | reach
  | fix (t : T4)
  | split (p : Pos) (m : Nat) (yes no : T4)
  | ref (i : Nat)
  | mref (i : Nat)
  deriving Repr, Inhabited

/-- The checker for one tree (as `checkT3`, plus `comp`). -/
def checkT4 (qp : Nat × Nat × Nat) (L : Array (List Nat)) (I : Instance) (b : Nat) :
    List Nat → T4 → Bool
  | a, .leaf t => checkL props I b a t
  | a, .quota fuel =>
    if fuel == qp.1 then quotaFast I b qp.2 (toDom I.box a) else quotaOk I b fuel (toDom I.box a)
  | a, .sem hints => semOk I b hints (toDom I.box a)
  | a, .comp km hints => compOk I hints (arrDom I.box a.toArray) km
  | a, .reach => reachOk I b (arrDom I.box a.toArray)
  | a, .fix t =>
    let r := propagate I.box.sx I.box.sy I.box.sz a (fixFuel a.length)
    r.1 || checkT4 qp L I b r.2 t
  | a, .split p m yes no =>
    I.box.contains p &&
      (checkT4 qp L I b (narrow a (cellIdx I.box p) m) yes &&
        checkT4 qp L I b (narrow a (cellIdx I.box p) (allKinds ^^^ m)) no)
  | a, .ref i =>
    match L[i]? with
    | some c => subL a c
    | none => false
  | a, .mref i =>
    match L[i]? with
    | some c => subL (mirrorList I.box a) c
    | none => false

/-- Check the lemmas in order; each may refer to the earlier ones. -/
def runLemmas4 (qp : Nat × Nat × Nat) (I : Instance) (b : Nat) :
    Array (List Nat) → List (List Nat × T4) → Option (Array (List Nat))
  | acc, [] => some acc
  | acc, (c, t) :: rest =>
    if c.length == I.box.size && checkT4 qp acc I b c t then runLemmas4 qp I b (acc.push c) rest
    else none

/-- **The S4 checker**: the lemmas, then the root tree from `baseList`. -/
def checkS4 (I : Instance) (b : Nat) (lemmas : List (List Nat × T4)) (root : T4) : Bool :=
  let qp := (quotaFuel, quotaPre I quotaFuel)
  match runLemmas4 qp I b #[] lemmas with
  | some acc => checkT4 qp acc I b (baseList I.box) root
  | none => false

section Sound4

variable {I : Instance} {b : Nat}

theorem checkT4_sound {qp : Nat × Nat × Nat} (hqp : qp.2 = quotaPre I qp.1)
    {L : Array (List Nat)} (hL : ∀ (i : Nat) c, L[i]? = some c → Refuted I b c)
    {w : World} (hreal : Realizes I w) (hb : blocks w I.box.cells ≤ b) :
    ∀ (t : T4) (a : List Nat), checkT4 qp L I b a t = true → ExtA I.box a w →
      a.length = I.box.size → False := by
  intro t
  induction t with
  | leaf t =>
    intro a h hext hlen
    exact checkL_sound hreal hb t a h hext hlen
  | quota fuel =>
    intro a h hext hlen
    simp only [checkT4] at h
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
  | comp km hints =>
    intro a h hext hlen
    simp only [checkT4, arrDom_toArray] at h
    exact compOk_sound hreal (ext_toDom hreal hext hlen) h
  | reach =>
    intro a h hext hlen
    simp only [checkT4, arrDom_toArray] at h
    exact reachOk_sound hreal hb (ext_toDom hreal hext hlen) h
  | fix t ih =>
    intro a h hext hlen
    obtain ⟨hd, he, hl⟩ := propagate_sound hreal hext hlen (fixFuel a.length)
    simp only [checkT4, hd, Bool.false_or] at h
    exact ih _ h he hl
  | split p m yes no ihy ihn =>
    intro a h hext hlen
    simp only [checkT4, Bool.and_eq_true] at h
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
    simp only [checkT4] at h
    cases hc : L[i]? with
    | none => rw [hc] at h; cases h
    | some c =>
      rw [hc] at h
      exact hL i c hc w hreal hb (hext.sub h)
  | mref i =>
    intro a h hext hlen
    simp only [checkT4] at h
    cases hc : L[i]? with
    | none => rw [hc] at h; cases h
    | some c =>
      rw [hc] at h
      exact hL i c hc _ (realizes_mirror hreal) (by rw [blocks_mirror]; exact hb)
        ((hext.mirror hlen).sub h)

theorem runLemmas4_sound {qp : Nat × Nat × Nat} (hqp : qp.2 = quotaPre I qp.1) :
    ∀ (lemmas : List (List Nat × T4)) (acc out : Array (List Nat)),
    (∀ (i : Nat) c, acc[i]? = some c → Refuted I b c) → runLemmas4 qp I b acc lemmas = some out →
    ∀ (i : Nat) c, out[i]? = some c → Refuted I b c := by
  intro lemmas
  induction lemmas with
  | nil =>
    intro acc out hacc h
    simp only [runLemmas4, Option.some.injEq] at h
    subst h; exact hacc
  | cons lt rest ih =>
    obtain ⟨c, t⟩ := lt
    intro acc out hacc h
    simp only [runLemmas4] at h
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
        exact checkT4_sound hqp hacc hreal hb t c hok.2 hext hok.1
      · exact hacc i c' hi
    · cases h

/--
**Soundness of the S4 checker.** Accepted lemmas and root tree (with semantic and
closed-component leaves) for instance `I` and budget `b` show that no layout
realizing `I` has at most `b` blocks.
-/
theorem checkS4_sound {lemmas : List (List Nat × T4)} {root : T4}
    (h : checkS4 I b lemmas root = true) : NoLayoutWithin I b := by
  rintro ⟨w, hreal, hb⟩
  unfold checkS4 at h
  simp only at h
  split at h
  · rename_i out hrun
    have hout := runLemmas4_sound rfl lemmas #[] out (fun i c hi => by simp at hi) hrun
    exact checkT4_sound rfl hout hreal hb root _ h extA_base (by simp [baseList])
  · cases h

end Sound4

/-! ## Examples (kernel evaluation) -/

/-- XOR in a 1x2x2 box: the lever on its block, and nothing else. -/
def xor122 : Instance := ⟨⟨1, 2, 2⟩, 2, [fun x => x.testBit 0 != x.testBit 1]⟩

/-- A closed component holding one of the two levers: a floor lever `(0,0,1)` on the
solid `(0,0,0)`, its other neighbours forced air. XOR depends on both bits, and each
side of the component holds one lever: the **cut** closes it. -/
def lever122 : List Nat := [2, 2 ^ 12, 1, 1]

theorem lever122_cut : compOk xor122 [] (toDom xor122.box lever122) 3 = true := by
  decide +kernel

/-- The copy layout of the inverter in 1x3x2 (`copy132`) is a closed component
holding the only lever: the **sim** branch refutes it from the restricted world. -/
theorem copy132_comp : compOk inverter132 [] (toDom inverter132.box copy132) 15 = true := by
  decide +kernel

/-- As a lemma of an S4 certificate. -/
theorem lever122_lemma :
    runLemmas4 (quotaFuel, quotaPre xor122 quotaFuel) xor122 7 #[] [(lever122, .comp 3 [])] =
      some #[lever122] := by
  decide +kernel

end RedstoneFormal.Search.Core
