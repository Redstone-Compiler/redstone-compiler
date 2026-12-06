import RedstoneFormal.SearchCheckS3
import RedstoneFormal.DefaultMode
import RedstoneFormal.Run

/-!
# Track L2: search-tree optimality certificates for the library

The certified-optimum library (`docs/certified_optimum_library.md`) so far stored LRAT
refutations, which certify a CNF and need `BudgetFaithful` (CNF ↔ Φ) as an
assumption. A **search-tree entry** stores instead

* the canonical instance as truth tables (`ttInst`: box, `n` inputs, one mask per
  output),
* the optimum `c = b + 1`,
* a witness layout: the list of its non-air cells and their kinds (`witWorld`),
* an S2 or S3 proof tree for budget `b` (`docs/search_driver.md`).

Both halves are about the physical S0 specification `Search.Realizes`, so the
certificate needs neither `BudgetFaithful` nor Φ:

* `checkS2_sound` / `checkS3_sound`: no realizing layout has at most `b` blocks;
* `witOk_sound` (this file): the witness realizes the instance with `b + 1` blocks.
  The check derives every hypothesis of `Realizes` from finite computations:
  `Support` from `supportCheck`, `Staged` from `gateAcyclicCheck` on a stage function
  the checker computes itself (`stageOf`, untrusted, re-checked), settled-state
  existence from `settled_exists`, the lever bits by trying every bit map
  (`tuples`), and `ImplementsAll` from one simulated state per input case, re-checked
  by `settledOn`, plus uniqueness (`settled_unique`) for every other settled state.
  Input cases beyond `2 ^ n` reduce to `x % 2 ^ n` because truth-table outputs are
  periodic (`Periodic`).

`treeEntry3_sound` combines them: `IsOpt I (b + 1)`.

**Key normalisation.** Free-pin keys normalise input names only (a box mirror maps a
free-pin instance to itself). `relabelInst σ I` reads input bit `σ k` where `I`
reads bit `k`; `realizes_relabel` transports layouts, and with an inverse `τ`
(`PermOk`) `isOpt_relabel` transports the optimum both ways. On truth tables the
relabelled instance is again a truth-table instance (`ttInst_relabel`,
`relabelMask`), so a lookup checks `query masks = canonical masks relabelled` by
evaluation (`ttLookup_sound`). The x mirror of a witness is again an optimal witness
(`isOpt_mirror_witness`, from `realizes_mirror`).

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Search.Lib

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search
open RedstoneFormal.Search.Core RedstoneFormal.Geo

/-! ## Truth-table instances -/

/-- Output given by a truth-table mask over the `2 ^ n` input cases (the `search-check` reading). -/
def ttFn (n mask : Nat) : Nat → Bool := fun x => mask.testBit (x % 2 ^ n)

/-- The instance of a box, `n` inputs and one mask per output. -/
def ttInst (bx : Box) (n : Nat) (masks : List Nat) : Instance := ⟨bx, n, masks.map (ttFn n)⟩

/-- Outputs depend on the input case modulo `2 ^ n` only. -/
def Periodic (I : Instance) : Prop := ∀ f ∈ I.outs, ∀ x, f x = f (x % 2 ^ I.n)

theorem ttInst_periodic (bx : Box) (n : Nat) (masks : List Nat) : Periodic (ttInst bx n masks) := by
  intro f hf x
  simp only [ttInst, List.mem_map] at hf
  obtain ⟨m, -, rfl⟩ := hf
  simp [ttFn, ttInst]

/-! ## Witness worlds -/

/-- The kind listed for `p` (air when unlisted). -/
def kindAt (cells : List (Pos × Nat)) (p : Pos) : Block :=
  match cells.find? (fun c => c.1 == p) with
  | some c => kindOf c.2
  | none => .air

/-- The witness layout: listed kinds inside the box, air elsewhere. -/
def witWorld (bx : Box) (cells : List (Pos × Nat)) : World :=
  fun p => if bx.contains p then kindAt cells p else .air

theorem witWorld_out {bx : Box} {cells : List (Pos × Nat)} {p : Pos} (h : bx.contains p = false) :
    witWorld bx cells p = .air := by
  simp [witWorld, h]

theorem witWorld_fin (bx : Box) (cells : List (Pos × Nat)) : FiniteWorld (witWorld bx cells) bx.cells := by
  intro p hp
  apply witWorld_out
  cases hc : bx.contains p
  · rfl
  · exact absurd (Box.mem_cells_of_contains hc) hp

/-- The non-air cells of the box. -/
def nonAir (bx : Box) (w : World) : List Pos := bx.cells.filter fun p => w p != .air

theorem nonAir_fin {bx : Box} {w : World} (h : FiniteWorld w bx.cells) : FiniteWorld w (nonAir bx w) := by
  intro p hp
  by_cases hb : p ∈ bx.cells
  · refine Classical.byContradiction fun hne => hp (List.mem_filter.2 ⟨hb, ?_⟩)
    simpa using hne
  · exact h p hb

/-! ## A stage function (untrusted, re-checked by `gateAcyclicCheck`) -/

/-- One longest-path round over `feeds` and torch supports. -/
def stageRound (w : World) (cells : List Pos) (l : List (Pos × Nat)) : List (Pos × Nat) :=
  cells.map fun t =>
    let a := cells.foldl (fun m s => allSources.foldl (fun m f => allSinks.foldl (fun m j =>
      if feeds w s t f j then max m (lookupNat l s + (if j == .repeater then 1 else 0)) else m) m) m)
      (lookupNat l t)
    match w t with
    | .torch ta => (t, max a (lookupNat l (t.step ta.dir) + 1))
    | _ => (t, a)

/-- The stage function after `|cells| + 1` rounds. -/
def stageOf (w : World) (cells : List Pos) : Pos → Nat :=
  lookupNat (Nat.repeat (stageRound w cells) (cells.length + 1) [])

/-! ## The witness check -/

/-- Lever `p` reads input bit `lk L σ 0 p`. -/
def encOf (L : List Pos) (σ : List Nat) : Nat → Pos → Bool := fun x p => x.testBit (lk L σ 0 p)

/-- Output `f` is shown at `o`: an output kind, and for every case below `2 ^ n` the
simulated state is settled and shows `f x`. -/
def goodOut (I : Instance) (w : World) (enc : Nat → Pos → Bool) (f : Nat → Bool) (o : Pos) : Bool :=
  outB (w o) && (List.range (2 ^ I.n)).all fun x =>
    let s := simulate I.box w (enc x)
    settledOn w s (enc x) I.box.cells && obsAt w o s == f x

/-- Under the bit map `σ` (aligned with the switches `L`) every output has a cell. -/
def mapOk (I : Instance) (w : World) (L : List Pos) (σ : List Nat) : Bool :=
  L.all (fun p => decide (lk L σ 0 p < I.n)) &&
    I.outs.all fun f => (nonAir I.box w).any (goodOut I w (encOf L σ) f)

/-- **The witness check**: support, gate-acyclic with the computed stages, `b` blocks,
`n` switches, and some bit map under which every output is shown. -/
def witOk (I : Instance) (b : Nat) (cells : List (Pos × Nat)) : Bool :=
  let w := witWorld I.box cells
  let nz := nonAir I.box w
  let L := switches I.box w
  supportCheck w nz && gateAcyclicCheck w nz (stageOf w nz) &&
    blocks w I.box.cells == b && L.length == I.n &&
    (tuples I.n L.length).any (mapOk I w L)

theorem isSolid_eq {b : Block} (h : b.isSolid = true) : b = .solid := by
  cases b <;> simp_all [Block.isSolid]

theorem find_good {α : Type} {l : List α} {p : α → Bool} (d : α) (h : ∃ a ∈ l, p a = true) :
    p ((l.find? p).getD d) = true := by
  cases hf : l.find? p with
  | none =>
    obtain ⟨a, ha, hpa⟩ := h
    rw [List.find?_eq_none] at hf
    exact absurd hpa (by simpa using hf a ha)
  | some b => simpa using List.find?_some hf

theorem outCell_of_outB {w : World} {o : Pos} (h : outB (w o) = true) : OutCell w o := by
  unfold OutCell
  cases hw : w o with
  | dust => exact .inl rfl
  | repeater d => exact .inr (.inl ⟨d, rfl⟩)
  | torch a => exact .inr (.inr ⟨a, rfl⟩)
  | _ => rw [hw] at h; cases h

theorem obsAt_eq {w : World} {a b : State} {o : Pos} (ho : outB (w o) = true)
    (hg : GateAgree w a b) (hd : DustAgree w a b) : obsAt w o a = obsAt w o b := by
  unfold obsAt
  cases hw : w o with
  | dust =>
    simp only [Block.isDust, ite_true]
    rw [hd o (by rw [hw]; rfl)]
  | torch _ => simp [Block.isDust, hg o (by simp [isGate, hw])]
  | repeater _ => simp [Block.isDust, hg o (by simp [isGate, hw])]
  | _ => rw [hw] at ho; cases ho

/-- **The witness realizes the instance with `b` blocks.** -/
theorem witOk_sound {I : Instance} {b : Nat} {cells : List (Pos × Nat)} (hp : Periodic I)
    (h : witOk I b cells = true) :
    Realizes I (witWorld I.box cells) ∧ blocks (witWorld I.box cells) I.box.cells = b := by
  simp only [witOk, Bool.and_eq_true, beq_iff_eq, List.any_eq_true] at h
  obtain ⟨⟨⟨⟨hsup, hacyc⟩, hb⟩, hlen⟩, σ, -, hmap⟩ := h
  have hfin : FiniteWorld (witWorld I.box cells) I.box.cells := witWorld_fin _ _
  have hfnz := nonAir_fin hfin
  have hS : Support (witWorld I.box cells) := support_of_check hfnz hsup
  have hst : ∀ input, Staged (witWorld I.box cells) input
      (stageOf (witWorld I.box cells) (nonAir I.box (witWorld I.box cells))) :=
    staged_of_gateAcyclic hS hfnz (gateAcyclic_of_check hfnz hS hacyc)
  simp only [mapOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hmap
  obtain ⟨hlev, hout⟩ := hmap
  refine ⟨⟨fun p hp => witWorld_out hp, ⟨fun _ => false, _, hst _⟩,
    Attached.mk (fun p a ht => isSolid_eq (hS.torch p a ht)) (fun p a ht => isSolid_eq (hS.switch p a ht)),
    fun p ht => isSolid_eq (hS.dust p ht), fun p d ht => isSolid_eq (hS.repeater p d ht),
    switches I.box (witWorld I.box cells), encOf (switches I.box (witWorld I.box cells)) σ,
    I.outs.map (fun f => (((nonAir I.box (witWorld I.box cells)).find?
      (goodOut I (witWorld I.box cells) (encOf (switches I.box (witWorld I.box cells)) σ) f)).getD
        ⟨0, 0, 0⟩, f)),
    LeverList.mk (fun p a ht => ?_) (fun p hp => ?_), (Box.cells_nodup _).filter _, hlen,
    fun p hp => ⟨_, hlev p hp, fun _ => rfl⟩, fun x => settled_exists hfin (hst _), ?_, ?_⟩, hb⟩
  · -- every switch is listed
    have hc : I.box.contains p = true := by
      cases hc : I.box.contains p
      · rw [witWorld_out hc] at ht; cases ht
      · rfl
    exact List.mem_filter.2 ⟨Box.mem_cells_of_contains hc, by rw [ht]; rfl⟩
  · -- only switches are listed
    have hs := (List.mem_filter.1 hp).2
    cases hw : witWorld I.box cells p with
    | switch a => exact ⟨a, rfl⟩
    | _ => rw [hw] at hs; cases hs
  · simp [List.map_map, Function.comp_def]
  · intro of hof
    simp only [List.mem_map] at hof
    obtain ⟨f, hf, rfl⟩ := hof
    have hg := find_good (⟨0, 0, 0⟩ : Pos) (List.any_eq_true.1 (hout f hf))
    simp only [goodOut, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq] at hg
    obtain ⟨hob, hall⟩ := hg
    refine ⟨?_, fun x => ⟨settled_exists hfin (hst _), fun s hs => ?_⟩⟩
    · exact outCell_of_outB hob
    · have hx : x % 2 ^ I.n < 2 ^ I.n := Nat.mod_lt _ (Nat.two_pow_pos _)
      obtain ⟨hset, hobs⟩ := hall _ hx
      have hs0 := settled_of_settledOn hfin hset
      have hs' : Settled (witWorld I.box cells) s
          (encOf (switches I.box (witWorld I.box cells)) σ (x % 2 ^ I.n)) := by
        refine settled_congr_input (fun p a ht => ?_) hs
        have hpL : p ∈ switches I.box (witWorld I.box cells) := by
          have hc : I.box.contains p = true := by
            cases hc : I.box.contains p
            · rw [witWorld_out hc] at ht; cases ht
            · rfl
          exact List.mem_filter.2 ⟨Box.mem_cells_of_contains hc, by rw [ht]; rfl⟩
        simp [encOf, Nat.testBit_mod_two_pow, hlev p hpL]
      obtain ⟨hga, hda⟩ := settled_unique hfin (hst _) hs' hs0
      rw [obsAt_eq hob hga hda, hobs, ← hp f hf x]

/-! ## Optimality -/

/-- `c` is the optimum: some realizing layout has `c` blocks and none has fewer. -/
def IsOpt (I : Instance) (c : Nat) : Prop :=
  (∃ w, Realizes I w ∧ blocks w I.box.cells = c) ∧ ∀ w, Realizes I w → c ≤ blocks w I.box.cells

theorem isOpt_of {I : Instance} {b : Nat} (hno : NoLayoutWithin I b) {w : World}
    (hw : Realizes I w) (hc : blocks w I.box.cells = b + 1) : IsOpt I (b + 1) :=
  ⟨⟨w, hw, hc⟩, fun w' hw' => Nat.not_le.1 fun hle => hno ⟨w', hw', hle⟩⟩

/-- An S2 entry: the tree refutes budget `b`, the witness has `b + 1` blocks. -/
def treeEntryOk2 (I : Instance) (b : Nat) (lemmas : List (List Nat × T2)) (root : T2)
    (cells : List (Pos × Nat)) : Bool :=
  checkS2 I b lemmas root && witOk I (b + 1) cells

/-- An S3 entry. -/
def treeEntryOk3 (I : Instance) (b : Nat) (lemmas : List (List Nat × T3)) (root : T3)
    (cells : List (Pos × Nat)) : Bool :=
  checkS3 I b lemmas root && witOk I (b + 1) cells

/-- **S2 entry ⇒ optimum**, with the witness realizing it. -/
theorem treeEntry2_sound {I : Instance} {b : Nat} {lemmas : List (List Nat × T2)} {root : T2}
    {cells : List (Pos × Nat)} (hp : Periodic I) (h : treeEntryOk2 I b lemmas root cells = true) :
    IsOpt I (b + 1) ∧ Realizes I (witWorld I.box cells) ∧
      blocks (witWorld I.box cells) I.box.cells = b + 1 := by
  simp only [treeEntryOk2, Bool.and_eq_true] at h
  obtain ⟨hw, hc⟩ := witOk_sound hp h.2
  exact ⟨isOpt_of (checkS2_sound h.1) hw hc, hw, hc⟩

/-- **S3 entry ⇒ optimum**, with the witness realizing it. -/
theorem treeEntry3_sound {I : Instance} {b : Nat} {lemmas : List (List Nat × T3)} {root : T3}
    {cells : List (Pos × Nat)} (hp : Periodic I) (h : treeEntryOk3 I b lemmas root cells = true) :
    IsOpt I (b + 1) ∧ Realizes I (witWorld I.box cells) ∧
      blocks (witWorld I.box cells) I.box.cells = b + 1 := by
  simp only [treeEntryOk3, Bool.and_eq_true] at h
  obtain ⟨hw, hc⟩ := witOk_sound hp h.2
  exact ⟨isOpt_of (checkS3_sound h.1) hw hc, hw, hc⟩

/-- The x mirror of an optimal witness is an optimal witness of the same instance. -/
theorem isOpt_mirror_witness {I : Instance} {w : World} {c : Nat} (hw : Realizes I w)
    (hc : blocks w I.box.cells = c) :
    Realizes I (OptCert.mirrorWorld I.box.sx w) ∧ blocks (OptCert.mirrorWorld I.box.sx w) I.box.cells = c :=
  ⟨realizes_mirror hw, by rw [blocks_mirror]; exact hc⟩

/-! ## Input relabelling -/

/-- Little-endian bits to a number. -/
def pack : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + 2 * pack bs

theorem testBit_pack : ∀ (bs : List Bool) (k : Nat), (pack bs).testBit k = bs.getD k false
  | [], k => by simp [pack]
  | b :: bs, 0 => by cases b <;> simp [pack] <;> omega
  | b :: bs, k + 1 => by
    rw [Nat.testBit_succ, show pack (b :: bs) / 2 = pack bs by cases b <;> simp [pack] <;> omega]
    simp [testBit_pack bs k]

theorem pack_lt : ∀ bs : List Bool, pack bs < 2 ^ bs.length
  | [] => by simp [pack]
  | b :: bs => by
    have := pack_lt bs
    simp only [pack, List.length_cons, Nat.pow_succ]
    cases b <;> simp <;> omega

/-- The case read through `σ`: bit `k < n` of `permIn n σ x` is bit `σ k` of `x`. -/
def permIn (n : Nat) (σ : List Nat) (x : Nat) : Nat :=
  pack ((List.range n).map fun k => x.testBit (σ.getD k 0))

theorem testBit_permIn (n : Nat) (σ : List Nat) (x k : Nat) :
    (permIn n σ x).testBit k = (decide (k < n) && x.testBit (σ.getD k 0)) := by
  unfold permIn
  rw [testBit_pack]
  by_cases hk : k < n
  · simp [List.getD_eq_getElem?_getD, hk]
  · simp [List.getD_eq_getElem?_getD, hk]

theorem permIn_lt (n : Nat) (σ : List Nat) (x : Nat) : permIn n σ x < 2 ^ n := by
  have := pack_lt ((List.range n).map fun k => x.testBit (σ.getD k 0))
  simpa [permIn] using this

/-- The instance whose input bit `σ k` plays the role of bit `k` of `I`. -/
def relabelInst (σ : List Nat) (I : Instance) : Instance :=
  ⟨I.box, I.n, I.outs.map fun f => f ∘ permIn I.n σ⟩

/-- **Relabelling transports realizing layouts** (same world, levers re-read). -/
theorem realizes_relabel {I : Instance} {σ : List Nat} (hσ : ∀ k < I.n, σ.getD k 0 < I.n)
    {w : World} (h : Realizes I w) : Realizes (relabelInst σ I) w := by
  obtain ⟨hair, hst, hatt, hdust, hrep, ls, enc, outs, hll, hln, hlen, henc, hex, hmap, hout⟩ := h
  refine ⟨hair, hst, hatt, hdust, hrep, ls, fun x => enc (permIn I.n σ x),
    outs.map (fun of => (of.1, of.2 ∘ permIn I.n σ)), hll, hln, hlen, ?_, fun x => hex _, ?_, ?_⟩
  · intro p hp
    obtain ⟨k, hk, hx⟩ := henc p hp
    refine ⟨σ.getD k 0, hσ k hk, fun x => ?_⟩
    show enc (permIn I.n σ x) p = _
    rw [hx, testBit_permIn, decide_eq_true hk, Bool.true_and]
  · simp only [relabelInst, List.map_map, ← hmap]
    rfl
  · intro of hof
    simp only [List.mem_map] at hof
    obtain ⟨of', hof', rfl⟩ := hof
    obtain ⟨hoc, himp⟩ := hout of' hof'
    exact ⟨hoc, fun x => himp (permIn I.n σ x)⟩

/-- `τ` inverts `σ` on `[0, n)`. -/
def PermOk (n : Nat) (σ τ : List Nat) : Bool :=
  (List.range n).all fun k =>
    decide (σ.getD k 0 < n) && decide (τ.getD k 0 < n) && τ.getD (σ.getD k 0) 0 == k

theorem permOk_spec {n : Nat} {σ τ : List Nat} (h : PermOk n σ τ = true) {k : Nat} (hk : k < n) :
    σ.getD k 0 < n ∧ τ.getD k 0 < n ∧ τ.getD (σ.getD k 0) 0 = k := by
  have := List.all_eq_true.1 h k (List.mem_range.2 hk)
  simpa [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc] using this

theorem permIn_permIn {n : Nat} {σ τ : List Nat} (h : PermOk n σ τ = true) (x : Nat) :
    permIn n σ (permIn n τ x) = x % 2 ^ n := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [testBit_permIn, Nat.testBit_mod_two_pow]
  by_cases hk : k < n
  · obtain ⟨h1, -, h3⟩ := permOk_spec h hk
    rw [decide_eq_true hk, Bool.true_and, testBit_permIn, decide_eq_true h1, Bool.true_and, h3]
    simp
  · simp [hk]

theorem relabel_relabel {I : Instance} {σ τ : List Nat} (hp : Periodic I)
    (h : PermOk I.n σ τ = true) : relabelInst τ (relabelInst σ I) = I := by
  obtain ⟨bx, n, outs⟩ := I
  simp only [relabelInst, List.map_map, Instance.mk.injEq, true_and]
  conv => rhs; rw [← List.map_id outs]
  apply List.map_congr_left
  intro f hf
  funext x
  simp only [Function.comp_apply, id_eq]
  rw [permIn_permIn h]
  exact (hp f hf x).symm

/-- **Relabelling preserves the optimum** (with an inverse). -/
theorem isOpt_relabel {I : Instance} {σ τ : List Nat} {c : Nat} (hp : Periodic I)
    (h : PermOk I.n σ τ = true) (ho : IsOpt I c) : IsOpt (relabelInst σ I) c := by
  have hσ : ∀ k < I.n, σ.getD k 0 < I.n := fun k hk => (permOk_spec h hk).1
  have hτ : ∀ k < (relabelInst σ I).n, τ.getD k 0 < (relabelInst σ I).n :=
    fun k hk => (permOk_spec h hk).2.1
  obtain ⟨⟨w, hw, hc⟩, hlow⟩ := ho
  refine ⟨⟨w, realizes_relabel hσ hw, hc⟩, fun w' hw' => ?_⟩
  have := realizes_relabel hτ hw'
  rw [relabel_relabel hp h] at this
  exact hlow w' this

/-- A mask read through `σ`. -/
def relabelMask (n : Nat) (σ : List Nat) (m : Nat) : Nat :=
  pack ((List.range (2 ^ n)).map fun x => m.testBit (permIn n σ x))

theorem permIn_mod {n : Nat} {σ : List Nat} (hσ : ∀ k < n, σ.getD k 0 < n) (x : Nat) :
    permIn n σ (x % 2 ^ n) = permIn n σ x := by
  unfold permIn
  congr 1
  apply List.map_congr_left
  intro k hk
  rw [Nat.testBit_mod_two_pow, decide_eq_true (hσ k (List.mem_range.1 hk)), Bool.true_and]

theorem ttInst_relabel {bx : Box} {n : Nat} {ms : List Nat} {σ : List Nat}
    (hσ : ∀ k < n, σ.getD k 0 < n) :
    relabelInst σ (ttInst bx n ms) = ttInst bx n (ms.map (relabelMask n σ)) := by
  simp only [relabelInst, ttInst, List.map_map, Instance.mk.injEq, true_and]
  apply List.map_congr_left
  intro m _
  funext x
  have hx : x % 2 ^ n < 2 ^ n := Nat.mod_lt _ (Nat.two_pow_pos _)
  simp only [Function.comp_apply, ttFn, relabelMask, testBit_pack,
    List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hx, Option.map_some,
    Option.getD_some, permIn_mod hσ, Nat.mod_eq_of_lt (permIn_lt n σ x)]

/-- **A library lookup under input renaming**: the canonical optimum carries over to
the query, whose masks are the canonical ones relabelled through `σ`. -/
theorem ttLookup_sound {bx : Box} {n c : Nat} {ms : List Nat} {σ τ : List Nat}
    (h : PermOk n σ τ = true) (ho : IsOpt (ttInst bx n ms) c) :
    IsOpt (ttInst bx n (ms.map (relabelMask n σ))) c := by
  have hσ : ∀ k < n, σ.getD k 0 < n := fun k hk => (permOk_spec h hk).1
  rw [← ttInst_relabel hσ]
  exact isOpt_relabel (ttInst_periodic bx n ms) h ho

/-- The full check of a search-tree entry answering a renamed query. -/
def ttQueryOk3 (bx : Box) (n b : Nat) (ms : List Nat) (lemmas : List (List Nat × T3)) (root : T3)
    (cells : List (Pos × Nat)) (σ τ : List Nat) (qs : List Nat) : Bool :=
  treeEntryOk3 (ttInst bx n ms) b lemmas root cells && PermOk n σ τ && qs == ms.map (relabelMask n σ)

/-- **Search-tree library hit ⇒ the query's optimum.** -/
theorem ttQuery3_sound {bx : Box} {n b : Nat} {ms : List Nat} {lemmas : List (List Nat × T3)}
    {root : T3} {cells : List (Pos × Nat)} {σ τ qs : List Nat}
    (h : ttQueryOk3 bx n b ms lemmas root cells σ τ qs = true) : IsOpt (ttInst bx n qs) (b + 1) := by
  simp only [ttQueryOk3, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨he, hperm⟩, rfl⟩ := h
  exact ttLookup_sound hperm (treeEntry3_sound (ttInst_periodic bx n ms) he).1

/-! ## Kernel examples -/

/-- `a ∧ ¬b` (case 1) read with the inputs swapped is `b ∧ ¬a` (case 2). -/
theorem relabel_andNot : relabelMask 2 [1, 0] 2 = 4 := by decide

theorem permOk_swap : PermOk 2 [1, 0] [1, 0] = true := by decide

/-- The inverter 1x3x2 witness of the library: a north-wall lever, its block, a
south-wall torch on the same block (the torch shows the output). -/
def inverter132Cells : List (Pos × Nat) := [(⟨0, 0, 1⟩, 16), (⟨0, 1, 1⟩, 1), (⟨0, 2, 1⟩, 6)]

/-- The whole inverter entry, checked by the kernel: the root `bound` leaf refutes
budget 2 and the witness realizes the inverter with 3 blocks. -/
theorem inverter132_entry :
    treeEntryOk2 (ttInst ⟨1, 3, 2⟩ 1 [1]) 2 [] (.leaf (.bound 6)) inverter132Cells = true := by
  decide +kernel

/-- The inverter's optimum is 3 blocks (`treeEntry2_sound` on the kernel-checked entry). -/
theorem inverter132_isOpt : IsOpt (ttInst ⟨1, 3, 2⟩ 1 [1]) 3 :=
  (treeEntry2_sound (ttInst_periodic _ _ _) inverter132_entry).1

end RedstoneFormal.Search.Lib
