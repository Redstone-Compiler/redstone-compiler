import RedstoneFormal.TreeLibrary
import RedstoneFormal.Domain.PhiMirror
import RedstoneFormal.Domain.GeoPhiBridge

/-!
# Track L2b: search-tree library entries certify the Φ optimum

`TreeLibrary.lean` proves the *physical* optimum `IsOpt I c` over `Search.Realizes`.
The Exact placer optimises over the solver model Φ. This file relates the two for the
truth-table instances of the library, using the Lean transcription `PhiSol` of
`Domain/PhiMirror.lean`.

**The Φ instance of a truth-table instance** (`ttPins`). Classes are numbers: input bit
`k < n` is class `k`, output `j` is class `n + j` (`ttOn`); cases are `Fin (2 ^ n)` (the
solver grounds `2 ^ n` truth rows); the pins are the free pins `freePins` (levers on the
horizontal boundary, any attachment; outputs anywhere in the box).

**Where the two instance notions differ** (named, each with its direction):

* *Lever sites.* Φ puts levers only on boundary cells (`default_input_sites`);
  `Realizes` allows any cell. Φ is narrower: a physical witness with an interior lever
  is not a Φ solution (the 3x5x3 OR witness of PR #121, see `phiWitOk`).
* *Lever count.* Φ has exactly one lever per input class (rule "입력마다 스위치는 정확히
  하나"); `Realizes` asks for `n` levers each reading some bit `< n`. Φ is narrower.
* *Output kind.* `PhiSol.output` only asks for a cell whose power is the output's truth
  table. The rsdsl `Observe` additionally asks that the cell be dust, a repeater or a
  torch (for outputs that are neither `driving` nor `solid_output`). `PhiObs` adds that
  clause; `Realizes` asks for the same kinds (`OutCell`).
* *Given cells.* `given(c)` is instance data; a free instance has none, so the lower
  direction assumes `∀ c, ¬ J.given c` (`PhiSol` leaves `J.given` unconstrained).
* *Total truth tables.* Search instances have no don't-care rows, no `driving` or
  `solid_output` outputs; `ttPins` has none either.

**Lower direction** (`realizes_of_phi`, proved). A Φ solution of `ttPins`, in either
mode (`ModeOK`), with the hypotheses of G1 (`Reach15`, no `given`, and `GateAcyclic`
from `gate_cycle_check` or the timing rules: `PhiAcyclic`), decodes to a world that
`Realizes` the search instance, with the same block count (`blocks_eq_phiBlocks`). So
"no realizing layout within `b`" refutes every such Φ solution within `b`
(`noPhi_of_noLayout`).

**Upper direction** (`phiWitOk_sound`, proved). `phiWitOk` is a Boolean check of a
stored witness: the support, the gate-acyclic stage function, the bit map of `witOk`,
the boundary lever sites, one lever per class, the two rsdsl bans, the eager Φ
fragment on the simulated power (`soundCheck`, `torchCheck`, `coverageCheck`,
`orderCheck` with a computed contribution list and rank, all re-checked), the timing
rules, the per-case dust clause and foundedness (`physical_founded`, from the settled
simulated states). It yields a Φ solution of the instance with `b` blocks.

`phiOpt_of_treeEntry`: a search-tree entry plus `phiWitOk` gives `PhiOpt`, the Φ
optimum, for mode `m` and flags `fl`.

**`Reach15` discharged** (`phiAdm_of_L`, `phiOptL_of_treeEntry`). With at most 15 blocks
and lazy loop clauses (merged dust) or the default mode's rank order, `Reach15` follows
from Φ, so `PhiOptL` (no `Reach15` hypothesis) holds for the library's budgets.

**The default-Φ NAND** (`nand8_not_default_phi`). A default-mode Φ solution is
`DustExact` (`phi_default_exact`); the physical 8-block NAND is not, so no tree for
`NoLayoutWithin` can certify the default-Φ optimum 9. What suffices is a refutation of
`NoExactLayoutWithin` (`phiOpt_default_of_exact`).

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Search.LibPhi

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search
open RedstoneFormal.Search.Core RedstoneFormal.Geo RedstoneFormal.Search.Lib
open RedstoneFormal.Domain.PhiMirror (Pins Flags PhiSol freePins boxIn boundary)

/-! ## The Φ instance of a truth-table instance -/

/-- Truth tables of the classes: bit `k` for an input class `k < n`, output mask `j` for class `n + j`. -/
def ttOn (n : Nat) (masks : List Nat) (k : Nat) (q : Fin (2 ^ n)) : Bool :=
  if k < n then q.val.testBit k else ttFn n (masks.getD (k - n) 0) q.val

/-- The free-pin Φ instance of `ttInst bx n masks`. -/
def ttPins (bx : Box) (n : Nat) (masks : List Nat) : Pins Nat (Fin (2 ^ n)) (Fin masks.length) :=
  freePins bx.sx bx.sy bx.sz (ttOn n masks) (fun k => k < n) (fun j => n + j.val)

/-- rsdsl `Observe` for a plain output: the observed cell is dust, a repeater or a torch. -/
def PhiObs {Case Out : Type} (P : Pins Nat Case Out) (κ : Pos → Kind Nat) (pw : Case → Pos → Bool) :
    Prop :=
  ∀ o, ∃ c, P.outSite o c ∧ OutCell (decode κ) c ∧ ∀ q, pw q c = P.on (P.outClass o) q

/-- The acyclicity G1 needs: the timing rules with stages on, or a gate-acyclic world
(`ExactTuning::gate_cycle_check`). -/
def PhiAcyclic (cfg : OrderConfig) (fl : Flags) (w : World) : Prop :=
  (fl.timing = true ∧ cfg.StageOn) ∨ ∃ stage, GateAcyclic w stage

/--
**The Φ solutions this file speaks about.** A `PhiSol` of the free truth-table
instance with the `Observe` kind clause, no `given` cells, `Reach15` and
`PhiAcyclic` (the hypotheses of G1).
-/
def PhiAdm (m : Mode) (cfg : OrderConfig) (fl : Flags) (bx : Box) (n : Nat) (masks : List Nat)
    (κ : Pos → Kind Nat) : Prop :=
  ∃ pw J, PhiSol m cfg fl (ttPins bx n masks) κ pw J ∧ PhiObs (ttPins bx n masks) κ pw ∧
    (∀ c, ¬ J.given c) ∧ Reach15 (decode κ) pw ∧ PhiAcyclic cfg fl (decode κ)

/-- The Φ cost: non-air blocks in the box (`PhiMirror.blocks`, the solver's `optimize`). -/
def phiBlocks (bx : Box) (κ : Pos → Kind Nat) : Nat := PhiMirror.blocks bx.sx bx.sy bx.sz κ

/-- `c` is the Φ optimum of the instance in mode `m`. -/
def PhiOpt (m : Mode) (cfg : OrderConfig) (fl : Flags) (bx : Box) (n : Nat) (masks : List Nat)
    (c : Nat) : Prop :=
  (∃ κ, PhiAdm m cfg fl bx n masks κ ∧ phiBlocks bx κ = c) ∧
    ∀ κ, PhiAdm m cfg fl bx n masks κ → c ≤ phiBlocks bx κ

/-! ## Boxes and block counts -/

theorem boxIn_iff (bx : Box) (p : Pos) : boxIn bx.sx bx.sy bx.sz p ↔ bx.contains p = true := by
  simp only [boxIn, Box.contains, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

theorem rsum_eq_sum (n : Nat) (g : Nat → Nat) : OptCert.rsum n g = ((List.range n).map g).sum := by
  induction n with
  | zero => rfl
  | succ n ih => simp [OptCert.rsum, ih, List.range_succ, List.sum_append]

theorem filter_flatMap_length {α : Type} (n : Nat) (F : Nat → List α) (P : α → Bool) :
    (((List.range n).flatMap F).filter P).length =
      ((List.range n).map fun i => ((F i).filter P).length).sum := by
  induction n with
  | zero => rfl
  | succ n ih => simp [List.range_succ, List.flatMap_append, List.filter_append, ih, List.sum_append]

theorem nonAir_eq (b : Block) : PhiMirror.nonAir b = if (b != .air) = true then 1 else 0 := by
  cases b <;> rfl

/-- **The search block count is the Φ cost.** -/
theorem blocks_eq_phiBlocks (bx : Box) (κ : Pos → Kind Nat) :
    blocks (decode κ) bx.cells = phiBlocks bx κ := by
  unfold blocks phiBlocks PhiMirror.blocks OptCert.boxCost Box.cells
  rw [filter_flatMap_length, rsum_eq_sum]
  congr 1
  apply List.map_congr_left
  intro x _
  rw [filter_flatMap_length, rsum_eq_sum]
  congr 1
  apply List.map_congr_left
  intro y _
  rw [rsum_eq_sum]
  induction bx.sz with
  | zero => rfl
  | succ k ih =>
    simp only [List.range_succ, List.map_append, List.filter_append, List.length_append,
      List.sum_append, ih, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, nonAir_eq]
    split <;> simp_all

/-! ## Lower direction: Φ solutions realize the instance -/

theorem map_finRange_get {α β : Type} (l : List α) (g : α → β) :
    (List.finRange l.length).map (fun j => g l[j]) = l.map g := by
  apply List.ext_getElem <;> simp

theorem decode_switch {κ : Pos → Kind Nat} {p : Pos} {a : Attach} (h : decode κ p = .switch a) :
    ∃ k, κ p = .switch a k := by
  unfold decode at h
  cases hk : κ p with
  | switch b k => rw [hk] at h; cases h; exact ⟨k, rfl⟩
  | _ => rw [hk] at h; cases h

theorem outB_of_outCell' {w : World} {o : Pos} (h : OutCell w o) : outB (w o) = true := by
  rcases h with h | ⟨d, h⟩ | ⟨a, h⟩ <;> rw [h] <;> rfl

/-- A truth-table output read at a case below `2 ^ n`: the mask bit of the case itself. -/
theorem ttOn_out {n : Nat} {masks : List Nat} (j : Fin masks.length) (q : Fin (2 ^ n)) :
    ttOn n masks (n + j.val) q = ttFn n masks[j] q.val := by
  simp only [ttOn, show ¬ n + j.val < n by omega, ite_false, Nat.add_sub_cancel_left]
  simp [List.getD_eq_getElem?_getD]

/-- The case of `x` among the solver's `2 ^ n` rows. -/
def caseOf (n x : Nat) : Fin (2 ^ n) := ⟨x % 2 ^ n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩

section Lower

variable {m : Mode} {cfg : OrderConfig} {fl : Flags} {bx : Box} {n : Nat} {masks : List Nat}
  {κ : Pos → Kind Nat} {pw : Fin (2 ^ n) → Pos → Bool} {J : Justification Pos}

theorem phi_air (h : PhiSol m cfg fl (ttPins bx n masks) κ pw J) {p : Pos}
    (hp : bx.contains p = false) : decode κ p = .air := by
  have : κ p = .air := h.box p (by
    show ¬ boxIn bx.sx bx.sy bx.sz p
    rw [boxIn_iff]; simp [hp])
  simp [decode, this, decodeKind]

theorem phi_fin (h : PhiSol m cfg fl (ttPins bx n masks) κ pw J) : FiniteWorld (decode κ) bx.cells := by
  intro p hp
  apply phi_air h
  cases hc : bx.contains p
  · rfl
  · exact absurd (Box.mem_cells_of_contains hc) hp

/-- Lever classes are input bits. -/
theorem phi_class_lt (h : PhiSol m cfg fl (ttPins bx n masks) κ pw J) {c : Pos} {a : Attach} {k : Nat}
    (hc : κ c = .switch a k) : k < n := (h.site c a k hc).2.2

theorem phiAcyclic_gate (h : PhiSol m cfg fl (ttPins bx n masks) κ pw J)
    (ha : PhiAcyclic cfg fl (decode κ)) : ∃ stage, GateAcyclic (decode κ) stage := by
  rcases ha with ⟨ht, hon⟩ | h'
  · exact ⟨_, gateAcyclic_of_timing h.eager hon (h.timing ht)⟩
  · exact h'

/-- The lever input of case `x`: a lever of class `k` reads bit `k`. -/
def encPhi (κ : Pos → Kind Nat) (x : Nat) : Pos → Bool := inputOf κ (fun k (x : Nat) => x.testBit k) x

/-- Φ's power on a lever is the lever input of any case with the same row. -/
theorem phi_input_congr (h : PhiSol m cfg fl (ttPins bx n masks) κ pw J) (x : Nat) :
    ∀ p a, decode κ p = .switch a → pw (caseOf n x) p = encPhi κ x p := by
  intro p a hp
  obtain ⟨k, hk⟩ := decode_switch hp
  have hkn := phi_class_lt h hk
  rw [h.switch _ p a k hk]
  simp [encPhi, inputOf, hk, ttPins, freePins, ttOn, hkn, caseOf, Nat.testBit_mod_two_pow]

/-- What an output cell shows in Φ's decoded state is `Powered`. -/
theorem obsAt_decode (hS : Support (decode κ)) (hm : ModeOK m)
    (hΦ : PhiSA m (decode κ) pw) (h15 : Reach15 (decode κ) pw) (q : Fin (2 ^ n)) {c : Pos}
    (hc : OutCell (decode κ) c) : obsAt (decode κ) c (decodeState (decode κ) (pw q)) = pw q c := by
  unfold obsAt
  rcases hc with hc | ⟨d, hc⟩ | ⟨a, hc⟩
  · simp only [hc, Block.isDust, ite_true]
    exact Bool.eq_iff_iff.2 (by rw [decide_eq_true_iff]; exact level_pos_iff hS hm hΦ h15 q hc)
  · simp [hc, Block.isDust, decodeState]
  · simp [hc, Block.isDust, decodeState]

/--
**Lower direction.** A Φ solution of the free truth-table instance, in a mode with the
forward and repeater-reverse implications (both Φ modes), with the `Observe` kind clause
and the hypotheses of G1 (no `given` cells, `Reach15`, a gate-acyclic world), decodes
to a world that realizes the search instance.
-/
theorem realizes_of_phi (hm : ModeOK m) (h : PhiSol m cfg fl (ttPins bx n masks) κ pw J)
    (hobs : PhiObs (ttPins bx n masks) κ pw) (hgiven : ∀ c, ¬ J.given c)
    (h15 : Reach15 (decode κ) pw) {stage : Pos → Nat} (hacyc : GateAcyclic (decode κ) stage) :
    Realizes (ttInst bx n masks) (decode κ) := by
  have hfin := phi_fin h
  have hS := h.support
  have hΦ := phiSA_of_eager h.eager hgiven
  have hst : ∀ input, Staged (decode κ) input stage := staged_of_gateAcyclic hS hfin hacyc
  -- one lever per input bit
  obtain ⟨lev, hlev⟩ : ∃ lev : Nat → Pos, ∀ k, k < n → ∃ a, κ (lev k) = .switch a k := by
    refine ⟨fun k => if hk : k < n then Classical.choose (h.inputs k hk) else ⟨0, 0, 0⟩, ?_⟩
    intro k hk
    simp only [hk, dite_true]
    exact Classical.choose_spec (h.inputs k hk)
  have hinj : ∀ k k', k < n → k' < n → lev k = lev k' → k = k' := by
    intro k k' hk hk' he
    obtain ⟨a, ha⟩ := hlev k hk
    obtain ⟨a', ha'⟩ := hlev k' hk'
    rw [he, ha'] at ha
    cases ha; rfl
  -- Φ's settled state for case `x`, under the lever input
  have hset : ∀ x, Settled (decode κ) (decodeState (decode κ) (pw (caseOf n x))) (encPhi κ x) :=
    fun x => settled_congr_input (phi_input_congr h x) (settled_of_phi hS hm hΦ h15 _)
  have hset' : ∀ x s, Settled (decode κ) s (encPhi κ x) → Settled (decode κ) s (pw (caseOf n x)) :=
    fun x s hs => settled_congr_input (fun p a hp => (phi_input_congr h x p a hp).symm) hs
  -- the output cells
  obtain ⟨oc, hoc⟩ : ∃ oc : Fin masks.length → Pos, ∀ j, OutCell (decode κ) (oc j) ∧
      ∀ q, pw q (oc j) = ttOn n masks (n + j.val) q := by
    refine ⟨fun j => Classical.choose (hobs j), fun j => ?_⟩
    have := Classical.choose_spec (hobs j)
    exact ⟨this.2.1, this.2.2⟩
  refine ⟨fun p hp => phi_air h hp, ⟨fun _ => false, stage, hst _⟩,
    Attached.mk (fun p a ht => isSolid_eq (hS.torch p a ht)) (fun p a ht => isSolid_eq (hS.switch p a ht)),
    fun p ht => isSolid_eq (hS.dust p ht), fun p d ht => isSolid_eq (hS.repeater p d ht),
    (List.range n).map lev, encPhi κ,
    (List.finRange masks.length).map (fun j => (oc j, ttFn n masks[j])),
    LeverList.mk (fun p a hp => ?_) (fun p hp => ?_), ?_, by simp [ttInst], fun p hp => ?_,
    fun x => ⟨_, hset x⟩, ?_, ?_⟩
  · -- every lever is listed
    obtain ⟨k, hk⟩ := decode_switch hp
    have hkn := phi_class_lt h hk
    obtain ⟨a', ha'⟩ := hlev k hkn
    have := h.unique _ _ _ _ k hk ha'
    exact List.mem_map.2 ⟨k, List.mem_range.2 hkn, this.symm⟩
  · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hp
    obtain ⟨a, ha⟩ := hlev k (List.mem_range.1 hk)
    exact ⟨a, by simp [decode, ha, decodeKind]⟩
  · exact List.pairwise_map.2 (List.nodup_range.imp_of_mem fun hk hk' hne he =>
      hne (hinj _ _ (List.mem_range.1 hk) (List.mem_range.1 hk') he))
  · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hp
    have hkn := List.mem_range.1 hk
    obtain ⟨a, ha⟩ := hlev k hkn
    exact ⟨k, hkn, fun x => by simp [encPhi, inputOf, ha]⟩
  · simp only [List.map_map, Function.comp_def, ttInst]
    exact map_finRange_get masks (ttFn n)
  · intro of hof
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hof
    obtain ⟨hcell, hpow⟩ := hoc j
    refine ⟨hcell, fun x => ⟨⟨_, hset x⟩, fun s hs => ?_⟩⟩
    obtain ⟨hga, hda⟩ := settled_unique hfin (hst _) (hset' x s hs) (settled_of_phi hS hm hΦ h15 (caseOf n x))
    show obsAt (decode κ) (oc j) s = ttFn n masks[j] x
    rw [obsAt_eq (outB_of_outCell' hcell) hga hda, obsAt_decode hS hm hΦ h15 _ hcell, hpow, ttOn_out]
    simp [ttFn, caseOf]

/-- **Φ solutions are realizing layouts of the same cost.** -/
theorem realizes_of_phiAdm (hm : ModeOK m) (h : PhiAdm m cfg fl bx n masks κ) :
    Realizes (ttInst bx n masks) (decode κ) ∧ blocks (decode κ) bx.cells = phiBlocks bx κ := by
  obtain ⟨pw, J, hs, hobs, hgiven, h15, hac⟩ := h
  obtain ⟨stage, hacyc⟩ := phiAcyclic_gate hs hac
  exact ⟨realizes_of_phi hm hs hobs hgiven h15 hacyc, blocks_eq_phiBlocks bx κ⟩

/-- **No realizing layout within `b` ⇒ no Φ solution within `b`.** -/
theorem noPhi_of_noLayout (hm : ModeOK m) {b : Nat} (hno : NoLayoutWithin (ttInst bx n masks) b) :
    ¬ ∃ κ, PhiAdm m cfg fl bx n masks κ ∧ phiBlocks bx κ ≤ b := by
  rintro ⟨κ, hκ, hb⟩
  obtain ⟨hr, hc⟩ := realizes_of_phiAdm hm hκ
  exact hno ⟨decode κ, hr, by show blocks (decode κ) bx.cells ≤ b; rw [hc]; exact hb⟩

/-- The physical optimum bounds every Φ solution from below. -/
theorem phi_lower_of_isOpt (hm : ModeOK m) {c : Nat} (ho : IsOpt (ttInst bx n masks) c)
    (h : PhiAdm m cfg fl bx n masks κ) : c ≤ phiBlocks bx κ := by
  obtain ⟨hr, hc⟩ := realizes_of_phiAdm hm h
  rw [← hc]; exact ho.2 _ hr

end Lower

/-! ## Upper direction: a witness check against Φ -/

/-- The kind of a block; a lever gets class `k`. -/
def toKind (b : Block) (k : Nat) : Kind Nat :=
  match b with
  | .air => .air
  | .solid => .solid
  | .dust => .dust
  | .torch a => .torch a
  | .repeater d => .repeater d
  | .switch a => .switch a k

theorem decodeKind_toKind (b : Block) (k : Nat) : decodeKind (toKind b k) = b := by
  cases b <;> rfl

/-- The witness as a Kind assignment: the lever at `L[i]` carries class `σ[i]`. -/
def witKappa (bx : Box) (cells : List (Pos × Nat)) (σ : List Nat) : Pos → Kind Nat := fun p =>
  toKind (witWorld bx cells p) (lk (switches bx (witWorld bx cells)) σ 0 p)

theorem decode_witKappa (bx : Box) (cells : List (Pos × Nat)) (σ : List Nat) :
    decode (witKappa bx cells σ) = witWorld bx cells := by
  funext p; exact decodeKind_toKind _ _

/-- The simulated state of case `q` under the bit map `σ` (untrusted, re-checked by `settledOn`). -/
def witState (bx : Box) (n : Nat) (cells : List (Pos × Nat)) (σ : List Nat) (q : Fin (2 ^ n)) : State :=
  simulate bx (witWorld bx cells) (encOf (switches bx (witWorld bx cells)) σ q.val)

/-- Φ's power: the physical power of the simulated state (`physPw`). -/
def witPw (bx : Box) (n : Nat) (cells : List (Pos × Nat)) (σ : List Nat) :
    Fin (2 ^ n) → Pos → Bool :=
  fun q => physPw (witWorld bx cells) (witState bx n cells σ q)

/-! ### Contributions and ranks (computed, untrusted, re-checked by `orderCheck`/`coverageCheck`) -/

/-- The relations into `t` from the listed cells. -/
def feedsInto (w : World) (nz : List Pos) (t : Pos) : List (Feed Pos) :=
  nz.flatMap fun s => allSources.flatMap fun f => allSinks.filterMap fun j =>
    if feeds w s t f j then some ⟨s, t, f, j⟩ else none

/-- One contribution per wire (a non-dust source if there is one); every non-dust
relation into a block, plus its dust relations when some powered case needs them. -/
def witContrib {k : Nat} (w : World) (nz : List Pos) (cases : List (Fin k)) (pw : Fin k → Pos → Bool) :
    List (Feed Pos) :=
  nz.flatMap fun t =>
    let ins := feedsInto w nz t
    match w t with
    | .dust | .repeater _ =>
      let wires := ins.filter fun e => e.sink != .solid
      match (wires.filter fun e => e.source != .dust).head? with
      | some e => [e]
      | none => wires.take 1
    | .solid =>
      let solids := ins.filter fun e => e.sink == .solid
      let strong := solids.filter fun e => e.source != .dust
      if cases.all (fun q => !pw q t || strong.any fun e => pw q e.src) then strong else solids
    | _ => []

/-- One longest-path round over the non-repeater contributions. -/
def rankRound (contrib : List (Feed Pos)) (nz : List Pos) (l : List (Pos × Nat)) : List (Pos × Nat) :=
  nz.map fun t => (t, contrib.foldl (fun a e =>
    if e.dst == t && e.sink != .repeater then max a (lookupNat l e.src + 1) else a) 0)

/-- Ranks after `|nz| + 1` rounds. -/
def witRank (contrib : List (Feed Pos)) (nz : List Pos) : List (Pos × Nat) :=
  Nat.repeat (rankRound contrib nz) (nz.length + 1) []

/-- The stage list of `stageOf`. -/
def witStage (w : World) (nz : List Pos) : List (Pos × Nat) :=
  Nat.repeat (stageRound w nz) (nz.length + 1) []

theorem stageOf_eq (w : World) (nz : List Pos) : stageOf w nz = lookupNat (witStage w nz) := rfl

/-! ### The two rsdsl bans and the box rules, as checks -/

def noLockCheck (w : World) (nz : List Pos) : Bool :=
  nz.all fun c =>
    match w c with
    | .repeater d => d.perp.all fun p => w (c.step4 d.opposite) != .repeater p
    | _ => true

def noSwitchSideCheck (w : World) (nz : List Pos) : Bool :=
  nz.all fun c =>
    match w c with
    | .switch a => Dir6.all.all fun d => d == a.dir ||
        ((Attach.all.all fun b => w ((c.step d).step b.dir.opposite) != .torch b) &&
          (Dir4.all.all fun e => !(w (c.step d) == .solid && w ((c.step d).step4 e) == .repeater e.opposite)))
    | _ => true

def repeaterBoxCheck (bx : Box) (w : World) (nz : List Pos) : Bool :=
  nz.all fun c =>
    match w c with
    | .repeater d => bx.contains (c.step4 d) && bx.contains (c.step4 d.opposite)
    | _ => true

def boundaryB (bx : Box) (p : Pos) : Bool :=
  p.x == 0 || p.y == 0 || p.x == (bx.sx : Int) - 1 || p.y == (bx.sy : Int) - 1

/-! ### The check -/

/--
**The Φ witness check under a bit map `σ`** (`L` the levers in box order, lever `L[i]`
of class `σ[i]`): support, a gate-acyclic stage function, `b` blocks, one boundary lever
per input class, settled simulated states with levels at most 15, the repeater box rule,
the two bans, the eager Φ fragment of mode `m` on the simulated power with computed
contributions and ranks within `cfg`, levers carrying their class, every output on a
dust, repeater or torch cell carrying its truth table, and `Reach15`.
-/
def phiWitOkσ (m : Mode) (cfg : OrderConfig) (bx : Box) (n : Nat) (masks : List Nat) (b : Nat)
    (cells : List (Pos × Nat)) (σ : List Nat) : Bool :=
  let w := witWorld bx cells
  let nz := nonAir bx w
  let L := switches bx w
  let cases := List.finRange (2 ^ n)
  let pw := witPw bx n cells σ
  let st := witState bx n cells σ
  let contrib := witContrib w nz cases pw
  let rank := witRank contrib nz
  let stage := witStage w nz
  supportCheck w nz && gateAcyclicCheck w nz (lookupNat stage) &&
    blocks w bx.cells == b && L.length == n &&
    L.all (fun p => decide (lk L σ 0 p < n) && boundaryB bx p) &&
    (List.range n).all (fun k => L.any fun p => lk L σ 0 p == k) &&
    L.all (fun p => L.all fun p' => lk L σ 0 p != lk L σ 0 p' || p == p') &&
    cases.all (fun q => settledOn w (st q) (encOf L σ q.val) bx.cells &&
      bx.cells.all fun p => decide ((st q).level p ≤ 15)) &&
    repeaterBoxCheck bx w nz && noLockCheck w nz && noSwitchSideCheck w nz &&
    soundCheck w nz cases pw m && torchCheck w nz cases pw && coverageCheck w nz cases pw contrib &&
    orderCheck w contrib rank stage &&
    rank.all (fun x => decide (x.2 ≤ cfg.rankLevels)) &&
    stage.all (fun x => decide (x.2 ≤ cfg.stageLevels)) &&
    L.all (fun p => cases.all fun q => pw q p == ttOn n masks (lk L σ 0 p) q) &&
    (List.finRange masks.length).all (fun j => nz.any fun c =>
      outB (w c) && cases.all fun q => pw q c == ttOn n masks (n + j.val) q) &&
    reachCheck w nz cases pw 14

/-- **The Φ witness check**: some bit map passes `phiWitOkσ`. -/
def phiWitOk (m : Mode) (cfg : OrderConfig) (bx : Box) (n : Nat) (masks : List Nat) (b : Nat)
    (cells : List (Pos × Nat)) : Bool :=
  (tuples n (switches bx (witWorld bx cells)).length).any (phiWitOkσ m cfg bx n masks b cells)

/-! ### Soundness of the witness check -/

theorem toKind_switch {b : Block} {k k' : Nat} {a : Attach} (h : toKind b k = .switch a k') :
    b = .switch a ∧ k = k' := by
  cases b <;> simp_all [toKind]

theorem simGates_arr (bx : Box) (w : World) (inp : Pos → Bool) (df : Nat) :
    ∀ (k : Nat) (lit : Array Bool), ∃ l1 l2, simGates bx w inp df k lit = arrState bx l1 l2
  | 0, _ => ⟨_, _, rfl⟩
  | k + 1, lit => by
    simp only [simGates]
    split
    · exact ⟨_, _, rfl⟩
    · exact simGates_arr bx w inp df k _

/-- The simulated state has level 0 outside the box. -/
theorem simulate_level_out {bx : Box} {w : World} {inp : Pos → Bool} {p : Pos}
    (hp : bx.contains p = false) : (simulate bx w inp).level p = 0 := by
  obtain ⟨l1, l2, h⟩ := simGates_arr bx w inp (16 * bx.size + 1) (bx.size + 2) (Array.replicate bx.size false)
  simp only [simulate, h, arrState, hp]
  rfl

theorem physPw_air {w : World} {st : State} {c : Pos} (h : w c = .air) : physPw w st c = false := by
  simp [physPw, h]

theorem kinds_phys {Case : Type} {w : World} {st : Case → State} :
    KindsCover (toElectrical w (fun q => physPw w (st q))) (kindsOf w) (torchesOf w) := by
  intro q c hp
  change physPw w (st q) c = true at hp
  simp only [kindsOf, torchesOf]
  cases hw : w c with
  | air => rw [physPw_air hw] at hp; cases hp
  | solid => exact Or.inl rfl
  | dust => exact Or.inr (Or.inl (Or.inl rfl))
  | torch a => exact Or.inr (Or.inr (Or.inl (by simp [Block.isTorch])))
  | repeater d => exact Or.inr (Or.inl (Or.inr ⟨d, rfl⟩))
  | switch a => exact Or.inr (Or.inr (Or.inr ⟨a, rfl⟩))

section Checks

variable {bx : Box} {w : World}

theorem mem_nonAir (hout : ∀ p, bx.contains p = false → w p = .air) {p : Pos} (hp : w p ≠ .air) :
    p ∈ nonAir bx w := by
  have hc : bx.contains p = true := by
    cases hc : bx.contains p
    · exact absurd (hout p hc) hp
    · rfl
  exact List.mem_filter.2 ⟨Box.mem_cells_of_contains hc, by simpa using hp⟩

theorem noLock_of_check (hout : ∀ p, bx.contains p = false → w p = .air)
    (h : noLockCheck w (nonAir bx w) = true) : PhiMirror.NoRepeaterLock w := by
  rintro c d p hp ⟨h1, h2⟩
  have := List.all_eq_true.1 h c (mem_nonAir hout (by rw [h1]; simp))
  simp only [h1, List.all_eq_true, bne_iff_ne, ne_eq] at this
  exact this p hp h2

theorem noSwitchSide_of_check (hout : ∀ p, bx.contains p = false → w p = .air)
    (h : noSwitchSideCheck w (nonAir bx w) = true) : PhiMirror.NoSwitchSide w := by
  intro c a d hc hd
  have := List.all_eq_true.1 h c (mem_nonAir hout (by rw [hc]; simp))
  simp only [hc, List.all_eq_true, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, bne_iff_ne,
    ne_eq, Bool.not_eq_true', Bool.and_eq_false_iff] at this
  rcases this d (mem_Dir6_all d) with h' | ⟨h1, h2⟩
  · exact absurd h' hd
  · refine ⟨fun b hb => h1 b (mem_Attach_all b) hb, fun e ⟨e1, e2⟩ => ?_⟩
    rcases h2 e (mem_Dir4_all e) with h3 | h3
    · simp [e1] at h3
    · simp [e2] at h3

theorem repeaterBox_of_check (hout : ∀ p, bx.contains p = false → w p = .air)
    (h : repeaterBoxCheck bx w (nonAir bx w) = true) {p : Pos} {d : Dir4} (hp : w p = .repeater d) :
    bx.contains (p.step4 d) = true ∧ bx.contains (p.step4 d.opposite) = true := by
  have := List.all_eq_true.1 h p (mem_nonAir hout (by rw [hp]; simp))
  simpa [hp] using this

theorem boundary_of_check {p : Pos} (h : boundaryB bx p = true) : boundary bx.sx bx.sy p := by
  simp only [boundaryB, Bool.or_eq_true, beq_iff_eq] at h
  unfold boundary
  omega

end Checks

/--
**The checks give a Φ solution.** A world `w` in the box with lever classes `cls`
(levers `L`), settled states `st` with levels at most 15, and the listed checks passed
by its physical power and the computed contributions, ranks and stages, is (as the
Kind assignment `toKind (w p) (cls p)`) an admissible Φ solution of the free
truth-table instance, for every flag setting.
-/
theorem phiAdm_of_checks {m : Mode} {cfg : OrderConfig} (fl : Flags) {bx : Box} {n : Nat}
    {masks : List Nat} {w : World} {cls : Pos → Nat} {L : List Pos} {st : Fin (2 ^ n) → State}
    {inp : Fin (2 ^ n) → Pos → Bool} {contrib : List (Feed Pos)} {rank stage : List (Pos × Nat)}
    (hout : ∀ p, bx.contains p = false → w p = .air)
    (hL : ∀ p a, w p = .switch a → p ∈ L) (hLsw : ∀ p ∈ L, ∃ a, w p = .switch a)
    (h1 : supportCheck w (nonAir bx w) = true)
    (h2 : gateAcyclicCheck w (nonAir bx w) (lookupNat stage) = true)
    (h5 : L.all (fun p => decide (cls p < n) && boundaryB bx p) = true)
    (h6 : (List.range n).all (fun k => L.any fun p => cls p == k) = true)
    (h7 : L.all (fun p => L.all fun p' => cls p != cls p' || p == p') = true)
    (h8 : ∀ q, Settled w (st q) (inp q)) (hlev : ∀ q p, (st q).level p ≤ 15)
    (h9 : repeaterBoxCheck bx w (nonAir bx w) = true)
    (h10 : noLockCheck w (nonAir bx w) = true) (h11 : noSwitchSideCheck w (nonAir bx w) = true)
    (h12 : soundCheck w (nonAir bx w) (List.finRange (2 ^ n)) (fun q => physPw w (st q)) m = true)
    (h13 : torchCheck w (nonAir bx w) (List.finRange (2 ^ n)) (fun q => physPw w (st q)) = true)
    (h14 : coverageCheck w (nonAir bx w) (List.finRange (2 ^ n)) (fun q => physPw w (st q))
      contrib = true)
    (h15 : orderCheck w contrib rank stage = true)
    (h16 : rank.all (fun x => decide (x.2 ≤ cfg.rankLevels)) = true)
    (h17 : stage.all (fun x => decide (x.2 ≤ cfg.stageLevels)) = true)
    (h18 : L.all (fun p => (List.finRange (2 ^ n)).all fun q =>
      physPw w (st q) p == ttOn n masks (cls p) q) = true)
    (h19 : (List.finRange masks.length).all (fun j => (nonAir bx w).any fun c =>
      outB (w c) && (List.finRange (2 ^ n)).all fun q =>
        physPw w (st q) c == ttOn n masks (n + j.val) q) = true)
    (h20 : reachCheck w (nonAir bx w) (List.finRange (2 ^ n)) (fun q => physPw w (st q)) 14 = true) :
    PhiAdm m cfg fl bx n masks (fun p => toKind (w p) (cls p)) := by
  have hd : decode (fun p => toKind (w p) (cls p)) = w := funext fun p => decodeKind_toKind _ _
  have hfin : FiniteWorld w bx.cells := by
    intro p hp
    apply hout
    cases hc : bx.contains p
    · rfl
    · exact absurd (Box.mem_cells_of_contains hc) hp
  have hfnz := nonAir_fin hfin
  have hS : Support w := support_of_check hfnz h1
  have hacyc : GateAcyclic w (lookupNat stage) := gateAcyclic_of_check hfnz hS h2
  have hcases : ∀ q, q ∈ List.finRange (2 ^ n) := List.mem_finRange
  have hsw : ∀ {c a k}, toKind (w c) (cls c) = .switch a k → c ∈ L ∧ w c = .switch a ∧ cls c = k :=
    fun hc => let h' := toKind_switch hc; ⟨hL _ _ h'.1, h'.1, h'.2⟩
  have hLc : ∀ p ∈ L, cls p < n ∧ boundaryB bx p = true := fun p hp => by
    simpa using List.all_eq_true.1 h5 p hp
  have hcont : ∀ {c}, w c ≠ .air → bx.contains c = true := fun {c} hc => by
    cases h' : bx.contains c
    · exact absurd (hout c h') hc
    · rfl
  have hE : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w (fun q => physPw w (st q)))
      (listJ contrib rank stage) :=
    ⟨sound_of_check hfnz hS hcases h12, torch_of_check hfnz hcases h13, strongExplained_geo,
      order_of_check cfg h15,
      torchStage_of_check hfnz cfg (by simp only [gateAcyclicCheck, Bool.and_eq_true] at h2; exact h2.2),
      bounded_of_check cfg h16 h17, coverage_of_check hfnz hcases h14, fun _ _ h => h.elim, kinds_phys⟩
  refine ⟨fun q => physPw w (st q), listJ contrib rank stage, ?_, ?_, fun _ h => h.elim, ?_,
    Or.inr ⟨_, by rw [hd]; exact hacyc⟩⟩
  · refine ⟨fun p hp => ?_, fun p d hp => ?_, by rw [hd]; exact hS, by rw [hd]; exact noLock_of_check hout h10,
      by rw [hd]; exact noSwitchSide_of_check hout h11, by rw [hd]; exact hE, fun q c a k hc => ?_,
      fun c a k hc => ?_, fun k hk => ?_, fun c c' a a' k hc hc' => ?_, fun o => ?_, fun _ => ?_,
      fun _ q => ?_, fun _ => ?_⟩
    · have : bx.contains p = false := by
        cases h' : bx.contains p
        · rfl
        · exact absurd ((boxIn_iff bx p).2 h') hp
      simp [hout p this, toKind]
    · have hw : w p = .repeater d := by
        cases hwp : w p <;> simp_all [toKind]
      obtain ⟨h1', h2'⟩ := repeaterBox_of_check hout h9 hw
      exact ⟨(boxIn_iff bx _).2 h1', (boxIn_iff bx _).2 h2'⟩
    · obtain ⟨hcL, -, rfl⟩ := hsw hc
      have := List.all_eq_true.1 (List.all_eq_true.1 h18 c hcL) q (hcases q)
      show physPw w (st q) c = ttOn n masks (cls c) q
      simpa using this
    · obtain ⟨hcL, hw, rfl⟩ := hsw hc
      obtain ⟨hlt, hb⟩ := hLc c hcL
      exact ⟨(boxIn_iff bx c).2 (hcont (by rw [hw]; simp)), boundary_of_check hb, hlt⟩
    · have := List.all_eq_true.1 h6 k (List.mem_range.2 hk)
      obtain ⟨p, hp, hpk⟩ := List.any_eq_true.1 this
      obtain ⟨a, ha⟩ := hLsw p hp
      refine ⟨p, a, ?_⟩
      simp only [ha, toKind, beq_iff_eq.1 hpk]
    · obtain ⟨hcL, -, rfl⟩ := hsw hc
      obtain ⟨hcL', -, he⟩ := hsw hc'
      have := List.all_eq_true.1 (List.all_eq_true.1 h7 c hcL) c' hcL'
      simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at this
      rcases this with h' | h'
      · exact absurd he.symm h'
      · exact h'
    · obtain ⟨c, hc, hout'⟩ := List.any_eq_true.1 (List.all_eq_true.1 h19 o (List.mem_finRange o))
      simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hout'
      exact ⟨c, (boxIn_iff bx c).2 (contains_of_mem_cells (List.mem_filter.1 hc).1),
        fun q => hout'.2 q (hcases q)⟩
    · rw [hd]
      refine ⟨fun e hf => ?_, fun _ _ hg => hg.elim⟩
      have := hacyc.1 e.src e.dst e.source e.sink hf
      show lookupNat stage e.src + _ ≤ lookupNat stage e.dst
      split
      · next hj => have := this.2 hj; omega
      · omega
    · rw [hd]; exact physical_founded hS hacyc.1 h8 hlev q
    · rw [hd]; exact phys_dustCovered hS h8
  · intro o
    obtain ⟨c, hc, hout'⟩ := List.any_eq_true.1 (List.all_eq_true.1 h19 o (List.mem_finRange o))
    simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hout'
    refine ⟨c, (boxIn_iff bx c).2 (contains_of_mem_cells (List.mem_filter.1 hc).1), ?_,
      fun q => hout'.2 q (hcases q)⟩
    rw [hd]; exact outCell_of_outB hout'.1
  · rw [hd]; exact reach15_of_check hfnz hcases h20

theorem mem_switches_iff {bx : Box} {w : World} {p : Pos} :
    p ∈ switches bx w ↔ p ∈ bx.cells ∧ switchB (w p) = true := List.mem_filter

/-- **The Φ witness check is sound**: the witness under `σ` is an admissible Φ solution
of the free truth-table instance with `b` blocks, for every flag setting. -/
theorem phiWitOkσ_sound {m : Mode} {cfg : OrderConfig} (fl : Flags) {bx : Box} {n : Nat}
    {masks : List Nat} {b : Nat} {cells : List (Pos × Nat)} {σ : List Nat}
    (h : phiWitOkσ m cfg bx n masks b cells σ = true) :
    PhiAdm m cfg fl bx n masks (witKappa bx cells σ) ∧ phiBlocks bx (witKappa bx cells σ) = b := by
  simp only [phiWitOkσ, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, -⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩,
    h14⟩, h15⟩, h16⟩, h17⟩, h18⟩, h19⟩, h20⟩ := h
  have hfin := witWorld_fin bx cells
  have hout : ∀ p, bx.contains p = false → witWorld bx cells p = .air := fun p hp => witWorld_out hp
  simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h8
  refine ⟨phiAdm_of_checks fl (cls := lk (switches bx (witWorld bx cells)) σ 0)
    (inp := fun q => encOf (switches bx (witWorld bx cells)) σ q.val) hout
    (fun p a hp => ?_) (fun p hp => ?_) h1 h2 h5 h6 h7
    (fun q => settled_of_settledOn hfin (h8 q (List.mem_finRange q)).1) (fun q p => ?_)
    h9 h10 h11 h12 h13 h14 h15 h16 h17 h18 h19 h20, ?_⟩
  · have hc : bx.contains p = true := by
      cases hc : bx.contains p
      · rw [hout p hc] at hp; cases hp
      · rfl
    exact mem_switches_iff.2 ⟨Box.mem_cells_of_contains hc, by rw [hp]; rfl⟩
  · have hs := (mem_switches_iff.1 hp).2
    cases hw : witWorld bx cells p with
    | switch a => exact ⟨a, rfl⟩
    | _ => rw [hw] at hs; cases hs
  · by_cases hp : p ∈ bx.cells
    · exact (h8 q (List.mem_finRange q)).2 p hp
    · have hc : bx.contains p = false := by
        cases hc : bx.contains p
        · rfl
        · exact absurd (Box.mem_cells_of_contains hc) hp
      show (witState bx n cells σ q).level p ≤ 15
      rw [witState, simulate_level_out hc]; omega
  · rw [← blocks_eq_phiBlocks, decode_witKappa]; exact h3

/-- **The Φ witness check is sound** (some bit map). -/
theorem phiWitOk_sound {m : Mode} {cfg : OrderConfig} (fl : Flags) {bx : Box} {n : Nat}
    {masks : List Nat} {b : Nat} {cells : List (Pos × Nat)}
    (h : phiWitOk m cfg bx n masks b cells = true) :
    ∃ κ, PhiAdm m cfg fl bx n masks κ ∧ phiBlocks bx κ = b ∧ decode κ = witWorld bx cells := by
  obtain ⟨σ, -, hσ⟩ := List.any_eq_true.1 h
  obtain ⟨h1, h2⟩ := phiWitOkσ_sound fl hσ
  exact ⟨_, h1, h2, decode_witKappa bx cells σ⟩

/-! ## The Φ optimum -/

section Opt

variable {m : Mode} {cfg : OrderConfig} {bx : Box} {n : Nat} {masks : List Nat} {b : Nat}

/-- A refuted budget and a Φ witness one above it: the Φ optimum. -/
theorem phiOpt_of (hm : ModeOK m) (fl : Flags) (hno : NoLayoutWithin (ttInst bx n masks) b)
    {cells : List (Pos × Nat)} (hw : phiWitOk m cfg bx n masks (b + 1) cells = true) :
    PhiOpt m cfg fl bx n masks (b + 1) := by
  obtain ⟨κ, hκ, hc, -⟩ := phiWitOk_sound fl hw
  refine ⟨⟨κ, hκ, hc⟩, fun κ' hκ' => Nat.not_le.1 fun hle => ?_⟩
  exact noPhi_of_noLayout hm hno ⟨κ', hκ', hle⟩

/-- **Search-tree entry (S3) + Φ witness check ⇒ the Φ optimum** of the instance in mode
`m` (both modes: `modeOK_formula`, `modeOK_mergedDust`), for every flag setting. The
physical optimum is the same number (`treeEntry3_sound`). -/
theorem phiOpt_of_treeEntry (hm : ModeOK m) (fl : Flags) {lemmas : List (List Nat × T3)} {root : T3}
    {cells : List (Pos × Nat)} (he : treeEntryOk3 (ttInst bx n masks) b lemmas root cells = true)
    (hw : phiWitOk m cfg bx n masks (b + 1) cells = true) :
    PhiOpt m cfg fl bx n masks (b + 1) ∧ IsOpt (ttInst bx n masks) (b + 1) := by
  refine ⟨?_, (treeEntry3_sound (ttInst_periodic _ _ _) he).1⟩
  simp only [treeEntryOk3, Bool.and_eq_true] at he
  exact phiOpt_of hm fl (checkS3_sound he.1) hw

/-- `phiOpt_of_treeEntry` for an S2 tree. -/
theorem phiOpt_of_treeEntry2 (hm : ModeOK m) (fl : Flags) {lemmas : List (List Nat × T2)} {root : T2}
    {cells : List (Pos × Nat)} (he : treeEntryOk2 (ttInst bx n masks) b lemmas root cells = true)
    (hw : phiWitOk m cfg bx n masks (b + 1) cells = true) :
    PhiOpt m cfg fl bx n masks (b + 1) := by
  simp only [treeEntryOk2, Bool.and_eq_true] at he
  exact phiOpt_of hm fl (checkS2_sound he.1) hw

/-- **A renamed query** (`ttQueryOk3`): the Φ optimum of the query, with the witness
re-checked against the query's own masks (`phiWitOk` finds the query's bit map). -/
theorem phiOpt_of_query (hm : ModeOK m) (fl : Flags) {ms : List Nat} {lemmas : List (List Nat × T3)}
    {root : T3} {cells : List (Pos × Nat)} {σ τ qs : List Nat}
    (hq : ttQueryOk3 bx n b ms lemmas root cells σ τ qs = true)
    (hw : phiWitOk m cfg bx n qs (b + 1) cells = true) :
    PhiOpt m cfg fl bx n qs (b + 1) := by
  have ho := ttQuery3_sound hq
  obtain ⟨κ, hκ, hc, -⟩ := phiWitOk_sound fl hw
  exact ⟨⟨κ, hκ, hc⟩, fun κ' hκ' => phi_lower_of_isOpt hm ho hκ'⟩

/-- The Φ optimum of the S3 entry check together with the Φ witness check, as one Boolean. -/
def phiEntryOk3 (m : Mode) (cfg : OrderConfig) (bx : Box) (n b : Nat) (masks : List Nat)
    (lemmas : List (List Nat × T3)) (root : T3) (cells : List (Pos × Nat)) : Bool :=
  treeEntryOk3 (ttInst bx n masks) b lemmas root cells && phiWitOk m cfg bx n masks (b + 1) cells

theorem phiEntryOk3_sound (hm : ModeOK m) (fl : Flags) {lemmas : List (List Nat × T3)} {root : T3}
    {cells : List (Pos × Nat)} (h : phiEntryOk3 m cfg bx n b masks lemmas root cells = true) :
    PhiOpt m cfg fl bx n masks (b + 1) := by
  simp only [phiEntryOk3, Bool.and_eq_true] at h
  exact (phiOpt_of_treeEntry hm fl h.1 h.2).1

end Opt

/-! ## The default-Φ NAND mismatch (physical 8, default Φ 9)

A default-mode (`Mode.formula`) Φ solution grounds the dust reverse implication: a
powered dust has every relation into it delivering. Through G1 this becomes a property
of the decoded world in every settled state (`phi_default_exact`): `DustExact`. The
physical 8-block NAND violates it (one torch off, the other on, the dust between them
lit), so it is no default-Φ solution (`nand8_not_default_phi`), and a search tree for
`NoLayoutWithin` (all physical layouts) can never certify the default-Φ optimum 9 at
budget 8: `NoLayoutWithin I 8` is false. What a tree must refute instead is
`NoExactLayoutWithin I 8` (physical layouts that also satisfy `DustExact`), and
`phiOpt_default_of_exact` shows that this suffices.
-/

/-- Every relation into a lit dust delivers, in every settled state (the physical
reading of the default mode's dust reverse implication). -/
def DustExact (w : World) : Prop :=
  ∀ inp st, Settled w st inp → ∀ s t f, feeds w s t f .dust = true → st.level t > 0 →
    physDelivers w st s f .dust = true

/-- No realizing layout within `b` blocks satisfies `DustExact`. -/
def NoExactLayoutWithin (I : Instance) (b : Nat) : Prop :=
  ¬ ∃ w, Realizes I w ∧ DustExact w ∧ blocks w I.box.cells ≤ b

theorem testBit_pack_range (n : Nat) (g : Nat → Bool) {k : Nat} (hk : k < n) :
    (pack ((List.range n).map g)).testBit k = g k := by
  rw [testBit_pack]
  simp [List.getD_eq_getElem?_getD, hk]

section Default

variable {cfg : OrderConfig} {fl : Flags} {bx : Box} {n : Nat} {masks : List Nat}
  {κ : Pos → Kind Nat}

/-- **A default-Φ solution is `DustExact`** (with the hypotheses of G1). -/
theorem phi_default_exact (h : PhiAdm Mode.formula cfg fl bx n masks κ) : DustExact (decode κ) := by
  obtain ⟨pw, J, hs, -, hgiven, h15, hac⟩ := h
  obtain ⟨stage, hacyc⟩ := phiAcyclic_gate hs hac
  have hfin := phi_fin hs
  have hS := hs.support
  have hΦ := phiSA_of_eager hs.eager hgiven
  have hm := modeOK_formula
  obtain ⟨lev, hlev⟩ : ∃ lev : Nat → Pos, ∀ k, k < n → ∃ a, κ (lev k) = .switch a k := by
    refine ⟨fun k => if hk : k < n then Classical.choose (hs.inputs k hk) else ⟨0, 0, 0⟩, ?_⟩
    intro k hk
    simp only [hk, dite_true]
    exact Classical.choose_spec (hs.inputs k hk)
  intro inp st hst s t f hfeed hlit
  -- the case whose lever input is `inp`
  let x := pack ((List.range n).map fun k => inp (lev k))
  have hx : ∀ p a, decode κ p = .switch a → inp p = encPhi κ x p := by
    intro p a hp
    obtain ⟨k, hk⟩ := decode_switch hp
    have hkn := phi_class_lt hs hk
    obtain ⟨a', ha'⟩ := hlev k hkn
    have hpe := hs.unique _ _ _ _ k hk ha'
    unfold encPhi inputOf
    rw [hk]
    show inp p = (pack ((List.range n).map fun k => inp (lev k))).testBit k
    rw [testBit_pack_range n _ hkn, ← hpe]
  let q := caseOf n x
  have hst' : Settled (decode κ) st (pw q) :=
    settled_congr_input (fun p a hp => (hx p a hp).trans (phi_input_congr hs x p a hp).symm) hst
  obtain ⟨hga, hda⟩ := settled_unique hfin (staged_of_gateAcyclic hS hfin hacyc _) hst'
    (settled_of_phi hS hm hΦ h15 q)
  have ht := feeds_dust_dst hfeed
  have hpt : pw q t = true := by
    rw [← level_pos_iff hS hm hΦ h15 q ht, ← hda t (by rw [ht]; rfl)]; exact hlit
  have hrev := ((hs.eager.sound ⟨s, t, f, .dust⟩ q hfeed (fun h => h.2)).2 rfl hpt)
  simp only [Electrical.delivered, toElectrical] at hrev
  cases f with
  | dust =>
    have hsd := feeds_dust_src hfeed
    simp only [physDelivers, decide_eq_true_eq]
    rw [hda s (by rw [hsd]; rfl)]
    exact (level_pos_iff hS hm hΦ h15 q hsd).2 (by simpa using hrev)
  | solid =>
    simp only [physDelivers]
    rw [strongPowered_congr hga, ← strong_eq]
    have hl : (decodeState (decode κ) (pw q)).lit = pw q := rfl
    rw [hl]
    simpa using hrev
  | torch =>
    simp only [physDelivers]
    rw [hga s (isGate_of_feeds hfeed (Or.inl rfl))]
    simpa [decodeState] using hrev
  | repeater =>
    simp only [physDelivers]
    rw [hga s (isGate_of_feeds hfeed (Or.inr (Or.inl rfl)))]
    simpa [decodeState] using hrev
  | switch =>
    simp only [physDelivers]
    rw [hga s (isGate_of_feeds hfeed (Or.inr (Or.inr rfl)))]
    simpa [decodeState] using hrev

/-- **What a tree must refute for the default-Φ optimum**: realizing layouts that are
also `DustExact`. With a default-Φ witness one block above, that is the default-Φ optimum. -/
theorem phiOpt_default_of_exact (fl : Flags) {b : Nat}
    (hno : NoExactLayoutWithin (ttInst bx n masks) b) {cells : List (Pos × Nat)}
    (hw : phiWitOk Mode.formula cfg bx n masks (b + 1) cells = true) :
    PhiOpt Mode.formula cfg fl bx n masks (b + 1) := by
  obtain ⟨κ, hκ, hc, -⟩ := phiWitOk_sound fl hw
  refine ⟨⟨κ, hκ, hc⟩, fun κ' hκ' => Nat.not_le.1 fun hle => hno ?_⟩
  obtain ⟨hr, hb⟩ := realizes_of_phiAdm modeOK_formula hκ'
  exact ⟨decode κ', hr, phi_default_exact hκ', by show blocks _ bx.cells ≤ b; rw [hb]; exact hle⟩

/-- A physical refutation is also a `DustExact` one (so `NoExactLayoutWithin` is the weaker claim). -/
theorem noExact_of_noLayout {I : Instance} {b : Nat} (h : NoLayoutWithin I b) :
    NoExactLayoutWithin I b :=
  fun ⟨w, hr, _, hb⟩ => h ⟨w, hr, hb⟩

end Default

/-! ### The 8-block NAND -/

/-- The library's 2x4x3 NAND witness (merged-dust entry): two east-wall levers on blocks
under two floor torches, one dust between the torches. -/
def nand8Cells : List (Pos × Nat) :=
  [(⟨0, 0, 0⟩, 13), (⟨0, 2, 0⟩, 13), (⟨1, 0, 0⟩, 1), (⟨1, 0, 1⟩, 3), (⟨1, 1, 0⟩, 1), (⟨1, 1, 1⟩, 2),
    (⟨1, 2, 0⟩, 1), (⟨1, 2, 1⟩, 3)]

def nand8Box : Box := ⟨2, 4, 3⟩

def nand8World : World := witWorld nand8Box nand8Cells

/-- Lever `(0, 0, 0)` on, lever `(0, 2, 0)` off. -/
def nand8Inp (p : Pos) : Bool := p == ⟨0, 0, 0⟩

def nand8St : State := simulate nand8Box nand8World nand8Inp

theorem nand8_settled : Settled nand8World nand8St nand8Inp :=
  settled_of_settledOn (witWorld_fin _ _) (by decide +kernel)

/-- The torch on the powered block is off, yet the dust it feeds is lit by the other torch. -/
theorem nand8_violation :
    feeds nand8World ⟨1, 0, 1⟩ ⟨1, 1, 1⟩ .torch .dust = true ∧ nand8St.level ⟨1, 1, 1⟩ > 0 ∧
      physDelivers nand8World nand8St ⟨1, 0, 1⟩ .torch .dust = false := by
  decide +kernel

theorem nand8_not_exact : ¬ DustExact nand8World := by
  intro h
  obtain ⟨hf, hl, hd⟩ := nand8_violation
  have := h _ _ nand8_settled _ _ _ hf hl
  rw [hd] at this; cases this

/-- **The 8-block NAND is no default-Φ solution**, whatever the lever classes, flags and
configuration: the default mode's dust reverse implication fails in the case `a ∧ ¬b`. -/
theorem nand8_not_default_phi {cfg : OrderConfig} {fl : Flags} {κ : Pos → Kind Nat}
    (hκ : decode κ = nand8World) : ¬ PhiAdm Mode.formula cfg fl nand8Box 2 [7] κ := by
  intro h
  have := phi_default_exact h
  rw [hκ] at this
  exact nand8_not_exact this

/-! ## Lever sites: an interior lever is never a free-pin Φ solution -/

/-- A world with a lever off the horizontal boundary is the decoding of no free-pin Φ
solution (rule "입력 핀": `default_input_sites`). The 3x5x3 OR witness of the library
(lever at `(1, 2, 1)`) is such a world, so its entry certifies the physical optimum only. -/
theorem interior_lever_not_phi {m : Mode} {cfg : OrderConfig} {fl : Flags} {bx : Box} {n : Nat}
    {masks : List Nat} {κ : Pos → Kind Nat} {pw : Fin (2 ^ n) → Pos → Bool} {J : Justification Pos}
    {p : Pos} {a : Attach} (hp : decode κ p = .switch a) (hb : ¬ boundary bx.sx bx.sy p) :
    ¬ PhiSol m cfg fl (ttPins bx n masks) κ pw J := by
  intro h
  obtain ⟨k, hk⟩ := decode_switch hp
  exact hb (h.site p a k hk).2.1

/-! ## Kernel examples -/

/-- Rust's default `rank_levels = stage_levels = 24`, default dust. -/
def cfgDefault : OrderConfig := ⟨24, 24, false⟩

/-- The same with `lazy_dust_merge`. -/
def cfgMerged : OrderConfig := ⟨24, 24, true⟩

/-- The library's inverter witness is a default-mode Φ solution (kernel-checked). -/
theorem inverter132_phiWit : phiWitOk Mode.formula cfgDefault ⟨1, 3, 2⟩ 1 [1] 3 inverter132Cells = true := by
  decide +kernel

/-- The library's inverter witness is a merged-mode Φ solution (kernel-checked). -/
theorem inverter132_phiWit_merged :
    phiWitOk Mode.mergedDust cfgMerged ⟨1, 3, 2⟩ 1 [1] 3 inverter132Cells = true := by
  decide +kernel

/-- **The inverter's Φ optimum is 3 blocks** in the default mode, for every flag setting
(kernel-checked entry, `phiOpt_of_treeEntry2`). -/
theorem inverter132_phiOpt (fl : Flags) : PhiOpt Mode.formula cfgDefault fl ⟨1, 3, 2⟩ 1 [1] 3 :=
  phiOpt_of_treeEntry2 modeOK_formula fl inverter132_entry inverter132_phiWit

/-- … and in the merged-dust mode. -/
theorem inverter132_phiOpt_merged (fl : Flags) : PhiOpt Mode.mergedDust cfgMerged fl ⟨1, 3, 2⟩ 1 [1] 3 :=
  phiOpt_of_treeEntry2 modeOK_mergedDust fl inverter132_entry inverter132_phiWit_merged

/-- The NAND 2x4x3 witness is a merged-mode Φ solution (kernel-checked). -/
theorem nand8_phiWit_merged : phiWitOk Mode.mergedDust cfgMerged nand8Box 2 [7] 8 nand8Cells = true := by
  decide +kernel

/-- The library's NAND 2x4x3 entry (root `bound` leaf at budget 7, kernel-checked). -/
theorem nand8_entry : treeEntryOk2 (ttInst nand8Box 2 [7]) 7 [] (.leaf (.bound 6)) nand8Cells = true := by
  decide +kernel

/-- **NAND2 in 2x4x3: the merged-dust Φ optimum is 8 blocks**, for every flag setting. -/
theorem nand8_phiOpt_merged (fl : Flags) : PhiOpt Mode.mergedDust cfgMerged fl nand8Box 2 [7] 8 :=
  phiOpt_of_treeEntry2 modeOK_mergedDust fl nand8_entry nand8_phiWit_merged

/-- The same witness fails the default-mode check (`nand8_not_default_phi` is the semantic statement). -/
theorem nand8_phiWit_default_fails : phiWitOk Mode.formula cfgDefault nand8Box 2 [7] 8 nand8Cells = false := by
  decide +kernel

/-! ## Discharging `Reach15` for small layouts

`Reach15` (every lit dust within 14 dust steps of a driven dust) is a hypothesis of
G1. For the library's budgets it follows from Φ itself: a lit dust reaches a driven
dust in some number of steps (from the lazy loop clauses, `reach_of_founded`, or in the
default mode from the rank order, `dust_driver`), and a shortest such path visits
distinct dust cells, so with at most 15 blocks it has at most 14 steps
(`reach14_of_reach`). `PhiAdmL` drops `Reach15`; `phiAdm_of_L` gives it back when the
layout has at most 15 blocks and Φ is lazy (`fl.lazy`) or default-mode with ranks on.
-/

section Reach

variable {w : World} {lit : Pos → Bool}

/-- `c` is exactly `k` dust steps from a driven dust. -/
def ExactReach (w : World) (lit : Pos → Bool) (k : Nat) (c : Pos) : Prop :=
  reach w lit k c = true ∧ ∀ j, j < k → reach w lit j c = false

theorem exists_exact {c : Pos} : ∀ {k : Nat}, reach w lit k c = true → ∃ j, j ≤ k ∧ ExactReach w lit j c
  | 0, h => ⟨0, Nat.le_refl _, h, fun _ hj => absurd hj (Nat.not_lt_zero _)⟩
  | k + 1, h => by
    cases hk : reach w lit k c
    · refine ⟨k + 1, Nat.le_refl _, h, fun j hj => ?_⟩
      cases hjc : reach w lit j c
      · rfl
      · rw [reach_mono (by omega) hjc] at hk; cases hk
    · obtain ⟨j, hj, he⟩ := exists_exact hk
      exact ⟨j, by omega, he⟩

theorem exact_unique {c : Pos} {i j : Nat} (hi : ExactReach w lit i c) (hj : ExactReach w lit j c) :
    i = j := by
  rcases Nat.lt_trichotomy i j with h | h | h
  · have := hi.1; rw [hj.2 i h] at this; cases this
  · exact h
  · have := hj.1; rw [hi.2 j h] at this; cases this

/-- A cell exactly `k + 1` steps away has a dust neighbour exactly `k` steps away. -/
theorem exact_pred {c : Pos} {k : Nat} (h : ExactReach w lit (k + 1) c) :
    ∃ n, (w n).isDust = true ∧ ExactReach w lit k n := by
  have h1 := h.1
  have h0 := h.2 k (Nat.lt_succ_self k)
  simp only [reach, h0, Bool.false_or, List.any_eq_true] at h1
  obtain ⟨n, hn, hnk⟩ := h1
  refine ⟨n, mem_dustNeighbors_isDust hn, hnk, fun j hj => ?_⟩
  cases hjn : reach w lit j n
  · rfl
  · have : reach w lit (j + 1) c = true := by
      simp only [reach, Bool.or_eq_true, List.any_eq_true]
      exact Or.inr ⟨n, hn, hjn⟩
    rw [h.2 (j + 1) (by omega)] at this; cases this

/-- A dust exactly `k` steps away heads a chain of `k + 1` distinct dust cells. -/
theorem exact_chain {c : Pos} : ∀ {k : Nat}, (w c).isDust = true → ExactReach w lit k c →
    ∃ l : List Pos, l.length = k + 1 ∧ l.Nodup ∧ ∀ d ∈ l, (w d).isDust = true ∧ ∃ i, i ≤ k ∧ ExactReach w lit i d
  | 0, hc, he => ⟨[c], rfl, by simp, fun d hd => by
      rw [List.mem_singleton.1 hd]; exact ⟨hc, 0, Nat.le_refl _, he⟩⟩
  | k + 1, hc, he => by
    obtain ⟨n, hn, hne⟩ := exact_pred he
    obtain ⟨l, hl, hnd, hall⟩ := exact_chain hn hne
    refine ⟨c :: l, by simp [hl], List.nodup_cons.2 ⟨fun hcl => ?_, hnd⟩, fun d hd => ?_⟩
    · obtain ⟨-, i, hi, hie⟩ := hall c hcl
      have := exact_unique hie he
      omega
    · rcases List.mem_cons.1 hd with rfl | hd
      · exact ⟨hc, k + 1, Nat.le_refl _, he⟩
      · obtain ⟨hd1, i, hi, hie⟩ := hall d hd
        exact ⟨hd1, i, by omega, hie⟩

/-- **A shortest dust path visits distinct cells**: with at most 15 blocks in the box,
a dust some number of steps from a driven dust is at most 14 steps from one. -/
theorem reach14_of_reach {bx : Box} (hout : ∀ p, bx.contains p = false → w p = .air)
    (hb : blocks w bx.cells ≤ 15) {c : Pos} (hc : w c = .dust) {k : Nat}
    (h : reach w lit k c = true) : reach w lit 14 c = true := by
  obtain ⟨j, -, he⟩ := exists_exact h
  obtain ⟨l, hl, hnd, hall⟩ := exact_chain (by rw [hc]; rfl) he
  have hsub : l ⊆ nonAir bx w := fun d hd =>
    mem_nonAir hout (fun ha => by have := (hall d hd).1; rw [ha] at this; cases this)
  have := hnd.length_le_of_subset hsub
  have hlen : (nonAir bx w).length = blocks w bx.cells := rfl
  exact reach_mono (by omega) he.1

end Reach

/-- Case reparametrisation keeps the eager Φ fragment. -/
theorem eagerPhi_comap {Case Case' : Type} {m : Mode} {cfg : OrderConfig} {w : World}
    {pw : Case → Pos → Bool} {J : Justification Pos} (f : Case' → Case)
    (h : EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J) :
    EagerPhi m cfg (kindsOf w) (torchesOf w) (toElectrical w fun q => pw (f q)) J where
  sound e q hf ho := h.sound e (f q) hf ho
  torch t q ht := h.torch t (f q) ht
  strong q b hb := h.strong (f q) b hb
  order := h.order
  torchStage := h.torchStage
  bounded := h.bounded
  coverage c hg := ⟨(h.coverage c hg).1, fun q => (h.coverage c hg).2 (f q)⟩
  unpowered c q hu := h.unpowered c (f q) hu
  kinds q c := h.kinds (f q) c

/-- A dust connected to a driven dust reaches it. -/
theorem reach_of_conn {w : World} {lit : Pos → Bool} (hS : Support w) {a c' : Pos}
    (hconn : Proj.DustConn w a c') (ha : w a = .dust) (h0 : reach w lit 0 c' = true) :
    ∃ k, reach w lit k a = true := by
  induction hconn with
  | refl => exact ⟨0, h0⟩
  | @step a b _ hab _ ih =>
    obtain ⟨k, hk⟩ := ih (feeds_dust_dst hab) h0
    refine ⟨k + 1, ?_⟩
    simp only [reach, Bool.or_eq_true, List.any_eq_true]
    exact Or.inr ⟨b, (dustNeighbors_iff hS ha b).2 (Proj.feeds_dust_symm hab), hk⟩

/-- Default mode with ranks on: a lit dust reaches a driven dust (`dust_driver`). -/
theorem reach_of_rank {cfg : OrderConfig} {w : World} {pw : Nat → Pos → Bool} {J : Justification Pos}
    (hS : Support w) (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) (q : Nat) {c : Pos} (hc : w c = .dust)
    (hp : pw q c = true) : ∃ k, reach w (pw q) k c = true := by
  obtain ⟨σ, c', f, hconn, hf, hfeed, -, hdel⟩ :=
    PhiNet.dust_driver hΦ hgiven hrank c hc (fun hu => by have := hΦ.unpowered c q hu; exact this hp)
  have hσ : PhiNet.phiDel w pw q σ f = true := by rw [hdel q]; exact hp
  have hc' := feeds_dust_dst hfeed
  obtain ⟨e, rfl⟩ := feeds_adj hfeed hf
  have h0 : reach w (pw q) 0 c' = true := by
    have hdr : drivesDust w ⟨pw q, fun _ => 0⟩ c' e = true := by
      refine (drivesDust_iff hS hc' e).2 ⟨f, hf, hfeed, ?_⟩
      cases f with
      | dust => exact absurd rfl hf
      | solid => simpa [physDelivers, PhiNet.phiDel, ← strong_eq] using hσ
      | _ => simpa [physDelivers, PhiNet.phiDel] using hσ
    simp only [reach, Bool.and_eq_true, List.any_eq_true]
    exact ⟨by simp [hc', Block.isDust], e, mem_Dir6_all e, hdr⟩
  exact reach_of_conn hS hconn hc h0

/-- `PhiAdm` without `Reach15`. -/
def PhiAdmL (m : Mode) (cfg : OrderConfig) (fl : Flags) (bx : Box) (n : Nat) (masks : List Nat)
    (κ : Pos → Kind Nat) : Prop :=
  ∃ pw J, PhiSol m cfg fl (ttPins bx n masks) κ pw J ∧ PhiObs (ttPins bx n masks) κ pw ∧
    (∀ c, ¬ J.given c) ∧ PhiAcyclic cfg fl (decode κ)

/-- The configurations whose Φ alone bounds dust paths: lazy loop clauses, or the
default mode with the rank order. -/
def ReachConfig (m : Mode) (cfg : OrderConfig) (fl : Flags) : Prop :=
  fl.lazy = true ∨ (m = Mode.formula ∧ cfg.RankOn)

theorem phiAdm_of_L {m : Mode} {cfg : OrderConfig} {fl : Flags} {bx : Box} {n : Nat}
    {masks : List Nat} {κ : Pos → Kind Nat} (hcf : ReachConfig m cfg fl)
    (h : PhiAdmL m cfg fl bx n masks κ) (hb : phiBlocks bx κ ≤ 15) : PhiAdm m cfg fl bx n masks κ := by
  obtain ⟨pw, J, hs, hobs, hgiven, hac⟩ := h
  refine ⟨pw, J, hs, hobs, hgiven, fun q c hc hp => ?_, hac⟩
  have hout : ∀ p, bx.contains p = false → decode κ p = .air := fun p hp => phi_air hs hp
  have hb' : blocks (decode κ) bx.cells ≤ 15 := by rw [blocks_eq_phiBlocks]; exact hb
  have hS := hs.support
  rcases hcf with hl | ⟨rfl, hrank⟩
  · obtain ⟨k, hk⟩ := reach_of_founded hS q (hs.lazy hl q) c hc hp
    exact reach14_of_reach hout hb' hc hk
  · have hE := eagerPhi_comap (caseOf n) hs.eager
    have hq : caseOf n q.val = q := Fin.ext (Nat.mod_eq_of_lt q.isLt)
    obtain ⟨k, hk⟩ := reach_of_rank hS hE hgiven hrank q.val hc (by simp only [hq]; exact hp)
    simp only [hq] at hk
    exact reach14_of_reach hout hb' hc hk

theorem phiAdmL_of_phiAdm {m : Mode} {cfg : OrderConfig} {fl : Flags} {bx : Box} {n : Nat}
    {masks : List Nat} {κ : Pos → Kind Nat} (h : PhiAdm m cfg fl bx n masks κ) :
    PhiAdmL m cfg fl bx n masks κ :=
  let ⟨pw, J, hs, hobs, hg, _, hac⟩ := h
  ⟨pw, J, hs, hobs, hg, hac⟩

/-- The Φ optimum over `PhiAdmL` (no `Reach15` hypothesis). -/
def PhiOptL (m : Mode) (cfg : OrderConfig) (fl : Flags) (bx : Box) (n : Nat) (masks : List Nat)
    (c : Nat) : Prop :=
  (∃ κ, PhiAdmL m cfg fl bx n masks κ ∧ phiBlocks bx κ = c) ∧
    ∀ κ, PhiAdmL m cfg fl bx n masks κ → c ≤ phiBlocks bx κ

/-- **`Reach15` discharged**: for budgets up to 15 in a lazy or ranked default
configuration, a refuted budget and a Φ witness give the Φ optimum over every Φ
solution with no given cells and a gate-acyclic world. -/
theorem phiOptL_of {m : Mode} (hm : ModeOK m) {cfg : OrderConfig} {fl : Flags} (hcf : ReachConfig m cfg fl)
    {bx : Box} {n : Nat} {masks : List Nat} {b : Nat} (hb : b ≤ 15)
    (hno : NoLayoutWithin (ttInst bx n masks) b) {cells : List (Pos × Nat)}
    (hw : phiWitOk m cfg bx n masks (b + 1) cells = true) :
    PhiOptL m cfg fl bx n masks (b + 1) := by
  obtain ⟨κ, hκ, hc, -⟩ := phiWitOk_sound fl hw
  refine ⟨⟨κ, phiAdmL_of_phiAdm hκ, hc⟩, fun κ' hκ' => Nat.not_le.1 fun hle => ?_⟩
  exact noPhi_of_noLayout hm hno ⟨κ', phiAdm_of_L hcf hκ' (by omega), hle⟩

/-- `phiOpt_of_treeEntry` without `Reach15` (budget at most 15). -/
theorem phiOptL_of_treeEntry {m : Mode} (hm : ModeOK m) {cfg : OrderConfig} {fl : Flags}
    (hcf : ReachConfig m cfg fl) {bx : Box} {n : Nat} {masks : List Nat} {b : Nat} (hb : b ≤ 15)
    {lemmas : List (List Nat × T3)} {root : T3} {cells : List (Pos × Nat)}
    (he : treeEntryOk3 (ttInst bx n masks) b lemmas root cells = true)
    (hw : phiWitOk m cfg bx n masks (b + 1) cells = true) :
    PhiOptL m cfg fl bx n masks (b + 1) := by
  simp only [treeEntryOk3, Bool.and_eq_true] at he
  exact phiOptL_of hm hcf hb (checkS3_sound he.1) hw

theorem cfgDefault_rankOn : cfgDefault.RankOn := ⟨by decide, rfl⟩

/-- **Inverter: default-Φ optimum 3 with no `Reach15` hypothesis** (ranks on, every flag setting). -/
theorem inverter132_phiOptL (fl : Flags) : PhiOptL Mode.formula cfgDefault fl ⟨1, 3, 2⟩ 1 [1] 3 := by
  have he := inverter132_entry
  simp only [treeEntryOk2, Bool.and_eq_true] at he
  exact phiOptL_of modeOK_formula (Or.inr ⟨rfl, cfgDefault_rankOn⟩) (by decide) (checkS2_sound he.1)
    inverter132_phiWit

/-- **NAND2 2x4x3: merged-Φ optimum 8 with no `Reach15` hypothesis** (lazy loop clauses on). -/
theorem nand8_phiOptL_merged (fl : Flags) (hl : fl.lazy = true) :
    PhiOptL Mode.mergedDust cfgMerged fl nand8Box 2 [7] 8 := by
  have he := nand8_entry
  simp only [treeEntryOk2, Bool.and_eq_true] at he
  exact phiOptL_of modeOK_mergedDust (Or.inl hl) (by decide) (checkS2_sound he.1) nand8_phiWit_merged

/-! ## Queries without `Reach15` -/

/-- A physical optimum refutes the budget below it. -/
theorem noLayout_of_isOpt {I : Instance} {b : Nat} (h : IsOpt I (b + 1)) : NoLayoutWithin I b :=
  fun ⟨w, hw, hb⟩ => by have := h.2 w hw; omega

/-- **A renamed query, no `Reach15` hypothesis** (what `opt-check --query` reports). -/
theorem phiOptL_of_query {m : Mode} (hm : ModeOK m) {cfg : OrderConfig} {fl : Flags}
    (hcf : ReachConfig m cfg fl) {bx : Box} {n b : Nat} (hb : b ≤ 15) {ms : List Nat}
    {lemmas : List (List Nat × T3)} {root : T3} {cells : List (Pos × Nat)} {σ τ qs : List Nat}
    (hq : ttQueryOk3 bx n b ms lemmas root cells σ τ qs = true)
    (hw : phiWitOk m cfg bx n qs (b + 1) cells = true) :
    PhiOptL m cfg fl bx n qs (b + 1) :=
  phiOptL_of hm hcf hb (noLayout_of_isOpt (ttQuery3_sound hq)) hw

/-- The Φ configurations `opt-check` reports: Rust's defaults (`rank_levels =
stage_levels = 24`), default dust or `lazy_dust_merge`. Both satisfy `ReachConfig`
(ranks on, resp. the lazy loop clauses, which merged dust always runs). -/
def phiModeOf (merged : Bool) : Mode × OrderConfig :=
  if merged then (Mode.mergedDust, cfgMerged) else (Mode.formula, cfgDefault)

theorem phiModeOf_ok (merged : Bool) : ModeOK (phiModeOf merged).1 := by
  cases merged
  · exact modeOK_formula
  · exact modeOK_mergedDust

theorem phiModeOf_reach (merged : Bool) {fl : Flags} (hl : merged = true → fl.lazy = true) :
    ReachConfig (phiModeOf merged).1 (phiModeOf merged).2 fl := by
  cases merged
  · exact Or.inr ⟨rfl, cfgDefault_rankOn⟩
  · exact Or.inl (hl rfl)

/-- **What `opt-check` reports as "Φ-optimal (mode m)"**: the S3 entry check, the budget
bound and the Φ witness check, for the canonical masks (`qs = ms`, identity renaming)
or a renamed query. -/
def phiQueryOk3 (merged : Bool) (bx : Box) (n b : Nat) (ms : List Nat) (lemmas : List (List Nat × T3))
    (root : T3) (cells : List (Pos × Nat)) (σ τ qs : List Nat) : Bool :=
  ttQueryOk3 bx n b ms lemmas root cells σ τ qs && decide (b ≤ 15) &&
    phiWitOk (phiModeOf merged).1 (phiModeOf merged).2 bx n qs (b + 1) cells

theorem phiQueryOk3_sound {merged : Bool} {fl : Flags} (hl : merged = true → fl.lazy = true)
    {bx : Box} {n b : Nat} {ms : List Nat} {lemmas : List (List Nat × T3)} {root : T3}
    {cells : List (Pos × Nat)} {σ τ qs : List Nat}
    (h : phiQueryOk3 merged bx n b ms lemmas root cells σ τ qs = true) :
    PhiOptL (phiModeOf merged).1 (phiModeOf merged).2 fl bx n qs (b + 1) ∧
      PhiOpt (phiModeOf merged).1 (phiModeOf merged).2 fl bx n qs (b + 1) := by
  simp only [phiQueryOk3, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hq, hb⟩, hw⟩ := h
  exact ⟨phiOptL_of_query (phiModeOf_ok merged) (phiModeOf_reach merged hl) hb hq hw,
    phiOpt_of_query (phiModeOf_ok merged) fl hq hw⟩

end RedstoneFormal.Search.LibPhi
